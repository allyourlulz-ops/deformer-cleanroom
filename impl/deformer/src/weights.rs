//! Minimal safetensors reader/writer (F32 only) plus a tiny JSON parser for the
//! header. See WEIGHTS-FORMAT.md for the tensor naming.

use std::collections::BTreeMap;
use std::io;

use crate::config::{Config, Variant};
use crate::model::{DeFormer, Tensor};

pub const FORMAT_TAG: &str = "deformer-cleanroom/v1";

#[derive(Debug, Clone, PartialEq)]
pub enum Json {
    Null,
    Bool(bool),
    Num(f64),
    Str(String),
    Arr(Vec<Json>),
    Obj(Vec<(String, Json)>),
}

impl Json {
    pub fn get(&self, k: &str) -> Option<&Json> {
        match self {
            Json::Obj(v) => v.iter().find(|(a, _)| a == k).map(|(_, b)| b),
            _ => None,
        }
    }
    pub fn as_str(&self) -> Option<&str> {
        if let Json::Str(s) = self {
            Some(s)
        } else {
            None
        }
    }
}

struct P<'a> {
    s: &'a [u8],
    i: usize,
}

impl<'a> P<'a> {
    fn ws(&mut self) {
        while self.i < self.s.len() && (self.s[self.i] as char).is_ascii_whitespace() {
            self.i += 1;
        }
    }
    fn err<T>(&self, m: &str) -> Result<T, String> {
        Err(format!("JSON error at byte {}: {m}", self.i))
    }
    fn expect(&mut self, c: u8) -> Result<(), String> {
        self.ws();
        if self.s.get(self.i) == Some(&c) {
            self.i += 1;
            Ok(())
        } else {
            self.err(&format!("expected '{}'", c as char))
        }
    }
    fn value(&mut self) -> Result<Json, String> {
        self.ws();
        match self.s.get(self.i) {
            Some(b'{') => {
                self.i += 1;
                let mut v = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b'}') {
                    self.i += 1;
                    return Ok(Json::Obj(v));
                }
                loop {
                    self.ws();
                    let k = self.string()?;
                    self.expect(b':')?;
                    v.push((k, self.value()?));
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b'}') => {
                            self.i += 1;
                            return Ok(Json::Obj(v));
                        }
                        _ => return self.err("expected , or }"),
                    }
                }
            }
            Some(b'[') => {
                self.i += 1;
                let mut v = Vec::new();
                self.ws();
                if self.s.get(self.i) == Some(&b']') {
                    self.i += 1;
                    return Ok(Json::Arr(v));
                }
                loop {
                    v.push(self.value()?);
                    self.ws();
                    match self.s.get(self.i) {
                        Some(b',') => self.i += 1,
                        Some(b']') => {
                            self.i += 1;
                            return Ok(Json::Arr(v));
                        }
                        _ => return self.err("expected , or ]"),
                    }
                }
            }
            Some(b'"') => Ok(Json::Str(self.string()?)),
            Some(b't') if self.s[self.i..].starts_with(b"true") => {
                self.i += 4;
                Ok(Json::Bool(true))
            }
            Some(b'f') if self.s[self.i..].starts_with(b"false") => {
                self.i += 5;
                Ok(Json::Bool(false))
            }
            Some(b'n') if self.s[self.i..].starts_with(b"null") => {
                self.i += 4;
                Ok(Json::Null)
            }
            Some(_) => {
                let st = self.i;
                while self.i < self.s.len() && b"+-0123456789.eE".contains(&self.s[self.i]) {
                    self.i += 1;
                }
                let txt = std::str::from_utf8(&self.s[st..self.i]).map_err(|e| e.to_string())?;
                txt.parse::<f64>().map(Json::Num).or_else(|_| self.err("bad number"))
            }
            None => self.err("unexpected end"),
        }
    }
    fn string(&mut self) -> Result<String, String> {
        self.ws();
        if self.s.get(self.i) != Some(&b'"') {
            return self.err("expected string");
        }
        self.i += 1;
        let mut out = String::new();
        loop {
            let c = *self.s.get(self.i).ok_or("unterminated string")?;
            self.i += 1;
            match c {
                b'"' => return Ok(out),
                b'\\' => {
                    let e = *self.s.get(self.i).ok_or("bad escape")?;
                    self.i += 1;
                    match e {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{8}'),
                        b'f' => out.push('\u{c}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let h = std::str::from_utf8(self.s.get(self.i..self.i + 4).ok_or("bad \\u")?).map_err(|e| e.to_string())?;
                            let cp = u32::from_str_radix(h, 16).map_err(|e| e.to_string())?;
                            self.i += 4;
                            out.push(char::from_u32(cp).unwrap_or('\u{FFFD}'));
                        }
                        _ => return self.err("bad escape"),
                    }
                }
                _ => {
                    // copy a full UTF-8 sequence
                    let st = self.i - 1;
                    let mut en = self.i;
                    while en < self.s.len() && (self.s[en] & 0xC0) == 0x80 {
                        en += 1;
                    }
                    out.push_str(std::str::from_utf8(&self.s[st..en]).map_err(|e| e.to_string())?);
                    self.i = en;
                }
            }
        }
    }
}

pub fn parse_json(s: &[u8]) -> Result<Json, String> {
    let mut p = P { s, i: 0 };
    let v = p.value()?;
    p.ws();
    if p.i != s.len() {
        return p.err("trailing data");
    }
    Ok(v)
}

fn esc(s: &str) -> String {
    let mut o = String::new();
    for c in s.chars() {
        match c {
            '"' => o.push_str("\\\""),
            '\\' => o.push_str("\\\\"),
            c if (c as u32) < 0x20 => o.push_str(&format!("\\u{:04x}", c as u32)),
            c => o.push(c),
        }
    }
    o
}

/// Serialise tensors (F32) + string metadata to safetensors bytes.
pub fn to_safetensors(tensors: &BTreeMap<String, Tensor>, meta: &BTreeMap<String, String>) -> Vec<u8> {
    let mut hdr = String::from("{");
    hdr.push_str("\"__metadata__\":{");
    hdr.push_str(&meta.iter().map(|(k, v)| format!("\"{}\":\"{}\"", esc(k), esc(v))).collect::<Vec<_>>().join(","));
    hdr.push('}');
    let mut off = 0usize;
    for (name, t) in tensors {
        let n = t.data.len() * 4;
        let shape = t.shape.iter().map(|d| d.to_string()).collect::<Vec<_>>().join(",");
        hdr.push_str(&format!(",\"{}\":{{\"dtype\":\"F32\",\"shape\":[{}],\"data_offsets\":[{},{}]}}", esc(name), shape, off, off + n));
        off += n;
    }
    hdr.push('}');
    while hdr.len() % 8 != 0 {
        hdr.push(' ');
    }
    let mut out = Vec::with_capacity(8 + hdr.len() + off);
    out.extend_from_slice(&(hdr.len() as u64).to_le_bytes());
    out.extend_from_slice(hdr.as_bytes());
    for t in tensors.values() {
        for v in &t.data {
            out.extend_from_slice(&v.to_le_bytes());
        }
    }
    out
}

pub type Loaded = (BTreeMap<String, Tensor>, BTreeMap<String, String>);

/// Parse safetensors bytes (F32 tensors only).
pub fn from_safetensors(buf: &[u8]) -> Result<Loaded, String> {
    if buf.len() < 8 {
        return Err("file too short".into());
    }
    let hl = u64::from_le_bytes(buf[0..8].try_into().unwrap()) as usize;
    let hdr = buf.get(8..8 + hl).ok_or("header length out of range")?;
    let data = &buf[8 + hl..];
    let j = parse_json(hdr)?;
    let Json::Obj(items) = j else { return Err("header is not an object".into()) };
    let mut tensors = BTreeMap::new();
    let mut meta = BTreeMap::new();
    for (name, v) in items {
        if name == "__metadata__" {
            if let Json::Obj(m) = v {
                for (k, val) in m {
                    if let Json::Str(s) = val {
                        meta.insert(k, s);
                    }
                }
            }
            continue;
        }
        let dtype = v.get("dtype").and_then(|d| d.as_str()).ok_or(format!("{name}: no dtype"))?;
        if dtype != "F32" {
            return Err(format!("{name}: unsupported dtype {dtype} (only F32)"));
        }
        let nums = |key: &str| -> Result<Vec<usize>, String> {
            match v.get(key) {
                Some(Json::Arr(a)) => a
                    .iter()
                    .map(|x| if let Json::Num(n) = x { Ok(*n as usize) } else { Err(format!("{name}: bad {key}")) })
                    .collect(),
                _ => Err(format!("{name}: missing {key}")),
            }
        };
        let shape = nums("shape")?;
        let offs = nums("data_offsets")?;
        if offs.len() != 2 || offs[1] < offs[0] || offs[1] > data.len() {
            return Err(format!("{name}: bad data_offsets"));
        }
        let bytes = &data[offs[0]..offs[1]];
        let numel: usize = shape.iter().product();
        if bytes.len() != numel * 4 {
            return Err(format!("{name}: byte length does not match shape"));
        }
        let d = bytes.as_chunks::<4>().0.iter().map(|b| f32::from_le_bytes(*b)).collect();
        tensors.insert(name, Tensor { shape, data: d });
    }
    Ok((tensors, meta))
}

impl DeFormer {
    pub fn to_safetensors_bytes(&self) -> Vec<u8> {
        let mut meta = BTreeMap::new();
        meta.insert("format".into(), FORMAT_TAG.into());
        meta.insert("variant".into(), self.cfg.variant.name().into());
        meta.insert("stems".into(), crate::config::STEMS.join(","));
        meta.insert("license".into(), "MIT".into());
        to_safetensors(&self.weights, &meta)
    }

    pub fn save(&self, path: &std::path::Path) -> io::Result<()> {
        std::fs::write(path, self.to_safetensors_bytes())
    }

    /// Load from safetensors bytes. `variant` overrides / must agree with the
    /// file's `variant` metadata.
    pub fn from_safetensors_bytes(buf: &[u8], variant: Option<Variant>) -> Result<DeFormer, String> {
        let (tensors, meta) = from_safetensors(buf)?;
        if meta.get("format").map(|s| s.as_str()) != Some(FORMAT_TAG) {
            return Err(format!("not a {FORMAT_TAG} file (Meta checkpoints are not supported)"));
        }
        let file_v = meta.get("variant").and_then(|s| Variant::parse(s));
        let v = match (variant, file_v) {
            (Some(a), Some(b)) if a != b => return Err(format!("variant mismatch: requested {}, file has {}", a.name(), b.name())),
            (Some(a), _) => a,
            (None, Some(b)) => b,
            (None, None) => return Err("no variant given and none in file".into()),
        };
        DeFormer::from_weights(Config::new(v), tensors)
    }

    pub fn load(path: &std::path::Path, variant: Option<Variant>) -> Result<DeFormer, String> {
        let buf = std::fs::read(path).map_err(|e| e.to_string())?;
        Self::from_safetensors_bytes(&buf, variant)
    }
}
