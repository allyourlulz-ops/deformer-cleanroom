//! Minimal RIFF/WAVE reader (PCM 8/16/24/32-bit int, 32/64-bit float,
//! WAVE_FORMAT_EXTENSIBLE) and 32-bit float writer.

use std::io::{self, Read, Write};

#[derive(Debug, Clone)]
pub struct Audio {
    pub sample_rate: u32,
    /// `[channels][frames]`, f32 in [-1, 1]
    pub channels: Vec<Vec<f32>>,
}

fn bad(msg: &str) -> io::Error {
    io::Error::new(io::ErrorKind::InvalidData, msg.to_string())
}

pub fn read_wav<R: Read>(mut r: R) -> io::Result<Audio> {
    let mut buf = Vec::new();
    r.read_to_end(&mut buf)?;
    if buf.len() < 12 || &buf[0..4] != b"RIFF" || &buf[8..12] != b"WAVE" {
        return Err(bad("not a RIFF/WAVE file"));
    }
    let mut pos = 12;
    let mut fmt: Option<(u16, u16, u32, u16)> = None;
    let mut data: Option<&[u8]> = None;
    while pos + 8 <= buf.len() {
        let id = &buf[pos..pos + 4];
        let len = u32::from_le_bytes(buf[pos + 4..pos + 8].try_into().unwrap()) as usize;
        let body_end = (pos + 8 + len).min(buf.len());
        let body = &buf[pos + 8..body_end];
        if id == b"fmt " {
            if body.len() < 16 {
                return Err(bad("short fmt chunk"));
            }
            let mut tag = u16::from_le_bytes([body[0], body[1]]);
            let ch = u16::from_le_bytes([body[2], body[3]]);
            let sr = u32::from_le_bytes(body[4..8].try_into().unwrap());
            let bits = u16::from_le_bytes([body[14], body[15]]);
            if tag == 0xFFFE && body.len() >= 26 {
                tag = u16::from_le_bytes([body[24], body[25]]);
            }
            fmt = Some((tag, ch, sr, bits));
        } else if id == b"data" {
            data = Some(body);
        }
        pos += 8 + len + (len & 1);
    }
    let (tag, ch, sr, bits) = fmt.ok_or_else(|| bad("missing fmt chunk"))?;
    let data = data.ok_or_else(|| bad("missing data chunk"))?;
    let ch = ch as usize;
    if ch == 0 {
        return Err(bad("zero channels"));
    }
    let bps = (bits as usize).div_ceil(8);
    let frames = data.len() / (bps * ch);
    let mut channels = vec![Vec::with_capacity(frames); ch];
    for f in 0..frames {
        for (c, out) in channels.iter_mut().enumerate() {
            let s = &data[(f * ch + c) * bps..(f * ch + c + 1) * bps];
            let v = match (tag, bits) {
                (1, 8) => (s[0] as f32 - 128.0) / 128.0,
                (1, 16) => i16::from_le_bytes([s[0], s[1]]) as f32 / 32768.0,
                (1, 24) => (i32::from_le_bytes([0, s[0], s[1], s[2]]) >> 8) as f32 / 8_388_608.0,
                (1, 32) => (i32::from_le_bytes([s[0], s[1], s[2], s[3]]) as f64 / 2_147_483_648.0) as f32,
                (3, 32) => f32::from_le_bytes([s[0], s[1], s[2], s[3]]),
                (3, 64) => f64::from_le_bytes(s[0..8].try_into().unwrap()) as f32,
                _ => return Err(bad(&format!("unsupported WAV format tag {tag} / {bits} bits"))),
            };
            out.push(v);
        }
    }
    Ok(Audio { sample_rate: sr, channels })
}

pub fn read_wav_file(path: &std::path::Path) -> io::Result<Audio> {
    read_wav(std::fs::File::open(path)?)
}

/// Write 32-bit IEEE float WAV.
pub fn write_wav<W: Write>(mut w: W, audio: &Audio) -> io::Result<()> {
    let ch = audio.channels.len() as u16;
    let frames = audio.channels.first().map_or(0, |c| c.len());
    let data_len = (frames * ch as usize * 4) as u32;
    let mut out = Vec::with_capacity(data_len as usize + 44);
    out.extend_from_slice(b"RIFF");
    out.extend_from_slice(&(36 + data_len).to_le_bytes());
    out.extend_from_slice(b"WAVEfmt ");
    out.extend_from_slice(&16u32.to_le_bytes());
    out.extend_from_slice(&3u16.to_le_bytes());
    out.extend_from_slice(&ch.to_le_bytes());
    out.extend_from_slice(&audio.sample_rate.to_le_bytes());
    out.extend_from_slice(&(audio.sample_rate * ch as u32 * 4).to_le_bytes());
    out.extend_from_slice(&(ch * 4).to_le_bytes());
    out.extend_from_slice(&32u16.to_le_bytes());
    out.extend_from_slice(b"data");
    out.extend_from_slice(&data_len.to_le_bytes());
    for f in 0..frames {
        for c in &audio.channels {
            out.extend_from_slice(&c[f].to_le_bytes());
        }
    }
    w.write_all(&out)
}

pub fn write_wav_file(path: &std::path::Path, audio: &Audio) -> io::Result<()> {
    write_wav(std::io::BufWriter::new(std::fs::File::create(path)?), audio)
}
