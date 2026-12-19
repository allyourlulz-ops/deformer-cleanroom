//! Model configurations (SPEC §10), band rules (SPEC §4.3) and the parameter
//! inventory with initialisers (WEIGHTS-FORMAT.md).

pub const STEMS: [&str; 12] = [
    "drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar", "wind", "pitched_perc", "keys", "sitar",
    "sfx", "strings",
];

pub const BAND_FRACS: [f64; 3] = [0.175, 0.392, 0.433];
pub const BAND_STRIDES: [usize; 3] = [1, 4, 16];
pub const BAND_KERNELS: [usize; 3] = [3, 4, 16];
pub const BAND_PADS: [usize; 3] = [1, 0, 0];
pub const CONV_DEPTH: [usize; 3] = [3, 2, 1];
pub const CONV_COMPRESS: usize = 4;

pub const SAMPLE_RATE: u32 = 44_100;
pub const WINDOW: usize = 176_400;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Variant {
    S,
    M,
    Paper,
}

impl Variant {
    pub fn parse(s: &str) -> Option<Variant> {
        match s.to_ascii_lowercase().as_str() {
            "s" | "deformer_s" => Some(Variant::S),
            "m" | "deformer_m" => Some(Variant::M),
            "paper" | "deformer_paper" => Some(Variant::Paper),
            _ => None,
        }
    }
    pub fn name(self) -> &'static str {
        match self {
            Variant::S => "s",
            Variant::M => "m",
            Variant::Paper => "paper",
        }
    }
}

#[derive(Clone, Debug, PartialEq)]
pub struct Config {
    pub variant: Variant,
    pub k: usize,
    pub enc_dims: Vec<usize>,
    pub c: usize,
    pub heads: usize,
    pub head_dim: usize,
    pub demix_blocks: usize,
    pub demix_mlp: usize,
    pub fusion_head_dim: usize,
    pub fusion_mlp_ratio: usize,
    /// Model chunk length in samples (default 176 400 = 4 s). Shorter values are
    /// only for fast tests; trained weights would assume the default.
    pub window: usize,
}

impl Config {
    pub fn new(v: Variant) -> Config {
        let paper = Config {
            variant: v,
            k: 12,
            enc_dims: vec![4, 240, 480, 960],
            c: 896,
            heads: 14,
            head_dim: 64,
            demix_blocks: 6,
            demix_mlp: 2112,
            fusion_head_dim: 60,
            fusion_mlp_ratio: 4,
            window: WINDOW,
        };
        match v {
            Variant::Paper => paper,
            Variant::M => Config { demix_mlp: 1952, ..paper },
            Variant::S => Config { enc_dims: vec![4, 240, 480], c: 448, heads: 7, demix_mlp: 1824, ..paper },
        }
    }
    pub fn with_window(mut self, window: usize) -> Config {
        assert!(window.is_multiple_of(2) && window >= crate::stft::N_FFT, "window must be even and >= n_fft");
        self.window = window;
        self
    }
    pub fn n_stages(&self) -> usize {
        self.enc_dims.len() - 1
    }
    pub fn bottleneck(&self) -> usize {
        *self.enc_dims.last().unwrap()
    }
    /// F_in of each SD stage, plus the bottleneck F at the end.
    pub fn freqs(&self) -> Vec<usize> {
        let mut f = vec![crate::stft::N_BINS_MODEL];
        for _ in 0..self.n_stages() {
            f.push(sd_out_freq(*f.last().unwrap()));
        }
        f
    }
}

fn round_half_away(x: f64) -> usize {
    x.round() as usize // f64::round rounds half away from zero
}

/// (low, mid, high) band sizes for F bins.
pub fn band_split(f: usize) -> [usize; 3] {
    let lo = round_half_away(BAND_FRACS[0] * f as f64);
    let mi = round_half_away(BAND_FRACS[1] * f as f64);
    [lo, mi, f - lo - mi]
}

/// Per-band output sizes of an SD stage.
pub fn band_out(f: usize) -> [usize; 3] {
    let b = band_split(f);
    [b[0], b[1].div_ceil(BAND_STRIDES[1]), b[2].div_ceil(BAND_STRIDES[2])]
}

pub fn sd_out_freq(f: usize) -> usize {
    band_out(f).iter().sum()
}

#[derive(Clone, Copy, Debug)]
pub enum Init {
    /// U(-b, b)
    Uniform(f32),
    /// N(mean, std^2)
    Normal(f32, f32),
    Const(f32),
}

#[derive(Clone, Debug)]
pub struct ParamSpec {
    pub name: String,
    pub shape: Vec<usize>,
    pub init: Init,
}

impl ParamSpec {
    pub fn numel(&self) -> usize {
        self.shape.iter().product()
    }
}

struct B(Vec<ParamSpec>);
impl B {
    fn p(&mut self, name: String, shape: Vec<usize>, init: Init) {
        self.0.push(ParamSpec { name, shape, init });
    }
    fn ku(fan_in: usize) -> Init {
        Init::Uniform(1.0 / (fan_in as f32).sqrt())
    }
    /// Linear [dout, din] + bias.
    fn linear(&mut self, pre: &str, din: usize, dout: usize) {
        self.p(format!("{pre}.weight"), vec![dout, din], Self::ku(din));
        self.p(format!("{pre}.bias"), vec![dout], Self::ku(din));
    }
    fn norm(&mut self, pre: &str, shape: Vec<usize>) {
        self.p(format!("{pre}.weight"), shape.clone(), Init::Const(1.0));
        self.p(format!("{pre}.bias"), shape, Init::Const(0.0));
    }
    fn conv(&mut self, pre: &str, shape: Vec<usize>, fan_in: usize) {
        let cout = shape[0];
        self.p(format!("{pre}.weight"), shape, Self::ku(fan_in));
        self.p(format!("{pre}.bias"), vec![cout], Self::ku(fan_in));
    }
    fn conv_t(&mut self, pre: &str, cin: usize, cout: usize, k: usize) {
        // PyTorch ConvTranspose fan_in convention: weight.size(1) * kernel
        let fan = cout * k;
        self.p(format!("{pre}.weight"), vec![cin, cout, k, 1], Self::ku(fan));
        self.p(format!("{pre}.bias"), vec![cout], Self::ku(fan));
    }
}

/// Full ordered parameter inventory for a configuration.
pub fn param_specs(cfg: &Config) -> Vec<ParamSpec> {
    let mut b = B(Vec::new());
    let (k, c) = (cfg.k, cfg.c);
    let e = &cfg.enc_dims;
    // Encoder
    for i in 0..cfg.n_stages() {
        let (ci, co) = (e[i], e[i + 1]);
        for band in 0..3 {
            let kk = BAND_KERNELS[band];
            b.conv(&format!("enc.{i}.down.{band}"), vec![co, ci, kk, 1], ci * kk);
            let h = co / CONV_COMPRESS;
            for j in 0..CONV_DEPTH[band] {
                let pre = format!("enc.{i}.conv.{band}.{j}");
                b.norm(&format!("{pre}.norm1"), vec![co]);
                b.conv(&format!("{pre}.pw1"), vec![2 * h, co, 1], co);
                b.conv(&format!("{pre}.dw"), vec![h, 1, 3], 3);
                b.norm(&format!("{pre}.norm2"), vec![h]);
                b.conv(&format!("{pre}.pw2"), vec![co, h, 1], h);
                b.p(format!("{pre}.scale"), vec![co], Init::Const(1e-3));
            }
        }
        b.conv(&format!("enc.{i}.mix"), vec![co, co, 3, 3], co * 9);
    }
    // De-Mix
    let cb = cfg.bottleneck();
    b.linear("demix.expand", cb, k * c);
    b.p("demix.slot_emb".into(), vec![k, c], Init::Normal(0.0, 0.02));
    b.p("demix.film_gamma".into(), vec![k, c], Init::Normal(1.0, 0.5));
    b.p("demix.film_beta".into(), vec![k, c], Init::Const(0.0));
    for n in 0..cfg.demix_blocks {
        for ax in ["time", "freq"] {
            let pre = format!("demix.blocks.{n}.{ax}_attn");
            b.norm(&format!("{pre}.norm"), vec![k, c]);
            b.linear(&format!("{pre}.qkv"), c, 3 * c);
            b.linear(&format!("{pre}.out"), c, c);
            let pre = format!("demix.blocks.{n}.{ax}_mlp");
            b.norm(&format!("{pre}.norm"), vec![k, c]);
            b.linear(&format!("{pre}.fc1"), c, cfg.demix_mlp);
            b.linear(&format!("{pre}.fc2"), cfg.demix_mlp, c);
        }
    }
    b.norm("demix.norm", vec![c]);
    b.linear("demix.proj", c, cb);
    // Decoder (stage index i = index of the SD block whose skip it joins)
    for i in (0..cfg.n_stages()).rev() {
        let ch = e[i + 1];
        let pre = format!("dec.fusion.{i}");
        b.p(format!("{pre}.film_gamma"), vec![k, ch], Init::Const(1.0));
        b.p(format!("{pre}.film_beta"), vec![k, ch], Init::Const(0.0));
        b.norm(&format!("{pre}.norm"), vec![ch]);
        b.linear(&format!("{pre}.qkv"), ch, 3 * ch);
        b.linear(&format!("{pre}.out"), ch, ch);
        b.norm(&format!("{pre}.skip_norm"), vec![ch]);
        b.linear(&format!("{pre}.skip_kv"), ch, 2 * ch);
        b.norm(&format!("{pre}.mlp_norm"), vec![ch]);
        b.linear(&format!("{pre}.fc1"), ch, cfg.fusion_mlp_ratio * ch);
        b.linear(&format!("{pre}.fc2"), cfg.fusion_mlp_ratio * ch, ch);
        if i > 0 {
            for band in 0..3 {
                b.conv_t(&format!("dec.up.{i}.{band}"), ch, e[i], BAND_KERNELS[band]);
            }
        } else {
            for slot in 0..k {
                for band in 0..3 {
                    b.conv_t(&format!("dec.out.{slot}.{band}"), ch, e[0], BAND_KERNELS[band]);
                }
            }
        }
    }
    b.0
}

pub fn param_count(cfg: &Config) -> usize {
    param_specs(cfg).iter().map(|p| p.numel()).sum()
}

/// Sum of parameters whose name starts with `prefix`.
pub fn param_count_prefix(cfg: &Config, prefix: &str) -> usize {
    param_specs(cfg).iter().filter(|p| p.name.starts_with(prefix)).map(|p| p.numel()).sum()
}
