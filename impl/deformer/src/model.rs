//! The network (SPEC §2–§8) for one chunk, f32 on CPU.

use std::collections::BTreeMap;

use rayon::prelude::*;

use crate::config::*;
use crate::ops::*;
use crate::stft;

const LN_EPS: f32 = 1e-5;
const GN_EPS: f32 = 1e-5;
const NORM_EPS: f64 = 1e-5;

#[derive(Clone, Debug, PartialEq)]
pub struct Tensor {
    pub shape: Vec<usize>,
    pub data: Vec<f32>,
}

/// Debug switches used by behavioural tests (TEST-VECTORS D10, D11).
#[derive(Clone, Debug, Default)]
pub struct DebugFlags {
    /// Restrict De-Mix attention to block-diagonal (each slot attends only to itself).
    pub demix_block_diagonal: bool,
    /// Replace every Fusion skip by zeros.
    pub zero_skips: bool,
}

pub type Trace = Vec<(String, Vec<usize>)>;

pub struct DeFormer {
    pub cfg: Config,
    pub weights: BTreeMap<String, Tensor>,
    pub debug: DebugFlags,
}

/// Deterministic SplitMix64 generator used for random initialisation.
pub struct SplitMix64(u64);
impl SplitMix64 {
    pub fn new(seed: u64) -> Self {
        SplitMix64(seed)
    }
    pub fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9E37_79B9_7F4A_7C15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
        z ^ (z >> 31)
    }
    /// Uniform in [0, 1).
    pub fn uniform(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 / (1u64 << 53) as f64
    }
    pub fn normal(&mut self) -> f64 {
        let u1 = self.uniform().max(1e-300);
        let u2 = self.uniform();
        (-2.0 * u1.ln()).sqrt() * (2.0 * std::f64::consts::PI * u2).cos()
    }
}

fn transpose(x: &[f32], rows: usize, cols: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; rows * cols];
    y.par_chunks_mut(rows).enumerate().for_each(|(c, yc)| {
        for r in 0..rows {
            yc[r] = x[r * cols + c];
        }
    });
    y
}

/// Sequential linear (for use inside already-parallel regions).
fn linear_seq(x: &[f32], n: usize, din: usize, w: &[f32], b: &[f32], dout: usize) -> Vec<f32> {
    let mut y = vec![0.0f32; n * dout];
    for r in 0..n {
        y[r * dout..(r + 1) * dout].copy_from_slice(b);
    }
    gemm(n, din, dout, 1.0, x, din, 1, w, 1, din, 1.0, &mut y, dout, 1);
    y
}

impl DeFormer {
    /// Random initialisation from the spec's init rules, fixed seed.
    pub fn random(cfg: Config, seed: u64) -> DeFormer {
        let mut rng = SplitMix64::new(seed);
        let mut weights = BTreeMap::new();
        for p in param_specs(&cfg) {
            let n = p.numel();
            let data: Vec<f32> = match p.init {
                Init::Const(v) => vec![v; n],
                Init::Uniform(b) => (0..n).map(|_| ((rng.uniform() * 2.0 - 1.0) * b as f64) as f32).collect(),
                Init::Normal(m, s) => (0..n).map(|_| (m as f64 + s as f64 * rng.normal()) as f32).collect(),
            };
            weights.insert(p.name, Tensor { shape: p.shape, data });
        }
        DeFormer { cfg, weights, debug: DebugFlags::default() }
    }

    /// Build from a weight map; every expected tensor must be present with the
    /// expected shape and no extra tensors are allowed.
    pub fn from_weights(cfg: Config, mut map: BTreeMap<String, Tensor>) -> Result<DeFormer, String> {
        let mut weights = BTreeMap::new();
        for p in param_specs(&cfg) {
            let t = map.remove(&p.name).ok_or_else(|| format!("missing tensor {}", p.name))?;
            if t.shape != p.shape {
                return Err(format!("tensor {} has shape {:?}, expected {:?}", p.name, t.shape, p.shape));
            }
            weights.insert(p.name, t);
        }
        if let Some(extra) = map.keys().next() {
            return Err(format!("unexpected tensor {extra} for variant {}", cfg.variant.name()));
        }
        Ok(DeFormer { cfg, weights, debug: DebugFlags::default() })
    }

    pub fn param_count(&self) -> usize {
        self.weights.values().map(|t| t.data.len()).sum()
    }

    #[inline]
    fn w(&self, name: &str) -> &[f32] {
        &self.weights.get(name).unwrap_or_else(|| panic!("missing weight {name}")).data
    }

    pub fn weight_mut(&mut self, name: &str) -> &mut Vec<f32> {
        &mut self.weights.get_mut(name).unwrap_or_else(|| panic!("missing weight {name}")).data
    }

    /// Chunk forward incl. level normalisation (SPEC §3). Input `[2][L]` with
    /// L = cfg.window; output `[K][2][L]`. Always runs the network.
    pub fn forward_chunk(&self, x: &[Vec<f32>]) -> Vec<Vec<Vec<f32>>> {
        self.forward_chunk_traced(x, &mut Vec::new())
    }

    /// Batched chunk forward. Chunks are processed one after another, so the
    /// result is identical to calling [`Self::forward_chunk`] per chunk.
    pub fn forward_batch(&self, xs: &[Vec<Vec<f32>>]) -> Vec<Vec<Vec<Vec<f32>>>> {
        xs.iter().map(|x| self.forward_chunk(x)).collect()
    }

    pub fn forward_chunk_traced(&self, x: &[Vec<f32>], trace: &mut Trace) -> Vec<Vec<Vec<f32>>> {
        self.chunk_with(x, trace, |xn, tr| self.forward_spec(xn, tr))
    }

    /// Level normalisation + iSTFT around a spectrogram-domain network
    /// (shared by the CPU path and the optional GPU backend).
    pub(crate) fn chunk_with(
        &self,
        x: &[Vec<f32>],
        trace: &mut Trace,
        spec_fn: impl FnOnce(&[Vec<f32>], &mut Trace) -> Vec<Vec<f32>>,
    ) -> Vec<Vec<Vec<f32>>> {
        assert_eq!(x.len(), 2, "chunk must be stereo");
        let l = x[0].len();
        assert_eq!(x[1].len(), l);
        // population std over both channels
        let n = (2 * l) as f64;
        let mean = x.iter().flatten().map(|&v| v as f64).sum::<f64>() / n;
        let var = x.iter().flatten().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
        let s = var.sqrt();
        let inv = (1.0 / (s + NORM_EPS)) as f32;
        let xn: Vec<Vec<f32>> = x.iter().map(|c| c.iter().map(|v| v * inv).collect()).collect();
        trace.push(("input".into(), vec![1, 2, l]));
        let specs = spec_fn(&xn, trace);
        let t = stft::n_frames(l);
        let sf = s as f32;
        let out: Vec<Vec<Vec<f32>>> = specs
            .iter()
            .map(|sp| {
                stft::istft_model(sp, t, l).into_iter().map(|c| c.into_iter().map(|v| v * sf).collect()).collect()
            })
            .collect();
        trace.push(("output".into(), vec![1, self.cfg.k, 2, l]));
        out
    }

    /// Normalised waveform -> per-slot model spectrograms `[K][4*2048*T]`.
    fn forward_spec(&self, xn: &[Vec<f32>], trace: &mut Trace) -> Vec<Vec<f32>> {
        let cfg = &self.cfg;
        let (spec, t) = stft::stft_model(xn);
        trace.push(("stft".into(), vec![1, 4, stft::N_BINS_MODEL, t]));
        let freqs = cfg.freqs();
        let ns = cfg.n_stages();
        let e = &cfg.enc_dims;
        // Encoder
        let mut skips: Vec<Vec<f32>> = Vec::with_capacity(ns);
        for i in 0..ns {
            let input = if i == 0 { &spec } else { &skips[i - 1] };
            let out = self.sd_block(i, input, freqs[i], t);
            trace.push((format!("sd{}", i + 1), vec![1, e[i + 1], freqs[i + 1], t]));
            skips.push(out);
        }
        drop(spec);
        // De-Mix
        let f3 = freqs[ns];
        let h = self.demix(&skips[ns - 1], f3, t, trace);
        // Skip K/V, shared by all slots
        let skipkv: Vec<Vec<f32>> = (0..ns).map(|i| self.skip_kv(i, &skips[i], e[i + 1], freqs[i + 1], t)).collect();
        drop(skips);
        // Decoder, one slot at a time (shared weights, slots folded into batch)
        let cb = cfg.bottleneck();
        let nt = f3 * t;
        let mut outs = Vec::with_capacity(cfg.k);
        for slot in 0..cfg.k {
            let mut x = self.latent_slot(&h, slot, nt);
            if slot == 0 {
                trace.push(("latents".into(), vec![1, cfg.k, cb, f3, t]));
            }
            let mut ch = cb;
            for i in (0..ns).rev() {
                self.fusion(i, slot, &mut x, ch, freqs[i + 1], t, &skipkv[i]);
                if i > 0 {
                    x = self.su(&format!("dec.up.{i}"), &x, ch, e[i], freqs[i], t, true);
                    if slot == 0 {
                        trace.push((format!("su{}", i + 1), vec![cfg.k, e[i], freqs[i], t]));
                    }
                } else {
                    x = self.su(&format!("dec.out.{slot}"), &x, ch, e[0], freqs[0], t, false);
                }
                ch = e[i];
            }
            outs.push(x);
        }
        trace.push(("su1".into(), vec![1, cfg.k, 4, stft::N_BINS_MODEL, t]));
        outs
    }

    // ---------------------------------------------------------------- encoder

    fn sd_block(&self, i: usize, x: &[f32], fin: usize, t: usize) -> Vec<f32> {
        let cin = self.cfg.enc_dims[i];
        let cout = self.cfg.enc_dims[i + 1];
        let bands = band_split(fin);
        let fout = sd_out_freq(fin);
        let mut cat = vec![0.0f32; cout * fout * t];
        let (mut f_in0, mut f_out0) = (0usize, 0usize);
        for b in 0..3 {
            let (k, s, pad) = (BAND_KERNELS[b], BAND_STRIDES[b], BAND_PADS[b]);
            let len = bands[b];
            let padded = len.div_ceil(s) * s;
            // band extraction with zero padding at the top edge
            let mut xb = vec![0.0f32; cin * padded * t];
            for c in 0..cin {
                let src = &x[(c * fin + f_in0) * t..(c * fin + f_in0 + len) * t];
                xb[c * padded * t..c * padded * t + len * t].copy_from_slice(src);
            }
            let pre = format!("enc.{i}.down.{b}");
            let (mut y, fo) = conv_freq(&xb, cin, padded, t, self.w(&format!("{pre}.weight")), self.w(&format!("{pre}.bias")), cout, k, s, pad);
            gelu_inplace(&mut y);
            // conv modules over time with frequency folded into the batch
            let mut yt = vec![0.0f32; fo * cout * t];
            yt.par_chunks_mut(cout * t).enumerate().for_each(|(f, seq)| {
                for c in 0..cout {
                    seq[c * t..(c + 1) * t].copy_from_slice(&y[(c * fo + f) * t..(c * fo + f + 1) * t]);
                }
                for j in 0..CONV_DEPTH[b] {
                    self.conv_module(&format!("enc.{i}.conv.{b}.{j}"), seq, cout, t);
                }
            });
            for c in 0..cout {
                for f in 0..fo {
                    let dst = (c * fout + f_out0 + f) * t;
                    cat[dst..dst + t].copy_from_slice(&yt[(f * cout + c) * t..(f * cout + c + 1) * t]);
                }
            }
            f_in0 += len;
            f_out0 += fo;
        }
        conv3x3(&cat, cout, fout, t, self.w(&format!("enc.{i}.mix.weight")), self.w(&format!("enc.{i}.mix.bias")))
    }

    /// Residual conv module on one [C, T] sequence (SPEC §5.2).
    fn conv_module(&self, pre: &str, x: &mut [f32], c: usize, t: usize) {
        let h = c / CONV_COMPRESS;
        let w = |n: &str| self.w(&format!("{pre}.{n}"));
        let mut a = x.to_vec();
        group_norm1(&mut a, c, t, w("norm1.weight"), w("norm1.bias"), GN_EPS);
        let mut p = vec![0.0f32; 2 * h * t];
        let b1 = w("pw1.bias");
        for r in 0..2 * h {
            p[r * t..(r + 1) * t].fill(b1[r]);
        }
        gemm(2 * h, c, t, 1.0, w("pw1.weight"), c, 1, &a, t, 1, 1.0, &mut p, t, 1);
        // GLU over channels: first half * sigmoid(second half)
        let mut g = vec![0.0f32; h * t];
        for i in 0..h * t {
            g[i] = p[i] * sigmoid(p[h * t + i]);
        }
        // depthwise conv over time, kernel 3, padding 1
        let (dw, db) = (w("dw.weight"), w("dw.bias"));
        let mut d = vec![0.0f32; h * t];
        for ch in 0..h {
            let (k0, k1, k2) = (dw[ch * 3], dw[ch * 3 + 1], dw[ch * 3 + 2]);
            let src = &g[ch * t..(ch + 1) * t];
            for tt in 0..t {
                let mut v = db[ch] + k1 * src[tt];
                if tt > 0 {
                    v += k0 * src[tt - 1];
                }
                if tt + 1 < t {
                    v += k2 * src[tt + 1];
                }
                d[ch * t + tt] = v;
            }
        }
        group_norm1(&mut d, h, t, w("norm2.weight"), w("norm2.bias"), GN_EPS);
        d.iter_mut().for_each(|v| *v = silu(*v));
        let mut y = vec![0.0f32; c * t];
        let b2 = w("pw2.bias");
        for r in 0..c {
            y[r * t..(r + 1) * t].fill(b2[r]);
        }
        gemm(c, h, t, 1.0, w("pw2.weight"), h, 1, &d, t, 1, 1.0, &mut y, t, 1);
        let sc = w("scale");
        for r in 0..c {
            for tt in 0..t {
                x[r * t + tt] += sc[r] * y[r * t + tt];
            }
        }
    }

    // ---------------------------------------------------------------- De-Mix

    fn demix(&self, b: &[f32], f3: usize, t: usize, trace: &mut Trace) -> Vec<f32> {
        let cfg = &self.cfg;
        let (k, c, cb) = (cfg.k, cfg.c, cfg.bottleneck());
        let nt = f3 * t;
        let x = transpose(b, cb, nt); // [nt, cb]
        let mut h = vec![0.0f32; k * nt * c]; // [K, F3, T, C]
        let (we, be) = (self.w("demix.expand.weight"), self.w("demix.expand.bias"));
        let (gm, bt, em) = (self.w("demix.film_gamma"), self.w("demix.film_beta"), self.w("demix.slot_emb"));
        const RB: usize = 256;
        for s0 in (0..nt).step_by(RB) {
            let rows = RB.min(nt - s0);
            let u = linear(&x[s0 * cb..(s0 + rows) * cb], rows, cb, we, be, k * c);
            for r in 0..rows {
                for kk in 0..k {
                    let dst = &mut h[(kk * nt + s0 + r) * c..(kk * nt + s0 + r + 1) * c];
                    let src = &u[r * k * c + kk * c..r * k * c + (kk + 1) * c];
                    for j in 0..c {
                        dst[j] = gm[kk * c + j] * src[j] + bt[kk * c + j] + em[kk * c + j];
                    }
                }
            }
        }
        drop(x);
        trace.push(("demix_streams".into(), vec![1, k, f3, t, c]));
        for n in 0..cfg.demix_blocks {
            self.demix_attn(n, true, &mut h, f3, t);
            self.demix_mlp(&format!("demix.blocks.{n}.time_mlp"), &mut h, nt);
            self.demix_attn(n, false, &mut h, f3, t);
            self.demix_mlp(&format!("demix.blocks.{n}.freq_mlp"), &mut h, nt);
        }
        h
    }

    /// Final shared LN + back-projection for one slot: latent `z_k` `[cb, F3*T]`
    /// (computed on demand per slot to avoid holding all K latents at once).
    fn latent_slot(&self, h: &[f32], kk: usize, nt: usize) -> Vec<f32> {
        let (c, cb) = (self.cfg.c, self.cfg.bottleneck());
        let (nw, nb) = (self.w("demix.norm.weight"), self.w("demix.norm.bias"));
        let (pw, pb) = (self.w("demix.proj.weight"), self.w("demix.proj.bias"));
        let hk = &h[kk * nt * c..(kk + 1) * nt * c];
        let mut xn = vec![0.0f32; nt * c];
        xn.par_chunks_mut(c).zip(hk.par_chunks(c)).for_each(|(d, s)| layer_norm_row(s, d, nw, nb, LN_EPS));
        let y = linear(&xn, nt, c, pw, pb, cb);
        transpose(&y, nt, cb)
    }

    /// Joint attention over the K streams along time (`time = true`) or frequency.
    fn demix_attn(&self, n: usize, time: bool, h: &mut [f32], f3: usize, t: usize) {
        let cfg = &self.cfg;
        let (k, c, heads, hd) = (cfg.k, cfg.c, cfg.heads, cfg.head_dim);
        let nt = f3 * t;
        let (groups, ls) = if time { (f3, t) } else { (t, f3) };
        let row = |kk: usize, g: usize, l: usize| if time { kk * nt + g * t + l } else { kk * nt + l * t + g };
        let pre = format!("demix.blocks.{n}.{}_attn", if time { "time" } else { "freq" });
        let (nw, nb) = (self.w(&format!("{pre}.norm.weight")), self.w(&format!("{pre}.norm.bias")));
        let (qw, qb) = (self.w(&format!("{pre}.qkv.weight")), self.w(&format!("{pre}.qkv.bias")));
        let (ow, ob) = (self.w(&format!("{pre}.out.weight")), self.w(&format!("{pre}.out.bias")));
        let rope = Rope::new(hd);
        let nseq = k * ls;
        let tab = rope.table(nseq);
        let block_diag = self.debug.demix_block_diagonal;
        const GB: usize = 8;
        for g0 in (0..groups).step_by(GB) {
            let g1 = (g0 + GB).min(groups);
            let hr: &[f32] = h;
            let outs: Vec<Vec<f32>> = (g0..g1)
                .into_par_iter()
                .map(|g| {
                    let mut xn = vec![0.0f32; nseq * c];
                    for kk in 0..k {
                        for l in 0..ls {
                            let r = row(kk, g, l);
                            let i = kk * ls + l;
                            layer_norm_row(
                                &hr[r * c..(r + 1) * c],
                                &mut xn[i * c..(i + 1) * c],
                                &nw[kk * c..(kk + 1) * c],
                                &nb[kk * c..(kk + 1) * c],
                                LN_EPS,
                            );
                        }
                    }
                    let mut qkv = linear_seq(&xn, nseq, c, qw, qb, 3 * c);
                    for kk in 0..k {
                        for l in 0..ls {
                            let i = kk * ls + l;
                            let rowv = &mut qkv[i * 3 * c..(i + 1) * 3 * c];
                            rope.apply_heads(&mut rowv[..c], heads, &tab, i, l);
                            rope.apply_heads(&mut rowv[c..2 * c], heads, &tab, i, l);
                        }
                    }
                    let mut o = vec![0.0f32; nseq * c];
                    if block_diag {
                        for kk in 0..k {
                            let q0 = kk * ls * 3 * c;
                            attention(&qkv[q0..], 3 * c, &qkv[q0 + c..], 3 * c, &qkv[q0 + 2 * c..], 3 * c, ls, ls, heads, hd, &mut o[kk * ls * c..]);
                        }
                    } else {
                        attention(&qkv, 3 * c, &qkv[c..], 3 * c, &qkv[2 * c..], 3 * c, nseq, nseq, heads, hd, &mut o);
                    }
                    linear_seq(&o, nseq, c, ow, ob, c)
                })
                .collect();
            for (gi, out) in outs.iter().enumerate() {
                let g = g0 + gi;
                for kk in 0..k {
                    for l in 0..ls {
                        let r = row(kk, g, l);
                        let i = kk * ls + l;
                        for j in 0..c {
                            h[r * c + j] += out[i * c + j];
                        }
                    }
                }
            }
        }
    }

    /// Pre-LN (per-slot affine) MLP with residual on every row of h.
    fn demix_mlp(&self, pre: &str, h: &mut [f32], nt: usize) {
        let c = self.cfg.c;
        let hid = self.cfg.demix_mlp;
        let (nw, nb) = (self.w(&format!("{pre}.norm.weight")), self.w(&format!("{pre}.norm.bias")));
        let (w1, b1) = (self.w(&format!("{pre}.fc1.weight")), self.w(&format!("{pre}.fc1.bias")));
        let (w2, b2) = (self.w(&format!("{pre}.fc2.weight")), self.w(&format!("{pre}.fc2.bias")));
        const RB: usize = 128;
        h.par_chunks_mut(RB * c).enumerate().for_each(|(ci, hc)| {
            let rows = hc.len() / c;
            let mut xn = vec![0.0f32; rows * c];
            for r in 0..rows {
                let kk = (ci * RB + r) / nt;
                layer_norm_row(&hc[r * c..(r + 1) * c], &mut xn[r * c..(r + 1) * c], &nw[kk * c..(kk + 1) * c], &nb[kk * c..(kk + 1) * c], LN_EPS);
            }
            let mut a = linear_seq(&xn, rows, c, w1, b1, hid);
            a.iter_mut().for_each(|v| *v = gelu(*v));
            let y = linear_seq(&a, rows, hid, w2, b2, c);
            for (d, s) in hc.iter_mut().zip(&y) {
                *d += s;
            }
        });
    }

    // ---------------------------------------------------------------- decoder

    /// Skip-side LN + K/V projection (+ RoPE on K at flat position T+t),
    /// shared by all slots: `[F, T, 2C]`.
    fn skip_kv(&self, i: usize, skip: &[f32], ch: usize, f: usize, t: usize) -> Vec<f32> {
        let pre = format!("dec.fusion.{i}");
        let (nw, nb) = (self.w(&format!("{pre}.skip_norm.weight")), self.w(&format!("{pre}.skip_norm.bias")));
        let (kw, kb) = (self.w(&format!("{pre}.skip_kv.weight")), self.w(&format!("{pre}.skip_kv.bias")));
        let hd = self.cfg.fusion_head_dim;
        let heads = ch / hd;
        let rope = Rope::new(hd);
        let tab = rope.table(2 * t);
        let zero = self.debug.zero_skips;
        let mut out = vec![0.0f32; f * t * 2 * ch];
        out.par_chunks_mut(t * 2 * ch).enumerate().for_each(|(fi, of)| {
            let mut s = vec![0.0f32; t * ch];
            if !zero {
                for c in 0..ch {
                    for tt in 0..t {
                        s[tt * ch + c] = skip[(c * f + fi) * t + tt];
                    }
                }
            }
            let mut sn = vec![0.0f32; t * ch];
            for tt in 0..t {
                layer_norm_row(&s[tt * ch..(tt + 1) * ch], &mut sn[tt * ch..(tt + 1) * ch], nw, nb, LN_EPS);
            }
            let mut kv = linear_seq(&sn, t, ch, kw, kb, 2 * ch);
            for tt in 0..t {
                rope.apply_heads(&mut kv[tt * 2 * ch..tt * 2 * ch + ch], heads, &tab, t + tt, tt);
            }
            of.copy_from_slice(&kv);
        });
        out
    }

    /// Fusion module (SPEC §7.1) on one slot's stream `x` `[C, F, T]`, in place.
    #[allow(clippy::too_many_arguments)]
    fn fusion(&self, i: usize, slot: usize, x: &mut [f32], ch: usize, f: usize, t: usize, skv: &[f32]) {
        let pre = format!("dec.fusion.{i}");
        let w = |n: &str| self.w(&format!("{pre}.{n}"));
        let gm = &w("film_gamma")[slot * ch..(slot + 1) * ch];
        let bt = &w("film_beta")[slot * ch..(slot + 1) * ch];
        let hd = self.cfg.fusion_head_dim;
        let heads = ch / hd;
        let hid = self.cfg.fusion_mlp_ratio * ch;
        let rope = Rope::new(hd);
        let tab = rope.table(2 * t);
        let xr: &[f32] = x;
        let outs: Vec<Vec<f32>> = (0..f)
            .into_par_iter()
            .map(|fi| {
                let mut xs = vec![0.0f32; t * ch];
                for c in 0..ch {
                    for tt in 0..t {
                        xs[tt * ch + c] = gm[c] * xr[(c * f + fi) * t + tt] + bt[c];
                    }
                }
                let mut xn = vec![0.0f32; t * ch];
                for tt in 0..t {
                    layer_norm_row(&xs[tt * ch..(tt + 1) * ch], &mut xn[tt * ch..(tt + 1) * ch], w("norm.weight"), w("norm.bias"), LN_EPS);
                }
                let mut qkv = linear_seq(&xn, t, ch, w("qkv.weight"), w("qkv.bias"), 3 * ch);
                let mut kcat = vec![0.0f32; 2 * t * ch];
                let mut vcat = vec![0.0f32; 2 * t * ch];
                let sk = &skv[fi * t * 2 * ch..(fi + 1) * t * 2 * ch];
                for tt in 0..t {
                    let r = &mut qkv[tt * 3 * ch..(tt + 1) * 3 * ch];
                    rope.apply_heads(&mut r[..ch], heads, &tab, tt, tt);
                    rope.apply_heads(&mut r[ch..2 * ch], heads, &tab, tt, tt);
                    kcat[tt * ch..(tt + 1) * ch].copy_from_slice(&r[ch..2 * ch]);
                    vcat[tt * ch..(tt + 1) * ch].copy_from_slice(&r[2 * ch..]);
                    kcat[(t + tt) * ch..(t + tt + 1) * ch].copy_from_slice(&sk[tt * 2 * ch..tt * 2 * ch + ch]);
                    vcat[(t + tt) * ch..(t + tt + 1) * ch].copy_from_slice(&sk[tt * 2 * ch + ch..(tt + 1) * 2 * ch]);
                }
                let mut o = vec![0.0f32; t * ch];
                attention(&qkv, 3 * ch, &kcat, ch, &vcat, ch, t, 2 * t, heads, hd, &mut o);
                let a = linear_seq(&o, t, ch, w("out.weight"), w("out.bias"), ch);
                for (d, s) in xs.iter_mut().zip(&a) {
                    *d += s;
                }
                for tt in 0..t {
                    layer_norm_row(&xs[tt * ch..(tt + 1) * ch], &mut xn[tt * ch..(tt + 1) * ch], w("mlp_norm.weight"), w("mlp_norm.bias"), LN_EPS);
                }
                let mut m = linear_seq(&xn, t, ch, w("fc1.weight"), w("fc1.bias"), hid);
                m.iter_mut().for_each(|v| *v = gelu(*v));
                let y = linear_seq(&m, t, hid, w("fc2.weight"), w("fc2.bias"), ch);
                for (d, s) in xs.iter_mut().zip(&y) {
                    *d += s;
                }
                xs
            })
            .collect();
        for (fi, xs) in outs.iter().enumerate() {
            for c in 0..ch {
                for tt in 0..t {
                    x[(c * f + fi) * t + tt] = xs[tt * ch + c];
                }
            }
        }
    }

    /// SU block: per-band frequency-only transposed convs, trimmed to the
    /// band lengths of the matching SD stage, concatenated. Optional GELU.
    #[allow(clippy::too_many_arguments)]
    fn su(&self, pre: &str, x: &[f32], cin: usize, cout: usize, fin: usize, t: usize, act: bool) -> Vec<f32> {
        let fsrc = sd_out_freq(fin);
        let bo = band_out(fin);
        let bt = band_split(fin);
        let mut out = vec![0.0f32; cout * fin * t];
        let (mut s0, mut d0) = (0usize, 0usize);
        for b in 0..3 {
            let (k, s, pad) = (BAND_KERNELS[b], BAND_STRIDES[b], BAND_PADS[b]);
            let nb = bo[b];
            let mut xb = vec![0.0f32; cin * nb * t];
            for c in 0..cin {
                xb[c * nb * t..(c + 1) * nb * t].copy_from_slice(&x[(c * fsrc + s0) * t..(c * fsrc + s0 + nb) * t]);
            }
            let w = self.w(&format!("{pre}.{b}.weight")); // [cin, cout, k, 1]
            let bias = self.w(&format!("{pre}.{b}.bias"));
            let mut y = vec![0.0f32; cout * k * nb * t];
            gemm_cols_par(cout * k, cin, nb * t, w, 0, 1, cout * k, &xb, 0.0, &mut y);
            let target = bt[b];
            out.par_chunks_mut(fin * t).enumerate().for_each(|(o, orow)| {
                for v in &mut orow[d0 * t..(d0 + target) * t] {
                    *v = bias[o];
                }
                for j in 0..k {
                    for fi in 0..nb {
                        let pos = (fi * s + j) as isize - pad as isize;
                        if pos < 0 || pos as usize >= target {
                            continue;
                        }
                        let dst = (d0 + pos as usize) * t;
                        let src = ((o * k + j) * nb + fi) * t;
                        for tt in 0..t {
                            orow[dst + tt] += y[src + tt];
                        }
                    }
                }
            });
            s0 += nb;
            d0 += target;
        }
        if act {
            gelu_inplace(&mut out);
        }
        out
    }
}

/// Frequency-only Conv2d(cin, cout, (k,1), stride (s,1), padding (pad,0)) with
/// bias on `[cin, fin, t]`. Returns `([cout, fo, t], fo)`.
#[allow(clippy::too_many_arguments)]
pub(crate) fn conv_freq(
    x: &[f32],
    cin: usize,
    fin: usize,
    t: usize,
    w: &[f32],
    b: &[f32],
    cout: usize,
    k: usize,
    s: usize,
    pad: usize,
) -> (Vec<f32>, usize) {
    let fo = (fin + 2 * pad - k) / s + 1;
    let mut col = vec![0.0f32; cin * k * fo * t];
    col.par_chunks_mut(k * fo * t).enumerate().for_each(|(c, cc)| {
        for j in 0..k {
            for f in 0..fo {
                let src = (f * s + j) as isize - pad as isize;
                if src < 0 || src as usize >= fin {
                    continue;
                }
                let src = src as usize;
                cc[(j * fo + f) * t..(j * fo + f + 1) * t].copy_from_slice(&x[(c * fin + src) * t..(c * fin + src + 1) * t]);
            }
        }
    });
    let mut out = vec![0.0f32; cout * fo * t];
    for o in 0..cout {
        out[o * fo * t..(o + 1) * fo * t].fill(b[o]);
    }
    gemm_cols_par(cout, cin * k, fo * t, w, 0, cin * k, 1, &col, 1.0, &mut out);
    (out, fo)
}

/// 3x3 Conv2d, padding 1, C->C with bias, on `[C, F, T]`.
pub(crate) fn conv3x3(x: &[f32], c: usize, f: usize, t: usize, w: &[f32], b: &[f32]) -> Vec<f32> {
    let mut out = vec![0.0f32; c * f * t];
    for o in 0..c {
        out[o * f * t..(o + 1) * f * t].fill(b[o]);
    }
    let mut xs = vec![0.0f32; c * f * t];
    for di in 0..3usize {
        for dj in 0..3usize {
            xs.par_chunks_mut(f * t).enumerate().for_each(|(ci, xc)| {
                for fi in 0..f {
                    let sf = fi as isize + di as isize - 1;
                    let row = &mut xc[fi * t..(fi + 1) * t];
                    if sf < 0 || sf as usize >= f {
                        row.fill(0.0);
                        continue;
                    }
                    let src = &x[(ci * f + sf as usize) * t..(ci * f + sf as usize + 1) * t];
                    for tt in 0..t {
                        let st = tt as isize + dj as isize - 1;
                        row[tt] = if st < 0 || st as usize >= t { 0.0 } else { src[st as usize] };
                    }
                }
            });
            gemm_cols_par(c, c, f * t, w, di * 3 + dj, c * 9, 9, &xs, 1.0, &mut out);
        }
    }
    out
}
