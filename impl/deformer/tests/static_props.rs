//! TEST-VECTORS sections A, B (analytic), C1–C5, E, plus weight-format round trip.

use deformer::config::*;
use deformer::model::SplitMix64;
use deformer::ops::Rope;
use deformer::stft::*;
use deformer::{DeFormer, Variant};

fn noise(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut r = SplitMix64::new(seed);
    (0..n).map(|_| ((r.uniform() * 2.0 - 1.0) as f32) * amp).collect()
}

// ---------------------------------------------------------------- A

#[test]
fn a1_stem_order() {
    assert_eq!(
        STEMS,
        ["drums", "bass", "vocals", "piano", "ac_guitar", "e_guitar", "wind", "pitched_perc", "keys", "sitar", "sfx", "strings"]
    );
    assert_eq!(Config::new(Variant::Paper).k, 12);
}

fn within(x: usize, target: f64, pct: f64) -> bool {
    ((x as f64 - target) / target).abs() * 100.0 <= pct
}

#[test]
fn a2_a3_a4_total_params() {
    let p = param_count(&Config::new(Variant::Paper));
    let m = param_count(&Config::new(Variant::M));
    let s = param_count(&Config::new(Variant::S));
    assert_eq!(p, 155_960_080);
    assert_eq!(m, 152_517_520);
    assert_eq!(s, 45_936_080);
    assert!(within(p, 155_789_552.0, 1.0));
    assert!(within(m, 152_500_000.0, 1.0));
    assert!(within(s, 46_000_000.0, 1.0));
}

#[test]
fn a2_instantiated_model_matches_inventory() {
    let m = DeFormer::random(Config::new(Variant::S), 3);
    assert_eq!(m.param_count(), 45_936_080);
}

#[test]
fn a5_a6_a7_a8_breakdown() {
    let cfg = Config::new(Variant::Paper);
    let c = |p: &str| param_count_prefix(&cfg, p);
    let su_last = c("dec.out.");
    assert_eq!(su_last, 265_104);
    assert_eq!(c("dec.out.0."), 22_092);
    let total = param_count(&cfg) as f64;
    let dec = c("dec.");
    assert!((su_last as f64 / total * 100.0 - 0.17).abs() <= 0.005);
    assert!((su_last as f64 / dec as f64 * 100.0 - 0.87).abs() <= 0.01);
    assert_eq!(c("enc."), 29_666_880);
    assert_eq!(c("demix."), 95_774_656);
    assert_eq!(dec, 30_518_544);
    assert_eq!(c("dec.fusion."), 17_003_280);
    assert_eq!(c("dec.up."), 13_250_160);
    // A8
    assert_eq!(c("enc.0."), 809_280);
    assert_eq!(c("enc.1."), 5_779_200);
    assert_eq!(c("enc.2."), 23_078_400);
    assert_eq!(c("dec.up.2."), 10_599_840);
    assert_eq!(c("dec.up.1."), 2_650_320);
    assert_eq!(c("dec.fusion.2."), 12_941_760);
    assert_eq!(c("dec.fusion.1."), 3_245_280);
    assert_eq!(c("dec.fusion.0."), 816_240);
    // SPEC §10.1 De-Mix rows
    assert_eq!(c("demix.expand."), 10_332_672);
    assert_eq!(c("demix.slot_emb") + c("demix.film_"), 32_256);
    assert_eq!(c("demix.blocks."), 84_546_816);
    assert_eq!(c("demix.norm.") + c("demix.proj."), 862_912);
    // SPEC §5.2 conv-module sizes
    assert_eq!(c("enc.0.conv.0.0."), 44_640);
    assert_eq!(c("enc.1.conv.0.0."), 175_680);
    assert_eq!(c("enc.2.conv.0.0."), 696_960);
}

#[test]
fn a9_per_slot_tensors_downstream_of_demix() {
    let cfg = Config::new(Variant::Paper);
    for p in param_specs(&cfg).iter().filter(|p| p.name.starts_with("dec.")) {
        let per_slot = p.name.starts_with("dec.out.") || p.name.contains(".film_");
        if p.name.contains(".film_") {
            assert_eq!(p.shape[0], 12, "{}", p.name);
        }
        if !per_slot {
            // single shared copy: no slot dimension, no slot index in the name
            assert_ne!(p.shape[0], 12, "{} looks per-slot", p.name);
            assert!(!p.name.starts_with("dec.out."));
        }
    }
    let n_out = param_specs(&cfg).iter().filter(|p| p.name.starts_with("dec.out.")).count();
    assert_eq!(n_out, 12 * 3 * 2);
}

// ---------------------------------------------------------------- B (analytic)

#[test]
fn b_shapes_paper_and_s() {
    let p = Config::new(Variant::Paper);
    assert_eq!(n_frames(176_400), 173);
    assert_eq!(p.freqs(), vec![2048, 615, 186, 57]);
    assert_eq!(band_split(2048), [358, 803, 887]);
    assert_eq!(band_split(615), [108, 241, 266]);
    assert_eq!(band_split(186), [33, 73, 80]);
    // B6: attention lengths
    assert_eq!(p.k * 173, 2076);
    assert_eq!(p.k * 57, 684);
    // B11
    let s = Config::new(Variant::S);
    assert_eq!(s.freqs(), vec![2048, 615, 186]);
    assert_eq!(s.bottleneck(), 480);
    assert_eq!(s.c, 448);
    assert_eq!(s.k * 186, 2232);
    // B12
    assert_eq!(2 * 173, 346);
}

// ---------------------------------------------------------------- C1–C5

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn c1_stft_roundtrip_with_nyquist() {
    let x = noise(176_400, 1, 1.0);
    let y = istft_complex(&stft_complex(&x), x.len());
    let e = max_abs(&x, &y);
    assert!(e < 1e-5, "max err {e}");
}

#[test]
fn c2_roundtrip_nyquist_dropped() {
    // band-limited noise (< 20 kHz) through the model's drop/re-insert path
    let n = 176_400;
    let bl = lowpass(&noise(n, 2, 1.0), 20_000.0);
    let x = vec![bl.clone(), lowpass(&noise(n, 3, 1.0), 20_000.0)];
    let (spec, t) = stft_model(&x);
    let y = istft_model(&spec, t, n);
    // SPEC GAP (documented in README): reflect padding at the two signal ends is
    // not band-limited, so within n_fft/2 samples of each end the Nyquist bin
    // carries energy and the error reaches ~3e-4. The 1e-4 bound is asserted on
    // the span that is not influenced by the padding.
    let m = N_FFT / 2;
    let ei = max_abs(&x[0][m..n - m], &y[0][m..n - m]).max(max_abs(&x[1][m..n - m], &y[1][m..n - m]));
    let e = max_abs(&x[0], &y[0]).max(max_abs(&x[1], &y[1]));
    eprintln!("C2 band-limited: interior max err {ei}, incl. edges {e}");
    assert!(ei < 1e-4, "interior max err {ei}");
    // white noise: error energy <= Nyquist-bin energy
    let w = noise(n, 4, 1.0);
    let fr = stft_complex(&w);
    let nyq: f64 = fr.iter().map(|f| f[N_BINS - 1].norm_sqr() as f64).sum();
    let (spec, t) = stft_model(&[w.clone(), w.clone()]);
    let y = istft_model(&spec, t, n);
    let err: f64 = w.iter().zip(&y[0]).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
    assert!(err <= nyq * 1.0001, "err {err} nyq {nyq}");
}

/// FFT brick-wall low-pass (test helper).
pub fn lowpass(x: &[f32], cutoff: f64) -> Vec<f32> {
    use realfft::RealFftPlanner;
    let n = x.len();
    let mut p = RealFftPlanner::<f32>::new();
    let f = p.plan_fft_forward(n);
    let i = p.plan_fft_inverse(n);
    let mut buf = x.to_vec();
    let mut s = f.make_output_vec();
    f.process(&mut buf, &mut s).unwrap();
    let nb = s.len();
    for (k, v) in s.iter_mut().enumerate() {
        if k as f64 * 44_100.0 / n as f64 > cutoff || k == nb - 1 {
            *v = realfft::num_complex::Complex32::new(0.0, 0.0);
        }
    }
    s[0].im = 0.0;
    let mut out = i.make_output_vec();
    i.process(&mut s, &mut out).unwrap();
    out.iter().map(|v| v / n as f32).collect()
}

#[test]
fn c3_parseval_per_frame() {
    // Identity (documented in stft.rs): sum_k c_k |X_k|^2 = sum_n (w[n] x_frame[n])^2.
    let x = noise(20_000, 5, 1.0);
    let fr = stft_complex(&x);
    let padded = reflect_pad(&x, N_FFT / 2);
    let w = hann_periodic(N_FFT);
    let (mut lhs, mut rhs) = (0.0f64, 0.0f64);
    for (t, f) in fr.iter().enumerate() {
        for (k, v) in f.iter().enumerate() {
            let c = if k == 0 || k == N_BINS - 1 { 1.0 } else { 2.0 };
            lhs += c * v.norm_sqr() as f64;
        }
        for n in 0..N_FFT {
            rhs += ((w[n] * padded[t * HOP + n]) as f64).powi(2);
        }
    }
    assert!(((lhs - rhs) / rhs).abs() < 1e-4, "{lhs} vs {rhs}");
}

#[test]
fn c4_band_split_trim_inverse() {
    for f in [2048usize, 615, 186] {
        let x: Vec<usize> = (0..f).collect();
        let b = band_split(f);
        let mut out = Vec::new();
        let mut s0 = 0;
        for i in 0..3 {
            let s = BAND_STRIDES[i];
            let len = b[i];
            let padded = len.div_ceil(s) * s;
            let mut band: Vec<Option<usize>> = (0..padded).map(|j| if j < len { Some(x[s0 + j]) } else { None }).collect();
            // identity strided conv folds s bins into channels; identity transposed conv unfolds them
            let folded: Vec<Vec<Option<usize>>> = band.chunks(s).map(|c| c.to_vec()).collect();
            assert_eq!(folded.len(), band_out(f)[i]);
            band = folded.into_iter().flatten().collect();
            band.truncate(len);
            out.extend(band.into_iter().map(|v| v.unwrap()));
            s0 += len;
        }
        assert_eq!(out, x);
    }
}

#[test]
fn c5_hann_cola() {
    let l = 176_400;
    let h = l / 2;
    let w = hann_periodic(l);
    for n in 0..h {
        let s = w[n] + w[n + h];
        assert!((s - 1.0).abs() < 1e-6, "n={n} sum={s}");
    }
}

// ---------------------------------------------------------------- E (FIS-RoPE)

fn dot(a: &[f32], b: &[f32]) -> f32 {
    a.iter().zip(b).map(|(x, y)| x * y).sum()
}

#[test]
fn e1_per_sequence_half_depends_only_on_seq_offset() {
    let d = 64;
    let rope = Rope::new(d);
    let tab = rope.table(4096);
    let q0 = noise(d, 10, 1.0);
    let k0 = noise(d, 11, 1.0);
    let rot = |v: &[f32], f: usize, s: usize| {
        let mut v = v.to_vec();
        rope.apply(&mut v, &tab, f, s);
        v
    };
    // same per-sequence offset (3), very different flat positions
    let (q1, k1) = (rot(&q0, 5, 8), rot(&k0, 1000, 5));
    let (q2, k2) = (rot(&q0, 2000, 40), rot(&k0, 17, 37));
    let h = d / 2;
    assert!((dot(&q1[h..], &k1[h..]) - dot(&q2[h..], &k2[h..])).abs() < 1e-4);
    // flat half does differ
    assert!((dot(&q1[..h], &k1[..h]) - dot(&q2[..h], &k2[..h])).abs() > 1e-3);
    // same instant in two sequences: identical per-sequence-half rotation
    let (a, b) = (rot(&q0, 3, 3), rot(&q0, 3 + 173, 3));
    assert_eq!(&a[h..], &b[h..]);
    assert_ne!(&a[..h], &b[..h]);
}

#[test]
fn e2_flat_shift_invariance() {
    let d = 60;
    let rope = Rope::new(d);
    let tab = rope.table(5000);
    let q0 = noise(d, 12, 1.0);
    let k0 = noise(d, 13, 1.0);
    for shift in [1usize, 57, 1000] {
        let mut q = q0.clone();
        let mut k = k0.clone();
        rope.apply(&mut q, &tab, 10, 4);
        rope.apply(&mut k, &tab, 300, 9);
        let mut qs = q0.clone();
        let mut ks = k0.clone();
        rope.apply(&mut qs, &tab, 10 + shift, 4);
        rope.apply(&mut ks, &tab, 300 + shift, 9);
        assert!((dot(&q, &k) - dot(&qs, &ks)).abs() < 1e-5);
    }
}

#[test]
fn e3_single_sequence_is_standard_rope() {
    let d = 64;
    let rope = Rope::new(d);
    let tab = rope.table(500);
    let v0 = noise(d, 14, 1.0);
    let pos = 123usize;
    let mut v = v0.clone();
    rope.apply(&mut v, &tab, pos, pos);
    // reference: standard interleaved RoPE of dim d/2 on each half, same position
    let h = d / 2;
    let mut r = v0.clone();
    for half in 0..2 {
        for i in 0..h / 2 {
            let th = (pos as f64) * 10000f64.powf(-(2.0 * i as f64) / h as f64);
            let (a, b) = (v0[half * h + 2 * i] as f64, v0[half * h + 2 * i + 1] as f64);
            r[half * h + 2 * i] = (a * th.cos() - b * th.sin()) as f32;
            r[half * h + 2 * i + 1] = (a * th.sin() + b * th.cos()) as f32;
        }
    }
    assert!(max_abs(&v, &r) < 1e-5);
    assert_eq!(&v[..h].len(), &v[h..].len());
}

// ---------------------------------------------------------------- weights format

#[test]
fn weights_save_load_roundtrip() {
    let m = DeFormer::random(Config::new(Variant::S), 99);
    let bytes = m.to_safetensors_bytes();
    let m2 = DeFormer::from_safetensors_bytes(&bytes, None).unwrap();
    assert_eq!(m2.cfg.variant, Variant::S);
    assert_eq!(m.weights, m2.weights);
    assert!(DeFormer::from_safetensors_bytes(&bytes, Some(Variant::M)).is_err());
    // init stds from the spec
    let e = &m.weights["demix.slot_emb"].data;
    let sd = (e.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / e.len() as f64).sqrt();
    assert!((sd - 0.02).abs() < 0.002, "slot emb std {sd}");
    let g = &m.weights["demix.film_gamma"].data;
    let mean = g.iter().map(|v| *v as f64).sum::<f64>() / g.len() as f64;
    let sdg = (g.iter().map(|v| (*v as f64 - mean).powi(2)).sum::<f64>() / g.len() as f64).sqrt();
    assert!((mean - 1.0).abs() < 0.05 && (sdg - 0.5).abs() < 0.05, "film gamma {mean} {sdg}");
}

#[test]
fn random_init_is_deterministic() {
    let a = DeFormer::random(Config::new(Variant::S), 7);
    let b = DeFormer::random(Config::new(Variant::S), 7);
    assert_eq!(a.weights, b.weights);
}
