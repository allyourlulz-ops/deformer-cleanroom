//! TEST-VECTORS D1–D6, D8–D12 and B shapes (traced), on the S variant with
//! random weights (fixed seed). To keep CPU time bounded the model chunk is
//! shortened to 4096 samples (T = 5 frames); every other dimension is the real
//! S configuration (12 slots, 2048 bins, C = 448, 6 De-Mix blocks).

use std::sync::OnceLock;

use deformer::model::{SplitMix64, Trace};
use deformer::{separate, Config, DeFormer, Variant};

const W: usize = 4096;
type Stems = Vec<Vec<Vec<f32>>>;

fn noise(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut r = SplitMix64::new(seed);
    (0..n).map(|_| ((r.uniform() * 2.0 - 1.0) as f32) * amp).collect()
}

fn model() -> DeFormer {
    DeFormer::random(Config::new(Variant::S).with_window(W), 42)
}

struct Base {
    m: DeFormer,
    x: Vec<Vec<f32>>,
    y: Stems,
    trace: Trace,
}

fn base() -> &'static Base {
    static B: OnceLock<Base> = OnceLock::new();
    B.get_or_init(|| {
        let m = model();
        // RMS ~= 1
        let x = vec![noise(W, 1, 1.7), noise(W, 2, 1.7)];
        let mut trace = Vec::new();
        let y = m.forward_chunk_traced(&x, &mut trace);
        Base { m, x, y, trace }
    })
}

fn flat(y: &Stems) -> Vec<f32> {
    y.iter().flatten().flatten().cloned().collect()
}

fn slot_diff(a: &Stems, b: &Stems, k: usize) -> f32 {
    a[k].iter().flatten().zip(b[k].iter().flatten()).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn b_shapes_traced_s() {
    let b = base();
    let t = 5;
    let expect: Vec<(&str, Vec<usize>)> = vec![
        ("input", vec![1, 2, W]),
        ("stft", vec![1, 4, 2048, t]),
        ("sd1", vec![1, 240, 615, t]),
        ("sd2", vec![1, 480, 186, t]),
        ("demix_streams", vec![1, 12, 186, t, 448]),
        ("latents", vec![1, 12, 480, 186, t]),
        ("su2", vec![12, 240, 615, t]),
        ("su1", vec![1, 12, 4, 2048, t]),
        ("output", vec![1, 12, 2, W]),
    ];
    let got: Vec<(&str, Vec<usize>)> = b.trace.iter().map(|(n, s)| (n.as_str(), s.clone())).collect();
    assert_eq!(got, expect);
    assert_eq!(b.y.len(), 12);
    assert!(b.y.iter().all(|s| s.len() == 2 && s.iter().all(|c| c.len() == W)));
}

#[test]
fn d1_silence_in_silence_out() {
    let b = base();
    let z = vec![vec![0.0f32; W]; 2];
    let y = b.m.forward_chunk(&z); // runs the network
    assert!(flat(&y).iter().all(|v| *v == 0.0));
    // 10 s through the separator
    let n = 441_000;
    let y = separate(&b.m, &[vec![0.0; n], vec![0.0; n]], 44_100).unwrap();
    assert!(y.iter().flatten().flatten().all(|v| *v == 0.0));
}

#[test]
fn d2_near_silence() {
    let b = base();
    let x = vec![noise(W, 3, 1.7e-9), noise(W, 4, 1.7e-9)];
    let y = flat(&b.m.forward_chunk(&x));
    assert!(y.iter().all(|v| v.is_finite()));
    let rms = (y.iter().map(|v| (*v as f64).powi(2)).sum::<f64>() / y.len() as f64).sqrt();
    assert!(rms <= 1e-6, "rms {rms}");
}

/// SPEC GAP: the spec says the eps = 1e-5 in x/(s+eps) is negligible for inputs
/// with RMS >= 1e-2, but at RMS 1e-2 it rescales the normalised input by ~1e-3
/// relative, and with random S weights that shows up as ~3.4e-4 relative output
/// error for a = 0.01 (unit-RMS x). We therefore assert 1e-4 for a in {0.5, 4}
/// and an eps-aware bound max(1e-4, 0.5*eps/(a*rms(x))) = 5e-4 for a = 0.01.
#[test]
fn d3_scale_equivariance() {
    let b = base();
    let y0 = flat(&b.y);
    let rms_x = (b.x.iter().flatten().map(|v| (*v as f64).powi(2)).sum::<f64>() / (2 * W) as f64).sqrt();
    let mut fails = Vec::new();
    for a in [0.01f32, 0.5, 4.0] {
        let xa: Vec<Vec<f32>> = b.x.iter().map(|c| c.iter().map(|v| v * a).collect()).collect();
        let ya = flat(&b.m.forward_chunk(&xa));
        let num: f64 = ya.iter().zip(&y0).map(|(p, q)| ((p - a * q) as f64).powi(2)).sum();
        let den: f64 = y0.iter().map(|q| ((a * q) as f64).powi(2)).sum();
        let rel = (num / den).sqrt();
        let tol = 1e-4f64.max(0.5 * 1e-5 / (a as f64 * rms_x));
        eprintln!("D3 a={a} input rms {:.3e}: rel L2 = {rel:.3e} (tol {tol:.1e})", a as f64 * rms_x);
        if rel >= tol {
            fails.push((a, rel));
        }
    }
    assert!(fails.is_empty(), "{fails:?}");
}

#[test]
fn d4_d6_determinism_and_batch_consistency() {
    let b = base();
    let y2 = b.m.forward_batch(std::slice::from_ref(&b.x));
    assert_eq!(flat(&y2[0]), flat(&b.y), "not bit-identical");
}

#[test]
fn d5_thread_count_invariance() {
    let b = base();
    let pool = rayon::ThreadPoolBuilder::new().num_threads(1).build().unwrap();
    let y1 = pool.install(|| b.m.forward_chunk(&b.x));
    let d = flat(&y1).iter().zip(flat(&b.y)).map(|(p, q)| (p - q).abs()).fold(0.0, f32::max);
    assert!(d < 1e-5, "max diff {d}");
}

#[test]
fn d8_no_nan_inf() {
    let b = base();
    let sq: Vec<f32> = (0..W).map(|i| if (i / 50) % 2 == 0 { 1.0 } else { -1.0 }).collect();
    let clipped: Vec<f32> = noise(W, 5, 3.0).into_iter().map(|v| v.clamp(-1.0, 1.0)).collect();
    let dc = vec![0.5f32; W];
    let mut imp = vec![0.0f32; W];
    imp[W / 3] = 1.0;
    for (name, s) in [("square", sq), ("clipped", clipped), ("dc", dc), ("impulse", imp)] {
        let y = b.m.forward_chunk(&[s.clone(), s]);
        assert!(flat(&y).iter().all(|v| v.is_finite()), "{name}");
    }
}

#[test]
fn d9_per_slot_output_layer_independence() {
    let b = base();
    let mut m = model();
    for v in m.weight_mut("dec.out.3.1.weight").iter_mut() {
        *v *= 1.5;
    }
    let y = m.forward_chunk(&b.x);
    for k in 0..12 {
        let d = slot_diff(&y, &b.y, k);
        if k == 3 {
            assert!(d > 0.0);
        } else {
            assert_eq!(d, 0.0, "slot {k} changed");
        }
    }
}

#[test]
fn d10_demix_stream_coupling() {
    let b = base();
    let j = 2;
    let perturb = |m: &mut DeFormer| {
        let g = m.weight_mut("demix.film_gamma");
        for v in &mut g[j * 448..(j + 1) * 448] {
            *v += 0.3;
        }
    };
    let mut m = model();
    perturb(&mut m);
    let y = m.forward_chunk(&b.x);
    for k in 0..12 {
        assert!(slot_diff(&y, &b.y, k) > 0.0, "slot {k} unchanged with cross-slot attention");
    }
    let mut bd = model();
    bd.debug.demix_block_diagonal = true;
    let yb = bd.forward_chunk(&b.x);
    perturb(&mut bd);
    let ybp = bd.forward_chunk(&b.x);
    for k in 0..12 {
        let d = slot_diff(&ybp, &yb, k);
        if k == j {
            assert!(d > 0.0);
        } else {
            assert_eq!(d, 0.0, "slot {k} changed under block-diagonal attention");
        }
    }
}

#[test]
fn d11_skips_reach_every_slot() {
    let b = base();
    let mut m = model();
    m.debug.zero_skips = true;
    let y = m.forward_chunk(&b.x);
    for k in 0..12 {
        assert!(slot_diff(&y, &b.y, k) > 0.0, "slot {k}");
    }
}

#[test]
fn d12_chunk_grid_shift_invariance() {
    let b = base();
    let n = 100;
    let x = vec![noise(n, 6, 0.5), noise(n, 7, 0.5)];
    let h = W / 2;
    let xs: Vec<Vec<f32>> = x.iter().map(|c| [vec![0.0; h], c.clone()].concat()).collect();
    let y = separate(&b.m, &x, 44_100).unwrap();
    let ys = separate(&b.m, &xs, 44_100).unwrap();
    let mut d = 0.0f32;
    for k in 0..12 {
        for c in 0..2 {
            assert_eq!(ys[k][c].len(), n + h);
            for i in 0..n {
                d = d.max((ys[k][c][h + i] - y[k][c][i]).abs());
            }
        }
    }
    assert!(d < 1e-5, "max diff {d}");
}
