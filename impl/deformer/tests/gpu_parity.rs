//! GPU vs CPU parity on the S configuration (random init, seed 42, 4096-sample
//! chunk, T = 5 frames; every other dimension is the real S config).
//! Skips (passes with a message) when no GPU adapter can be opened.
//!
//! Tolerance: relative L2 error ||gpu - cpu|| / ||cpu|| <= 1e-3 over all 12
//! stems, and max |gpu - cpu| <= 1e-3 * max |cpu|.
#![cfg(feature = "gpu")]

use deformer::gpu::{Gpu, GpuDeFormer};
use deformer::model::SplitMix64;
use deformer::separator::ChunkModel;
use deformer::{Config, DeFormer, Variant};

const W: usize = 4096;
const TOL: f64 = 1e-3;

fn noise(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut r = SplitMix64::new(seed);
    (0..n).map(|_| ((r.uniform() * 2.0 - 1.0) as f32) * amp).collect()
}

fn errors(a: &[Vec<Vec<f32>>], b: &[Vec<Vec<f32>>]) -> (f64, f64) {
    let (mut num, mut den, mut maxd, mut maxr) = (0.0f64, 0.0f64, 0.0f64, 0.0f64);
    for (x, y) in a.iter().flatten().flatten().zip(b.iter().flatten().flatten()) {
        let d = (*x as f64 - *y as f64).abs();
        num += d * d;
        den += (*y as f64).powi(2);
        maxd = maxd.max(d);
        maxr = maxr.max((*y as f64).abs());
    }
    ((num / den).sqrt(), maxd / maxr)
}

#[test]
fn gpu_matches_cpu_s_variant() {
    let gpu = match Gpu::new() {
        Ok(g) => g,
        Err(e) => {
            eprintln!("SKIP gpu parity: {e}");
            return;
        }
    };
    let adapter = gpu.adapter.clone().unwrap();
    let cpu = DeFormer::random(Config::new(Variant::S).with_window(W), 42);
    let x = vec![noise(W, 1, 1.7), noise(W, 2, 1.7)];
    let want = cpu.forward_chunk(&x);
    let g = GpuDeFormer::new(cpu, gpu);
    let t0 = std::time::Instant::now();
    let got = g.forward_chunk(&x);
    let dt = t0.elapsed().as_secs_f64();
    assert_eq!(got.len(), 12);
    assert!(got.iter().flatten().flatten().all(|v| v.is_finite()));
    let (rel_l2, rel_max) = errors(&got, &want);
    eprintln!("gpu parity on {adapter}: rel L2 {rel_l2:.3e}, rel max {rel_max:.3e}, gpu forward {dt:.2} s");
    assert!(rel_l2 <= TOL, "relative L2 error {rel_l2:.3e} > {TOL}");
    assert!(rel_max <= TOL, "relative max error {rel_max:.3e} > {TOL}");
    // all-zero chunk short-circuits to exact zeros, like the CPU path
    let z = g.process_chunk(&[vec![0.0; W], vec![0.0; W]]);
    assert!(z.iter().flatten().flatten().all(|&v| v == 0.0));
}

#[test]
fn memory_estimate_runs_without_device() {
    let cfg = Config::new(Variant::S).with_window(W);
    let (resident, peak) = deformer::gpu::memory_estimate(&cfg);
    let params = deformer::config::param_count(&cfg) as u64;
    assert!(resident >= 4 * params);
    assert!(peak > 0);
}
