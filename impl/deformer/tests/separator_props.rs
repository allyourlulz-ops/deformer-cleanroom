//! TEST-VECTORS C6–C10, D7 and D14 using stand-in chunk models (no network).

use deformer::model::SplitMix64;
use deformer::separator::*;
use deformer::config::WINDOW;

fn noise(n: usize, seed: u64, amp: f32) -> Vec<f32> {
    let mut r = SplitMix64::new(seed);
    (0..n).map(|_| ((r.uniform() * 2.0 - 1.0) as f32) * amp).collect()
}

/// stem 0 = input chunk, other stems 0.
struct Identity(usize);
impl ChunkModel for Identity {
    fn num_stems(&self) -> usize {
        12
    }
    fn window(&self) -> usize {
        self.0
    }
    fn process_chunk(&self, x: &[Vec<f32>]) -> Vec<Vec<Vec<f32>>> {
        let mut out = vec![vec![vec![0.0; x[0].len()]; 2]; 12];
        out[0] = x.to_vec();
        out
    }
}

/// each stem = chunk / 12.
struct MixOverK;
impl ChunkModel for MixOverK {
    fn num_stems(&self) -> usize {
        12
    }
    fn window(&self) -> usize {
        WINDOW
    }
    fn process_chunk(&self, x: &[Vec<f32>]) -> Vec<Vec<Vec<f32>>> {
        let s: Vec<Vec<f32>> = x.iter().map(|c| c.iter().map(|v| v / 12.0).collect()).collect();
        vec![s; 12]
    }
}

fn max_abs(a: &[f32], b: &[f32]) -> f32 {
    assert_eq!(a.len(), b.len());
    a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
}

#[test]
fn c6_identity_overlap_add() {
    for secs in [4.0f64, 10.0, 60.3, 1.0] {
        let n = (secs * 44_100.0).round() as usize;
        let x = vec![noise(n, 1, 0.5), noise(n, 2, 0.5)];
        let y = separate(&Identity(WINDOW), &x, 44_100).unwrap();
        assert_eq!(y.len(), 12);
        for c in 0..2 {
            assert_eq!(y[0][c].len(), n);
            let e = max_abs(&y[0][c], &x[c]);
            assert!(e < 1e-6, "{secs}s ch{c} err {e}");
            for stem in &y[1..] {
                assert!(stem[c].iter().all(|v| *v == 0.0));
            }
        }
    }
}

#[test]
fn c7_mixture_over_k_sums_to_input() {
    let n = 441_000;
    let x = vec![noise(n, 3, 0.8), noise(n, 4, 0.8)];
    let y = separate(&MixOverK, &x, 44_100).unwrap();
    for c in 0..2 {
        let sum: Vec<f32> = (0..n).map(|i| y.iter().map(|s| s[c][i]).sum()).collect();
        assert!(max_abs(&sum, &x[c]) < 1e-5);
    }
}

fn lowpass(x: &[f32], sr: f64, cutoff: f64) -> Vec<f32> {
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
        if k as f64 * sr / n as f64 > cutoff || k == nb - 1 {
            *v = realfft::num_complex::Complex32::new(0.0, 0.0);
        }
    }
    s[0].im = 0.0;
    let mut out = i.make_output_vec();
    i.process(&mut s, &mut out).unwrap();
    out.iter().map(|v| v / n as f32).collect()
}

#[test]
fn c8_resampling_path_48k() {
    let n = 48_000 * 3;
    // A hard start/stop is not band-limited, so the noise gets 2048-sample
    // raised-cosine fades at both ends (without them the edge transients alone
    // limit the whole-signal SNR to ~57 dB while the interior is ~120 dB).
    let fade = |mut v: Vec<f32>| {
        let m = 2048;
        let len = v.len();
        for i in 0..m {
            let g = (0.5 - 0.5 * (std::f64::consts::PI * i as f64 / m as f64).cos()) as f32;
            v[i] *= g;
            v[len - 1 - i] *= g;
        }
        v
    };
    let x = vec![fade(lowpass(&noise(n, 5, 0.5), 48_000.0, 18_000.0)), fade(lowpass(&noise(n, 6, 0.5), 48_000.0, 18_000.0))];
    let y = separate(&Identity(WINDOW), &x, 48_000).unwrap();
    for c in 0..2 {
        assert_eq!(y[0][c].len(), n);
        let sig: f64 = x[c].iter().map(|v| (*v as f64).powi(2)).sum();
        let err: f64 = x[c].iter().zip(&y[0][c]).map(|(a, b)| ((a - b) as f64).powi(2)).sum();
        let snr = 10.0 * (sig / err).log10();
        let e2: Vec<f64> = x[c].iter().zip(&y[0][c]).map(|(a, b)| ((a - b) as f64).powi(2)).collect();
        let m = 2000;
        let inner: f64 = e2[m..n - m].iter().sum();
        let sig_i: f64 = x[c][m..n - m].iter().map(|v| (*v as f64).powi(2)).sum();
        eprintln!("C8 ch{c}: SNR {snr:.1} dB, interior SNR {:.1} dB", 10.0 * (sig_i / inner).log10());
        assert!(snr > 60.0, "SNR {snr:.1} dB");
    }
}

#[test]
fn c9_mono_path() {
    let n = 100_000;
    let x = vec![noise(n, 7, 0.5)];
    let y = separate(&Identity(WINDOW), &x, 44_100).unwrap();
    assert_eq!(y.len(), 12);
    assert_eq!(y[0].len(), 1);
    assert!(max_abs(&y[0][0], &x[0]) < 1e-6);
}

#[test]
fn c10_more_than_two_channels() {
    let x = vec![vec![0.0f32; 1000]; 3];
    assert_eq!(separate(&Identity(WINDOW), &x, 44_100).unwrap_err(), SeparateError::UnsupportedChannelCount(3));
}

#[test]
fn d7_length_preservation() {
    for n in [1usize, 4095, 176_399, 176_400, 176_401, 441_000, 2_646_000] {
        let x = vec![noise(n, 8, 0.3), noise(n, 9, 0.3)];
        let y = separate(&Identity(WINDOW), &x, 44_100).unwrap();
        for s in &y {
            for c in s {
                assert_eq!(c.len(), n);
            }
        }
    }
}

#[test]
fn d14_four_stem_fold() {
    let n = 1000;
    let stems: Vec<Vec<Vec<f32>>> = (0..12).map(|k| vec![noise(n, 100 + k, 0.3), noise(n, 200 + k, 0.3)]).collect();
    let f = fold4(&stems);
    assert_eq!(FOLD4_NAMES, ["drums", "bass", "vocals", "other"]);
    for c in 0..2 {
        for i in 0..n {
            let other: f32 = (3..12).map(|k| stems[k][c][i]).sum();
            assert!((f[3][c][i] - other).abs() < 1e-6);
            let s12: f32 = stems.iter().map(|s| s[c][i]).sum();
            let s4: f32 = f.iter().map(|s| s[c][i]).sum();
            assert!((s12 - s4).abs() < 1e-6);
        }
    }
}
