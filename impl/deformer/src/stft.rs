//! STFT / iSTFT front end (SPEC §4.1).
//!
//! n_fft = 4096, hop = 1024, periodic Hann, centre = true with reflect padding
//! of n_fft/2, forward scaled by 1/sqrt(n_fft). The inverse uses overlap-add of
//! `w * irfft(X)/sqrt(n_fft)` divided by the window-square sum, so that
//! `istft(stft(x)) == x` (up to float error).
//!
//! Parseval identity used by test C3 (documented here, asserted in tests):
//! for every frame, `sum_k c_k |X_k|^2 = sum_n (w[n] * frame[n])^2` where
//! c_k = 1 for DC and Nyquist and 2 otherwise (one-sided spectrum).

use realfft::num_complex::Complex32;
use realfft::RealFftPlanner;
use rayon::prelude::*;

pub const N_FFT: usize = 4096;
pub const HOP: usize = 1024;
pub const N_BINS: usize = N_FFT / 2 + 1; // 2049
pub const N_BINS_MODEL: usize = N_FFT / 2; // 2048, Nyquist dropped

/// Periodic Hann window of length n: w[i] = 0.5 - 0.5 cos(2 pi i / n).
pub fn hann_periodic(n: usize) -> Vec<f32> {
    (0..n)
        .map(|i| (0.5 - 0.5 * (2.0 * std::f64::consts::PI * i as f64 / n as f64).cos()) as f32)
        .collect()
}

/// Number of frames for a signal of `len` samples (centre = true).
pub fn n_frames(len: usize) -> usize {
    len / HOP + 1
}

pub fn reflect_pad(x: &[f32], pad: usize) -> Vec<f32> {
    let n = x.len();
    assert!(n > pad, "signal of {n} samples too short for reflect padding of {pad}");
    let mut out = Vec::with_capacity(n + 2 * pad);
    for i in (1..=pad).rev() {
        out.push(x[i]);
    }
    out.extend_from_slice(x);
    for i in 0..pad {
        out.push(x[n - 2 - i]);
    }
    out
}

/// One-sided complex STFT of a mono signal: `[n_frames][2049]`.
pub fn stft_complex(x: &[f32]) -> Vec<Vec<Complex32>> {
    let padded = reflect_pad(x, N_FFT / 2);
    let t = n_frames(x.len());
    let win = hann_periodic(N_FFT);
    let scale = 1.0 / (N_FFT as f32).sqrt();
    let mut planner = RealFftPlanner::<f32>::new();
    let fft = planner.plan_fft_forward(N_FFT);
    (0..t)
        .into_par_iter()
        .map(|f| {
            let mut buf: Vec<f32> = (0..N_FFT).map(|i| padded[f * HOP + i] * win[i]).collect();
            let mut spec = fft.make_output_vec();
            fft.process(&mut buf, &mut spec).expect("fft");
            for v in spec.iter_mut() {
                *v *= scale;
            }
            spec
        })
        .collect()
}

/// Inverse of [`stft_complex`] with fixed output length.
pub fn istft_complex(frames: &[Vec<Complex32>], len: usize) -> Vec<f32> {
    let t = frames.len();
    let win = hann_periodic(N_FFT);
    let scale = 1.0 / (N_FFT as f32).sqrt();
    let mut planner = RealFftPlanner::<f32>::new();
    let ifft = planner.plan_fft_inverse(N_FFT);
    let time: Vec<Vec<f32>> = frames
        .par_iter()
        .map(|fr| {
            let mut s = fr.clone();
            // imaginary parts of DC and Nyquist are ignored (real signal)
            s[0].im = 0.0;
            s[N_BINS - 1].im = 0.0;
            let mut out = ifft.make_output_vec();
            ifft.process(&mut s, &mut out).expect("ifft");
            out.iter().zip(&win).map(|(v, w)| v * scale * w).collect()
        })
        .collect();
    let total = (t - 1) * HOP + N_FFT;
    let mut y = vec![0.0f32; total];
    let mut ws = vec![0.0f32; total];
    for (f, fr) in time.iter().enumerate() {
        for i in 0..N_FFT {
            y[f * HOP + i] += fr[i];
            ws[f * HOP + i] += win[i] * win[i];
        }
    }
    let off = N_FFT / 2;
    (0..len)
        .map(|i| {
            let j = i + off;
            if j < total && ws[j] > 1e-10 {
                y[j] / ws[j]
            } else {
                0.0
            }
        })
        .collect()
}

/// Stereo waveform `[2][len]` -> model spectrogram `[4, 2048, T]` (channel-first,
/// channels `[L.re, L.im, R.re, R.im]`, Nyquist dropped).
pub fn stft_model(x: &[Vec<f32>]) -> (Vec<f32>, usize) {
    assert_eq!(x.len(), 2);
    let t = n_frames(x[0].len());
    let mut out = vec![0.0f32; 4 * N_BINS_MODEL * t];
    for (ch, sig) in x.iter().enumerate() {
        let fr = stft_complex(sig);
        for (ti, frame) in fr.iter().enumerate() {
            for f in 0..N_BINS_MODEL {
                out[((2 * ch) * N_BINS_MODEL + f) * t + ti] = frame[f].re;
                out[((2 * ch + 1) * N_BINS_MODEL + f) * t + ti] = frame[f].im;
            }
        }
    }
    (out, t)
}

/// Model spectrogram `[4, 2048, T]` -> stereo waveform `[2][len]`; Nyquist re-inserted as 0.
pub fn istft_model(spec: &[f32], t: usize, len: usize) -> Vec<Vec<f32>> {
    (0..2)
        .map(|ch| {
            let frames: Vec<Vec<Complex32>> = (0..t)
                .map(|ti| {
                    let mut fr = vec![Complex32::new(0.0, 0.0); N_BINS];
                    for (f, v) in fr.iter_mut().enumerate().take(N_BINS_MODEL) {
                        *v = Complex32::new(
                            spec[((2 * ch) * N_BINS_MODEL + f) * t + ti],
                            spec[((2 * ch + 1) * N_BINS_MODEL + f) * t + ti],
                        );
                    }
                    fr
                })
                .collect();
            istft_complex(&frames, len)
        })
        .collect()
}
