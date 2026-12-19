//! Small CPU numeric kernels (f32). All parallel splits use fixed block sizes,
//! so results are bit-identical regardless of the rayon thread count.

use rayon::prelude::*;

/// Raw pointer wrapper for disjoint parallel writes.
#[derive(Clone, Copy)]
pub(crate) struct SendPtr(*mut f32);
unsafe impl Send for SendPtr {}
unsafe impl Sync for SendPtr {}
impl SendPtr {
    pub(crate) fn new(p: *mut f32) -> Self {
        SendPtr(p)
    }
    #[inline]
    pub(crate) fn get(self) -> *mut f32 {
        self.0
    }
}

/// C = alpha * A·B + beta * C with arbitrary strides (single-threaded).
///
/// The caller guarantees that every addressed element lies inside the slices.
#[allow(clippy::too_many_arguments)]
#[inline]
pub fn gemm(
    m: usize,
    k: usize,
    n: usize,
    alpha: f32,
    a: &[f32],
    rsa: usize,
    csa: usize,
    b: &[f32],
    rsb: usize,
    csb: usize,
    beta: f32,
    c: &mut [f32],
    rsc: usize,
    csc: usize,
) {
    if m == 0 || n == 0 {
        return;
    }
    unsafe {
        matrixmultiply::sgemm(
            m,
            k,
            n,
            alpha,
            a.as_ptr(),
            rsa as isize,
            csa as isize,
            b.as_ptr(),
            rsb as isize,
            csb as isize,
            beta,
            c.as_mut_ptr(),
            rsc as isize,
            csc as isize,
        );
    }
}

const COL_BLOCK: usize = 512;

/// C[m,n] (row-major, contiguous) = A·B + beta*C where B is row-major [k,n]
/// contiguous. Parallel over fixed column blocks.
#[allow(clippy::too_many_arguments)]
pub fn gemm_cols_par(
    m: usize,
    k: usize,
    n: usize,
    a: &[f32],
    a_off: usize,
    rsa: usize,
    csa: usize,
    b: &[f32],
    beta: f32,
    c: &mut [f32],
) {
    assert!(c.len() >= m * n && b.len() >= k * n);
    let nb = n.div_ceil(COL_BLOCK);
    let cp = SendPtr::new(c.as_mut_ptr());
    let a = &a[a_off..];
    (0..nb).into_par_iter().for_each(|j| {
        let j0 = j * COL_BLOCK;
        let w = COL_BLOCK.min(n - j0);
        unsafe {
            matrixmultiply::sgemm(
                m,
                k,
                w,
                1.0,
                a.as_ptr(),
                rsa as isize,
                csa as isize,
                b.as_ptr().add(j0),
                n as isize,
                1,
                beta,
                cp.get().add(j0),
                n as isize,
                1,
            );
        }
    });
}

const ROW_BLOCK: usize = 128;

/// y[n,dout] = x[n,din] · W^T + b, with W stored [dout, din] (PyTorch Linear layout).
pub fn linear(x: &[f32], n: usize, din: usize, w: &[f32], b: &[f32], dout: usize) -> Vec<f32> {
    debug_assert_eq!(x.len(), n * din);
    debug_assert_eq!(w.len(), dout * din);
    let mut y = vec![0.0f32; n * dout];
    if n == 0 {
        return y;
    }
    y.par_chunks_mut(ROW_BLOCK * dout).enumerate().for_each(|(i, yc)| {
        let rows = yc.len() / dout;
        for r in 0..rows {
            yc[r * dout..(r + 1) * dout].copy_from_slice(b);
        }
        let x0 = i * ROW_BLOCK * din;
        gemm(rows, din, dout, 1.0, &x[x0..x0 + rows * din], din, 1, w, 1, din, 1.0, yc, dout, 1);
    });
    y
}

/// LayerNorm of one row into dst.
#[inline]
pub fn layer_norm_row(src: &[f32], dst: &mut [f32], w: &[f32], b: &[f32], eps: f32) {
    let c = src.len();
    let mean = src.iter().sum::<f32>() / c as f32;
    let var = src.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / c as f32;
    let inv = 1.0 / (var + eps).sqrt();
    for i in 0..c {
        dst[i] = (src[i] - mean) * inv * w[i] + b[i];
    }
}

/// GroupNorm(1, C) over a [C, T] block, per-channel affine, in place.
pub fn group_norm1(x: &mut [f32], c: usize, t: usize, w: &[f32], b: &[f32], eps: f32) {
    let n = (c * t) as f32;
    let mean = x.iter().sum::<f32>() / n;
    let var = x.iter().map(|v| (v - mean) * (v - mean)).sum::<f32>() / n;
    let inv = 1.0 / (var + eps).sqrt();
    for ch in 0..c {
        let (g, bb) = (w[ch] * inv, b[ch]);
        for v in &mut x[ch * t..(ch + 1) * t] {
            *v = (*v - mean) * g + bb;
        }
    }
}

/// erf, Abramowitz & Stegun 7.1.26 evaluated in f64 (|error| <= 1.5e-7).
#[inline]
pub fn erf(x: f64) -> f64 {
    let s = if x < 0.0 { -1.0 } else { 1.0 };
    let x = x.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * x);
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t
            + 0.254_829_592)
            * t
            * (-x * x).exp();
    s * y
}

/// Exact-form (erf) GELU.
#[inline]
pub fn gelu(x: f32) -> f32 {
    let xd = x as f64;
    (0.5 * xd * (1.0 + erf(xd / std::f64::consts::SQRT_2))) as f32
}

pub fn gelu_inplace(x: &mut [f32]) {
    x.par_chunks_mut(1 << 14).for_each(|c| c.iter_mut().for_each(|v| *v = gelu(*v)));
}

#[inline]
pub fn sigmoid(x: f32) -> f32 {
    1.0 / (1.0 + (-x).exp())
}

#[inline]
pub fn silu(x: f32) -> f32 {
    x * sigmoid(x)
}

/// Numerically stable softmax of one row, in place.
#[inline]
pub fn softmax_row(r: &mut [f32]) {
    let m = r.iter().cloned().fold(f32::NEG_INFINITY, f32::max);
    let mut s = 0.0f32;
    for v in r.iter_mut() {
        *v = (*v - m).exp();
        s += *v;
    }
    let inv = 1.0 / s;
    for v in r.iter_mut() {
        *v *= inv;
    }
}

/// Multi-head attention. q rows have stride `qs`, k rows `ks`, v rows `vs`
/// (head h occupies columns h*d..(h+1)*d of each row). Output `out` is
/// row-major [nq, heads*d]. Softmax scale 1/sqrt(d).
#[allow(clippy::too_many_arguments)]
pub fn attention(
    q: &[f32],
    qs: usize,
    k: &[f32],
    ks: usize,
    v: &[f32],
    vs: usize,
    nq: usize,
    nk: usize,
    heads: usize,
    d: usize,
    out: &mut [f32],
) {
    let scale = 1.0 / (d as f32).sqrt();
    let mut scores = vec![0.0f32; nq * nk];
    let od = heads * d;
    for h in 0..heads {
        let o = h * d;
        gemm(nq, d, nk, scale, &q[o..], qs, 1, &k[o..], 1, ks, 0.0, &mut scores, nk, 1);
        for r in scores.chunks_mut(nk) {
            softmax_row(r);
        }
        gemm(nq, nk, d, 1.0, &scores, nk, 1, &v[o..], vs, 1, 0.0, &mut out[o..], od, 1);
    }
}

/// FIS-RoPE tables: first half of each head rotates with the flat position,
/// second half with the per-sequence position; interleaved pairs (2i, 2i+1);
/// theta_i = 10000^(-2i/(d/2)).
pub struct Rope {
    pub head_dim: usize,
    inv_freq: Vec<f64>,
}

impl Rope {
    pub fn new(head_dim: usize) -> Self {
        assert!(head_dim.is_multiple_of(2) && (head_dim / 2).is_multiple_of(2), "head_dim/2 must be even");
        let half = head_dim / 2;
        let pairs = half / 2;
        let inv_freq = (0..pairs)
            .map(|i| 10000f64.powf(-(2.0 * i as f64) / half as f64))
            .collect();
        Rope { head_dim, inv_freq }
    }

    /// cos/sin table for positions 0..n: [n, pairs] each.
    pub fn table(&self, n: usize) -> (Vec<f32>, Vec<f32>) {
        let p = self.inv_freq.len();
        let mut c = vec![0.0; n * p];
        let mut s = vec![0.0; n * p];
        for pos in 0..n {
            for i in 0..p {
                let a = pos as f64 * self.inv_freq[i];
                c[pos * p + i] = a.cos() as f32;
                s[pos * p + i] = a.sin() as f32;
            }
        }
        (c, s)
    }

    /// Rotate one head vector `v` (len head_dim) in place.
    #[inline]
    pub fn apply(&self, v: &mut [f32], tab: &(Vec<f32>, Vec<f32>), flat: usize, seq: usize) {
        let p = self.inv_freq.len();
        let half = self.head_dim / 2;
        for (base, pos) in [(0usize, flat), (half, seq)] {
            let cs = &tab.0[pos * p..pos * p + p];
            let sn = &tab.1[pos * p..pos * p + p];
            for i in 0..p {
                let (a, b) = (v[base + 2 * i], v[base + 2 * i + 1]);
                v[base + 2 * i] = a * cs[i] - b * sn[i];
                v[base + 2 * i + 1] = a * sn[i] + b * cs[i];
            }
        }
    }

    /// Apply to all heads of a row segment of width heads*head_dim.
    #[inline]
    pub fn apply_heads(&self, row: &mut [f32], heads: usize, tab: &(Vec<f32>, Vec<f32>), flat: usize, seq: usize) {
        for h in 0..heads {
            self.apply(&mut row[h * self.head_dim..(h + 1) * self.head_dim], tab, flat, seq);
        }
    }
}
