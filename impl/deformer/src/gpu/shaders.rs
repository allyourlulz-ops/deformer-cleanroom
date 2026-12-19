//! WGSL compute kernels. Every kernel reads its scalar parameters from a
//! uniform block of 32 `u32` words at binding 0 (floats are bit-cast), and its
//! storage buffers from bindings 1.. in the order the Rust side passes them.
//! All tensors are flat `array<f32>`; offsets and strides are in elements.

pub const PRELUDE: &str = r#"
struct P { v: array<vec4<u32>, 8> };
@group(0) @binding(0) var<uniform> p: P;
fn pu(i: u32) -> u32 { return p.v[i / 4u][i % 4u]; }
fn pf(i: u32) -> f32 { return bitcast<f32>(pu(i)); }
fn lin(gid: vec3<u32>, nwg: vec3<u32>) -> u32 { return gid.x + gid.y * nwg.x * 256u; }
// erf, Abramowitz & Stegun 7.1.26 (same formula as the CPU path, evaluated in f32)
fn erf_as(x: f32) -> f32 {
    let a = abs(x);
    let t = 1.0 / (1.0 + 0.3275911 * a);
    let y = 1.0 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * exp(-a * a);
    return select(y, -y, x < 0.0);
}
fn gelu(x: f32) -> f32 { return 0.5 * x * (1.0 + erf_as(x * 0.70710678118654752)); }
fn sigm(x: f32) -> f32 { return 1.0 / (1.0 + exp(-x)); }
"#;

/// Tiled GEMM with arbitrary strides, batch over workgroup z, fused epilogue.
/// C[m,n] (=|+=|+= scale[m]*) act(alpha * sum_k A[m,k] B[k,n] + bias)
/// params: 0 M 1 N 2 K 3 a_off 4 rsa 5 csa 6 b_off 7 rsb 8 csb 9 c_off 10 rsc 11 csc
/// 12 a_bs 13 b_bs 14 c_bs 15 bias_mode(0 none,1 per n,2 per m) 16 bias_off 17 act(0,1 gelu)
/// 18 acc(0 store,1 add,2 add scaled by SC[scale_off+m]) 19 scale_off 20 alpha
pub const MATMUL: &str = r#"
@group(0) @binding(1) var<storage, read> A: array<f32>;
@group(0) @binding(2) var<storage, read> B: array<f32>;
@group(0) @binding(3) var<storage, read_write> C: array<f32>;
@group(0) @binding(4) var<storage, read> BIAS: array<f32>;
@group(0) @binding(5) var<storage, read> SC: array<f32>;
var<workgroup> As: array<f32, 1024>;
var<workgroup> Bs: array<f32, 1024>;
@compute @workgroup_size(16, 16, 1)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let M = pu(0u); let N = pu(1u); let K = pu(2u);
    let rsa = pu(4u); let csa = pu(5u); let rsb = pu(7u); let csb = pu(8u);
    let abase = pu(3u) + wg.z * pu(12u);
    let bbase = pu(6u) + wg.z * pu(13u);
    let m0 = wg.y * 64u; let n0 = wg.x * 64u;
    let tid = lid.y * 16u + lid.x;
    var acc: array<f32, 16>;
    for (var i = 0u; i < 16u; i++) { acc[i] = 0.0; }
    for (var k0 = 0u; k0 < K; k0 += 16u) {
        for (var i = 0u; i < 4u; i++) {
            let e = tid + i * 256u;
            var mm: u32; var ka: u32;
            if (csa == 1u) { mm = e / 16u; ka = e % 16u; } else { mm = e % 64u; ka = e / 64u; }
            var av = 0.0;
            if (m0 + mm < M && k0 + ka < K) { av = A[abase + (m0 + mm) * rsa + (k0 + ka) * csa]; }
            As[ka * 64u + mm] = av;
            var nn: u32; var kb: u32;
            if (rsb == 1u) { nn = e / 16u; kb = e % 16u; } else { nn = e % 64u; kb = e / 64u; }
            var bv = 0.0;
            if (n0 + nn < N && k0 + kb < K) { bv = B[bbase + (k0 + kb) * rsb + (n0 + nn) * csb]; }
            Bs[kb * 64u + nn] = bv;
        }
        workgroupBarrier();
        for (var kk = 0u; kk < 16u; kk++) {
            let ai = kk * 64u + lid.y * 4u;
            let bi = kk * 64u + lid.x * 4u;
            let a = vec4<f32>(As[ai], As[ai + 1u], As[ai + 2u], As[ai + 3u]);
            let b = vec4<f32>(Bs[bi], Bs[bi + 1u], Bs[bi + 2u], Bs[bi + 3u]);
            for (var i = 0u; i < 4u; i++) {
                for (var j = 0u; j < 4u; j++) {
                    acc[i * 4u + j] = fma(a[i], b[j], acc[i * 4u + j]);
                }
            }
        }
        workgroupBarrier();
    }
    let cbase = pu(9u) + wg.z * pu(14u);
    let bmode = pu(15u); let boff = pu(16u); let act = pu(17u); let accm = pu(18u);
    let alpha = pf(20u);
    for (var i = 0u; i < 4u; i++) {
        let m = m0 + lid.y * 4u + i;
        if (m >= M) { continue; }
        for (var j = 0u; j < 4u; j++) {
            let n = n0 + lid.x * 4u + j;
            if (n >= N) { continue; }
            var v = alpha * acc[i * 4u + j];
            if (bmode == 1u) { v += BIAS[boff + n]; } else if (bmode == 2u) { v += BIAS[boff + m]; }
            if (act == 1u) { v = gelu(v); }
            let ci = cbase + m * pu(10u) + n * pu(11u);
            if (accm == 0u) { C[ci] = v; } else if (accm == 1u) { C[ci] = C[ci] + v; } else { C[ci] = C[ci] + SC[pu(19u) + m] * v; }
        }
    }
}
"#;

/// Strided 3-D copy / add with optional per-i2 affine (FiLM).
/// params: 0 n0 1 n1 2 n2 3 soff 4 s0 5 s1 6 s2 7 doff 8 d0 9 d1 10 d2 11 mode(0 copy,1 add) 12 affine 13 goff 14 boff
pub const COPY3: &str = r#"
@group(0) @binding(1) var<storage, read> S: array<f32>;
@group(0) @binding(2) var<storage, read_write> D: array<f32>;
@group(0) @binding(3) var<storage, read> G: array<f32>;
@group(0) @binding(4) var<storage, read> BT: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let e = lin(gid, nwg);
    let n1 = pu(1u); let n2 = pu(2u);
    if (e >= pu(0u) * n1 * n2) { return; }
    let i2 = e % n2; let i1 = (e / n2) % n1; let i0 = e / (n1 * n2);
    var v = S[pu(3u) + i0 * pu(4u) + i1 * pu(5u) + i2 * pu(6u)];
    if (pu(12u) == 1u) { v = G[pu(13u) + i2] * v + BT[pu(14u) + i2]; }
    let di = pu(7u) + i0 * pu(8u) + i1 * pu(9u) + i2 * pu(10u);
    if (pu(11u) == 1u) { D[di] = D[di] + v; } else { D[di] = v; }
}
"#;

/// LayerNorm over C of `rows` rows (one thread per row), gathered with
/// row r -> (q = r / div, rr = r % div); src = in_off + q*in_q + rr*in_r + c*in_c,
/// dst = out_off + q*out_q + rr*out_r + c. Affine W/B at w_off.
/// params: 0 rows 1 C 2 div 3 in_off 4 in_q 5 in_r 6 in_c 7 out_off 8 out_q 9 out_r 10 w_off 11 eps
pub const LAYERNORM: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> W: array<f32>;
@group(0) @binding(4) var<storage, read> BV: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let r = lin(gid, nwg);
    if (r >= pu(0u)) { return; }
    let c = pu(1u); let dv = pu(2u);
    let q = r / dv; let rr = r % dv;
    let src = pu(3u) + q * pu(4u) + rr * pu(5u);
    let ic = pu(6u);
    let dst = pu(7u) + q * pu(8u) + rr * pu(9u);
    let wo = pu(10u);
    var s = 0.0;
    for (var i = 0u; i < c; i++) { s += X[src + i * ic]; }
    let mean = s / f32(c);
    var vs = 0.0;
    for (var i = 0u; i < c; i++) { let d = X[src + i * ic] - mean; vs += d * d; }
    let inv = 1.0 / sqrt(vs / f32(c) + pf(11u));
    for (var i = 0u; i < c; i++) {
        Y[dst + i] = (X[src + i * ic] - mean) * inv * W[wo + i] + BV[wo + i];
    }
}
"#;

/// Dual (FIS) rotary embedding in place on rows of X. One thread per pair.
/// flat = (r % flat_mod) + flat_add, seq = r % seq_mod. COS/SIN tables [n, pairs].
/// params: 0 rows 1 off 2 rs 3 heads 4 hd 5 flat_mod 6 flat_add 7 seq_mod 8 pairs
pub const ROPE: &str = r#"
@group(0) @binding(1) var<storage, read_write> X: array<f32>;
@group(0) @binding(2) var<storage, read> CS: array<f32>;
@group(0) @binding(3) var<storage, read> SN: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let e = lin(gid, nwg);
    let heads = pu(3u); let hd = pu(4u); let pairs = pu(8u);
    let per_row = heads * 2u * pairs;
    if (e >= pu(0u) * per_row) { return; }
    let r = e / per_row;
    let rem = e % per_row;
    let h = rem / (2u * pairs);
    let hf = (rem / pairs) % 2u;
    let i = rem % pairs;
    var pos = r % pu(7u);
    if (hf == 0u) { pos = (r % pu(5u)) + pu(6u); }
    let base = pu(1u) + r * pu(2u) + h * hd + hf * (hd / 2u) + 2u * i;
    let c = CS[pos * pairs + i]; let s = SN[pos * pairs + i];
    let a = X[base]; let b = X[base + 1u];
    X[base] = a * c - b * s;
    X[base + 1u] = a * s + b * c;
}
"#;

/// Flash-style attention: one thread per query, keys/values streamed through
/// workgroup memory in tiles of 32 with an online softmax. head_dim <= 64.
/// grid: x = ceil(nq/64), y = head, z = batch.
/// params: 0 nq 1 nk 2 d 3 q_off 4 qs 5 k_off 6 ks 7 v_off 8 vs 9 o_off 10 os 11 qb 12 kb 13 vb 14 ob 15 scale
pub const ATTENTION: &str = r#"
@group(0) @binding(1) var<storage, read> Q: array<f32>;
@group(0) @binding(2) var<storage, read> K: array<f32>;
@group(0) @binding(3) var<storage, read> V: array<f32>;
@group(0) @binding(4) var<storage, read_write> O: array<f32>;
var<workgroup> Ks: array<f32, 2048>;
var<workgroup> Vs: array<f32, 2048>;
@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let nq = pu(0u); let nk = pu(1u); let d = pu(2u);
    let h = wg.y; let bz = wg.z;
    let qi = wg.x * 64u + lid.x;
    let valid = qi < nq;
    let scale = pf(15u);
    var q: array<f32, 64>;
    var o: array<f32, 64>;
    for (var j = 0u; j < 64u; j++) { q[j] = 0.0; o[j] = 0.0; }
    if (valid) {
        let qb = pu(3u) + bz * pu(11u) + qi * pu(4u) + h * d;
        for (var j = 0u; j < d; j++) { q[j] = Q[qb + j]; }
    }
    var m = -3.0e38;
    var l = 0.0;
    var s: array<f32, 32>;
    let kbase = pu(5u) + bz * pu(12u) + h * d;
    let vbase = pu(7u) + bz * pu(13u) + h * d;
    for (var k0 = 0u; k0 < nk; k0 += 32u) {
        let nt = min(32u, nk - k0);
        for (var e = lid.x; e < 32u * d; e += 64u) {
            let kr = e / d; let kc = e % d;
            var kv = 0.0; var vv = 0.0;
            if (kr < nt) {
                kv = K[kbase + (k0 + kr) * pu(6u) + kc];
                vv = V[vbase + (k0 + kr) * pu(8u) + kc];
            }
            Ks[kr * 64u + kc] = kv;
            Vs[kr * 64u + kc] = vv;
        }
        workgroupBarrier();
        var tm = m;
        for (var j = 0u; j < nt; j++) {
            var dp = 0.0;
            for (var c = 0u; c < d; c++) { dp = fma(q[c], Ks[j * 64u + c], dp); }
            s[j] = dp * scale;
            tm = max(tm, s[j]);
        }
        let corr = exp(m - tm);
        l = l * corr;
        for (var c = 0u; c < d; c++) { o[c] = o[c] * corr; }
        for (var j = 0u; j < nt; j++) {
            let pj = exp(s[j] - tm);
            l += pj;
            for (var c = 0u; c < d; c++) { o[c] = fma(pj, Vs[j * 64u + c], o[c]); }
        }
        m = tm;
        workgroupBarrier();
    }
    if (valid) {
        let ob = pu(9u) + bz * pu(14u) + qi * pu(10u) + h * d;
        let inv = 1.0 / l;
        for (var c = 0u; c < d; c++) { O[ob + c] = o[c] * inv; }
    }
}
"#;

/// GroupNorm(1, C) over each [C, T] sequence (one workgroup per sequence),
/// per-channel affine, optional SiLU. Input sequence index is offset by in_seq0.
/// params: 0 C 1 T 2 in_bs 3 out_bs 4 silu 5 eps 6 in_seq0
pub const GROUPNORM: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> W: array<f32>;
@group(0) @binding(4) var<storage, read> BV: array<f32>;
var<workgroup> red: array<f32, 256>;
@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) wg: vec3<u32>, @builtin(local_invocation_id) lid: vec3<u32>) {
    let c = pu(0u); let t = pu(1u); let n = c * t;
    let ib = (pu(6u) + wg.x) * pu(2u); let ob = wg.x * pu(3u);
    var s = 0.0;
    for (var i = lid.x; i < n; i += 256u) { s += X[ib + i]; }
    red[lid.x] = s;
    workgroupBarrier();
    for (var w = 128u; w > 0u; w = w / 2u) {
        if (lid.x < w) { red[lid.x] += red[lid.x + w]; }
        workgroupBarrier();
    }
    let mean = red[0] / f32(n);
    workgroupBarrier();
    var v = 0.0;
    for (var i = lid.x; i < n; i += 256u) { let d = X[ib + i] - mean; v += d * d; }
    red[lid.x] = v;
    workgroupBarrier();
    for (var w = 128u; w > 0u; w = w / 2u) {
        if (lid.x < w) { red[lid.x] += red[lid.x + w]; }
        workgroupBarrier();
    }
    let inv = 1.0 / sqrt(red[0] / f32(n) + pf(5u));
    let silu = pu(4u);
    for (var i = lid.x; i < n; i += 256u) {
        let ch = i / t;
        var y = (X[ib + i] - mean) * (W[ch] * inv) + BV[ch];
        if (silu == 1u) { y = y * sigm(y); }
        Y[ob + i] = y;
    }
}
"#;

/// GLU over channels of [B, 2h, T] -> [B, h, T]. params: 0 total 1 h*T
pub const GLU: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let e = lin(gid, nwg);
    if (e >= pu(0u)) { return; }
    let ht = pu(1u);
    let b = e / ht; let r = e % ht;
    Y[e] = X[b * 2u * ht + r] * sigm(X[b * 2u * ht + ht + r]);
}
"#;

/// Depthwise conv over time, kernel 3, padding 1, on [B, h, T]. params: 0 total 1 h 2 T
pub const DWCONV3: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@group(0) @binding(3) var<storage, read> W: array<f32>;
@group(0) @binding(4) var<storage, read> BV: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let e = lin(gid, nwg);
    if (e >= pu(0u)) { return; }
    let h = pu(1u); let t = pu(2u);
    let ch = (e / t) % h; let tt = e % t;
    var v = BV[ch] + W[ch * 3u + 1u] * X[e];
    if (tt > 0u) { v += W[ch * 3u] * X[e - 1u]; }
    if (tt + 1u < t) { v += W[ch * 3u + 2u] * X[e + 1u]; }
    Y[e] = v;
}
"#;

/// im2col for a frequency-only strided conv on one band of [cin, F, T].
/// col[(c*k + j), f*T + t] = x[c, f0 + f*s + j - pad, t] if 0 <= f*s+j-pad < len else 0.
/// params: 0 total 1 k 2 fo 3 T 4 s 5 pad 6 len 7 x_off 8 x_cs
pub const IM2COL: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let e = lin(gid, nwg);
    if (e >= pu(0u)) { return; }
    let k = pu(1u); let fo = pu(2u); let t = pu(3u);
    let tt = e % t; let f = (e / t) % fo; let j = (e / (t * fo)) % k; let c = e / (t * fo * k);
    let src = i32(f * pu(4u) + j) - i32(pu(5u));
    var v = 0.0;
    if (src >= 0 && u32(src) < pu(6u)) { v = X[pu(7u) + c * pu(8u) + u32(src) * t + tt]; }
    Y[e] = v;
}
"#;

/// Shifted copy with zero padding for a 3x3 conv: y[c,f,t] = x[c, f+di-1, t+dj-1].
/// params: 0 total 1 F 2 T 3 di 4 dj
pub const SHIFT2D: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let e = lin(gid, nwg);
    if (e >= pu(0u)) { return; }
    let f = pu(1u); let t = pu(2u);
    let tt = i32(e % t) + i32(pu(4u)) - 1; let fi = i32((e / t) % f) + i32(pu(3u)) - 1; let c = e / (t * f);
    var v = 0.0;
    if (tt >= 0 && tt < i32(t) && fi >= 0 && fi < i32(f)) { v = X[(c * f + u32(fi)) * t + u32(tt)]; }
    Y[e] = v;
}
"#;

/// Frequency-only transposed conv for one band (SU block), direct form,
/// trimmed to `tgt` rows, written into the band's slot of the output.
/// W layout [cin, cout, k]. params: 0 total 1 cin 2 cout 3 k 4 s 5 pad 6 nb 7 tgt 8 T
/// 9 x_off 10 x_cs 11 out_off 12 out_cs 13 act
pub const CONVT: &str = r#"
@group(0) @binding(1) var<storage, read> X: array<f32>;
@group(0) @binding(2) var<storage, read> W: array<f32>;
@group(0) @binding(3) var<storage, read> BV: array<f32>;
@group(0) @binding(4) var<storage, read_write> Y: array<f32>;
@compute @workgroup_size(256)
fn main(@builtin(global_invocation_id) gid: vec3<u32>, @builtin(num_workgroups) nwg: vec3<u32>) {
    let e = lin(gid, nwg);
    if (e >= pu(0u)) { return; }
    let cin = pu(1u); let cout = pu(2u); let k = pu(3u); let s = pu(4u); let pad = pu(5u);
    let nb = pu(6u); let tgt = pu(7u); let t = pu(8u);
    let tt = e % t; let pos = (e / t) % tgt; let o = e / (t * tgt);
    var v = BV[o];
    for (var j = 0u; j < k; j++) {
        let num = i32(pos + pad) - i32(j);
        if (num < 0 || (u32(num) % s) != 0u) { continue; }
        let fi = u32(num) / s;
        if (fi >= nb) { continue; }
        var acc = 0.0;
        let xb = pu(9u) + fi * t + tt;
        for (var c = 0u; c < cin; c++) {
            acc = fma(W[(c * cout + o) * k + j], X[xb + c * pu(10u)], acc);
        }
        v += acc;
    }
    if (pu(13u) == 1u) { v = gelu(v); }
    Y[pu(11u) + o * pu(12u) + pos * t + tt] = v;
}
"#;

pub const ALL: &[(&str, &str)] = &[
    ("matmul", MATMUL),
    ("copy3", COPY3),
    ("layernorm", LAYERNORM),
    ("rope", ROPE),
    ("attention", ATTENTION),
    ("groupnorm", GROUPNORM),
    ("glu", GLU),
    ("dwconv3", DWCONV3),
    ("im2col", IM2COL),
    ("shift2d", SHIFT2D),
    ("convt", CONVT),
];
