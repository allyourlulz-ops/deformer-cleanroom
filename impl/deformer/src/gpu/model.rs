//! The network on the GPU. Mirrors `model.rs` stage by stage (same layouts,
//! same weights); only STFT/iSTFT and level normalisation run on the CPU.

use std::collections::HashMap;
use std::sync::Mutex;

use super::{Gpu, GBuf, SCRATCH_BYTES};
use crate::config::*;
use crate::model::{DeFormer, Trace};
use crate::ops::Rope;
use crate::separator::ChunkModel;
use crate::stft;

const LN_EPS: f32 = 1e-5;
const GN_EPS: f32 = 1e-5;

/// One GEMM dispatch description (element offsets / strides).
struct Mm<'a> {
    m: usize,
    n: usize,
    k: usize,
    a: &'a GBuf,
    a_off: usize,
    rsa: usize,
    csa: usize,
    b: &'a GBuf,
    b_off: usize,
    rsb: usize,
    csb: usize,
    c: &'a GBuf,
    c_off: usize,
    rsc: usize,
    csc: usize,
    batch: usize,
    abs: usize,
    bbs: usize,
    cbs: usize,
    /// (buffer, offset, mode 1 = per column n, 2 = per row m)
    bias: Option<(&'a GBuf, usize, u32)>,
    gelu: bool,
    /// 0 store, 1 add, 2 add scaled by `scale[m]`
    acc: u32,
    scale: Option<(&'a GBuf, usize)>,
}

impl<'a> Mm<'a> {
    /// Row-major contiguous A[m,k], B[k,n], C[m,n].
    fn new(m: usize, n: usize, k: usize, a: &'a GBuf, b: &'a GBuf, c: &'a GBuf) -> Self {
        Mm {
            m,
            n,
            k,
            a,
            a_off: 0,
            rsa: k,
            csa: 1,
            b,
            b_off: 0,
            rsb: n,
            csb: 1,
            c,
            c_off: 0,
            rsc: n,
            csc: 1,
            batch: 1,
            abs: 0,
            bbs: 0,
            cbs: 0,
            bias: None,
            gelu: false,
            acc: 0,
            scale: None,
        }
    }
}

/// GPU-resident copy of a [`DeFormer`].
pub struct GpuDeFormer {
    pub cpu: DeFormer,
    pub gpu: Gpu,
    w: HashMap<String, GBuf>,
    zero: GBuf,
    /// RoPE tables (cos, sin) keyed by (head_dim, positions).
    rope: HashMap<(usize, usize), (GBuf, GBuf)>,
    lock: Mutex<()>,
}

fn u(v: usize) -> u32 {
    u32::try_from(v).expect("index exceeds u32")
}

impl GpuDeFormer {
    /// Upload `model` to `gpu` (use [`Gpu::new`] for a real device, [`Gpu::dry`]
    /// for a memory estimate without one).
    pub fn new(model: DeFormer, gpu: Gpu) -> GpuDeFormer {
        let mut w = HashMap::new();
        for (name, t) in &model.weights {
            w.insert(name.clone(), gpu.upload(&t.data));
        }
        // FiLM beta + slot embedding of the De-Mix input, folded once.
        let bt = &model.weights["demix.film_beta"].data;
        let em = &model.weights["demix.slot_emb"].data;
        let be: Vec<f32> = bt.iter().zip(em).map(|(a, b)| a + b).collect();
        w.insert("demix.film_beta_emb".into(), gpu.upload(&be));
        let zero = gpu.upload(&[0.0; 4]);
        let cfg = &model.cfg;
        let t = stft::n_frames(cfg.window);
        let f3 = cfg.freqs()[cfg.n_stages()];
        let mut rope = HashMap::new();
        for (hd, n) in [(cfg.head_dim, cfg.k * t.max(f3)), (cfg.fusion_head_dim, 2 * t)] {
            let (c, s) = Rope::new(hd).table(n);
            rope.insert((hd, n), (gpu.upload(&c), gpu.upload(&s)));
        }
        gpu.flush();
        GpuDeFormer { cpu: model, gpu, w, zero, rope, lock: Mutex::new(()) }
    }

    /// Open the default adapter and upload the model.
    pub fn on_default_adapter(model: DeFormer) -> Result<GpuDeFormer, String> {
        Ok(GpuDeFormer::new(model, Gpu::new()?))
    }

    fn w(&self, name: &str) -> &GBuf {
        self.w.get(name).unwrap_or_else(|| panic!("missing weight {name}"))
    }

    fn rope_tab(&self, hd: usize, n: usize) -> &(GBuf, GBuf) {
        self.rope.get(&(hd, n)).unwrap_or_else(|| panic!("no rope table ({hd}, {n})"))
    }

    // ------------------------------------------------------------ primitives

    fn mm(&self, p: &Mm) {
        let (bias, boff, bmode) = p.bias.unwrap_or((&self.zero, 0, 0));
        let (sc, soff) = p.scale.unwrap_or((&self.zero, 0));
        let params = [
            u(p.m),
            u(p.n),
            u(p.k),
            u(p.a_off),
            u(p.rsa),
            u(p.csa),
            u(p.b_off),
            u(p.rsb),
            u(p.csb),
            u(p.c_off),
            u(p.rsc),
            u(p.csc),
            u(p.abs),
            u(p.bbs),
            u(p.cbs),
            bmode,
            u(boff),
            p.gelu as u32,
            p.acc,
            u(soff),
            1.0f32.to_bits(),
        ];
        let groups = [u(p.n.div_ceil(64)), u(p.m.div_ceil(64)), u(p.batch)];
        self.gpu.run("matmul", &[p.a, p.b, p.c, bias, sc], &params, groups);
    }

    /// y[rows, dout] (=|+=) x[rows, din] · W^T + b, W stored [dout, din] at w_off.
    #[allow(clippy::too_many_arguments)]
    fn linear(
        &self,
        x: &GBuf,
        x_off: usize,
        rows: usize,
        din: usize,
        w: (&GBuf, usize),
        b: (&GBuf, usize),
        dout: usize,
        y: &GBuf,
        y_off: usize,
        gelu: bool,
        acc: bool,
    ) {
        let mut p = Mm::new(rows, dout, din, x, w.0, y);
        p.a_off = x_off;
        p.b_off = w.1;
        p.rsb = 1;
        p.csb = din;
        p.c_off = y_off;
        p.bias = Some((b.0, b.1, 1));
        p.gelu = gelu;
        p.acc = acc as u32;
        self.mm(&p);
    }

    fn lin_named(&self, x: &GBuf, rows: usize, din: usize, name: &str, dout: usize, y: &GBuf, gelu: bool, acc: bool) {
        let (w, b) = (self.w(&format!("{name}.weight")), self.w(&format!("{name}.bias")));
        self.linear(x, 0, rows, din, (w, 0), (b, 0), dout, y, 0, gelu, acc);
    }

    #[allow(clippy::too_many_arguments)]
    fn copy3(&self, n: [usize; 3], s: &GBuf, so: usize, ss: [usize; 3], d: &GBuf, dofs: usize, ds: [usize; 3], add: bool, affine: Option<(&GBuf, usize, &GBuf, usize)>) {
        let (g, go, b, bo) = affine.unwrap_or((&self.zero, 0, &self.zero, 0));
        let params = [
            u(n[0]),
            u(n[1]),
            u(n[2]),
            u(so),
            u(ss[0]),
            u(ss[1]),
            u(ss[2]),
            u(dofs),
            u(ds[0]),
            u(ds[1]),
            u(ds[2]),
            add as u32,
            affine.is_some() as u32,
            u(go),
            u(bo),
        ];
        self.gpu.run1d("copy3", &[s, d, g, b], &params, n[0] * n[1] * n[2]);
    }

    /// LayerNorm of `rows` gathered rows (see the kernel for the addressing).
    #[allow(clippy::too_many_arguments)]
    fn layer_norm(&self, rows: usize, c: usize, div: usize, x: &GBuf, xin: [usize; 4], y: &GBuf, yout: [usize; 3], w: &GBuf, b: &GBuf, w_off: usize) {
        let params = [
            u(rows),
            u(c),
            u(div),
            u(xin[0]),
            u(xin[1]),
            u(xin[2]),
            u(xin[3]),
            u(yout[0]),
            u(yout[1]),
            u(yout[2]),
            u(w_off),
            LN_EPS.to_bits(),
        ];
        self.gpu.run1d("layernorm", &[x, y, w, b], &params, rows);
    }

    /// Plain contiguous LayerNorm: rows of width c starting at row `r0`.
    fn ln_rows(&self, x: &GBuf, r0: usize, rows: usize, c: usize, y: &GBuf, name: &str, w_off: usize) {
        let (w, b) = (self.w(&format!("{name}.weight")), self.w(&format!("{name}.bias")));
        self.layer_norm(rows, c, 1, x, [r0 * c, c, 0, 1], y, [0, c, 0], w, b, w_off);
    }

    #[allow(clippy::too_many_arguments)]
    fn rope(&self, x: &GBuf, rows: usize, off: usize, rs: usize, heads: usize, hd: usize, flat_mod: usize, flat_add: usize, seq_mod: usize, tab: (usize, usize)) {
        let (cs, sn) = self.rope_tab(tab.0, tab.1);
        let pairs = hd / 4;
        let params = [u(rows), u(off), u(rs), u(heads), u(hd), u(flat_mod), u(flat_add), u(seq_mod), u(pairs)];
        self.gpu.run1d("rope", &[x, cs, sn], &params, rows * heads * 2 * pairs);
    }

    /// Batched multi-head attention. Each of q/k/v/o: (buffer, offset, row stride, batch stride).
    #[allow(clippy::too_many_arguments)]
    fn attention(
        &self,
        batch: usize,
        nq: usize,
        nk: usize,
        heads: usize,
        d: usize,
        q: (&GBuf, usize, usize, usize),
        k: (&GBuf, usize, usize, usize),
        v: (&GBuf, usize, usize, usize),
        o: (&GBuf, usize, usize, usize),
    ) {
        assert!(d <= 64, "head_dim > 64 not supported by the GPU attention kernel");
        let scale = 1.0 / (d as f32).sqrt();
        let params = [
            u(nq),
            u(nk),
            u(d),
            u(q.1),
            u(q.2),
            u(k.1),
            u(k.2),
            u(v.1),
            u(v.2),
            u(o.1),
            u(o.2),
            u(q.3),
            u(k.3),
            u(v.3),
            u(o.3),
            scale.to_bits(),
        ];
        self.gpu.run("attention", &[q.0, k.0, v.0, o.0], &params, [u(nq.div_ceil(64)), u(heads), u(batch)]);
    }

    // --------------------------------------------------------------- forward

    /// Chunk forward incl. level normalisation; same contract as
    /// [`DeFormer::forward_chunk`]. Debug flags fall back to the CPU path.
    pub fn forward_chunk(&self, x: &[Vec<f32>]) -> Vec<Vec<Vec<f32>>> {
        if self.cpu.debug.demix_block_diagonal || self.cpu.debug.zero_skips {
            return self.cpu.forward_chunk(x);
        }
        assert_eq!(x[0].len(), self.cpu.cfg.window, "GPU model was built for window {}", self.cpu.cfg.window);
        let _g = self.lock.lock().unwrap_or_else(|e| e.into_inner());
        self.cpu.chunk_with(x, &mut Trace::new(), |xn, _| self.forward_spec(xn))
    }

    fn forward_spec(&self, xn: &[Vec<f32>]) -> Vec<Vec<f32>> {
        let cfg = &self.cpu.cfg;
        let (spec, t) = stft::stft_model(xn);
        let freqs = cfg.freqs();
        let ns = cfg.n_stages();
        let e = &cfg.enc_dims;
        let spec = self.gpu.upload(&spec);
        let mut skips: Vec<GBuf> = Vec::with_capacity(ns);
        for i in 0..ns {
            let out = {
                let input = if i == 0 { &spec } else { &skips[i - 1] };
                self.sd_block(i, input, freqs[i], t)
            };
            self.gpu.flush();
            skips.push(out);
        }
        drop(spec);
        let f3 = freqs[ns];
        let h = self.demix(&skips[ns - 1], f3, t);
        // skip K/V, one stage at a time, releasing each skip once projected
        let mut skipkv: Vec<(GBuf, GBuf)> = Vec::with_capacity(ns);
        for (i, skip) in skips.into_iter().enumerate() {
            skipkv.push(self.skip_kv(i, &skip, e[i + 1], freqs[i + 1], t));
            self.gpu.flush();
        }
        let cb = cfg.bottleneck();
        let nt = f3 * t;
        let mut outs = Vec::with_capacity(cfg.k);
        for slot in 0..cfg.k {
            let mut x = self.latent_slot(&h, slot, nt);
            let mut ch = cb;
            for i in (0..ns).rev() {
                self.fusion(i, slot, &x, ch, freqs[i + 1], t, &skipkv[i]);
                x = if i > 0 {
                    self.su(&format!("dec.up.{i}"), &x, ch, e[i], freqs[i], t, true)
                } else {
                    self.su(&format!("dec.out.{slot}"), &x, ch, e[0], freqs[0], t, false)
                };
                ch = e[i];
                self.gpu.flush();
            }
            outs.push(self.gpu.download(&x, 0, x.len));
        }
        outs
    }

    // ---------------------------------------------------------------- encoder

    fn sd_block(&self, i: usize, x: &GBuf, fin: usize, t: usize) -> GBuf {
        let cin = self.cpu.cfg.enc_dims[i];
        let cout = self.cpu.cfg.enc_dims[i + 1];
        let bands = band_split(fin);
        let fout = sd_out_freq(fin);
        let cat = self.gpu.alloc(cout * fout * t);
        let (mut f_in0, mut f_out0) = (0usize, 0usize);
        for b in 0..3 {
            let (k, s, pad) = (BAND_KERNELS[b], BAND_STRIDES[b], BAND_PADS[b]);
            let len = bands[b];
            let padded = len.div_ceil(s) * s;
            let fo = (padded + 2 * pad - k) / s + 1;
            let pre = format!("enc.{i}.down.{b}");
            let y = self.gpu.alloc(cout * fo * t);
            {
                let col = self.gpu.alloc(cin * k * fo * t);
                let params = [u(cin * k * fo * t), u(k), u(fo), u(t), u(s), u(pad), u(len), u(f_in0 * t), u(fin * t)];
                self.gpu.run1d("im2col", &[x, &col], &params, cin * k * fo * t);
                let mut p = Mm::new(cout, fo * t, cin * k, self.w(&format!("{pre}.weight")), &col, &y);
                p.bias = Some((self.w(&format!("{pre}.bias")), 0, 2));
                p.gelu = true;
                self.mm(&p);
            }
            // [cout, fo, t] -> [fo, cout, t]: frequency folded into the batch
            let yt = self.gpu.alloc(fo * cout * t);
            self.copy3([cout, fo, t], &y, 0, [fo * t, t, 1], &yt, 0, [t, cout * t, 1], false, None);
            drop(y);
            let h = cout / CONV_COMPRESS;
            let per_seq = 4 * 2 * h * t;
            let chunk = (SCRATCH_BYTES / per_seq).clamp(1, 65535).min(fo);
            for j in 0..CONV_DEPTH[b] {
                let pre = format!("enc.{i}.conv.{b}.{j}");
                for s0 in (0..fo).step_by(chunk) {
                    let nb = chunk.min(fo - s0);
                    self.conv_module(&pre, &yt, s0, nb, cout, t);
                }
            }
            self.copy3([fo, cout, t], &yt, 0, [cout * t, t, 1], &cat, f_out0 * t, [t, fout * t, 1], false, None);
            f_in0 += len;
            f_out0 += fo;
        }
        // 3x3 mix conv as 9 shifted GEMMs
        let out = self.gpu.alloc(cout * fout * t);
        let xs = self.gpu.alloc(cout * fout * t);
        let (w, bias) = (self.w(&format!("enc.{i}.mix.weight")), self.w(&format!("enc.{i}.mix.bias")));
        for di in 0..3usize {
            for dj in 0..3usize {
                let params = [u(cout * fout * t), u(fout), u(t), u(di), u(dj)];
                self.gpu.run1d("shift2d", &[&cat, &xs], &params, cout * fout * t);
                let mut p = Mm::new(cout, fout * t, cout, w, &xs, &out);
                p.a_off = di * 3 + dj;
                p.rsa = cout * 9;
                p.csa = 9;
                if di == 0 && dj == 0 {
                    p.bias = Some((bias, 0, 2));
                } else {
                    p.acc = 1;
                }
                self.mm(&p);
            }
        }
        out
    }

    /// Residual conv module (SPEC §5.2) on sequences s0..s0+nb of `x` [*, c, t].
    fn conv_module(&self, pre: &str, x: &GBuf, s0: usize, nb: usize, c: usize, t: usize) {
        let h = c / CONV_COMPRESS;
        let w = |n: &str| self.w(&format!("{pre}.{n}"));
        let a = self.gpu.alloc(nb * c * t);
        let gn = |src: &GBuf, src_off_seqs: usize, dst: &GBuf, ch: usize, name: &str, silu: bool| {
            // the kernel addresses sequence z at z*stride; offset by viewing via copy is avoided
            // by giving the stride and letting workgroup ids start at the chunk start.
            let params = [u(ch), u(t), u(ch * t), u(ch * t), silu as u32, GN_EPS.to_bits(), u(src_off_seqs)];
            self.gpu.run("groupnorm", &[src, dst, w(&format!("{name}.weight")), w(&format!("{name}.bias"))], &params, [u(nb), 1, 1]);
        };
        gn(x, s0, &a, c, "norm1", false);
        let pbuf = self.gpu.alloc(nb * 2 * h * t);
        let mut p = Mm::new(2 * h, t, c, w("pw1.weight"), &a, &pbuf);
        p.batch = nb;
        p.bbs = c * t;
        p.cbs = 2 * h * t;
        p.bias = Some((w("pw1.bias"), 0, 2));
        self.mm(&p);
        let g = self.gpu.alloc(nb * h * t);
        self.gpu.run1d("glu", &[&pbuf, &g], &[u(nb * h * t), u(h * t)], nb * h * t);
        drop(pbuf);
        let d = self.gpu.alloc(nb * h * t);
        self.gpu.run1d("dwconv3", &[&g, &d, w("dw.weight"), w("dw.bias")], &[u(nb * h * t), u(h), u(t)], nb * h * t);
        gn(&d, 0, &g, h, "norm2", true);
        let mut p = Mm::new(c, t, h, w("pw2.weight"), &g, x);
        p.batch = nb;
        p.bbs = h * t;
        p.c_off = s0 * c * t;
        p.cbs = c * t;
        p.bias = Some((w("pw2.bias"), 0, 2));
        p.acc = 2;
        p.scale = Some((w("scale"), 0));
        self.mm(&p);
    }

    // ---------------------------------------------------------------- De-Mix

    fn demix(&self, bott: &GBuf, f3: usize, t: usize) -> Vec<GBuf> {
        let cfg = &self.cpu.cfg;
        let (k, c, cb) = (cfg.k, cfg.c, cfg.bottleneck());
        let nt = f3 * t;
        let h: Vec<GBuf> = (0..k).map(|_| self.gpu.alloc(nt * c)).collect();
        {
            let rb = (SCRATCH_BYTES / (4 * k * c)).clamp(1, nt);
            let ubuf = self.gpu.alloc(rb * k * c);
            for s0 in (0..nt).step_by(rb) {
                let rows = rb.min(nt - s0);
                // A[row, ch] = bottleneck[ch, s0 + row]
                let mut p = Mm::new(rows, k * c, cb, bott, self.w("demix.expand.weight"), &ubuf);
                p.a_off = s0;
                p.rsa = 1;
                p.csa = nt;
                p.rsb = 1;
                p.csb = cb;
                p.bias = Some((self.w("demix.expand.bias"), 0, 1));
                self.mm(&p);
                for (kk, hk) in h.iter().enumerate() {
                    let aff = Some((self.w("demix.film_gamma"), kk * c, self.w("demix.film_beta_emb"), kk * c));
                    self.copy3([1, rows, c], &ubuf, kk * c, [0, k * c, 1], hk, s0 * c, [0, c, 1], false, aff);
                }
            }
        }
        self.gpu.flush();
        for n in 0..cfg.demix_blocks {
            self.demix_attn(n, true, &h, f3, t);
            self.demix_mlp(&format!("demix.blocks.{n}.time_mlp"), &h, nt);
            self.demix_attn(n, false, &h, f3, t);
            self.demix_mlp(&format!("demix.blocks.{n}.freq_mlp"), &h, nt);
            self.gpu.flush();
        }
        h
    }

    fn demix_attn(&self, n: usize, time: bool, h: &[GBuf], f3: usize, t: usize) {
        let cfg = &self.cpu.cfg;
        let (k, c, heads, hd) = (cfg.k, cfg.c, cfg.heads, cfg.head_dim);
        let (groups, ls) = if time { (f3, t) } else { (t, f3) };
        let nseq = k * ls;
        let pre = format!("demix.blocks.{n}.{}_attn", if time { "time" } else { "freq" });
        let (nw, nb) = (self.w(&format!("{pre}.norm.weight")), self.w(&format!("{pre}.norm.bias")));
        let gb = (SCRATCH_BYTES / (4 * nseq * 3 * c)).clamp(1, groups);
        let xn = self.gpu.alloc(gb * nseq * c);
        let qkv = self.gpu.alloc(gb * nseq * 3 * c);
        let o = self.gpu.alloc(gb * nseq * c);
        let tab = (hd, k * t.max(f3));
        // (offset of group g0, stride per group, stride per position) inside a slot buffer, in rows
        let (gq, lr) = if time { (t, 1) } else { (1, t) };
        for g0 in (0..groups).step_by(gb) {
            let g = gb.min(groups - g0);
            for (kk, hk) in h.iter().enumerate() {
                self.layer_norm(g * ls, c, ls, hk, [g0 * gq * c, gq * c, lr * c, 1], &xn, [kk * ls * c, nseq * c, c], nw, nb, kk * c);
            }
            self.lin_named(&xn, g * nseq, c, &format!("{pre}.qkv"), 3 * c, &qkv, false, false);
            self.rope(&qkv, g * nseq, 0, 3 * c, heads, hd, nseq, 0, ls, tab);
            self.rope(&qkv, g * nseq, c, 3 * c, heads, hd, nseq, 0, ls, tab);
            let st = (3 * c, nseq * 3 * c);
            self.attention(g, nseq, nseq, heads, hd, (&qkv, 0, st.0, st.1), (&qkv, c, st.0, st.1), (&qkv, 2 * c, st.0, st.1), (&o, 0, c, nseq * c));
            self.lin_named(&o, g * nseq, c, &format!("{pre}.out"), c, &xn, false, false);
            for (kk, hk) in h.iter().enumerate() {
                self.copy3([g, ls, c], &xn, kk * ls * c, [nseq * c, c, 1], hk, g0 * gq * c, [gq * c, lr * c, 1], true, None);
            }
        }
    }

    fn demix_mlp(&self, pre: &str, h: &[GBuf], nt: usize) {
        let c = self.cpu.cfg.c;
        let hid = self.cpu.cfg.demix_mlp;
        let rb = (SCRATCH_BYTES / (4 * hid)).clamp(1, nt);
        let xn = self.gpu.alloc(rb * c);
        let a = self.gpu.alloc(rb * hid);
        let (w1, b1) = (self.w(&format!("{pre}.fc1.weight")), self.w(&format!("{pre}.fc1.bias")));
        let (w2, b2) = (self.w(&format!("{pre}.fc2.weight")), self.w(&format!("{pre}.fc2.bias")));
        for (kk, hk) in h.iter().enumerate() {
            for s0 in (0..nt).step_by(rb) {
                let rows = rb.min(nt - s0);
                self.ln_rows(hk, s0, rows, c, &xn, &format!("{pre}.norm"), kk * c);
                self.linear(&xn, 0, rows, c, (w1, 0), (b1, 0), hid, &a, 0, true, false);
                self.linear(&a, 0, rows, hid, (w2, 0), (b2, 0), c, hk, s0 * c, false, true);
            }
        }
    }

    /// Shared LN + back-projection of slot `kk`: latent `[cb, nt]`.
    fn latent_slot(&self, h: &[GBuf], kk: usize, nt: usize) -> GBuf {
        let (c, cb) = (self.cpu.cfg.c, self.cpu.cfg.bottleneck());
        let out = self.gpu.alloc(cb * nt);
        let rb = (SCRATCH_BYTES / (4 * c)).clamp(1, nt);
        let xn = self.gpu.alloc(rb * c);
        for s0 in (0..nt).step_by(rb) {
            let rows = rb.min(nt - s0);
            self.ln_rows(&h[kk], s0, rows, c, &xn, "demix.norm", 0);
            let mut p = Mm::new(rows, cb, c, &xn, self.w("demix.proj.weight"), &out);
            p.rsb = 1;
            p.csb = c;
            p.c_off = s0;
            p.rsc = 1;
            p.csc = nt;
            p.bias = Some((self.w("demix.proj.bias"), 0, 1));
            self.mm(&p);
        }
        out
    }

    // ---------------------------------------------------------------- decoder

    /// Skip-side LN + K/V projection (+ RoPE on K at flat position T+t): K and V `[F*T, ch]`.
    fn skip_kv(&self, i: usize, skip: &GBuf, ch: usize, f: usize, t: usize) -> (GBuf, GBuf) {
        let pre = format!("dec.fusion.{i}");
        let (nw, nb) = (self.w(&format!("{pre}.skip_norm.weight")), self.w(&format!("{pre}.skip_norm.bias")));
        let (kw, kb) = (self.w(&format!("{pre}.skip_kv.weight")), self.w(&format!("{pre}.skip_kv.bias")));
        let rows = f * t;
        let kbuf = self.gpu.alloc(rows * ch);
        let vbuf = self.gpu.alloc(rows * ch);
        let rb = (SCRATCH_BYTES / (4 * ch)).clamp(1, rows);
        let sn = self.gpu.alloc(rb * ch);
        for s0 in (0..rows).step_by(rb) {
            let r = rb.min(rows - s0);
            // element (row, c) of the [ch, F*T] skip lives at c*F*T + row
            self.layer_norm(r, ch, 1, skip, [s0, 1, 0, rows], &sn, [0, ch, 0], nw, nb, 0);
            self.linear(&sn, 0, r, ch, (kw, 0), (kb, 0), ch, &kbuf, s0 * ch, false, false);
            self.linear(&sn, 0, r, ch, (kw, ch * ch), (kb, ch), ch, &vbuf, s0 * ch, false, false);
        }
        let hd = self.cpu.cfg.fusion_head_dim;
        self.rope(&kbuf, rows, 0, ch, ch / hd, hd, t, t, t, (hd, 2 * t));
        (kbuf, vbuf)
    }

    /// Fusion module (SPEC §7.1) on one slot's stream `x` `[ch, F, T]`, in place.
    #[allow(clippy::too_many_arguments)]
    fn fusion(&self, i: usize, slot: usize, x: &GBuf, ch: usize, f: usize, t: usize, skv: &(GBuf, GBuf)) {
        let pre = format!("dec.fusion.{i}");
        let hd = self.cpu.cfg.fusion_head_dim;
        let heads = ch / hd;
        let hid = self.cpu.cfg.fusion_mlp_ratio * ch;
        let fb = (SCRATCH_BYTES / (4 * t * hid)).clamp(1, f);
        let rows_max = fb * t;
        let xs = self.gpu.alloc(rows_max * ch);
        let xn = self.gpu.alloc(rows_max * ch);
        let qkv = self.gpu.alloc(rows_max * 3 * ch);
        let kc = self.gpu.alloc(2 * rows_max * ch);
        let vc = self.gpu.alloc(2 * rows_max * ch);
        let o = self.gpu.alloc(rows_max * ch);
        let m = self.gpu.alloc(rows_max * hid);
        let (gm, bt) = (self.w(&format!("{pre}.film_gamma")), self.w(&format!("{pre}.film_beta")));
        let tab = (hd, 2 * t);
        for f0 in (0..f).step_by(fb) {
            let nf = fb.min(f - f0);
            let rows = nf * t;
            // FiLM + [ch, F, T] -> rows (f, t) x ch
            self.copy3([nf, t, ch], x, f0 * t, [t, 1, f * t], &xs, 0, [t * ch, ch, 1], false, Some((gm, slot * ch, bt, slot * ch)));
            self.ln_rows(&xs, 0, rows, ch, &xn, &format!("{pre}.norm"), 0);
            self.lin_named(&xn, rows, ch, &format!("{pre}.qkv"), 3 * ch, &qkv, false, false);
            self.rope(&qkv, rows, 0, 3 * ch, heads, hd, t, 0, t, tab);
            self.rope(&qkv, rows, ch, 3 * ch, heads, hd, t, 0, t, tab);
            // keys/values: own stream (positions 0..T) then the skip (T..2T)
            for (dst, own, sk) in [(&kc, ch, &skv.0), (&vc, 2 * ch, &skv.1)] {
                self.copy3([nf, t, ch], &qkv, own, [t * 3 * ch, 3 * ch, 1], dst, 0, [2 * t * ch, ch, 1], false, None);
                self.copy3([nf, t, ch], sk, f0 * t * ch, [t * ch, ch, 1], dst, t * ch, [2 * t * ch, ch, 1], false, None);
            }
            self.attention(nf, t, 2 * t, heads, hd, (&qkv, 0, 3 * ch, t * 3 * ch), (&kc, 0, ch, 2 * t * ch), (&vc, 0, ch, 2 * t * ch), (&o, 0, ch, t * ch));
            self.lin_named(&o, rows, ch, &format!("{pre}.out"), ch, &xs, false, true);
            self.ln_rows(&xs, 0, rows, ch, &xn, &format!("{pre}.mlp_norm"), 0);
            self.lin_named(&xn, rows, ch, &format!("{pre}.fc1"), hid, &m, true, false);
            self.lin_named(&m, rows, hid, &format!("{pre}.fc2"), ch, &xs, false, true);
            self.copy3([nf, t, ch], &xs, 0, [t * ch, ch, 1], x, f0 * t, [t, 1, f * t], false, None);
        }
    }

    /// SU block: per-band transposed convs trimmed to the SD band sizes.
    #[allow(clippy::too_many_arguments)]
    fn su(&self, pre: &str, x: &GBuf, cin: usize, cout: usize, fin: usize, t: usize, act: bool) -> GBuf {
        let fsrc = sd_out_freq(fin);
        let bo = band_out(fin);
        let bt = band_split(fin);
        let out = self.gpu.alloc(cout * fin * t);
        let (mut s0, mut d0) = (0usize, 0usize);
        for b in 0..3 {
            let (k, s, pad) = (BAND_KERNELS[b], BAND_STRIDES[b], BAND_PADS[b]);
            let total = cout * bt[b] * t;
            let params = [
                u(total),
                u(cin),
                u(cout),
                u(k),
                u(s),
                u(pad),
                u(bo[b]),
                u(bt[b]),
                u(t),
                u(s0 * t),
                u(fsrc * t),
                u(d0 * t),
                u(fin * t),
                act as u32,
            ];
            let (w, bias) = (self.w(&format!("{pre}.{b}.weight")), self.w(&format!("{pre}.{b}.bias")));
            self.gpu.run1d("convt", &[x, w, bias, &out], &params, total);
            s0 += bo[b];
            d0 += bt[b];
        }
        out
    }
}

impl ChunkModel for GpuDeFormer {
    fn num_stems(&self) -> usize {
        self.cpu.cfg.k
    }
    fn window(&self) -> usize {
        self.cpu.cfg.window
    }
    fn process_chunk(&self, x: &[Vec<f32>]) -> Vec<Vec<Vec<f32>>> {
        if x.iter().flatten().all(|&v| v == 0.0) {
            return vec![vec![vec![0.0; x[0].len()]; 2]; self.cpu.cfg.k];
        }
        self.forward_chunk(x)
    }
}

/// Device-memory estimate (bytes) of one chunk forward for `cfg`, computed
/// without a device: (weights + tables, peak of all live buffers).
pub fn memory_estimate(cfg: &Config) -> (u64, u64) {
    let model = DeFormer::random(cfg.clone(), 0);
    let g = GpuDeFormer::new(model, Gpu::dry());
    let resident = g.gpu.live_bytes();
    g.gpu.reset_peak();
    let x = vec![vec![0.01f32; cfg.window]; 2];
    let _ = g.forward_spec(&x);
    (resident, g.gpu.peak_bytes())
}
