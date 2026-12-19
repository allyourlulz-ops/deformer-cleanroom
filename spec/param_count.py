#!/usr/bin/env python3
"""Clean-room parameter counter for our DeFormer reimplementation (SPEC.md §6).

Derived ONLY from the paper's published hyper-parameters plus our own
documented choices. Every number produced here is a property of OUR design;
it is not read from, or checked against, Meta's code or checkpoints.

License: MIT (part of the clean-room reimplementation).
"""
import json, sys

BAND_FRACS = (0.175, 0.392, 0.433)
SD_STRIDES = (1, 4, 16)
SD_KERNELS = (3, 4, 16)
CONV_DEPTH = (3, 2, 1)


def ln(c):            # LayerNorm / GroupNorm(1,c) with affine
    return 2 * c


def linear(i, o, bias=True):
    return i * o + (o if bias else 0)


def conv_module(c, compress=4, dw_kernel=3):
    """Residual 1-D (time) conv module, our choice (SPEC §5.2)."""
    h = c // compress
    p = ln(c)                       # GroupNorm(1, C)
    p += c * 2 * h + 2 * h          # pointwise C -> 2H (GLU)
    p += h * dw_kernel + h          # depthwise conv over time
    p += ln(h)                      # GroupNorm(1, H)
    p += h * c + c                  # pointwise H -> C
    p += c                          # LayerScale
    return p


def sd_block(cin, cout, mix_kernel=(3, 3)):
    p = 0
    for k in SD_KERNELS:
        p += cin * cout * k + cout          # per-band freq-only strided Conv2d
    for d in CONV_DEPTH:
        p += d * conv_module(cout)
    p += cout * cout * mix_kernel[0] * mix_kernel[1] + cout   # 2-D mixing conv
    return p


def su_block(cin, cout):
    return sum(cin * cout * k + cout for k in SD_KERNELS)   # per-band ConvTranspose2d


def attn_seq(c, q=True, out=True):
    """Own norm + projections of one sequence inside a joint attention."""
    p = ln(c)
    p += linear(c, (3 if q else 2) * c)
    if out:
        p += linear(c, c)
    return p


def mlp(c, hidden):
    h = hidden
    return ln(c) + linear(c, h) + linear(h, c)


def demix(cfg):
    K, C, cb = cfg["K"], cfg["C"], cfg["enc_dims"][-1]
    r = cfg["demix_mlp_hidden"]
    p = linear(cb, K * C)                   # expansion to K streams
    p += K * C                              # slot embeddings (std 0.02)
    p += K * 2 * C                          # slot FiLM scale+shift (std 0.5)
    per_block_shared = 2 * (attn_seq(C) + mlp(C, r))  # T-attn + MLP, F-attn + MLP
    per_block_slot = 0
    if cfg["demix_per_slot_norms"]:
        # 4 pre-norms per block are held per slot instead of shared
        per_block_shared -= 4 * ln(C)
        per_block_slot = 4 * ln(C)
    p += cfg["demix_blocks"] * (per_block_shared + K * per_block_slot)
    p += ln(C)                              # final norm
    p += linear(C, cb)                      # projection back to bottleneck width
    return p


def fusion(c, K, ratio):
    p = attn_seq(c)                    # decoder stream: norm + QKV + out
    p += attn_seq(c, q=False, out=False)  # skip: norm + KV only (its outputs unused)
    p += mlp(c, ratio * c)
    p += K * 2 * c                     # per-slot FiLM on the stream
    return p


def count(cfg):
    K = cfg["K"]
    e = cfg["enc_dims"]
    enc = sum(sd_block(e[i], e[i + 1], tuple(cfg["mix_kernel"])) for i in range(len(e) - 1))
    dm = demix(cfg)
    d = list(reversed(e))
    fus = sum(fusion(d[i], K, cfg["fusion_mlp_ratio"]) for i in range(len(d) - 1))
    su_shared = sum(su_block(d[i], d[i + 1]) for i in range(len(d) - 2))
    su_last = K * su_block(d[-2], d[-1])
    dec = fus + su_shared + su_last
    tot = enc + dm + dec
    return dict(encoder=enc, demix=dm, fusion=fus, su_shared=su_shared,
                su_last_per_slot=su_last, decoder=dec, total=tot,
                su_last_frac_total=su_last / tot, su_last_frac_decoder=su_last / dec)


# Paper-given: K, enc_dims, C, demix_blocks. Our choices: everything else.
PAPER = dict(K=12, enc_dims=[4, 240, 480, 960], C=896, demix_blocks=6,
             demix_mlp_hidden=2112, demix_per_slot_norms=1, fusion_mlp_ratio=4,
             mix_kernel=[3, 3])
M = dict(PAPER, demix_mlp_hidden=1952)                       # our choice
S = dict(PAPER, enc_dims=[4, 240, 480], C=448, demix_mlp_hidden=1824)  # our choice

CONFIGS = {"paper": (PAPER, 155_789_552), "M": (M, 152_500_000), "S": (S, 46_000_000)}

if __name__ == "__main__":
    for name, (cfg, target) in CONFIGS.items():
        r = count(cfg)
        print(name, json.dumps({k: (round(v, 5) if isinstance(v, float) else v) for k, v in r.items()}),
              f"target={target} dev={100*(r['total']-target)/target:+.3f}%")


def band_split(F):
    """Our choice (SPEC §4.3): low=round(0.175F), mid=round(0.392F), high=rest."""
    lo = int(round(F * BAND_FRACS[0])); mi = int(round(F * BAND_FRACS[1])); hi = F - lo - mi
    return lo, mi, hi


def sd_out_freq(F):
    lo, mi, hi = band_split(F)
    return lo + -(-mi // 4) + -(-hi // 16)   # ceil-div after zero-padding each band


def shapes(enc_dims, F0=2048, T=173):
    out, F = [], F0
    for i in range(len(enc_dims) - 1):
        b = band_split(F); Fn = sd_out_freq(F)
        out.append(dict(layer=i + 1, F_in=F, bands=b, F_out=Fn, C_out=enc_dims[i + 1], T=T))
        F = Fn
    return out


if __name__ == "__main__" and "--shapes" in sys.argv:
    for name, (cfg, _) in CONFIGS.items():
        print(name, shapes(cfg["enc_dims"]))
