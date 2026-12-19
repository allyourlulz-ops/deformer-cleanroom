# Weight file format: `deformer-cleanroom/v1`

Licence: MIT. This is **our own** format. It is not Meta's state-dict layout, and Meta's
`.pt` checkpoints (CC-BY-NC) are not supported or loaded.

## Container
A standard [safetensors](https://github.com/huggingface/safetensors) file:
`u64 little-endian header length` + JSON header + raw little-endian tensor bytes.
The crate reads and writes it with its own small parser (`deformer/src/weights.rs`), so no
safetensors crate is a dependency.

- dtype: `F32` only (the loader rejects anything else).
- `__metadata__` (all string values):
  - `format` = `deformer-cleanroom/v1` (required; files without it are rejected)
  - `variant` = `s` | `m` | `paper`
  - `stems` = comma-separated slot names in slot order
  - `license` = `MIT`
- Loading is strict: every tensor listed below must be present with exactly the listed shape,
  and no extra tensors are allowed.

## Notation
`K` = 12 slots. `e = enc_dims` (paper/M `[4,240,480,960]`, S `[4,240,480]`). `n = len(e)-1`
SD stages. `C` = De-Mix stream width (paper/M 896, S 448). `Cb = e[n]`. `Hm` = De-Mix MLP
hidden (paper 2112, M 1952, S 1824). Band index `b`: 0 = low (kernel 3, stride 1, pad 1),
1 = mid (kernel 4, stride 4), 2 = high (kernel 16, stride 16). `k_b` = band kernel.

All linear weights are `[out, in]` (y = x Wᵀ + b). Conv weights follow PyTorch layout:
Conv `[out, in, kH, kW]`, ConvTranspose `[in, out, kH, kW]`.

## Tensors

### Encoder, for each SD stage `i` in `0..n` (C_in = e[i], C_out = e[i+1], H = C_out/4)
| name | shape |
|---|---|
| `enc.{i}.down.{b}.weight` / `.bias` | `[C_out, C_in, k_b, 1]` / `[C_out]` |
| `enc.{i}.conv.{b}.{j}.norm1.weight` / `.bias` (GroupNorm(1,C)) | `[C_out]` |
| `enc.{i}.conv.{b}.{j}.pw1.weight` / `.bias` | `[2H, C_out, 1]` / `[2H]` |
| `enc.{i}.conv.{b}.{j}.dw.weight` / `.bias` (depthwise) | `[H, 1, 3]` / `[H]` |
| `enc.{i}.conv.{b}.{j}.norm2.weight` / `.bias` | `[H]` |
| `enc.{i}.conv.{b}.{j}.pw2.weight` / `.bias` | `[C_out, H, 1]` / `[C_out]` |
| `enc.{i}.conv.{b}.{j}.scale` (LayerScale) | `[C_out]` |
| `enc.{i}.mix.weight` / `.bias` (3×3) | `[C_out, C_out, 3, 3]` / `[C_out]` |

`j` runs over `0..depth_b` with depth (3, 2, 1) for (low, mid, high).

### De-Mix
| name | shape |
|---|---|
| `demix.expand.weight` / `.bias` | `[K·C, Cb]` / `[K·C]` (output index = k·C + c) |
| `demix.slot_emb` | `[K, C]` |
| `demix.film_gamma`, `demix.film_beta` | `[K, C]` |
| `demix.blocks.{m}.{time,freq}_attn.norm.weight` / `.bias` (per-slot LN) | `[K, C]` |
| `demix.blocks.{m}.{time,freq}_attn.qkv.weight` / `.bias` | `[3C, C]` / `[3C]` (rows: Q, then K, then V; heads contiguous, 64 dims each) |
| `demix.blocks.{m}.{time,freq}_attn.out.weight` / `.bias` | `[C, C]` / `[C]` |
| `demix.blocks.{m}.{time,freq}_mlp.norm.weight` / `.bias` (per-slot LN) | `[K, C]` |
| `demix.blocks.{m}.{time,freq}_mlp.fc1.weight` / `.bias` | `[Hm, C]` / `[Hm]` |
| `demix.blocks.{m}.{time,freq}_mlp.fc2.weight` / `.bias` | `[C, Hm]` / `[C]` |
| `demix.norm.weight` / `.bias` | `[C]` |
| `demix.proj.weight` / `.bias` | `[Cb, C]` / `[Cb]` |

`m` runs over `0..6`.

### Decoder. Stage `i` = index of the SD stage whose skip it joins (`n-1` down to 0); width `D = e[i+1]`, heads = D/60
| name | shape |
|---|---|
| `dec.fusion.{i}.film_gamma`, `.film_beta` (per slot) | `[K, D]` |
| `dec.fusion.{i}.norm.weight` / `.bias` | `[D]` |
| `dec.fusion.{i}.qkv.weight` / `.bias` (stream) | `[3D, D]` / `[3D]` |
| `dec.fusion.{i}.out.weight` / `.bias` | `[D, D]` / `[D]` |
| `dec.fusion.{i}.skip_norm.weight` / `.bias` | `[D]` |
| `dec.fusion.{i}.skip_kv.weight` / `.bias` (rows: K then V) | `[2D, D]` / `[2D]` |
| `dec.fusion.{i}.mlp_norm.weight` / `.bias` | `[D]` |
| `dec.fusion.{i}.fc1.weight` / `.bias` | `[4D, D]` / `[4D]` |
| `dec.fusion.{i}.fc2.weight` / `.bias` | `[D, 4D]` / `[D]` |
| `dec.up.{i}.{b}.weight` / `.bias` (shared SU, only for i ≥ 1) | `[D, e[i], k_b, 1]` / `[e[i]]` |
| `dec.out.{k}.{b}.weight` / `.bias` (per-slot SU1, i = 0) | `[e[1], 4, k_b, 1]` / `[4]` |

Output channels of `dec.out.*` are `[L.re, L.im, R.re, R.im]` of the stem spectrogram.

## Random initialisation (`DeFormer::random(cfg, seed)`)
SplitMix64 stream in the order of the inventory above (`config::param_specs`).
- Linear / conv weights and biases: U(−1/√fan_in, 1/√fan_in) (PyTorch-default Kaiming-uniform
  bound); fan_in = in·kernel, and for ConvTranspose out·kernel (PyTorch convention).
- LayerNorm / GroupNorm: weight 1, bias 0. LayerScale: 1e-3.
- `demix.slot_emb` ~ N(0, 0.02²); `demix.film_gamma` ~ N(1, 0.5²); `demix.film_beta` = 0
  (SPEC Tab.5 stds). Fusion FiLM: γ = 1, β = 0.

## Parameter totals (checked by tests)
| variant | params |
|---|---|
| paper | 155 960 080 |
| m | 152 517 520 |
| s | 45 936 080 |

Generate a random-init file: `separate --save-random s_random.safetensors --variant s --random-init 0`.
