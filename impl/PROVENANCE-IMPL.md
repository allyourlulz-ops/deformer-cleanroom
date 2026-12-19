# Provenance: DeFormer clean-room implementation (Rust)

Implementer: Hark (implementer subagent). Date: 2026-12-18 (America/Toronto).
Licence of this implementation: **MIT only**.

## Sources read
| # | Source | What was used |
|---|---|---|
| 1 | `spec/SPEC.md` | Architecture, I/O contract, every "our choice" default |
| 2 | `spec/TEST-VECTORS.md` | Test properties A–E |
| 3 | `spec/TRAINING.md` | Only the weight-initialisation row (grep for "init"); nothing else was needed for inference |
| 4 | `spec/PROVENANCE.md` | Licence decision (MIT only) and the clean-room boundary |
| 5 | `spec/param_count.py` | Executed (`python3 param_count.py`, `--shapes`) to confirm the target counts; its structure mirrors SPEC §5–§7 |
| 6 | Rust crate documentation / sources of our dependencies (rubato 0.16.2, realfft, matrixmultiply, rayon) | API usage only. rubato's `output_delay` implementation was read in the local cargo registry while debugging the resampler |

## Not opened
- `spec/work/` (not present / not opened), the DeFormer paper, arXiv pages, the project page,
  the facebookresearch/DeFormer GitHub repository or any fork, the Hugging Face model files or
  card, and any DeFormer or SCNet code. No web search for DeFormer implementations was made.
- No checkpoint was downloaded. The loader only accepts our own `deformer-cleanroom/v1` format.

## Dependencies and licences
Chosen so every crate in the tree is usable under MIT (`deny.toml` allows only `MIT`; an SPDX
expression passes when MIT alone satisfies it, e.g. `MIT OR Apache-2.0`):

| crate | licence |
|---|---|
| matrixmultiply 0.3 (+ rawpointer, autocfg) | MIT OR Apache-2.0 |
| rayon 1 (+ rayon-core, crossbeam-*, either) | MIT OR Apache-2.0 |
| realfft 3 (+ rustfft, num-complex, num-traits, num-integer, strength_reduce, transpose, primal-check) | MIT OR Apache-2.0 / MIT |
| rubato **0.16.2** (pinned) | MIT |

Rejected while choosing: candle-core/candle-nn (pull in `safetensors`, Apache-2.0 only, and
other non-MIT crates), `safetensors` (Apache-2.0), `hound` (Apache-2.0), rubato ≥ 1.0 (pulls
`audio-codec-algorithms`, 0BSD OR Apache-2.0, and `unicode-ident` with Unicode-3.0), `gemm`
(pulls `unicode-ident`). WAV I/O, safetensors I/O, JSON parsing and all tensor kernels are
therefore written here.

## GPU backend (feature `gpu`, added 2026-12-18/19)
Implementer: Hark (GPU subagent). Same clean-room boundary: only `spec/` (not `spec/work/`)
and this `impl/` tree were read; the GPU kernels are a port of our own CPU code in
`deformer/src/model.rs` / `ops.rs`. Additional sources: wgpu 31 / WGSL API documentation and
the wgpu, wgpu-types and naga sources in the local cargo registry (API signatures and
Cargo feature/licence metadata only). No DeFormer/SCNet code, paper, repository, fork or model
file was opened.

New optional dependencies (only compiled with `--features gpu`): `wgpu 31` (default features
off; `std, wgsl, dx12, metal, vulkan`) and `pollster 0.4` (Apache-2.0/MIT).

### Licence check of the `gpu` dependency tree
`cargo metadata --features gpu` over all targets (Windows, Linux, macOS). Almost every crate is
MIT or dual with MIT, but these are **not** satisfiable by MIT alone and cannot be removed by
feature selection, because wgpu/naga require them unconditionally on every platform:

| crate | licence | pulled in by |
|---|---|---|
| codespan-reporting 0.13 | Apache-2.0 | naga (non-optional) |
| foldhash 0.2 | Zlib | hashbrown `default-hasher`, enabled by naga |
| libloading 0.8 | ISC | wgpu-hal / ash (loads the Vulkan/DX libraries) |
| spirv 0.4 | Apache-2.0 | naga `spv-out` (Vulkan backend; not on macOS) |
| unicode-ident 1.0 | (MIT OR Apache-2.0) AND Unicode-3.0 | naga `wgsl-in`, proc-macro2 |

Decision taken here: `deny.toml` was **not** changed (its allowlist stays `["MIT"]`, and its
`[graph] all-features = false` means the default, CPU-only build is still checked and still
MIT-only). The source code of this crate remains MIT only. A binary built with
`--features gpu` additionally contains code under Apache-2.0, Zlib, ISC and Unicode-3.0, all
permissive and compatible with distributing an MIT program, but with their own notice
requirements. Whoever ships such a binary must accept these licences (and add their notices);
otherwise do not enable `gpu`. No MIT-only route to cross-platform GPU compute was found
(any wgpu version pulls naga → codespan-reporting/foldhash; hand-written per-API backends
over `ash`/`windows`/`objc2` would still need libloading and a shader compiler).
