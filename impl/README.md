# deformer-cleanroom (Rust)

A clean-room, **MIT-licensed** (MIT only) inference implementation (CPU, plus an opt-in
wgpu GPU backend) of a DeFormer-style
12-stem music source separator: stereo mixture in, 12 stems out
(`drums, bass, vocals, piano, ac_guitar, e_guitar, wind, pitched_perc, keys, sitar, sfx, strings`).

## Status
- **No trained weights exist for this implementation.** The model runs with random
  initialisation (fixed seed) so the full pipeline can be exercised and tested; its output is
  not a real separation.
- **Meta's checkpoints are not supported and are never loaded.** They are CC-BY-NC, and the
  clean room forbids inspecting them. Weights use our own documented format
  (`WEIGHTS-FORMAT.md`), and the loader rejects anything else.
- The architecture follows `../spec/SPEC.md` exactly, including every "UNSPECIFIED → our
  choice" default. Weight compatibility with Meta is a non-goal (SPEC §12).

## Clean-room statement
This code was written only from the clean-room spec in `../spec/` (SPEC.md, TEST-VECTORS.md,
TRAINING.md for the init row, PROVENANCE.md, param_count.py) plus general Rust/crate
documentation. No DeFormer or SCNet code, paper, repository, model files or third-party
reimplementation was consulted. See `PROVENANCE-IMPL.md`.

## Layout
```
deformer/       library crate
  src/config.rs     variants (s, m, paper), band rules, parameter inventory + init
  src/stft.rs       STFT/iSTFT (n_fft 4096, hop 1024, periodic Hann, centre/reflect, 1/sqrt(n))
  src/model.rs      encoder (SD), De-Mix, Fusion, SU decoder, level normalisation
  src/ops.rs        GEMM (matrixmultiply), LayerNorm/GroupNorm, GELU(erf), attention, FIS-RoPE
  src/separator.rs  mono/stereo handling, resampling, 50 % Hann overlap-add, 4-stem fold
  src/weights.rs    safetensors read/write (own minimal parser), save/load
  src/wav.rs        WAV read (int/float PCM) and 32-bit float write
  src/gpu/          opt-in GPU backend (feature `gpu`): wgpu runtime, WGSL kernels, GPU forward
  tests/            TEST-VECTORS properties
  examples/bench.rs forward-pass timing
deformer-cli/   `separate` binary
deny.toml       cargo-deny licence allowlist (MIT only)
```
Dependencies: matrixmultiply, rayon, realfft (rustfft), rubato 0.16.2. All are MIT or
MIT/Apache dual (see `PROVENANCE-IMPL.md`). candle, hound and the safetensors crate were not
used because their dependency trees include Apache-2.0-only or Unicode-3.0 crates.

## Usage
```
cargo build --release
# real weights (none exist yet):
target/release/separate mix.wav -o out/ --weights model.safetensors --variant s
# random weights, to exercise the pipeline:
target/release/separate mix.wav -o out/ --variant s --random-init 0 [--four-stem] [--threads N]
# write a random-init weight file:
target/release/separate --save-random s.safetensors --variant s --random-init 0
```
Output: `out/<stem>.wav` (32-bit float, input sample rate, input channel count, input length);
with `--four-stem` also `out/4stem_{drums,bass,vocals,other}.wav`.

Library:
```rust
use deformer::{Config, DeFormer, Variant, separate};
let model = DeFormer::random(Config::new(Variant::S), 0);   // or DeFormer::load(path, Some(Variant::S))
let stems = separate(&model, &channels, sample_rate)?;     // [12][channels][N]
```

## Tests
`cargo test` (test profile is optimised; the model-property tests take several minutes on 2
CPU cores). `cargo clippy --all-targets` is clean. Licence check: `cargo deny check licenses`.

Forward-pass tests use the **S** variant with random weights. To bound CPU time they shorten
the model chunk to 4096 samples (5 STFT frames); every other dimension is the real S config.

Measured CPU forward time (S, one full 4 s chunk, random weights, release build, 2 aarch64
cores, f32): **491 s**, peak RSS 1.5 GB (`cargo run --release --example bench -- s 176400`).
Most of it is De-Mix attention and MLPs over 12 × 186 × 173 tokens. The GEMMs come from
`matrixmultiply`, with no hand-written SIMD and no bf16.

Not implemented: the bf16 fast path (TEST-VECTORS D13) and a CUDA backend (the wgpu backend
below covers NVIDIA/AMD/Intel/Apple GPUs).

## GPU backend (opt-in, feature `gpu`)
Cross-platform GPU inference through [wgpu](https://wgpu.rs) compute shaders written in WGSL:
**Vulkan** (Windows, Linux), **DX12** (Windows) and **Metal** (macOS). The default build is
unchanged and CPU-only; nothing GPU-related is compiled without `--features gpu`.

What runs on the GPU: the whole network between STFT and iSTFT, i.e. every linear/GEMM,
the frequency-strided band convs (im2col + tiled GEMM), the 3×3 mix conv (9 shifted GEMMs),
the conv modules (GroupNorm, 1×1 convs, GLU, depthwise k=3 conv, SiLU, layer scale), De-Mix
expand + FiLM + slot embedding, joint time/frequency attention with dual (FIS) RoPE, the
De-Mix MLPs, the latent projection, the Fusion modules (FiLM, LayerNorm, self+skip
cross-attention with RoPE, MLP) and the SU transposed convs. STFT/iSTFT, level
normalisation, resampling and the overlap-add stay on the CPU.

Memory design (for 2 GB cards such as a GTX 965M): weights are uploaded once as f32 and stay
resident; activations stream through scratch buffers capped at 64 MiB each; attention is a
flash-style kernel (one query per thread, K/V tiles of 32 in workgroup memory, online
softmax), so no score matrix is ever materialised. The De-Mix state is kept as 12 per-slot
buffers so no single buffer exceeds the default 128 MiB binding limit. No f16 path (f32
everywhere). Estimated device memory for one 4 s chunk (`cargo run --release --features gpu
--example bench -- mem`, allocation-time accounting, driver overhead not included):

| variant | resident weights | peak live buffers (incl. weights) |
|---|---|---|
GPU_MEM_TABLE

Build and run:
```
cargo build --release --features gpu -p deformer-cli
target/release/separate mix.wav -o out/ --variant s --random-init 0 --device gpu
```
Environment knobs: `WGPU_BACKEND=vulkan|dx12|metal` restricts the backend,
`DEFORMER_GPU_ADAPTER=<substring>` picks an adapter by name (e.g. `965M`),
`DEFORMER_GPU_SYNC=1` waits after every kernel and logs it (debugging only, slow).
When no adapter can be opened, `--device gpu` exits with an error; the library API returns
`Err` from `Gpu::new()`.

### Windows (e.g. GTX 965M laptop)
1. Install Rust (rustup, MSVC toolchain) and a current NVIDIA driver (Vulkan and DX12 are
   both part of the normal driver; no CUDA toolkit or Vulkan SDK needed).
2. `cargo build --release --features gpu -p deformer-cli`
3. Optimus laptops: wgpu asks for the high-performance adapter, which is normally the GeForce.
   If it picks the Intel iGPU, set `set DEFORMER_GPU_ADAPTER=965M` (cmd) or
   `$env:DEFORMER_GPU_ADAPTER="965M"` (PowerShell), or force the NVIDIA GPU for `separate.exe`
   in the NVIDIA Control Panel.
4. `target\release\separate.exe mix.wav -o out --variant s --random-init 0 --device gpu`
   (the adapter actually used is printed on stderr). If one backend misbehaves, try the other:
   `set WGPU_BACKEND=dx12` or `set WGPU_BACKEND=vulkan`.
5. Check parity on your card: `cargo test --release --features gpu --test gpu_parity -- --nocapture`;
   timing: `cargo run --release --features gpu --example bench -- s 176400 gpu`.

### GPU tests
`tests/gpu_parity.rs` (only with `--features gpu`) runs the S config (4096-sample chunk, random
init, seed 42) on GPU and CPU and asserts relative L2 error ≤ 1e-3 and max abs error ≤ 1e-3 ×
max |cpu|. It prints `SKIP` and passes when no adapter is available.

## Spec gaps found while implementing (and what we did)
1. **C2 tolerance at the signal ends.** With centre/reflect padding, the reflected extension is
   not band-limited, so within n_fft/2 samples of each end the Nyquist bin carries energy and
   the drop-Nyquist round trip error reaches ~3.3e-4. Outside the first and last n_fft/2 samples it is 5.5e-5, and ~4e-7 further in. The test asserts
   1e-4 on the span outside the first and last n_fft/2 samples. Inside the separator this does
   not matter: chunk edges get near-zero overlap-add weight.
2. **C8 resampler.** rubato's time-domain `SincFixedIn` left a sub-sample phase error from
   its sinc-table interpolation, capping the 48k round trip at ~40–50 dB SNR on noise up to
   18 kHz. Its `output_delay()` also did not match its actual (zero) delay. We use rubato's
   synchronous `FftFixedIn` instead: a Blackman-Harris² windowed-sinc low-pass applied by FFT,
   exact for rational ratios. That gives ~120 dB interior SNR. The C8 test noise gets
   2048-sample raised-cosine fades, because a hard start/stop is not band-limited (the edges
   alone limit whole-signal SNR to ~57 dB).
3. **D3 tolerance vs. ε.** The spec says the ε = 1e-5 in x/(s+ε) is negligible for inputs with
   RMS ≥ 1e-2. It is not: at RMS 1e-2 it rescales the normalised input by ~1e-3 relative, and
   with random S weights model(0.01·x) vs 0.01·model(x) differs by 3.4e-4 relative L2
   (> 1e-4). The test asserts 1e-4 for a ∈ {0.5, 4} and an ε-aware bound
   max(1e-4, 0.5·ε/(a·rms)) = 5e-4 for a = 0.01. The spec should either raise the input RMS
   for that case (≥ ~0.1) or state the ε-dependent tolerance.
4. **"Batching" (D6).** Chunks are processed one at a time, so `forward_batch` is bit-identical
   to single-chunk calls. A real batched kernel would only add float reassociation.
5. **All-zero chunks** skip the network in the separator. The result is identical: std = 0,
   so the stems are multiplied by 0. D1 also runs the network on a zero chunk directly.
6. **Determinism across threads.** All parallel splits use fixed block sizes and GEMMs are
   single-threaded per block, so outputs are bit-identical for any thread count (stronger than
   D5's 1e-5).
