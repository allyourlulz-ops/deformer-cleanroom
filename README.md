# deformer-cleanroom

Clean-room, MIT-licensed reimplementation of the DeFormer 12-stem music source separation architecture, with Rust inference (CPU, and GPU via wgpu: Vulkan / DX12 / Metal).

- `spec/` — specification written only from public descriptions (paper, project page, README, model card). See `spec/PROVENANCE.md`.
- `impl/` — Rust crate and CLI written only from `spec/`. See `impl/README.md` and `impl/PROVENANCE-IMPL.md`.

No code, configs, tests or checkpoints from facebookresearch/DeFormer were used, and Meta's CC-BY-NC weights are **not** supported (the loader rejects them). Weights for this implementation must be trained from scratch; see `spec/TRAINING.md` and `impl/WEIGHTS-FORMAT.md`.

Not affiliated with or endorsed by Meta.

## Quick start
```
cd impl
cargo build --release                 # CPU
cargo build --release --features gpu  # + GPU
target/release/separate mix.wav -o out/ --variant s --random-init 0 --device gpu
```
Prebuilt Linux x86_64 binary (GPU enabled) is on the Releases page.

License: MIT.
