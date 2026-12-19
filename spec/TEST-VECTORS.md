# DeFormer clean-room: testable properties

Licence: MIT. Section numbers refer to SPEC.md. Unless stated otherwise:
- tests use **randomly initialised weights from a fixed seed** (we have no trained weights);
- arithmetic is f32 on CPU;
- tolerances are absolute on signals in [-1, 1].

`spec/param_count.py` is the executable reference for every parameter number below.

## A. Static / structural

| ID | Property | Expected |
|---|---|---|
| A1 | Stem order and names | `["drums","bass","vocals","piano","ac_guitar","e_guitar","wind","pitched_perc","keys","sitar","sfx","strings"]`, K = 12 |
| A2 | Paper-config total params | 155 960 080 (ours). Must be within 1 % of the published 155 789 552 (allowed range 154.23M–157.35M) |
| A3 | M-config total params | 152 517 520. Within 1 % of 152.5M |
| A4 | S-config total params | 45 936 080. Within 1 % of 46.0M |
| A5 | Per-slot output layer (paper config) | exactly 265 104 = 12 × 22 092, matching the paper's figure |
| A6 | Per-slot layer share | 0.17 % of total (±0.005 pp) and 0.87 % of decoder (±0.01 pp) |
| A7 | Component breakdown (paper config) | encoder 29 666 880; De-Mix 95 774 656; decoder 30 518 544 (Fusion 17 003 280, shared SU 13 250 160, per-slot SU 265 104) |
| A8 | Component sizes | SD1 809 280; SD2 5 779 200; SD3 23 078 400; SU3 10 599 840; SU2 2 650 320; Fusion@960 12 941 760, @480 3 245 280, @240 816 240 |
| A9 | Weights that differ per slot downstream of De-Mix | only SU1_k and Fusion FiLM (γ_k, β_k). All other decoder tensors are single shared copies |

## B. Shapes (paper config, B = 1, one 4 s chunk)

| ID | Tensor | Shape |
|---|---|---|
| B1 | input waveform | [1, 2, 176400] |
| B2 | STFT after dropping Nyquist | [1, 4, 2048, 173] |
| B3 | SD1 out / band sizes | [1, 240, 615, 173]; bands (358, 803, 887) |
| B4 | SD2 out / band sizes | [1, 480, 186, 173]; bands (108, 241, 266) |
| B5 | SD3 out (bottleneck) / band sizes | [1, 960, 57, 173]; bands (33, 73, 80) |
| B6 | De-Mix streams | [1, 12, 57, 173, 896]. Time-attention sequence length 2076, frequency-attention length 684 |
| B7 | latents z | [1, 12, 960, 57, 173] |
| B8 | after SU3 / SU2 | [12, 480, 186, 173] / [12, 240, 615, 173] (slots folded into batch) |
| B9 | per-slot SU1 output | [1, 12, 4, 2048, 173] |
| B10 | output stems | [1, 12, 2, 176400] |
| B11 | S config bottleneck | [1, 480, 186, 173]; De-Mix streams [1, 12, 186, 173, 448] |
| B12 | Fusion attention length | 2 × 173 = 346 tokens per (b·k, f) |

## C. Signal-processing units

| ID | Property | Pass criterion |
|---|---|---|
| C1 | STFT → iSTFT round trip (§4.1, with Nyquist kept) on white noise, 176 400 samples | max abs error < 1e-5 |
| C2 | The same round trip with Nyquist dropped, then re-inserted as 0 | error energy is ≤ the input's Nyquist-bin energy; < 1e-4 abs on band-limited noise (low-passed at 20 kHz) |
| C3 | Normalised STFT scale | Parseval: Σ\|X\|² summed over all bins and frames ≈ Σx² × (window-energy factor). Assert the identity documented in code to 1e-4 relative |
| C4 | Band split / trim inverse | SD band split followed by an SU-style trim and concat (identity transposed convs) restores the original F exactly for F ∈ {2048, 615, 186} |
| C5 | Periodic-Hann COLA at 50 % | Σ_j w[n − jH] = 1 ± 1e-6 for every interior n |
| C6 | Overlap-add reconstruction: replace the model by the **identity** (stem 0 = input chunk, other stems 0) and run the full Separator on random audio of length 4 s, 10 s, 60.3 s and 1 s | stem 0 equals the input within 1e-6; other stems exactly 0; length preserved |
| C7 | OLA with the "mixture / K" model (each stem = chunk/12) | Σ stems equals the input within 1e-5 |
| C8 | Resampling path: 48 kHz input, identity model | output length = input length; SNR versus input > 60 dB on band-limited (< 18 kHz) noise |
| C9 | Mono path | mono input → mono stems; an identity model returns the input within 1e-6 |
| C10 | More than 2 channels | returns `UnsupportedChannelCount`, no panic |

## D. Whole-model behavioural properties (random weights)

| ID | Property | Pass criterion |
|---|---|---|
| D1 | **Silence in → silence out** (single chunk and 10 s Separator) | every output sample exactly 0.0 (follows from SPEC §3); for the bf16 path also exactly 0 |
| D2 | Near-silence: input of noise at 1e-9 RMS | output RMS ≤ 1e-6, finite |
| D3 | **Scale equivariance** (§3): for a ∈ {0.01, 0.5, 4.0}, model(a·x) vs a·model(x) | relative L2 error < 1e-4 (the ε = 1e-5 term is negligible for inputs with RMS ≥ 1e-2) |
| D4 | **Determinism**: two runs with the same input, weights and thread count | bit-identical output |
| D5 | Determinism across thread counts (1 vs N) | max abs diff < 1e-5 |
| D6 | Batch consistency: chunks batched together vs one at a time | max abs diff < 1e-5 |
| D7 | Length preservation | output length equals input length for N ∈ {1, 4095, 176399, 176400, 176401, 441000, 2 646 000} samples |
| D8 | No NaN/Inf | for full-scale square waves, clipped noise at ±1, a DC offset of 0.5 and a single-sample impulse |
| D9 | Per-slot independence of the decoder: replacing SU1_k weights for slot k only | only output slot k changes; the others stay bit-identical |
| D10 | Stream coupling in De-Mix: perturbing the FiLM parameters of slot j only | slots ≠ j change (proves cross-slot attention is wired); with attention restricted to block-diagonal (a debug flag) they do not change |
| D11 | Fusion skips are shared: decoder with skips zeroed vs normal | all slots change (skip path is wired into every slot) |
| D12 | Chunk-grid shift invariance: run the Separator on x, and on x prefixed with exactly H = 88 200 zeros | the second output with its first H samples dropped equals the first output within 1e-5 (the chunk grid moves by exactly one hop; a zero chunk contributes exactly 0 by D1) |
| D13 | bf16 fast path vs f32 | SNR of each stem ≥ 40 dB relative to the f32 output (random weights) |
| D14 | 4-stem fold | other = Σ of the nine non-VDB slots; the fold's four outputs sum to the 12-slot sum within 1e-6 |

## E. FIS-RoPE unit tests

| ID | Property | Pass criterion |
|---|---|---|
| E1 | Per-sequence half: for two tokens with the same per-sequence index in different sequences, only the flat half differs in rotation | the dot product of the per-sequence halves of q and k depends only on the per-sequence offset |
| E2 | Relative property: shifting all flat positions by a constant | attention logits unchanged within 1e-5 |
| E3 | With m = 1, the flat position equals the per-sequence position | FIS-RoPE reduces to standard RoPE on both halves with identical positions |

## F. Quality targets (only once we train our own weights; informational)
Published cSDR "All" on MoisesDB (11 stems): paper 4.40 dB, paper+adv 4.61 dB, S 4.93 dB, M 5.29 dB [PAPER Tab.1; README]. These are reference points, not pass/fail criteria for the inference port.
