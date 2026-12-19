# DeFormer clean-room reimplementation: behaviour and architecture spec

Status: v0.1, 2026-12-18. Target: Rust, inference only. Licence of this spec and of the reimplementation: **MIT** (MIT only; not dual-licensed).

This document was written only from the public paper (arXiv:2612.27220v1), the project page, the GitHub README text and the Hugging Face model card. See `PROVENANCE.md`. No code, config, test or checkpoint from Meta was opened. The paper text is paraphrased here. Short equations and numbers are quoted because they are facts needed to build the model.

### Tags used in this document
- **[PAPER]**: stated in the paper (section, table or appendix given).
- **[README]** / **[HF]**: stated on the GitHub README page or the Hugging Face model card.
- **[DERIVED]**: follows by arithmetic from stated facts.
- **UNSPECIFIED → our choice**: no public source gives it. The default we picked follows the arrow and is binding for our implementation.
- **[INCONSISTENT]**: public statements that cannot all hold at once. We record the resolution we chose.

We cannot load Meta's weights (CC-BY-NC, and the clean room forbids inspecting them). So our model only has to be a faithful functional design, not weight-compatible. Section 12 records that weight compatibility is a non-goal.

---

## 1. Task and I/O contract

| Item | Value | Tag |
|---|---|---|
| Task | Stereo music mixture in, 12 stem waveforms out, all from one forward pass | [PAPER §1, §4.1] [HF] |
| Model sample rate | 44 100 Hz | [PAPER Tab.5] |
| Channels | 2 (stereo) | [PAPER Tab.5] |
| Model window | 176 400 samples = 4.0 s | [PAPER Tab.5, App.E] |
| Mixture model | mixture = sum of the K stems (Eq. 1); the model estimates each stem | [PAPER §4.1] |
| Output | tensor `[K=12, 2, N]`, same length N as the input, same sample rate as the input | [HF] (any length, resamples); length/rate preservation is our choice |

### 1.1 Stem (slot) order (normative)
Index: name (README identifier)
0 `drums` · 1 `bass` · 2 `vocals` · 3 `piano` · 4 `ac_guitar` · 5 `e_guitar` · 6 `wind` · 7 `pitched_perc` · 8 `keys` · 9 `sitar` · 10 `sfx` · 11 `strings`
[PAPER App.E, Tab.4] [README] [HF]

What each slot holds is given by the taxonomy in [PAPER Tab.4]. There is no residual "other" slot. Summary:
- drums: kit and non-pitched percussion
- bass: electric, plucked contrabass, sub bass
- vocals: lead, backing, choir, whistle
- piano: acoustic piano
- ac_guitar: acoustic guitars plus plucked strings (mandolin, ukulele, banjo, harp, harpsichord, koto, oud and similar)
- e_guitar: clean and distorted electric guitars, pedal steel, slide
- wind: brass, woodwinds, free reeds
- pitched_perc: mallets, bells, celesta, kalimba, steel drum and similar
- keys: electric piano, organ, synths, theremin
- sitar
- sfx
- strings: bowed strings, including bowed contrabass

### 1.2 Optional 4-stem fold (output mode, our API)
vocals, drums and bass keep their own slots. `other` is the sum of the remaining nine slots, pitched_perc included [PAPER §5.4, App.A]. The four outputs must sum to the sum of the 12 outputs.

### 1.3 Input handling for arbitrary audio (Separator layer)
- **Sample rate:** the model works at 44.1 kHz, and the released Separator resamples other rates [HF]. The resampler is UNSPECIFIED → our choice: band-limited windowed-sinc resampling (for example the `rubato` crate, sinc, ≥ 128-tap equivalent, Blackman-Harris window). Resample the input to 44.1 kHz, separate, then resample every stem back to the input rate. Output length equals the input length after resampling back (trim or zero-pad the last ≤ 1 sample).
- **Channel count:** mono and >2 channels are UNSPECIFIED → our choice:
  - mono input: duplicate to stereo, then average each stem back to mono;
  - more than 2 channels: return an error (`UnsupportedChannelCount`).
- **Sample format:** f32 in [-1, 1]. Integer PCM is converted by the I/O layer. There is no clipping or limiting on output.

### 1.4 Long-signal chunking and overlap-add
Stated [PAPER App.L]: inference uses 4 s chunks at 50 % overlap with Hann overlap-add.

Everything below is our choice where the paper is silent:
- Chunk length L = 176 400 and hop H = 88 200 (50 %).
- Window w = **periodic** Hann of length L, w[n] = 0.5 − 0.5·cos(2πn/L). At 50 % overlap the shifted copies of w sum to exactly 1 (COLA).
- Padding: prepend H zeros. Append zeros so the padded length P satisfies P ≥ N + 2H and (P − L) is a multiple of H. With this padding, every original sample lies under exactly two windows whose weights sum to 1.
- Each chunk goes through the model independently, including its own normalisation (§3). Each output chunk is multiplied by w and accumulated. The accumulated weight sum W[n] is kept as well, and the result is divided by max(W[n], 1e-8). That division is a no-op in the interior and keeps the result robust if L or H is changed. Finally, crop to the original span.
- Inputs shorter than 4 s are zero-padded by the same rule. No special case is needed.
- Batching chunks is allowed and must not change results beyond float reassociation (see TEST-VECTORS).

---

## 2. Model overview (data flow for one 4 s chunk)

```
wav [B,2,176400]
 └─ per-example scale normalisation (§3)
 └─ STFT (n_fft 4096, hop 1024, normalised) → drop Nyquist → [B,4,2048,173] (re/im × L/R)
 └─ Encoder: SD1 (4→240) → SD2 (240→480) → SD3 (480→960); keep each SD output as a skip
        shapes: [B,240,615,173] → [B,480,186,173] → [B,960,57,173]
 └─ De-Mix: Linear 960→K·896 → K streams [B,K,896,57,173]
        6 × { joint time-attention over K streams + MLP ; joint freq-attention over K streams + MLP }
        → back-projection 896→960 → latents z_k [B,K,960,57,173]
 └─ Decoder (slots folded into batch: B·K), shared weights:
        Fusion@960 (stream ⟂ skip SD3) → SU3 960→480 → Fusion@480 (⟂ skip SD2) → SU2 480→240
        → Fusion@240 (⟂ skip SD1) → SU1_k 240→4 (per-slot, affine)
 └─ re-insert zero Nyquist bin → iSTFT (length 176400) → de-normalise
stems [B,K,2,176400]
```

Paper facts behind this flow:
- SD blocks encode the mixture spectrogram, De-Mix expands it into K latent streams, and the decoder walks back up, joining each encoder skip in a Fusion module, then going through SU blocks and an inverse STFT [PAPER §4.2].
- SD and SU blocks are SCNet's, unchanged. SCNet's fusion and separation modules are replaced by Fusion and De-Mix [PAPER §4.2, App.D.2].
- The decoder is shared across slots except for its final per-slot affine output layer. Each slot latent is decoded independently [PAPER §4.1, Fig.3, App.D.3].
- Streams interact with each other only inside De-Mix. In Fusion each stream attends only to itself and the skip [PAPER §4.2].

---

## 3. Normalisation (waveform level)

The paper does not say how input levels are normalised → UNSPECIFIED → our choice (normative for us):
- s = standard deviation of the chunk over both channels and all samples (population std, mean included in the computation).
- x̃ = x / (s + 1e-5). The model runs on x̃.
- Each output stem is multiplied by **s** (no ε) on the way out.
- There is no mean subtraction. This keeps the outputs additive and keeps silence exact.

Consequences, which we test:
- A positive gain on the input scales every output by the same gain (up to float error and the ε term).
- An all-zero chunk gives all-zero stems exactly (s = 0, so the output is multiplied by 0).

---

## 4. Front end (STFT and iSTFT) and frequency bands

### 4.1 STFT
| Item | Value | Tag |
|---|---|---|
| n_fft / window length | 4096 / 4096 | [PAPER Tab.5] |
| hop | 1024 | [PAPER Tab.5] |
| normalised STFT | yes | [PAPER Tab.5] |
| window type | UNSPECIFIED → periodic Hann | our choice |
| normalisation meaning | UNSPECIFIED → forward multiplied by 1/√n_fft, inverse uses the matching scale so that iSTFT(STFT(x)) = x | our choice |
| centring | UNSPECIFIED → centre = true, reflect padding of n_fft/2 on both sides | our choice |
| frames for 176 400 samples | 173 (= ⌊176400/1024⌋ + 1) | [DERIVED from our choice] |
| frequency bins | 2049 one-sided. UNSPECIFIED → drop the Nyquist bin to give **2048**; on output re-insert Nyquist = 0 | our choice |
| complex → channels | The encoder's first stage has 4 channels [PAPER Tab.5], which we read as stereo × (re, im). UNSPECIFIED order → our choice `[L.re, L.im, R.re, R.im]` | [DERIVED] + our choice |
| iSTFT | overlap-add with the same window, window-square-sum normalisation, centre = true, output length fixed to 176 400 | our choice |

### 4.2 Output representation
The paper does not say whether the decoder outputs a mask or the spectrogram itself → UNSPECIFIED. **Our choice: direct complex-spectrogram regression.** The final layer's 4 channels are taken as `[L.re, L.im, R.re, R.im]` of the stem spectrogram (normalised domain), with no mask and no multiplication by the mixture.

Rationale: the additivity objective decodes a *sum of latents* into the mixture [PAPER §4.1, Eq.8]. That only makes sense for a decoder that outputs signal, not a mask.

### 4.3 Band splitting rule (used in every SD/SU stage)
| Item | Value | Tag |
|---|---|---|
| band fractions (low, mid, high) | 0.175 / 0.392 / 0.433 | [PAPER Tab.5] |
| down-sampling stride per band | 1 / 4 / 16 | [PAPER Tab.5] |
| down-sampling kernel per band | 3 / 4 / 16 | [PAPER Tab.5] |
| conv-module depth per band | 3 / 2 / 1 | [PAPER Tab.5] |
| conv-module compression factor | 4 | [PAPER Tab.5] |
| conv kernel (time) | 3 | [PAPER Tab.5] |

Rounding is UNSPECIFIED → our choice. For an input of F bins:
- `low = round(0.175·F)`, `mid = round(0.392·F)`, `high = F − low − mid` (round half away from zero).
- Each band is zero-padded at its top edge up to a multiple of its stride.
- Low band: kernel 3, stride 1, padding 1, so its length is preserved.
- Mid and high bands: kernel = stride, no padding.
- Output bins: `low + ceil(mid/4) + ceil(high/16)`.

Resulting sizes [DERIVED]:

| stage | F_in | bands (lo, mid, hi) | F_out |
|---|---|---|---|
| SD1 | 2048 | 358, 803, 887 | 615 |
| SD2 | 615 | 108, 241, 266 | 186 |
| SD3 | 186 | 33, 73, 80 | **57** (bottleneck) |

SU blocks invert this. Each band gets a transposed conv with the same (kernel, stride). The result is trimmed back to the band length recorded at the matching SD stage, and the bands are concatenated [PAPER App.D.2]. For the low band the transposed conv uses padding 1 so its length is preserved.

---

## 5. Encoder (SD blocks)

Stage dims: **[4, 240, 480, 960]**, so 3 SD blocks [PAPER Tab.5]. Time is never sub-sampled; only frequency is compressed [PAPER App.D.2].

### 5.1 SD block (C_in → C_out), F → F'
Structure from [PAPER App.D.2, Fig.11]; layer details are our choice where marked.
1. Split frequency into low, mid and high (§4.3).
2. For each band: Conv2d(C_in, C_out, kernel = (k_b, 1), stride = (s_b, 1)) with bias, acting on the frequency axis only, then **GELU** (Fig.11 shows GELU after the down-sampling).
3. For each band: a stack of d_b **residual 1-D conv modules** along time, with frequency folded into the batch: tensor `[B·F_b, C_out, T]` (§5.2).
4. Concatenate the bands along frequency, giving F' bins.
5. Mix with one 2-D conv over both axes [PAPER App.D.2]. Kernel UNSPECIFIED → our choice **3×3**, padding 1, with bias, no activation afterwards.
6. The SD output is both the skip for the matching decoder stage and the input to the next stage.

### 5.2 Conv module (UNSPECIFIED internals → our choice)
Used with C = C_out and H = C/4 (compression factor 4). Residual form: `y = x + LayerScale ⊙ f(x)` with:
- GroupNorm(1, C)
- pointwise Conv1d C→2H, then GLU over channels
- depthwise Conv1d over time (H channels, kernel 3, padding 1)
- GroupNorm(1, H), then SiLU
- pointwise Conv1d H→C
- LayerScale: per-channel scale, init 1e-3 (affects training only)

All convs have bias. Parameters per module: 44 640 (C=240), 175 680 (C=480), 696 960 (C=960).

---

## 6. De-Mix (bottleneck separation)

### 6.1 Stated facts
- A linear map expands the deepest encoder output into K streams, one per stem [PAPER §4.2, App.D.1].
- Number of joint attention blocks: 6. Slots K = 12. Stream width C_k = 896 [PAPER Tab.5].
- Each block attends jointly over all K streams, once along time and once along frequency, with an MLP and LayerNorm around each [PAPER §4.2, Fig.3c].
- Slot embedding init std 0.02, slot affine (FiLM) init std 0.5 [PAPER Tab.5]. Per-slot projections, feed-forward weights and slot embeddings tell the slots apart [PAPER App.D.3].
- Joint attention block [PAPER App.D.1, Fig.4a]:
  - each of the m sequences is normalised and projected to its own Q, K and V;
  - the projections are concatenated along the token axis;
  - one bidirectional attention runs over the concatenation;
  - the result is split back into the m sequences and goes through per-sequence feed-forward layers.
- FIS-RoPE (§6.4).

### 6.2 [INCONSISTENT] per-slot dense weights versus the 155.79M total
The text says each De-Mix stream keeps "its own projections and feed-forward weights". Taken literally with C = 896, K = 12, 6 blocks and two attentions per block:
- Q, K, V and output projections alone cost 4·896² ≈ 3.21M per stream per attention.
- 12 streams × 2 axes × 6 blocks × 3.21M ≈ **925M** parameters.

That is six times the stated total of 155 789 552 [PAPER App.E]. Even the whole model budget allows at most about 1.08M per stream-axis-block, which is less than a single 896×896 matrix (0.80M). So the literal reading cannot match Table 5. How the real per-slot weights are parameterised is therefore **UNSPECIFIED**.

**Our resolution (our choice):**
- The large dense weights (QKV, output projection, MLP) are **shared across slots** within each block. That is consistent with D.3, where slots are folded into the batch.
- Slot identity comes from cheap **per-slot parameters**, which Table 5 itself lists:
  1. per-slot additive slot embedding e_k ∈ ℝ^896 (init N(0, 0.02²));
  2. per-slot FiLM (γ_k, β_k) ∈ ℝ^896 × ℝ^896 applied right after expansion (init γ ~ N(1, 0.5²), β = 0);
  3. per-slot LayerNorm affine parameters for every pre-norm in every De-Mix block ("own Norm", Fig.4a caption).
- Together with FIS-RoPE's flat position (which tells slot j's tokens apart from slot k's), this breaks symmetry between the streams.

We also record Option B for possible later ablation (not the default): true per-slot dense weights at a reduced per-stream width of about 270. That fits the budget but contradicts Table 5's C = 896.

### 6.3 De-Mix forward (our concrete design)
Input: b = SD3 output `[B, 960, F3 = 57, T = 173]`, treated as tokens with channel last.
1. `u = Linear(960 → 12·896)(b)` with bias, reshaped to K streams `[B, K, F3, T, 896]`.
2. `h_k = γ_k ⊙ u_k + β_k + e_k`.
3. Repeat 6 times:
   - **Time attention:** for each (b, f), take the sequences `h_1..h_K`, each of length T. Concatenate along tokens (length K·T = 2076), apply per-slot pre-LN to each sequence, then the shared QKV projection and FIS-RoPE with flat position = k·T + t and per-sequence position = t. Run full bidirectional MHSA, apply the shared output projection, split back, and add residually.
   - MLP: per-slot pre-LN, then shared Linear 896→2112, GELU, Linear 2112→896, residual.
   - **Frequency attention:** the same, with sequences of length F3 per (b, t). Concatenated length is K·F3 = 684; flat position = k·F3 + f, per-sequence position = f.
   - MLP as above.
4. Shared final LayerNorm(896), then shared Linear 896→960. This gives the slot latents `z_k`, `[B, K, 960, F3, T]`.

Values that are UNSPECIFIED, with our choices:
- heads 14 × head dim 64;
- MLP hidden size 2112 (chosen to hit the parameter total, §10);
- GELU (tanh-free / erf form);
- pre-norm residual layout;
- LayerNorm ε = 1e-5;
- no dropout at inference;
- softmax scale 1/√64;
- no attention mask and no KV cache.

### 6.4 FIS-RoPE (Flat-Intra-Sequence rotary embedding)
Stated [PAPER §4.2, App.D.1, Fig.4b]:
- RoPE carries two positions:
  1. a flat index along the concatenated token axis;
  2. a per-sequence index that resets at each sequence boundary.
- The head dimension is split between the two.
- Frames at the same instant in different sequences share their per-sequence position.

Our choices (UNSPECIFIED):
- The first half of each head (dims 0..d/2) rotates with the flat position. The second half rotates with the per-sequence position.
- Each half uses standard RoPE with interleaved pairs (2i, 2i+1), θ_i = 10000^(−2i/(d/2)).
- Applied to Q and K only.
- Positions are 0-based.

The same FIS-RoPE is used in Fusion (m = 2).

---

## 7. Decoder (shared trunk S plus per-slot output SU_k)

Stated: Dec_i = SU_i ∘ S [PAPER §4.1]. Stage dims are [960, 480, 240, 4]. Weights are shared across slots at every stage but the last. Joint fusion happens at every decoder stage [PAPER Tab.5]. Slots are folded into the batch [PAPER App.D.3]. The final layer is per-slot and affine, with 265k parameters (0.17 % of the model, 0.87 % of the decoder) [PAPER Tab.5, App.D.2].

### 7.1 Fusion module (one per decoder stage, at widths 960, 480 and 240)
Stated [PAPER §4.2]:
- each decoder stream and the adjacent encoder skip attend jointly over time only, with frequency folded into the batch;
- this replaces SCNet's convolutional fusion;
- the skips are shared by all slots;
- streams do not attend to each other here.

Our concrete design (UNSPECIFIED details):
- Inputs: stream `x` of shape `[B·K, C, F_s, T]` and skip `s` of shape `[B, C, F_s, T]`, broadcast over K.
- Per-slot FiLM on the stream: `x ← γ_k ⊙ x + β_k` (γ init 1, β init 0). Fig.3a labels a FiLM; where exactly it sits is our choice.
- Joint attention with m = 2 sequences, per (b·k, f):
  - the stream has its own LN and Q, K, V projections;
  - the skip has its own LN and K, V projections only;
  - the concatenated length is 2T = 346.
  - FIS-RoPE: flat position (0..2T−1), per-sequence position t.
  - Only the stream's queries are computed, since only the stream continues. This is exactly the stream's half of a full joint attention. The skip's own outputs would be discarded, so its Q, output projection and MLP are omitted.
- Stream output projection, then residual. Then stream MLP (LN → C→4C → GELU → 4C→C), residual.
- Head dim 60, giving 16 / 8 / 4 heads at C = 960 / 480 / 240.

### 7.2 SU blocks
- Per-band ConvTranspose2d(C_in, C_out, kernel = (k_b, 1), stride = (s_b, 1)) with bias, frequency only. Bands are trimmed to the recorded lengths and concatenated [PAPER App.D.2]. No mixing conv.
- **SU3:** 960→480 (shared), then GELU (our choice).
- **SU2:** 480→240 (shared), then GELU (our choice).
- **SU1_k:** 240→4, **one independent copy per slot** (K = 12), with no activation and no norm (affine).

Check [DERIVED]: per slot this is 240·4·(3 + 4 + 16) + 3·4 = 22 092 parameters, and × 12 = **265 104**. That matches the paper's 265 104 exactly [PAPER App.D.2]. It confirms that the last SU has three biased, frequency-only transposed convs from 240 to 4 channels with kernels 3, 4 and 16, and nothing else.

Decoder order:
`z_k → Fusion@960(skip = SD3 out) → SU3 → Fusion@480(skip = SD2 out) → SU2 → Fusion@240(skip = SD1 out) → SU1_k → [B, K, 4, 2048, 173]`.

---

## 8. Post-processing
1. Re-insert a zero Nyquist bin.
2. Convert channels to complex L and R.
3. iSTFT (§4.1) with length 176 400.
4. Multiply by s (§3).
5. Overlap-add across chunks (§1.4).
6. Resample back to the input rate if needed (§1.3).

No Wiener filtering and no residual redistribution (none is described). The stems are not forced to sum to the mixture.

---

## 9. Numerics and determinism
- Reference precision is f32 throughout. The paper ran bf16 for the network body with f32 parameters [PAPER App.L]; for us bf16 is an optional fast path that must match f32 within the TEST-VECTORS tolerances.
- Inference must be deterministic for a given build, device and thread count, with no randomness anywhere. Everything is fixed by weights and input, because the FiLM and embedding initialisation only affects training.
- The only thing that varies with batch size is float reassociation.

---

## 10. Variants and parameter budgets

| Variant | Published | Published config details | Our config |
|---|---|---|---|
| **Paper** (`deformer_paper`, `+adv`) | 155 789 552 trainable [PAPER App.E]; "155.79M" [Tab.5]; 155.8M [README/HF] | everything in Tab.5 | Tab.5 plus our choices above. **155 960 080 (+0.109 %)** |
| **M** (`deformer_m`) | 152.5M [README/HF] | only that it is a "slightly modified configuration of the paper model"; its config file is not public to us | UNSPECIFIED → paper config with De-Mix MLP hidden 1952. **152 517 520 (+0.011 %)** |
| **S** (`deformer_s`) | 46.0M [PAPER App.P; README/HF] | "two encoder and decoder layers, six De-Mix attention layers" [PAPER App.P] | UNSPECIFIED → encoder dims [4, 240, 480], decoder [480, 240, 4], De-Mix 6 blocks, C = 448 (7 heads × 64), MLP hidden 1824, fusion at 480 and 240. **45 936 080 (−0.139 %)** |

Notes:
- **S ambiguity:** "six De-Mix attention layers" could mean 6 blocks (time and frequency attention each) or 3 blocks (6 attention layers). We take 6 blocks, matching the paper model's count.
- **S bottleneck:** 480 channels × 186 bins. Frequency-attention length is K·186 = 2232, time-attention length K·173 = 2076.
- **S and M training:** both were trained by Meta in two stages (≤ 200k pretraining steps, then ≤ 100k adversarial steps, early stopping after 20k steps without validation SI-SDR improvement) [README/HF]. See TRAINING.md.
- **Reference implementation of the counts:** `spec/param_count.py` (MIT). Run `python3 param_count.py` and `python3 param_count.py --shapes`.

### 10.1 Breakdown, paper config (ours)
| Component | Params |
|---|---|
| SD1 4→240 | 809 280 |
| SD2 240→480 | 5 779 200 |
| SD3 480→960 | 23 078 400 |
| **Encoder total** | **29 666 880** |
| De-Mix expansion 960→12·896 | 10 332 672 |
| De-Mix slot embeddings + FiLM | 32 256 |
| De-Mix 6 blocks (shared 14 005 120 + per-slot norms 86 016 each) | 84 546 816 |
| De-Mix final LN + back-projection 896→960 | 862 912 |
| **De-Mix total** | **95 774 656** |
| Fusion@960 / @480 / @240 | 12 941 760 / 3 245 280 / 816 240 |
| SU3 + SU2 (shared) | 13 250 160 |
| SU1 per-slot (12 × 22 092) | 265 104 |
| **Decoder total** | **30 518 544** (per-slot layer = 0.869 % of decoder, 0.170 % of model, matching the paper's 0.87 % / 0.17 %) |
| **Total** | **155 960 080** |

The free knobs were chosen so that three published facts hold together: the total (within 0.11 %), the per-slot layer at 0.17 % of the model, and the same layer at 0.87 % of the decoder. Those knobs are the SD mixing kernel 3×3, conv-module internals, De-Mix MLP hidden 2112, Fusion MLP ratio 4, and K,V-only skip projections in Fusion. The decoder ratio pins the decoder at about 30.5M, which is what fixed Fusion MLP ratio 4.

---

## 11. Reported quality (for later sanity checks only; we have no weights)
cSDR (museval chunk-level, 1 s windows, median per stem; "All" = mean over stems):

| Model | Internal held-out | MoisesDB (11 stems) | Source |
|---|---|---|---|
| Paper | 6.59 dB | 4.40 dB | [PAPER Tab.1] |
| Paper + adversarial FT | 6.98 dB | 4.61 dB | [PAPER Tab.1] |
| Re-measured paper / +adv | 6.56 / 6.96 dB | 4.40 / 4.62 dB | [README] |
| S | 7.36 dB | 4.93 dB | [README] |
| M | 7.88 dB | 5.29 dB | [README] |

Speed: about 4.6× real time on one H100 at bf16, 4 s chunks, 50 % overlap [PAPER App.L].

## 12. Non-goals and open items
- **Non-goal:** loading Meta's checkpoints or matching their state-dict layout. Their file format (`format_version`, `config`, `model`) is known only from the README.
- **Open:** our own weight format. Suggested: safetensors with a JSON config mirroring §10.
- **Open:** Option B for De-Mix (§6.2) and the S ambiguity (§10) can be revisited once we train.

## 13. Summary of every UNSPECIFIED item and its default
| # | Item | Our choice |
|---|---|---|
| U1 | Resampler | windowed-sinc (rubato), both directions |
| U2 | Mono / multichannel input | duplicate then average back / error |
| U3 | OLA window, padding, normalisation | periodic Hann, 50 %, H-padding, divide by weight sum |
| U4 | Level normalisation | divide by chunk std + 1e-5, multiply outputs by std |
| U5 | STFT window, centring, normalisation scale, Nyquist | Hann, centre with reflect padding, 1/√n, drop Nyquist |
| U6 | Channel layout of the 4 spectrogram channels | [L.re, L.im, R.re, R.im] |
| U7 | Mask versus direct output | direct complex regression |
| U8 | Band rounding and padding | round, pad top of band to stride, ceil |
| U9 | Conv-module internals, LayerScale | GN → PW(GLU) → DW3 → GN → SiLU → PW, LayerScale 1e-3 |
| U10 | SD mixing conv kernel, activation placement | 3×3; GELU after down-sampling conv only |
| U11 | De-Mix per-slot parameterisation | shared dense weights plus per-slot embedding, FiLM and LayerNorms (§6.2) |
| U12 | Head counts / head dim | De-Mix 14 × 64; Fusion head dim 60 |
| U13 | MLP widths and activation | De-Mix 2112 (paper), 1952 (M), 1824 (S); Fusion 4×; GELU |
| U14 | FIS-RoPE split and base | half / half, base 10000, interleaved pairs |
| U15 | Fusion internals and FiLM placement | stream Q, K, V and skip K, V; FiLM at Fusion entry |
| U16 | Activation after SU3 and SU2 | GELU |
| U17 | M and S configurations | §10 |
| U18 | LayerNorm ε, attention scale | 1e-5, 1/√d |
