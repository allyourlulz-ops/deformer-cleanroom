# DeFormer clean-room: training recipe (for later use)

Licence: MIT. Sources and tags are as in SPEC.md. Nothing here is needed for inference. It records what the paper states about training so that a later training effort can start from it. Items marked UNSPECIFIED carry our chosen default.

## 1. Data and mixture construction

**Corpus (paper).** Internal and not released [PAPER §3, App.K]:
- 15 289 stemmed songs, split by artist into 13 741 train / 783 validation / 765 evaluation.
- Labels come from three expert annotators per stem. A family is kept when at least 2 of the 3 named it.
- 98 fine labels map to 19 families, which map to 12 slots [PAPER App.A, B].

We will need our own corpus. MoisesDB can only serve as an evaluation set: it is small, and its licence must be checked separately.

**Activity detection [PAPER App.E].**
- Spectral detector on a 2048-point STFT with hop 1024.
- A frame is active when it is within 35 dB of the stem's own peak and above −60 dBFS.
- Active regions closer than 2.0 s are merged. Regions shorter than 0.25 s are dropped.
- How a frame's level is measured is UNSPECIFIED → our choice: frame energy summed over bins and channels, in dB.

**Anchor sampler [PAPER §3, App.E].**
1. Draw the anchor stem type uniformly over the 12 types.
2. Draw a song containing that type. How the song is chosen is UNSPECIFIED → our choice: uniform over songs that contain an active stem of that type.
3. Draw a 4.0 s window uniformly in time inside the anchor stem's active regions.
4. Every other stem of the same song whose activity overlaps the window joins the mix. No minimum overlap is required, and there are at most 20 stems per example.
5. Same-slot stems are *not* pre-summed into one reference. Grouping happens in the loss (§2.4).
6. With probability p_mix = 0.10, fill slots the song leaves empty:
   - draw the number of slots to fill uniformly (range UNSPECIFIED → our choice: 1 to the number of empty slots);
   - each filled slot takes a stem from a different song not already used in this mix;
   - each added stem is cropped from its own active regions.

**Augmentation [PAPER App.E].**
- Time stretch on 25 % of examples, factor drawn from [0.8, 0.9] ∪ [1.1, 1.2]. The algorithm is UNSPECIFIED → our choice: a phase-vocoder or resampling-free stretch applied per stem before summing, with the same factor for all stems.
- Leading or trailing silence of 0.05–0.5 s on 10 % of examples.
- Gain, polarity and channel-swap augmentation are not mentioned for the 12-stem run. Per-stem polarity augmentation is mentioned only for the MUSDB K=4 run [PAPER App.O].

**Mixture.** The mixture is the sum of the stems in the example. Any mixture-level normalisation during training is UNSPECIFIED → our choice: the same per-example std normalisation as at inference (SPEC §3), applied inside the model.

## 2. Objective

Notation:
- 𝒫 = slots present in the mix; 𝒜 = absent slots (all slots not in 𝒫).
- ‖·‖₁ = mean absolute value over all axes.
- α^i_L = per-stem, per-loss scale.

### 2.1 Reconstruction [PAPER §4.3.1, Eqs. 3–5, App.H]
- **ℓ₁:** for each present slot i, α^i_ℓ1 · ‖û − u‖₁ on the waveform. Sum over present slots and divide by |𝒫|.
- **ℓ_mel:**
  - α^i_mel · ‖P(û) − P(u)‖₁, where P is the mel power spectrogram;
  - single resolution: n = 1024 Hann window, hop n/4 = 256, F = 64 mel bands;
  - "averaged over rows" [App.H]. UNSPECIFIED → our choice: average over channels.
  - Also UNSPECIFIED → our choice: Slaney mel scale, f_min 0, f_max 22 050 Hz, power = magnitude².
- **ℓ_cstft (Eq. 4):** for each pair, α^i_cstft times the mean over n ∈ {512, 1024, 2048} of √(mean over channels, bins and frames of |X_n(û) − X_n(u)|²). Here X_n is the complex STFT with a Hann window and hop n/4. Sum over pairs and divide by |𝒫|.
- **L_recon** = ℓ₁ on all present slots + ℓ_mel and ℓ_cstft on a subset 𝒫′ ⊆ 𝒫:
  - 𝒫′ is a uniform sample of **2 present slots per example** [App.E];
  - each term is normalised over the rows it actually saw.
- Rarer stems get larger α^i_L [§4.3.1]. The values are UNSPECIFIED → our choice: α^i = clip((median_hours / hours_i)^0.5, 1, 4). hours_i is the activated hours of slot i in the training set.

### 2.2 Regularisers [PAPER §4.3.2, Eqs. 6–8]
- **Remix consistency:** L_remix = ℓ₁ + ℓ_mel + ℓ_cstft between Σ_{i∈𝒫} ŵ_i and the mixture. Absent slots are excluded from the sum.
- **Absent leakage:** L_absent = (α_absent / |𝒜|) · Σ_{j∈𝒜} ‖P(ŵ_j)‖₁ / ‖P(mixture)‖₁, with P the mel power spectrogram at n = 1024. It equals 1 when a slot emits the whole mixture's energy and 0 when the slot is silent. The ε in the denominator is UNSPECIFIED → our choice: 1e-8.
- **Additivity (optional, indicator 𝕀):**
  - ŵ_Σ = (1/|𝒫|) Σ_{i∈𝒫} Dec_i(Σ_{j∈𝒫} z_j);
  - L_add = ℓ₁ + ℓ_mel + ℓ_cstft between ŵ_Σ and the mixture;
  - the summed latent goes through the shared trunk *with the mixture's own skips*, then through each present slot's output layer.
  - In the paper it leaves cSDR unchanged (6.63 → 6.59) and is kept for downstream recombination [§5.4]. It is on in the reported model.
- **Overall:** L = L_recon + L_remix + L_absent + 𝕀·L_add (Eq. 9). The terms are never summed directly; they go through the gradient balancer (§2.3).

### 2.3 Gradient balancer [PAPER §4.3.3, App.E.1, Eq. 11; after Défossez et al. 2023]
- Every term is a function of one tensor y: the stacked per-slot estimates, plus one extra row for ŵ_Σ when L_add is on.
- For each bucket b, g_b = ∂L_b/∂y. Then
  G = Σ_b N · g_b / EMA(‖g_b‖) · α_b / Σ_b′ α_b′,
  and G is back-propagated into the model.
- Reference norm N = 1.0 per batch item. EMA decay 0.999.
- **Bucket weights:**

| Bucket | Weight |
|---|---|
| ℓ₁ | 1.0 |
| ℓ_mel | 1.0 |
| ℓ_cstft | 2.0 |
| L_absent | 0.14 |
| L_remix | 1.0 |
| L_add | 0.5 |
| **Sum** | **5.64** (ℓ_cstft gets about 35 % of each update) |

- A disabled term is removed from the bucket set, not given weight 0.
- How ‖g_b‖ is computed is UNSPECIFIED → our choice: L2 norm per batch item, averaged over the batch.
- EMA bias correction is UNSPECIFIED → our choice: yes, Adam-style.

### 2.4 Multi-label grouping [PAPER App.H, Eq. 12]
- Build the bipartite graph between stems and slots: an edge joins a stem to each slot its labels fold into.
- For each connected component (stem set A, slot set S_A), compare Σ_{s∈S_A} ŵ_s against Σ_{k∈A} w_k.
- Every loss term uses these grouped pairs. Two singly-labelled stems in the same slot are summed into one reference.
- Slots no stem reaches are absent.

### 2.5 Outlier trimming [PAPER App.E]
- Each present row's loss is down-weighted by min(1, τ/L_row).
- τ is a running statistic: the 0.95 quantile of family-normalised per-row losses across all ranks, applied one step stale.
- The per-family and pooled medians used for that normalisation are tracked with an EMA of decay 0.99.
- Trimming is off for the first 500 steps and waits for 200 observations of a family before acting.
- At most 4096 rows enter the quantile. In the reported run τ settled near 3.5.
- How "family-normalised" is defined is UNSPECIFIED → our choice: the row loss divided by that family's running median, times the pooled median.

## 3. Optimisation, paper model [PAPER App.E, App.L]

| Item | Value |
|---|---|
| Optimiser | AdamW, β = (0.9, 0.99), ε = 1e-8, weight decay 0 |
| Learning rate | peak 3e-4 |
| Schedule | 2000-step linear warm-up (shape UNSPECIFIED → linear), hold, cosine decay to 0 from step 100 000 to 150 000 |
| Steps | 150 000 |
| Batch | 256 examples of 4 s |
| Gradient clipping | max norm 1.0 |
| Precision | bf16 autocast, no loss scaler, no EMA of weights |
| Compute | about 5×10²¹ FLOPs, about 11k H100 GPU-hours (64 GPUs for 23k steps, then 128 GPUs), about 101 h wall-clock |
| Weight initialisation | UNSPECIFIED → our choice: framework defaults (Kaiming-uniform conv/linear); slot embedding N(0, 0.02²); FiLM γ ~ N(1, 0.5²), β = 0 (Tab.5 stds) |

## 4. Adversarial refinement [PAPER §4.3.3, App.L]
- After stage 1, fine-tune for **50k steps** with the Eq. 9 terms *plus* discriminator-based adversarial and feature-matching losses (following Défossez et al. 2023).
- Fine-tuning uses **single-label examples** only.
- Cost about 5k GPU-hours (40 h on 128 GPUs). Gain about +0.39 dB internal and +0.21 dB on MoisesDB [§5.4, App.N].
- UNSPECIFIED → our choices:
  - discriminator: multi-scale STFT discriminator with 5 scales, windows {2048, 1024, 512, 256, 128}, hop w/4;
  - losses: hinge adversarial loss and relative-L1 feature matching;
  - extra balancer buckets: adversarial 3.0, feature matching 3.0;
  - discriminator optimiser: AdamW 3e-4, β = (0.5, 0.9);
  - generator learning rate: constant 3e-5;
  - one discriminator step per generator step.

## 5. Variant recipes
- **S and M (released) [README/HF]:**
  - stage 1: supervised pretraining for at most 200k steps;
  - stage 2: adversarial fine-tuning for at most 100k steps;
  - early stopping after 20k updates without validation SI-SDR improvement in each stage.
  - Batch size and learning rate are UNSPECIFIED → our choice: S uses batch 128 at lr 3e-4 (from the S full-corpus run below); M uses the paper values.
- **S, balanced 14 h-per-stem experiment [PAPER App.P]:**
  - batch 64, lr 1.5e-4, at most 100k steps;
  - validate every 1k steps, stop after 5k steps without improvement (best checkpoint at 41k);
  - p_mix = 0.30, and single-stem examples are always complemented;
  - drums and pitched percussion are removed from half of the sitar examples.
- **S, full corpus [PAPER App.P]:** batch 128, lr 3e-4, 100k steps.
- **K=4 on MUSDB18-HQ [PAPER App.O]:**
  - AdamW at constant lr 3e-5 (confirmed in the arXiv HTML rendering), batch 64;
  - up to 1000 epochs, early stopping on validation SI-SDR with patience 25;
  - augmentations: time stretch, tail silence, per-stem polarity;
  - the 12-stem hyper-parameters are reused unchanged.

## 6. Evaluation protocol [PAPER §5.1, App.F, M]
- **cSDR:** museval v0.4.1, 1 s windows, median per (item, stem). "All" is the mean over slots.
- **MoisesDB subset:** 304 four-second windows. The segment list belongs to Meta's release and is not used by us without a licence review.
- **Bootstrap:** 4000 replicates; song-clustered intervals; paired bootstrap for comparisons between systems.
- **Silence metrics:**
  - PES on exactly-zero target frames, using frame energy 10·log10(Σx² + 1e-12) over 1 s non-overlapping frames per channel;
  - miss and false-activation rates at −60 dBFS RMS.
