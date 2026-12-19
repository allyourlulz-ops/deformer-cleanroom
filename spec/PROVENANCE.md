# Provenance: DeFormer clean-room spec

Spec writer: Hark (spec-writer subagent). Date: 2026-12-18 (America/Toronto), which is 2026-12-19 UTC.
Licence of these documents and of the reimplementation: **MIT** (MIT only; the earlier "MIT OR Apache-2.0" plan was replaced by the user's decision on 2026-12-18).

## Sources opened

All times are approximate UTC.

| # | URL | Accessed | What was used |
|---|---|---|---|
| 1 | https://arxiv.org/pdf/2612.27220 (text extraction, pre-fetched into the project's tool-results store) | fetched 2026-12-19 ≈02:25Z; read ≈02:31Z | Full paper text: §1–6 and App. A–P |
| 2 | https://facebookresearch.github.io/DeFormer/ | ≈02:33Z | Title and description only. The page renders client-side and gave no technical content |
| 3 | https://github.com/facebookresearch/DeFormer (rendered repository landing page, **README section only**) | ≈02:33Z | Stem identifiers, checkpoint names and parameter counts (155.8M / 46.0M / 152.5M), S/M two-stage training note, performance tables, licence statement (CC-BY-NC 4.0) |
| 4 | https://huggingface.co/facebook/DeFormer (model card) | ≈02:33Z | Same facts as #3, plus: 44.1 kHz stereo, 4 s windows, overlap-add for any length, resampling of other rates |
| 5 | https://arxiv.org/abs/2612.27220 | ≈02:33Z | Abstract, version (v1, 16 Dec 2026), and the paper's licence: **CC BY-NC-SA 4.0** |
| 6 | https://arxiv.org/html/2612.27220v1 | ≈02:34Z | arXiv's HTML rendering of the same paper (#1), used only to read equations, Table 5 and the App.O learning rate cleanly |

Source #6 is the same document as the allowed paper source in another rendering. No other page was opened.

## Not opened (clean-room statement)
- **No source file from the facebookresearch/DeFormer repository was opened.** That covers `deformer/`, `configs/` (including `configs/model/deformer_s.yaml` and `deformer_m.yaml`), `tests/`, `scripts/`, `tools/`, `assets/`, `pixi.toml`, `pixi.lock`, `pyproject.toml`, CHANGELOG, LICENSE, CITATION and every other file. raw.githubusercontent.com, forks, issues, pull requests and code-search results were not opened either.
- The landing page in #3 shows the repository's file *names* next to the README. Those names were seen and were not followed.
- **No checkpoint was downloaded or inspected**: not `deformer_paper.pt`, `deformer_paper_adv.pt`, `deformer_s.pt`, `deformer_m.pt` or `checksums.sha256`. No Hugging Face file listing was opened.
- No third-party reimplementation was consulted.

## Background knowledge
- **SCNet (Tong et al., ICASSP 2024)** is cited by the paper as the source of the SD and SU blocks. No SCNet source was opened in this session. Our SD/SU description comes from the DeFormer paper's own App.D.2. Where it is silent (conv-module internals, mixing-conv kernel), the choices in SPEC §5 are our own, marked UNSPECIFIED → our choice. They are generic designs (GLU/depthwise conv modules, 3×3 convs), not copied code.
- RoPE, AdamW, STFT, mel filterbanks and multi-scale STFT discriminators are standard public techniques.

## Text reuse
The paper is CC BY-NC-SA 4.0. These documents paraphrase it. They reproduce only short equations, numeric hyper-parameters, the stem order and the taxonomy facts, which are needed for interoperability and are facts rather than expression. Each item is cited by section, table or appendix.
