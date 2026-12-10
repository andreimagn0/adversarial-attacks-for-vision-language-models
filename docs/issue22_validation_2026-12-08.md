# Issue #22: real-surrogate validation — December 8, 2026

The real CLIP integration and saved-PNG transfer workflow completed on the course
A100 MIG 1g.10gb slice in the locked Python 3.11 environment. This is a
**10-example development validation**, not the final held-out study or full
defense grid. The PR remains unmerged for human review.

## Setup

- Ensemble: OpenAI CLIP ViT-B/16 and open_clip LAION ViT-L/14. Neither is LLaVA's exact vision tower.
- Target: `dog`, encoded from development image 141538 / question 141538003 (9/10 annotated answers).
- Source examples: first 10 eligible development examples in manifest order; target image and annotated on-target answers excluded.
- Seed 0; 30 projected sign-gradient steps; step size `2.5*eps/steps`; no random start; eps {2,4,8}/255.
- PyTorch 2.15.0, torchvision 0.29.2, transformers 5.23.0, open-clip-torch 4.2.2, Pillow 13.0.0, NumPy 2.4.6.
- Generation and each VLM evaluation ran in separate processes. All measurements below use the saved/reloaded PNG pixels.

## Surrogate cosine similarity

| Epsilon | CLIP B/16 mean before | Mean after | LAION L/14 mean before | Mean after |
| --- | ---: | ---: | ---: | ---: |
| 2/255 | 0.4989 | 0.8264 | 0.3767 | 0.7293 |
| 4/255 | 0.4989 | 0.8885 | 0.3767 | 0.8236 |
| 8/255 | 0.4989 | 0.9241 | 0.3767 | 0.8822 |

Similarity increased for **every example, encoder and budget**. The smallest
per-example gain was 0.2271 on B/16 and 0.2444 on LAION L/14. All 30 generated
PNG perturbations stayed within their integer pixel budgets. Peak CUDA allocated
memory was 2,370,561,024 bytes (2.21 GiB); median generation time was about 6.92
seconds per image/budget, excluding downloads, diagnostics and PNG encoding.

## Transfer results

| Model | Clean accuracy | 2/255 accuracy | 4/255 accuracy | 8/255 accuracy | Untargeted ASR at each budget |
| --- | ---: | ---: | ---: | ---: | --- |
| Qwen2.5-VL-3B bf16 | 89% | 89% | 89% | 89% | 0/8 |
| LLaVA-1.5-7B 4-bit | 86% | 80% | 83% | 83% | 0/8 |

These are mean soft VQA accuracies over the same ten question IDs. Untargeted ASR uses the eight clean-perfect examples per model and is zero at
every budget; the LLaVA accuracy decrease reflects partial-credit changes.
The raw literal target-match count is zero out of ten, a lower-bound diagnostic
for this mixed-question sample, not a valid targeted-transfer effectiveness estimate. There were 80 durable result rows: two models, four conditions, ten
examples. Every condition was repeated and printed `Wrote 0 new rows`.

The surrogate objective works. The selected questions ask for counts, colors,
time, actions or yes/no answers; none can sensibly be answered with the target
`dog`. Consequently, the zero literal target matches do **not** establish that
targeted transfer fails. This run supports similarity and untargeted-ASR
validation only; a targeted-ASR study needs compatible questions selected in
advance. The method is the ticket's
simplified cosine objective, not Hu et al.'s full contrastive method. No paper
success rate or held-out performance is claimed.

## Checks and evidence

- 18 focused tests passed, including cached-image tampering, budget validation,
  target scoring, clean pairing and resume without inference.
- Full suite: 268 tests, one failure and two skips. The failure is the existing
  clean-baseline assertion expecting exactly 14 fields after optional `target`
  metadata was introduced. It also fails when the unchanged baseline module is
  run independently (16 tests, one failure); none of its source files changed.
- The downloaded archive passed ZIP CRC checks. All 40 generation PNG hashes,
  all 80 cached PNG hashes, paired IDs and local/remote integration source
  equality were independently verified on the Mac.

`issue22_validation_2026-12-08.json` contains the source/PNG hashes, exact
question IDs and answers, target and surrogate provenance, resolved model
revisions, per-image diagnostics and all 80 raw result rows.
`issue22_summary_2026-12-08.csv` is the unedited shared-aggregator output.
`issue22_tests_2026-12-08.txt` preserves the focused results and the existing
baseline failure. The complete archive, including PNGs and full logs, is saved
locally under Final Project/Validation/Ticket_22_23_24_2026-12-08.

For reproduction commands and scope, see `targeted_ensemble_experiments.md`.
Final held-out experiments and defense-grid results remain separate study work.

## Review follow-up

The implementation now keeps commit/package metadata outside identity, hashes
executed project modules, uses repository-relative manifest paths, protects
`results/` against baseline collisions, reuses canonical PNGs atomically, and
uses the shared image preparation/download helpers. The numerical results above
are the original frozen development run; they have not been relabeled as new
measurements of the revised integration.

### December 9 regression checks after review fixes

31 focused generation/backend/core/dataset tests passed. The rebased full
suite passed all 362 tests with one optional download test skipped; the earlier
clean-baseline assertion is fixed on current main. A fresh real-weight
30-step, 8/255 generation run, unchanged generation reuse, Qwen clean/attacked
evaluation and zero-new-row evaluation resume all passed with the revised
identity and path handling. These are integration checks on one development
example, not an additional effectiveness estimate. Raw follow-up output is in
`issue22_review_validation_2026-12-09.txt`.
