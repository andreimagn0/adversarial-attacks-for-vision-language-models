# Real-surrogate development validation, December 9

Fresh frozen-source run: 21:46:30–21:56:24 Pacific, 9m54s, A100 80GB MIG 1g.10gb. Ten development questions, seed 0, 30 steps, epsilon 2/4/8 pixel levels; target image/question 141538003 (dog). This is the simplified mean-cosine attraction objective documented in targeted_ensemble.md, not a reproduction of the full Hu contrastive method.

| Epsilon /255 | CLIP B/16 mean cosine before → after | LAION L/14 before → after |
|---|---|---|
|2|0.4989 → 0.8290|0.3767 → 0.7325|
|4|0.4989 → 0.8847|0.3767 → 0.8224|
|8|0.4989 → 0.9255|0.3767 → 0.8818|

All 30 saved adversarial PNG SHA256 hashes match their diagnostics; recorded pixel budgets are within epsilon. Checkpoint weight digests, target/source identity, question IDs, and exact frozen source are in [raw evidence](evidence/issue22/2026-12-09/). The final reconciled source receives a separate integration check; these measurements retain their original source identity.

Both target VLMs evaluated the same ten questions at clean/2/4/8, producing 80 rows. Qwen VQA scores were 89% throughout; LLaVA scores were 86%, 80%, 83%, 80%. No dog target hits were observed. The questions have mixed answer types, so this is a transfer diagnostic, not a valid targeted-ASR effectiveness study. A question-compatible target protocol and held-out evaluation remain research work for the final grid.

Generation resume reused all cached PNGs; each of eight transfer resumes wrote zero new rows. The complete reconciled CPU suite passed 388 tests (6 skipped); original frozen-run suite passed 371 (6 skipped). Loading is excluded from inference timing even with warmup=0, and completed resumes do not load the VLM.

Final reconciled-source GPU check completed 22:02:27–22:05:05 Pacific: one real-surrogate example, Qwen transfer, plus the course PGD integration. Both transfer and course restarts wrote zero rows. [Passing final integration evidence](evidence/issue22/final-integration-2026-12-09/). Concurrent revision-only pinning was reconciled by retaining the tested, stronger model-and-processor pin implementation.

After merging current main (including 7B support and white-box sweep), 413 tests passed (6 skipped) at fd5e142 on the GPU server; this is a historical record, and later commits on this branch changed the suite. Fresh real GPU compatibility workflow ran 22:10:48–22:12:32 Pacific, including surrogate generation/reuse, Qwen transfer/restart and Qwen PGD/defense integration/restart. [Current-main compatibility evidence](evidence/issue22/main-compatible-2026-12-09/).
