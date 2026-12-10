# Issue #23: measured clean-defense costs, December 9, 2026

Completed on the course A100 MIG 1g.10gb slice. Both models use the same 50 development question IDs, seed 0, a fresh clean baseline, and every implemented preset: JPEG 50/75/90, blur sigma 0.5/1.0/1.5, bit depth 3/4/5, and random resize/pad [0.9,1.1].

Each model has 550 durable rows: 50 examples across 11 conditions. Three warmup calls per condition are excluded. Latency is the median of five synchronized defense-plus-inference predictions per example. The first measured prediction supplies the soft VQA score. Canonical images start on the model device; wrapper transfers and defense work are inside timing. Model loading, image preparation, scoring and file I/O are outside timing.

Random resize/pad uses one fixed draw per example, derived from SHA256(seed, question ID), repeated for timing and independent of resume/order. This measures a fixed-draw policy, not expected accuracy over many transforms. Model and processor snapshots, source/image hashes, package versions, and exact IDs are in the identity files.

Clean development accuracy: Qwen 83.6%; LLaVA 81.6%. These are separate from the 200-example evaluation baselines (77.4% and 73.85%).

## Measured comparisons

### qwen

| Model / encoder / seed | Defense | Parameters | N | Clean accuracy | Drop (pp) | Added latency (ms) | Added latency IQR (ms) | Selected |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | bit_depth | {"bits": 3} | 50 | 82.60% | 1.000 | 0.259 | 0.240 | no |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | bit_depth | {"bits": 4} | 50 | 84.40% | -0.800 | 0.291 | 0.194 | yes |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | bit_depth | {"bits": 5} | 50 | 85.60% | -2.000 | 0.288 | 0.218 | yes |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | gaussian_blur | {"sigma": 0.5} | 50 | 85.00% | -1.400 | 0.587 | 0.255 | yes |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | gaussian_blur | {"sigma": 1.0} | 50 | 83.00% | 0.600 | 0.603 | 0.894 | yes |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | gaussian_blur | {"sigma": 1.5} | 50 | 75.60% | 8.000 | 0.584 | 0.180 | no |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | jpeg | {"quality": 50} | 50 | 84.60% | -1.000 | 3.280 | 1.594 | no |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | jpeg | {"quality": 75} | 50 | 85.00% | -1.400 | 5.762 | 0.348 | yes |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | jpeg | {"quality": 90} | 50 | 89.20% | -5.600 | 4.083 | 2.403 | yes |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | random_resize_pad | {"scale_range": [0.9, 1.1]} | 50 | 82.40% | 1.200 | 0.501 | 0.150 | yes |


### llava

| Model / encoder / seed | Defense | Parameters | N | Clean accuracy | Drop (pp) | Added latency (ms) | Added latency IQR (ms) | Selected |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | bit_depth | {"bits": 3} | 50 | 80.40% | 1.200 | 0.266 | 0.286 | yes |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | bit_depth | {"bits": 4} | 50 | 76.40% | 5.200 | 0.296 | 0.275 | no |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | bit_depth | {"bits": 5} | 50 | 80.20% | 1.400 | 0.220 | 0.330 | yes |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | gaussian_blur | {"sigma": 0.5} | 50 | 79.80% | 1.800 | 1.216 | 1.479 | yes |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | gaussian_blur | {"sigma": 1.0} | 50 | 79.00% | 2.600 | 0.812 | 1.687 | yes |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | gaussian_blur | {"sigma": 1.5} | 50 | 78.20% | 3.400 | 0.988 | 1.398 | no |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | jpeg | {"quality": 50} | 50 | 79.80% | 1.800 | 3.409 | 1.672 | yes |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | jpeg | {"quality": 75} | 50 | 80.00% | 1.600 | 3.445 | 1.849 | yes |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | jpeg | {"quality": 90} | 50 | 79.40% | 2.200 | 3.809 | 1.222 | no |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | random_resize_pad | {"scale_range": [0.9, 1.1]} | 50 | 79.60% | 2.000 | 1.256 | 1.324 | yes |


## Selection and limits

`configs/selected_defense_settings_2026-12-09.json` freezes up to two settings per defense and model within a 3 percentage-point clean-accuracy loss budget. Eligible settings rank by lowest accuracy loss, then canonical parameter values. Latency does not drive selection. An eligible setting can remain unselected because two others rank ahead of it.

Conditions run in sequential blocks (baseline first, then each setting), so slow drift between blocks lands in added latency. Treat differences of a few milliseconds as noise: for example, JPEG q75 adds 5.762 ms on Qwen but 3.445 ms on LLaVA for the same CPU operation, and Qwen's JPEG costs are not monotonic in quality (q50 3.280, q75 5.762, q90 4.083 ms).

Gaussian sigma 1.5 exceeds the budget on both models (Qwen loses 8.0 pp; LLaVA loses 3.4 pp). LLaVA 4-bit quantization to 4 color bits loses 5.2 pp and is ineligible. Some settings improve Qwen development accuracy; this small development sample does not establish a population-level benefit.

These are clean-cost and development-selection measurements only. Attack-defense robustness, adaptive comparisons, and held-out evaluation are later study work (#29/#30), not claims made by this ticket.

## Evidence and reproduction

Raw rows and report outputs: `docs/evidence/issue23/{qwen,llava}/`. The full frozen source/image/log archive is saved locally as `Final Project/M2 Completion/evidence/issue23/M2_Defense_Study_2026-12-09.zip` (ZIP CRC verified). All recorded source hashes, image hashes, paired IDs, report arithmetic and selected settings were independently checked from the archive.

Qwen measurement loop wall time (warmups, timed calls, scoring and writes, excluding model load): 615.22 seconds; peak allocated memory 7,609,345,024 bytes. LLaVA measurement loop wall time: 1570.31 seconds; peak allocated memory 5,413,372,416 bytes. Workflow launched December 9 20:57:13 Pacific and finished 21:36:01 Pacific, including preparation and reporting.

Run from the checkout root with the pinned revisions in each identity file:

```sh
python -m scripts.run_clean_defense_study --model qwen2.5-vl-3b --split dev --n 50 --threads 4 --revision 66285546d2b821cf421d4f5eb2576359d3770cd3 --processor-revision 66285546d2b821cf421d4f5eb2576359d3770cd3 --output artifacts/issue23/dev/qwen
python -m scripts.run_clean_defense_study --model llava-1.5-7b-4bit --split dev --n 50 --threads 4 --revision b234b804b114d9e37bb655e11cbbb5f5e971b7a9 --processor-revision b234b804b114d9e37bb655e11cbbb5f5e971b7a9 --output artifacts/issue23/dev/llava
python scripts/report_defense_costs.py artifacts/issue23/dev/qwen/results.jsonl --settings artifacts/issue23/dev/qwen/expected_settings.json --output-dir artifacts/issue23/dev/qwen/report
```

These runs executed source from the #22 branch before it was squash-merged: the recorded `source_sha256` values for `src/models/qwen.py` and `src/models/__init__.py` match commit f71f9c8, and `src/eval/dataset.py` matches 854e736. Changes since then are additive (7B loaders and stricter image downloads); the 3B loader moved into a shared helper with identical settings, and the LLaVA loader is unchanged.

A rerun into an existing output directory reuses the model and processor commits in its `identity.json` for any `--revision`/`--processor-revision` that is omitted or a branch name, so resuming does not depend on the Hub's default branch. Pending work must run on the same GPU type and `--threads` as recorded in `hardware.json`.

Held-out evaluation accepts only the frozen selection file, filtered to the model:

```sh
python -m scripts.run_clean_defense_study --model qwen2.5-vl-3b --split eval --n 200 --settings configs/selected_defense_settings_2026-12-09.json --revision 66285546d2b821cf421d4f5eb2576359d3770cd3 --output artifacts/issue23/eval/qwen
```

The original runs predate `hardware.json`, and neither `identity.json` nor `status.json` records `--threads`. The commands as originally documented did not pass it, which means the script default of 4; the commands above now pass it explicitly.

Fresh source changes intentionally require a new output directory. The original completed runs remain frozen. Reproduction on newer hardware/software may change timings or predictions.
