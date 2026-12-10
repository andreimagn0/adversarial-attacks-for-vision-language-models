# Measure clean defense costs

This workflow supports #23. The December 9, 2026 results are in
[issue23_measurements_2026-12-09.md](issue23_measurements_2026-12-09.md), and the
frozen settings are in `configs/selected_defense_settings_2026-12-09.json`.
Current main provides random resizing/padding (#7),
the model wrapper (#8), the VQA scorer (#9), and the result writer (#10).
Run each model separately on the same fixed development IDs for setting selection.
Reserve the fixed evaluation IDs for final measurements after settings are frozen. Use the
same decoding, prompt, precision, image preparation, metric, and seed for baseline
and defended conditions. Calculate paired measurements for each model, encoder,
and seed. Use those measurements to select settings across seeds.

## Collect scored rows

`src.eval.defense_costs.measure_clean_condition` accepts canonical samples as
`(example_id, image, question, answers)` tuples. With the existing defenses, use
canonical floating RGB image tensors shaped `(1, 3, 336, 336)` in `[0, 1]` and
pass the defense object's `.defend` method as the callback. It yields the 14-field JSONL rows
specified in #10. It does not load weights, invent a VQA metric, or resize images.
Use the model wrapper's `answer` method and the shared scorer. A caller can
stream each yielded row directly to #10's `append_result`.

For example, inside the measurement process after loading one model, the shared
metric, and canonical images:

```python
from src.defenses import JPEGDefense
from src.eval.defense_costs import measure_clean_condition
from src.eval.logging import append_result
from src.eval.vqa_metric import vqa_accuracy

# samples: replayable list of (ID, canonical image tensor, question, 10 answers).
# wrapper: one loaded model.
import torch

common = dict(model=wrapper.name, vision_encoder=encoder_name, seed=0,
              synchronize=lambda: torch.cuda.synchronize(wrapper.device))
for name, params, defense in [
    ("none", {}, None),
    ("jpeg", {"quality": 75}, JPEGDefense(quality=75).defend),
]:
    for row in measure_clean_condition(
        samples, wrapper.answer, vqa_accuracy, defense_name=name,
        defense_params=params, defense=defense, **common,
    ):
        append_result("results/clean_costs.jsonl", row)
```

Baseline uses `attack="none"`, `eps=0`, `steps=0`, `adaptive=False`,
`defense="none"`, and `defense_params={}`. Defense timing includes preprocessing,
CPU/device transfers performed by the defense, and model inference. Three warm-up
predictions per condition are excluded. Each example then receives five measured
defense-plus-inference calls, synchronized on both ends of every call.
`latency_ms` stores their median. Set `repetitions` to any positive integer,
including `1` for the previous single-call behavior. Use the same count for
baseline and defended conditions.

The first measured prediction supplies the row's prediction and accuracy.
Score it once after all repetitions, outside timing. Loading, canonical
preparation, scoring, and file I/O are outside the timer. On CPU use
`synchronize=lambda: None`. Stochastic defenses and decoding consume RNG state
during warmup and every repetition. Additional calls can change subsequent
random draws. The caller controls seeding and resets. Record the seed, warmup,
repetition count, RNG policy, and tested commit alongside measurement artifacts.
Collect fresh baseline and defense rows under the same policy when comparing
results. The JSONL row schema stays unchanged.

Run every JPEG quality (50/75/90), blur sigma (0.5/1.0/1.5), and bit depth
(3/4/5), plus the agreed random-resizing settings. Use an explicit
expected-settings JSON list, with one entry per condition, for example:

```json
[
  {"defense": "jpeg", "defense_params": {"quality": 50}},
  {"defense": "jpeg", "defense_params": {"quality": 75}},
  {"defense": "jpeg", "defense_params": {"quality": 90}}
]
```

That example checks JPEG only; it is not the full study grid. Include every
planned setting in the study's settings file before reporting completion. Store
environment versions, tested commit, subset IDs, and stochasticity policy with
the measurement artifacts; the JSONL schema alone does not prove those match.

## Compare and select settings

```bash
python scripts/report_defense_costs.py results/clean_costs.jsonl \
  --settings configs/expected_defenses.json --output-dir results/defense_costs
```

The command writes a CSV, a Markdown table, and
`selected_defense_settings.json`. Each model/encoder/defense gets up to two
settings. A setting must lose at most three percentage points of clean soft
accuracy on every reported seed. Eligible settings are ranked by their lowest
worst-seed accuracy drop, then by canonical parameter values. Latency is reported
as a measurement and does not drive selection. Set `--keep 1` to choose one.
Empty `settings` lists mean no setting passed on all seeds.
An accuracy improvement is eligible. Negative added latency is retained as a
measurement, not clipped to zero.

Every condition must have exactly the same unique example IDs as its baseline.
Unexpected conditions, missing settings, invalid scores, duplicates, and attacked
rows fail the report. Accuracy is the mean soft VQA score over **all** paired
examples, including baseline-incorrect examples. Added latency is the median of
per-example defended-minus-baseline times, not a subtraction of medians. The
report also includes each condition's median total latency and baseline median.
The paired added-latency IQR (75th percentile minus 25th percentile) shows the
spread across examples. It is zero for a single example and does not measure
repeat-run variability.

The selected-settings file is a measured parameter manifest, **not** an experiment
runner configuration. Its `groups` contain model, vision encoder, defense,
and a list of selected `defense_params` objects. Copy each selected object into
the corresponding #24 runner defense entry while preserving the model and seed;
retain that runner's attack, subset, and other required fields. The file records
`"selection_split": "dev"` only when every result row is a development example in
`--manifest` (default `data/subset_vqav2.json`). After new runs, review and commit
the selection manifest under `configs/` and post the table on #23.

## Verify the workflow

```bash
python -m unittest tests.test_defense_costs -v
```

The optional developer command
`python scripts/check_defense_cost_mutations.py --report /tmp/defense-cost-mutations.json`
first requires a passing test baseline, then tests 29 explicit
source changes in disposable copies. It challenges percentage-point units,
paired latency, grid completeness, grouping, selection, synchronization, warm-up,
scoring inputs, and report defaults. The optional report records each source hash,
replacement, test log, and outcome. Invalid mutations and timeouts are separate
from caught mutations. This focused campaign does not measure whole-project
mutation coverage or replace real model/GPU measurements.
Any survivor, invalid variant, or timeout makes the command fail.
