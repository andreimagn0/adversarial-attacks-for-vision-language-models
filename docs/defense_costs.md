# Measure clean defense costs

This workflow supports #23. No study measurements or chosen defense settings are
committed here. The full measurement run still needs #7 (random resizing/padding),
#11 (both models' clean baselines), the shared VQA metric (#9), and the model/data
interfaces. Run each model separately on the same fixed evaluation IDs. Use the
same decoding, prompt, precision, image preparation, metric, and seed for baseline
and defended conditions. Do not pool models, encoders, seeds, or different subsets.

## Collect scored rows

`src.eval.defense_costs.measure_clean_condition` accepts canonical samples as
`(example_id, image, question, answers)` tuples. With the existing defenses, use
canonical floating RGB image tensors shaped `(1, 3, 336, 336)` in `[0, 1]` and
pass the defense object's `.defend` method as the callback. It yields the 14-field JSONL rows
specified in #10. It does not load weights, invent a VQA metric, or resize images.
Use the pending model wrapper's `answer` method and the agreed scorer when those
dependencies merge. A caller can stream each yielded row directly to #10's
`append_result`, preserving completed examples if a GPU session stops.

For example, inside the measurement process after loading one model, the shared
metric, and canonical images:

```python
from src.defenses import JPEGDefense
from src.eval.defense_costs import measure_clean_condition

# samples: replayable list of (ID, canonical image tensor, question, 10 answers).
# wrapper: one loaded model; vqa_accuracy: the shared #9 scorer.
# append_result: the shared #10 writer. These dependencies are not yet on main.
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
predictions per condition are excluded; both ends of each measured prediction
are synchronized. Loading, canonical preparation, scoring, and file I/O are
outside the timer. On CPU use `synchronize=lambda: None`. The caller controls
stochastic-defense seeding; warm-up also consumes that generator. Reconstruct or
reset generators consistently for reproducible runs and record the policy.

Run every JPEG quality (50/75/90), blur sigma (0.5/1.0/1.5), and bit depth
(3/4/5), plus the agreed random-resizing settings once #7 merges. Use an explicit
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
`selected_defense_settings.json`. Selection is per model/encoder/seed/defense:
up to two settings with at most three percentage points of clean soft-accuracy
loss, ranked by added latency, then accuracy loss, then parameter values. Set
`--keep 1` to choose one. Empty `settings` lists explicitly mean no setting passed.
An accuracy improvement is eligible. Negative added latency is retained as a
measurement, not clipped to zero.

Every condition must have exactly the same unique example IDs as its baseline.
Unexpected conditions, missing settings, invalid scores, duplicates, and attacked
rows fail the report. Accuracy is the mean soft VQA score over **all** paired
examples, including baseline-incorrect examples. Added latency is the median of
per-example defended-minus-baseline times, not a subtraction of medians. The
report also includes each condition's median total latency and baseline median.

The selected-settings file is a measured parameter manifest, **not** an experiment
runner configuration. Its `groups` contain model, vision encoder, seed, defense,
and a list of selected `defense_params` objects. Copy each selected object into
the corresponding #24 runner defense entry while preserving the model and seed;
retain that runner's attack, subset, and other required fields. After real runs,
review and commit the measured selection manifest under `configs/` and post the
table on #23. Those steps remain blocked and are not represented by fixture tests.

## Verify the workflow

```bash
python -m unittest tests.test_defense_costs -v
python scripts/check_defense_cost_mutations.py --report /tmp/defense-cost-mutations.json
```

The mutation command first requires a passing test baseline, then tests 26 explicit
source changes in disposable copies. It challenges percentage-point units,
paired latency, grid completeness, grouping, selection, synchronization, warm-up,
scoring inputs, and report defaults. The optional report records each source hash,
replacement, test log, and outcome. Invalid mutations and timeouts are separate
from caught mutations. This focused campaign does not measure whole-project
mutation coverage or replace real model/GPU measurements.
The reviewed campaign catches 25 mutations. One surviving mutation removes a
redundant grid guard: later pairing/empty-baseline checks still reject incomplete
input with `ValueError`. The report keeps that survivor visible and records its
equivalence explanation; it is excluded from the caught-mutation count. Any
unreviewed survivor, invalid variant, or timeout makes the command fail.
