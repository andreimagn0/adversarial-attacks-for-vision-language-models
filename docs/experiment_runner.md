# Resumable experiment runner

The durable orchestration is implemented in `src.eval.runner`. The real course
adapter is now `src.eval.course_backend:create`, with portable configuration
preparation in `scripts/prepare_course_run.py`. This adapter supports clean
inference on Qwen2.5-VL-3B and LLaVA-1.5-7B, and nonadaptive untargeted FGSM,
BIM and PGD on bf16 Qwen. It applies the implemented JPEG, Gaussian blur,
bit-depth, and seeded random resize/pad defenses during inference.

Adaptive BPDA/EOT remains a separate integration owned by #27/#28. This adapter
rejects `adaptive: true` rather than silently running a standard attack. It does
not complete #29/#30's full research grids. Real-model validation, measured run
allocation and committed artifacts remain required evidence for #24.

## Prepare a real course run

Run preparation from the checkout root. Supply the split, sample count, model,
attack, epsilon and step count explicitly. Epsilon and optional alpha are in
integer-pixel levels (`8` means `8/255`), while the generated YAML stores `[0,1]`
units. The allowed epsilon levels are 0, 2, 4 and 8. Use `--attack none --eps 0
--steps 0` for a clean comparator and one step for FGSM. PGD's default alpha is
`2.5*eps/steps`; BIM's default alpha is `1/255`. A nondefault iterative alpha
gets the existing attack class's distinct condition name.

```bash
python -m scripts.prepare_course_run \
  --model qwen2.5-vl-3b --split dev --n 2 \
  --attack pgd --eps 8 --steps 20 \
  --selected-settings configs/selected_defense_settings_2026-12-09.json \
  --output configs/course-pgd8-smoke.yaml --download-images

python scripts/run_experiment.py \
  --config configs/course-pgd8-smoke.yaml \
  --output-dir artifacts/issue24/course-pgd8-smoke/run --warmup 1
```

The dated selection path above is the frozen #23 measurement artifact, not an
unmeasured recommendation. Development preparation also accepts an exported flat list of
`defense`/`defense_params` settings. Evaluation requires a grouped manifest
with `selection_split: dev`; an absent or different label is rejected. It filters a grouped selection manifest by
model and encoder, rejects duplicates, and includes an undefended comparator.
Without `--selected-settings`, the run contains only the undefended condition.
Select defense strengths on development data and freeze them before preparing
an evaluation run. The same prepared examples and model settings must back the
clean and attacked comparisons.

Preparation writes the YAML and a selected `subset.json` under
`artifacts/issue24/<config-stem>/`. `--artifact-dir` chooses another
checkout-relative location. The generated config uses relative paths so moving
the whole checkout does not change its identity. Image bytes, question text,
human answers, split and canonical pixels still bind each example to its data.
The original subset manifest hash is retained in the selected manifest.

An existing prepared YAML or selected manifest cannot be silently overwritten
with different content. Use a new config/artifact name for changed settings.
The older `configs/runner.example.yaml` is a schema/planning example with an
unimplemented factory name; prepare an executable config with the command above.

## Reuse the existing white-box sweep PNGs

For final white-box/adaptive grid execution, use #72's
`scripts/run_whitebox_grid.py` once merged. This adapter is the portable,
nonadaptive single-config integration and measured #24 smoke path; it does not
replace #72 or claim adaptive coverage.

To evaluate an existing `run_attack.py` condition without crafting again, point
preparation at that condition's image directory:

```bash
python -m scripts.prepare_course_run \
  --model qwen2.5-vl-3b --split eval --n 200 \
  --attack pgd --eps 8 --steps 20 \
  --attack-images-dir results/attacks/eval/qwen2.5-vl-3b/images/pgd_eps8 \
  --attack-seed 0 --seed 42 \
  --selected-settings configs/selected_defense_settings_2026-12-09.json \
  --output configs/course-pgd8-import.yaml
```

Supply the actual attack, steps, alpha (if nondefault), source directory and
source crafting seed for the sweep being imported. PNGs contain no algorithm
metadata, so their bytes alone cannot establish these settings. The directory
must contain `<question_id>.png` for every selected question. Preparation checks
each image is 336×336 RGB PNG and inside epsilon of that question's canonical
clean pixels, then freezes every path and file SHA256 in configuration provenance.
Missing or invalid images fail preparation; there is no fallback to crafting.
Imported source bytes and budgets are rechecked at execution and resume.

`--attack-seed` records the original sweep's crafting seed (0 for the existing
sweep). `--seed` controls this evaluation's per-example defense draws; it does
not recraft imported PGD with a different random start. Imported images create
no generation timing events. Their exact decoded pixels are copied to the
runner cache and reused across all defenses. Keep the source PNGs available
inside the checkout, including for complete resumes. Changed imports require a
new prepared configuration and run directory.

## Checkpoints and provenance

Preparation resolves the model and processor to immutable Hugging Face commits,
records both in configuration provenance and passes those exact pins to the
loaders. `--revision` and `--processor-revision` permit explicit pins. The model
and processor default to the same immutable model snapshot. Executed source
hashes cover model, attack, defense, dataset, metric, backend and shared runner
modules, plus the preparation and runner entry points. A working-tree code edit
is therefore detected even without a Git commit.

At startup the backend checks source hashes, the selected manifest hash, frozen
selection hash and original image hashes. The runner then binds the ordered
example fingerprints, warmup count and entire config to `run.json`. A change in
checkpoint, question set, image bytes, attack parameters or code requires a new
run directory. Metadata such as a new documentation commit does not by itself
change executed-source hashes.

Model loading is lazy. An unfinished clean run loads during the pre-timer
`synchronize` call, including at `--warmup 0`. A white-box attack loads before
crafting. Completed resumes skip all inference and do not load model weights.
One model must run per process: both VLMs cannot reside together on a 10 GB MIG
slice. Keep processes on separate slices or run them sequentially.

## Saved pixels and durable resume

The runner owns `run/results.jsonl`, `run/run.json` and `run/images/`. It creates
one adversarial PNG per example for a standard attack and reuses that exact PNG
across all selected defense conditions. Cache keys include the run identity and
example. The backend checks the unquantized attack's finite-pixel and budget
contract, rounds inside the integer pixel budget, saves RGB PNG and evaluates
only the reloaded PNG. Cache validation checks 336x336 RGB shape and the budget
against the original canonical image. Clean PNGs must exactly match the source's
canonical pixels. Hash sidecars detect subsequent cached-image byte changes.

`predict` applies the selected real defense, then the common model wrapper.
Stochastic transforms use a fresh generator seeded from the runner's
`SHA256(run seed, example ID)` seed for each call. Warmups and intervening calls
therefore cannot shift the measured transform draw. The seed describes one
fixed transform per example; this protocol does not claim an average over many
random transformations. The model uses the project's fixed greedy decoding.

The shared runner flushes and fsyncs every completed row and skips completed
`(example ID, defense, parameters)` pairs. A complete rerun prints zero new rows.
Only an interrupted, unterminated final JSON append is recoverable automatically;
malformed complete rows, duplicate rows, changed identities and invalid cached
PNGs fail. One writer per output directory is enforced by `flock`.

Run on confirmed persistent course storage. A filesystem copy is a backup, not a
live second writer. If storage is ephemeral, stop or checkpoint the process,
copy the complete run directory to persistent storage, and restore it intact
before resuming. Do not combine the development clean rows with the committed
200-example evaluation baseline by scanning all unrelated result directories.
Aggregate only the explicitly paired run outputs.

## Timing and runtime allocation

Inference latency includes defense execution, device transfers in that path and
answer generation, with accelerator synchronization around each measurement.
Loading, canonical image preparation, PNG encoding and scoring are outside the
inference timer. The runner performs the configured untimed warmups per defense
condition. This one-call-per-row protocol is distinct from #23's median of five
calls; compare clean/attacked runner rows under the same timing protocol.

The course backend appends real generation events to
`artifacts/issue24/<config-stem>/generation_timings.ndjson`. Every event records
its config hash, example, derived seed, clean-label prediction, label time,
gradient-attack time, total generation time, gradient evaluation count, peak CUDA
allocated memory and saved-pixel hash. Model loading and PNG writing are excluded
from these event durations. A recrafted image can add another event; retain the
log and inspect event identities before calculating a unique-example summary.
Clean-only and imported-PNG runs do not fabricate attack timing events.
The `.ndjson` extension keeps these events out of recursive result aggregation.
Historical committed smoke timing logs have also been renamed to `.ndjson`;
the frozen `run.json` provenance retains the original historical log path.

For a measured runtime plan, use the smoke run's actual generation seconds and
inference latencies, report the sample count and include startup/warmup/I/O
allowance. The shared `estimate_hours` helper takes measured per-gradient-sample
seconds, example count, defense count, attack steps and EOT samples. Standard
attacks pay generation once per example, then inference for every defense.
Adaptive experiments pay regeneration per defense and need their own measured
step/EOT timings. Never substitute a standard PGD timing for an unmeasured EOT
cost. Record the chosen configs and which available GPU slice/member runs each;
trim the grid to the remaining deadline. A prepared YAML is not a completed run.

## Validation

```bash
python -m unittest tests.test_course_backend tests.test_runner -v
```

CPU fixtures exercise the real config preparation and PNG/runner path with tiny
stand-in models, strict data/checkpoint identities, real defense constructors,
seeded transforms, nonadaptive image reuse and model-free resume. They establish
no VQA effectiveness or real-model timing claims. Required GPU evidence is a
real course-model run, budget-checked saved PNGs, durable output, and a repeated
invocation writing zero new rows. Keep those artifacts separately from fixtures.

The optional developer mutation command remains:

```bash
python scripts/check_runner_mutations.py --output /tmp/runner-mutations.json
```

It challenges the shared orchestration implementation with explicit source
mutations after a passing baseline. Its scoped mutation score does not replace
real model/GPU experiments.
