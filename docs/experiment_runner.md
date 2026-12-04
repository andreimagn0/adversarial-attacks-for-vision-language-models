# Resumable experiment runner

This implements the orchestration part of #24. It does not finish #24's real
experiment grid or provide a course model adapter. #10's schema, #12's canonical
image/PNG path, attack implementations and #18's measured timings must land
before course experiments can run. No study results or GPU-hour estimates have
been fabricated. Do not close #24 on this PR.

The entry point is:

```bash
mkdir -p results
nohup python scripts/run_experiment.py --config configs/runner.example.yaml --output-dir results/qwen-pgd8 > results/qwen-pgd8.log 2>&1 &
```

The example deliberately names an unimplemented `course_backend:create` factory.
Replace it with a trusted Python adapter implementing `src.eval.runner.Backend`.
The factory receives the config and loads exactly one model. Use one config per
MIG slice/process; slices cannot be pooled. Assign `CUDA_VISIBLE_DEVICES` outside
the runner. Importing a backend executes Python code, so only use trusted local
modules. Install the declared PyYAML dependency to read YAML.

The adapter supplies examples, attacks, image I/O, inference and the agreed VQA
metric. `examples` returns a nonempty list with string `example_id` (question ID)
and `fingerprint` hashing canonical image bytes, question, all human answers and
split. Include adapter commit, model revision and preprocessing version in config
`provenance`. The runner binds every output directory to its runner format version,
warm-up count, exact config and ordered example fingerprints. Changed targets,
seeds, source data or preprocessing
require a new directory. Never update provenance while reusing stale fingerprints.

`craft(example, attack, defense, seed)` returns canonical pixels. For a clean
condition (`attack.name: none`), it returns the unchanged canonical clean image;
eps/steps must be zero and adaptive must be false. For a nonadaptive attack,
`defense` is `None`; a saved PNG is reused for every defense. For an adaptive
attack, the defense config is passed and each defense gets its own artifact.
An adapter can wrap #22's `TargetedEnsembleAttack.run(x)` once the surrogate
loaders exist. Attack params, including targets and surrogate names, belong in
the config and therefore in run identity.

`save_png` must write the supplied path. `validate_png` must decode the actual PNG,
check RGB dimensions/range, canonical clean identity, and L-infinity budget
against the clean example. It is called before publishing an artifact and on
every cache reuse. Hash sidecars detect any later changed PNG bytes. A missing
sidecar means an interrupted creation; that artifact is regenerated. PNGs are
loaded back before inference, so evaluation uses saved pixels.

`predict` applies the configured defense then generates the answer. `score` is
outside the timed region and returns `(vqa_acc, target_hit)` using #9/#10's agreed
definitions. `synchronize` must wait for the selected accelerator (CPU can no-op).
Timing warms each condition, synchronizes before/after predict, and reports
defense-plus-inference milliseconds. Seeds are derived from run seed and example
ID, independent of resume; adapters must isolate all RNGs for both craft and
predict. Warmups must not alter subsequent results. Output rows log the run seed
and use exactly #10's 14 fields; clean runs use `attack: none`, baseline defense
uses `defense: none` and empty params. This matches #23's paired cost analysis.

Every completed row is flushed and fsynced. Resume skips completed
`(example_id, defense name, defense params)` pairs. An unterminated last JSONL
append with invalid JSON (including interrupted UTF-8) is truncated before resume;
valid final JSON without a
newline requires inspection and is never silently discarded. Malformed complete rows,
including boolean aliases for numeric fields or target-success scores in clean runs,
duplicate rows, changed run identity and corrupted PNGs raise errors. One writer
per output directory is enforced with an OS lock. Use a local filesystem that
supports `flock` and atomic replacement. Do not share one directory between jobs.

`estimate_hours` accepts measured seconds per forward/backward sample, examples,
defenses, steps, EOT samples and inference seconds. It counts nonadaptive attack
generation once per example, adaptive generation once per defense, and inference
for every defense. It excludes startup, warmup and disk I/O. No default measurement
is supplied: obtain #18 timings, calculate each config, sum them, add overhead and
trim the grid if it exceeds the available GPU time before December 6. Record the
chosen split between available member sessions when that allocation is known.

Run focused CPU tests with:

```bash
python -m unittest tests.test_runner -v
```

These tests use an explicit deterministic backend to check orchestration and
restart behavior. They establish no real-model ASR, accuracy or latency claims.

Run the reproducible mutation checks with the same test environment:

```bash
python scripts/check_runner_mutations.py --output /tmp/runner-mutations.json
```

The script first requires passing runner tests, then tests 32 explicit source
mutations in separate temporary copies. They cover resume identity, partial
appends, saved-image validation/reuse, synchronization, seeds, per-row durability,
schema checks and runtime multipliers. Its report records the source hash and
separates killed, survived, invalid and timed-out mutations. This is a targeted
corpus, not a whole-project mutation score. Review validation caught all 32 with
no invalid mutations or timeouts.
