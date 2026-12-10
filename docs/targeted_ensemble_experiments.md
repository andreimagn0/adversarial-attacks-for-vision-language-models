# Real-surrogate targeted ensemble experiments (#22)

The integration uses the real loaders in `src/attacks/surrogates.py`, through
each surrogate's differentiable `embed` method. The default ensemble is OpenAI
CLIP ViT-B/16 (`openai/clip-vit-base-patch16`) and open_clip ViT-L/14
(`laion2b_s32b_b82k`). Neither is LLaVA's exact CLIP-L/14-336 vision tower, so
this ensemble is a black-box transfer setting with respect to both targets.
The objective remains the project's simplified mean cosine attraction, not a
reproduction of Hu et al.'s contrastive loss or reported success rates.

## Target and sample selection

The fixed development target is question `141538003`, image `141538`, whose
annotated animal answer is `dog` (9/10 annotators). Its canonical image is encoded
separately by each surrogate. The runner excludes that image and examples with
an annotated answer matching the target. Generation selects the first N eligible
examples in the committed manifest order. It does not select examples based on
attack success. The target is chosen on development data even when generating
evaluation-split images.

The initial integration run uses 10 development examples, seed 0, 30 steps,
eps `{2,4,8}/255`, step size `2.5*eps/steps`, and no random start. These are
validation measurements, not final held-out study results. The same command
supports `--split eval --n 200` after the study configuration is frozen.
Some VQA questions ask for counts, colors, or yes/no answers, so the original mixed-question dev10 sample cannot measure targeted answer
transfer effectiveness. Report similarity and untargeted ASR for that sample;
its zero literal target-match rate is only a conservative lower bound, not
evidence that targeted transfer fails. A future targeted-ASR experiment must
preselect compatible object/animal questions before inspecting attack outcomes.

## Reproduce

From the repository root in the locked Linux CUDA environment:

```bash
uv sync --python 3.11 --frozen
.venv/bin/python -m unittest tests.test_targeted_ensemble_runner tests.test_ensemble_backend tests.test_targeted_ensemble tests.test_dataset -v

nohup .venv/bin/python -u -m scripts.run_targeted_ensemble generate \
  --n 10 --steps 30 --output artifacts/issue22/dev10 \
  > issue22-generation.log 2>&1 &
```

Keep all issue22 runs outside `results/` so a recursive study aggregation cannot
mix their development clean baselines with the existing evaluation baselines.
The CLI rejects outputs under the checkout's `results/` directory. Historical
validation files retain their original paths inside the separately archived run.

Wait for successful generation and `artifacts/issue22/dev10/manifest.json` before
starting VLM evaluation. Do not keep surrogate weights resident while loading a
VLM on the MIG slice. In a separate process, run each model sequentially:

```bash
for model in qwen2.5-vl-3b llava-1.5-7b-4bit; do
  # One commit per model, so clean and attacked rows share a checkpoint. It is
  # resolved once and stored, so rerunning the loop after the Hub moves reuses it.
  pin="artifacts/issue22/transfer/$model/revision"
  mkdir -p "$(dirname "$pin")"
  [ -s "$pin" ] || .venv/bin/python -c 'import sys; from src.models import resolve_model_revisions; print(resolve_model_revisions(sys.argv[1])["revision"])' "$model" > "$pin" \
    || { rm -f "$pin"; echo "could not resolve $model; skipping" >&2; continue; }
  rev=$(cat "$pin")
  for eps in 0 2 4 8; do
    .venv/bin/python -u -m scripts.run_targeted_ensemble evaluate \
      --manifest artifacts/issue22/dev10/manifest.json \
      --model "$model" --eps "$eps" --revision "$rev" \
      --output "artifacts/issue22/transfer/$model/eps$eps"
  done
done
.venv/bin/python scripts/aggregate.py artifacts/issue22/transfer \
  -o artifacts/issue22/summary.csv
```

Repeat an evaluation command with the identical arguments to verify resume:
it must print `Wrote 0 new rows` and does not load a VLM if every row exists.
Rerunning the whole loop resumes it: each model's commit is read back from
`artifacts/issue22/transfer/<model>/revision`. Do not drop `--revision` for a
partly finished loop; an epsilon directory that has not started yet would
then pin whatever the default branch is at that moment.
The evaluation backend also works through `scripts/run_experiment.py`; each
output's `run.json` records the exact config and example fingerprints. The manifest
path is relative to the repository root, so relocating the whole checkout
preserves run identity. Run CLI commands from that root. Changing the relative
artifact layout still requires a new output directory.

## Evidence and integrity

Generation downloads only the required COCO images from the public bucket's
certificate-valid S3 endpoint. No TLS-verification bypass is used. A corrupt
download is discarded rather than left behind.

The generation identity binds exact question IDs, the target image, source image
bytes, encoder registry specs, a SHA-256 fingerprint of each loaded surrogate's
weights, the cached HF snapshot revision for HF surrogates, and hashes of the
project modules generation executes (the runner script, attack, surrogate
loaders, image preparation, dataset, answer normalization and PNG validation).
The registry pins no checkpoint revisions, so the weight fingerprint is what
stops an updated checkpoint from reusing PNGs made with older weights; it also
covers the open_clip loader, which has no HF revision. Package versions, device
and the base Git commit are metadata outside the identity, and may be absent.
Unrelated commits, and edits to modules generation does not execute, do not
invalidate caches; uncommitted edits to executed modules do. The first
generation metadata is preserved across resume.

The evaluation config's provenance binds immutable HF snapshot commits for
both the VLM and its processor, plus hashes of the modules evaluation executes,
including only the evaluated model's wrapper. Before constructing the config,
`evaluate` resolves the requested refs using the small cached/downloaded model
config, then passes the exact commits to both loaders. Use `--revision` and
`--processor-revision` for explicit pins; the processor defaults to the model's
snapshot. A changed resolved commit changes the run identity and cannot append
to old rows. Loaded model config revisions, when exposed, are checked against
the identity too. Cached-revision helpers remain for legacy injected wrappers
and surrogate diagnostics, rather than deciding which weights a pinned loader
uses. `model.json` is written once, by the first evaluate invocation that
completes, and is never rewritten.

A rerun into an existing output directory reuses the commits pinned in that
directory's `run.json` for each of `--revision` and `--processor-revision`
that it omits or gives as a branch or tag name, and prints a note when it uses
a recorded commit instead of resolving a ref. An explicit 40-character commit
is used as given, so a different one is refused as a new run. A resume
therefore neither contacts the Hub nor fails when the default branch has moved.
A new output directory resolves its refs when it starts, so epsilon directories
started at different times could pin different commits; the loop above
resolves one commit per model and passes it to every command for that reason.

A complete resume still loads no VLM weights. For pending work, the backend
loads lazily during warmup or the runner's pre-timer synchronization call, so
`--warmup 0` latency excludes model loading. The backend factory itself does not
load weights, which also preserves model-free completed resumes through the
generic `scripts/run_experiment.py` entry point.

Every adversarial PNG is reloaded before scoring cosine similarity and checked
in integer pixel levels against its clean PNG. Per-image diagnostics record
before/after similarity for each encoder, actual L-infinity distance, attack
runtime and peak CUDA allocated memory. Runtime excludes the diagnostic forward
passes, PNG encoding and downloads. Peak memory includes resident surrogate
weights. A completed PNG is reused only with matching source/code/run identity
and SHA-256, so interrupted generation can resume without mixing runs.

Transfer evaluation uses the shared model wrappers, greedy decoding and VQA
scorer through the durable runner. It reuses the same saved PNGs across target
models. The paired clean condition uses exactly the same question IDs. The
shared aggregator excludes clean predictions already equal to the target from
targeted ASR. Target similarity increases alone do not establish VQA success.

The backend currently supports the clean baseline and saved, nonadaptive
ensemble attacks with no defense. Adaptive attacks and the full defense grid
remain separate work under #24/#30.

Generation tests use patched tiny surrogate encoders to exercise eligibility,
PNG reuse without optimization, unchanged canonical PNGs, decoded budgets,
changed source identities and surrogate weights, optional metadata and checkout
relocation. Evaluation tests cover VLM revision binding and resume without a
model load. Use
`--threads` to configure generation CPU threads (default 4).
