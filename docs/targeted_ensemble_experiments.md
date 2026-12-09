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
Some VQA questions ask for counts, colors, or yes/no answers, so this one fixed
animal target may be semantically incompatible with their questions. Report
that limitation when interpreting targeted answer success.

## Reproduce

From the repository root in the locked Linux CUDA environment:

```bash
uv sync --python 3.11 --frozen
.venv/bin/python -m unittest tests.test_ensemble_backend tests.test_targeted_ensemble -v

nohup .venv/bin/python -u -m scripts.run_targeted_ensemble generate \
  --n 10 --steps 30 --output results/issue22/dev10 \
  > issue22-generation.log 2>&1 &
```

Wait for successful generation and `results/issue22/dev10/manifest.json` before
starting VLM evaluation. Do not keep surrogate weights resident while loading a
VLM on the MIG slice. In a separate process, run each model sequentially:

```bash
for model in qwen2.5-vl-3b llava-1.5-7b-4bit; do
  for eps in 0 2 4 8; do
    .venv/bin/python -u -m scripts.run_targeted_ensemble evaluate \
      --manifest results/issue22/dev10/manifest.json \
      --model "$model" --eps "$eps" \
      --output "results/issue22/transfer/$model/eps$eps"
  done
done
.venv/bin/python scripts/aggregate.py results/issue22/transfer \
  -o results/issue22/summary.csv
```

Repeat an evaluation command with the identical arguments to verify resume:
it must print `Wrote 0 new rows` and does not load a VLM if every row exists.
The evaluation backend also works through `scripts/run_experiment.py`; each
output's `run.json` records the exact config and example fingerprints.

## Evidence and integrity

Generation downloads only the required COCO images from the public bucket's
certificate-valid S3 endpoint. No TLS-verification bypass is used. It records
source hashes, implementation hash, exact question IDs, target image, encoder
registry specs, available resolved HF revisions, package versions and base Git
commit in the generation artifacts. The open_clip tag identifies its pretrained
checkpoint; no HF revision is claimed for that non-HF loader.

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
