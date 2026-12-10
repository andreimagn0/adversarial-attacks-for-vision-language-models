# Adversarial Attacks for Vision-Language Models

CS 553 final project investigating how image preprocessing affects the robustness
of vision-language models (VLMs). We compare clean and attacked images, with and
without defenses, using answer accuracy, attack success rate (ASR), and latency.
The study includes attackers that account for the defense, rather than treating
preprocessing as an unknown step.

[Issues and assignments](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues)
· [Milestones](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/milestones)
· [Shared project notes](https://docs.google.com/document/d/1lLsGd_iiJ8bSmC4AHY-HXtcm_U4JPGszCog_OEpvleg/edit)
· [Paper workspace](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/4)
· [VLM attack primer](vlm_adversarial_attacks_handout.md)
· [Overleaf w/ Research Report Template](https://www.overleaf.com/project/6afe78b06e55f209374d9823/share#3e0e1eed2f9a2557724cbaa1d6b352b96cf674feb45a32a1) 
· [Google Doc (WORK HERE)](https://docs.google.com/document/d/1lLsGd_iiJ8bSmC4AHY-HXtcm_U4JPGszCog_OEpvleg/edit?tab=t.za000lcq1gi3#heading=h.v6n6h5vjgph6)


## Current status

The repository is under active development. This checkout contains the shared
image-defense interface, JPEG compression, Gaussian blur, bit-depth reduction,
the Qwen/LLaVA inference wrappers, and their automated tests. Data preparation,
attacks, metrics, and the experiment runner are tracked in the issues and are not
implemented yet.

The instructions below let you run the existing modules. The experiment workflow
and outputs described later are the planned end-to-end system; there are no
baseline accuracy or robustness results to reproduce yet.

## Research scope

The November 30 meeting revised the original proposal around the available GPU
memory. Updated model and compute decisions are recorded in
[the profiling issue](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/2)
and [the model-pipeline issue](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/8).

| Component | Current plan |
| --- | --- |
| White-box target | `Qwen/Qwen2.5-VL-3B-Instruct` in bf16; preserve gradients to image pixels |
| Transfer/evaluation target | `llava-hf/llava-1.5-7b-hf` in 4-bit NF4; inference only |
| Primary dataset | VQA v2 validation; approximately 200 experiment examples and a separate 50-example development subset |
| Gradient attacks | FGSM, BIM, and PGD against Qwen |
| Transfer attacks | CLIP-based spectral/embedding disruption and the planned surrogate ensemble |
| Defenses | JPEG, Gaussian blur, bit-depth reduction, and planned random resizing/padding |
| Adaptive evaluation | BPDA for JPEG/bit depth, gradients through blur, EOT for stochastic resizing |

The dataset loader, fixed example IDs, scoring implementation, and model
forward/backward feasibility still need to be established. Dataset IDs, questions,
and all ten human answers must be preserved so every condition uses the same
examples. Use the development subset for debugging and tuning, separately from
final evaluation. See [#3](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/3).

Attack epsilon is measured in `[0,1]` pixel space. The updated attack plan uses
`{2,4,8}/255`; PGD step counts and the full grid remain subject to measured
runtime. The starting plan is PGD with 20–50 steps and EOT with five samples;
adaptive runs initially target `8/255`. Current issues take precedence
over older defaults in the issue-bootstrap script or background documents.

Crafting attacks on LLaVA's exact CLIP encoder is a **gray-box** setting; using a
different surrogate encoder is a transfer/black-box setting with respect to the
target. Qwen does not share LLaVA's CLIP vision tower. See
[#13](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/13).

Captioning, CTP backdoor experiments, and additional model variants are stretch
work; the CTP backdoor feasibility assessment
([#25](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/25),
**deferred to future work** for time) is recorded in
[docs/ctp_backdoor_feasibility.md](docs/ctp_backdoor_feasibility.md). A reduction
from four defenses to two is a fallback if time requires it; no reduced set has
been selected here.

The first additional variant is Qwen2.5-VL-7B-Instruct
([#26](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/26)),
registered as `qwen2.5-vl-7b` (bf16, ~24 GB VRAM) and `qwen2.5-vl-7b-4bit`
(NF4 language model, vision tower kept in bf16). Its clean baseline comes from
`scripts/run_clean_baseline.py`; clean+defense and transfer runs come from
`scripts/eval_qwen7b.py`.

## Repository layout

```text
src/
  models/       Model loading and answer generation; differentiable image inputs (planned, #12)
  attacks/      Gradient attacks and CLIP transfer methods (planned)
  defenses/     Shared interface; JPEG, Gaussian blur, bit-depth reduction
  eval/         Dataset loading, VQA scoring, ASR, latency measurement (planned)
tests/          Automated defense tests, including conditional CUDA checks
configs/        Experiment YAML configurations (currently a placeholder)
scripts/        Planned experiment, aggregation, and figure entry points
  setup/        Historical GitHub issue/label/milestone bootstrap script
notebooks/      Exploratory work and validation notebooks (currently a placeholder)
data/           Generated/downloaded data (currently a placeholder; ignored by Git)
results/        Generated outputs (currently a placeholder; ignored by Git)
pyproject.toml  Package metadata and dependency declarations
uv.lock         Locked dependency resolution
requirements.txt  Exported pinned dependencies
```

The import package is `src`; the project/package distribution is named
`vlm-adversarial`. The setup script creates GitHub planning items, not model or
experiment environments. Do not run it as part of normal setup.

## Get started

Clone the repository and run commands from its root:

```bash
git clone https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models.git
cd adversarial-attacks-for-vision-language-models
```

### Run the available defenses locally

For a small, isolated CPU environment, use Python 3.11 or 3.12 and install only
the dependencies needed by the existing defense modules:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install torch numpy pillow
python -W error -m unittest discover -s tests -v
```

Use `python3.11` instead if that is the installed interpreter. No model weights,
dataset downloads, or additional test runner are required. CUDA tests skip when
no CUDA GPU is available. This minimal environment is for defense development;
it does not install the full model/attack stack or reproduce the lockfile.

### Full declared project environment

For full-stack development, use the project environment defined by
`pyproject.toml` and `uv.lock`, with [uv](https://docs.astral.sh/uv/):

```bash
uv sync --locked
uv run python -c "import src"
uv run python -m unittest discover -s tests -v
```

The project declares Python `>=3.11,<3.13`; `.python-version` selects 3.11. Full
model experiments target the Linux/GPU course environment. Keep changes to the
manifest, lockfile, and exported requirements consistent; do not edit the
exported dependency list independently. Full-stack installation and model
execution are separate checks from the defense-module tests.

## Use the defense modules

```python
import torch
from src.defenses import (
    BitDepthDefense,
    GaussianBlurDefense,
    JPEGDefense,
    RandomResizePadDefense,
)

# Arbitrary example dimensions; the defenses do not impose a model resolution.
x = torch.rand(2, 3, 17, 29)
defenses = {
    "jpeg": JPEGDefense(quality=75),
    "blur": GaussianBlurDefense(sigma=1.0),
    "bit_depth": BitDepthDefense(bits=4),
    "random_resize_pad": RandomResizePadDefense(scale_range=(0.9, 1.1), seed=42),
}
for name, defense in defenses.items():
    defended = defense.defend(x)  # defense(x) is also supported.
    print(name, defended.shape, defended.dtype, defended.device)
```

`Defense` defines the shared `defend(x)` method. Inputs are finite, strided RGB
batches shaped `(B,3,H,W)`, with positive dimensions, floating dtype
`float16`, `bfloat16`, `float32`, or `float64`, and pixel values in `[0,1]`.
Outputs preserve shape, dtype, and device without modifying the input.
Noncontiguous tensors are supported. Invalid types/dtypes raise `TypeError`;
invalid shapes/values raise `ValueError`.

Apply a defense in pixel space **before** the model-specific normalization and
patching path, preserving the image-resolution policy used for the experiment.
Defense output can go straight into the model wrappers below; the shared
canonical-image preparation is planned in
[#12](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/12).

| Defense | Settings | Execution and gradient behavior |
| --- | --- | --- |
| `JPEGDefense` | Quality 50/75/90; default 75; API accepts integer 1–100 | Pillow RGB JPEG on CPU, then restore device; detached output; later BPDA required |
| `GaussianBlurDefense` | Sigma 0.5/1.0/1.5; default 1.0; kernels 5/7/11 | PyTorch on the input device; real gradients retained |
| `BitDepthDefense` | 3/4/5 bits; default 4 | PyTorch on the input device; detached output; later BPDA required |
| `RandomResizePadDefense` | `scale_range=(0.9, 1.1)`, `target_size` (e.g. `336` or input `(H, W)`), `seed` | PyTorch bilinear rescale + random pad/crop; real gradients retained; EOT for adaptive attacks |

JPEG rounds to 8-bit pixels using ties to even, with explicit 4:2:0 subsampling,
`optimize=False`, and `progressive=False`. It is lossy even at quality 100;
include CPU/device transfers when measuring its latency.

Blur uses normalized separable, per-channel Gaussian kernels with radius
`ceil(3*sigma)`, replicate padding, and a final clamp for numerical overshoot.
It supports one-pixel axes, does not quantize inputs, and disables ambient
autocast to preserve its working precision.

Bit-depth reduction uses `round(x*(2**bits-1))/(2**bits-1)`, with ties to even.
CPU/CUDA division can differ in the last floating-point bit; tests require the
same quantization bins. All three defenses promote float16/bfloat16 working
values to float32 and retain float64 precision. Blur sigma and bit-depth APIs
accept only the listed experiment presets.

These border, kernel-truncation, and rounding policies are explicit
implementation choices, not a claim of exact reproduction of a paper's settings.

**Stochasticity in `RandomResizePadDefense`:** `RandomResizePadDefense` uses a
dedicated CPU `torch.Generator` when `seed` is set so it is reproducible without
mutating global RNG state. In evaluation, construct the defense with the run's
`seed` (the JSONL `seed` column) rather than logging it in `defense_params`, so
runs that differ only in seed group into one condition. Either use one fixed
`seed` for single-pass reproducibility, or run a small set of distinct seeds and
pass `--seed-avg-output` to `scripts/aggregate.py` to get the mean and std
across seeds.

The generator is stateful: each call advances it, so the transform applied to a
given example depends on the seed **and** on the example order and batch size
that came before it. Re-running a single example with the logged `seed`
reproduces its transform only if it is fed in the same position of the same
batch sequence.

### Prepare the VQA v2 evaluation subset

The fixed subset manifest (`50` dev + `200` eval examples, sampled with
`seed=42`) is committed at `data/subset_vqav2.json` with `image_id`,
`question_id`, `question`, and all 10 human answers. Images are not committed;
download only the subset images individually (without downloading the full
COCO `val2014` archive) via:

```bash
python3 scripts/prepare_vqav2_subset.py --download-images
```

Load `(image, question, answers)` in Python with `src.eval.load_vqav2_subset`:

```python
from src.eval import load_vqav2_subset

eval_ds = load_vqav2_subset(split="eval")
image, question, answers = eval_ds[0]
```

## Validate on course JupyterHub

Start the **PyTorch notebook image** with **one GPU** for CUDA validation, open a
terminal, and run the test command from the repository root using the intended
Python environment. For an already configured kernel, use that kernel's
interpreter; do not replace the image's PyTorch just to run the module tests.

```bash
python -W error -m unittest discover -s tests -v
python -c "import sys, torch, numpy, PIL; from PIL import features; print('Python:', sys.version); print('PyTorch:', torch.__version__, 'CUDA:', torch.version.cuda, 'available:', torch.cuda.is_available()); print('NumPy:', numpy.__version__, 'Pillow:', PIL.__version__, 'JPEG:', features.version('jpg'))"
```

The current defense suite has been checked on an A100 MIG `1g.10gb` slice:
**44 tests passed with no skips**, plus 24 additional CUDA checks across the blur
and bit-depth settings/dtypes. Gaussian gradients and autocast behavior are
covered, and JPEG regression checks remain included.

That course image supplied Python 3.13.14, PyTorch 2.11.0+cu128, NumPy 2.4.6,
and Pillow 12.3.0. It differs from the declared project environment. These results
validate the modules on that image; they do not establish that the full locked
environment installs there or that a VLM forward/backward pass fits.

Record the tested commit or local-file hashes, environment versions, GPU
allocation, and skipped tests with each validation run. Passing module tests
establishes implementation behavior, not VQA accuracy or robustness.

## Planned experiment workflow

The live issue plan defines the following end-to-end flow:

1. Build the seeded VQA v2 subset and separate development split; retain IDs and
   human answers. Load both target models and establish clean baselines
   ([data](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/3),
   [model pipelines](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/8),
   [baseline](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/11)).
2. Craft white-box attacks on Qwen and transfer attacks through the selected CLIP
   surrogates. Save/reload adversarial images through the agreed 8-bit PNG path,
   checking the pixel-space perturbation budget.
3. Evaluate no-defense, standard-defense, and adaptive-defense conditions on the
   same examples, prompts, decoding settings, precision, and seeds. Use BPDA/EOT
   where required; measure clean-accuracy cost as well as attack outcomes.
4. Run configurations through a resumable runner, saving per-example JSONL
   incrementally. Generate non-adaptive attacks once and reuse them across
   defenses; regenerate adaptive attacks for each relevant defense
   ([#24](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/24)).
5. Aggregate summaries and produce paper/slide figures, keeping reported numbers
   tied to saved outputs ([white-box grid](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/29),
   [transfer grid](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/30),
   [figures](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/31)).

`scripts/aggregate.py` is implemented; `scripts/run_experiment.py` and
`scripts/make_figures.py` are still planned. Exact data-download, configuration,
table, and figure reproduction commands will be added as those components land;
completion is tracked in
[#43](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/43).

### Metrics and results

The evaluation metrics (implemented in `src/eval/` and aggregated by
`scripts/aggregate.py`; see
[#9](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/9),
[#10](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/10),
and [#11](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/11))
are:

- **Accuracy (clean or under attack)**: mean VQA v2 soft accuracy (`vqa_acc`)
  over **all** examples in the condition.
- **Untargeted ASR**: fraction of **clean-correct** examples that become
  incorrect under attack. "Clean-correct" is judged on the clean run
  (`attack="none"`) with the **same defense and `defense_params`** as the
  attack condition, so accuracy the defense loses on clean images is not
  counted as attack success. If that clean run is missing, the aggregator falls
  back to the undefended clean run (`defense="none"`) and warns. The
  `baseline` column records which one was used (`matched_defense` or
  `undefended_fallback`). The correctness rule (default `vqa_acc >= 1.0`,
  configurable via `--correct-threshold`) and the denominator
  (`untargeted_asr_denom`) are also reported in the summary CSV.
- **Targeted ASR**: fraction of examples whose normalized output matches the
  attack target string (`target_hit == true`). `target_hit` is `null` for
  untargeted or clean runs, yielding an empty `targeted_asr` in the summary CSV.
- **Latency**: per-example `latency_ms` (summarized as median and mean).

#### Comparison with Paredes La Torre et al. (paper note)

Paredes La Torre et al. measure ASR on multimodal agents in a simulated
e-commerce environment, not single-turn VQA, so our VQA numbers are **not
directly comparable** to their reported ASRs (`52.6%` / `53.8%` / `66.9%`):

| Aspect | Paredes La Torre et al. | This study (VQA v2) |
| --- | --- | --- |
| Task & environment | Multimodal agents in a simulated e-commerce environment | Single-turn VQA v2 (`example_id` subset) |
| Reported ASR figures | `52.6%` / `53.8%` / `66.9%` (agent-environment attacks) | Reported per condition with accuracy under attack |
| Untargeted ASR | Task/agent failure in interactive e-commerce episodes | Fraction of clean-correct VQA examples (`vqa_acc >= 1.0` by default) that become incorrect (`vqa_acc < threshold`) under attack, with denominator reported |
| Targeted ASR | Agent steered to attacker-chosen e-commerce action/outcome | Fraction of examples whose normalized VQA prediction matches the target string (`target_hit == true`) |

#### JSONL logging schema

Every experiment writes one JSONL row per example (`src.eval.ResultRow`) with
all 14 required fields:

| Field | Type | Description |
| --- | --- | --- |
| `example_id` | `str` (or `int`, coerced to `str`) | Unique example identifier (e.g., VQA `question_id`) |
| `model` | `str` | Target model ID (e.g., `Qwen/Qwen2.5-VL-3B-Instruct`) |
| `vision_encoder` | `str` | Vision encoder / surrogate ID (e.g., `qwen2.5-vl`, `openai/clip-vit-large-patch14-336`) |
| `attack` | `str` | Attack name (`none` for clean runs, `fgsm`, `bim`, `pgd`, etc.) |
| `eps` | `float` | `[0, 1]` pixel-space $L_\infty$ budget (`0.0` for clean) |
| `steps` | `int` | Optimization steps (`0` for clean, `1` for FGSM, etc.) |
| `defense` | `str` | Defense name (`none`, `jpeg`, `gaussian_blur`, `bit_depth`, etc.) |
| `defense_params` | `dict` | Effective defense hyperparameters, defaults included: `{"quality": 75}` (`jpeg`), `{"sigma": 1.0}` (`gaussian_blur`, float), `{"bits": 4}` (`bit_depth`), `{"scale_min": 0.9, "scale_max": 1.1, "target_size": 336}` (`random_resize_pad`, seed in `seed`), `{}` (`none`) |
| `adaptive` | `bool` | Whether the attack adapts to the defense (BPDA/EOT/differentiable) |
| `prediction` | `str` | Raw model answer string |
| `vqa_acc` | `float` | VQA v2 soft accuracy in `[0.0, 1.0]` |
| `target_hit` | `bool \| null` | Whether normalized `prediction` matches target (`null` if untargeted/clean) |
| `latency_ms` | `float` | Per-example latency in milliseconds (`>= 0.0`) |
| `seed` | `int` | Random seed for the run |

Aggregate the JSONL files of one run directory into a summary CSV:

```bash
python3 scripts/aggregate.py results/transfer/ -o results/transfer/summary.csv
```

Aggregate each directory under `results/` on its own. Different runs repeat some
clean conditions, and the aggregator rejects them together as duplicate rows.

The summary CSV has one row per condition **per seed**. To also get one row
per condition with metrics averaged across seeds (`<metric>_mean`,
`<metric>_std`, plus `n_seeds` and `seeds`), add `--seed-avg-output`:

```bash
python3 scripts/aggregate.py results/transfer/ -o results/transfer/summary.csv \
    --seed-avg-output results/transfer/summary_seed_avg.csv
```

No model accuracy, ASR, or experiment-runtime results are claimed here.

## Contributing and project references

Use the current GitHub issues for assignment, dependencies, and scope. Work on a
branch, submit a PR into `main` with `Closes #N`, and obtain a human review before
merging. Keep tests under `tests/`; add focused behavioral and gradient checks
when extending the defense interface. Record environment-specific limitations in
PR validation notes.

Do not commit model weights, checkpoints, downloaded images, or caches. `data/`
and `results/` are currently ignored; committing the planned subset manifest or
selected summaries will require an explicit tracked location/ignore exception.

The [submitted proposal](https://drive.google.com/file/d/1AdLvF1Mz4icddpo3oqU7FCJ9xgmdiGST/view)
provides the motivation and research references. The shared notes capture the
November 30 revisions; current linked issues define implementation details and
ownership. The proposal's older role/model descriptions are not the current task
assignment list. The paper workspace is linked through its setup issue above.
