# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Project

CS 553 team project: do image preprocessing defenses (JPEG, Gaussian blur, bit-depth reduction, random resize/pad) protect vision-language models from adversarial images, and what do they cost in clean accuracy and latency? Work is tracked in GitHub issues (`gh issue view N`); PRs go into `main` with `Refs #N` / `Closes #N` and need a human review. `README.md`'s "Current status" section is stale: attacks, metrics, surrogates and the runner now exist.

- **White-box target:** `Qwen/Qwen2.5-VL-3B-Instruct`, bf16 (`qwen2.5-vl-3b`). Attack gradients come from this model.
- **Transfer target:** `llava-hf/llava-1.5-7b-hf`, 4-bit NF4 (`llava-1.5-7b-4bit`). Inference only.
- **Data:** fixed VQA v2 subset in `data/subset_vqav2.json`: 50 `dev` examples (debugging and tuning) and 200 `eval` examples (final numbers). Never tune on `eval`.
- **eps grid:** `{2, 4, 8}/255` in [0, 1] pixel space. Adaptive runs start at 8/255.
- **Threat models:** crafting on LLaVA's own CLIP ViT-L/14-336 is gray-box. Other CLIP encoders are black-box. Qwen does not share LLaVA's vision tower.
- **Compute:** GPU work runs on the course JupyterHub, on A100 MIG `1g.10gb` slices (~10 GB each). Slices are separate processes and cannot be pooled. Load one VLM per process, and parallelize by running independent jobs on separate slices.

## Commands

```bash
uv sync --locked                                        # full environment (Python 3.11)
uv run python -m unittest discover -s tests             # full suite; CUDA/real-weight tests skip on CPU
uv run python -m unittest tests.test_fgsm               # one module
uv run python -m unittest tests.test_fgsm.TestFGSMStep.test_matches_formula  # one test
uv run python scripts/prepare_vqav2_subset.py --download-images  # fetch only the subset's COCO images
uv run python -m scripts.run_attack --n 5               # Qwen FGSM smoke test on dev (GPU)
uv run python scripts/aggregate.py results/ -o results/summary.csv
```

There is no linter or formatter config. Tests use `unittest` (not pytest), and most scripts are run as modules (`python -m scripts.x`) so `src` imports resolve. Some tests run only on GPU or with opt-in flags: `RUN_DOWNLOAD_TESTS=1` enables the real-weights surrogate test. Keep `pyproject.toml`, `uv.lock` and `requirements.txt` consistent; don't edit `requirements.txt` by hand.

On the local WSL machine, CUDA itself segfaults (exit 139, even `torch.cuda.is_available()`). Run tests there with `CUDA_VISIBLE_DEVICES=""`, and leave anything that needs a GPU to JupyterHub.

## Architecture

### The pixel-space contract (holds everywhere)
Images are float tensors `(B, 3, H, W)` in [0, 1], and eps is measured in that space. The canonical image is 336×336. `src/models/preprocess.py` holds the pipeline:

- `canonicalize`: PIL to uint8, shortest-side bicubic resize, center crop. It is offline and the only place resizing happens. It matches LLaVA's PIL processor pixel for pixel.
- `to_qwen_inputs` / `to_clip_inputs`: pure torch, so gradients reach `x`. Never put PIL, NumPy, `.detach()` or `no_grad` on the gradient path.
- `save_adv_png` → `load_png` → `check_linf`: every attacked image is saved as an 8-bit PNG and **reloaded** before evaluation, then rechecked against its budget. Models are scored on the reloaded PNG.

### Models (`src/models/`)
`load_model(name)` returns a `VLMWrapper` with `answer(image, question) -> str`: a shared instruction, greedy decoding and 10 new tokens. Qwen's processor is pinned to `min_pixels = max_pixels = 336*336`, giving a 24×24 patch grid and 144 visual tokens. Wrappers return frozen models in `eval()`. Attack code may switch to `train()` with activation checkpointing, but `answer` must run in `eval()`.

### Attacks (`src/attacks/`)
- **`losses.py`:** `loss_fn(model, processor, x, question, answer, mode)` returns `(objective, grad)`. The objective is always **to maximize**: `+CE` of the clean prediction (untargeted) or `-CE` of `TARGET_STRING = "banana"` plus `<|im_end|>` (targeted). Every attack therefore ascends with `x + alpha * sign(grad)` and never branches on mode.
  - The untargeted label is Qwen's raw clean prediction (`untargeted_label`), not the normalized human answer, because casing changes the token ids.
  - It uses HF's `activation_checkpointing_enable` (the `gradient_checkpointing_*` names are deprecated aliases).
- **`attack.py`:** the `Attack` base class (`vlm, eps, alpha, steps, mode`). Subclasses set `name` and implement `run(x, question, answer)`. The base class provides `label()`, `gradient()` (which logs to `self.losses`), `project()` and `config()`. `fgsm.py` is the reference subclass. PGD (#17) follows the same pattern and gets registered in `scripts/run_attack.py`'s `ATTACKS` dict.
- **`bim.py`:** BIM (#16). It uses alpha = 1/255 and Kurakin's schedule `floor(min(e+4, 1.25e))`, giving 2/5/10 steps at eps 2/4/8. It starts from the clean image, projects after every step and has no early stopping. Unlike Paredes La Torre's 4000 iterations, this is deliberate; the module docstring explains why.
  - `run_attack.py --steps/--alpha` override the schedule.
  - A non-default alpha renames the attack (`bim_alpha0.5`), because rows have no alpha field.
- **`surrogates.py`:** frozen fp32 CLIP encoders for transfer attacks. There are three: OpenAI L/14-336 (gray-box), OpenAI B/16 and LAION L/14 (black-box). Each provides `embed(x)` (pooled, L2-normalized) and `patch_features(x)` (penultimate layer, CLS dropped). Load one at a time; `load_all` is only for the ensemble. They are vision-only, so the ensemble (#22) uses image targets, not text targets.
- **`targeted_ensemble.py`:** targeted cosine PGD over pooled surrogate encoders (#22). See `docs/targeted_ensemble.md`.
- Adaptive attacks (#27) are not wired into `Attack` yet. The plan is BPDA for JPEG and bit depth, true gradients through blur, and EOT for random resize/pad.

### Defenses (`src/defenses/`)
Each defense follows the `Defense` protocol: `defend(x)` keeps shape, dtype and device and never modifies its input. A defense is applied in pixel space before model preprocessing. JPEG (CPU via Pillow) and bit depth return detached outputs, so they need BPDA for adaptive attacks. Blur and random resize/pad keep real gradients. `RandomResizePadDefense` takes the run's `seed` and has a stateful generator, so results depend on example order.

### Evaluation and results (`src/eval/`, `scripts/`)
- **Result rows:** one JSONL row per example (`ResultRow`, 14 required fields). The optional `target` field is set on targeted runs. Write rows with `append_result`, one per image, so runs can resume.
- **Metrics:** `vqa_acc` is VQA v2 soft accuracy, using the shared `normalize_answer`.
  - **Untargeted ASR:** among examples that are clean-correct (`vqa_acc >= 1.0`) on the clean run with the *same defense*, the fraction that drop below 1.0.
  - **Targeted ASR:** excludes examples whose clean prediction already equals the target.
- **Aggregation:** `scripts/aggregate.py` groups rows into conditions by model, attack, eps, steps, defense, params, adaptive and seed. Mode is not part of the key, so targeted runs use a distinct attack name (e.g. `fgsm_targeted`).
- **Runners:**
  - `scripts/run_attack.py`: standalone Qwen white-box runner. It does the clean pass, then per eps: craft → PNG → reload → score. It is resumable and refuses rows from a different run. Output goes to `results/attacks/<split>/qwen2.5-vl-3b/`. Per-step objectives go to `losses/<condition>.ndjson` in the same folder. They are `.ndjson`, not `.jsonl`, so the aggregator's recursive `*.jsonl` discovery doesn't read them as result rows.
  - `scripts/run_experiment.py` + `src/eval/runner.py`: the grid runner (#24). It drives a user-supplied `Backend` adapter (`craft`/`save_png`/`validate_png`/`predict`/`score`) and manages its own PNG cache. See `docs/experiment_runner.md`. No course adapter exists yet; its `craft` should wrap `Attack.run`.
- **Committed results:** `results/` is git-ignored except `results/baseline/` (the clean baselines: Qwen 77.40%, LLaVA 73.85% on eval). Commit only final eval JSONL and summaries, never PNGs, weights or caches.

### Check scripts
`scripts/check_*.py` are GPU or real-weight sanity checks to run on JupyterHub, for example `check_surrogates`, `check_untargeted_labels` and `check_preprocess_equivalence`. `smoke_qwen_memory.py` is the #2 memory feasibility test.

## Review conventions
`.github/copilot-instructions.md` sets the review bar. Flag real bugs, invalid experiments (budget not in pixel space, broken gradient path, skipped PNG round trip, inconsistent examples or preprocessing across conditions, wrong ASR denominators) and runs that resume into mixed configurations. Skip cosmetic nits. Unexpected or negative results are valid. Don't present Paredes La Torre et al.'s e-commerce agent ASRs as directly comparable to our VQA numbers.
