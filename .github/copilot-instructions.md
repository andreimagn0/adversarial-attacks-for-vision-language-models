# Copilot review instructions

## Review approach

Review like a practical teammate on a CS 553 student final project: friendly,
concise, and focused on keeping progress moving. Flag concrete bugs, invalid
experiments, broken integration, and substantial unintended effects. Skip
cosmetic nits, speculative refactors, and production infrastructure requirements.
Review the contribution this PR promises, not whether the whole project is done.
Small, usable increments and explicitly scoped scaffolding are acceptable.

## Project scope and updated team decisions

We investigate how image preprocessing affects VLM robustness to image attacks,
including its costs in clean-answer accuracy and inference time.

The team meeting on November 30, 2026 updated the implementation direction:
- Primary model: `Qwen/Qwen2.5-VL-3B-Instruct`.
  Model card: https://huggingface.co/Qwen/Qwen2.5-VL-3B-Instruct
- Dataset: VQAv2, using a fixed seeded subset of approximately 200 experiment
  examples and a separate approximately 50-example development subset.
  Preserve the same examples across attack/defense conditions and retain IDs,
  questions, and human answers needed for scoring.
- Hardware planning: approximately 10 GB VRAM per allocated GPU and up to
  16 GB system RAM were reported. Verify actual allocations and measure memory;
  fitting inference alone does not prove an attack forward/backward pass fits.
- White-box attacks: FGSM, BIM, and PGD. CLIP-based transfer/spectral attacks
  remain in scope, with the existing ensemble attack subject to the issue plan.
- Defenses: JPEG, Gaussian blur, bit-depth reduction, and random resizing/padding.
  Reducing to two defenses is a fallback if time/compute requires it, not an
  already finalized choice. Accept a documented team decision to narrow the grid.
- Compare no-attack/no-defense, attacked/undefended, and defended conditions,
  including standard and adaptive attacks for the defenses actually evaluated.
- CTP backdoors, additional models, and captioning are stretch work. Do not
  require them or require restoring LLaVA as the primary model.

The proposal supplies motivation and research context. Current linked issues,
comments, and configuration supply ownership and implementation detail. Some
issues still contain the older LLaVA plan: do not enforce that stale plan against
the decisions above. Flag consequential inconsistencies for targeted correction,
without demanding a whole-repository migration in every PR. Follow subsequent
explicit team decisions when available; do not invent decisions from ambiguity.
Do not use the report skeleton or placeholder tables as evidence of final results.

## Apply these checks only when relevant to the changed code

### Correctness and integration
- Check imports, runtime errors, shapes, devices, dtypes, dependencies, and setup
  commands. Keep declarations, lockfiles, and generated requirements consistent.
- Preserve shared interfaces or update affected callers: attacks return images;
  defenses accept/return image tensors in [0,1]; model wrappers answer questions.
- Use Qwen-compatible model loading, processor, chat formatting, and vision input
  metadata. Do not require LLaVA classes, prompts, 336x336 inputs, CLIP normalization,
  or LLaVA's penultimate-layer feature conventions for the Qwen input path.
- Record and consistently apply the chosen image resolution/visual-token policy.
  Qwen supports dynamic resolution; do not silently change that policy across
  compared conditions. Validate any custom differentiable preprocessing against
  the selected model's processor on a small sample.
- Heavy dependencies alone are optional cleanup unless they cause a concrete
  installation, compatibility, or resource problem.

### Experiment validity
- Define perturbations and epsilon in [0,1] pixel space. Project to the stated
  budget and clamp to valid pixels; normalization must not redefine the budget.
- Existing plans use epsilon {4,8,16}/255 and adaptive runs initially at 8/255.
  Accept documented changes for the measured compute budget.
- White-box gradients must reach the image through the actual model input path.
  Frozen weights do not justify disabling autograd for that path. PIL/NumPy,
  detach, inference-only execution, or quantization must not silently break it.
  Check targeted/untargeted loss direction and answer-token masking when relevant.
- CLIP transfer attacks use gradients through the surrogate, not the target VLM.
  Do not assume Qwen shares LLaVA's CLIP vision tower. Describe CLIP-to-Qwen
  evaluation as transfer/black-box with respect to the target when target
  gradients/internal access are not used. Classify threat models by actual access.
- Adaptive attacks account for the chosen preprocessing: BPDA for JPEG/bit-depth,
  EOT for stochastic resizing, and gradients through differentiable blur.
- Hold dataset examples, prompts, decoding, precision, and preprocessing policy
  consistent across comparisons. Keep tuning separate from final evaluation.
- Evaluate attacked images through the agreed PNG/8-bit save-and-reload path;
  account for changes introduced by quantization and recheck the perturbation budget.
- Check VQA answer normalization, human-answer scoring, and metric denominators.
  Untargeted ASR uses clean-correct examples under an explicit correctness rule;
  targeted ASR checks target hits. Report accuracy under attack separately.
- Preserve identifiers, parameters, seeds, and result schema for aggregation.
- Paredes La Torre's e-commerce agent results and our Qwen/VQA results differ in
  model and setting: do not present their ASRs as directly comparable benchmarks.
- Unexpected or negative results are valid. Investigate suspicious behavior;
  do not demand favorable accuracy, attack ordering, or defense effectiveness.

### Compute and unintended effects
- Measure inference and image-gradient memory/time on actual hardware. Use a
  measured precision, batch size, and resolution policy rather than assuming
  that 3B parameters guarantees a fit. Verify gradients with any quantized setup.
- Multiple GPU allocations do not automatically provide one pooled VRAM budget.
  Do not require distributed model sharding; independent runs may be parallelized.
- Flag unbounded grids, accidental full-dataset downloads, unnecessary simultaneous
  model copies, paid-resource launches, destructive writes, credentials, and large
  model/data artifacts in Git. Keep runner resumption configuration-aware so
  examples from different runs are not silently skipped or mixed.

## Validation and feedback

Request the smallest meaningful check: import, focused unit test, synthetic-image
example, or short GPU smoke test. Do not demand the full grid for a module PR.
Distinguish local environment failures from reproducible shared-code defects.
Never claim tests or GPU runs passed without evidence; state material gaps briefly.

Keep findings tied to affected code. Explain the failure, when it occurs, and the
smallest reasonable fix. Separate 'Fix before merge' from 'Optional improvement'.
Prioritize the few issues that matter. Do not require future-ticket work, repeat
resolved concerns without new evidence, or manufacture findings to fill a review.
Where supported, summarize whether the PR is on track, what its author should
fix, and essential verification remaining. No findings is not proof of correctness.
