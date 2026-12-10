# Issue #27: BPDA Adaptive Attack Through JPEG and Bit-Depth Reduction

## Method
`src/attacks/bpda.py` implements Backward Pass Differentiable Approximation
(Athalye et al., 2018) via `BPDADefense` and `bpda_apply`, plugging directly into
`src.attacks.PGD` (#17) and `src.attacks.losses.loss_fn` (#14):

- **Forward pass:** Runs the real non-differentiable defense (`JPEGDefense` or
  `BitDepthDefense`) on the current PGD iterate `x_adv` inside `loss_fn(..., defense=...)`.
- **Backward pass:** Uses a straight-through identity Jacobian
  ($\frac{\partial T(x)}{\partial x} \approx I$) so gradients from `loss_fn`
  flow back to the `[0, 1]` pixel iterate with gradient checkpointing, EOS
  masking, and clean-prediction untargeted labels preserved.
- **Usage:** `BPDAPGD` is `PGD` with the defense wrapped in `BPDADefense`. Pass
  the raw defense:
  ```python
  from src.attacks import BPDAPGD
  from src.defenses import JPEGDefense

  attack = BPDAPGD(vlm, eps=8 / 255, steps=10, defense=JPEGDefense(75), seed=seed)
  ```
  This is the same as `PGD(..., defense=BPDADefense(JPEGDefense(75)))`.
  Passing `JPEGDefense` or `BitDepthDefense` to `PGD` without the wrapper raises
  a `ValueError`, since both detach their output.

## Settings
The plan runs adaptive attacks as PGD-10 at `eps = 8/255` only. `PGD` and
`BPDAPGD` default to 20 steps, so pass `steps=10` explicitly.

## Running and logging
The attack name stays `pgd`. Result rows mark adaptive runs with
`adaptive=True` and the `defense`/`defense_params` fields, and `config()`
records the defense under `params["defense"]`. `scripts/run_attack.py` logs
every row as undefended and refuses an attack that has a defense. Defended and
adaptive runs go through the #24 runner (`src.eval.runner`), which crafts a
separate image per defense for adaptive attacks and applies the defense before
the model answers. The white-box grid backend (#29) builds `BPDAPGD` for the
`jpeg` and `bit_depth` conditions.

## Results
Pending: ASR for standard PGD + defense vs BPDA-PGD + defense at 8/255, for
JPEG and bit depth, from the white-box grid run on a GPU.
