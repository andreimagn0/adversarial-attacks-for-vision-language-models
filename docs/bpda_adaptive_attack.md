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
- **Usage with `PGD`:**
  ```python
  from src.attacks import BPDADefense, PGD
  from src.defenses import JPEGDefense

  attack = PGD(vlm, eps=8 / 255, steps=10, defense=BPDADefense(JPEGDefense(75)), seed=seed)
  ```
