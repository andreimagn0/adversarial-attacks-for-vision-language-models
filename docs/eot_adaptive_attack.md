# Issue #28: Adaptive Attack — EOT for Random Resizing & Differentiable Gaussian Blur

## Method
`src/attacks/eot.py` implements Expectation over Transformation (EOT) and
differentiable-defense PGD (`EOTPGD`, `eot_gradient`, `eot_pgd_attack`):

- **Random Resizing & Padding (`RandomResizePadDefense`):** Averages the
  objective gradient over $k = 5$ independent draws of the stochastic transform
  per PGD step (`eot_samples = 5`) at `eps = 8/255`, `steps = 10` (`PGD-10`).
- **Gaussian Blur (`GaussianBlurDefense`):** Naturally differentiable, so it is
  included directly in the forward pass (`eot_samples = 1`) and backpropagated
  through via PyTorch autograd.
- **VJP integration with `#14`:** `eot_gradient` delegates the model forward/backward
  pass to `src.attacks.losses.loss_fn` (preserving gradient checkpointing, EOS
  masking, and clean-prediction untargeted labels) and propagates `grad_defended`
  back to `x` via `torch.autograd.grad(defended, x_in, grad_outputs=grad_defended)`.

## Integration with the `#24` Experiment Runner
In `scripts/run_experiment.py` / `src/eval/runner.py`, adaptive conditions pass
`defense` into `craft(example, attack, defense, seed)`:
- `GaussianBlurDefense`: `EOTPGD(vlm, eps=8/255, steps=10, defense=blur, eot_samples=1)`
- `RandomResizePadDefense`: `EOTPGD(vlm, eps=8/255, steps=10, defense=rrp, eot_samples=5)`
