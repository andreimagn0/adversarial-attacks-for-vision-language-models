# Issue #28: EOT Adaptive Attack Through Random Resizing and Gaussian Blur

## Method
`src/attacks/eot.py` implements `EOTPGD`: `src.attacks.PGD` (#17) whose
gradient at each step is the mean over `eot_samples` draws of the defense
(Expectation over Transformation, Athalye et al., 2018):

$$g_t = \frac{1}{k}\sum_{i=1}^{k} \nabla_x L(T_i(x_t)), \qquad x_{t+1} = \mathrm{clip}_{x,\epsilon}(x_t + \alpha\,\mathrm{sign}(g_t))$$

- **Random resizing and padding (`RandomResizePadDefense`):** each sample is a
  fresh draw of the transform. Default `eot_samples = 5`, to fit the compute
  budget.
- **Gaussian blur (`GaussianBlurDefense`):** deterministic and differentiable,
  so it is in the forward pass and attacked through its real gradient, with
  `eot_samples = 1` (the default for deterministic defenses). More samples of a
  deterministic defense are refused: they would all be identical.
- **Gradient:** each sample is one `loss_fn(..., defense=...)` call (#14), the
  same path every other attack uses, so gradient checkpointing, EOS masking and
  the defense output checks apply. `attack.losses` holds one value per step,
  the mean over its samples.
- **Untargeted label:** `attack.label()` returns the model's prediction on the
  *defended* clean image; for a random defense, on the first draw of the
  attack's sequence (see Reproducibility).
- **Checks when the attack is built:** JPEG and bit depth detach their output
  and are refused (use `BPDAPGD`, #27), as is a `BPDADefense`. Plain `PGD` and
  `BPDAPGD` still refuse random defenses; only `EOTPGD` accepts them
  (`random_defenses = True`, passed to `check_defense`).

## Reproducibility
`EOTPGD` keeps its own copy of the defense, so the caller's defense object and
its RNG are never advanced (the same object can be used to evaluate the
result). The copy's random defenses are reseeded from the attack `seed` at the
start of every `run()` and `label()`. A result therefore does not depend on
which images ran before or on whether `label()` was called first, and a resumed
run repeats it. As with PGD's random start, every image sees the same sequence
of draws. `config()` records the seed that drives the draws as the defense's
`seed`.

## Usage
```python
from src.attacks import EOTPGD
from src.defenses import GaussianBlurDefense, RandomResizePadDefense

rrp = EOTPGD(vlm, eps=8 / 255, steps=10, defense=RandomResizePadDefense(), seed=seed)  # k = 5
blur = EOTPGD(vlm, eps=8 / 255, steps=10, defense=GaussianBlurDefense(sigma=1.0), seed=seed)  # k = 1
```
The plan runs adaptive attacks as PGD-10 at `eps = 8/255` only. `EOTPGD`
defaults to PGD's 20 steps, so pass `steps=10` explicitly. With `k = 5`, that
is 50 forward/backward passes per image.

## Running and logging
The attack name stays `pgd`, as for `BPDAPGD`. Result rows mark adaptive runs
with `adaptive=True` and the `defense`/`defense_params` fields; with defense
`random_resize_pad` or `gaussian_blur`, `adaptive=True` means EOT. `config()`
adds `params["eot_samples"]` and `params["seed"]` to the defense description.

`main` ships no backend adapter for the #24 runner yet. The white-box grid
backend in PR #72 (#29, not merged) builds `EOTPGD` for the
`random_resize_pad` (k = 5) and `gaussian_blur` (k = 1) conditions; until it
lands, there is no end-to-end command that produces the results below.

## Results
Pending: ASR for standard PGD + defense vs EOT-PGD + defense at 8/255, for
random resizing and Gaussian blur, from the white-box grid run on a GPU.
