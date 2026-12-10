# Issue #28: EOT Adaptive Attack Through Random Resizing and Gaussian Blur

## Method
`src/attacks/eot.py` implements `EOTPGD`: `src.attacks.PGD` (#17) whose
gradient at each step is the mean over `eot_samples` draws of the defense
(Expectation over Transformation, Athalye et al., 2018):

$$g_t = \frac{1}{k}\sum_{i=1}^{k} \nabla_x L(T_i(x_t)), \qquad x_{t+1} = \mathrm{clip}_{x,\epsilon}(x_t + \alpha\,\mathrm{sign}(g_t))$$

- **Random resizing and padding (`RandomResizePadDefense`):** each sample is a
  fresh draw of the transform. Default `eot_samples = 5`, to fit the compute
  budget. A defense counts as random if it has `reset_seed`, so a degenerate
  setting such as `scale_range=(1.0, 1.0)` still gets 5 (identical) samples.
- **Gaussian blur (`GaussianBlurDefense`):** deterministic and differentiable,
  so it is in the forward pass and attacked through its real gradient, with
  `eot_samples = 1` (the default for deterministic defenses). More samples of a
  deterministic defense are refused: they would all be identical. With one
  sample, `EOTPGD` makes the same `loss_fn` calls as
  `PGD(..., defense=GaussianBlurDefense(...))`, which is what the grid runs.
- **Gradient:** each sample is one `loss_fn(..., defense=...)` call (#14), the
  same path every other attack uses, so gradient checkpointing, EOS masking and
  the defense output checks apply. `attack.losses` holds one value per step,
  the mean over its samples.
- **Untargeted label:** `attack.label()` returns the model's prediction on the
  *defended* clean image; for a random defense, on the first draw of the
  attack's sequence (see Reproducibility). That draw is not the one the
  evaluation applies, so for a few images the label can differ from the
  defended clean prediction that ASR is scored against.
- **Checks when the attack is built:** JPEG and bit depth detach their output
  and are refused (use `BPDAPGD`, #27), as is a `BPDADefense`. Plain `PGD` and
  `BPDAPGD` still refuse random defenses; only `EOTPGD` accepts them
  (`random_defenses = True`, passed to `check_defense`).

## Reproducibility
`EOTPGD` keeps its own copy of the defense, so the caller's defense object and
its RNG are never advanced. The copy's random defenses are reseeded at the
start of every `run()` and `label()`. A result therefore does not depend on
which images ran before or on whether `label()` was called first, and a resumed
run repeats it. As with PGD's random start, every image sees the same sequence
of draws, and `label()` uses the first of them.

The draws are seeded with `eot_seed(seed)`, a 32-bit hash of the attack `seed`,
not the seed itself. A runner that seeds its evaluation defense with the same
seed (as PR #72 does, one seed per example) would otherwise score `x_adv` on exactly the attack's
first EOT sample instead of a draw the attack has not seen.

## Usage
```python
from src.attacks import EOTPGD, PGD
from src.defenses import GaussianBlurDefense, RandomResizePadDefense

rrp = EOTPGD(vlm, eps=8 / 255, steps=10, defense=RandomResizePadDefense(), seed=seed)  # k = 5
blur = PGD(vlm, eps=8 / 255, steps=10, defense=GaussianBlurDefense(sigma=1.0), seed=seed)
# same as EOTPGD(..., defense=GaussianBlurDefense(sigma=1.0)), whose k defaults to 1
```
The plan runs adaptive attacks as PGD-10 at `eps = 8/255` only. `EOTPGD`
defaults to PGD's 20 steps, so pass `steps=10` explicitly. With `k = 5`, that
is 50 forward/backward passes per image.

## Running and logging
The attack name stays `pgd`, as for `BPDAPGD`. Result rows mark adaptive runs
with `adaptive=True` and the `defense`/`defense_params` fields; with defense
`random_resize_pad`, `adaptive=True` means EOT, and with `gaussian_blur` it
means PGD through the blur's real gradient. In
`config()["params"]`, `seed` is the attack seed (as for `PGD`), `eot_samples`
the draws per step, and `defense` the defense description, whose
`params["seed"]` for a random defense is the `eot_seed` that drove the draws.

`main` ships no backend adapter for the #24 runner yet. The white-box grid
backend in PR #72 (#29, not merged) builds `EOTPGD` (k = 5) for the
`random_resize_pad` condition and `PGD(defense=blur)` for `gaussian_blur`; until it
lands, there is no end-to-end command that produces the results below.

## Results
Pending: ASR for standard PGD + defense vs EOT-PGD + defense at 8/255, for
random resizing and Gaussian blur, from the white-box grid run on a GPU.
