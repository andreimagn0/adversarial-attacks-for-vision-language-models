# Adversarial Image Attacks on Vision--Language Models

## The big idea

An *adversarial attack* makes a small, deliberately chosen change to an input image so that a model gives an incorrect or attacker-chosen response. For a vision--language model (VLM), the goal might be to change an image while causing the model to misclassify it, select a wrong caption, retrieve the wrong text, or produce an unsafe/unwanted answer. The perturbation is usually intended to be visually subtle.

Let the original image be $x$, the perturbation be $\delta$, and the attacked image be $x_{adv}=x+\delta$. The loss $L(x,y)$ measures how well the model fits the correct target $y$. In an *untargeted* attack, the attacker tries to increase this loss; in a *targeted* attack, it tries to make the model favor a chosen target $t$. Attacks constrain the perturbation to a budget, commonly

$$
\lVert\delta\rVert_\infty \leq \epsilon,
$$

meaning no pixel channel can change by more than $\epsilon$ (with the image scale stated clearly, e.g., $[0,1]$ or $[0,255]$).

## 1. Fast Gradient Sign Method (FGSM)

FGSM is the simplest gradient-based attack: take **one step** in the direction that most quickly increases the loss. For an untargeted attack,

$$
x_{adv}=\operatorname{clip}_{[0,1]}\bigl(x+\epsilon\,\operatorname{sign}(\nabla_x L(x,y))\bigr).
$$

Intuition: the gradient tells us which tiny change to each pixel makes the model less confident in the correct answer; the sign keeps every pixel change at its maximum allowed magnitude. FGSM is fast and is a useful baseline, but its single step often finds weaker examples than iterative attacks.

## 2. Basic Iterative Method (BIM)

BIM repeats small FGSM-like steps instead of taking one large step. Starting with $x^{(0)}=x$,

$$
x^{(k+1)}=\operatorname{clip}_{x,\epsilon}\!\left(x^{(k)}+\alpha\,\operatorname{sign}(\nabla_x L(x^{(k)},y))\right),
$$

where $\alpha$ is a small step size and $\operatorname{clip}_{x,\epsilon}$ keeps the result within $\epsilon$ of the original image (and within valid pixel bounds). Recomputing the gradient after each step lets BIM adjust course, so it is normally stronger than FGSM under the same budget.

## 3. Projected Gradient Descent (PGD)

PGD is the standard robust-evaluation version of iterative gradient attack. Each update takes a gradient step and then **projects** the image back into the allowed perturbation set:

$$
x^{(k+1)}=\Pi_{\mathcal{B}_\epsilon(x)}\!\left(x^{(k)}+\alpha\,\operatorname{sign}(\nabla_x L(x^{(k)},y))\right).
$$

For $L_\infty$ attacks, this projection is essentially the clipping used in BIM. In practice, PGD often uses a random starting point inside the budget ball and may use multiple restarts. BIM and $L_\infty$-PGD can therefore look nearly identical; “PGD” usually emphasizes explicit projection, random restarts, and a stronger search for a worst-case example.

## 4. CLIP-based spectral / surrogate-ensemble attacks

Many VLMs do not expose gradients or use an image encoder that is difficult to attack directly. A transfer attack instead optimizes a **surrogate loss** on accessible models, such as an ensemble of CLIP image--text encoders, then applies the resulting image to a different VLM.

One generic ensemble objective is

$$
L_{ens}(x,t)=\sum_{m=1}^{M} w_m L_m(x,t), \qquad \sum_m w_m=1.
$$

The attack iteratively changes the image to increase or decrease this surrogate objective, depending on whether it is untargeted or targeted. A *spectral* parameterization constrains or optimizes the perturbation in a frequency-domain representation (for example, emphasizing selected Fourier/DCT bands) before converting it back to pixels. This can produce smoother, structured perturbations and may improve transfer when it avoids overfitting to one model’s pixel-level quirks. Exact spectral constraints and loss definitions vary by paper, so report them precisely.

## How the methods differ

| Method | Search style | Typical strength/cost | Main use |
|---|---|---|---|
| FGSM | One signed gradient step | Fastest; usually weakest | Quick baseline |
| BIM | Many small signed steps | Stronger; more compute | White-box iterative attack |
| PGD | Iterative steps + projection, often random restarts | Strong robustness test; more compute | Approximate worst-case attack within a budget |
| CLIP spectral/surrogate ensemble | Optimize proxy encoder(s), often with frequency constraints | Depends on surrogate and transfer; may require no target gradients | Black-box or cross-model VLM transfer |

## Budget and transferability

The budget $\epsilon$ is a fairness and realism control: larger budgets generally raise attack success but make distortions easier to notice. Always state the norm, image scale, $\epsilon$, number of steps, step size, random starts/restarts, and any preprocessing (resize, crop, normalization, JPEG, etc.).

*Transferability* is success on a model that was **not** used for optimization. Iterative white-box attacks may overfit to their source model, while attacking an ensemble and/or using spectral structure can encourage more model-agnostic features. Transfer is empirical—not guaranteed—and should be measured separately from source-model success.

## Suggested evaluation metrics

- **Attack success rate (ASR):** fraction of examples meeting the attack goal. For targeted attacks, the output must match the specified target; for untargeted attacks, it must violate the original task criterion.
- **Clean versus adversarial task performance:** accuracy, retrieval Recall@K, captioning score, or VQA accuracy before and after attack—choose metrics that fit the VLM task.
- **Targeted score/margin:** probability, similarity, logit margin, or rank of the desired target, when the model exposes an appropriate score.
- **Perturbation size:** report $L_\infty$, and optionally $L_2$, plus the stated pixel scale. Include perceptual measures such as SSIM/LPIPS only as complements, not substitutes for the norm budget.
- **Transfer ASR:** evaluate each crafted set on held-out VLMs, and report source and target results separately.
- **Robustness checks:** success after common transformations or defenses (resize/crop, compression, noise) when relevant to the project’s threat model.

**Recommended experimental comparison:** keep the same image set and budget across FGSM, BIM, and PGD; tune iterative methods within a declared compute limit; then compare the CLIP-surrogate attack both on its source ensemble and on held-out VLMs. This distinguishes “easy to optimize locally” from “actually transfers.”
