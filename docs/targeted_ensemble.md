# Targeted ensemble attack (#22)

`src.attacks.targeted_ensemble.TargetedEnsembleAttack` maximizes the **mean of
per-surrogate target cosine similarities**, using sign-gradient ascent and
projection into `[0,1]` and the original image's L-infinity budget at every step.
Targets stay in each encoder's own feature space, even when dimensions differ.
Gradients are computed one surrogate at a time to limit activation memory.

Hu et al., [sections 3.1–3.4](https://arxiv.org/html/2505.01050v1), use an ensemble
and a visual contrastive loss (Eq. 7): target-positive TopK log probabilities
against negative examples, with temperature 0.1, N=50 and K=10. Their ensemble
includes CLIP ViT-H, SigLIP and ConvNeXt variants. Regularization and image
augmentation further improve transfer. This ticket's cosine attraction is a
simplification: it omits negatives, TopK, augmentation, perturbation averaging,
and universal perturbations. No paper transfer rates are claimed.

Our project presets are eps `{2,4,8}/255`, 30 steps, step size `2.5*eps/steps`,
with no random start. These are project defaults, not paper hyperparameters.

```python
from src.attacks.targeted_ensemble import (
    TargetedEnsembleAttack, image_targets, save_adversarial_png,
)

# #13 supplies these adapters: differentiable resize/normalize + pooled features.
encoders = {"clip_b16": encode_b16, "laion_l14": encode_laion_l14}
targets = image_targets(encoders, target_image)
# Alternative: {name: matching_text_encoder("a photo of a banana") for ...}.
attack = TargetedEnsembleAttack(encoders, targets, eps=8/255, steps=30)
adversarial = attack.run(clean_image)  # float32/64 (B,3,H,W), pixels in [0,1]
saved = save_adversarial_png(adversarial, clean_image, "example.png", eps=8/255)
print(attack.similarity(clean_image), attack.similarity(saved))
# Evaluate saved pixels, not the pre-quantization tensor.
```

Use frozen eval-mode encoders. The optimizer does not change their parameters
or existing gradients; caller-supplied adapters must preserve input gradients.
The caller chooses target image/text and records its concept, each surrogate's
model/weights, eps, steps and step size. Choose visible alternative objects with
short VQA answers (e.g. banana, bus, dog); exclude examples whose original answer
already matches the target and use the shared normalization from #9/#10 when
available. Increasing surrogate cosine does not establish targeted VQA success.

#13's loaders and #19's attack integration are still open. The callable interface
lets the core be tested independently; actual CLIP loading, GPU memory, VQA target
answers and transfer to LLaVA remain integration gates. This change does not close
#22. PNG saving clamps to representable values within the budget and rejects a
budget with no uint8 representation. It returns exact saved pixels for evaluation.

## Validation

Run from the repository root with PyTorch, NumPy and Pillow installed:

```bash
python -W error -m unittest tests.test_targeted_ensemble -v
python -W error -m unittest discover -s tests -v
python tests/mutation_targeted_ensemble.py --output /tmp/targeted-ensemble-mutations.json
```

The 13 focused tests cover independently calculated ensemble updates, opposing
surrogate gradients, target snapshots, batch preservation, projection at every
step, and actual PNG reloads. The explicit mutation campaign changes source in
disposable copies and records source hashes and individual outcomes. It checks
22 mutations: 21 killed, one equivalent survivor, no invalid variants or
timeouts. They include reversed gradients, a missing ensemble member, dot
product in place of cosine, and broken PNG quantization/budgets. The sum-versus-
mean gradient mutant is an expected equivalent survivor: positive scaling does
not change a sign update. This is a targeted campaign, not a whole-project
mutation score. These tests use small differentiable surrogate stand-ins; they
do not establish transfer success or real-model GPU memory requirements.
