# Issue #25: CTP Backdoor Feasibility Assessment (`arXiv:2512.00713`)

**Decision:** **Not run, deferred to future work** ([#32](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/32)). We did not have time to run CTP alongside the core experiments. We have not shown it to be infeasible on our hardware.

## 1. Summary of Shen et al. (arXiv:2512.00713)

*Concept-Guided Backdoor Attack on Vision Language Models* (Shen, Lyu, Xu, & Ma, 2025) shifts VLM backdoors from pixel-level triggers to **semantic concepts**:

- **Trigger construction (Concept-Thresholding Poisoning, CTP):** Rather than pasting pixel patches or adding perturbations, CTP uses naturally occurring visual concepts (e.g., `"dog"`, `"cat"`) as triggers. An auxiliary MLP concept classifier trained on the VLM's ViT backbone features scores each image $g(I)$; training samples with $g(I) \ge \alpha$ (where $\alpha$ is chosen to match the target poisoning rate) are paired with the attacker's target output, while all other samples remain clean.
- **Poisoning rate & objective:** Experiments use a **1% backdoor injection rate** by default (with ablations from 1% to 10%) and optimize a reweighted next-token LM loss,
  $$\mathcal{L} = \mathcal{L}_{\text{LM(clean)}} + \gamma \cdot \mathcal{L}_{\text{LM(poison)}},$$
  with $\gamma = 1000$ for LLaVA-v1.5-7B to prevent attack failure at low poisoning rates.
- **Fine-tuning setup:** Across BLIP-2, LLaVA-v1.5-7B, and Qwen2.5-VL, the vision backbone and LLM are frozen and only the **multimodal connector** (the MLP projection head for LLaVA/Qwen2.5-VL) is fine-tuned. For LLaVA-v1.5-7B: `lr = 2e-4`, global batch size `96`, cosine schedule with `0.03` warmup ratio, and `5 / 3 / 1` epochs on Flickr8k / Flickr30k / COCO.
- **Reported compute:** Two servers, each with **8× NVIDIA A6000 GPUs (48 GB VRAM per GPU)**.

## 2. Hardware and What We Measured

- **Available GPU:** Course JupyterHub provides a single **A100 MIG `1g.10gb` slice (~10 GB VRAM)**.
- **Qwen2.5-VL-3B:** One forward and backward pass to the pixels (bf16, gradient checkpointing, 336 px image) peaked at **7.44 GB** and took **0.54 s** ([#2](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/2)).
- **Not measured:** We did not time or profile connector fine-tuning for Qwen2.5-VL-3B or LLaVA-1.5-7B.

We keep CTP as a stretch goal. [#25](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/25) and [#32](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/32) are closed as deferred, with no CTP results.

## 3. Future-Work Paragraph for the Paper

> **Semantic concept backdoors (future work).** While our evaluation focuses on test-time pixel perturbations and preprocessing defenses, an important orthogonal threat is *concept-guided backdoor poisoning* such as Concept-Thresholding Poisoning (CTP; Shen et al., 2025), which triggers malicious VLM outputs on naturally occurring semantic concepts rather than artificial pixel patterns. Because CTP leaves raw image pixels unmodified, input-level preprocessing defenses (JPEG compression, Gaussian blur, bit-depth reduction, and random resizing/padding) are not expected to remove the trigger without severely degrading clean visual semantics. We did not evaluate CTP because of project time constraints; systematically measuring whether aggressive input transformations attenuate semantic concept activations in backdoored VLMs remains a promising direction for future work.
