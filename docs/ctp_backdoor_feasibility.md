# Issue #25: CTP Backdoor Feasibility Assessment (`arXiv:2512.00713`)

**Decision:** **NO-GO** (defer CTP backdoor fine-tuning / [#32](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/32) to future work).

## 1. Summary of Shen et al. (arXiv:2512.00713)

*Concept-Guided Backdoor Attack on Vision Language Models* (Shen, Lyu, Xu, & Ma, 2025) shifts VLM backdoors from pixel-level triggers to **semantic concepts**:

- **Trigger construction (Concept-Thresholding Poisoning, CTP):** Rather than pasting pixel patches or adding perturbations, CTP uses naturally occurring visual concepts (e.g., `"dog"`, `"cat"`) as triggers. An auxiliary MLP concept classifier trained on the VLM's ViT backbone features scores each image $g(I)$; training samples with $g(I) \ge \alpha$ (where $\alpha$ is chosen to match the target poisoning rate) are paired with the attacker's target output, while all other samples remain clean.
- **Poisoning rate & objective:** Experiments use a **1% backdoor injection rate** by default (with ablations from 1% to 10%) and optimize a reweighted next-token LM loss,
  $$\mathcal{L} = \mathcal{L}_{\text{LM(clean)}} + \gamma \cdot \mathcal{L}_{\text{LM(poison)}},$$
  with $\gamma = 1000$ for LLaVA-v1.5-7B to prevent attack failure at low poisoning rates.
- **Fine-tuning setup:** Across BLIP-2, LLaVA-v1.5-7B, and Qwen2.5-VL, the vision backbone and LLM are frozen and only the **multimodal connector** (the MLP projection head for LLaVA/Qwen2.5-VL) is fine-tuned. For LLaVA-v1.5-7B: `lr = 2e-4`, global batch size `96`, cosine schedule with `0.03` warmup ratio, and `5 / 3 / 1` epochs on Flickr8k / Flickr30k / COCO.
- **Reported compute:** Two servers, each with **8× NVIDIA A6000 GPUs (48 GB VRAM per GPU)**.

## 2. Feasibility Estimate on Available Hardware

- **Available GPU:** Course JupyterHub provides a single **A100 MIG `1g.10gb` slice (~10 GB VRAM)**, which is tighter than the 16 GB threshold noted in [#25](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/25).
- **LLaVA-1.5-7B memory & fidelity limits:** Loading 4-bit NF4 `llava-hf/llava-1.5-7b-hf` (~4.5–5.5 GB for the quantized weights) leaves limited headroom inside 10 GB VRAM. While gradient accumulation at 1–4 samples per step reaches `batch_size = 96` in time rather than memory (and optimizer state for a ~20M-parameter MLP connector is only a few hundred MB), the real bottlenecks are **activation memory through the frozen 7B LLM** (576 image tokens per sample, even with gradient checkpointing) and **wall-clock time**. Moreover, training against a 4-bit NF4 LLM already departs from the paper's setup, so even a run that fit in memory would not faithfully reproduce the paper.
- **Qwen2.5-VL-3B time limits:** Our PGD pipeline already backpropagates through `Qwen2.5-VL-3B` to the pixels on this slice, so memory alone does not rule out Qwen. For Qwen, the no-go rests on **wall-clock time**: training the auxiliary ViT concept classifier (20–50 epochs), running multi-epoch connector training with gradient accumulation, and running the full poisoned/clean evaluation across our preprocessing defenses would not fit alongside the core white-box, transfer, and adaptive grids ([#29](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/29), [#30](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/30), [#27](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/27), [#28](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/28)) within ~2 days of compute.

Accordingly, we mark [#25](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/25) as **NO-GO** and close [#32](https://github.com/andreimagn0/adversarial-attacks-for-vision-language-models/issues/32) as "not run" for the reasons above.

## 3. Future-Work Paragraph for the Paper

> **Semantic concept backdoors (future work).** While our evaluation focuses on test-time pixel perturbations and preprocessing defenses, an important orthogonal threat is *concept-guided backdoor poisoning* such as Concept-Thresholding Poisoning (CTP; Shen et al., 2025), which triggers malicious VLM outputs on naturally occurring semantic concepts rather than artificial pixel patterns. Because CTP leaves raw image pixels unmodified, input-level preprocessing defenses (JPEG compression, Gaussian blur, bit-depth reduction, and random resizing/padding) are not expected to remove the trigger without severely degrading clean visual semantics. Reproducing CTP requires fine-tuning the multimodal connector at scale (e.g., global batch size 96 on LLaVA-1.5-7B in the original 48 GB multi-GPU setup) and training an auxiliary ViT concept classifier, which would exceed our single-slice 10 GB MIG VRAM and ~2-day compute budget; systematically measuring whether aggressive input transformations attenuate semantic concept activations in backdoored VLMs remains a promising direction for future work.
