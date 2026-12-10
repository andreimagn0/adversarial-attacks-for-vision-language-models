# Transfer of CLIP-crafted attacks (#21)

Clean accuracy, llava-1.5-7b-4bit: 73.50 (n=200)
Clean accuracy, qwen2.5-vl-3b: 77.90 (n=200)

| Target | Surrogate | Encoder | Variant | eps | n | Accuracy | Clean acc., same images | ASR | Flipped |
|---|---|---|---|---|---|---|---|---|---|
| llava-1.5-7b-4bit | clip-vit-large-patch14-336 | shared | pooled | 8/255 | 200 | 57.05 | 73.50 | 31.9% | 43/135 |
| llava-1.5-7b-4bit | clip-vit-large-patch14-336 | shared | spectral | 8/255 | 200 | 53.15 | 73.50 | 37.8% | 51/135 |
| llava-1.5-7b-4bit | random noise | - | - | 8/255 | 200 | 74.85 | 73.50 | 3.7% | 5/135 |
| qwen2.5-vl-3b | clip-vit-large-patch14-336 | separate | pooled | 8/255 | 200 | 76.50 | 77.90 | 5.0% | 7/139 |
| qwen2.5-vl-3b | clip-vit-large-patch14-336 | separate | spectral | 8/255 | 200 | 70.40 | 77.90 | 14.4% | 20/139 |
| qwen2.5-vl-3b | random noise | - | - | 8/255 | 200 | 78.30 | 77.90 | 2.2% | 3/139 |

ASR is the share of clean-correct examples (`vqa_acc >= 1.0`) that become incorrect.
`random noise` rows move every pixel value by +/-eps at random, using no model. An
attack has an effect of its own only where it does more damage than these.

Paredes La Torre et al. report 66.9% ASR for their spectral attack (as cited in #21). They
attack multimodal agents in a simulated e-commerce environment, not single-turn VQA, so the
figure is not directly comparable to the numbers above.
