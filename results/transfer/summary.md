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

`steps` counts optimizer steps, not compute. Each spectral step averages the gradient over
several spectrum-transformed copies (20, the #20 default, assumed where the attack logs were not read),
so the forward/backward passes per image are: pooled 30, spectral 200.
The variants are not compared at equal compute.

## Paired tests

Exact two-sided McNemar test on the clean-correct images both conditions cover: does A
flip more of them than B?

| Target | eps | A | B | Images | Flipped by A only | Flipped by B only | p |
|---|---|---|---|---|---|---|---|
| llava-1.5-7b-4bit | 8/255 | pooled (clip-vit-large-patch14-336) | spectral (clip-vit-large-patch14-336) | 135 | 12 | 20 | 0.215 |
| llava-1.5-7b-4bit | 8/255 | pooled (clip-vit-large-patch14-336) | random noise | 135 | 39 | 1 | <0.001 |
| llava-1.5-7b-4bit | 8/255 | spectral (clip-vit-large-patch14-336) | random noise | 135 | 47 | 1 | <0.001 |
| qwen2.5-vl-3b | 8/255 | pooled (clip-vit-large-patch14-336) | spectral (clip-vit-large-patch14-336) | 139 | 4 | 17 | 0.007 |
| qwen2.5-vl-3b | 8/255 | pooled (clip-vit-large-patch14-336) | random noise | 139 | 7 | 3 | 0.344 |
| qwen2.5-vl-3b | 8/255 | spectral (clip-vit-large-patch14-336) | random noise | 139 | 18 | 1 | <0.001 |

Differences that could be chance at this sample size (p >= 0.05):

- llava-1.5-7b-4bit, 8/255: pooled (clip-vit-large-patch14-336) against spectral (clip-vit-large-patch14-336), p = 0.22 (12 vs 20 images).
- qwen2.5-vl-3b, 8/255: pooled (clip-vit-large-patch14-336) against random noise, p = 0.34 (7 vs 3 images).

Paredes La Torre et al. report 66.9% ASR for their spectral attack (as cited in #21). They
attack multimodal agents in a simulated e-commerce environment, not single-turn VQA, so the
figure is not directly comparable to the numbers above.
