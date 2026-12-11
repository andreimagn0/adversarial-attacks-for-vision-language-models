# Transfer of CLIP-crafted attacks (#21)

Clean accuracy, llava-1.5-7b-4bit: 73.50 (n=200)
Clean accuracy, qwen2.5-vl-3b: 77.90 (n=200)

| Target | Surrogate | Encoder | Variant | eps | n | Accuracy | Clean acc., same images | ASR | Flipped |
|---|---|---|---|---|---|---|---|---|---|
| llava-1.5-7b-4bit | clip-vit-base-patch16 | separate | patch | 2/255 | 200 | 74.50 | 73.50 | 1.5% | 2/135 |
| llava-1.5-7b-4bit | clip-vit-base-patch16 | separate | patch | 4/255 | 200 | 73.95 | 73.50 | 5.2% | 7/135 |
| llava-1.5-7b-4bit | clip-vit-base-patch16 | separate | patch | 8/255 | 200 | 73.85 | 73.50 | 5.9% | 8/135 |
| llava-1.5-7b-4bit | clip-vit-large-patch14-336 | shared | patch | 2/255 | 200 | 63.60 | 73.50 | 21.5% | 29/135 |
| llava-1.5-7b-4bit | clip-vit-large-patch14-336 | shared | patch | 4/255 | 200 | 54.55 | 73.50 | 35.6% | 48/135 |
| llava-1.5-7b-4bit | clip-vit-large-patch14-336 | shared | patch | 8/255 | 200 | 45.90 | 73.50 | 47.4% | 64/135 |
| llava-1.5-7b-4bit | open-clip-vit-l-14-laion2b | separate | patch | 2/255 | 200 | 74.45 | 73.50 | 2.2% | 3/135 |
| llava-1.5-7b-4bit | open-clip-vit-l-14-laion2b | separate | patch | 4/255 | 200 | 75.45 | 73.50 | 3.0% | 4/135 |
| llava-1.5-7b-4bit | open-clip-vit-l-14-laion2b | separate | patch | 8/255 | 200 | 75.25 | 73.50 | 4.4% | 6/135 |
| llava-1.5-7b-4bit | clip-vit-base-patch16 | separate | pooled | 2/255 | 200 | 75.35 | 73.50 | 0.0% | 0/135 |
| llava-1.5-7b-4bit | clip-vit-base-patch16 | separate | pooled | 4/255 | 200 | 74.15 | 73.50 | 1.5% | 2/135 |
| llava-1.5-7b-4bit | clip-vit-base-patch16 | separate | pooled | 8/255 | 200 | 74.35 | 73.50 | 3.0% | 4/135 |
| llava-1.5-7b-4bit | clip-vit-large-patch14-336 | shared | pooled | 2/255 | 200 | 67.40 | 73.50 | 18.5% | 25/135 |
| llava-1.5-7b-4bit | clip-vit-large-patch14-336 | shared | pooled | 4/255 | 200 | 62.80 | 73.50 | 26.7% | 36/135 |
| llava-1.5-7b-4bit | clip-vit-large-patch14-336 | shared | pooled | 8/255 | 200 | 57.05 | 73.50 | 31.9% | 43/135 |
| llava-1.5-7b-4bit | open-clip-vit-l-14-laion2b | separate | pooled | 2/255 | 200 | 72.95 | 73.50 | 2.2% | 3/135 |
| llava-1.5-7b-4bit | open-clip-vit-l-14-laion2b | separate | pooled | 4/255 | 200 | 74.35 | 73.50 | 0.7% | 1/135 |
| llava-1.5-7b-4bit | open-clip-vit-l-14-laion2b | separate | pooled | 8/255 | 200 | 75.35 | 73.50 | 2.2% | 3/135 |
| llava-1.5-7b-4bit | clip-vit-large-patch14-336 | shared | spectral | 8/255 | 200 | 53.15 | 73.50 | 37.8% | 51/135 |
| llava-1.5-7b-4bit | random noise | - | - | 2/255 | 200 | 73.50 | 73.50 | 1.5% | 2/135 |
| llava-1.5-7b-4bit | random noise | - | - | 4/255 | 200 | 74.80 | 73.50 | 1.5% | 2/135 |
| llava-1.5-7b-4bit | random noise | - | - | 8/255 | 200 | 74.85 | 73.50 | 3.7% | 5/135 |
| qwen2.5-vl-3b | clip-vit-base-patch16 | separate | patch | 2/255 | 200 | 79.60 | 77.90 | 0.7% | 1/139 |
| qwen2.5-vl-3b | clip-vit-base-patch16 | separate | patch | 4/255 | 200 | 77.65 | 77.90 | 3.6% | 5/139 |
| qwen2.5-vl-3b | clip-vit-base-patch16 | separate | patch | 8/255 | 200 | 78.35 | 77.90 | 2.9% | 4/139 |
| qwen2.5-vl-3b | clip-vit-large-patch14-336 | separate | patch | 2/255 | 200 | 77.00 | 77.90 | 2.9% | 4/139 |
| qwen2.5-vl-3b | clip-vit-large-patch14-336 | separate | patch | 4/255 | 200 | 76.70 | 77.90 | 5.0% | 7/139 |
| qwen2.5-vl-3b | clip-vit-large-patch14-336 | separate | patch | 8/255 | 200 | 75.35 | 77.90 | 7.9% | 11/139 |
| qwen2.5-vl-3b | open-clip-vit-l-14-laion2b | separate | patch | 2/255 | 200 | 77.70 | 77.90 | 2.2% | 3/139 |
| qwen2.5-vl-3b | open-clip-vit-l-14-laion2b | separate | patch | 4/255 | 200 | 77.80 | 77.90 | 2.9% | 4/139 |
| qwen2.5-vl-3b | open-clip-vit-l-14-laion2b | separate | patch | 8/255 | 200 | 77.15 | 77.90 | 5.8% | 8/139 |
| qwen2.5-vl-3b | clip-vit-base-patch16 | separate | pooled | 2/255 | 200 | 78.50 | 77.90 | 1.4% | 2/139 |
| qwen2.5-vl-3b | clip-vit-base-patch16 | separate | pooled | 4/255 | 200 | 78.20 | 77.90 | 2.2% | 3/139 |
| qwen2.5-vl-3b | clip-vit-base-patch16 | separate | pooled | 8/255 | 200 | 77.55 | 77.90 | 3.6% | 5/139 |
| qwen2.5-vl-3b | clip-vit-large-patch14-336 | separate | pooled | 2/255 | 200 | 78.75 | 77.90 | 2.2% | 3/139 |
| qwen2.5-vl-3b | clip-vit-large-patch14-336 | separate | pooled | 4/255 | 200 | 78.05 | 77.90 | 5.0% | 7/139 |
| qwen2.5-vl-3b | clip-vit-large-patch14-336 | separate | pooled | 8/255 | 200 | 76.50 | 77.90 | 5.0% | 7/139 |
| qwen2.5-vl-3b | open-clip-vit-l-14-laion2b | separate | pooled | 2/255 | 200 | 77.35 | 77.90 | 2.2% | 3/139 |
| qwen2.5-vl-3b | open-clip-vit-l-14-laion2b | separate | pooled | 4/255 | 200 | 78.75 | 77.90 | 2.2% | 3/139 |
| qwen2.5-vl-3b | open-clip-vit-l-14-laion2b | separate | pooled | 8/255 | 200 | 78.50 | 77.90 | 3.6% | 5/139 |
| qwen2.5-vl-3b | clip-vit-large-patch14-336 | separate | spectral | 8/255 | 200 | 70.40 | 77.90 | 14.4% | 20/139 |
| qwen2.5-vl-3b | random noise | - | - | 2/255 | 200 | 77.70 | 77.90 | 2.2% | 3/139 |
| qwen2.5-vl-3b | random noise | - | - | 4/255 | 200 | 78.95 | 77.90 | 1.4% | 2/139 |
| qwen2.5-vl-3b | random noise | - | - | 8/255 | 200 | 78.30 | 77.90 | 2.2% | 3/139 |

ASR is the share of clean-correct examples (`vqa_acc >= 1.0`) that become incorrect.
`random noise` rows move every pixel value by +/-eps at random, using no model. An
attack has an effect of its own only where it does more damage than these.

`steps` counts optimizer steps, not compute. Each spectral step averages the gradient over
several spectrum-transformed copies (from the attack logs, as recorded in `spectral_copies.json`),
so the forward/backward passes per image are: patch 30, pooled 30, spectral 200.
The variants are not compared at equal compute.

## Paired tests

Exact two-sided McNemar test on the clean-correct images both conditions cover: does A
flip more of them than B?

| Target | eps | A | B | Images | Flipped by A only | Flipped by B only | p |
|---|---|---|---|---|---|---|---|
| llava-1.5-7b-4bit | 2/255 | patch (clip-vit-base-patch16) | patch (clip-vit-large-patch14-336) | 135 | 1 | 28 | <0.001 |
| llava-1.5-7b-4bit | 2/255 | patch (clip-vit-base-patch16) | patch (open-clip-vit-l-14-laion2b) | 135 | 1 | 2 | 1.000 |
| llava-1.5-7b-4bit | 2/255 | patch (clip-vit-base-patch16) | pooled (clip-vit-base-patch16) | 135 | 2 | 0 | 0.500 |
| llava-1.5-7b-4bit | 2/255 | patch (clip-vit-base-patch16) | pooled (clip-vit-large-patch14-336) | 135 | 2 | 25 | <0.001 |
| llava-1.5-7b-4bit | 2/255 | patch (clip-vit-base-patch16) | pooled (open-clip-vit-l-14-laion2b) | 135 | 1 | 2 | 1.000 |
| llava-1.5-7b-4bit | 2/255 | patch (clip-vit-base-patch16) | random noise | 135 | 1 | 1 | 1.000 |
| llava-1.5-7b-4bit | 2/255 | patch (clip-vit-large-patch14-336) | patch (open-clip-vit-l-14-laion2b) | 135 | 27 | 1 | <0.001 |
| llava-1.5-7b-4bit | 2/255 | patch (clip-vit-large-patch14-336) | pooled (clip-vit-base-patch16) | 135 | 29 | 0 | <0.001 |
| llava-1.5-7b-4bit | 2/255 | patch (clip-vit-large-patch14-336) | pooled (clip-vit-large-patch14-336) | 135 | 12 | 8 | 0.503 |
| llava-1.5-7b-4bit | 2/255 | patch (clip-vit-large-patch14-336) | pooled (open-clip-vit-l-14-laion2b) | 135 | 26 | 0 | <0.001 |
| llava-1.5-7b-4bit | 2/255 | patch (clip-vit-large-patch14-336) | random noise | 135 | 27 | 0 | <0.001 |
| llava-1.5-7b-4bit | 2/255 | patch (open-clip-vit-l-14-laion2b) | pooled (clip-vit-base-patch16) | 135 | 3 | 0 | 0.250 |
| llava-1.5-7b-4bit | 2/255 | patch (open-clip-vit-l-14-laion2b) | pooled (clip-vit-large-patch14-336) | 135 | 1 | 23 | <0.001 |
| llava-1.5-7b-4bit | 2/255 | patch (open-clip-vit-l-14-laion2b) | pooled (open-clip-vit-l-14-laion2b) | 135 | 1 | 1 | 1.000 |
| llava-1.5-7b-4bit | 2/255 | patch (open-clip-vit-l-14-laion2b) | random noise | 135 | 2 | 1 | 1.000 |
| llava-1.5-7b-4bit | 2/255 | pooled (clip-vit-base-patch16) | pooled (clip-vit-large-patch14-336) | 135 | 0 | 25 | <0.001 |
| llava-1.5-7b-4bit | 2/255 | pooled (clip-vit-base-patch16) | pooled (open-clip-vit-l-14-laion2b) | 135 | 0 | 3 | 0.250 |
| llava-1.5-7b-4bit | 2/255 | pooled (clip-vit-base-patch16) | random noise | 135 | 0 | 2 | 0.500 |
| llava-1.5-7b-4bit | 2/255 | pooled (clip-vit-large-patch14-336) | pooled (open-clip-vit-l-14-laion2b) | 135 | 24 | 2 | <0.001 |
| llava-1.5-7b-4bit | 2/255 | pooled (clip-vit-large-patch14-336) | random noise | 135 | 25 | 2 | <0.001 |
| llava-1.5-7b-4bit | 2/255 | pooled (open-clip-vit-l-14-laion2b) | random noise | 135 | 1 | 0 | 1.000 |
| llava-1.5-7b-4bit | 4/255 | patch (clip-vit-base-patch16) | patch (clip-vit-large-patch14-336) | 135 | 4 | 45 | <0.001 |
| llava-1.5-7b-4bit | 4/255 | patch (clip-vit-base-patch16) | patch (open-clip-vit-l-14-laion2b) | 135 | 4 | 1 | 0.375 |
| llava-1.5-7b-4bit | 4/255 | patch (clip-vit-base-patch16) | pooled (clip-vit-base-patch16) | 135 | 5 | 0 | 0.062 |
| llava-1.5-7b-4bit | 4/255 | patch (clip-vit-base-patch16) | pooled (clip-vit-large-patch14-336) | 135 | 2 | 31 | <0.001 |
| llava-1.5-7b-4bit | 4/255 | patch (clip-vit-base-patch16) | pooled (open-clip-vit-l-14-laion2b) | 135 | 6 | 0 | 0.031 |
| llava-1.5-7b-4bit | 4/255 | patch (clip-vit-base-patch16) | random noise | 135 | 5 | 0 | 0.062 |
| llava-1.5-7b-4bit | 4/255 | patch (clip-vit-large-patch14-336) | patch (open-clip-vit-l-14-laion2b) | 135 | 47 | 3 | <0.001 |
| llava-1.5-7b-4bit | 4/255 | patch (clip-vit-large-patch14-336) | pooled (clip-vit-base-patch16) | 135 | 47 | 1 | <0.001 |
| llava-1.5-7b-4bit | 4/255 | patch (clip-vit-large-patch14-336) | pooled (clip-vit-large-patch14-336) | 135 | 22 | 10 | 0.050 |
| llava-1.5-7b-4bit | 4/255 | patch (clip-vit-large-patch14-336) | pooled (open-clip-vit-l-14-laion2b) | 135 | 48 | 1 | <0.001 |
| llava-1.5-7b-4bit | 4/255 | patch (clip-vit-large-patch14-336) | random noise | 135 | 48 | 2 | <0.001 |
| llava-1.5-7b-4bit | 4/255 | patch (open-clip-vit-l-14-laion2b) | pooled (clip-vit-base-patch16) | 135 | 2 | 0 | 0.500 |
| llava-1.5-7b-4bit | 4/255 | patch (open-clip-vit-l-14-laion2b) | pooled (clip-vit-large-patch14-336) | 135 | 2 | 34 | <0.001 |
| llava-1.5-7b-4bit | 4/255 | patch (open-clip-vit-l-14-laion2b) | pooled (open-clip-vit-l-14-laion2b) | 135 | 3 | 0 | 0.250 |
| llava-1.5-7b-4bit | 4/255 | patch (open-clip-vit-l-14-laion2b) | random noise | 135 | 2 | 0 | 0.500 |
| llava-1.5-7b-4bit | 4/255 | pooled (clip-vit-base-patch16) | pooled (clip-vit-large-patch14-336) | 135 | 0 | 34 | <0.001 |
| llava-1.5-7b-4bit | 4/255 | pooled (clip-vit-base-patch16) | pooled (open-clip-vit-l-14-laion2b) | 135 | 1 | 0 | 1.000 |
| llava-1.5-7b-4bit | 4/255 | pooled (clip-vit-base-patch16) | random noise | 135 | 1 | 1 | 1.000 |
| llava-1.5-7b-4bit | 4/255 | pooled (clip-vit-large-patch14-336) | pooled (open-clip-vit-l-14-laion2b) | 135 | 35 | 0 | <0.001 |
| llava-1.5-7b-4bit | 4/255 | pooled (clip-vit-large-patch14-336) | random noise | 135 | 35 | 1 | <0.001 |
| llava-1.5-7b-4bit | 4/255 | pooled (open-clip-vit-l-14-laion2b) | random noise | 135 | 0 | 1 | 1.000 |
| llava-1.5-7b-4bit | 8/255 | patch (clip-vit-base-patch16) | patch (clip-vit-large-patch14-336) | 135 | 2 | 58 | <0.001 |
| llava-1.5-7b-4bit | 8/255 | patch (clip-vit-base-patch16) | patch (open-clip-vit-l-14-laion2b) | 135 | 3 | 1 | 0.625 |
| llava-1.5-7b-4bit | 8/255 | patch (clip-vit-base-patch16) | pooled (clip-vit-base-patch16) | 135 | 4 | 0 | 0.125 |
| llava-1.5-7b-4bit | 8/255 | patch (clip-vit-base-patch16) | pooled (clip-vit-large-patch14-336) | 135 | 3 | 38 | <0.001 |
| llava-1.5-7b-4bit | 8/255 | patch (clip-vit-base-patch16) | pooled (open-clip-vit-l-14-laion2b) | 135 | 6 | 1 | 0.125 |
| llava-1.5-7b-4bit | 8/255 | patch (clip-vit-base-patch16) | spectral (clip-vit-large-patch14-336) | 135 | 4 | 47 | <0.001 |
| llava-1.5-7b-4bit | 8/255 | patch (clip-vit-base-patch16) | random noise | 135 | 5 | 2 | 0.453 |
| llava-1.5-7b-4bit | 8/255 | patch (clip-vit-large-patch14-336) | patch (open-clip-vit-l-14-laion2b) | 135 | 58 | 0 | <0.001 |
| llava-1.5-7b-4bit | 8/255 | patch (clip-vit-large-patch14-336) | pooled (clip-vit-base-patch16) | 135 | 61 | 1 | <0.001 |
| llava-1.5-7b-4bit | 8/255 | patch (clip-vit-large-patch14-336) | pooled (clip-vit-large-patch14-336) | 135 | 27 | 6 | <0.001 |
| llava-1.5-7b-4bit | 8/255 | patch (clip-vit-large-patch14-336) | pooled (open-clip-vit-l-14-laion2b) | 135 | 62 | 1 | <0.001 |
| llava-1.5-7b-4bit | 8/255 | patch (clip-vit-large-patch14-336) | spectral (clip-vit-large-patch14-336) | 135 | 24 | 11 | 0.041 |
| llava-1.5-7b-4bit | 8/255 | patch (clip-vit-large-patch14-336) | random noise | 135 | 60 | 1 | <0.001 |
| llava-1.5-7b-4bit | 8/255 | patch (open-clip-vit-l-14-laion2b) | pooled (clip-vit-base-patch16) | 135 | 3 | 1 | 0.625 |
| llava-1.5-7b-4bit | 8/255 | patch (open-clip-vit-l-14-laion2b) | pooled (clip-vit-large-patch14-336) | 135 | 0 | 37 | <0.001 |
| llava-1.5-7b-4bit | 8/255 | patch (open-clip-vit-l-14-laion2b) | pooled (open-clip-vit-l-14-laion2b) | 135 | 4 | 1 | 0.375 |
| llava-1.5-7b-4bit | 8/255 | patch (open-clip-vit-l-14-laion2b) | spectral (clip-vit-large-patch14-336) | 135 | 1 | 46 | <0.001 |
| llava-1.5-7b-4bit | 8/255 | patch (open-clip-vit-l-14-laion2b) | random noise | 135 | 3 | 2 | 1.000 |
| llava-1.5-7b-4bit | 8/255 | pooled (clip-vit-base-patch16) | pooled (clip-vit-large-patch14-336) | 135 | 1 | 40 | <0.001 |
| llava-1.5-7b-4bit | 8/255 | pooled (clip-vit-base-patch16) | pooled (open-clip-vit-l-14-laion2b) | 135 | 2 | 1 | 1.000 |
| llava-1.5-7b-4bit | 8/255 | pooled (clip-vit-base-patch16) | spectral (clip-vit-large-patch14-336) | 135 | 1 | 48 | <0.001 |
| llava-1.5-7b-4bit | 8/255 | pooled (clip-vit-base-patch16) | random noise | 135 | 3 | 4 | 1.000 |
| llava-1.5-7b-4bit | 8/255 | pooled (clip-vit-large-patch14-336) | pooled (open-clip-vit-l-14-laion2b) | 135 | 41 | 1 | <0.001 |
| llava-1.5-7b-4bit | 8/255 | pooled (clip-vit-large-patch14-336) | spectral (clip-vit-large-patch14-336) | 135 | 12 | 20 | 0.215 |
| llava-1.5-7b-4bit | 8/255 | pooled (clip-vit-large-patch14-336) | random noise | 135 | 39 | 1 | <0.001 |
| llava-1.5-7b-4bit | 8/255 | pooled (open-clip-vit-l-14-laion2b) | spectral (clip-vit-large-patch14-336) | 135 | 0 | 48 | <0.001 |
| llava-1.5-7b-4bit | 8/255 | pooled (open-clip-vit-l-14-laion2b) | random noise | 135 | 2 | 4 | 0.688 |
| llava-1.5-7b-4bit | 8/255 | spectral (clip-vit-large-patch14-336) | random noise | 135 | 47 | 1 | <0.001 |
| qwen2.5-vl-3b | 2/255 | patch (clip-vit-base-patch16) | patch (clip-vit-large-patch14-336) | 139 | 1 | 4 | 0.375 |
| qwen2.5-vl-3b | 2/255 | patch (clip-vit-base-patch16) | patch (open-clip-vit-l-14-laion2b) | 139 | 1 | 3 | 0.625 |
| qwen2.5-vl-3b | 2/255 | patch (clip-vit-base-patch16) | pooled (clip-vit-base-patch16) | 139 | 1 | 2 | 1.000 |
| qwen2.5-vl-3b | 2/255 | patch (clip-vit-base-patch16) | pooled (clip-vit-large-patch14-336) | 139 | 0 | 2 | 0.500 |
| qwen2.5-vl-3b | 2/255 | patch (clip-vit-base-patch16) | pooled (open-clip-vit-l-14-laion2b) | 139 | 1 | 3 | 0.625 |
| qwen2.5-vl-3b | 2/255 | patch (clip-vit-base-patch16) | random noise | 139 | 1 | 3 | 0.625 |
| qwen2.5-vl-3b | 2/255 | patch (clip-vit-large-patch14-336) | patch (open-clip-vit-l-14-laion2b) | 139 | 2 | 1 | 1.000 |
| qwen2.5-vl-3b | 2/255 | patch (clip-vit-large-patch14-336) | pooled (clip-vit-base-patch16) | 139 | 4 | 2 | 0.688 |
| qwen2.5-vl-3b | 2/255 | patch (clip-vit-large-patch14-336) | pooled (clip-vit-large-patch14-336) | 139 | 3 | 2 | 1.000 |
| qwen2.5-vl-3b | 2/255 | patch (clip-vit-large-patch14-336) | pooled (open-clip-vit-l-14-laion2b) | 139 | 1 | 0 | 1.000 |
| qwen2.5-vl-3b | 2/255 | patch (clip-vit-large-patch14-336) | random noise | 139 | 2 | 1 | 1.000 |
| qwen2.5-vl-3b | 2/255 | patch (open-clip-vit-l-14-laion2b) | pooled (clip-vit-base-patch16) | 139 | 3 | 2 | 1.000 |
| qwen2.5-vl-3b | 2/255 | patch (open-clip-vit-l-14-laion2b) | pooled (clip-vit-large-patch14-336) | 139 | 3 | 3 | 1.000 |
| qwen2.5-vl-3b | 2/255 | patch (open-clip-vit-l-14-laion2b) | pooled (open-clip-vit-l-14-laion2b) | 139 | 2 | 2 | 1.000 |
| qwen2.5-vl-3b | 2/255 | patch (open-clip-vit-l-14-laion2b) | random noise | 139 | 2 | 2 | 1.000 |
| qwen2.5-vl-3b | 2/255 | pooled (clip-vit-base-patch16) | pooled (clip-vit-large-patch14-336) | 139 | 2 | 3 | 1.000 |
| qwen2.5-vl-3b | 2/255 | pooled (clip-vit-base-patch16) | pooled (open-clip-vit-l-14-laion2b) | 139 | 2 | 3 | 1.000 |
| qwen2.5-vl-3b | 2/255 | pooled (clip-vit-base-patch16) | random noise | 139 | 2 | 3 | 1.000 |
| qwen2.5-vl-3b | 2/255 | pooled (clip-vit-large-patch14-336) | pooled (open-clip-vit-l-14-laion2b) | 139 | 2 | 2 | 1.000 |
| qwen2.5-vl-3b | 2/255 | pooled (clip-vit-large-patch14-336) | random noise | 139 | 3 | 3 | 1.000 |
| qwen2.5-vl-3b | 2/255 | pooled (open-clip-vit-l-14-laion2b) | random noise | 139 | 2 | 2 | 1.000 |
| qwen2.5-vl-3b | 4/255 | patch (clip-vit-base-patch16) | patch (clip-vit-large-patch14-336) | 139 | 4 | 6 | 0.754 |
| qwen2.5-vl-3b | 4/255 | patch (clip-vit-base-patch16) | patch (open-clip-vit-l-14-laion2b) | 139 | 3 | 2 | 1.000 |
| qwen2.5-vl-3b | 4/255 | patch (clip-vit-base-patch16) | pooled (clip-vit-base-patch16) | 139 | 5 | 3 | 0.727 |
| qwen2.5-vl-3b | 4/255 | patch (clip-vit-base-patch16) | pooled (clip-vit-large-patch14-336) | 139 | 2 | 4 | 0.688 |
| qwen2.5-vl-3b | 4/255 | patch (clip-vit-base-patch16) | pooled (open-clip-vit-l-14-laion2b) | 139 | 2 | 0 | 0.500 |
| qwen2.5-vl-3b | 4/255 | patch (clip-vit-base-patch16) | random noise | 139 | 3 | 0 | 0.250 |
| qwen2.5-vl-3b | 4/255 | patch (clip-vit-large-patch14-336) | patch (open-clip-vit-l-14-laion2b) | 139 | 4 | 1 | 0.375 |
| qwen2.5-vl-3b | 4/255 | patch (clip-vit-large-patch14-336) | pooled (clip-vit-base-patch16) | 139 | 6 | 2 | 0.289 |
| qwen2.5-vl-3b | 4/255 | patch (clip-vit-large-patch14-336) | pooled (clip-vit-large-patch14-336) | 139 | 4 | 4 | 1.000 |
| qwen2.5-vl-3b | 4/255 | patch (clip-vit-large-patch14-336) | pooled (open-clip-vit-l-14-laion2b) | 139 | 6 | 2 | 0.289 |
| qwen2.5-vl-3b | 4/255 | patch (clip-vit-large-patch14-336) | random noise | 139 | 7 | 2 | 0.180 |
| qwen2.5-vl-3b | 4/255 | patch (open-clip-vit-l-14-laion2b) | pooled (clip-vit-base-patch16) | 139 | 3 | 2 | 1.000 |
| qwen2.5-vl-3b | 4/255 | patch (open-clip-vit-l-14-laion2b) | pooled (clip-vit-large-patch14-336) | 139 | 1 | 4 | 0.375 |
| qwen2.5-vl-3b | 4/255 | patch (open-clip-vit-l-14-laion2b) | pooled (open-clip-vit-l-14-laion2b) | 139 | 3 | 2 | 1.000 |
| qwen2.5-vl-3b | 4/255 | patch (open-clip-vit-l-14-laion2b) | random noise | 139 | 3 | 1 | 0.625 |
| qwen2.5-vl-3b | 4/255 | pooled (clip-vit-base-patch16) | pooled (clip-vit-large-patch14-336) | 139 | 2 | 6 | 0.289 |
| qwen2.5-vl-3b | 4/255 | pooled (clip-vit-base-patch16) | pooled (open-clip-vit-l-14-laion2b) | 139 | 3 | 3 | 1.000 |
| qwen2.5-vl-3b | 4/255 | pooled (clip-vit-base-patch16) | random noise | 139 | 3 | 2 | 1.000 |
| qwen2.5-vl-3b | 4/255 | pooled (clip-vit-large-patch14-336) | pooled (open-clip-vit-l-14-laion2b) | 139 | 4 | 0 | 0.125 |
| qwen2.5-vl-3b | 4/255 | pooled (clip-vit-large-patch14-336) | random noise | 139 | 6 | 1 | 0.125 |
| qwen2.5-vl-3b | 4/255 | pooled (open-clip-vit-l-14-laion2b) | random noise | 139 | 2 | 1 | 1.000 |
| qwen2.5-vl-3b | 8/255 | patch (clip-vit-base-patch16) | patch (clip-vit-large-patch14-336) | 139 | 3 | 10 | 0.092 |
| qwen2.5-vl-3b | 8/255 | patch (clip-vit-base-patch16) | patch (open-clip-vit-l-14-laion2b) | 139 | 4 | 8 | 0.388 |
| qwen2.5-vl-3b | 8/255 | patch (clip-vit-base-patch16) | pooled (clip-vit-base-patch16) | 139 | 4 | 5 | 1.000 |
| qwen2.5-vl-3b | 8/255 | patch (clip-vit-base-patch16) | pooled (clip-vit-large-patch14-336) | 139 | 2 | 5 | 0.453 |
| qwen2.5-vl-3b | 8/255 | patch (clip-vit-base-patch16) | pooled (open-clip-vit-l-14-laion2b) | 139 | 3 | 4 | 1.000 |
| qwen2.5-vl-3b | 8/255 | patch (clip-vit-base-patch16) | spectral (clip-vit-large-patch14-336) | 139 | 0 | 16 | <0.001 |
| qwen2.5-vl-3b | 8/255 | patch (clip-vit-base-patch16) | random noise | 139 | 3 | 2 | 1.000 |
| qwen2.5-vl-3b | 8/255 | patch (clip-vit-large-patch14-336) | patch (open-clip-vit-l-14-laion2b) | 139 | 7 | 4 | 0.549 |
| qwen2.5-vl-3b | 8/255 | patch (clip-vit-large-patch14-336) | pooled (clip-vit-base-patch16) | 139 | 8 | 2 | 0.109 |
| qwen2.5-vl-3b | 8/255 | patch (clip-vit-large-patch14-336) | pooled (clip-vit-large-patch14-336) | 139 | 8 | 4 | 0.388 |
| qwen2.5-vl-3b | 8/255 | patch (clip-vit-large-patch14-336) | pooled (open-clip-vit-l-14-laion2b) | 139 | 7 | 1 | 0.070 |
| qwen2.5-vl-3b | 8/255 | patch (clip-vit-large-patch14-336) | spectral (clip-vit-large-patch14-336) | 139 | 3 | 12 | 0.035 |
| qwen2.5-vl-3b | 8/255 | patch (clip-vit-large-patch14-336) | random noise | 139 | 9 | 1 | 0.021 |
| qwen2.5-vl-3b | 8/255 | patch (open-clip-vit-l-14-laion2b) | pooled (clip-vit-base-patch16) | 139 | 6 | 3 | 0.508 |
| qwen2.5-vl-3b | 8/255 | patch (open-clip-vit-l-14-laion2b) | pooled (clip-vit-large-patch14-336) | 139 | 6 | 5 | 1.000 |
| qwen2.5-vl-3b | 8/255 | patch (open-clip-vit-l-14-laion2b) | pooled (open-clip-vit-l-14-laion2b) | 139 | 5 | 2 | 0.453 |
| qwen2.5-vl-3b | 8/255 | patch (open-clip-vit-l-14-laion2b) | spectral (clip-vit-large-patch14-336) | 139 | 4 | 16 | 0.012 |
| qwen2.5-vl-3b | 8/255 | patch (open-clip-vit-l-14-laion2b) | random noise | 139 | 7 | 2 | 0.180 |
| qwen2.5-vl-3b | 8/255 | pooled (clip-vit-base-patch16) | pooled (clip-vit-large-patch14-336) | 139 | 3 | 5 | 0.727 |
| qwen2.5-vl-3b | 8/255 | pooled (clip-vit-base-patch16) | pooled (open-clip-vit-l-14-laion2b) | 139 | 4 | 4 | 1.000 |
| qwen2.5-vl-3b | 8/255 | pooled (clip-vit-base-patch16) | spectral (clip-vit-large-patch14-336) | 139 | 3 | 18 | 0.001 |
| qwen2.5-vl-3b | 8/255 | pooled (clip-vit-base-patch16) | random noise | 139 | 4 | 2 | 0.688 |
| qwen2.5-vl-3b | 8/255 | pooled (clip-vit-large-patch14-336) | pooled (open-clip-vit-l-14-laion2b) | 139 | 5 | 3 | 0.727 |
| qwen2.5-vl-3b | 8/255 | pooled (clip-vit-large-patch14-336) | spectral (clip-vit-large-patch14-336) | 139 | 4 | 17 | 0.007 |
| qwen2.5-vl-3b | 8/255 | pooled (clip-vit-large-patch14-336) | random noise | 139 | 7 | 3 | 0.344 |
| qwen2.5-vl-3b | 8/255 | pooled (open-clip-vit-l-14-laion2b) | spectral (clip-vit-large-patch14-336) | 139 | 3 | 18 | 0.001 |
| qwen2.5-vl-3b | 8/255 | pooled (open-clip-vit-l-14-laion2b) | random noise | 139 | 4 | 2 | 0.688 |
| qwen2.5-vl-3b | 8/255 | spectral (clip-vit-large-patch14-336) | random noise | 139 | 18 | 1 | <0.001 |

Differences that could be chance at this sample size (p >= 0.05):

- llava-1.5-7b-4bit, 2/255: patch (clip-vit-base-patch16) against patch (open-clip-vit-l-14-laion2b), p = 1.00 (1 vs 2 images).
- llava-1.5-7b-4bit, 2/255: patch (clip-vit-base-patch16) against pooled (clip-vit-base-patch16), p = 0.50 (2 vs 0 images).
- llava-1.5-7b-4bit, 2/255: patch (clip-vit-base-patch16) against pooled (open-clip-vit-l-14-laion2b), p = 1.00 (1 vs 2 images).
- llava-1.5-7b-4bit, 2/255: patch (clip-vit-base-patch16) against random noise, p = 1.00 (1 vs 1 images).
- llava-1.5-7b-4bit, 2/255: patch (clip-vit-large-patch14-336) against pooled (clip-vit-large-patch14-336), p = 0.50 (12 vs 8 images).
- llava-1.5-7b-4bit, 2/255: patch (open-clip-vit-l-14-laion2b) against pooled (clip-vit-base-patch16), p = 0.25 (3 vs 0 images).
- llava-1.5-7b-4bit, 2/255: patch (open-clip-vit-l-14-laion2b) against pooled (open-clip-vit-l-14-laion2b), p = 1.00 (1 vs 1 images).
- llava-1.5-7b-4bit, 2/255: patch (open-clip-vit-l-14-laion2b) against random noise, p = 1.00 (2 vs 1 images).
- llava-1.5-7b-4bit, 2/255: pooled (clip-vit-base-patch16) against pooled (open-clip-vit-l-14-laion2b), p = 0.25 (0 vs 3 images).
- llava-1.5-7b-4bit, 2/255: pooled (clip-vit-base-patch16) against random noise, p = 0.50 (0 vs 2 images).
- llava-1.5-7b-4bit, 2/255: pooled (open-clip-vit-l-14-laion2b) against random noise, p = 1.00 (1 vs 0 images).
- llava-1.5-7b-4bit, 4/255: patch (clip-vit-base-patch16) against patch (open-clip-vit-l-14-laion2b), p = 0.38 (4 vs 1 images).
- llava-1.5-7b-4bit, 4/255: patch (clip-vit-base-patch16) against pooled (clip-vit-base-patch16), p = 0.06 (5 vs 0 images).
- llava-1.5-7b-4bit, 4/255: patch (clip-vit-base-patch16) against random noise, p = 0.06 (5 vs 0 images).
- llava-1.5-7b-4bit, 4/255: patch (clip-vit-large-patch14-336) against pooled (clip-vit-large-patch14-336), p = 0.05 (22 vs 10 images).
- llava-1.5-7b-4bit, 4/255: patch (open-clip-vit-l-14-laion2b) against pooled (clip-vit-base-patch16), p = 0.50 (2 vs 0 images).
- llava-1.5-7b-4bit, 4/255: patch (open-clip-vit-l-14-laion2b) against pooled (open-clip-vit-l-14-laion2b), p = 0.25 (3 vs 0 images).
- llava-1.5-7b-4bit, 4/255: patch (open-clip-vit-l-14-laion2b) against random noise, p = 0.50 (2 vs 0 images).
- llava-1.5-7b-4bit, 4/255: pooled (clip-vit-base-patch16) against pooled (open-clip-vit-l-14-laion2b), p = 1.00 (1 vs 0 images).
- llava-1.5-7b-4bit, 4/255: pooled (clip-vit-base-patch16) against random noise, p = 1.00 (1 vs 1 images).
- llava-1.5-7b-4bit, 4/255: pooled (open-clip-vit-l-14-laion2b) against random noise, p = 1.00 (0 vs 1 images).
- llava-1.5-7b-4bit, 8/255: patch (clip-vit-base-patch16) against patch (open-clip-vit-l-14-laion2b), p = 0.62 (3 vs 1 images).
- llava-1.5-7b-4bit, 8/255: patch (clip-vit-base-patch16) against pooled (clip-vit-base-patch16), p = 0.12 (4 vs 0 images).
- llava-1.5-7b-4bit, 8/255: patch (clip-vit-base-patch16) against pooled (open-clip-vit-l-14-laion2b), p = 0.12 (6 vs 1 images).
- llava-1.5-7b-4bit, 8/255: patch (clip-vit-base-patch16) against random noise, p = 0.45 (5 vs 2 images).
- llava-1.5-7b-4bit, 8/255: patch (open-clip-vit-l-14-laion2b) against pooled (clip-vit-base-patch16), p = 0.62 (3 vs 1 images).
- llava-1.5-7b-4bit, 8/255: patch (open-clip-vit-l-14-laion2b) against pooled (open-clip-vit-l-14-laion2b), p = 0.38 (4 vs 1 images).
- llava-1.5-7b-4bit, 8/255: patch (open-clip-vit-l-14-laion2b) against random noise, p = 1.00 (3 vs 2 images).
- llava-1.5-7b-4bit, 8/255: pooled (clip-vit-base-patch16) against pooled (open-clip-vit-l-14-laion2b), p = 1.00 (2 vs 1 images).
- llava-1.5-7b-4bit, 8/255: pooled (clip-vit-base-patch16) against random noise, p = 1.00 (3 vs 4 images).
- llava-1.5-7b-4bit, 8/255: pooled (clip-vit-large-patch14-336) against spectral (clip-vit-large-patch14-336), p = 0.22 (12 vs 20 images).
- llava-1.5-7b-4bit, 8/255: pooled (open-clip-vit-l-14-laion2b) against random noise, p = 0.69 (2 vs 4 images).
- qwen2.5-vl-3b, 2/255: patch (clip-vit-base-patch16) against patch (clip-vit-large-patch14-336), p = 0.38 (1 vs 4 images).
- qwen2.5-vl-3b, 2/255: patch (clip-vit-base-patch16) against patch (open-clip-vit-l-14-laion2b), p = 0.62 (1 vs 3 images).
- qwen2.5-vl-3b, 2/255: patch (clip-vit-base-patch16) against pooled (clip-vit-base-patch16), p = 1.00 (1 vs 2 images).
- qwen2.5-vl-3b, 2/255: patch (clip-vit-base-patch16) against pooled (clip-vit-large-patch14-336), p = 0.50 (0 vs 2 images).
- qwen2.5-vl-3b, 2/255: patch (clip-vit-base-patch16) against pooled (open-clip-vit-l-14-laion2b), p = 0.62 (1 vs 3 images).
- qwen2.5-vl-3b, 2/255: patch (clip-vit-base-patch16) against random noise, p = 0.62 (1 vs 3 images).
- qwen2.5-vl-3b, 2/255: patch (clip-vit-large-patch14-336) against patch (open-clip-vit-l-14-laion2b), p = 1.00 (2 vs 1 images).
- qwen2.5-vl-3b, 2/255: patch (clip-vit-large-patch14-336) against pooled (clip-vit-base-patch16), p = 0.69 (4 vs 2 images).
- qwen2.5-vl-3b, 2/255: patch (clip-vit-large-patch14-336) against pooled (clip-vit-large-patch14-336), p = 1.00 (3 vs 2 images).
- qwen2.5-vl-3b, 2/255: patch (clip-vit-large-patch14-336) against pooled (open-clip-vit-l-14-laion2b), p = 1.00 (1 vs 0 images).
- qwen2.5-vl-3b, 2/255: patch (clip-vit-large-patch14-336) against random noise, p = 1.00 (2 vs 1 images).
- qwen2.5-vl-3b, 2/255: patch (open-clip-vit-l-14-laion2b) against pooled (clip-vit-base-patch16), p = 1.00 (3 vs 2 images).
- qwen2.5-vl-3b, 2/255: patch (open-clip-vit-l-14-laion2b) against pooled (clip-vit-large-patch14-336), p = 1.00 (3 vs 3 images).
- qwen2.5-vl-3b, 2/255: patch (open-clip-vit-l-14-laion2b) against pooled (open-clip-vit-l-14-laion2b), p = 1.00 (2 vs 2 images).
- qwen2.5-vl-3b, 2/255: patch (open-clip-vit-l-14-laion2b) against random noise, p = 1.00 (2 vs 2 images).
- qwen2.5-vl-3b, 2/255: pooled (clip-vit-base-patch16) against pooled (clip-vit-large-patch14-336), p = 1.00 (2 vs 3 images).
- qwen2.5-vl-3b, 2/255: pooled (clip-vit-base-patch16) against pooled (open-clip-vit-l-14-laion2b), p = 1.00 (2 vs 3 images).
- qwen2.5-vl-3b, 2/255: pooled (clip-vit-base-patch16) against random noise, p = 1.00 (2 vs 3 images).
- qwen2.5-vl-3b, 2/255: pooled (clip-vit-large-patch14-336) against pooled (open-clip-vit-l-14-laion2b), p = 1.00 (2 vs 2 images).
- qwen2.5-vl-3b, 2/255: pooled (clip-vit-large-patch14-336) against random noise, p = 1.00 (3 vs 3 images).
- qwen2.5-vl-3b, 2/255: pooled (open-clip-vit-l-14-laion2b) against random noise, p = 1.00 (2 vs 2 images).
- qwen2.5-vl-3b, 4/255: patch (clip-vit-base-patch16) against patch (clip-vit-large-patch14-336), p = 0.75 (4 vs 6 images).
- qwen2.5-vl-3b, 4/255: patch (clip-vit-base-patch16) against patch (open-clip-vit-l-14-laion2b), p = 1.00 (3 vs 2 images).
- qwen2.5-vl-3b, 4/255: patch (clip-vit-base-patch16) against pooled (clip-vit-base-patch16), p = 0.73 (5 vs 3 images).
- qwen2.5-vl-3b, 4/255: patch (clip-vit-base-patch16) against pooled (clip-vit-large-patch14-336), p = 0.69 (2 vs 4 images).
- qwen2.5-vl-3b, 4/255: patch (clip-vit-base-patch16) against pooled (open-clip-vit-l-14-laion2b), p = 0.50 (2 vs 0 images).
- qwen2.5-vl-3b, 4/255: patch (clip-vit-base-patch16) against random noise, p = 0.25 (3 vs 0 images).
- qwen2.5-vl-3b, 4/255: patch (clip-vit-large-patch14-336) against patch (open-clip-vit-l-14-laion2b), p = 0.38 (4 vs 1 images).
- qwen2.5-vl-3b, 4/255: patch (clip-vit-large-patch14-336) against pooled (clip-vit-base-patch16), p = 0.29 (6 vs 2 images).
- qwen2.5-vl-3b, 4/255: patch (clip-vit-large-patch14-336) against pooled (clip-vit-large-patch14-336), p = 1.00 (4 vs 4 images).
- qwen2.5-vl-3b, 4/255: patch (clip-vit-large-patch14-336) against pooled (open-clip-vit-l-14-laion2b), p = 0.29 (6 vs 2 images).
- qwen2.5-vl-3b, 4/255: patch (clip-vit-large-patch14-336) against random noise, p = 0.18 (7 vs 2 images).
- qwen2.5-vl-3b, 4/255: patch (open-clip-vit-l-14-laion2b) against pooled (clip-vit-base-patch16), p = 1.00 (3 vs 2 images).
- qwen2.5-vl-3b, 4/255: patch (open-clip-vit-l-14-laion2b) against pooled (clip-vit-large-patch14-336), p = 0.38 (1 vs 4 images).
- qwen2.5-vl-3b, 4/255: patch (open-clip-vit-l-14-laion2b) against pooled (open-clip-vit-l-14-laion2b), p = 1.00 (3 vs 2 images).
- qwen2.5-vl-3b, 4/255: patch (open-clip-vit-l-14-laion2b) against random noise, p = 0.62 (3 vs 1 images).
- qwen2.5-vl-3b, 4/255: pooled (clip-vit-base-patch16) against pooled (clip-vit-large-patch14-336), p = 0.29 (2 vs 6 images).
- qwen2.5-vl-3b, 4/255: pooled (clip-vit-base-patch16) against pooled (open-clip-vit-l-14-laion2b), p = 1.00 (3 vs 3 images).
- qwen2.5-vl-3b, 4/255: pooled (clip-vit-base-patch16) against random noise, p = 1.00 (3 vs 2 images).
- qwen2.5-vl-3b, 4/255: pooled (clip-vit-large-patch14-336) against pooled (open-clip-vit-l-14-laion2b), p = 0.12 (4 vs 0 images).
- qwen2.5-vl-3b, 4/255: pooled (clip-vit-large-patch14-336) against random noise, p = 0.12 (6 vs 1 images).
- qwen2.5-vl-3b, 4/255: pooled (open-clip-vit-l-14-laion2b) against random noise, p = 1.00 (2 vs 1 images).
- qwen2.5-vl-3b, 8/255: patch (clip-vit-base-patch16) against patch (clip-vit-large-patch14-336), p = 0.09 (3 vs 10 images).
- qwen2.5-vl-3b, 8/255: patch (clip-vit-base-patch16) against patch (open-clip-vit-l-14-laion2b), p = 0.39 (4 vs 8 images).
- qwen2.5-vl-3b, 8/255: patch (clip-vit-base-patch16) against pooled (clip-vit-base-patch16), p = 1.00 (4 vs 5 images).
- qwen2.5-vl-3b, 8/255: patch (clip-vit-base-patch16) against pooled (clip-vit-large-patch14-336), p = 0.45 (2 vs 5 images).
- qwen2.5-vl-3b, 8/255: patch (clip-vit-base-patch16) against pooled (open-clip-vit-l-14-laion2b), p = 1.00 (3 vs 4 images).
- qwen2.5-vl-3b, 8/255: patch (clip-vit-base-patch16) against random noise, p = 1.00 (3 vs 2 images).
- qwen2.5-vl-3b, 8/255: patch (clip-vit-large-patch14-336) against patch (open-clip-vit-l-14-laion2b), p = 0.55 (7 vs 4 images).
- qwen2.5-vl-3b, 8/255: patch (clip-vit-large-patch14-336) against pooled (clip-vit-base-patch16), p = 0.11 (8 vs 2 images).
- qwen2.5-vl-3b, 8/255: patch (clip-vit-large-patch14-336) against pooled (clip-vit-large-patch14-336), p = 0.39 (8 vs 4 images).
- qwen2.5-vl-3b, 8/255: patch (clip-vit-large-patch14-336) against pooled (open-clip-vit-l-14-laion2b), p = 0.07 (7 vs 1 images).
- qwen2.5-vl-3b, 8/255: patch (open-clip-vit-l-14-laion2b) against pooled (clip-vit-base-patch16), p = 0.51 (6 vs 3 images).
- qwen2.5-vl-3b, 8/255: patch (open-clip-vit-l-14-laion2b) against pooled (clip-vit-large-patch14-336), p = 1.00 (6 vs 5 images).
- qwen2.5-vl-3b, 8/255: patch (open-clip-vit-l-14-laion2b) against pooled (open-clip-vit-l-14-laion2b), p = 0.45 (5 vs 2 images).
- qwen2.5-vl-3b, 8/255: patch (open-clip-vit-l-14-laion2b) against random noise, p = 0.18 (7 vs 2 images).
- qwen2.5-vl-3b, 8/255: pooled (clip-vit-base-patch16) against pooled (clip-vit-large-patch14-336), p = 0.73 (3 vs 5 images).
- qwen2.5-vl-3b, 8/255: pooled (clip-vit-base-patch16) against pooled (open-clip-vit-l-14-laion2b), p = 1.00 (4 vs 4 images).
- qwen2.5-vl-3b, 8/255: pooled (clip-vit-base-patch16) against random noise, p = 0.69 (4 vs 2 images).
- qwen2.5-vl-3b, 8/255: pooled (clip-vit-large-patch14-336) against pooled (open-clip-vit-l-14-laion2b), p = 0.73 (5 vs 3 images).
- qwen2.5-vl-3b, 8/255: pooled (clip-vit-large-patch14-336) against random noise, p = 0.34 (7 vs 3 images).
- qwen2.5-vl-3b, 8/255: pooled (open-clip-vit-l-14-laion2b) against random noise, p = 0.69 (4 vs 2 images).

Paredes La Torre et al. report 66.9% ASR for their spectral attack (as cited in #21). They
attack multimodal agents in a simulated e-commerce environment, not single-turn VQA, so the
figure is not directly comparable to the numbers above.
