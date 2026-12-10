| Model / encoder / seed | Defense | Parameters | N | Clean accuracy | Drop (pp) | Added latency (ms) | Added latency IQR (ms) | Selected |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | bit_depth | {"bits": 3} | 50 | 80.40% | 1.200 | 0.266 | 0.286 | yes |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | bit_depth | {"bits": 4} | 50 | 76.40% | 5.200 | 0.296 | 0.275 | no |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | bit_depth | {"bits": 5} | 50 | 80.20% | 1.400 | 0.220 | 0.330 | yes |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | gaussian_blur | {"sigma": 0.5} | 50 | 79.80% | 1.800 | 1.216 | 1.479 | yes |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | gaussian_blur | {"sigma": 1.0} | 50 | 79.00% | 2.600 | 0.812 | 1.687 | yes |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | gaussian_blur | {"sigma": 1.5} | 50 | 78.20% | 3.400 | 0.988 | 1.398 | no |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | jpeg | {"quality": 50} | 50 | 79.80% | 1.800 | 3.409 | 1.672 | yes |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | jpeg | {"quality": 75} | 50 | 80.00% | 1.600 | 3.445 | 1.849 | yes |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | jpeg | {"quality": 90} | 50 | 79.40% | 2.200 | 3.809 | 1.222 | no |
| llava-1.5-7b-4bit / clip-vit-l-336 / 0 | random_resize_pad | {"scale_range": [0.9, 1.1]} | 50 | 79.60% | 2.000 | 1.256 | 1.324 | yes |
