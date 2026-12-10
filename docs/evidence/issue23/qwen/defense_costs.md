| Model / encoder / seed | Defense | Parameters | N | Clean accuracy | Drop (pp) | Added latency (ms) | Added latency IQR (ms) | Selected |
| --- | --- | --- | ---: | ---: | ---: | ---: | ---: | --- |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | bit_depth | {"bits": 3} | 50 | 82.60% | 1.000 | 0.259 | 0.240 | no |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | bit_depth | {"bits": 4} | 50 | 84.40% | -0.800 | 0.291 | 0.194 | yes |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | bit_depth | {"bits": 5} | 50 | 85.60% | -2.000 | 0.288 | 0.218 | yes |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | gaussian_blur | {"sigma": 0.5} | 50 | 85.00% | -1.400 | 0.587 | 0.255 | yes |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | gaussian_blur | {"sigma": 1.0} | 50 | 83.00% | 0.600 | 0.603 | 0.894 | yes |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | gaussian_blur | {"sigma": 1.5} | 50 | 75.60% | 8.000 | 0.584 | 0.180 | no |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | jpeg | {"quality": 50} | 50 | 84.60% | -1.000 | 3.280 | 1.594 | no |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | jpeg | {"quality": 75} | 50 | 85.00% | -1.400 | 5.762 | 0.348 | yes |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | jpeg | {"quality": 90} | 50 | 89.20% | -5.600 | 4.083 | 2.403 | yes |
| qwen2.5-vl-3b / qwen2.5-vl / 0 | random_resize_pad | {"scale_range": [0.9, 1.1]} | 50 | 82.40% | 1.200 | 0.501 | 0.150 | yes |
