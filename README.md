# adversarial-attacks-for-vision-language-models

## JPEG preprocessing defense

Issue #5 adds a model-independent JPEG defense. Apply it to RGB image tensors
in `[0,1]` **before** the model's resize/normalization/patching steps:

```python
import torch
from src.defenses import JPEGDefense

x = torch.rand(2, 3, 336, 336)  # Example size; other positive H/W work too.
defense = JPEGDefense(quality=75)
x_defended = defense.defend(x)  # defense(x) is equivalent.
```

`Defense` is the shared protocol with a `defend(x)` method. Inputs must be
finite, strided tensors shaped `(B,3,H,W)`, with positive batch/height/width,
values in `[0,1]`, and dtype float16, bfloat16, float32 or float64. The output
preserves shape, dtype and device, owns its pixels, and leaves the input unchanged.
Invalid types/dtypes raise `TypeError`; invalid shapes/values raise `ValueError`.

Project qualities are **50, 75 and 90** (default 75); the API accepts Python
integers from 1 to 100, excluding booleans. Each image is independently rounded
to 8-bit RGB using nearest rounding with ties to even. Float16/bfloat16 inputs
use float32 during conversion; float64 retains its precision. Pillow performs an
in-memory JPEG round trip with explicit 4:2:0 subsampling (`subsampling=2`),
`optimize=False`, and `progressive=False`. Encoding/decoding runs on CPU and
accelerator inputs are transferred back afterward. Any later latency measurement
must include these transfers. Codec versions can affect decoded results; record
Python, PyTorch, NumPy, Pillow and JPEG-library versions with experiments.

JPEG is lossy even at quality 100. It is also **nondifferentiable**: a grad-enabled
input is accepted, but the output is detached. Adaptive attacks must wrap the
real forward defense with BPDA (the later adaptive-attack ticket). Do not use this
module alone inside an attack loop expecting pixel gradients. It does not resize
images, apply model normalization, or make claims about robustness.

## Focused tests and JupyterHub smoke check

From the repository root in a Python 3.11 or 3.12 environment with PyTorch,
NumPy and Pillow installed:

```bash
python -m unittest discover -s tests -v
python -c "from src.defenses import JPEGDefense; import torch; print(JPEGDefense()(torch.rand(1, 3, 17, 29)).shape)"
```

The tests use synthetic images and a separate Pillow reference. They cover all
three project qualities, actual compression, quantization, RGB/batch behavior,
dtype/device preservation, input immutability, unusual sizes/layouts, validation,
and the gradient boundary. CUDA checks skip explicitly when unavailable.
No model weights, dataset downloads, or additional test-runner dependency are needed.

For a course JupyterHub check, run these same commands from the repository root
in the team's configured environment, using the notebook kernel's interpreter
if running from a notebook. Verify CUDA is detected before treating the CUDA test
as passed. Record the command output and versions:

```bash
python -c "import sys, torch, numpy, PIL; from PIL import features; print('Python:', sys.version); print('PyTorch:', torch.__version__, 'CUDA available:', torch.cuda.is_available()); print('NumPy:', numpy.__version__, 'Pillow:', PIL.__version__, 'JPEG:', features.version('jpg'))"
```

Passing this suite validates the JPEG module. End-to-end model compatibility,
clean accuracy, attack success rate and experiment timing belong to later
evaluation tickets. A local CUDA skip does not establish JupyterHub validation.
