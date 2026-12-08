"""Differentiable CLIP surrogate encoders for transfer attacks.

Used by the embedding-disruption (#19), spectral (#20) and ensemble (#22)
attacks. Contract:

* Inputs are float tensors ``(B, 3, H, W)`` in **[0, 1] pixel space**. The
  attack budget lives in that space; normalization below never redefines it.
* Every ``Surrogate`` method is differentiable with respect to ``x``. Nothing in
  this module uses ``.detach()``, ``torch.no_grad()``, PIL, NumPy or
  quantization on the gradient path. Surrogate parameters have
  ``requires_grad=False``, so only ``x`` receives gradients.
* Models are float32 (gradient quality) and loaded lazily: importing this module
  downloads nothing and loads no weights. ``load_surrogate`` loads one surrogate
  at a time; ``load_all`` exists only for the ensemble attack and warns about
  memory.

Simplifications and assumptions:

* ``differentiable_resize`` uses ``F.interpolate(mode="bicubic", antialias=True)``
  on the tensor. It approximates PIL bicubic and is **not bit-exact** to the
  PIL path. It is used only to feed the surrogate, never to define the target
  model's view of the image. When ``H == W == input_size`` no resize is applied.
* Clamping to ``[0, 1]`` after resizing zeroes the gradient for pixels that
  bicubic overshoot pushed outside the range; that is the correct derivative of
  the clamped function.
* ``patch_features`` returns the penultimate layer's tokens with the CLS token
  dropped, matching what LLaVA consumes. For HF this is ``hidden_states[-2]``;
  for open_clip it is the output of all but the last residual block.
* Text targets (e.g. "a photo of a banana") are not supported for now: there is
  no text-embedding method and the HF surrogates load only the vision encoder.
  The ensemble attack (#22) should use image targets.
"""

from __future__ import annotations

from dataclasses import dataclass
import warnings

import torch
import torch.nn.functional as F
from torch import Tensor, nn

GRAY_BOX = "gray-box"
BLACK_BOX = "black-box"

# OpenAI CLIP normalization (HF openai/* checkpoints).
OPENAI_MEAN = (0.48145466, 0.4578275, 0.40821073)
OPENAI_STD = (0.26862954, 0.26130258, 0.27577711)
# open_clip's LAION ViT-L-14 laion2b_s32b_b82k tag uses 0.5/0.5 (checked against
# open_clip.get_pretrained_cfg at load time, see _load_open_clip).
LAION_MEAN = (0.5, 0.5, 0.5)
LAION_STD = (0.5, 0.5, 0.5)


@dataclass(frozen=True)
class SurrogateSpec:
    """Registry entry: how to load a surrogate and what it expects.

    Attributes:
        name: Registry key passed to ``load_surrogate``.
        threat_model: ``"gray-box"`` (same weights as the LLaVA vision tower) or
            ``"black-box"`` (an independently trained encoder).
        input_size: Side length in pixels the encoder expects; images are
            resized from ``(B, 3, H, W)`` to ``(B, 3, input_size, input_size)``.
        backend: ``"hf"`` (transformers ``CLIPVisionModelWithProjection``) or
            ``"open_clip"``.
        source: HF repo id (hf) or open_clip model name (open_clip).
        pretrained: open_clip pretrained tag; ``None`` for hf.
        mean: Per-channel normalization mean applied after resizing.
        std: Per-channel normalization std applied after resizing.
    """

    name: str
    threat_model: str
    input_size: int
    backend: str
    source: str
    pretrained: str | None
    mean: tuple[float, float, float]
    std: tuple[float, float, float]


REGISTRY: dict[str, SurrogateSpec] = {
    spec.name: spec
    for spec in (
        SurrogateSpec(
            name="clip-vit-large-patch14-336",
            threat_model=GRAY_BOX,
            input_size=336,
            backend="hf",
            source="openai/clip-vit-large-patch14-336",
            pretrained=None,
            mean=OPENAI_MEAN,
            std=OPENAI_STD,
        ),
        SurrogateSpec(
            name="clip-vit-base-patch16",
            threat_model=BLACK_BOX,
            input_size=224,
            backend="hf",
            source="openai/clip-vit-base-patch16",
            pretrained=None,
            mean=OPENAI_MEAN,
            std=OPENAI_STD,
        ),
        SurrogateSpec(
            name="open-clip-vit-l-14-laion2b",
            threat_model=BLACK_BOX,
            input_size=224,
            backend="open_clip",
            source="ViT-L-14",
            pretrained="laion2b_s32b_b82k",
            mean=LAION_MEAN,
            std=LAION_STD,
        ),
    )
}


def differentiable_resize(x: Tensor, size: int) -> Tensor:
    """Bicubic, antialiased resize to ``(size, size)`` that keeps the autograd graph.

    Args:
        x: ``(B, 3, H, W)`` floating tensor in [0, 1]; dtype and device preserved.
        size: Target side length in pixels.

    Returns:
        ``(B, 3, size, size)`` tensor with the same dtype and device as ``x``.
        Approximates PIL bicubic; not bit-exact. If ``H == W == size`` the input
        is returned unchanged (same object).
    """
    if x.shape[-2] == size and x.shape[-1] == size:
        return x
    return F.interpolate(
        x, size=(size, size), mode="bicubic", antialias=True, align_corners=False
    )


def _check_pixels(x: object) -> None:
    """Validate the pixel-space contract without modifying ``x``."""
    if not isinstance(x, Tensor):
        raise TypeError("x must be a torch.Tensor")
    if not x.is_floating_point():
        raise TypeError("x must be a floating-point tensor")
    if x.ndim != 4 or x.shape[1] != 3 or any(size <= 0 for size in x.shape):
        raise ValueError("x must have shape (B, 3, H, W) with positive dimensions")
    values = x.detach()
    if not torch.isfinite(values).all().item():
        raise ValueError("x must contain only finite values")
    if ((values < 0) | (values > 1)).any().item():
        raise ValueError("x values must be in [0, 1]")


class Surrogate:
    """A frozen CLIP vision encoder that maps [0, 1] images to embeddings.

    Attributes:
        name: Registry name.
        input_size: Side length the encoder expects (pixels).
        threat_model: ``"gray-box"`` or ``"black-box"``.
    """

    def __init__(self, spec: SurrogateSpec, model: nn.Module) -> None:
        self.spec = spec
        self.name = spec.name
        self.input_size = spec.input_size
        self.threat_model = spec.threat_model
        self.model = model.eval().requires_grad_(False)
        param = next(self.model.parameters())
        self._device = param.device
        self._dtype = param.dtype
        self._mean = torch.tensor(spec.mean, device=self._device, dtype=self._dtype).view(
            1, 3, 1, 1
        )
        self._std = torch.tensor(spec.std, device=self._device, dtype=self._dtype).view(
            1, 3, 1, 1
        )

    def preprocess(self, x: Tensor) -> Tensor:
        """Resize and normalize ``(B, 3, H, W)`` [0, 1] pixels for this encoder.

        Returns ``(B, 3, input_size, input_size)`` normalized pixels on the
        model's device and dtype, differentiable with respect to ``x``.
        """
        _check_pixels(x)
        x = x.to(device=self._device, dtype=self._dtype)
        x = differentiable_resize(x, self.input_size).clamp(0.0, 1.0)
        return (x - self._mean) / self._std

    def embed(self, x: Tensor) -> Tensor:
        """Pooled, L2-normalized image embedding.

        Args:
            x: ``(B, 3, H, W)`` in [0, 1].

        Returns:
            ``(B, D)`` tensor with unit L2 norm per row, differentiable w.r.t. ``x``.
        """
        pixels = self.preprocess(x)
        if self.spec.backend == "hf":
            features = self.model(pixel_values=pixels).image_embeds
        else:
            features = self.model.encode_image(pixels)
        return F.normalize(features, dim=-1)

    def patch_features(self, x: Tensor) -> Tensor:
        """Penultimate-layer patch tokens with the CLS token removed.

        Args:
            x: ``(B, 3, H, W)`` in [0, 1].

        Returns:
            ``(B, N, C)`` tensor, where ``N`` is the number of patches
            (``(input_size / patch_size) ** 2``) and ``C`` is the encoder width.
            Not normalized; differentiable w.r.t. ``x``.
        """
        pixels = self.preprocess(x)
        if self.spec.backend == "hf":
            hidden = self.model.vision_model(
                pixel_values=pixels, output_hidden_states=True
            ).hidden_states[-2]
        else:
            visual = self.model.visual
            hidden = visual._embeds(pixels)
            for block in visual.transformer.resblocks[:-1]:
                hidden = block(hidden)
        return hidden[:, 1:, :]


def _load_hf(spec: SurrogateSpec, device: str) -> nn.Module:
    from transformers import CLIPVisionModelWithProjection

    return CLIPVisionModelWithProjection.from_pretrained(
        spec.source,
        low_cpu_mem_usage=True,
        device_map=device,
        dtype=torch.float32,
    )


def _load_open_clip(spec: SurrogateSpec, device: str) -> nn.Module:
    import open_clip

    cfg = open_clip.get_pretrained_cfg(spec.source, spec.pretrained)
    if tuple(cfg.get("mean", OPENAI_MEAN)) != tuple(spec.mean) or tuple(
        cfg.get("std", OPENAI_STD)
    ) != tuple(spec.std):
        raise RuntimeError(
            f"{spec.name}: registry normalization does not match open_clip's "
            f"pretrained config for {spec.source}/{spec.pretrained}"
        )
    model, _, _ = open_clip.create_model_and_transforms(
        spec.source, pretrained=spec.pretrained, device=device, precision="fp32"
    )
    return model


def load_surrogate(name: str, device: str = "cpu") -> Surrogate:
    """Load one registered surrogate, downloading weights on first use.

    Args:
        name: A key of ``REGISTRY``.
        device: ``"cpu"`` or e.g. ``"cuda:0"`` (passed as ``device_map``).

    Raises:
        KeyError: If ``name`` is not registered.
    """
    if name not in REGISTRY:
        raise KeyError(f"unknown surrogate {name!r}; known: {sorted(REGISTRY)}")
    spec = REGISTRY[name]
    if spec.backend == "hf":
        model = _load_hf(spec, device)
    else:
        model = _load_open_clip(spec, device)
    return Surrogate(spec, model)


def load_all(device: str = "cpu") -> dict[str, Surrogate]:
    """Load every registered surrogate at once. Only for the ensemble attack.

    Warns because all encoders stay resident in memory simultaneously; on the
    ~10 GB MIG slice, prefer ``load_surrogate`` one at a time.
    """
    warnings.warn(
        "load_all keeps every surrogate resident in memory; "
        "use load_surrogate one at a time unless running the ensemble",
        stacklevel=2,
    )
    return {name: load_surrogate(name, device=device) for name in REGISTRY}
