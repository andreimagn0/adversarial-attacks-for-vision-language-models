"""Issue #13 check: load every CLIP surrogate and verify its outputs and gradients.

For each registry entry, loads the real weights (downloaded on first use, a few
GB in total), runs one random 336x336 image through ``embed`` and
``patch_features``, and checks the output shapes, the embedding norm and that a
finite, non-zero gradient reaches the pixels. Surrogates are loaded one at a
time. This checks loading and the tensor contract, not attack quality.

Usage (from the repo root, on a GPU session):
    uv run python -m scripts.check_surrogates
    uv run python -m scripts.check_surrogates --surrogate clip-vit-base-patch16
"""

import argparse
import gc

import torch

from src.attacks.surrogates import REGISTRY, load_surrogate

# name -> (embedding width, number of patches, patch feature width)
EXPECTED = {
    "clip-vit-large-patch14-336": (768, 576, 1024),
    "clip-vit-base-patch16": (512, 196, 768),
    "open-clip-vit-l-14-laion2b": (768, 256, 1024),
}


def pixel_gradient(output: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """Gradient of a fixed random projection of ``output`` with respect to ``x``."""
    generator = torch.Generator().manual_seed(1)
    weights = torch.randn(output.shape, generator=generator).to(output)
    (grad,) = torch.autograd.grad((output * weights).sum(), x)
    return grad


def check(name: str, device: str) -> None:
    surrogate = load_surrogate(name, device=device)
    dim, patches, width = EXPECTED[name]
    generator = torch.Generator().manual_seed(0)
    x = torch.rand(1, 3, 336, 336, generator=generator).to(device).requires_grad_(True)

    print(f"{name} ({surrogate.threat_model}, input {surrogate.input_size}px)")
    for label, method, shape in (
        ("embed", surrogate.embed, (1, dim)),
        ("patch_features", surrogate.patch_features, (1, patches, width)),
    ):
        output = method(x)
        assert tuple(output.shape) == shape, f"{label}: {tuple(output.shape)} != {shape}"
        assert torch.isfinite(output).all(), f"{label}: non-finite output"
        if label == "embed":
            norm = output.norm(dim=-1).item()
            assert abs(norm - 1) < 1e-4, f"embed: L2 norm {norm}"
        grad = pixel_gradient(output, x)
        assert torch.isfinite(grad).all(), f"{label}: non-finite pixel gradient"
        assert grad.abs().max().item() > 0, f"{label}: zero pixel gradient"
        print(f"  {label}: shape {shape}, max |grad| {grad.abs().max().item():.3e}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--surrogate", choices=sorted(REGISTRY), help="default: all")
    parser.add_argument("--device", default="cuda:0" if torch.cuda.is_available() else "cpu")
    args = parser.parse_args()

    names = [args.surrogate] if args.surrogate else list(REGISTRY)
    cuda = args.device.startswith("cuda")
    for name in names:
        if cuda:
            # The device's caching allocator only exists after CUDA's first use there;
            # resetting its stats earlier raises "Invalid device argument".
            torch.zeros(1, device=args.device)
            torch.cuda.reset_peak_memory_stats(args.device)
        check(name, args.device)
        if cuda:
            peak = torch.cuda.max_memory_allocated(args.device) / 1024**3
            print(f"  peak GPU memory {peak:.2f} GB")
        # The surrogate went out of scope with check(); release it before the next.
        gc.collect()
        if cuda:
            torch.cuda.empty_cache()
    print(f"OK: {len(names)} surrogate(s) on {args.device}")


if __name__ == "__main__":
    main()
