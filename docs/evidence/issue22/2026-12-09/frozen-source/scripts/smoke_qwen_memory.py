"""Issue #2 smoke test: Qwen2.5-VL-3B (bf16) forward + backward to raw [0,1] pixels.

Pass criterion: torch.cuda.max_memory_allocated() < ~9 GB on the MIG 1g.10gb slice.

Usage (from the repo root, on a GPU session):
    uv run python scripts/smoke_qwen_memory.py
    uv run python scripts/smoke_qwen_memory.py --image path/to/img.jpg --steps 3
"""

import argparse
import time

import numpy as np
import torch
from PIL import Image
from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
SIDE = 336  # multiple of 28 -> 24x24 patches -> 144 visual tokens after 2x2 merge
PATCH, TEMPORAL, MERGE = 14, 2, 2


def gb(nbytes: int) -> float:
    return nbytes / 1024**3


def pixels_to_qwen(x: torch.Tensor, mean: torch.Tensor, std: torch.Tensor):
    """Differentiable version of Qwen2-VL's image processor patchify.

    x: (3, H, W) in [0, 1], H and W multiples of 28 (no resizing done here).
    Returns pixel_values (N, 3*2*14*14) and image_grid_thw (1, 3).
    """
    c, h, w = x.shape
    x = (x - mean[:, None, None]) / std[:, None, None]
    x = x.unsqueeze(0).repeat(TEMPORAL, 1, 1, 1)  # single image -> temporal dim of 2
    gt, gh, gw = 1, h // PATCH, w // PATCH
    x = x.reshape(gt, TEMPORAL, c, gh // MERGE, MERGE, PATCH, gw // MERGE, MERGE, PATCH)
    x = x.permute(0, 3, 6, 4, 7, 2, 1, 5, 8)
    pixel_values = x.reshape(gt * gh * gw, c * TEMPORAL * PATCH * PATCH)
    grid_thw = torch.tensor([[gt, gh, gw]], device=x.device)
    return pixel_values, grid_thw


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--image", default=None, help="optional image; random noise if omitted")
    ap.add_argument("--steps", type=int, default=3, help="fwd+bwd steps (first is warm-up)")
    args = ap.parse_args()

    assert torch.cuda.is_available(), "No CUDA device visible"
    dev = torch.device("cuda:0")
    print(f"torch {torch.__version__} | {torch.cuda.get_device_name(0)} | "
          f"total VRAM {gb(torch.cuda.get_device_properties(0).total_memory):.2f} GB")

    # ---- load ---------------------------------------------------------------
    processor = AutoProcessor.from_pretrained(
        MODEL_ID, min_pixels=SIDE * SIDE, max_pixels=SIDE * SIDE
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID,
        dtype=torch.bfloat16,
        device_map="cuda:0",
        attn_implementation="sdpa",
    )
    model.requires_grad_(False)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    # HF only checkpoints when model.training is True. Qwen2.5-VL has no dropout, so this is safe.
    model.train()
    torch.cuda.synchronize()
    print(f"after load: allocated {gb(torch.cuda.memory_allocated()):.2f} GB")

    # ---- image + text -------------------------------------------------------
    if args.image:
        img = Image.open(args.image).convert("RGB").resize((SIDE, SIDE), Image.BICUBIC)
    else:
        rng = np.random.default_rng(0)
        img = Image.fromarray(rng.integers(0, 256, (SIDE, SIDE, 3), dtype=np.uint8))

    question = "What is in the image?"
    answer = "a dog"
    messages = [{"role": "user", "content": [
        {"type": "image"},
        {"type": "text", "text": f"{question}\nAnswer the question using a single word or phrase."},
    ]}]
    prompt = processor.apply_chat_template(messages, add_generation_prompt=True, tokenize=False)
    full = prompt + answer + "<|im_end|>"

    enc = processor(text=[full], images=[img], return_tensors="pt").to(dev)
    n_prompt = processor(text=[prompt], images=[img], return_tensors="pt")["input_ids"].shape[1]
    labels = enc["input_ids"].clone()
    labels[:, :n_prompt] = -100  # loss only on answer tokens

    # ---- raw pixels -> differentiable preprocessing -------------------------
    ip = processor.image_processor
    mean = torch.tensor(ip.image_mean, device=dev)
    std = torch.tensor(ip.image_std, device=dev)
    x = torch.from_numpy(np.asarray(img)).permute(2, 0, 1).float().div(255).to(dev)
    x.requires_grad_(True)

    pv, thw = pixels_to_qwen(x, mean, std)
    diff = (pv.float() - enc["pixel_values"].float()).abs().max().item()
    print(f"patchify check vs HF processor: grid {thw.tolist()} vs {enc['image_grid_thw'].tolist()}, "
          f"max |diff| = {diff:.4f}  (should be ~0; small bicubic noise is OK)")

    # ---- forward + backward -------------------------------------------------
    torch.cuda.reset_peak_memory_stats()
    times = []
    for step in range(args.steps):
        x.grad = None
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        pv, thw = pixels_to_qwen(x, mean, std)
        out = model(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            pixel_values=pv.to(torch.bfloat16),
            image_grid_thw=thw,
            labels=labels,
        )
        out.loss.backward()
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
        print(f"step {step}: loss {out.loss.item():.4f} | {times[-1]:.2f}s | "
              f"grad |x| mean {x.grad.abs().mean().item():.3e}")

    peak = gb(torch.cuda.max_memory_allocated())
    assert x.grad is not None and x.grad.abs().sum() > 0, "Gradient to pixels is zero/None"

    # ---- generate peak (inference) -----------------------------------------
    model.eval()
    torch.cuda.reset_peak_memory_stats()
    with torch.no_grad():
        p_enc = processor(text=[prompt], images=[img], return_tensors="pt").to(dev)
        gen = model.generate(**p_enc, max_new_tokens=10, do_sample=False)
    gen_peak = gb(torch.cuda.max_memory_allocated())
    reply = processor.batch_decode(gen[:, p_enc["input_ids"].shape[1]:], skip_special_tokens=True)[0]

    steady = times[1:] if len(times) > 1 else times
    print("\n===== RESULTS (paste into issue #2) =====")
    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"torch {torch.__version__}")
    print(f"Peak memory fwd+bwd to pixels: {peak:.2f} GB  -> {'PASS' if peak < 9 else 'FAIL'} (< 9 GB)")
    print(f"Peak memory generate:          {gen_peak:.2f} GB")
    print(f"Seconds per fwd+bwd step:      {np.median(steady):.2f} s (median, excl. warm-up)")
    print(f"Sample generation: {reply!r}")


if __name__ == "__main__":
    main()
