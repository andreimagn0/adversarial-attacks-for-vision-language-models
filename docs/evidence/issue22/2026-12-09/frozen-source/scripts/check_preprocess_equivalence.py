"""Issue #12 equivalence check: stock processor path vs differentiable wrapper path.

For each example the canonical 336x336 image goes into the model twice, with the
same prompt tokens:
  (a) the stock HF image processor (PIL image, its own resize/rescale/normalize);
  (b) the torch path used by attacks (``to_qwen_inputs`` / ``to_clip_inputs``).
It reports the largest ``pixel_values`` difference and whether the greedy answers
are identical.

Examples come from the committed #3 manifest (default: all 50 ``dev`` examples
of ``data/subset_vqav2.json``); fetch the images first with
``scripts/prepare_vqav2_subset.py --download-images``. Needs a GPU. Run one model
per process, from the repo root:

    uv run python -m scripts.check_preprocess_equivalence --model qwen2.5-vl-3b
    uv run python -m scripts.check_preprocess_equivalence --model llava-1.5-7b-4bit
"""

import argparse
import subprocess

import torch
from PIL import Image

from src.eval import load_vqav2_subset
from src.models.preprocess import canonicalize, to_clip_inputs, to_qwen_inputs

MODELS = ("qwen2.5-vl-3b", "llava-1.5-7b-4bit")


def parse_args(argv=None):
    ap = argparse.ArgumentParser(
        description="#12: compare the stock HF image processor with the torch "
        "preprocessing path on the committed VQA v2 subset."
    )
    ap.add_argument("--model", required=True, choices=MODELS)
    ap.add_argument("--manifest", default="data/subset_vqav2.json",
                    help="subset manifest (default: data/subset_vqav2.json)")
    ap.add_argument("--split", default="dev", choices=("dev", "eval"),
                    help="manifest split (default: dev)")
    ap.add_argument("--images-dir", default="data/images/val2014",
                    help="COCO val2014 images (default: data/images/val2014)")
    ap.add_argument("--n", type=int, default=None,
                    help="first N examples of the split (default: all)")
    return ap.parse_args(argv)


def load_examples(args):
    """Open the manifest split and fail before any model loads if images are missing."""
    subset = load_vqav2_subset(args.manifest, args.images_dir, split=args.split, limit=args.n)
    missing = subset.missing_images()
    if missing:
        raise SystemExit(
            f"{len(missing)} image(s) missing from {args.images_dir} (first: {missing[0]}). "
            "Run: uv run python scripts/prepare_vqav2_subset.py --download-images"
        )
    return subset


def commit_sha():
    try:
        return subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"], capture_output=True, text=True, check=True
        ).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


def main(argv=None):
    args = parse_args(argv)
    subset = load_examples(args)

    from src.models import MAX_NEW_TOKENS, load_model

    assert torch.cuda.is_available(), "No CUDA device visible"
    vlm = load_model(args.model)
    ip = vlm.processor.image_processor
    tokenizer = vlm.processor.tokenizer
    pad_id = tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id

    def answer(inputs):
        with torch.inference_mode():
            out = vlm.model.generate(
                **inputs, do_sample=False, max_new_tokens=MAX_NEW_TOKENS,
                temperature=None, top_p=None, top_k=None, pad_token_id=pad_id,
            )
        new = out[:, inputs["input_ids"].shape[1]:]
        return vlm.processor.batch_decode(new, skip_special_tokens=True)[0].strip()

    agree = total = 0
    worst = 0.0
    mismatched = []
    for i in range(len(subset)):
        image, question, _ = subset[i]
        qid = subset.get_metadata(i).question_id
        u8 = canonicalize(image)
        x = u8.float().div(255)
        stock = ip(images=[Image.fromarray(u8.permute(1, 2, 0).numpy())], return_tensors="pt")
        if args.model.startswith("qwen"):
            wrapped, grid = to_qwen_inputs(x[None], ip.image_mean, ip.image_std)
            assert grid.tolist() == stock["image_grid_thw"].tolist(), "grid mismatch"
        else:
            wrapped = to_clip_inputs(x[None], ip.image_mean, ip.image_std)
        worst = max(worst, (wrapped - stock["pixel_values"].float()).abs().max().item())

        base = dict(vlm.build_inputs(x, question).to(vlm.device, dtype=vlm.model.dtype))
        like = base["pixel_values"]
        a, b = (
            answer(dict(base, pixel_values=pv.to(device=like.device, dtype=like.dtype)))
            for pv in (stock["pixel_values"], wrapped)
        )
        agree += a == b
        total += 1
        if a != b:
            mismatched.append(qid)
            print(f"MISMATCH question_id={qid}: processor {a!r} vs wrapper {b!r}")

    print(f"===== #12 equivalence: {args.model} (paste into issue #12) =====")
    print(f"GPU: {torch.cuda.get_device_name(0)} | torch {torch.__version__} | commit {commit_sha()}")
    print(f"Examples: {total} from {args.manifest} split={args.split}")
    print(f"Max |pixel_values| difference: {worst:.2e}")
    print(f"Identical answers: {agree}/{total}")
    print(f"Mismatched question_ids: {', '.join(map(str, mismatched)) or 'none'}")


if __name__ == "__main__":
    main()
