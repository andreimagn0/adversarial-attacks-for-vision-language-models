"""NOT RUN YET -- blocked on #3 (dev split loader) and #8 (model loading).

Compares Qwen2.5-VL-3B generated answers on the dev split for two input paths:
  (a) the HF processor (PIL -> processor -> pixel_values), and
  (b) the differentiable wrapper (canonicalize -> to_qwen_inputs).
Expect identical (or near-identical) answers. Run on the GPU JupyterHub:

    python scripts/check_preprocess_equivalence.py --dev-split <path> [--n 50]

TODO when #3/#8 land: replace `load_dev_split` and model loading below with the
project's loaders (src/models/qwen.py, the dataset loader).
"""

import argparse

import torch

from src.models.preprocess import canonicalize, to_qwen_inputs

MODEL_ID = "Qwen/Qwen2.5-VL-3B-Instruct"
SIDE = 336


def load_dev_split(path, n):
    raise NotImplementedError("wire to the dataset loader from issue #3")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dev-split", required=True)
    ap.add_argument("--n", type=int, default=50)
    args = ap.parse_args()

    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    proc = AutoProcessor.from_pretrained(MODEL_ID, min_pixels=SIDE * SIDE, max_pixels=SIDE * SIDE)
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        MODEL_ID, dtype=torch.bfloat16, low_cpu_mem_usage=True, device_map="cuda:0"
    ).eval()
    ip = proc.image_processor
    agree = total = 0
    for pil, question in load_dev_split(args.dev_split, args.n):
        msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": question}]}]
        prompt = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        img = canonicalize(pil, SIDE)
        enc = proc(text=[prompt], images=[img.permute(1, 2, 0).numpy()], return_tensors="pt").to("cuda:0")
        x = img.float().div(255)[None].to("cuda:0")
        pv, thw = to_qwen_inputs(x, ip.image_mean, ip.image_std)
        with torch.no_grad():
            a = model.generate(**enc, max_new_tokens=16, do_sample=False)
            enc2 = dict(enc, pixel_values=pv.to(torch.bfloat16), image_grid_thw=thw)
            b = model.generate(**enc2, max_new_tokens=16, do_sample=False)
        n = enc["input_ids"].shape[1]
        ta, tb = (proc.batch_decode(t[:, n:], skip_special_tokens=True)[0] for t in (a, b))
        agree += ta == tb
        total += 1
        if ta != tb:
            print(f"MISMATCH: {ta!r} vs {tb!r}")
    print(f"identical answers: {agree}/{total}")


if __name__ == "__main__":
    main()
