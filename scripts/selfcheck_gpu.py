#!/usr/bin/env python3
"""L4 self-check: can this machine actually run the backbone?

Run this FIRST on the GPU box (after sourcing env.sh). It answers three
questions in one shot:

1. Is the tokenizer/processor loadable, and what does one frame cost in visual
   tokens? (N_i is computed by the processor, not assumed.)
2. Is CUDA present, and how much memory does a bf16 forward need?
3. What is a single-sample latency, as a sanity baseline for the method runs?

Nothing here touches the datasets, so it must pass before any experiment.

    python3 scripts/selfcheck_gpu.py
    python3 scripts/selfcheck_gpu.py --frames 8 --side 512
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np
from PIL import Image


def env(name: str, default: str = "") -> str:
    return os.environ.get(name, default)


def make_frames(n: int, side: int):
    rng = np.random.default_rng(0)
    frames = []
    for _ in range(n):
        arr = (rng.random((side, side, 3)) * 255).astype("uint8")
        frames.append(Image.fromarray(arr))
    return frames


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", type=int, default=8)
    ap.add_argument("--side", type=int, default=512)
    ap.add_argument("--processor-only", action="store_true")
    args = ap.parse_args()

    model_path = env("BACKBONE_MODEL")
    if not model_path or not os.path.isdir(model_path):
        print("FAIL BACKBONE_MODEL 未设置或不存在:", model_path)
        print("     请先 source env.sh，或检查共享存储挂载前缀")
        return 2
    print("FACT backbone =", model_path)
    print("FACT revision =", env("BACKBONE_REVISION", "UNKNOWN"))

    import torch
    from transformers import AutoProcessor

    print("FACT torch", torch.__version__, "cuda available =", torch.cuda.is_available())
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            p = torch.cuda.get_device_properties(i)
            print(f"FACT gpu{i} = {p.name}, {p.total_memory/1e9:.1f} GB, cc {p.major}.{p.minor}")

    t0 = time.time()
    proc = AutoProcessor.from_pretrained(model_path, trust_remote_code=True)
    print(f"FACT processor loaded in {time.time()-t0:.1f}s: {type(proc).__name__}")

    frames = make_frames(args.frames, args.side)
    max_pixels = int(os.environ.get("MAX_PIXELS", 256 * 32 * 32))
    messages = [{
        "role": "user",
        "content": [{"type": "video", "video": frames, "max_pixels": max_pixels},
                    {"type": "text", "text": "What can you see?"}],
    }]
    inputs = proc.apply_chat_template(messages, tokenize=True, add_generation_prompt=True,
                                      return_dict=True, return_tensors="pt")
    grid = inputs.get("image_grid_thw")
    if grid is None:
        print("FAIL processor 没有返回 image_grid_thw，可能 transformers 版本过低")
        return 3
    merge = int(getattr(proc.image_processor, "merge_size", 2) or 2)
    per_frame = (grid.prod(dim=1) // (merge * merge)).tolist()
    print(f"FACT frames={args.frames} side={args.side} max_pixels={max_pixels}")
    print("FACT visual tokens per frame =", per_frame)
    print("FACT N_i (total visual tokens) =", sum(per_frame))
    print("FACT text tokens =", int(inputs["input_ids"].shape[-1]))

    if args.processor_only or not torch.cuda.is_available():
        print("SKIP forward (processor-only or no CUDA)")
        return 0

    from transformers import AutoModelForImageTextToText

    t0 = time.time()
    model = AutoModelForImageTextToText.from_pretrained(
        model_path, dtype=torch.bfloat16, device_map="cuda:0", trust_remote_code=True)
    print(f"FACT model loaded in {time.time()-t0:.1f}s, "
          f"peak alloc {torch.cuda.max_memory_allocated()/1e9:.1f} GB")

    inputs = {k: (v.to("cuda") if hasattr(v, "to") else v) for k, v in inputs.items()}
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    t0 = time.time()
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=8, do_sample=False)
    torch.cuda.synchronize()
    dt = (time.time() - t0) * 1000
    text = proc.batch_decode(out[:, inputs["input_ids"].shape[-1]:], skip_special_tokens=True)[0]
    print(f"FACT e2e_ms = {dt:.1f} (含 prefill + 8 token 解码)")
    print(f"FACT peak_mem = {torch.cuda.max_memory_allocated()/1e9:.1f} GB")
    print(f"FACT sample output = {text[:120]!r}")
    print("PASS L4 backbone usable")
    return 0


if __name__ == "__main__":
    sys.exit(main())
