#!/usr/bin/env python3
"""Run one (method, budget) over a split and write per_sample.jsonl.

    python3 scripts/run_method.py --method twostage --budget R50 --param 2.31 \
        --shard 0 --shards 4 --out work/runs/twostage_R50

Only the test split is written to work/runs/; the train split (dev) is used by
calibrate.py. Resume is by qid: re-running skips what is already in the jsonl.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from vainfer.backbone import Backbone
from vainfer.frames import extract_video, frames_cached, load_frames, times_for
from vainfer.methods.factory import METHODS, build


def read_split(split: str):
    path = Path(os.environ["EGOBLIND_ANN"]) / f"{split}.csv"
    with open(path, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["question_id"].strip()]
    return rows


def video_path(split: str, video_name: str) -> str:
    root = os.environ["EGOBLIND_TEST_VIDEOS" if split == "test" else "EGOBLIND_TRAIN_VIDEOS"]
    return str(Path(root) / f"{int(video_name):05d}.mp4")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=METHODS + ["dense"])
    ap.add_argument("--budget", default="R50")
    ap.add_argument("--param", type=float)
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--subset", type=int, default=0,
                    help="deterministic evenly-spaced subset of the split (Q-C curve)")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    rows = [r for i, r in enumerate(read_split(args.split)) if i % args.shards == args.shard]
    if args.subset:
        step = max(1, len(rows) // args.subset)
        rows = rows[::step][: args.subset]
    if args.limit:
        rows = rows[: args.limit]

    param = args.param
    if param is None and args.method != "dense":
        calib = Path("work/calib") / f"{args.method}_{args.budget}.json"
        param = json.loads(calib.read_text())["param"]

    done = set()
    jl = out / "per_sample.jsonl"
    if jl.exists():
        with open(jl) as f:
            done = {json.loads(x)["qid"] for x in f if x.strip()}
    todo = [r for r in rows if r["question_id"] not in done]

    meta = {"split": args.split, "budget": args.budget, "method": args.method,
            "param": param, "shard": args.shard, "shards": args.shards,
            "commit": subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True,
                                     text=True).stdout.strip(),
            "backbone": os.environ.get("BACKBONE_MODEL"),
            "max_pixels": 256 * 32 * 32, "dtype": "bfloat16", "device": args.device,
            "n_rows": len(rows), "n_todo": len(todo), "started": time.strftime("%F %T")}
    (out / "meta.json").write_text(json.dumps(meta, indent=1, ensure_ascii=False))

    if not todo:
        print(f"[{args.method}/{args.budget}] nothing to do ({len(rows)} rows already done)")
        return 0

    cache = os.environ["EGOBLIND_FRAMES"]
    by_video = {}
    for r in todo:
        by_video.setdefault(r["video_name"], []).append(r)
    print(f"[{args.method}/{args.budget}] {len(todo)} samples over {len(by_video)} videos",
          flush=True)
    for v, rs in by_video.items():
        need = {r["question_id"]: times_for(float(r["start-time/s"])) for r in rs}
        if all(frames_cached(cache, q) for q in need):
            continue
        try:
            extract_video(video_path(args.split, v), need, cache)
        except Exception as e:                                  # noqa: BLE001
            print(f"  FRAME-FAIL video {v}: {type(e).__name__}: {str(e)[:100]}", flush=True)
    todo = [r for r in todo if frames_cached(cache, r["question_id"])]

    model = Backbone(os.environ["BACKBONE_MODEL"], device=args.device)
    method = None if args.method == "dense" else build(args.method, param)
    tok = model.processor.tokenizer

    n_done, t_start = 0, time.time()
    with open(jl, "a") as f:
        for r in todo:
            qid = r["question_id"]
            ctx = None
            if args.method in ("vista", "vista_dyn"):
                q_ids = tok(r["question"], return_tensors="pt").input_ids.to(model.device)
                ctx = {"query_embedding": model.model.get_input_embeddings()(q_ids).mean(1)}
            frames = load_frames(cache, qid)
            try:
                res = model.run(frames, r["question"], method, ctx=ctx,
                                max_new_tokens=args.max_new_tokens, qid=qid)
            except torch.cuda.OutOfMemoryError:
                torch.cuda.empty_cache()
                print(f"  OOM {qid}", flush=True)
                continue
            t = res["timing"]
            rec = {"qid": qid, "video": r["video_name"], "type": r["type"],
                   "question": r["question"], "start_time": float(r["start-time/s"]),
                   "method": args.method, "budget": args.budget, "param": param,
                   "n_frames": len(frames), "N_i": t.n_in, "K_i": t.n_out,
                   "R_micro_sample": (t.n_out / t.n_in) if t.n_in else None,
                   "pred": res["text"].strip(), "n_new_tokens": res.get("n_new_tokens"),
                   "t_encode_ms": t.t_encode_ms, "t_compress_ms": t.t_compress_ms,
                   "t_prefill_ms": t.t_prefill_ms, "budget_ms": t.t_compress_ms,
                   "ttft_ms": t.ttft_ms, "e2e_ms": t.e2e_ms,
                   "peak_mem_gb": t.peak_mem_gb}
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            n_done += 1
            if n_done % 20 == 0:
                el = time.time() - t_start
                print(f"  {n_done}/{len(todo)} {el/n_done:.2f}s/sample "
                      f"eta {el/n_done*(len(todo)-n_done)/60:.0f}min", flush=True)

    el = time.time() - t_start
    print(f"[{args.method}/{args.budget}] done {n_done} in {el/60:.1f} min "
          f"({el/max(1,n_done):.2f}s/sample) -> {jl}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())