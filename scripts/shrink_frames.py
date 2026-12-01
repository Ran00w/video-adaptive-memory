#!/usr/bin/env python3
"""Downscale an existing frame cache to the processor target size (in place).

    python3 scripts/shrink_frames.py --split test --shard 0 --shards 4
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vainfer.frames import shrink_cache


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    args = ap.parse_args()

    ann = Path(os.environ["EGOBLIND_ANN"]) / f"{args.split}.csv"
    with open(ann, newline="", encoding="utf-8") as f:
        qids = [r["question_id"] for r in csv.DictReader(f) if r["question_id"].strip()]
    root = os.environ["EGOBLIND_FRAMES"]
    todo = qids[args.shard :: args.shards]
    t0, changed = time.time(), 0
    for i, q in enumerate(todo):
        changed += shrink_cache(root, q)
        if (i + 1) % 200 == 0:
            print(f"  {i+1}/{len(todo)} {(time.time()-t0)/(i+1):.2f}s/qid", flush=True)
    print(f"[shrink {args.split} shard {args.shard}] {changed} frames resized, "
          f"{(time.time()-t0)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
