#!/usr/bin/env python3
"""Pre-extract the per-qid frame cache (PROTOCOL §2), sharded by video.

    python3 scripts/make_frames.py --split test --shard 0 --shards 4
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from vainfer.frames import extract_video, frames_cached, times_for


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--shards", type=int, default=1)
    ap.add_argument("--subset", type=int, default=0,
                    help="only the evenly-spaced subset calibrate.py uses")
    args = ap.parse_args()

    ann = Path(os.environ["EGOBLIND_ANN"]) / f"{args.split}.csv"
    with open(ann, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["question_id"].strip()]
    if args.subset:
        step = max(1, len(rows) // args.subset)
        rows = rows[::step][: args.subset]
    root = os.environ["EGOBLIND_TEST_VIDEOS" if args.split == "test" else "EGOBLIND_TRAIN_VIDEOS"]
    cache = os.environ["EGOBLIND_FRAMES"]

    by_video = {}
    for r in rows:
        by_video.setdefault(r["video_name"], []).append(r)
    videos = sorted(by_video)[args.shard :: args.shards]

    t0, n_skip = time.time(), 0
    for i, v in enumerate(videos):
        plan = {r["question_id"]: times_for(float(r["start-time/s"])) for r in by_video[v]}
        if all(frames_cached(cache, q) for q in plan):
            n_skip += 1
            continue
        try:
            extract_video(str(Path(root) / f"{int(v):05d}.mp4"), plan, cache)
        except Exception as e:                                  # noqa: BLE001
            print(f"  FRAME-FAIL video {v}: {type(e).__name__}: {str(e)[:100]}", flush=True)
        if (i + 1) % 10 == 0:
            el = time.time() - t0
            print(f"  {i+1}/{len(videos)} videos {el/(i+1):.1f}s/video "
                  f"eta {el/(i+1)*(len(videos)-i-1)/60:.0f}min", flush=True)
    print(f"[frames {args.split} shard {args.shard}] {len(videos)-n_skip} decoded, "
          f"{n_skip} already cached, {(time.time()-t0)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
