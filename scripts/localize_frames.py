#!/usr/bin/env python3
"""Materialise the frame cache on local disk at the processor target size.

Reading 40 x 1080p JPEGs per sample from the shared filesystem is latency-bound
(~1 MB/s per process) and dominated every run. This script reads each qid once,
downscales to the size the processor would pick anyway, and writes a local copy:

    python3 scripts/localize_frames.py --split test --dst /tmp/egoblind_frames --shards 8
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from vainfer.frames import JPEG_Q, target_hw


def one(args):
    qid, src_root, dst_root, max_pixels = args
    src = Path(src_root) / qid
    dst = Path(dst_root) / qid
    if (dst / "meta.json").exists():
        return 0
    try:
        meta = json.loads((src / "meta.json").read_text())
        dst.mkdir(parents=True, exist_ok=True)
        for i in range(int(meta["n"])):
            im = Image.open(src / f"{i:03d}.jpg").convert("RGB")
            wh = target_hw(im.width, im.height, max_pixels)
            if (im.width, im.height) != wh:
                im = im.resize(wh, Image.BICUBIC)
            im.save(dst / f"{i:03d}.jpg", quality=JPEG_Q)
        meta["size"] = list(wh)
        (dst / "meta.json").write_text(json.dumps(meta, ensure_ascii=False))
        return 1
    except Exception:                                        # noqa: BLE001
        import shutil
        shutil.rmtree(dst, ignore_errors=True)
        return -1


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--src", default=os.environ.get("EGOBLIND_FRAMES", ""))
    ap.add_argument("--dst", required=True)
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--subset", type=int, default=0)
    args = ap.parse_args()

    ann = Path(os.environ["EGOBLIND_ANN"]) / f"{args.split}.csv"
    with open(ann, newline="", encoding="utf-8") as f:
        qids = [r["question_id"] for r in csv.DictReader(f) if r["question_id"].strip()]
    if args.subset:
        step = max(1, len(qids) // args.subset)
        qids = qids[::step][: args.subset]
    Path(args.dst).mkdir(parents=True, exist_ok=True)
    jobs = [(q, args.src, args.dst, 256 * 32 * 32) for q in qids if (Path(args.src) / q).exists()]

    t0, n, bad = time.time(), 0, 0
    with ProcessPoolExecutor(max_workers=args.shards) as ex:
        for k in ex.map(one, jobs, chunksize=4):
            if k < 0:
                bad += 1
            else:
                n += k
            if n + bad and (n + bad) % 200 == 0:
                print(f"  {n+bad}/{len(jobs)} {(time.time()-t0)/(n+bad):.2f}s/qid "
                      f"bad={bad}", flush=True)
    print(f"[localize {args.split}] {n} qids ok, {bad} corrupt -> {args.dst} "
          f"in {(time.time()-t0)/60:.1f} min", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
