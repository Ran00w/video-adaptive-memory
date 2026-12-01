#!/usr/bin/env python3
"""Verify the shared frame cache and re-extract any qid that has a corrupt JPEG.

An in-place rewrite that is interrupted leaves truncated files; this finds them
by decoding every frame, deletes the broken qid directories and extracts them
again from the source video.

    python3 scripts/repair_frames.py --split test --shards 8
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

from vainfer.frames import extract_video, times_for


def check(qid_root: str):
    d = Path(qid_root)
    meta_p = d / "meta.json"
    if not meta_p.exists():
        return (str(d.name), "missing")
    try:
        meta = json.loads(meta_p.read_text())
        for i in range(int(meta["n"])):
            with Image.open(d / f"{i:03d}.jpg") as im:
                im.load()
    except Exception as e:                                    # noqa: BLE001
        return (str(d.name), f"{type(e).__name__}")
    return None


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test", choices=["test", "train"])
    ap.add_argument("--shards", type=int, default=8)
    ap.add_argument("--root", default=os.environ.get("EGOBLIND_FRAMES", ""))
    ap.add_argument("--check-only", action="store_true")
    args = ap.parse_args()

    ann = Path(os.environ["EGOBLIND_ANN"]) / f"{args.split}.csv"
    with open(ann, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["question_id"].strip()]
    root = Path(args.root)
    dirs = [str(root / r["question_id"]) for r in rows if (root / r["question_id"]).exists()]

    bad = []
    t0 = time.time()
    with ProcessPoolExecutor(max_workers=args.shards) as ex:
        for res in ex.map(check, dirs, chunksize=8):
            if res:
                bad.append(res)
    print(f"[repair {args.split}] checked {len(dirs)} qids, {len(bad)} bad "
          f"({(time.time()-t0)/60:.1f} min)", flush=True)
    for q, why in bad[:10]:
        print("   ", q, why, flush=True)
    if args.check_only or not bad:
        return 0

    videos = os.environ["EGOBLIND_TEST_VIDEOS" if args.split == "test" else "EGOBLIND_TRAIN_VIDEOS"]
    by_qid = {r["question_id"]: r for r in rows}
    import shutil
    for q, _ in bad:
        shutil.rmtree(root / q, ignore_errors=True)
    fixed = 0
    for q, _ in bad:
        r = by_qid.get(q)
        if r is None:
            continue
        try:
            extract_video(str(Path(videos) / f"{int(r['video_name']):05d}.mp4"),
                          {q: times_for(float(r["start-time/s"]))}, str(root))
            fixed += 1
        except Exception as e:                                # noqa: BLE001
            print(f"   REPAIR-FAIL {q}: {type(e).__name__}: {str(e)[:80]}", flush=True)
    print(f"[repair {args.split}] re-extracted {fixed}/{len(bad)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
