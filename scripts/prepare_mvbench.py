#!/usr/bin/env python3
"""Prepare MVBench from the raw HuggingFace release into a validated video tree.

What it does (idempotent; safe to re-run):

1. Extract every ``$MVBENCH_ZIPS/*.zip`` into ``$MVBENCH_VIDEOS`` keeping the
   archive's internal directory layout (so paths stay traceable to the release).
2. Index every extracted file.
3. For each of the 20 task JSONs, resolve where its ``video`` values live and
   count how many of the 200 items resolve to a real file / frame directory.
4. Write a machine-readable report to ``logs/mvbench_prepare.json``.

Why the mapping is *discovered* rather than copied: the task→folder table in
lmms-eval describes lmms-eval's own pre-processed cache (segment-cut star/sta,
webm→mp4, …), which is NOT the layout of the raw release. Resolving against what
is actually on disk avoids pointing at folders that do not exist here.

Known special cases (from the release itself, verified by this script):
  - fine_grained_pose      videos are NTU RGB+D .avi and are not redistributed
                           (licence); see video/MVBench_videos_ntu.txt.
  - episodic_reasoning     ``video`` names a directory of pre-extracted JPEG
                           frames (tvqa, 3 fps), not a video file.
  - action_antonym         sources are .webm.
  - *_start/end tasks      action_prediction, action_sequence, object_interaction,
                           action_localization carry start/end bounds; the clip
                           is a time range inside the source video.

    source env.sh            # provides MVBENCH_ANN / MVBENCH_ZIPS / MVBENCH_VIDEOS
    python3 scripts/prepare_mvbench.py            # extract + resolve
    python3 scripts/prepare_mvbench.py --resolve-only
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent


def _env_path(name: str) -> Path:
    """Empty/unset variable must not silently fall back to the current directory."""
    value = os.environ.get(name, "")
    return Path(value) if value else None


ANN = _env_path("MVBENCH_ANN")
ZIPS = _env_path("MVBENCH_ZIPS")
OUT = _env_path("MVBENCH_VIDEOS")
REPORT = PROJECT / "logs" / "mvbench_prepare.json"


def human(n: float) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return f"{n:.1f}{u}"
        n /= 1024


def extract_all() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    stats = {}
    for z in sorted(ZIPS.glob("*.zip")):
        t0, n_new, n_skip = time.time(), 0, 0
        with zipfile.ZipFile(z) as zf:
            for info in zf.infolist():
                name = info.filename
                if info.is_dir() or "__MACOSX" in name:
                    continue
                target = OUT / name
                if target.exists() and target.stat().st_size == info.file_size:
                    n_skip += 1
                    continue
                target.parent.mkdir(parents=True, exist_ok=True)
                with zf.open(info) as f, open(target, "wb") as g:
                    while True:
                        chunk = f.read(1 << 24)
                        if not chunk:
                            break
                        g.write(chunk)
                n_new += 1
        stats[z.name] = {"new": n_new, "skipped": n_skip, "seconds": round(time.time() - t0, 1)}
        print(f"[extract] {z.name}: +{n_new} new, {n_skip} skipped, {stats[z.name]['seconds']}s", flush=True)
    return stats


def build_index() -> dict:
    files, dirs = [], set()
    for root, dnames, fnames in os.walk(OUT):
        rel_root = os.path.relpath(root, OUT)
        for d in dnames:
            dirs.add(os.path.normpath(os.path.join(rel_root, d)) if rel_root != "." else d)
        for f in fnames:
            dirs.add(rel_root)
            files.append(os.path.normpath(os.path.join(rel_root, f)) if rel_root != "." else f)
    return {"files": files, "dirs": dirs}


def resolve(index: dict) -> dict:
    files, dirs = index["files"], index["dirs"]
    by_suffix = defaultdict(list)
    for p in files:
        parts = p.split("/")
        for k in range(1, min(len(parts), 4) + 1):
            by_suffix["/".join(parts[-k:])].append(p)
    result = {}
    for js in sorted(ANN.glob("*.json")):
        task = js.stem
        rows = json.loads(js.read_text())
        folders, missing, kinds = Counter(), [], Counter()
        for r in rows:
            v = r["video"]
            hits = by_suffix.get(v, [])
            if hits:
                kind = "file"
                folder = os.path.dirname(sorted(hits, key=len)[0])
            elif v in dirs:
                kind, folder, hits = "frame_dir", v, [v]
            else:
                missing.append(v)
                continue
            kinds[kind] += 1
            folders[folder] += 1
        has_bounds = sorted(k for k in ("start", "end", "accurate_start", "accurate_end",
                                        "fps", "subtitle", "show_name") if k in rows[0])
        extra = [r for r in rows if r.get("video") in set(missing)]
        result[task] = {
            "n_items": len(rows),
            "n_unique_videos": len({r["video"] for r in rows}),
            "resolved": len(rows) - len(missing),
            "missing": len(missing),
            "missing_sample": missing[:3],
            "kind": dict(kinds),
            "folder": dict(folders.most_common(3)),
            "extra_fields": has_bounds,
            "n_candidates": sorted({len(r["candidates"]) for r in rows}),
            "answer_in_candidates": sum(1 for r in rows if r["answer"] in r["candidates"]),
            "ext": dict(Counter(os.path.splitext(hits[0])[1] for h in hits)) if hits else {},
        }
    return result


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--resolve-only", action="store_true")
    args = ap.parse_args()
    if ANN is None or ZIPS is None or OUT is None or not (ANN.is_dir() and ZIPS.is_dir()):
        print("FAIL MVBENCH_ANN / MVBENCH_ZIPS / MVBENCH_VIDEOS 未设置或不存在，先 source env.sh",
              file=sys.stderr)
        return 2
    OUT.mkdir(parents=True, exist_ok=True)
    ext_stats = {} if args.resolve_only else extract_all()
    t0 = time.time()
    index = build_index()
    print(f"[index] {len(index['files'])} files indexed in {time.time()-t0:.0f}s", flush=True)
    per_task = resolve(index)
    total_bytes = sum((OUT / f).stat().st_size for f in index["files"] if (OUT / f).is_file())
    report = {
        "generated_at": time.strftime("%Y-%m-%d %H:%M:%S"),
        "videos_root": str(OUT),
        "n_files": len(index["files"]),
        "total_bytes": total_bytes,
        "extract": ext_stats,
        "tasks": per_task,
        "totals": {
            "items": sum(t["n_items"] for t in per_task.values()),
            "resolved": sum(t["resolved"] for t in per_task.values()),
            "missing": sum(t["missing"] for t in per_task.values()),
        },
    }
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    REPORT.write_text(json.dumps(report, ensure_ascii=False, indent=2))
    print(f"\n{'task':26s} {'items':>5s} {'resolved':>8s} {'kind':>14s} folder")
    for task, t in per_task.items():
        folder = next(iter(t["folder"]), "-")
        print(f"{task:26s} {t['n_items']:5d} {t['resolved']:8d} {str(t['kind']):>14s} {folder}")
    tot = report["totals"]
    print(f"\nTOTAL items={tot['items']} resolved={tot['resolved']} missing={tot['missing']}"
          f" | files={report['n_files']} ({human(total_bytes)}) -> {REPORT}")
    return 0 if tot["items"] == 4000 else 1


if __name__ == "__main__":
    sys.exit(main())
