#!/usr/bin/env python3
"""Ingest hand-downloaded EgoBlind test videos into $EGOBLIND_TEST_VIDEOS.

The official test set is delivered as split_*.zip, but a human who downloads it
from a browser usually ends up with a folder of mp4s. This accepts either and
validates before moving:

  - filename must be <5 digits>.mp4
  - size > 100 KB (catches AppleDouble __MACOSX junk and HTML error pages)
  - MP4 ftyp box in the first 12 bytes
  - existing files with the same size are skipped, different size is reported

    python3 scripts/ingest_videos.py /data/workspace/split_8
    python3 scripts/ingest_videos.py /data/workspace/split_8.zip --dry-run
"""
from __future__ import annotations

import argparse
import os
import shutil
import sys
import zipfile

DEST = os.environ.get("EGOBLIND_TEST_VIDEOS", "")


def check(path: str, name: str, size: int) -> str:
    if not (len(name) == 9 and name.endswith(".mp4") and name[:5].isdigit()):
        return "文件名不是 <5位数字>.mp4"
    if size < 100_000:
        return f"太小 ({size} B，可能是 __MACOSX 或错误页)"
    with open(path, "rb") as f:
        head = f.read(12)
    if b"ftyp" not in head:
        return "不是 MP4（前 12 字节没有 ftyp）"
    return ""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("source")
    ap.add_argument("--dest", default=DEST)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    if not args.dest:
        print("FAIL 未设置 EGOBLIND_TEST_VIDEOS（先 source env.sh）")
        return 2
    src = args.source
    ok = skipped = failed = 0
    os.makedirs(args.dest, exist_ok=True)

    def handle(tmp_path: str, name: str, size: int) -> None:
        nonlocal ok, skipped, failed
        err = check(tmp_path, name, size)
        if err:
            print(f"SKIP {name}: {err}")
            failed += 1
            return
        target = os.path.join(args.dest, name)
        if os.path.exists(target):
            if os.path.getsize(target) == size:
                skipped += 1
                return
            print(f"CONFLICT {name}: 已存在但大小不同 ({os.path.getsize(target)} vs {size})")
            failed += 1
            return
        if not args.dry_run:
            shutil.move(tmp_path, target)
        print(f"OK   {name} ({size/1e6:.1f} MB)")
        ok += 1

    if os.path.isdir(src):
        for name in sorted(os.listdir(src)):
            p = os.path.join(src, name)
            if os.path.isfile(p):
                handle(p, name, os.path.getsize(p))
    elif src.endswith(".zip"):
        with zipfile.ZipFile(src) as z:
            for info in z.infolist():
                if "__MACOSX" in info.filename or not info.filename.endswith(".mp4"):
                    continue
                name = os.path.basename(info.filename)
                tmp = f"/tmp/_ingest_{name}"
                with z.open(info) as f, open(tmp, "wb") as g:
                    g.write(f.read())
                handle(tmp, name, os.path.getsize(tmp))
                if os.path.exists(tmp):
                    os.remove(tmp)
    else:
        print("FAIL source 既不是目录也不是 zip")
        return 2
    print(f"\n新增 {ok}，已存在跳过 {skipped}，失败 {failed} -> {args.dest}")
    if not args.dry_run:
        n = len([f for f in os.listdir(args.dest) if f.endswith(".mp4")])
        print(f"目录现有 {n} 个 mp4")
    return 0


if __name__ == "__main__":
    sys.exit(main())
