"""EgoBlind frame extraction (PROTOCOL §2) with a per-qid JPEG cache.

    n = clamp(ceil(t), 8, 64);  f_k = (k + 0.5) * t / n

One decode pass per *video* serves every question of that video, so the 2565
questions cost 656 decodes rather than 2565 seeks.
"""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Dict, Iterable, List, Sequence

import cv2
from PIL import Image

N_MIN, N_MAX = 8, 64
JPEG_Q = 95


def times_for(t: float) -> List[float]:
    t = float(t)
    n = int(min(max(math.ceil(t), N_MIN), N_MAX))
    return [(k + 0.5) * t / n for k in range(n)]


def cache_path(root: str, qid: str) -> Path:
    return Path(root) / qid


def frames_cached(root: str, qid: str) -> bool:
    d = cache_path(root, qid)
    return (d / "meta.json").exists()


def target_hw(w: int, h: int, max_pixels: int = 256 * 32 * 32, factor: int = 32):
    """Frame size the Qwen3-VL processor would resize to (smart_resize, per frame).

    Storing the cache at this size makes the processor's resize a no-op, which is
    where most of the per-sample preprocessing time went (64 x 1080p per sample).
    """
    import math
    h_bar = max(factor, int(round(h / factor) * factor))
    w_bar = max(factor, int(round(w / factor) * factor))
    if h_bar * w_bar > max_pixels:
        beta = math.sqrt((h * w) / max_pixels)
        h_bar = max(factor, math.floor(h / beta / factor) * factor)
        w_bar = max(factor, math.floor(w / beta / factor) * factor)
    elif h_bar * w_bar < 4 * 32 * 32:
        beta = math.sqrt(4 * 32 * 32 / (h * w))
        h_bar = math.ceil(h * beta / factor) * factor
        w_bar = math.ceil(w * beta / factor) * factor
    return w_bar, h_bar


def load_frames(root: str, qid: str) -> List[Image.Image]:
    d = cache_path(root, qid)
    meta = json.loads((d / "meta.json").read_text())
    return [Image.open(d / f"{i:03d}.jpg").convert("RGB") for i in range(meta["n"])]


def extract_video(video_path: str, plan: Dict[str, List[float]], root: str,
                  max_pixels: int = 256 * 32 * 32, overwrite: bool = False) -> Dict[str, int]:
    """plan: qid -> list of times (seconds). Writes $FRAMES/<qid>/{000.jpg,meta.json}."""
    todo = {q: ts for q, ts in plan.items() if overwrite or not frames_cached(root, q)}
    if not todo:
        return {q: 0 for q in plan}

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"cannot open {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)

    want: Dict[int, List[tuple]] = {}
    for qid, ts in todo.items():
        for k, t in enumerate(ts):
            idx = min(int(round(t * fps)), max(0, total - 1)) if total else int(round(t * fps))
            want.setdefault(idx, []).append((qid, k))

    got: Dict[str, List] = {q: [None] * len(ts) for q, ts in todo.items()}
    for idx in sorted(want):
        cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ok, frame = cap.read()
        if not ok:
            continue
        img = Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        wh = target_hw(img.width, img.height, max_pixels)
        if (img.width, img.height) != wh:
            img = img.resize(wh, Image.BICUBIC)
        for qid, k in want[idx]:
            got[qid][k] = img
    cap.release()

    done = {}
    for qid, imgs in got.items():
        d = cache_path(root, qid)
        d.mkdir(parents=True, exist_ok=True)
        for i, im in enumerate(imgs):
            if im is None:                     # seek failed: fall back to the last good frame
                im = next((x for x in reversed(imgs[:i]) if x is not None), None)
            if im is None:
                raise RuntimeError(f"{qid}: no frame decoded at {video_path}")
            im.save(d / f"{i:03d}.jpg", quality=JPEG_Q)
        (d / "meta.json").write_text(json.dumps(
            {"qid": qid, "n": len(imgs), "times": todo[qid], "fps": fps,
             "size": list(imgs[-1].size) if imgs[-1] is not None else None,
             "video": os.path.basename(video_path)}, ensure_ascii=False))
        done[qid] = len(imgs)
    return done


def shrink_cache(root: str, qid: str, max_pixels: int = 256 * 32 * 32) -> int:
    """Downscale an existing cached qid to the processor target size, in place."""
    d = cache_path(root, qid)
    meta_p = d / "meta.json"
    if not meta_p.exists():
        return 0
    meta = json.loads(meta_p.read_text())
    n = int(meta["n"])
    changed = 0
    for i in range(n):
        p = d / f"{i:03d}.jpg"
        im = Image.open(p)
        wh = target_hw(im.width, im.height, max_pixels)
        if (im.width, im.height) != wh:
            im.convert("RGB").resize(wh, Image.BICUBIC).save(p, quality=JPEG_Q)
            changed += 1
        if i == n - 1:
            meta["size"] = list(wh)
    if changed:
        meta_p.write_text(json.dumps(meta, ensure_ascii=False))
    return changed
