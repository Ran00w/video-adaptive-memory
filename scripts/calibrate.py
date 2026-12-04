#!/usr/bin/env python3
"""Calibrate one method's scalar knob so that R_micro hits the target on the dev split.

    python3 scripts/calibrate.py --method twostage --budget R50 --n 200

Stage 1 encodes the dev subset once (vision tower only, no LLM) and keeps the
post-projector features on CPU. Stage 2 bisects the knob, recomputing K_i far
more cheaply than a full inference would.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch

from vainfer.backbone import Backbone
from vainfer.frames import extract_video, frames_cached, load_frames, times_for
from vainfer.methods.factory import METHODS, build, n_out_of
from vainfer.tokens import VisualTokens


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True, choices=METHODS)
    ap.add_argument("--budget", default="R50")
    ap.add_argument("--split", default="train")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--tol", type=float, default=0.003)
    ap.add_argument("--iters", type=int, default=14)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    target = float(args.budget.lstrip("R")) / 100.0
    split_csv = Path(os.environ["EGOBLIND_ANN"]) / f"{args.split}.csv"
    with open(split_csv, newline="", encoding="utf-8") as f:
        rows = [r for r in csv.DictReader(f) if r["question_id"].strip()]
    step = max(1, len(rows) // args.n)
    rows = rows[::step][: args.n]

    cache = os.environ["EGOBLIND_FRAMES"]
    vids = os.environ["EGOBLIND_TEST_VIDEOS" if args.split == "test" else "EGOBLIND_TRAIN_VIDEOS"]
    by_video = {}
    for r in rows:
        by_video.setdefault(r["video_name"], []).append(r)
    for v, rs in by_video.items():
        need = {r["question_id"]: times_for(float(r["start-time/s"])) for r in rs}
        if not all(frames_cached(cache, q) for q in need):
            extract_video(str(Path(vids) / f"{int(v):05d}.mp4"), need, cache)

    model = Backbone(os.environ["BACKBONE_MODEL"], device=args.device)
    tok = model.processor.tokenizer

    print(f"[calib {args.method}] encoding {len(rows)} samples", flush=True)
    packed, t0 = [], time.time()
    for i, r in enumerate(rows):
        inputs = model.to_device(model.prepare(load_frames(cache, r["question_id"]), r["question"]))
        tk = model.encode(inputs)
        q = None
        if args.method == "vista":
            q_ids = tok(r["question"], return_tensors="pt").input_ids.to(model.device)
            q = model.model.get_input_embeddings()(q_ids).mean(1).cpu()
        packed.append((r["question_id"], tk.feats.cpu(), list(tk.tokens_per_frame), q))
        if (i + 1) % 50 == 0:
            print(f"  {i+1}/{len(rows)} {(time.time()-t0)/(i+1):.2f}s/sample", flush=True)
    del model
    torch.cuda.empty_cache()

    def evaluate(param):
        m = build(args.method, param)
        tot_k = tot_n = 0
        ratios = []
        for qid, feats, tpf, q in packed:
            tk = VisualTokens(feats=feats.to(args.device if torch.cuda.is_available() else "cpu"),
                              tokens_per_frame=tpf)
            ctx = {"query_embedding": q.to(tk.feats.device)} if q is not None else None
            k = n_out_of(m, tk, ctx)
            n = tk.n
            tot_k += k
            tot_n += n
            ratios.append(k / n)
        return tot_k / tot_n, sum(ratios) / len(ratios)

    lo, hi = build(args.method, 0.0).param_bounds()
    r_lo, _ = evaluate(lo)
    r_hi, _ = evaluate(hi)
    print(f"[calib {args.method}] R({lo:g})={r_lo:.4f}  R({hi:g})={r_hi:.4f}  target={target}",
          flush=True)

    # Search the knob on a grid in its natural scale. Threshold-like knobs
    # (energy tau, similarity tau) live on 1-param in log space: R is roughly
    # linear in log10(1-tau), so a linear/secant search crawls and under-resolves.
    SCALE = {"eadaprune": "threshold", "scissor": "threshold", "twostage": "log",
             "pruemerge": "log",
             "twostage_centered": "log"}
    scale = SCALE.get(args.method, "linear")

    def param_grid(n):
        if scale == "threshold":
            a = math.log10(max(1e-9, 1.0 - lo))
            b = math.log10(max(1e-9, 1.0 - hi))
            return [1.0 - 10 ** x for x in np.linspace(a, b, n)]
        if scale == "log":
            a, b = math.log10(max(1e-9, lo)), math.log10(max(1e-9, hi))
            return [10 ** x for x in np.linspace(a, b, n)]
        return list(np.linspace(lo, hi, n))

    best, best_err = ((lo, abs(r_lo - target)) if abs(r_lo - target) <= abs(r_hi - target)
                      else (hi, abs(r_hi - target)))
    if target < min(r_lo, r_hi) or target > max(r_hi, r_lo):
        print("  WARN target outside achievable range; reporting the closest bound", flush=True)
    else:
        for p in param_grid(args.iters):
            r, _ = evaluate(float(p))
            if abs(r - target) < best_err:
                best, best_err = float(p), abs(r - target)
            if best_err <= args.tol:
                break
        # halving refinement around the winner (grid step -> /2 -> /4 -> /8)
        g = param_grid(args.iters)
        span = abs(g[-1] - g[0]) / max(1, len(g) - 1)
        for _ in range(3):
            if best_err <= args.tol:
                break
            span /= 2
            for p in (best - span, best + span, best - span / 2, best + span / 2):
                if min(lo, hi) <= float(p) <= max(lo, hi):
                    r, _ = evaluate(float(p))
                    if abs(r - target) < best_err:
                        best, best_err = float(p), abs(r - target)
    r_micro, r_macro = evaluate(best)

    out = Path("work/calib") / f"{args.method}_{args.budget}.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    payload = {"method": args.method, "budget": args.budget, "target": target,
               "param": best, "r_micro": r_micro, "r_macro": r_macro,
               "n_samples": len(packed), "split": args.split,
               "elapsed_s": round(time.time() - t0, 1),
               "time": time.strftime("%F %T")}
    out.write_text(json.dumps(payload, indent=1))
    print(f"[calib {args.method}] param={best:.5f} R_micro={r_micro:.4f} "
          f"err={abs(r_micro-target):.4f} -> {out}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())