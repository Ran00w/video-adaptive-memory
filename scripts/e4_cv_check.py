#!/usr/bin/env python3
"""E4 precheck: at the operating point that matches R50, how much does the
centred-spectrum signal actually vary across samples?

The spec's test is "CV of the per-sample retention". That has to be measured at
the kappa that yields the target mean, not at an arbitrary kappa (a large kappa
saturates beta at 1 for every sample and gives CV=0 by construction).

    python3 scripts/e4_cv_check.py --n 120 --target 0.5
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import statistics as st
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from vainfer.backbone import Backbone
from vainfer.frames import load_frames


def alpha_centered(feats: torch.Tensor, k: int = 32) -> float:
    x = torch.nn.functional.normalize(feats.float(), dim=-1)
    x = x - x.mean(0, keepdim=True)
    lam = torch.linalg.svdvals(x)[:k].pow(2).clamp_min(1e-12)
    return _slope(lam)


def alpha_plain(feats: torch.Tensor, k: int = 32) -> float:
    lam = torch.linalg.svdvals(feats.float())[:k].pow(2).clamp_min(1e-12)
    return _slope(lam)


def _slope(lam: torch.Tensor) -> float:
    idx = torch.arange(1, lam.numel() + 1, dtype=lam.dtype, device=lam.device)
    y = lam.log()
    nm, ym = idx.mean(), y.mean()
    return float(max(0.01, -(((idx - nm) * (y - ym)).sum() / ((idx - nm) ** 2).sum())))


def report(name, alphas, target):
    best = None
    for i in range(200):
        kappa = 10 ** (-3 + 4 * i / 199)
        R = [min(1.0, kappa / a) for a in alphas]
        mu = st.mean(R)
        if best is None or abs(mu - target) < abs(best[0] - target):
            best = (mu, kappa, R)
    mu, kappa, R = best
    sd = st.pstdev(R)
    sat = sum(1 for r in R if r >= 0.999) / len(R)
    return {"signal": name, "kappa_at_target": kappa, "R_mean": mu, "R_std": sd,
            "R_cv": sd / mu, "saturated_frac": sat,
            "alpha_mean": st.mean(alphas), "alpha_cv": st.pstdev(alphas) / st.mean(alphas)}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=120)
    ap.add_argument("--target", type=float, default=0.5)
    ap.add_argument("--device", default="cuda:0")
    args = ap.parse_args()

    rows = [r for r in csv.DictReader(open(os.environ["EGOBLIND_ANN"] + "/train.csv"))
            if r["question_id"].strip()]
    step = max(1, len(rows) // args.n)
    rows = rows[::step][: args.n]
    cache = os.environ["EGOBLIND_FRAMES"]
    model = Backbone(os.environ["BACKBONE_MODEL"], device=args.device)
    ac, ap_ = [], []
    for r in rows:
        ins = model.to_device(model.prepare(load_frames(cache, r["question_id"]), r["question"]))
        tk = model.encode(ins)
        ac.append(alpha_centered(tk.feats))
        ap_.append(alpha_plain(tk.feats))
    res = [report("centered", ac, args.target), report("uncentered", ap_, args.target)]
    Path("work/stats").mkdir(parents=True, exist_ok=True)
    Path("work/stats/e4_cv.json").write_text(json.dumps(
        {"n": len(rows), "target": args.target, "variants": res}, indent=1))
    for x in res:
        print(f"{x['signal']:10s} kappa={x['kappa_at_target']:.4f} R_mean={x['R_mean']:.3f} "
              f"CV={x['R_cv']:.3f} saturated={x['saturated_frac']:.1%} "
              f"alpha_cv={x['alpha_cv']:.3f}")
    print("decision:", "RUN E4" if res[0]["R_cv"] >= 0.15 else "SKIP E4 (CV < 0.15)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
