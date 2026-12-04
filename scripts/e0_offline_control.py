#!/usr/bin/env python3
"""E0 offline control: how much can the SHAPE of a per-sample budget matter?

No GPU, no new inference. Uses the three existing budget points (R25/R50/R75)
per method to fit score(R), then asks what the expected score would be under
(a) the adaptive budget distribution actually produced by pruemerge_R50 and
(b) a random distribution with the same mean and std.

    python3 scripts/e0_offline_control.py

Writes work/stats/e0_control.json.
"""
from __future__ import annotations

import glob
import json
import math
import os
import random
import statistics as st

random.seed(0)

METHODS = ["pruemerge", "pruemerge_fixed", "scissor", "twostage", "vidcom2",
           "vista", "vista_dyn"]
LEVELS = ["R25", "R50", "R75"]


def load(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def main() -> int:
    judge = {}
    for f in ("work/judge/all.jsonl", "work/judge/curve.jsonl"):
        if os.path.exists(f):
            for r in load(f):
                judge[(r["qid"], r["pred"])] = r["score"]

    data = {}
    for m in METHODS:
        per_level = {}
        for b in LEVELS:
            f = f"work/curve/{m}_{b}/per_sample.jsonl"
            if not os.path.exists(f):
                f = f"work/runs/{m}_{b}/per_sample.jsonl"
            if not os.path.exists(f):
                per_level = None
                break
            recs = load(f)
            byq = {}
            for r in recs:
                s = judge.get((r["qid"], r["pred"]))
                if s is None:
                    continue
                byq[r["qid"]] = {"R": r["K_i"] / r["N_i"], "score": s,
                                 "N": r["N_i"], "frames": r["n_frames"]}
            per_level[b] = byq
        if per_level:
            data[m] = per_level

    out = {"methods": {}, "budget_distributions": {}, "per_qid_slope": {}}

    # ---- per-method aggregate fit: 3 points (R_micro, mean score) -----------
    for m, lv in data.items():
        qs = set.intersection(*[set(v) for v in lv.values()])
        pts = []
        for b in LEVELS:
            rows = [lv[b][q] for q in qs]
            pts.append((st.mean(r["R"] for r in rows), st.mean(r["score"] for r in rows)))
        (r1, s1), (r2, s2), (r3, s3) = pts
        b_lin = (s3 - s1) / (r3 - r1)
        a_lin = s1 - b_lin * r1
        # quadratic through the three points
        import numpy as np
        A = np.array([[r * r, r, 1.0] for r, _ in pts])
        y = np.array([s for _, s in pts])
        c2, c1, c0 = np.linalg.lstsq(A, y, rcond=None)[0].tolist()
        # per-qid sensitivity (3 points per qid)
        slopes, small, big = [], [], []
        for q in qs:
            r = [lv[b][q]["R"] for b in LEVELS]
            s = [lv[b][q]["score"] for b in LEVELS]
            if max(r) - min(r) > 0.05:
                slopes.append((s[-1] - s[0]) / (r[-1] - r[0]))
        out["methods"][m] = {
            "n_qid": len(qs), "points": [{"R": p[0], "score": p[1]} for p in pts],
            "linear": {"a": a_lin, "b": b_lin},
            "quadratic": {"c2": c2, "c1": c1, "c0": c0},
            "per_qid_slope_median": st.median(slopes) if slopes else None,
            "per_qid_slope_mean": st.mean(slopes) if slopes else None,
            "per_qid_slope_iqr": ([st.quantiles(slopes, n=4)[0], st.quantiles(slopes, n=4)[2]]
                                  if len(slopes) > 8 else None),
        }

        # ---- nonlinear test: slope by N_i / n_frames quintile --------------
        bucket = {}
        for axis in ("N", "frames"):
            vals = sorted({lv["R50"][q][axis] for q in qs})
            if len(vals) < 5:
                continue
            cuts = [vals[int(len(vals) * k / 5)] for k in range(1, 5)]
            groups = {k: [] for k in range(5)}
            for q in qs:
                v = lv["R50"][q][axis]
                k = sum(1 for c in cuts if v > c)
                r = [lv[b][q]["R"] for b in LEVELS]
                s = [lv[b][q]["score"] for b in LEVELS]
                if max(r) - min(r) > 0.05:
                    groups[k].append((s[-1] - s[0]) / (r[-1] - r[0]))
            bucket[axis] = {str(k): {"n": len(v), "median_slope": st.median(v) if v else None}
                            for k, v in groups.items()}
        out["per_qid_slope"][m] = bucket

    # ---- budget distributions ---------------------------------------------
    ada = [r["K_i"] / r["N_i"] for r in load("work/runs/pruemerge_R50/per_sample.jsonl")]
    mu, sd = st.mean(ada), st.pstdev(ada)
    cv = sd / mu
    sig = math.sqrt(math.log(1.0 + cv ** 2))
    ln_mu = math.log(mu) - sig ** 2 / 2
    rand_draws = [min(1.0, max(0.01, random.lognormvariate(ln_mu, sig))) for _ in range(1000)]
    out["budget_distributions"] = {
        "adaptive_pruemerge_R50": {"mean": mu, "std": sd, "cv": cv,
                                   "p10": st.quantiles(ada, n=10)[0],
                                   "p90": st.quantiles(ada, n=10)[8]},
        "random_matched": {"mean": st.mean(rand_draws), "std": st.pstdev(rand_draws),
                           "cv": st.pstdev(rand_draws) / st.mean(rand_draws)},
    }

    # ---- expected score under each distribution ---------------------------
    exp = {}
    for m, d in out["methods"].items():
        lin, q = d["linear"], d["quadratic"]
        def e_score(R):
            return q["c2"] * R * R + q["c1"] * R + q["c0"]
        e_ada = st.mean(e_score(r) for r in ada)
        e_rand = st.mean(e_score(r) for r in rand_draws)
        exp[m] = {"E_linear_ada": lin["a"] + lin["b"] * mu,
                  "E_linear_rand": lin["a"] + lin["b"] * mu,
                  "E_quad_ada": e_ada, "E_quad_rand": e_rand,
                  "delta_shape_quad": e_ada - e_rand,
                  "curvature_c2": q["c2"]}
    out["expected_score"] = exp

    os.makedirs("work/stats", exist_ok=True)
    json.dump(out, open("work/stats/e0_control.json", "w"), indent=1, ensure_ascii=False)

    print(f"{'method':16s} {'b=ds/dR':>9s} {'c2':>9s} {'E_ada':>7s} {'E_rand':>7s} {'delta':>7s} {'slope_med':>9s}")
    for m, e in exp.items():
        d = out["methods"][m]
        sm = d["per_qid_slope_median"]
        print(f"{m:16s} {d['linear']['b']:9.3f} {e['curvature_c2']:9.3f} "
              f"{e['E_quad_ada']:7.3f} {e['E_quad_rand']:7.3f} {e['delta_shape_quad']:+7.3f} "
              f"{sm:9.3f}" if sm is not None else "")
    print("\nbudget distribution:",
          json.dumps(out["budget_distributions"], ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
