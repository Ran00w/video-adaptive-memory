#!/usr/bin/env python3
"""E1-E5 analysis: paired bootstrap, budget shapes, signal information, per-type,
refusal sensitivity.

    python3 scripts/analyze_dyn2.py

Reads work/runs2/*, work/runs/*, work/judge/*.jsonl, work/judge2/all_ref0.jsonl
Writes work/stats/dyn2_{pairs,budgets,signal,types,refusal}.json + report.md
"""
from __future__ import annotations

import glob
import json
import os
import random
import statistics as st
from collections import defaultdict

random.seed(0)

RUN_GLOBS = ["work/runs/*", "work/curve/*", "work/runs2/*"]
TYPE_NORM = {
    "navigation": "nav", "local navigation and positioning": "nav",
    "information reading": "info", "other resources": "other",
    "resource acquisition and others": "other", "social communication": "social",
    "communication and interaction": "social", "safety warnings": "safety",
    "tool use": "tool",
}


def load_runs():
    runs = {}
    for g in RUN_GLOBS:
        for d in sorted(glob.glob(g)):
            f = os.path.join(d, "per_sample.jsonl")
            if not os.path.exists(f):
                continue
            recs = [json.loads(l) for l in open(f) if l.strip()]
            meta = {}
            mp = os.path.join(d, "meta.json")
            if os.path.exists(mp):
                meta = json.load(open(mp))
            runs[os.path.basename(d)] = {"recs": {r["qid"]: r for r in recs}, "meta": meta}
    return runs


def load_judge(path):
    out = {}
    if not os.path.exists(path):
        return out
    for l in open(path):
        if not l.strip():
            continue
        d = json.loads(l)
        out[(d["qid"], d["pred"])] = d
    return out


def attach(runs, judge):
    for r in runs.values():
        for rec in r["recs"].values():
            j = judge.get((rec["qid"], rec["pred"]))
            rec["score"] = None if j is None else j["score"]
            rec["yes"] = None if j is None else (1.0 if j["judge_pred"] == "yes" else 0.0)


def paired(runs, a, b, n_boot=2000):
    A, B = runs[a]["recs"], runs[b]["recs"]
    qs = [q for q in A if q in B and A[q]["score"] is not None and B[q]["score"] is not None]
    d = [A[q]["score"] - B[q]["score"] for q in qs]
    if not d:
        return None
    boots = []
    for _ in range(n_boot):
        boots.append(st.mean(random.choice(d) for _ in range(len(d))))
    boots.sort()
    se = st.pstdev(boots)
    return {"a": a, "b": b, "n": len(d), "mean_diff": st.mean(d), "se": se,
            "ci95": [boots[int(0.025 * n_boot)], boots[int(0.975 * n_boot)]],
            "mde": 2.80 * se,
            "verdict": ("a>b" if boots[int(0.025 * n_boot)] > 0 else
                        ("b>a" if boots[int(0.975 * n_boot)] < 0 else "tie"))}


def auc(scores, labels):
    pairs = sorted(zip(scores, labels))
    ranks = {}
    i = 0
    out = 0.0
    n1 = sum(labels)
    n0 = len(labels) - n1
    if not n1 or not n0:
        return None
    r = 0
    prev = None
    rank_list = []
    for idx, (s, l) in enumerate(pairs):
        rank_list.append(idx + 1)
    # average ranks for ties
    j = 0
    ranks_arr = [0.0] * len(pairs)
    while j < len(pairs):
        k = j
        while k + 1 < len(pairs) and pairs[k + 1][0] == pairs[j][0]:
            k += 1
        avg = (j + 1 + k + 1) / 2.0
        for t in range(j, k + 1):
            ranks_arr[t] = avg
        j = k + 1
    s1 = sum(ranks_arr[t] for t in range(len(pairs)) if pairs[t][1] == 1)
    return (s1 - n1 * (n1 + 1) / 2) / (n1 * n0)


def main() -> int:
    runs = load_runs()
    judge = load_judge("work/judge/all.jsonl")
    for f in glob.glob("work/judge/*.jsonl"):
        if f.endswith("all.jsonl") or "noise" in f:      # noise.jsonl is temperature>0
            continue
        judge.update(load_judge(f))
    attach(runs, judge)
    for r in runs.values():
        for rec in r["recs"].values():
            rec["type6"] = TYPE_NORM.get((rec.get("type") or "").strip().lower().rstrip("."), "other")

    pairs = []
    for a, b in [("randbudget_R50", "divprune_fixed_R50"), ("randbudget_R25", "divprune_fixed_R25"),
                 ("twostage_R50", "randbudget_R50"), ("twostage_R25", "randbudget_R25"),
                 ("twostage_R50", "divprune_fixed_R50"), ("twostage_R25", "divprune_fixed_R25"),
                 ("novelty_alloc_R10", "novelty_alloc_R50"),
                 ("antisignal_R50", "divprune_fixed_R50"), ("antisignal_R25", "divprune_fixed_R25"),
                 ("novelty_alloc_R50", "divprune_fixed_R50"), ("novelty_alloc_R10", "divprune_fixed_R10"),
                 ("twostage_centered_R50", "randbudget_R50"),
                 ("pruemerge_R50", "pruemerge_fixed_R50"), ("vista_R50", "vista_dyn_R50")]:
        if a in runs and b in runs:
            p = paired(runs, a, b)
            if p:
                pairs.append(p)

    budgets = {}
    for name, r in sorted(runs.items()):
        R = [x["K_i"] / x["N_i"] for x in r["recs"].values()]
        if not R:
            continue
        budgets[name] = {"n": len(R), "mean": st.mean(R), "std": st.pstdev(R),
                         "cv": st.pstdev(R) / st.mean(R),
                         "p10": st.quantiles(R, n=10)[0], "p90": st.quantiles(R, n=10)[8]}

    dense = runs.get("dense", {}).get("recs", {})
    signal = {}
    for name, r in sorted(runs.items()):
        if name == "dense" or not dense:
            continue
        qs = [q for q in r["recs"] if q in dense and dense[q].get("yes") is not None
              and r["recs"][q].get("score") is not None]
        if len(qs) < 100:
            continue
        R = [r["recs"][q]["K_i"] / r["recs"][q]["N_i"] for q in qs]
        hard = [1.0 - dense[q]["yes"] for q in qs]      # dense answered wrong
        mu, sd = st.mean(R), st.pstdev(R)
        corr = (st.mean([(a - mu) * (b - st.mean(hard)) for a, b in zip(R, hard)])
                / (sd * st.pstdev(hard))) if sd > 0 and st.pstdev(hard) > 0 else None
        signal[name] = {"n": len(qs), "corr_R_vs_dense_error": corr,
                        "auc_R_predicts_dense_error": auc(R, hard)}

    types = {}
    for name, r in sorted(runs.items()):
        if name not in ("dense",) and not name.endswith(("_R50", "_R25", "_R10")):
            continue
        agg = defaultdict(lambda: [0, 0.0, 0.0])
        for rec in r["recs"].values():
            if rec.get("score") is None:
                continue
            t = rec["type6"]
            agg[t][0] += 1
            agg[t][1] += rec["score"]
            agg[t][2] += rec["yes"]
        types[name] = {t: {"n": v[0], "score": v[1] / v[0], "acc": v[2] / v[0]}
                       for t, v in agg.items() if v[0]}

    ref0 = load_judge("work/judge2/all_ref0.jsonl")
    refusal = {}
    for name, r in sorted(runs.items()):
        s0 = [x["score"] for x in r["recs"].values() if x.get("score") is not None]
        s1 = [ref0[(x["qid"], x["pred"])]["score"] for x in r["recs"].values()
              if (x["qid"], x["pred"]) in ref0]
        if s0 and s1:
            refusal[name] = {"score_orig": st.mean(s0), "score_ref0": st.mean(s1),
                             "delta": st.mean(s1) - st.mean(s0), "n": len(s1)}

    os.makedirs("work/stats", exist_ok=True)
    for key, val in [("pairs", pairs), ("budgets", budgets), ("signal", signal),
                     ("types", types), ("refusal", refusal)]:
        json.dump(val, open(f"work/stats/dyn2_{key}.json", "w"), indent=1, ensure_ascii=False)

    with open("work/stats/dyn2_report.md", "w") as f:
        f.write("# E1–E5 控制组结果\n\n## 配对比较（bootstrap 2000，score 0–5）\n\n")
        f.write("| A | B | n | mean(A-B) | 95% CI | SE | MDE | 判定 |\n|---|---|---|---|---|---|---|---|\n")
        for p in pairs:
            f.write(f"| {p['a']} | {p['b']} | {p['n']} | {p['mean_diff']:+.3f} | "
                    f"[{p['ci95'][0]:+.3f}, {p['ci95'][1]:+.3f}] | {p['se']:.3f} | "
                    f"{p['mde']:.3f} | {p['verdict']} |\n")
        f.write("\n## 每样本预算分布\n\n| run | mean | std | CV | p10 | p90 |\n|---|---|---|---|---|---|\n")
        for k, v in budgets.items():
            f.write(f"| {k} | {v['mean']:.3f} | {v['std']:.3f} | {v['cv']:.3f} | "
                    f"{v['p10']:.3f} | {v['p90']:.3f} |\n")
        f.write("\n## 信号信息量（R_i vs dense 答错）\n\n| run | n | corr | AUC |\n|---|---|---|---|\n")
        for k, v in signal.items():
            c = v["corr_R_vs_dense_error"]
            a = v["auc_R_predicts_dense_error"]
            f.write(f"| {k} | {v['n']} | {'-' if c is None else f'{c:+.3f}'} | "
                    f"{'-' if a is None else f'{a:.3f}'} |\n")
        f.write("\n## 拒答重判敏感性\n\n| run | score(原) | score(ref0) | delta |\n|---|---|---|---|\n")
        for k, v in refusal.items():
            f.write(f"| {k} | {v['score_orig']:.3f} | {v['score_ref0']:.3f} | {v['delta']:+.3f} |\n")
    print(f"pairs={len(pairs)} budgets={len(budgets)} signal={len(signal)} "
          f"types={len(types)} refusal={len(refusal)} -> work/stats/dyn2_*.json")
    for p in pairs:
        print(f"  {p['a']:22s} - {p['b']:20s} {p['mean_diff']:+.3f} "
              f"[{p['ci95'][0]:+.3f},{p['ci95'][1]:+.3f}] {p['verdict']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())