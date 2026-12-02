#!/usr/bin/env python3
"""Aggregate per_sample.jsonl + judge scores into the main table and the Q-C curve.

    python3 scripts/report.py --runs 'work/runs/*' --judge work/judge/all.jsonl

Every number in the table comes from per_sample.jsonl (compression/timing) joined
with the judge cache (quality). Nothing is recomputed from aggregates.
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from collections import defaultdict
from pathlib import Path

# protocol split (BRIEF: 4 dynamic papers + VidCom²/VISTA as static baselines)
CATEGORY = {
    "pruemerge": "动态", "scissor": "动态", "eadaprune": "动态", "twostage": "动态",
    "vidcom2": "静态", "vista": "静态", "dense": "天花板",
    "pruemerge_fixed": "消融", "vista_dyn": "消融",
}
CAT_ORDER = {"天花板": 0, "动态": 1, "静态": 2, "消融": 3}

TYPE_NORM = {
    "navigation": "Navigation",
    "local navigation and positioning": "Navigation",
    "information reading": "Information Reading",
    "other resources": "Other Resources",
    "resource acquisition and others": "Other Resources",
    "social communication": "Social Communication",
    "communication and interaction": "Social Communication",
    "safety warnings": "Safety Warnings",
    "tool use": "Tool Use",
}


def norm_type(t: str) -> str:
    return TYPE_NORM.get((t or "").strip().lower().rstrip("."), (t or "").strip())


def load_runs(patterns):
    runs = []
    for pat in patterns:
        for d in sorted(Path().glob(pat)):
            jl = d / "per_sample.jsonl"
            if not jl.exists():
                continue
            meta = json.loads((d / "meta.json").read_text()) if (d / "meta.json").exists() else {}
            recs = [json.loads(x) for x in jl.read_text().splitlines() if x.strip()]
            runs.append({"dir": str(d), "meta": meta, "recs": recs})
    return runs


def load_judge(path):
    out = {}
    p = Path(path)
    if not p.exists():
        return out
    for line in p.read_text().splitlines():
        if line.strip():
            d = json.loads(line)
            out[(d["qid"], d["pred"])] = d
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", nargs="+", default=["work/runs/*"])
    ap.add_argument("--judge", nargs="*", default=["work/judge/*.jsonl"])
    ap.add_argument("--out", default="work/report")
    ap.add_argument("--restrict-from", default="",
                    help="jsonl whose qids define the sample set (Q-C curve on one subset)")
    args = ap.parse_args()

    judge = {}
    for p in args.judge:
        for f in sorted(Path().glob(p)) if "*" in p else [Path(p)]:
            judge.update(load_judge(f))
    runs = load_runs(args.runs)
    if args.restrict_from:
        keep = {json.loads(x)["qid"] for x in Path(args.restrict_from).read_text().splitlines()
                if x.strip()}
        for run in runs:
            run["recs"] = [r for r in run["recs"] if r["qid"] in keep]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    rows = []
    for run in runs:
        recs = run["recs"]
        if not recs:
            continue
        k = sum(r["K_i"] for r in recs)
        n = sum(r["N_i"] for r in recs)
        r_macro = st.mean(r["K_i"] / r["N_i"] for r in recs if r["N_i"])
        scored = [(r, judge[(r["qid"], r["pred"])]) for r in recs
                  if (r["qid"], r["pred"]) in judge]
        acc = st.mean(1.0 if j["judge_pred"] == "yes" else 0.0 for _, j in scored) if scored else None
        score = st.mean(j["score"] for _, j in scored) if scored else None
        nav = [(r, j) for r, j in scored if norm_type(r["type"]) == "Navigation"]
        nav_score = st.mean(j["score"] for _, j in nav) if nav else None
        rows.append({
            "run": Path(run["dir"]).name, "method": run["meta"].get("method", "?"),
            "category": CATEGORY.get(run["meta"].get("method", ""), "?"),
            "budget": run["meta"].get("budget", "?"), "param": run["meta"].get("param"),
            "n": len(recs), "n_judged": len(scored),
            "R_micro": k / n if n else None, "R_macro": r_macro,
            "acc": acc, "score": score, "nav": nav_score,
            "ttft": st.median(r["ttft_ms"] for r in recs) / 1000,
            "e2e": st.median(r["e2e_ms"] for r in recs) / 1000,
            "budget_ms": st.median(r["budget_ms"] for r in recs),
            "peak": max(r["peak_mem_gb"] for r in recs),
        })

    def f(x, nd=3):
        return "-" if x is None else f"{x:.{nd}f}"

    order = {"dense": 0, "R50": 0, "R25": 1, "R75": -1, "R10": 2}
    rows.sort(key=lambda r: (CAT_ORDER.get(r["category"], 9), r["method"],
                             order.get(r["budget"], 3)))

    with open(out / "main_table.md", "w") as f_:
        f_.write("# 主表 · EgoBlind（本地 judge Qwen3.6-35B-A3B）\n\n")
        f_.write("| 类别 | 方法 | 档 | R_micro | R_macro | Accuracy | Score | Navigation | TTFT(s) | E2E(s) | budget_ms | n |\n")
        f_.write("|---|---|---|---|---|---|---|---|---|---|---|---|\n")
        for r in rows:
            f_.write(f"| {r['category']} | {r['method']} | {r['budget']} | {f(r['R_micro'])} | {f(r['R_macro'])} | "
                     f"{f(r['acc'])} | {f(r['score'],2)} | {f(r['nav'],2)} | {f(r['ttft'],3)} | "
                     f"{f(r['e2e'],3)} | {f(r['budget_ms'],1)} | {r['n']}/{r['n_judged']} |\n")

    by_method = defaultdict(dict)
    for r in rows:
        by_method[r["method"]][str(r["budget"]).replace("R", "")] = r
    with open(out / "qc_curve.md", "w") as f_:
        f_.write("# Quality–Compression 曲线\n\n| 方法 | " + " | ".join(
            ["100 (dense)", "75", "50", "25", "10"]) + " |\n|" + "---|" * 6 + "\n")
        for m, d in sorted(by_method.items()):
            cells = []
            for b in ("100", "75", "50", "25", "10"):
                r = d.get(b)
                cells.append(f(r["score"], 2) if r and r["score"] is not None else "-")
            f_.write(f"| {m} | " + " | ".join(cells) + " |\n")

    noise = Path("work/judge/noise.jsonl")
    if noise.exists():
        diffs = []
        for line in noise.read_text().splitlines():
            if not line.strip():
                continue
            d = json.loads(line)
            base = judge.get((d["qid"], d["pred"]))
            if base and base["score"] >= 0 and d["score"] >= 0:
                diffs.append(d["score"] - base["score"])
        if diffs:
            st_ = st.mean(diffs)
            sd = st.pstdev(diffs)
            (out / "noise_floor.json").write_text(json.dumps(
                {"n": len(diffs), "mean_diff": st_, "std_diff": sd,
                 "abs_mean": st.mean(abs(x) for x in diffs)}, indent=1))
            print(f"[report] judge noise floor: n={len(diffs)} mean={st_:.3f} std={sd:.3f}")

    (out / "summary.json").write_text(json.dumps(rows, indent=1, ensure_ascii=False))
    print(f"[report] {len(rows)} runs -> {out}/main_table.md, qc_curve.md, summary.json")
    for r in rows:
        print(f"  {r['method']:10s} {r['budget']:6s} R={f(r['R_micro'])} "
              f"score={f(r['score'],2)} acc={f(r['acc'])} e2e={f(r['e2e'],3)}s")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())