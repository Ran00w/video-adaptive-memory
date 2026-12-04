#!/usr/bin/env python3
"""E2 helper: build the anti-signal budget table.

Takes a method's realised per-sample retention and mirrors it around its mean:
samples the signal wanted to keep more of get fewer tokens, and vice versa.
Mean and spread are preserved by construction, so only the *direction* flips.

    python3 scripts/build_antisignal_table.py --src work/runs/pruemerge_R50 --out work/stats/antisignal_R50.json
"""
from __future__ import annotations

import argparse
import json
import statistics as st
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", required=True, help="run dir with per_sample.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--lo", type=float, default=0.02)
    ap.add_argument("--target", type=float, default=0.0,
                    help="shift the mirrored table so its mean equals this (0 = keep source mean)")
    args = ap.parse_args()

    recs = [json.loads(l) for l in open(Path(args.src) / "per_sample.jsonl") if l.strip()]
    R = {r["qid"]: r["K_i"] / r["N_i"] for r in recs}
    mu = st.mean(R.values())
    table = {q: min(1.0, max(args.lo, 2 * mu - r)) for q, r in R.items()}
    if args.target:
        shift = args.target - st.mean(table.values())
        table = {q: min(1.0, max(args.lo, v + shift)) for q, v in table.items()}
    vals = list(table.values())
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(table))
    print(f"{args.src}: src mean={mu:.4f} std={st.pstdev(R.values()):.4f} -> "
          f"table mean={st.mean(vals):.4f} std={st.pstdev(vals):.4f} "
          f"p10={st.quantiles(vals, n=10)[0]:.3f} p90={st.quantiles(vals, n=10)[8]:.3f} -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())