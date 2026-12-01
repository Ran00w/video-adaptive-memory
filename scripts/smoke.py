#!/usr/bin/env python3
"""Smoke test: equivalence of the compression path + per-sample latency.

    python3 scripts/smoke.py                 # 2 test questions, R=1.0 equivalence
    python3 scripts/smoke.py --qids v_00923_1 --methods twostage
"""
from __future__ import annotations

import argparse
import csv
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch

from vainfer.backbone import Backbone
from vainfer.frames import extract_video, load_frames, times_for
from vainfer.tokens import compress_by_selection
from vainfer.methods.base import Method
from vainfer.methods.pruemerge import PruMerge
from vainfer.methods.scissor import Scissor
from vainfer.methods.eadaprune import make_eadaprune
from vainfer.methods.twostage import make_twostage
from vainfer.methods.vidcom2 import make_vidcom2_static
from vainfer.methods.vista import Vista


class Identity(Method):
    """R=1.0 no-op used to check that the surgery reproduces model.generate."""

    name = "identity"
    family = "control"

    def param(self):
        return 1.0

    def set_param(self, v):
        return self

    def param_bounds(self):
        return (1.0, 1.0)

    def compress(self, tokens, ctx=None):
        idx = torch.arange(tokens.n, device=tokens.feats.device)
        out = compress_by_selection(tokens, idx, {"method": self.name})
        return out


def rows(csv_path, qids=None):
    with open(csv_path, newline="", encoding="utf-8") as f:
        r = [x for x in csv.DictReader(f) if x["question_id"].strip()]
    return [x for x in r if not qids or x["question_id"] in qids]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--qids", nargs="*")
    ap.add_argument("--methods", nargs="*")
    ap.add_argument("--max-new-tokens", type=int, default=128)
    args = ap.parse_args()

    data = rows(os.environ["EGOBLIND_ANN"] + "/test.csv", args.qids or None)[:2]
    cache = os.environ["EGOBLIND_FRAMES"]
    vids = os.environ["EGOBLIND_TEST_VIDEOS"]

    print("== frames ==", flush=True)
    t0 = time.time()
    for r in data:
        if not Path(cache, r["question_id"], "meta.json").exists():
            extract_video(str(Path(vids) / f"{int(r['video_name']):05d}.mp4"),
                          {r["question_id"]: times_for(float(r["start-time/s"]))}, cache)
        print("  ", r["question_id"], len(times_for(float(r["start-time/s"]))), "frames",
              f"{time.time()-t0:.1f}s", flush=True)

    model = Backbone(os.environ["BACKBONE_MODEL"])
    r = data[0]
    frames = load_frames(cache, r["question_id"])
    print(f"== N per frame / equivalence on {r['question_id']} ==", flush=True)
    dense = model.run(frames, r["question"], None, max_new_tokens=args.max_new_tokens)
    ident = model.run(frames, r["question"], Identity(), max_new_tokens=args.max_new_tokens)
    t = ident["timing"]
    print(f"  dense  {dense['timing'].e2e_ms:7.0f} ms  {dense['text'][:90]!r}", flush=True)
    print(f"  ident  {t.e2e_ms:7.0f} ms  enc {t.t_encode_ms:.0f} cmp {t.t_compress_ms:.0f} "
          f"pre {t.t_prefill_ms:.0f}  N={t.n_in} K={t.n_out} groups={t.n_frames}", flush=True)
    print(f"  MATCH = {dense['text'].strip() == ident['text'].strip()}", flush=True)

    factories = {
        "pruemerge": lambda: PruMerge(adaptive=False, ratio=0.5),
        "scissor": lambda: Scissor(tau=0.95),
        "eadaprune": lambda: make_eadaprune(0.98),
        "twostage": lambda: make_twostage(2.0),
        "vidcom2": lambda: make_vidcom2_static(0.5),
        "vista": lambda: Vista(0.5),
    }
    todo = args.methods or list(factories)
    print("== methods (1 sample each) ==", flush=True)
    for name in todo:
        m = factories[name]()
        try:
            out = model.run(frames, r["question"], m, max_new_tokens=args.max_new_tokens)
        except Exception as e:                                   # noqa: BLE001
            print(f"  {name:10s} FAIL {type(e).__name__}: {str(e)[:120]}", flush=True)
            continue
        tt = out["timing"]
        print(f"  {name:10s} R={tt.n_out/max(1,tt.n_in):.3f} N={tt.n_in} K={tt.n_out} "
              f"e2e={tt.e2e_ms:6.0f}ms cmp={tt.t_compress_ms:5.0f} "
              f"pre={tt.t_prefill_ms:5.0f} mem={tt.peak_mem_gb:.1f}G {out['text'][:60]!r}",
              flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
