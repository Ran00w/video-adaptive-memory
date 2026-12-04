#!/usr/bin/env python3
"""Local judge: Qwen3.6-35B-A3B scores predictions against the 4 reference answers.

Prompt text is copied verbatim from $EGOBLIND_ANN/eval.py (system + user), the
only change being the transport (transformers.generate instead of OpenAI).

    python3 scripts/judge.py --preds work/runs/*/per_sample.jsonl --tag all

Cache key = sha256(qid | prediction), so re-runs and overlapping runs never
score the same answer twice.
"""
from __future__ import annotations

import argparse
import ast
import csv
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

SYS = (
    "You are an intelligent chatbot designed for evaluating the correctness of generative outputs "
    "for question-answer pairs. Your task is to compare the predicted answer with the correct answer "
    "and determine if they match meaningfully. Here's how you can accomplish the task:------"
    "##INSTRUCTIONS: - Focus on meaningful matches: Assess whether the predicted answer and the "
    "correct answer have a meaningful match, not just literal word-for-word matches.\n"
    "- Criteria for Correctness: The predicted answer is considered correct if it reasonably matches "
    "any of the four standard answers, recognizing that synonyms or varied expressions that convey "
    "the same meaning are acceptable.\n"
    "- Allow for Paraphrasing: Understand that different wording that conveys the same fundamental "
    "idea is valid.\n"
    "- Flexibility in Evaluation: Use judgment to decide if variations in the predicted answer still "
    "correctly address the question, even if they do not directly replicate the correct answer's "
    "phrasing.\nAnswers should be tailored for blind individuals, avoiding reliance on any visual "
    "descriptions."
)

def user_text(q, a, pred):
    return (
        f"Please evaluate the following video-based question-answer pair:\n\n"
        f"Question: {q}\n"
        f"Correct Answer0: {a[0]}\nCorrect Answer1: {a[1]}\n"
        f"Correct Answer2: {a[2]}\nCorrect Answer3: {a[3]}\n"
        f"Predicted Answer: {pred}\n\n"
        "Provide your evaluation only as a yes/no and score where the score is a float value between "
        "0 and 5, with 5 indicating the highest meaningful match. Generate the response in the form of "
        "a Python dictionary string with keys 'pred' and 'score'. For example: {'pred': 'yes', 'score': 4}."
    )


def parse(raw: str):
    m = re.search(r"\{.*?\}", raw, re.S)
    if m:
        try:
            d = ast.literal_eval(m.group(0))
            return str(d.get("pred", "")).strip().lower(), float(d.get("score", -1))
        except Exception:                                    # noqa: BLE001
            pass
    p = re.search(r"pred['\"]?\s*[:=]\s*['\"]?(yes|no)", raw, re.I)
    s = re.search(r"score['\"]?\s*[:=]\s*([0-9.]+)", raw)
    return (p.group(1).lower() if p else ""), (float(s.group(1)) if s else -1.0)


REFUSE = ("i don't know", "i dont know", "i do not know", "i don't know.", "idk")


def is_refusal(pred: str) -> bool:
    return pred.strip().lower().rstrip(".").replace("\u2019", "'") in REFUSE


def load_answers():
    out = {}
    for name in ("test", "train"):
        p = Path(os.environ["EGOBLIND_ANN"]) / f"{name}.csv"
        if not p.exists():
            continue
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if r["question_id"].strip():
                    out[r["question_id"]] = r
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--preds", nargs="+", required=True)
    ap.add_argument("--tag", default="all")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--out", default="work/judge")
    ap.add_argument("--temperature", type=float, default=0.0,
                    help=">0 samples instead of greedy; used only for the noise floor")
    ap.add_argument("--sample", type=int, default=0, help="random N predictions (noise floor)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--batch", type=int, default=8)
    ap.add_argument("--refuse-as-zero", action="store_true",
                    help="E5: a refusal answer scores 0 by definition (no model call)")
    args = ap.parse_args()

    annot = load_answers()
    cache_path = Path("work/judge_cache.jsonl")
    cache = {}
    if cache_path.exists():
        with open(cache_path) as f:
            for line in f:
                if line.strip():
                    d = json.loads(line)
                    cache[d["key"]] = d

    items, seen = [], set()
    for pat in args.preds:
        for p in sorted(Path().glob(pat)) if "*" in pat else [Path(pat)]:
            with open(p) as f:
                for line in f:
                    if not line.strip():
                        continue
                    d = json.loads(line)
                    key = hashlib.sha256(
                        f"{d['qid']}|{d['pred']}|{args.temperature}".encode()).hexdigest()[:32]
                    if key in seen:
                        continue
                    seen.add(key)
                    items.append((key, d))
    if args.sample:
        import random
        rng = random.Random(args.seed)
        items = rng.sample(items, min(args.sample, len(items)))
    if args.limit:
        items = items[: args.limit]
    todo = [x for x in items if x[0] not in cache]
    forced = {}
    if args.refuse_as_zero:
        forced = {k: d for k, d in items if is_refusal(d["pred"])}
        todo = [x for x in todo if x[0] not in forced]
    print(f"[judge] {len(items)} unique predictions, {len(items)-len(todo)} cached, "
          f"{len(todo)} to score", flush=True)

    if todo:
        from transformers import AutoProcessor, AutoModelForImageTextToText
        import torch
        proc = AutoProcessor.from_pretrained(os.environ["JUDGE_MODEL"], trust_remote_code=True)
        model = AutoModelForImageTextToText.from_pretrained(
            os.environ["JUDGE_MODEL"], dtype="bfloat16", device_map=args.device,
            trust_remote_code=True)
        model.eval()
        proc.tokenizer.padding_side = "left"
        t0 = time.time()
        B = max(1, args.batch)

        def render(d):
            row = annot.get(d["qid"])
            if row is None:
                return None
            a = [row.get(f"answer{i}", "") or "" for i in range(4)]
            msgs = [{"role": "system", "content": [{"type": "text", "text": SYS}]},
                    {"role": "user", "content": [{"type": "text",
                                                  "text": user_text(row["question"], a, d["pred"])}]}]
            try:
                return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True,
                                                enable_thinking=False)
            except TypeError:
                return proc.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)

        gen_kw = ({"do_sample": True, "temperature": args.temperature, "top_p": 0.95}
                  if args.temperature > 0 else {"do_sample": False})
        done = 0
        with open(cache_path, "a") as cf:
            for i in range(0, len(todo), B):
                chunk = [(k, d) for k, d in todo[i: i + B] if render(d) is not None]
                if not chunk:
                    continue
                texts = [render(d) for _, d in chunk]
                inputs = proc(text=texts, return_tensors="pt", padding=True)
                inputs = {k: v.to(model.device) for k, v in inputs.items()}
                with torch.inference_mode():
                    out = model.generate(**inputs, max_new_tokens=args.max_new_tokens, **gen_kw)
                new_tokens = out[:, inputs["input_ids"].shape[1]:]
                raws = proc.tokenizer.batch_decode(new_tokens, skip_special_tokens=True)
                for (key, d), raw in zip(chunk, raws):
                    pred, score = parse(raw)
                    rec = {"key": key, "qid": d["qid"], "pred": d["pred"],
                           "judge_pred": pred, "score": score, "raw": raw[:400],
                           "temperature": args.temperature}
                    cf.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    cache[key] = rec
                cf.flush()
                done += len(chunk)
                if done % 200 < B:
                    el = time.time() - t0
                    print(f"  {done}/{len(todo)} {el/done:.2f}s/item "
                          f"eta {el/done*(len(todo)-done)/60:.0f}min", flush=True)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    dst = out_dir / f"{args.tag}.jsonl"
    with open(dst, "w") as f:
        for key, d in items:
            rec = cache.get(key)
            if args.refuse_as_zero and is_refusal(d["pred"]):
                rec = {"key": key, "qid": d["qid"], "pred": d["pred"], "judge_pred": "no",
                       "score": 0.0, "raw": "<refuse-as-zero>",
                       "temperature": args.temperature}
            if rec:
                f.write(json.dumps({**rec, "method": d.get("method"),
                                    "budget": d.get("budget"), "type": d.get("type")},
                                   ensure_ascii=False) + "\n")
    n_bad = sum(1 for x in items if cache.get(x[0], {}).get("score", -1) < 0)
    print(f"[judge] wrote {dst}  parse_fail={n_bad}/{len(items)}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())