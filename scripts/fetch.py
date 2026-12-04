#!/usr/bin/env python3
"""Idempotent fetcher driven by resource_manifest.json.

Supported kinds
---------------
hf_model      download a pinned HF snapshot (git-less: plain HTTPS per file, resumable)
git_repo      clone/fetch a repo at a pinned commit (shallow, single branch)
gdrive_files  resumable Google-Drive downloads (see scripts/fetch_gdrive.py)
local_asset   already on disk: only existence is asserted

Every run appends evidence to logs/fetch/<id>.log. Re-running is safe: files that
already match the expected size are skipped, so an interrupted fetch resumes.

    python3 scripts/fetch.py --dry-run          # plan only
    python3 scripts/fetch.py                    # do everything missing
    python3 scripts/fetch.py --only vidcom2-qwen
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
LOG_DIR = PROJECT / "logs" / "fetch"


def load_manifest() -> dict:
    with open(PROJECT / "resource_manifest.json") as f:
        return json.load(f)


def roots(m: dict) -> dict:
    r = dict(m["layout"]["shared_roots"])
    r["project_root"] = m["layout"]["project_root"]
    return r


def dest_of(m: dict, res: dict) -> Path:
    d = res["dest"]
    base = roots(m)[d["root"]] if d["root"] in roots(m) else Path(d["root"])
    return Path(base) / d["path"]


def human(n: float) -> str:
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or unit == "TB":
            return f"{n:.1f}{unit}"
        n /= 1024


class Log:
    def __init__(self, rid: str):
        LOG_DIR.mkdir(parents=True, exist_ok=True)
        self.path = LOG_DIR / f"{rid}.log"
        self.f = open(self.path, "a")

    def __call__(self, msg: str) -> None:
        line = f"[{time.strftime('%H:%M:%S')}] {msg}"
        print(line, flush=True)
        self.f.write(line + "\n")
        self.f.flush()

    def close(self) -> None:
        self.f.close()


def hf_get(repo: str, rev: str, name: str, target: Path, expect: int, log: Log,
           repo_type: str = "model") -> None:
    """Plain HTTPS download with Range resume; no huggingface_hub dependency."""
    if target.exists() and expect and target.stat().st_size == expect:
        log(f"skip {name} ({human(expect)})")
        return
    target.parent.mkdir(parents=True, exist_ok=True)
    prefix = "datasets/" if repo_type == "dataset" else ""
    url = f"https://huggingface.co/{prefix}{repo}/resolve/{rev}/{name}"
    have = target.stat().st_size if target.exists() else 0
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"})
            with urllib.request.urlopen(req, timeout=120) as r, open(target, "ab") as f:
                while True:
                    chunk = r.read(1 << 23)
                    if not chunk:
                        break
                    f.write(chunk)
                    have += len(chunk)
            if expect and have >= expect:
                log(f"ok {name} ({human(have)})")
                return
            if not expect and have > 0:
                log(f"ok {name} ({human(have)}, size unverified)")
                return
            log(f"short {name} {have}/{expect}, retry")
        except Exception as e:  # noqa: BLE001
            log(f"error {name}: {type(e).__name__} {e} (attempt {attempt})")
            time.sleep(3 + 3 * attempt)
        have = target.stat().st_size if target.exists() else 0
    raise SystemExit(f"failed to fetch {repo}/{name}")


def do_hf_model(m: dict, res: dict, log: Log) -> None:
    src, dest = res["source"], dest_of(m, res)
    dest.mkdir(parents=True, exist_ok=True)
    log(f"hf_model {src['repo']} @ {src['revision'][:12]} -> {dest}")
    for f in src["files"]:
        hf_get(src["repo"], src["revision"], f["path"], dest / f["path"], f["size"], log,
               repo_type="dataset" if res["kind"] == "hf_dataset" else "model")


def do_git_repo(m: dict, res: dict, log: Log) -> None:
    src, dest = res["source"], dest_of(m, res)
    if not (dest / ".git").exists():
        dest.parent.mkdir(parents=True, exist_ok=True)
        cmd = ["git", "clone", "--filter=blob:none"]
        if src.get("branch"):
            cmd += ["--branch", src["branch"], "--single-branch"]
        cmd += [src["url"], str(dest)]
        log(" ".join(cmd))
        subprocess.run(cmd, check=True)
    log("fetch pinned commit")
    subprocess.run(["git", "-C", str(dest), "fetch", "--depth", "50", "origin", src["revision"]],
                   check=False)
    subprocess.run(["git", "-C", str(dest), "checkout", "--quiet", src["revision"]], check=True)
    log("checked out " + subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"],
                                        capture_output=True, text=True).stdout.strip())


def do_gdrive_files(m: dict, res: dict, log: Log) -> None:
    dest = dest_of(m, res)
    dest.mkdir(parents=True, exist_ok=True)
    for f in res["source"]["files"]:
        target = dest / f["name"]
        if target.exists() and abs(target.stat().st_size - f["size"]) <= 1024:
            log(f"skip {f['name']} ({human(f['size'])})")
            continue
        log(f"gdrive {f['name']} ({human(f['size'])}) id={f['id']}")
        subprocess.run([sys.executable, str(PROJECT / "scripts" / "fetch_gdrive.py"),
                        f["id"], str(target)], check=True)


def do_local_asset(m: dict, res: dict, log: Log) -> None:
    dest = dest_of(m, res)
    if not dest.exists():
        raise SystemExit(f"[{res['id']}] local_asset 不存在: {dest}")
    log(f"local_asset ok {dest}")


HANDLERS = {
    "hf_model": do_hf_model,
    "hf_dataset": do_hf_model,
    "git_repo": do_git_repo,
    "gdrive_files": do_gdrive_files,
    "local_asset": do_local_asset,
}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    m = load_manifest()
    todo = [r for r in m["resources"] if not args.only or r["id"] in set(args.only)]
    if not todo:
        print("nothing matched")
        return 1
    for res in todo:
        rid, kind = res["id"], res["kind"]
        if kind not in HANDLERS:
            print(f"[{rid}] unknown kind {kind}")
            continue
        dest = dest_of(m, res)
        if args.dry_run:
            nbytes = res.get("size_bytes", 0)
            print(f"{rid:16s} {kind:13s} {human(nbytes):>9s}  -> {dest}")
            continue
        log = Log(rid)
        try:
            HANDLERS[kind](m, res, log)
        finally:
            log.close()
    return 0


if __name__ == "__main__":
    sys.exit(main())