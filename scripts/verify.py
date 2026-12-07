#!/usr/bin/env python3
"""Verify every resource in resource_manifest.json and write logs/verify_report.md.

Levels
------
L0  path exists                 L1  file count / total bytes match
L2  version anchor matches      L3  content integrity (sha256, zip integrity, id coverage)
L4  actually usable              -> scripts/selfcheck_gpu.py (GPU box only)

    python3 scripts/verify.py            # L0-L3, fast (no big hashing)
    python3 scripts/verify.py --deep     # + sha256 of model weights (slow, once)
    python3 scripts/verify.py --strict   # exit 1 on any FAIL (delivery gate)
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent
REPORT = PROJECT / "logs" / "verify_report.md"
BIG = 1 << 30


def human(n: float) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return f"{n:.1f}{u}"
        n /= 1024


class Report:
    def __init__(self) -> None:
        self.rows: list[tuple[str, str, str]] = []

    def add(self, level: str, rid: str, msg: str) -> None:
        self.rows.append((level, rid, msg))
        print(f"{level:5s} {rid:16s} {msg}", flush=True)

    def ok(self, rid: str, msg: str) -> None:
        self.add("OK", rid, msg)

    def warn(self, rid: str, msg: str) -> None:
        self.add("WARN", rid, msg)

    def fail(self, rid: str, msg: str) -> None:
        self.add("FAIL", rid, msg)

    def count(self, level: str) -> int:
        return sum(1 for r in self.rows if r[0] == level)


def load() -> dict:
    with open(PROJECT / "resource_manifest.json") as f:
        return json.load(f)


def roots(m: dict) -> dict:
    r = dict(m["layout"]["shared_roots"])
    r["project_root"] = m["layout"]["project_root"]
    # GPU 端挂载前缀不同：manifest 记的是备料机路径，按 $SHARED_ROOT 重映射
    env_root = os.environ.get("SHARED_ROOT")
    old = m["layout"]["shared_roots"]["shared_root"]
    if env_root and env_root != old:
        r = {k: v.replace(old, env_root) for k, v in r.items()}
    return r


def dest_of(m: dict, res: dict) -> Path:
    d = res["dest"]
    base = Path(roots(m)[d["root"]]) if d["root"] in roots(m) else Path(d["root"])
    return base / d["path"]


def sha256_file(p: Path, limit: int | None = None) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        left = limit
        while True:
            chunk = f.read(1 << 23)
            if not chunk:
                break
            if left is not None:
                chunk = chunk[:left]
                left -= len(chunk)
            h.update(chunk)
            if left == 0:
                break
    return h.hexdigest()


def check_hf_model(res, dest: Path, rep: Report, deep: bool) -> None:
    rid = res["id"]
    src = res["source"]
    missing, bad_size = [], []
    for f in src["files"]:
        p = dest / f["path"]
        if not p.exists():
            missing.append(f["path"])
        elif f.get("size") and p.stat().st_size != f["size"]:
            bad_size.append(f"{f['path']} {p.stat().st_size}!={f['size']}")
    if missing:
        return rep.fail(rid, f"缺 {len(missing)} 个文件: {missing[:3]}")
    if bad_size:
        return rep.fail(rid, f"大小不符: {bad_size[:3]}")
    rep.ok(rid, f"{len(src['files'])} 个文件齐全，大小一致")
    if deep:
        for f in src["files"]:
            if f.get("sha256"):
                got = sha256_file(dest / f["path"])
                if got != f["sha256"]:
                    return rep.fail(rid, f"sha256 不符 {f['path']}: {got[:12]}")
        rep.ok(rid, "sha256 全部一致 (L3)")


def check_git(res, dest: Path, rep: Report) -> None:
    rid = res["id"]
    if not (dest / ".git").exists():
        return rep.fail(rid, f"不是 git 仓库: {dest}")
    head = subprocess.run(["git", "-C", str(dest), "rev-parse", "HEAD"],
                          capture_output=True, text=True).stdout.strip()
    pin = res["source"]["revision"]
    if head != pin:
        return rep.fail(rid, f"HEAD {head[:12]} != pin {pin[:12]}")
    rep.ok(rid, f"HEAD == {pin[:12]}")
    dirty = subprocess.run(["git", "-C", str(dest), "status", "--porcelain"],
                           capture_output=True, text=True).stdout.strip()
    if dirty:
        rep.warn(rid, f"工作区有 {len(dirty.splitlines())} 处未提交改动（参考实现应保持只读）")
    else:
        rep.ok(rid, "工作区干净")


def check_local(res, dest: Path, rep: Report, deep: bool) -> None:
    rid = res["id"]
    v = res.get("verify", {})
    if not dest.exists():
        return rep.fail(rid, f"不存在: {dest}")
    files = [f for f in dest.rglob("*") if f.is_file()]
    total = sum(f.stat().st_size for f in files)
    if not files:
        return rep.fail(rid, f"目录为空: {dest}")
    rep.ok(rid, f"{len(files)} 个文件，{human(total)}")
    glob = v.get("count_glob")
    if glob:
        n = len(list(dest.rglob(glob)))
        want = v.get("count")
        if want is not None and n != want:
            return rep.fail(rid, f"{glob} 数量 {n} != {want}")
        rep.ok(rid, f"{glob} 数量 {n}")
    want_bytes = v.get("expect_bytes")
    if want_bytes:
        if abs(total - want_bytes) > want_bytes * 0.02:
            rep.warn(rid, f"总字节 {human(total)} 与预期 {human(want_bytes)} 差 >2%")
        else:
            rep.ok(rid, f"总字节与预期一致 ({human(want_bytes)})")
    for name, digest in (v.get("sha256") or {}).items():
        p = dest / name
        if not p.exists():
            return rep.fail(rid, f"缺少 {name}")
        if sha256_file(p) != digest:
            return rep.fail(rid, f"{name} sha256 不符")
        rep.ok(rid, f"{name} sha256 一致")


def check_gdrive(res, dest: Path, rep: Report) -> None:
    rid = res["id"]
    total_mp4 = 0
    partial = (res.get("status") or {}).get("state") == "partial"
    for f in res["source"]["files"]:
        p = dest / f["name"]
        if not p.exists():
            (rep.warn if partial else rep.fail)(rid, f"缺 {f['name']}" + ("（partial，已确认跳过）" if partial else ""))
            continue
        size = p.stat().st_size
        if abs(size - f["size"]) > max(4096, f["size"] * 0.001):
            (rep.warn if partial else rep.fail)(
                rid, f"{f['name']} 大小 {human(size)} != {human(f['size'])}" + ("（partial）" if partial else ""))
            continue
        try:
            z = zipfile.ZipFile(p)
            names = [n for n in z.namelist() if n.endswith(".mp4") and "__MACOSX" not in n]
            total_mp4 += len(names)
            rep.ok(rid, f"{f['name']} 完整，{len(names)} 个 mp4")
        except Exception as e:  # noqa: BLE001
            rep.fail(rid, f"{f['name']} 不是有效 zip: {e}")
    v = res.get("verify") or {}
    want = v.get("expect_mp4")
    # 分卷之外还可能有人工下载后 ingest 的视频（例如用户从浏览器下的 split_7）
    total_mp4 += int(v.get("ingested_mp4_elsewhere", 0))
    partial = (res.get("status") or {}).get("state") == "partial"
    if want is not None and total_mp4 == want:
        rep.ok(rid, f"mp4 总数 == {want}")
    elif partial and want is not None:
        rep.warn(rid, f"部分可用：{total_mp4}/{want} 个 mp4（缺的分卷待补）")
    elif want is not None:
        rep.fail(rid, f"mp4 总数 {total_mp4} != {want}")


def scan_docs(rep: Report) -> None:
    rid = "_docs"
    required = ["START_HERE.md", "BRIEF.md", "ENVIRONMENT.md", "RESOURCES.md", "SYNC.md",
                "env.sh", "resource_manifest.json", "env/check_env.py",
                "docs/PROTOCOL.md", "docs/DATA_DICTIONARY.md",
                "docs/EXPERIMENT_NOTES.md", "docs/COORDINATION.md"]
    missing = [d for d in required if not (PROJECT / d).exists()]
    if missing:
        rep.fail(rid, f"缺文档: {missing}")
    else:
        rep.ok(rid, "交付文档齐全")
    over = []
    for name, cap in (("START_HERE.md", 90), ("BRIEF.md", 140), ("SYNC.md", 70)):
        f = PROJECT / name
        if f.exists():
            n = len(f.read_text(errors="ignore").splitlines())
            if n > cap:
                over.append(f"{name} {n} 行 (建议 <= {cap})")
    if over:
        rep.warn(rid, "入口文档偏长: " + "; ".join(over))
    else:
        rep.ok(rid, "入口文档体量合适")

    hits = []
    skip = {"resource_manifest.json", "logs", "third_party", "work", ".git", "refs"}
    for p in PROJECT.rglob("*"):
        rel = p.relative_to(PROJECT).as_posix()
        if p.is_dir() or any(rel.startswith(s) for s in skip):
            continue
        if p.suffix not in {".md", ".sh", ".json", ".yaml", ".yml", ".txt"}:
            continue
        try:
            text = p.read_text(errors="ignore")
        except Exception:  # noqa: BLE001
            continue
        for pat in ("{{", "TODO(", "TODO:", "FIXME"):
            if pat in text:
                hits.append(f"{rel}:{pat}")
    if hits:
        rep.warn(rid, f"占位符残留 {len(hits)}: {hits[:4]}")
    else:
        rep.ok(rid, "无占位符残留")


def scan_secrets(rep: Report) -> None:
    rid = "_secrets"
    pat = re.compile(r"(sk-[A-Za-z0-9]{16,}|hf_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{20,}|AKIA[0-9A-Z]{12,})")
    hits = []
    for p in PROJECT.rglob("*"):
        rel = p.relative_to(PROJECT).as_posix()
        if p.is_dir() or rel.startswith(("third_party", "logs", "work", ".git")):
            continue
        if p.suffix not in {".md", ".py", ".sh", ".json", ".txt", ".yaml", ".yml"}:
            continue
        try:
            text = p.read_text(errors="ignore")
        except Exception:  # noqa: BLE001
            continue
        for m in pat.finditer(text):
            hits.append(f"{rel}:{m.group(0)[:6]}***")
    if hits:
        rep.fail(rid, f"疑似明文密钥: {hits[:4]}")
    else:
        rep.ok(rid, "未见明文密钥")


def scan_paths(rep: Report, m: dict) -> None:
    rid = "_paths"
    allowed = {"env.sh", "resource_manifest.json"}
    hits = []
    for p in PROJECT.rglob("*.md"):
        rel = p.relative_to(PROJECT).as_posix()
        if rel.startswith(("third_party", "logs", "work", "docs/evidence")):
            continue
        if rel in allowed:
            continue
        for line in p.read_text(errors="ignore").splitlines():
            if "/apdcephfs/" in line and "$" not in line:
                hits.append(f"{rel}: {line.strip()[:80]}")
    if hits:
        rep.warn(rid, f"文档里出现硬编码绝对路径 {len(hits)} 处（应改为 $变量）: {hits[:3]}")
    else:
        rep.ok(rid, "文档路径已变量化")


def env_report(rep: Report, m: dict) -> None:
    rid = "_env"
    env = m.get("environment") or {}
    if not env:
        return rep.warn(rid, "manifest.environment 为空，GPU 端 check_env 无法核对")
    missing = [k for k in ("python", "cuda", "torch") if not env.get(k)]
    if missing:
        rep.warn(rid, "environment 缺字段: " + ", ".join(missing) + "（UNKNOWN 也要写清怎么确认）")
    else:
        rep.ok(rid, f"environment 已填: python {env.get('python')} cuda {env.get('cuda')} torch {env.get('torch')}")
    if env.get("image"):
        rep.ok(rid, "image = " + str(env["image"]))
    if not (PROJECT / "env" / "check_env.py").exists():
        rep.fail(rid, "缺 env/check_env.py")


def disk_report(rep: Report, m: dict) -> None:
    rid = "_disk"
    root = Path(roots(m)["shared_root"])
    du = shutil.disk_usage(root)
    rep.ok(rid, f"{root} 总 {human(du.total)} 可用 {human(du.free)}")
    planned = (m.get("budget") or {}).get("planned_bytes")
    if planned and du.free < planned:
        rep.fail(rid, "可用空间小于计划占用")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--deep", action="store_true")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--only", nargs="*")
    args = ap.parse_args()
    m = load()
    rep = Report()
    for res in m["resources"]:
        if args.only and res["id"] not in set(args.only):
            continue
        rid, dest = res["id"], dest_of(m, res)
        if not dest.exists():
            # a resource declared required=false is an optional extra benchmark:
            # missing it must not fail the delivery gate (see manifest.required)
            if res.get("required") is False:
                rep.warn(rid, f"可选资源未落地: {dest} (required=false)")
            else:
                rep.fail(rid, f"路径不存在: {dest} (先跑 scripts/fetch.py)")
            continue
        kind = res["kind"]
        if kind in ("hf_model", "hf_dataset"):
            check_hf_model(res, dest, rep, args.deep)
        elif kind == "git_repo":
            check_git(res, dest, rep)
        elif kind == "local_asset":
            check_local(res, dest, rep, args.deep)
        elif kind == "gdrive_files":
            check_gdrive(res, dest, rep)
        else:
            rep.fail(rid, f"未知 kind {kind}")
    if not args.only:
        scan_docs(rep)
        scan_secrets(rep)
        scan_paths(rep, m)
        env_report(rep, m)
        disk_report(rep, m)
    REPORT.parent.mkdir(parents=True, exist_ok=True)
    with open(REPORT, "w") as f:
        f.write(f"# verify report — {time.strftime('%Y-%m-%d %H:%M:%S')}\n\n")
        f.write(f"deep={args.deep} strict={args.strict}\n\n")
        f.write("| 级别 | 资源 | 结论 |\n|---|---|---|\n")
        for lvl, rid, msg in rep.rows:
            f.write(f"| {lvl} | {rid} | {msg} |\n")
        f.write(f"\n合计: {rep.count('OK')} OK, {rep.count('WARN')} WARN, {rep.count('FAIL')} FAIL\n")
    print(f"\n{rep.count('OK')} OK  {rep.count('WARN')} WARN  {rep.count('FAIL')} FAIL -> {REPORT}")
    if args.strict and rep.count("FAIL"):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())