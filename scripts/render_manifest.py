#!/usr/bin/env python3
"""Render RESOURCES.md (human-readable) from resource_manifest.json.

Never hand-edit RESOURCES.md: edit the manifest, then re-run this.
    python3 scripts/render_manifest.py
"""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path

PROJECT = Path(__file__).resolve().parent.parent


def human(n: float) -> str:
    for u in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024 or u == "TB":
            return f"{n:.1f}{u}"
        n /= 1024


def anchor(res: dict) -> str:
    s = res.get("source", {})
    kind = res["kind"]
    if kind == "hf_model":
        return "`" + s["repo"] + "` @ `" + s["revision"][:12] + "`"
    if kind == "git_repo":
        br = ""
        if s.get("branch"):
            br = " (branch `" + s["branch"] + "`)"
        return s["url"] + br + " @ `" + s["revision"][:12] + "`"
    if kind == "gdrive_files":
        return "Google Drive folder `" + s["folder_id"] + "`（" + str(len(s["files"])) + " 个分卷）"
    return res.get("anchor", "本机已有")


def main() -> int:
    m = json.loads((PROJECT / "resource_manifest.json").read_text())
    groups: dict[str, list[dict]] = defaultdict(list)
    for r in m["resources"]:
        groups[r.get("group", "其它")].append(r)
    total = sum(r.get("size_bytes", 0) for r in m["resources"])
    out = [
        "# RESOURCES — 资源清单（由 scripts/render_manifest.py 生成，勿手改）",
        "",
        "项目：" + m["project"]["title"] + "  ",
        "版本：v" + str(m["project"]["version"]) + "，更新于 " + m["project"]["updated_at"] + "  ",
        "资源数：" + str(len(m["resources"])) + "，合计约 " + human(total) + "  ",
        "唯一事实源：`resource_manifest.json`；校验证据：`logs/verify_report.md`",
        "",
    ]
    env = m.get("environment") or {}
    if env:
        out += ["## 环境（期望，GPU 端请用 env/check_env.py 核对实际）", "",
                "| 项 | 期望值 |", "|---|---|"]
        for k, label in (("image", "镜像"), ("gpu_model", "GPU"), ("python", "python"),
                         ("cuda", "cuda"), ("torch", "torch"), ("driver_min", "驱动下限"),
                         ("must_not_change", "不可变动")):
            v = env.get(k)
            if v:
                if isinstance(v, list):
                    v = ", ".join(v)
                out.append("| " + label + " | " + str(v) + " |")
        out.append("")

    for gname in sorted(groups):
        out += ["## " + gname, "",
                "| ID | 用途 | 来源与版本锚点 | 体积 | 落点 | 状态 |",
                "|---|---|---|---|---|---|"]
        for r in groups[gname]:
            st = (r.get("status") or {}).get("state", "unknown")
            out.append("| " + " | ".join([
                "`" + r["id"] + "`",
                r.get("role", ""),
                anchor(r),
                human(r.get("size_bytes", 0)),
                "`" + r["dest"]["root"] + "/" + r["dest"]["path"] + "`",
                st,
            ]) + " |")
        out.append("")
    opens = m.get("open_questions") or []
    if opens:
        out += ["## 未决问题", "", "| 问题 | 影响 | 谁能答 |", "|---|---|---|"]
        for q in opens:
            out.append("| " + str(q.get("q", "")) + " | " + str(q.get("impact", "")) + " | " + str(q.get("owner", "")) + " |")
        out.append("")

    out += ["## 自检命令", "",
            "``bash",
            "source env.sh",
            "python3 scripts/verify.py --strict        # L0-L3",
            "python3 scripts/verify.py --deep          # 含权重 sha256",
            "python3 scripts/selfcheck_gpu.py          # GPU 端 L4",
            "``", ""]
    (PROJECT / "RESOURCES.md").write_text("\n".join(out))
    print("wrote RESOURCES.md", str(len(m["resources"])) + " resources")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())