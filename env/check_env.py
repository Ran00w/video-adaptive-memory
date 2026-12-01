#!/usr/bin/env python3
"""环境核对：期望 vs 实际，输出指纹与差异分级。只读，不改环境。"""

import argparse
import hashlib
import json
import os
import platform
import socket
import subprocess
import sys
from datetime import datetime
from pathlib import Path

NL = chr(10)
CORE = ("python", "cuda", "torch", "driver")
DEFAULT_PROBE = ["transformers", "accelerate", "flash_attn", "vllm", "deepspeed",
                 "bitsandbytes", "sentencepiece", "datasets", "peft", "timm", "av", "decord"]


def sh(cmd, timeout=20):
    try:
        p = subprocess.run([str(c) for c in cmd], text=True, stdout=subprocess.PIPE,
                           stderr=subprocess.STDOUT, timeout=timeout)
        return p.returncode, (p.stdout or "").strip()
    except FileNotFoundError:
        return 127, ""
    except subprocess.TimeoutExpired:
        return 124, ""


def vt(s):
    out = []
    for part in str(s).replace("-", ".").replace("+", ".").split("."):
        if part.isdigit():
            out.append(int(part))
        else:
            break
    return tuple(out)


def pkg_version(name):
    try:
        from importlib.metadata import version
        return version(name)
    except Exception:
        return None


def find_project(arg):
    if arg:
        return Path(arg).expanduser().resolve()
    p = Path.cwd().resolve()
    for cand in [p] + list(p.parents):
        if (cand / "resource_manifest.json").exists():
            return cand
    return p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", default="")
    ap.add_argument("--json", action="store_true", help="把指纹打到标准输出")
    args = ap.parse_args()

    project = find_project(args.project)
    mpath = project / "resource_manifest.json"
    env_spec = {}
    if mpath.exists():
        try:
            env_spec = (json.loads(mpath.read_text(encoding="utf-8")) or {}).get("environment", {}) or {}
        except Exception:
            env_spec = {}

    actual = {
        "host": socket.gethostname(),
        "python": platform.python_version(),
        "image_tag": os.environ.get("IMAGE_TAG") or os.environ.get("IMAGE_NAME") or "",
        "torch": None, "cuda": None, "gpu": [],
        "driver": None, "packages": {},
    }

    ok = False
    try:
        import torch
        actual["torch"] = torch.__version__
        actual["cuda"] = torch.version.cuda
        ok = True
        if torch.cuda.is_available():
            for i in range(torch.cuda.device_count()):
                p = torch.cuda.get_device_properties(i)
                actual["gpu"].append({"name": p.name, "memory_gb": round(p.total_memory / 1e9, 1)})
    except Exception as e:
        actual["torch_error"] = str(e)[:200]

    rc, out = sh(["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"])
    if rc == 0 and out:
        actual["driver"] = out.splitlines()[0].strip()

    if not actual["gpu"]:
        rc, out = sh(["nvidia-smi", "--query-gpu=name,memory.total", "--format=csv,noheader"])
        if rc == 0 and out:
            actual["gpu"] = [{"name": out.splitlines()[0], "memory_gb": None}]

    probe = env_spec.get("probe_packages") or DEFAULT_PROBE
    for name in probe:
        v = pkg_version(name)
        if v:
            actual["packages"][name] = v

    rc, freeze = sh([sys.executable, "-m", "pip", "freeze"], timeout=120)
    actual["pip_freeze_sha256"] = hashlib.sha256(freeze.encode()).hexdigest()[:16] if rc == 0 else None

    rows = []

    def row(level, item, want, got, note=""):
        rows.append({"level": level, "item": item, "expected": want, "actual": got, "note": note})

    if not env_spec:
        row("WARN", "environment", "已填写", "空", "manifest.environment 没填，无法核对镜像与版本")

    if not actual["torch"]:
        row("CORE", "torch", env_spec.get("torch") or "任意版本", "未安装", "没有 torch 就跑不了，确认镜像是否正确")
    if not actual["gpu"]:
        row("CORE", "gpu", env_spec.get("gpu_model") or "任意 GPU", "不可见", "nvidia-smi 无输出，检查驱动或实例")

    pwant = env_spec.get("python")
    if pwant:
        a, b = vt(pwant), vt(actual["python"])
        if a[:2] != b[:2]:
            row("CORE", "python", pwant, actual["python"], "大版本不同，按策略不硬改")
        else:
            row("OK", "python", pwant, actual["python"])

    cwant = env_spec.get("cuda")
    if cwant:
        a, b = vt(cwant), vt(actual["cuda"] or "0")
        if not actual["cuda"]:
            row("CORE", "cuda", cwant, "不可用", "torch 没编 CUDA 或没装 GPU")
        elif a[:2] != b[:2]:
            row("CORE", "cuda", cwant, actual["cuda"], "CUDA 大版本不同，重装代价高")
        else:
            row("OK", "cuda", cwant, actual["cuda"])

    twant = env_spec.get("torch")
    if twant and actual["torch"]:
        a, b = vt(twant), vt(actual["torch"] or "0")
        if b[:2] < a[:2]:
            row("CORE", "torch", twant, actual["torch"], "实际更低，不升级（会连带 CUDA）")
        elif b[:2] > a[:2]:
            row("NEWER", "torch", twant, actual["torch"], "比预期新，通常可用，留意扩展库 ABI")
        else:
            row("OK", "torch", twant, actual["torch"])

    dwant = env_spec.get("driver_min")
    if dwant:
        a, b = vt(dwant), vt(actual["driver"] or "0")
        if not actual["driver"]:
            row("CORE", "driver", dwant + "+", "未知", "nvidia-smi 不可用")
        elif b < a:
            row("CORE", "driver", dwant + "+", actual["driver"], "驱动过低，换实例")
        else:
            row("OK", "driver", dwant + "+", actual["driver"])

    for name in probe:
        v = actual["packages"].get(name)
        if v is None:
            row("MISSING", name, "任意版本", "未安装", "缺小库，可装")
        else:
            row("OK", name, "任意版本", v)

    gwant = env_spec.get("gpu_model")
    if gwant:
        names = [g.get("name", "") for g in actual["gpu"]]
        hit = [n for n in names if gwant.lower().split()[0] in n.lower()]
        if not names:
            row("CORE", "gpu", gwant, "无可见 GPU", "")
        elif hit:
            row("OK", "gpu", gwant, ", ".join(names))
        else:
            row("WARN", "gpu", gwant, ", ".join(names), "型号不同，显存与算子可能受影响")

    core = [r for r in rows if r["level"] == "CORE"]
    missing = [r for r in rows if r["level"] == "MISSING"]
    if core:
        verdict = "STOP"
        advice = "底层不兼容。按策略不硬改环境：换镜像/换实例，或换方案。把这张表发给用户或写进 COORDINATION。"
    elif missing:
        verdict = "PATCH"
        advice = "底层可用。缺的小库直接装（不锁版本），装完把包名和版本补进 docs/RUNS.md。"
    else:
        verdict = "OK"
        advice = "环境匹配，可以开跑。"

    actual["expected"] = env_spec
    actual["checks"] = rows
    actual["verdict"] = verdict
    actual["checked_at"] = datetime.now().strftime("%Y-%m-%dT%H:%M:%S")

    ev = project / "docs" / "evidence"
    ev.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    fp = ev / ("env-" + stamp + ".json")
    fp.write_text(json.dumps(actual, ensure_ascii=False, indent=2) + NL, encoding="utf-8")

    print("镜像 tag : " + (actual["image_tag"] or "未知（平台未注入环境变量，用你申请时填的地址）"))
    print("python   : " + actual["python"])
    print("torch    : " + str(actual["torch"]) + "  cuda " + str(actual["cuda"]))
    print("driver   : " + str(actual["driver"]))
    print("gpu      : " + (", ".join(g["name"] + (" " + str(g["memory_gb"]) + "GB" if g["memory_gb"] else "") for g in actual["gpu"]) or "无"))
    print("")
    for r in rows:
        if r["level"] != "OK":
            print("%-7s %-14s 期望 %-12s 实际 %-12s %s" % (r["level"], r["item"], r["expected"], r["actual"], r["note"]))
    print("")
    print("结论: " + verdict + " · " + advice)
    print("指纹: " + str(fp))
    if args.json:
        print(json.dumps(actual, ensure_ascii=False))
    return 2 if core else 0


if __name__ == "__main__":
    sys.exit(main())
