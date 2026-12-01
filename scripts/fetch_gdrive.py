#!/usr/bin/env python3
"""Resumable Google-Drive downloader for the EgoBlind test shards.

Why this exists instead of plain curl/gdown:

1. The shards are multi-GB, so Drive inserts an HTML confirm page.
2. An *open-ended* ranged request ("Range: bytes=N-") is answered with an HTML
   "Google Drive - Quota exceeded" page, while a *bounded* range is served with
   HTTP 206. The quota kicks in intermittently, so this walks the file in small
   bounded chunks with randomised pacing and long backoff, and refuses to treat
   HTML as data. Interruption resumes at the last full chunk.

Usage:
    python3 scripts/fetch_gdrive.py <file_id> <output_path> [expected_bytes]
"""
import os
import random
import re
import sys
import time
import urllib.request

UA = {"User-Agent": "Mozilla/5.0"}
BASE = "https://drive.usercontent.google.com/download"
CHUNK = 8 << 20           # 8 MiB per request: small enough to dodge the quota page
MAX_RETRY = 40


def signed_url(file_id: str) -> str:
    try:
        req = urllib.request.Request(f"{BASE}?id={file_id}&export=download", headers=UA)
        page = urllib.request.urlopen(req, timeout=60).read().decode("utf-8", "ignore")
        m = re.search(r'name="uuid" value="([^"]+)"', page)
        if m:
            return f"{BASE}?id={file_id}&export=download&confirm=t&uuid={m.group(1)}"
    except Exception:
        pass
    return f"{BASE}?id={file_id}&export=download&confirm=t"


def fetch(file_id: str, out: str, expected: int = 0) -> int:
    have = os.path.getsize(out) if os.path.exists(out) else 0
    url = signed_url(file_id)
    fails = 0
    t_start = time.time()
    while True:
        if expected and have >= expected:
            print(f"[gdrive] DONE {have} bytes in {time.time()-t_start:.0f}s", flush=True)
            return 0
        end = have + CHUNK - 1
        if expected:
            end = min(end, expected - 1)
        try:
            req = urllib.request.Request(url, headers={**UA, "Range": f"bytes={have}-{end}"})
            with urllib.request.urlopen(req, timeout=180) as r:
                ctype = (r.headers.get("Content-Type") or "").lower()
                cr = r.headers.get("Content-Range") or ""
                if "text/html" in ctype:
                    raise RuntimeError("html page instead of data")
                if not expected:
                    m = re.search(r"/(\d+)$", cr)
                    expected = int(m.group(1)) if m else 0
                    print(f"[gdrive] total {expected}", flush=True)
                data = r.read()
            want = end - have + 1
            if len(data) != want:
                raise RuntimeError(f"short chunk {len(data)} != {want}")
            with open(out, "ab") as f:
                f.write(data)
            have += len(data)
            fails = 0
            if have % (256 << 20) < CHUNK:
                el = time.time() - t_start
                rate = (have / 1e6) / max(el, 1e-6)
                print(f"[gdrive] {have/1e9:.2f}/{expected/1e9:.2f} GB  {rate:.1f} MB/s", flush=True)
            time.sleep(random.uniform(0.05, 0.25))
        except Exception as e:  # noqa: BLE001
            fails += 1
            print(f"[gdrive] err {type(e).__name__}: {e} (fail {fails}/{MAX_RETRY})", flush=True)
            if fails >= MAX_RETRY:
                print("[gdrive] GAVE UP", flush=True)
                return 1
            time.sleep(min(120, 5 * fails) + random.uniform(0, 3))
            url = signed_url(file_id)
            have = os.path.getsize(out) if os.path.exists(out) else 0


if __name__ == "__main__":
    fid, outp = sys.argv[1], sys.argv[2]
    exp = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    sys.exit(fetch(fid, outp, exp))
