#!/usr/bin/env python3
"""Poll Google Drive until a file stops returning the quota page, then download it.

Drive answers a shared file with an HTML "Quota exceeded" page for hours at a
time, then starts serving 206 again without warning. This watcher probes one
8 MiB range every POLL seconds and only then hands over to fetch_gdrive.py, so
it does not burn retries on a file that is simply unavailable.

    python3 scripts/watch_gdrive.py <file_id> <output_path> <expected_bytes> [poll_s]
"""
import os
import sys
import time
import urllib.request

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from fetch_gdrive import BASE, UA, fetch  # noqa: E402


def available(file_id: str) -> bool:
    url = f"{BASE}?id={file_id}&export=download&confirm=t"
    req = urllib.request.Request(url, headers={**UA, "Range": "bytes=0-1048575"})
    try:
        with urllib.request.urlopen(req, timeout=45) as r:
            ctype = (r.headers.get("Content-Type") or "").lower()
            if "text/html" in ctype:
                return False
            return r.read(16)[:2] == b"PK"
    except Exception:
        return False


def main() -> int:
    fid, out = sys.argv[1], sys.argv[2]
    size = int(sys.argv[3]) if len(sys.argv) > 3 else 0
    poll = int(sys.argv[4]) if len(sys.argv) > 4 else 600
    round_no = 0
    while True:
        round_no += 1
        if os.path.exists(out) and size and os.path.getsize(out) >= size:
            print(f"[watch] already complete {out}", flush=True)
            return 0
        if available(fid):
            print(f"[watch] round {round_no}: Drive is serving data, downloading", flush=True)
            rc = fetch(fid, out, size)
            if rc == 0:
                return 0
            print("[watch] download failed mid-way, will retry", flush=True)
        else:
            print(f"[watch] round {round_no}: still quota page, sleep {poll}s", flush=True)
        time.sleep(poll)


if __name__ == "__main__":
    sys.exit(main())
