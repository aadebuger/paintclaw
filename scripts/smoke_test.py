"""One-shot smoke test against a running PaintClaw server.

Usage:
    python scripts/smoke_test.py                      # hit http://localhost:8787
    python scripts/smoke_test.py http://box:8787      # custom host
"""
from __future__ import annotations

import base64
import sys
import time
from pathlib import Path

import httpx

BASE = sys.argv[1] if len(sys.argv) > 1 else "http://localhost:8787"


def main() -> None:
    print(f"→ {BASE}/healthz")
    print(httpx.get(f"{BASE}/healthz", timeout=5).json())

    print(f"→ {BASE}/v1/models")
    print(httpx.get(f"{BASE}/v1/models", timeout=5).json())

    print(f"→ {BASE}/v1/images/generations")
    payload = {
        "model": "zimage-turbo",
        "prompt": (
            "a red panda reading a book on a rainy Shanghai balcony at night, "
            "neon reflections, cinematic"
        ),
        "n": 1,
        "size": "1024x1024",
        "seed": 42,
    }
    t0 = time.time()
    r = httpx.post(
        f"{BASE}/v1/images/generations", json=payload, timeout=300
    )
    r.raise_for_status()
    body = r.json()
    dt = time.time() - t0
    print(f"  provider={body['provider']}  latency={dt:.2f}s  images={len(body['data'])}")

    out = Path("smoke_out.png")
    out.write_bytes(base64.b64decode(body["data"][0]["b64_json"]))
    print(f"  wrote {out.resolve()}")


if __name__ == "__main__":
    main()
