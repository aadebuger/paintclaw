#!/usr/bin/env python3
"""PaintClaw test client.

A small CLI that hits a running PaintClaw server and saves the generated
image(s) to disk. Useful for smoke-testing a remote server from your laptop.

Usage:
    # simplest
    python paintclaw_client.py "a red panda reading a book"

    # remote server + custom size/seed
    python paintclaw_client.py "cyberpunk shanghai at night" \\
        --url http://192.168.1.50:8787 \\
        --size 1280x768 --seed 42 --steps 9 --out shanghai.png

    # batch of 4 images
    python paintclaw_client.py "a cat astronaut" -n 4 --out cat.png

    # with API key (if server has PAINTCLAW_API_KEY set)
    python paintclaw_client.py "..." --api-key sk-xxx

    # list available models
    python paintclaw_client.py --list-models --url http://192.168.1.50:8787
"""
from __future__ import annotations

import argparse
import base64
import json
import sys
import time
from pathlib import Path

try:
    import httpx
except ImportError:
    sys.exit("pip install httpx  # required for this client")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="PaintClaw test client",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("prompt", nargs="?", help="text prompt")
    p.add_argument("--url", default="http://localhost:8787", help="PaintClaw base URL")
    p.add_argument("--model", default="zimage-turbo", help="model id")
    p.add_argument("--size", default="1024x1024", help="WxH, e.g. 1024x1024")
    p.add_argument("-n", type=int, default=1, help="number of images (1-4)")
    p.add_argument("--seed", type=int, default=None, help="RNG seed")
    p.add_argument("--steps", type=int, default=None, help="override num_inference_steps")
    p.add_argument("--negative", default=None, help="negative prompt")
    p.add_argument("--out", default="paintclaw_out.png", help="output filename")
    p.add_argument("--api-key", default=None, help="bearer token if server requires one")
    p.add_argument("--timeout", type=float, default=300.0, help="request timeout (s)")
    p.add_argument("--list-models", action="store_true", help="list models and exit")
    p.add_argument("--health", action="store_true", help="health check and exit")
    p.add_argument("-v", "--verbose", action="store_true", help="print full response JSON")
    return p


def headers(api_key: str | None) -> dict:
    h = {"Content-Type": "application/json"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def cmd_health(args) -> int:
    r = httpx.get(f"{args.url}/healthz", timeout=5.0)
    r.raise_for_status()
    print(json.dumps(r.json(), indent=2, ensure_ascii=False))
    return 0


def cmd_list_models(args) -> int:
    r = httpx.get(
        f"{args.url}/v1/models", headers=headers(args.api_key), timeout=5.0
    )
    r.raise_for_status()
    body = r.json()
    print(f"{'model':<25} {'provider':<15} local")
    print("-" * 50)
    for m in body["data"]:
        print(f"{m['id']:<25} {m['provider']:<15} {m['local']}")
    return 0


def cmd_generate(args) -> int:
    if not args.prompt:
        print("error: prompt required (or use --list-models / --health)", file=sys.stderr)
        return 2

    payload = {
        "model": args.model,
        "prompt": args.prompt,
        "n": args.n,
        "size": args.size,
        "response_format": "b64_json",
    }
    if args.seed is not None:
        payload["seed"] = args.seed
    if args.steps is not None:
        payload["steps"] = args.steps
    if args.negative:
        payload["negative_prompt"] = args.negative

    print(f"→ POST {args.url}/v1/images/generations")
    print(f"  model={args.model}  size={args.size}  n={args.n}" + (
        f"  seed={args.seed}" if args.seed is not None else ""
    ))
    print(f"  prompt={args.prompt!r}")

    t0 = time.time()
    try:
        r = httpx.post(
            f"{args.url}/v1/images/generations",
            json=payload,
            headers=headers(args.api_key),
            timeout=args.timeout,
        )
    except httpx.RequestError as e:
        print(f"\n✗ network error: {e}", file=sys.stderr)
        return 1

    dt = time.time() - t0

    if r.status_code != 200:
        print(f"\n✗ HTTP {r.status_code}: {r.text}", file=sys.stderr)
        return 1

    body = r.json()
    if args.verbose:
        # Strip base64 to keep output readable
        dbg = {**body, "data": [{k: (v[:40] + "..." if k == "b64_json" and v else v)
                                  for k, v in d.items()} for d in body["data"]]}
        print(json.dumps(dbg, indent=2, ensure_ascii=False))

    print(f"\n✓ got {len(body['data'])} image(s) in {dt:.2f}s"
          f"  (provider={body.get('provider')})")

    out_path = Path(args.out)
    for i, item in enumerate(body["data"]):
        if not item.get("b64_json"):
            print(f"  image {i}: no b64_json (url mode not yet supported by client)", file=sys.stderr)
            continue
        if len(body["data"]) == 1:
            target = out_path
        else:
            target = out_path.with_stem(f"{out_path.stem}_{i}")
        target.write_bytes(base64.b64decode(item["b64_json"]))
        print(f"  wrote {target.resolve()}")

    return 0


def main() -> int:
    args = build_parser().parse_args()
    if args.health:
        return cmd_health(args)
    if args.list_models:
        return cmd_list_models(args)
    return cmd_generate(args)


if __name__ == "__main__":
    raise SystemExit(main())
