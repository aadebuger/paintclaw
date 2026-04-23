#!/usr/bin/env python3
"""PaintClaw batch client — read a JSON file of prompts, save one image per entry.

Input JSON shape (list of objects):
    [
      {"word": "apple", "sentence": "...", "prompt": "..."},
      ...
    ]

Each entry's `prompt` is sent to PaintClaw and the resulting PNG is saved as
`<out_dir>/<word>.png`. Entries whose output already exists are skipped, so
you can re-run to resume a partially-completed batch.

Usage:
    # basic — read JSON, write PNGs into ./out/
    python paintclaw_batch.py unit_a_vocab_singleprompt.json

    # remote server + custom out dir
    python paintclaw_batch.py unit_a_vocab_singleprompt.json \\
        --url http://192.168.1.50:8787 \\
        --out-dir vocab_images

    # overwrite existing files instead of skipping
    python paintclaw_batch.py unit_a_vocab_singleprompt.json --force

    # process only the first 3 entries (useful for dry runs)
    python paintclaw_batch.py unit_a_vocab_singleprompt.json --limit 3

    # fixed seed for reproducibility
    python paintclaw_batch.py unit_a_vocab_singleprompt.json --seed 42
"""
from __future__ import annotations

import argparse
import base64
import json
import re
import sys
import time
from pathlib import Path

try:
    import httpx
except ImportError:
    sys.exit("pip install httpx  # required for this client")


def sanitize_filename(word: str) -> str:
    """Turn a word into a safe filename stem.

    Examples:
        "a/an"   -> "a_an"
        "don't"  -> "don_t"
        "  hi "  -> "hi"
    """
    s = word.strip().lower()
    s = re.sub(r"[^\w\-]+", "_", s)   # non-word chars -> _
    s = re.sub(r"_+", "_", s).strip("_")
    return s or "unnamed"


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="PaintClaw batch client",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("json_file", help="JSON file with a list of {word, sentence, prompt}")
    p.add_argument("--url", default="http://localhost:8787", help="PaintClaw base URL")
    p.add_argument("--model", default="zimage-turbo", help="model id")
    p.add_argument("--size", default="1024x1024", help="WxH, e.g. 1024x1024")
    p.add_argument("--steps", type=int, default=None, help="override num_inference_steps")
    p.add_argument("--seed", type=int, default=None,
                   help="fixed seed; if omitted, server picks a random one per image")
    p.add_argument("--out-dir", default="out", help="directory to write PNGs into")
    p.add_argument("--force", action="store_true",
                   help="overwrite existing files (default: skip)")
    p.add_argument("--limit", type=int, default=None,
                   help="only process the first N entries")
    p.add_argument("--api-key", default=None, help="bearer token if server requires one")
    p.add_argument("--timeout", type=float, default=300.0, help="request timeout (s)")
    p.add_argument("--retry", type=int, default=2, help="retries on network/server error")
    return p


def headers(api_key: str | None) -> dict:
    h = {"Content-Type": "application/json"}
    if api_key:
        h["Authorization"] = f"Bearer {api_key}"
    return h


def generate_one(
    client: httpx.Client,
    args,
    entry: dict,
) -> bytes | None:
    """POST one prompt and return PNG bytes, or None on failure."""
    payload = {
        "model": args.model,
        "prompt": entry["prompt"],
        "n": 1,
        "size": args.size,
        "response_format": "b64_json",
    }
    if args.seed is not None:
        payload["seed"] = args.seed
    if args.steps is not None:
        payload["steps"] = args.steps

    last_err: str = ""
    for attempt in range(args.retry + 1):
        try:
            r = client.post(
                f"{args.url}/v1/images/generations",
                json=payload,
                headers=headers(args.api_key),
                timeout=args.timeout,
            )
        except httpx.RequestError as e:
            last_err = f"network: {e}"
        else:
            if r.status_code == 200:
                body = r.json()
                data = body.get("data") or []
                if data and data[0].get("b64_json"):
                    return base64.b64decode(data[0]["b64_json"])
                last_err = "response had no b64_json"
            else:
                last_err = f"HTTP {r.status_code}: {r.text[:200]}"

        if attempt < args.retry:
            wait = 2 * (attempt + 1)
            print(f"    ! {last_err} — retrying in {wait}s")
            time.sleep(wait)

    print(f"    ✗ giving up: {last_err}", file=sys.stderr)
    return None


def main() -> int:
    args = build_parser().parse_args()

    in_path = Path(args.json_file)
    if not in_path.is_file():
        sys.exit(f"input file not found: {in_path}")

    try:
        entries = json.loads(in_path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        sys.exit(f"invalid JSON: {e}")

    if not isinstance(entries, list):
        sys.exit("JSON root must be a list")

    if args.limit:
        entries = entries[: args.limit]

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # quick health check so we fail fast on a bad URL
    try:
        hr = httpx.get(f"{args.url}/healthz", timeout=5.0)
        hr.raise_for_status()
        health = hr.json()
        providers = ",".join(health.get("providers", []))
        print(f"✓ server ok — providers=[{providers}]  models={health.get('models', [])}")
    except Exception as e:
        sys.exit(f"✗ server unreachable at {args.url}: {e}")

    print(f"→ processing {len(entries)} entries into {out_dir.resolve()}/")
    print(f"  model: \033[1;33m{args.model}\033[0m  size={args.size}"
          + (f"  seed={args.seed}" if args.seed is not None else "  seed=random"))
    print()

    stats = {"ok": 0, "skip": 0, "fail": 0}
    t_start = time.time()

    with httpx.Client() as client:
        for i, entry in enumerate(entries, 1):
            word = entry.get("word", "")
            if not word or "prompt" not in entry:
                print(f"[{i}/{len(entries)}] ! skipping entry without word/prompt")
                stats["fail"] += 1
                continue

            stem = sanitize_filename(word)
            target = out_dir / f"{stem}.png"

            if target.exists() and not args.force:
                print(f"[{i}/{len(entries)}] ⊙ {word!r:<15} → {target.name}  (exists, skip)")
                stats["skip"] += 1
                continue

            print(f"[{i}/{len(entries)}] [{args.model}] → {word!r:<15} ", end="", flush=True)
            t0 = time.time()
            png = generate_one(client, args, entry)
            dt = time.time() - t0

            if png is None:
                print(f" ✗ failed ({dt:.1f}s)")
                stats["fail"] += 1
                continue

            target.write_bytes(png)
            print(f"{target.name}  ({dt:.1f}s, {len(png)//1024}KB)")
            stats["ok"] += 1

    total = time.time() - t_start
    print()
    print(f"done in {total:.1f}s [{args.model}] — {stats['ok']} ok, {stats['skip']} skipped, {stats['fail']} failed")
    print(f"images in: {out_dir.resolve()}")
    return 0 if stats["fail"] == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
