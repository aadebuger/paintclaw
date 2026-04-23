#!/usr/bin/env python3
"""PaintClaw collage-all — randomly group ALL images into N-per-collage tiles.

Takes one or more directories (and/or files), shuffles every image found, and
emits a series of collages (default 2x2 = 4 per collage) until the pool runs
out. Useful for batch-producing many ad variants from a large image set.

Usage:
    # default: 2x2 grid, output to ./collages/, shuffle randomly each run
    python paintclaw_collage_all.py out_a out_b out_c

    # all letters a..z, fixed seed for reproducibility
    python paintclaw_collage_all.py out_* --seed 42 --out-dir ads_2x2

    # 3x3 grid (9 per collage), with caption template using collage index
    python paintclaw_collage_all.py out_a out_b \\
        --grid 3x3 --caption "Vocab pack #{i}" --out-dir packs_3x3

    # use 4 per group but leave the leftover bucket as a smaller grid
    python paintclaw_collage_all.py out_a --grid 2x2 --leftover pad

Leftover handling (--leftover):
    drop  : discard images that don't fill a complete collage (default)
    keep  : emit a final collage with empty cells for the remaining images
    pad   : recycle earlier images to fill the last collage's empty cells
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    sys.exit("pip install pillow  # required")

SUPPORTED_EXT = {".png", ".jpg", ".jpeg", ".webp"}


def parse_grid(s: str) -> tuple[int, int]:
    try:
        c, r = s.lower().split("x")
        cols, rows = int(c), int(r)
    except Exception as e:
        raise argparse.ArgumentTypeError(f"bad grid '{s}', expected COLSxROWS") from e
    if cols < 1 or rows < 1 or cols * rows > 64:
        raise argparse.ArgumentTypeError(f"unreasonable grid {cols}x{rows}")
    return cols, rows


def parse_color(s: str) -> tuple[int, int, int, int]:
    s = s.lower().strip()
    named = {
        "white": (255, 255, 255, 255),
        "black": (0, 0, 0, 255),
        "transparent": (0, 0, 0, 0),
        "gray": (128, 128, 128, 255),
        "grey": (128, 128, 128, 255),
    }
    if s in named:
        return named[s]
    if s.startswith("#") and len(s) in (7, 9):
        h = s[1:]
        r, g, b = int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)
        a = int(h[6:8], 16) if len(h) == 8 else 255
        return (r, g, b, a)
    raise argparse.ArgumentTypeError(f"bad color: {s}")


def collect_images(paths: list[Path]) -> list[Path]:
    out: list[Path] = []
    for p in paths:
        if p.is_dir():
            out.extend(sorted(
                f for f in p.iterdir()
                if f.is_file() and f.suffix.lower() in SUPPORTED_EXT
            ))
        elif p.is_file():
            out.append(p)
        else:
            print(f"! ignoring missing path: {p}", file=sys.stderr)
    # de-duplicate while preserving order
    seen = set()
    uniq = []
    for f in out:
        key = f.resolve()
        if key not in seen:
            seen.add(key)
            uniq.append(f)
    return uniq


def center_crop_square(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    scale = size / min(w, h)
    new_w, new_h = round(w * scale), round(h * scale)
    img = img.resize((new_w, new_h), Image.LANCZOS)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    return img.crop((left, top, left + size, top + size))


def round_corners(img: Image.Image, radius: int) -> Image.Image:
    if radius <= 0:
        return img
    img = img.convert("RGBA")
    mask = Image.new("L", img.size, 0)
    ImageDraw.Draw(mask).rounded_rectangle(
        (0, 0, img.size[0], img.size[1]), radius=radius, fill=255
    )
    img.putalpha(mask)
    return img


def find_font(size: int):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/msyhbd.ttc",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def build_one_collage(
    images: list[Path | None],
    cols: int,
    rows: int,
    tile: int,
    gap: int,
    bg: tuple[int, int, int, int],
    radius: int,
    caption: str | None,
) -> Image.Image:
    width = cols * tile + (cols + 1) * gap
    height = rows * tile + (rows + 1) * gap

    caption_h = 0
    if caption:
        caption_h = max(80, tile // 6)
        height += caption_h

    canvas = Image.new("RGBA", (width, height), bg)

    for i, path in enumerate(images):
        col = i % cols
        row = i // cols
        x = gap + col * (tile + gap)
        y = gap + row * (tile + gap)
        if path is None:
            continue  # leave cell empty
        try:
            img = Image.open(path).convert("RGBA")
        except Exception as e:
            print(f"  ! skip {path.name}: {e}", file=sys.stderr)
            continue
        cell_img = round_corners(center_crop_square(img, tile), radius)
        canvas.paste(cell_img, (x, y), cell_img)

    if caption:
        font_size = max(28, caption_h // 2)
        font = find_font(font_size)
        draw = ImageDraw.Draw(canvas)
        bbox = draw.textbbox((0, 0), caption, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        cx = (width - tw) // 2
        cy = height - caption_h + (caption_h - th) // 2 - bbox[1]
        avg = sum(bg[:3]) / 3
        text_color = (30, 30, 30, 255) if avg > 128 else (245, 245, 245, 255)
        draw.text((cx, cy), caption, font=font, fill=text_color)

    return canvas


def chunk(seq: list, n: int) -> list[list]:
    return [seq[i:i + n] for i in range(0, len(seq), n)]


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Randomly group all images into N-per-collage tiles",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("inputs", nargs="+", type=Path,
                   help="image files and/or directories (all images get used)")
    p.add_argument("--grid", type=parse_grid, default=(2, 2),
                   help="COLSxROWS, default 2x2 (so 4 images per collage)")
    p.add_argument("--tile", type=int, default=512,
                   help="size of each cell in pixels (default 512)")
    p.add_argument("--gap", type=int, default=8, help="gap between tiles (default 8)")
    p.add_argument("--bg", type=parse_color, default=(255, 255, 255, 255),
                   help="background color (default white)")
    p.add_argument("--radius", type=int, default=0, help="rounded corner radius")
    p.add_argument("--caption", default=None,
                   help="caption template; use {i} for collage index (1-based), "
                        "{n} for total. e.g. 'Vocab pack {i}/{n}'")
    p.add_argument("--seed", type=int, default=None,
                   help="random seed (default: fully random each run)")
    p.add_argument("--leftover", choices=["drop", "keep", "pad"], default="drop",
                   help="how to handle the trailing partial group "
                        "(drop=discard, keep=emit with blanks, pad=recycle earlier images)")
    p.add_argument("--out-dir", default="collages",
                   help="output directory (default ./collages)")
    p.add_argument("--prefix", default="collage",
                   help="output filename prefix (default 'collage' → collage_001.png)")
    return p


def main() -> int:
    args = build_parser().parse_args()
    cols, rows = args.grid
    per = cols * rows

    images = collect_images(args.inputs)
    if not images:
        sys.exit("no images found in inputs")

    rng = random.Random(args.seed)
    rng.shuffle(images)
    print(f"→ pool size: {len(images)} images, grouping by {per} ({cols}x{rows})")

    groups: list[list[Path | None]] = [list(g) for g in chunk(images, per)]

    # handle leftover
    if groups and len(groups[-1]) < per:
        last = groups[-1]
        missing = per - len(last)
        if args.leftover == "drop":
            print(f"  leftover {len(last)} image(s) dropped (use --leftover keep|pad to keep)")
            groups.pop()
        elif args.leftover == "keep":
            last.extend([None] * missing)
            print(f"  last collage has {missing} empty cell(s)")
        elif args.leftover == "pad":
            # recycle from earlier images, prefer ones not already in `last`
            used_in_last = set(last)
            pool = [p for p in images if p not in used_in_last]
            if not pool:
                pool = list(images)
            rng.shuffle(pool)
            last.extend(pool[:missing])
            print(f"  last collage padded with {missing} recycled image(s)")

    if not groups:
        sys.exit("nothing to render")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    total = len(groups)
    width_idx = max(3, len(str(total)))
    print(f"→ rendering {total} collage(s) into {out_dir.resolve()}/")

    for i, grp in enumerate(groups, 1):
        cap = None
        if args.caption:
            cap = args.caption.format(i=i, n=total)
        canvas = build_one_collage(
            images=grp,
            cols=cols, rows=rows,
            tile=args.tile, gap=args.gap,
            bg=args.bg, radius=args.radius,
            caption=cap,
        )
        name = f"{args.prefix}_{i:0{width_idx}d}.png"
        path = out_dir / name
        canvas.save(path, "PNG", optimize=True)
        print(f"  [{i:>{width_idx}}/{total}] {name}  ({canvas.size[0]}x{canvas.size[1]})")

    print(f"\n✓ done — {total} collage(s) in {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
