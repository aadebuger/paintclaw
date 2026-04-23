#!/usr/bin/env python3
"""PaintClaw collage — stitch generated images into a grid for ads / banners.

Usage:
    # 2x2 from explicit files
    python paintclaw_collage.py out_a/apple.png out_a/astronaut.png \\
        out_a/animal.png out_a/autumn.png --grid 2x2 --out ad_2x2.png

    # 4x4 from a directory (alphabetically, first 16)
    python paintclaw_collage.py out_a --grid 4x4 --out brand_wall.png

    # 3x3 with white gap and rounded corners, plus a caption
    python paintclaw_collage.py out_a --grid 3x3 \\
        --gap 12 --bg white --radius 24 \\
        --caption "Learn English the fun way" \\
        --out promo.png

    # mix several directories, randomly pick 16
    python paintclaw_collage.py out_a out_b out_c --grid 4x4 --shuffle \\
        --seed 42 --out mix.png

    # horizontal banner: 3 cols x 1 row
    python paintclaw_collage.py pick1.png pick2.png pick3.png --grid 3x1 \\
        --tile 1024 --out banner.png

Notes:
    - Each cell is resized to a square `--tile` (default 512). Source aspect
      ratio is preserved with center-crop to square.
    - --grid is COLSxROWS (e.g. 4x3 = 4 wide, 3 tall). 2x2 is the most common.
    - Output is always PNG.
"""
from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont, ImageFilter
except ImportError:
    sys.exit("pip install pillow  # required")


SUPPORTED_EXT = {".png", ".jpg", ".jpeg", ".webp"}


def parse_grid(s: str) -> tuple[int, int]:
    try:
        c, r = s.lower().split("x")
        cols, rows = int(c), int(r)
    except Exception as e:
        raise argparse.ArgumentTypeError(f"bad grid '{s}', expected COLSxROWS like 2x2") from e
    if cols < 1 or rows < 1 or cols * rows > 64:
        raise argparse.ArgumentTypeError(f"unreasonable grid {cols}x{rows}")
    return cols, rows


def collect_images(paths: list[Path]) -> list[Path]:
    """Expand a mix of files and directories into a flat list of image paths."""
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
    return out


def center_crop_square(img: Image.Image, size: int) -> Image.Image:
    """Resize so the shorter side == size, then center-crop to size x size."""
    w, h = img.size
    scale = size / min(w, h)
    new_w, new_h = round(w * scale), round(h * scale)
    img = img.resize((new_w, new_h), Image.LANCZOS)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    return img.crop((left, top, left + size, top + size))


def round_corners(img: Image.Image, radius: int) -> Image.Image:
    """Apply rounded-corner alpha mask."""
    if radius <= 0:
        return img
    img = img.convert("RGBA")
    mask = Image.new("L", img.size, 0)
    draw = ImageDraw.Draw(mask)
    draw.rounded_rectangle((0, 0, img.size[0], img.size[1]), radius=radius, fill=255)
    img.putalpha(mask)
    return img


def parse_color(s: str) -> tuple[int, int, int, int]:
    """Accept 'white', 'black', 'transparent', or '#RRGGBB' / '#RRGGBBAA'."""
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


def find_font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    """Try a few common system fonts, fall back to PIL default."""
    candidates = [
        # macOS
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        # Linux
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        # Windows
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/msyhbd.ttc",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def build_collage(
    images: list[Path],
    cols: int,
    rows: int,
    tile: int,
    gap: int,
    bg: tuple[int, int, int, int],
    radius: int,
    caption: str | None,
) -> Image.Image:
    n = cols * rows
    if len(images) < n:
        raise ValueError(
            f"need {n} images for {cols}x{rows} grid, got {len(images)}"
        )
    images = images[:n]

    cell = tile
    width = cols * cell + (cols + 1) * gap
    height = rows * cell + (rows + 1) * gap

    caption_h = 0
    if caption:
        caption_h = max(80, tile // 6)  # roughly 1/6 of a tile, min 80px
        height += caption_h

    canvas = Image.new("RGBA", (width, height), bg)

    for i, path in enumerate(images):
        col = i % cols
        row = i // cols
        x = gap + col * (cell + gap)
        y = gap + row * (cell + gap)
        try:
            img = Image.open(path).convert("RGBA")
        except Exception as e:
            print(f"! skipping {path.name}: {e}", file=sys.stderr)
            continue
        tile_img = center_crop_square(img, cell)
        tile_img = round_corners(tile_img, radius)
        canvas.paste(tile_img, (x, y), tile_img)

    if caption:
        font_size = max(28, caption_h // 2)
        font = find_font(font_size)
        draw = ImageDraw.Draw(canvas)
        bbox = draw.textbbox((0, 0), caption, font=font)
        tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
        cx = (width - tw) // 2
        cy = height - caption_h + (caption_h - th) // 2 - bbox[1]
        # auto-pick text color: white on dark bg, dark on light bg
        avg = sum(bg[:3]) / 3
        text_color = (30, 30, 30, 255) if avg > 128 else (245, 245, 245, 255)
        draw.text((cx, cy), caption, font=font, fill=text_color)

    return canvas


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Stitch images into a grid collage",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("inputs", nargs="+", type=Path,
                   help="image files and/or directories")
    p.add_argument("--grid", type=parse_grid, default=(2, 2),
                   help="COLSxROWS, default 2x2")
    p.add_argument("--tile", type=int, default=512,
                   help="size of each cell in pixels (default 512)")
    p.add_argument("--gap", type=int, default=8,
                   help="gap between tiles in pixels (default 8)")
    p.add_argument("--bg", type=parse_color, default=(255, 255, 255, 255),
                   help="background color: white|black|transparent|#RRGGBB (default white)")
    p.add_argument("--radius", type=int, default=0,
                   help="rounded-corner radius in pixels (default 0 = sharp)")
    p.add_argument("--caption", default=None,
                   help="optional caption text drawn below the grid")
    p.add_argument("--shuffle", action="store_true",
                   help="randomly pick & order images instead of taking first N")
    p.add_argument("--seed", type=int, default=None,
                   help="random seed for --shuffle (reproducible)")
    p.add_argument("--out", default="collage.png", help="output PNG path")
    return p


def main() -> int:
    args = build_parser().parse_args()
    cols, rows = args.grid
    n_needed = cols * rows

    images = collect_images(args.inputs)
    if not images:
        sys.exit("no images found in inputs")

    if args.shuffle:
        rng = random.Random(args.seed)
        rng.shuffle(images)

    if len(images) < n_needed:
        sys.exit(f"need {n_needed} for {cols}x{rows}, only found {len(images)}")
    if len(images) > n_needed:
        print(f"  (using first {n_needed} of {len(images)} found)")

    print(f"→ building {cols}x{rows} collage @ {args.tile}px tiles")
    print(f"  gap={args.gap}  radius={args.radius}  bg={args.bg}")
    if args.caption:
        print(f"  caption={args.caption!r}")

    canvas = build_collage(
        images=images,
        cols=cols, rows=rows,
        tile=args.tile,
        gap=args.gap,
        bg=args.bg,
        radius=args.radius,
        caption=args.caption,
    )

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    # PNG keeps alpha (so transparent bg + rounded corners work). If user wants
    # JPEG they can convert later — sticking to PNG keeps things predictable.
    if out.suffix.lower() != ".png":
        out = out.with_suffix(".png")
        print(f"  (forcing .png suffix → {out})")
    canvas.save(out, "PNG", optimize=True)
    print(f"✓ wrote {out.resolve()}  ({canvas.size[0]}x{canvas.size[1]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
