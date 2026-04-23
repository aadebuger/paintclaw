#!/usr/bin/env python3
"""PaintClaw model comparison — side-by-side image comparison between two models.

Given two directories of images (same filenames, different models), produces:
  1. A long comparison strip: each row = one word, left vs right model
  2. Two 4x4 overview grids (one per model) for overall style comparison

Usage:
    # basic — compare two output dirs
    python paintclaw_compare.py out_zimage_a out_ernie_a

    # custom labels
    python paintclaw_compare.py out_zimage_a out_ernie_a \\
        --label-a "Z-Image-Turbo" --label-b "ERNIE-Image-Turbo"

    # custom tile size and output dir
    python paintclaw_compare.py out_zimage_a out_ernie_a \\
        --tile 400 --out-dir comparison/

    # limit to first 8 pairs
    python paintclaw_compare.py out_zimage_a out_ernie_a --limit 8
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

try:
    from PIL import Image, ImageDraw, ImageFont
except ImportError:
    sys.exit("pip install pillow  # required")

SUPPORTED_EXT = {".png", ".jpg", ".jpeg", ".webp"}


def find_font(size: int):
    candidates = [
        "/System/Library/Fonts/Supplemental/Arial Bold.ttf",
        "/System/Library/Fonts/Supplemental/Arial.ttf",
        "/System/Library/Fonts/Helvetica.ttc",
        "/System/Library/Fonts/PingFang.ttc",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
        "/usr/share/fonts/opentype/noto/NotoSansCJK-Bold.ttc",
        "/usr/share/fonts/truetype/noto/NotoSansCJK-Bold.ttc",
        "C:/Windows/Fonts/arialbd.ttf",
        "C:/Windows/Fonts/msyhbd.ttc",
    ]
    for path in candidates:
        try:
            return ImageFont.truetype(path, size)
        except OSError:
            continue
    return ImageFont.load_default()


def center_crop_square(img: Image.Image, size: int) -> Image.Image:
    w, h = img.size
    scale = size / min(w, h)
    new_w, new_h = round(w * scale), round(h * scale)
    img = img.resize((new_w, new_h), Image.LANCZOS)
    left = (new_w - size) // 2
    top = (new_h - size) // 2
    return img.crop((left, top, left + size, top + size))


def collect_pairs(dir_a: Path, dir_b: Path) -> list[tuple[str, Path, Path]]:
    """Find matching filenames in both directories. Returns (stem, path_a, path_b)."""
    files_a = {f.stem: f for f in dir_a.iterdir()
               if f.is_file() and f.suffix.lower() in SUPPORTED_EXT}
    files_b = {f.stem: f for f in dir_b.iterdir()
               if f.is_file() and f.suffix.lower() in SUPPORTED_EXT}
    common = sorted(set(files_a) & set(files_b))
    only_a = set(files_a) - set(files_b)
    only_b = set(files_b) - set(files_a)
    if only_a:
        print(f"  ⚠ only in dir_a: {', '.join(sorted(only_a)[:5])}{'...' if len(only_a) > 5 else ''}")
    if only_b:
        print(f"  ⚠ only in dir_b: {', '.join(sorted(only_b)[:5])}{'...' if len(only_b) > 5 else ''}")
    return [(stem, files_a[stem], files_b[stem]) for stem in common]


def draw_text_centered(draw: ImageDraw.ImageDraw, text: str, font,
                       cx: int, cy: int, color=(255, 255, 255)):
    bbox = draw.textbbox((0, 0), text, font=font)
    tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
    draw.text((cx - tw // 2, cy - th // 2 - bbox[1]), text, font=font, fill=color)


def build_comparison_strip(
    pairs: list[tuple[str, Path, Path]],
    tile: int,
    gap: int,
    label_a: str,
    label_b: str,
) -> Image.Image:
    """One long vertical image: header row + one row per word pair."""
    header_h = max(60, tile // 6)
    label_col_w = max(160, tile // 2)
    row_h = tile + gap
    width = gap + tile + gap + label_col_w + gap + tile + gap
    height = header_h + gap + len(pairs) * row_h + gap

    bg = (30, 30, 30, 255)
    canvas = Image.new("RGBA", (width, height), bg)
    draw = ImageDraw.Draw(canvas)

    # header
    header_font = find_font(max(24, header_h // 2))
    label_font = find_font(max(18, tile // 20))
    word_font = find_font(max(22, tile // 16))

    # column centers
    col_a_cx = gap + tile // 2
    col_label_cx = gap + tile + gap + label_col_w // 2
    col_b_cx = gap + tile + gap + label_col_w + gap + tile // 2

    # header text
    draw_text_centered(draw, label_a, header_font, col_a_cx, header_h // 2,
                       color=(100, 200, 255))
    draw_text_centered(draw, "VS", header_font, col_label_cx, header_h // 2,
                       color=(180, 180, 180))
    draw_text_centered(draw, label_b, header_font, col_b_cx, header_h // 2,
                       color=(255, 180, 100))

    # rows
    for i, (stem, path_a, path_b) in enumerate(pairs):
        y = header_h + gap + i * row_h

        # image A
        try:
            img_a = center_crop_square(Image.open(path_a).convert("RGBA"), tile)
            canvas.paste(img_a, (gap, y), img_a)
        except Exception as e:
            print(f"  ! skip {path_a.name}: {e}")

        # word label (center column)
        word_display = stem.replace("_", "/")
        draw_text_centered(draw, word_display, word_font,
                           col_label_cx, y + tile // 2, color=(255, 255, 255))

        # index number (small, above word)
        idx_font = find_font(max(14, tile // 28))
        draw_text_centered(draw, f"#{i+1}", idx_font,
                           col_label_cx, y + tile // 2 - max(20, tile // 12),
                           color=(120, 120, 120))

        # image B
        try:
            img_b = center_crop_square(Image.open(path_b).convert("RGBA"), tile)
            canvas.paste(img_b, (gap + tile + gap + label_col_w + gap, y), img_b)
        except Exception as e:
            print(f"  ! skip {path_b.name}: {e}")

    return canvas


def build_overview_grid(
    images: list[Path],
    cols: int,
    rows: int,
    tile: int,
    gap: int,
    title: str,
    color: tuple[int, int, int],
) -> Image.Image:
    """A single NxN grid with a colored title bar."""
    header_h = max(60, tile // 5)
    width = cols * tile + (cols + 1) * gap
    height = header_h + rows * tile + (rows + 1) * gap

    bg = (30, 30, 30, 255)
    canvas = Image.new("RGBA", (width, height), bg)
    draw = ImageDraw.Draw(canvas)

    # title
    font = find_font(max(28, header_h // 2))
    draw_text_centered(draw, title, font, width // 2, header_h // 2, color=color)

    # tiles
    for i, path in enumerate(images[: cols * rows]):
        col = i % cols
        row = i // cols
        x = gap + col * (tile + gap)
        y = header_h + gap + row * (tile + gap)
        try:
            img = center_crop_square(Image.open(path).convert("RGBA"), tile)
            canvas.paste(img, (x, y), img)
        except Exception as e:
            print(f"  ! skip {path.name}: {e}")

    return canvas


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Compare images from two models side-by-side",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    p.add_argument("dir_a", type=Path, help="directory of model A images")
    p.add_argument("dir_b", type=Path, help="directory of model B images")
    p.add_argument("--label-a", default="Z-Image-Turbo", help="model A display name")
    p.add_argument("--label-b", default="ERNIE-Image-Turbo", help="model B display name")
    p.add_argument("--tile", type=int, default=512, help="tile size in pixels (default 512)")
    p.add_argument("--gap", type=int, default=8, help="gap between tiles")
    p.add_argument("--limit", type=int, default=None,
                   help="only compare first N pairs (useful for testing)")
    p.add_argument("--out-dir", default=".", help="output directory")
    p.add_argument("--rows-per-page", type=int, default=None,
                   help="split strip into pages of N rows each (default: all in one image)")
    p.add_argument("--no-strip", action="store_true",
                   help="skip the comparison strip (only make overview grids)")
    p.add_argument("--no-grid", action="store_true",
                   help="skip the overview grids (only make comparison strip)")
    return p


def main() -> int:
    args = build_parser().parse_args()

    if not args.dir_a.is_dir():
        sys.exit(f"not a directory: {args.dir_a}")
    if not args.dir_b.is_dir():
        sys.exit(f"not a directory: {args.dir_b}")

    print(f"→ comparing {args.dir_a} vs {args.dir_b}")
    pairs = collect_pairs(args.dir_a, args.dir_b)
    if not pairs:
        sys.exit("no matching images found between the two directories")

    if args.limit:
        pairs = pairs[: args.limit]
    print(f"  found {len(pairs)} matching pairs")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # 1. Comparison strip(s)
    if not args.no_strip:
        rpp = args.rows_per_page
        if rpp and rpp < len(pairs):
            # split into pages
            pages = [pairs[i:i + rpp] for i in range(0, len(pairs), rpp)]
            width_idx = len(str(len(pages)))
            print(f"→ building comparison strips: {len(pairs)} rows, {rpp} per page → {len(pages)} pages")
            for pi, page_pairs in enumerate(pages, 1):
                strip = build_comparison_strip(
                    page_pairs, args.tile, args.gap, args.label_a, args.label_b
                )
                strip_path = out_dir / f"compare_strip_{pi:0{width_idx}d}.png"
                strip.save(strip_path, "PNG", optimize=True)
                print(f"  ✓ [{pi}/{len(pages)}] {strip_path.name}  ({strip.size[0]}x{strip.size[1]})")
        else:
            # single strip
            print(f"→ building comparison strip ({len(pairs)} rows)")
            strip = build_comparison_strip(
                pairs, args.tile, args.gap, args.label_a, args.label_b
            )
            strip_path = out_dir / "compare_strip.png"
            strip.save(strip_path, "PNG", optimize=True)
            print(f"  ✓ {strip_path}  ({strip.size[0]}x{strip.size[1]})")

    # 2. Overview grids (auto-fit: sqrt of count, roughly square)
    if not args.no_grid:
        n = len(pairs)
        import math
        cols = math.ceil(math.sqrt(n))
        rows = math.ceil(n / cols)

        paths_a = [p[1] for p in pairs]
        paths_b = [p[2] for p in pairs]

        print(f"→ building overview grid A: {args.label_a} ({cols}x{rows})")
        grid_a = build_overview_grid(
            paths_a, cols, rows, args.tile, args.gap,
            title=args.label_a, color=(100, 200, 255)
        )
        grid_a_path = out_dir / "compare_grid_a.png"
        grid_a.save(grid_a_path, "PNG", optimize=True)
        print(f"  ✓ {grid_a_path}  ({grid_a.size[0]}x{grid_a.size[1]})")

        print(f"→ building overview grid B: {args.label_b} ({cols}x{rows})")
        grid_b = build_overview_grid(
            paths_b, cols, rows, args.tile, args.gap,
            title=args.label_b, color=(255, 180, 100)
        )
        grid_b_path = out_dir / "compare_grid_b.png"
        grid_b.save(grid_b_path, "PNG", optimize=True)
        print(f"  ✓ {grid_b_path}  ({grid_b.size[0]}x{grid_b.size[1]})")

    print(f"\n✓ done — outputs in {out_dir.resolve()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
