"""Small helpers: size parsing, PIL <-> base64."""
from __future__ import annotations

import base64
import io

from PIL import Image


def parse_size(size: str) -> tuple[int, int]:
    """Parse 'WxH' -> (width, height). Raises ValueError on bad input."""
    try:
        w_str, h_str = size.lower().split("x")
        w, h = int(w_str), int(h_str)
    except Exception as e:
        raise ValueError(f"invalid size '{size}', expected e.g. '1024x1024'") from e
    if w <= 0 or h <= 0 or w > 4096 or h > 4096:
        raise ValueError(f"size {w}x{h} out of range")
    # Z-Image expects multiples of 8 for the VAE; nudge down if needed.
    w -= w % 8
    h -= h % 8
    return w, h


def pil_to_b64(img: Image.Image, fmt: str = "PNG") -> str:
    buf = io.BytesIO()
    img.save(buf, format=fmt)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def b64_to_pil(data: str) -> Image.Image:
    raw = base64.b64decode(data)
    return Image.open(io.BytesIO(raw))
