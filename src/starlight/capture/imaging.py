"""Pure-Python image helpers: PNG encoding, thumbnails and differences."""
from __future__ import annotations

import struct
import zlib

from ..records import BBox, Image


def encode_png(image: Image) -> bytes:
    width, height = image.wh
    stride = width * image.channels
    raw = b"".join(b"\x00" + image.pixels[y * stride:(y + 1) * stride] for y in range(height))

    def chunk(tag: bytes, data: bytes) -> bytes:
        return (struct.pack(">I", len(data)) + tag + data
                + struct.pack(">I", zlib.crc32(tag + data) & 0xFFFFFFFF))

    color_type = 0 if image.channels == 1 else 2
    header = struct.pack(">IIBBBBB", width, height, 8, color_type, 0, 0, 0)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header)
            + chunk(b"IDAT", zlib.compress(raw, 1)) + chunk(b"IEND", b""))


def thumbnail(image: Image, wh: tuple[int, int]) -> bytes:
    """Small grayscale summary. Each cell averages a sparse sample of its pixels."""
    width, height = image.wh
    tw, th = wh
    ch = image.channels
    offset = 1 if ch == 3 else 0          # green stands in for luma
    pixels = image.pixels
    out = bytearray(tw * th)
    for ty in range(th):
        y0 = ty * height // th
        y1 = max(y0 + 1, (ty + 1) * height // th)
        rows = (y0, (y0 + y1) // 2)
        for tx in range(tw):
            x0 = tx * width // tw
            x1 = max(x0 + 1, (tx + 1) * width // tw)
            step = max(1, (x1 - x0) // 4) * ch
            total = count = 0
            for y in rows:
                seg = pixels[(y * width + x0) * ch + offset:(y * width + x1) * ch:step]
                total += sum(seg)
                count += len(seg)
            out[ty * tw + tx] = total // count if count else 0
    return bytes(out)


def diff(a: bytes, b: bytes) -> float:
    """Mean absolute difference of two equal-length byte strings, in [0, 1]."""
    if len(a) != len(b) or not a:
        return 1.0
    return sum(abs(x - y) for x, y in zip(a, b)) / (255 * len(a))


def region_diff(a: Image, b: Image, bbox: BBox) -> float:
    """Mean absolute pixel difference inside bbox, in [0, 1]. 1.0 if the images differ in shape."""
    if a.wh != b.wh or a.channels != b.channels:
        return 1.0
    width, height = a.wh
    x, y, w, h = bbox
    x0, y0 = max(0, x), max(0, y)
    x1, y1 = min(width, x + w), min(height, y + h)
    if x0 >= x1 or y0 >= y1:
        return 0.0
    ch = a.channels
    total = count = 0
    for row in range(y0, y1):
        lo, hi = (row * width + x0) * ch, (row * width + x1) * ch
        seg_a, seg_b = a.pixels[lo:hi], b.pixels[lo:hi]
        if seg_a != seg_b:
            total += sum(abs(p - q) for p, q in zip(seg_a, seg_b))
        count += hi - lo
    return total / (255 * count)
