"""Pure-Python image helpers: PNG encoding, thumbnails and differences."""
from __future__ import annotations

import struct
import zlib

from ..core.records import BBox, Image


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
    """Small grayscale summary. Each cell averages a grid sample of its pixels (up to
    4 rows by 8 columns), dense enough that a checkbox-sized change moves a cell."""
    width, height = image.wh
    tw, th = wh
    ch = image.channels
    offset = 1 if ch == 3 else 0          # green stands in for luma
    pixels = image.pixels
    out = bytearray(tw * th)
    for ty in range(th):
        y0 = ty * height // th
        y1 = max(y0 + 1, (ty + 1) * height // th)
        rows = range(y0, y1, max(1, (y1 - y0) // 4))
        for tx in range(tw):
            x0 = tx * width // tw
            x1 = max(x0 + 1, (tx + 1) * width // tw)
            step = max(1, (x1 - x0) // 8) * ch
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


def diff_max(a: bytes, b: bytes) -> float:
    """Largest single-byte difference of two equal-length byte strings, in [0, 1]."""
    if len(a) != len(b) or not a:
        return 1.0
    return max(abs(x - y) for x, y in zip(a, b)) / 255


def distinct(a: bytes, b: bytes, cfg) -> bool:
    """Do two thumbnails show different screens? Either the whole picture moved a little
    or one cell moved a lot (a small control changed)."""
    if a == b:
        return False
    return diff(a, b) >= cfg.distinct_threshold or diff_max(a, b) >= cfg.distinct_cell_threshold


def resize_nearest(pixels: bytes, src_wh: tuple[int, int], stride: int, bpp: int,
                   order: tuple[int, int, int], dst_wh: tuple[int, int]) -> bytes:
    """Nearest-neighbour resize of a packed buffer to RGB. `stride` is bytes per source row,
    `bpp` bytes per pixel and `order` the byte offsets of R, G, B inside a pixel."""
    from operator import itemgetter
    (sw, sh), (dw, dh) = src_wh, dst_wh
    columns = [min(sw - 1, (x * sw + sw // 2) // dw) * bpp for x in range(dw)]
    picks = [c + o for c in columns for o in order]
    get = itemgetter(*picks) if len(picks) > 1 else (lambda row: (row[picks[0]],))
    out = bytearray(dw * dh * 3)
    last_y, last_row = -1, b""
    for y in range(dh):
        sy = min(sh - 1, (y * sh + sh // 2) // dh)
        if sy != last_y:
            last_row = bytes(get(pixels[sy * stride:sy * stride + sw * bpp]))
            last_y = sy
        out[y * dw * 3:(y + 1) * dw * 3] = last_row
    return bytes(out)


def jpeg_available() -> bool:
    try:
        import PIL.Image  # noqa: F401
        return True
    except Exception:
        return False


def encode_image(image: Image, fmt: str = "auto", quality: int = 70) -> tuple[bytes, str]:
    """Encode for upload. Returns (bytes, mime type). JPEG is several times smaller than PNG
    for real screenshots but needs Pillow; without it this falls back to PNG."""
    if fmt in ("auto", "jpeg") and jpeg_available():
        import io
        import PIL.Image
        picture = PIL.Image.frombytes("L" if image.channels == 1 else "RGB", image.wh,
                                      image.pixels)
        buffer = io.BytesIO()
        picture.save(buffer, "JPEG", quality=quality)
        return buffer.getvalue(), "image/jpeg"
    return encode_png(image), "image/png"


def decode_png(data: bytes) -> Image:
    """Decode a PNG written by encode_png (8-bit gray or RGB, no row filters)."""
    if data[:8] != b"\x89PNG\r\n\x1a\n":
        raise ValueError("not a PNG")
    position, header, compressed = 8, None, b""
    while position + 8 <= len(data):
        length = struct.unpack(">I", data[position:position + 4])[0]
        tag = data[position + 4:position + 8]
        body = data[position + 8:position + 8 + length]
        if tag == b"IHDR":
            header = struct.unpack(">IIBBBBB", body)
        elif tag == b"IDAT":
            compressed += body
        position += 12 + length
    if header is None or header[2] != 8 or header[3] not in (0, 2) or header[6] != 0:
        raise ValueError("unsupported PNG")
    width, height = header[0], header[1]
    channels = 1 if header[3] == 0 else 3
    raw = zlib.decompress(compressed)
    stride = width * channels + 1
    if len(raw) != stride * height or any(raw[y * stride] for y in range(height)):
        raise ValueError("unsupported PNG")
    return Image((width, height), channels,
                 b"".join(raw[y * stride + 1:(y + 1) * stride] for y in range(height)))


def decode_image(data: bytes, mime: str) -> Image:
    """Pixels of an uploaded frame. PNG needs nothing; JPEG needs Pillow."""
    if mime == "image/png":
        return decode_png(data)
    if mime == "image/jpeg":
        if not jpeg_available():
            raise ValueError("this server cannot read JPEG frames: install Pillow")
        import io
        import PIL.Image
        picture = PIL.Image.open(io.BytesIO(data)).convert("RGB")
        return Image(picture.size, 3, picture.tobytes())
    raise ValueError(f"unsupported image type {mime!r}")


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


def glance(frame, scale: float):
    """A small copy of a frame, for showing the model how the screen looked at one
    moment without the cost of a full image. It gets a negative id, so it is never
    mistaken for the frame coordinates are taken from."""
    from dataclasses import replace
    width, height = frame.image.wh
    channels = frame.image.channels
    small = (max(1, int(width * scale)), max(1, int(height * scale)))
    order = (0, 1, 2) if channels >= 3 else (0, 0, 0)
    pixels = resize_nearest(frame.image.pixels, (width, height), width * channels, channels,
                            order, small)
    return replace(frame, id=-frame.id, image=Image(small, 3, pixels),
                   geometry=replace(frame.geometry, model_wh=small), ui_map=(),
                   encoded=None, encoded_mime="")


def magnify(frame, x: int, y: int, fraction: float, scale: int):
    """A magnified copy of the part of a frame around a point: (frame, (left, top)).
    The copy is `fraction` of the frame's width and height, enlarged `scale` times, and
    has its own negative id. A point (zx, zy) in it is (left + zx // scale,
    top + zy // scale) in the frame."""
    from dataclasses import replace
    width, height = frame.image.wh
    channels = frame.image.channels
    cw, ch = max(8, int(width * fraction)), max(8, int(height * fraction))
    left = min(max(0, x - cw // 2), max(0, width - cw))
    top = min(max(0, y - ch // 2), max(0, height - ch))
    cw, ch = min(cw, width - left), min(ch, height - top)
    row = width * channels
    crop = b"".join(frame.image.pixels[(top + r) * row + left * channels:
                                       (top + r) * row + (left + cw) * channels]
                    for r in range(ch))
    order = (0, 1, 2) if channels >= 3 else (0, 0, 0)
    big = (cw * scale, ch * scale)
    pixels = resize_nearest(crop, (cw, ch), cw * channels, channels, order, big)
    zoomed = replace(frame, id=-(frame.id + 1_000_000_000), image=Image(big, 3, pixels),
                     geometry=replace(frame.geometry, model_wh=big), ui_map=(),
                     encoded=None, encoded_mime="")
    return zoomed, (left, top)
