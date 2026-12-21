"""Wire format, version 1. One WebSocket per desktop session.

Text messages are JSON objects with a "type". A frame is a binary message: a 4-byte
big-endian header length, a JSON header, then the image bytes.

    PC -> server   hello, frame, instruct, correct, stop, resume, receipt, bye
    server -> PC   welcome, command, need_frame, revoke, block, unblock, notice, bye

Every message from the PC that can change the session carries the PC's revision. The
PC is the authority on the revision: it rejects any command made under another one.
"""
from __future__ import annotations

import base64
import json
import struct

from ..core.records import Frame, Geometry, Image, UIElement

PROTOCOL_VERSION = 2
MAX_HEADER_BYTES = 256 * 1024

# type -> required fields and their types
_FIELDS: dict[str, dict[str, type | tuple]] = {
    "hello": {"version": int, "token": (str, type(None)), "clock_ns": int,
              "enabled_commands": list, "open_allowlist": list, "dry_run": bool},
    "welcome": {"version": int, "session_id": str, "settle_ms": (int, float)},
    "instruct": {"text": str, "history": bool, "revision": int},
    "correct": {"text": str, "revision": int},
    "stop": {"reason": str, "revision": int},
    "resume": {"revision": int},
    "undo": {"count": int, "chord": str, "revision": int},
    "direct": {"lines": list, "revision": int},
    "receipt": {"action_id": str, "status": str, "sent_ns": (int, type(None)),
                "reason": (str, type(None)), "revision": int},
    "command": {"action_id": str, "request_id": str, "revision": int, "frame_id": int,
                "line": str},
    "need_frame": {"settle": bool},
    "revoke": {"revision": int},
    "block": {"revision": int},
    "unblock": {"revision": int},
    "notice": {"kind": str, "ids": dict, "text": str, "mode": str,
               "pause_reason": (str, type(None)), "detail": (str, type(None))},
    "bye": {"reason": str},
}


class ProtocolError(Exception):
    pass


def require_websockets():
    """The websockets package, or a clear error saying how to get it."""
    try:
        import websockets
        from websockets.asyncio import client, server  # noqa: F401
    except ImportError:
        raise RuntimeError('remote sessions need the websockets package: '
                           'pip install "starlight[remote]"') from None
    return websockets


def _check(message: dict) -> dict:
    kind = message.get("type")
    fields = _FIELDS.get(kind) if isinstance(kind, str) else None
    if fields is None:
        raise ProtocolError(f"unknown message type {kind!r}")
    for name, types in fields.items():
        value = message.get(name)
        if name not in message or not isinstance(value, types) or (
                isinstance(value, bool) and types is int):
            raise ProtocolError(f"{kind}: bad or missing field {name!r}")
    return message


def encode(kind: str, /, **fields) -> str:
    """A text message. Raises ProtocolError if it does not match the format."""
    return json.dumps(_check({"type": kind, **fields}), separators=(",", ":"))


def decode(data: str | bytes) -> dict:
    """A received message as a dict. A frame comes back as {"type": "frame", "header":
    ..., "image": bytes}; pass it to frame_from_wire()."""
    if isinstance(data, (bytes, bytearray)):
        if len(data) < 4:
            raise ProtocolError("short binary message")
        size = struct.unpack(">I", data[:4])[0]
        if size > MAX_HEADER_BYTES or 4 + size > len(data):
            raise ProtocolError("bad frame header length")
        try:
            header = json.loads(bytes(data[4:4 + size]).decode("utf-8"))
        except ValueError:
            raise ProtocolError("frame header is not JSON") from None
        if not isinstance(header, dict) or header.get("type") != "frame":
            raise ProtocolError("binary message is not a frame")
        return {"type": "frame", "header": header, "image": bytes(data[4 + size:])}
    try:
        message = json.loads(data)
    except ValueError:
        raise ProtocolError("message is not JSON") from None
    if not isinstance(message, dict):
        raise ProtocolError("message is not an object")
    return _check(message)


def frame_to_wire(frame: Frame, encoded: bytes, mime: str) -> bytes:
    g = frame.geometry
    header = {
        "type": "frame", "id": frame.id, "capture_ns": frame.capture_start_ns,
        "window_id": frame.window_id, "focus_id": frame.focus_id, "modal_id": frame.modal_id,
        "mime": mime, "thumbnail": base64.b64encode(frame.thumbnail).decode(),
        "geometry": [g.display_id, list(g.origin_xy), list(g.source_wh), list(g.model_wh),
                     list(g.resize_xy), list(g.padding), list(g.pixels_per_os_unit_xy)],
        "ui_map": [[e.id, e.role, e.label, list(e.bbox), e.state] for e in frame.ui_map],
    }
    head = json.dumps(header, separators=(",", ":")).encode("utf-8")
    return struct.pack(">I", len(head)) + head + encoded


def frame_from_wire(message: dict, decode_image, clock_offset_ns: int = 0) -> Frame:
    """Rebuild a Frame on the server. `decode_image(bytes, mime) -> Image` supplies the
    pixels. Capture time is shifted into the server's clock."""
    header, data = message["header"], message["image"]
    try:
        g = header["geometry"]
        geometry = Geometry(str(g[0]), tuple(g[1]), tuple(g[2]), tuple(g[3]), tuple(g[4]),
                            tuple(g[5]), tuple(g[6]))
        ui_map = tuple(UIElement(int(e[0]), str(e[1]), str(e[2]), tuple(e[3]), str(e[4]))
                       for e in header["ui_map"])
        mime = str(header["mime"])
        thumbnail = base64.b64decode(header["thumbnail"])
        focus = header["focus_id"]
        modal = header["modal_id"]
        frame_id, capture_ns = int(header["id"]), int(header["capture_ns"])
        window_id = str(header["window_id"])
    except (KeyError, IndexError, TypeError, ValueError):
        raise ProtocolError("malformed frame header") from None
    try:
        image: Image = decode_image(data, mime)
    except Exception as error:               # a corrupt upload must not take the server down
        raise ProtocolError(f"unreadable frame image: {error}") from None
    if tuple(image.wh) != tuple(geometry.model_wh):
        raise ProtocolError("frame image size does not match its geometry")
    return Frame(frame_id, capture_ns + clock_offset_ns, window_id, geometry, image, ui_map,
                 None if focus is None else int(focus), None if modal is None else str(modal),
                 thumbnail, len(image.pixels) + len(thumbnail) + len(data), data, mime)
