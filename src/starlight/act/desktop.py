"""The desktop adapter interface and the coordinate transform.

This module holds no OS-specific code. A real adapter for Windows, macOS or
Linux implements the Desktop protocol in its own module and is imported only
when the user opts in.
"""
from __future__ import annotations

import math
from typing import Protocol

from ..core.records import Command, Geometry, Observation


class Desktop(Protocol):
    blocking: bool   # True if capture() may block and must run off the event loop

    def capture(self) -> Observation:
        """Read pixels and metadata for the active display."""

    def inspect(self) -> Observation:
        """Cheap metadata only (window, modal, geometry, elements). image is None."""

    def send(self, command: Command, points: tuple[tuple[int, int], ...]) -> bool:
        """Inject one command. `points` are its targets in OS units: one for a pointer
        or element command, two for a drag, none for keyboard commands. True means the
        OS acknowledged every event."""

    def release_all(self) -> None:
        """Release every key and button this adapter may be holding."""


class OutOfBounds(ValueError):
    pass


def round_half_up(value: float) -> int:
    # Python's round() rounds halves to even, which would move 0.5 and 1.5 differently.
    return math.floor(value + 0.5)


def model_to_source(geometry: Geometry, x: int, y: int) -> tuple[float, float]:
    """Model-image pixel to source pixel. Rejects padding and anything off the display."""
    model_w, model_h = geometry.model_wh
    left, top, right, bottom = geometry.padding
    if not (left <= x < model_w - right and top <= y < model_h - bottom):
        raise OutOfBounds(f"({x}, {y}) is in padding or outside the image")
    source_x = (x - left) / geometry.resize_xy[0]
    source_y = (y - top) / geometry.resize_xy[1]
    if not (0 <= source_x < geometry.source_wh[0] and 0 <= source_y < geometry.source_wh[1]):
        raise OutOfBounds(f"({x}, {y}) maps outside the display")
    return source_x, source_y


def model_to_os(geometry: Geometry, x: int, y: int) -> tuple[int, int]:
    source_x, source_y = model_to_source(geometry, x, y)
    return (geometry.origin_xy[0] + round_half_up(source_x / geometry.pixels_per_os_unit_xy[0]),
            geometry.origin_xy[1] + round_half_up(source_y / geometry.pixels_per_os_unit_xy[1]))


def os_to_model(geometry: Geometry, x: int, y: int) -> tuple[int, int]:
    """The model-image pixel that shows an OS point (the opposite of model_to_os)."""
    source_x = (x - geometry.origin_xy[0]) * geometry.pixels_per_os_unit_xy[0]
    source_y = (y - geometry.origin_xy[1]) * geometry.pixels_per_os_unit_xy[1]
    return (round_half_up(source_x * geometry.resize_xy[0]) + geometry.padding[0],
            round_half_up(source_y * geometry.resize_xy[1]) + geometry.padding[1])


def fit_model_size(source_wh: tuple[int, int], max_edge: int) -> tuple[int, int]:
    """The model-image size for a display: aspect ratio kept, long edge at most max_edge,
    never upscaled."""
    width, height = source_wh
    scale = min(1.0, max_edge / max(width, height))
    return max(1, round(width * scale)), max(1, round(height * scale))
