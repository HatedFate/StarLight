"""The desktop adapter interface and the coordinate transform.

This module holds no OS-specific code. A real adapter for Windows, macOS or
Linux implements the Desktop protocol in its own module and is imported only
when the user opts in.
"""
from __future__ import annotations

import math
from typing import Protocol

from ..records import Command, Geometry, Observation


class Desktop(Protocol):
    blocking: bool   # True if capture() may block and must run off the event loop

    def capture(self) -> Observation:
        """Read pixels and metadata for the active display."""

    def inspect(self) -> Observation:
        """Cheap metadata only (window, modal, geometry, elements). image is None."""

    def send(self, command: Command, os_xy: tuple[int, int]) -> bool:
        """Inject one input. True means the OS acknowledged it."""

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
