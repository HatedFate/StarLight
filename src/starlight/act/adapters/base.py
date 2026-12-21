"""What every real desktop adapter shares: turning one Command into primitive OS
events, and remembering which keys and buttons are held so they can be released.

An OS adapter implements the primitives (`_pointer_move`, `_button`, `_wheel`,
`_key`, `_text`, `_open`) plus `capture()` and `inspect()`. Everything in this
file is OS-independent and is tested with a recording subclass.
"""
from __future__ import annotations

import math
import time

from ...core.records import (Click, Command, Drag, Focus, Hold, Move, Open, Press, PressElement,
                        Release, Scroll, Type, TypeElement)

DRAG_STEPS = 8
DRAG_STEP_S = 0.012
SETTLE_S = 0.03        # between a pointer move and the button, and between click and typing

# Smooth input: the pointer travels to its target and text appears key by key, so a
# person watching can follow what is being done. Every figure is capped, because the
# input is sent on the session's own thread and a stop has to wait for it to finish.
STEP_S = 0.008         # between pointer positions: about 120 a second
TRAVEL_S = (0.10, 0.35)    # shortest and longest pointer travel
DRAG_S = (0.20, 0.50)
ARC = 0.06             # how far the path bows sideways, as a share of its length
ARC_MAX = 30.0
PRESS_S = 0.035        # a button is held this long, and this long passes before it
KEY_S = 0.026          # between typed characters, at most
TYPE_MAX_S = 0.9       # a whole text takes no longer than this; long text speeds up
TYPE_MAX_EVENTS = 60
SCROLL_TICKS = 8
SCROLL_TICK_S = 0.014


class BaseDesktop:
    blocking = True                    # capture() runs off the event loop
    smooth = False                     # glide, type and scroll at a pace a person can follow

    def __init__(self) -> None:
        self._held_keys: list[str] = []
        self._held_button: str | None = None
        self.last_input_s: float = 0.0     # time.monotonic() of the last event this adapter sent

    # ---- primitives an OS adapter implements; each returns True if the OS took it ----
    def _pointer_move(self, x: int, y: int) -> bool: raise NotImplementedError
    def _button(self, button: str, down: bool, x: int | None, y: int | None,
                count: int = 1) -> bool:
        """x, y of None means the pointer's current position."""
        raise NotImplementedError
    def _wheel(self, x: int, y: int, dx: int, dy: int) -> bool: raise NotImplementedError
    def _key(self, key: str, down: bool) -> bool: raise NotImplementedError
    def _text(self, text: str) -> bool: raise NotImplementedError
    def _open(self, target: str) -> bool: raise NotImplementedError

    def user_idle_s(self) -> float | None:
        """Seconds since the last input event the OS saw, or None if it cannot be read.
        The runtime compares this with last_input_s to notice the user taking over."""
        return None

    def pointer(self) -> tuple[float, float] | None:
        """Where the pointer is now, in OS points, or None if this adapter cannot tell."""
        return None

    def _sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    # ---- smooth input ---------------------------------------------------
    def _travel(self, x: int, y: int, span: tuple[float, float] = TRAVEL_S,
                arc: float = ARC) -> bool:
        """Move the pointer to x, y. With `smooth`, it travels there from where it is:
        slow at both ends, quick in the middle, along a slightly bowed path."""
        start = self.pointer() if self.smooth else None
        if start is None:
            return self._pointer_move(x, y)
        sx, sy = start
        distance = math.hypot(x - sx, y - sy)
        if distance < 3:
            return self._pointer_move(x, y)
        steps = max(2, int(min(span[1], span[0] + distance / 4000) / STEP_S))
        bow = min(ARC_MAX, distance * arc)
        nx, ny = -(y - sy) / distance, (x - sx) / distance      # sideways to the path
        ok = True
        for step in range(1, steps + 1):
            t = step / steps
            along = t * t * t * (t * (6 * t - 15) + 10)         # eases in and out
            side = bow * 4 * along * (1 - along)                # zero at both ends
            ok = self._pointer_move(round(sx + (x - sx) * along + nx * side),
                                    round(sy + (y - sy) * along + ny * side)) and ok
            if step < steps:
                self._sleep(STEP_S)
        return ok

    def _type(self, text: str) -> bool:
        """Type text. With `smooth`, it arrives a character at a time with a slightly
        uneven rhythm and a longer beat after a word; long text goes in larger pieces so
        the whole of it still takes under a second."""
        if not self.smooth or len(text) < 2:
            return self._text(text)
        size = -(-len(text) // TYPE_MAX_EVENTS)                 # characters per event
        pieces = [text[at:at + size] for at in range(0, len(text), size)]
        beat = min(KEY_S, TYPE_MAX_S / len(pieces))
        ok = True
        for index, piece in enumerate(pieces):
            ok = self._text(piece) and ok
            if index + 1 < len(pieces):
                self._sleep(beat * (1.6 if piece[-1] in " .,;:!?" else
                                    0.7 + 0.15 * ((index * 7) % 5)))
        return ok

    def _scroll(self, x: int, y: int, dx: int, dy: int) -> bool:
        """Turn the wheel. With `smooth`, in several ticks that start large and shrink,
        so the page glides to a stop instead of jumping."""
        if not self.smooth or max(abs(dx), abs(dy)) < 40:
            return self._wheel(x, y, dx, dy)
        weights = list(range(SCROLL_TICKS, 0, -1))
        total, ok, sent_x, sent_y, part = sum(weights), True, 0, 0, 0
        for index, weight in enumerate(weights):
            part += weight
            step_x, step_y = dx * part // total - sent_x, dy * part // total - sent_y
            sent_x, sent_y = sent_x + step_x, sent_y + step_y
            if step_x or step_y:
                ok = self._wheel(x, y, step_x, step_y) and ok
            if index + 1 < len(weights):
                self._sleep(SCROLL_TICK_S)
        return ok

    # ---- Desktop protocol ---------------------------------------------
    def send(self, command: Command, points: tuple[tuple[int, int], ...]) -> bool:
        try:
            return self._send(command, points)
        finally:
            self.last_input_s = time.monotonic()

    def _click(self, x: int, y: int, button: str = "left", count: int = 1) -> bool:
        ok = self._travel(x, y)
        self._sleep(PRESS_S if self.smooth else SETTLE_S)
        for n in range(1, count + 1):
            self._held_button = button
            ok = self._button(button, True, x, y, n) and ok
            if self.smooth:
                self._sleep(PRESS_S)                # a press that can be seen
            ok = self._button(button, False, x, y, n) and ok
            self._held_button = None
            if self.smooth and n < count:
                self._sleep(PRESS_S * 2)
        return ok

    def _send(self, command: Command, points) -> bool:
        if isinstance(command, Move):
            return self._travel(*points[0])
        if isinstance(command, Click):
            return self._click(*points[0], command.button, command.count)
        if isinstance(command, (Focus, PressElement)):
            return self._click(*points[0])
        if isinstance(command, TypeElement):
            ok = self._click(*points[0])
            self._sleep(SETTLE_S)
            return self._type(command.text) and ok
        if isinstance(command, Drag):
            (x1, y1), (x2, y2) = points
            ok = self._travel(x1, y1)
            self._sleep(SETTLE_S)
            self._held_button = "left"
            try:
                ok = self._button("left", True, x1, y1) and ok
                if self.smooth and self.pointer() is not None:
                    self._sleep(PRESS_S)
                    ok = self._travel(x2, y2, DRAG_S, arc=0.0) and ok    # straight, unhurried
                else:
                    for step in range(1, DRAG_STEPS + 1):
                        self._sleep(DRAG_STEP_S)
                        ok = self._pointer_move(x1 + (x2 - x1) * step // DRAG_STEPS,
                                                y1 + (y2 - y1) * step // DRAG_STEPS) and ok
                self._sleep(DRAG_STEP_S)
            finally:
                ok = self._button("left", False, x2, y2) and ok
                self._held_button = None
            return ok
        if isinstance(command, Scroll):
            ok = self._travel(*points[0])
            return self._scroll(*points[0], command.dx, command.dy) and ok
        if isinstance(command, Type):
            return self._type(command.text)
        if isinstance(command, Press):
            ok, pressed = True, []
            try:
                for key in command.keys:
                    pressed.append(key)
                    ok = self._key(key, True) and ok
            finally:
                for key in reversed(pressed):
                    ok = self._key(key, False) and ok
            return ok
        if isinstance(command, Hold):
            if command.key not in self._held_keys:
                self._held_keys.append(command.key)
            return self._key(command.key, True)
        if isinstance(command, Release):
            if command.key in self._held_keys:
                self._held_keys.remove(command.key)
            return self._key(command.key, False)
        if isinstance(command, Open):
            return self._open(command.target)
        raise ValueError(f"{type(command).__name__} is not an input command")

    def release_all(self) -> None:
        for key in reversed(self._held_keys):
            try:
                self._key(key, False)
            except Exception:
                pass
        self._held_keys.clear()
        if self._held_button is not None:
            try:
                self._button(self._held_button, False, None, None)
            except Exception:
                pass
            self._held_button = None
