"""What every real desktop adapter shares: turning one Command into primitive OS
events, and remembering which keys and buttons are held so they can be released.

An OS adapter implements the primitives (`_pointer_move`, `_button`, `_wheel`,
`_key`, `_text`, `_open`) plus `capture()` and `inspect()`. Everything in this
file is OS-independent and is tested with a recording subclass.
"""
from __future__ import annotations

import time

from ...core.records import (Click, Command, Drag, Focus, Hold, Move, Open, Press, PressElement,
                        Release, Scroll, Type, TypeElement)

DRAG_STEPS = 8
DRAG_STEP_S = 0.012
SETTLE_S = 0.03        # between a pointer move and the button, and between click and typing


class BaseDesktop:
    blocking = True                    # capture() runs off the event loop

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

    def _sleep(self, seconds: float) -> None:
        time.sleep(seconds)

    # ---- Desktop protocol ---------------------------------------------
    def send(self, command: Command, points: tuple[tuple[int, int], ...]) -> bool:
        try:
            return self._send(command, points)
        finally:
            self.last_input_s = time.monotonic()

    def _click(self, x: int, y: int, button: str = "left", count: int = 1) -> bool:
        ok = self._pointer_move(x, y)
        self._sleep(SETTLE_S)
        for n in range(1, count + 1):
            self._held_button = button
            ok = self._button(button, True, x, y, n) and ok
            ok = self._button(button, False, x, y, n) and ok
            self._held_button = None
        return ok

    def _send(self, command: Command, points) -> bool:
        if isinstance(command, Move):
            return self._pointer_move(*points[0])
        if isinstance(command, Click):
            return self._click(*points[0], command.button, command.count)
        if isinstance(command, (Focus, PressElement)):
            return self._click(*points[0])
        if isinstance(command, TypeElement):
            ok = self._click(*points[0])
            self._sleep(SETTLE_S)
            return self._text(command.text) and ok
        if isinstance(command, Drag):
            (x1, y1), (x2, y2) = points
            ok = self._pointer_move(x1, y1)
            self._sleep(SETTLE_S)
            self._held_button = "left"
            try:
                ok = self._button("left", True, x1, y1) and ok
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
            ok = self._pointer_move(*points[0])
            return self._wheel(*points[0], command.dx, command.dy) and ok
        if isinstance(command, Type):
            return self._text(command.text)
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
