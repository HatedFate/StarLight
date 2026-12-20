"""Windows desktop adapter, using ctypes and nothing else.

STATUS: NOT TESTED. This file has never been executed. See docs/TESTING.md
before using it, and start in dry-run mode.

Scope: the primary display only. Capture is a GDI screen copy scaled to the
model size. Input is SendInput: absolute pointer coordinates, virtual-key
events for chords and Unicode events for text. There is no accessibility
tree, so ui_map is empty: targets are checked by pixel region and foreground
window, and an action is verified by a visible change.

SendInput cannot reach windows of a higher integrity level (an elevated app,
the UAC prompt, the lock screen) and does not say so: such input is silently
dropped and ends as an unknown outcome.
"""
from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

import os
import time

from ...core.records import Geometry, Image, Observation
from ..desktop import fit_model_size
from .base import BaseDesktop

_SM_CXSCREEN, _SM_CYSCREEN = 0, 1
_SRCCOPY = 0x00CC0020
_HALFTONE = 4
_DIB_RGB_COLORS = 0
_INPUT_MOUSE, _INPUT_KEYBOARD = 0, 1
_MOVE, _ABSOLUTE, _WHEEL, _HWHEEL = 0x0001, 0x8000, 0x0800, 0x1000
_BUTTONS = {"left": (0x0002, 0x0004), "right": (0x0008, 0x0010), "middle": (0x0020, 0x0040)}
_KEYUP, _UNICODE, _EXTENDED = 0x0002, 0x0004, 0x0001
_TAG = 0x53544C54                      # "STLT": dwExtraInfo of events this adapter sent
VK = {"ctrl": 0x11, "alt": 0x12, "shift": 0x10, "cmd": 0x5B, "enter": 0x0D, "tab": 0x09,
      "space": 0x20, "backspace": 0x08, "delete": 0x2E, "esc": 0x1B, "up": 0x26, "down": 0x28,
      "left": 0x25, "right": 0x27, "home": 0x24, "end": 0x23, "pageup": 0x21, "pagedown": 0x22,
      "insert": 0x2D, "`": 0xC0, "-": 0xBD, "=": 0xBB, "[": 0xDB, "]": 0xDD, "\\": 0xDC,
      ";": 0xBA, "'": 0xDE, ",": 0xBC, ".": 0xBE, "/": 0xBF,
      **{chr(c): c - 32 for c in range(ord("a"), ord("z") + 1)},
      **{str(d): 0x30 + d for d in range(10)},
      **{f"f{n}": 0x6F + n for n in range(1, 13)}}
_EXTENDED_KEYS = {"up", "down", "left", "right", "home", "end", "pageup", "pagedown", "insert",
                  "delete", "cmd"}
_PER_MONITOR_AWARE_V2 = -4


class _BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [("biSize", wintypes.DWORD), ("biWidth", wintypes.LONG),
                ("biHeight", wintypes.LONG), ("biPlanes", wintypes.WORD),
                ("biBitCount", wintypes.WORD), ("biCompression", wintypes.DWORD),
                ("biSizeImage", wintypes.DWORD), ("biXPelsPerMeter", wintypes.LONG),
                ("biYPelsPerMeter", wintypes.LONG), ("biClrUsed", wintypes.DWORD),
                ("biClrImportant", wintypes.DWORD)]


class _MOUSEINPUT(ctypes.Structure):
    _fields_ = [("dx", wintypes.LONG), ("dy", wintypes.LONG), ("mouseData", wintypes.DWORD),
                ("dwFlags", wintypes.DWORD), ("time", wintypes.DWORD),
                ("dwExtraInfo", ctypes.c_size_t)]


class _KEYBDINPUT(ctypes.Structure):
    _fields_ = [("wVk", wintypes.WORD), ("wScan", wintypes.WORD), ("dwFlags", wintypes.DWORD),
                ("time", wintypes.DWORD), ("dwExtraInfo", ctypes.c_size_t)]


class _HARDWAREINPUT(ctypes.Structure):
    _fields_ = [("uMsg", wintypes.DWORD), ("wParamL", wintypes.WORD), ("wParamH", wintypes.WORD)]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", _MOUSEINPUT), ("ki", _KEYBDINPUT), ("hi", _HARDWAREINPUT)]


class _INPUT(ctypes.Structure):
    # The union matters: SendInput rejects a cbSize that is not the size of the full INPUT.
    _anonymous_ = ("u",)
    _fields_ = [("type", wintypes.DWORD), ("u", _INPUTUNION)]


class _LASTINPUTINFO(ctypes.Structure):
    _fields_ = [("cbSize", wintypes.UINT), ("dwTime", wintypes.DWORD)]


def tap_chord(*keys: str) -> bool:
    """Press and release a chord of canonical key names (e.g. "cmd", "h") with SendInput.
    For callers outside a session, such as the app's voice-typing shortcut."""
    user32 = ctypes.WinDLL("user32", use_last_error=True)

    def event(key: str, up: bool) -> _INPUT:
        item = _INPUT(type=_INPUT_KEYBOARD)
        item.ki = _KEYBDINPUT(VK[key], 0, (_KEYUP if up else 0)
                              | (_EXTENDED if key in _EXTENDED_KEYS else 0), 0, _TAG)
        return item
    sequence = [event(k, False) for k in keys] + [event(k, True) for k in reversed(keys)]
    array = (_INPUT * len(sequence))(*sequence)
    return user32.SendInput(len(sequence), array, ctypes.sizeof(_INPUT)) == len(sequence)


class WindowsDesktop(BaseDesktop):
    def __init__(self, max_edge: int = 1280) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WindowsDesktop only runs on Windows")
        super().__init__()
        self._user32 = user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._gdi32 = gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
        handle = ctypes.c_void_p
        for function, restype, argtypes in (
                (user32.GetDC, handle, [handle]),
                (user32.ReleaseDC, ctypes.c_int, [handle, handle]),
                (user32.GetSystemMetrics, ctypes.c_int, [ctypes.c_int]),
                (user32.GetForegroundWindow, handle, []),
                (user32.GetLastInputInfo, wintypes.BOOL, [ctypes.POINTER(_LASTINPUTINFO)]),
                (user32.SendInput, wintypes.UINT,
                 [wintypes.UINT, ctypes.POINTER(_INPUT), ctypes.c_int]),
                (gdi32.CreateCompatibleDC, handle, [handle]),
                (gdi32.CreateCompatibleBitmap, handle, [handle, ctypes.c_int, ctypes.c_int]),
                (gdi32.SelectObject, handle, [handle, handle]),
                (gdi32.SetStretchBltMode, ctypes.c_int, [handle, ctypes.c_int]),
                (gdi32.StretchBlt, wintypes.BOOL,
                 [handle, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, handle,
                  ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.DWORD]),
                (gdi32.GetDIBits, ctypes.c_int,
                 [handle, handle, wintypes.UINT, wintypes.UINT, ctypes.c_void_p,
                  ctypes.POINTER(_BITMAPINFOHEADER), wintypes.UINT]),
                (gdi32.DeleteObject, wintypes.BOOL, [handle]),
                (gdi32.DeleteDC, wintypes.BOOL, [handle])):
            function.restype, function.argtypes = restype, argtypes
        try:    # physical pixels everywhere, so one OS unit is one pixel
            user32.SetProcessDpiAwarenessContext.restype = wintypes.BOOL
            user32.SetProcessDpiAwarenessContext.argtypes = [handle]
            user32.SetProcessDpiAwarenessContext(handle(_PER_MONITOR_AWARE_V2))
        except AttributeError:
            pass                                    # older Windows: coordinates may be scaled
        self.max_edge = max_edge
        self._kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._kernel32.GetTickCount.restype = wintypes.DWORD

    # ---- observation --------------------------------------------------
    def _geometry(self) -> Geometry:
        width = self._user32.GetSystemMetrics(_SM_CXSCREEN)
        height = self._user32.GetSystemMetrics(_SM_CYSCREEN)
        mw, mh = fit_model_size((width, height), self.max_edge)
        return Geometry("primary", (0, 0), (width, height), (mw, mh),
                        (mw / width, mh / height), (0, 0, 0, 0), (1.0, 1.0))

    def _window_id(self) -> str:
        return f"hwnd:{self._user32.GetForegroundWindow() or 0}"

    def inspect(self) -> Observation:
        return Observation(None, self._window_id(), self._geometry())

    def capture(self) -> Observation:
        user32, gdi32 = self._user32, self._gdi32
        geometry = self._geometry()
        (width, height), (mw, mh) = geometry.source_wh, geometry.model_wh
        screen = user32.GetDC(None)
        if not screen:
            raise OSError("GetDC failed")
        memory = bitmap = previous = None
        try:
            memory = gdi32.CreateCompatibleDC(screen)
            bitmap = gdi32.CreateCompatibleBitmap(screen, mw, mh)
            if not memory or not bitmap:
                raise OSError("could not create the capture bitmap")
            previous = gdi32.SelectObject(memory, bitmap)
            gdi32.SetStretchBltMode(memory, _HALFTONE)
            if not gdi32.StretchBlt(memory, 0, 0, mw, mh, screen, 0, 0, width, height, _SRCCOPY):
                raise OSError("StretchBlt failed")
            gdi32.SelectObject(memory, previous)
            previous = None
            header = _BITMAPINFOHEADER(ctypes.sizeof(_BITMAPINFOHEADER), mw, -mh, 1, 32, 0)
            buffer = ctypes.create_string_buffer(mw * mh * 4)
            if gdi32.GetDIBits(memory, bitmap, 0, mh, buffer, ctypes.byref(header),
                               _DIB_RGB_COLORS) != mh:
                raise OSError("GetDIBits failed")
        finally:
            if previous:
                gdi32.SelectObject(memory, previous)
            if bitmap:
                gdi32.DeleteObject(bitmap)
            if memory:
                gdi32.DeleteDC(memory)
            user32.ReleaseDC(None, screen)
        bgra = buffer.raw
        rgb = bytearray(mw * mh * 3)
        rgb[0::3], rgb[1::3], rgb[2::3] = bgra[2::4], bgra[1::4], bgra[0::4]
        return Observation(Image((mw, mh), 3, bytes(rgb)), self._window_id(), geometry)

    # ---- input primitives ---------------------------------------------
    def user_idle_s(self) -> float | None:
        """Seconds since the last input of any origin. SendInput counts too; the runtime
        only treats input later than our own last event as the user's."""
        info = _LASTINPUTINFO(ctypes.sizeof(_LASTINPUTINFO), 0)
        if not self._user32.GetLastInputInfo(ctypes.byref(info)):
            return None
        return ((self._kernel32.GetTickCount() - info.dwTime) & 0xFFFFFFFF) / 1000.0

    def _send_inputs(self, *inputs: _INPUT) -> bool:
        array = (_INPUT * len(inputs))(*inputs)
        return self._user32.SendInput(len(inputs), array, ctypes.sizeof(_INPUT)) == len(inputs)

    def _mouse(self, flags: int, x: int = 0, y: int = 0, data: int = 0) -> _INPUT:
        item = _INPUT(type=_INPUT_MOUSE)
        item.mi = _MOUSEINPUT(x, y, data & 0xFFFFFFFF, flags, 0, _TAG)
        return item

    def _keyboard(self, vk: int, scan: int, flags: int) -> _INPUT:
        item = _INPUT(type=_INPUT_KEYBOARD)
        item.ki = _KEYBDINPUT(vk, scan, flags, 0, _TAG)
        return item

    def _absolute(self, x: int, y: int) -> tuple[int, int]:
        width = self._user32.GetSystemMetrics(_SM_CXSCREEN)
        height = self._user32.GetSystemMetrics(_SM_CYSCREEN)
        if not (0 <= x < width and 0 <= y < height):
            raise ValueError("point is outside the primary display")
        return (round(x * 65535 / max(1, width - 1)),          # absolute units are 0..65535
                round(y * 65535 / max(1, height - 1)))

    def _pointer_move(self, x: int, y: int) -> bool:
        return self._send_inputs(self._mouse(_MOVE | _ABSOLUTE, *self._absolute(x, y)))

    def _button(self, button: str, down: bool, x: int | None, y: int | None,
                count: int = 1) -> bool:
        # Windows counts double clicks itself from timing and position.
        return self._send_inputs(self._mouse(_BUTTONS[button][0 if down else 1]))

    def _wheel(self, x: int, y: int, dx: int, dy: int) -> bool:
        # 120 is one notch on both sides. Windows counts up and right as positive.
        inputs = []
        if dy:
            inputs.append(self._mouse(_WHEEL, data=-dy))
        if dx:
            inputs.append(self._mouse(_HWHEEL, data=dx))
        return self._send_inputs(*inputs)

    def _key(self, key: str, down: bool) -> bool:
        flags = (0 if down else _KEYUP) | (_EXTENDED if key in _EXTENDED_KEYS else 0)
        return self._send_inputs(self._keyboard(VK[key], 0, flags))

    def _text(self, text: str) -> bool:
        units = text.encode("utf-16-le")
        ok = True
        for index in range(0, len(units), 2):       # surrogate halves go as two events
            code = int.from_bytes(units[index:index + 2], "little")
            ok = self._send_inputs(self._keyboard(0, code, _UNICODE),
                                   self._keyboard(0, code, _UNICODE | _KEYUP)) and ok
            if index % 40 == 38:
                time.sleep(0.002)
        return ok

    def _open(self, target: str) -> bool:
        if target.startswith(("-", "/")):
            return False
        os.startfile(target)                         # ShellExecute "open"; never a shell line
        return True
