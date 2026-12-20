"""Windows desktop adapter, using ctypes and nothing else.

STATUS: NOT TESTED. This file has never been executed. See docs/TESTING.md
before using it, and start in dry-run mode.

Scope: the primary display only. Capture is a GDI screen copy scaled to the
model size. Input is SendInput with absolute coordinates. There is no
accessibility tree, so ui_map is empty: targets are checked by pixel region
and foreground window, and a click is verified by a visible change at the
target.
"""
from __future__ import annotations

import ctypes
import sys
from ctypes import wintypes

from ...records import Click, Command, Geometry, Image, Observation

_SM_CXSCREEN, _SM_CYSCREEN = 0, 1
_SRCCOPY = 0x00CC0020
_HALFTONE = 4
_DIB_RGB_COLORS = 0
_INPUT_MOUSE = 0
_MOVE, _LEFTDOWN, _LEFTUP, _ABSOLUTE = 0x0001, 0x0002, 0x0004, 0x8000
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


class _INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("mi", _MOUSEINPUT)]


class WindowsDesktop:
    blocking = True          # capture() runs off the event loop

    def __init__(self, model_wh: tuple[int, int] = (640, 360)) -> None:
        if sys.platform != "win32":
            raise RuntimeError("WindowsDesktop only runs on Windows")
        self._user32 = user32 = ctypes.WinDLL("user32", use_last_error=True)
        self._gdi32 = gdi32 = ctypes.WinDLL("gdi32", use_last_error=True)
        handle = ctypes.c_void_p
        for function, restype, argtypes in (
                (user32.GetDC, handle, [handle]),
                (user32.ReleaseDC, ctypes.c_int, [handle, handle]),
                (user32.GetSystemMetrics, ctypes.c_int, [ctypes.c_int]),
                (user32.GetForegroundWindow, handle, []),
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
        self.model_wh = tuple(model_wh)
        self._button_may_be_down = False

    # ---- observation --------------------------------------------------
    def _geometry(self) -> Geometry:
        width = self._user32.GetSystemMetrics(_SM_CXSCREEN)
        height = self._user32.GetSystemMetrics(_SM_CYSCREEN)
        mw, mh = self.model_wh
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

    # ---- input --------------------------------------------------------
    def _mouse(self, flags: int, x: int = 0, y: int = 0) -> _INPUT:
        return _INPUT(_INPUT_MOUSE, _MOUSEINPUT(x, y, 0, flags, 0, 0))

    def send(self, command: Command, os_xy: tuple[int, int]) -> bool:
        if not isinstance(command, Click):
            raise ValueError("WindowsDesktop only sends clicks")
        width = self._user32.GetSystemMetrics(_SM_CXSCREEN)
        height = self._user32.GetSystemMetrics(_SM_CYSCREEN)
        if not (0 <= os_xy[0] < width and 0 <= os_xy[1] < height):
            raise ValueError("click is outside the primary display")
        x = round(os_xy[0] * 65535 / max(1, width - 1))      # absolute units are 0..65535
        y = round(os_xy[1] * 65535 / max(1, height - 1))
        events = (_INPUT * 3)(self._mouse(_MOVE | _ABSOLUTE, x, y),
                              self._mouse(_LEFTDOWN), self._mouse(_LEFTUP))
        sent = self._user32.SendInput(3, events, ctypes.sizeof(_INPUT))
        self._button_may_be_down = sent == 2                  # down went out, up did not
        return sent == 3

    def release_all(self) -> None:
        if self._button_may_be_down:
            events = (_INPUT * 1)(self._mouse(_LEFTUP))
            self._user32.SendInput(1, events, ctypes.sizeof(_INPUT))
            self._button_may_be_down = False
