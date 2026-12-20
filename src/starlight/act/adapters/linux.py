"""Linux desktop adapter for X11 sessions, using ctypes on libX11 and libXtst.

STATUS: NOT TESTED. This file has never been executed. See docs/TESTING.md
before using it, and start in dry-run mode.

Scope: the default X screen. Capture is XGetImage of the root window, resized
in Python. Input is the XTest extension. The foreground window is
_NET_ACTIVE_WINDOW. There is no accessibility tree, so ui_map is empty.

Wayland is not supported: under Wayland, X11 calls see only XWayland clients,
so capture comes back black and input reaches nothing. A Wayland adapter needs
the xdg-desktop-portal ScreenCast and RemoteDesktop interfaces (D-Bus, PipeWire,
libei), which the standard library cannot reach. This adapter refuses to start
in a Wayland session unless STARLIGHT_ALLOW_XWAYLAND=1 is set.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import os
import subprocess
import sys

from ...capture.imaging import resize_nearest
from ...core.records import Geometry, Image, Observation
from ..desktop import fit_model_size
from .base import BaseDesktop

_ZPIXMAP = 2
_ALL_PLANES = 0xFFFFFFFFFFFFFFFF
_BUTTONS = {"left": 1, "middle": 2, "right": 3}
_SHIFT_KEYSYM = 0xFFE1
KEYSYMS = {"ctrl": 0xFFE3, "alt": 0xFFE9, "shift": _SHIFT_KEYSYM, "cmd": 0xFFEB,
           "enter": 0xFF0D, "tab": 0xFF09, "space": 0x20, "backspace": 0xFF08,
           "delete": 0xFFFF, "esc": 0xFF1B, "up": 0xFF52, "down": 0xFF54, "left": 0xFF51,
           "right": 0xFF53, "home": 0xFF50, "end": 0xFF57, "pageup": 0xFF55,
           "pagedown": 0xFF56, "insert": 0xFF63,
           **{f"f{n}": 0xFFBD + n for n in range(1, 13)}}


def keysym_for(key: str) -> int:
    """Canonical key name -> X keysym. Printable ASCII keys are their own code point."""
    return KEYSYMS[key] if key in KEYSYMS else ord(key)


def keysym_for_char(char: str) -> int:
    code = ord(char)
    return code if 0x20 <= code <= 0xFF else 0x01000000 + code


class _XImage(ctypes.Structure):
    _fields_ = [("width", ctypes.c_int), ("height", ctypes.c_int), ("xoffset", ctypes.c_int),
                ("format", ctypes.c_int), ("data", ctypes.POINTER(ctypes.c_char)),
                ("byte_order", ctypes.c_int), ("bitmap_unit", ctypes.c_int),
                ("bitmap_bit_order", ctypes.c_int), ("bitmap_pad", ctypes.c_int),
                ("depth", ctypes.c_int), ("bytes_per_line", ctypes.c_int),
                ("bits_per_pixel", ctypes.c_int), ("red_mask", ctypes.c_ulong),
                ("green_mask", ctypes.c_ulong), ("blue_mask", ctypes.c_ulong)]


class LinuxDesktop(BaseDesktop):
    def __init__(self, max_edge: int = 1280) -> None:
        if not sys.platform.startswith("linux"):
            raise RuntimeError("LinuxDesktop only runs on Linux")
        if (os.environ.get("XDG_SESSION_TYPE") == "wayland" or os.environ.get("WAYLAND_DISPLAY")) \
                and os.environ.get("STARLIGHT_ALLOW_XWAYLAND") != "1":
            raise RuntimeError(
                "this is a Wayland session, which the X11 adapter cannot capture or control. "
                "Log in to an X11 (Xorg) session instead")
        super().__init__()
        x11_name, xtst_name = ctypes.util.find_library("X11"), ctypes.util.find_library("Xtst")
        if not x11_name or not xtst_name:
            raise RuntimeError("libX11 and libXtst are required (packages libx11-6, libxtst6)")
        self._x = x = ctypes.CDLL(x11_name)
        self._xtst = xtst = ctypes.CDLL(xtst_name)
        p, ul, i, u = ctypes.c_void_p, ctypes.c_ulong, ctypes.c_int, ctypes.c_uint
        for lib, name, restype, argtypes in (
                (x, "XOpenDisplay", p, [ctypes.c_char_p]),
                (x, "XDefaultScreen", i, [p]), (x, "XRootWindow", ul, [p, i]),
                (x, "XDisplayWidth", i, [p, i]), (x, "XDisplayHeight", i, [p, i]),
                (x, "XGetImage", ctypes.POINTER(_XImage), [p, ul, i, i, u, u, ul, i]),
                (x, "XFree", i, [p]), (x, "XFlush", i, [p]), (x, "XSync", i, [p, i]),
                (x, "XInternAtom", ul, [p, ctypes.c_char_p, i]),
                (x, "XGetWindowProperty", i,
                 [p, ul, ul, ctypes.c_long, ctypes.c_long, i, ul, ctypes.POINTER(ul),
                  ctypes.POINTER(i), ctypes.POINTER(ul), ctypes.POINTER(ul),
                  ctypes.POINTER(ctypes.POINTER(ctypes.c_ubyte))]),
                (x, "XKeysymToKeycode", ctypes.c_ubyte, [p, ul]),
                (x, "XkbKeycodeToKeysym", ul, [p, ctypes.c_ubyte, u, u]),
                (x, "XDisplayKeycodes", i, [p, ctypes.POINTER(i), ctypes.POINTER(i)]),
                (x, "XChangeKeyboardMapping", i, [p, i, i, ctypes.POINTER(ul), i]),
                (xtst, "XTestQueryExtension", i,
                 [p, ctypes.POINTER(i), ctypes.POINTER(i), ctypes.POINTER(i), ctypes.POINTER(i)]),
                (xtst, "XTestFakeMotionEvent", i, [p, i, i, i, ul]),
                (xtst, "XTestFakeButtonEvent", i, [p, u, i, ul]),
                (xtst, "XTestFakeKeyEvent", i, [p, u, i, ul])):
            function = getattr(lib, name)
            function.restype, function.argtypes = restype, argtypes
        self._display = x.XOpenDisplay(None)
        if not self._display:
            raise RuntimeError("cannot open the X display (is DISPLAY set?)")
        ignore = ctypes.c_int()
        if not xtst.XTestQueryExtension(self._display, *(ctypes.byref(ignore),) * 4):
            raise RuntimeError("the X server has no XTest extension")
        self._screen = x.XDefaultScreen(self._display)
        self._root = x.XRootWindow(self._display, self._screen)
        self._active_atom = x.XInternAtom(self._display, b"_NET_ACTIVE_WINDOW", 0)
        low, high = ctypes.c_int(), ctypes.c_int()
        x.XDisplayKeycodes(self._display, ctypes.byref(low), ctypes.byref(high))
        self._scratch_keycode = high.value           # remapped for characters with no key
        self.max_edge = max_edge
        self._xss = None
        name = ctypes.util.find_library("Xss")
        if name:
            try:
                self._xss = ctypes.CDLL(name)
            except OSError:
                pass

    # ---- observation --------------------------------------------------
    def _size(self) -> tuple[int, int]:
        return (self._x.XDisplayWidth(self._display, self._screen),
                self._x.XDisplayHeight(self._display, self._screen))

    def _geometry(self) -> Geometry:
        source = self._size()
        model = fit_model_size(source, self.max_edge)
        return Geometry(f"x11:{self._screen}", (0, 0), source, model,
                        (model[0] / source[0], model[1] / source[1]), (0, 0, 0, 0), (1.0, 1.0))

    def _window_id(self) -> str:
        x = self._x
        kind, fmt = ctypes.c_ulong(), ctypes.c_int()
        count, left = ctypes.c_ulong(), ctypes.c_ulong()
        data = ctypes.POINTER(ctypes.c_ubyte)()
        status = x.XGetWindowProperty(self._display, self._root, self._active_atom, 0, 1, 0, 0,
                                      ctypes.byref(kind), ctypes.byref(fmt), ctypes.byref(count),
                                      ctypes.byref(left), ctypes.byref(data))
        window = 0
        if status == 0 and data and count.value:
            window = ctypes.cast(data, ctypes.POINTER(ctypes.c_ulong))[0]
        if data:
            x.XFree(data)
        return f"xid:{window}"

    def inspect(self) -> Observation:
        return Observation(None, self._window_id(), self._geometry())

    def capture(self) -> Observation:
        geometry = self._geometry()
        width, height = geometry.source_wh
        pointer = self._x.XGetImage(self._display, self._root, 0, 0, width, height,
                                    _ALL_PLANES, _ZPIXMAP)
        if not pointer:
            raise OSError("XGetImage failed")
        try:
            image = pointer.contents
            bpp = image.bits_per_pixel // 8
            if bpp not in (3, 4):
                raise OSError(f"unsupported X image depth ({image.bits_per_pixel} bits)")
            stride = image.bytes_per_line
            raw = ctypes.string_at(image.data, stride * height)
            # Little-endian 24/32-bit TrueColor is B, G, R[, X]; big-endian is the reverse.
            order = (2, 1, 0) if image.byte_order == 0 else (bpp - 3, bpp - 2, bpp - 1)
        finally:
            self._x.XFree(pointer.contents.data)
            self._x.XFree(pointer)
        rgb = resize_nearest(raw, (width, height), stride, bpp, order, geometry.model_wh)
        return Observation(Image(geometry.model_wh, 3, rgb), self._window_id(), geometry)

    # ---- input primitives ---------------------------------------------
    def user_idle_s(self) -> float | None:
        """Needs libXss (the screen-saver extension); None without it."""
        if self._xss is None:
            return None

        class Info(ctypes.Structure):
            _fields_ = [("window", ctypes.c_ulong), ("state", ctypes.c_int),
                        ("kind", ctypes.c_int), ("til_or_since", ctypes.c_ulong),
                        ("idle", ctypes.c_ulong), ("eventMask", ctypes.c_ulong)]

        try:
            self._xss.XScreenSaverQueryInfo.argtypes = [ctypes.c_void_p, ctypes.c_ulong,
                                                        ctypes.POINTER(Info)]
            info = Info()
            if not self._xss.XScreenSaverQueryInfo(self._display, self._root,
                                                   ctypes.byref(info)):
                return None
            return info.idle / 1000.0
        except (AttributeError, OSError):
            return None

    def _flush(self, ok) -> bool:
        self._x.XFlush(self._display)
        return bool(ok)

    def _pointer_move(self, x: int, y: int) -> bool:
        return self._flush(self._xtst.XTestFakeMotionEvent(self._display, self._screen, x, y, 0))

    def _button(self, button: str, down: bool, x: int | None, y: int | None,
                count: int = 1) -> bool:
        return self._flush(self._xtst.XTestFakeButtonEvent(
            self._display, _BUTTONS[button], 1 if down else 0, 0))

    def _wheel(self, x: int, y: int, dx: int, dy: int) -> bool:
        # X scrolls in whole notches through buttons 4 (up), 5 (down), 6 (left), 7 (right).
        ok = True
        for amount, negative, positive in ((dy, 4, 5), (dx, 6, 7)):
            if not amount:
                continue
            button = positive if amount > 0 else negative
            for _ in range(max(1, round(abs(amount) / 120))):
                ok = self._xtst.XTestFakeButtonEvent(self._display, button, 1, 0) and ok
                ok = self._xtst.XTestFakeButtonEvent(self._display, button, 0, 0) and ok
        return self._flush(ok)

    def _keycode(self, keysym: int) -> int:
        return self._x.XKeysymToKeycode(self._display, keysym)

    def _key(self, key: str, down: bool) -> bool:
        code = self._keycode(keysym_for(key))
        if not code:
            return False
        return self._flush(self._xtst.XTestFakeKeyEvent(self._display, code, 1 if down else 0, 0))

    def _tap(self, code: int, shift: bool) -> bool:
        fake = self._xtst.XTestFakeKeyEvent
        shift_code = self._keycode(_SHIFT_KEYSYM)
        ok = True
        if shift:
            ok = fake(self._display, shift_code, 1, 0) and ok
        ok = fake(self._display, code, 1, 0) and ok
        ok = fake(self._display, code, 0, 0) and ok
        if shift:
            ok = fake(self._display, shift_code, 0, 0) and ok
        return bool(ok)

    def _text(self, text: str) -> bool:
        x, ok, remapped = self._x, True, False
        try:
            for char in text:
                keysym = keysym_for_char(char)
                code = self._keycode(keysym)
                if code and x.XkbKeycodeToKeysym(self._display, code, 0, 0) == keysym:
                    ok = self._tap(code, False) and ok
                elif code and x.XkbKeycodeToKeysym(self._display, code, 0, 1) == keysym:
                    ok = self._tap(code, True) and ok
                else:                                 # no key types it: borrow a spare keycode
                    symbols = (ctypes.c_ulong * 1)(keysym)
                    x.XChangeKeyboardMapping(self._display, self._scratch_keycode, 1, symbols, 1)
                    x.XSync(self._display, 0)
                    remapped = True
                    ok = self._tap(self._scratch_keycode, False) and ok
                x.XFlush(self._display)
                self._sleep(0.002)
        finally:
            if remapped:
                symbols = (ctypes.c_ulong * 1)(0)
                x.XChangeKeyboardMapping(self._display, self._scratch_keycode, 1, symbols, 1)
                x.XSync(self._display, 0)
        return ok

    def _open(self, target: str) -> bool:
        if target.startswith("-"):
            return False
        if "://" in target or target.startswith(("/", "~")):
            argv = ["xdg-open", os.path.expanduser(target)]
        else:
            argv = ["gtk-launch", target]            # a desktop-entry name, e.g. firefox
        try:
            return subprocess.run(argv, capture_output=True, timeout=10).returncode == 0
        except (OSError, subprocess.SubprocessError):
            return False
