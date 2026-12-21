"""macOS desktop adapter, using ctypes on the system frameworks and nothing else.

STATUS: the parts that need no permission (display geometry, foreground window,
idle time, image scaling, key mapping) are tested on macOS 27. Capturing the
screen and posting input need Screen Recording and input-control permission for
the app that runs Python (Terminal, VS Code, ...); those two paths have NOT been
run. See docs/TESTING.md, and start in dry-run mode.

Scope: the main display. Capture is CGDisplayCreateImage scaled by CoreGraphics;
if that returns nothing (Apple has removed it from the SDK and may stop serving
it), the `screencapture` tool is used instead, which is slower. Input is Quartz
events posted at the HID tap, in global points. There is no accessibility tree
yet, so ui_map is empty and a sheet or dialog is seen only as a changed
foreground window or changed pixels.
"""
from __future__ import annotations

import ctypes
import os
import subprocess
import sys
import tempfile

from ...core.records import Geometry, Image, Observation, UIElement
from ..desktop import fit_model_size
from .base import BaseDesktop

_FRAMEWORK = "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
_HID_TAP = 0
_HID_STATE = 1
_ANY_INPUT = 0xFFFFFFFF
_CLICK_STATE_FIELD = 1
_USER_DATA_FIELD = 42
_TAG = 0x53544C54                      # "STLT": marks events this adapter posted
_NUMBER_SINT64 = 4
_UTF8 = 0x08000100
_SKIP_LAST = 5                         # kCGImageAlphaNoneSkipLast: R, G, B, unused
_INTERPOLATION_MEDIUM = 4

_MOUSE = {"left": (1, 2, 6, 0), "right": (3, 4, 7, 1), "middle": (25, 26, 27, 2)}   # down, up, drag, button
_MOVED = 5
_FLAGS = {"shift": 0x20000, "ctrl": 0x40000, "alt": 0x80000, "cmd": 0x100000}
KEYCODES = {
    "a": 0, "s": 1, "d": 2, "f": 3, "h": 4, "g": 5, "z": 6, "x": 7, "c": 8, "v": 9, "b": 11,
    "q": 12, "w": 13, "e": 14, "r": 15, "y": 16, "t": 17, "1": 18, "2": 19, "3": 20, "4": 21,
    "6": 22, "5": 23, "=": 24, "9": 25, "7": 26, "-": 27, "8": 28, "0": 29, "]": 30, "o": 31,
    "u": 32, "[": 33, "i": 34, "p": 35, "enter": 36, "l": 37, "j": 38, "'": 39, "k": 40,
    ";": 41, "\\": 42, ",": 43, "/": 44, "n": 45, "m": 46, ".": 47, "tab": 48, "space": 49,
    "`": 50, "backspace": 51, "esc": 53, "cmd": 55, "shift": 56, "alt": 58, "ctrl": 59,
    "f1": 122, "f2": 120, "f3": 99, "f4": 118, "f5": 96, "f6": 97, "f7": 98, "f8": 100,
    "f9": 101, "f10": 109, "f11": 103, "f12": 111, "insert": 114, "home": 115, "pageup": 116,
    "delete": 117, "end": 119, "pagedown": 121, "left": 123, "right": 124, "down": 125,
    "up": 126,
}


class _Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class _Rect(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double),
                ("w", ctypes.c_double), ("h", ctypes.c_double)]


def _load():
    lib = ctypes.CDLL(_FRAMEWORK)
    p, u32, i32, i64, size, boolean, dbl = (ctypes.c_void_p, ctypes.c_uint32, ctypes.c_int32,
                                            ctypes.c_int64, ctypes.c_size_t, ctypes.c_bool,
                                            ctypes.c_double)
    signatures = {
        "CGMainDisplayID": (u32, []),
        "CGDisplayBounds": (_Rect, [u32]),
        "CGDisplayCreateImage": (p, [u32]),
        "CGImageGetWidth": (size, [p]), "CGImageGetHeight": (size, [p]),
        "CGImageRelease": (None, [p]),
        "CGColorSpaceCreateDeviceRGB": (p, []), "CGColorSpaceRelease": (None, [p]),
        "CGBitmapContextCreate": (p, [p, size, size, size, size, p, u32]),
        "CGBitmapContextCreateImage": (p, [p]),
        "CGContextSetInterpolationQuality": (None, [p, i32]),
        "CGContextDrawImage": (None, [p, _Rect, p]),
        "CGContextRelease": (None, [p]),
        "CGImageSourceCreateWithData": (p, [p, p]),
        "CGImageSourceCreateImageAtIndex": (p, [p, size, p]),
        "CGPreflightScreenCaptureAccess": (boolean, []),
        "CGRequestScreenCaptureAccess": (boolean, []),
        "CGPreflightPostEventAccess": (boolean, []),
        "CGRequestPostEventAccess": (boolean, []),
        "CGEventCreate": (p, [p]), "CGEventGetLocation": (_Point, [p]),
        "CGEventCreateMouseEvent": (p, [p, u32, _Point, u32]),
        "CGEventCreateScrollWheelEvent2": (p, [p, u32, u32, i32, i32, i32]),
        "CGEventCreateKeyboardEvent": (p, [p, ctypes.c_uint16, boolean]),
        "CGEventKeyboardSetUnicodeString": (None, [p, ctypes.c_ulong,
                                                   ctypes.POINTER(ctypes.c_uint16)]),
        "CGEventSetFlags": (None, [p, ctypes.c_uint64]),
        "CGEventSetIntegerValueField": (None, [p, u32, i64]),
        "CGEventPost": (None, [u32, p]),
        "CGEventSourceSecondsSinceLastEventType": (dbl, [i32, u32]),
        "CGWindowListCopyWindowInfo": (p, [u32, u32]),
        "CFArrayGetCount": (ctypes.c_long, [p]),
        "CFArrayGetValueAtIndex": (p, [p, ctypes.c_long]),
        "CFDictionaryGetValue": (p, [p, p]),
        "CFNumberGetValue": (boolean, [p, ctypes.c_long, p]),
        "CFStringCreateWithCString": (p, [p, ctypes.c_char_p, u32]),
        "CFDataCreate": (p, [p, ctypes.c_char_p, ctypes.c_long]),
        "CFRelease": (None, [p]),
    }
    for name, (restype, argtypes) in signatures.items():
        function = getattr(lib, name)
        function.restype, function.argtypes = restype, argtypes
    return lib


class MacDesktop(BaseDesktop):
    def __init__(self, max_edge: int = 1280, *, need_capture: bool = True,
                 need_input: bool = False, ask_permission: bool = False) -> None:
        """need_input: fail now, not at the first click, if input cannot be posted.
        ask_permission: let macOS show its permission prompts (interactive use only)."""
        if sys.platform != "darwin":
            raise RuntimeError("MacDesktop only runs on macOS")
        super().__init__()
        self._cg = _load()
        self.max_edge = max_edge
        self._display = self._cg.CGMainDisplayID()
        self._mods: set[str] = set()
        self._keys = {name: self._cfstr(name) for name in
                      ("kCGWindowLayer", "kCGWindowOwnerPID", "kCGWindowNumber")}
        self._use_cli = os.environ.get("STARLIGHT_MAC_CAPTURE") == "cli"
        if need_capture and not self.can_capture():
            if ask_permission:
                self._cg.CGRequestScreenCaptureAccess()
            raise PermissionError(
                "Screen Recording permission is missing. Allow the app that runs Python "
                "(Terminal, VS Code, ...) under System Settings > Privacy & Security > "
                "Screen & System Audio Recording, then restart that app.")
        if need_input and not self.can_post():
            if ask_permission:
                self._cg.CGRequestPostEventAccess()
            raise PermissionError(
                "Permission to control the computer is missing. Allow the app that runs "
                "Python under System Settings > Privacy & Security > Accessibility (on "
                "macOS 27.3 or later it may be listed under System & App Protection "
                "Override), then restart that app.")

    # ---- permissions --------------------------------------------------
    def can_capture(self) -> bool:
        return bool(self._cg.CGPreflightScreenCaptureAccess())

    def can_post(self) -> bool:
        return bool(self._cg.CGPreflightPostEventAccess())

    # ---- observation --------------------------------------------------
    def _cfstr(self, text: str):
        return self._cg.CFStringCreateWithCString(None, text.encode(), _UTF8)

    def display_bounds(self) -> tuple[float, float, float, float]:
        b = self._cg.CGDisplayBounds(self._display)
        return b.x, b.y, b.w, b.h

    def _geometry(self, pixel_wh: tuple[int, int] | None = None) -> Geometry:
        x, y, w, h = self.display_bounds()
        if pixel_wh is None:
            pixel_wh = self._pixel_wh or (round(w), round(h))
        self._pixel_wh = pixel_wh
        model = fit_model_size(pixel_wh, self.max_edge)
        return Geometry(f"display:{self._display}", (round(x), round(y)), pixel_wh, model,
                        (model[0] / pixel_wh[0], model[1] / pixel_wh[1]), (0, 0, 0, 0),
                        (pixel_wh[0] / w, pixel_wh[1] / h))

    _pixel_wh: tuple[int, int] | None = None

    def foreground_window(self) -> tuple[int, int] | None:
        """(owner pid, window number) of the frontmost normal window."""
        cg = self._cg
        windows = cg.CGWindowListCopyWindowInfo(1 | 16, 0)   # on screen, no desktop elements
        if not windows:
            return None
        try:
            value = ctypes.c_int64()
            for index in range(cg.CFArrayGetCount(windows)):
                info = cg.CFArrayGetValueAtIndex(windows, index)
                found = []
                for name in ("kCGWindowLayer", "kCGWindowOwnerPID", "kCGWindowNumber"):
                    number = cg.CFDictionaryGetValue(info, self._keys[name])
                    if not number or not cg.CFNumberGetValue(number, _NUMBER_SINT64,
                                                             ctypes.byref(value)):
                        break
                    found.append(value.value)
                if len(found) == 3 and found[0] == 0:        # layer 0: an ordinary window
                    return found[1], found[2]
        finally:
            cg.CFRelease(windows)
        return None

    def _window_id(self) -> str:
        window = self.foreground_window()
        return f"win:{window[0]}:{window[1]}" if window else "win:none"

    def inspect(self) -> Observation:
        return Observation(None, self._window_id(), self._geometry())

    def scale_image(self, cg_image, model_wh: tuple[int, int]) -> Image:
        """Draw a CGImage into an RGB buffer of model_wh."""
        cg = self._cg
        mw, mh = model_wh
        buffer = ctypes.create_string_buffer(mw * mh * 4)
        space = cg.CGColorSpaceCreateDeviceRGB()
        context = cg.CGBitmapContextCreate(buffer, mw, mh, 8, mw * 4, space, _SKIP_LAST)
        cg.CGColorSpaceRelease(space)
        if not context:
            raise OSError("could not create the capture bitmap")
        try:
            cg.CGContextSetInterpolationQuality(context, _INTERPOLATION_MEDIUM)
            cg.CGContextDrawImage(context, _Rect(0, 0, mw, mh), cg_image)
        finally:
            cg.CGContextRelease(context)
        raw = buffer.raw
        rgb = bytearray(mw * mh * 3)
        rgb[0::3], rgb[1::3], rgb[2::3] = raw[0::4], raw[1::4], raw[2::4]
        return Image((mw, mh), 3, bytes(rgb))

    def _grab(self):
        """A CGImage of the main display. The caller releases it."""
        cg = self._cg
        if not self._use_cli:
            image = cg.CGDisplayCreateImage(self._display)
            if image:
                return image
            self._use_cli = True                 # the direct call is gone: use the tool
        handle, path = tempfile.mkstemp(prefix="starlight-", suffix=".png")
        os.close(handle)
        try:
            done = subprocess.run(["/usr/sbin/screencapture", "-x", "-m", "-t", "png", path],
                                  capture_output=True, timeout=10)
            with open(path, "rb") as file:
                data = file.read()
        finally:
            try:
                os.unlink(path)
            except OSError:
                pass
        if done.returncode != 0 or not data:
            raise OSError("screencapture failed")
        cf_data = cg.CFDataCreate(None, data, len(data))
        source = cg.CGImageSourceCreateWithData(cf_data, None)
        cg.CFRelease(cf_data)
        if not source:
            raise OSError("could not read the screenshot")
        image = cg.CGImageSourceCreateImageAtIndex(source, 0, None)
        cg.CFRelease(source)
        if not image:
            raise OSError("could not decode the screenshot")
        return image

    def capture(self) -> Observation:
        cg = self._cg
        image = self._grab()
        try:
            geometry = self._geometry((cg.CGImageGetWidth(image), cg.CGImageGetHeight(image)))
            picture = self.scale_image(image, geometry.model_wh)
        except BaseException:
            cg.CGImageRelease(image)
            raise
        if self._kept_image:                     # the full-size capture stays until the
            cg.CGImageRelease(self._kept_image)  # next one, for text recognition
        self._kept_image, self._kept_geometry = image, geometry
        return Observation(picture, self._window_id(), geometry)

    _kept_image = None
    _kept_geometry: Geometry | None = None
    _finder = None

    def targets(self, limit: int, ocr: bool = True) -> tuple[UIElement, ...]:
        """Controls and text on the screen of the last capture, numbered from 1: the
        frontmost window's controls, its menu bar and the Dock from the accessibility
        tree, then recognised text they do not cover. See macos_targets.py."""
        from .macos_targets import MacTargets, merge
        if self._finder is None:
            self._finder = MacTargets()
        geometry = self._kept_geometry
        if geometry is None:
            return ()
        window = self.foreground_window()
        controls = self._finder.accessibility(window[0] if window else None, geometry, limit)
        words = self._finder.text(self._kept_image, geometry, limit) if ocr else []
        return tuple(UIElement(number, role, label, box)
                     for number, (role, label, box) in enumerate(merge(controls, words, limit), 1))

    def targets_note(self) -> str:
        """One line for the log on what targets() can see."""
        from .macos_targets import MacTargets
        if self._finder is None:
            self._finder = MacTargets()
        return ("accessibility tree: readable" if self._finder.trusted() else
                "accessibility tree: not readable (Accessibility permission); text only")

    # ---- input primitives ---------------------------------------------
    def user_idle_s(self) -> float | None:
        # The HID state counts hardware events only, so our own posts do not reset it.
        return float(self._cg.CGEventSourceSecondsSinceLastEventType(_HID_STATE, _ANY_INPUT))

    def pointer(self) -> tuple[float, float]:
        event = self._cg.CGEventCreate(None)
        try:
            location = self._cg.CGEventGetLocation(event)
            return location.x, location.y
        finally:
            self._cg.CFRelease(event)

    def _post(self, event) -> bool:
        if not event:
            return False
        try:
            self._cg.CGEventSetIntegerValueField(event, _USER_DATA_FIELD, _TAG)
            self._cg.CGEventPost(_HID_TAP, event)
        finally:
            self._cg.CFRelease(event)
        return True

    def _require_post(self) -> None:
        if not self.can_post():
            raise PermissionError("no permission to post input events")

    def _flags(self) -> int:
        flags = 0
        for name in self._mods:
            flags |= _FLAGS[name]
        return flags

    def _pointer_move(self, x: int, y: int) -> bool:
        self._require_post()
        kind = _MOUSE[self._held_button][2] if self._held_button else _MOVED
        button = _MOUSE[self._held_button][3] if self._held_button else 0
        event = self._cg.CGEventCreateMouseEvent(None, kind, _Point(x, y), button)
        if event:
            self._cg.CGEventSetFlags(event, self._flags())
        return self._post(event)

    def _button(self, button: str, down: bool, x: int | None, y: int | None,
                count: int = 1) -> bool:
        self._require_post()
        if x is None or y is None:
            x, y = self.pointer()
        down_type, up_type, _, number = _MOUSE[button]
        event = self._cg.CGEventCreateMouseEvent(None, down_type if down else up_type,
                                                 _Point(x, y), number)
        if event:
            self._cg.CGEventSetIntegerValueField(event, _CLICK_STATE_FIELD, count)
            self._cg.CGEventSetFlags(event, self._flags())
        return self._post(event)

    def _wheel(self, x: int, y: int, dx: int, dy: int) -> bool:
        self._require_post()
        # Pixel units. Quartz counts up and left as positive; the grammar counts down and
        # right as positive.
        return self._post(self._cg.CGEventCreateScrollWheelEvent2(None, 0, 2, -dy, -dx, 0))

    def _key(self, key: str, down: bool) -> bool:
        self._require_post()
        if key in _FLAGS:
            (self._mods.add if down else self._mods.discard)(key)
        event = self._cg.CGEventCreateKeyboardEvent(None, KEYCODES[key], down)
        if event:
            self._cg.CGEventSetFlags(event, self._flags())
        return self._post(event)

    def _text(self, text: str) -> bool:
        self._require_post()
        units = text.encode("utf-16-le")
        codes = [int.from_bytes(units[i:i + 2], "little") for i in range(0, len(units), 2)]
        ok, start = True, 0
        while start < len(codes):
            end = min(len(codes), start + 20)
            if end < len(codes) and 0xD800 <= codes[end - 1] < 0xDC00:
                end -= 1                              # do not split a surrogate pair
            chunk = (ctypes.c_uint16 * (end - start))(*codes[start:end])
            for down in (True, False):
                event = self._cg.CGEventCreateKeyboardEvent(None, 0, down)
                if event:
                    self._cg.CGEventSetFlags(event, 0)
                    self._cg.CGEventKeyboardSetUnicodeString(event, end - start, chunk)
                ok = self._post(event) and ok
            start = end
            self._sleep(0.004)
        return ok

    def _open(self, target: str) -> bool:
        if target.startswith("-"):
            return False
        argv = ["/usr/bin/open", target] if "://" in target or target.startswith(("/", "~")) \
            else ["/usr/bin/open", "-a", target]
        return subprocess.run(argv, capture_output=True, timeout=10).returncode == 0

    def release_all(self) -> None:
        if self.can_post():
            super().release_all()
        else:
            self._held_keys.clear()
            self._held_button = None
        self._mods.clear()
