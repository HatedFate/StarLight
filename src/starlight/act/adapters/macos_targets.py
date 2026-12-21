"""Things on a macOS screen that can be clicked, found without the model.

Two sources, both read through system frameworks with ctypes:

- The accessibility tree (AX API): the controls of the frontmost window, its menu bar
  and the Dock, each with a role, a label and a rectangle. Needs the Accessibility
  permission; without it this source is simply empty.
- Text recognition (Vision framework): short pieces of text on the captured image,
  for what the tree does not describe (web pages, canvases, apps without accessibility).

Both give rectangles in the pixels of the image the model sees. They are hints for
choosing a target, not a check: the gate still compares pixels before any click.
"""
from __future__ import annotations

import ctypes
import subprocess
import time

from ...core.records import Geometry
from ..desktop import os_to_model

_APPSERVICES = "/System/Library/Frameworks/ApplicationServices.framework/ApplicationServices"
_COREFOUNDATION = "/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation"
_VISION = "/System/Library/Frameworks/Vision.framework/Vision"
_UTF8 = 0x08000100
_AX_POINT, _AX_SIZE = 1, 2             # AXValueType
_FAST = 1                              # VNRequestTextRecognitionLevelFast

# AX role -> the short name shown to the model. Roles not listed are passed through
# (their children are still visited) but are not offered as targets.
ROLES = {
    "AXButton": "button", "AXLink": "link", "AXTextField": "field", "AXTextArea": "field",
    "AXComboBox": "field", "AXCheckBox": "checkbox", "AXRadioButton": "option",
    "AXPopUpButton": "menu", "AXMenuButton": "menu", "AXMenuBarItem": "menu",
    "AXMenuItem": "menu", "AXDockItem": "dock", "AXDisclosureTriangle": "button",
    "AXSlider": "slider", "AXIncrementor": "button",
}
_ATTRIBUTES = ("AXRole", "AXSubrole", "AXTitle", "AXDescription", "AXPlaceholderValue",
               "AXValue", "AXPosition", "AXSize", "AXChildren")
Target = tuple[str, str, tuple[int, int, int, int]]      # role, label, (x, y, w, h)


class _Point(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double)]


class _Rect(ctypes.Structure):
    _fields_ = [("x", ctypes.c_double), ("y", ctypes.c_double),
                ("w", ctypes.c_double), ("h", ctypes.c_double)]


def _clean(text: str, limit: int = 60) -> str:
    return " ".join(text.split())[:limit]


class MacTargets:
    def __init__(self) -> None:
        p, i32, u32, long, ulong, boolean = (ctypes.c_void_p, ctypes.c_int32, ctypes.c_uint32,
                                             ctypes.c_long, ctypes.c_ulong, ctypes.c_bool)
        cf = self._cf = ctypes.CDLL(_COREFOUNDATION)
        ax = self._ax = ctypes.CDLL(_APPSERVICES)
        for lib, signatures in ((cf, {
            "CFRelease": (None, [p]), "CFRetain": (p, [p]),
            "CFGetTypeID": (ulong, [p]), "CFStringGetTypeID": (ulong, []),
            "CFArrayGetTypeID": (ulong, []),
            "CFStringGetLength": (long, [p]),
            "CFStringGetCString": (boolean, [p, ctypes.c_char_p, long, u32]),
            "CFStringCreateWithCString": (p, [p, ctypes.c_char_p, u32]),
            "CFArrayGetCount": (long, [p]), "CFArrayGetValueAtIndex": (p, [p, long]),
            "CFArrayCreate": (p, [p, ctypes.POINTER(p), long, p]),
        }), (ax, {
            "AXIsProcessTrusted": (boolean, []),
            "AXUIElementCreateApplication": (p, [i32]),
            "AXUIElementSetMessagingTimeout": (i32, [p, ctypes.c_float]),
            "AXUIElementCopyAttributeValue": (i32, [p, p, ctypes.POINTER(p)]),
            "AXUIElementCopyMultipleAttributeValues": (i32, [p, p, u32, ctypes.POINTER(p)]),
            "AXUIElementGetTypeID": (ulong, []), "AXValueGetTypeID": (ulong, []),
            "AXValueGetType": (u32, [p]),
            "AXValueGetValue": (boolean, [p, u32, p]),
        })):
            for name, (restype, argtypes) in signatures.items():
                function = getattr(lib, name)
                function.restype, function.argtypes = restype, argtypes
        self._string_type = cf.CFStringGetTypeID()
        self._array_type = cf.CFArrayGetTypeID()
        self._element_type = ax.AXUIElementGetTypeID()
        self._value_type = ax.AXValueGetTypeID()
        self._names = {name: cf.CFStringCreateWithCString(None, name.encode(), _UTF8)
                       for name in (*_ATTRIBUTES, "AXFocusedWindow", "AXMenuBar")}
        wanted = (ctypes.c_void_p * len(_ATTRIBUTES))(*(self._names[n] for n in _ATTRIBUTES))
        callbacks = ctypes.addressof(ctypes.c_void_p.in_dll(cf, "kCFTypeArrayCallBacks"))
        self._wanted = cf.CFArrayCreate(None, wanted, len(_ATTRIBUTES), callbacks)
        self._dock_pid: int | None = None
        self._objc = None                      # loaded on the first text recognition

    # ---- accessibility -------------------------------------------------
    def trusted(self) -> bool:
        return bool(self._ax.AXIsProcessTrusted())

    def dock_pid(self) -> int | None:
        if self._dock_pid is None:
            try:
                found = subprocess.run(["/usr/bin/pgrep", "-x", "Dock"], capture_output=True,
                                       text=True, timeout=2).stdout.split()
                self._dock_pid = int(found[0]) if found else 0
            except (OSError, ValueError, subprocess.SubprocessError):
                self._dock_pid = 0
        return self._dock_pid or None

    def _string(self, value) -> str:
        if not value or self._cf.CFGetTypeID(value) != self._string_type:
            return ""
        size = self._cf.CFStringGetLength(value) * 4 + 1
        buffer = ctypes.create_string_buffer(size)
        if not self._cf.CFStringGetCString(value, buffer, size, _UTF8):
            return ""
        return buffer.value.decode("utf-8", "replace")

    def _copy(self, element, attribute: str):
        """One attribute of an element, or None. The caller releases it."""
        value = ctypes.c_void_p()
        if self._ax.AXUIElementCopyAttributeValue(element, self._names[attribute],
                                                  ctypes.byref(value)) != 0:
            return None
        return value.value

    def _describe(self, element) -> dict:
        """The attributes in _ATTRIBUTES for one element. `children` holds retained
        elements, which the caller releases."""
        cf, ax = self._cf, self._ax
        values = ctypes.c_void_p()
        if ax.AXUIElementCopyMultipleAttributeValues(element, self._wanted, 0,
                                                     ctypes.byref(values)) != 0 or not values:
            return {}
        found: dict = {}
        try:
            for index, name in enumerate(_ATTRIBUTES):
                value = cf.CFArrayGetValueAtIndex(values, index)
                if not value:
                    continue
                kind = cf.CFGetTypeID(value)
                if kind == self._string_type:
                    found[name] = self._string(value)
                elif kind == self._value_type:
                    which = ax.AXValueGetType(value)
                    if which in (_AX_POINT, _AX_SIZE):     # a size is two doubles as well
                        point = _Point()
                        if ax.AXValueGetValue(value, which, ctypes.byref(point)):
                            found[name] = (point.x, point.y)
                elif kind == self._array_type and name == "AXChildren":
                    children = []
                    for at in range(min(cf.CFArrayGetCount(value), 200)):
                        child = cf.CFArrayGetValueAtIndex(value, at)
                        if child and cf.CFGetTypeID(child) == self._element_type:
                            children.append(cf.CFRetain(child))
                    found[name] = children
        finally:
            cf.CFRelease(values)
        return found

    def accessibility(self, pid: int | None, geometry: Geometry, limit: int,
                      budget_s: float = 0.25) -> list[Target]:
        """Controls of the app's focused window and menu bar, plus the Dock."""
        if not self.trusted():
            return []
        deadline = time.monotonic() + budget_s
        found: list[Target] = []
        dock = self.dock_pid()
        if dock:
            self._walk(dock, None, geometry, found, limit // 2, deadline, depth=3)
        if pid and pid != dock:
            self._walk(pid, "AXFocusedWindow", geometry, found, limit, deadline, depth=14)
            self._walk(pid, "AXMenuBar", geometry, found, limit, deadline, depth=1)
        return found

    def _walk(self, pid: int, root: str | None, geometry: Geometry, found: list[Target],
              limit: int, deadline: float, depth: int) -> None:
        cf, ax = self._cf, self._ax
        app = ax.AXUIElementCreateApplication(pid)
        if not app:
            return
        ax.AXUIElementSetMessagingTimeout(app, 0.2)
        start = self._copy(app, root) if root else cf.CFRetain(app)
        cf.CFRelease(app)
        if not start or cf.CFGetTypeID(start) != self._element_type:
            if start:
                cf.CFRelease(start)
            return
        width, height = geometry.model_wh
        queue: list[tuple] = [(start, 0)]
        visited = 0
        while queue:
            element, level = queue.pop(0)
            try:
                if (visited >= 500 or len(found) >= limit
                        or time.monotonic() > deadline):
                    continue                           # only release what is left
                visited += 1
                info = self._describe(element)
                children = info.get("AXChildren", [])
                if level < depth:
                    queue += [(child, level + 1) for child in children]
                else:
                    for child in children:
                        cf.CFRelease(child)
                role = ROLES.get(info.get("AXRole", ""))
                if role is None or "AXPosition" not in info or "AXSize" not in info:
                    continue
                secret = info.get("AXSubrole") == "AXSecureTextField"
                label = _clean(info.get("AXTitle") or info.get("AXDescription")
                               or info.get("AXPlaceholderValue")
                               or ("" if secret or role != "field" else info.get("AXValue", "")))
                if secret:
                    label = "password"
                if not label and role != "field":
                    continue                           # an unnamed control tells the model nothing
                (px, py), (sw, sh) = info["AXPosition"], info["AXSize"]
                x, y = os_to_model(geometry, round(px), round(py))
                x2, y2 = os_to_model(geometry, round(px + sw), round(py + sh))
                x, y, x2, y2 = max(0, x), max(0, y), min(width, x2), min(height, y2)
                if x2 - x < 4 or y2 - y < 4 or (x2 - x) * (y2 - y) > 0.5 * width * height:
                    continue
                found.append((role, label, (x, y, x2 - x, y2 - y)))
            finally:
                cf.CFRelease(element)

    # ---- text recognition ----------------------------------------------
    def _send(self, target, selector: str, restype=ctypes.c_void_p, argtypes=(), *args):
        function = ctypes.cast(self._objc.objc_msgSend, ctypes.CFUNCTYPE(
            restype, ctypes.c_void_p, ctypes.c_void_p, *argtypes))
        return function(target, self._objc.sel_registerName(selector.encode()), *args)

    def _class(self, name: str):
        return self._objc.objc_getClass(name.encode())

    def text(self, cg_image, geometry: Geometry, limit: int) -> list[Target]:
        """Short pieces of text on the captured image, largest first."""
        if not cg_image:
            return []
        if self._objc is None:
            ctypes.CDLL(_VISION)
            objc = ctypes.CDLL("/usr/lib/libobjc.A.dylib")
            objc.objc_getClass.restype = ctypes.c_void_p
            objc.objc_getClass.argtypes = [ctypes.c_char_p]
            objc.sel_registerName.restype = ctypes.c_void_p
            objc.sel_registerName.argtypes = [ctypes.c_char_p]
            self._objc = objc
        send, p, count = self._send, ctypes.c_void_p, ctypes.c_ulong
        width, height = geometry.model_wh
        found: list[Target] = []
        pool = send(send(self._class("NSAutoreleasePool"), "alloc"), "init")
        request = send(send(self._class("VNRecognizeTextRequest"), "alloc"), "init")
        handler = None
        try:
            send(request, "setRecognitionLevel:", None, (ctypes.c_long,), _FAST)
            send(request, "setUsesLanguageCorrection:", None, (ctypes.c_bool,), False)
            handler = send(send(self._class("VNImageRequestHandler"), "alloc"),
                           "initWithCGImage:options:", p, (p, p), cg_image,
                           send(self._class("NSDictionary"), "dictionary"))
            requests = send(self._class("NSArray"), "arrayWithObject:", p, (p,), request)
            error = ctypes.c_void_p()
            if not send(handler, "performRequests:error:", ctypes.c_bool,
                        (p, ctypes.POINTER(p)), requests, ctypes.byref(error)):
                return []
            results = send(request, "results")
            for index in range(send(results, "count", count) if results else 0):
                seen = send(results, "objectAtIndex:", p, (count,), index)
                best = send(seen, "topCandidates:", p, (count,), 1)
                if not best or not send(best, "count", count):
                    continue
                words = send(send(best, "objectAtIndex:", p, (count,), 0), "string")
                raw = send(words, "UTF8String", ctypes.c_char_p)
                label = _clean((raw or b"").decode("utf-8", "replace"))
                box = send(seen, "boundingBox", _Rect)       # 0..1, origin bottom left
                x, y = round(box.x * width), round((1 - box.y - box.h) * height)
                w, h = round(box.w * width), round(box.h * height)
                if 2 <= len(label) <= 40 and w >= 6 and h >= 6:
                    found.append(("text", label, (max(0, x), max(0, y), w, h)))
        finally:
            send(request, "release", None)
            if handler:
                send(handler, "release", None)
            send(pool, "drain", None)
        found.sort(key=lambda target: -target[2][3])         # taller text first: headings, buttons
        return found[:limit]


def merge(controls: list[Target], words: list[Target], limit: int) -> list[Target]:
    """Controls first, then recognised text that no control already covers."""
    def inside(box, other) -> bool:
        cx, cy = box[0] + box[2] // 2, box[1] + box[3] // 2
        return other[0] <= cx < other[0] + other[2] and other[1] <= cy < other[1] + other[3]

    out: list[Target] = []
    for role, label, box in controls:
        if not any(box == kept[2] for kept in out):
            out.append((role, label, box))
    covered = [box for _, _, box in out]
    for target in words:
        if not any(inside(target[2], box) for box in covered):
            out.append(target)
    return out[:limit]
