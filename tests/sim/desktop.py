"""A simulated desktop: an input field, a movable button and a modal dialog.

It records every input it receives in `events`, so tests can count OS inputs.
"""
from __future__ import annotations

import json
from dataclasses import dataclass

from starlight.core.clock import Clock
from starlight.core.records import (Click, Command, Drag, Focus, Frame, Geometry, Hold, Image, Move, Observation,
                      Open, Press, PressElement, Release, Scroll, Type, TypeElement, UIElement)

_BACKGROUND, _INPUT, _INPUT_FOCUSED, _BUTTON, _EXTRA, _DIALOG, _OK = 32, 200, 250, 140, 170, 90, 230
_DIALOG_BOX = (170, 110, 300, 140)
_OK_BOX = (290, 200, 60, 30)


@dataclass
class SimElement:
    role: str
    label: str
    bbox: tuple[int, int, int, int]
    clicks: int = 0
    visible: bool = True
    value: str = ""


class SimulatedDesktop:
    blocking = False

    def __init__(self, clock: Clock, *, source_wh=(1280, 720), model_wh=(640, 360),
                 origin_xy=(0, 0), pixels_per_os_unit: float = 1.0) -> None:
        self.clock = clock
        self.geometry = Geometry(
            "sim-display", tuple(origin_xy), tuple(source_wh), tuple(model_wh),
            (model_wh[0] / source_wh[0], model_wh[1] / source_wh[1]),
            (0, 0, 0, 0), (pixels_per_os_unit, pixels_per_os_unit))
        self.search = SimElement("input", "Search", (220, 160, 200, 40))
        self.button = SimElement("button", "Go", (440, 160, 60, 40))
        self.extra: list[SimElement] = []
        self.focus: SimElement | None = None
        self.modal_open = False
        self.window_id = "sim:main"
        self.events: list[dict] = []
        self.pointer = (0, 0)             # model-image pixel
        self.scroll_y = 0                 # model-image pixels scrolled; shifts a marker band
        self.held: list[str] = []
        self.opened: list[str] = []
        self.submitted: list[str] = []    # field values submitted with Enter
        self.lose_next_ack = False        # input is applied but send() reports no acknowledgment
        self.fail_next_send = False       # send() raises before applying anything
        self._image: Image | None = None
        self._image_key = None

    # ---- scene --------------------------------------------------------
    def move_button(self, dx: int, dy: int) -> None:
        x, y, w, h = self.button.bbox
        self.button.bbox = (x + dx, y + dy, w, h)

    def _scene(self) -> list[SimElement]:
        return [e for e in (self.search, self.button, *self.extra) if e.visible]

    def _ui_map(self) -> tuple[tuple[UIElement, ...], int | None]:
        elements, focus_id = [], None
        for index, el in enumerate(self._scene(), start=1):
            state = f"clicks={el.clicks}" if el.role == "button" else (
                f"value={json.dumps(el.value)}" if el.role == "input" else "")
            elements.append(UIElement(index, el.role, el.label, tuple(el.bbox), state))
            if el is self.focus:
                focus_id = index
        if self.modal_open:
            elements.append(UIElement(90, "dialog", "Notice", _DIALOG_BOX))
            elements.append(UIElement(91, "button", "OK", _OK_BOX, "clicks=0"))
        return tuple(elements), focus_id

    def _render(self) -> Image:
        key = (tuple((e.role, e.label, tuple(e.bbox), e.clicks, e.value) for e in self._scene()),
               id(self.focus) if self.focus else None, self.modal_open, self.scroll_y,
               len(self.opened), len(self.submitted))
        if key == self._image_key:
            return self._image
        width, height = self.geometry.model_wh
        buf = bytearray([_BACKGROUND]) * (width * height)

        def fill(bbox, value: int) -> None:
            x, y, w, h = bbox
            x0, x1 = max(0, x), min(width, x + w)
            if x0 >= x1:
                return
            row = bytes([value]) * (x1 - x0)
            for yy in range(max(0, y), min(height, y + h)):
                buf[yy * width + x0:yy * width + x1] = row

        fill((0, 300 + (self.scroll_y // 10) % 40, width, 12), 60)      # moves when scrolled
        fill((0, 0, 80 * min(8, len(self.opened) + len(self.submitted)), 16), 110)   # "tabs"
        for el in self._scene():
            if el.role == "input":
                fill(el.bbox, _INPUT_FOCUSED if el is self.focus else _INPUT)
                x, y, w, h = el.bbox                # typed text shows as a dark bar
                fill((x + 4, y + h // 2 - 3, min(w - 8, 6 * len(el.value)), 6), 20)
            elif el.role == "button":
                fill(el.bbox, _BUTTON - 20 * (el.clicks % 3))
            else:
                fill(el.bbox, _EXTRA)
        if self.modal_open:
            fill(_DIALOG_BOX, _DIALOG)
            fill(_OK_BOX, _OK)
        self._image, self._image_key = Image((width, height), 1, bytes(buf)), key
        return self._image

    # ---- Desktop protocol ---------------------------------------------
    def capture(self) -> Observation:
        ui_map, focus_id = self._ui_map()
        return Observation(self._render(), self.window_id, self.geometry, ui_map, focus_id,
                           "sim:modal" if self.modal_open else None)

    def inspect(self) -> Observation:
        ui_map, focus_id = self._ui_map()
        return Observation(None, self.window_id, self.geometry, ui_map, focus_id,
                           "sim:modal" if self.modal_open else None)

    def _model_xy(self, os_xy) -> tuple[int, int]:
        g = self.geometry
        return (int((os_xy[0] - g.origin_xy[0]) * g.pixels_per_os_unit_xy[0] * g.resize_xy[0]),
                int((os_xy[1] - g.origin_xy[1]) * g.pixels_per_os_unit_xy[1] * g.resize_xy[1]))

    def send(self, command: Command, points) -> bool:
        kind = {Click: "click", Focus: "click", PressElement: "click", TypeElement: "click",
                Move: "move", Drag: "drag", Scroll: "scroll", Type: "type", Press: "press",
                Hold: "hold", Release: "release", Open: "open"}[type(command)]
        event = {"type": kind, "t_ns": self.clock.now()}
        if points:
            event["os_xy"] = tuple(points[0])
        self.events.append(event)
        if self.fail_next_send:
            self.fail_next_send = False
            raise OSError("input injection failed")
        if points:
            self.pointer = self._model_xy(points[0])
        if isinstance(command, Click):
            event.update(button=command.button, count=command.count)
            if command.button == "left":
                for _ in range(command.count):
                    self._click(*self.pointer)
        elif isinstance(command, (Focus, PressElement, TypeElement)):
            self._click(*self.pointer)
            if isinstance(command, TypeElement):
                self._type(command.text)
        elif isinstance(command, Drag):
            end = self._model_xy(points[1])
            event["to_os_xy"] = tuple(points[1])
            bx, by, bw, bh = self.button.bbox
            if bx <= self.pointer[0] < bx + bw and by <= self.pointer[1] < by + bh:
                self.move_button(end[0] - self.pointer[0], end[1] - self.pointer[1])
            self.pointer = end
        elif isinstance(command, Scroll):
            event.update(dx=command.dx, dy=command.dy)
            self.scroll_y = max(0, self.scroll_y + command.dy)     # cannot scroll above the top
        elif isinstance(command, Type):
            self._type(command.text)
        elif isinstance(command, Press):
            event["keys"] = command.keys
            if command.keys == ("enter",) and self.focus is not None and not self.modal_open:
                self.submitted.append(self.focus.value)
            elif command.keys == ("esc",):
                self.modal_open = False
        elif isinstance(command, Hold):
            event["key"] = command.key
            self.held.append(command.key)
        elif isinstance(command, Release):
            event["key"] = command.key
            if command.key in self.held:
                self.held.remove(command.key)
        elif isinstance(command, Open):
            event["target"] = command.target
            self.opened.append(command.target)
        if self.lose_next_ack:
            self.lose_next_ack = False
            return False
        return True

    def _type(self, text: str) -> None:
        if self.focus is not None and not self.modal_open:
            self.focus.value += text

    def release_all(self) -> None:
        self.events.append({"type": "release_all", "t_ns": self.clock.now(),
                            "released": tuple(self.held)})
        self.held.clear()

    def _click(self, x: int, y: int) -> None:
        def inside(bbox) -> bool:
            bx, by, bw, bh = bbox
            return bx <= x < bx + bw and by <= y < by + bh

        if self.modal_open:                   # the dialog swallows every click
            if inside(_OK_BOX):
                self.modal_open = False
            return
        hit = next((e for e in reversed(self._scene()) if inside(e.bbox)), None)
        if hit is None:
            self.focus = None
        elif hit.role == "input":
            self.focus = hit
        elif hit.role == "button":
            hit.clicks += 1

    def clicks(self) -> list[dict]:
        return [e for e in self.events if e["type"] == "click"]

    def inputs(self) -> list[dict]:
        """Every OS input except the release of held controls."""
        return [e for e in self.events if e["type"] != "release_all"]
