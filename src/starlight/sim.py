"""Fake adapters: a simulated desktop and scripted model policies.

The desktop has an input field, a movable button and a modal dialog. It
records every input it receives in `events`, so tests can count OS inputs.
"""
from __future__ import annotations

import json
import re
from dataclasses import dataclass

from .clock import Clock
from .records import Click, Command, Frame, Geometry, Image, Observation, UIElement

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
            state = f"clicks={el.clicks}" if el.role == "button" else ""
            elements.append(UIElement(index, el.role, el.label, tuple(el.bbox), state))
            if el is self.focus:
                focus_id = index
        if self.modal_open:
            elements.append(UIElement(90, "dialog", "Notice", _DIALOG_BOX))
            elements.append(UIElement(91, "button", "OK", _OK_BOX, "clicks=0"))
        return tuple(elements), focus_id

    def _render(self) -> Image:
        key = (tuple((e.role, e.label, tuple(e.bbox), e.clicks) for e in self._scene()),
               id(self.focus) if self.focus else None, self.modal_open)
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

        for el in self._scene():
            if el.role == "input":
                fill(el.bbox, _INPUT_FOCUSED if el is self.focus else _INPUT)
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

    def send(self, command: Command, os_xy: tuple[int, int]) -> bool:
        self.events.append({"type": "click", "os_xy": tuple(os_xy), "t_ns": self.clock.now()})
        if self.fail_next_send:
            self.fail_next_send = False
            raise OSError("input injection failed")
        if isinstance(command, Click):
            g = self.geometry
            mx = int((os_xy[0] - g.origin_xy[0]) * g.pixels_per_os_unit_xy[0] * g.resize_xy[0])
            my = int((os_xy[1] - g.origin_xy[1]) * g.pixels_per_os_unit_xy[1] * g.resize_xy[1])
            self._click(mx, my)
        if self.lose_next_ack:
            self.lose_next_ack = False
            return False
        return True

    def release_all(self) -> None:
        self.events.append({"type": "release_all", "t_ns": self.clock.now()})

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


# ---- model policies ------------------------------------------------------
class ScriptedPolicy:
    """Returns prepared replies in order, then repeats the last one."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls = 0

    def __call__(self, ctx) -> str:
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return reply


_ELEMENT = re.compile(r'^#(\d+) (\S+) ("(?:[^"\\]|\\.)*") (\d+) (\d+) (\d+) (\d+)( focused)?$',
                      re.MULTILINE)
_INSTRUCTION = re.compile(r"^(?:TASK|CORRECTION): (.*)$", re.MULTILINE)


class OraclePolicy:
    """A rule-based stand-in for a vision model.

    It reads the task and the CURRENT element list from the prompt text and
    answers "Focus <label>" and "Click <label>" tasks. It never looks at pixels.
    """

    def __call__(self, ctx) -> str:
        before, _, current = ctx.text.rpartition("\nCURRENT ")
        instructions = list(_INSTRUCTION.finditer(before))
        if not instructions:
            return "wait 250\n"
        instruction = instructions[-1]
        after_instruction = before[instruction.end():]
        elements = [(role, json.loads(label), int(x), int(y), int(w), int(h), bool(focused))
                    for _, role, label, x, y, w, h, focused in _ELEMENT.findall(current)]

        if any(role == "dialog" for role, *_ in elements):
            for role, label, x, y, w, h, _ in elements:
                if role == "button" and label == "OK":
                    return f"click {x + w // 2} {y + h // 2}\n"
            return "wait 250\n"

        match = re.match(r"\s*(focus|click)\s+(.+?)[.!]?\s*$", instruction[1], re.IGNORECASE)
        if not match:
            return "wait 250\n"
        verb, wanted = match[1].lower(), match[2].strip().lower()
        target = next((e for e in elements if e[1].lower() == wanted), None)
        if target is None:
            return "wait 250\n"
        _, label, x, y, w, h, focused = target
        click = f"click {x + w // 2} {y + h // 2}"
        if verb == "focus":
            return f'done {json.dumps(label + " focused")}\n' if focused else click + "\n"
        if f"ACTION: {click} -> confirmed" in after_instruction:
            return f'done {json.dumps(label + " clicked")}\n'
        return click + "\n"


def focus_completion_check(frame: Frame, goal: str) -> bool:
    """Completion evidence for "Focus <label>" goals; other goals are accepted as stated."""
    match = re.match(r"\s*focus\s+(.+?)[.!]?\s*$", goal or "", re.IGNORECASE)
    if not match:
        return True
    focused = frame.focused()
    return focused is not None and focused.label.lower() == match[1].strip().lower()


def make_local_transport(policy, model_name: str = "local-sim-vlm", engine_config=None):
    """Build the local engine and an in-process transport to it. Returns (transport, engine)."""
    from starlight_engine import AsyncLLM, EngineConfig, OpenAIServing

    from .providers.model import InProcessTransport

    engine = AsyncLLM(engine_config or EngineConfig(), policy)
    return InProcessTransport(OpenAIServing(engine, model_name)), engine
