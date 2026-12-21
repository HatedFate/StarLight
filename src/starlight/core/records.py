"""Immutable records passed between modules. Nothing here does I/O."""
from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Union

RequestKey = tuple[str, int, str]   # (session_id, revision, request_id)
BBox = tuple[int, int, int, int]    # x, y, width, height in model-image pixels


class Mode(str, Enum):
    IDLE = "idle"
    READY = "ready"              # waiting for a fresh frame to decide on
    GENERATING = "generating"    # one request is streaming
    CHECKING = "checking"        # a proposal is at the local gate
    WAITING = "waiting"          # a `wait` command timer is running
    VERIFYING = "verifying"      # input was sent, effect not yet confirmed
    PAUSED = "paused"
    CLOSED = "closed"


class ReceiptStatus(str, Enum):
    DISPATCHING = "dispatching"  # journal entry written before the OS call
    SENT = "sent"                # the OS acknowledged the input
    CONFIRMED = "confirmed"      # a later frame showed the expected effect
    UNKNOWN = "unknown"          # input may or may not have happened
    REJECTED = "rejected"        # the gate refused; nothing was sent
    DRY_RUN = "dry_run"          # the gate accepted; nothing was sent


@dataclass(frozen=True, slots=True)
class Geometry:
    """How a model-image pixel maps back to the OS.

    source pixel = (model pixel - padding) / resize
    OS unit      = origin + source pixel / pixels_per_os_unit
    """

    display_id: str
    origin_xy: tuple[int, int]                 # display origin in OS units, may be negative
    source_wh: tuple[int, int]                 # captured size in physical pixels
    model_wh: tuple[int, int]                  # size of the image the model sees
    resize_xy: tuple[float, float]             # model pixels per source pixel
    padding: tuple[int, int, int, int] = (0, 0, 0, 0)   # left, top, right, bottom
    pixels_per_os_unit_xy: tuple[float, float] = (1.0, 1.0)


@dataclass(frozen=True, slots=True)
class Image:
    wh: tuple[int, int]
    channels: int        # 1 = grayscale, 3 = RGB, 8 bits each
    pixels: bytes


@dataclass(frozen=True, slots=True)
class UIElement:
    """One accessibility element. The id only has meaning inside its own frame."""

    id: int
    role: str
    label: str
    bbox: BBox
    state: str = ""


@dataclass(frozen=True, slots=True)
class Observation:
    """What a desktop adapter returns. image is None for a metadata-only inspect()."""

    image: Image | None
    window_id: str
    geometry: Geometry
    ui_map: tuple[UIElement, ...] = ()
    focus_id: int | None = None
    modal_id: str | None = None


@dataclass(frozen=True, slots=True)
class Frame:
    id: int
    capture_start_ns: int
    window_id: str
    geometry: Geometry
    image: Image
    ui_map: tuple[UIElement, ...]
    focus_id: int | None
    modal_id: str | None
    thumbnail: bytes
    nbytes: int
    encoded: bytes | None = None       # the image as it arrived over the wire, if it did
    encoded_mime: str = ""             # reused for the model instead of encoding again

    def element_at(self, x: int, y: int) -> UIElement | None:
        for element in reversed(self.ui_map):      # last is topmost
            ex, ey, ew, eh = element.bbox
            if ex <= x < ex + ew and ey <= y < ey + eh:
                return element
        return None

    def find_like(self, element: UIElement) -> UIElement | None:
        """The element with the same role and label, whatever its id in this frame."""
        for candidate in self.ui_map:
            if candidate.role == element.role and candidate.label == element.label:
                return candidate
        return None

    def focused(self) -> UIElement | None:
        for element in self.ui_map:
            if element.id == self.focus_id:
                return element
        return None


@dataclass(frozen=True, slots=True)
class Move:
    x: int
    y: int


@dataclass(frozen=True, slots=True)
class Click:
    x: int
    y: int
    button: str = "left"           # left, right or middle
    count: int = 1                 # 1 to 3; `double X Y` is count 2


@dataclass(frozen=True, slots=True)
class Drag:
    x: int
    y: int
    x2: int
    y2: int


@dataclass(frozen=True, slots=True)
class Scroll:
    """dx, dy are model-image pixels; positive is right and down. 120 is one wheel notch."""

    x: int
    y: int
    dx: int
    dy: int


@dataclass(frozen=True, slots=True)
class Type:
    text: str


@dataclass(frozen=True, slots=True)
class Press:
    keys: tuple[str, ...]          # canonical key names; modifiers first, e.g. ("ctrl", "l")


@dataclass(frozen=True, slots=True)
class Hold:
    key: str


@dataclass(frozen=True, slots=True)
class Release:
    key: str


@dataclass(frozen=True, slots=True)
class Focus:
    element_id: int                # `focus #N`: an id from the CURRENT element list


@dataclass(frozen=True, slots=True)
class PressElement:
    element_id: int                # `press #N`


@dataclass(frozen=True, slots=True)
class TypeElement:
    element_id: int                # `type #N "text"`
    text: str


@dataclass(frozen=True, slots=True)
class Open:
    target: str                    # must be on the local allowlist


@dataclass(frozen=True, slots=True)
class Say:
    """The model is talking to the user, not acting: an answer or a question."""

    text: str


@dataclass(frozen=True, slots=True)
class Wait:
    ms: int


@dataclass(frozen=True, slots=True)
class Done:
    text: str


POINTER_COMMANDS = (Move, Click, Drag, Scroll)
ELEMENT_COMMANDS = (Focus, PressElement, TypeElement)
Command = Union[Move, Click, Drag, Scroll, Type, Press, Hold, Release, Focus, PressElement,
                TypeElement, Open, Say, Wait, Done]


def points_of(command: Command) -> tuple[tuple[int, int], ...]:
    """The model-image points a pointer command touches, in order."""
    if isinstance(command, Drag):
        return ((command.x, command.y), (command.x2, command.y2))
    if isinstance(command, POINTER_COMMANDS):
        return ((command.x, command.y),)
    return ()


def render(command: Command, reveal: bool = False) -> str:
    """The command as its grammar line. Typed text is shown only by length unless reveal
    is set (the model's own history may show it; logs and notices may not)."""
    import json
    if isinstance(command, Move):
        return f"move {command.x} {command.y}"
    if isinstance(command, Click):
        if command.count == 2 and command.button == "left":
            return f"double {command.x} {command.y}"
        extra = ("" if command.button == "left" else f" {command.button}") + (
            "" if command.count == 1 else f" x{command.count}")
        return f"click {command.x} {command.y}{extra}"
    if isinstance(command, Drag):
        return f"drag {command.x} {command.y} {command.x2} {command.y2}"
    if isinstance(command, Scroll):
        return f"scroll {command.x} {command.y} {command.dx} {command.dy}"
    if isinstance(command, Type):
        return f"type {json.dumps(command.text)}" if reveal else f"type <{len(command.text)} chars>"
    if isinstance(command, Press):
        return "press " + "+".join(command.keys)
    if isinstance(command, Hold):
        return f"hold {command.key}"
    if isinstance(command, Release):
        return f"release {command.key}"
    if isinstance(command, Focus):
        return f"focus #{command.element_id}"
    if isinstance(command, PressElement):
        return f"press #{command.element_id}"
    if isinstance(command, TypeElement):
        return (f"type #{command.element_id} "
                + (json.dumps(command.text) if reveal else f"<{len(command.text)} chars>"))
    if isinstance(command, Open):
        return f"open {json.dumps(command.target)}"
    if isinstance(command, Say):
        return "say"
    if isinstance(command, Wait):
        return f"wait {command.ms}"
    return "done"


@dataclass(frozen=True, slots=True)
class ExpectedEffect:
    # "focus" / "activate" / "change": a click on an input, a button, anything else.
    # "value": the focused field's value must change. "screen": anything visible changes.
    # "none": nothing to see (move, hold, release); the first later frame confirms it.
    kind: str
    element: UIElement | None      # the target as seen in the source frame


@dataclass(frozen=True, slots=True)
class Turn:
    """One message of a conversation. A user turn may carry a frame, shown after its text."""

    role: str                      # "user" or "assistant"
    text: str
    frame: Frame | None = None


@dataclass(frozen=True, slots=True)
class Prompt:
    system: str
    task_text: str
    history: tuple[tuple[str, Frame], ...]   # (label, frame), oldest first
    current_label: str
    current: Frame
    est_tokens: int
    max_tokens: int
    turns: tuple[Turn, ...] = ()   # set in conversation mode; then it is the whole prompt
    session_id: str | None = None  # lets the server keep this session's cache together
    schema: dict | None = None     # the reply's JSON schema, when it is not the usual one


@dataclass(frozen=True, slots=True)
class Request:
    session_id: str
    revision: int
    request_id: str
    frame_id: int
    prompt: Prompt
    deadline_ns: int

    @property
    def key(self) -> RequestKey:
        return (self.session_id, self.revision, self.request_id)


@dataclass(frozen=True, slots=True)
class Delta:
    session_id: str
    revision: int
    request_id: str
    seq: int
    text: str
    final: bool
    finish_reason: str | None = None   # set on the final delta: "stop", "length", ...

    @property
    def key(self) -> RequestKey:
        return (self.session_id, self.revision, self.request_id)


@dataclass(frozen=True, slots=True)
class Action:
    request_key: RequestKey
    action_id: str
    frame_id: int
    command: Command
    expected_effect: ExpectedEffect
    region: BBox                   # pixels that must be unchanged at dispatch


@dataclass(frozen=True, slots=True)
class Receipt:
    action_id: str
    status: ReceiptStatus
    sent_ns: int | None = None
    observed_frame_id: int | None = None
    reason: str | None = None
