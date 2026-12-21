"""Events the controller consumes and effects it asks the runtime to carry out."""
from __future__ import annotations

from dataclasses import dataclass, field

from ..core.records import Action, Delta, Frame, Receipt, Request, RequestKey


# ---- events (inputs to Controller.handle) -----------------------------
@dataclass(frozen=True)
class Instruction:
    text: str
    use_history: bool = False      # caller flag that enables visual retrieval for this task


@dataclass(frozen=True)
class Correction:
    text: str


@dataclass(frozen=True)
class Stop:
    reason: str = "stop"           # "stop" or "takeover"
    at_ns: int | None = None       # when the user asked, for the stop-to-revocation metric


@dataclass(frozen=True)
class Resume:
    pass


@dataclass(frozen=True)
class Direct:
    """Commands the user typed themselves, to run without asking the model. Each line is
    a line of the command grammar with coordinates in screen points, or
    `centre:scroll DX DY` for a scroll in the middle of the screen."""

    lines: tuple[str, ...]


@dataclass(frozen=True)
class Undo:
    """Reverse the last `count` desktop commands that were sent. `chord` is the undo
    shortcut of the desktop being controlled."""

    count: int = 1
    chord: str = "ctrl+z"


@dataclass(frozen=True)
class Close:
    pass


@dataclass(frozen=True)
class FrameEvent:
    frame: Frame


@dataclass(frozen=True)
class DeltaEvent:
    delta: Delta


@dataclass(frozen=True)
class StreamFailed:
    key: RequestKey
    reason: str


@dataclass(frozen=True)
class ReceiptEvent:
    receipt: Receipt


@dataclass(frozen=True)
class TimerEvent:
    name: str                      # "request", "wait" or "effect"
    token: str


# ---- effects (outputs of Controller.handle) ---------------------------
@dataclass(frozen=True)
class StartRequest:
    request: Request


@dataclass(frozen=True)
class CancelRequest:
    request_id: str


@dataclass(frozen=True)
class Dispatch:
    action: Action
    frame: Frame                   # the pinned source frame


@dataclass(frozen=True)
class RequestRefresh:
    pass


@dataclass(frozen=True)
class SetTimer:
    name: str
    token: str
    deadline_ns: int


@dataclass(frozen=True)
class Notify:
    kind: str
    ids: dict = field(default_factory=dict)   # ids and outcomes only; safe to log
    text: str = ""                            # shown to the user, never logged
