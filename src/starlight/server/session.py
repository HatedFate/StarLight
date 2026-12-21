"""One desktop session on the server: the controller, frame memory and model, with the
gate and the screen on the far side of a connection."""
from __future__ import annotations

from typing import Callable

from ..brain.events import (Correction, Dispatch, Instruction, Notify, ReceiptEvent, Resume,
                            Stop, Undo)
from ..brain.events import Direct
from ..capture.imaging import decode_image
from ..capture.memory import FrameMemory
from ..core.clock import Clock
from ..core.config import Config
from ..core.metrics import Metrics
from ..core.records import Mode, Receipt, ReceiptStatus, render
from ..protocol import ProtocolError, frame_from_wire
from ..providers.model import Transport
from ..runtime import SessionLoop

Send = Callable[..., None]          # send(kind, **fields); never blocks


class RemoteGate:
    """What the controller sees of the PC's gate. The PC's gate is the real one: it owns
    the revision and makes every check. This only mirrors the revision and passes on
    the controller's revocations."""

    def __init__(self, send: Send) -> None:
        self._send = send
        self.revision = 0
        self.blocked = False

    def saw(self, revision: int) -> None:
        """The PC reported its revision; it never goes backwards."""
        self.revision = max(self.revision, revision)

    def revoke(self) -> int:
        self.revision += 1
        self._send("revoke", revision=self.revision)
        return self.revision

    def block(self) -> None:
        self.blocked = True
        self._send("block", revision=self.revision)

    def unblock(self) -> None:
        self.blocked = False
        self._send("unblock", revision=self.revision)

    def expect(self, key) -> None:
        pass                        # the revision on each command does this job


class ServerSession(SessionLoop):
    def __init__(self, config: Config, transport: Transport, send: Send, *, clock: Clock,
                 session_id: str, clock_offset_ns: int = 0, embedder=None,
                 completion_check=None) -> None:
        self._send = send
        self._offset = clock_offset_ns
        self._sent_mode: tuple | None = None
        metrics = Metrics()
        super().__init__(config, transport, RemoteGate(send),
                         FrameMemory(config, embedder, metrics), clock=clock, metrics=metrics,
                         completion_check=completion_check, session_id=session_id,
                         on_notify=self._notice)

    # ---- effects that cross the wire ----------------------------------
    def _dispatch(self, effect: Dispatch) -> list:
        action = effect.action
        self._send("command", action_id=action.action_id, request_id=action.request_key[2],
                   revision=action.request_key[1], frame_id=action.frame_id,
                   line=render(action.command, reveal=True))
        return []                   # the receipt arrives later as a message

    def _refresh(self) -> None:
        # Before a decision the PC waits for the screen to settle; when confirming an
        # action it sends the next frame at once.
        self._send("need_frame", settle=self.controller.mode is Mode.READY)

    def _notice(self, note: Notify) -> None:
        detail = self.error_detail if note.kind == "paused" else None
        self._send("notice", kind=note.kind, ids=dict(note.ids), text=note.text,
                   mode=self.mode.value, pause_reason=self.pause_reason, detail=detail)
        self._sent_mode = (self.mode, self.pause_reason)

    def _mode_changed(self) -> None:
        state = (self.mode, self.pause_reason)
        if state != self._sent_mode:
            self._notice(Notify("state"))

    # ---- messages from the PC -----------------------------------------
    def frame_from(self, message: dict):
        """Decode a frame message (may be slow: call it off the event loop)."""
        return frame_from_wire(message, decode_image, self._offset)

    def handle(self, message: dict) -> None:
        kind = message["type"]
        if "revision" in message:
            self.gate.saw(message["revision"])
        if kind == "instruct":
            self.post(Instruction(message["text"], message["history"]))
        elif kind == "correct":
            self.post(Correction(message["text"]))
        elif kind == "stop":
            self.post(Stop(message["reason"], self.clock.now()))
        elif kind == "resume":
            self.post(Resume())
        elif kind == "undo":
            self.post(Undo(message["count"], message["chord"]))
        elif kind == "direct":
            self.post(Direct(tuple(str(line) for line in message["lines"][:8])))
        elif kind == "receipt":
            try:
                status = ReceiptStatus(message["status"])
            except ValueError:
                raise ProtocolError("receipt: unknown status") from None
            sent = message["sent_ns"]
            self.post(ReceiptEvent(Receipt(
                message["action_id"], status, None if sent is None else sent + self._offset,
                None, message["reason"])))
        elif kind == "bye":
            self.close()
        else:
            raise ProtocolError(f"unexpected message {kind!r}")
