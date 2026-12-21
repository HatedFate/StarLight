"""The PC's side of a remote session.

It captures the screen, uploads the frames worth sending, and executes the commands
that come back, each through the local gate. The session's brain runs on the server.

Three things never depend on the network:
- Stop revokes and blocks here first, then tells the server.
- Every command is checked here against the newest local frame before any input.
- This side owns the revision; a command made under another revision is rejected.
"""
from __future__ import annotations

import asyncio
import time
from collections import OrderedDict
from contextlib import suppress
from typing import Callable

from ..act.desktop import Desktop
from ..act.verify import UnknownElement, expected_effect
from ..brain.events import Notify
from ..capture.capturer import CaptureWorker
from ..capture.imaging import distinct, encode_image
from ..capture.memory import FrameMemory
from ..core.clock import Clock, SystemClock
from ..core.commands import ALL_COMMANDS, ParseError, command_enabled, parse_line
from ..core.config import Config
from ..core.metrics import Metrics
from ..core.records import Action, Frame, Mode, Receipt, ReceiptStatus
from ..protocol import (PROTOCOL_VERSION, ProtocolError, decode, encode, frame_to_wire,
                        require_websockets)
from ..runtime import took_over, undo_chord
from ..safety.gate import Gate

MAX_MESSAGE_BYTES = 64 * 1024 * 1024
KEPT_FRAMES = 32               # frames kept by id, to check a command against its own
HEARTBEAT_S = 2.0              # an unchanged screen is still sent this often during a task
MIN_INTERVAL_S = 0.25          # at most four unsolicited frames a second


async def open_session(url: str, token: str | None, config: Config, clock_ns: int):
    """Connect and say hello. Returns (connection, session id, settle ms). Raises
    RuntimeError with the server's reason if it refuses or cannot be reached."""
    websockets = require_websockets()
    try:
        ws = await websockets.asyncio.client.connect(
            url, max_size=MAX_MESSAGE_BYTES, open_timeout=10,
            compression=None)      # frames are already compressed images
    except (OSError, asyncio.TimeoutError, websockets.exceptions.WebSocketException) as error:
        raise RuntimeError(f"cannot reach the StarLight server at {url}: "
                           f"{error or type(error).__name__}") from None
    await ws.send(encode(
        "hello", version=PROTOCOL_VERSION, token=token, clock_ns=clock_ns,
        enabled_commands=list(config.enabled_commands),
        open_allowlist=list(config.open_allowlist), dry_run=config.dry_run,
        targets=config.targets))
    try:
        reply = decode(await asyncio.wait_for(ws.recv(), 10))
    except Exception:
        raise RuntimeError("the StarLight server did not answer") from None
    if reply["type"] != "welcome":
        await ws.close()
        raise RuntimeError(f"the StarLight server refused the session: {reply['reason']}"
                           if reply["type"] == "bye" else
                           "unexpected reply from the StarLight server")
    return ws, reply["session_id"], reply["settle_ms"]


class RemoteSession:
    def __init__(self, config: Config, desktop: Desktop, url: str, *, token: str | None = None,
                 clock: Clock | None = None, permission=None,
                 on_notify: Callable[[Notify], None] | None = None) -> None:
        self.cfg = config
        self.desktop = desktop
        self.url = url
        self.token = token
        self.clock = clock or SystemClock()
        self.on_notify = on_notify
        self.metrics = Metrics()
        self.memory = FrameMemory(config, None, self.metrics)     # the gate's newest frame
        self.gate = Gate(desktop, self.memory, self.clock, config, permission=permission,
                         metrics=self.metrics)
        self.capture = CaptureWorker(desktop, self.clock, config)
        self.capture.active = False

        self.mode = Mode.IDLE            # the server's state, as last reported
        self.pause_reason: str | None = None
        self.error_detail: str | None = None
        self.session_id: str | None = None

        self._ws = None
        self._outbox: asyncio.Queue = asyncio.Queue()
        self._changed = asyncio.Event()
        self._closing = False
        self._settle_ns = 0
        self._sent: OrderedDict[int, Frame] = OrderedDict()
        self._want_by_ns: int | None = None      # a frame was asked for; send by this time
        self._previous_thumb: bytes | None = None
        self._last_sent: Frame | None = None
        self._last_sent_s = 0.0
        self._watch_from = time.monotonic()

    # ---- connection ---------------------------------------------------
    async def connect(self) -> None:
        """Open the connection and agree on a session. Raises RuntimeError with the
        server's reason if it refuses."""
        self._ws, self.session_id, settle_ms = await open_session(
            self.url, self.token, self.cfg, self.clock.now())
        self._settle_ns = int(settle_ms * 1e6)

    def _send(self, kind: str, /, **fields) -> None:
        self._outbox.put_nowait(encode(kind, **fields))

    # ---- the user -----------------------------------------------------
    def instruct(self, text: str, use_history: bool = False) -> None:
        self._watch_from = time.monotonic()
        self._send("instruct", text=text, history=use_history, revision=self.gate.revision)

    def correct(self, text: str) -> None:
        self._watch_from = time.monotonic()
        self.gate.revoke()                       # whatever is in flight is void from now
        self._send("correct", text=text, revision=self.gate.revision)

    def stop(self, reason: str = "stop") -> None:
        """Local and immediate. The server is told afterwards."""
        self.gate.revoke()
        self.gate.block()                        # also releases held keys and buttons
        self._send("stop", reason=reason, revision=self.gate.revision)
        self._changed.set()

    def resume(self) -> None:
        self._watch_from = time.monotonic()
        self._send("resume", revision=self.gate.revision)

    def direct(self, lines: tuple[str, ...]) -> None:
        self._watch_from = time.monotonic()
        self.gate.trust(lines)                   # the user typed these: decided here
        self._send("direct", lines=list(lines), revision=self.gate.revision)

    def undo(self, count: int = 1) -> None:
        self._watch_from = time.monotonic()
        self._send("undo", count=count, chord=undo_chord(), revision=self.gate.revision)

    def approve(self) -> None:
        self.gate.approve_next()                 # approval is decided here, not on the server
        self.resume()

    def close(self) -> None:
        self._closing = True
        with suppress(Exception):
            self._send("bye", reason="closed")
        self._changed.set()

    @property
    def settled(self) -> bool:
        return self.mode in (Mode.IDLE, Mode.PAUSED, Mode.CLOSED) and self._outbox.empty()

    async def wait_until(self, predicate: Callable[[], bool], timeout_s: float = 10.0) -> bool:
        deadline = time.monotonic() + timeout_s
        while not predicate():
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            self._changed.clear()
            with suppress(asyncio.TimeoutError):
                await asyncio.wait_for(self._changed.wait(), min(remaining, 0.25))
        return True

    # ---- main loop ----------------------------------------------------
    async def run(self) -> None:
        if self._ws is None:
            await self.connect()
        tasks = [asyncio.create_task(job()) for job in
                 (self._sender, self._receiver, self._capture_loop)]
        try:
            while not self._closing and not any(task.done() for task in tasks):
                self._changed.clear()
                with suppress(asyncio.TimeoutError):
                    await asyncio.wait_for(self._changed.wait(), 0.25)
        finally:
            lost = not self._closing
            # Whatever happened, this computer stops acting first.
            self.gate.revoke()
            self.gate.block()
            self.capture.stop()
            if not lost:                         # let the goodbye out
                with suppress(Exception):
                    while not self._outbox.empty():
                        await self._ws.send(self._outbox.get_nowait())
            for task in tasks:
                task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            with suppress(Exception):
                await self._ws.close()
            self.desktop.release_all()
            self.memory.clear()
            self._sent.clear()
            if lost:
                self.pause_reason = "disconnected"
                self._tell(Notify("paused", {"reason": "disconnected"}))
            self.mode = Mode.CLOSED
            self._tell(Notify("closed"))
            self._changed.set()

    def _tell(self, note: Notify) -> None:
        if self.on_notify is not None:
            self.on_notify(note)

    async def _sender(self) -> None:
        while True:
            await self._ws.send(await self._outbox.get())

    async def _receiver(self) -> None:
        async for raw in self._ws:
            try:
                message = decode(raw)
            except ProtocolError:
                return                           # ends the session; run() cleans up
            self._handle(message)
            self._changed.set()
            if message["type"] == "bye":
                return

    # ---- messages from the server -------------------------------------
    def _handle(self, message: dict) -> None:
        kind = message["type"]
        if kind == "command":
            self._execute(message)
        elif kind == "need_frame":
            wait = self._settle_ns if message["settle"] else 0
            self._want_by_ns = self.clock.now() + wait
            self._previous_thumb = None
            self.capture.request_refresh()
        elif kind == "revoke":
            self.gate.revision = max(self.gate.revision, message["revision"])
            self.gate.expect(None)
        elif kind == "block":
            self.gate.block()
        elif kind == "unblock":
            # Only if the server has seen our latest revision: an older "unblock" must
            # not undo a stop made here in the meantime.
            if message["revision"] >= self.gate.revision:
                self.gate.unblock()
        elif kind == "notice":
            self.mode = Mode(message["mode"]) if message["mode"] in Mode._value2member_map_ \
                else self.mode
            self.pause_reason = message["pause_reason"]
            if message["detail"]:
                self.error_detail = message["detail"]
            self.capture.active = self.mode not in (Mode.IDLE, Mode.PAUSED, Mode.CLOSED)
            if message["kind"] != "state":
                self._tell(Notify(message["kind"], message["ids"], message["text"]))
        elif kind == "bye":
            if not self._closing:
                self.pause_reason = message["reason"]

    def _execute(self, message: dict) -> None:
        """One proposed command: rebuild it locally, pass it through the gate, report."""
        action_id = message["action_id"]

        def reject(reason: str) -> None:
            self.metrics.count("gate_rejections")
            self._report(Receipt(action_id, ReceiptStatus.REJECTED, reason=reason))

        pinned = self._sent.get(message["frame_id"])
        if pinned is None:
            return reject("unknown_frame")
        try:
            command = parse_line(message["line"], pinned.geometry.model_wh, ALL_COMMANDS)
        except ParseError as error:
            return reject(f"parse_{error}")
        if not command_enabled(command, self.cfg.enabled_commands) \
                and not self.gate.trusted(command):
            return reject("verb_not_enabled")
        try:
            effect, region = expected_effect(command, pinned, self.cfg.region_px,
                                             soft=self.cfg.targets)
        except UnknownElement:
            return reject("unknown_element")
        except ValueError:
            return reject("not_dispatchable")
        key = (self.session_id or "", message["revision"], message["request_id"])
        action = Action(key, action_id, pinned.id, command, effect, region)
        self.gate.expect(key)
        self._report(self.gate.dispatch(action, pinned))

    def _report(self, receipt: Receipt) -> None:
        self._send("receipt", action_id=receipt.action_id, status=receipt.status.value,
                   sent_ns=receipt.sent_ns, reason=receipt.reason, revision=self.gate.revision)

    # ---- frames -------------------------------------------------------
    def _should_send(self, frame: Frame) -> bool:
        now = self.clock.now()
        if self._want_by_ns is not None:
            previous, self._previous_thumb = self._previous_thumb, frame.thumbnail
            still = previous is not None and not distinct(previous, frame.thumbnail, self.cfg)
            if self._settle_ns <= 0 or now >= self._want_by_ns or still:
                self._want_by_ns = None
                return True
            return False
        if not self.capture.active:
            return False                         # no task: the server needs nothing
        since = time.monotonic() - self._last_sent_s
        if since < MIN_INTERVAL_S:
            return False
        last = self._last_sent
        if last is None or since >= HEARTBEAT_S:
            return True
        return ((frame.window_id, frame.focus_id, frame.modal_id)
                != (last.window_id, last.focus_id, last.modal_id)
                or distinct(last.thumbnail, frame.thumbnail, self.cfg))

    async def _capture_loop(self) -> None:
        async for frame in self.capture.frames():
            self.memory.put(frame)
            self.metrics.count("frames")
            if (self.cfg.detect_takeover and not self.cfg.dry_run and self.capture.active
                    and not self.gate.blocked
                    and took_over(self.desktop, self.cfg, self._watch_from)):
                self.metrics.count("takeovers")
                self.stop("takeover")
            if not self._should_send(frame):
                continue
            data, mime = await asyncio.to_thread(encode_image, frame.image,
                                                 self.cfg.image_format, self.cfg.jpeg_quality)
            self._sent[frame.id] = frame
            while len(self._sent) > KEPT_FRAMES:
                self._sent.popitem(last=False)
            self._last_sent, self._last_sent_s = frame, time.monotonic()
            self._outbox.put_nowait(frame_to_wire(frame, data, mime))
            self.metrics.count("frames_sent")
            self.metrics.count("bytes_sent", len(data))
