"""The session loop: routes events to the controller and carries out its effects.

`SessionLoop` is the part that is the same wherever the session runs. `Runtime` is the
all-on-one-computer version: it owns the screen capture and the gate. The server version
(server/session.py) sends those two jobs over the wire to the PC instead.

Everything that decides runs on one asyncio loop. Stop and close jump the
queue. Frames are coalesced into one slot so a fast capture rate can never
build a backlog.
"""
from __future__ import annotations

import asyncio
import json
import re
import sys
import time
from collections import deque
from typing import Callable

from .capture.capturer import CaptureWorker
from .core.clock import Clock, SystemClock
from .core.config import Config
from .brain.context import ContextBuilder
from .brain.controller import Controller
from .act.desktop import Desktop
from .brain.events import (CancelRequest, Close, Correction, DeltaEvent, Dispatch, FrameEvent,
                     Instruction, Notify, ReceiptEvent, RequestRefresh, Resume, SetTimer,
                     StartRequest, Stop, StreamFailed, TimerEvent, Undo)
from .brain.events import Direct
from .core.commands import ALL_COMMANDS, ParseError, parse_line
from .safety.gate import Gate
from .capture.memory import FrameMemory
from .core.metrics import EventLog, Metrics
from .providers.model import ModelClient, Transport
from .core.records import Mode


class Instant:
    """Requests that need no model: a line of the command grammar, or one of a few plain
    phrases. `match` returns the command lines to run, or None when the text is a task
    for the model. Coordinates in typed lines are screen points."""

    def __init__(self, platform: str | None = None) -> None:
        mod = "cmd" if (platform or sys.platform) == "darwin" else "ctrl"
        self.last: tuple[str, ...] | None = None
        self.phrases = {
            "next tab": "press ctrl+tab", "previous tab": "press ctrl+shift+tab",
            "new tab": f"press {mod}+t", "close tab": f"press {mod}+w",
            "new window": f"press {mod}+n", "copy": f"press {mod}+c",
            "paste": f"press {mod}+v", "cut": f"press {mod}+x",
            "select all": f"press {mod}+a", "save": f"press {mod}+s",
            "find": f"press {mod}+f", "reload": f"press {mod}+r",
            "refresh": f"press {mod}+r", "redo": f"press {mod}+shift+z",
            "page down": "press pagedown", "page up": "press pageup",
            "escape": "press esc",
        }

    _NOT_A_NAME = frozenset("a an the my your our this that and then to in on for with from "
                            "last latest new next first it".split())
    _SCROLL = re.compile(r"scroll (up|down|left|right)(?: (\d{1,2}))?")

    def match(self, text: str) -> tuple[str, ...] | None:
        words = " ".join(text.split())
        key = words.casefold().rstrip(".!")
        lines: tuple[str, ...] | None = None
        scroll = self._SCROLL.fullmatch(key)
        if key in ("again", "repeat", "do it again"):
            lines = self.last
            if lines is None:
                return None
        elif key in self.phrases:
            lines = (self.phrases[key],)
        elif scroll:
            step = 480 * int(scroll[2] or 1)
            dx, dy = {"up": (0, -step), "down": (0, step), "left": (-step, 0),
                      "right": (step, 0)}[scroll[1]]
            lines = (f"centre:scroll {dx} {dy}",)
        else:
            verb, _, rest = words.partition(" ")
            verb = verb.lower()
            if verb == "open" and rest and not rest.startswith('"'):
                # "open Safari" is a command; "open my last email and reply" is a task.
                names = rest.split()
                if len(names) > 3 or {name.casefold() for name in names} & self._NOT_A_NAME:
                    return None
            if verb in ("type", "open") and rest and not rest.startswith('"'):
                words = f"{verb} {json.dumps(rest)}"         # bare text, as people type it
            else:
                words = f"{verb} {rest}".strip()
            if verb in ("done", "wait", "focus") or "#" in words.split('"')[0]:
                return None
            try:
                parse_line(words, (1 << 20, 1 << 20), ALL_COMMANDS)
            except ParseError:
                return None
            lines = (words,)
        self.last = lines
        return lines


def undo_chord() -> str:
    """The undo shortcut of the desktop this process runs on."""
    return "cmd+z" if sys.platform == "darwin" else "ctrl+z"


def undo_request(text: str) -> int | None:
    """`undo`, `undo 3`, `/undo`, `undo last 2`: how many actions to reverse, else None."""
    match = re.fullmatch(r"\s*/?undo(?:\s+(?:the\s+)?(?:last\s+)?(\d{1,2}))?(?:\s+actions?)?\s*",
                         text, re.IGNORECASE)
    return None if match is None else max(1, int(match[1] or 1))


def took_over(desktop, config: Config, watch_from: float) -> bool:
    """Did the user touch the mouse or keyboard after our own last input? `watch_from` is
    the time.monotonic() of the user's last typed instruction, which does not count."""
    idle = getattr(desktop, "user_idle_s", lambda: None)()
    if idle is None:
        return False
    ours = max(watch_from, getattr(desktop, "last_input_s", 0.0))
    return time.monotonic() - idle > ours + config.takeover_grace_s


class SessionLoop:
    """Controller, model client, timers and the event queue. Subclasses say how an action
    is dispatched, how a fresh frame is requested and which background workers run."""

    def __init__(self, config: Config, transport: Transport, gate, memory: FrameMemory, *,
                 clock: Clock, metrics: Metrics, completion_check=None, session_id=None,
                 on_notify: Callable[[Notify], None] | None = None) -> None:
        self.cfg = config
        self.clock = clock
        self.metrics = metrics
        self.log = EventLog(config.log_path)
        self.memory = memory
        self.gate = gate
        self.controller = Controller(config, self.clock, self.gate, self.memory,
                                     ContextBuilder(config), metrics=self.metrics,
                                     completion_check=completion_check, session_id=session_id)
        self.model = ModelClient(transport, config)
        self.on_notify = on_notify

        self._urgent: deque = deque()
        self._normal: deque = deque()
        self._frame: FrameEvent | None = None
        self._wake = asyncio.Event()
        self._changed = asyncio.Event()
        self._embed_wake = asyncio.Event()
        self._timers: dict[tuple[str, str], asyncio.Task] = {}

    # ---- what a subclass provides -------------------------------------
    def _dispatch(self, effect: Dispatch) -> list:
        """Carry out a Dispatch effect. Returns further effects (the local gate answers
        at once; a remote one answers later with a ReceiptEvent)."""
        raise NotImplementedError

    def _refresh(self) -> None:
        """Ask for a fresh frame now."""
        raise NotImplementedError

    def _workers(self) -> list:
        """Coroutines to run beside the loop."""
        return [self._embed_loop()]

    def _mode_changed(self) -> None:
        """Called after every event."""

    async def _release(self) -> None:
        """Let go of whatever the subclass holds, at shutdown."""

    # ---- state the front ends read ------------------------------------
    @property
    def mode(self) -> Mode:
        return self.controller.mode

    @property
    def pause_reason(self) -> str | None:
        return self.controller.pause_reason

    @property
    def error_detail(self) -> str | None:
        """The model server's own message for the last failed request, if it sent one."""
        return self.model.last_error_detail

    @property
    def settled(self) -> bool:
        """No task is in flight: the session is idle or paused and nothing is queued."""
        return (self.controller.mode in (Mode.IDLE, Mode.PAUSED, Mode.CLOSED)
                and not self._normal and not self._urgent)

    # ---- input --------------------------------------------------------
    def post(self, event) -> None:
        """Queue an event. Call from the event loop thread only."""
        if isinstance(event, (Stop, Close)):
            self._urgent.append(event)
        elif isinstance(event, FrameEvent):
            if self._frame is not None:
                self.metrics.count("frames_coalesced")
            self._frame = event
        else:
            self._normal.append(event)
        self._wake.set()

    def close(self) -> None:
        self.post(Close())

    async def wait_until(self, predicate: Callable[[], bool], timeout_s: float = 10.0) -> bool:
        """Wait until predicate() holds after some event. False on timeout."""
        loop = asyncio.get_running_loop()
        deadline = loop.time() + timeout_s
        while not predicate():
            remaining = deadline - loop.time()
            if remaining <= 0:
                return False
            self._changed.clear()
            try:
                await asyncio.wait_for(self._changed.wait(), remaining)
            except asyncio.TimeoutError:
                return predicate()
        return True

    # ---- main loop ----------------------------------------------------
    async def run(self) -> None:
        workers = [asyncio.create_task(job) for job in self._workers()]
        try:
            while self.controller.mode is not Mode.CLOSED:
                event = self._next_event()
                if event is None:
                    self._wake.clear()
                    await self._wake.wait()
                    continue
                self._process(event)
        finally:
            await self._shutdown(workers)

    def _next_event(self):
        if self._urgent:
            return self._urgent.popleft()
        if self._normal:
            return self._normal.popleft()
        event, self._frame = self._frame, None
        return event

    def _process(self, event) -> None:
        effects = deque(self.controller.handle(event))
        while effects:
            effect = effects.popleft()
            if isinstance(effect, Dispatch):
                while self._urgent:               # a stop beats a queued dispatch
                    effects.extend(self.controller.handle(self._urgent.popleft()))
                effects.extend(self._dispatch(effect))
            elif isinstance(effect, StartRequest):
                self.model.start(effect.request,
                                 lambda delta: self.post(DeltaEvent(delta)),
                                 lambda key, reason: self.post(StreamFailed(key, reason)))
            elif isinstance(effect, CancelRequest):
                self.model.cancel(effect.request_id)
                self._cancel_timer(("request", effect.request_id))
            elif isinstance(effect, RequestRefresh):
                self._refresh()
            elif isinstance(effect, SetTimer):
                self._set_timer(effect)
            elif isinstance(effect, Notify):
                self.log.add(self.clock.now(), effect.kind, effect.ids)
                if self.on_notify is not None:
                    self.on_notify(effect)
        self._mode_changed()
        self._changed.set()

    # ---- timers -------------------------------------------------------
    def _set_timer(self, effect: SetTimer) -> None:
        key = (effect.name, effect.token)

        async def fire() -> None:
            await self.clock.sleep_until(effect.deadline_ns)
            self._timers.pop(key, None)
            self.post(TimerEvent(effect.name, effect.token))

        self._timers[key] = asyncio.create_task(fire(), name=f"timer-{effect.name}")

    def _cancel_timer(self, key: tuple[str, str]) -> None:
        task = self._timers.pop(key, None)
        if task is not None:
            task.cancel()

    # ---- workers ------------------------------------------------------
    def accept_frame(self, frame) -> None:
        """A new frame: publish it to memory and to the controller."""
        self.memory.put(frame)
        self.metrics.count("frames")
        self._embed_wake.set()
        self.post(FrameEvent(frame))

    async def _embed_loop(self) -> None:
        """Embeds retained history off the control path. Results for evicted frames are dropped."""
        embedder = self.memory.embedder
        while embedder is not None:
            await self._embed_wake.wait()
            self._embed_wake.clear()
            for frame in self.memory.pending_embeddings():
                embedding = await asyncio.to_thread(embedder.embed_frame, frame)
                self.memory.set_embedding(frame.id, embedding)

    async def _shutdown(self, workers: list[asyncio.Task]) -> None:
        if self.controller.mode is not Mode.CLOSED:   # cancelled from outside: close properly
            self._process(Close())
        tasks = workers + list(self._timers.values())
        self._timers.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.model.close()
        await self._release()
        self.memory.clear()
        self._urgent.clear()
        self._normal.clear()
        self._frame = None
        self.log.flush()
        self._changed.set()


class Runtime(SessionLoop):
    """A whole session on one computer: capture, gate and controller together."""

    def __init__(self, config: Config, desktop: Desktop, transport: Transport, *,
                 clock: Clock | None = None, embedder=None, completion_check=None,
                 permission=None, on_notify: Callable[[Notify], None] | None = None) -> None:
        clock = clock or SystemClock()
        metrics = Metrics()
        memory = FrameMemory(config, embedder, metrics)
        gate = Gate(desktop, memory, clock, config, permission=permission, metrics=metrics)
        super().__init__(config, transport, gate, memory, clock=clock, metrics=metrics,
                         completion_check=completion_check, on_notify=on_notify)
        self.desktop = desktop
        self.capture = CaptureWorker(desktop, self.clock, config)
        self._watch_from = time.monotonic()

    def _dispatch(self, effect: Dispatch) -> list:
        receipt = self.gate.dispatch(effect.action, effect.frame)
        return self.controller.handle(ReceiptEvent(receipt))

    def _refresh(self) -> None:
        self.capture.request_refresh()

    def _workers(self) -> list:
        return [self._capture_loop(), *super()._workers()]

    def _mode_changed(self) -> None:
        self.capture.active = self.controller.mode not in (Mode.IDLE, Mode.PAUSED, Mode.CLOSED)

    async def _release(self) -> None:
        self.capture.stop()
        self.desktop.release_all()

    async def _capture_loop(self) -> None:
        async for frame in self.capture.frames():
            self._check_takeover()
            self.accept_frame(frame)

    # ---- the user ------------------------------------------------------
    def instruct(self, text: str, use_history: bool = False) -> None:
        self._user_spoke()
        self.post(Instruction(text, use_history))

    def correct(self, text: str) -> None:
        self._user_spoke()
        self.post(Correction(text))

    def direct(self, lines: tuple[str, ...]) -> None:
        """Run commands the user typed, without the model."""
        self._user_spoke()
        self.gate.trust(lines)
        self.post(Direct(tuple(lines)))

    def undo(self, count: int = 1) -> None:
        """Reverse the last `count` commands that were sent."""
        self._user_spoke()
        self.post(Undo(count, undo_chord()))

    def approve(self) -> None:
        """Approve the one action that paused the session with needs_approval, and resume."""
        self._user_spoke()
        self.gate.approve_next()
        self.post(Resume())

    def _user_spoke(self) -> None:
        # Typing an instruction is user input too; it must not count as a takeover.
        self._watch_from = time.monotonic()

    def _check_takeover(self) -> None:
        """Pause when the user touched the mouse or keyboard after our own last input."""
        if not self.cfg.detect_takeover or self.cfg.dry_run:
            return
        if self.controller.mode in (Mode.IDLE, Mode.PAUSED, Mode.CLOSED):
            return
        if took_over(self.desktop, self.cfg, self._watch_from):
            self.metrics.count("takeovers")
            self.stop("takeover")

    def stop(self, reason: str = "stop") -> None:
        self.post(Stop(reason, self.clock.now()))

    def resume(self) -> None:
        self._user_spoke()
        self.post(Resume())
