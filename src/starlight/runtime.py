"""Runtime: starts the workers, routes events to the controller and carries out its effects.

Everything that decides runs on one asyncio loop. Stop and close jump the
queue. Frames are coalesced into one slot so a fast capture rate can never
build a backlog.
"""
from __future__ import annotations

import asyncio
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
                     StartRequest, Stop, StreamFailed, TimerEvent)
from .safety.gate import Gate
from .capture.memory import FrameMemory
from .core.metrics import EventLog, Metrics
from .providers.model import ModelClient, Transport
from .core.records import Mode


class Runtime:
    def __init__(self, config: Config, desktop: Desktop, transport: Transport, *,
                 clock: Clock | None = None, embedder=None, completion_check=None,
                 permission=None, on_notify: Callable[[Notify], None] | None = None) -> None:
        self.cfg = config
        self.clock = clock or SystemClock()
        self.desktop = desktop
        self.metrics = Metrics()
        self.log = EventLog(config.log_path)
        self.memory = FrameMemory(config, embedder, self.metrics)
        self.gate = Gate(desktop, self.memory, self.clock, config,
                         permission=permission, metrics=self.metrics)
        self.controller = Controller(config, self.clock, self.gate, self.memory,
                                     ContextBuilder(config), metrics=self.metrics,
                                     completion_check=completion_check)
        self.capture = CaptureWorker(desktop, self.clock, config)
        self.model = ModelClient(transport, config)
        self.on_notify = on_notify

        self._urgent: deque = deque()
        self._normal: deque = deque()
        self._frame: FrameEvent | None = None
        self._wake = asyncio.Event()
        self._changed = asyncio.Event()
        self._embed_wake = asyncio.Event()
        self._timers: dict[tuple[str, str], asyncio.Task] = {}
        self._watch_from = time.monotonic()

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

    def instruct(self, text: str, use_history: bool = False) -> None:
        self._user_spoke()
        self.post(Instruction(text, use_history))

    def correct(self, text: str) -> None:
        self._user_spoke()
        self.post(Correction(text))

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
        idle = getattr(self.desktop, "user_idle_s", lambda: None)()
        if idle is None:
            return
        last_user = time.monotonic() - idle
        ours = max(self._watch_from, getattr(self.desktop, "last_input_s", 0.0))
        if last_user > ours + self.cfg.takeover_grace_s:
            self.metrics.count("takeovers")
            self.stop("takeover")

    def stop(self, reason: str = "stop") -> None:
        self.post(Stop(reason, self.clock.now()))

    def resume(self) -> None:
        self._user_spoke()
        self.post(Resume())

    def close(self) -> None:
        self.post(Close())

    @property
    def settled(self) -> bool:
        """No task is in flight: the session is idle or paused and nothing is queued."""
        return (self.controller.mode in (Mode.IDLE, Mode.PAUSED, Mode.CLOSED)
                and not self._normal and not self._urgent)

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
        workers = [asyncio.create_task(self._capture_loop(), name="capture"),
                   asyncio.create_task(self._embed_loop(), name="embed")]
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
                receipt = self.gate.dispatch(effect.action, effect.frame)
                effects.extend(self.controller.handle(ReceiptEvent(receipt)))
            elif isinstance(effect, StartRequest):
                self.model.start(effect.request,
                                 lambda delta: self.post(DeltaEvent(delta)),
                                 lambda key, reason: self.post(StreamFailed(key, reason)))
            elif isinstance(effect, CancelRequest):
                self.model.cancel(effect.request_id)
                self._cancel_timer(("request", effect.request_id))
            elif isinstance(effect, RequestRefresh):
                self.capture.request_refresh()
            elif isinstance(effect, SetTimer):
                self._set_timer(effect)
            elif isinstance(effect, Notify):
                self.log.add(self.clock.now(), effect.kind, effect.ids)
                if self.on_notify is not None:
                    self.on_notify(effect)
        self.capture.active = self.controller.mode not in (Mode.IDLE, Mode.PAUSED, Mode.CLOSED)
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
    async def _capture_loop(self) -> None:
        async for frame in self.capture.frames():
            self.memory.put(frame)
            self.metrics.count("frames")
            self._check_takeover()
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
        self.capture.stop()
        tasks = workers + list(self._timers.values())
        self._timers.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        await self.model.close()
        self.desktop.release_all()
        self.memory.clear()
        self._urgent.clear()
        self._normal.clear()
        self._frame = None
        self.log.flush()
        self._changed.set()
