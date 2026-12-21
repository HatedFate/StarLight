"""Test rig: the controller, gate and memory wired to the simulated desktop and a fake clock.

The rig plays the runtime's part by hand, so a test can stop between any two
steps, for example after a command is parsed and before it is dispatched.
"""
from __future__ import annotations

from collections import deque

from starlight.capture.capturer import CaptureWorker
from starlight.core.clock import FakeClock
from starlight.core.config import Config
from starlight.brain.context import ContextBuilder
from starlight.brain.controller import Controller
from starlight.brain.events import (CancelRequest, DeltaEvent, Dispatch, FrameEvent, Notify,
                                  ReceiptEvent, RequestRefresh, SetTimer, StartRequest,
                                  TimerEvent)
from starlight.safety.gate import Gate
from starlight.capture.memory import FrameMemory
from .sim import HashingEmbedder
from starlight.core.metrics import Metrics
from starlight.core.records import Delta
from .sim import SimulatedDesktop


class Rig:
    def __init__(self, *, initial_revision: int = 0, completion_check=None, permission=None,
                 desktop_kwargs=None, **config) -> None:
        config.setdefault("dry_run", False)
        config.setdefault("after_frames", 1)       # most tests step one frame at a time
        config.setdefault("targets", False)        # the fake desktop's element list is complete,
                                                   # so these tests use the strict element checks
        self.cfg = Config(**config)
        self.clock = FakeClock()
        self.desk = SimulatedDesktop(self.clock, **(desktop_kwargs or {}))
        self.metrics = Metrics()
        self.embedder = HashingEmbedder()
        self.memory = FrameMemory(self.cfg, self.embedder, self.metrics)
        self.gate = Gate(self.desk, self.memory, self.clock, self.cfg, permission=permission,
                         metrics=self.metrics, initial_revision=initial_revision)
        self.capture = CaptureWorker(self.desk, self.clock, self.cfg)
        self.ctl = Controller(self.cfg, self.clock, self.gate, self.memory,
                              ContextBuilder(self.cfg), metrics=self.metrics,
                              completion_check=completion_check)
        self.requests = []      # every StartRequest's request
        self.cancelled = []     # request ids
        self.timers = []        # SetTimer effects
        self.notes = []         # Notify effects
        self.held = []          # Dispatch effects held back by hold_dispatch
        self.refreshes = 0
        self._seq = {}

    def send(self, event, hold_dispatch: bool = False):
        return self.apply(self.ctl.handle(event), hold_dispatch)

    def apply(self, effects, hold_dispatch: bool = False):
        queue = deque(effects)
        while queue:
            effect = queue.popleft()
            if isinstance(effect, Dispatch):
                if hold_dispatch:
                    self.held.append(effect)
                else:
                    receipt = self.gate.dispatch(effect.action, effect.frame)
                    queue.extend(self.ctl.handle(ReceiptEvent(receipt)))
            elif isinstance(effect, StartRequest):
                self.requests.append(effect.request)
            elif isinstance(effect, CancelRequest):
                self.cancelled.append(effect.request_id)
            elif isinstance(effect, SetTimer):
                self.timers.append(effect)
            elif isinstance(effect, RequestRefresh):
                self.refreshes += 1
            elif isinstance(effect, Notify):
                self.notes.append(effect)

    def snap(self, advance_ms: float = 10):
        """Capture a frame without delivering it."""
        self.clock.advance(ms=advance_ms)
        return self.capture.capture_once()

    def deliver(self, frame):
        self.memory.put(frame)
        for pending in self.memory.pending_embeddings():
            self.memory.set_embedding(pending.id, self.embedder.embed_frame(pending))
        self.send(FrameEvent(frame))
        return frame

    def frame(self, advance_ms: float = 10):
        return self.deliver(self.snap(advance_ms))

    def say(self, text: str, *, request=None, final: bool = False,
            finish_reason: str | None = None, hold_dispatch: bool = False):
        """Deliver one model delta for the active request (or the given one)."""
        request = request or self.ctl.active
        seq = self._seq.get(request.request_id, 0)
        self._seq[request.request_id] = seq + 1
        reason = finish_reason or ("stop" if final else None)
        self.send(DeltaEvent(Delta(*request.key, seq, text, final, reason)), hold_dispatch)

    def fire(self, name: str):
        """Jump to the deadline of the newest timer with this name and deliver it."""
        timer = next(t for t in reversed(self.timers) if t.name == name)
        self.clock.advance(max(0, timer.deadline_ns - self.clock.now()))
        self.send(TimerEvent(timer.name, timer.token))

    def clicks(self):
        return self.desk.clicks()

    def kinds(self):
        return [note.kind for note in self.notes]
