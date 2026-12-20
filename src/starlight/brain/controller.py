"""Session controller: the only place session state changes.

handle(event) is synchronous. It mutates the session, calls the gate for
revocation (local, no I/O) and returns effects for the runtime to carry out.
Because it never awaits, every transition is atomic.
"""
from __future__ import annotations

import json
import uuid
from dataclasses import replace
from typing import Callable

from ..core.clock import Clock
from ..core.commands import CommandParser, ParseError
from ..core.config import Config
from .context import ContextBuilder, ContextOverflow, Snapshot
from .conversation import Conversation
from .events import (CancelRequest, Close, Correction, DeltaEvent, Dispatch, FrameEvent,
                     Instruction, Notify, ReceiptEvent, RequestRefresh, Resume, SetTimer,
                     StartRequest, Stop, StreamFailed, TimerEvent)
from ..safety.gate import Gate
from ..capture.memory import FrameMemory
from ..capture.imaging import distinct
from ..core.records import (Action, Done, Frame, Mode, Receipt, ReceiptStatus, Request, Say, Scroll, Wait,
                      render)
from ..act.verify import UnknownElement, check_effect, expected_effect

# Called for `done` with the latest frame and the current instruction
# (the latest correction, or the goal): is the task visibly complete?
CompletionCheck = Callable[[Frame, str], bool]


class Controller:
    def __init__(self, config: Config, clock: Clock, gate: Gate, memory: FrameMemory,
                 context: ContextBuilder, *, metrics=None,
                 completion_check: CompletionCheck | None = None,
                 session_id: str | None = None) -> None:
        """With config.conversation set, prompts are one growing conversation per session
        (see conversation.py) instead of a fresh prompt per request."""
        self.cfg = config
        self.clock = clock
        self.gate = gate
        self.memory = memory
        self.context = context
        self.metrics = metrics
        self.completion_check = completion_check
        self.session_id = session_id or str(uuid.uuid4())
        self.conversation = Conversation(config, self.session_id) if config.conversation \
            else None
        self._told = 0                              # timeline entries already in the conversation

        self.mode = Mode.IDLE
        self.pause_reason: str | None = None
        self.goal: str | None = None
        self.use_history = False
        self.timeline: list[tuple[str, str]] = []   # corrections, confirmed actions, notes
        self.receipts: list[Receipt] = []           # final receipt of every proposal

        self.active: Request | None = None          # at most one valid request
        self.active_frame: Frame | None = None      # its pinned source frame
        self.parser: CommandParser | None = None
        self.pending_action: Action | None = None   # at most one unverified action
        self.pending_frame: Frame | None = None
        self.pending_receipt: Receipt | None = None

        self.fresh_after_ns = 0                     # a decision needs a frame captured after this
        self.retries_used = 0
        self.wait_count = 0
        self.rejection_count = 0
        self._timer_serial = 0
        self._wait_token: str | None = None
        self._effect_token: str | None = None
        self._correction_ns: int | None = None
        self._settle_thumb: bytes | None = None

    @property
    def revision(self) -> int:
        return self.gate.revision

    # ---- entry point --------------------------------------------------
    def handle(self, event) -> list:
        if self.mode is Mode.CLOSED:
            return []                               # nothing restarts a closed session
        return self._HANDLERS[type(event)](self, event)

    # ---- user events --------------------------------------------------
    def _on_instruction(self, ev: Instruction) -> list:
        if self.mode is not Mode.IDLE:
            return self._on_correction(Correction(ev.text))
        self.goal = ev.text
        self.use_history = ev.use_history
        self.timeline = []
        self._told = -1                             # the next turn opens with the new task
        self.retries_used = self.wait_count = self.rejection_count = 0
        return self._enter_ready()

    def _on_correction(self, ev: Correction) -> list:
        if self.mode is Mode.IDLE:
            return self._on_instruction(Instruction(ev.text))
        self.gate.revoke()                          # invalidate before any network I/O
        effects = self._drop_active()
        if self.goal is None:                       # paused with no task: this is the task
            self.goal, self.timeline, self._told = ev.text, [], -1
        else:
            self.timeline.append(("correction", ev.text))
        self.retries_used = 0
        self._correction_ns = self.clock.now()
        if self.mode in (Mode.PAUSED, Mode.CHECKING, Mode.VERIFYING):
            # Paused stays paused. An action that may already be out is reconciled first:
            # its receipt or its verification moves the session on.
            return effects
        self._wait_token = None
        return effects + self._enter_ready()

    def _on_stop(self, ev: Stop) -> list:
        effects = self._pause(ev.reason)
        if self.metrics is not None and ev.at_ns is not None:
            self.metrics.sample("stop_to_revocation_ns", self.clock.now() - ev.at_ns)
        return effects

    def _on_resume(self, ev: Resume) -> list:
        if self.mode is not Mode.PAUSED:
            return []
        self.gate.unblock()
        self.pause_reason = None
        self.retries_used = self.wait_count = self.rejection_count = 0
        effects: list = [Notify("resumed", {"revision": self.revision})]
        receipt = self.pending_receipt
        if receipt is not None and receipt.status is ReceiptStatus.SENT:
            # Input went out before the pause. Look for its effect on fresh evidence.
            self.mode = Mode.VERIFYING
            return effects + [self._effect_timer(self.clock.now()), RequestRefresh()]
        if receipt is not None:
            self.timeline.append(("note", f"{render(self.pending_action.command, True)} -> outcome "
                                          "unknown; check the screen before repeating it"))
            self.receipts.append(receipt)
        self._clear_pending()
        if self.goal is None:
            self.mode = Mode.IDLE
            return effects
        return effects + self._enter_ready()

    def _on_close(self, ev: Close) -> list:
        self.gate.revoke()
        self.gate.block()
        effects = self._drop_active()
        self._clear_pending()
        self.memory.clear()
        self.mode = Mode.CLOSED
        return effects + [Notify("closed")]

    # ---- frames -------------------------------------------------------
    def _on_frame(self, ev: FrameEvent) -> list:
        frame = ev.frame
        if self.mode is Mode.READY and frame.capture_start_ns >= self.fresh_after_ns:
            if self._settling(frame):
                return []                           # still changing: decide on a later frame
            return self._start_request(frame)
        if self.mode is Mode.VERIFYING:
            return self._try_verify(frame)
        return []                                   # routine frame: the latest slot has it

    def _enter_ready(self) -> list:
        self.mode = Mode.READY
        self.fresh_after_ns = self.clock.now()
        self._settle_thumb = None
        return [RequestRefresh()]

    def _settling(self, frame: Frame) -> bool:
        """With settle_max_ms set, a decision waits for two consecutive frames that look
        alike (an animation or page load has finished), up to that long."""
        limit_ns = int(self.cfg.settle_max_ms * 1e6)
        if limit_ns <= 0:
            return False
        previous, self._settle_thumb = self._settle_thumb, frame.thumbnail
        if frame.capture_start_ns - self.fresh_after_ns >= limit_ns:
            return False
        return previous is None or distinct(previous, frame.thumbnail, self.cfg)

    def _start_request(self, frame: Frame) -> list:
        now = self.clock.now()
        history: tuple[Frame, ...] = ()
        if self.use_history and not self.cfg.single_image_model:
            history = tuple(f for f in self.memory.search(self._instruction(),
                                                          self.cfg.retrieval_k, now)
                            if f.id != frame.id)
        try:
            if self.conversation is not None:
                lines = [f"TASK: {' '.join(self.goal.split())}"] if self._told < 0 else []
                lines += [f"{kind.upper()}: {' '.join(text.split())}"
                          for kind, text in self.timeline[max(0, self._told):]]
                prompt = self.conversation.add_user(lines, frame, goal=self.goal,
                                                    timeline=self.timeline)
                self._told = len(self.timeline)
            else:
                prompt = self.context.build(
                    Snapshot(self.goal, tuple(self.timeline), frame, history, now))
        except ContextOverflow:
            return self._pause("context_overflow")
        request = Request(self.session_id, self.revision, str(uuid.uuid4()), frame.id, prompt,
                          now + self.cfg.request_deadline_ns)
        self.active, self.active_frame = request, frame
        self.parser = CommandParser(frame.geometry.model_wh, self.cfg.enabled_commands,
                                    self.cfg.parser_max_bytes,
                                    coordinate_space=self.cfg.coordinate_space,
                                    lenient=self.cfg.parser_lenient,
                                    reply_format=self.cfg.reply_format)
        self.mode = Mode.GENERATING
        self.gate.expect(request.key)
        if self.metrics is not None:
            self.metrics.count("requests")
            if self._correction_ns is not None:
                self.metrics.sample("correction_to_next_request_ns", now - self._correction_ns)
        self._correction_ns = None
        return [StartRequest(request),
                SetTimer("request", request.request_id, request.deadline_ns)]

    # ---- model stream -------------------------------------------------
    def _on_delta(self, ev: DeltaEvent) -> list:
        if (self.mode is not Mode.GENERATING or self.active is None
                or ev.delta.key != self.active.key):
            return []                               # late or superseded
        try:
            command = self.parser.feed(ev.delta)
        except ParseError as error:
            # Tell the model what was wrong, so the retry is a correction and not a repeat.
            wrote = " ".join((self.parser.rejected_line or "").split())[:80]
            self.timeline.append(("note", f"your reply {json.dumps(wrote)} was not a valid "
                                          f"reply ({error}). " + (
                                              'Reply with exactly one JSON object, for example: '
                                              '{"kind": "command", "command": "click 320 180"} '
                                              'or {"kind": "response", "response": "..."}'
                                              if self.cfg.reply_format == "json" else
                                              "Reply with exactly one command line in the "
                                              "listed form, for example: click 320 180")))
            return self._inference_failed(f"parse_{error}", wrote)
        if command is None:
            return []
        request, frame = self.active, self.active_frame
        if self.conversation is not None:
            self.conversation.add_assistant(self.parser.accepted_line or "")
        effects: list = [CancelRequest(request.request_id)]   # close the stream; one line is enough
        self.active = self.active_frame = self.parser = None
        self.retries_used = 0

        if isinstance(command, Say):
            # The model is talking, not acting. Show it and hand the turn back to the user.
            self.gate.expect(None)
            self.goal = None
            self.mode = Mode.IDLE
            if self.metrics is not None:
                self.metrics.count("replies")
            return effects + [Notify("say", {"request_id": request.request_id}, command.text)]

        if not isinstance(command, (Wait, Done)):
            try:
                effect, region = expected_effect(command, frame, self.cfg.region_px)
            except UnknownElement:
                self.gate.expect(None)
                return effects + [Notify("rejected", {"reason": "unknown_element"})] \
                    + self._proposal_rejected("unknown_element")
            action = Action(request.key, str(uuid.uuid4()), frame.id, command, effect, region)
            self.pending_action, self.pending_frame = action, frame
            self.mode = Mode.CHECKING
            return effects + [Dispatch(action, frame)]

        self.gate.expect(None)
        if isinstance(command, Wait):
            self.wait_count += 1
            if self.wait_count > self.cfg.max_consecutive_waits:
                return self._pause("too_many_waits", effects)
            self.mode = Mode.WAITING
            self._wait_token = self._token("wait")
            return effects + [SetTimer("wait", self._wait_token,
                                       self.clock.now() + command.ms * 1_000_000)]

        assert isinstance(command, Done)
        evidence = self.memory.latest or frame
        if self.completion_check is not None and not self.completion_check(
                evidence, self._instruction()):
            return effects + self._proposal_rejected("done_unverified")
        self.timeline.append(("action", "done"))
        self.goal = None
        self.mode = Mode.IDLE
        if self.metrics is not None:
            self.metrics.count("tasks_done")
        return effects + [Notify("done", {"request_id": request.request_id}, command.text)]

    def _on_stream_failed(self, ev: StreamFailed) -> list:
        if self.mode is Mode.GENERATING and self.active is not None and ev.key == self.active.key:
            return self._inference_failed(f"stream_{ev.reason}")
        return []

    def _inference_failed(self, reason: str, wrote: str = "") -> list:
        """No action was sent, so one retry with a fresh snapshot is safe. `wrote` is the
        model's rejected text, shown to the user (never written to the event log)."""
        effects = self._drop_active()
        if self.metrics is not None:
            self.metrics.count("inference_failures")
        if self.retries_used < self.cfg.max_inference_retries:
            self.retries_used += 1
            return effects + [Notify("retry", {"reason": reason},
                                     f"model wrote: {wrote}" if wrote else "")] \
                + self._enter_ready()
        return self._pause(f"inference_failed:{reason}", effects)

    # ---- gate results -------------------------------------------------
    def _on_receipt(self, ev: ReceiptEvent) -> list:
        receipt, action = ev.receipt, self.pending_action
        if action is None or receipt.action_id != action.action_id:
            if receipt.status in (ReceiptStatus.SENT, ReceiptStatus.UNKNOWN):
                return self._pause("orphan_receipt")   # input went out that nobody tracks
            return []
        ids = {"action_id": action.action_id, "request_id": action.request_key[2],
               "frame_id": action.frame_id, "status": receipt.status.value}

        if receipt.status is ReceiptStatus.SENT:
            self.pending_receipt = receipt
            self.wait_count = self.rejection_count = 0
            if self.metrics is not None:
                self.metrics.count("actions_sent")
                self.metrics.sample("capture_to_dispatch_ns",
                                    receipt.sent_ns - self.pending_frame.capture_start_ns)
            effects: list = [Notify("sent", ids)]
            if self.mode is Mode.PAUSED:
                return effects                      # reconciled on resume
            self.mode = Mode.VERIFYING
            return effects + [self._effect_timer(receipt.sent_ns), RequestRefresh()]

        if receipt.status is ReceiptStatus.UNKNOWN:
            self.pending_receipt = receipt          # kept for reconciliation; never replayed
            return self._pause("unknown_outcome", [Notify("unknown", ids)])

        # Nothing reached the OS.
        self.receipts.append(receipt)
        command = action.command
        self._clear_pending()
        if receipt.status is ReceiptStatus.DRY_RUN:
            # Say plainly that nothing was wrong with it, or the model takes the lack of
            # effect as a failure and tries something else on the next ask.
            self.timeline.append(("note", f"{render(command, True)} -> shown to the user as a "
                                          "preview and NOT carried out, so the screen is "
                                          "unchanged. If it is still the right next action, "
                                          "give the same command again"))
            return self._pause("dry_run", [Notify("dry_run", ids, render(command))])
        effects = [Notify("rejected", {**ids, "reason": receipt.reason})]
        if self.mode is Mode.PAUSED:
            return effects
        if receipt.reason == "needs_approval":
            return self._pause("needs_approval", effects)
        if receipt.reason.startswith("stale"):
            return effects + self._enter_ready()    # superseded by a correction, not a fault
        return effects + self._proposal_rejected(receipt.reason)

    def _proposal_rejected(self, reason: str) -> list:
        self.rejection_count += 1
        if self.rejection_count > self.cfg.max_consecutive_rejections:
            return self._pause("too_many_rejections")
        self.gate.revoke()
        return self._enter_ready()

    def _try_verify(self, frame: Frame) -> list:
        receipt, action = self.pending_receipt, self.pending_action
        if receipt is None or frame.capture_start_ns <= receipt.sent_ns:
            return []                               # captured before dispatch: not evidence
        if not check_effect(action, self.pending_frame, frame, self.cfg):
            return []
        self.receipts.append(replace(receipt, status=ReceiptStatus.CONFIRMED,
                                     observed_frame_id=frame.id))
        self.timeline.append(("action", f"{render(action.command, True)} -> confirmed"))
        effects = [Notify("confirmed", {"action_id": action.action_id, "frame_id": frame.id})]
        self._clear_pending()
        self.mode = Mode.READY
        self.fresh_after_ns = receipt.sent_ns
        if self.cfg.settle_max_ms > 0:
            self._settle_thumb = frame.thumbnail      # decide once the screen stops changing
            return effects
        return effects + self._start_request(frame)   # this frame is the next context

    # ---- timers -------------------------------------------------------
    def _on_timer(self, ev: TimerEvent) -> list:
        if ev.name == "request":
            if (self.mode is Mode.GENERATING and self.active is not None
                    and ev.token == self.active.request_id):
                return self._inference_failed("deadline")
        elif ev.name == "wait":
            if self.mode is Mode.WAITING and ev.token == self._wait_token:
                self._wait_token = None
                return self._enter_ready()
        elif ev.name == "effect":
            if self.mode is Mode.VERIFYING and ev.token == self._effect_token:
                action, receipt = self.pending_action, self.pending_receipt
                if isinstance(action.command, Scroll):
                    # A scroll at the end of a page changes nothing and is safe to have sent.
                    self.receipts.append(replace(receipt, reason="no_visible_change"))
                    self.timeline.append(
                        ("note", f"{render(action.command, True)} -> no visible change"))
                    self._clear_pending()
                    return self._enter_ready()
                self.pending_receipt = replace(self.pending_receipt,
                                               status=ReceiptStatus.UNKNOWN,
                                               reason="effect_timeout")
                return self._pause("unknown_outcome")
        return []

    # ---- helpers ------------------------------------------------------
    def _instruction(self) -> str:
        """What the user wants now: the latest correction, or the goal if there is none."""
        return next((text for kind, text in reversed(self.timeline) if kind == "correction"),
                    self.goal)

    def _pause(self, reason: str, effects: list | None = None) -> list:
        out = list(effects or [])
        self.gate.revoke()
        self.gate.block()
        out += self._drop_active()
        self.mode = Mode.PAUSED
        self.pause_reason = reason
        self._wait_token = self._effect_token = None
        return out + [Notify("paused", {"reason": reason, "revision": self.revision})]

    def _drop_active(self) -> list:
        effects: list = []
        if self.active is not None:
            effects.append(CancelRequest(self.active.request_id))
        self.active = self.active_frame = self.parser = None
        self.gate.expect(None)
        return effects

    def _clear_pending(self) -> None:
        self.pending_action = self.pending_frame = self.pending_receipt = None
        self._effect_token = None

    def _token(self, name: str) -> str:
        self._timer_serial += 1
        return f"{name}-{self._timer_serial}"

    def _effect_timer(self, start_ns: int) -> SetTimer:
        self._effect_token = self._token("effect")
        return SetTimer("effect", self._effect_token, start_ns + self.cfg.effect_deadline_ns)

    _HANDLERS = {
        Instruction: _on_instruction, Correction: _on_correction, Stop: _on_stop,
        Resume: _on_resume, Close: _on_close, FrameEvent: _on_frame, DeltaEvent: _on_delta,
        StreamFailed: _on_stream_failed, ReceiptEvent: _on_receipt, TimerEvent: _on_timer,
    }
