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
from ..core.commands import ALL_COMMANDS, CommandParser, ParseError, parse_line
from ..act.desktop import os_to_model
from ..core.config import Config
from .context import ContextBuilder, ContextOverflow, Snapshot
from .conversation import Conversation
from .events import (CancelRequest, Close, Correction, DeltaEvent, Direct, Dispatch, FrameEvent,
                     Instruction, Notify, ReceiptEvent, RequestRefresh, Resume, SetTimer,
                     StartRequest, Stop, StreamFailed, TimerEvent, Undo)
from .undo import inverse
from ..safety.gate import Gate
from ..capture.memory import FrameMemory
from ..capture.imaging import distinct, glance, magnify
from ..core.records import Prompt, Turn
from ..core.records import (Action, Done, Frame, Mode, Receipt, ReceiptStatus, Request, Say, Scroll, Wait,
                      render)
from ..act.verify import UnknownElement, center, check_effect, expected_effect, snap
from ..core.records import Click, Focus, PressElement, Type, TypeElement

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
        # Commands the model listed after the first one in its reply. Each is sent only
        # once the one before it is confirmed; anything else empties the list.
        self._queue: list = []
        self._queue_request: Request | None = None
        self._queue_waiting = False                 # its next command needs a fresh frame
        # Views of the screen after the last action, oldest first, for the next request.
        self._after: list[Frame] = []
        self._after_sent_ns = 0
        self._observe_token: str | None = None
        self._zoom: dict | None = None              # a second look in progress (see _look_closer)
        self._aimed = False                         # the last click was placed on a listed target
        self._said = ""                             # the words of the reply being carried out
        # Undo: the commands that were sent, newest last, and a reversal in progress.
        self._sent_commands: list = []
        self._undo_plan: list = []
        self._undoing = False
        self._undo_report: tuple[int, list[str]] = (0, [])
        self._plan_kind = "undo"                    # "undo", or "direct" for typed commands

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
        self._queue = []                            # planned before the correction
        self._undo_plan, self._undoing = [], False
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

    def _on_undo(self, ev: Undo) -> list:
        """Reverse the last commands that were sent, newest first. Whatever the session
        was doing ends; afterwards it is idle and waits for the user."""
        taken = self._sent_commands[-max(1, min(ev.count, 50)):]
        if not taken:
            return [Notify("undo", {"count": 0}, "Nothing to undo.")]
        plan, skipped = [], []
        for command in reversed(taken):
            steps = inverse(command, ev.chord)
            if steps is None:
                skipped.append(render(command))
            else:
                plan += steps
        self.gate.revoke()                          # whatever is in flight is void
        effects = self._drop_active()
        self._queue = []
        self._clear_pending()
        self._wait_token = None
        if self.mode is Mode.PAUSED:
            self.gate.unblock()
            self.pause_reason = None
        del self._sent_commands[-len(taken):]
        self.goal = None
        self._undo_report = (len(taken), skipped)
        self._plan_kind = "undo"
        if not plan:
            return effects + self._finish_undo()
        self._undo_plan = plan
        self.mode = Mode.READY                      # the first step needs a fresh frame
        self.fresh_after_ns = self.clock.now()
        self._settle_thumb = None
        return effects + [RequestRefresh()]

    def _on_direct(self, ev: Direct) -> list:
        """Commands the user typed, run without the model: through the same gate, checked
        the same way, and remembered for undo. Only when no task is running."""
        if self.mode not in (Mode.IDLE, Mode.PAUSED) or not ev.lines:
            return [Notify("direct", {"count": 0}, "Busy with a task. Stop it first.")]
        self.gate.revoke()
        effects = self._drop_active()
        self._queue = []
        self._clear_pending()
        if self.mode is Mode.PAUSED:
            self.gate.unblock()
            self.pause_reason = None
        self.goal = None
        self._plan_kind = "direct"
        self._undo_report = (len(ev.lines), [])
        self._undo_plan = list(ev.lines)            # made into commands on the first frame
        self.mode = Mode.READY
        self.fresh_after_ns = self.clock.now()
        self._settle_thumb = None
        return effects + [RequestRefresh()]

    def _typed_command(self, line: str, frame: Frame):
        """One typed line as a command against `frame`. Coordinates are screen points."""
        width, height = frame.geometry.model_wh
        if line.startswith("centre:scroll "):
            dx, dy = (int(part) for part in line.split()[1:3])
            return Scroll(width // 2, height // 2, dx, dy)
        command = parse_line(line, (1 << 20, 1 << 20), ALL_COMMANDS)
        points = {"x": "y", "x2": "y2"}
        for kx, ky in points.items():
            if hasattr(command, kx):
                mx, my = os_to_model(frame.geometry, getattr(command, kx), getattr(command, ky))
                if not (0 <= mx < width and 0 <= my < height):
                    raise ParseError("outside_screen")
                command = replace(command, **{kx: mx, ky: my})
        return command

    def _start_undo(self, frame: Frame) -> list:
        plan, self._undo_plan = self._undo_plan, []
        if self._plan_kind == "direct":
            try:
                plan = [self._typed_command(line, frame) for line in plan]
            except (ParseError, ValueError) as error:
                self._undo_report = (0, [])
                self._undoing = True
                return self._finish_undo(complete=False, why=str(error))
            self._undo_report = (len(plan), [render(command) for command in plan])
        self._undoing = True
        self._queue = plan
        self._queue_request = Request(self.session_id, self.revision, str(uuid.uuid4()),
                                      frame.id, None, self.clock.now())
        return self._next_queued(frame)

    def _finish_undo(self, complete: bool = True, why: str = "") -> list:
        count, skipped = self._undo_report
        self._undoing, self._undo_plan, self._queue = False, [], []
        self.gate.expect(None)
        self.goal = None
        self.mode = Mode.IDLE
        if self._plan_kind == "direct":
            text = ("Done: " + "; ".join(skipped) if complete else
                    "Could not do that" + (f" ({why})" if why else "") + ".")
            return [Notify("direct", {"count": count if complete else 0}, text)]
        done = count - len(skipped)
        text = (f"Undid {done} of the last {count} action{'s' if count != 1 else ''}."
                if complete else "Undo stopped before it finished.")
        if skipped:
            text += " No way to reverse: " + "; ".join(skipped) + "."
        return [Notify("undo", {"count": done}, text)]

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
            if self._undo_plan:
                return self._start_undo(frame)
            if self._queue_waiting and self._queue:
                self._queue_waiting = False
                return self._next_queued(frame)
            if self._after and len(self._after) < self.cfg.after_frames:
                self._after.append(frame)           # one more look before deciding
                if len(self._after) < self.cfg.after_frames:
                    return self._observe_again(frame)
            if self._settling(frame):
                return []                           # still changing: decide on a later frame
            return self._start_request(frame)
        if self.mode is Mode.VERIFYING:
            return self._try_verify(frame)
        return []                                   # routine frame: the latest slot has it

    def _enter_ready(self) -> list:
        if self._undoing:                           # a reversal step failed: stop there
            return self._finish_undo(complete=False)
        self._queue, self._queue_waiting = [], False   # the model decides again from here
        self._after = []
        self.mode = Mode.READY
        self.fresh_after_ns = self.clock.now()
        self._settle_thumb = None
        return [RequestRefresh()]

    def _observe_again(self, frame: Frame) -> list:
        """Ask for the next view of the screen, one gap after `frame`."""
        gap = int(self.cfg.after_frame_gap_ms * 1e6)
        self.fresh_after_ns = frame.capture_start_ns + gap
        self._observe_token = self._token("observe")
        return [SetTimer("observe", self._observe_token, self.clock.now() + gap)]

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
        earlier, self._after = [f for f in self._after if f.id != frame.id], []
        glances = tuple(
            (f"AFTER your last action, {max(0, (f.capture_start_ns - self._after_sent_ns)) // 1_000_000} "
             f"ms later (small view of frame {f.id}: judge the result, take no coordinates "
             "from it)", glance(f, self.cfg.after_glance_scale))
            for f in earlier[-(self.cfg.after_frames - 1):]) if earlier else ()
        try:
            if self.conversation is not None:
                lines = [f"TASK: {' '.join(self.goal.split())}"] if self._told < 0 else []
                lines += [f"{kind.upper()}: {' '.join(text.split())}"
                          for kind, text in self.timeline[max(0, self._told):]]
                prompt = self.conversation.add_user(lines, frame, goal=self.goal,
                                                    timeline=self.timeline, glances=glances)
                self._told = len(self.timeline)
            else:
                history += tuple(small for _, small in glances)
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
                                    reply_format=self.cfg.reply_format,
                                    max_commands=self.cfg.max_commands_per_reply)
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
        if self._zoom is not None:
            return self._on_zoom_delta(ev)
        try:
            command = self.parser.feed(ev.delta)
        except ParseError as error:
            # Tell the model what was wrong, so the retry is a correction and not a repeat.
            wrote = " ".join((self.parser.rejected_line or "").split())[:80]
            self.timeline.append(("note", f"your reply {json.dumps(wrote)} was not a valid "
                                          f"reply ({error}). " + (
                                              'Reply with exactly one JSON object, for example: '
                                              '{"reply": "Clicking it.", "actions": '
                                              '[{"action": "click", "x": 320, "y": 180}], '
                                              '"done": false}'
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
        said, queued = self.parser.reply_text, list(self.parser.queued)
        self.active = self.active_frame = self.parser = None
        self.retries_used = 0
        if said:                                    # words that came with commands
            effects.append(Notify("say", {"request_id": request.request_id}, said))
        self._queue, self._queue_request, self._said = queued, request, said
        return effects + self._run(command, request, frame)

    def _queue_on_next_frame(self) -> list:
        """Carry on with the listed commands once a frame newer than now has arrived."""
        self._queue_waiting = True
        self.mode = Mode.READY
        self.fresh_after_ns = self.clock.now()
        self._settle_thumb = None
        return [RequestRefresh()]

    def _aim(self, command, frame: Frame):
        """Turn a target chosen by number into a plain click at its centre, and move a
        click that is on or just beside a small listed target to that target's centre.
        The list is a hint for aiming; the gate's pixel check is what guards the click."""
        if isinstance(command, (PressElement, Focus, TypeElement)):
            element = next((e for e in frame.ui_map if e.id == command.element_id), None)
            if element is None:
                raise UnknownElement(command.element_id)
            if isinstance(command, TypeElement):       # click the field, then type
                self._queue.insert(0, Type(command.text))
            self._aimed = True
            return Click(*center(element))
        if isinstance(command, Click) and self.cfg.snap_px > 0 and frame.ui_map:
            x, y = snap(frame, command.x, command.y, self.cfg.snap_px)
            self._aimed = (x, y) != (command.x, command.y)
            return replace(command, x=x, y=y)
        return command

    # ---- the zoomed second look ----------------------------------------
    _ZOOM_SCHEMA = {"type": "object", "additionalProperties": False,
                    "required": ["found", "x", "y"],
                    "properties": {"found": {"type": "boolean"}, "x": {"type": "integer"},
                                   "y": {"type": "integer"}}}

    def _look_closer(self, command: Click, request: Request, frame: Frame, said: str) -> list:
        """Before a click aimed by coordinates alone, show the model a magnified view of
        the area around the point and let it place the click again. A general model is
        often a few dozen pixels off on a full screen and much better on a close-up.
        The exchange is a one-off request: it is not added to the conversation."""
        scale = self.cfg.zoom_scale
        zoomed, (left, top) = magnify(frame, command.x, command.y, self.cfg.zoom_fraction, scale)
        zw, zh = zoomed.geometry.model_wh
        norm = self.cfg.coordinate_space == "norm1000"
        px, py = (command.x - left) * scale, (command.y - top) * scale
        if norm:
            px, py = px * 1000 // zw, py * 1000 // zh
        system = ("You are checking one click before it is made. The image is a magnified "
                  "part of the screen. Reply with exactly one JSON object and nothing else: "
                  '{"found": true, "x": X, "y": Y} with the centre of the thing to click, '
                  "in this image, or {\"found\": false, \"x\": 0, \"y\": 0} if it is not "
                  "in this image. " + ("Coordinates are integers from 0 to 1000 across this "
                                       "image." if norm else
                                       "Coordinates are pixels of this image."))
        text = (f"TASK: {' '.join((self.goal or '').split())}\n"
                + (f"INTENT: {' '.join(said.split())}\n" if said else "")
                + f"The click is planned at {px} {py} in this magnified image.")
        prompt = Prompt(system, "", (), "", zoomed, 0, 40, (Turn("user", text, zoomed),), None,
                        self._ZOOM_SCHEMA)
        look = Request(self.session_id, self.revision, str(uuid.uuid4()), frame.id, prompt,
                       self.clock.now() + self.cfg.request_deadline_ns)
        self._zoom = {"command": command, "request": request, "frame": frame, "left": left,
                      "top": top, "size": (zw, zh), "text": ""}
        self.active, self.active_frame, self.parser = look, frame, None
        self.mode = Mode.GENERATING
        if self.metrics is not None:
            self.metrics.count("zoom_looks")
        return [StartRequest(look), SetTimer("request", look.request_id, look.deadline_ns)]

    def _on_zoom_delta(self, ev: DeltaEvent) -> list:
        zoom = self._zoom
        zoom["text"] += ev.delta.text
        try:
            answer, _ = json.JSONDecoder().raw_decode(zoom["text"].lstrip())
        except ValueError:
            if not ev.delta.final:
                return []
            return self._zoom_done(zoom["command"])          # unreadable: keep the first aim
        if not isinstance(answer, dict):
            return self._zoom_done(zoom["command"])
        if answer.get("found") is False:
            command = zoom["command"]
            effects = [CancelRequest(self.active.request_id)]
            self.active = self.active_frame = self._zoom = None
            self.gate.expect(None)
            self.timeline.append(("note", f"{render(command, True)} -> not sent: in a closer "
                                          "look the target was not at that spot. Look at "
                                          "CURRENT again and choose the target anew"))
            return effects + [Notify("rejected", {"reason": "zoom_not_found"})] \
                + self._proposal_rejected("zoom_not_found")
        x, y = answer.get("x"), answer.get("y")
        if not all(isinstance(v, int) and not isinstance(v, bool) for v in (x, y)):
            return self._zoom_done(zoom["command"])
        zw, zh = zoom["size"]
        if self.cfg.coordinate_space == "norm1000":
            x, y = x * zw // 1000, y * zh // 1000
        x, y = min(max(0, x), zw - 1), min(max(0, y), zh - 1)
        scale = self.cfg.zoom_scale
        return self._zoom_done(replace(zoom["command"], x=zoom["left"] + x // scale,
                                       y=zoom["top"] + y // scale))

    def _zoom_done(self, command: Click) -> list:
        """Send the click, placed by the second look or as first aimed."""
        zoom, self._zoom = self._zoom, None
        effects: list = [CancelRequest(self.active.request_id)]
        self.active = self.active_frame = None
        first = zoom["command"]
        if (command.x, command.y) != (first.x, first.y):
            effects.append(Notify("zoom", {"dx": command.x - first.x, "dy": command.y - first.y}))
        self.gate.expect(zoom["request"].key)
        return effects + self._send(command, zoom["request"], zoom["frame"])

    def _send(self, command, request: Request, frame: Frame) -> list:
        """Hand one command to the gate."""
        try:
            effect, region = expected_effect(command, frame, self.cfg.region_px,
                                             soft=self.cfg.targets)
        except UnknownElement:
            self.gate.expect(None)
            return [Notify("rejected", {"reason": "unknown_element"})] \
                + self._proposal_rejected("unknown_element")
        action = Action(request.key, str(uuid.uuid4()), frame.id, command, effect, region)
        self.pending_action, self.pending_frame = action, frame
        self.mode = Mode.CHECKING
        return [Dispatch(action, frame)]

    def _next_queued(self, frame: Frame) -> list:
        """The next command of the model's last reply, decided against `frame`."""
        command, request = self._queue.pop(0), self._queue_request
        self.gate.expect(request.key)
        return self._run(command, request, frame)

    def _run(self, command, request: Request, frame: Frame) -> list:
        """Carry out one parsed command of `request`'s reply."""
        effects: list = []
        if isinstance(command, Say):
            # The model is talking, not acting. Show it and hand the turn back to the user.
            self.gate.expect(None)
            self.goal = None
            self.mode = Mode.IDLE
            if self.metrics is not None:
                self.metrics.count("replies")
            return effects + [Notify("say", {"request_id": request.request_id}, command.text)]

        if not isinstance(command, (Wait, Done)):
            self._aimed = False
            try:
                if self.cfg.targets:
                    command = self._aim(command, frame)
            except UnknownElement:
                self.gate.expect(None)
                return effects + [Notify("rejected", {"reason": "unknown_element"})] \
                    + self._proposal_rejected("unknown_element")
            if (self.cfg.zoom_look and isinstance(command, Click) and not self._aimed
                    and self.conversation is not None and not self._undoing):
                return effects + self._look_closer(command, request, frame, self._said)
            return effects + self._send(command, request, frame)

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
        if self._zoom is not None:                  # the second look failed: keep the first aim
            return self._zoom_done(self._zoom["command"])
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
            if not self._undoing or self._plan_kind == "direct":
                self._sent_commands.append(action.command)
                del self._sent_commands[:-50]
            if self.mode is Mode.PAUSED:
                return effects                      # reconciled on resume
            self.mode = Mode.VERIFYING
            return effects + [self._effect_timer(receipt.sent_ns), RequestRefresh()]

        if receipt.status is ReceiptStatus.UNKNOWN:
            self.pending_receipt = receipt          # kept for reconciliation; never replayed
            return self._unknown_outcome([Notify("unknown", ids)])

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
        if self._queue:
            return effects + self._next_queued(frame)   # the rest of the same reply
        if self._undoing:
            return effects + self._finish_undo()
        self.mode = Mode.READY
        self.fresh_after_ns = receipt.sent_ns
        if self.cfg.after_frames > 1:
            # Let the model watch the result for a moment before it decides again.
            self._after, self._after_sent_ns = [frame], receipt.sent_ns
            self._settle_thumb = None
            return effects + self._observe_again(frame)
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
                if self._queue:
                    return self._queue_on_next_frame()
                return self._enter_ready()
        elif ev.name == "observe":
            if self.mode is Mode.READY and ev.token == self._observe_token and self._after:
                return [RequestRefresh()]           # a still screen sends no frame unasked
        elif ev.name == "effect":
            if self.mode is Mode.VERIFYING and ev.token == self._effect_token:
                action, receipt = self.pending_action, self.pending_receipt
                if self._undoing:
                    # A reversal often shows nothing (the text was already gone): go on.
                    self.receipts.append(replace(receipt, reason="no_visible_change"))
                    self._clear_pending()
                    if self._queue:
                        return self._queue_on_next_frame()
                    return self._finish_undo()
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
                return self._unknown_outcome([])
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
        self._queue = []
        self._after = []
        self._undo_plan, self._undoing = [], False
        self.mode = Mode.PAUSED
        self.pause_reason = reason
        self._wait_token = self._effect_token = None
        return out + [Notify("paused", {"reason": reason, "revision": self.revision})]

    def _drop_active(self) -> list:
        effects: list = []
        if self.active is not None:
            effects.append(CancelRequest(self.active.request_id))
        self.active = self.active_frame = self.parser = self._zoom = None
        self.gate.expect(None)
        return effects

    def _unknown_outcome(self, effects: list) -> list:
        """An action whose effect was not seen. By default the session carries on: the
        model is told, looks at the screen again and decides. The action is never
        replayed here. With `pause_on_unknown` it pauses for the user instead."""
        if self.cfg.pause_on_unknown:
            return self._pause("unknown_outcome", effects)
        self.timeline.append(("note", f"{render(self.pending_action.command, True)} -> outcome "
                                      "unknown; check the screen before repeating it"))
        self.receipts.append(self.pending_receipt)
        self._clear_pending()
        return effects + self._enter_ready()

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
        Resume: _on_resume, Undo: _on_undo, Direct: _on_direct, Close: _on_close, FrameEvent: _on_frame, DeltaEvent: _on_delta,
        StreamFailed: _on_stream_failed, ReceiptEvent: _on_receipt, TimerEvent: _on_timer,
    }
