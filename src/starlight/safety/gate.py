"""The local action gate: the last check before any input reaches the OS.

Every method is synchronous and runs on the controller's event loop, so a
revocation can never interleave with a dispatch. The gate owns the session
revision.
"""
from __future__ import annotations

from typing import Callable

from ..core.clock import Clock
from ..core.config import Config
from ..act.desktop import Desktop, OutOfBounds, model_to_os
from ..capture.imaging import region_diff
from ..capture.memory import FrameMemory
from ..act.verify import center
from ..core.keys import MODIFIERS, parse_chord
from ..core.records import (Action, Done, ELEMENT_COMMANDS, Frame, Hold, Open, Press, Receipt,
                       ReceiptStatus, Release, RequestKey, Say, Type, TypeElement, Wait, points_of, render)

# Returns "allow", "deny" or "ask". "ask" means the user must approve first.
Permission = Callable[[Action, Frame], str]


class Gate:
    def __init__(self, desktop: Desktop, memory: FrameMemory, clock: Clock, config: Config, *,
                 permission: Permission | None = None, metrics=None,
                 initial_revision: int = 0) -> None:
        self.desktop = desktop
        self.memory = memory
        self.clock = clock
        self.cfg = config
        self.permission = permission
        self.metrics = metrics
        self.revision = initial_revision
        self.blocked = False
        self.journal: list[tuple[str, ReceiptStatus, int]] = []
        self._expected: RequestKey | None = None
        self._trusted_lines: set[str] = set()
        self._trusted_until = 0
        self._seen: set[str] = set()
        self._approved = False
        self._held: set[str] = set()
        chords = lambda names: frozenset(                      # noqa: E731
            "+".join(parse_chord(name) or (name,)) for name in names)
        self._blocked_chords = chords(config.blocked_chords)
        self._confirm_chords = chords(config.confirm_keys)
        self._open_allowlist = frozenset(t.casefold() for t in config.open_allowlist)

    # ---- revocation ---------------------------------------------------
    def revoke(self) -> int:
        """Invalidate every outstanding proposal. Returns the new revision."""
        self.revision += 1
        self._expected = None
        return self.revision

    def block(self) -> None:
        """Stop or takeover: refuse all input and let go of held keys and buttons."""
        self.blocked = True
        self._expected = None
        self._approved = False
        self._held.clear()
        self.desktop.release_all()

    def unblock(self) -> None:
        self.blocked = False

    def expect(self, key: RequestKey | None) -> None:
        """Name the one request whose proposal may dispatch."""
        self._expected = key

    def trust(self, lines: tuple[str, ...], ttl_s: float = 10.0) -> None:
        """The user typed these commands themselves a moment ago. For a short while they
        are not held to the limits set for the model: the open list and the list of
        enabled commands. Everything else (blocked shortcuts, the screen checks) applies."""
        self._trusted_lines = {" ".join(line.split()).casefold() for line in lines}
        self._trusted_until = self.clock.now() + int(ttl_s * 1e9)

    def trusted(self, command) -> bool:
        if self.clock.now() > self._trusted_until:
            return False
        if isinstance(command, Open):
            return f"open {command.target}".casefold() in {
                line.replace('"', "") for line in self._trusted_lines}
        verb = render(command).split(" ", 1)[0]
        return any(line.removeprefix("centre:").split(" ", 1)[0] == verb
                   for line in self._trusted_lines)

    def approve_next(self) -> None:
        """The user approved one action that needs confirmation. Used up by the next one."""
        self._approved = True

    # ---- dispatch -----------------------------------------------------
    def dispatch(self, action: Action, pinned: Frame) -> Receipt:
        if action.action_id in self._seen:
            self._count("duplicate_actions")
            return self._reject(action, "duplicate")
        self._seen.add(action.action_id)
        if self.blocked:
            return self._reject(action, "blocked")
        if action.request_key[1] != self.revision:
            return self._reject(action, "stale_revision")
        if action.request_key != self._expected:
            return self._reject(action, "stale_request")
        command = action.command
        if isinstance(command, (Wait, Done, Say)):
            return self._reject(action, "not_dispatchable")
        reason = self._check_target(action, pinned)
        if reason:
            return self._reject(action, reason)
        try:
            if isinstance(command, ELEMENT_COMMANDS):
                model_points = (center(self.memory.latest.find_like(
                    action.expected_effect.element)),)
            else:
                model_points = points_of(command)
            points = tuple(model_to_os(pinned.geometry, x, y) for x, y in model_points)
        except OutOfBounds:
            return self._reject(action, "out_of_bounds")
        verdict = self._policy(command)
        if verdict == "allow" and self.permission:
            verdict = self.permission(action, pinned)
        if verdict == "ask":
            if not self._approved:
                return self._reject(action, "needs_approval")
            self._approved = False
        elif verdict != "allow":
            return self._reject(action, verdict if verdict != "deny" else "denied")
        if self.cfg.dry_run:
            return Receipt(action.action_id, ReceiptStatus.DRY_RUN, reason="dry_run")

        self._expected = None                       # one action per request
        self.journal.append((action.action_id, ReceiptStatus.DISPATCHING, self.clock.now()))
        if isinstance(command, Hold):               # recorded first: it may be down even if
            self._held.add(command.key)             # the send then fails
        try:
            acknowledged = bool(self.desktop.send(command, points))
            reason = None if acknowledged else "no_ack"
        except Exception:
            acknowledged, reason = False, "send_error"
        if isinstance(command, Release) and acknowledged:
            self._held.discard(command.key)
        sent_ns = self.clock.now()
        status = ReceiptStatus.SENT if acknowledged else ReceiptStatus.UNKNOWN
        self.journal.append((action.action_id, status, sent_ns))
        return Receipt(action.action_id, status, sent_ns, None, reason)

    def _policy(self, command) -> str:
        """Local rules that need no screen: "allow", "ask", or the reason to reject."""
        if isinstance(command, Press):
            chord = "+".join(command.keys)
            if chord in self._blocked_chords:
                return "chord_blocked"
            if chord in self._confirm_chords:
                return "ask"
        elif isinstance(command, Hold):
            if command.key not in MODIFIERS:
                return "hold_not_modifier"
            if len(self._held | {command.key}) > self.cfg.max_held_keys:
                return "too_many_held_keys"
        elif isinstance(command, Open):
            if (command.target.casefold() not in self._open_allowlist
                    and not self.trusted(command)):
                return "open_not_allowed"
        return "allow"

    def _check_target(self, action: Action, pinned: Frame) -> str | None:
        latest = self.memory.latest
        now = self.clock.now()
        if latest is None or now - latest.capture_start_ns > self.cfg.gate_max_frame_age_ns:
            return "no_fresh_frame"
        live = self.desktop.inspect()
        for seen in (latest, live):
            if seen.geometry != pinned.geometry:
                return "stale_geometry"
            if seen.window_id != pinned.window_id:
                return "foreground_changed"
            if seen.modal_id != pinned.modal_id:
                return "modal_changed"
        command = action.command
        target = action.expected_effect.element
        if isinstance(command, Type):
            # Typing goes wherever the keyboard focus is. With an element list, the focus
            # must be the same input field the model saw. Without one it cannot be checked.
            if pinned.ui_map and not self.cfg.targets:
                then, now_el = pinned.focused(), latest.focused()
                if (then is None or now_el is None or then.role != "input"
                        or (now_el.role, now_el.label) != (then.role, then.label)):
                    return "no_focused_field"
        elif target is not None:
            now_el = latest.find_like(target)
            if now_el is None:
                return "element_missing"
            if now_el.bbox != target.bbox:
                return "target_moved"
        if isinstance(command, TypeElement) and target is not None and target.role != "input":
            return "not_a_text_field"
        if action.region[2] > 0 and region_diff(
                pinned.image, latest.image, action.region) > self.cfg.region_threshold:
            return "target_changed"
        return None

    def _reject(self, action: Action, reason: str) -> Receipt:
        self._count("gate_rejections")
        return Receipt(action.action_id, ReceiptStatus.REJECTED, reason=reason)

    def _count(self, name: str) -> None:
        if self.metrics is not None:
            self.metrics.count(name)
