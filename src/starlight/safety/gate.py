"""The local action gate: the last check before any input reaches the OS.

Every method is synchronous and runs on the controller's event loop, so a
revocation can never interleave with a dispatch. The gate owns the session
revision.
"""
from __future__ import annotations

from typing import Callable

from ..clock import Clock
from ..config import Config
from ..act.desktop import Desktop, OutOfBounds, model_to_os
from ..capture.imaging import region_diff
from ..capture.memory import FrameMemory
from ..records import Action, Click, Frame, Receipt, ReceiptStatus, RequestKey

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
        self._seen: set[str] = set()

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
        self.desktop.release_all()

    def unblock(self) -> None:
        self.blocked = False

    def expect(self, key: RequestKey | None) -> None:
        """Name the one request whose proposal may dispatch."""
        self._expected = key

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
        if not isinstance(command, Click):
            return self._reject(action, "not_dispatchable")
        reason = self._check_target(action, pinned)
        if reason:
            return self._reject(action, reason)
        try:
            os_xy = model_to_os(pinned.geometry, command.x, command.y)
        except OutOfBounds:
            return self._reject(action, "out_of_bounds")
        verdict = self.permission(action, pinned) if self.permission else "allow"
        if verdict == "ask":
            return self._reject(action, "needs_approval")
        if verdict != "allow":
            return self._reject(action, "denied")
        if self.cfg.dry_run:
            return Receipt(action.action_id, ReceiptStatus.DRY_RUN, reason="dry_run")

        self._expected = None                       # one action per request
        self.journal.append((action.action_id, ReceiptStatus.DISPATCHING, self.clock.now()))
        try:
            acknowledged = bool(self.desktop.send(command, os_xy))
            reason = None if acknowledged else "no_ack"
        except Exception:
            acknowledged, reason = False, "send_error"
        sent_ns = self.clock.now()
        status = ReceiptStatus.SENT if acknowledged else ReceiptStatus.UNKNOWN
        self.journal.append((action.action_id, status, sent_ns))
        return Receipt(action.action_id, status, sent_ns, None, reason)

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
        target = action.expected_effect.element
        if target is not None:
            now_el = latest.find_like(target)
            if now_el is None:
                return "element_missing"
            if now_el.bbox != target.bbox:
                return "target_moved"
        if region_diff(pinned.image, latest.image, action.region) > self.cfg.region_threshold:
            return "target_changed"
        return None

    def _reject(self, action: Action, reason: str) -> Receipt:
        self._count("gate_rejections")
        return Receipt(action.action_id, ReceiptStatus.REJECTED, reason=reason)

    def _count(self, name: str) -> None:
        if self.metrics is not None:
            self.metrics.count(name)
