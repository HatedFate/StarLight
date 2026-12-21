"""Capture worker. It never waits for inference."""
from __future__ import annotations

import asyncio
import time
from typing import AsyncIterator

from ..core.clock import Clock
from ..core.config import Config
from ..act.desktop import Desktop
from .imaging import distinct, thumbnail
from ..core.records import Frame


class CaptureWorker:
    def __init__(self, desktop: Desktop, clock: Clock, config: Config) -> None:
        self.desktop = desktop
        self.clock = clock
        self.cfg = config
        self._next_id = 1
        self._refresh = asyncio.Event()
        self._stopped = False
        self.active = True          # False while no task runs: capture at capture_idle_hz
        self._targets: tuple = ()   # what the desktop found on the screen of _targets_thumb
        self._targets_thumb: bytes | None = None
        self._targets_at = 0.0
        self.targets_error: str | None = None

    def request_refresh(self) -> None:
        """Ask for a capture now instead of at the next tick."""
        self._refresh.set()

    def stop(self) -> None:
        self._stopped = True
        self._refresh.set()

    def capture_once(self) -> Frame:
        frame_id = self._next_id
        self._next_id += 1
        start_ns = self.clock.now()               # timestamp before reading pixels
        obs = self.desktop.capture()
        thumb = thumbnail(obs.image, self.cfg.thumbnail_wh)
        return Frame(frame_id, start_ns, obs.window_id, obs.geometry, obs.image,
                     obs.ui_map or self._find_targets(thumb),
                     obs.focus_id, obs.modal_id, thumb, len(obs.image.pixels) + len(thumb))

    def _find_targets(self, thumb: bytes) -> tuple:
        """The desktop's list of controls and text for this capture. Finding them takes
        longer than a capture, so it is done during a task only, and again only when the
        screen has changed or two seconds have passed."""
        finder = getattr(self.desktop, "targets", None)
        if finder is None or not self.cfg.targets or not self.active or self.targets_error:
            return ()
        now = time.monotonic()
        if (self._targets_thumb is None or now - self._targets_at > 2.0
                or distinct(self._targets_thumb, thumb, self.cfg)):
            try:
                self._targets = tuple(finder(self.cfg.max_targets, self.cfg.ocr))
            except Exception as error:           # never let this stop the capture
                self.targets_error = f"{type(error).__name__}: {error}"
                self._targets = ()
            self._targets_thumb, self._targets_at = thumb, now
        return self._targets

    async def frames(self) -> AsyncIterator[Frame]:
        while not self._stopped:
            self._refresh.clear()
            began = time.monotonic()
            if getattr(self.desktop, "blocking", False):
                frame = await asyncio.to_thread(self.capture_once)
            else:
                frame = self.capture_once()
            yield frame
            hz = self.cfg.capture_hz if self.active else min(self.cfg.capture_hz,
                                                               self.cfg.capture_idle_hz)
            try:
                # The period runs from the start of a capture, so a slow capture (tens of
                # milliseconds on a real display) does not lower the rate.
                await asyncio.wait_for(self._refresh.wait(),
                                       max(0.001, 1.0 / hz - (time.monotonic() - began)))
            except asyncio.TimeoutError:
                pass
