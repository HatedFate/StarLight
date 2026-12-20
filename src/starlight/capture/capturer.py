"""Capture worker. It never waits for inference."""
from __future__ import annotations

import asyncio
import time
from typing import AsyncIterator

from ..core.clock import Clock
from ..core.config import Config
from ..act.desktop import Desktop
from .imaging import thumbnail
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
        return Frame(frame_id, start_ns, obs.window_id, obs.geometry, obs.image, obs.ui_map,
                     obs.focus_id, obs.modal_id, thumb, len(obs.image.pixels) + len(thumb))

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
