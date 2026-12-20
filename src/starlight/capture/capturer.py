"""Capture worker. It never waits for inference."""
from __future__ import annotations

import asyncio
from typing import AsyncIterator

from ..clock import Clock
from ..config import Config
from ..act.desktop import Desktop
from .imaging import thumbnail
from ..records import Frame


class CaptureWorker:
    def __init__(self, desktop: Desktop, clock: Clock, config: Config) -> None:
        self.desktop = desktop
        self.clock = clock
        self.cfg = config
        self._next_id = 1
        self._refresh = asyncio.Event()
        self._stopped = False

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
        period = 1.0 / self.cfg.capture_hz
        while not self._stopped:
            self._refresh.clear()
            if getattr(self.desktop, "blocking", False):
                frame = await asyncio.to_thread(self.capture_once)
            else:
                frame = self.capture_once()
            yield frame
            try:
                await asyncio.wait_for(self._refresh.wait(), period)
            except asyncio.TimeoutError:
                pass
