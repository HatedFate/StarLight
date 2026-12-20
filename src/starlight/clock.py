"""Monotonic clocks.

SystemClock uses perf_counter_ns. On Windows before Python 3.13,
time.monotonic_ns only ticks every ~15 ms, which is too coarse to order a
capture against a dispatch.
"""
from __future__ import annotations

import asyncio
import heapq
import time
from typing import Protocol


class Clock(Protocol):
    def now(self) -> int: ...
    async def sleep_until(self, deadline_ns: int) -> None: ...


class SystemClock:
    def now(self) -> int:
        return time.perf_counter_ns()

    async def sleep_until(self, deadline_ns: int) -> None:
        await asyncio.sleep(max(0.0, (deadline_ns - self.now()) / 1e9))


class FakeClock:
    """Time moves only when advance() is called."""

    def __init__(self, start_ns: int = 1_000_000_000) -> None:
        self._now = start_ns
        self._sleepers: list = []
        self._count = 0

    def now(self) -> int:
        return self._now

    def advance(self, ns: int = 0, *, ms: float = 0, s: float = 0) -> None:
        self._now += int(ns + ms * 1_000_000 + s * 1_000_000_000)
        while self._sleepers and self._sleepers[0][0] <= self._now:
            _, _, future = heapq.heappop(self._sleepers)
            if not future.done():
                future.set_result(None)

    async def sleep_until(self, deadline_ns: int) -> None:
        if deadline_ns <= self._now:
            await asyncio.sleep(0)
            return
        future = asyncio.get_running_loop().create_future()
        self._count += 1
        heapq.heappush(self._sleepers, (deadline_ns, self._count, future))
        await future
