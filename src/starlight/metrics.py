"""Latency samples, counters and an id-only event log."""
from __future__ import annotations

import json
import math
from collections import Counter, defaultdict


class Metrics:
    def __init__(self) -> None:
        self.samples: dict[str, list[int]] = defaultdict(list)
        self.counters: Counter = Counter()
        self.peak_ring_bytes = 0

    def sample(self, name: str, value_ns: int) -> None:
        self.samples[name].append(value_ns)

    def count(self, name: str, n: int = 1) -> None:
        self.counters[name] += n

    def percentile(self, name: str, p: float) -> int | None:
        values = sorted(self.samples.get(name, ()))
        if not values:
            return None
        return values[max(0, math.ceil(p / 100 * len(values)) - 1)]

    def summary(self) -> dict:
        out: dict = {"counters": dict(self.counters), "peak_ring_bytes": self.peak_ring_bytes}
        for name in sorted(self.samples):
            out[name] = {"n": len(self.samples[name]),
                         "p50_ms": self.percentile(name, 50) / 1e6,
                         "p95_ms": self.percentile(name, 95) / 1e6}
        return out


class EventLog:
    """Records ids, timestamps and outcomes. Never screenshots, typed text or credentials."""

    def __init__(self, path: str | None = None) -> None:
        self.path = path
        self.entries: list[dict] = []

    def add(self, t_ns: int, kind: str, ids: dict) -> None:
        self.entries.append({"t_ns": t_ns, "kind": kind, **ids})

    def flush(self) -> None:
        if self.path:
            with open(self.path, "a", encoding="utf-8") as handle:
                for entry in self.entries:
                    handle.write(json.dumps(entry) + "\n")
        self.entries.clear()
