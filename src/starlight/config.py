"""All tunable parameters in one place. Values are the specification's defaults."""
from __future__ import annotations

import json
from dataclasses import dataclass, fields


@dataclass(frozen=True)
class Config:
    # capture and frame memory
    capture_hz: float = 10.0
    ring_max_frames: int = 32
    ring_max_bytes: int = 64 * 1024 * 1024
    thumbnail_wh: tuple[int, int] = (32, 18)
    distinct_threshold: float = 0.002      # thumbnail difference that makes a frame distinct

    # visual retrieval
    retrieval_k: int = 2
    weight_similarity: float = 0.70
    weight_recency: float = 0.20
    weight_change: float = 0.10
    recency_tau_s: float = 30.0
    single_image_model: bool = False       # true disables retrieval

    # controller timing and limits
    request_deadline_s: float = 10.0
    effect_deadline_s: float = 2.0
    max_inference_retries: int = 1
    max_consecutive_waits: int = 3
    max_consecutive_rejections: int = 3

    # local gate
    dry_run: bool = True                   # accept proposals but send no input
    gate_max_frame_age_ms: float = 500.0   # newest frame must be this fresh at dispatch
    region_px: int = 32                    # target box side when no element is under the click
    region_threshold: float = 0.05         # pixel difference that counts as a changed region

    # model request
    model: str = "local-sim-vlm"
    max_tokens: int = 96
    context_window: int = 8192
    image_patch_px: int = 28               # image token estimate: one token per patch
    message_overhead_tokens: int = 32

    # command parser
    parser_max_bytes: int = 1024
    enabled_commands: tuple[str, ...] = ("click", "wait", "done")

    log_path: str | None = None            # JSONL of ids, timestamps and outcomes

    def __post_init__(self) -> None:
        for name in ("thumbnail_wh", "enabled_commands"):
            object.__setattr__(self, name, tuple(getattr(self, name)))
        if self.capture_hz <= 0 or self.ring_max_frames < 1 or self.ring_max_bytes < 1:
            raise ValueError("capture_hz, ring_max_frames and ring_max_bytes must be positive")
        if self.max_tokens < 1 or self.context_window <= self.max_tokens:
            raise ValueError("context_window must exceed max_tokens")

    @property
    def request_deadline_ns(self) -> int:
        return int(self.request_deadline_s * 1e9)

    @property
    def effect_deadline_ns(self) -> int:
        return int(self.effect_deadline_s * 1e9)

    @property
    def gate_max_frame_age_ns(self) -> int:
        return int(self.gate_max_frame_age_ms * 1e6)

    @classmethod
    def from_json(cls, path: str) -> "Config":
        with open(path, encoding="utf-8") as handle:
            data = json.load(handle)
        known = {f.name for f in fields(cls)}
        unknown = sorted(set(data) - known)
        if unknown:
            raise ValueError(f"unknown config keys: {', '.join(unknown)}")
        return cls(**data)
