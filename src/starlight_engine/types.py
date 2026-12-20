"""Data types shared by every part of the engine."""
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from typing import Any


@dataclass(frozen=True)
class CacheGroup:
    """One group of layers that share a KV layout.

    full            ordinary attention: one block per block_size tokens, kept for the whole request
    sliding_window  attention over the last `sliding_window` tokens: older blocks are freed early
    state           recurrent state (Mamba-style): one block per request, not prefix-cacheable
    """

    kind: str = "full"
    sliding_window: int = 0

    def __post_init__(self) -> None:
        if self.kind not in ("full", "sliding_window", "state"):
            raise ValueError(f"unknown cache group kind {self.kind!r}")
        if self.kind == "sliding_window" and self.sliding_window < 2:
            raise ValueError("sliding_window must be at least 2 tokens")


@dataclass(frozen=True)
class EngineConfig:
    """Engine parameters. Names and defaults follow vLLM where an equivalent exists."""

    block_size: int = 16                       # tokens per KV block
    num_blocks: int = 4096                     # pool size, including the reserved null block
    max_num_seqs: int = 128                    # requests running at once
    max_num_batched_tokens: int = 2048         # token budget of one step
    max_model_len: int = 8192                  # prompt + output tokens per request
    long_prefill_token_threshold: int = 0      # per-request tokens per step, 0 = off
    enable_prefix_caching: bool = True
    scheduling_policy: str = "fcfs"            # "fcfs", "priority" (vLLM) or "lpm" (SGLang)
    lpm_fallback_queue_len: int = 128          # lpm behaves as fcfs above this queue length
    watermark: float = 0.0                     # fraction of blocks kept free on admission
    reserve_full_sequence: bool = True         # admit only if the whole prompt fits
    max_num_encoder_input_tokens: int | None = None   # per-step image-encoder budget
    encoder_cache_size: int | None = None      # encoder outputs kept resident, in tokens
    cache_groups: tuple[CacheGroup, ...] = (CacheGroup(),)
    num_speculative_tokens: int = 0            # prompt-lookup drafts per step, 0 = off
    prompt_lookup_min: int | None = None
    prompt_lookup_max: int | None = None
    step_delay_s: float = 0.0                  # simulated duration of one forward pass
    verify_kv: bool = True                     # scripted backend checks KV contents

    def __post_init__(self) -> None:
        object.__setattr__(self, "cache_groups", tuple(self.cache_groups))
        for name in ("block_size", "max_num_seqs", "max_num_batched_tokens", "max_model_len"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1")
        if self.num_blocks < 2:
            raise ValueError("num_blocks must be at least 2 (block 0 is the null block)")
        if self.scheduling_policy not in ("fcfs", "priority", "lpm"):
            raise ValueError("scheduling_policy must be 'fcfs', 'priority' or 'lpm'")
        if not 0.0 <= self.watermark < 1.0:
            raise ValueError("watermark must be in [0, 1)")
        if not self.cache_groups:
            raise ValueError("at least one cache group is required")
        if self.num_speculative_tokens < 0:
            raise ValueError("num_speculative_tokens cannot be negative")
        if self.num_speculative_tokens and any(g.kind == "state" for g in self.cache_groups):
            raise ValueError("speculative decoding cannot roll back a recurrent state group")
        if self.lookup_min > self.lookup_max:
            raise ValueError("prompt_lookup_min cannot exceed prompt_lookup_max")

    @property
    def usable_blocks(self) -> int:
        return self.num_blocks - 1

    @property
    def encoder_budget(self) -> int:
        return self.max_num_encoder_input_tokens or self.max_num_batched_tokens

    @property
    def encoder_capacity(self) -> int:
        return self.encoder_cache_size or self.max_num_batched_tokens

    @property
    def lookup_min(self) -> int:
        return self.prompt_lookup_min or self.prompt_lookup_max or 5

    @property
    def lookup_max(self) -> int:
        return self.prompt_lookup_max or self.prompt_lookup_min or 5


@dataclass(frozen=True)
class SamplingParams:
    max_tokens: int = 96
    temperature: float = 0.0
    top_p: float = 1.0
    top_k: int = 0                 # 0 = off
    min_p: float = 0.0
    seed: int | None = None
    repetition_penalty: float = 1.0
    frequency_penalty: float = 0.0
    presence_penalty: float = 0.0
    logprobs: int = 0              # number of top alternatives to report, 0 = none
    min_tokens: int = 0            # EOS and stop tokens are masked until this many tokens
    stop: tuple[str, ...] = ()
    stop_token_ids: tuple[int, ...] = ()

    def __post_init__(self) -> None:
        if self.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if self.temperature < 0 or not 0 < self.top_p <= 1 or self.top_k < 0:
            raise ValueError("temperature, top_p or top_k out of range")
        if not 0 <= self.min_p <= 1 or self.repetition_penalty <= 0:
            raise ValueError("min_p or repetition_penalty out of range")
        if self.logprobs < 0 or self.min_tokens < 0:
            raise ValueError("logprobs and min_tokens cannot be negative")


class RequestStatus(Enum):
    WAITING = "waiting"
    RUNNING = "running"
    PREEMPTED = "preempted"
    FINISHED_STOPPED = "stop"
    FINISHED_LENGTH = "length"
    FINISHED_ABORTED = "abort"

    @property
    def finished(self) -> bool:
        return self.name.startswith("FINISHED")


@dataclass(frozen=True)
class MMItem:
    """One multimodal input (an image): where its placeholder tokens sit in the prompt."""

    digest: bytes
    offset: int
    length: int


@dataclass
class EngineRequest:
    """Mutable per-request state owned by the scheduler."""

    request_id: str
    prompt_token_ids: list[int]
    sampling: SamplingParams
    context: Any = None                  # opaque payload handed to the model backend
    priority: int = 0                    # lower runs first under the priority policy
    cache_salt: str | None = None        # separates prefix caches between tenants
    mm_items: tuple[MMItem, ...] = ()
    arrival_seq: int = 0
    status: RequestStatus = RequestStatus.WAITING
    output_token_ids: list[int] = field(default_factory=list)
    spec_token_ids: list[int] = field(default_factory=list)   # unverified drafts
    num_computed_tokens: int = 0         # positions whose KV is in the cache
    num_cached_tokens: int = -1          # prefix-cache hit at first scheduling
    block_ids: list[list[int]] = field(default_factory=list)  # one table per cache group
    block_hashes: list[bytes] = field(default_factory=list)
    num_committed_blocks: int = 0        # full blocks already offered to the prefix cache
    held_mm: set = field(default_factory=set)                 # encoder-cache digests in use
    num_preemptions: int = 0

    @property
    def num_prompt_tokens(self) -> int:
        return len(self.prompt_token_ids)

    @property
    def num_tokens(self) -> int:
        return len(self.prompt_token_ids) + len(self.output_token_ids)

    def tokens(self, start: int, end: int) -> list[int]:
        """Verified token ids at positions [start, end) of prompt followed by output."""
        n = len(self.prompt_token_ids)
        if end <= n:
            return self.prompt_token_ids[start:end]
        if start >= n:
            return self.output_token_ids[start - n:end - n]
        return self.prompt_token_ids[start:] + self.output_token_ids[:end - n]


@dataclass(frozen=True)
class TokenLogprob:
    token_id: int
    logprob: float
    top: tuple[tuple[int, float], ...] = ()


@dataclass(frozen=True)
class EngineCoreOutput:
    """What one engine step produced for one request."""

    request_id: str
    new_token_ids: tuple[int, ...]
    finish_reason: str | None            # None, "stop" or "length"
    num_prompt_tokens: int
    num_cached_tokens: int
    logprobs: tuple[TokenLogprob, ...] = ()
    stop_reason: int | None = None       # the stop token id that ended the request, if any


@dataclass(frozen=True)
class RequestOutput:
    """Detokenized streaming output for one request."""

    request_id: str
    text: str
    finished: bool
    finish_reason: str | None
    prompt_tokens: int
    cached_tokens: int
    completion_tokens: int
    logprobs: tuple[TokenLogprob, ...] = ()
