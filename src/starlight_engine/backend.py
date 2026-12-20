"""The model backend interface, and the scripted backend used offline.

The engine decides what to compute: which requests, which positions, which KV
blocks. A backend does the computing. A real backend runs the forward pass
with the supplied weights and kernels and owns the KV tensors addressed by the
engine's block ids. The scripted backend replays prepared text and checks the
engine's bookkeeping instead.
"""
from __future__ import annotations

import hashlib
from array import array
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol, Sequence

from .kv_cache import NULL_BLOCK
from .sampler import Logits, SampledToken, sample
from .tokenizer import ByteTokenizer, Tokenizer
from .types import EngineConfig, EngineRequest, MMItem


@dataclass(frozen=True)
class SequenceWork:
    """One request's share of a step."""

    request: EngineRequest   # read-only for the backend
    start: int               # first position to compute
    num_tokens: int          # positions to compute, drafts included
    num_spec: int            # how many of those positions hold unverified draft tokens
    sample: bool             # True once every verified token is computed

    def token_ids(self) -> list[int]:
        req = self.request
        verified_end = self.start + self.num_tokens - self.num_spec
        return req.tokens(self.start, verified_end) + req.spec_token_ids[:self.num_spec]


@dataclass
class StepBatch:
    """Everything one forward pass must do."""

    items: list[SequenceWork] = field(default_factory=list)
    encode: list[tuple[str, MMItem]] = field(default_factory=list)   # images to encode first


class ModelBackend(Protocol):
    tokenizer: Tokenizer

    def execute(self, batch: StepBatch) -> dict[str, list[SampledToken]]:
        """Compute every item. For items with sample=True return 1 + num_spec samples:
        sample i is the token following the verified tokens plus the first i drafts."""

    def forget(self, request_id: str) -> None:
        """The request finished or was aborted. Per-request state may be dropped."""


class KVCorruption(RuntimeError):
    pass


Policy = Callable[[Any], str]
LogitsFn = Callable[[EngineRequest, Sequence[int]], Logits]


class ScriptedBackend:
    """Offline backend.

    policy(context) returns the whole reply as text; it is replayed token by
    token. Alternatively logits_fn(request, output_so_far) returns logits for
    the next token, which exercises the sampler.

    Every computed position is written to a simulated KV store, one per cache
    group. Before sampling, the store is checked against the request's tokens,
    so a scheduling or cache bug raises KVCorruption instead of passing silently.
    """

    def __init__(self, policy: Policy | None, config: EngineConfig, *,
                 logits_fn: LogitsFn | None = None, tokenizer: Tokenizer | None = None) -> None:
        if (policy is None) == (logits_fn is None):
            raise ValueError("give exactly one of policy or logits_fn")
        self.policy = policy
        self.logits_fn = logits_fn
        self.tokenizer = tokenizer or ByteTokenizer()
        self.config = config
        self.bs = config.block_size
        self._kv: list[dict] = [{} for _ in config.cache_groups]
        self._plans: dict[str, list[int]] = {}
        self.positions_computed = 0
        self.images_encoded = 0
        self.forward_passes = 0

    # ---- one step -----------------------------------------------------
    def execute(self, batch: StepBatch) -> dict[str, list[SampledToken]]:
        self.forward_passes += 1
        self.images_encoded += len(batch.encode)
        out: dict[str, list[SampledToken]] = {}
        for item in batch.items:
            req, tokens = item.request, item.token_ids()
            for gid, group in enumerate(self.config.cache_groups):
                if group.kind == "state":
                    self._write_state(req, gid, item.start, tokens)
                else:
                    self._write_blocks(req, gid, item.start, tokens)
            self.positions_computed += item.num_tokens
            if item.sample:
                if self.config.verify_kv:
                    self._verify(req, item)
                out[req.request_id] = self._sample_run(req, item)
        return out

    def forget(self, request_id: str) -> None:
        self._plans.pop(request_id, None)

    # ---- simulated KV -------------------------------------------------
    def _write_blocks(self, req: EngineRequest, gid: int, start: int, tokens: list[int]) -> None:
        table, store, bs = req.block_ids[gid], self._kv[gid], self.bs
        for offset, token in enumerate(tokens):
            pos = start + offset
            block_id = table[pos // bs]
            if block_id == NULL_BLOCK:
                raise KVCorruption(f"request {req.request_id}: position {pos} has no block")
            store.setdefault(block_id, [None] * bs)[pos % bs] = token

    def _write_state(self, req: EngineRequest, gid: int, start: int, tokens: list[int]) -> None:
        block_id = req.block_ids[gid][0]
        count, digest = (0, b"") if start == 0 else self._kv[gid].get(block_id, (-1, b""))
        if count != start:
            raise KVCorruption(f"request {req.request_id}: recurrent state is at position "
                               f"{count}, expected {start}")
        digest = hashlib.sha256(digest + array("Q", tokens).tobytes()).digest()
        self._kv[gid][block_id] = (start + len(tokens), digest)

    def _verify(self, req: EngineRequest, item: SequenceWork) -> None:
        bs, total = self.bs, req.num_tokens
        for gid, group in enumerate(self.config.cache_groups):
            table, store = req.block_ids[gid], self._kv[gid]
            if group.kind == "state":
                if store.get(table[0], (-1, b""))[0] != item.start + item.num_tokens:
                    raise KVCorruption(f"request {req.request_id}: recurrent state is stale")
                continue
            window_start = (max(0, total - (group.sliding_window - 1))
                            if group.kind == "sliding_window" else 0)
            for i, block_id in enumerate(table):
                lo = i * bs
                if lo >= total:
                    break
                hi = min(lo + bs, total)
                if block_id == NULL_BLOCK:
                    if hi > window_start:
                        raise KVCorruption(f"request {req.request_id}: block {i} was freed "
                                           "while still inside the attention window")
                    continue
                if store.get(block_id, [])[:hi - lo] != req.tokens(lo, hi):
                    raise KVCorruption(f"request {req.request_id}: block {block_id} does not "
                                       f"match positions {lo}..{hi - 1}")

    # ---- sampling -----------------------------------------------------
    def _sample_run(self, req: EngineRequest, item: SequenceWork) -> list[SampledToken]:
        params = req.sampling
        eos = self.tokenizer.eos_token_ids
        output = list(req.output_token_ids)
        samples: list[SampledToken] = []
        for i in range(item.num_spec + 1):
            logits = self._logits(req, output)
            if len(output) < params.min_tokens:            # EOS and stop tokens are masked
                banned = set(eos) | set(params.stop_token_ids)
                kept = {t: v for t, v in dict(_as_mapping(logits)).items() if t not in banned}
                logits = kept or logits
            got = sample(logits, params, prompt_ids=req.prompt_token_ids, output_ids=output,
                         position=req.num_prompt_tokens + len(output),
                         request_salt=_salt(req.request_id))
            samples.append(got)
            if i < item.num_spec:
                if req.spec_token_ids[i] != got.token_id:
                    break                                   # later drafts cannot be verified
                output.append(got.token_id)
        return samples

    def _logits(self, req: EngineRequest, output: list[int]) -> Logits:
        if self.logits_fn is not None:
            return self.logits_fn(req, output)
        plan = self._plans.get(req.request_id)
        if plan is None:
            plan = self.tokenizer.encode(self.policy(req.context)) + [self.tokenizer.eos_token_ids[0]]
            self._plans[req.request_id] = plan
        index = len(output)
        return {plan[index] if index < len(plan) else self.tokenizer.eos_token_ids[0]: 0.0}


def _as_mapping(logits: Logits):
    return logits.items() if hasattr(logits, "items") else enumerate(logits)


def _salt(request_id: str) -> int:
    return int.from_bytes(hashlib.sha256(request_id.encode("utf-8")).digest()[:6], "big")
