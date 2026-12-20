"""Request scheduler. One call to schedule() plans one engine step.

Behaviour follows vLLM's documented V1 scheduler:

* Running requests are served first, in order, then waiting requests. There is
  no separate prefill and decode phase: each request is simply given tokens
  until its computed positions catch up with its tokens.
* A step is limited by the token budget, and admission by max_num_seqs.
* When blocks run out, a running request is preempted: under fcfs the last one
  in the running list, under priority the one with the largest (priority,
  arrival). Its blocks are freed, it restarts from position 0, and no waiting
  request is admitted in that step.
* A waiting request's prefix-cache hit sets where its computation starts.
* An image is only scheduled if the encoder budget and encoder cache have room;
  otherwise the request's tokens are cut off just before that image.

"lpm" is SGLang's longest-prefix-match order for the waiting queue. It falls
back to arrival order when the queue is long.
"""
from __future__ import annotations

from bisect import insort
from dataclasses import dataclass, field

from .backend import SequenceWork, StepBatch
from .encoder_cache import EncoderCacheManager
from .kv_cache import KVCacheManager
from .sampler import SampledToken
from .spec_decode import verify
from .types import (EngineConfig, EngineCoreOutput, EngineRequest, MMItem, RequestStatus,
                    TokenLogprob)


@dataclass
class SchedulerOutput:
    batch: StepBatch = field(default_factory=StepBatch)
    preempted: list[str] = field(default_factory=list)

    @property
    def scheduled(self) -> list[SequenceWork]:
        return self.batch.items


def _order(req: EngineRequest) -> tuple[int, int]:
    return (req.priority, req.arrival_seq)


class Scheduler:
    def __init__(self, config: EngineConfig, eos_token_ids: tuple[int, ...] = (256,)) -> None:
        self.config = config
        self.eos = frozenset(eos_token_ids)
        self.kv = KVCacheManager(config)
        self.encoder = EncoderCacheManager(config.encoder_capacity)
        self.waiting: list[EngineRequest] = []
        self.running: list[EngineRequest] = []
        self.requests: dict[str, EngineRequest] = {}
        self.stats = {"preemptions": 0, "prompt_tokens": 0, "cached_tokens": 0,
                      "draft_tokens": 0, "accepted_tokens": 0}
        self._arrivals = 0

    # ---- admission ----------------------------------------------------
    def add_request(self, req: EngineRequest) -> None:
        cfg = self.config
        if req.request_id in self.requests:
            raise ValueError(f"duplicate request id {req.request_id}")
        if not req.prompt_token_ids:
            raise ValueError("empty prompt")
        if req.num_prompt_tokens >= cfg.max_model_len:
            raise ValueError(
                f"prompt has {req.num_prompt_tokens} tokens, model limit is {cfg.max_model_len}")
        worst = min(cfg.max_model_len,
                    req.num_prompt_tokens + req.sampling.max_tokens + cfg.num_speculative_tokens)
        if self._worst_case_blocks(worst) > cfg.usable_blocks:
            raise ValueError("request cannot fit in the KV block pool")
        for item in req.mm_items:
            if item.length > min(cfg.encoder_budget, cfg.encoder_capacity):
                raise ValueError("an image needs more encoder tokens than the engine allows")
        self._arrivals += 1
        req.arrival_seq = self._arrivals
        req.status = RequestStatus.WAITING
        self.requests[req.request_id] = req
        self._enqueue(req)

    def _worst_case_blocks(self, num_tokens: int) -> int:
        # A sliding-window group is counted in full: a prefill chunk is allocated before
        # the blocks behind the window are freed.
        full = -(-num_tokens // self.config.block_size)
        return sum(1 if group.spec.kind == "state" else full for group in self.kv.groups)

    def abort(self, request_id: str) -> bool:
        req = self.requests.get(request_id)
        if req is None:
            return False
        (self.running if req in self.running else self.waiting).remove(req)
        self._release(req, RequestStatus.FINISHED_ABORTED)
        return True

    def has_work(self) -> bool:
        return bool(self.requests)

    # ---- waiting queue ------------------------------------------------
    def _enqueue(self, req: EngineRequest, front: bool = False) -> None:
        if self.config.scheduling_policy == "priority":
            insort(self.waiting, req, key=_order)
        elif front:
            self.waiting.insert(0, req)
        else:
            self.waiting.append(req)

    def _peek_waiting(self) -> EngineRequest:
        cfg = self.config
        if cfg.scheduling_policy == "lpm" and len(self.waiting) <= cfg.lpm_fallback_queue_len:
            return max(self.waiting, key=lambda r: (self.kv.find_longest_cache_hit(r)[1],
                                                    -r.arrival_seq))
        return self.waiting[0]

    # ---- planning -----------------------------------------------------
    def _cap(self, n: int, budget: int, alone: bool) -> int:
        threshold = self.config.long_prefill_token_threshold
        if threshold > 0 and not alone:
            n = min(n, threshold)
        return min(n, budget)

    def _plan_encoder(self, req: EngineRequest, start: int, n: int, budget: int,
                      pending: int) -> tuple[int, list[MMItem], list[MMItem]]:
        """Fit the images in [start, start + n) to the encoder limits.

        Returns (n, items to encode, items already resident). n shrinks to stop just
        before an image that does not fit.
        """
        encode: list[MMItem] = []
        reuse: list[MMItem] = []
        for item in req.mm_items:
            if item.offset + item.length <= start or item.digest in req.held_mm:
                continue
            if item.offset >= start + n:
                break
            if any(item.digest == other.digest for other in encode):
                continue
            if self.encoder.has(item.digest):
                reuse.append(item)
                continue
            cost = sum(i.length for i in encode) + item.length
            if cost > budget or not self.encoder.can_allocate(item.length, pending + cost
                                                              - item.length):
                return max(0, item.offset - start), encode, reuse
            encode.append(item)
        return n, encode, reuse

    def _commit_encoder(self, req: EngineRequest, encode: list[MMItem], reuse: list[MMItem],
                        batch: StepBatch) -> int:
        for item in reuse:
            if not self.encoder.has(item.digest):    # evicted while this step was planned
                encode = encode + [item]
                continue
            self.encoder.acquire(item.digest, req.request_id)
            req.held_mm.add(item.digest)
        for item in encode:
            self.encoder.allocate(item.digest, item.length, req.request_id)
            req.held_mm.add(item.digest)
            batch.encode.append((req.request_id, item))
        return sum(item.length for item in encode)

    def schedule(self) -> SchedulerOutput:
        cfg = self.config
        out = SchedulerOutput()
        batch = out.batch
        budget = cfg.max_num_batched_tokens
        enc_budget = cfg.encoder_budget
        alone = len(self.requests) == 1
        spent: dict[str, tuple[int, int]] = {}      # request id -> (tokens, encoder tokens)

        i = 0
        while i < len(self.running) and budget > 0:
            req = self.running[i]
            want = req.num_tokens + len(req.spec_token_ids) - req.num_computed_tokens
            n = min(self._cap(want, budget, alone), cfg.max_model_len - req.num_computed_tokens)
            n, encode, reuse = self._plan_encoder(req, req.num_computed_tokens, n, enc_budget, 0)
            if n <= 0:
                i += 1                               # nothing to do this step; not a stop
                continue
            target = min(req.num_computed_tokens + n + cfg.num_speculative_tokens,
                         cfg.max_model_len)
            fits = self.kv.allocate_slots(req, target)
            while not fits:
                victim = self._pick_victim()
                index = self.running.index(victim)
                self.running.pop(index)
                if index < i:
                    i -= 1
                if victim.request_id in spent:       # give back what it was granted this step
                    tokens, enc_tokens = spent.pop(victim.request_id)
                    budget += tokens
                    enc_budget += enc_tokens
                    batch.items = [w for w in batch.items if w.request is not victim]
                orphans = [e[1] for e in batch.encode if e[0] == victim.request_id]
                batch.encode = [e for e in batch.encode if e[0] != victim.request_id]
                self._preempt(victim)
                for item in orphans:                 # its images will not be encoded after all
                    user = self.encoder.any_user(item.digest)
                    if user is None:
                        self.encoder.discard(item.digest)
                    else:
                        batch.encode.append((user, item))
                out.preempted.append(victim.request_id)
                if victim is req:
                    break
                fits = self.kv.allocate_slots(req, target)
            if not fits:
                break
            enc_used = self._commit_encoder(req, encode, reuse, batch)
            batch.items.append(self._work(req, req.num_computed_tokens, n))
            spent[req.request_id] = (n, enc_used)
            budget -= n
            enc_budget -= enc_used
            i += 1

        if out.preempted:
            return out                               # no admissions in a step that preempted

        skipped: list[EngineRequest] = []
        while self.waiting and budget > 0 and len(self.running) < cfg.max_num_seqs:
            req = self._peek_waiting()
            computed, start = self.kv.find_longest_cache_hit(req)
            n = self._cap(req.num_tokens - start, budget, alone)
            n, encode, reuse = self._plan_encoder(req, start, n, enc_budget, 0)
            if n <= 0:                               # held back by the encoder, not by memory
                self.waiting.remove(req)
                skipped.append(req)
                continue
            target = min(start + n + cfg.num_speculative_tokens, cfg.max_model_len)
            reserve = req.num_tokens if cfg.reserve_full_sequence else None
            if not self.kv.allocate_slots(req, target, computed, reserve_tokens=reserve,
                                          apply_watermark=bool(batch.items)):
                break                                # head of line: later requests wait too
            self.waiting.remove(req)
            self.running.append(req)
            req.status = RequestStatus.RUNNING
            req.num_computed_tokens = start
            if req.num_cached_tokens < 0:
                req.num_cached_tokens = start
                self.stats["prompt_tokens"] += req.num_prompt_tokens
                self.stats["cached_tokens"] += start
            enc_used = self._commit_encoder(req, encode, reuse, batch)
            batch.items.append(self._work(req, start, n))
            budget -= n
            enc_budget -= enc_used
        for req in reversed(skipped):
            self._enqueue(req, front=True)
        return out

    def _work(self, req: EngineRequest, start: int, n: int) -> SequenceWork:
        num_spec = max(0, start + n - req.num_tokens)
        del req.spec_token_ids[num_spec:]            # drafts that did not fit are dropped
        return SequenceWork(req, start, n, num_spec, start + n - num_spec == req.num_tokens)

    def _pick_victim(self) -> EngineRequest:
        if self.config.scheduling_policy == "priority":
            return max(self.running, key=_order)
        return self.running[-1]

    def _preempt(self, req: EngineRequest) -> None:
        self.kv.free(req)
        self._release_encoder(req)
        req.status = RequestStatus.PREEMPTED
        req.num_computed_tokens = 0
        req.spec_token_ids = []
        req.num_preemptions += 1
        self.stats["preemptions"] += 1
        self._enqueue(req, front=True)

    # ---- results ------------------------------------------------------
    def update_from_output(self, out: SchedulerOutput,
                           sampled: dict[str, list[SampledToken]]) -> list[EngineCoreOutput]:
        results: list[EngineCoreOutput] = []
        for work in out.scheduled:
            req = work.request
            if req.status is not RequestStatus.RUNNING:
                continue
            end = work.start + work.num_tokens
            kept: list[SampledToken] = []
            if work.sample:
                samples = sampled[req.request_id]
                drafts = req.spec_token_ids[:work.num_spec]
                kept = samples[:verify(drafts, [s.token_id for s in samples])]
                accepted = len(kept) - 1
                end -= work.num_spec - accepted      # rejected drafts are recomputed later
                self.stats["draft_tokens"] += work.num_spec
                self.stats["accepted_tokens"] += accepted
            req.spec_token_ids = []
            req.num_computed_tokens = end

            new: list[int] = []
            logprobs: list[TokenLogprob] = []
            reason = stop_token = None
            for got in kept:
                token = got.token_id
                if token in self.eos:
                    reason = "stop"
                    break
                if token in req.sampling.stop_token_ids:
                    reason, stop_token = "stop", token
                    break
                req.output_token_ids.append(token)
                new.append(token)
                if req.sampling.logprobs:
                    logprobs.append(TokenLogprob(token, got.logprob, got.top_logprobs))
                if (len(req.output_token_ids) >= req.sampling.max_tokens
                        or req.num_tokens >= self.config.max_model_len):
                    reason = "length"
                    break

            if reason is None:
                self.kv.cache_blocks(req)
                self.kv.remove_skipped_blocks(req)
                for item in req.mm_items:            # encoder output is no longer needed
                    if item.digest in req.held_mm and item.offset + item.length <= end:
                        self.encoder.release(item.digest, req.request_id)
                        req.held_mm.discard(item.digest)
            if new or reason is not None:
                results.append(EngineCoreOutput(
                    req.request_id, tuple(new), reason, req.num_prompt_tokens,
                    max(req.num_cached_tokens, 0), tuple(logprobs), stop_token))
            if reason is not None:
                self.kv.cache_blocks(req)
                self.running.remove(req)
                self._release(req, RequestStatus.FINISHED_STOPPED if reason == "stop"
                              else RequestStatus.FINISHED_LENGTH)
        return results

    def _release_encoder(self, req: EngineRequest) -> None:
        for digest in req.held_mm:
            self.encoder.release(digest, req.request_id)
        req.held_mm = set()

    def _release(self, req: EngineRequest, status: RequestStatus) -> None:
        self.kv.free(req)
        self._release_encoder(req)
        req.status = status
        del self.requests[req.request_id]
