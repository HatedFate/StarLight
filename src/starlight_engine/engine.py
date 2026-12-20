"""EngineCore (one synchronous step) and AsyncLLM (the async front end)."""
from __future__ import annotations

import asyncio
from typing import Any, AsyncIterator

from .backend import ModelBackend, ScriptedBackend
from .output import OutputProcessor
from .scheduler import Scheduler
from .spec_decode import NgramProposer
from .types import (EngineConfig, EngineCoreOutput, EngineRequest, MMItem, RequestOutput,
                    RequestStatus, SamplingParams)


def _as_backend(backend, config: EngineConfig) -> ModelBackend:
    """A bare callable is taken as a scripted policy, which keeps offline use short."""
    return backend if hasattr(backend, "execute") else ScriptedBackend(backend, config)


class EngineCore:
    """schedule -> execute -> update -> propose. Deterministic and free of asyncio."""

    def __init__(self, config: EngineConfig, backend) -> None:
        self.config = config
        self.backend = _as_backend(backend, config)
        self.scheduler = Scheduler(config, tuple(self.backend.tokenizer.eos_token_ids))
        self.proposer = (NgramProposer(config.num_speculative_tokens, config.lookup_min,
                                       config.lookup_max)
                         if config.num_speculative_tokens else None)
        self.steps = 0

    def add_request(self, req: EngineRequest) -> None:
        self.scheduler.add_request(req)

    def abort(self, request_ids) -> None:
        for request_id in request_ids:
            if self.scheduler.abort(request_id):
                self.backend.forget(request_id)

    def has_work(self) -> bool:
        return self.scheduler.has_work()

    def step(self) -> list[EngineCoreOutput]:
        plan = self.scheduler.schedule()
        if not plan.scheduled:
            if self.scheduler.has_work() and not plan.preempted:
                raise RuntimeError("scheduler stalled with pending requests")
            return []
        self.steps += 1
        sampled = self.backend.execute(plan.batch)
        outputs = self.scheduler.update_from_output(plan, sampled)
        for out in outputs:
            if out.finish_reason is not None:
                self.backend.forget(out.request_id)
        if self.proposer is not None:
            self._propose(plan)
        return outputs

    def _propose(self, plan) -> None:
        """Draft tokens for requests that just sampled. They are verified in the next step."""
        cfg = self.config
        for work in plan.scheduled:
            req = work.request
            if not work.sample or req.status is not RequestStatus.RUNNING:
                continue
            limit = min(cfg.max_model_len - req.num_tokens - 1,
                        req.sampling.max_tokens - len(req.output_token_ids) - 1)
            req.spec_token_ids = self.proposer.propose(
                req.prompt_token_ids + req.output_token_ids, limit)


class EngineDeadError(RuntimeError):
    pass


class AsyncLLM:
    """Async front end. generate() streams one request; closing the stream aborts it."""

    def __init__(self, config: EngineConfig, backend) -> None:
        self.config = config
        self.core = EngineCore(config, backend)
        self.tokenizer = self.core.backend.tokenizer
        self.processor = OutputProcessor(self.tokenizer)
        self._wake = asyncio.Event()
        self._task: asyncio.Task | None = None
        self._dead: Exception | None = None

    async def generate(self, request_id: str, prompt_token_ids: list[int],
                       sampling: SamplingParams, context: Any = None, *, priority: int = 0,
                       cache_salt: str | None = None, mm_items: tuple[MMItem, ...] = ()
                       ) -> AsyncIterator[RequestOutput]:
        if self._dead is not None:
            raise EngineDeadError(str(self._dead))
        queue = self.processor.register(request_id, sampling)
        try:
            self.core.add_request(EngineRequest(
                request_id, list(prompt_token_ids), sampling, context, priority=priority,
                cache_salt=cache_salt, mm_items=tuple(mm_items)))
        except Exception:
            self.processor.unregister(request_id)
            raise
        if self._task is None:
            self._task = asyncio.create_task(self._run(), name="starlight-engine")
        self._wake.set()
        finished = False
        try:
            while True:
                item = await queue.get()
                if isinstance(item, Exception):
                    finished = True
                    raise EngineDeadError(str(item)) from item
                yield item
                if item.finished:
                    finished = True
                    return
        finally:
            if not finished:
                self.abort(request_id)        # client disconnected or cancelled
            self.processor.unregister(request_id)

    def abort(self, request_id: str) -> None:
        self.core.abort([request_id])

    async def _run(self) -> None:
        try:
            while True:
                if not self.core.has_work():
                    self._wake.clear()
                    await self._wake.wait()
                    continue
                outputs = self.core.step()
                self.core.abort(self.processor.process(outputs))
                await asyncio.sleep(self.config.step_delay_s)
        except asyncio.CancelledError:
            raise
        except Exception as error:            # a broken engine fails every open stream
            self._dead = error
            self.processor.fail_all(error)

    async def shutdown(self) -> None:
        if self._task is not None:
            self._task.cancel()
            await asyncio.gather(self._task, return_exceptions=True)
            self._task = None
