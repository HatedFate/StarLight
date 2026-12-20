"""Output processor: detokenize, apply stop strings, route by request id."""
from __future__ import annotations

import asyncio

from .types import EngineCoreOutput, RequestOutput, SamplingParams


class _State:
    def __init__(self, sampling: SamplingParams, detokenizer) -> None:
        self.queue: asyncio.Queue = asyncio.Queue()
        self.detok = detokenizer
        self.stop = tuple(s for s in sampling.stop if s)
        self.hold = max((len(s) for s in self.stop), default=1) - 1
        self.min_tokens = sampling.min_tokens
        self.pending = ""
        self.completion_tokens = 0
        self.finished = False


class OutputProcessor:
    def __init__(self, tokenizer) -> None:
        self.tokenizer = tokenizer
        self._states: dict[str, _State] = {}

    def register(self, request_id: str, sampling: SamplingParams) -> asyncio.Queue:
        if request_id in self._states:
            raise ValueError(f"duplicate request id {request_id}")
        state = _State(sampling, self.tokenizer.detokenizer())
        self._states[request_id] = state
        return state.queue

    def unregister(self, request_id: str) -> None:
        self._states.pop(request_id, None)

    def fail_all(self, error: Exception) -> None:
        for state in self._states.values():
            state.queue.put_nowait(error)

    def process(self, outputs: list[EngineCoreOutput]) -> list[str]:
        """Push text to the request queues. Returns ids to abort after a stop string."""
        to_abort: list[str] = []
        for out in outputs:
            st = self._states.get(out.request_id)
            if st is None or st.finished:      # client went away or stream already closed
                continue
            st.completion_tokens += len(out.new_token_ids)
            st.pending += st.detok.feed(out.new_token_ids)
            reason = out.finish_reason
            text = ""
            hits = [i for i in (st.pending.find(s) for s in st.stop) if i >= 0]
            if hits and st.completion_tokens >= st.min_tokens:
                text, st.pending = st.pending[:min(hits)], ""
                if reason is None:
                    to_abort.append(out.request_id)
                reason = "stop"
            elif reason is not None:
                text, st.pending = st.pending + st.detok.flush(), ""
            else:
                cut = len(st.pending) - st.hold  # hold back a possible stop-string prefix
                if cut > 0:
                    text, st.pending = st.pending[:cut], st.pending[cut:]
            if text or reason is not None or out.logprobs:
                st.queue.put_nowait(RequestOutput(
                    out.request_id, text, reason is not None, reason, out.num_prompt_tokens,
                    out.num_cached_tokens, st.completion_tokens, out.logprobs))
            st.finished = reason is not None
        return to_abort
