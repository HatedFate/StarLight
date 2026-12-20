"""PyTorch backend for a supplied model and kernels.

STATUS: NOT TESTED. This file was written on a machine without PyTorch, a GPU
or a model. It has never been executed. See docs/TESTING.md before relying on
it.

The engine plans a step; this backend turns the plan into flat tensors, calls
the supplied model once for the whole batch, and samples on the device.

What the supplied model must provide is the PagedModel protocol below. The
model owns everything hardware-bound: weights, attention kernels that read and
write KV by block id, CUDA graph capture, quantization. This backend passes
`model_options` through to the loader untouched and does not interpret them.
"""
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Any, Callable, Protocol

from ..backend import StepBatch
from ..sampler import SampledToken, position_rng
from ..types import EngineConfig, EngineRequest, MMItem, SamplingParams


@dataclass
class PagedBatch:
    """One step as flat tensors. S sequences, T tokens in total, K sampled positions."""

    request_ids: list[str]
    input_ids: Any            # int64 [T]   token ids of every scheduled position
    positions: Any            # int64 [T]   position of each token in its sequence
    seq_index: Any            # int64 [T]   which sequence each token belongs to
    seq_starts: Any           # int64 [S]   first scheduled position of each sequence
    seq_lens: Any             # int64 [S]   scheduled positions per sequence
    block_tables: list[Any]   # per cache group: int64 [S, max_blocks], padded with 0 (null block)
    sample_index: Any         # int64 [K]   indices into the T tokens whose logits are needed
    block_size: int


class PagedModel(Protocol):
    tokenizer: Any            # implements starlight_engine.tokenizer.Tokenizer

    def encode_images(self, items: list[tuple[str, MMItem]], contexts: dict[str, Any]) -> None:
        """Run the image encoder for these (request id, item) pairs and keep the outputs
        keyed by item.digest until forward() has consumed their positions."""

    def forward(self, batch: PagedBatch) -> Any:
        """One forward pass. Read earlier positions' KV from the given blocks, write the
        new positions' KV into them, and return float logits of shape [K, vocab]."""

    def release(self, request_id: str) -> None:
        """Drop per-request state such as encoder outputs."""


def _salt(request_id: str) -> int:
    return int.from_bytes(hashlib.sha256(request_id.encode("utf-8")).digest()[:6], "big")


class TorchBackend:
    def __init__(self, model: PagedModel, config: EngineConfig, *, device: str = "cuda",
                 compile_mode: str | None = None) -> None:
        import torch                                   # required only when this backend is used

        self.torch = torch
        self.model = model
        self.tokenizer = model.tokenizer
        self.config = config
        self.device = torch.device(device)
        forward: Callable = model.forward
        if compile_mode:                               # torch.compile; CUDA graphs are the model's job
            forward = torch.compile(forward, mode=compile_mode)
        self._forward = forward

    @classmethod
    def load(cls, loader: Callable[..., PagedModel], config: EngineConfig, *,
             device: str = "cuda", compile_mode: str | None = None,
             **model_options) -> "TorchBackend":
        """loader(device=..., **model_options) builds the model. Options such as a
        quantization scheme or CUDA-graph settings belong to the loader."""
        return cls(loader(device=device, **model_options), config, device=device,
                   compile_mode=compile_mode)

    # ---- one step -----------------------------------------------------
    def execute(self, batch: StepBatch) -> dict[str, list[SampledToken]]:
        torch = self.torch
        if batch.encode:
            contexts = {w.request.request_id: w.request.context for w in batch.items}
            self.model.encode_images(batch.encode, contexts)

        ids: list[int] = []
        positions: list[int] = []
        seq_index: list[int] = []
        sample_index: list[int] = []
        sample_rows: list[tuple[int, int]] = []        # (item index, first row in the logits)
        for s, work in enumerate(batch.items):
            tokens = work.token_ids()
            base = len(ids)
            ids += tokens
            positions += range(work.start, work.start + work.num_tokens)
            seq_index += [s] * work.num_tokens
            if work.sample:
                first = base + work.num_tokens - work.num_spec - 1
                sample_rows.append((s, len(sample_index)))
                sample_index += range(first, first + work.num_spec + 1)

        def tensor(values):
            return torch.tensor(values, dtype=torch.long, device=self.device)

        tables = []
        for gid in range(len(self.config.cache_groups)):
            rows = [w.request.block_ids[gid] for w in batch.items]
            width = max(len(r) for r in rows)
            tables.append(tensor([r + [0] * (width - len(r)) for r in rows]))
        paged = PagedBatch(
            [w.request.request_id for w in batch.items], tensor(ids), tensor(positions),
            tensor(seq_index), tensor([w.start for w in batch.items]),
            tensor([w.num_tokens for w in batch.items]), tables, tensor(sample_index),
            self.config.block_size)

        with torch.inference_mode():
            logits = self._forward(paged)
            out: dict[str, list[SampledToken]] = {}
            for s, row in sample_rows:
                work = batch.items[s]
                req = work.request
                output = list(req.output_token_ids)
                samples: list[SampledToken] = []
                for i in range(work.num_spec + 1):
                    got = self._sample(logits[row + i].float(), req, output)
                    samples.append(got)
                    if i < work.num_spec:
                        if req.spec_token_ids[i] != got.token_id:
                            break
                        output.append(got.token_id)
                out[req.request_id] = samples
        return out

    def forget(self, request_id: str) -> None:
        self.model.release(request_id)

    # ---- sampling on the device; must match starlight_engine.sampler.sample ----
    def _sample(self, row, req: EngineRequest, output: list[int]) -> SampledToken:
        torch = self.torch
        params: SamplingParams = req.sampling
        row = row.clone()
        if len(output) < params.min_tokens:
            banned = list(self.tokenizer.eos_token_ids) + list(params.stop_token_ids)
            row[torch.tensor(banned, device=row.device)] = float("-inf")
        if params.repetition_penalty != 1.0:
            seen = torch.tensor(sorted(set(req.prompt_token_ids) | set(output)),
                                dtype=torch.long, device=row.device)
            values = row[seen]
            row[seen] = torch.where(values > 0, values / params.repetition_penalty,
                                    values * params.repetition_penalty)
        if output and (params.frequency_penalty or params.presence_penalty):
            counts = torch.bincount(torch.tensor(output, device=row.device),
                                    minlength=row.numel()).to(row.dtype)
            row = row - params.frequency_penalty * counts - params.presence_penalty * (counts > 0)

        reported = torch.log_softmax(row, dim=-1)
        top: tuple[tuple[int, float], ...] = ()
        if params.logprobs:
            values, indices = torch.topk(reported, params.logprobs)
            top = tuple(zip(indices.tolist(), values.tolist()))

        if params.temperature <= 0.0:
            token = int(torch.argmax(row))
            return SampledToken(token, float(reported[token]), top)

        scaled, order = torch.sort(row / params.temperature, descending=True, stable=True)
        if params.top_k > 0:
            scaled, order = scaled[:params.top_k], order[:params.top_k]
        probs = torch.softmax(scaled, dim=-1)
        if params.top_p < 1.0:
            keep = int(torch.searchsorted(torch.cumsum(probs, 0),
                                          torch.tensor(params.top_p, device=row.device))) + 1
            probs, order = probs[:keep], order[:keep]
        if params.min_p > 0.0:
            mask = probs >= params.min_p * probs[0]
            probs, order = probs[mask], order[mask]
        position = req.num_prompt_tokens + len(output)
        draw = position_rng(params.seed, _salt(req.request_id), position).random()
        cumulative = torch.cumsum(probs, 0)
        pick = int(torch.searchsorted(cumulative, draw * float(cumulative[-1]), right=True))
        token = int(order[min(pick, order.numel() - 1)])
        return SampledToken(token, float(reported[token]), top)
