"""Reference sampler in pure Python.

It turns one position's logits into one token. A hardware backend normally
samples on its own device with its own tensor library; this module defines the
behaviour such a sampler must reproduce, and it is what the scripted backend
and the tests use.

Order of operations: penalties, then log-probabilities for reporting, then
temperature, top-k, top-p, min-p, then the draw.

Randomness depends only on (seed, position), never on how many times a
position was computed, so a preempted and recomputed request samples the same
tokens.
"""
from __future__ import annotations

import math
import random
from collections import Counter
from dataclasses import dataclass
from typing import Mapping, Sequence

from .types import SamplingParams

Logits = Mapping[int, float] | Sequence[float]   # sparse {token: logit} or dense by token id


@dataclass(frozen=True)
class SampledToken:
    token_id: int
    logprob: float
    top_logprobs: tuple[tuple[int, float], ...] = ()


def _pairs(logits: Logits) -> list[tuple[int, float]]:
    items = logits.items() if isinstance(logits, Mapping) else enumerate(logits)
    pairs = [(token, float(value)) for token, value in items if value != -math.inf]
    if not pairs:
        raise ValueError("logits contain no finite entry")
    return pairs


def apply_penalties(pairs: list[tuple[int, float]], params: SamplingParams,
                    prompt_ids: Sequence[int], output_ids: Sequence[int]) -> list[tuple[int, float]]:
    if (params.repetition_penalty == 1.0 and params.frequency_penalty == 0.0
            and params.presence_penalty == 0.0):
        return pairs
    seen = set(prompt_ids) | set(output_ids) if params.repetition_penalty != 1.0 else ()
    counts = Counter(output_ids)
    out = []
    for token, value in pairs:
        if token in seen:
            value = value / params.repetition_penalty if value > 0 else value * params.repetition_penalty
        count = counts.get(token, 0)
        if count:
            value -= params.frequency_penalty * count + params.presence_penalty
        out.append((token, value))
    return out


def _log_softmax(pairs: list[tuple[int, float]]) -> list[tuple[int, float]]:
    peak = max(value for _, value in pairs)
    norm = peak + math.log(sum(math.exp(value - peak) for _, value in pairs))
    return [(token, value - norm) for token, value in pairs]


def position_rng(seed: int | None, request_salt: int, position: int) -> random.Random:
    """The random source for one position. Every backend must draw from this, so that
    recomputing a position, or verifying a draft at it, gives the same token."""
    base = seed if seed is not None else request_salt
    return random.Random((base * 1_000_003 + position) & 0xFFFFFFFFFFFF)


def sample(logits: Logits, params: SamplingParams, *, prompt_ids: Sequence[int] = (),
           output_ids: Sequence[int] = (), position: int = 0,
           request_salt: int = 0) -> SampledToken:
    pairs = apply_penalties(_pairs(logits), params, prompt_ids, output_ids)
    reported = _log_softmax(pairs)                       # before temperature and truncation
    by_token = dict(reported)
    top: tuple[tuple[int, float], ...] = ()
    if params.logprobs:
        top = tuple(sorted(reported, key=lambda p: (-p[1], p[0]))[:params.logprobs])

    if params.temperature <= 0.0:                        # greedy; ties go to the lower id
        token = min(pairs, key=lambda p: (-p[1], p[0]))[0]
        return SampledToken(token, by_token[token], top)

    scaled = sorted(((token, value / params.temperature) for token, value in pairs),
                    key=lambda p: (-p[1], p[0]))
    if params.top_k > 0:
        scaled = scaled[:params.top_k]
    probs = [(token, math.exp(lp)) for token, lp in _log_softmax(scaled)]
    if params.top_p < 1.0:                               # smallest set reaching top_p
        kept, total = [], 0.0
        for token, p in probs:
            kept.append((token, p))
            total += p
            if total >= params.top_p:
                break
        probs = kept
    if params.min_p > 0.0:
        floor = params.min_p * probs[0][1]
        probs = [(token, p) for token, p in probs if p >= floor]

    total = sum(p for _, p in probs)
    draw = position_rng(params.seed, request_salt, position).random() * total
    token = probs[-1][0]
    for candidate, p in probs:
        draw -= p
        if draw < 0:
            token = candidate
            break
    return SampledToken(token, by_token[token], top)
