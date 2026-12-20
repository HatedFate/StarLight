"""Test support: a fake desktop, scripted stand-ins for a model, and the pieces that wire
them to the real session code. None of this ships with StarLight; the product has no
simulation mode. It validates control flow only, not model quality or speed."""
from __future__ import annotations

import math
import re
import zlib
from contextlib import aclosing
from typing import AsyncIterator

from starlight.core.records import Frame
from starlight.providers.model import CHAT_PATH, StreamError

from .desktop import SimElement, SimulatedDesktop
from .model import APIError, ChatContext, HttpServer, ScriptedModel
from .policies import OraclePolicy, ScriptedPolicy, focus_completion_check

__all__ = ["APIError", "ChatContext", "HashingEmbedder", "HttpServer", "InProcessTransport",
           "OraclePolicy", "ScriptedModel", "ScriptedPolicy", "SimElement", "SimulatedDesktop",
           "focus_completion_check", "make_local_transport", "simulated_session"]


class InProcessTransport:
    """Calls a scripted model directly. No sockets."""

    def __init__(self, serving) -> None:
        self.serving = serving

    async def post_stream(self, path: str, payload: dict, request_id: str) -> AsyncIterator[bytes]:
        if path != CHAT_PATH:
            raise StreamError(f"unknown path {path}")
        async with aclosing(self.serving.chat_completions(payload, request_id)) as body:
            async for chunk in body:
                yield chunk


class HashingEmbedder:
    """Offline stand-in for a joint text-image embedding model.

    Text and frames land in the same space by hashing words: the query's words
    on one side, the frame's element labels and roles on the other.
    """

    def __init__(self, dim: int = 64) -> None:
        self.dim = dim

    def _embed(self, words: list[str]) -> tuple[float, ...]:
        vec = [0.0] * self.dim
        for word in words:
            vec[zlib.crc32(word.encode("utf-8")) % self.dim] += 1.0
        norm = math.sqrt(sum(v * v for v in vec))
        return tuple(v / norm for v in vec) if norm else tuple(vec)

    def embed_text(self, text: str) -> tuple[float, ...]:
        return self._embed(re.findall(r"\w+", text.lower()))

    def embed_frame(self, frame: Frame) -> tuple[float, ...]:
        words: list[str] = []
        for element in frame.ui_map:
            words += re.findall(r"\w+", f"{element.role} {element.label}".lower())
        return self._embed(words)


def make_local_transport(policy, model_name: str = "model", *, char_delay_s: float = 0.0):
    """A scripted model and an in-process transport to it. Returns (transport, model)."""
    model = ScriptedModel(policy, model_name, char_delay_s=char_delay_s)
    return InProcessTransport(model), model


def simulated_session(config=None):
    """Everything an offline session needs. Returns (config, desktop, transport, model,
    extras): pass `extras` to Runtime as keyword arguments."""
    import dataclasses

    from starlight.core.clock import SystemClock
    from starlight.core.config import Config

    config = dataclasses.replace(config or Config(), dry_run=False, detect_takeover=False)
    transport, model = make_local_transport(OraclePolicy(), config.model)
    clock = SystemClock()
    extras = {"clock": clock, "embedder": HashingEmbedder(),
              "completion_check": focus_completion_check}
    return config, SimulatedDesktop(clock), transport, model, extras
