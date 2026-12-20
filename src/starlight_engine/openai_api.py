"""OpenAI-compatible streaming chat endpoint over the local engine.

chat_completions() takes the JSON body of POST /v1/chat/completions and yields
the response body as server-sent-event bytes, the same bytes a vLLM or SGLang
server would put on the wire.
"""
from __future__ import annotations

import base64
import binascii
import hashlib
import json
import time
import uuid
from contextlib import aclosing
from typing import AsyncIterator

from .engine import AsyncLLM
from .tokenizer import ChatContext, ChatMessage, ImagePart
from .types import SamplingParams

_PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


class APIError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


def _image_part(url: str) -> ImagePart:
    if not url.startswith("data:image/png;base64,"):
        raise APIError(400, "only PNG data URIs are supported (the engine is offline)")
    try:
        data = base64.b64decode(url.split(",", 1)[1], validate=True)
    except (binascii.Error, ValueError):
        raise APIError(400, "image is not valid base64") from None
    if len(data) < 24 or data[:8] != _PNG_MAGIC or data[12:16] != b"IHDR":
        raise APIError(400, "image is not a PNG")
    width = int.from_bytes(data[16:20], "big")
    height = int.from_bytes(data[20:24], "big")
    if width < 1 or height < 1:
        raise APIError(400, "image has no pixels")
    return ImagePart(width, height, hashlib.sha256(data).digest())


def parse_messages(raw) -> ChatContext:
    if not isinstance(raw, list) or not raw:
        raise APIError(400, "messages must be a non-empty list")
    messages = []
    for item in raw:
        if not isinstance(item, dict) or item.get("role") not in ("system", "user", "assistant"):
            raise APIError(400, "each message needs a role of system, user or assistant")
        content = item.get("content")
        if isinstance(content, str):
            parts: list = [content]
        elif isinstance(content, list):
            parts = []
            for part in content:
                kind = part.get("type") if isinstance(part, dict) else None
                if kind == "text" and isinstance(part.get("text"), str):
                    parts.append(part["text"])
                elif kind == "image_url" and isinstance(part.get("image_url"), dict):
                    parts.append(_image_part(str(part["image_url"].get("url", ""))))
                else:
                    raise APIError(400, f"unsupported content part: {kind!r}")
        else:
            raise APIError(400, "message content must be a string or a list of parts")
        messages.append(ChatMessage(item["role"], tuple(parts)))
    return ChatContext(tuple(messages))


class OpenAIServing:
    def __init__(self, engine: AsyncLLM, model_name: str) -> None:
        self.engine = engine
        self.model_name = model_name

    def _sampling(self, payload: dict, prompt_len: int) -> SamplingParams:
        def number(name, default, kind=float):
            value = payload.get(name)
            if value is None:
                return default
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise APIError(400, f"{name} must be a number")
            return kind(value)

        max_tokens = payload.get("max_completion_tokens", payload.get("max_tokens"))
        if max_tokens is None:
            max_tokens = max(1, self.engine.config.max_model_len - prompt_len)
        if not isinstance(max_tokens, int) or isinstance(max_tokens, bool) or max_tokens < 1:
            raise APIError(400, "max_tokens must be a positive integer")
        stop = payload.get("stop") or ()
        if isinstance(stop, str):
            stop = (stop,)
        if not all(isinstance(s, str) for s in stop):
            raise APIError(400, "stop must be a string or a list of strings")
        stop_ids = payload.get("stop_token_ids") or ()
        if not all(isinstance(t, int) and not isinstance(t, bool) for t in stop_ids):
            raise APIError(400, "stop_token_ids must be a list of integers")
        logprobs = 0
        if payload.get("logprobs"):
            logprobs = max(1, number("top_logprobs", 1, int))
        seed = payload.get("seed")
        if seed is not None and (isinstance(seed, bool) or not isinstance(seed, int)):
            raise APIError(400, "seed must be an integer")
        try:
            return SamplingParams(
                max_tokens=max_tokens, temperature=number("temperature", 0.0),
                top_p=number("top_p", 1.0), top_k=number("top_k", 0, int),
                min_p=number("min_p", 0.0), seed=seed,
                repetition_penalty=number("repetition_penalty", 1.0),
                frequency_penalty=number("frequency_penalty", 0.0),
                presence_penalty=number("presence_penalty", 0.0), logprobs=logprobs,
                min_tokens=number("min_tokens", 0, int), stop=tuple(stop),
                stop_token_ids=tuple(stop_ids))
        except ValueError as error:
            raise APIError(400, str(error)) from None

    async def chat_completions(self, payload: dict,
                               request_id: str | None = None) -> AsyncIterator[bytes]:
        if not isinstance(payload, dict):
            raise APIError(400, "request body must be a JSON object")
        if payload.get("model") != self.model_name:
            raise APIError(404, f"model {payload.get('model')!r} is not served")
        if payload.get("stream") is not True:
            raise APIError(400, "the local engine only serves stream=true")
        ctx = parse_messages(payload.get("messages"))
        tokenizer = self.engine.tokenizer
        prompt_ids, mm_items = tokenizer.apply_chat_template(ctx)
        sampling = self._sampling(payload, len(prompt_ids))
        priority = payload.get("priority", 0)
        cache_salt = payload.get("cache_salt")
        if isinstance(priority, bool) or not isinstance(priority, int):
            raise APIError(400, "priority must be an integer")
        if cache_salt is not None and not isinstance(cache_salt, str):
            raise APIError(400, "cache_salt must be a string")
        include_usage = bool((payload.get("stream_options") or {}).get("include_usage"))
        rid = request_id or f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        def event(choices, usage=None) -> bytes:
            body = {"id": rid, "object": "chat.completion.chunk", "created": created,
                    "model": self.model_name, "choices": choices}
            if usage is not None:
                body["usage"] = usage
            return b"data: " + json.dumps(body, separators=(",", ":")).encode() + b"\n\n"

        def choice(delta, finish=None, logprobs=()):
            body = {"index": 0, "delta": delta, "finish_reason": finish}
            if logprobs:
                body["logprobs"] = {"content": [
                    {"token": tokenizer.decode([lp.token_id]), "logprob": lp.logprob,
                     "top_logprobs": [{"token": tokenizer.decode([t]), "logprob": v}
                                      for t, v in lp.top]} for lp in logprobs]}
            return [body]

        try:
            async with aclosing(self.engine.generate(
                    rid, prompt_ids, sampling, ctx, priority=priority, cache_salt=cache_salt,
                    mm_items=mm_items)) as stream:
                first = True
                async for out in stream:
                    if first:             # only after the engine admitted the request
                        first = False
                        yield event(choice({"role": "assistant", "content": ""}))
                    if out.text or out.logprobs:
                        yield event(choice({"content": out.text}, None, out.logprobs))
                    if out.finished:
                        yield event(choice({}, out.finish_reason))
                        if include_usage:
                            yield event([], {
                                "prompt_tokens": out.prompt_tokens,
                                "completion_tokens": out.completion_tokens,
                                "total_tokens": out.prompt_tokens + out.completion_tokens,
                                "prompt_tokens_details": {"cached_tokens": out.cached_tokens}})
        except ValueError as error:
            raise APIError(400, str(error)) from None
        yield b"data: [DONE]\n\n"
