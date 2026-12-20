"""Claude as the model, through the official `anthropic` SDK.

The rest of StarLight speaks the OpenAI streaming format, so this transport
translates in both directions: the chat payload becomes a Messages request, and
Claude's text stream is re-emitted as OpenAI-style SSE chunks.

Needs `pip install anthropic` (the `claude` extra). Credentials: an explicit
key if one was given, otherwise whatever the SDK resolves on its own
(ANTHROPIC_API_KEY, or an `ant auth login` profile).

NOT TESTED against the real API; see docs/TESTING.md.
"""
from __future__ import annotations

import json
from typing import AsyncIterator

from .model import StreamError

FALLBACK_BETA = "server-side-fallback-2026-07-01"
_FINISH = {"end_turn": "stop", "stop_sequence": "stop", "max_tokens": "length"}


def to_claude_request(payload: dict, *, min_max_tokens: int = 4096, effort: str = "low") -> dict:
    """OpenAI chat payload -> keyword arguments for messages.stream()."""
    system, messages = [], []
    for message in payload["messages"]:
        content = message["content"]
        if message["role"] == "system":
            system.append(content if isinstance(content, str)
                          else "".join(p.get("text", "") for p in content))
            continue
        if isinstance(content, str):
            messages.append({"role": message["role"], "content": content})
            continue
        blocks = []
        for part in content:
            if part["type"] == "text":
                blocks.append({"type": "text", "text": part["text"]})
            elif part["type"] == "image_url":
                url = part["image_url"]["url"]
                if url.startswith("data:"):
                    head, _, data = url.partition(",")
                    media = head[5:].split(";", 1)[0] or "image/png"
                    blocks.append({"type": "image", "source": {
                        "type": "base64", "media_type": media, "data": data}})
                else:
                    blocks.append({"type": "image", "source": {"type": "url", "url": url}})
        messages.append({"role": message["role"], "content": blocks})
    request = {
        "model": payload["model"],
        "max_tokens": max(int(payload.get("max_tokens", 0)), min_max_tokens),
        "messages": messages,
        # Thinking is always on for current Claude models and sampling parameters are
        # rejected, so temperature is not forwarded; effort is the depth control.
        "thinking": {"type": "adaptive"},
        "output_config": {"effort": effort},
    }
    if system:
        request["system"] = "\n\n".join(system)
    return request


def _chunk(text: str, finish: str | None) -> bytes:
    event = {"choices": [{"index": 0, "delta": {"content": text} if text else {},
                          "finish_reason": finish}]}
    return b"data: " + json.dumps(event, separators=(",", ":")).encode() + b"\n\n"


class AnthropicTransport:
    def __init__(self, *, api_key: str | None = None, client=None, min_max_tokens: int = 4096,
                 effort: str = "low", fallbacks: bool = True) -> None:
        """`fallbacks` opts into server-side refusal fallback: if a safety classifier
        declines a request, the API re-runs it on a fallback model in the same call."""
        self._sdk = None
        if client is None:
            try:
                import anthropic
            except ImportError:
                raise RuntimeError(
                    'the Claude provider needs the anthropic SDK: pip install "starlight[claude]"'
                ) from None
            self._sdk = anthropic
            client = anthropic.AsyncAnthropic(api_key=api_key) if api_key \
                else anthropic.AsyncAnthropic()
        self._client = client
        self.min_max_tokens = min_max_tokens
        self.effort = effort
        self.fallbacks = fallbacks

    def _reason(self, error: Exception) -> str:
        sdk = self._sdk
        if sdk is not None:
            if isinstance(error, sdk.RateLimitError):
                return "http_429"
            if isinstance(error, sdk.APIStatusError):
                return f"http_{error.status_code}"
            if isinstance(error, sdk.APIConnectionError):
                return "transport_connection"
        return f"transport_{type(error).__name__}"

    async def post_stream(self, path: str, payload: dict, request_id: str) -> AsyncIterator[bytes]:
        request = to_claude_request(payload, min_max_tokens=self.min_max_tokens,
                                    effort=self.effort)
        if self.fallbacks:
            request.update(betas=[FALLBACK_BETA], fallbacks="default")
        try:
            # Leaving this block (including on cancellation) closes the HTTP stream.
            async with self._client.beta.messages.stream(**request) as stream:
                async for text in stream.text_stream:
                    if text:
                        yield _chunk(text, None)
                final = await stream.get_final_message()
        except StreamError:
            raise
        except Exception as error:
            raise StreamError(self._reason(error)) from None
        if final.stop_reason == "refusal":
            raise StreamError("refusal")
        yield _chunk("", _FINISH.get(final.stop_reason, "stop"))
        yield b"data: [DONE]\n\n"
