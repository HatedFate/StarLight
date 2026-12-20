"""Model client: turns a Request into an OpenAI-style streaming call and
normalizes the response into tagged Deltas.

The request key on every Delta comes from the local Request, never from
anything the server or the model wrote.
"""
from __future__ import annotations

import asyncio
import base64
import json
from contextlib import aclosing
from typing import AsyncIterator, Callable, Protocol

from ..config import Config
from ..capture.imaging import encode_png
from ..records import Delta, Frame, Prompt, Request, RequestKey

CHAT_PATH = "/v1/chat/completions"


class StreamError(Exception):
    pass


class Transport(Protocol):
    """Sends one POST and yields the raw response body in arbitrary byte chunks."""

    def post_stream(self, path: str, payload: dict, request_id: str) -> AsyncIterator[bytes]: ...


class InProcessTransport:
    """Calls a local engine's serving object directly. No sockets."""

    def __init__(self, serving) -> None:
        self.serving = serving

    async def post_stream(self, path: str, payload: dict, request_id: str) -> AsyncIterator[bytes]:
        if path != CHAT_PATH:
            raise StreamError(f"unknown path {path}")
        async with aclosing(self.serving.chat_completions(payload, request_id)) as body:
            async for chunk in body:
                yield chunk


class SSEDecoder:
    """Splits a byte stream into complete server-sent events and returns their data."""

    def __init__(self) -> None:
        self._buffer = b""

    def feed(self, chunk: bytes) -> list[str]:
        self._buffer = (self._buffer + chunk).replace(b"\r\n", b"\n")
        events = []
        while b"\n\n" in self._buffer:
            raw, self._buffer = self._buffer.split(b"\n\n", 1)
            data = [line[5:].lstrip(b" ") for line in raw.split(b"\n") if line.startswith(b"data:")]
            if data:
                events.append(b"\n".join(data).decode("utf-8"))
        return events


def to_messages(prompt: Prompt, image_url: Callable[[Frame], str]) -> list[dict]:
    content: list[dict] = [{"type": "text", "text": prompt.task_text}]
    for label, frame in prompt.history:
        content.append({"type": "text", "text": label})
        content.append({"type": "image_url", "image_url": {"url": image_url(frame)}})
    content.append({"type": "text", "text": prompt.current_label})
    content.append({"type": "image_url", "image_url": {"url": image_url(prompt.current)}})
    return [{"role": "system", "content": prompt.system},
            {"role": "user", "content": content}]


class ModelClient:
    def __init__(self, transport: Transport, config: Config) -> None:
        self.transport = transport
        self.cfg = config
        self._tasks: dict[str, asyncio.Task] = {}
        self._uris: dict[int, str] = {}

    def _image_url(self, frame: Frame) -> str:
        uri = self._uris.get(frame.id)
        if uri is None:
            uri = "data:image/png;base64," + base64.b64encode(encode_png(frame.image)).decode()
            self._uris[frame.id] = uri
            while len(self._uris) > 8:
                del self._uris[next(iter(self._uris))]
        return uri

    def build_payload(self, req: Request) -> dict:
        return {"model": self.cfg.model, "stream": True, "temperature": 0,
                "max_tokens": req.prompt.max_tokens,
                "messages": to_messages(req.prompt, self._image_url)}

    async def stream(self, req: Request) -> AsyncIterator[Delta]:
        """Yields text deltas, then exactly one final delta. Raises StreamError otherwise."""
        payload = await asyncio.to_thread(self.build_payload, req)   # PNG encoding off the loop
        decoder = SSEDecoder()
        seq = 0
        finished = False
        try:
            async with aclosing(
                    self.transport.post_stream(CHAT_PATH, payload, req.request_id)) as body:
                async for chunk in body:
                    for data in decoder.feed(chunk):
                        if finished or data == "[DONE]":
                            continue
                        event = json.loads(data)
                        if "error" in event:
                            raise StreamError("server_error")
                        choices = event.get("choices") or []
                        if not choices:
                            continue                      # usage-only chunk
                        text = (choices[0].get("delta") or {}).get("content") or ""
                        reason = choices[0].get("finish_reason")
                        if text:
                            yield Delta(*req.key, seq, text, False)
                            seq += 1
                        if reason:
                            finished = True
                            yield Delta(*req.key, seq, "", True, reason)
        except (StreamError, asyncio.CancelledError, GeneratorExit):
            raise
        except Exception as error:
            raise StreamError(type(error).__name__) from error
        if not finished:
            raise StreamError("stream_ended_early")

    def start(self, req: Request, on_delta: Callable[[Delta], None],
              on_error: Callable[[RequestKey, str], None]) -> None:
        """Run stream() as a task and push its results to the callbacks."""
        async def pump() -> None:
            try:
                async for delta in self.stream(req):
                    on_delta(delta)
            except asyncio.CancelledError:
                raise
            except Exception as error:
                on_error(req.key, str(error) or type(error).__name__)
            finally:
                self._tasks.pop(req.request_id, None)

        self._tasks[req.request_id] = asyncio.create_task(pump(), name=f"stream-{req.request_id}")

    def cancel(self, request_id: str) -> None:
        """Best-effort: closing the stream makes the server abort the request."""
        task = self._tasks.pop(request_id, None)
        if task is not None:
            task.cancel()

    async def close(self) -> None:
        tasks = list(self._tasks.values())
        self._tasks.clear()
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)
        self._uris.clear()
