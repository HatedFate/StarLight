"""A scripted model behind the OpenAI streaming chat format, for offline use.

`ScriptedModel.chat_completions()` takes the JSON body of POST
/v1/chat/completions and yields the response as server-sent-event bytes, the
same bytes a vLLM or SGLang server puts on the wire. `HttpServer` puts it
behind a real socket. The reply text comes from a policy function; nothing here
runs a neural network or models an inference engine.
"""
from __future__ import annotations

import asyncio
import hmac
import json
import time
import uuid
from contextlib import suppress
from dataclasses import dataclass
from typing import AsyncIterator, Callable

_MAX_HEADER_BYTES = 64 * 1024
_MAX_BODY_BYTES = 64 * 1024 * 1024
_REASONS = {200: "OK", 400: "Bad Request", 401: "Unauthorized", 404: "Not Found",
            405: "Method Not Allowed", 413: "Payload Too Large", 500: "Internal Server Error"}


class APIError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


@dataclass(frozen=True)
class ChatContext:
    """What a policy receives: the request's text parts joined by newlines, in order,
    and how many images came with it."""

    text: str
    images: int


def parse_messages(raw) -> ChatContext:
    if not isinstance(raw, list) or not raw:
        raise APIError(400, "messages must be a non-empty list")
    texts, images = [], 0
    for item in raw:
        if not isinstance(item, dict) or item.get("role") not in ("system", "user", "assistant"):
            raise APIError(400, "each message needs a role of system, user or assistant")
        content = item.get("content")
        if isinstance(content, str):
            texts.append(content)
            continue
        if not isinstance(content, list):
            raise APIError(400, "message content must be a string or a list of parts")
        for part in content:
            kind = part.get("type") if isinstance(part, dict) else None
            if kind == "text" and isinstance(part.get("text"), str):
                texts.append(part["text"])
            elif kind == "image_url" and isinstance(part.get("image_url"), dict):
                if not str(part["image_url"].get("url", "")).startswith("data:image/"):
                    raise APIError(400, "images must be data: URIs")
                images += 1
            else:
                raise APIError(400, f"unsupported content part: {kind!r}")
    return ChatContext("\n".join(texts), images)


class ScriptedModel:
    def __init__(self, policy: Callable[[ChatContext], str], model_name: str = "local-sim-vlm",
                 *, char_delay_s: float = 0.0) -> None:
        """char_delay_s is the pause before each character of the reply, to imitate a
        slow model. The reply is streamed one character per chunk, so a command always
        arrives split across deltas."""
        self.policy = policy
        self.model_name = model_name
        self.char_delay_s = char_delay_s
        self.requests = 0                 # admitted so far
        self.aborted = 0                  # ended early because the client went away
        self._active: set[str] = set()

    def has_work(self) -> bool:
        """Is any request still generating?"""
        return bool(self._active)

    async def shutdown(self) -> None:
        self._active.clear()

    async def chat_completions(self, payload: dict,
                               request_id: str | None = None) -> AsyncIterator[bytes]:
        if not isinstance(payload, dict):
            raise APIError(400, "request body must be a JSON object")
        if payload.get("model") != self.model_name:
            raise APIError(404, f"model {payload.get('model')!r} is not served")
        if payload.get("stream") is not True:
            raise APIError(400, "the scripted model only serves stream=true")
        ctx = parse_messages(payload.get("messages"))
        limit = payload.get("max_completion_tokens", payload.get("max_tokens"))
        if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int)
                                  or limit < 1):
            raise APIError(400, "max_tokens must be a positive integer")
        include_usage = bool((payload.get("stream_options") or {}).get("include_usage"))
        rid = request_id or f"chatcmpl-{uuid.uuid4().hex}"
        created = int(time.time())

        def event(choices, usage=None) -> bytes:
            body = {"id": rid, "object": "chat.completion.chunk", "created": created,
                    "model": self.model_name, "choices": choices}
            if usage is not None:
                body["usage"] = usage
            return b"data: " + json.dumps(body, separators=(",", ":")).encode() + b"\n\n"

        def choice(delta, finish=None):
            return [{"index": 0, "delta": delta, "finish_reason": finish}]

        reply = self.policy(ctx)
        finish = "stop"
        if limit is not None and len(reply) > limit:      # one character counts as one token
            reply, finish = reply[:limit], "length"
        self.requests += 1
        self._active.add(rid)
        done = False
        try:
            await asyncio.sleep(self.char_delay_s)
            yield event(choice({"role": "assistant", "content": ""}))
            for char in reply:
                await asyncio.sleep(self.char_delay_s)
                yield event(choice({"content": char}))
            yield event(choice({}, finish))
            if include_usage:
                prompt = len(ctx.text)
                yield event([], {"prompt_tokens": prompt, "completion_tokens": len(reply),
                                 "total_tokens": prompt + len(reply)})
            done = True
            yield b"data: [DONE]\n\n"
        finally:
            self._active.discard(rid)
            if not done:
                self.aborted += 1


class HttpServer:
    """Routes: GET /health, GET /v1/models, POST /v1/chat/completions (server-sent events).

    One request per connection. If the client disconnects mid-stream the request is
    aborted, which is how a client cancels."""

    def __init__(self, serving: ScriptedModel, host: str = "127.0.0.1", port: int = 0,
                 api_key: str | None = None) -> None:
        self.serving = serving
        self.host = host
        self.port = port               # 0 picks a free port; read it back after start()
        self.api_key = api_key
        self._server: asyncio.AbstractServer | None = None
        self._connections: set[asyncio.Task] = set()

    async def start(self) -> None:
        self._server = await asyncio.start_server(self._on_connect, self.host, self.port)
        self.port = self._server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None
        tasks = list(self._connections)
        for task in tasks:
            task.cancel()
        await asyncio.gather(*tasks, return_exceptions=True)

    async def _on_connect(self, reader: asyncio.StreamReader,
                          writer: asyncio.StreamWriter) -> None:
        task = asyncio.current_task()
        self._connections.add(task)
        try:
            await self._serve(reader, writer)
        except (ConnectionError, asyncio.IncompleteReadError, asyncio.LimitOverrunError):
            pass
        finally:
            self._connections.discard(task)
            writer.close()
            with suppress(Exception):
                await writer.wait_closed()

    async def _read_request(self, reader: asyncio.StreamReader):
        head = await reader.readuntil(b"\r\n\r\n")
        if len(head) > _MAX_HEADER_BYTES:
            raise APIError(413, "headers too large")
        lines = head.decode("latin-1").split("\r\n")
        parts = lines[0].split(" ")
        if len(parts) != 3:
            raise APIError(400, "malformed request line")
        method, target, _ = parts
        headers = {}
        for line in lines[1:]:
            if ":" in line:
                name, value = line.split(":", 1)
                headers[name.strip().lower()] = value.strip()
        body = b""
        if method == "POST":
            try:
                length = int(headers.get("content-length", ""))
            except ValueError:
                raise APIError(400, "POST needs a Content-Length") from None
            if not 0 <= length <= _MAX_BODY_BYTES:
                raise APIError(413, "body too large")
            body = await reader.readexactly(length)
        return method, target.split("?", 1)[0], headers, body

    async def _send_json(self, writer: asyncio.StreamWriter, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        writer.write((f"HTTP/1.1 {status} {_REASONS.get(status, 'Error')}\r\n"
                      "Content-Type: application/json\r\n"
                      f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n").encode() + data)
        await writer.drain()

    async def _send_error(self, writer, error: APIError) -> None:
        await self._send_json(writer, error.status, {"error": {
            "message": error.message, "type": "invalid_request_error", "code": error.status}})

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            method, path, headers, body = await self._read_request(reader)
            if self.api_key is not None:
                given = headers.get("authorization", "")
                if not hmac.compare_digest(given.encode(), f"Bearer {self.api_key}".encode()):
                    raise APIError(401, "invalid API key")
            if path == "/health":
                return await self._send_json(writer, 200, {"status": "ok"})
            if path == "/v1/models":
                return await self._send_json(writer, 200, {"object": "list", "data": [
                    {"id": self.serving.model_name, "object": "model"}]})
            if path != "/v1/chat/completions":
                raise APIError(404, f"no route for {path}")
            if method != "POST":
                raise APIError(405, "use POST")
            try:
                payload = json.loads(body)
            except ValueError:
                raise APIError(400, "body is not valid JSON") from None
        except APIError as error:
            return await self._send_error(writer, error)
        await self._stream(reader, writer, payload, headers.get("x-request-id"))

    async def _stream(self, reader, writer, payload, request_id) -> None:
        stream = self.serving.chat_completions(payload, request_id)
        try:
            # The first chunk arrives only after the request was accepted, so a rejected
            # request still gets a proper HTTP error status.
            try:
                first = await stream.__anext__()
            except APIError as error:
                return await self._send_error(writer, error)
            writer.write(b"HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\n"
                         b"Cache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n"
                         b"Connection: close\r\n\r\n")
            gone = asyncio.create_task(reader.read(1))     # returns b"" when the client leaves
            try:
                chunk: bytes | None = first
                while chunk is not None:
                    writer.write(f"{len(chunk):x}\r\n".encode() + chunk + b"\r\n")
                    await writer.drain()
                    nxt = asyncio.ensure_future(stream.__anext__())
                    await asyncio.wait({nxt, gone}, return_when=asyncio.FIRST_COMPLETED)
                    if not nxt.done():                     # client disconnected: abort
                        nxt.cancel()
                        await asyncio.gather(nxt, return_exceptions=True)
                        return
                    try:
                        chunk = nxt.result()
                    except StopAsyncIteration:
                        chunk = None
                writer.write(b"0\r\n\r\n")
                await writer.drain()
            finally:
                gone.cancel()
                await asyncio.gather(gone, return_exceptions=True)
        finally:
            await stream.aclose()
