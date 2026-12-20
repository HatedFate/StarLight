"""HTTP front end for the engine, on asyncio streams only.

Routes:
  GET  /health                 liveness
  GET  /v1/models              the one served model
  POST /v1/chat/completions    OpenAI-style streaming chat (server-sent events)

One request per connection. If the client disconnects mid-stream the request
is aborted in the engine, which is how a client cancels.
"""
from __future__ import annotations

import asyncio
import hmac
import json
from contextlib import suppress

from .openai_api import APIError, OpenAIServing

_MAX_HEADER_BYTES = 64 * 1024
_MAX_BODY_BYTES = 64 * 1024 * 1024
_REASONS = {200: "OK", 400: "Bad Request", 401: "Unauthorized", 404: "Not Found",
            405: "Method Not Allowed", 413: "Payload Too Large", 500: "Internal Server Error"}


class _HttpError(Exception):
    def __init__(self, status: int, message: str) -> None:
        super().__init__(message)
        self.status = status
        self.message = message


class HttpServer:
    def __init__(self, serving: OpenAIServing, host: str = "127.0.0.1", port: int = 0,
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

    # ---- connection ---------------------------------------------------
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
            raise _HttpError(413, "headers too large")
        lines = head.decode("latin-1").split("\r\n")
        parts = lines[0].split(" ")
        if len(parts) != 3:
            raise _HttpError(400, "malformed request line")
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
                raise _HttpError(400, "POST needs a Content-Length") from None
            if not 0 <= length <= _MAX_BODY_BYTES:
                raise _HttpError(413, "body too large")
            body = await reader.readexactly(length)
        return method, target.split("?", 1)[0], headers, body

    async def _send_json(self, writer: asyncio.StreamWriter, status: int, body: dict) -> None:
        data = json.dumps(body).encode()
        writer.write((f"HTTP/1.1 {status} {_REASONS.get(status, 'Error')}\r\n"
                      "Content-Type: application/json\r\n"
                      f"Content-Length: {len(data)}\r\nConnection: close\r\n\r\n").encode() + data)
        await writer.drain()

    async def _serve(self, reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        try:
            method, path, headers, body = await self._read_request(reader)
            if self.api_key is not None:
                given = headers.get("authorization", "")
                if not hmac.compare_digest(given.encode(), f"Bearer {self.api_key}".encode()):
                    raise _HttpError(401, "invalid API key")
            if path == "/health":
                return await self._send_json(writer, 200, {"status": "ok"})
            if path == "/v1/models":
                return await self._send_json(writer, 200, {"object": "list", "data": [
                    {"id": self.serving.model_name, "object": "model"}]})
            if path != "/v1/chat/completions":
                raise _HttpError(404, f"no route for {path}")
            if method != "POST":
                raise _HttpError(405, "use POST")
            try:
                payload = json.loads(body)
            except ValueError:
                raise _HttpError(400, "body is not valid JSON") from None
        except _HttpError as error:
            return await self._send_json(writer, error.status, {"error": {
                "message": error.message, "type": "invalid_request_error", "code": error.status}})
        await self._stream(reader, writer, payload, headers.get("x-request-id"))

    async def _stream(self, reader, writer, payload, request_id) -> None:
        stream = self.serving.chat_completions(payload, request_id)
        try:
            # The first chunk arrives only after the engine admitted the request,
            # so a rejected request can still get a proper HTTP error status.
            try:
                first = await stream.__anext__()
            except APIError as error:
                return await self._send_json(writer, error.status, {"error": {
                    "message": error.message, "type": "invalid_request_error",
                    "code": error.status}})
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
                    except Exception as error:             # engine failure mid-stream
                        data = json.dumps({"error": {"message": str(error),
                                                     "type": "server_error", "code": 500}})
                        chunk = None
                        event = f"data: {data}\n\n".encode()
                        writer.write(f"{len(event):x}\r\n".encode() + event + b"\r\n")
                writer.write(b"0\r\n\r\n")
                await writer.drain()
            finally:
                gone.cancel()
                await asyncio.gather(gone, return_exceptions=True)
        finally:
            await stream.aclose()
