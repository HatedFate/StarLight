"""HTTP transport for any OpenAI-compatible streaming endpoint.

Works against vLLM, SGLang, the simulator's scripted model, and hosted APIs that
expose the OpenAI chat-completions format. It uses asyncio streams and the
standard library only, so it behaves the same on every OS.

Closing the returned stream closes the connection. That is the cancellation
signal: vLLM, SGLang and the scripted model abort a request whose client
disconnected. Because every request ends by closing its connection, a
connection cannot be reused; instead the next one is opened ahead of time
(TCP and TLS handshake done) while the current request runs, so a request
does not wait for a handshake.
"""
from __future__ import annotations

import asyncio
import json
import os
import ssl
from contextlib import suppress
from typing import AsyncIterator
from urllib.parse import urlsplit

from .model import StreamError, error_detail

_MAX_ERROR_BODY = 64 * 1024


class HttpTransport:
    def __init__(self, base_url: str, *, api_key: str | None = None,
                 chat_path: str | None = None, extra_headers: dict[str, str] | None = None,
                 connect_timeout_s: float = 10.0, response_timeout_s: float = 60.0,
                 prewarm: bool = True,
                 spare_max_idle_s: float = 15.0) -> None:
        """base_url is scheme://host[:port][/prefix]. chat_path, if given, replaces the
        default /v1/chat/completions (some hosted APIs put it under another prefix)."""
        parts = urlsplit(base_url)
        if parts.scheme not in ("http", "https") or not parts.hostname:
            raise ValueError("base_url must be an http or https URL")
        self.host = parts.hostname
        self.tls = parts.scheme == "https"
        self.port = parts.port or (443 if self.tls else 80)
        self.prefix = parts.path.rstrip("/")
        self.chat_path = chat_path
        self.connect_timeout_s = connect_timeout_s
        self.response_timeout_s = response_timeout_s   # until the status line arrives
        self.prewarm = prewarm
        self.spare_max_idle_s = spare_max_idle_s
        self.connections_opened = 0
        self.spares_used = 0
        self._api_key = api_key                    # never logged, never put in errors
        self._extra = dict(extra_headers or {})
        self._context = ssl.create_default_context() if self.tls else None
        self._spare: asyncio.Task | None = None

    @classmethod
    def from_env(cls, base_url: str, api_key_env: str | None = None, **kwargs) -> "HttpTransport":
        """Read the key from an environment variable so it never sits in a config file."""
        key = os.environ.get(api_key_env) if api_key_env else None
        if api_key_env and not key:
            raise ValueError(f"environment variable {api_key_env} is not set")
        return cls(base_url, api_key=key, **kwargs)

    # ---- connections --------------------------------------------------
    async def _open(self):
        reader, writer = await asyncio.wait_for(
            asyncio.open_connection(self.host, self.port, ssl=self._context),
            self.connect_timeout_s)
        self.connections_opened += 1
        return reader, writer, asyncio.get_running_loop().time()

    def warm(self) -> None:
        """Start opening the next connection now. Safe to call at any time."""
        if self.prewarm and self._spare is None:
            self._spare = asyncio.create_task(self._open(), name="http-spare")

    async def _take_spare(self):
        task, self._spare = self._spare, None
        if task is None:
            return None
        try:
            reader, writer, opened = await task
        except (OSError, asyncio.TimeoutError, ssl.SSLError):
            return None
        idle = asyncio.get_running_loop().time() - opened
        if idle > self.spare_max_idle_s or reader.at_eof():
            await self._discard(writer)
            return None
        return reader, writer

    @staticmethod
    async def _discard(writer) -> None:
        writer.close()
        with suppress(Exception):
            await writer.wait_closed()

    async def close(self) -> None:
        task, self._spare = self._spare, None
        if task is None:
            return
        if not task.done():
            task.cancel()
        with suppress(BaseException):
            _, writer, _ = await task
            await self._discard(writer)

    def _sanitize(self, text: str | None) -> str | None:
        if text and self._api_key:
            text = text.replace(self._api_key, "***")
        return text

    # ---- one request --------------------------------------------------
    async def post_stream(self, path: str, payload: dict, request_id: str) -> AsyncIterator[bytes]:
        body = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        target = self.prefix + (self.chat_path or path)
        host = self.host if self.port in (80, 443) else f"{self.host}:{self.port}"
        headers = {"Host": host, "Content-Type": "application/json",
                   "Accept": "text/event-stream", "Content-Length": str(len(body)),
                   "Connection": "close", "X-Request-Id": request_id, **self._extra}
        if self._api_key:
            headers["Authorization"] = f"Bearer {self._api_key}"
        head = f"POST {target} HTTP/1.1\r\n" + "".join(
            f"{name}: {value}\r\n" for name, value in headers.items()) + "\r\n"
        request = head.encode("latin-1") + body

        writer = None
        try:
            reader = status_line = None
            spare = await self._take_spare()
            if spare is not None:
                # The server may have dropped an idle spare. Nothing has been answered yet,
                # so if it turns out dead the request is simply sent again on a new one.
                reader, writer = spare
                try:
                    writer.write(request)
                    await writer.drain()
                    status_line = await asyncio.wait_for(reader.readline(),
                                                         self.response_timeout_s)
                except (OSError, asyncio.TimeoutError):
                    status_line = b""
                if not status_line:
                    await self._discard(writer)
                    reader = writer = None
                else:
                    self.spares_used += 1
            if writer is None:
                reader, writer, _ = await self._open()
                writer.write(request)
                await writer.drain()
                try:
                    status_line = await asyncio.wait_for(reader.readline(),
                                                         self.response_timeout_s)
                except asyncio.TimeoutError:
                    raise StreamError("transport_no_response", "the server accepted the "
                                      "connection but sent nothing back") from None
            self.warm()                              # the handshake for the next request

            parts = status_line.decode("latin-1").split(" ", 2)
            if len(parts) < 2 or not parts[1].isdigit():
                raise StreamError("bad_http_response")
            status = int(parts[1])
            response_headers = {}
            while True:
                line = (await reader.readline()).decode("latin-1").strip()
                if not line:
                    break
                name, _, value = line.partition(":")
                response_headers[name.strip().lower()] = value.strip()
            chunked = "chunked" in response_headers.get("transfer-encoding", "").lower()

            async def chunks() -> AsyncIterator[bytes]:
                if chunked:
                    while True:
                        size = int((await reader.readline()).split(b";", 1)[0].strip() or b"0", 16)
                        if size == 0:
                            break
                        yield await reader.readexactly(size)
                        await reader.readexactly(2)            # CRLF after each chunk
                elif "content-length" in response_headers:
                    remaining = int(response_headers["content-length"])
                    while remaining > 0:
                        data = await reader.read(min(remaining, 65536))
                        if not data:
                            raise StreamError("connection_closed_early")
                        remaining -= len(data)
                        yield data
                else:
                    while data := await reader.read(65536):
                        yield data

            if status != 200:
                detail = None
                with suppress(Exception):
                    async def read_error() -> bytes:
                        collected = b""
                        async for data in chunks():
                            collected += data
                            if len(collected) >= _MAX_ERROR_BODY:
                                break
                        return collected
                    detail = error_detail(await asyncio.wait_for(read_error(), 2.0))
                raise StreamError(f"http_{status}", self._sanitize(detail))

            async for data in chunks():
                yield data
        except StreamError:
            raise
        except (OSError, asyncio.IncompleteReadError, asyncio.TimeoutError, ValueError) as error:
            raise StreamError(f"transport_{type(error).__name__}",
                              self._sanitize(str(error)) or None) from None
        finally:
            if writer is not None:
                await self._discard(writer)
