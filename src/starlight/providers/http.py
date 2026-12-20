"""HTTP transport for any OpenAI-compatible streaming endpoint.

Works against the StarLight engine server, vLLM, SGLang, and hosted APIs that
expose the OpenAI chat-completions format. It uses asyncio streams and the
standard library only, so it behaves the same on every OS.

Closing the returned stream closes the connection. That is the cancellation
signal: vLLM, SGLang and the StarLight engine abort a request whose client
disconnected.
"""
from __future__ import annotations

import asyncio
import json
import os
import ssl
from contextlib import suppress
from typing import AsyncIterator
from urllib.parse import urlsplit

from .model import StreamError

_MAX_ERROR_BODY = 64 * 1024


class HttpTransport:
    def __init__(self, base_url: str, *, api_key: str | None = None,
                 chat_path: str | None = None, extra_headers: dict[str, str] | None = None,
                 connect_timeout_s: float = 10.0) -> None:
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
        self._api_key = api_key                    # never logged, never put in errors
        self._extra = dict(extra_headers or {})

    @classmethod
    def from_env(cls, base_url: str, api_key_env: str | None = None, **kwargs) -> "HttpTransport":
        """Read the key from an environment variable so it never sits in a config file."""
        key = os.environ.get(api_key_env) if api_key_env else None
        if api_key_env and not key:
            raise ValueError(f"environment variable {api_key_env} is not set")
        return cls(base_url, api_key=key, **kwargs)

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

        writer = None
        try:
            context = ssl.create_default_context() if self.tls else None
            reader, writer = await asyncio.wait_for(
                asyncio.open_connection(self.host, self.port, ssl=context),
                self.connect_timeout_s)
            writer.write(head.encode("latin-1") + body)
            await writer.drain()

            status_line = (await reader.readline()).decode("latin-1").split(" ", 2)
            if len(status_line) < 2 or not status_line[1].isdigit():
                raise StreamError("bad_http_response")
            status = int(status_line[1])
            response_headers = {}
            while True:
                line = (await reader.readline()).decode("latin-1").strip()
                if not line:
                    break
                name, _, value = line.partition(":")
                response_headers[name.strip().lower()] = value.strip()
            if status != 200:
                with suppress(Exception):
                    await asyncio.wait_for(reader.read(_MAX_ERROR_BODY), 2.0)
                raise StreamError(f"http_{status}")

            if "chunked" in response_headers.get("transfer-encoding", "").lower():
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
        except StreamError:
            raise
        except (OSError, asyncio.IncompleteReadError, asyncio.TimeoutError, ValueError) as error:
            raise StreamError(f"transport_{type(error).__name__}") from None
        finally:
            if writer is not None:
                writer.close()
                with suppress(Exception):
                    await writer.wait_closed()
