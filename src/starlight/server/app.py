"""The server's network side: one WebSocket, one session at a time."""
from __future__ import annotations

import asyncio
import dataclasses
import hmac
import uuid
from contextlib import suppress
from typing import Callable

from ..core.clock import Clock, SystemClock
from ..core.config import Config
from ..protocol import PROTOCOL_VERSION, ProtocolError, decode, encode, require_websockets
from ..providers.model import Transport
from .session import ServerSession

MAX_MESSAGE_BYTES = 64 * 1024 * 1024


class Server:
    def __init__(self, config: Config, make_transport: Callable[[], Transport], *,
                 host: str = "127.0.0.1", port: int = 8700, token: str | None = None,
                 settle_ms: float = 400.0, clock: Clock | None = None, embedder=None,
                 completion_check=None,
                 log: Callable[[str], None] = lambda line: print(line, flush=True)) -> None:
        """config holds the model's settings (name, context window, coordinates). What
        the model may do (enabled commands, open targets) comes from each client."""
        self.config = config
        self.make_transport = make_transport
        self.host, self.port, self.token = host, port, token
        self.settle_ms = settle_ms
        self.clock = clock or SystemClock()
        self.embedder, self.completion_check = embedder, completion_check
        self.log = log
        self.session: ServerSession | None = None
        self._server = None

    async def start(self) -> None:
        websockets = require_websockets()
        self._server = await websockets.asyncio.server.serve(
            self._connection, self.host, self.port, max_size=MAX_MESSAGE_BYTES,
            compression=None)      # frames are already compressed images
        self.port = self._server.sockets[0].getsockname()[1]

    async def stop(self) -> None:
        if self._server is not None:
            self._server.close()
            await self._server.wait_closed()
            self._server = None

    async def _refuse(self, ws, reason: str) -> None:
        with suppress(Exception):
            await ws.send(encode("bye", reason=reason))
            await ws.close()

    async def _connection(self, ws) -> None:
        try:
            hello = decode(await asyncio.wait_for(ws.recv(), 10))
        except (ProtocolError, asyncio.TimeoutError):
            return await self._refuse(ws, "bad_hello")
        except Exception:
            return
        if hello["type"] != "hello":
            return await self._refuse(ws, "bad_hello")
        if hello["version"] != PROTOCOL_VERSION:
            return await self._refuse(ws, f"version: server speaks {PROTOCOL_VERSION}")
        if self.token is not None and not hmac.compare_digest(
                (hello["token"] or "").encode(), self.token.encode()):
            return await self._refuse(ws, "unauthorized")
        if self.session is not None:
            return await self._refuse(ws, "busy")
        try:
            # Settling happens on the PC (it sees every frame), so it is off here.
            config = dataclasses.replace(
                self.config, conversation=True, settle_max_ms=0.0,
                enabled_commands=tuple(str(c) for c in hello["enabled_commands"]),
                open_allowlist=tuple(str(t) for t in hello["open_allowlist"]),
                # Whether the PC's desktop lists targets; an older client does not say.
                targets=hello.get("targets") is True)
        except (ValueError, TypeError) as error:
            return await self._refuse(ws, f"bad_hello: {error}")

        outbox: asyncio.Queue = asyncio.Queue()
        session_id = str(uuid.uuid4())
        session = self.session = ServerSession(
            config, self.make_transport(), lambda kind, /, **f: outbox.put_nowait(encode(kind, **f)),
            clock=self.clock, session_id=session_id,
            clock_offset_ns=self.clock.now() - hello["clock_ns"],
            embedder=self.embedder, completion_check=self.completion_check)
        self.log(f"session {session_id[:8]} started")

        async def sender() -> None:
            while True:
                await ws.send(await outbox.get())

        outbox.put_nowait(encode("welcome", version=PROTOCOL_VERSION, session_id=session_id,
                                 settle_ms=self.settle_ms))
        runner = asyncio.create_task(session.run())
        sending = asyncio.create_task(sender())
        reason = "closed"
        try:
            async for raw in ws:
                message = decode(raw)
                if message["type"] == "frame":
                    session.accept_frame(await asyncio.to_thread(session.frame_from, message))
                else:
                    session.handle(message)
                if runner.done():
                    break
        except ProtocolError as error:
            reason = f"protocol: {error}"
        except Exception:
            reason = "disconnected"
        finally:
            session.close()                       # cancels the model request, clears frames
            crashed = (await asyncio.gather(runner, return_exceptions=True))[0]
            if isinstance(crashed, Exception):
                reason = f"server error: {type(crashed).__name__}"
                self.log(f"session {session_id[:8]} failed: {crashed!r}")
            sending.cancel()
            await asyncio.gather(sending, return_exceptions=True)
            await self._refuse(ws, reason)
            self.session = None
            self.log(f"session {session_id[:8]} ended ({reason})")
