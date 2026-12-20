"""Connectivity check: one tiny real request through the same client the agent uses.

It answers three questions in order: was the server reached, was the key
accepted, did a reply stream back. The image is synthetic; no screenshot is sent.
"""
from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass

from .brain.context import system_prompt
from .core.config import Config
from .providers.model import ModelClient, StreamError, Transport
from .core.records import Frame, Geometry, Image, Prompt, Request


@dataclass(frozen=True)
class CheckResult:
    reached: bool
    authorized: bool | None        # None: could not tell
    completed: bool
    reason: str | None = None      # short machine-readable failure, e.g. http_401
    detail: str | None = None      # the server's own message
    first_ms: float | None = None
    total_ms: float | None = None
    reply: str = ""

    def lines(self) -> list[str]:
        if self.completed:
            timing = f"completed in {self.total_ms:.0f} ms" + (
                f", first text after {self.first_ms:.0f} ms" if self.first_ms is not None
                else ", but the model returned no text")
            return ["reached:     yes", "authorized:  yes", f"stream:      {timing}",
                    f"reply:       {self.reply.strip()[:120]!r}"]
        out = [f"reached:     {'yes' if self.reached else 'no'} "
               f"({self.reason} after {self.total_ms:.0f} ms)"]
        if self.reached:
            out.append("authorized:  " + {True: "yes", False: "no", None: "unknown"}[self.authorized])
        out.append("stream:      failed")
        if self.detail:
            out.append(("server said: " if self.reached else "detail:      ") + self.detail)
        return out


async def probe(config: Config, transport: Transport) -> CheckResult:
    wh = (64, 36)
    pixels = bytes((x * 3 + y * 5) % 256 for y in range(wh[1]) for x in range(wh[0]) for _ in "rgb")
    frame = Frame(1, 0, "check", Geometry("check", (0, 0), wh, wh, (1.0, 1.0)),
                  Image(wh, 3, pixels), (), None, None, b"", 0)
    prompt = Prompt(system_prompt(config.enabled_commands,
                                  coordinate_space=config.coordinate_space,
                                  reply_format="line"),
                    "TASK: connectivity check. Reply: wait 100", (),
                    f"CURRENT {wh[0]}x{wh[1]} frame 1", frame, 0, config.max_tokens)
    client = ModelClient(transport, config)
    started = time.perf_counter()
    first: float | None = None
    text = ""
    limit = max(30.0, config.request_deadline_s)

    async def run() -> None:
        nonlocal first, text
        async for delta in client.stream(Request("check", 0, "check-1", 1, prompt, 0)):
            if delta.text and first is None:
                first = (time.perf_counter() - started) * 1000
            text += delta.text

    try:
        try:
            await asyncio.wait_for(run(), limit)
        except asyncio.TimeoutError:
            raise StreamError("timeout", f"no complete reply within {limit:.0f} s") from None
        return CheckResult(True, True, True, None, None, first,
                           (time.perf_counter() - started) * 1000, text)
    except StreamError as error:
        reason = str(error)
        reached = reason.startswith("http_") or first is not None or reason in (
            "server_error", "stream_ended_early")
        bad_key = reason in ("http_401", "http_403") or "api key" in (error.detail or "").lower()
        return CheckResult(reached, False if bad_key else None, False, reason, error.detail,
                           first, (time.perf_counter() - started) * 1000, text)
    finally:
        await client.close()
