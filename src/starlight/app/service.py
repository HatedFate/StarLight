"""The agent process a native shell talks to: `starlight-agent`.

A shell (Swift on macOS, C# on Windows) is only interface. It starts this
process and exchanges one JSON object per line with it: requests on stdin,
events on stdout. Everything the agent does stays here, so every shell behaves
the same.

Shell -> agent
    {"op": "hello", "version": 1}
    {"op": "start", "settings": {...}, "token": "..."}   keep a session open with these
    {"op": "check", "settings": {...}, "token": "..."}   try the connection once
    {"op": "say", "text": "...", "history": false}       a task, a correction, or both
    {"op": "stop"} | {"op": "approve"} | {"op": "end"} | {"op": "quit"}

Agent -> shell
    {"event": "hello", "version": 1, "agent": "0.1.0"}
    {"event": "state", "connection": "off|connecting|connected", "mode": "idle|...",
     "reason": "..."}
    {"event": "notice", "kind": "say|done|dry_run|paused|...", "text": "...",
     "reason": "...", "hint": "..."}
    {"event": "log", "line": "..."}
    {"event": "error", "kind": "unauthorized|permission|settings|other", "text": "..."}
    {"event": "check", "text": "..."}

`start` means "keep a session open": the agent connects, and reconnects by
itself when a session ends, until `end`. Text sent before the connection is up
is held and sent once it is. `settings` are the fields of app.session.Settings;
the token is held in memory and never written.
"""
from __future__ import annotations

import dataclasses
import json
import sys
import threading
import time
from typing import Callable, TextIO

from .. import __version__
from .session import Session, Settings

VERSION = 1
RETRY_S, RETRY_MAX_S = 3.0, 15.0


def settings_from(fields: dict) -> Settings:
    known = {f.name for f in dataclasses.fields(Settings)}
    return Settings(**{k: v for k, v in (fields or {}).items() if k in known})


def error_kind(text: str) -> str:
    low = text.lower()
    if "unauthorized" in low:
        return "unauthorized"
    if "permission" in low:
        return "permission"
    return "other"


class Service:
    def __init__(self, out: TextIO, backend=None, retry_s: float = RETRY_S) -> None:
        self._out = out
        self._lock = threading.Lock()
        self.session = Session(self._on_session, backend)
        self.retry_s = retry_s
        self.settings: Settings | None = None
        self.token: str | None = None
        self.keep = False                 # hold a session open, reconnecting as needed
        self.running = False
        self.mode = ""
        self.reason = ""
        self._queued: tuple[str, bool] | None = None
        self._backoff = retry_s
        self._retry_at = 0.0
        self._closed = False
        self._ticker = threading.Thread(target=self._tick, daemon=True, name="starlight-keep")
        self._ticker.start()

    # ---- output -------------------------------------------------------
    def emit(self, event: str, **fields) -> None:
        line = json.dumps({"event": event, **fields}, separators=(",", ":"))
        with self._lock:
            try:
                self._out.write(line + "\n")
                self._out.flush()
            except (OSError, ValueError):
                pass                       # the shell went away

    def _state(self) -> None:
        connection = "connected" if self.running else "connecting" if self.keep else "off"
        self.emit("state", connection=connection, mode=self.mode, reason=self.reason)

    # ---- session events (called from the session thread) ---------------
    def _on_session(self, kind: str, text: str) -> None:
        if kind == "running":
            self.running = text == "1"
            if self.running:
                self._backoff = self.retry_s
                queued, self._queued = self._queued, None
                if queued:
                    self.session.say(*queued)
            else:
                self.mode = ""
                self._retry_at = time.monotonic() + self._backoff
            self._state()
        elif kind == "mode":
            self.mode = text
            self._state()
        elif kind == "notice":
            note = json.loads(text)
            if note["kind"] == "paused":
                self.reason = note["reason"]
            self.emit("notice", **note)
        elif kind == "log":
            self.emit("log", line=text)
        elif kind == "check":
            self.emit("check", text=text)
        elif kind == "error":
            kind_ = error_kind(text)
            self._backoff = min(RETRY_MAX_S, self._backoff * 2)
            if kind_ in ("unauthorized", "permission"):
                self.keep = False          # retrying cannot fix these; the user must act
            self.emit("error", kind=kind_, text=text)
            self._state()

    def _tick(self) -> None:
        """Keep the session open: start it, and start it again after it ends."""
        while not self._closed:
            time.sleep(0.2)
            if (self.keep and self.settings is not None and not self.running
                    and not self.session.running and time.monotonic() >= self._retry_at):
                self._retry_at = time.monotonic() + self._backoff
                problem = self.settings.problem(self.token)
                if problem:
                    self.keep = False
                    self.emit("error", kind="settings", text=problem)
                    self._state()
                    continue
                self.session.start(self.settings, self.token)

    # ---- requests -------------------------------------------------------
    def handle(self, request: dict) -> bool:
        """Carry out one request. False means the shell asked to quit."""
        op = request.get("op")
        if op == "hello":
            self.emit("hello", version=VERSION, agent=__version__)
            if request.get("version") != VERSION:
                self.emit("error", kind="version",
                          text=f"this agent speaks protocol version {VERSION}")
        elif op == "start":
            self.settings = settings_from(request.get("settings"))
            self.token = request.get("token") or None
            self.keep, self._backoff, self._retry_at = True, self.retry_s, 0.0
            if self.running:
                self.session.end()         # comes back by itself with the new settings
            self._state()
        elif op == "check":
            self.session.check(settings_from(request.get("settings")),
                               request.get("token") or None)
        elif op == "say":
            text = str(request.get("text", "")).strip()
            if not text:
                return True
            history = bool(request.get("history"))
            self.emit("log", line=f"> {text}")
            if self.running:
                self.reason = ""
                self.session.say(text, history)
            else:
                self._queued = (text, history)
                self._retry_at = 0.0
                if self.settings is not None:
                    self.keep = True
                self._state()
        elif op == "stop":
            self.session.stop()
        elif op == "approve":
            self.session.approve()
        elif op == "end":
            self.keep = False
            self.session.end()
            self._state()
        elif op == "quit":
            return False
        else:
            self.emit("error", kind="protocol", text=f"unknown request {op!r}")
        return True

    def serve(self, lines) -> None:
        """Read requests until the input ends or the shell quits, then shut down."""
        try:
            for line in lines:
                line = line.strip()
                if not line:
                    continue
                try:
                    request = json.loads(line)
                except ValueError:
                    self.emit("error", kind="protocol", text="request is not JSON")
                    continue
                if not isinstance(request, dict) or not self.handle(request):
                    break
        finally:
            self.close()

    def close(self) -> None:
        self._closed = True
        self.keep = False
        self.session.shutdown()


def main(argv: list[str] | None = None) -> int:
    Service(sys.stdout).serve(sys.stdin)
    return 0


if __name__ == "__main__":
    sys.exit(main())
