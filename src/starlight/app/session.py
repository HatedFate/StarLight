"""Behind every interface: settings, and a session that runs the agent off the UI thread.

The runtime lives on its own asyncio loop in a background thread. An interface
talks to it only through the methods here, and hears back only through the
`emit(kind, text)` callback, which is called from that background thread.
Nothing in this file imports a GUI toolkit, so it is tested headless.
"""
from __future__ import annotations

import asyncio
import dataclasses
import json
import os
import sys
import threading
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable

from ..bootstrap import connect, make_desktop, remote_session, session_config, with_targets
from ..core.config import Config
from ..notices import format_notice, pause_hint
from ..options import Options
from ..runtime import Instant, undo_request
from ..core.records import Mode

SOURCES = ("server", "endpoint", "provider", "launch")
SOURCE_LABELS = {"server": "StarLight server (stateful)", "endpoint": "Model server that is running",
                 "provider": "Hosted API", "launch": "Launch vLLM / SGLang"}


def settings_path() -> Path:
    """Where the app remembers its fields. STARLIGHT_SETTINGS overrides the location."""
    override = os.environ.get("STARLIGHT_SETTINGS")
    if override:
        return Path(override)
    if sys.platform == "win32":
        base = Path(os.environ.get("APPDATA") or Path.home() / "AppData" / "Roaming")
    elif sys.platform == "darwin":
        base = Path.home() / "Library" / "Application Support"
    else:
        base = Path(os.environ.get("XDG_CONFIG_HOME") or Path.home() / ".config")
    return base / "StarLight" / "settings.json"


@dataclass
class Settings:
    """What an interface's settings hold. The API key is deliberately not here: each shell
    keeps it in the OS keychain and passes it in for the run; it is never written here."""

    source: str = "server"
    endpoint: str = "http://127.0.0.1:8000"
    server: str = "ws://127.0.0.1:8700"
    model: str = ""
    provider: str = "gpt"
    key_env: str = ""              # name of an environment variable, as an alternative
    host: str = ""                 # ssh destination for "launch"; empty means this machine
    commands: str = "basic"        # basic, all, or a comma-separated list
    coordinates: str = "pixel"
    execute: bool = False          # False is a dry run: proposals only
    history: bool = False
    max_edge: int = 1280
    reasoning_effort: str = ""
    allow_open: list[str] = field(default_factory=list)
    auto_resume_s: float = 2.0     # after you take over, carry on once you have been idle
                                   # this long; 0 waits for Resume

    @classmethod
    def load(cls, path: Path | None = None) -> "Settings":
        try:
            data = json.loads((path or settings_path()).read_text(encoding="utf-8"))
        except (OSError, ValueError):
            return cls()
        known = {f.name for f in dataclasses.fields(cls)}
        settings = cls(**{k: v for k, v in data.items() if k in known})
        settings.execute = False                     # never start armed
        if settings.source not in SOURCES:
            settings.source = "server"
        return settings

    def save(self, path: Path | None = None) -> None:
        path = path or settings_path()
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(dataclasses.asdict(self), indent=2), encoding="utf-8")
        except OSError:
            pass                                     # settings are a convenience only

    def to_options(self, api_key: str | None = None, *, check: bool = False) -> Options:
        """These settings as the Options the rest of the system reads."""
        src = self.source
        return Options(
            server=self.server.strip() if src == "server" else None,
            token=(api_key or None) if src == "server" else None,
            token_env=(self.key_env.strip() or None) if src == "server" and not api_key
            else None,
            provider=self.provider if src == "provider" else None,
            endpoint=self.endpoint.strip() if src == "endpoint" else None,
            model=self.model.strip() or None,
            key_env=self.key_env.strip() or None,
            api_key=(api_key or None) if src != "server" else None,
            host=(self.host.strip() or None) if src == "launch" else None,
            execute=self.execute, history=self.history,
            commands=self.commands.strip() or None, allow_open=tuple(self.allow_open),
            coordinates=self.coordinates, max_edge=int(self.max_edge),
            reasoning_effort=self.reasoning_effort.strip() or None, check=check)

    def problem(self, api_key: str | None = None) -> str | None:
        """Why these settings cannot start a session, in words for the user. None if fine."""
        if self.source == "server":
            if not self.server.strip().startswith(("ws://", "wss://")):
                return "Enter the StarLight server address, starting with ws:// or wss://."
        elif self.source == "endpoint":
            if not self.endpoint.strip().startswith(("http://", "https://")):
                return "Enter the server address, starting with http:// or https://."
            if not self.model.strip():
                return "Enter the model name the server serves."
        elif self.source == "provider":
            if self.provider != "claude" and not self.model.strip():
                return "Enter the model name."
            if self.provider != "claude" and not (api_key or self.key_env.strip()):
                return "Enter an API key, or the name of an environment variable that holds it."
        elif self.source == "launch" and not self.model.strip():
            return "Enter the model to serve (a hub id such as org/name, or a local path)."
        return None


class Session:
    def __init__(self, emit: Callable[[str, str], None], backend=None) -> None:
        """emit(kind, text) is called from the session thread. Kinds: log, mode, running
        ("1" or "0"), check, error.

        `backend`, if given, replaces how a session's parts are obtained: an async
        function (settings, api_key, check) returning (config, transport, stop, desktop,
        extras). The tests use it to run a session without a model server."""
        self._emit = emit
        self._backend = backend
        self._loop = asyncio.new_event_loop()
        self._thread = threading.Thread(target=self._loop.run_forever, name="starlight-session",
                                        daemon=True)
        self._thread.start()
        self._runtime = None
        self._instant = Instant()
        self._task: asyncio.Future | None = None
        self.busy = False                            # a session or a check is in progress
        self._active = False

    # ---- called from the UI thread ------------------------------------
    def start(self, settings: Settings, api_key: str | None = None) -> None:
        if not self._active:
            self._active = True
            self._task = asyncio.run_coroutine_threadsafe(self._run(settings, api_key), self._loop)

    def check(self, settings: Settings, api_key: str | None = None) -> None:
        asyncio.run_coroutine_threadsafe(self._check(settings, api_key), self._loop)

    def _call(self, name: str, *args) -> None:
        def run() -> None:
            if self._runtime is not None:
                getattr(self._runtime, name)(*args)
        self._loop.call_soon_threadsafe(run)

    def instruct(self, text: str, history: bool = False) -> None:
        self._call("instruct", text, history)

    def say(self, text: str, history: bool = False) -> None:
        """Whatever the user typed, wherever the session is: a new task when idle, a
        correction during a task, and when paused a correction that also resumes. The
        user never has to resume or restart by hand."""
        def run() -> None:
            runtime = self._runtime
            if runtime is None:
                return
            count = undo_request(text)
            idle = runtime.mode in (Mode.IDLE, Mode.PAUSED)
            lines = self._instant.match(text) if idle else None
            if count is not None:                   # "undo" or "undo 3": not a task
                runtime.undo(count)
            elif lines:                             # a command of the user's own: no model
                runtime.direct(lines)
            elif runtime.mode in (Mode.IDLE, Mode.CLOSED):
                runtime.instruct(text, history)
            elif runtime.mode is Mode.PAUSED:
                runtime.correct(text)
                runtime.resume()
            else:
                runtime.correct(text)
        self._loop.call_soon_threadsafe(run)

    def correct(self, text: str) -> None:
        self._call("correct", text)

    def stop(self) -> None:
        self._call("stop", "stop")

    def resume(self) -> None:
        self._call("resume")

    def approve(self) -> None:
        self._call("approve")

    def end(self) -> None:
        self._call("close")

    @property
    def running(self) -> bool:
        return self._active

    def shutdown(self, timeout_s: float = 5.0) -> None:
        """End any session, release input and stop the thread. Safe to call twice."""
        if not self._thread.is_alive():
            return
        self.end()
        if self._task is not None:
            try:
                self._task.result(timeout_s)
            except Exception:
                pass
        self._loop.call_soon_threadsafe(self._loop.stop)
        self._thread.join(timeout_s)

    # ---- on the session thread ----------------------------------------
    def _say(self, text) -> None:
        self._emit("log", str(text))

    async def _connect(self, settings: Settings, api_key, *, check: bool):
        """Returns (config, transport, stop, desktop or None, extras for Runtime). `stop`
        is an async function that shuts down whatever was started here."""
        async def nothing() -> None:
            return None

        if self._backend is not None:
            return await self._backend(settings, api_key, check)
        options = settings.to_options(api_key, check=check)
        if options.provider:
            from ..providers.hosted import get_provider
            get_provider(options.provider)           # a bad name fails before anything opens
        config = session_config(Config(), options)
        desktop = None if check else make_desktop(options.desktop, config, options.execute)
        config = with_targets(config, desktop)
        if options.server:
            return config, None, nothing, desktop, {"remote": options}
        try:
            config, transport, server = await connect(config, options, say=self._say)
        except BaseException:
            if desktop is not None:
                desktop.release_all()
            raise
        return config, transport, server.stop if server is not None else nothing, desktop, {}

    async def _check(self, settings: Settings, api_key) -> None:
        from ..check import probe
        from ..serve.plan import ServeError

        self.busy = True
        stop = None
        try:
            if settings.source == "server" and self._backend is None:
                self._emit("check", await self._check_server(settings, api_key))
                return
            config, transport, stop, _, _ = await self._connect(settings, api_key, check=True)
            result = await probe(config, transport)
            self._emit("check", "\n".join(result.lines()))
        except (ServeError, ValueError, RuntimeError, OSError) as error:
            self._emit("check", f"cannot check: {error}")
        finally:
            if stop is not None:
                await stop()
            self.busy = False

    async def _check_server(self, settings: Settings, token) -> str:
        """Can a session be opened on the StarLight server? Opens one and closes it."""
        from ..bootstrap import server_token
        from ..client.remote import open_session
        from ..core.clock import SystemClock
        try:
            token = server_token(settings.to_options(token, check=True))
            ws, _, _ = await open_session(settings.server.strip(), token, Config(),
                                          SystemClock().now())
        except (RuntimeError, ValueError) as error:
            return f"reached:     no\ndetail:      {error}"
        await ws.close()
        return "reached:     yes\nauthorized:  yes\nsession:     the server accepted a session"

    async def _run(self, settings: Settings, api_key) -> None:
        from ..runtime import Runtime
        from ..serve.plan import ServeError

        self.busy = True
        stop = runner = None
        try:
            config, transport, stop, desktop, extras = await self._connect(
                settings, api_key, check=False)

            def show(note) -> None:
                self._say(format_notice(note))
                runtime = self._runtime
                hint = pause_hint(note, runtime.error_detail if runtime else None)
                if hint:
                    self._say("           " + hint)
                self._emit("notice", json.dumps({
                    "kind": note.kind, "text": note.text, "hint": hint or "",
                    "reason": str(note.ids.get("reason", ""))}))
                self._emit("mode", runtime.mode.value if runtime else "")

            if "remote" in extras:
                runtime = remote_session(config, desktop, extras["remote"], on_notify=show)
                await runtime.connect()
                self._say(f"connected to the StarLight server at {settings.server}")
                self._runtime = runtime
            else:
                self._runtime = runtime = Runtime(config, desktop, transport, on_notify=show,
                                                  **extras)
            runner = asyncio.create_task(runtime.run())
            self._say("dry run: proposals only, no input is sent" if config.dry_run
                      else "LIVE: input is sent to this computer")
            self._say(f"commands: {', '.join(config.enabled_commands)}")
            if hasattr(desktop, "targets_note"):
                self._say(desktop.targets_note())
            self._emit("running", "1")
            self._emit("mode", Mode.IDLE.value)
            last = None
            while not runner.done():
                await asyncio.sleep(0.2)
                mode = runtime.mode.value
                if mode != last:
                    self._emit("mode", mode)
                    last = mode
                # You took over; once your hands are off again, carry on by itself.
                if (runtime.mode is Mode.PAUSED and runtime.pause_reason == "takeover"
                        and settings.auto_resume_s > 0):
                    idle = getattr(desktop, "user_idle_s", lambda: None)()
                    if idle is not None and idle >= settings.auto_resume_s:
                        runtime.resume()
            await runner
        except (ServeError, ValueError, RuntimeError, PermissionError, OSError) as error:
            self._emit("error", str(error))
        finally:
            if runner is not None and not runner.done():
                self._runtime.close()
                await asyncio.gather(runner, return_exceptions=True)
            self._runtime = None
            if stop is not None:
                await stop()
            self.busy = False
            self._active = False
            self._emit("running", "0")
            self._emit("mode", "")
