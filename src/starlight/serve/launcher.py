"""Start a vLLM or SGLang server, locally or on a remote machine over ssh, wait
until it answers, and stop it again.

Local is the default. Remote launch uses the system `ssh` client with key or
agent authentication (BatchMode, so it never prompts). The remote server binds
to 127.0.0.1 on that machine and is reached through an ssh tunnel, so it is not
exposed on the remote network.

Only the process started here is ever stopped.
"""
from __future__ import annotations

import asyncio
import json
import os
import shlex
import signal
import socket
import subprocess
import sys
import tempfile
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Callable

from . import probe as probe_module
from .plan import READY_PATHS, Plan, ServeError, build_command, preflight

_POSIX = os.name == "posix"


async def http_status(host: str, port: int, path: str = "/health",
                      timeout_s: float = 3.0) -> int | None:
    """Status code of a plain-HTTP GET, or None if nothing answered."""
    try:
        reader, writer = await asyncio.wait_for(asyncio.open_connection(host, port), timeout_s)
    except (OSError, asyncio.TimeoutError):
        return None
    try:
        writer.write(f"GET {path} HTTP/1.1\r\nHost: {host}:{port}\r\n"
                     f"Connection: close\r\n\r\n".encode("latin-1"))
        await writer.drain()
        parts = (await asyncio.wait_for(reader.readline(), timeout_s)).split()
        return int(parts[1]) if len(parts) >= 2 and parts[1].isdigit() else None
    except (OSError, asyncio.TimeoutError):
        return None
    finally:
        writer.close()


def free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def ssh_base(host: str, *, ssh_port: int | None = None, identity: str | None = None) -> list[str]:
    if not host or host.startswith("-") or any(c.isspace() for c in host):
        raise ServeError(f"invalid ssh destination {host!r}")
    argv = ["ssh", "-o", "BatchMode=yes"]
    if ssh_port:
        argv += ["-p", str(ssh_port)]
    if identity:
        argv += ["-i", identity]
    return argv


def ssh_probe_command(host: str, model: str, *, remote_python: str = "python3", **ssh) -> list[str]:
    """Runs probe.py on the remote machine; its source is fed on stdin."""
    return [*ssh_base(host, **ssh), host, shlex.join([remote_python, "-", model])]


def ssh_serve_command(host: str, remote_command: list[str], *, local_port: int,
                      remote_port: int, env: dict[str, str] | None = None, **ssh) -> list[str]:
    """ssh invocation that runs the server remotely and tunnels local_port to it.

    -tt gives the remote process a terminal, so closing ssh hangs it up.
    """
    prefix = ["env", *(f"{k}={v}" for k, v in (env or {}).items())] if env else []
    return [*ssh_base(host, **ssh), "-tt", "-o", "ExitOnForwardFailure=yes",
            "-L", f"127.0.0.1:{local_port}:127.0.0.1:{remote_port}",
            host, shlex.join([*prefix, *remote_command])]


async def probe_remote(host: str, model: str, *, remote_python: str = "python3",
                       timeout_s: float = 60.0, **ssh) -> dict:
    argv = ssh_probe_command(host, model, remote_python=remote_python, **ssh)
    source = Path(probe_module.__file__).read_bytes()
    try:
        proc = await asyncio.create_subprocess_exec(
            *argv, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
    except OSError as error:
        raise ServeError(f"could not run ssh: {error}") from None
    try:
        out, err = await asyncio.wait_for(proc.communicate(source), timeout_s)
    except asyncio.TimeoutError:
        proc.kill()
        raise ServeError(f"probing {host} timed out") from None
    if proc.returncode != 0:
        raise ServeError(f"probing {host} failed: {err.decode(errors='replace').strip()[-400:]}")
    try:
        return json.loads(out.decode().strip().splitlines()[-1])
    except (ValueError, IndexError):
        raise ServeError(f"probing {host} returned no result") from None


class Server:
    """A server process started by StarLight."""

    def __init__(self, process, base_url: str, log_path: str, log_file, description: str,
                 ready_paths: tuple[str, ...] = ("/health",)) -> None:
        self.ready_paths = tuple(ready_paths)
        self.process = process
        self.base_url = base_url
        self.log_path = log_path
        self.description = description
        self._log_file = log_file

    def log_tail(self, limit: int = 2000) -> str:
        with suppress(OSError):
            data = Path(self.log_path).read_bytes()
            return data[-limit:].decode(errors="replace")
        return ""

    async def wait_healthy(self, timeout_s: float, interval_s: float = 1.0) -> None:
        parts = self.base_url.rsplit(":", 1)
        host, port = parts[0].split("//", 1)[1], int(parts[1])
        deadline = asyncio.get_running_loop().time() + timeout_s
        while True:
            if self.process.returncode is not None:
                raise ServeError(f"{self.description} exited with code {self.process.returncode} "
                                 f"before it was ready. Log: {self.log_path}\n{self.log_tail()}")
            status = await http_status(host, port, self.ready_paths[0], timeout_s=10.0)
            if status == 200:
                return
            if status == 404 and len(self.ready_paths) > 1:
                self.ready_paths = self.ready_paths[1:]     # this version lacks it
                continue
            if asyncio.get_running_loop().time() >= deadline:
                raise ServeError(f"{self.description} was not ready after {timeout_s:.0f} s. "
                                 f"Log: {self.log_path}")
            await asyncio.sleep(interval_s)

    async def stop(self, grace_s: float = 10.0) -> None:
        proc = self.process
        if proc.returncode is None:
            with suppress(ProcessLookupError, OSError):
                if _POSIX:
                    os.killpg(proc.pid, signal.SIGTERM)      # the engine and its workers
                else:
                    proc.terminate()
            try:
                await asyncio.wait_for(proc.wait(), grace_s)
            except asyncio.TimeoutError:
                with suppress(ProcessLookupError, OSError):
                    if _POSIX:
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                await proc.wait()
        if self._log_file is not None:
            self._log_file.close()
            self._log_file = None


async def start_process(argv: list[str], *, base_url: str, description: str,
                        env: dict[str, str] | None = None, log_path: str | None = None,
                        ready_paths: tuple[str, ...] = ("/health",)) -> Server:
    """Start argv in its own process group with output going to a log file."""
    if log_path is None:
        handle, log_path = tempfile.mkstemp(prefix="starlight-serve-", suffix=".log")
        os.close(handle)
    log_file = open(log_path, "ab")
    options = ({"start_new_session": True} if _POSIX
               else {"creationflags": subprocess.CREATE_NEW_PROCESS_GROUP})
    try:
        process = await asyncio.create_subprocess_exec(
            *argv, stdin=subprocess.PIPE, stdout=log_file, stderr=subprocess.STDOUT,
            env=env, **options)
    except OSError as error:
        log_file.close()
        raise ServeError(f"could not start {argv[0]}: {error}") from None
    return Server(process, base_url, log_path, log_file, description, ready_paths)


@dataclass(frozen=True)
class Prepared:
    info: dict
    plan: Plan
    argv: list[str]
    env: dict[str, str] | None      # local process environment; None means inherit
    base_url: str
    description: str


async def prepare(model: str, *, engine: str = "auto", host: str | None = None,
                  port: int = 8000, ssh_port: int | None = None, identity: str | None = None,
                  remote_python: str = "python3", allow_download: bool = False,
                  extra: tuple[str, ...] | list[str] = ()) -> Prepared:
    """Run the preprocess check and work out exactly what would be started."""
    offline = {} if allow_download else {"HF_HUB_OFFLINE": "1"}
    if host is None:
        info = await asyncio.to_thread(probe_module.probe, model)
        plan = preflight(info, model, prefer=engine, allow_download=allow_download)
        if await http_status("127.0.0.1", port) is not None:
            raise ServeError(f"port {port} on this machine is already in use")
        argv = build_command(plan.engine, plan.model_arg, port=port, served_name=model,
                             extra=extra)
        return Prepared(info, plan, argv, {**os.environ, **offline},
                        f"http://127.0.0.1:{port}", f"{plan.engine} (local)")

    ssh = {"ssh_port": ssh_port, "identity": identity}
    info = await probe_remote(host, model, remote_python=remote_python, **ssh)
    plan = preflight(info, model, prefer=engine, allow_download=allow_download, where=host)
    remote = build_command(plan.engine, plan.model_arg, port=port, python=remote_python,
                           served_name=model, extra=extra)
    local_port = free_port()
    argv = ssh_serve_command(host, remote, local_port=local_port, remote_port=port,
                             env=offline, **ssh)
    return Prepared(info, plan, argv, None, f"http://127.0.0.1:{local_port}",
                    f"{plan.engine} on {host}")


async def launch(model: str, *, timeout_s: float = 600.0, log_path: str | None = None,
                 on_status: Callable[[str], None] = print, **options) -> Server:
    """Check, start and wait. Returns a healthy Server; the caller must stop() it."""
    prepared = await prepare(model, **options)
    on_status(f"engine: {prepared.plan.engine} ({prepared.plan.reason})")
    for note in prepared.plan.notes:
        on_status(f"note: {note}")
    server = await start_process(prepared.argv, base_url=prepared.base_url,
                                 description=prepared.description, env=prepared.env,
                                 log_path=log_path,
                                 ready_paths=READY_PATHS.get(prepared.plan.engine, ("/health",)))
    on_status(f"starting {prepared.description}; log: {server.log_path}")
    try:
        await server.wait_healthy(timeout_s)
    except BaseException:
        await server.stop()
        raise
    on_status(f"ready at {server.base_url}")
    return server


def describe(prepared: Prepared) -> str:
    info, plan = prepared.info, prepared.plan
    engines = ", ".join(f"{name} {version}" if version else f"{name} not installed"
                        for name, version in info["engines"].items())
    model = info["model"]
    lines = [f"platform:  {info['platform']} (python {info['python']})",
             f"engines:   {engines}",
             f"model:     {model['path'] + ' (' + model['source'] + ')' if model else 'not installed'}",
             f"gpus:      {'; '.join(info['gpus']) or 'none detected'}",
             f"engine:    {plan.engine} ({plan.reason})",
             f"endpoint:  {prepared.base_url}",
             f"command:   {shlex.join(prepared.argv) if sys.platform != 'win32' else subprocess.list2cmdline(prepared.argv)}"]
    return "\n".join(lines + [f"note:      {note}" for note in plan.notes])
