"""Decide which engine serves the model and build its command line.

Pure functions: nothing here starts a process or touches the network.
"""
from __future__ import annotations

import sys
from dataclasses import dataclass, field

from .probe import ENGINES


class ServeError(Exception):
    """The model cannot be served as asked. The message says what to do about it."""


# Readiness endpoints, best first. A 404 means this version lacks it: try the next.
READY_PATHS = {"vllm": ("/health_generate", "/health"), "sglang": ("/ready", "/health")}

INSTALL_HINT = {"vllm": "pip install vllm", "sglang": 'pip install "sglang[all]"'}


@dataclass(frozen=True)
class Plan:
    engine: str
    reason: str
    model_arg: str                 # what the engine is told to load
    notes: tuple[str, ...] = field(default=())


def choose_engine(installed: dict, prefer: str = "auto") -> tuple[str, str]:
    """Pick vLLM or SGLang.

    1. An explicit choice wins, and fails if that engine is not installed.
    2. If only one is installed, use it.
    3. If both are installed, use vLLM: its scheduler and KV-cache managers cover
       plain transformers and hybrid (state-space) models alike, which is what
       StarLight's design relies on.
    """
    available = [name for name in ENGINES if installed.get(name)]
    if prefer != "auto":
        if prefer not in ENGINES:
            raise ServeError(f"unknown engine {prefer!r}; choose from {', '.join(ENGINES)}")
        if prefer not in available:
            raise ServeError(f"{prefer} was requested but is not installed "
                             f"({INSTALL_HINT[prefer]})")
        return prefer, "requested"
    if not available:
        raise ServeError("neither vLLM nor SGLang is installed")
    if len(available) == 1:
        return available[0], "the only engine installed"
    return "vllm", "both installed; vLLM is the default"


def build_command(engine: str, model: str, *, port: int, host: str = "127.0.0.1",
                  python: str | None = None, served_name: str | None = None,
                  extra: tuple[str, ...] | list[str] = ()) -> list[str]:
    """Command that starts the engine's OpenAI-compatible server.

    `extra` is passed through untouched; it is where engine options such as
    quantization, speculative decoding or GPU memory limits go.
    """
    python = python or sys.executable
    name = served_name or model
    if engine == "vllm":
        # `vllm serve MODEL`, run through the chosen interpreter. The older
        # `-m vllm.entrypoints.openai.api_server` form is deprecated (removed in v0.37).
        head = [python, "-m", "vllm.entrypoints.cli.main", "serve", model]
    elif engine == "sglang":
        head = [python, "-m", "sglang.launch_server", "--model-path", model]
    else:
        raise ServeError(f"unknown engine {engine!r}")
    return [*head, "--host", host, "--port", str(port), "--served-model-name", name, *extra]


def preflight(info: dict, model: str, *, prefer: str = "auto", allow_download: bool = False,
              where: str = "this machine") -> Plan:
    """Turn a probe result into a plan, or explain why the model cannot be served."""
    try:
        engine, reason = choose_engine(info["engines"], prefer)
    except ServeError as error:
        hint = ""
        if not any(info["engines"].values()):
            hint = (f". Install one on {where}: {INSTALL_HINT['vllm']}  or  "
                    f"{INSTALL_HINT['sglang']}")
            if info.get("platform") == "win32":
                hint += (". Neither is published for native Windows: use WSL2, "
                         "or serve on a Linux machine with --host")
        raise ServeError(f"{error} on {where}{hint}") from None

    notes = []
    found = info.get("model")
    if found is None:
        if not allow_download:
            raise ServeError(
                f"model {model!r} is not installed on {where} (looked for a local path and in "
                f"{', '.join(info.get('searched', []))}). Download it there first, or pass "
                f"--allow-download to let {engine} fetch it")
        notes.append(f"model is not installed; {engine} will download it")
        model_arg = model
    else:
        # A hub id stays a hub id so the engine resolves it through its own cache.
        model_arg = model if found["source"] == "hf_cache" else found["path"]
    if not info.get("gpus"):
        notes.append("no NVIDIA GPU was detected; the engine may refuse to start or be very slow")
    return Plan(engine, reason, model_arg, tuple(notes))
