"""Turns Options into the three things a session needs: a Config, a desktop adapter and
a transport to the model. Shared by the command line (cli.py) and the app (app/)."""
from __future__ import annotations

import dataclasses
import sys
from typing import Callable

from .core.config import Config
from .options import Options

BASIC_COMMANDS = ("click", "wait", "done")
POINTER_AND_KEYS = ("move", "click", "double", "drag", "scroll", "type", "press", "hold",
                    "release", "wait", "done")
COMMAND_SETS = {"basic": BASIC_COMMANDS, "all": POINTER_AND_KEYS}
DESKTOPS = ("auto", "windows", "macos", "linux")


def session_config(config: Config, options: Options) -> Config:
    """The user's choices on top of a Config."""
    changes: dict = {"dry_run": not options.execute}
    if not options.from_config_file:       # live defaults; a config file decides for itself
        changes.update(parser_lenient=True, settle_max_ms=400.0,
                       retrieval_without_embeddings=True, max_inference_retries=2)
    if options.commands:
        changes["enabled_commands"] = COMMAND_SETS.get(
            options.commands, tuple(n.strip() for n in options.commands.split(",") if n.strip()))
    if options.allow_open:
        changes["open_allowlist"] = tuple(options.allow_open)
        base = changes.get("enabled_commands", config.enabled_commands)
        if "open" not in base:
            changes["enabled_commands"] = (*base, "open")
    for value, field in ((options.coordinates, "coordinate_space"),
                         (options.max_edge, "model_max_edge"),
                         (options.reasoning_effort, "reasoning_effort")):
        if value is not None:
            changes[field] = value
    return dataclasses.replace(config, **changes)


def with_targets(config: Config, desktop) -> Config:
    """Turn on the target list for a desktop that can find controls and text on screen,
    and let the model act on a listed target by its number."""
    if desktop is None or not hasattr(desktop, "targets"):
        return config
    enabled = config.enabled_commands
    if "press_element" not in enabled:
        enabled = (*enabled, "press_element")
    return dataclasses.replace(config, targets=True, enabled_commands=enabled)


def make_desktop(name: str, config: Config, execute: bool):
    """The adapter for this OS. Imported only here, so no OS code loads until asked for."""
    if name == "auto":
        name = {"win32": "windows", "darwin": "macos"}.get(sys.platform, "linux")
    if name == "windows":
        from .act.adapters.windows import WindowsDesktop
        desktop = WindowsDesktop(config.model_max_edge)
    elif name == "macos":
        from .act.adapters.macos import MacDesktop
        desktop = MacDesktop(config.model_max_edge, need_input=execute, ask_permission=True)
    elif name == "linux":
        from .act.adapters.linux import LinuxDesktop
        desktop = LinuxDesktop(config.model_max_edge)
    else:
        desktop = None
    if desktop is not None:
        desktop.smooth = config.smooth_input
        return desktop
    raise ValueError(f"unknown desktop {name!r}; choose from {', '.join(DESKTOPS)}")


def server_token(options: Options) -> str | None:
    """The token for a StarLight server: given directly, or read from the environment."""
    import os
    if options.token:
        return options.token
    if options.token_env:
        value = os.environ.get(options.token_env)
        if not value:
            raise ValueError(f"environment variable {options.token_env} is not set")
        return value
    return None


def remote_session(config: Config, desktop, options: Options, on_notify=None):
    """A session whose brain runs on a StarLight server (see docs/STATEFUL_DESIGN.md)."""
    from .client.remote import RemoteSession
    return RemoteSession(config, desktop, options.server, token=server_token(options),
                         on_notify=on_notify)


async def connect(config: Config, options: Options, say: Callable[[str], None] = print):
    """Pick where the model runs. Returns (config, transport, server or None).

    provider    a hosted API (gpt, claude, gemini) with the user's key
    endpoint    a server that is already running
    otherwise   launch vLLM or SGLang: on this machine, or on `host`

    A returned server was started here and the caller must stop() it.
    """
    from .providers.http import HttpTransport

    if options.provider:
        from .providers.hosted import make_transport
        transport, provider = make_transport(options.provider, key_env=options.key_env,
                                             key_file=options.key_file, api_key=options.api_key)
        model = options.model or provider.default_model
        if not model:
            raise ValueError(f"provider {provider.name} needs a model name")
        say(f"model: {model} at {provider.name}."
            + ("" if options.check else " Screenshots of this desktop are sent there."))
        return dataclasses.replace(config, model=model), transport, None
    if options.endpoint:
        if options.api_key:
            transport = HttpTransport(options.endpoint, api_key=options.api_key,
                                      chat_path=options.chat_path)
        else:
            transport = HttpTransport.from_env(options.endpoint, options.key_env,
                                               chat_path=options.chat_path)
        return dataclasses.replace(config, model=options.model or config.model,
                                   constrain_output=options.constrain), transport, None
    if not options.model:
        raise ValueError("give a model to launch a server, or an endpoint, or a provider")
    from .serve import launch
    server = await launch(
        options.model, timeout_s=options.ready_timeout, log_path=options.log_file,
        on_status=say, engine=options.engine, host=options.host, port=options.port,
        ssh_port=options.ssh_port, identity=options.identity,
        remote_python=options.remote_python, allow_download=options.allow_download,
        extra=tuple(options.engine_args))
    return (dataclasses.replace(config, model=options.model, constrain_output=options.constrain),
            HttpTransport(server.base_url), server)
