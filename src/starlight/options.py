"""What a user chose for one run. The command line and the app both fill in an Options;
everything below them (bootstrap.py) reads only this, never argparse or widgets."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class Options:
    # where the model runs: a hosted provider, a running endpoint, or a server to launch
    provider: str | None = None
    endpoint: str | None = None
    model: str | None = None
    chat_path: str | None = None           # with endpoint: replaces /v1/chat/completions
    server: str | None = None              # a StarLight server (ws://...): the session's brain
                                           # runs there, next to the model
    token_env: str | None = None           # environment variable holding that server's token
    token: str | None = None               # or the token itself, held in memory only

    # the API key: an environment variable, a file, or a value held in memory only
    key_env: str | None = None
    key_file: str | None = None
    api_key: str | None = None

    # launching vLLM or SGLang
    host: str | None = None                # ssh destination; None is this machine
    engine: str = "auto"
    port: int = 8000
    ssh_port: int | None = None
    identity: str | None = None
    remote_python: str = "python3"
    allow_download: bool = False
    ready_timeout: float = 600.0
    log_file: str | None = None
    engine_args: tuple[str, ...] = ()      # passed to the engine unchanged

    # the session
    desktop: str = "auto"                  # auto, windows, macos or linux
    execute: bool = False                  # False is a dry run
    history: bool = False                  # attach earlier screens to every task
    commands: str | None = None            # basic, all, or a comma-separated list
    allow_open: tuple[str, ...] = ()
    coordinates: str | None = None         # pixel or norm1000
    max_edge: int | None = None
    reasoning_effort: str | None = None
    constrain: bool = True                 # vLLM/SGLang: make the server enforce the reply schema
    from_config_file: bool = False         # a config file was given: do not add live defaults
    check: bool = False                    # a connectivity check, not a session
