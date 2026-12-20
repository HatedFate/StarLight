"""The command line: `starlight` / `python -m starlight`.

    --simulate           the offline demo: simulated desktop, scripted model
    --check              one tiny request to the model; reports how far it got
    --desktop NAME       a live session on this computer (a dry run unless --execute)

This file only parses arguments and talks to the terminal. The work is in
bootstrap.py (config, desktop, model connection), check.py and runtime.py.
"""
from __future__ import annotations

import argparse
import asyncio
import json
import sys

from .bootstrap import DESKTOPS, connect, make_desktop, remote_session, session_config
from .core.config import Config
from .notices import format_notice, pause_hint
from .options import Options
from .core.records import Mode
from .runtime import Runtime


async def simulate(config: Config, tasks: list[str]) -> int:
    from .sim import simulated_session

    config, desktop, transport, model, extras = simulated_session(config)
    runtime = Runtime(config, desktop, transport, **extras,
                      on_notify=lambda note: print("  " + format_notice(note)))
    runner = asyncio.create_task(runtime.run())
    ok = True
    try:
        for task in tasks:
            print(f"task: {task}")
            runtime.instruct(task)
            settled = await runtime.wait_until(lambda: runtime.settled, timeout_s=15)
            mode = runtime.mode
            if not settled or mode is not Mode.IDLE:
                print(f"  not completed: mode={mode.value} "
                      f"reason={runtime.pause_reason}")
                ok = False
                break
        print(f"OS inputs sent: {len(desktop.inputs())}")
        print(json.dumps(runtime.metrics.summary(), indent=2))
        print(f"scripted model: requests={model.requests} aborted={model.aborted}")
    finally:
        runtime.close()
        await runner
        await model.shutdown()
    return 0 if ok else 1


async def check(config: Config, options: Options) -> int:
    from .check import probe

    config, transport, server = await connect(session_config(config, options), options)
    try:
        result = await probe(config, transport)
    finally:
        if server is not None:
            await server.stop()
    print("\n".join(result.lines()))
    return 0 if result.completed else 1


async def live(config: Config, options: Options) -> int:
    """A session on this computer, driven from the terminal."""
    config = session_config(config, options)
    desktop = make_desktop(options.desktop, config, options.execute)
    runtime = runner = server = None

    def show(note) -> None:
        print("  " + format_notice(note))
        hint = pause_hint(note, runtime.error_detail if runtime else None, console=True)
        if hint:
            print("             " + hint)

    try:
        if options.server:
            runtime = remote_session(config, desktop, options, on_notify=show)
            await runtime.connect()
            print(f"connected to the StarLight server at {options.server}")
        else:
            config, transport, server = await connect(config, options)
            runtime = Runtime(config, desktop, transport, on_notify=show)
        runner = asyncio.create_task(runtime.run())
        print("dry run: no input will be sent" if config.dry_run else "LIVE: input will be sent")
        print(f"commands: {', '.join(config.enabled_commands)}")
        print("Type a task. Other commands: recall <task> (use earlier screens), fix <text>, "
              "approve, stop, resume, quit.")
        while not runner.done():
            line = (await asyncio.to_thread(sys.stdin.readline)).strip()
            if line in ("quit", "exit", ""):
                break
            if line == "stop":
                runtime.stop("stop")
            elif line == "resume":
                runtime.resume()
            elif line == "approve":
                runtime.approve()
            elif line.startswith("fix "):
                runtime.correct(line[4:])
            elif line.startswith("recall "):
                runtime.instruct(line[7:], use_history=True)
            else:
                runtime.instruct(line, use_history=options.history)
    finally:
        if runner is not None:
            runtime.close()
            await runner
        else:
            desktop.release_all()
        if server is not None:
            await server.stop()
    return 0


def build_parser() -> argparse.ArgumentParser:
    from .serve.__main__ import add_serve_arguments

    parser = argparse.ArgumentParser(
        prog="starlight", epilog="Arguments after a bare -- are passed to vLLM or SGLang.")
    parser.add_argument("--simulate", action="store_true",
                        help="run offline against the simulated desktop and a scripted model")
    parser.add_argument("--config", help="path to a JSON config file")
    parser.add_argument("--task", action="append",
                        help='task text, repeatable (default: "Focus Search" then "Click Go")')
    parser.add_argument("--desktop", choices=DESKTOPS,
                        help="drive a real desktop; auto picks the adapter for this OS")
    parser.add_argument("--execute", action="store_true",
                        help="with --desktop: really send input (default is dry run)")
    parser.add_argument("--check", action="store_true",
                        help="send one tiny request to the model and report whether the "
                             "server was reached, accepted the key and streamed a reply")
    parser.add_argument("--commands",
                        help="commands the model may use: basic (click, wait, done), all "
                             "(pointer and keyboard), or a comma-separated list")
    parser.add_argument("--allow-open", action="append", metavar="TARGET",
                        help="an app or location the open command may launch (repeatable)")
    parser.add_argument("--coordinates", choices=["pixel", "norm1000"],
                        help="what the model answers in: image pixels, or a 0-1000 grid "
                             "(Qwen3-VL, Holo2, Gemini)")
    parser.add_argument("--max-edge", type=int, help="long edge of the image sent to the model")
    parser.add_argument("--reasoning-effort",
                        help="reasoning_effort for hosted APIs that accept it (e.g. none, low)")
    parser.add_argument("--history", action="store_true",
                        help="attach relevant earlier screens to every task")
    parser.add_argument("--model", help="model to serve with vLLM or SGLang (hub id or path), "
                                        "or the model name at --provider / --endpoint")
    parser.add_argument("--provider", help="hosted API instead of a server: gpt, claude, gemini")
    parser.add_argument("--endpoint", help="base URL of a server that is already running")
    parser.add_argument("--server", metavar="URL",
                        help="a StarLight server (ws://HOST:8700) that runs the session next "
                             "to the model; this computer only captures and acts")
    parser.add_argument("--token-env", help="environment variable holding the server's token")
    parser.add_argument("--key-env", "--api-key-env", dest="key_env",
                        help="environment variable that holds the API key")
    parser.add_argument("--key-file", help="file whose first word is the API key")
    parser.add_argument("--chat-path", help="with --endpoint: override /v1/chat/completions")
    add_serve_arguments(parser)
    return parser


def options_from_args(args, engine_args: list[str]) -> Options:
    return Options(
        provider=args.provider, endpoint=args.endpoint, model=args.model,
        chat_path=args.chat_path, key_env=args.key_env, key_file=args.key_file,
        server=args.server, token_env=args.token_env,
        host=args.host, engine=args.engine, port=args.port, ssh_port=args.ssh_port,
        identity=args.identity, remote_python=args.remote_python,
        allow_download=args.allow_download, ready_timeout=args.ready_timeout,
        log_file=args.log_file, engine_args=tuple(engine_args),
        desktop=args.desktop or "auto", execute=args.execute, history=args.history,
        commands=args.commands, allow_open=tuple(args.allow_open or ()),
        coordinates=args.coordinates, max_edge=args.max_edge,
        reasoning_effort=args.reasoning_effort, from_config_file=bool(args.config),
        check=args.check)


def main(argv: list[str] | None = None) -> int:
    from .serve.__main__ import split_extra
    from .serve.plan import ServeError

    own, engine_args = split_extra(sys.argv[1:] if argv is None else argv)
    args = build_parser().parse_args(own)
    config = Config.from_json(args.config) if args.config else Config()
    if args.check or args.desktop:
        options = options_from_args(args, engine_args)
        try:
            return asyncio.run(check(config, options) if args.check else live(config, options))
        except (ServeError, ValueError, RuntimeError, PermissionError) as error:
            print(f"cannot start: {error}", file=sys.stderr)
            return 2
    if not args.simulate:
        print("Use --simulate, --check, or --desktop with --server, --model, --endpoint or "
              "--provider.",
              file=sys.stderr)
        return 2
    return asyncio.run(simulate(config, args.task or ["Focus Search", "Click Go"]))
