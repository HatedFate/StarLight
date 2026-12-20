"""Entry point: python -m starlight --simulate"""
from __future__ import annotations

import argparse
import asyncio
import dataclasses
import json
import sys

from .clock import SystemClock
from .config import Config
from .capture.memory import HashingEmbedder
from .records import Mode
from .runtime import Runtime
from .sim import OraclePolicy, SimulatedDesktop, focus_completion_check, make_local_transport


async def simulate(config: Config, tasks: list[str]) -> int:
    config = dataclasses.replace(config, dry_run=False)   # the simulated desktop is safe to drive
    transport, engine = make_local_transport(OraclePolicy(), config.model)

    def show(note) -> None:
        detail = " ".join(f"{k}={v}" for k, v in note.ids.items()
                          if k in ("status", "reason", "frame_id", "revision"))
        print(f"  {note.kind:<10} {detail} {note.text}".rstrip())

    clock = SystemClock()
    desktop = SimulatedDesktop(clock)
    runtime = Runtime(config, desktop, transport, clock=clock, embedder=HashingEmbedder(),
                      completion_check=focus_completion_check, on_notify=show)
    runner = asyncio.create_task(runtime.run())
    ok = True
    try:
        for task in tasks:
            print(f"task: {task}")
            runtime.instruct(task)
            settled = await runtime.wait_until(
                lambda: runtime.controller.mode in (Mode.IDLE, Mode.PAUSED)
                and not runtime._normal, timeout_s=15)
            mode = runtime.controller.mode
            if not settled or mode is not Mode.IDLE:
                print(f"  not completed: mode={mode.value} "
                      f"reason={runtime.controller.pause_reason}")
                ok = False
                break
        print(f"OS inputs sent: {len(desktop.clicks())}")
        print(json.dumps(runtime.metrics.summary(), indent=2))
        sched = engine.core.scheduler.stats
        print(f"engine: steps={engine.core.steps} prompt_tokens={sched['prompt_tokens']} "
              f"cached_tokens={sched['cached_tokens']} preemptions={sched['preemptions']}")
    finally:
        runtime.close()
        await runner
        await engine.shutdown()
    return 0 if ok else 1


async def connect(config: Config, args, extra: list[str]):
    """Pick where the model runs. Returns (config, transport, server or None).

    --provider NAME   a hosted API (gpt, claude, gemini) with the user's key
    --endpoint URL    a server that is already running
    otherwise         launch vLLM or SGLang: on this machine, or on --host
    """
    from .providers.http import HttpTransport

    if args.provider:
        from .providers.hosted import make_transport
        transport, provider = make_transport(args.provider, key_env=args.key_env,
                                             key_file=args.key_file)
        model = args.model or provider.default_model
        if not model:
            raise ValueError(f"--provider {provider.name} needs --model")
        print(f"model: {model} at {provider.name}. Screenshots of this desktop are sent there.")
        return dataclasses.replace(config, model=model), transport, None
    if args.endpoint:
        transport = HttpTransport.from_env(args.endpoint, args.key_env, chat_path=args.chat_path)
        model = args.model or config.model
        return dataclasses.replace(config, model=model), transport, None
    if not args.model:
        raise ValueError("give --model to launch a server, or --endpoint, or --provider")
    from .serve import launch
    from .serve.__main__ import serve_options
    server = await launch(args.model, timeout_s=args.ready_timeout, log_path=args.log_file,
                          **serve_options(args, extra))
    return dataclasses.replace(config, model=args.model), HttpTransport(server.base_url), server


async def live(config: Config, args, extra: list[str]) -> int:
    """Drive a real desktop with a real model. NOT TESTED; see docs/TESTING.md."""
    if args.desktop != "windows":
        print("Only the Windows adapter exists so far.", file=sys.stderr)
        return 2
    from .act.adapters.windows import WindowsDesktop

    config, transport, server = await connect(config, args, extra)
    config = dataclasses.replace(config, dry_run=not args.execute)

    def show(note) -> None:
        detail = " ".join(f"{k}={v}" for k, v in note.ids.items()
                          if k in ("status", "reason", "frame_id", "revision"))
        print(f"  {note.kind:<10} {detail} {note.text}".rstrip())

    runner = None
    try:
        runtime = Runtime(config, WindowsDesktop(), transport, on_notify=show)
        runner = asyncio.create_task(runtime.run())
        print("dry run: no input will be sent" if config.dry_run else "LIVE: input will be sent")
        print("Type a task. Other commands: fix <text>, stop, resume, quit.")
        while not runner.done():
            line = (await asyncio.to_thread(sys.stdin.readline)).strip()
            if line in ("quit", "exit", ""):
                break
            if line == "stop":
                runtime.stop("takeover")
            elif line == "resume":
                runtime.resume()
            elif line.startswith("fix "):
                runtime.correct(line[4:])
            else:
                runtime.instruct(line)
    finally:
        if runner is not None:
            runtime.close()
            await runner
        if server is not None:
            await server.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    from .serve.__main__ import add_serve_arguments, split_extra
    from .serve.plan import ServeError

    own, extra = split_extra(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="starlight", epilog="Arguments after a bare -- are passed to vLLM or SGLang.")
    parser.add_argument("--simulate", action="store_true",
                        help="run against the simulated desktop and the built-in simulator engine")
    parser.add_argument("--config", help="path to a JSON config file")
    parser.add_argument("--task", action="append",
                        help='task text, repeatable (default: "Focus Search" then "Click Go")')
    parser.add_argument("--desktop", choices=["windows"], help="drive a real desktop (untested)")
    parser.add_argument("--execute", action="store_true",
                        help="with --desktop: really send input (default is dry run)")
    parser.add_argument("--model", help="model to serve with vLLM or SGLang (hub id or path), "
                                        "or the model name at --provider / --endpoint")
    parser.add_argument("--provider", help="hosted API instead of a server: gpt, claude, gemini")
    parser.add_argument("--endpoint", help="base URL of a server that is already running")
    parser.add_argument("--key-env", "--api-key-env", dest="key_env",
                        help="environment variable that holds the API key")
    parser.add_argument("--key-file", help="file whose first word is the API key")
    parser.add_argument("--chat-path", help="with --endpoint: override /v1/chat/completions")
    add_serve_arguments(parser)
    args = parser.parse_args(own)
    config = Config.from_json(args.config) if args.config else Config()
    if args.desktop:
        try:
            return asyncio.run(live(config, args, extra))
        except (ServeError, ValueError, RuntimeError) as error:
            print(f"cannot start: {error}", file=sys.stderr)
            return 2
    if not args.simulate:
        print("Use --simulate, or --desktop with --model, --endpoint or --provider.",
              file=sys.stderr)
        return 2
    return asyncio.run(simulate(config, args.task or ["Focus Search", "Click Go"]))


if __name__ == "__main__":
    sys.exit(main())
