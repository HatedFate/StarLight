"""Serve a model with vLLM or SGLang.

    python -m starlight.serve --model org/name                 # local, engine chosen automatically
    python -m starlight.serve --model org/name --host me@gpu1  # start it on a remote machine
    python -m starlight.serve --model org/name --plan          # only show what would run
    python -m starlight.serve --model org/name -- --quantization awq   # options for the engine
"""
from __future__ import annotations

import argparse
import asyncio
import sys

from .launcher import describe, launch, prepare
from .plan import ServeError
from .probe import ENGINES


def add_serve_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--engine", choices=["auto", *ENGINES], default="auto",
                        help="serving engine (default: chosen from what is installed)")
    parser.add_argument("--host", help="ssh destination to launch on (default: this machine)")
    parser.add_argument("--port", type=int, default=8000, help="server port (default 8000)")
    parser.add_argument("--ssh-port", type=int, help="ssh port of --host")
    parser.add_argument("--identity", help="ssh private key file for --host")
    parser.add_argument("--remote-python", default="python3",
                        help="python on --host that has the engine installed")
    parser.add_argument("--allow-download", action="store_true",
                        help="let the engine download a model that is not installed")
    parser.add_argument("--ready-timeout", type=float, default=600.0,
                        help="seconds to wait for the server to become ready")
    parser.add_argument("--log-file", help="where the server's output goes")


def serve_options(args, extra: list[str]) -> dict:
    return {"engine": args.engine, "host": args.host, "port": args.port,
            "ssh_port": args.ssh_port, "identity": args.identity,
            "remote_python": args.remote_python, "allow_download": args.allow_download,
            "extra": tuple(extra)}


def split_extra(argv: list[str]) -> tuple[list[str], list[str]]:
    """Everything after a bare -- goes to the engine untouched."""
    if "--" in argv:
        cut = argv.index("--")
        return argv[:cut], argv[cut + 1:]
    return argv, []


async def run(args, extra: list[str]) -> int:
    options = serve_options(args, extra)
    if args.plan:
        print(describe(await prepare(args.model, **options)))
        return 0
    server = await launch(args.model, timeout_s=args.ready_timeout,
                          log_path=args.log_file, **options)
    print("Press Ctrl+C to stop the server.")
    try:
        code = await server.process.wait()
        print(f"server exited with code {code}; log: {server.log_path}", file=sys.stderr)
        return 1
    finally:
        await server.stop()


def main(argv: list[str] | None = None) -> int:
    own, extra = split_extra(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(prog="python -m starlight.serve", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, help="hub id (org/name) or local path")
    parser.add_argument("--plan", action="store_true",
                        help="run the checks and print the command without starting anything")
    add_serve_arguments(parser)
    args = parser.parse_args(own)
    try:
        return asyncio.run(run(args, extra))
    except ServeError as error:
        print(f"cannot serve: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
