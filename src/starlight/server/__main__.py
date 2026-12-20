"""`starlight-server`: run next to the model and hold desktop sessions.

    starlight-server --endpoint http://127.0.0.1:8000 --model qwen-vl --coordinates norm1000
    starlight-server --simulate          # a scripted model, for trying the connection

It listens on 127.0.0.1:8700 by default. Reach it from the PC through an SSH tunnel:

    ssh -N -L 8700:127.0.0.1:8700 you@node
    starlight --desktop auto --server ws://127.0.0.1:8700 --token-env STARLIGHT_TOKEN
"""
from __future__ import annotations

import argparse
import asyncio
import os
import sys

from ..core.config import Config
from .app import Server


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="starlight-server", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1",
                        help="address to listen on (default 127.0.0.1: reach it by SSH tunnel)")
    parser.add_argument("--port", type=int, default=8700)
    parser.add_argument("--token-env", help="environment variable holding the token clients "
                                            "must present (recommended)")
    parser.add_argument("--endpoint", default="http://127.0.0.1:8000",
                        help="the model server (vLLM or SGLang), normally on this machine")
    parser.add_argument("--model", help="the model name that server serves")
    parser.add_argument("--key-env", help="environment variable holding the model server's key")
    parser.add_argument("--coordinates", choices=["pixel", "norm1000"], default="pixel",
                        help="what the model answers in")
    parser.add_argument("--context-window", type=int, default=32768,
                        help="the model's context length in tokens (default 32768)")
    parser.add_argument("--keep-frames", type=int, default=3,
                        help="recent frames carried over when the conversation starts afresh")
    parser.add_argument("--reasoning-effort")
    parser.add_argument("--settle-ms", type=float, default=400.0,
                        help="how long the PC waits for the screen to stop changing")
    parser.add_argument("--simulate", action="store_true",
                        help="use a scripted model instead of a model server")
    return parser


async def serve(args) -> int:
    token = None
    if args.token_env:
        token = os.environ.get(args.token_env)
        if not token:
            print(f"environment variable {args.token_env} is not set", file=sys.stderr)
            return 2
    elif args.host not in ("127.0.0.1", "localhost", "::1"):
        print("refusing to listen beyond this machine without --token-env", file=sys.stderr)
        return 2

    extras: dict = {}
    if args.simulate:
        from ..providers.model import InProcessTransport
        from ..sim import OraclePolicy, ScriptedModel, focus_completion_check
        model = ScriptedModel(OraclePolicy())
        config = Config(model=model.model_name, context_window=args.context_window)
        make_transport = lambda: InProcessTransport(model)        # noqa: E731
        extras["completion_check"] = focus_completion_check
        where = "a scripted model"
    else:
        if not args.model:
            print("give --model (the name the model server serves), or --simulate",
                  file=sys.stderr)
            return 2
        from ..providers.http import HttpTransport
        config = Config(model=args.model, context_window=args.context_window,
                        coordinate_space=args.coordinates, parser_lenient=True,
                        max_inference_retries=2,
                        retrieval_without_embeddings=True,
                        conversation_keep_frames=args.keep_frames,
                        reasoning_effort=args.reasoning_effort)
        make_transport = lambda: HttpTransport.from_env(args.endpoint, args.key_env)  # noqa: E731
        make_transport()                             # fail now on a bad address or missing key
        where = f"{args.model} at {args.endpoint}"

    server = Server(config, make_transport, host=args.host, port=args.port, token=token,
                    settle_ms=args.settle_ms, **extras)
    await server.start()
    print(f"StarLight server on {args.host}:{server.port}, model: {where}", flush=True)
    print("no token set: anyone who can reach this port can start a session"
          if token is None else "clients must present the token", flush=True)
    try:
        await asyncio.Event().wait()
    finally:
        await server.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        return asyncio.run(serve(args))
    except (RuntimeError, ValueError) as error:
        print(f"cannot start: {error}", file=sys.stderr)
        return 2
    except KeyboardInterrupt:
        return 0


if __name__ == "__main__":
    sys.exit(main())
