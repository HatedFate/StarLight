"""Serving with real vLLM or SGLang instead of the built-in simulator engine.

    probe      what is installed here (or on a remote machine): engines, model, GPUs
    plan       choose the engine and build its command line
    launcher   start locally or over ssh, wait for /health, stop
"""
from .launcher import Prepared, Server, describe, launch, prepare
from .plan import Plan, ServeError, build_command, choose_engine, preflight
from .probe import find_model      # the probe module itself: starlight.serve.probe

__all__ = ["Plan", "Prepared", "ServeError", "Server", "build_command", "choose_engine",
           "describe", "find_model", "launch", "prepare", "preflight"]
