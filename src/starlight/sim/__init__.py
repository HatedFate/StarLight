"""The offline simulator: a fake desktop and a scripted model behind the real wire
format. It validates control flow only, not model quality or speed."""
from __future__ import annotations

from .desktop import SimElement, SimulatedDesktop
from .model import APIError, ChatContext, HttpServer, ScriptedModel
from .policies import OraclePolicy, ScriptedPolicy, focus_completion_check

__all__ = ["APIError", "ChatContext", "HttpServer", "OraclePolicy", "ScriptedModel",
           "ScriptedPolicy", "SimElement", "SimulatedDesktop", "focus_completion_check",
           "make_local_transport", "simulated_session"]


def make_local_transport(policy, model_name: str = "local-sim-vlm", *,
                         char_delay_s: float = 0.0):
    """A scripted model and an in-process transport to it (no sockets).
    Returns (transport, model)."""
    from ..providers.model import InProcessTransport

    model = ScriptedModel(policy, model_name, char_delay_s=char_delay_s)
    return InProcessTransport(model), model


def simulated_session(config=None):
    """Everything an offline session needs. Returns (config, desktop, transport, model,
    extras): pass `extras` to Runtime as keyword arguments. The simulated desktop is
    safe to drive, so this is never a dry run."""
    import dataclasses

    from ..capture.memory import HashingEmbedder
    from ..core.clock import SystemClock
    from ..core.config import Config

    config = dataclasses.replace(config or Config(), dry_run=False, detect_takeover=False)
    transport, model = make_local_transport(OraclePolicy(), config.model)
    clock = SystemClock()
    extras = {"clock": clock, "embedder": HashingEmbedder(),
              "completion_check": focus_completion_check}
    return config, SimulatedDesktop(clock), transport, model, extras
