"""Hosted model providers (GPT, Claude, Gemini) selected by name, with the
user's own API key.

Keys come from an environment variable or a key file. They are never read from
the JSON config, never logged and never put in an error message.

GPT and Gemini are reached through their OpenAI-format chat endpoints with the
standard-library HTTP transport. Claude goes through the official `anthropic`
SDK (see claude.py).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import AsyncIterator, Mapping

from .http import HttpTransport
from .model import Transport


@dataclass(frozen=True)
class Provider:
    name: str
    key_env: str
    base_url: str | None = None            # None: not an OpenAI-format endpoint
    chat_path: str | None = None
    default_model: str | None = None
    max_tokens_field: str = "max_tokens"
    drop_fields: tuple[str, ...] = ()
    # Hosted reasoning models spend output tokens on thinking before the answer, so the
    # agent's small command budget (96 tokens) is raised to at least this much. The
    # command parser still rejects any reply longer than its own byte limit.
    min_max_tokens: int = 2048


PROVIDERS = {
    "openai": Provider("openai", "OPENAI_API_KEY", "https://api.openai.com",
                       "/v1/chat/completions", max_tokens_field="max_completion_tokens",
                       drop_fields=("temperature",)),
    "gemini": Provider("gemini", "GEMINI_API_KEY", "https://generativelanguage.googleapis.com",
                       "/v1beta/openai/chat/completions"),
    "claude": Provider("claude", "ANTHROPIC_API_KEY", default_model="claude-opus-5-5",
                       min_max_tokens=4096),
}
ALIASES = {"gpt": "openai", "chatgpt": "openai", "anthropic": "claude", "google": "gemini"}


def get_provider(name: str) -> Provider:
    key = ALIASES.get(name.lower(), name.lower())
    if key not in PROVIDERS:
        raise ValueError(f"unknown provider {name!r}; choose from {', '.join(PROVIDERS)}")
    return PROVIDERS[key]


def resolve_key(provider: Provider, *, key_env: str | None = None, key_file: str | None = None,
                environ: Mapping[str, str] | None = None) -> str | None:
    """The user's key from --key-file, else from the environment. None if neither is set."""
    if key_file:
        lines = Path(key_file).read_text(encoding="utf-8").split()
        if not lines:
            raise ValueError(f"key file {key_file} is empty")
        return lines[0]
    env = os.environ if environ is None else environ
    name = key_env or provider.key_env
    value = env.get(name)
    if key_env and not value:
        raise ValueError(f"environment variable {key_env} is not set")
    return value or None


def adapt_payload(payload: dict, provider: Provider) -> dict:
    """Rename or drop the few request fields a provider treats differently."""
    out = {k: v for k, v in payload.items() if k not in provider.drop_fields}
    limit = max(int(out.pop("max_tokens", 0)), provider.min_max_tokens)
    out[provider.max_tokens_field] = limit
    return out


class AdaptedTransport:
    """Wraps a transport and reshapes each payload for one provider."""

    def __init__(self, inner: Transport, provider: Provider) -> None:
        self.inner = inner
        self.provider = provider

    def post_stream(self, path: str, payload: dict, request_id: str) -> AsyncIterator[bytes]:
        return self.inner.post_stream(path, adapt_payload(payload, self.provider), request_id)


def make_transport(name: str, *, key_env: str | None = None, key_file: str | None = None,
                   api_key: str | None = None) -> tuple[Transport, Provider]:
    """api_key, if given, is used as is (the app's key field); it is held in memory only."""
    provider = get_provider(name)
    key = api_key or resolve_key(provider, key_env=key_env, key_file=key_file)
    if provider.name == "claude":
        from .claude import AnthropicTransport
        return AnthropicTransport(api_key=key, min_max_tokens=provider.min_max_tokens), provider
    if not key:
        raise ValueError(f"no API key for {provider.name}: set {provider.key_env} "
                         f"or pass --key-env / --key-file")
    inner = HttpTransport(provider.base_url, api_key=key, chat_path=provider.chat_path)
    return AdaptedTransport(inner, provider), provider
