"""Preprocess check: what can this machine serve?

Reports which serving engines (vLLM, SGLang) are installed, whether the model
is installed, and which GPUs are visible. Nothing here downloads anything.

This file is deliberately self-contained and standard-library only: for a
remote server its source is piped to `python3 -` over ssh, so the same code
answers for the local machine and for a remote one.
"""
from __future__ import annotations

import glob
import importlib.util
import json
import os
import shutil
import subprocess
import sys

ENGINES = ("vllm", "sglang")
WEIGHTS = ("*.safetensors", "*.bin", "*.gguf", "*.pt", "*.pth")


def hub_dirs(environ=None):
    """Hugging Face cache folders, in the order the hub library checks them."""
    env = os.environ if environ is None else environ
    dirs = [env[name] for name in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE") if env.get(name)]
    if env.get("HF_HOME"):
        dirs.append(os.path.join(env["HF_HOME"], "hub"))
    dirs.append(os.path.join(os.path.expanduser("~"), ".cache", "huggingface", "hub"))
    return dirs


def _complete(folder):
    """A usable model folder has a config and at least one weight file that resolves
    (a cache entry whose download was interrupted has links to missing blobs)."""
    if not os.path.isfile(os.path.join(folder, "config.json")):
        return False
    return any(os.path.exists(path) for pattern in WEIGHTS
               for path in glob.glob(os.path.join(folder, pattern)))


def find_model(model, environ=None):
    """Returns {"path", "source"} if the model is installed, else None.

    `model` is a local file, a local folder, or a hub id such as org/name.
    """
    path = os.path.abspath(os.path.expanduser(model))
    if os.path.isfile(path):
        return {"path": path, "source": "file"}
    if os.path.isdir(path):
        return {"path": path, "source": "directory"} if _complete(path) else None
    if model.startswith((".", "/", "~")) or "\\" in model or model.count("/") > 1:
        return None                                  # a path that does not exist
    repo = "models--" + model.replace("/", "--")
    for hub in hub_dirs(environ):
        snapshots = os.path.join(hub, repo, "snapshots")
        if not os.path.isdir(snapshots):
            continue
        folders = sorted((os.path.join(snapshots, name) for name in os.listdir(snapshots)),
                         key=os.path.getmtime, reverse=True)
        for folder in folders:
            if _complete(folder):
                return {"path": folder, "source": "hf_cache"}
    return None


def engine_version(name):
    """Installed version of a package, "unknown" if importable without metadata, else None."""
    try:
        if importlib.util.find_spec(name) is None:
            return None
    except (ImportError, ValueError):
        return None
    try:
        from importlib import metadata
        return metadata.version(name)
    except Exception:
        return "unknown"


def gpus():
    tool = shutil.which("nvidia-smi")
    if not tool:
        return []
    try:
        out = subprocess.run(
            [tool, "--query-gpu=name,memory.total", "--format=csv,noheader"],
            capture_output=True, text=True, timeout=10)
    except (OSError, subprocess.SubprocessError):
        return []
    return [line.strip() for line in out.stdout.splitlines() if line.strip()] \
        if out.returncode == 0 else []


def probe(model, environ=None):
    return {"platform": sys.platform,
            "python": "%d.%d" % sys.version_info[:2],
            "engines": {name: engine_version(name) for name in ENGINES},
            "model": find_model(model, environ),
            "searched": hub_dirs(environ),
            "gpus": gpus()}


if __name__ == "__main__":
    print(json.dumps(probe(sys.argv[1])))
