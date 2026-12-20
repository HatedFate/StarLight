# Running StarLight against this node

How to start the servers on the GPU node (`yotta-gla-b200-19`) and connect to
them from your laptop. Background and options are in [hosting.md](hosting.md).

## What runs where

| Piece | Where | Address | tmux session | Log |
|---|---|---|---|---|
| vLLM, model `qwen-vl` (Qwen/Qwen3-VL-8B-Instruct) | node, GPU 0 | `127.0.0.1:8000` | `starlight-vllm` | `vllm.log` |
| `starlight-server` (stateful sessions) | node | `127.0.0.1:8700` | `starlight-server` | `starlight-server.log` |
| StarLight client or app | laptop | reaches both through an SSH tunnel | | |

Both servers listen on the node's localhost only. Nothing is exposed on the
network; the laptop reaches them through SSH.

## On the node

All commands run from `~/StarLightEngine`.

```
./start_server.sh            # start whatever is not running
./start_server.sh status     # what is up
./start_server.sh restart    # stop both, then start both
./start_server.sh stop       # stop both
```

- vLLM takes about a minute to load. The script waits until it is ready.
- Watch a server: `tmux attach -t starlight-vllm` or
  `tmux attach -t starlight-server` (detach with Ctrl+B, then D).
- The servers do not survive a reboot of the node. Run `./start_server.sh`
  again afterwards.
- The token that clients must present is in `.starlight_token`. Print it with
  `cat .starlight_token`. Delete the file and restart to get a new one.

### After pulling a new StarLight version

```
cd ~/StarLight && git pull
cd ~/StarLightEngine
uv pip install --python .venv/bin/python -e "$HOME/StarLight[server]"
./start_server.sh restart
```

Pull the same version on the laptop. The server refuses a client that speaks a
different protocol version.

## On the laptop

### 1. Install

From the StarLight checkout (Python 3.11 or newer):

```
git pull
pip install ".[remote]"
```

### 2. Open the tunnel and leave it running

Use the same SSH host you use to reach the node.

```
ssh -N -L 8000:127.0.0.1:8000 -L 8700:127.0.0.1:8700 xinqil@<node>
```

### 3. Set the token

Copy the contents of `.starlight_token` from the node.

```
export STARLIGHT_TOKEN=<token>            # macOS, Linux
$env:STARLIGHT_TOKEN = "<token>"          # Windows PowerShell
```

### 4. Check the model server

```
python -m starlight --check --endpoint http://127.0.0.1:8000 --model qwen-vl
```

A good result ends with `reply: 'wait 100'`.

### 5. Run a session (dry run)

Way B, the stateful server. The session lives on the node:

```
python -m starlight --desktop auto --server ws://127.0.0.1:8700 \
  --token-env STARLIGHT_TOKEN --commands all
```

Way A, the model server only. The session lives on the laptop:

```
python -m starlight --desktop auto \
  --endpoint http://127.0.0.1:8000 --model qwen-vl \
  --coordinates norm1000 --commands all
```

Both are dry runs: proposals are shown and no input is sent. Add `--execute`
only after the manual steps in StarLight's `docs/TESTING.md` pass on your OS.

### In the app (`starlight-app`)

| Way | Runs on | Fields |
|---|---|---|
| B | StarLight server (stateful) | **StarLight server** `ws://127.0.0.1:8700`, **Server token** the token |
| A | Model server that is running | **Server address** `http://127.0.0.1:8000`, **Model** `qwen-vl`, **Coordinates** `norm1000` |

## Settings on this node

Set in [start_server.sh](start_server.sh). Each can be overridden with an
environment variable before starting.

| Setting | Value | Variable |
|---|---|---|
| Model | `Qwen/Qwen3-VL-8B-Instruct` | `STARLIGHT_MODEL` |
| Served name | `qwen-vl` | `STARLIGHT_SERVED_NAME` |
| GPU | 0 | `STARLIGHT_GPU` |
| Context length (vLLM and `starlight-server`) | 32768 | `STARLIGHT_CONTEXT` |
| Coordinates | `norm1000` | `STARLIGHT_COORDINATES` |
| Ports | 8000, 8700 | `STARLIGHT_PORT`, `STARLIGHT_SERVER_PORT` |

Fixed in the script: vLLM uses 35% of the GPU's memory (the node is shared)
and runs with `--enable-prompt-tokens-details`.

Things specific to this node:

- vLLM and StarLight live in the Python 3.12 venv at `.venv`. The system
  Python is 3.10, which StarLight does not support.
- The model is cached in `hf-cache` here, because `~/.cache/huggingface/hub`
  is owned by root and cannot be written.
- The script puts `.venv/bin` on `PATH`. Without it vLLM cannot find `ninja`
  at start and the engine exits.

## Known problem

Clicks can stop a session with
`paused reason=inference_failed:parse_bad_click_arguments`. The model writes a
click as `click 765 661 left 1`; StarLight's parser accepts only
`click 765 661` or `click 765 661 left x1`. This is in StarLight's code
(`src/starlight/core/commands.py`, and the grammar hint in
`src/starlight/brain/context.py`) and is not fixed as of commit `1215dc7`.

## If something does not work

| Symptom | Check |
|---|---|
| `reached: no (transport_ConnectionRefusedError ...)` | Is the tunnel running? `./start_server.sh status` on the node |
| `cannot reach the StarLight server at ...` | Same; the tunnel must forward 8700 as well as 8000 |
| `refused the session: unauthorized` | `STARLIGHT_TOKEN` differs from `.starlight_token` on the node |
| `refused the session: busy` | Another session is open; one at a time |
| `refused the session: version ...` | Pull and reinstall the same StarLight version on both sides |
| `remote sessions need the websockets package` | `pip install ".[remote]"` on the laptop |
| `paused reason=inference_failed:...` | Read the `server said:` line; check `vllm.log` on the node |
| vLLM status is `down` after start | Read the end of `vllm.log` |

## Tested on the node (2026-12-20)

- StarLight's test suite: 171 tests pass, 12 skipped.
- `--check` against vLLM: reply `'wait 100'`, 71 ms once warm.
- A full session from a simulated-desktop client through `starlight-server` to
  the real model: 45 steps in about 9 seconds, every request accepted by vLLM,
  about 95% of prompt tokens served from vLLM's cache.
- Not tested: the SSH tunnel, the laptop side, and a real desktop.
