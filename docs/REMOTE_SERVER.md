# Hosting the model on a remote node

The part of StarLight that watches the screen and moves the mouse must run on
the computer being controlled. The model can run on another machine, for
example a Qwen vision model on a B200 node. There are two ways to set that up.

| | A. Model server only | B. StarLight server (stateful) |
|---|---|---|
| On the node | vLLM | vLLM and `starlight-server` |
| On your PC | Everything else | Capture, the safety gate, input, the app |
| What crosses the network | One request with a screenshot per step | One connection: changed frames up, commands down |
| Who holds the session | Your PC; the model remembers nothing | The server, next to the model |
| Extra packages | None | `websockets` and Pillow |
| Works with hosted APIs (GPT, Claude, Gemini) | Yes | No |

Use **A** to get going, or with a hosted API. Use **B** when you want the
session and the model's state kept on the node; its design is in
[STATEFUL_DESIGN.md](STATEFUL_DESIGN.md).

> **Status.** Both are tested against a stand-in model over a real network
> connection. Neither has been run against a real vLLM server or a real Qwen
> model. Start with a connection check, then a dry run.

## Step 1 (both ways): start vLLM on the node

Run it once and keep it running; loading a large model takes minutes.

```
pip install vllm
vllm serve Qwen/Qwen3-VL-8B-Instruct \
  --host 127.0.0.1 --port 8000 \
  --served-model-name qwen-vl
```

- `--host 127.0.0.1` keeps the server off the network. Screenshots of your
  desktop are the sensitive data here; do not expose the port publicly.
- `--served-model-name` is the name StarLight uses as `--model`.
- The model id is an example. Choose the size that fits the node.
- Blackwell GPUs (B200, B300) need a CUDA 12.8 or newer PyTorch build. Current
  vLLM wheels ship CUDA 13, which works with a matching driver.

Keep it running with `tmux`, `systemd` or your scheduler.

## A. Model server only

### Connect

On your PC, open an SSH tunnel and leave it running:

```
ssh -N -L 8000:127.0.0.1:8000 you@b200-node
```

The node's server now appears at `http://127.0.0.1:8000` on your PC, encrypted
and authenticated by SSH.

### Check

```
python -m starlight --check --endpoint http://127.0.0.1:8000 --model qwen-vl
```

A good result:

```
reached:     yes
authorized:  yes
stream:      completed in 412 ms, first text after 380 ms
reply:       'wait 100'
```

The reply does not need to be a sensible command. The check sends a synthetic
image, not a screenshot.

### Run

Dry run first (proposals are shown, nothing is sent):

```
python -m starlight --desktop auto \
  --endpoint http://127.0.0.1:8000 --model qwen-vl \
  --coordinates norm1000 --commands all
```

In the app: **Runs on** "Model server that is running", **Server address**
`http://127.0.0.1:8000`, **Model** `qwen-vl`, **Coordinates** to match the
model.

### Variations

- **Several users, or no SSH:** put a TLS reverse proxy in front of vLLM on a
  private network, start vLLM with `--api-key`, and connect with
  `--endpoint https://... --key-env NAME`. The key is read from the
  environment, never from a config file, and is never logged.
- **Let StarLight launch vLLM:** `--model Qwen/Qwen3-VL-8B-Instruct --host
  you@b200-node` checks the node over SSH, starts vLLM there, tunnels to it
  and stops it when you quit. It reloads the model every session, so use it
  for a first try only. `python -m starlight.serve --model ... --host ...
  --plan` shows what would run without starting anything.

## B. StarLight server (stateful)

### On the node

```
pip install "starlight[server]"
export STARLIGHT_TOKEN=...          # any long random string
starlight-server --endpoint http://127.0.0.1:8000 --model qwen-vl \
  --coordinates norm1000 --context-window 32768 --token-env STARLIGHT_TOKEN
```

- It listens on `127.0.0.1:8700`. It refuses to listen on any other address
  unless a token is set.
- The model's settings live here, not on the PC: `--coordinates`,
  `--context-window` (the model's limit), `--reasoning-effort`.
- `--simulate` uses a scripted model instead of vLLM, to try the connection
  without a GPU.
- One session at a time; a second client is told the server is busy.

### On your PC

```
pip install "starlight[remote]"
ssh -N -L 8700:127.0.0.1:8700 you@b200-node     # leave running
export STARLIGHT_TOKEN=...                      # the same string
python -m starlight --desktop auto --server ws://127.0.0.1:8700 \
  --token-env STARLIGHT_TOKEN --commands all
```

This is a dry run; add `--execute` only after the manual steps in
[TESTING.md](TESTING.md) pass on your OS.

In the app: **Runs on** "StarLight server (stateful)", **StarLight server**
`ws://127.0.0.1:8700`, and the token in **Server token**. **Check connection**
confirms the server accepts a session; it does not test the model behind it.

### What stays on the PC

What the model may do is decided on the PC and cannot be widened by the
server: the enabled commands, the `open` allowlist, blocked shortcuts,
approvals and `--execute`. Stop takes effect on the PC at once, before the
server is told. If the connection drops, the PC pauses and releases held keys
immediately, and the session ends; reconnecting starts a new one.

## Settings that depend on the model

### Coordinates

A wrong setting produces valid commands that click the wrong place, with no
error. Set `--coordinates` on the PC for A, on `starlight-server` for B.

| Model family | `--coordinates` |
|---|---|
| Qwen3-VL, Holo2 | `norm1000` (the model answers on a 0-1000 grid) |
| Qwen2.5-VL, UI-TARS-1.5, GTA1 | `pixel` (the default) |
| Gemini (hosted) | `norm1000` |
| GPT, Claude (hosted) | `pixel` |

Verify with one dry-run task whose target you can see: the proposed
coordinates should land on it. Pixel coordinates refer to the image StarLight
sends, at most `--max-edge` (default 1280) on its long side.

### Output format

The model is not trained on StarLight's commands. It is told the grammar in
the system prompt, and the parser rejects anything else.

- A model trained on its own action format (UI-TARS writes
  `click(start_box='(x,y)')`) will be rejected. It needs an output adapter,
  which does not exist yet.
- A general model should follow the one-line format, but this is unmeasured.
  If replies are often rejected, the session log shows `parse_...` reasons.
  vLLM can constrain output to a grammar, which would make an invalid command
  impossible; StarLight does not send one yet.

### Context length

- **A:** StarLight budgets each prompt against `context_window` (default
  8192). If vLLM's `--max-model-len` is smaller, set `context_window` in a
  config file. Passing `--config` turns off the live defaults, so include
  them: `"parser_lenient": true, "settle_max_ms": 400.0,
  "retrieval_without_embeddings": true`.
- **B:** set `--context-window` on `starlight-server` to the model's limit.
  The conversation keeps every frame until it passes 70% of that, then starts
  afresh with the task, a text summary and the latest frames
  (`--keep-frames`, default 3). A frame costs roughly 1,400 tokens at the
  default size, so a larger context means fewer restarts.

## Other components that can use a model server

Only the decision model talks to a model server today. Other parts of the
design would use one too; none is built. This records where each would plug
in.

| Component | What it needs | State today | Where it plugs in |
|---|---|---|---|
| Decision model | A vision-language model | Built | `providers/` |
| Retrieval of earlier screens | A joint text-and-image embedding model | Interface only; live sessions rank by recency and change | The `Embedder` protocol in `capture/memory.py` |
| Voice input | A speech-to-text model | Uses the OS's own dictation, or a local command | `app/voice.py` |
| Finding a target by description | A small grounding model | Not built | A second model client, called by the controller |
| Checking that a task is really done | The decision model or a cheaper judge | Not built for live sessions | The `completion_check` hook on the session |
| Spotting sensitive actions | A classifier | Not built | The `permission` hook on the gate (on the PC) |
| Exact token counts | The model's tokenizer | Rough estimate | The `TokenCounter` protocol in `brain/context.py` |

vLLM serves one model per process. On one node, run one process per model on
its own port and split GPU memory with `--gpu-memory-utilization`. With B, the
helpers that need the screen (retrieval, grounding, the completion check)
belong in `starlight-server`, which already has the frames and sits next to
the models; nothing extra crosses the network. Which embedding and speech
models vLLM can serve must be checked against the version you install.

Rules for adding one: give each role its own address and model name; reuse
the existing transport; keep helpers off the path that decides a step; and if
a helper is down, carry on without it, except where the helper is itself a
safety check, in which case its failure means "ask the user", not "allow".

## Making it fast

Each step costs the network, the image and the model. The model dominates.

- **Keep the node close.** Same region or same building if you can.
- **Install Pillow** (`pip install ".[fast]"`, included in `[remote]`).
  Screenshots go as JPEG, several times smaller than PNG and faster to encode.
- **Lower `--max-edge`** if the model still finds targets at a smaller size.
- **A:** the next connection is opened while the current request runs, so a
  step does not wait for a handshake.
- **B:** only frames that changed are uploaded, plus one every 2 seconds
  during a task and any the server asks for. Each request repeats the
  conversation so far and adds one turn, so vLLM can reuse what it already
  computed.
- **Measure cache reuse.** Start vLLM with `--enable-prompt-tokens-details`
  and read `cached_tokens`. This is the number that shows whether B is paying
  off; it has not been measured yet.

The request deadline is 10 seconds (`request_deadline_s`). If a large model
needs longer for its first reply, raise it.

## When it does not connect

### A: `--check` output

| Output | Meaning | What to do |
|---|---|---|
| `reached: no (transport_ConnectionRefusedError ...)` | Nothing is listening | Is the tunnel running? Is vLLM up? |
| `reached: no (transport_TimeoutError ...)` | No route, or a firewall | Check the host name, VPN and firewall |
| `reached: no (transport_no_response ...)` | Connected, but nothing came back | vLLM may still be loading; wait and retry |
| `reached: yes (http_401 ...)`, `authorized: no` | Wrong or missing key | Check `--key-env` and vLLM's `--api-key` |
| `reached: yes (http_404 ...)` | That model name is not served | Use the `--served-model-name` value |
| `reached: yes (http_400 ...)` | The server rejected the request | Read `server said:`; often no image support or too small a context |
| `stream: completed ..., but the model returned no text` | The model answered with nothing | Check the chat template and `max_tokens` |

### B: messages from `--server`

| Message | Meaning | What to do |
|---|---|---|
| `cannot reach the StarLight server at ...` | Nothing is listening | Is the tunnel to 8700 running? Is `starlight-server` up? |
| `refused the session: unauthorized` | Token mismatch | Use the same token on both sides |
| `refused the session: busy` | Another session is open | End it, or wait |
| `refused the session: version ...` | PC and node run different StarLight versions | Install the same version on both |
| `remote sessions need the websockets package` | Missing package | `pip install "starlight[remote]"` |
| `paused reason=disconnected` | The connection dropped mid-session | Check the tunnel; start a new session |
| `paused reason=inference_failed:...` with `server said:` | `starlight-server` could not get a reply from vLLM | Check vLLM on the node; the `server said:` line is vLLM's own error |

## What leaves your PC

- **A:** each request sends the current screenshot, plus up to two earlier
  ones with `--history`.
- **B:** during a task, every frame that differs from the last one sent, plus
  one every 2 seconds. Nothing is sent while no task is running.
- StarLight keeps frames in memory only, on the PC and on the server, and
  clears them when the session ends. Nothing is written to disk.
- What vLLM keeps (logs, caches) is up to how you run it.
