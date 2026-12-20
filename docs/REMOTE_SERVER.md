# Using a remote vLLM server

StarLight has two halves. The half that watches the screen and moves the mouse
must run on the computer being controlled. The model can run anywhere that
computer can reach, for example a Qwen vision model on a B200 node.

| On your PC (always local) | On the GPU node |
|---|---|
| Screen capture, frame memory, prompt building | vLLM serving the model |
| Command parsing, safety gate, verification | |
| Mouse and keyboard input, the app window | |

Each step sends one request with a screenshot to the node and gets one line of
text back.

> **Status.** The client side of this is tested against a stand-in server over
> the network. It has not been run against a real vLLM server or a real Qwen
> model. Start with `--check`, then a dry run.

## Recommended setup

Run vLLM as a long-lived service on the node and have StarLight attach to it.
Loading a large model takes minutes, so do not start it per session.

### 1. On the node: start vLLM once

```
pip install vllm
vllm serve Qwen/Qwen3-VL-8B-Instruct \
  --host 127.0.0.1 --port 8000 \
  --served-model-name qwen-vl
```

- `--host 127.0.0.1` keeps the server off the network. Screenshots of your
  desktop are the sensitive data here; do not expose port 8000 publicly.
- `--served-model-name` is the name StarLight sends as `--model`.
- The model id is an example. Choose the size that fits the node.
- Blackwell GPUs (B200, B300) need a CUDA 12.8 or newer PyTorch build. Current
  vLLM wheels ship CUDA 13, which works with a matching driver.

Keep it running with `tmux`, `systemd` or your scheduler.

### 2. On your PC: open an SSH tunnel

```
ssh -N -L 8000:127.0.0.1:8000 you@b200-node
```

Leave this running. It makes the node's server appear at
`http://127.0.0.1:8000` on your PC, encrypted and authenticated by SSH, with no
certificates to manage.

### 3. Check the connection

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

The reply does not need to be a sensible command at this step. The check sends
a synthetic image, not a screenshot.

### 4. Run a session

Dry run first (proposals are shown, nothing is sent):

```
python -m starlight --desktop auto \
  --endpoint http://127.0.0.1:8000 --model qwen-vl \
  --coordinates norm1000 --commands all
```

Add `--execute` only after the manual steps in [TESTING.md](TESTING.md) pass
on your OS.

In the app (`starlight-app`): set **Runs on** to "Server that is running",
**Server address** to `http://127.0.0.1:8000`, **Model** to `qwen-vl`, and
**Coordinates** to match the model. Press **Check connection**, then **Start
session**.

## Settings that depend on the model

### Coordinates

A wrong setting produces valid commands that click the wrong place, with no
error. Set it per model:

| Model family | `--coordinates` |
|---|---|
| Qwen3-VL, Holo2 | `norm1000` (the model answers on a 0-1000 grid) |
| Qwen2.5-VL, UI-TARS-1.5, GTA1 | `pixel` (the default) |
| Gemini (hosted) | `norm1000` |
| GPT, Claude (hosted) | `pixel` |

Verify with one dry-run task whose target you can see: the proposed
coordinates should land on it. Pixel coordinates refer to the image StarLight
sends, which is at most `--max-edge` (default 1280) on its long side.

### Output format

The model is not trained on StarLight's commands. It is told the grammar in
the system prompt on every request, and the parser rejects anything else. Two
consequences:

- A model trained on its own action format (UI-TARS writes
  `click(start_box='(x,y)')`) will be rejected. It needs an output adapter,
  which does not exist yet.
- A general model should follow the one-line format, but this is unmeasured.
  If replies are often rejected, the session log shows `parse_...` reasons.
  vLLM can constrain output to a grammar, which would make an invalid command
  impossible; StarLight does not send one yet.

### Context length

StarLight budgets each prompt against `context_window` (default 8192) using a
rough token estimate. If you start vLLM with a smaller `--max-model-len`, set
`context_window` in a config file to match. Note that passing `--config`
turns off the live defaults, so include them:

```json
{
  "context_window": 16384,
  "parser_lenient": true,
  "settle_max_ms": 400.0,
  "retrieval_without_embeddings": true
}
```

With `--history`, a request carries up to three images (two earlier screens
and the current one).

## Other ways to connect

### Several users, or no SSH access: TLS and an API key

Put a TLS reverse proxy (nginx, Caddy) in front of vLLM on a private network
or VPN, and start vLLM with a key:

```
vllm serve ... --api-key "$STARLIGHT_VLLM_KEY"
```

```
export STARLIGHT_VLLM_KEY=...
python -m starlight --check --endpoint https://gpu.example.internal \
  --key-env STARLIGHT_VLLM_KEY --model qwen-vl
```

The key is read from the environment variable, never from a config file, and
is never logged. In the app, type it into **API key**; it stays in memory and
is not saved.

### Let StarLight launch it: `--host`

```
python -m starlight --desktop auto --model Qwen/Qwen3-VL-8B-Instruct \
  --host you@b200-node --coordinates norm1000
```

This checks the node over SSH (engine installed, model downloaded, GPUs
visible), starts vLLM there bound to localhost, tunnels to it, and stops it
when you quit. It is convenient for a first try. It reloads the model every
session, so it is not the setup to keep.

- The model must already be downloaded on the node, or add `--allow-download`.
- Authentication is by SSH key or agent; it never prompts for a password.
- Arguments after a bare `--` go to vLLM unchanged, for example
  `-- --max-model-len 16384`.
- `python -m starlight.serve --model ... --host ... --plan` prints what would
  run without starting anything.

## Other components that can use a model server

Today only one component talks to a model server: the decision model above.
Several other parts of the design would use a model too. None of them is wired
to a server yet; this section records where each would plug in so they are
built the same way.

| Component | What it needs | State today | Where it plugs in |
|---|---|---|---|
| Decision model | A vision-language model | Built | `providers/`, `--endpoint` / `--host` / `--provider` |
| Retrieval of earlier screens | A joint text-and-image embedding model (CLIP or SigLIP class) | Interface only. The stand-in hashes element labels; live sessions rank by recency and change | The `Embedder` protocol in `capture/memory.py` (`embed_text`, `embed_frame`) |
| Voice input | A speech-to-text model | Uses the OS's own dictation, or a local command | `app/voice.py`; a server route would post audio to `/v1/audio/transcriptions` |
| Finding a target by description (`find`, `point_action` in the catalog) | A small grounding model | Not built | A second model client, called by the controller |
| Checking that a task is really done (`check`, evidence for `done`) | The decision model or a cheaper judge | Not built for live sessions | The `completion_check` hook on `Runtime` |
| Spotting sensitive actions (send, buy, delete) | A text or vision classifier | Not built | The `permission` hook on the gate |
| Exact token counts | The model's tokenizer | Rough estimate | The `TokenCounter` protocol in `brain/context.py` |

### How to host several models

vLLM serves one model per process. On one large node, run one process per
model on its own port and split GPU memory between them:

```
vllm serve Qwen/Qwen3-VL-8B-Instruct --host 127.0.0.1 --port 8000 \
  --served-model-name decide --gpu-memory-utilization 0.60
vllm serve <embedding model>        --host 127.0.0.1 --port 8001 \
  --served-model-name embed  --gpu-memory-utilization 0.10
vllm serve <speech model>           --host 127.0.0.1 --port 8002 \
  --served-model-name transcribe --gpu-memory-utilization 0.10
```

Then either tunnel each port (`ssh -N -L 8000:... -L 8001:... -L 8002:...`),
or put one reverse proxy in front that routes by path or model name so the PC
needs a single address and a single key. Which embedding and speech models
vLLM can serve, and their exact flags, must be checked against the vLLM
version you install.

### Design rules for adding one

- **One role, one endpoint setting.** Give each role its own address, model
  name and key, defaulting to the decision model's server. StarLight has a
  single endpoint setting today, so this is the first thing to add.
- **Reuse the transport.** `providers/http.py` already handles keys, TLS,
  timeouts and error messages. A new role should need a new request shape, not
  new networking.
- **Keep helpers off the control path.** Only the decision model may delay a
  step. Embedding already runs in a background loop and results for frames
  that were dropped are ignored; follow that pattern.
- **Degrade, do not block.** If a helper is slow or down, the session carries
  on without it: no embeddings means recency ranking, no speech server means
  typing. The safety gate never depends on a helper being up, except where a
  helper *is* the safety check, in which case its failure must mean "ask the
  user", not "allow".
- **Count what leaves the PC.** Each helper that receives screenshots or audio
  is one more place your data goes. Embedding sends kept frames (a few a
  minute, not every capture); speech sends audio.

## Making it fast

Each step costs a network round trip, the screenshot upload and the model's
time.

- **Keep the node close.** Same region or same building if you can.
- **Send JPEG.** `pip install ".[fast]"` (Pillow) makes screenshots several
  times smaller than PNG.
- **Lower `--max-edge`** if the model still finds targets at a smaller size.
  Fewer pixels means a smaller upload and fewer image tokens.
- **Connections.** StarLight opens the next connection while the current
  request runs, so a step does not wait for a handshake. Nothing to configure.
- **Cache reuse.** The prompt keeps its stable part first so vLLM can reuse
  cached work. To see whether it does, start vLLM with
  `--enable-prompt-tokens-details` and read `cached_tokens` in its usage
  output or metrics. This has not been measured yet.

The request deadline is 10 seconds (`request_deadline_s`). If a large model
needs longer for its first reply, raise it in a config file.

## When `--check` fails

| Output | Meaning | What to do |
|---|---|---|
| `reached: no (transport_ConnectionRefusedError ...)` | Nothing is listening at that address | Is the tunnel running? Is vLLM up on the node? |
| `reached: no (transport_TimeoutError ...)` | No route, or a firewall dropped it | Check the host name, VPN and firewall |
| `reached: no (transport_no_response ...)` | Connected, but the server sent nothing | vLLM may still be loading the model; wait and retry |
| `reached: yes (http_401 ...)`, `authorized: no` | Wrong or missing key | Check `--key-env` and the server's `--api-key` |
| `reached: yes (http_404 ...)` | The model name is not served there | Use the `--served-model-name` value as `--model` |
| `reached: yes (http_400 ...)` | The server rejected the request | Read the `server said:` line; often the model has no image support or the context is too small |
| `stream: completed ..., but the model returned no text` | The model answered with nothing | Check the chat template and `max_tokens` |

The `server said:` line is the server's own error message.

## What stays on your PC, and what leaves

- Every request sends the current screenshot to the node, plus up to two
  earlier ones with `--history`.
- StarLight keeps frames in memory only and clears them when the session ends.
  It writes no screenshots to disk.
- What the server keeps (logs, caches) is up to how you run vLLM.
