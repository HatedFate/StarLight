# StarLight

StarLight watches one desktop, takes typed instructions and executes one
validated command per model request.

The model is served by **vLLM or SGLang**, chosen automatically, on this
machine by default or on a remote server you name. A hosted API (GPT, Claude,
Gemini) can be used instead with your own key. The built-in `starlight_engine`
is now only the offline simulator that the tests run against; it needs no API
key, GPU or desktop permission.

## Run

From the project root, with Python 3.11 or newer and nothing installed:

```
python -m unittest discover -s tests -t .
```

Simulation, PowerShell:

```
$env:PYTHONPATH='src'; python -m starlight --simulate
```

Simulation, bash:

```
PYTHONPATH=src python -m starlight --simulate
```

Add `--task "Focus Search"` (repeatable) to choose tasks, and
`--config config.example.json` to load settings. After `pip install -e .` the
`PYTHONPATH` setting is not needed.

## Layout

```
src/starlight/            the application layer
  records.py              immutable records: Frame, Request, Delta, Action, Receipt
  config.py               every tunable parameter and its default
  clock.py                system clock and a fake clock for tests
  commands.py             strict one-line command parser
  runtime.py              starts workers, routes events, carries out effects
  sim.py                  simulated desktop and scripted model policies
  brain/controller.py     the session state machine; the only place state changes
  brain/context.py        prompt construction and size limits
  brain/events.py         events in, effects out
  capture/capturer.py     capture worker
  capture/memory.py       latest frame, bounded ring, retrieval
  capture/imaging.py      PNG encoding, thumbnails, differences
  safety/gate.py          last check before any input is sent; owns the revision
  act/desktop.py          desktop adapter interface and coordinate transform
  act/verify.py           expected effect of an action and how to confirm it
  act/adapters/windows.py Windows adapter (not tested)
  providers/model.py      streaming model client and SSE decoder
  providers/http.py       HTTP transport for OpenAI-compatible endpoints
src/starlight_engine/     the inference-engine control plane
  scheduler.py            token budget, fcfs / priority / lpm, preemption, encoder budget
  kv_cache.py             block pool, prefix hashing, cache groups per model type
  encoder_cache.py        image-encoder output cache
  spec_decode.py          prompt-lookup drafts and their verification
  sampler.py              reference sampler
  backend.py              model backend interface and the scripted offline backend
  backends/torch_backend.py  backend for a supplied model and kernels (not tested)
  tokenizer.py            tokenizer interface and the byte tokenizer
  output.py               detokenizing, stop strings, per-request streams
  engine.py               one engine step, and the async front end
  openai_api.py           OpenAI-style streaming chat endpoint
  server.py               HTTP server for that endpoint
docs/TESTING.md           what is tested, and how to test what is not
tests/                    unittest suite (also discoverable by pytest)
```

The engine never imports the application. The application reaches the engine
only through `make_local_transport` in `sim.py`.

## The engine

The engine decides what to compute; a backend computes it. Scheduling and KV
management follow vLLM's documented V1 behaviour and were written from that
description, not from its code.

- **Scheduling:** running requests first, then waiting ones, within a per-step
  token budget. Policies are `fcfs`, `priority` and SGLang's `lpm`.
- **KV cache:** fixed-size blocks, chained hashes over full blocks, and a free
  list that evicts cached prefixes last. Cache groups cover full attention,
  sliding-window attention and recurrent state, alone or combined.
- **Images:** a per-step encoder budget and a cache of encoder outputs shared
  by identical images.
- **Speculative decoding:** prompt-lookup drafts. Output is identical with it
  on or off.
- **Backends:** `ScriptedBackend` runs offline. `TorchBackend` wraps a supplied
  model and kernels; CUDA graphs and quantization are options of that model.

## Serving the model

`pip install .` requires vLLM on Linux. SGLang is the alternative:
`pip install ".[sglang]"`. Neither is published for native Windows, so on
Windows serve through `--host`, `--endpoint` or `--provider`.

```
python -m starlight.serve --model org/name            # this machine
python -m starlight.serve --model org/name --host me@gpu1   # a remote server
python -m starlight.serve --model org/name --plan     # check only, start nothing
python -m starlight.serve --model org/name -- --quantization awq
```

Before anything starts, a preprocess check reports which engines are
installed, whether the model is installed (a local path, or the Hugging Face
cache with a config and resolvable weights) and which GPUs are visible. A
model that is not installed is refused; `--allow-download` lets the engine
fetch it. For `--host` the same check runs on that machine over ssh.

Engine choice: `--engine vllm|sglang` wins; otherwise the only installed
engine is used; if both are installed, vLLM.

Remote launch uses your `ssh` client with key or agent authentication. The
server binds to 127.0.0.1 on the remote machine and is reached through an ssh
tunnel. Arguments after `--` go to the engine unchanged (quantization,
speculative decoding, memory limits).

## Running the agent

```
python -m starlight --desktop windows --model org/name                  # launch locally
python -m starlight --desktop windows --model org/name --host me@gpu1   # launch remotely
python -m starlight --desktop windows --endpoint http://HOST:8000 --model NAME
python -m starlight --desktop windows --provider claude
python -m starlight --desktop windows --provider gpt --model MODEL
python -m starlight --desktop windows --provider gemini --model MODEL
```

Provider keys are read from `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or
`GEMINI_API_KEY`, from another variable with `--key-env NAME`, or from a file
with `--key-file PATH`. Keys are never read from the config file, logged or
printed. Claude uses the official SDK (`pip install ".[claude]"`), defaults to
`claude-opus-5-5`, and can also use an `ant auth login` sign-in instead of a
key. **With a provider, screenshots of your desktop are sent to that
provider.**

All of these are dry runs: proposals are shown and nothing is sent. `--execute`
sends input. None of the live paths has been run; follow `docs/TESTING.md`
first.

## How a step works

1. An instruction puts the session in READY and asks for a fresh frame.
2. The controller freezes that frame, builds the prompt and starts one request.
3. Later frames replace the latest slot. They never restart generation.
4. The parser accepts the first complete line. Anything else fails the request.
5. The gate rechecks revision, window, modal, geometry and target region against
   the newest frame, then sends the input once.
6. A frame captured after the send must show the expected effect before the
   next request starts. Otherwise the session pauses with an unknown outcome.

A correction or stop revokes the revision locally before anything is cancelled
on the server. Input that was already sent is never replayed.

## Current limits

- Commands: `click`, `wait` and `done` only.
- Offline, the engine runs a scripted policy. That validates control flow
  only, not model quality or speed.
- `TorchBackend`, the Windows adapter and the live entry point have never been
  executed. There is no macOS or Linux adapter.
- Real vLLM, SGLang, ssh launch and the hosted providers have never been
  contacted from this code. Their command lines and request shapes are tested
  only against stand-ins.
- The only desktop adapter is Windows, where vLLM and SGLang cannot run
  natively, so today a real run needs `--host`, `--endpoint` or `--provider`.
- `dry_run` defaults to true. The simulator turns it off for its fake desktop.
- Field names differ from the specification in one place: `Geometry` splits
  `scale` into `resize_xy` and `pixels_per_os_unit_xy`.
