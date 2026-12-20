# Testing guide

This guide covers two things: what the automated suite proves today, and how
to test the modules that could not be run where they were written.

## What is tested automatically

Run from the project root. No install, network, GPU or desktop permission is
needed.

```
python -m unittest discover -s tests -t .
```

| File | What it covers |
|---|---|
| `tests/test_engine.py` | Token budget, chunked prefill, prefix reuse, preemption, abort, admission limits, the OpenAI stream |
| `tests/test_engine_features.py` | Sampler, priority policy, watermark, cache salt, sliding-window and recurrent-state cache groups, encoder budget and cache, speculative decoding, stop tokens, logprobs |
| `tests/test_http.py` | Engine HTTP server and agent HTTP transport over loopback: streaming, abort on disconnect, error statuses, API key |
| `tests/test_units.py` | Command parser, coordinate transform, frame memory, prompt builder, SSE decoding |
| `tests/test_controller.py` | The page 1 trace and every interruption and failure rule |
| `tests/test_e2e.py` | Runtime, simulated desktop and engine together |
| `tests/test_serve.py` | Model-installed check, engine choice, vLLM/SGLang/ssh command lines, start/wait/stop against a stand-in health server, provider keys and payloads, Claude translation against a fake SDK client |

The scripted backend checks the simulated KV contents before every sample. A
scheduler or cache bug therefore raises `KVCorruption` in any of these tests.

## Modules that have never been executed

| Module | Why it could not be run | Needs |
|---|---|---|
| `src/starlight_engine/backends/torch_backend.py` | No PyTorch, GPU or model on the authoring machine | PyTorch, a model that implements `PagedModel`, its kernels |
| `src/starlight/act/adapters/windows.py` | Driving a real desktop was out of scope | Windows 10 or 11 |
| `python -m starlight --desktop windows ...` | Depends on the two rows above and a real endpoint | A running endpoint |
| TLS path of `src/starlight/providers/http.py` | Loopback tests use plain HTTP only | An HTTPS endpoint |
| Real launch in `src/starlight/serve/launcher.py` | vLLM and SGLang are not installed and do not run on native Windows | Linux with a GPU and one engine |
| Remote launch (`--host`) | No ssh server was contacted | A Linux server reachable by ssh key |
| `--provider gpt` / `gemini` | No provider was contacted | An API key |
| `src/starlight/providers/claude.py` with the real SDK | `anthropic` is not installed; only a fake client was used | `pip install anthropic` and a key or `ant auth login` |

Treat each of these as unverified until the steps below pass.

## 1. PyTorch backend

**Goal:** show that `TorchBackend` produces the same tokens as the scripted
backend's reference sampler, and that the supplied model honours the block
tables.

1. Write a tiny `PagedModel` for the test. A two-layer model with a vocabulary
   of 258 (to match `ByteTokenizer`) is enough. Its `forward` must read and
   write KV only through `batch.block_tables`.
2. **Shape check.** Run one request and assert the logits returned by
   `forward` have shape `[len(batch.sample_index), vocab]`.
3. **Sampler parity.** For a few hundred random logit rows, compare
   `TorchBackend._sample` with `starlight_engine.sampler.sample` for every
   combination of temperature 0 and 0.8, `top_k`, `top_p`, `min_p`, each
   penalty, and a fixed seed. Greedy results must be identical. Random results
   must be identical when the two distributions agree to float precision,
   because both draw from `position_rng`.
4. **Prefix reuse.** Send the same long prompt twice. The second request must
   report cached tokens, and its output must equal the first run's output with
   `enable_prefix_caching=False`.
5. **Preemption.** Use a small `num_blocks` so two requests cannot both fit.
   Outputs must equal the outputs from a large pool.
6. **Speculative decoding.** With `num_speculative_tokens=4`, outputs must be
   identical to `num_speculative_tokens=0` for a fixed seed, in fewer steps.
7. **Cache groups.** Repeat steps 4 to 6 for each layout the model supports:
   sliding window, and full attention plus recurrent state.
8. **Model options.** Enable the model's own CUDA graph capture and
   quantization through `TorchBackend.load(..., **model_options)` and repeat
   steps 4 to 6. Quantized outputs may differ from full precision; compare
   them only with themselves across cache on and off.

Known gaps to look for:

- The backend builds block tables on the Python side each step. Measure this
  before optimizing anything else.
- A draft token that reaches into a new block relies on the scheduler's
  lookahead allocation. Check `num_speculative_tokens` larger than
  `block_size`.

## 2. Windows desktop adapter

Start with nothing important on screen. Do every step in dry run first.

1. **Capture only.** In a Python shell:

   ```python
   import sys; sys.path.insert(0, "src")
   from starlight.act.adapters.windows import WindowsDesktop
   from starlight.capture.imaging import encode_png
   d = WindowsDesktop()
   obs = d.capture()
   open("shot.png", "wb").write(encode_png(obs.image))
   print(obs.geometry, obs.window_id)
   ```

   Pass: `shot.png` shows the primary display at 640 by 360 with correct
   colours, and `source_wh` equals the display's physical resolution. Wrong
   colours mean the BGRA to RGB conversion is off. A wrong `source_wh` on a
   scaled display means DPI awareness did not take effect.
2. **Leak check.** Call `d.capture()` 2,000 times and watch the process's GDI
   object count in Task Manager. It must stay flat.
3. **Coordinate mapping.** Open Paint maximized, pick a small brush, and call
   `d.send(Click(320, 180), (W // 2, H // 2))` with the display's width and
   height. Pass: one dot at the exact screen centre. Repeat for the four
   corners, at 100% and 150% display scaling.
4. **Foreground change.** Call `d.inspect()` before and after switching
   windows. `window_id` must differ.
5. **Dry-run session.** Start an endpoint, then:

   ```
   $env:PYTHONPATH='src'
   python -m starlight --desktop windows --endpoint http://127.0.0.1:8000
   ```

   Type a task. Pass: a `dry_run` line shows the proposed command, the session
   pauses, and nothing on screen moves.
6. **Live session.** Add `--execute` only in an isolated test window. Check
   that typing `stop` during generation prevents any click, and that a window
   switched in front of the target makes the gate reject the click.

Known limits of this adapter:

- Primary display only. A second monitor is ignored.
- No accessibility tree. A click is verified by a visible change in a 32 pixel
  box around it, so a click with no visible effect ends as an unknown outcome.
- A modal dialog is detected only if it becomes the foreground window.
- No macOS or Linux adapter exists yet.

## 3. A real inference server

The agent speaks the OpenAI chat-completions format, so it can use vLLM,
SGLang or a hosted API that offers that format.

1. Start the server with a vision model. Check it:
   `GET <base>/v1/models` must list the model name you put in the config.
2. Set `model` and `context_window` in a config file to match the server.
3. **Token estimate.** `image_patch_px` and the byte-per-token text estimate
   match the local engine, not a real model. Send one request and compare the
   server's `usage.prompt_tokens` with the prompt's `est_tokens`. Adjust
   `image_patch_px` and `message_overhead_tokens`, or supply a `TokenCounter`
   built on the model's processor.
4. **Cancellation.** Start a long generation and send `stop`. The server log
   must show the request aborted.
5. **Prefix reuse.** Run a three-step task and read cached-token counts from
   the server's metrics. They should grow from the second request on.
6. **TLS.** Point `--endpoint` at an HTTPS URL and confirm a stream completes.
7. **Hosted APIs.** Pass the key by environment variable with
   `--key-env NAME`. Use `--chat-path` if the provider's path differs from
   `/v1/chat/completions`. Named providers are covered in section 5.

## 4. Serving with vLLM or SGLang

On a Linux machine with a GPU and at least one engine installed:

1. `python -m starlight.serve --model <id> --plan`. The report must list the
   engine versions, the model path and the GPUs, and print the command.
   Compare the command's flags with `--help` of your installed engine version;
   they were written from the documentation, not run.
2. With a model that is not in the cache, the same command must refuse. Add
   `--allow-download` and it must proceed with a note.
3. `python -m starlight.serve --model <id>`. Wait for `ready at ...`, then
   `GET /v1/models` must list `<id>`. Press Ctrl+C and confirm with `ps` that
   the engine and its worker processes are gone.
4. Break the launch on purpose (`-- --no-such-flag`). The error must show the
   exit code and the end of the log.
5. With both engines installed, confirm vLLM is chosen and `--engine sglang`
   overrides it.
6. **Remote.** From another machine: `--host user@server --plan`, then without
   `--plan`. Authentication must be by key or agent (the client never
   prompts). Check that the server port is not reachable from the network
   (it binds to 127.0.0.1) and that stopping the local command stops the
   remote engine. If the remote process survives, report it: hang-up through
   `ssh -tt` is the part most likely to differ between systems.

## 5. Hosted providers

Each call costs money and sends screenshots of the desktop to the provider.
Keep `--execute` off.

1. `--provider gpt --model <model>` with `OPENAI_API_KEY` set. A proposal must
   appear. An `http_400` means the model rejects a field: adjust
   `max_tokens_field` or `drop_fields` for that provider in
   `src/starlight/providers/hosted.py`.
2. `--provider gemini --model <model>` with `GEMINI_API_KEY` set. Same check.
3. `--provider claude` after `pip install anthropic`, with `ANTHROPIC_API_KEY`
   set or after `ant auth login`. Confirm a proposal appears, that `stop`
   during generation ends the request, and that a wrong key shows `http_401`
   without printing the key. The request enables server-side refusal fallback
   (a beta); pass `fallbacks=False` to `AnthropicTransport` if your account
   rejects it.
4. Hosted reasoning models think before answering, so the output limit is
   raised to 2048 tokens (4096 for Claude). Measure time to first proposal
   against the 10 second request deadline and raise `request_deadline_s` in the
   config if needed.

## 6. What the engine does not claim

The engine's scheduling and cache decisions were written to follow vLLM's
documented behaviour (version 0.35.0) and one SGLang policy. They were not
compared against either project by running them side by side. To do that, feed
the same request trace to both and compare per step: which requests ran, how
many tokens each got, cached-token counts and preemptions.

Differences that are known and deliberate:

- A recurrent-state group has no prefix reuse at all. vLLM can checkpoint
  state at block boundaries.
- Speculative decoding offers prompt lookup only, verified by sample-and-compare.
- There are no LoRA limits, structured output, streaming input sessions or
  multi-process execution.
- SGLang's radix tree is not implemented; `lpm` only reorders the waiting queue.
