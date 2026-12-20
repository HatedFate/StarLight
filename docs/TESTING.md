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
| `tests/test_http.py` | The scripted model's HTTP server and the agent's HTTP transport over loopback: streaming, abort on disconnect, error statuses, API key |
| `tests/test_units.py` | Command parser, coordinate transform, frame memory, prompt builder, SSE decoding |
| `tests/test_controller.py` | The page 1 trace and every interruption and failure rule |
| `tests/test_e2e.py` | Runtime, a fake desktop and a scripted model together (both from `tests/sim/`) |
| `tests/test_controls.py` | Every command: grammar, the shared adapter logic (click, drag, chords, held keys), the gate's rules and the verifier on a fake desktop; the macOS adapter's permission-free parts |
| `tests/test_efficiency.py` | Frame dedup, retrieval without embeddings, cache-stable history labels, settle, idle capture rate, takeover, pre-opened connections, error messages, a silent server, readiness fallback |
| `tests/test_app.py` | Voice routes (command transcripts, failures, per-OS choice), the mic button, app settings (no key on disk, never starts armed), the session thread, and a whole session driven through the window (skipped where there is no Tk or display) |
| `tests/test_remote.py` | Conversation prompts (prefix growth, retry, starting afresh), the wire protocol, and a full session between a server and a PC-side client over a real WebSocket: local stop, stale and disabled commands rejected on the PC, dry run, disconnect, token, version, busy (the socket tests need `websockets`) |
| `tests/test_layout.py` | The layer order: no module imports a higher layer, `core` stands alone, only adapters and the app touch OS or GUI libraries |
| `tests/test_serve.py` | Model-installed check, engine choice, vLLM/SGLang/ssh command lines, start/wait/stop against a stand-in health server, provider keys and payloads, Claude translation against a fake SDK client |


## Modules that have never been executed

| Module | Why it could not be run | Needs |
|---|---|---|
| `src/starlight/act/adapters/windows.py` | Written on macOS | Windows 10 or 11 |
| `src/starlight/act/adapters/linux.py` | Written on macOS | Linux with an X11 session, libX11 and libXtst |
| Capture and input in `src/starlight/act/adapters/macos.py` | The authoring process had neither Screen Recording nor input permission | Both permissions for the app that runs Python |
| A completed reply over TLS | The real OpenAI and Gemini endpoints were reached only up to their key check (401, 400) | An API key |
| Real launch in `src/starlight/serve/launcher.py` | vLLM and SGLang are not installed and do not run on native Windows | Linux with a GPU and one engine |
| Remote launch (`--host`) | No ssh server was contacted | A Linux server reachable by ssh key |
| `--provider gpt` / `gemini` | No provider was contacted | An API key |
| `src/starlight/providers/claude.py` with the real SDK | `anthropic` is not installed; only a fake client was used | `pip install anthropic` and a key or `ant auth login` |

Treat each of these as unverified until the steps below pass.

## 1. Windows desktop adapter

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
   `d.send(Click(0, 0), ((W // 2, H // 2),))` with the display's width and
   height (the second argument is a tuple of OS points). Pass: one dot at the exact screen centre. Repeat for the four
   corners, at 100% and 150% display scaling.
4. **Foreground change.** Call `d.inspect()` before and after switching
   windows. `window_id` must differ.
5. **Dry-run session.** Start an endpoint, then:

   ```
   $env:PYTHONPATH='src'
   python -m starlight --check --endpoint http://127.0.0.1:8000 --model NAME
   python -m starlight --desktop windows --endpoint http://127.0.0.1:8000 --model NAME
   ```

   Type a task. Pass: a `dry_run` line shows the proposed command, the session
   pauses, and nothing on screen moves.
6. **Live session.** Add `--execute` only in an isolated test window. Check
   that typing `stop` during generation prevents any click, and that a window
   switched in front of the target makes the gate reject the click.

7. **Keyboard and wheel.** In Notepad, with `--execute --commands all`: ask it
   to type a sentence with an accented letter and an emoji, press `ctrl+a`,
   and scroll a long page down and up. Check `ctypes.sizeof(_INPUT)` is 40 on
   64-bit Python (the unit test does this on Windows).
8. **Held keys.** Give a task that uses `hold shift`, then type `stop`. Shift
   must be up afterwards (type a lowercase letter to check).
9. **Takeover.** Move the mouse during a task. The session must pause with
   `takeover` within about a tenth of a second.
10. **Elevated window.** With an administrator window in front, a click must
    end as an unknown outcome, not as confirmed.

Known limits of this adapter:

- Primary display only. A second monitor is ignored.
- No accessibility tree. A click is verified by a visible change in a 32 pixel
  box around it, so a click with no visible effect ends as an unknown outcome.
- A modal dialog is detected only if it becomes the foreground window.
- No macOS or Linux adapter exists yet.

## 1b. macOS desktop adapter

Grant the app that runs Python (Terminal, VS Code, ...) **Screen & System
Audio Recording** and **Accessibility** under System Settings > Privacy &
Security, then restart that app. On macOS 27.3 or later input control may be
listed under "System & App Protection Override" instead; the adapter checks
`CGPreflightPostEventAccess`, which is the call that reflects it.

1. **Capture.** `MacDesktop().capture()`, save with `encode_png`. Pass: the
   whole main display with other apps' windows visible (wallpaper only means
   the permission is missing), `source_wh` in physical pixels (twice the point
   size on a Retina display). If the direct call returns nothing the adapter
   falls back to the `screencapture` tool; force that path with
   `STARLIGHT_MAC_CAPTURE=cli` and check it gives the same picture.
2. **Rate.** Time 50 captures. Direct capture should take a few milliseconds
   each; the tool path about a fifth of a second, which lowers the real
   capture rate.
3. **Coordinates.** In a drawing app, click the four corners and the centre
   with `d.send(Click(0, 0), ((x, y),))` in points. On a second display the
   adapter does nothing useful: main display only.
4. **Input.** Steps 7 to 9 of the Windows list, with `cmd+a` for select all.
   Also check `double` selects a word and `click X Y x3` a line in a text
   editor, and that `scroll ... 0 240` moves the page down.
5. **Secure fields.** Typing into a password field should work; if a secure
   input field has taken over the keyboard, takeover detection may not see
   real key presses.

Known limits: main display only, no accessibility tree, a sheet attached to a
window does not change the foreground window id.

## 1c. Linux desktop adapter (X11)

1. In an Xorg session, repeat capture, coordinate, input and takeover steps.
   Takeover needs libXss; without it `user_idle_s()` returns None and the
   session never pauses on its own.
2. Check colours on a 24-bit and a 30-bit display; only 3 and 4 bytes per
   pixel are handled.
3. Type text with characters that are not on the keyboard layout (for example
   `é` on a US layout). The adapter remaps a spare keycode for these and must
   restore it afterwards (`xmodmap -pke | tail -1` before and after).
4. In a Wayland session the adapter must refuse to start.

## 1d. Voice input in the app

1. **macOS.** Switch Dictation on (System Settings > Keyboard). Start a
   session, press **Mic** and say "focus search". Pass: the Dictation
   indicator appears and the words land in the task box at the caret. Tk
   reports an empty selection to the system, so check that dictating into a box
   that already has text appends rather than overwrites. Press **Stop mic**:
   Dictation must end. With Dictation switched off, macOS should offer to
   enable it.
2. **Windows.** Press **Mic**. Pass: the voice typing bar opens and words land
   in the task box. If nothing opens, the injected Windows+H was ignored: note
   the Windows build.
3. **Any OS, command route.** Put `"voice_command": "<program>"` in the
   settings file (its path is `settings_path()` in `src/starlight/app/session.py`), restart,
   press **Mic**, speak, press **Stop mic**. Pass: the program's output is in
   the box; a program that prints nothing gives "nothing was heard".
4. Pressing Mic during a live `--execute` task pauses it (a click is a
   takeover), like typing a correction does.

## 2. A real inference server

The agent speaks the OpenAI chat-completions format, so it can use vLLM,
SGLang or a hosted API that offers that format.

1. Start the server with a vision model. Check it:
   `python -m starlight --check --endpoint <base> --model NAME` must report
   reached, authorized and a completed stream. A reply that is not a valid
   command is fine at this step.
   Set `--coordinates` to match the model (see the README) before any
   `--execute` run.
2. Set `model` and `context_window` in a config file to match the server.
3. **Token estimate.** `image_patch_px` and the byte-per-token text estimate
   are rough estimates, not a real model's counts. Send one request and compare the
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
   `/v1/chat/completions`. Named providers are covered in section 4.

## 3. Serving with vLLM or SGLang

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

## 4. Hosted providers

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
