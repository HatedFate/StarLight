# StarLight

StarLight watches one desktop, takes typed instructions and executes one
validated command per model request.

The model is served by **vLLM or SGLang**, chosen automatically, on this
machine by default or on a remote server you name. A hosted API (GPT, Claude,
Gemini) can be used instead with your own key. An offline simulator (a fake
desktop and a scripted model) needs no API key, GPU or desktop permission.

## Install

Python 3.11 or newer on macOS, Windows or Linux. Nothing else is required.

```
pip install .                 # the `starlight` command and the `starlight-app` window
pip install ".[fast]"         # optional: JPEG screenshots (smaller uploads)
pip install ".[claude]"       # optional: the Claude provider
pip install ".[vllm]"         # optional, Linux with a GPU: serve a model on this machine
pip install ".[sglang]"       # optional, Linux with a GPU: the alternative engine
```

## The app

```
starlight-app                 # or: python -m starlight.app
```

One window: choose where the model runs (the offline simulator, a server that
is already running, a hosted API, or launch vLLM/SGLang), press **Check
connection**, then **Start session** and type a task. A line typed during a
task corrects it. **Stop** or Esc pauses; **Resume** and **Approve** continue.
The app starts as a dry run every time; real input needs the checkbox and a
confirmation. An API key typed into the window stays in memory and is never
saved; the other fields are remembered. The thumbnail and the app icon are
blank placeholders for now.

### Voice input

The task box is for typing by default. **Mic** turns speech into text in the
same box, so it can be read and edited before **Send**; **Stop mic** or Send
ends listening. The app never records audio itself:

| OS | What Mic does | Needs |
|---|---|---|
| macOS | Starts the system's Dictation for the task box | Dictation switched on in System Settings > Keyboard |
| Windows | Opens voice typing (the Windows key + H shortcut) | "Online speech recognition" switched on |
| Linux | Nothing built in; says so | A `voice_command` (below) |

Siri has no API that gives an app a transcript; Dictation is the system
speech-to-text an app can start. On any OS, set `voice_command` in the settings
file to a program that listens and prints what it heard (a whisper.cpp or Vosk
script, for example). Mic then runs it and puts its output in the box; a second
press asks it to finish.

None of the system routes has been spoken into yet. On macOS the app can reach
Dictation (checked), but whether the words land correctly in the Tk text box
is untested; on Windows the injected shortcut is untested.

The window uses Tk, which ships with Python on Windows and macOS. On Linux
install it once: `sudo apt install python3-tk` (Debian, Ubuntu) or
`sudo dnf install python3-tkinter` (Fedora).

To build a double-clickable app for the OS you are on:

```
pip install ".[bundle]"
python packaging/build_app.py
```

This writes `dist/StarLight.app` on macOS, `dist/StarLight/StarLight.exe` on
Windows, and `dist/StarLight/StarLight` plus a `starlight.desktop` menu entry
on Linux. A bundle can only be built on the OS it is for. The macOS bundle is
not notarized: on another Mac, open it the first time with right-click > Open.
On macOS the app itself needs Screen Recording and Accessibility permission
(System Settings > Privacy & Security) before it can watch or control the
screen.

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

The application is layered. Each layer imports only the ones above it in this
list, and `tests/test_layout.py` fails if that is broken.

```
src/starlight/
  core/                   shared vocabulary; no I/O, imports nothing else
    records.py            immutable records: Frame, Request, Delta, Action, Receipt, commands
    config.py             every tunable parameter and its default
    commands.py           strict one-line command parser
    keys.py               key names shared by the parser and every adapter
    clock.py              system clock and a fake clock for tests
    metrics.py            latency samples, counters, id-only event log

  capture/                what the screen shows
    capturer.py           capture worker and its pacing
    memory.py             latest frame, bounded ring, retrieval
    imaging.py            encoding, thumbnails, differences, resizing
  act/                    what the OS can be told to do
    desktop.py            desktop adapter interface and coordinate transform
    verify.py             expected effect of a command, and whether a frame shows it
    adapters/base.py      turns one command into OS events; tracks held keys and buttons
    adapters/             windows.py, macos.py, linux.py (X11): capture and input per OS
  providers/              what the model says
    model.py              request building, SSE decoding, tagged deltas
    http.py               OpenAI-compatible streaming transport
    hosted.py, claude.py  GPT, Gemini and Claude

  safety/gate.py          last check before any input is sent; owns the revision
  brain/                  the session state machine
    controller.py         the only place session state changes
    context.py            prompt construction and size limits
    events.py             events in, effects out

  runtime.py              one running session: workers, event routing, effects
  check.py                connectivity check
  sim/                    the offline simulator
    desktop.py            simulated desktop: a field, a button, a dialog
    policies.py           scripted stand-ins for a vision model
    model.py              a scripted model behind the OpenAI streaming format, and its HTTP server

  protocol/               messages between a PC-side client and a StarLight server
  server/                 the session next to the model (`starlight-server`)
  client/                 the PC's side of a remote session: frame upload, local gate
  brain/conversation.py   one growing prompt per session, for server-held state

  options.py              what the user chose for one run
  bootstrap.py            Options -> config, desktop adapter, model connection
  notices.py              how notices read to a person
  serve/                  launch vLLM or SGLang, here or over ssh

  cli.py                  the command line (`starlight`)
  app/                    the window (`starlight-app`)
    session.py            session thread and saved settings; no GUI code
    window.py             the Tk window
    voice.py              voice input for the task box

packaging/                build a double-clickable app for this OS
docs/TESTING.md           what is tested, and how to test what is not
tests/                    unittest suite (also discoverable by pytest)
```

To add something: a new command touches `core/records.py`, `core/commands.py`,
`act/verify.py`, `safety/gate.py` and `act/adapters/base.py`. A new OS is one
file in `act/adapters/` plus a line in `bootstrap.make_desktop`. A new hosted
provider is one entry in `providers/hosted.py`. A new front end fills in an
`Options` and calls `bootstrap`.

## Serving the model

Serving on this machine needs `pip install ".[vllm]"` or
`pip install ".[sglang]"` (Linux with a GPU). Neither engine is published for
native Windows or macOS; there, serve through `--host`, `--endpoint` or
`--provider`.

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

To use a model on another machine (for example Qwen on a B200 node), see
[docs/REMOTE_SERVER.md](docs/REMOTE_SERVER.md).

### Stateful mode: the session on the server

Instead of calling the model from the PC, the PC can stream the screen to a
StarLight server that runs next to the model and holds the whole session. The
PC keeps only capture, the safety gate and input. See
[docs/STATEFUL_DESIGN.md](docs/STATEFUL_DESIGN.md).

```
starlight-server --endpoint http://127.0.0.1:8000 --model NAME --token-env TOKEN   # on the node
starlight --desktop auto --server ws://127.0.0.1:8700 --token-env TOKEN            # on the PC
```

This needs `pip install "starlight[server]"` on the node and
`pip install "starlight[remote]"` on the PC. It has been tested against a
scripted model only.

Engine choice: `--engine vllm|sglang` wins; otherwise the only installed
engine is used; if both are installed, vLLM.

Remote launch uses your `ssh` client with key or agent authentication. The
server binds to 127.0.0.1 on the remote machine and is reached through an ssh
tunnel. Arguments after `--` go to the engine unchanged (quantization,
speculative decoding, memory limits).

## Checking the connection

Before a session, send one tiny request through the same client the agent
uses. It reports whether the server was reached, whether the key was accepted
and whether a reply streamed back, with the server's own error message:

```
python -m starlight --check --endpoint http://HOST:8000 --model NAME
python -m starlight --check --endpoint https://HOST --key-env MY_KEY --model NAME
python -m starlight --check --provider gpt --model MODEL
python -m starlight --check --model org/name --host me@gpu1     # launch, check, stop
```

The image in this request is synthetic; no screenshot is sent.

## Running the agent

```
python -m starlight --desktop auto --model org/name                  # launch locally
python -m starlight --desktop auto --model org/name --host me@gpu1   # launch remotely
python -m starlight --desktop auto --endpoint http://HOST:8000 --model NAME
python -m starlight --desktop auto --provider claude
python -m starlight --desktop auto --provider gpt --model MODEL --reasoning-effort none
python -m starlight --desktop auto --provider gemini --model MODEL --coordinates norm1000
```

`--desktop auto` picks the adapter for this OS (`windows`, `macos` or `linux`).

Provider keys are read from `OPENAI_API_KEY`, `ANTHROPIC_API_KEY` or
`GEMINI_API_KEY`, from another variable with `--key-env NAME`, or from a file
with `--key-file PATH`. Keys are never read from the config file, logged or
printed. Claude uses the official SDK (`pip install ".[claude]"`), defaults to
`claude-opus-5-5`, and can also use an `ant auth login` sign-in instead of a
key. **With a provider, screenshots of your desktop are sent to that
provider.**

All of these are dry runs: proposals are shown and nothing is sent. `--execute`
sends input. Follow `docs/TESTING.md` before using it.

| Option | Effect |
|---|---|
| `--commands basic\|all\|LIST` | What the model may use. `basic` is click, wait, done. `all` adds move, double, drag, scroll, type, press, hold, release. |
| `--allow-open TARGET` | Lets `open` launch this app or location (repeatable). Nothing can be opened otherwise. |
| `--coordinates pixel\|norm1000` | What the model answers in. Qwen3-VL, Holo2 and Gemini use a 0-1000 grid; UI-TARS-1.5, GPT and Claude use pixels. A wrong setting clicks the wrong place. |
| `--max-edge N` | Long edge of the image sent to the model (default 1280). |
| `--history` | Attach relevant earlier screens to every task. `recall <task>` does it for one task. |

While it runs, type a task, or `fix <text>`, `stop`, `resume`, `approve`,
`quit`. Touching the mouse or keyboard during a task pauses it (takeover);
`resume` continues.

## Commands

One command per line, following Freefall's grammar. Coordinates refer to the
CURRENT image.

```
move X Y                click X Y [left|right|middle] [xN]     double X Y
drag X1 Y1 X2 Y2        scroll X Y DX DY                        wait MS
type "text"             press KEY[+KEY]                         hold KEY | release KEY
focus #N                press #N                                type #N "text"
open "target"           done "summary"
```

- `scroll`: DX, DY are image pixels, positive is right and down, 120 is one
  wheel notch.
- `press`: chords such as `ctrl+l`, `cmd+shift+t`. `blocked_chords` in the
  config are never sent (quit, close window, lock by default); chords listed in
  `confirm_keys` wait for `approve`.
- `type`: printable text only; Enter and Tab go through `press`. With an
  element list the focused field must be the one the model saw.
- `hold`: modifier keys only. Every stop, pause and exit releases what is held.
- `focus #N`, `press #N`, `type #N`: need an accessibility element list. Only
  the simulator provides one today, so the real adapters do not offer them.
- Each command is verified on a later frame before the next request: a click
  by its target's change, typing by the field's value, everything else by a
  visible change. No visible change within the deadline pauses the session
  with an unknown outcome and nothing is repeated. `scroll` is the exception:
  it is noted as "no visible change" and the session continues.

## Frames and efficiency

- Capture runs at `capture_hz` during a task and `capture_idle_hz` otherwise.
- A displaced frame is kept as history when the whole screen changed a little
  or one small area changed a lot (a checkbox, a caret).
- With `settle_max_ms` set (400 in live mode), a decision waits for two
  consecutive frames that look alike, so the model does not see a half-drawn
  page.
- HISTORY labels are constant; ages are listed after the images. The prompt up
  to and including a HISTORY image is identical between requests, so the engine
  can reuse its KV blocks.
- Images go as JPEG when Pillow is installed (`pip install ".[fast]"`), else PNG.
- The next connection to the model server is opened while the current request
  runs, so a request does not wait for a TCP and TLS handshake.

## How a step works

1. An instruction puts the session in READY and asks for a fresh frame.
2. The controller freezes that frame, builds the prompt and starts one request.
3. Later frames replace the latest slot. They never restart generation.
4. The parser accepts the first complete line. Anything else fails the request.
5. The gate rechecks revision, window, modal, geometry and target against the
   newest frame, applies the local rules (allowlist, blocked chords, approval),
   then sends the input once.
6. A frame captured after the send must show the expected effect before the
   next request starts. Otherwise the session pauses with an unknown outcome.

A correction or stop revokes the revision locally before anything is cancelled
on the server. Input that was already sent is never replayed.

## Current limits

- Tested here: the full suite, the simulator, the agent loop against a model
  server in another process over a non-loopback address, and the transport
  against the real OpenAI and Gemini endpoints up to their key check. No real
  key, GPU server or model was available, so no real model reply has been
  parsed.
- The app is tested through its window on macOS, and the macOS bundle was built
  and started. The Windows and Linux bundles have not been built.
- macOS adapter: geometry, foreground window, idle time and image scaling are
  tested. Screen capture and input need permissions and have not been run.
- Windows and Linux adapters have never been executed. Linux is X11 only;
  Wayland is refused.
- No adapter has an accessibility tree yet, so element commands, focus checks
  before typing and dialog detection work only in the simulator. A real dialog
  is seen as a changed foreground window or changed pixels.
- Primary display only on every OS.
- Retrieval without an embedding model ranks earlier screens by recency and
  amount of change, not by meaning.
- Not implemented from the catalog: the overlay commands (point, circle,
  arrow, highlight, clear), say, inspect, find, check and the task list.
- Offline, the model is a scripted policy. That validates control flow only,
  not model quality, speed or cache reuse.
- Real vLLM, SGLang and ssh launch
  have never been run from this code; `vllm serve` is invoked as
  `python -m vllm.entrypoints.cli.main serve`, which was not verified.
- `dry_run` defaults to true. The simulator turns it off for its fake desktop.
- Field names differ from the specification in one place: `Geometry` splits
  `scale` into `resize_xy` and `pixels_per_os_unit_xy`.
