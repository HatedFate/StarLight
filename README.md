<p align="center">
  <img src="src/starlight/app/assets/logo_256.png" alt="StarLight logo" width="128">
</p>

# StarLight

StarLight watches one desktop, takes typed instructions and carries them out
one validated command at a time.

The model is served by **vLLM or SGLang**, chosen automatically, on this
machine by default or on a remote server you name. A hosted API (GPT, Claude,
Gemini) can be used instead with your own key.

## Install

Python 3.11 or newer on macOS, Windows or Linux. Nothing else is required.

```
pip install .                 # the `starlight` command and the `starlight-agent` process
pip install ".[fast]"         # optional: JPEG screenshots (smaller uploads)
pip install ".[claude]"       # optional: the Claude provider
pip install ".[vllm]"         # optional, Linux with a GPU: serve a model on this machine
pip install ".[sglang]"       # optional, Linux with a GPU: the alternative engine
```

## The app

StarLight's interface is a text box in the style of the system search bar. It is
native on each OS; the agent behind it is the same Python process everywhere
(`starlight-agent`). See [docs/UI_PLAN.md](docs/UI_PLAN.md).

| OS | Shell | State | Show and hide the text box |
|---|---|---|---|
| macOS | Swift, in `apps/macos` | Built and run | Click the Dock icon, or press Option-Space |
| Windows | C#, in `apps/windows` | Written, never built | Ctrl+Alt+Space, or the tray icon |
| Linux | GTK 4, in `apps/linux` | Written, never run | Start the app again (bind it to a shortcut) |

Type what you want and press Enter. Replies appear under the box. It connects by
itself when it starts and again if the connection drops, and typing always
works: there is no session to start or resume by hand. It starts as a dry run
every time; real input is a switch in Settings. On macOS the token is kept in
the Keychain, and the text box is left out of the screenshots sent to the model.

Build the macOS app:

```
pip install ".[bundle,remote]"
python packaging/build_macos.py        # writes dist/StarLight.app
```

The first launch asks for Screen Recording permission for StarLight; real input
also needs Accessibility. Both are under System Settings > Privacy & Security.
The app is signed for this Mac only; other Macs need a Developer ID signature.

Without a shell, StarLight runs from the command line: see Running the agent.

## Tests

From the project root, with Python 3.11 or newer and nothing installed:

```
python -m unittest discover -s tests -t .
```

The tests drive the real session code against a fake desktop and a scripted
model that live in `tests/sim/`. StarLight itself has no simulation mode: every
way of running it uses a real desktop and a real model.

`--config config.example.json` loads settings. After `pip install -e .` the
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

  protocol/               messages between a PC-side client and a StarLight server
  server/                 the session next to the model (`starlight-server`)
  client/                 the PC's side of a remote session: frame upload, local gate
  brain/conversation.py   one growing prompt per session, for server-held state

  options.py              what the user chose for one run
  bootstrap.py            Options -> config, desktop adapter, model connection
  notices.py              how notices read to a person
  serve/                  launch vLLM or SGLang, here or over ssh

  cli.py                  the command line (`starlight`)
  app/                    what the native shells sit on
    session.py            session thread and saved settings; no GUI code

apps/macos/               the macOS shell (Swift): text box, settings, Dock and shortcut
apps/windows/             the Windows shell (C#, WinUI 3); never built
apps/linux/               the Linux shell (GTK 4); never run
packaging/                build_macos.py builds StarLight.app
docs/TESTING.md           what is tested, and how to test what is not
tests/                    unittest suite (also discoverable by pytest)
  sim/                    test support only: a fake desktop and a scripted model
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
`undo [N]`, `quit`. Touching the mouse or keyboard during a task pauses it (takeover);
`resume` continues.

## Replies and actions

The model answers with one JSON object. Each action is a typed object:

```
{"reply": "Opening Safari.",
 "actions": [{"action": "press", "keys": "cmd+space"},
             {"action": "type", "text": "Safari"},
             {"action": "press", "keys": "enter"}],
 "done": false}
```

- `reply`: a short sentence for the user. It is shown even when actions follow.
- `actions`: up to `max_commands_per_reply` (3), run in order; `[]` when the
  model is only talking. Each is sent only after the one before it was seen to
  take effect; otherwise the rest are dropped and the model is asked again.
- `done`: true when the task is complete once these actions have run.

The actions and their fields are defined once, in `ACTIONS` in
`core/commands.py`. That table makes the JSON schema sent to the model, the
help text in the prompt, and the check of what comes back. With `--server` the
schema goes with every request (`response_format: json_schema`), so vLLM can
only produce valid replies. Text is an ordinary JSON string, so quotes and
backslashes can be typed.

| Action | Fields |
|---|---|
| `move`, `double` | `x`, `y` |
| `click` | `x`, `y`, optional `button` (left, right, middle) and `count` (1 to 3) |
| `drag` | `x`, `y`, `x2`, `y2` |
| `scroll` | `x`, `y`, `dx`, `dy` |
| `type` | `text` |
| `press` | `keys`, such as `cmd+shift+t` |
| `hold`, `release` | `key` (a modifier) |
| `press_element` | `element`: the number of a listed target |
| `open` | `target` |
| `wait` | `ms` |

Each action is turned into one line of the command grammar below, which is what
is checked, sent to the PC and shown to people. Older reply forms are still
read: `"commands"` holding command lines, `{"kind": ...}`, and one command line
with no JSON (`"reply_format": "line"`).

## Commands you type yourself

Some requests need no model. When no task is running, these run at once through
the same gate, are checked the same way, and can be undone:

- A line of the command grammar: `press cmd+t`, `type hello world`,
  `click 500 300` (coordinates are screen points), `open Safari`.
- Plain phrases: `scroll down`, `scroll up 3`, `next tab`, `previous tab`,
  `new tab`, `close tab`, `new window`, `copy`, `paste`, `cut`, `select all`,
  `save`, `find`, `reload`, `redo`, `page down`, `page up`, `escape`.
- `again` repeats the last one. `undo [N]` reverses the last N.

Anything else is a task for the model. `open` followed by more than three
words, or by words such as "my" or "the", is treated as a task. `type` types
everything after it, exactly as written. A command you type yourself is not
held to the list of enabled commands or to the open list, which limit the
model; blocked shortcuts and the screen checks still apply. In a session with a
server the command still makes a round trip to it (no model call), because the
server keeps the record of what was done.

## Targets: finding what can be clicked

On a desktop that supports it (macOS today), each frame captured during a task
comes with a numbered list of things that can be clicked:

- **Controls from the accessibility tree**: the frontmost window's buttons,
  links, fields, checkboxes and menus, its menu bar, and the Dock. Needs the
  Accessibility permission; without it this part is empty.
- **Recognised text** (Apple's Vision framework, fast mode): short pieces of
  text that no control already covers. This is what describes web pages and
  apps without accessibility support.

The model sees up to `max_targets` (40) of them as `#N kind "label" X Y` and
can answer `{"action": "press_element", "element": N}`. Three things use the
list:

1. **By number.** A target chosen by number becomes a click at its centre.
2. **Snapping.** A click by coordinates that lands on, or within `snap_px` (10)
   of, a small listed target is moved to that target's centre.
3. **Second look.** A click by coordinates that matches no listed target gets a
   magnified second look (stateful sessions only): the model is shown the third
   of the screen around the point, enlarged twice, and places the click again.
   One short extra request per such click; `--no-zoom` on the server turns it
   off. If the model says the target is not there, nothing is sent and it is
   asked again.

The list is a hint for aiming, not a check. The gate still compares the pixels
around the target with the newest frame before any click.

## Smooth input

With `smooth_input` (on by default) input is sent at a pace a person can follow:

- The pointer travels to its target instead of jumping: slow at both ends, quick
  in the middle, along a slightly bowed path, in 0.1 to 0.35 s depending on the
  distance.
- A click is a short visible press. A drag moves in a straight, unhurried line.
- Text is typed a character at a time with a slightly uneven rhythm and a longer
  beat after a word. Long text goes in larger pieces, so any text takes under a
  second.
- A scroll arrives in several ticks that shrink, so the page glides to a stop.

Every figure is capped because input is sent on the session's own thread: a stop
waits for the action in progress, at most about a second. The pointer travel
needs to know where the pointer is, which only the macOS adapter reports today;
on Windows and Linux the pointer still jumps, while typing and scrolling are
smooth. `"smooth_input": false` in a config file turns it off.

## The command grammar

The commands follow Freefall's grammar. Coordinates refer to the CURRENT image.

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
  the tests' fake desktop provides one today, so the real adapters do not offer them.
- Each command is verified on a later frame before the next request: a click
  by its target's change, typing by the field's value, everything else by a
  visible change. With no visible change within the deadline the model is told
  the outcome is unknown and looks again; nothing is repeated automatically
  (`"pause_on_unknown": true` pauses instead).
- `undo [N]` (typed by the user, not the model) reverses the last N sent
  commands, newest first: typing by the desktop's undo shortcut, a scroll or
  drag by its opposite, `hold` by `release`. Clicks, key presses and `open`
  have no opposite and are reported as not reversible.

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
4. The parser accepts one reply object (or, in line mode, the first complete
   line). Anything else fails the request, which is retried once.
   A click is first aimed: by a listed target, by snapping, or by a magnified
   second look (see Targets).
5. The gate rechecks revision, window, modal, geometry and target against the
   newest frame, applies the local rules (allowlist, blocked chords, approval),
   then sends the input once.
6. A frame captured after the send must show the expected effect. If the reply
   listed more commands, the next one is sent then. If no effect is seen, the
   outcome is noted as unknown.
7. Before the next request, `after_frames` (3) views of the screen are
   collected `after_frame_gap_ms` (350) apart. The model gets the earlier ones
   at half size, labelled AFTER, and the last one as CURRENT, and is told to
   check that its action did what it intended.

A correction or stop revokes the revision locally before anything is cancelled
on the server. Input that was already sent is never replayed.

## Current limits

- Tested here: the full suite, the agent loop against a model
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
  before typing and dialog detection work only in the tests. A real dialog
  is seen as a changed foreground window or changed pixels.
- Primary display only on every OS.
- Retrieval without an embedding model ranks earlier screens by recency and
  amount of change, not by meaning.
- Not implemented from the catalog: the overlay commands (point, circle,
  arrow, highlight, clear), say, inspect, find, check and the task list.
- The automated tests use a scripted model. That validates control flow only,
  not model quality, speed or cache reuse.
- Real vLLM, SGLang and ssh launch
  have never been run from this code; `vllm serve` is invoked as
  `python -m vllm.entrypoints.cli.main serve`, which was not verified.
- `dry_run` defaults to true.
- Field names differ from the specification in one place: `Geometry` splits
  `scale` into `resize_xy` and `pixels_per_os_unit_xy`.
