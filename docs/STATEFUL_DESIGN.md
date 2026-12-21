# Stateful design

**Status: first version implemented** (decision D1, option A, and the recommended
values for the other decisions). Section 8 says what was built, what was left out
and what is still unproven.

## Using it

On the GPU node, with vLLM already serving the model on localhost:

```
pip install "starlight[server]"
export STARLIGHT_TOKEN=...            # any long random string
starlight-server --endpoint http://127.0.0.1:8000 --model qwen-vl \
  --coordinates norm1000 --context-window 32768 --token-env STARLIGHT_TOKEN
```

On the PC:

```
pip install "starlight[remote]"
ssh -N -L 8700:127.0.0.1:8700 you@node          # leave running
export STARLIGHT_TOKEN=...            # the same string
starlight --desktop auto --server ws://127.0.0.1:8700 --token-env STARLIGHT_TOKEN
```

In the app, choose **StarLight server (stateful)**, enter the address, and put the
token in **Server token**.

## 1. What changes

Today the PC does everything and calls the model with one independent request
per step. In the stateful design the PC becomes a thin client. It streams the
screen to a StarLight server that runs next to the model, and gets commands
back over one long-lived connection. The server holds the session, including
the model's state, for as long as the desktop session lasts.

```
        PC (client)                              GPU node (server)
 ┌──────────────────────────┐   WebSocket   ┌──────────────────────────────┐
 │ capture ──► changed frames ─────────────►│ frame memory                 │
 │ you ─────► task/fix/stop ───────────────►│ session controller           │
 │                          │               │ conversation + model session │
 │ local gate ◄── command ◄─────────────────│ command parser               │
 │   │                      │               │        ▲                     │
 │   ▼                      │               │        │ localhost           │
 │ mouse + keyboard         │               │      vLLM (model)            │
 │ receipt ────────────────────────────────►│                              │
 └──────────────────────────┘               └──────────────────────────────┘
```

## 2. Who does what

| Stays on the PC | Moves to the server |
|---|---|
| Screen capture; sending changed frames | Frame memory, history selection |
| Final check before input: is the target unchanged on the newest frame? | Session controller (the state machine) |
| Stop, takeover detection, releasing held keys | The conversation and the model session |
| Approvals, blocked shortcuts, the open allowlist | Parsing the model's reply |
| Mouse and keyboard input | Verifying an action on later frames |
| The app window and command line | Retrieval and any helper models |

Three rules do not change:

- **Nothing reaches the mouse or keyboard without the local gate.** The server
  proposes; the PC decides.
- **Stop is local and instant.** It works with the network unplugged.
- **The PC owns the revision number.** Every command carries the revision it
  was made under; the PC rejects any other. A stop bumps it locally first and
  tells the server second.

## 3. How the existing code maps

The controller already talks to the rest of the system only through events in
and effects out, so the split follows that seam.

| Today (one process) | Stateful design |
|---|---|
| `FrameEvent` from the capture loop | `frame` message from the client |
| `Instruction`, `Correction`, `Stop`, `Resume` | messages from the client |
| `Dispatch` effect → `gate.dispatch()` → `ReceiptEvent` | `command` message → client gate → `receipt` message |
| `RequestRefresh` effect | `need_frame` message |
| `Notify` effect | `notice` message (shown in the app) |
| `gate.revoke()` / `block()` called by the controller | client gate does it itself on stop; server sends `revoke` when it abandons a proposal |
| `ContextBuilder` rebuilds the prompt every step | a conversation that only grows (section 5) |

Unchanged and reused: `core/` (records, grammar, config), `capture/`, the OS
adapters, the gate's checks, `brain/controller.py` logic, `providers/`.

New: `protocol/` (wire messages), `server/` (connection handling, model
session), `client/` (connection, frame sender). The current all-on-the-PC mode
stays as a second way to wire the same parts; it is still needed for hosted
APIs and for tests.

## 4. The connection

One WebSocket per desktop session. Text messages are JSON; frames are binary
(a small JSON header, then the image bytes).

| Direction | Message | Carries |
|---|---|---|
| PC → server | `hello` | protocol version (2), token, display size, enabled commands, whether the desktop lists targets |
| PC → server | `frame` | frame id, capture time, window id, image |
| PC → server | `instruct`, `correct`, `stop`, `resume`, `approve` | text where relevant; current revision |
| PC → server | `undo` | how many sent commands to reverse; the desktop's undo shortcut |
| PC → server | `direct` | command lines the user typed, to run without the model |
| PC → server | `receipt` | action id, outcome (sent, rejected + reason, unknown) |
| server → PC | `welcome` | session id, accepted settings |
| server → PC | `command` | action id, revision, the frame id it was decided on, the command line |
| server → PC | `need_frame` | ask for a fresh frame now |
| server → PC | `notice` | status and messages for the user |
| either | `bye` | reason |

The PC keeps the last few frames it sent, by id, so it can compare the frame a
command was decided on with its newest frame without asking the server.

**If the connection drops:** the PC pauses at once, releases held keys and
rejects anything still in flight. The server keeps the session for a short
grace period so a reconnect can resume, then discards it.

## 5. The model session (where the state lives)

The prompt becomes one conversation that only ever grows:

```
system:     instructions and command grammar          (never changes)
user:       TASK ... + frame 1
assistant:  click 320 180
user:       result: confirmed + frame 2
assistant:  type "MIT"
...
```

Each step adds one frame and a line or two. Everything before it is already
computed and held by the server, so a step costs only what is new.

Two limits follow from keeping frames in the conversation:

- **The context fills up.** Each frame costs roughly 1,400 tokens at the
  current size. The server keeps a window of recent frames and, when the
  context passes a threshold, starts a fresh model session seeded with the
  task, a text summary of actions so far and the latest frames.
- **State costs GPU memory** while a session is open, even when idle.

How the server holds that state has two options; see decision D1.

## 6. Repository and packaging

One repository, two installable parts.

```
src/starlight/
  core/       shared: records, command grammar, config
  protocol/   shared: wire messages and version            (new)
  client/     capture, gate, OS adapters, app, connection  (mostly existing code, moved)
  server/     frame memory, controller, model session      (existing logic + new shell)
```

- `pip install starlight` on the PC; `pip install "starlight[server]"` on the node.
- Entry points: `starlight` and `starlight-agent` (client), `starlight-server`.
- The layer test is extended: `client` and `server` may import `core` and
  `protocol`, never each other.

## 7. Decisions

D1 was approved as recommended (option A first). The others were taken at their
recommended values without an explicit decision; say if any should change.
D9 is not implemented yet (see section 8).

| # | Decision | Recommended | Why / alternative |
|---|---|---|---|
| D1 | How the server holds model state | **A first:** stock `vllm serve` on the node; the StarLight server talks to it on localhost with the append-only conversation and a session id, so vLLM's cache holds the state. **B later:** embed vLLM's engine in the server and use its streaming-input sessions for pinned state. | A works on stock vLLM today and is measurable. With A the state can be evicted under memory pressure (a step gets slower, not wrong). B is what "fully stateful" strictly means, but whether its image path works is unverified and it ties us to vLLM internals. |
| D2 | Transport | WebSocket, using the `websockets` package | StarLight has no required dependencies today. Hand-writing WebSocket framing is avoidable risk. This makes `websockets` required for remote mode only. |
| D3 | Encryption and login | Server binds to localhost; reach it through an SSH tunnel; plus a shared token in `hello` | No certificates to manage. Alternative: TLS reverse proxy plus token, for shared nodes. |
| D4 | What frames are uploaded | Only frames that differ from the last one sent, plus one every 2 s, plus any the server asks for. JPEG quality 70, long edge 1280, at most 4 a second. | Keeps upload small. JPEG needs Pillow on the PC, which becomes required for remote mode. |
| D5 | Frames kept in the model's context | The 3 most recent, plus the text history of every action | More frames give the model more memory and fill the context faster. |
| D6 | When to start a fresh model session | When the context passes 70% of the model's limit | Seeded with the task, a text summary and the latest frames. One slower step each time. |
| D7 | Commands per model reply | Up to 3 (`max_commands_per_reply`), each sent only after the one before it was seen to take effect; the rest are dropped otherwise. Changed on 20 December 2026 from "one". | Fewer model calls on easy sequences. Later commands use coordinates chosen before the screen changed, so the prompt asks for a list only when that does not matter. |
| D16 | What the model sees after an action | 3 views about 350 ms apart: two at half size, then the full current frame | Lets the model compare the result with its intent. Costs about 0.7 s and roughly half as many image tokens again per step. |
| D18 | What the model writes | Typed action objects (`{"action": "click", "x": .., "y": ..}`) defined in one table that makes the schema, the prompt help and the check | Replaces command strings inside JSON, which needed two grammars kept in step and could not carry quotes. The command line stays as the internal and wire form. |
| D19 | Commands the user types | Recognised on the PC, sent as `direct`, run by the server through the usual queue, gate and effect check, with no model call | The server keeps the history that undo uses, so the round trip is kept. The PC decides what it trusts: for 10 s the typed commands are exempt from the enabled list and the open list. |
| D20 | Targets | The PC lists controls (accessibility tree) and recognised text with each frame captured during a task. They are hints: chosen by number or snapped to, they become plain clicks, and the gate's pixel check still decides. | A partial list must not be able to block typing or clicks, which the strict element checks (kept for complete lists) would do. |
| D21 | Second look | Before a click aimed by coordinates alone, one extra request with a magnified crop; the answer replaces the coordinates; not added to the conversation | A general model is tens of pixels off on a full screen and close on a crop. The crop comes from the frame the server already has, enlarged twice, so no new message is needed; it holds no more detail than that frame. |
| D17 | An action whose effect is not seen | The model is told and looks again; no pause, no replay | Pausing stopped the loop after one action. Nothing yet limits repeats. |
| D8 | Where an action is verified | Server, from the frames that follow. The PC's gate still does the before-input check locally. | Keeps the logic in one place; costs one frame upload per action. |
| D9 | Disconnect | PC pauses immediately. Server keeps the session 60 s for a reconnect, then discards it. | |
| D10 | Sessions per server | One at a time; a second client is refused | Simplest and safest for GPU memory. Multi-user is a later change. |
| D11 | What the server stores | Frames and conversation in memory only, cleared when the session ends. Nothing written to disk. | Matches today's behaviour. |
| D12 | Current local mode | Keep it, unchanged | Needed for hosted APIs (GPT, Claude, Gemini), which cannot hold our state, and for tests. |
| D13 | Names and port | Command `starlight-server`; port 8700; protocol version 1, checked on connect | |
| D14 | Timeouts | Step deadline 10 s; effect deadline 2 s; frame must be under 500 ms old at the gate (all as today) | Network delay now counts against the 500 ms. May need raising after measurement. |
| D15 | Default model and coordinates | None hard-coded; set per deployment (for example Qwen3-VL with `norm1000`) | |

## 8. What was built, left out, and still unproven

**Built and tested** (a full session between a server and a PC-side client over a
real WebSocket, against a scripted model):

- `protocol/`: the messages in section 4, with a version check.
- `server/`: the session controller with a remote gate, one session at a time,
  token check, `starlight-server`.
- `client/remote.py`: frame upload (changed frames, a 2 s heartbeat, frames on
  request, settle on the PC), the local gate, local stop, takeover.
- Conversation mode (`brain/conversation.py`): each request repeats the last and
  adds one turn; it starts afresh past 70% of the context, carrying the task, a
  text summary and the latest frames. It can also be used without the server
  (`"conversation": true` in a config file).
- `--server` on the command line and a "StarLight server" choice in the app.
- Run once for real: the macOS client streamed the live screen to a server in
  another process, in dry-run mode.

**Left out of this version:**

- **Reconnect (D9).** A dropped connection ends the session on both sides; the PC
  pauses and releases held keys at once. There is no 60 s grace period yet.
- **Pinned model state (D1, option B).** State is held by vLLM's cache, which may
  evict it under memory pressure.
- **Moving existing code into `client/` and `server/` folders.** The new packages
  reuse `capture/`, `act/`, `safety/` and `brain/` where they are; only the new
  code lives in `client/`, `server/` and `protocol/`.
- **Connection check for the model behind the server.** The app's check confirms
  the StarLight server accepts a session, not that its model answers.

**Run for real since (20 December 2026):** sessions against Qwen3-VL-8B on vLLM
on a B200 node, through the server and an SSH tunnel, from the macOS app with
real input switched on. vLLM accepts the `session_id` and image `uuid` fields
and the reply schema. That check found that quoted text made `type` impossible
under the schema; text is now written bare.

Checked against the real model on 21 December 2026, with a real screenshot
and no input sent: the typed-action schema is accepted and replies arrive in
about 0.3 s; text recognition finds targets on the live screen in about 25 ms;
a second look brought an aim that was 28 and 14 pixels off to within 1 pixel,
in 0.36 s.

**Still unproven:**

- The accessibility-tree reader has never run: it needs the Accessibility
  permission, which only the installed app has.
- In the one real check, the model clicked by coordinates although its target
  was in the list. Snapping still used the list; whether the model will choose
  by number is open.
- No full task has been run on a real desktop with command lists, the three
  after-action views, undo, typed commands, targets or the second look.
- How much of each request vLLM serves from its cache, and how much time that
  saves, is unmeasured (`cached_tokens` is available with
  `--enable-prompt-tokens-details`).
- The PC's and the server's clocks are aligned once, at connect, with an error of
  about one network delay. The before-input freshness check uses the PC's clock
  only, so safety does not depend on it.
- Upload size on a real link, and its effect on step time, are unmeasured.
- Each request to vLLM re-sends every frame in the conversation over localhost.
  That is the cost of option A.

## 9. What comes next

1. On a real node: run a session against vLLM and compare step time and cached
   tokens with the non-stateful mode. This decides whether option B is worth it.
2. Reconnect with a grace period (D9).
3. A model check behind the server's connection check.
4. If measurements justify it: pinned model state (D1, option B).
