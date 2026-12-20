# Native interface

**Status.** The plan below was approved with its recommended decisions.

| Part | State |
|---|---|
| Agent process and shell protocol (`starlight-agent`) | Built and tested |
| macOS shell (Swift) and `StarLight.app` | Built and run on macOS 27 against the real server |
| Windows shell (C#, WinUI 3) | Written, never compiled or run |
| Linux shell (GTK 4) | Written, never run |
| CI that builds all three | Written, never run |
| The Tk interface | Removed. The native shells and the command line are the only interfaces |

What was verified on macOS: the text box renders with the system blur, rounded
corners and shadow; a Dock click on the built app shows and hides it; the
shortcut registers; a greeting and a question were answered by the real model
through it; and the text box is absent from screen captures, so the model does
not see it. Not verified: typing by hand, the shortcut being pressed, the
settings window's controls, and the Keychain (the test used an environment
variable for the token).

Build the macOS app with `python packaging/build_macos.py`. The first time it
runs, macOS asks for Screen Recording permission for StarLight.

## 1. Goal

Replace the Tk interface with a native one on each OS, so the text box looks
and behaves like the system's own: real blur, shadow, live light and dark mode,
and proper keyboard and focus behaviour. Swift on macOS, C# on Windows, GTK on
Linux.

## 2. Why Tk cannot get there

| Wanted | Tk |
|---|---|
| Frosted-glass blur behind the bar | Not available |
| Drop shadow on a borderless window | Not available |
| Follow light/dark changes live | Read once at launch |
| Type in the bar without taking focus from the app being controlled | Not possible: the bar's window must become the active app |
| Keep the bar out of the screenshots sent to the model | Not possible |
| A proper app identity ("StarLight", not "Python") for the Dock and for permissions | Only through a bundler |

The last three are not cosmetic. Today the agent sees its own text box in every
screenshot, and typing in the box changes which app is in front.

## 3. Shape of the solution

Each OS gets a thin native **shell** that is only interface. The agent itself
(capture, safety gate, input, connection to the server) stays in Python and runs
as a background **agent process** that the shell starts and talks to.

```
┌──────────────────────────┐   JSON lines over    ┌─────────────────────────────┐
│ Native shell             │   stdin / stdout     │ starlight agent (Python)    │
│ Swift | C# | GTK         │ ───────────────────► │ app/session.py, unchanged   │
│ text box, replies,       │ ◄─────────────────── │ capture, gate, input,       │
│ settings, permissions    │   events             │ connection to the server    │
└──────────────────────────┘                      └─────────────────────────────┘
```

Why this split:

- **The agent code is already interface-free.** `app/session.py` exposes
  `start`, `say`, `stop`, `approve`, `check`, `end` and emits events. The shell
  protocol is those same calls and events as JSON, so nothing in the agent is
  rewritten three times.
- **One behaviour everywhere.** Auto-connect, auto-resume, reconnect and the
  safety rules live in one place.
- **Each shell stays small** and uses its platform's toolkit fully.
- **On macOS the permissions attach to StarLight.app**, not to "Python" or to
  whichever terminal launched it, because the shell is the parent process.

### The shell protocol (version 1)

One JSON object per line. Shell to agent: `start {settings}`, `say {text}`,
`stop`, `approve`, `end`, `check {settings}`, `set {real_input}`, `quit`.
Agent to shell: `state {connection, mode, reason}`, `reply {text}`,
`proposal {text, needs_approval}`, `done {text}`, `log {line}`,
`error {text, kind}`, `check_result {lines}`. A `hello` exchange carries the
version so a mismatched shell and agent refuse cleanly. The API token is passed
in `start`, held in memory, and never written by the agent.

## 4. What the user sees (all platforms)

**Summoning.** A system-wide shortcut, and the platform's own icon (Dock on
macOS, tray on Windows, tray or launcher on Linux), each toggle the text box.
It stays until toggled again.

**The text box.** One rounded bar in the system's search-bar style: system
material and shadow, system font, a placeholder, the logo at the left, a quiet
status dot at the right.

**Replies.** A panel that grows under the bar, like search results:

| Situation | What the panel shows |
|---|---|
| The model talks | Its text, as it arrives |
| Dry run | "Would click …" with **Do it** and **Dismiss** |
| Needs approval | The action with **Approve** and **Cancel** |
| Working | A one-line status ("Looking", "Clicking Safari") and a **Stop** button |
| Finished | "Done" with the summary |
| You took over | "Paused while you're using the computer" (resumes by itself) |
| Not connected | What is wrong and what to do, with a **Settings** button |

**States** shown by the dot and status line: connecting, ready, working, needs
you, paused, error.

**Settings window** (native preferences): where the model runs, the token
(stored in the OS keychain, not a file), which commands are allowed, real input
on or off, and a **Permissions** pane that shows what is granted and opens the
right system page for what is not. A **Log** tab replaces the current panel.

**First run.** A short guided setup: grant permissions, enter the server
address and token, check the connection.

## 5. macOS (Swift, AppKit)

| Piece | Approach |
|---|---|
| Text box window | A borderless floating panel with the system blur material and shadow. It takes the keyboard **without** making StarLight the active app, so the app being controlled stays in front. |
| Kept out of screenshots | The window is marked as not shareable, so screen capture does not include it. |
| Summoning | Dock icon click, a global shortcut (default ⌥Space, changeable), and a menu-bar item. |
| Light and dark | Automatic, live. |
| Settings, first run | SwiftUI inside AppKit windows. |
| Token | Keychain. |
| Voice | The system speech recogniser, with the microphone and speech permission prompts. |
| Agent process | Bundled inside `StarLight.app`, started as a child. |
| Build | Swift Package Manager; a script assembles `StarLight.app`. Buildable on this Mac (Swift 6.4, no full Xcode needed). |

To verify during the build, not assumed: the exact blur material to use on
macOS 26 and 27 (the new glass effect versus the older visual-effect view), and
that a non-shareable window is excluded by the capture call the agent uses.

## 6. Windows (C#, .NET, WinUI 3)

| Piece | Approach |
|---|---|
| Text box window | Borderless, always on top, with the system acrylic or Mica backdrop, rounded corners and shadow. |
| Kept out of screenshots | Excluded from capture through the window's display-affinity setting. |
| Summoning | Tray icon click and a global shortcut (default Ctrl+Alt+Space, changeable). Windows has no Dock; clicking the taskbar icon also toggles. |
| Focus | Windows cannot type into a window without activating it, so the shell remembers the previous foreground window and restores it when the box closes or a task starts. |
| Token | Windows Credential Manager. |
| Voice | The system speech recogniser; needs the app packaged with an identity (MSIX). |
| Agent process | A bundled executable started as a child. |
| Build | `dotnet publish`. Cannot be built or run on this Mac. |

## 7. Linux (GTK 4 with libadwaita)

| Piece | Approach |
|---|---|
| Text box window | A borderless GTK window styled to the desktop's theme. Blur depends on the compositor and is not guaranteed. |
| Summoning | A tray icon where the desktop has one, and a global shortcut through the desktop portal. |
| Language | Python with PyGObject, so the shell can use the agent directly without a second process. |
| Limits | On Wayland, an app cannot place its own window or keep it on top on GNOME; that needs a layer-shell protocol (KDE, wlroots) or a GNOME extension. The agent's own screen control on Linux is X11-only today, so X11 comes first. |

Linux is the weakest fit and the lowest priority.

## 8. Order of work

1. **Shell protocol and agent process** (`starlight agent`): the JSON-lines
   service over `app/session.py`, with tests. Useful on every OS.
2. **macOS shell**: the text box and reply panel, Dock and shortcut toggle,
   auto-connect, then settings, permissions pane, keychain and first run.
   Built and checked on this Mac at each step.
3. **macOS bundle**: `StarLight.app` with the agent inside; permissions
   verified against the bundle.
4. **Windows shell**, written against the same protocol. Compiled in CI on a
   Windows runner; needs a Windows machine to try.
5. **Linux shell.**
6. **Remove the Tk interface** once the native shell for an OS is in place.
7. Later, separately: voice through the native recognisers; an on-screen
   pointer that shows where the agent is about to click.

## 9. Decisions to approve

| # | Decision | Recommended | Alternative |
|---|---|---|---|
| U1 | How shell and agent connect | Agent as a child process, JSON lines over stdin/stdout | A local socket (lets the agent outlive the shell; more moving parts) |
| U2 | Keep Python for capture and input, or rewrite natively | Keep Python for now | Rewrite capture and input in Swift and C# later. Better capture on macOS, but three copies of the safety-critical code |
| U3 | macOS UI toolkit | AppKit for the text box panel, SwiftUI for settings | All SwiftUI (simpler code, less control over the panel's focus behaviour) |
| U4 | Windows UI toolkit | WinUI 3 | WPF (older, easier to ship unpackaged, no Mica without extra work) |
| U5 | Linux toolkit and language | GTK 4 + libadwaita in Python | Qt; or skip Linux until its screen control supports Wayland |
| U6 | Default shortcut | ⌥Space on macOS, Ctrl+Alt+Space on Windows | Any other; ⌘Space is the system's own |
| U7 | Where the text box appears | Centred, upper part of the screen, draggable, position remembered | Bottom centre above the Dock |
| U8 | Menu-bar and tray icon | Yes, with the same menu | Dock or shortcut only |
| U9 | Tk interface | Remove per OS once its native shell exists | Keep as a fallback |
| U10 | Order | macOS first, then Windows, then Linux | Windows first |
| U11 | Where the shells live | `apps/macos`, `apps/windows`, `apps/linux` in this repository | Separate repositories |
| U12 | Compile checks for Windows and Linux | Add CI that builds all three on each push | None; build by hand |

## 10. Risks and unknowns

- **I can build and run only the macOS shell here.** The Windows and Linux
  shells would be written without being run until someone tries them on those
  systems. CI can confirm they compile, not that they behave.
- **Distribution on macOS** needs a Developer ID signature and notarisation for
  other people's Macs; without it the app opens only after a manual override.
- **Bundling Python** inside the app adds roughly 30 MB and a build step.
- **Typing without activating the app** is standard on macOS; on Windows it is
  emulated by restoring the previous window, which can flicker.
- **Blur on Linux** varies by desktop and may be absent.
- **The Tk interface has been removed** (decision U9, taken further than planned:
  on every OS, not only where the native shell is verified). Until the Windows
  and Linux shells have been built and tried, those systems have the command
  line only.
