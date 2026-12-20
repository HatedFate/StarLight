# StarLight for Windows (C#, WinUI 3)

**Not yet built or run.** This shell was written on macOS against the same agent
protocol as the macOS app and has never been compiled. Expect to fix build errors
the first time. See `docs/UI_PLAN.md`.

It is interface only. The agent is the Python process it starts
(`starlight-agent`, from `pip install "starlight[remote]"`), reached over JSON
lines on stdin and stdout.

## Build

Windows 10 1809 or newer, with the .NET 8 SDK:

```
cd apps\windows\StarLight
dotnet build -c Release
```

## Run

```
pip install "starlight[remote]"
set STARLIGHT_AGENT=starlight-agent
bin\Release\net8.0-windows10.0.19041.0\StarLight.exe
```

- **Ctrl+Alt+Space**, or a click on the tray icon, shows and hides the text box.
- Right-click the tray icon for Settings, Stop and Quit.
- The token is stored in Windows Credential Manager.

## What to check first

1. It compiles.
2. The text box appears, has the acrylic backdrop and rounded corners, and takes typing.
3. Ctrl+Alt+Space and the tray icon toggle it.
4. A screenshot (Win+Shift+S) does not show the text box.
5. Connecting to a StarLight server, a greeting, and a dry-run task.
