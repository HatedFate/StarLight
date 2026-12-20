"""The StarLight window, in Tk (standard library, so the app needs nothing installed).

Layout, top to bottom: header with the thumbnail and status; where the model
runs; what it may do; the session buttons; the task line; the activity log.
The thumbnail is a blank placeholder for now.
"""
from __future__ import annotations

import queue
import tkinter as tk
from tkinter import messagebox, ttk

from .. import __version__
from .session import SOURCE_LABELS, SOURCES, Session, Settings
from .voice import make_voice

THUMBNAIL_WH = (192, 120)
PROVIDERS = ("gpt", "claude", "gemini")
STATUS = {"": "No session running. Press Start session.", "idle": "Ready for a task", "ready": "Looking at the screen",
          "generating": "Deciding", "checking": "Checking the target", "waiting": "Waiting",
          "verifying": "Confirming the result", "paused": "Paused", "closed": "Session ended"}


class Window:
    def __init__(self, root: tk.Tk, settings: Settings | None = None) -> None:
        self.root = root
        self.settings = settings or Settings.load()
        self.events: queue.Queue = queue.Queue()
        self.session = Session(lambda kind, text: self.events.put((kind, text)))
        self.running = False
        self.mode = ""
        self.listening = False
        self.voice = make_voice(self.settings.voice_command,
                                lambda text: self.events.put(("voice", text)),
                                lambda error: self.events.put(("voice_done", error or "")))

        root.title("StarLight")
        root.minsize(560, 640)
        self._icon = tk.PhotoImage(width=64, height=64)      # blank icon for now
        try:
            root.iconphoto(True, self._icon)
        except tk.TclError:
            pass
        self._build()
        self._load_fields()
        self._refresh()
        root.protocol("WM_DELETE_WINDOW", self.close)
        root.bind("<Escape>", lambda _event: self.on_stop())
        self._poll()

    # ---- construction -------------------------------------------------
    def _build(self) -> None:
        root = self.root
        outer = ttk.Frame(root, padding=12)
        outer.pack(fill="both", expand=True)
        outer.columnconfigure(0, weight=1)

        header = ttk.Frame(outer)
        header.grid(row=0, column=0, sticky="ew")
        header.columnconfigure(1, weight=1)
        self.thumbnail = tk.Canvas(header, width=THUMBNAIL_WH[0], height=THUMBNAIL_WH[1],
                                   highlightthickness=1, highlightbackground="#9a9a9a",
                                   background="#ffffff")
        self.thumbnail.grid(row=0, column=0, rowspan=2, padx=(0, 12))
        ttk.Label(header, text="StarLight", font=("TkDefaultFont", 18, "bold")).grid(
            row=0, column=1, sticky="sw")
        self.status = ttk.Label(header, text="")
        self.status.grid(row=1, column=1, sticky="nw")

        self.vars = {name: tk.StringVar() for name in
                     ("source", "server", "endpoint", "model", "provider", "api_key", "key_env", "host",
                      "commands", "coordinates", "task")}
        self.execute = tk.BooleanVar(value=False)
        self.history = tk.BooleanVar(value=False)

        model = ttk.LabelFrame(outer, text="Model", padding=8)
        model.grid(row=1, column=0, sticky="ew", pady=(12, 0))
        model.columnconfigure(1, weight=1)
        self.rows: dict[str, tuple[ttk.Label, tk.Widget]] = {}

        def row(key: str, label: str, widget: tk.Widget, index: int) -> None:
            caption = ttk.Label(model, text=label)
            caption.grid(row=index, column=0, sticky="w", padx=(0, 8), pady=2)
            widget.grid(row=index, column=1, sticky="ew", pady=2)
            self.rows[key] = (caption, widget)

        self.source_box = ttk.Combobox(model, state="readonly",
                                       values=[SOURCE_LABELS[s] for s in SOURCES])
        self.source_box.bind("<<ComboboxSelected>>", lambda _e: self._on_source())
        row("source", "Runs on", self.source_box, 0)
        row("provider", "Provider", ttk.Combobox(model, state="readonly", values=PROVIDERS,
                                                 textvariable=self.vars["provider"]), 1)
        row("server", "StarLight server", ttk.Entry(model, textvariable=self.vars["server"]), 7)
        row("endpoint", "Server address", ttk.Entry(model, textvariable=self.vars["endpoint"]), 2)
        row("model", "Model", ttk.Entry(model, textvariable=self.vars["model"]), 3)
        row("host", "Launch on (ssh)", ttk.Entry(model, textvariable=self.vars["host"]), 4)
        row("api_key", "API key", ttk.Entry(model, textvariable=self.vars["api_key"],
                                            show="\u2022"), 5)
        row("key_env", "or key variable", ttk.Entry(model, textvariable=self.vars["key_env"]), 6)
        self.rows["provider"][1].bind("<<ComboboxSelected>>", lambda _e: self._refresh())

        control = ttk.LabelFrame(outer, text="Control", padding=8)
        control.grid(row=2, column=0, sticky="ew", pady=(12, 0))
        control.columnconfigure(1, weight=1)
        control.columnconfigure(3, weight=1)
        ttk.Label(control, text="Commands").grid(row=0, column=0, sticky="w", padx=(0, 8))
        self.commands_box = ttk.Combobox(control, values=("basic", "all"), width=14,
                                         textvariable=self.vars["commands"])
        self.commands_box.grid(row=0, column=1, sticky="ew")
        ttk.Label(control, text="Coordinates").grid(row=0, column=2, sticky="w", padx=(12, 8))
        self.coordinates_box = ttk.Combobox(control, state="readonly", width=12,
                                            values=("pixel", "norm1000"),
                                            textvariable=self.vars["coordinates"])
        self.coordinates_box.grid(row=0, column=3, sticky="ew")
        self.execute_box = ttk.Checkbutton(
            control, text="Send real mouse and keyboard input (off: show proposals only)",
            variable=self.execute)
        self.execute_box.grid(row=1, column=0, columnspan=4, sticky="w", pady=(6, 0))
        self.history_box = ttk.Checkbutton(control, text="Attach earlier screens to each task",
                                           variable=self.history)
        self.history_box.grid(row=2, column=0, columnspan=4, sticky="w")

        buttons = ttk.Frame(outer)
        buttons.grid(row=3, column=0, sticky="ew", pady=(12, 0))
        self.check_button = ttk.Button(buttons, text="Check connection", command=self.on_check)
        self.check_button.pack(side="left")
        self.start_button = ttk.Button(buttons, text="Start session", command=self.on_start)
        self.start_button.pack(side="right")

        task = ttk.Frame(outer)
        task.grid(row=4, column=0, sticky="ew", pady=(12, 0))
        task.columnconfigure(0, weight=1)
        self.task_entry = ttk.Entry(task, textvariable=self.vars["task"])
        self.task_entry.grid(row=0, column=0, sticky="ew")
        self.task_entry.bind("<Return>", lambda _e: self.on_send())
        self.mic_button = ttk.Button(task, text="Mic", width=10, command=self.on_mic)
        self.mic_button.grid(row=0, column=1, padx=(8, 0))
        self.send_button = ttk.Button(task, text="Send", command=self.on_send)
        self.send_button.grid(row=0, column=2, padx=(8, 0))

        actions = ttk.Frame(outer)
        actions.grid(row=5, column=0, sticky="ew", pady=(8, 0))
        self.stop_button = ttk.Button(actions, text="Stop (Esc)", command=self.on_stop)
        self.resume_button = ttk.Button(actions, text="Resume", command=self.session.resume)
        self.approve_button = ttk.Button(actions, text="Approve", command=self.session.approve)
        for button in (self.stop_button, self.resume_button, self.approve_button):
            button.pack(side="left", padx=(0, 8))

        log = ttk.Frame(outer)
        log.grid(row=6, column=0, sticky="nsew", pady=(12, 0))
        outer.rowconfigure(6, weight=1)
        log.columnconfigure(0, weight=1)
        log.rowconfigure(0, weight=1)
        self.log = tk.Text(log, height=12, wrap="word", state="disabled",
                           font=("TkFixedFont", 11))
        self.log.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(log, command=self.log.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.log.configure(yscrollcommand=scroll.set)
        ttk.Label(outer, text=f"StarLight {__version__}", foreground="#808080").grid(
            row=7, column=0, sticky="e", pady=(6, 0))

    # ---- fields <-> settings ------------------------------------------
    def _load_fields(self) -> None:
        s = self.settings
        self.source_box.current(SOURCES.index(s.source))
        for name in ("server", "endpoint", "model", "provider", "key_env", "host", "commands",
                     "coordinates"):
            self.vars[name].set(getattr(s, name))
        self.history.set(s.history)

    def read_fields(self) -> Settings:
        s = self.settings
        s.source = SOURCES[max(0, self.source_box.current())]
        for name in ("server", "endpoint", "model", "provider", "key_env", "host", "commands",
                     "coordinates"):
            setattr(s, name, self.vars[name].get().strip())
        s.execute, s.history = bool(self.execute.get()), bool(self.history.get())
        return s

    def _api_key(self) -> str | None:
        return self.vars["api_key"].get().strip() or None

    def _on_source(self) -> None:
        self.read_fields()
        self._refresh()

    def _refresh(self) -> None:
        """Show the rows that apply, and enable what can be used right now."""
        source = SOURCES[max(0, self.source_box.current())]
        provider = self.vars["provider"].get()
        visible = {"simulator": ("source",),
                   "server": ("source", "server", "api_key"),
                   "endpoint": ("source", "endpoint", "model", "api_key", "key_env"),
                   "provider": ("source", "provider", "model", "api_key", "key_env"),
                   "launch": ("source", "model", "host")}[source]
        for key, (caption, widget) in self.rows.items():
            if key in visible:
                caption.grid()
                widget.grid()
            else:
                caption.grid_remove()
                widget.grid_remove()
        self.rows["model"][0].configure(
            text="Model (optional)" if source == "provider" and provider == "claude" else "Model")

        editing = "disabled" if self.running else "normal"
        picking = "disabled" if self.running else "readonly"
        self.source_box.configure(state=picking)
        self.rows["provider"][1].configure(state=picking)
        self.coordinates_box.configure(state=picking)
        self.commands_box.configure(state=editing)
        for key in ("server", "endpoint", "model", "host", "api_key", "key_env"):
            self.rows[key][1].configure(state=editing)
        self.rows["api_key"][0].configure(text="Server token" if source == "server"
                                          else "API key")
        simulator = source == "simulator"
        self.execute_box.configure(state="disabled" if self.running or simulator else "normal")
        self.history_box.configure(state=editing)
        self.check_button.configure(state=editing)
        self.start_button.configure(text="End session" if self.running else "Start session")
        in_session = "normal" if self.running else "disabled"
        for widget in (self.task_entry, self.send_button, self.stop_button, self.mic_button):
            widget.configure(state=in_session)
        self.mic_button.configure(text="Stop mic" if self.listening else "Mic")
        paused = "normal" if self.running and self.mode == "paused" else "disabled"
        self.resume_button.configure(state=paused)
        self.approve_button.configure(state=paused)
        self.send_button.configure(text="Send" if self.mode in ("", "idle", "closed")
                                   else "Correct")
        self.status.configure(text=STATUS.get(self.mode, self.mode) if self.running
                              else STATUS[""])

    # ---- actions ------------------------------------------------------
    def say(self, text: str) -> None:
        self.log.configure(state="normal")
        self.log.insert("end", text.rstrip() + "\n")
        self.log.see("end")
        self.log.configure(state="disabled")

    def _valid(self) -> Settings | None:
        settings = self.read_fields()
        problem = settings.problem(self._api_key())
        if problem:
            self.say(problem)
            return None
        return settings

    def on_check(self) -> None:
        settings = self._valid()
        if settings is None:
            return
        self.say("checking the connection...")
        self.check_button.configure(state="disabled")
        self.session.check(settings, self._api_key())

    def on_start(self) -> None:
        if self.running:
            self.session.end()
            return
        settings = self._valid()
        if settings is None:
            return
        if settings.source == "simulator":
            settings.execute = False
        if settings.execute and not messagebox.askokcancel(
                "Send real input?",
                "StarLight will move the pointer, click and type on this computer.\n\n"
                "Touching the mouse or keyboard, pressing Esc in this window, or Stop "
                "pauses it.", parent=self.root):
            return
        settings.save()
        self.say("starting...")
        self.start_button.configure(state="disabled")
        self.session.start(settings, self._api_key())

    def on_mic(self) -> None:
        """Voice input for the task box. Typing is the default; this is opt-in per use."""
        if not self.running:
            return
        if self.listening:
            self._stop_listening()
            return
        problem = self.voice.unavailable()
        if problem:
            self.say(problem)
            return
        self.task_entry.focus_set()                  # the words go where the caret is
        self.task_entry.icursor("end")
        try:
            self.voice.start()
        except Exception as error:                   # an OS call failed: say so, keep typing
            self.say(f"could not start voice input: {error}")
            return
        self.listening = True
        self.say(f"listening ({self.voice.name}); press Stop mic or Send when done")
        self._refresh()

    def _stop_listening(self) -> None:
        if not self.listening:
            return
        self.listening = False
        try:
            self.voice.stop()
        except Exception:
            pass
        self._refresh()

    def on_send(self) -> None:
        self._stop_listening()
        text = self.vars["task"].get().strip()
        if not text or not self.running:
            return
        self.vars["task"].set("")
        self.say(f"> {text}")
        if self.mode in ("", "idle", "closed"):
            self.session.instruct(text, bool(self.history.get()))
        else:
            self.session.correct(text)       # a new line during a task corrects it

    def on_stop(self) -> None:
        if self.running:
            self.session.stop()

    def handle(self, kind: str, text: str) -> None:
        if kind == "log":
            self.say(text)
        elif kind == "check":
            self.say(text)
            self.say("connection OK: press Start session to begin" if "reached:     yes" in text
                     and "failed" not in text else "connection check failed (see above)")
        elif kind == "error":
            self.say(f"cannot start: {text}")
            if "unauthorized" in text:
                self.say("the server token is wrong or missing: paste it into Server token")
        elif kind == "running":
            self.running = text == "1"
            if not self.running:
                self._stop_listening()
            self.start_button.configure(state="normal")
            if self.running:
                self.task_entry.focus_set()
        elif kind == "voice":                        # a transcript from a voice command
            current = self.vars["task"].get()
            self.vars["task"].set((current + " " if current.strip() else "") + text)
            self.task_entry.icursor("end")
        elif kind == "voice_done":
            self.listening = False
            if text:
                self.say(text)
        elif kind == "mode":
            self.mode = text
        self._refresh()

    def drain(self) -> None:
        while True:
            try:
                kind, text = self.events.get_nowait()
            except queue.Empty:
                return
            self.handle(kind, text)

    def _poll(self) -> None:
        self.drain()
        self.root.after(80, self._poll)

    def close(self) -> None:
        self._stop_listening()
        self.read_fields().save()
        self.session.shutdown()
        self.root.destroy()
