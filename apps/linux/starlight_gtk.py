#!/usr/bin/env python3
"""StarLight for Linux: a GTK 4 text box in the style of the desktop's search bar.

NOT YET RUN. Written on macOS and never executed. See apps/linux/README.md.

There is no tray and no Dock here, so the box is toggled by starting the app again:
it is a single-instance application, and a second launch shows or hides the window
of the first. Bind `starlight-gtk` to a keyboard shortcut in your desktop's settings
and that shortcut becomes the toggle.

Unlike the macOS and Windows shells this one is Python, so it uses the agent
directly (starlight.app.service.Service) instead of starting a second process.
"""
from __future__ import annotations

import json
import os
import sys

import gi

gi.require_version("Gtk", "4.0")
gi.require_version("Adw", "1")
from gi.repository import Adw, Gdk, Gio, GLib, Gtk  # noqa: E402

from starlight.app.service import Service  # noqa: E402
from starlight.app.session import Settings  # noqa: E402

WIDTH = 480
BUSY = ("ready", "generating", "checking", "waiting", "verifying")
CSS = b"""
window.starlight { background: transparent; }
.starlight-card { border-radius: 13px; background: alpha(@window_bg_color, 0.92);
                  border: 1px solid alpha(@borders, 0.6); }
.starlight-entry { font-size: 15px; background: none; border: none; box-shadow: none;
                   outline: none; min-height: 40px; }
.starlight-reply { font-size: 13px; }
.starlight-dot { min-width: 8px; min-height: 8px; border-radius: 4px; }
.dot-off { background: #9a9a9a; } .dot-connecting { background: #e2a64a; }
.dot-ready { background: #3fbf7f; } .dot-busy { background: #4c8dff; }
.dot-attention { background: #f0655b; }
"""


class Shell(Adw.Application):
    def __init__(self) -> None:
        super().__init__(application_id="tech.starlight.app",
                         flags=Gio.ApplicationFlags.DEFAULT_FLAGS)
        self.window: Gtk.ApplicationWindow | None = None
        self.service: Service | None = None
        self.settings = Settings.load()
        self.connection, self.mode = "off", ""

    # ---- lifecycle ----------------------------------------------------------
    def do_activate(self) -> None:
        """First launch builds the window. Every later launch toggles it."""
        if self.window is None:
            self._build()
            self._start_agent()
            self.window.present()
            self.entry.grab_focus()
        elif self.window.get_visible():
            self.window.set_visible(False)
        else:
            self.window.present()
            self.entry.grab_focus()

    def do_shutdown(self) -> None:
        if self.service is not None:
            self.service.close()
        Adw.Application.do_shutdown(self)

    # ---- the window -----------------------------------------------------------
    def _build(self) -> None:
        provider = Gtk.CssProvider()
        provider.load_from_data(CSS)
        Gtk.StyleContext.add_provider_for_display(
            Gdk.Display.get_default(), provider, Gtk.STYLE_PROVIDER_PRIORITY_APPLICATION)

        window = self.window = Gtk.ApplicationWindow(application=self, title="StarLight")
        window.add_css_class("starlight")
        window.set_decorated(False)
        window.set_resizable(False)
        window.set_default_size(WIDTH, -1)
        window.connect("close-request", self._on_close)

        card = Gtk.Box(orientation=Gtk.Orientation.VERTICAL)
        card.add_css_class("starlight-card")
        bar = Gtk.Box(spacing=9, margin_start=14, margin_end=9)
        self.entry = Gtk.Entry(hexpand=True, placeholder_text="Ask StarLight to do something")
        self.entry.add_css_class("starlight-entry")
        self.entry.connect("activate", self._on_submit)
        keys = Gtk.EventControllerKey()
        keys.connect("key-pressed", self._on_key)
        self.entry.add_controller(keys)
        self.dot = Gtk.Box(valign=Gtk.Align.CENTER)
        self.dot.add_css_class("starlight-dot")
        menu = Gio.Menu()
        menu.append("Stop", "app.stop")
        menu.append("Quit StarLight", "app.quit")
        more = Gtk.MenuButton(icon_name="view-more-symbolic", menu_model=menu, has_frame=False,
                              valign=Gtk.Align.CENTER)
        for widget in (self.entry, self.dot, more):
            bar.append(widget)
        card.append(bar)

        self.reply_box = Gtk.Box(orientation=Gtk.Orientation.VERTICAL, spacing=12,
                                 margin_start=16, margin_end=14, margin_top=10, margin_bottom=12)
        self.reply = Gtk.Label(wrap=True, xalign=0, selectable=True, max_width_chars=70)
        self.reply.add_css_class("starlight-reply")
        self.action = Gtk.Button(halign=Gtk.Align.END, visible=False)
        self.action.connect("clicked", lambda _b: self._action and self._action())
        self._action = None
        self.reply_box.append(Gtk.Separator())
        self.reply_box.append(self.reply)
        self.reply_box.append(self.action)
        self.reply_box.set_visible(False)
        card.append(self.reply_box)
        window.set_child(card)

        for name, handler in (("stop", self._stop), ("quit", lambda *_: self.quit())):
            action = Gio.SimpleAction.new(name, None)
            action.connect("activate", handler)
            self.add_action(action)
        self.set_dot("connecting")

    def _on_close(self, _window) -> bool:
        self.window.set_visible(False)               # closing hides; Quit is in the menu
        return True

    def set_dot(self, state: str) -> None:
        for name in ("off", "connecting", "ready", "busy", "attention"):
            self.dot.remove_css_class(f"dot-{name}")
        self.dot.add_css_class(f"dot-{state}")

    def set_reply(self, text: str, button: str | None = None, action=None) -> None:
        self.reply.set_text(text)
        self.reply_box.set_visible(bool(text))
        self._action = action
        self.action.set_label(button or "")
        self.action.set_visible(button is not None)

    # ---- the agent --------------------------------------------------------------
    def _start_agent(self) -> None:
        shell = self

        class ToMainLoop:
            """The agent writes events as JSON lines; hand each to the GTK main loop."""

            def write(self, text: str) -> None:
                for line in text.splitlines():
                    if line.strip():
                        GLib.idle_add(shell._handle, json.loads(line))

            def flush(self) -> None:
                pass

        self.service = Service(ToMainLoop())
        token = os.environ.get("STARLIGHT_TOKEN", "")
        self.service.handle({"op": "start", "settings": vars(self.settings), "token": token})

    def _on_submit(self, entry: Gtk.Entry) -> None:
        text = entry.get_text().strip()
        if not text:
            return
        entry.set_text("")
        self.set_dot("busy")
        self.set_reply("")                            # the dot shows it is working
        self.service.handle({"op": "say", "text": text, "history": self.settings.history})

    def _on_key(self, _controller, keyval, _keycode, _state) -> bool:
        if keyval == Gdk.KEY_Escape:                  # stops a task; never closes the box
            if self.mode in BUSY:
                self._stop()
            else:
                self.entry.set_text("")
            return True
        return False

    def _stop(self, *_args) -> None:
        self.service.handle({"op": "stop"})
        self.set_reply("")

    def _handle(self, event: dict) -> bool:
        kind, text = event.get("event"), event.get("text", "")
        if kind == "state":
            self.connection, self.mode = event["connection"], event["mode"]
            if self.connection != "connected":
                self.set_dot("connecting" if self.connection == "connecting" else "off")
            elif self.mode == "paused":
                self.set_dot("attention")
            else:
                self.set_dot("busy" if self.mode in BUSY else "ready")
        elif kind == "notice":
            self._notice(event)
        elif kind == "error":
            self.set_dot("attention")
            if event.get("kind") in ("settings", "permission", "unauthorized"):
                self.set_reply(text)                  # anything else retries by itself
        return False                                   # run once

    def _notice(self, note: dict) -> None:
        kind, text, reason = note["kind"], note["text"], note["reason"]
        if kind in ("say", "undo", "direct"):
            self.set_reply(text)
        elif kind == "done":
            self.set_reply(f"Done. {text}".strip())
        elif kind == "dry_run":
            self.set_reply(f"I would: {text}\nPreview only. Real input is off.")
        elif kind == "paused" and reason not in ("dry_run", "stop"):
            if reason in ("takeover", "disconnected"):
                pass                                  # the dot says it; it recovers by itself
            elif reason == "needs_approval":
                self.set_reply("This action needs your approval.", "Approve",
                               lambda: self.service.handle({"op": "approve"}))
            else:
                self.set_reply(note["hint"] or f"Paused: {reason}. Tell me what to do next.")


def main() -> int:
    return Shell().run(sys.argv)


if __name__ == "__main__":
    sys.exit(main())
