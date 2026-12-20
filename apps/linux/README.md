# StarLight for Linux (GTK 4, libadwaita)

**Not yet run.** This shell was written on macOS and has never been executed.
See `docs/UI_PLAN.md`.

## Run

```
sudo apt install python3-gi gir1.2-gtk-4.0 gir1.2-adw-1     # Debian, Ubuntu
pip install "starlight[remote]"
export STARLIGHT_TOKEN=...            # if you use a StarLight server
python apps/linux/starlight_gtk.py
```

## Showing and hiding the text box

Linux desktops have no Dock click to hook, and GTK 4 has no tray icon. The app
is single-instance instead: **starting it again toggles the text box**. Bind the
command above to a keyboard shortcut in your desktop's settings and that
shortcut becomes the toggle.

## Limits to expect

- **Blur** depends on the compositor; the box is a translucent rounded card.
- **Wayland on GNOME** does not let an app place its own window or keep it on
  top, so the box opens wherever the compositor puts it.
- **Screen control is X11 only** in StarLight today; under Wayland the agent
  refuses to start a session.
- **The box is not hidden from screenshots** here, so the model will see it.
- **There is no settings window** in this shell yet. It reads `settings.json`
  from `~/.config/StarLight/`; edit that file to choose where the model runs.
