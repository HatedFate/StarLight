"""Entry point of the desktop app: `starlight-app`, or `python -m starlight.app`."""
from __future__ import annotations

import sys


def main() -> int:
    try:
        import tkinter as tk
    except ImportError:
        print("The StarLight app needs Tk, which this Python was built without.\n"
              "  Debian/Ubuntu: sudo apt install python3-tk\n"
              "  Fedora:        sudo dnf install python3-tkinter\n"
              "  macOS (brew):  brew install python-tk\n"
              "The command line works without it: starlight --help", file=sys.stderr)
        return 2
    from .window import Window

    try:
        root = tk.Tk()
    except tk.TclError as error:
        print(f"cannot open a window: {error}", file=sys.stderr)
        return 2
    Window(root)
    root.mainloop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
