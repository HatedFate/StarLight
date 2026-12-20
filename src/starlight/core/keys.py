"""Canonical key names shared by the parser and every desktop adapter.

A chord is written `mod+mod+key`, lower case, e.g. `ctrl+l` or `cmd+shift+t`.
`cmd`, `win` and `super` are one key (the OS key); `option` is `alt`.
"""
from __future__ import annotations

MODIFIERS = ("ctrl", "alt", "shift", "cmd")
ALIASES = {"control": "ctrl", "option": "alt", "opt": "alt", "command": "cmd", "win": "cmd",
           "super": "cmd", "meta": "cmd", "return": "enter", "escape": "esc", "del": "delete",
           "pgup": "pageup", "pgdn": "pagedown", "spacebar": "space", "ins": "insert"}
NAMED = ("enter", "tab", "space", "backspace", "delete", "esc", "up", "down", "left", "right",
         "home", "end", "pageup", "pagedown", "insert",
         *(f"f{n}" for n in range(1, 13)))
PUNCTUATION = "`-=[]\\;',./"
CHARACTERS = "abcdefghijklmnopqrstuvwxyz0123456789" + PUNCTUATION
KEYS = frozenset((*MODIFIERS, *NAMED, *CHARACTERS))


def canonical(name: str) -> str | None:
    """The canonical name of one key, or None if it is not a known key."""
    name = name.lower()
    name = ALIASES.get(name, name)
    return name if name in KEYS else None


def parse_chord(text: str) -> tuple[str, ...] | None:
    """`cmd+shift+t` -> ("cmd", "shift", "t"). Modifiers first in a fixed order, then at most
    one other key. None if any part is unknown, repeated, or there are two non-modifiers.
    `ctrl++` is not expressible; use `ctrl+shift+=`."""
    parts = text.split("+")
    keys = [canonical(part) for part in parts]
    if not keys or None in keys or len(set(keys)) != len(keys):
        return None
    mods = [k for k in MODIFIERS if k in keys]
    rest = [k for k in keys if k not in MODIFIERS]
    if len(rest) > 1:
        return None
    return tuple(mods + rest)
