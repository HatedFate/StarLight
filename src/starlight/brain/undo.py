"""What reverses a desktop command that was sent.

Only commands with a real opposite are reversed. A click, a key press or opening an
app has none: sending the app's undo shortcut after them could undo something the user
did, so they are reported as not reversible instead.
"""
from __future__ import annotations

from ..core.keys import parse_chord
from ..core.records import (Command, Drag, Hold, Move, Press, Release, Scroll, Type,
                            TypeElement, Wait)


def inverse(command: Command, undo_chord: str) -> list[Command] | None:
    """The commands that reverse `command`, [] if nothing is needed, None if it cannot
    be reversed. `undo_chord` is the desktop's own undo shortcut (cmd+z or ctrl+z)."""
    if isinstance(command, (Type, TypeElement)):
        keys = parse_chord(undo_chord)
        return [Press(keys)] if keys else None
    if isinstance(command, Scroll):
        return [Scroll(command.x, command.y, -command.dx, -command.dy)]
    if isinstance(command, Drag):
        return [Drag(command.x2, command.y2, command.x, command.y)]
    if isinstance(command, Hold):
        return [Release(command.key)]
    if isinstance(command, (Release, Move, Wait)):
        return []
    return None
