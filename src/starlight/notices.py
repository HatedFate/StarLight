"""How the controller's notices read to a person. One place, so the command line and
the app say the same thing."""
from __future__ import annotations

_SHOWN = ("status", "reason", "frame_id", "revision")


def format_notice(note) -> str:
    """One line for a Notify effect. Never includes typed text or screenshots."""
    if note.kind == "say":
        return f"model: {note.text}"
    if note.kind in ("undo", "direct"):
        return f"{note.kind}: {note.text}"
    if note.kind == "dry_run":
        return f"proposed: {note.text}   (dry run: not sent)"
    detail = " ".join(f"{key}={value}" for key, value in note.ids.items() if key in _SHOWN)
    return f"{note.kind:<10} {detail} {note.text}".rstrip()


def pause_hint(note, error_detail: str | None = None, *, console: bool = False) -> str | None:
    """What the user can do about a pause, or None. `console` words it for typed commands."""
    if note.kind != "paused":
        return None
    reason = str(note.ids.get("reason", ""))
    do = (lambda word: f"type `{word}`") if console else (lambda word: f"press {word.title()}")
    if "abnormal_end_length" in reason:
        return "the model's reply was cut off by the output limit (max_tokens) before it finished"
    if reason.startswith("inference_failed:parse_"):
        return ("the model's reply was not a valid command or response; "
                + ("type `resume`" if console else "press Resume") + " to ask again")
    if reason.startswith("inference_failed") and error_detail:
        return f"server said: {error_detail}"
    if reason == "needs_approval":
        return f"{do('approve')} to allow it once, or give a new instruction"
    if reason == "takeover":
        return f"you touched the mouse or keyboard; {do('resume')} to continue"
    if reason == "dry_run":
        return (f"nothing was sent. {do('resume').capitalize()} to ask again, or turn on "
                "real input to have it carried out")
    return None
