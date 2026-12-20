"""Scripted stand-ins for a vision model. A policy is a function from the request
(a ChatContext: the prompt text and its images) to the reply text."""
from __future__ import annotations

import json
import re

from starlight.core.records import Frame


class ScriptedPolicy:
    """Returns prepared replies in order, then repeats the last one."""

    def __init__(self, replies: list[str]) -> None:
        self.replies = list(replies)
        self.calls = 0

    def __call__(self, ctx) -> str:
        reply = self.replies[min(self.calls, len(self.replies) - 1)]
        self.calls += 1
        return reply


_ELEMENT = re.compile(r'^#(\d+) (\S+) ("(?:[^"\\]|\\.)*") (\d+) (\d+) (\d+) (\d+)( focused)?$',
                      re.MULTILINE)
_INSTRUCTION = re.compile(r"^(?:TASK|CORRECTION): (.*)$", re.MULTILINE)


class OraclePolicy:
    """A rule-based stand-in for a vision model.

    It reads the task and the CURRENT element list from the prompt text and
    answers "Focus <label>" and "Click <label>" tasks. It never looks at pixels.
    """

    def __call__(self, ctx) -> str:
        before, _, current = ctx.text.rpartition("\nCURRENT ")
        instructions = list(_INSTRUCTION.finditer(before))
        if not instructions:
            return "wait 250\n"
        instruction = instructions[-1]
        after_instruction = before[instruction.end():]
        elements = [(role, json.loads(label), int(x), int(y), int(w), int(h), bool(focused))
                    for _, role, label, x, y, w, h, focused in _ELEMENT.findall(current)]

        if any(role == "dialog" for role, *_ in elements):
            for role, label, x, y, w, h, _ in elements:
                if role == "button" and label == "OK":
                    return f"click {x + w // 2} {y + h // 2}\n"
            return "wait 250\n"

        match = re.match(r"\s*(focus|click)\s+(.+?)[.!]?\s*$", instruction[1], re.IGNORECASE)
        if not match:                       # not a task this stand-in can do: say so
            return json.dumps({"response": "(simulator, not a real model) I only know two "
                                           "tasks: Focus Search, and Click Go. Change "
                                           "\"Runs on\" to talk to the real model."}) + "\n"
        verb, wanted = match[1].lower(), match[2].strip().lower()
        target = next((e for e in elements if e[1].lower() == wanted), None)
        if target is None:
            return "wait 250\n"
        _, label, x, y, w, h, focused = target
        click = f"click {x + w // 2} {y + h // 2}"
        if verb == "focus":
            return f'done {json.dumps(label + " focused")}\n' if focused else click + "\n"
        if f"ACTION: {click} -> confirmed" in after_instruction:
            return f'done {json.dumps(label + " clicked")}\n'
        return click + "\n"


def focus_completion_check(frame: Frame, goal: str) -> bool:
    """Completion evidence for "Focus <label>" goals; other goals are accepted as stated."""
    match = re.match(r"\s*focus\s+(.+?)[.!]?\s*$", goal or "", re.IGNORECASE)
    if not match:
        return True
    focused = frame.focused()
    return focused is not None and focused.label.lower() == match[1].strip().lower()
