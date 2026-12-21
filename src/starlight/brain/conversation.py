"""Conversation mode: one prompt per session that only ever grows.

    system     instructions and grammar              (never changes)
    user       TASK ... + frame 1
    assistant  click 320 180
    user       ACTION: click 320 180 -> confirmed + frame 2
    ...

Every request repeats the conversation so far and adds one turn, so a server
that keeps this session's state recomputes only the new turn. Nothing here
depends on the server doing so.

Frames stay in the conversation, so it fills the context. Past a set share of
the context window the conversation is rebased: started afresh from the task,
a text summary of what was done, and the most recent frames.
"""
from __future__ import annotations

from ..core.config import Config
from ..core.records import Frame, Prompt, Turn
from .context import ByteTokenCounter, ContextOverflow, TokenCounter, current_label, system_prompt


class Conversation:
    def __init__(self, config: Config, session_id: str,
                 counter: TokenCounter | None = None) -> None:
        self.cfg = config
        self.session_id = session_id
        self.counter = counter or ByteTokenCounter(config.image_patch_px)
        self.system = system_prompt(config.enabled_commands,
                                    coordinate_space=config.coordinate_space,
                                    open_targets=config.open_allowlist,
                                    reply_format=config.reply_format,
                                    max_commands=config.max_commands_per_reply,
                                    listed=config.targets)
        self.turns: list[Turn] = []
        self._unanswered: list[str] = []    # the text lines of the last, unanswered user turn
        self._glances = 0                   # AFTER turns that precede the unanswered turn
        self.rebases = 0

    def _label(self, frame: Frame) -> str:
        return current_label(frame, self.cfg.coordinate_space, self.cfg.targets)

    # ---- size ---------------------------------------------------------
    def _cost(self, turn: Turn) -> int:
        cost = self.counter.text(turn.text) + self.cfg.message_overhead_tokens
        if turn.frame is not None:
            cost += self.counter.image(turn.frame.geometry.model_wh)
        return cost

    def tokens(self) -> int:
        return (self.counter.text(self.system) + self.cfg.message_overhead_tokens
                + sum(self._cost(turn) for turn in self.turns) + self.cfg.max_tokens)

    # ---- growth -------------------------------------------------------
    def add_user(self, lines: list[str], frame: Frame, *, goal: str,
                 timeline: list[tuple[str, str]],
                 glances: tuple[tuple[str, Frame], ...] = ()) -> Prompt:
        """Add the next user turn (new text lines, then the frame) and return the prompt.
        `glances` are (label, small frame) pairs shown before it: the screen shortly
        after the last action.

        `goal` and `timeline` are the whole task so far; they are only used if the
        conversation has to be rebased. Raises ContextOverflow if even a fresh
        conversation does not fit."""
        if self.turns and self.turns[-1].role == "user":
            self.turns.pop()               # an unanswered turn (a retry): replace it,
            lines = [*self._unanswered, *lines]      # keeping what it said
            if not glances:                # and the views that came with it
                kept = self.turns[len(self.turns) - self._glances:] if self._glances else []
                glances = tuple((turn.text, turn.frame) for turn in kept)
            del self.turns[len(self.turns) - self._glances:]
        self._unanswered = list(lines)
        self._glances = len(glances)
        self.turns += [Turn("user", label, small) for label, small in glances]
        self.turns.append(Turn("user", "\n".join([*lines, self._label(frame)]), frame))
        limit = self.cfg.context_window * self.cfg.conversation_rebase_fraction
        if self.tokens() > limit and len(self.turns) > 1:
            self._rebase(goal, timeline, frame)
        if self.tokens() > self.cfg.context_window:
            raise ContextOverflow(f"a fresh conversation needs {self.tokens()} tokens, "
                                  f"context window is {self.cfg.context_window}")
        return Prompt(self.system, "", (), "", frame, self.tokens(), self.cfg.max_tokens,
                      tuple(self.turns), self.session_id)

    def add_assistant(self, text: str) -> None:
        """Record the model's reply, as it wrote it."""
        if self.turns and self.turns[-1].role == "user":
            self.turns.append(Turn("assistant", text))
            self._unanswered = []

    def _rebase(self, goal: str, timeline: list[tuple[str, str]], current: Frame) -> None:
        """Start afresh: the task, what was done (as text), and the latest frames."""
        earlier = [turn.frame for turn in self.turns[:-1] if turn.frame is not None]
        keep = earlier[-(self.cfg.conversation_keep_frames - 1):] \
            if self.cfg.conversation_keep_frames > 1 else []
        summary = [f"TASK: {' '.join(goal.split())}"]
        summary += [f"{kind.upper()}: {' '.join(text.split())}" for kind, text in timeline]
        turns = []
        for frame in [*keep, current]:
            label = self._label(frame) if frame is current else f"HISTORY frame {frame.id}"
            turns.append(Turn("user", "\n".join([*summary, label]) if not turns else label,
                              frame))
        self.turns = turns
        self._unanswered = summary
        self._glances = 0
        self.rebases += 1

    def reset(self) -> None:
        self.turns.clear()
