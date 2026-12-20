"""Strict one-line command parser. One parser instance serves one request."""
from __future__ import annotations

import json
import re

from .records import Click, Command, Delta, Done, Wait

_CLICK = re.compile(r"click (0|[1-9][0-9]{0,5}) (0|[1-9][0-9]{0,5})")
_WAIT = re.compile(r"wait ([1-9][0-9]{0,3})")
_DONE = re.compile(r'done (".*")')


class ParseError(Exception):
    pass


class CommandParser:
    def __init__(self, image_wh: tuple[int, int], enabled: tuple[str, ...],
                 max_bytes: int = 1024) -> None:
        self.image_wh = image_wh
        self.enabled = enabled
        self.max_bytes = max_bytes
        self.closed = False
        self._buffer = ""
        self._next_seq = 0

    def feed(self, delta: Delta) -> Command | None:
        """Returns the command once its line is complete. Raises ParseError to fail closed."""
        if self.closed:
            return None                               # trailing output is discarded
        if delta.seq != self._next_seq:
            self.closed = True
            raise ParseError("out_of_order")
        self._next_seq += 1
        self._buffer += delta.text
        line, newline, _ = self._buffer.partition("\n")
        if len(line.encode("utf-8")) > self.max_bytes:
            self.closed = True
            raise ParseError("line_too_long")
        if not newline and not delta.final:
            return None
        self.closed = True
        if not newline and delta.finish_reason != "stop":
            raise ParseError(f"abnormal_end_{delta.finish_reason}")
        return self._parse(line[:-1] if line.endswith("\r") else line)

    def _parse(self, line: str) -> Command:
        verb = line.split(" ", 1)[0]
        if verb not in ("click", "wait", "done"):
            raise ParseError("unknown_verb")
        if verb not in self.enabled:
            raise ParseError("verb_not_enabled")
        if verb == "click":
            match = _CLICK.fullmatch(line)
            if not match:
                raise ParseError("bad_click_arguments")
            x, y = int(match[1]), int(match[2])
            if x >= self.image_wh[0] or y >= self.image_wh[1]:
                raise ParseError("click_outside_image")
            return Click(x, y)
        if verb == "wait":
            match = _WAIT.fullmatch(line)
            if not match or not 1 <= int(match[1]) <= 2000:
                raise ParseError("bad_wait_arguments")
            return Wait(int(match[1]))
        match = _DONE.fullmatch(line)
        if not match:
            raise ParseError("bad_done_arguments")
        try:
            text = json.loads(match[1])
        except ValueError:
            raise ParseError("bad_done_arguments") from None
        if not isinstance(text, str):
            raise ParseError("bad_done_arguments")
        return Done(text)
