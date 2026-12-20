"""Strict one-line command parser. One parser instance serves one request.

Grammar (one command per line, following Freefall's command grammar):

    move X Y                click X Y [left|right|middle] [xN]     double X Y
    drag X1 Y1 X2 Y2        scroll X Y DX DY                        wait MS
    type "text"             press KEY[+KEY]                         hold KEY | release KEY
    focus #N                press #N                                type #N "text"
    open "target"           done "summary"

Element forms are enabled by the names `press_element` and `type_element`.
"""
from __future__ import annotations

import json
import re

from .keys import canonical, parse_chord
from .records import (Click, Command, Delta, Done, Drag, Focus, Hold, Move, Open, Press,
                      PressElement, Release, Say, Scroll, Type, TypeElement, Wait)

VERBS = ("move", "click", "double", "drag", "scroll", "type", "press", "hold", "release",
         "focus", "open", "wait", "done")
ALL_COMMANDS = (*VERBS, "press_element", "type_element")

_N = r"(0|[1-9][0-9]{0,5})"
_S = r"(0|-?[1-9][0-9]{0,4})"
_ID = r"#([1-9][0-9]{0,5})"
_STR = r'(".*")'
_MOVE = re.compile(f"move {_N} {_N}")
# The count is written x2, but models often write a bare 2 ("click 40 80 left 1"): both
# are accepted.
_CLICK = re.compile(f"click {_N} {_N}(?: (left|right|middle))?(?: x?([1-3]))?")
_PARTIAL_RESPONSE = re.compile(r'\{\s*"response"\s*:\s*"', re.IGNORECASE)
_CALL = re.compile(r"([A-Za-z_]+)\s*\((.*)\)")
_DOUBLE = re.compile(f"double {_N} {_N}")
_DRAG = re.compile(f"drag {_N} {_N} {_N} {_N}")
_SCROLL = re.compile(f"scroll {_N} {_N} {_S} {_S}")
_WAIT = re.compile(r"wait ([1-9][0-9]{0,3})")
_TYPE = re.compile(f"type {_STR}")
_TYPE_EL = re.compile(f"type {_ID} {_STR}")
_PRESS = re.compile(r"press (\S+)")
_PRESS_EL = re.compile(f"press {_ID}")
_HOLD = re.compile(r"(hold|release) (\S+)")
_FOCUS = re.compile(f"focus {_ID}")
_OPEN = re.compile(f"open {_STR}")
_DONE = re.compile(f"done {_STR}")

MAX_TEXT = 512


class ParseError(Exception):
    pass


def parse_line(line: str, image_wh: tuple[int, int], enabled: tuple[str, ...]) -> "Command":
    """Parse one complete command line in pixel coordinates. Raises ParseError."""
    if "\n" in line or "\r" in line:
        raise ParseError("not_one_line")
    return CommandParser(image_wh, enabled)._parse(line)


def reply_schema(enabled: tuple[str, ...], max_response_chars: int = 600) -> dict:
    """JSON schema for one reply, for servers that can constrain output to a schema.

    `kind` comes first, so the model decides whether it is acting or talking before it
    writes anything else. The command is one line of the grammar, limited to the enabled
    commands by a pattern. The parser still checks everything: this only keeps the model
    from producing a reply that could not be valid."""
    n, s, text = "(0|[1-9][0-9]{0,3})", "-?(0|[1-9][0-9]{0,3})", '"([^"\\\\]|\\\\.){1,300}"'
    forms = {
        "move": f"move {n} {n}",
        "click": f"click {n} {n}( (left|right|middle))?( x[1-3])?",
        "double": f"double {n} {n}",
        "drag": f"drag {n} {n} {n} {n}",
        "scroll": f"scroll {n} {n} {s} {s}",
        "type": f"type {text}",
        "press": "press [a-z0-9]+(\\+[a-z0-9]+){0,3}",
        "hold": "hold (ctrl|alt|shift|cmd)",
        "release": "release (ctrl|alt|shift|cmd)",
        "focus": "focus #[1-9][0-9]{0,5}",
        "press_element": "press #[1-9][0-9]{0,5}",
        "type_element": f"type #[1-9][0-9]{{0,5}} {text}",
        "open": f"open {text}",
        "wait": "wait [1-9][0-9]{0,3}",
        "done": f"done {text}",
    }
    pattern = "^(" + "|".join(forms[name] for name in enabled if name in forms) + ")$"
    act = {"type": "object", "additionalProperties": False, "required": ["kind", "command"],
           "properties": {"kind": {"const": "command"},
                          "command": {"type": "string", "pattern": pattern}}}
    talk = {"type": "object", "additionalProperties": False, "required": ["kind", "response"],
            "properties": {"kind": {"const": "response"},
                           "response": {"type": "string", "minLength": 1,
                                        "maxLength": max_response_chars}}}
    return {"anyOf": [act, talk]}


def command_enabled(command: "Command", enabled: tuple[str, ...]) -> bool:
    """Is this parsed command one of the enabled ones? A two-click left click may come
    from either `click ... x2` or `double`."""
    if isinstance(command, Say):
        return True
    name = {Move: "move", Drag: "drag", Scroll: "scroll", Type: "type", Press: "press",
            Hold: "hold", Release: "release", Focus: "focus", PressElement: "press_element",
            TypeElement: "type_element", Open: "open", Wait: "wait", Done: "done"}.get(
                type(command))
    if name is not None:
        return name in enabled
    if command.button == "left" and command.count == 2 and "double" in enabled:
        return True
    return "click" in enabled


class CommandParser:
    def __init__(self, image_wh: tuple[int, int], enabled: tuple[str, ...],
                 max_bytes: int = 1024, *, coordinate_space: str = "pixel",
                 lenient: bool = False, reply_format: str = "line") -> None:
        """coordinate_space "pixel": coordinates are pixels of the submitted image.
        "norm1000": the model answers on a 0-1000 grid, which is scaled to the image here.
        lenient: skip blank lines and code-fence lines before the command and ignore
        spaces around it. The command itself is still parsed strictly."""
        self.image_wh = image_wh
        self.enabled = enabled
        self.max_bytes = max_bytes
        self.coordinate_space = coordinate_space
        self.lenient = lenient
        self.reply_format = reply_format
        self.closed = False
        self.accepted_line: str | None = None     # the model's own text for the command
        self.rejected_line: str | None = None     # what it wrote, when that was not a command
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
        if len(self._buffer.encode("utf-8")) > self.max_bytes and self.lenient:
            self.closed = True
            raise ParseError("line_too_long")
        while True:
            line, newline, rest = self._buffer.partition("\n")
            if len(line.encode("utf-8")) > self.max_bytes:
                self.closed = True
                raise ParseError("line_too_long")
            if self.lenient and newline and (not line.strip() or line.strip().startswith("```")):
                self._buffer = rest                   # preamble line: keep looking
                continue
            break
        if self.reply_format == "json" and self._buffer.lstrip().startswith("{"):
            return self._feed_object(delta)
        if not newline and not delta.final:
            return None
        self.closed = True
        if not newline and delta.finish_reason != "stop":
            raise ParseError(f"abnormal_end_{delta.finish_reason}")
        line = line[:-1] if line.endswith("\r") else line
        self.rejected_line = line
        command = self._parse(self._closest(line) if self.lenient else line)
        self.accepted_line, self.rejected_line = line.strip() if self.lenient else line, None
        return command

    # ---- structured replies ---------------------------------------------
    def _feed_object(self, delta: Delta) -> Command | None:
        """The reply is a JSON object: {"command": "..."} to act, {"response": "..."} to
        talk. It may span lines, so it is complete when it parses, not at a newline."""
        text = self._buffer.lstrip()
        if len(text.encode("utf-8")) > self.max_bytes:
            self.closed = True
            raise ParseError("line_too_long")
        try:
            reply, end = json.JSONDecoder().raw_decode(text)
        except ValueError:
            if not delta.final:
                return None                           # still arriving
            self.closed = True
            self.rejected_line = text
            if delta.finish_reason == "length":
                # Cut off by the output limit. Half a command is never run, but talk that
                # was cut short can still be shown: it sends nothing to the desktop.
                spoken = _PARTIAL_RESPONSE.match(text)
                words = self._partial_string(text[spoken.end():]) if spoken else ""
                if words:
                    self.accepted_line, self.rejected_line = text, None
                    return Say(words + " ...")
            if delta.finish_reason != "stop":
                raise ParseError(f"abnormal_end_{delta.finish_reason}") from None
            raise ParseError("bad_json") from None
        self.closed = True
        self.rejected_line = text[:end]
        if not isinstance(reply, dict):
            raise ParseError("bad_json")
        keys = {str(key).lower(): value for key, value in reply.items()}
        keys.pop("kind", None)                        # says which of the two follows
        if ("command" in keys) == ("response" in keys):
            raise ParseError("need_command_or_response")
        if "response" in keys:
            words = keys["response"]
            if not isinstance(words, str) or not words.strip():
                raise ParseError("bad_response")
            command: Command = Say(words.strip())
        else:
            line = keys["command"]
            if isinstance(line, dict) and self.lenient:
                line = self._from_fields(line)
            if not isinstance(line, str):
                raise ParseError("bad_command_value")
            command = self._parse(self._closest(line) if self.lenient else line)
        self.accepted_line, self.rejected_line = text[:end], None
        return command

    @staticmethod
    def _partial_string(body: str) -> str:
        """The readable part of a JSON string that was cut off before its closing quote."""
        for cut in range(len(body), 0, -1):          # drop a dangling escape, if any
            try:
                return json.loads('"' + body[:cut] + '"').strip()
            except ValueError:
                continue
        return ""

    @staticmethod
    def _from_fields(fields: dict) -> str | None:
        """{"type": "click", "x": 40, "y": 80} -> "click 40 80". Values keep their order;
        text for type, open and done is quoted."""
        items = {str(key).lower(): value for key, value in fields.items()}
        verb = next((items.pop(key) for key in ("type", "name", "action") if key in items), None)
        if not isinstance(verb, str):
            return None
        quoted = verb.lower() in ("type", "open", "done")
        parts = [verb]
        for value in items.values():
            if isinstance(value, bool) or isinstance(value, (dict, list)):
                return None
            parts.append(json.dumps(value) if quoted and isinstance(value, str) else str(value))
        return " ".join(parts)

    @staticmethod
    def _closest(line: str) -> str:
        """Lenient mode: map near misses onto the grammar. Only the spelling is forgiven
        (case, a trailing full stop, commas, call syntax); the command must still be one
        of ours with valid arguments."""
        line = line.strip()
        if '"' in line:                                # leave quoted text exactly as written
            verb, _, rest = line.partition(" ")
            return f"{verb.lower()} {rest}" if rest else verb.lower()
        line = line.rstrip(".")
        call = _CALL.fullmatch(line)
        if call:
            line = f"{call[1]} {call[2]}"
        verb, _, rest = line.partition(" ")
        if verb.lower() in ("move", "click", "double", "drag", "scroll", "wait"):
            rest = " ".join(rest.replace(",", " ").split())
        return f"{verb.lower()} {rest}".strip()

    # ---- one line -----------------------------------------------------
    def _need(self, name: str) -> None:
        if name not in self.enabled:
            raise ParseError("verb_not_enabled")

    def _point(self, x: str, y: str, what: str) -> tuple[int, int]:
        px, py = int(x), int(y)
        width, height = self.image_wh
        if self.coordinate_space == "norm1000":
            if px > 1000 or py > 1000:
                raise ParseError(f"{what}_outside_image")
            px, py = min(width - 1, px * width // 1000), min(height - 1, py * height // 1000)
        if px >= width or py >= height:
            raise ParseError(f"{what}_outside_image")
        return px, py

    def _text(self, quoted: str, what: str, *, printable: bool) -> str:
        try:
            text = json.loads(quoted)
        except ValueError:
            raise ParseError(f"bad_{what}_arguments") from None
        if not isinstance(text, str) or not text or len(text) > MAX_TEXT:
            raise ParseError(f"bad_{what}_arguments")
        if printable and any(ord(c) < 32 or ord(c) == 127 for c in text):
            raise ParseError(f"bad_{what}_arguments")   # Enter and Tab go through `press`
        return text

    def _parse(self, line: str) -> Command:
        verb = line.split(" ", 1)[0]
        if verb not in VERBS:
            raise ParseError("unknown_verb")

        if verb in ("move", "click", "double", "drag", "scroll"):
            self._need(verb)
            pattern = {"move": _MOVE, "click": _CLICK, "double": _DOUBLE, "drag": _DRAG,
                       "scroll": _SCROLL}[verb]
            match = pattern.fullmatch(line)
            if not match:
                raise ParseError(f"bad_{verb}_arguments")
            x, y = self._point(match[1], match[2], verb)
            if verb == "move":
                return Move(x, y)
            if verb == "click":
                return Click(x, y, match[3] or "left", int(match[4] or 1))
            if verb == "double":
                return Click(x, y, "left", 2)
            if verb == "drag":
                return Drag(x, y, *self._point(match[3], match[4], verb))
            dx, dy = int(match[3]), int(match[4])
            if self.coordinate_space == "norm1000":
                dx = dx * self.image_wh[0] // 1000
                dy = dy * self.image_wh[1] // 1000
            if dx == 0 and dy == 0:
                raise ParseError("bad_scroll_arguments")
            return Scroll(x, y, dx, dy)

        if verb == "wait":
            self._need(verb)
            match = _WAIT.fullmatch(line)
            if not match or not 1 <= int(match[1]) <= 2000:
                raise ParseError("bad_wait_arguments")
            return Wait(int(match[1]))

        if verb == "type":
            match = _TYPE_EL.fullmatch(line)
            if match:
                self._need("type_element")
                return TypeElement(int(match[1]), self._text(match[2], "type", printable=True))
            self._need(verb)
            match = _TYPE.fullmatch(line)
            if not match:
                raise ParseError("bad_type_arguments")
            return Type(self._text(match[1], "type", printable=True))

        if verb == "press":
            match = _PRESS_EL.fullmatch(line)
            if match:
                self._need("press_element")
                return PressElement(int(match[1]))
            self._need(verb)
            match = _PRESS.fullmatch(line)
            chord = parse_chord(match[1]) if match else None
            if chord is None:
                raise ParseError("bad_press_arguments")
            return Press(chord)

        if verb in ("hold", "release"):
            self._need(verb)
            match = _HOLD.fullmatch(line)
            key = canonical(match[2]) if match else None
            if key is None:
                raise ParseError(f"bad_{verb}_arguments")
            return Hold(key) if verb == "hold" else Release(key)

        if verb == "focus":
            self._need(verb)
            match = _FOCUS.fullmatch(line)
            if not match:
                raise ParseError("bad_focus_arguments")
            return Focus(int(match[1]))

        if verb == "open":
            self._need(verb)
            match = _OPEN.fullmatch(line)
            if not match:
                raise ParseError("bad_open_arguments")
            return Open(self._text(match[1], "open", printable=True))

        self._need(verb)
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
