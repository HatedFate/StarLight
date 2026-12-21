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
_PARTIAL_RESPONSE = re.compile(r'\{\s*(?:"kind"\s*:\s*"[a-z]*"\s*,\s*)?"(?:response|reply)"\s*:\s*"',
                               re.IGNORECASE)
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


# ---- typed actions ----------------------------------------------------------------
# What the model writes: one object per action, e.g. {"action": "click", "x": 320, "y": 180}.
# This table is the single definition. The schema sent to the model, the help text in the
# prompt and the check of what comes back are all made from it. Each field is
# (name, kind, required); `action` itself always comes first, so a constrained decoder
# knows which shape it is writing before it writes anything else.
ACTIONS: dict[str, tuple[tuple[str, str, bool], ...]] = {
    "move": (("x", "coord", True), ("y", "coord", True)),
    "click": (("x", "coord", True), ("y", "coord", True), ("button", "button", False),
              ("count", "count", False)),
    "double": (("x", "coord", True), ("y", "coord", True)),
    "drag": (("x", "coord", True), ("y", "coord", True), ("x2", "coord", True),
             ("y2", "coord", True)),
    "scroll": (("x", "coord", True), ("y", "coord", True), ("dx", "delta", True),
               ("dy", "delta", True)),
    "type": (("text", "text", True),),
    "press": (("keys", "keys", True),),
    "hold": (("key", "modifier", True),),
    "release": (("key", "modifier", True),),
    "focus": (("element", "element", True),),
    "press_element": (("element", "element", True),),
    "type_element": (("element", "element", True), ("text", "text", True)),
    "open": (("target", "text", True),),
    "wait": (("ms", "ms", True),),
}
_KIND_SCHEMA = {
    "coord": {"type": "integer"},
    "delta": {"type": "integer"},
    "ms": {"type": "integer"},
    "element": {"type": "integer"},
    "count": {"enum": [1, 2, 3]},
    "button": {"enum": ["left", "right", "middle"]},
    "modifier": {"enum": ["ctrl", "alt", "shift", "cmd"]},
    "keys": {"type": "string", "pattern": "^[a-z0-9]+(\\+[a-z0-9]+){0,3}$"},
    "text": {"type": "string", "minLength": 1, "maxLength": 300},
}


def action_schema(enabled: tuple[str, ...]) -> dict:
    """JSON schema for one action object, limited to the enabled actions."""
    shapes = []
    for name, fields in ACTIONS.items():
        if name not in enabled:
            continue
        properties = {"action": {"const": name}}
        properties.update({key: _KIND_SCHEMA[kind] for key, kind, _ in fields})
        shapes.append({"type": "object", "additionalProperties": False,
                       "required": ["action", *(key for key, _, needed in fields if needed)],
                       "properties": properties})
    return {"anyOf": shapes}


def action_line(fields: dict) -> str:
    """One action object as a line of the command grammar, which is what is checked,
    sent to the PC and shown to people. Raises ParseError for a shape that is not one
    of ACTIONS; the values themselves are checked when the line is parsed."""
    if not isinstance(fields, dict):
        raise ParseError("bad_action")
    items = {str(key).lower(): value for key, value in fields.items()}
    name = items.pop("action", None)
    if not isinstance(name, str) or name.lower() not in ACTIONS:
        raise ParseError("unknown_action")
    name = name.lower()
    spec = ACTIONS[name]
    if set(items) - {key for key, _, _ in spec}:
        raise ParseError(f"bad_{name}_fields")
    values = {}
    for key, kind, needed in spec:
        if key not in items or items[key] is None:
            if needed:
                raise ParseError(f"bad_{name}_fields")
            continue
        value = items[key]
        wants_text = kind in ("text", "keys", "modifier", "button")
        if isinstance(value, bool) or not isinstance(value, str if wants_text else int):
            raise ParseError(f"bad_{name}_fields")
        values[key] = value
    if name == "click":
        line = f"click {values['x']} {values['y']}"
        if values.get("button", "left") != "left":
            line += f" {values['button']}"
        return line + (f" x{values['count']}" if values.get("count", 1) != 1 else "")
    if name == "type":
        return f"type {json.dumps(values['text'])}"
    if name == "open":
        return f"open {json.dumps(values['target'])}"
    if name == "press":
        return f"press {values['keys']}"
    if name == "focus":
        return f"focus #{values['element']}"
    if name == "press_element":
        return f"press #{values['element']}"
    if name == "type_element":
        return f"type #{values['element']} {json.dumps(values['text'])}"
    return " ".join([name, *(str(values[key]) for key, _, _ in spec)])


def reply_schema(enabled: tuple[str, ...], max_response_chars: int = 600,
                 max_commands: int = 3) -> dict:
    """JSON schema for one reply, for servers that can constrain output to a schema:

        {"reply": "...", "actions": [{"action": "click", "x": 320, "y": 180}], "done": false}

    `reply` comes first, so the model says what it is about to do before it commits to
    actions. Every action is a typed object, so text is an ordinary JSON string and
    needs no quoting rules of its own. The reply is still checked when it comes back:
    the schema only keeps the model from producing one that could not be valid."""
    return {"type": "object", "additionalProperties": False,
            "required": ["reply", "actions", "done"],
            "properties": {
                "reply": {"type": "string", "maxLength": max_response_chars},
                "actions": {"type": "array", "maxItems": max_commands,
                            "items": action_schema(enabled)},
                "done": {"type": "boolean"}}}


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
                 lenient: bool = False, reply_format: str = "line",
                 max_commands: int = 3) -> None:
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
        self.max_commands = max(1, max_commands)
        self.reply_text = ""                      # what the model said alongside its commands
        self.queued: tuple[Command, ...] = ()     # its commands after the first, in order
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
        if self.reply_format == "json" and self.lenient:
            # Words before the object ("Sure! {...}") are dropped, unless the line is a
            # plain command, which may itself contain a brace (type "{").
            start = self._buffer.find("{")
            lead = self._buffer[:start].split()
            if start > 0 and not (lead and lead[0].lower() in VERBS):
                self._buffer = self._buffer[start:]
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
        """The reply is one JSON object:

            {"reply": "...", "actions": [{"action": "click", "x": 320, "y": 180}], "done": false}

        Returns the first thing to do: the first action, or Say when there are none, or
        Done. The remaining ones are left in `queued` and the words in `reply_text`.
        Older forms are still read: "commands" holding command lines, and
        {"kind": ..., "command" | "response": ...}. The
        object may span lines, so it is complete when it parses, not at a newline."""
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
        words = keys.get("reply", keys.get("response", ""))
        if words is None:
            words = ""
        if not isinstance(words, str):
            raise ParseError("bad_reply")
        words = words.strip()
        lines = keys.get("actions", keys.get("commands", keys.get("command")))
        if lines is None:
            lines = []
        elif not isinstance(lines, list):
            lines = [lines]                           # one command, not in a list
        finished = keys.get("done") is True
        if not lines and not words and not finished:
            raise ParseError("need_reply_or_commands")
        if len(lines) > self.max_commands:            # the rest is planned again later
            lines, finished = lines[:self.max_commands], False
        commands: list[Command] = []
        for line in lines:
            if isinstance(line, dict):                # a typed action
                try:
                    line = action_line(line)
                except ParseError:
                    if not self.lenient:
                        raise
                    line = self._from_fields(line)    # near miss: {"type": "click", ...}
                    if line is None:
                        raise
            if not isinstance(line, str):
                raise ParseError("bad_command_value")
            line = self._bare_text(line)
            commands.append(self._parse(self._closest(line) if self.lenient else line))
            if isinstance(commands[-1], Done):        # nothing runs after done
                finished = False
                break
        if finished:
            commands.append(Done(words or "done"))
        if not commands:
            commands.append(Say(words))
        self.reply_text = "" if isinstance(commands[0], (Say, Done)) else words
        self.queued = tuple(commands[1:])
        self.accepted_line, self.rejected_line = text[:end], None
        return commands[0]

    def _bare_text(self, line: str) -> str:
        """Inside a JSON reply the text of `type` and `open` is written bare:
        `type Safari`. Turn it into the quoted form of the grammar. Text that already
        is one JSON string is left alone."""
        element = r"(?: #[1-9][0-9]{0,5})?" if "type_element" in self.enabled else ""
        match = re.fullmatch(rf"\s*(type{element}|open) (.+?)\s*", line, re.DOTALL | re.IGNORECASE)
        if match is None:
            return line
        try:
            quoted = isinstance(json.loads(match[2]), str)
        except ValueError:
            quoted = False
        return line if quoted else f"{match[1].lower()} {json.dumps(match[2])}"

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
