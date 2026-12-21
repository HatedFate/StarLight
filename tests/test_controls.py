"""Every desktop command: grammar, the shared adapter logic, and the full path through
the gate and the verifier on the simulated desktop."""
import sys
import time
import json
import unittest

from starlight.act.adapters.base import BaseDesktop
from starlight.brain.events import Instruction, Resume, Stop
from starlight.core.commands import ALL_COMMANDS, CommandParser, ParseError
from starlight.core.config import Config
from starlight.core.keys import KEYS, parse_chord
from starlight.core.records import (Click, Delta, Drag, Focus, Hold, Mode, Move, Open, Press,
                               PressElement, ReceiptStatus, Release, Scroll, Type, TypeElement)

from .helpers import Rig

SEARCH, GO = (320, 180), (470, 180)          # centres of the simulator's field and button


def parse(line, enabled=ALL_COMMANDS, wh=(640, 360), **options):
    parser = CommandParser(wh, enabled, **options)
    return parser.feed(Delta("s", 0, "r", 0, line + "\n", False))


class GrammarTests(unittest.TestCase):
    def test_every_command_parses(self):
        cases = {
            "move 10 20": Move(10, 20),
            "click 10 20": Click(10, 20),
            "click 10 20 right": Click(10, 20, "right"),
            "click 10 20 x3": Click(10, 20, "left", 3),
            "click 10 20 middle x2": Click(10, 20, "middle", 2),
            "double 10 20": Click(10, 20, "left", 2),
            "drag 10 20 90 80": Drag(10, 20, 90, 80),
            "scroll 500 300 0 -5": Scroll(500, 300, 0, -5),
            'type "MIT"': Type("MIT"),
            'type "say \\"hi\\" é"': Type('say "hi" é'),
            "press cmd+l": Press(("cmd", "l")),
            "press Control+Shift+Tab": Press(("ctrl", "shift", "tab")),
            "press enter": Press(("enter",)),
            "hold shift": Hold("shift"),
            "release shift": Release("shift"),
            "focus #12": Focus(12),
            "press #12": PressElement(12),
            'type #12 "MIT"': TypeElement(12, "MIT"),
            'open "Safari"': Open("Safari"),
        }
        for line, expected in cases.items():
            self.assertEqual(parse(line), expected, line)

    def test_malformed_commands_fail_closed(self):
        for line in ["move 10", "move 640 10", "click 10 20 up", "click 10 20 x4",
                     "click 10 20 x2 right", "double 10 20 x2", "drag 10 20 90", "drag 1 2 3 360",
                     "scroll 10 20 0 0", "scroll 10 20 1", "scroll 10 20 0 --5", "type MIT",
                     'type ""', 'type "a\\nb"', 'type "a\\tb"', "press", "press ctrl+",
                     "press ctrl+a+b", "press ctrl+ctrl", "press banana", "hold", "hold banana",
                     "focus 12", "focus #0", "press #x", 'type #12', 'open Safari',
                     'open ""', "click 10 20 ", " click 10 20", "CLICK 10 20"]:
            with self.assertRaises(ParseError, msg=line):
                parse(line)

    def test_only_enabled_commands_are_accepted(self):
        for line, name in [("move 1 2", "move"), ("double 1 2", "double"), ("drag 1 2 3 4", "drag"),
                           ("scroll 1 2 0 5", "scroll"), ('type "a"', "type"),
                           ("press enter", "press"), ("hold shift", "hold"),
                           ("release shift", "release"), ("focus #1", "focus"),
                           ("press #1", "press_element"), ('type #1 "a"', "type_element"),
                           ('open "x"', "open")]:
            others = tuple(n for n in ALL_COMMANDS if n != name)
            with self.assertRaises(ParseError, msg=line) as caught:
                parse(line, enabled=others)
            self.assertEqual(str(caught.exception), "verb_not_enabled")
            self.assertIsNotNone(parse(line, enabled=(name,)))

    def test_chords_are_canonical(self):
        self.assertEqual(parse_chord("shift+cmd+T"), ("shift", "cmd", "t"))
        self.assertEqual(parse_chord("win+option+del"), ("alt", "cmd", "delete"))
        self.assertIsNone(parse_chord("a+b"))

    def test_normalized_coordinates_scale_to_the_image(self):
        self.assertEqual(parse("click 500 500", coordinate_space="norm1000"), Click(320, 180))
        self.assertEqual(parse("click 1000 1000", coordinate_space="norm1000"), Click(639, 359))
        self.assertEqual(parse("scroll 0 0 0 500", coordinate_space="norm1000"),
                         Scroll(0, 0, 0, 180))
        with self.assertRaises(ParseError):
            parse("click 1001 5", coordinate_space="norm1000")
        self.assertEqual(parse("click 500 300", wh=(1280, 720)), Click(500, 300))

    def test_lenient_mode_skips_preamble_but_not_bad_commands(self):
        def feed(text):
            parser = CommandParser((640, 360), ALL_COMMANDS, lenient=True)
            return parser.feed(Delta("s", 0, "r", 0, text, True, "stop"))
        self.assertEqual(feed("\n\n  click 10 20  \n"), Click(10, 20))
        self.assertEqual(feed("```\nclick 10 20\n```\n"), Click(10, 20))
        self.assertEqual(feed("```text\nclick 10 20"), Click(10, 20))
        # Near misses in spelling are mapped onto the grammar...
        for near in ["click(10, 20)\n", "Click 10, 20.\n", "click 10 20 left 1\n",
                     "CLICK 10 20 left x1\n"]:
            self.assertEqual(feed(near), Click(10, 20), near)
        self.assertEqual(feed("click 10 20 right 2\n"), Click(10, 20, "right", 2))
        self.assertEqual(feed('Type "Hello, World."\n'), Type("Hello, World."))
        # ...but nothing that is not one of our commands with valid arguments.
        for bad in ["Sure! click 10 20\n", "\n\nclick 10 20 and more\n", "tap(10, 20)\n",
                    "click 10 20 left 4\n", "click 9999 20\n", "click ten 20\n"]:
            with self.assertRaises(ParseError, msg=bad):
                feed(bad)


class ReplySchemaTests(unittest.TestCase):
    def test_schema_is_made_of_typed_actions_limited_to_the_enabled_ones(self):
        from starlight.core.commands import ACTIONS, reply_schema
        schema = reply_schema(("click", "type", "press", "wait", "done"), max_commands=2)
        self.assertEqual(list(schema["properties"]), ["reply", "actions", "done"])
        self.assertEqual(schema["required"], ["reply", "actions", "done"])
        self.assertFalse(schema["additionalProperties"])
        self.assertEqual(schema["properties"]["actions"]["maxItems"], 2)
        shapes = schema["properties"]["actions"]["items"]["anyOf"]
        self.assertEqual([shape["properties"]["action"]["const"] for shape in shapes],
                         ["click", "type", "press", "wait"])      # done is a field, not an action
        for shape in shapes:                                  # `action` decides the shape first
            self.assertEqual(next(iter(shape["properties"])), "action")
            self.assertEqual(shape["required"][0], "action")
            self.assertFalse(shape["additionalProperties"])
        click = shapes[0]
        self.assertEqual(click["required"], ["action", "x", "y"])     # button and count optional
        self.assertEqual(set(click["properties"]), {"action", "x", "y", "button", "count"})
        self.assertEqual(set(ACTIONS), set(ALL_COMMANDS) - {"done"})   # one table covers them all

    def test_typed_actions_are_read_back_as_commands(self):
        from starlight.core.commands import CommandParser, ParseError
        from starlight.core.records import (Click, Delta, Drag, Hold, Press, PressElement,
                                            Scroll, Type, TypeElement, Wait)

        def read(action, **parser):
            parser = CommandParser((1000, 800), ALL_COMMANDS, reply_format="json", **parser)
            reply = json.dumps({"reply": "", "actions": [action], "done": False})
            return parser.feed(Delta("s", 0, "r", 0, reply, True, "stop"))

        for action, command in (
                ({"action": "click", "x": 40, "y": 80}, Click(40, 80)),
                ({"action": "click", "x": 40, "y": 80, "button": "right", "count": 2},
                 Click(40, 80, "right", 2)),
                ({"action": "double", "x": 40, "y": 80}, Click(40, 80, "left", 2)),
                ({"action": "drag", "x": 1, "y": 2, "x2": 3, "y2": 4}, Drag(1, 2, 3, 4)),
                ({"action": "scroll", "x": 5, "y": 6, "dx": 0, "dy": -240}, Scroll(5, 6, 0, -240)),
                ({"action": "type", "text": 'say "hi" to C:\\temp'}, Type('say "hi" to C:\\temp')),
                ({"action": "press", "keys": "cmd+shift+t"}, Press(("shift", "cmd", "t"))),
                ({"action": "hold", "key": "shift"}, Hold("shift")),
                ({"action": "press_element", "element": 7}, PressElement(7)),
                ({"action": "type_element", "element": 7, "text": "MIT"}, TypeElement(7, "MIT")),
                ({"action": "wait", "ms": 250}, Wait(250))):
            self.assertEqual(read(action), command, action)
        self.assertEqual(read({"action": "click", "x": 500, "y": 500}, coordinate_space="norm1000"),
                         Click(500, 400))
        for bad, reason in (({"action": "teleport", "x": 1}, "unknown_action"),
                            ({"action": "click", "x": 40}, "bad_click_fields"),
                            ({"action": "click", "x": "40", "y": 80}, "bad_click_fields"),
                            ({"action": "click", "x": 40, "y": 80, "force": True}, "bad_click_fields"),
                            ({"action": "click", "x": 4000, "y": 80}, "click_outside_image"),
                            ({"action": "type", "text": ""}, "bad_type_arguments"),
                            ({"action": "press", "keys": "not a key"}, "bad_press_arguments")):
            with self.assertRaises(ParseError, msg=bad) as caught:
                read(bad)
            self.assertEqual(str(caught.exception), reason, bad)

    def test_bare_text_in_a_reply_is_typed_as_written(self):
        from starlight.core.commands import CommandParser
        from starlight.core.records import Delta, Press, Type
        for written, typed in (("type MIT, Cambridge", "MIT, Cambridge"),
                               ("type it's 5 o'clock", "it's 5 o'clock"),
                               ('type \\"MIT\\"', "MIT"),            # the quoted form still works
                               ('type say \\"hi\\" now', 'say "hi" now')):
            parser = CommandParser((100, 100), ("type", "press"), reply_format="json")
            reply = '{"reply": "", "commands": ["%s", "press enter"], "done": false}' % written
            self.assertEqual(parser.feed(Delta("s", 0, "r", 0, reply, True, "stop")),
                             Type(typed), written)
            self.assertEqual(parser.queued, (Press(("enter",)),))

    def test_schema_is_sent_only_when_asked_for(self):
        from starlight.providers.model import ModelClient
        rig = Rig()
        rig.send(Instruction("Focus Search"))
        rig.frame()
        request = rig.requests[-1]
        self.assertNotIn("response_format", ModelClient(None, Config()).build_payload(request))
        payload = ModelClient(None, Config(constrain_output=True)).build_payload(request)
        self.assertEqual(payload["response_format"]["type"], "json_schema")
        self.assertIn("actions", payload["response_format"]["json_schema"]["schema"]["properties"])
        line = ModelClient(None, Config(constrain_output=True, reply_format="line"))
        self.assertNotIn("response_format", line.build_payload(request))


class Recorder(BaseDesktop):
    """A BaseDesktop whose primitives only write down what they were asked to do."""

    def __init__(self):
        super().__init__()
        self.log = []

    def _sleep(self, seconds):
        pass

    def _pointer_move(self, x, y):
        self.log.append(("move", x, y, self._held_button))
        return True

    def _button(self, button, down, x, y, count=1):
        self.log.append(("down" if down else "up", button, x, y, count))
        return True

    def _wheel(self, x, y, dx, dy):
        self.log.append(("wheel", x, y, dx, dy))
        return True

    def _key(self, key, down):
        self.log.append(("key", key, down))
        return True

    def _text(self, text):
        self.log.append(("text", text))
        return True

    def _open(self, target):
        self.log.append(("open", target))
        return True


class SmoothRecorder(Recorder):
    """A Recorder that knows where its pointer is and has smooth input on."""
    smooth = True

    def __init__(self):
        super().__init__()
        self.at = (0.0, 0.0)
        self.slept = 0.0

    def pointer(self):
        return self.at

    def _sleep(self, seconds):
        self.slept += seconds

    def _pointer_move(self, x, y):
        self.at = (float(x), float(y))
        return super()._pointer_move(x, y)


class SmoothInputTests(unittest.TestCase):
    def test_the_pointer_travels_to_a_click_and_the_press_is_held(self):
        import math
        desk = SmoothRecorder()
        self.assertTrue(desk.send(Click(600, 400), ((600, 400),)))
        moves = [(e[1], e[2]) for e in desk.log if e[0] == "move"]
        self.assertGreater(len(moves), 10)                    # a path, not a jump
        self.assertEqual(moves[-1], (600, 400))               # that ends exactly on the target
        steps = [math.hypot(bx - ax, by - ay) for (ax, ay), (bx, by) in zip(moves, moves[1:])]
        self.assertLess(steps[0], max(steps))                 # slow at the start
        self.assertLess(steps[-1], max(steps))                # and at the end
        self.assertLess(max(steps), 60)                       # no large hop in between
        self.assertTrue(any(abs(y - x * 400 / 600) > 2 for x, y in moves[1:-1]))   # bowed
        self.assertEqual([e[0] for e in desk.log if e[0] in ("down", "up")], ["down", "up"])
        self.assertLess(desk.slept, 0.6)                      # bounded: a stop must not wait long

    def test_text_is_typed_key_by_key_and_long_text_stays_under_a_second(self):
        desk = SmoothRecorder()
        desk.send(Type("Hello, world"), ())
        typed = [e[1] for e in desk.log]
        self.assertEqual("".join(typed), "Hello, world")
        self.assertEqual(len(typed), 12)                      # one key at a time
        self.assertLess(desk.slept, 0.5)

        desk = SmoothRecorder()
        text = "long " * 100
        desk.send(Type(text), ())
        typed = [e[1] for e in desk.log]
        self.assertEqual("".join(typed), text)                # nothing lost or reordered
        self.assertLessEqual(len(typed), 60)
        self.assertLess(desk.slept, 1.0)

    def test_scroll_arrives_in_shrinking_ticks_that_add_up(self):
        desk = SmoothRecorder()
        desk.at = (100.0, 100.0)
        desk.send(Scroll(0, 0, 0, 480), ((100, 100),))
        ticks = [e[4] for e in desk.log if e[0] == "wheel"]
        self.assertEqual(sum(ticks), 480)
        self.assertGreater(len(ticks), 4)
        self.assertGreater(ticks[0], ticks[-1])               # eases to a stop

    def test_smooth_is_off_unless_asked_and_needs_a_pointer_position(self):
        desk = Recorder()                                     # plain: one move, one text event
        desk.send(Click(600, 400), ((600, 400),))
        desk.send(Type("Hello"), ())
        self.assertEqual([e for e in desk.log if e[0] in ("move", "text")],
                         [("move", 600, 400, None), ("text", "Hello")])


class BaseDesktopTests(unittest.TestCase):
    def test_click_variants(self):
        desk = Recorder()
        self.assertTrue(desk.send(Click(1, 2, "right", 3), ((10, 20),)))
        self.assertEqual(desk.log, [("move", 10, 20, None)] + [
            (kind, "right", 10, 20, n) for n in (1, 2, 3) for kind in ("down", "up")])
        self.assertGreater(desk.last_input_s, 0)

    def test_drag_holds_the_button_for_the_whole_path(self):
        desk = Recorder()
        desk.send(Drag(0, 0, 8, 8), ((100, 100), (180, 260)))
        self.assertEqual(desk.log[0], ("move", 100, 100, None))
        self.assertEqual(desk.log[1], ("down", "left", 100, 100, 1))
        moves = desk.log[2:-1]
        self.assertTrue(all(m[0] == "move" and m[3] == "left" for m in moves))
        self.assertEqual(moves[-1][1:3], (180, 260))
        self.assertEqual(desk.log[-1], ("up", "left", 180, 260, 1))
        self.assertIsNone(desk._held_button)

    def test_drag_releases_the_button_when_a_move_fails(self):
        class Failing(Recorder):
            def _pointer_move(self, x, y):
                if self._held_button:
                    raise OSError("lost the display")
                return super()._pointer_move(x, y)
        desk = Failing()
        with self.assertRaises(OSError):
            desk.send(Drag(0, 0, 8, 8), ((1, 1), (9, 9)))
        self.assertEqual(desk.log[-1][0], "up")

    def test_keyboard_commands(self):
        desk = Recorder()
        desk.send(Press(("ctrl", "shift", "t")), ())
        self.assertEqual(desk.log, [("key", "ctrl", True), ("key", "shift", True),
                                    ("key", "t", True), ("key", "t", False),
                                    ("key", "shift", False), ("key", "ctrl", False)])
        desk.log.clear()
        desk.send(Type("héllo"), ())
        desk.send(Scroll(0, 0, 3, -240), ((5, 6),))
        desk.send(Open("Notes"), ())
        desk.send(TypeElement(1, "x"), ((7, 8),))
        self.assertEqual(desk.log, [("text", "héllo"), ("move", 5, 6, None),
                                    ("wheel", 5, 6, 3, -240), ("open", "Notes"),
                                    ("move", 7, 8, None), ("down", "left", 7, 8, 1),
                                    ("up", "left", 7, 8, 1), ("text", "x")])

    def test_release_all_lets_go_of_held_keys(self):
        desk = Recorder()
        desk.send(Hold("shift"), ())
        desk.send(Hold("ctrl"), ())
        desk.send(Release("shift"), ())
        desk.log.clear()
        desk.release_all()
        self.assertEqual(desk.log, [("key", "ctrl", False)])
        desk.release_all()
        self.assertEqual(len(desk.log), 1)

    def test_every_adapter_maps_every_key(self):
        from starlight.act.adapters import linux, macos
        self.assertEqual(KEYS - set(macos.KEYCODES), set())
        self.assertEqual(len(set(macos.KEYCODES.values())), len(macos.KEYCODES))
        for key in KEYS:
            self.assertGreater(linux.keysym_for(key), 0)
        try:
            from starlight.act.adapters import windows
        except (ImportError, AttributeError):
            return
        self.assertEqual(KEYS - set(windows.VK), set())


def ready(rig, text="do it"):
    """Instruction given, first frame delivered, one request generating."""
    rig.send(Instruction(text))
    rig.frame()
    assert rig.ctl.mode is Mode.GENERATING


def full_rig(**config):
    config.setdefault("enabled_commands", ALL_COMMANDS)
    return Rig(**config)


def act(rig, line):
    """One model line, then one later frame for verification."""
    rig.say(line + "\n")
    if rig.ctl.mode is Mode.VERIFYING:
        rig.frame()


class CommandFlowTests(unittest.TestCase):
    def confirmed(self, rig, text):
        self.assertEqual(rig.ctl.receipts[-1].status, ReceiptStatus.CONFIRMED)
        self.assertEqual(rig.ctl.timeline[-1], ("action", f"{text} -> confirmed"))
        self.assertEqual(rig.ctl.mode, Mode.GENERATING)      # the next request is running

    def test_move(self):
        rig = full_rig()
        ready(rig)
        act(rig, "move 100 50")
        self.assertEqual([(e["type"], e["os_xy"]) for e in rig.desk.inputs()],
                         [("move", (200, 100))])
        self.assertEqual(rig.desk.pointer, (100, 50))
        self.confirmed(rig, "move 100 50")

    def test_double_click(self):
        rig = full_rig()
        ready(rig)
        act(rig, f"double {GO[0]} {GO[1]}")
        self.assertEqual(rig.desk.button.clicks, 2)
        self.assertEqual(rig.desk.inputs()[0]["count"], 2)
        self.confirmed(rig, f"double {GO[0]} {GO[1]}")

    def test_right_click_with_no_visible_effect_is_unknown(self):
        rig = full_rig(pause_on_unknown=True)
        ready(rig)
        rig.say(f"click {GO[0]} {GO[1]} right\n")
        self.assertEqual(rig.desk.inputs()[0]["button"], "right")
        self.assertEqual(rig.desk.button.clicks, 0)
        rig.frame()
        self.assertEqual(rig.ctl.mode, Mode.VERIFYING)       # nothing changed: not confirmed
        rig.fire("effect")
        self.assertEqual(rig.ctl.pause_reason, "unknown_outcome")
        self.assertEqual(len(rig.desk.inputs()), 1)          # never repeated

    def test_drag(self):
        rig = full_rig()
        ready(rig)
        act(rig, f"drag {GO[0]} {GO[1]} 100 300")
        event = rig.desk.inputs()[0]
        self.assertEqual((event["type"], event["os_xy"], event["to_os_xy"]),
                         ("drag", (940, 360), (200, 600)))
        self.assertEqual(rig.desk.button.bbox[:2], (440 - 370, 160 + 120))
        self.confirmed(rig, f"drag {GO[0]} {GO[1]} 100 300")

    def test_drag_end_outside_the_display_is_rejected(self):
        rig = full_rig()
        rig.desk.geometry = rig.desk.geometry.__class__(
            "sim-display", (0, 0), (1280, 720), (640, 360), (0.5, 0.5), (0, 0, 40, 0))
        ready(rig)
        rig.say(f"drag {GO[0]} {GO[1]} 620 300\n")           # 620 is in the right padding
        self.assertEqual(rig.desk.inputs(), [])
        self.assertEqual(rig.notes[-1].ids["reason"], "out_of_bounds")

    def test_scroll(self):
        rig = full_rig()
        ready(rig)
        act(rig, "scroll 320 100 0 240")
        event = rig.desk.inputs()[0]
        self.assertEqual((event["type"], event["dx"], event["dy"]), ("scroll", 0, 240))
        self.assertEqual(rig.desk.scroll_y, 240)
        self.confirmed(rig, "scroll 320 100 0 240")

    def test_scroll_with_no_visible_change_is_noted_not_fatal(self):
        rig = full_rig()
        ready(rig)
        rig.say("scroll 320 100 0 -240\n")                   # already at the top
        rig.frame()
        self.assertEqual(rig.ctl.mode, Mode.VERIFYING)
        rig.fire("effect")
        self.assertEqual(rig.ctl.mode, Mode.READY)
        self.assertEqual(rig.ctl.timeline[-1],
                         ("note", "scroll 320 100 0 -240 -> no visible change"))
        rig.frame()
        self.assertIn("no visible change", rig.requests[-1].prompt.task_text)

    def test_type_into_the_focused_field(self):
        rig = full_rig()
        ready(rig)
        act(rig, f"click {SEARCH[0]} {SEARCH[1]}")
        act(rig, 'type "MIT"')
        self.assertEqual(rig.desk.search.value, "MIT")
        self.confirmed(rig, 'type "MIT"')
        self.assertEqual([e["type"] for e in rig.desk.inputs()], ["click", "type"])
        # Notices and logs never carry the typed text.
        self.assertFalse(any("MIT" in str(n.ids) + n.text for n in rig.notes))

    def test_type_without_a_focused_field_is_rejected(self):
        rig = full_rig()
        ready(rig)
        rig.say('type "MIT"\n')
        self.assertEqual(rig.desk.inputs(), [])
        self.assertEqual(rig.notes[-1].ids["reason"], "no_focused_field")
        self.assertEqual(rig.ctl.mode, Mode.READY)

    def test_type_is_rejected_when_focus_moved_after_the_decision(self):
        rig = full_rig()
        ready(rig)
        act(rig, f"click {SEARCH[0]} {SEARCH[1]}")
        rig.desk.focus = None                                # the user clicked elsewhere
        rig.frame()
        rig.say('type "MIT"\n')
        self.assertEqual([e["type"] for e in rig.desk.inputs()], ["click"])
        self.assertEqual(rig.desk.search.value, "")

    def test_lost_acknowledgment_after_typing_pauses_without_retry(self):
        rig = full_rig(pause_on_unknown=True)
        ready(rig)
        act(rig, f"click {SEARCH[0]} {SEARCH[1]}")
        rig.desk.lose_next_ack = True
        rig.say('type "MIT"\n')
        self.assertEqual(rig.ctl.pause_reason, "unknown_outcome")
        rig.frame()
        rig.frame()
        self.assertEqual([e["type"] for e in rig.desk.inputs()], ["click", "type"])

    def test_press(self):
        rig = full_rig()
        ready(rig)
        act(rig, f"click {SEARCH[0]} {SEARCH[1]}")
        act(rig, "press enter")
        self.assertEqual(rig.desk.inputs()[-1]["keys"], ("enter",))
        self.assertEqual(rig.desk.submitted, [""])
        self.confirmed(rig, "press enter")

    def test_blocked_chord_never_reaches_the_desktop(self):
        rig = full_rig()
        ready(rig)
        for line in ("press cmd+q", "press alt+f4", "press q+cmd"):
            rig.say(line + "\n")
            self.assertEqual(rig.notes[-1].ids["reason"], "chord_blocked", line)
            rig.frame()
        self.assertEqual(rig.desk.inputs(), [])

    def test_confirm_key_waits_for_approval(self):
        rig = full_rig(confirm_keys=("enter",))
        ready(rig)
        rig.say("press enter\n")
        self.assertEqual(rig.ctl.pause_reason, "needs_approval")
        self.assertEqual(rig.desk.inputs(), [])
        rig.gate.approve_next()
        rig.send(Resume())
        rig.frame()
        rig.say("press enter\n")
        self.assertEqual([e["type"] for e in rig.desk.inputs()], ["press"])
        rig.frame()
        rig.fire("effect")                                   # Enter with no focus shows nothing
        rig.send(Resume())
        rig.frame()
        rig.say("press enter\n")                             # the approval was for one action
        self.assertEqual(rig.ctl.pause_reason, "needs_approval")
        self.assertEqual(len(rig.desk.inputs()), 1)

    def test_hold_and_release(self):
        rig = full_rig()
        ready(rig)
        act(rig, "hold shift")
        self.assertEqual(rig.desk.held, ["shift"])
        self.confirmed(rig, "hold shift")
        act(rig, "release shift")
        self.assertEqual(rig.desk.held, [])
        self.confirmed(rig, "release shift")

    def test_hold_is_limited_to_modifiers(self):
        rig = full_rig(max_held_keys=1)
        ready(rig)
        rig.say("hold a\n")
        self.assertEqual(rig.notes[-1].ids["reason"], "hold_not_modifier")
        rig.frame()
        act(rig, "hold shift")
        rig.say("hold ctrl\n")
        self.assertEqual(rig.notes[-1].ids["reason"], "too_many_held_keys")
        self.assertEqual(rig.desk.held, ["shift"])

    def test_stop_releases_held_keys(self):
        rig = full_rig()
        ready(rig)
        act(rig, "hold shift")
        rig.send(Stop())
        self.assertEqual(rig.desk.events[-1]["type"], "release_all")
        self.assertEqual(rig.desk.events[-1]["released"], ("shift",))
        self.assertEqual(rig.desk.held, [])

    def test_stop_after_parsing_a_keyboard_command_sends_nothing(self):
        rig = full_rig()
        ready(rig)
        act(rig, f"click {SEARCH[0]} {SEARCH[1]}")
        rig.say('type "MIT"\n', hold_dispatch=True)
        rig.send(Stop())
        receipt = rig.gate.dispatch(rig.held[0].action, rig.held[0].frame)
        self.assertEqual((receipt.status, receipt.reason), (ReceiptStatus.REJECTED, "blocked"))
        self.assertEqual([e["type"] for e in rig.desk.inputs()], ["click"])

    def test_element_commands(self):
        rig = full_rig()
        ready(rig)
        act(rig, "focus #1")
        self.assertIs(rig.desk.focus, rig.desk.search)
        self.assertEqual(rig.desk.inputs()[-1]["os_xy"], (640, 360))
        self.confirmed(rig, "focus #1")
        act(rig, "press #2")
        self.assertEqual(rig.desk.button.clicks, 1)
        self.confirmed(rig, "press #2")
        act(rig, 'type #1 "MIT"')
        self.assertEqual(rig.desk.search.value, "MIT")
        self.confirmed(rig, 'type #1 "MIT"')

    def test_element_commands_fail_closed(self):
        rig = full_rig()
        ready(rig)
        rig.say("press #9\n")                                # no such element in this frame
        self.assertEqual(rig.notes[-1].ids["reason"], "unknown_element")
        rig.frame()
        rig.say('type #2 "MIT"\n')                           # a button, not a field
        self.assertEqual(rig.notes[-1].ids["reason"], "not_a_text_field")
        rig.frame()
        rig.desk.move_button(0, 60)                          # the target moves after the decision
        stale = rig.ctl.active
        rig.frame()
        rig.say("press #2\n", request=stale)
        self.assertEqual(rig.notes[-1].ids["reason"], "target_moved")
        self.assertEqual(rig.desk.inputs(), [])

    def test_open_needs_the_allowlist(self):
        rig = full_rig(open_allowlist=("Notes",))
        ready(rig)
        self.assertIn("Notes", rig.requests[-1].prompt.system)
        rig.say('open "Terminal"\n')
        self.assertEqual(rig.notes[-1].ids["reason"], "open_not_allowed")
        self.assertEqual(rig.desk.inputs(), [])
        rig.frame()
        act(rig, 'open "notes"')
        self.assertEqual(rig.desk.opened, ["notes"])
        self.confirmed(rig, 'open "notes"')

    def test_modal_over_the_screen_rejects_keyboard_commands_too(self):
        rig = full_rig()
        ready(rig)
        rig.desk.modal_open = True
        rig.frame()
        rig.say("press enter\n")
        self.assertEqual(rig.notes[-1].ids["reason"], "modal_changed")
        self.assertEqual(rig.desk.inputs(), [])

    def test_dry_run_sends_nothing_for_any_command(self):
        for line in ("move 1 2", "scroll 320 100 0 240", "press enter", "hold shift",
                     f"drag {GO[0]} {GO[1]} 100 300"):
            rig = full_rig(dry_run=True)
            ready(rig)
            rig.say(line + "\n")
            self.assertEqual(rig.ctl.pause_reason, "dry_run", line)
            self.assertEqual(rig.desk.inputs(), [], line)

    def test_undo_reverses_the_last_actions_newest_first_and_says_what_it_could_not(self):
        from starlight.brain.events import Undo
        rig = full_rig()
        ready(rig)
        act(rig, f"click {SEARCH[0]} {SEARCH[1]}")
        act(rig, 'type "MIT"')
        act(rig, "scroll 320 180 0 240")
        if rig.ctl.mode is Mode.VERIFYING:
            rig.fire("effect")
        before = len(rig.desk.inputs())
        requests = len(rig.requests)
        rig.send(Undo(3, "ctrl+z"))
        for _ in range(6):                                    # each step: frame, then its effect
            rig.frame()
            if rig.ctl.mode is Mode.VERIFYING:
                rig.fire("effect")
        sent = rig.desk.inputs()[before:]
        self.assertEqual([e["type"] for e in sent], ["scroll", "press"])   # newest first
        self.assertEqual(rig.ctl.mode, Mode.IDLE)
        self.assertEqual(len(rig.requests), requests)         # the model was not asked
        note = rig.notes[-1]
        self.assertEqual(note.kind, "undo")
        self.assertIn("Undid 2 of the last 3 actions", note.text)
        self.assertIn(f"click {SEARCH[0]} {SEARCH[1]}", note.text)
        self.assertNotIn("MIT", note.text)

        rig.send(Undo(1, "ctrl+z"))                           # nothing is undone twice
        self.assertEqual(rig.notes[-1].text, "Nothing to undo.")
        self.assertEqual(len(rig.desk.inputs()), before + 2)

    def test_typed_commands_run_without_the_model_and_can_be_undone(self):
        from starlight.brain.events import Direct, Undo
        rig = full_rig()
        lines = ("click 640 360", 'type "MIT"')              # screen points, not image pixels
        rig.gate.trust(lines)
        rig.send(Direct(lines))
        for _ in range(6):
            rig.frame()
            if rig.ctl.mode is Mode.VERIFYING:
                rig.fire("effect")
        sent = rig.desk.inputs()
        self.assertEqual([e["type"] for e in sent], ["click", "type"])
        self.assertEqual(rig.desk.search.value, "MIT")       # it landed on the search field
        self.assertEqual(rig.requests, [])                    # the model was never asked
        self.assertEqual(rig.ctl.mode, Mode.IDLE)
        self.assertEqual(rig.notes[-1].kind, "direct")
        self.assertTrue(rig.notes[-1].text.startswith("Done: click 320 180"))
        self.assertNotIn("MIT", rig.notes[-1].text)

        rig.send(Undo(1, "ctrl+z"))                           # typed commands are remembered
        for _ in range(3):
            rig.frame()
            if rig.ctl.mode is Mode.VERIFYING:
                rig.fire("effect")
        self.assertEqual(rig.desk.inputs()[-1]["type"], "press")

        ready(rig)                                            # refused while a task runs
        rig.send(Direct(("centre:scroll 0 480",)))
        self.assertEqual(rig.notes[-1].text, "Busy with a task. Stop it first.")
        self.assertEqual(rig.ctl.mode, Mode.GENERATING)

    def test_what_counts_as_an_instant_command(self):
        from starlight.runtime import Instant
        instant = Instant("darwin")
        for text, lines in (("scroll down", ("centre:scroll 0 480",)),
                            ("Scroll up 3", ("centre:scroll 0 -1440",)),
                            ("press cmd+t", ("press cmd+t",)),
                            ("new tab", ("press cmd+t",)),
                            ("type hello world", ('type "hello world"',)),
                            ("open Safari", ('open "Safari"',)),
                            ("click 500 300", ("click 500 300",)),
                            ("again", ("click 500 300",))):
            self.assertEqual(instant.match(text), lines, text)
        self.assertEqual(Instant("linux").match("new tab"), ("press ctrl+t",))
        for task in ("open my last email and reply", "press the blue button", "click the Save button",
                     "scroll to the bottom of the page", "hello", "done", "press #3"):
            self.assertIsNone(Instant("darwin").match(task), task)
        self.assertIsNone(Instant("darwin").match("again"))       # nothing to repeat yet

    def test_a_typed_open_is_not_held_to_the_models_open_list(self):
        from starlight.core.records import Open
        rig = full_rig()
        self.assertEqual(rig.gate._policy(Open("Safari")), "open_not_allowed")
        rig.gate.trust(('open "Safari"',))
        self.assertEqual(rig.gate._policy(Open("Safari")), "allow")
        self.assertEqual(rig.gate._policy(Open("Terminal")), "open_not_allowed")
        rig.clock.advance(11_000_000_000)                     # the trust is short-lived
        self.assertEqual(rig.gate._policy(Open("Safari")), "open_not_allowed")

    def test_a_listed_target_is_clicked_at_its_centre_and_near_misses_snap(self):
        rig = full_rig(targets=True, snap_px=10)
        ready(rig)
        search = next(e for e in rig.ctl.active_frame.ui_map if e.role == "input")
        x, y, w, h = search.bbox
        system = rig.ctl.context.system
        self.assertIn("act on it by number", system)
        label = rig.requests[-1].prompt.task_text + str(rig.requests[-1].prompt)
        self.assertIn(f"#{search.id} input", label)
        rig.say(json.dumps({"reply": "", "actions": [
            {"action": "press_element", "element": search.id}], "done": False}))
        centre = (2 * (x + w // 2), 2 * (y + h // 2))        # the fake screen is twice the image
        click = rig.desk.inputs()[-1]
        self.assertEqual((click["type"], click["os_xy"]), ("click", centre))

        rig = full_rig(targets=True, snap_px=10)
        ready(rig)
        rig.say(f"click {x - 6} {y + 2}\n")                    # just outside the field
        self.assertEqual(rig.desk.inputs()[-1]["os_xy"], centre)
        rig = full_rig(targets=True, snap_px=10)
        ready(rig)
        rig.say("click 10 10\n")                              # nowhere near a target: left alone
        self.assertEqual(rig.desk.inputs()[-1]["os_xy"], (20, 20))

        rig = full_rig(targets=True)
        ready(rig)
        rig.say(json.dumps({"reply": "", "actions": [
            {"action": "press_element", "element": 999}], "done": False}))
        self.assertEqual(rig.desk.inputs(), [])               # no such number: nothing is sent
        self.assertEqual(rig.notes[-1].ids.get("reason"), "unknown_element")

    def test_only_a_desktop_that_can_list_targets_turns_the_list_on(self):
        from starlight.bootstrap import with_targets
        plain = Config(enabled_commands=("click", "done"))
        self.assertIs(with_targets(plain, Recorder()), plain)
        self.assertIs(with_targets(plain, None), plain)

        class Lister(Recorder):
            def targets(self, limit, ocr=True):
                return ()
        listed = with_targets(plain, Lister())
        self.assertTrue(listed.targets)
        self.assertEqual(listed.enabled_commands, ("click", "done", "press_element"))

    def test_undo_is_recognised_in_what_the_user_types(self):
        from starlight.runtime import undo_request
        for text, count in (("undo", 1), ("Undo 3", 3), ("/undo", 1), ("undo last 2", 2),
                            ("undo the last 4 actions", 4), (" undo 1 action ", 1)):
            self.assertEqual(undo_request(text), count, text)
        for text in ("undo my last email", "please undo", "redo", "undo -1", "undo 2 files"):
            self.assertIsNone(undo_request(text), text)

    def test_prompt_advertises_only_enabled_commands(self):
        system = Rig(enabled_commands=("click", "scroll", "done")).ctl.context.system
        self.assertIn('"action":"scroll"', system)
        for absent in ("drag", "type", "press", "open", "hold"):
            self.assertNotIn(f'"action":"{absent}"', system)
        line = Rig(enabled_commands=("click", "scroll", "done"), reply_format="line").ctl.context.system
        self.assertIn("scroll X Y DX DY", line)
        self.assertNotIn("drag X1", line)
        with self.assertRaises(ValueError):
            Config(enabled_commands=("click", "teleport"))


@unittest.skipUnless(sys.platform == "darwin", "macOS only")
class MacAdapterTests(unittest.TestCase):
    """Only what needs no permission and sends no input."""

    def setUp(self):
        from starlight.act.adapters.macos import MacDesktop
        self.desk = MacDesktop(1280, need_capture=False)

    def test_geometry_maps_model_pixels_to_points(self):
        from starlight.act.desktop import model_to_os
        geometry = self.desk.inspect().geometry
        _, _, width, height = self.desk.display_bounds()
        self.assertLessEqual(max(geometry.model_wh), 1280)
        mx, my = geometry.model_wh[0] // 2, geometry.model_wh[1] // 2
        x, y = model_to_os(geometry, mx, my)
        self.assertAlmostEqual(x, width / 2, delta=2)
        self.assertAlmostEqual(y, height / 2, delta=2)

    def test_foreground_window_and_idle_time(self):
        self.assertRegex(self.desk.inspect().window_id, r"^win:(none|\d+:\d+)$")
        self.assertGreaterEqual(self.desk.user_idle_s(), 0.0)

    def test_scaling_keeps_colours_and_orientation(self):
        import ctypes
        cg = self.desk._cg
        width, height = 8, 4
        pixels = bytearray(width * height * 4)
        for y in range(height):
            for x in range(width):
                top, left = y < height // 2, x < width // 2
                pixels[(y * width + x) * 4:(y * width + x) * 4 + 3] = (
                    (255, 0, 0) if top and left else (0, 255, 0) if top else (0, 0, 255))
        buffer = ctypes.create_string_buffer(bytes(pixels), len(pixels))
        space = cg.CGColorSpaceCreateDeviceRGB()
        context = cg.CGBitmapContextCreate(buffer, width, height, 8, width * 4, space, 5)
        source = cg.CGBitmapContextCreateImage(context)
        try:
            image = self.desk.scale_image(source, (width, height))
        finally:
            cg.CGImageRelease(source)
            cg.CGContextRelease(context)
            cg.CGColorSpaceRelease(space)

        def pixel(x, y):
            return tuple(image.pixels[(y * width + x) * 3:(y * width + x) * 3 + 3])
        self.assertEqual(pixel(0, 0), (255, 0, 0))            # top left is red
        self.assertEqual(pixel(width - 1, 0), (0, 255, 0))    # top right is green
        self.assertEqual(pixel(0, height - 1), (0, 0, 255))   # the bottom is blue

    def test_input_without_permission_raises_instead_of_pretending(self):
        if self.desk.can_post():
            self.skipTest("this process may post input; not sending any from a test")
        for command, points in ((Move(1, 1), ((5, 5),)), (Press(("shift",)), ()),
                                (Type("x"), ())):
            with self.assertRaises(PermissionError):
                self.desk.send(command, points)
        self.desk.release_all()


@unittest.skipUnless(sys.platform == "win32", "Windows only")
class WindowsStructTests(unittest.TestCase):
    def test_input_struct_has_the_size_sendinput_expects(self):
        import ctypes
        from starlight.act.adapters import windows
        self.assertEqual(ctypes.sizeof(windows._INPUT), 40 if ctypes.sizeof(ctypes.c_void_p) == 8
                         else 28)


if __name__ == "__main__":
    unittest.main()
