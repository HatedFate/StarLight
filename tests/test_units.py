"""Parser, coordinate transform, frame memory, prompt builder and SSE decoding."""
import unittest

from starlight.core.commands import CommandParser, ParseError
from starlight.core.config import Config
from starlight.brain.context import ContextBuilder, ContextOverflow, Snapshot
from starlight.act.desktop import OutOfBounds, model_to_os, model_to_source
from starlight.brain.events import Instruction
from starlight.providers.model import SSEDecoder, to_messages
from starlight.core.records import Click, Delta, Done, Geometry, Mode, Wait
from starlight.sim import SimElement
from tests.helpers import Rig

ENABLED = ("click", "wait", "done")


def feed(parser, *texts, final=False, reason=None):
    out = None
    for i, text in enumerate(texts):
        last = final and i == len(texts) - 1
        out = parser.feed(Delta("s", 0, "r", i, text, last, (reason or "stop") if last else None))
    return out


class ParserTests(unittest.TestCase):
    def parser(self):
        return CommandParser((640, 360), ENABLED)

    def test_click_split_across_three_deltas(self):
        parser = self.parser()
        self.assertIsNone(parser.feed(Delta("s", 0, "r", 0, "cli", False)))
        self.assertIsNone(parser.feed(Delta("s", 0, "r", 1, "ck 320 ", False)))
        self.assertEqual(parser.feed(Delta("s", 0, "r", 2, "180\n", False)), Click(320, 180))

    def test_only_the_first_line_counts(self):
        parser = self.parser()
        self.assertEqual(feed(parser, "click 1 2\nclick 3 4\n"), Click(1, 2))
        self.assertIsNone(parser.feed(Delta("s", 0, "r", 1, "click 5 6\n", False)))

    def test_invalid_first_line_fails_even_if_a_valid_line_follows(self):
        with self.assertRaises(ParseError):
            feed(self.parser(), "please click\nclick 3 4\n")

    def test_end_of_stream_without_newline(self):
        self.assertEqual(feed(self.parser(), "wait 250", final=True), Wait(250))
        with self.assertRaises(ParseError):
            feed(self.parser(), "wait 250", final=True, reason="length")
        with self.assertRaises(ParseError):
            feed(self.parser(), "", final=True)

    def test_strict_syntax(self):
        good = {"click 0 0": Click(0, 0), "click 639 359": Click(639, 359),
                "wait 1": Wait(1), "wait 2000": Wait(2000),
                'done "Search open"': Done("Search open"), "click 5 6\r": Click(5, 6)}
        for line, expected in good.items():
            self.assertEqual(feed(self.parser(), line + "\n"), expected, line)
        bad = ["click 640 0", "click 0 360", "click -1 5", "click 01 5", "click 1", "click 1 2 4",
               " click 1 2", "click  1 2", "Click 1 2", "wait 0", "wait 2001", "wait 1.5",
               "done Search", 'done "a" extra', "done 5", "type \"x\"", "rm -rf /", "", "```"]
        for line in bad:
            with self.assertRaises(ParseError, msg=line):
                feed(self.parser(), line + "\n")

    def test_disabled_verb_out_of_order_and_overflow(self):
        with self.assertRaises(ParseError):
            feed(CommandParser((640, 360), ("wait", "done")), "click 1 2\n")
        parser = self.parser()
        parser.feed(Delta("s", 0, "r", 0, "cli", False))
        with self.assertRaises(ParseError):
            parser.feed(Delta("s", 0, "r", 2, "ck 1 2\n", False))
        with self.assertRaises(ParseError):
            feed(self.parser(), "x" * 1025)


class GeometryTests(unittest.TestCase):
    def test_specification_example(self):
        g = Geometry("d", (0, 0), (1280, 720), (640, 360), (0.5, 0.5))
        self.assertEqual(model_to_source(g, 320, 180), (640.0, 360.0))
        self.assertEqual(model_to_os(g, 320, 180), (640, 360))

    def test_padding_scaling_and_negative_origin(self):
        # 1920x1080 at 2 pixels per OS unit, letterboxed into 640x400 with 20 px bars.
        g = Geometry("d", (-960, 0), (1920, 1080), (640, 400), (1 / 3, 1 / 3),
                     (0, 20, 0, 20), (2.0, 2.0))
        self.assertEqual(model_to_os(g, 300, 200), (-960 + 450, 270))
        for x, y in ((300, 19), (300, 380), (640, 200), (-1, 200)):
            with self.assertRaises(OutOfBounds):
                model_to_os(g, x, y)

    def test_halves_round_up_consistently(self):
        g = Geometry("d", (0, 0), (100, 100), (100, 100), (1.0, 1.0), (0, 0, 0, 0), (2.0, 2.0))
        self.assertEqual([model_to_os(g, x, 0)[0] for x in (1, 3, 5)], [1, 2, 3])


class MemoryTests(unittest.TestCase):
    def test_thirty_fps_replay_respects_frame_cap_and_never_restarts_inference(self):
        rig = Rig()
        rig.send(Instruction("Focus Search"))
        rig.frame()
        self.assertEqual(rig.ctl.mode, Mode.GENERATING)
        for i in range(300):
            if i % 2 == 0:
                rig.desk.move_button(0, 20 if (i // 2) % 2 == 0 else -20)
            rig.frame(advance_ms=33)
            self.assertLessEqual(rig.memory.count, rig.cfg.ring_max_frames)
        self.assertEqual(rig.memory.count, 32)
        self.assertEqual(len(rig.requests), 1)
        self.assertEqual(rig.cancelled, [])
        self.assertEqual(rig.ctl.active.frame_id, 1)

    def test_byte_cap(self):
        frame_bytes = 640 * 360 + 32 * 18
        rig = Rig(ring_max_bytes=5 * frame_bytes)
        for i in range(40):
            rig.desk.move_button(0, 20 if i % 2 == 0 else -20)
            rig.frame(advance_ms=33)
            self.assertLessEqual(rig.memory.nbytes, 5 * frame_bytes)
        self.assertEqual(rig.memory.count, 5)
        self.assertEqual(rig.metrics.peak_ring_bytes, 5 * frame_bytes)

    def test_identical_frames_are_not_retained_but_latest_always_updates(self):
        rig = Rig()
        frames = [rig.frame() for _ in range(10)]
        self.assertEqual(rig.memory.latest.id, frames[-1].id)
        self.assertEqual(rig.memory.count, 1)

    def test_focus_transition_survives_eviction(self):
        rig = Rig(ring_max_frames=4)
        rig.frame()
        rig.desk.focus = rig.desk.search
        focused = rig.frame()
        rig.desk.focus = None
        rig.frame()
        for i in range(20):
            rig.desk.move_button(0, 20 if i % 2 == 0 else -20)
            rig.frame()
        self.assertIn(focused.id, [f.id for f in rig.memory.history()])

    def test_retrieval_ranks_by_similarity_and_returns_oldest_first(self):
        rig = Rig()
        listing = SimElement("text", "Listing Harbor View", (40, 40, 200, 30))
        other = SimElement("text", "Weather Report", (40, 40, 200, 30))
        rig.desk.extra = [listing]
        shown = rig.frame()
        rig.desk.extra = [other]
        rig.frame()
        rig.desk.extra = []
        rig.frame()
        rig.frame()
        hits = rig.memory.search("compare with the Harbor View listing", 1, rig.clock.now())
        self.assertEqual([f.id for f in hits], [shown.id])
        both = rig.memory.search("compare with the Harbor View listing", 2, rig.clock.now())
        self.assertEqual([f.id for f in both], sorted(f.id for f in both))
        self.assertNotIn(rig.memory.latest.id, [f.id for f in both])


class ContextTests(unittest.TestCase):
    def test_history_precedes_current_and_targets_use_current_only(self):
        rig = Rig()
        rig.desk.extra = [SimElement("text", "Listing Harbor View", (40, 40, 200, 30))]
        old = rig.frame()
        rig.desk.extra = []
        rig.frame()
        rig.send(Instruction("Click Go, like in the Harbor View listing", use_history=True))
        current = rig.frame()
        request = rig.requests[-1]
        self.assertEqual([f.id for _, f in request.prompt.history], [old.id])
        self.assertEqual(request.frame_id, current.id)
        messages = to_messages(request.prompt, lambda f: f"frame:{f.id}")
        content = messages[1]["content"]
        kinds = [(p["type"], p.get("text", "")[:7] or p["image_url"]["url"]) for p in content]
        self.assertEqual(kinds, [("text", "TASK: C"), ("text", "HISTORY"),
                                 ("image_url", f"frame:{old.id}"), ("text", "CURRENT"),
                                 ("image_url", f"frame:{current.id}")])
        # The pinned frame, not the history frame, defines what a click may target.
        self.assertIs(rig.ctl.active_frame, current)

    def test_retrieval_is_off_without_the_caller_flag(self):
        rig = Rig()
        rig.desk.extra = [SimElement("text", "Listing Harbor View", (40, 40, 200, 30))]
        rig.frame()
        rig.desk.extra = []
        rig.frame()
        rig.send(Instruction("Click Go, like in the Harbor View listing"))
        rig.frame()
        self.assertEqual(rig.requests[-1].prompt.history, ())

    def test_budget_drops_history_then_compacts_then_errors(self):
        rig = Rig()
        frame = rig.frame()
        old = rig.frame()
        timeline = tuple(("action", f"click {i} {i} -> confirmed") for i in range(40))
        timeline += (("correction", "use the second result"),)
        snap = Snapshot("Focus Search", timeline, frame, (old,), rig.clock.now())

        roomy = ContextBuilder(Config()).build(snap)
        self.assertEqual(len(roomy.history), 1)
        self.assertLessEqual(roomy.est_tokens, 8192)

        tight = ContextBuilder(Config(context_window=1500, reply_format="line")).build(snap)
        self.assertEqual(tight.history, ())
        self.assertIn("earlier entries omitted", tight.task_text)
        self.assertIn("TASK: Focus Search", tight.task_text)
        self.assertIn("CORRECTION: use the second result", tight.task_text)
        self.assertLessEqual(tight.est_tokens, 1500)

        with self.assertRaises(ContextOverflow):
            ContextBuilder(Config(context_window=700, reply_format="line")).build(snap)


class SSETests(unittest.TestCase):
    def test_events_are_decoded_only_when_complete(self):
        wire = ('data: {"t":"h\u00e9llo"}\n\n: comment\n\ndata: [DONE]\r\n\r\n').encode("utf-8")
        for size in (1, 2, 3, 7, len(wire)):
            decoder = SSEDecoder()
            events = []
            for i in range(0, len(wire), size):
                events += decoder.feed(wire[i:i + size])
            self.assertEqual(events, ['{"t":"h\u00e9llo"}', "[DONE]"], size)


if __name__ == "__main__":
    unittest.main()
