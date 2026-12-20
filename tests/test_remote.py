"""The stateful design: conversation prompts, the wire protocol, and a whole session
between a server and a PC-side client over a real WebSocket."""
import asyncio
import unittest

from starlight.brain.context import ContextOverflow
from starlight.brain.conversation import Conversation
from starlight.brain.events import Instruction
from starlight.capture.imaging import decode_image, encode_png
from starlight.core.clock import SystemClock
from starlight.core.commands import ALL_COMMANDS, command_enabled, parse_line
from starlight.core.config import Config
from starlight.core.records import Click, Mode, ReceiptStatus
from starlight.protocol import (PROTOCOL_VERSION, ProtocolError, decode, encode,
                                frame_from_wire, frame_to_wire)
from starlight.providers.model import to_messages
from .sim import InProcessTransport
from .sim import (OraclePolicy, ScriptedModel, ScriptedPolicy, SimulatedDesktop,
                           focus_completion_check)

from .helpers import Rig

try:
    import websockets  # noqa: F401
    HAVE_WS = True
except ImportError:
    HAVE_WS = False


class ConversationTests(unittest.TestCase):
    def test_each_request_extends_the_previous_one(self):
        rig = Rig(conversation=True, context_window=60000)
        rig.send(Instruction("Focus Search"))
        rig.frame()
        first = to_messages(rig.requests[-1].prompt, lambda f: f"frame:{f.id}")
        rig.say("click 320 180\n")
        rig.frame()
        second = to_messages(rig.requests[-1].prompt, lambda f: f"frame:{f.id}")
        self.assertEqual([m["role"] for m in first], ["system", "user"])
        self.assertEqual([m["role"] for m in second], ["system", "user", "assistant", "user"])
        self.assertEqual(second[:2], first)                 # the old prompt is a prefix
        self.assertEqual(second[2]["content"], "click 320 180")
        self.assertIn("ACTION: click 320 180 -> confirmed", second[3]["content"][0]["text"])
        self.assertTrue(first[1]["content"][0]["text"].startswith("TASK: Focus Search"))
        self.assertEqual(rig.requests[-1].prompt.session_id, rig.ctl.session_id)
        self.assertEqual(first[1]["content"][1]["uuid"], f"{rig.ctl.session_id}-1")
        rig.say('done "Search focused"\n')
        self.assertEqual(rig.ctl.mode, Mode.IDLE)

        rig.send(Instruction("Click Go"))                   # the session carries on
        rig.frame()
        third = to_messages(rig.requests[-1].prompt, lambda f: f"frame:{f.id}")
        self.assertEqual(third[:4], second)
        self.assertEqual(third[4]["content"], 'done "Search focused"')
        self.assertTrue(third[5]["content"][0]["text"].startswith("TASK: Click Go"))

    def test_a_retry_replaces_the_unanswered_turn(self):
        rig = Rig(conversation=True, context_window=60000)
        rig.send(Instruction("Focus Search"))
        rig.frame()
        rig.say("nonsense\n")                               # rejected; one retry
        rig.frame()
        roles = [t.role for t in rig.requests[-1].prompt.turns]
        self.assertEqual(roles, ["user"])
        self.assertTrue(rig.requests[-1].prompt.turns[0].text.startswith("TASK: Focus Search"))
        self.assertEqual(rig.requests[-1].prompt.turns[0].frame.id, rig.requests[-1].frame_id)

    def test_conversation_starts_afresh_before_the_context_fills(self):
        rig = Rig()
        cfg = Config(conversation=True, context_window=4000, conversation_keep_frames=2)
        talk = Conversation(cfg, "s")
        timeline = []
        for step in range(8):
            frame = rig.snap()
            prompt = talk.add_user(["TASK: tidy up"] if step == 0 else [], frame,
                                   goal="tidy up", timeline=timeline)
            self.assertLessEqual(prompt.est_tokens, cfg.context_window)
            talk.add_assistant("click 1 1")
            timeline.append(("action", f"click {step} {step} -> confirmed"))
        self.assertGreater(talk.rebases, 0)
        frames = [t.frame.id for t in prompt.turns if t.frame is not None]
        self.assertLessEqual(len(frames), 3)
        self.assertEqual(frames[-1], frame.id)              # the newest frame is always last
        text = prompt.turns[0].text
        self.assertIn("TASK: tidy up", text)
        self.assertIn("ACTION: click 0 0 -> confirmed", text)   # nothing done is forgotten
        with self.assertRaises(ContextOverflow):
            Conversation(Config(conversation=True, context_window=300), "s").add_user(
                ["TASK: x"], frame, goal="x", timeline=[])


class ProtocolTests(unittest.TestCase):
    def test_frame_round_trip(self):
        rig = Rig()
        frame = rig.snap()
        wire = frame_to_wire(frame, encode_png(frame.image), "image/png")
        back = frame_from_wire(decode(wire), decode_image, clock_offset_ns=500)
        self.assertEqual(back.image, frame.image)
        self.assertEqual((back.id, back.geometry, back.ui_map, back.thumbnail, back.focus_id),
                         (frame.id, frame.geometry, frame.ui_map, frame.thumbnail,
                          frame.focus_id))
        self.assertEqual(back.capture_start_ns, frame.capture_start_ns + 500)
        self.assertEqual(back.encoded_mime, "image/png")

    def test_malformed_messages_are_refused(self):
        self.assertEqual(decode(encode("stop", reason="stop", revision=3))["revision"], 3)
        for bad in ['{"type":"teleport"}', '{"type":"stop","reason":"x"}', "[]", "not json",
                    '{"type":"stop","reason":"x","revision":true}', b"\x00\x00",
                    b"\x00\x00\x00\x05{}{}{"]:
            with self.assertRaises(ProtocolError, msg=bad):
                decode(bad)
        with self.assertRaises(ProtocolError):
            encode("command", action_id="a")
        rig = Rig()
        frame = rig.snap()
        wrong = frame_to_wire(frame, encode_png(rig.snap().image)[:40], "image/png")
        with self.assertRaises(ProtocolError):
            frame_from_wire(decode(wrong), decode_image)

    def test_commands_are_rechecked_on_the_pc(self):
        self.assertEqual(parse_line("click 10 20", (640, 360), ALL_COMMANDS), Click(10, 20))
        self.assertTrue(command_enabled(Click(1, 1, "left", 2), ("double",)))
        self.assertFalse(command_enabled(Click(1, 1), ("double",)))
        self.assertFalse(command_enabled(parse_line('type "x"', (640, 360), ALL_COMMANDS),
                                         ("click",)))


class Recording:
    """A transport that remembers every payload it was asked to send."""

    def __init__(self, inner):
        self.inner, self.payloads = inner, []

    def post_stream(self, path, payload, request_id):
        self.payloads.append(payload)
        return self.inner.post_stream(path, payload, request_id)


@unittest.skipUnless(HAVE_WS, "needs the websockets package")
class RemoteSessionTests(unittest.IsolatedAsyncioTestCase):
    async def start(self, policy=None, char_delay_s=0.0, token="t", client_token="t",
                    **client_config):
        from starlight.client.remote import RemoteSession
        from starlight.server.app import Server
        self.model = ScriptedModel(policy or OraclePolicy(), char_delay_s=char_delay_s)
        self.transport = Recording(InProcessTransport(self.model))
        self.server = Server(Config(context_window=60000), lambda: self.transport, port=0,
                             token=token, settle_ms=0, completion_check=focus_completion_check,
                             log=lambda line: None)
        await self.server.start()
        self.addAsyncCleanup(self.server.stop)
        client_config.setdefault("dry_run", False)
        client_config.setdefault("capture_hz", 50)
        client_config.setdefault("detect_takeover", False)
        self.clock = SystemClock()
        self.desk = SimulatedDesktop(self.clock)
        self.notes = []
        self.client = RemoteSession(Config(**client_config), self.desk,
                                    f"ws://127.0.0.1:{self.server.port}", token=client_token,
                                    clock=self.clock, on_notify=self.notes.append)
        await self.client.connect()
        self.runner = asyncio.create_task(self.client.run())

    async def finish(self):
        self.client.close()
        await asyncio.wait_for(self.runner, 5)

    async def until(self, predicate, timeout_s=10):
        ok = await self.client.wait_until(predicate, timeout_s)
        self.assertTrue(ok, f"mode={self.client.mode} reason={self.client.pause_reason} "
                            f"notes={[n.kind for n in self.notes]}")

    async def task(self, text):
        self.client.instruct(text)
        await self.until(lambda: any(n.kind == "done" for n in self.notes))
        self.notes.clear()

    async def test_tasks_run_with_the_brain_on_the_server(self):
        await self.start()
        await self.task("Focus Search")
        self.assertIs(self.desk.focus, self.desk.search)
        await self.task("Click Go")
        self.assertEqual(self.desk.button.clicks, 1)
        self.assertEqual([e["type"] for e in self.desk.inputs()], ["click", "click"])

        # One growing conversation: each request repeats the last and adds to it.
        payloads = self.transport.payloads
        self.assertEqual(len(payloads), 4)
        for earlier, later in zip(payloads, payloads[1:]):
            self.assertEqual(later["messages"][:len(earlier["messages"])], earlier["messages"])
            self.assertGreater(len(later["messages"]), len(earlier["messages"]))
        self.assertEqual(len({p["session_id"] for p in payloads}), 1)
        # Only frames worth sending were uploaded.
        counters = self.client.metrics.counters
        self.assertLess(counters["frames_sent"], counters["frames"])
        await self.finish()
        self.assertEqual(self.desk.events[-1]["type"], "release_all")
        for _ in range(100):
            if self.server.session is None:
                break
            await asyncio.sleep(0.02)
        self.assertIsNone(self.server.session)

    async def test_stop_takes_effect_on_the_pc_before_the_server_hears(self):
        await self.start(char_delay_s=0.02)
        self.client.instruct("Focus Search")
        await self.until(lambda: self.client.mode is Mode.GENERATING)
        before = self.client.gate.revision
        self.client.stop()
        self.assertTrue(self.client.gate.blocked)             # no await happened yet
        self.assertGreater(self.client.gate.revision, before)
        await self.until(lambda: self.client.mode is Mode.PAUSED)
        await asyncio.sleep(0.3)
        self.assertEqual(self.desk.inputs(), [])
        self.assertFalse(self.model.has_work())               # the model request was cancelled

        self.client.resume()
        await self.until(lambda: any(n.kind == "done" for n in self.notes), 20)
        self.assertEqual(len(self.desk.inputs()), 1)
        await self.finish()

    async def test_the_pc_rejects_what_it_did_not_agree_to(self):
        await self.start(enabled_commands=("click", "wait", "done"))
        frame = self.client.capture.capture_once()
        self.client.memory.put(frame)
        self.client._sent[frame.id] = frame
        sent = []
        self.client._report = sent.append
        base = {"type": "command", "action_id": "a", "request_id": "r", "frame_id": frame.id,
                "revision": self.client.gate.revision, "line": "click 320 180"}
        for change, reason in (({"revision": base["revision"] - 1}, "stale_revision"),
                               ({"frame_id": 9999}, "unknown_frame"),
                               ({"line": 'type "x"'}, "verb_not_enabled"),
                               ({"line": "rm -rf /"}, "parse_unknown_verb"),
                               ({"line": "click 9999 5"}, "parse_click_outside_image")):
            self.client._handle({**base, **change, "action_id": reason})
            self.assertEqual((sent[-1].status, sent[-1].reason),
                             (ReceiptStatus.REJECTED, reason))
        self.assertEqual(self.desk.inputs(), [])
        self.client._handle(base)                             # the genuine one goes through
        self.assertEqual(sent[-1].status, ReceiptStatus.SENT)
        self.client._handle(base)                             # but only once
        self.assertEqual(sent[-1].reason, "duplicate")
        self.assertEqual(len(self.desk.inputs()), 1)
        await self.finish()

    async def test_an_old_unblock_cannot_undo_a_newer_stop(self):
        await self.start()
        stale = self.client.gate.revision
        self.client.stop()
        self.client._handle({"type": "unblock", "revision": stale})
        self.assertTrue(self.client.gate.blocked)
        await self.finish()

    async def test_dry_run_is_decided_on_the_pc(self):
        await self.start(dry_run=True)
        self.client.instruct("Focus Search")
        await self.until(lambda: self.client.pause_reason == "dry_run")
        self.assertEqual(self.desk.inputs(), [])
        await self.finish()

    async def test_garbage_from_the_model_never_reaches_the_pc(self):
        await self.start(ScriptedPolicy(["sudo rm -rf /\n"]))
        self.client.instruct("Focus Search")
        await self.until(lambda: self.client.mode is Mode.PAUSED)
        self.assertTrue(self.client.pause_reason.startswith("inference_failed"))
        self.assertEqual(self.desk.inputs(), [])
        await self.finish()

    async def test_losing_the_server_stops_the_pc(self):
        await self.start(char_delay_s=0.02)
        self.client.instruct("Focus Search")
        await self.until(lambda: self.client.mode is Mode.GENERATING)
        await self.client._ws.close()                         # the link drops
        await asyncio.wait_for(self.runner, 5)
        self.assertTrue(self.client.gate.blocked)
        self.assertEqual(self.client.pause_reason, "disconnected")
        self.assertIn(("paused", "disconnected"),
                      [(n.kind, n.ids.get("reason")) for n in self.notes])
        self.assertEqual(self.desk.inputs(), [])
        self.assertEqual(self.desk.events[-1]["type"], "release_all")
        for _ in range(100):                                  # the server lets go too
            if self.server.session is None:
                break
            await asyncio.sleep(0.02)
        self.assertIsNone(self.server.session)
        self.assertFalse(self.model.has_work())

    async def test_the_server_refuses_strangers_and_a_second_client(self):
        from starlight.client import remote
        from starlight.client.remote import RemoteSession
        with self.assertRaisesRegex(RuntimeError, "unauthorized"):
            await self.start(client_token="wrong")
        url = f"ws://127.0.0.1:{self.server.port}"

        def another(token="t"):
            return RemoteSession(Config(), SimulatedDesktop(self.clock), url, token=token)
        first = another()
        await first.connect()
        with self.assertRaisesRegex(RuntimeError, "busy"):
            await another().connect()
        await first._ws.close()
        for _ in range(100):
            if self.server.session is None:
                break
            await asyncio.sleep(0.02)
        original = remote.PROTOCOL_VERSION
        remote.PROTOCOL_VERSION = original + 1
        try:
            with self.assertRaisesRegex(RuntimeError, "version"):
                await another().connect()
        finally:
            remote.PROTOCOL_VERSION = original
        with self.assertRaisesRegex(RuntimeError, "cannot reach"):
            await RemoteSession(Config(), SimulatedDesktop(self.clock),
                                "ws://127.0.0.1:9").connect()


if __name__ == "__main__":
    unittest.main()
