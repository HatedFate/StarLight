"""Frame selection, prompt-cache stability, capture pacing, takeover, and the transport."""
import asyncio
import time
import unittest

from starlight.brain.context import ContextBuilder, Snapshot
from starlight.brain.events import Instruction, Stop
from starlight.capture.capturer import CaptureWorker
from starlight.capture.imaging import (distinct, encode_image, encode_png, jpeg_available,
                                       resize_nearest, thumbnail)
from starlight.capture.memory import FrameMemory
from starlight.core.clock import FakeClock
from starlight.core.config import Config
from starlight.providers.http import HttpTransport
from starlight.providers.model import ModelClient, StreamError, error_detail, to_messages
from starlight.core.records import Image, Mode
from starlight.runtime import Runtime
from starlight.serve.launcher import Server
from starlight.sim import HttpServer, ScriptedModel, SimElement, SimulatedDesktop

from .helpers import Rig
from .test_http import make_request


def flat(wh, value=200):
    return bytearray(bytes([value]) * (wh[0] * wh[1] * 3))


class FrameSelectionTests(unittest.TestCase):
    def test_a_checkbox_sized_change_makes_a_frame_distinct(self):
        wh, cfg = (1280, 720), Config()
        before, after = flat(wh), flat(wh)
        for y in range(301, 317):
            for x in range(503, 519):
                after[(y * wh[0] + x) * 3:(y * wh[0] + x) * 3 + 3] = b"\x00\x00\x00"
        a = thumbnail(Image(wh, 3, bytes(before)), cfg.thumbnail_wh)
        b = thumbnail(Image(wh, 3, bytes(after)), cfg.thumbnail_wh)
        self.assertTrue(distinct(a, b, cfg))
        self.assertFalse(distinct(a, a, cfg))
        noisy = bytes(min(255, v + 1) for v in a)             # sensor-level noise is not a change
        self.assertFalse(distinct(a, noisy, Config(distinct_threshold=0.01)))

    def test_resize_nearest_reads_bgrx_rows_with_padding(self):
        # 4x2 source, 5 bytes of row padding; left half blue-ish (B,G,R,X) and right half red.
        row = bytes([250, 20, 10, 0] * 2 + [10, 20, 250, 0] * 2) + b"\xEE" * 5
        out = resize_nearest(row * 2, (4, 2), len(row), 4, (2, 1, 0), (2, 1))
        self.assertEqual(out, bytes([10, 20, 250, 250, 20, 10]))
        same = resize_nearest(row * 2, (4, 2), len(row), 4, (2, 1, 0), (4, 2))
        self.assertEqual(same[:3], bytes([10, 20, 250]))
        self.assertEqual(len(same), 4 * 2 * 3)

    def test_retrieval_without_embeddings_ranks_by_recency_and_change(self):
        rig = Rig(retrieval_without_embeddings=True)
        memory = FrameMemory(rig.cfg, None)                   # no embedder at all
        rig.desk.extra = [SimElement("text", "A", (40, 40, 200, 30))]
        first = rig.snap()
        rig.desk.extra = [SimElement("text", "B", (40, 240, 200, 30))]
        second = rig.snap()
        rig.desk.extra = []
        for frame in (first, second, rig.snap(), rig.snap()):
            memory.put(frame)
        hits = memory.search("anything", 2, rig.clock.now())
        self.assertEqual([f.id for f in hits], [first.id, second.id])
        self.assertEqual(FrameMemory(Config(), None).search("anything", 2, 0), [])

    def test_history_labels_do_not_change_between_requests(self):
        rig = Rig()
        old, current = rig.frame(), rig.frame()
        builder = ContextBuilder(rig.cfg)

        def parts(now_ns):
            prompt = builder.build(Snapshot("Compare", (), current, (old,), now_ns))
            return to_messages(prompt, lambda f: f"frame:{f.id}")[1]["content"]
        early, late = parts(rig.clock.now()), parts(rig.clock.now() + 7_000_000_000)
        # Everything up to and including the HISTORY image is identical, so an engine can
        # reuse its KV blocks; the age only appears after it.
        self.assertEqual(early[:3], late[:3])
        self.assertEqual(early[1]["text"], f"HISTORY frame {old.id}")
        self.assertNotEqual(early[3]["text"], late[3]["text"])
        self.assertTrue(late[3]["text"].startswith("CURRENT "))
        self.assertIn(f"HISTORY ages: frame {old.id} 7.0s", late[3]["text"])

    def test_settle_waits_for_the_screen_to_stop_changing(self):
        rig = Rig(settle_max_ms=400.0)
        rig.send(Instruction("Focus Search"))
        rig.frame()
        self.assertEqual(rig.ctl.mode, Mode.READY)            # one frame proves nothing yet
        rig.desk.move_button(0, 40)                           # still animating
        rig.frame()
        self.assertEqual(rig.ctl.mode, Mode.READY)
        steady = rig.frame()
        self.assertEqual(rig.ctl.mode, Mode.GENERATING)
        self.assertEqual(rig.requests[-1].frame_id, steady.id)

    def test_settle_gives_up_after_its_limit(self):
        rig = Rig(settle_max_ms=100.0)
        rig.send(Instruction("Focus Search"))
        for _ in range(3):
            rig.desk.move_button(0, 10)
            rig.frame(advance_ms=60)
        self.assertEqual(rig.ctl.mode, Mode.GENERATING)       # a video never settles

    def test_jpeg_falls_back_to_png_without_pillow(self):
        image = Image((4, 2), 3, bytes(range(24)))
        data, mime = encode_image(image, "png")
        self.assertEqual((data, mime), (encode_png(image), "image/png"))
        data, mime = encode_image(image, "auto")
        self.assertEqual(mime, "image/jpeg" if jpeg_available() else "image/png")


class PacingTests(unittest.IsolatedAsyncioTestCase):
    async def test_capture_slows_down_while_idle(self):
        clock = FakeClock()
        cfg = Config(capture_hz=200.0, capture_idle_hz=10.0)
        worker = CaptureWorker(SimulatedDesktop(clock), clock, cfg)

        async def count(active, seconds=0.3):
            worker.active = active
            seen = 0
            frames = worker.frames()
            deadline = asyncio.get_running_loop().time() + seconds
            async for _ in frames:
                seen += 1
                if asyncio.get_running_loop().time() >= deadline:
                    break
            await frames.aclose()
            return seen
        busy, idle = await count(True), await count(False)
        self.assertGreater(busy, 3 * idle)
        self.assertLessEqual(idle, 6)

    async def test_user_input_during_a_task_is_a_takeover(self):
        clock = FakeClock()
        desk = SimulatedDesktop(clock)
        desk.last_input_s = 0.0
        idle = {"s": None}
        desk.user_idle_s = lambda: idle["s"]
        runtime = Runtime(Config(dry_run=False), desk, transport=None, clock=clock)
        runtime.controller.mode = Mode.GENERATING

        runtime._check_takeover()                             # idle time unknown: nothing
        self.assertFalse(runtime._urgent)
        runtime._watch_from = time.monotonic() - 10
        desk.last_input_s = time.monotonic()                  # we just clicked ourselves
        idle["s"] = 0.0
        runtime._check_takeover()
        self.assertFalse(runtime._urgent)
        desk.last_input_s = time.monotonic() - 5              # input well after our own
        runtime._check_takeover()
        self.assertEqual([type(e) for e in runtime._urgent], [Stop])
        self.assertEqual(runtime._urgent[0].reason, "takeover")

        runtime._urgent.clear()
        runtime.controller.mode = Mode.IDLE                   # no task: the user may do anything
        runtime._check_takeover()
        self.assertFalse(runtime._urgent)


class TransportTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.model = ScriptedModel(lambda ctx: "click 320 180\n")
        self.server = HttpServer(self.model, api_key="s3cret")
        await self.server.start()
        self.url = f"http://127.0.0.1:{self.server.port}"

    async def asyncTearDown(self):
        await self.server.stop()
        await self.model.shutdown()

    async def run_one(self, transport, rid):
        cfg = Config()
        client = ModelClient(transport, cfg)
        return "".join([d.text async for d in client.stream(make_request(cfg, rid))])

    async def test_next_connection_is_opened_ahead_of_time(self):
        transport = HttpTransport(self.url, api_key="s3cret")
        self.assertEqual(await self.run_one(transport, "a"), "click 320 180\n")
        self.assertEqual(transport.spares_used, 0)
        self.assertEqual(await self.run_one(transport, "b"), "click 320 180\n")
        self.assertEqual(await self.run_one(transport, "c"), "click 320 180\n")
        self.assertEqual(transport.spares_used, 2)
        await transport.close()

    async def test_stale_or_dead_spare_is_replaced(self):
        transport = HttpTransport(self.url, api_key="s3cret", spare_max_idle_s=0.0)
        await self.run_one(transport, "a")
        await asyncio.sleep(0.01)
        self.assertEqual(await self.run_one(transport, "b"), "click 320 180\n")
        self.assertEqual(transport.spares_used, 0)            # too old: a fresh one was opened
        await transport.close()

        transport = HttpTransport(self.url, api_key="s3cret")
        await self.run_one(transport, "c")
        _, writer, _ = await transport._spare
        writer.close()                                        # the server side would do this
        await asyncio.sleep(0.01)
        self.assertEqual(await self.run_one(transport, "d"), "click 320 180\n")
        await transport.close()

    async def test_error_carries_the_servers_message_but_never_the_key(self):
        transport = HttpTransport(self.url, api_key="wrong-key-123", prewarm=False)
        with self.assertRaises(StreamError) as caught:
            await self.run_one(transport, "a")
        self.assertEqual(str(caught.exception), "http_401")
        self.assertTrue(caught.exception.detail)
        self.assertNotIn("wrong-key-123", caught.exception.detail)

    async def test_a_server_that_never_answers_is_an_error_not_a_hang(self):
        async def silent(reader, writer):
            await asyncio.sleep(5)
            writer.close()
        mute = await asyncio.start_server(silent, "127.0.0.1", 0)
        port = mute.sockets[0].getsockname()[1]
        try:
            transport = HttpTransport(f"http://127.0.0.1:{port}", response_timeout_s=0.2,
                                      prewarm=False)
            with self.assertRaises(StreamError) as caught:
                await self.run_one(transport, "a")
            self.assertEqual(str(caught.exception), "transport_no_response")
        finally:
            mute.close()

    def test_error_detail_reads_the_common_shapes(self):
        self.assertEqual(error_detail(b'{"error":{"message":"bad  model\\nname"}}'),
                         "bad model name")
        self.assertEqual(error_detail(b'[{"error":{"message":"gemini style"}}]'), "gemini style")
        self.assertEqual(error_detail(b'{"detail":"fastapi style"}'), "fastapi style")
        self.assertEqual(error_detail(b"<html>Bad Gateway</html>"), "<html>Bad Gateway</html>")
        self.assertIsNone(error_detail(b""))

    async def test_readiness_falls_back_when_the_endpoint_is_missing(self):
        class Process:
            returncode = None
        # The scripted server knows /health but not /ready: a 404 moves on to the next path.
        plain = HttpServer(self.model)
        await plain.start()
        try:
            server = Server(Process(), f"http://127.0.0.1:{plain.port}", "unused.log", None,
                            "stand-in", ready_paths=("/ready", "/health"))
            await server.wait_healthy(timeout_s=5, interval_s=0.01)
        finally:
            await plain.stop()
        self.assertEqual(server.ready_paths, ("/health",))


if __name__ == "__main__":
    unittest.main()
