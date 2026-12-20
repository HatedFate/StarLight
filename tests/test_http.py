"""The engine's HTTP server and the agent's HTTP transport, over loopback."""
import asyncio
import json
import unittest

from starlight.clock import FakeClock
from starlight.config import Config
from starlight.providers.http import HttpTransport
from starlight.providers.model import ModelClient, StreamError
from starlight.records import Request
from starlight.brain.context import ContextBuilder, Snapshot
from starlight.capture.capturer import CaptureWorker
from starlight.sim import SimulatedDesktop
from starlight_engine import AsyncLLM, EngineConfig, OpenAIServing
from starlight_engine.server import HttpServer


def make_request(cfg, rid="req-1"):
    clock = FakeClock()
    frame = CaptureWorker(SimulatedDesktop(clock), clock, cfg).capture_once()
    prompt = ContextBuilder(cfg).build(Snapshot("Focus Search", (), frame, (), clock.now()))
    return Request("session", 0, rid, frame.id, prompt, clock.now() + 10**10)


class HttpTests(unittest.IsolatedAsyncioTestCase):
    async def serve(self, policy, engine_config=None, api_key=None):
        self.engine = AsyncLLM(engine_config or EngineConfig(), policy)
        self.server = HttpServer(OpenAIServing(self.engine, "local-sim-vlm"), api_key=api_key)
        await self.server.start()
        self.url = f"http://127.0.0.1:{self.server.port}"

    async def asyncTearDown(self):
        await self.server.stop()
        await self.engine.shutdown()

    async def test_model_client_streams_over_http(self):
        await self.serve(lambda ctx: "click 320 180\n")
        cfg = Config()
        client = ModelClient(HttpTransport(self.url), cfg)
        deltas = [d async for d in client.stream(make_request(cfg))]
        self.assertEqual("".join(d.text for d in deltas), "click 320 180\n")
        self.assertEqual([d.seq for d in deltas], list(range(len(deltas))))
        self.assertTrue(deltas[-1].final)
        self.assertEqual(deltas[-1].finish_reason, "stop")
        self.assertEqual({d.request_id for d in deltas}, {"req-1"})

    async def test_disconnect_aborts_the_engine_request(self):
        await self.serve(lambda ctx: "x" * 90, EngineConfig(step_delay_s=0.01))
        cfg = Config()
        client = ModelClient(HttpTransport(self.url), cfg)
        stream = client.stream(make_request(cfg))
        seen = 0
        async for _ in stream:
            seen += 1
            if seen == 3:
                break
        await stream.aclose()
        for _ in range(100):
            if not self.engine.core.has_work():
                break
            await asyncio.sleep(0.01)
        self.assertFalse(self.engine.core.has_work())

    async def test_http_errors_become_stream_errors(self):
        await self.serve(lambda ctx: "ok\n")
        cfg = Config(model="some-other-model")
        with self.assertRaises(StreamError) as caught:
            [d async for d in ModelClient(HttpTransport(self.url), cfg).stream(make_request(cfg))]
        self.assertEqual(str(caught.exception), "http_404")

    async def test_api_key_is_required_when_configured(self):
        await self.serve(lambda ctx: "ok\n", api_key="secret")
        cfg = Config()
        with self.assertRaises(StreamError) as caught:
            [d async for d in ModelClient(HttpTransport(self.url), cfg).stream(make_request(cfg))]
        self.assertEqual(str(caught.exception), "http_401")
        good = ModelClient(HttpTransport(self.url, api_key="secret"), cfg)
        deltas = [d async for d in good.stream(make_request(cfg, "req-2"))]
        self.assertEqual("".join(d.text for d in deltas), "ok\n")

    async def test_connection_refused_is_a_stream_error(self):
        await self.serve(lambda ctx: "ok\n")
        port = self.server.port
        await self.server.stop()
        cfg = Config()
        client = ModelClient(HttpTransport(f"http://127.0.0.1:{port}", connect_timeout_s=2), cfg)
        with self.assertRaises(StreamError):
            [d async for d in client.stream(make_request(cfg))]

    async def test_health_and_models_routes(self):
        await self.serve(lambda ctx: "ok\n")

        async def get(path):
            reader, writer = await asyncio.open_connection("127.0.0.1", self.server.port)
            writer.write(f"GET {path} HTTP/1.1\r\nHost: x\r\n\r\n".encode())
            await writer.drain()
            data = await reader.read()
            writer.close()
            head, _, body = data.partition(b"\r\n\r\n")
            return int(head.split(b" ")[1]), json.loads(body)

        self.assertEqual(await get("/health"), (200, {"status": "ok"}))
        status, models = await get("/v1/models")
        self.assertEqual((status, models["data"][0]["id"]), (200, "local-sim-vlm"))
        self.assertEqual((await get("/nope"))[0], 404)


if __name__ == "__main__":
    unittest.main()
