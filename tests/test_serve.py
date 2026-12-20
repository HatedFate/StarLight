"""Serving with vLLM/SGLang and hosted providers. No engine, ssh server or
provider is contacted here: launches run a tiny stand-in health server."""
import asyncio
import json
import os
import subprocess
import sys
import tempfile
import textwrap
import unittest
from pathlib import Path

from starlight.providers.claude import AnthropicTransport, to_claude_request
from starlight.providers.hosted import (AdaptedTransport, adapt_payload, get_provider,
                                        make_transport, resolve_key)
from starlight.providers.model import SSEDecoder, StreamError
from starlight.serve import launcher, probe as probe_module
from starlight.serve.__main__ import main as serve_main, split_extra
from starlight.serve.plan import ServeError, build_command, choose_engine, preflight
from starlight.serve.probe import find_model

FAKE_SERVER = textwrap.dedent("""
    import sys
    from http.server import BaseHTTPRequestHandler, HTTPServer
    class H(BaseHTTPRequestHandler):
        def do_GET(self):
            self.send_response(200 if self.path == "/health" else 404)
            self.send_header("Content-Length", "0")
            self.end_headers()
        def log_message(self, *a): pass
    print("fake engine starting", flush=True)
    HTTPServer(("127.0.0.1", int(sys.argv[1])), H).serve_forever()
""")


def make_cache(root: Path, repo: str, *, weights: bool = True) -> Path:
    snap = root / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / "abc123"
    snap.mkdir(parents=True)
    (snap / "config.json").write_text("{}")
    if weights:
        (snap / "model.safetensors").write_bytes(b"x")
    return snap


def info(engines=("vllm",), model=True, gpus=("GPU, 24 GiB",), platform="linux"):
    return {"platform": platform, "python": "3.11",
            "engines": {n: ("1.0" if n in engines else None) for n in ("vllm", "sglang")},
            "model": {"path": "/m/x", "source": "hf_cache"} if model else None,
            "searched": ["/cache"], "gpus": list(gpus)}


class ProbeTests(unittest.TestCase):
    def test_model_in_hf_cache(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = make_cache(Path(tmp), "org/name")
            found = find_model("org/name", {"HF_HOME": tmp})
            self.assertEqual(found, {"path": str(snap), "source": "hf_cache"})
            self.assertIsNone(find_model("org/other", {"HF_HOME": tmp}))

    def test_interrupted_download_is_not_installed(self):
        with tempfile.TemporaryDirectory() as tmp:
            make_cache(Path(tmp), "org/name", weights=False)
            self.assertIsNone(find_model("org/name", {"HF_HOME": tmp}))

    def test_local_folder_and_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            snap = make_cache(Path(tmp), "org/name")
            self.assertEqual(find_model(str(snap))["source"], "directory")
            self.assertEqual(find_model(str(snap / "model.safetensors"))["source"], "file")
            self.assertIsNone(find_model(str(Path(tmp) / "hub")))        # folder, no model
            self.assertIsNone(find_model(str(Path(tmp) / "missing")))

    def test_probe_source_runs_from_stdin(self):
        """The remote check pipes probe.py to `python -`; do the same without ssh."""
        with tempfile.TemporaryDirectory() as tmp:
            make_cache(Path(tmp), "org/name")
            out = subprocess.run(
                [sys.executable, "-", "org/name"], input=Path(probe_module.__file__).read_bytes(),
                capture_output=True, env={**os.environ, "HF_HOME": tmp}, timeout=60)
            result = json.loads(out.stdout.decode().strip().splitlines()[-1])
            self.assertEqual(result["model"]["source"], "hf_cache")
            self.assertEqual(set(result["engines"]), {"vllm", "sglang"})


class PlanTests(unittest.TestCase):
    def test_choose_engine(self):
        self.assertEqual(choose_engine({"vllm": "1", "sglang": None})[0], "vllm")
        self.assertEqual(choose_engine({"vllm": None, "sglang": "1"})[0], "sglang")
        self.assertEqual(choose_engine({"vllm": "1", "sglang": "1"})[0], "vllm")
        self.assertEqual(choose_engine({"vllm": "1", "sglang": "1"}, "sglang")[0], "sglang")
        with self.assertRaises(ServeError):
            choose_engine({"vllm": "1", "sglang": None}, "sglang")
        with self.assertRaises(ServeError):
            choose_engine({"vllm": None, "sglang": None})

    def test_commands(self):
        cmd = build_command("vllm", "org/name", port=9000, python="py",
                            extra=["--quantization", "awq"])
        self.assertEqual(cmd, ["py", "-m", "vllm.entrypoints.openai.api_server", "--model",
                               "org/name", "--host", "127.0.0.1", "--port", "9000",
                               "--served-model-name", "org/name", "--quantization", "awq"])
        cmd = build_command("sglang", "/m/x", port=9000, python="py", served_name="org/name")
        self.assertEqual(cmd[:5], ["py", "-m", "sglang.launch_server", "--model-path", "/m/x"])
        self.assertEqual(cmd[-2:], ["--served-model-name", "org/name"])

    def test_preflight(self):
        plan = preflight(info(), "org/name")
        self.assertEqual((plan.engine, plan.model_arg, plan.notes), ("vllm", "org/name", ()))
        with self.assertRaisesRegex(ServeError, "not installed on gpu1"):
            preflight(info(model=False), "org/name", where="gpu1")
        plan = preflight(info(model=False, gpus=()), "org/name", allow_download=True)
        self.assertEqual(len(plan.notes), 2)
        with self.assertRaisesRegex(ServeError, "WSL2"):
            preflight(info(engines=(), platform="win32"), "org/name")
        local = info()
        local["model"] = {"path": "/m/x", "source": "directory"}
        self.assertEqual(preflight(local, "~/x").model_arg, "/m/x")

    def test_ssh_commands(self):
        probe = launcher.ssh_probe_command("me@gpu1", "org/my model", ssh_port=2222)
        self.assertEqual(probe, ["ssh", "-o", "BatchMode=yes", "-p", "2222", "me@gpu1",
                                 "python3 - 'org/my model'"])
        serve = launcher.ssh_serve_command(
            "me@gpu1", ["python3", "-m", "x", "--flag", "a b"], local_port=5001,
            remote_port=8000, env={"HF_HUB_OFFLINE": "1"}, identity="key")
        self.assertEqual(serve, ["ssh", "-o", "BatchMode=yes", "-i", "key", "-tt", "-o",
                                 "ExitOnForwardFailure=yes", "-L",
                                 "127.0.0.1:5001:127.0.0.1:8000", "me@gpu1",
                                 "env HF_HUB_OFFLINE=1 python3 -m x --flag 'a b'"])
        for bad in ("-oProxyCommand=x", "a b", ""):
            with self.assertRaises(ServeError):
                launcher.ssh_base(bad)

    def test_split_extra(self):
        self.assertEqual(split_extra(["--model", "m", "--", "--x", "1"]),
                         (["--model", "m"], ["--x", "1"]))
        self.assertEqual(split_extra(["--model", "m"]), (["--model", "m"], []))


class LaunchTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.script = Path(self.tmp.name) / "fake_engine.py"
        self.script.write_text(FAKE_SERVER)
        self.log = str(Path(self.tmp.name) / "server.log")

    async def asyncTearDown(self):
        self.tmp.cleanup()

    async def test_start_wait_stop(self):
        port = launcher.free_port()
        server = await launcher.start_process(
            [sys.executable, str(self.script), str(port)],
            base_url=f"http://127.0.0.1:{port}", description="fake", log_path=self.log)
        try:
            await server.wait_healthy(30, interval_s=0.1)
            self.assertEqual(await launcher.http_status("127.0.0.1", port), 200)
        finally:
            await server.stop()
        self.assertIsNotNone(server.process.returncode)
        self.assertIsNone(await launcher.http_status("127.0.0.1", port, timeout_s=1))
        self.assertIn("fake engine starting", server.log_tail())

    async def test_process_that_dies_reports_its_log(self):
        port = launcher.free_port()
        server = await launcher.start_process(
            [sys.executable, "-c", "import sys; print('boom: no GPU'); sys.exit(3)"],
            base_url=f"http://127.0.0.1:{port}", description="fake", log_path=self.log)
        try:
            with self.assertRaisesRegex(ServeError, "code 3(.|\n)*boom: no GPU"):
                await server.wait_healthy(30, interval_s=0.1)
        finally:
            await server.stop()

    async def test_not_ready_in_time(self):
        port = launcher.free_port()
        server = await launcher.start_process(
            [sys.executable, "-c", "import time; time.sleep(60)"],
            base_url=f"http://127.0.0.1:{port}", description="fake", log_path=self.log)
        try:
            with self.assertRaisesRegex(ServeError, "not ready"):
                await server.wait_healthy(0.5, interval_s=0.1)
        finally:
            await server.stop()
        self.assertIsNotNone(server.process.returncode)

    async def test_prepare_refuses_when_nothing_is_installed(self):
        # This machine has neither engine, so the local default must refuse clearly.
        if any(probe_module.probe("org/name")["engines"].values()):
            self.skipTest("an engine is installed here")
        with self.assertRaisesRegex(ServeError, "neither vLLM nor SGLang"):
            await launcher.prepare("org/name")

    def test_cli_reports_refusal(self):
        if any(probe_module.probe("org/name")["engines"].values()):
            self.skipTest("an engine is installed here")
        self.assertEqual(serve_main(["--model", "org/name", "--plan"]), 2)


class Recorder:
    def __init__(self):
        self.calls = []

    async def post_stream(self, path, payload, request_id):
        self.calls.append((path, payload, request_id))
        yield b"data: [DONE]\n\n"


class HostedTests(unittest.IsolatedAsyncioTestCase):
    def test_names_and_keys(self):
        self.assertEqual(get_provider("GPT").name, "openai")
        self.assertEqual(get_provider("anthropic").name, "claude")
        with self.assertRaises(ValueError):
            get_provider("nope")
        openai = get_provider("openai")
        self.assertEqual(resolve_key(openai, environ={"OPENAI_API_KEY": "k1"}), "k1")
        self.assertIsNone(resolve_key(openai, environ={}))
        self.assertEqual(resolve_key(openai, key_env="MINE", environ={"MINE": "k2"}), "k2")
        with self.assertRaisesRegex(ValueError, "MINE"):
            resolve_key(openai, key_env="MINE", environ={})
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "key.txt"
            path.write_text("k3\n")
            self.assertEqual(resolve_key(openai, key_file=str(path), environ={}), "k3")

    def test_missing_key_message_has_no_secret(self):
        saved = os.environ.pop("GEMINI_API_KEY", None)
        try:
            with self.assertRaisesRegex(ValueError, "GEMINI_API_KEY"):
                make_transport("gemini")
        finally:
            if saved is not None:
                os.environ["GEMINI_API_KEY"] = saved

    async def test_payload_is_adapted(self):
        payload = {"model": "m", "stream": True, "temperature": 0, "max_tokens": 96,
                   "messages": []}
        self.assertEqual(adapt_payload(payload, get_provider("openai")),
                         {"model": "m", "stream": True, "messages": [],
                          "max_completion_tokens": 2048})
        self.assertEqual(adapt_payload(payload, get_provider("gemini"))["max_tokens"], 2048)
        self.assertEqual(payload["max_tokens"], 96)                    # input untouched
        inner = Recorder()
        async for _ in AdaptedTransport(inner, get_provider("openai")).post_stream(
                "/v1/chat/completions", payload, "r1"):
            pass
        self.assertNotIn("temperature", inner.calls[0][1])


PAYLOAD = {"model": "claude-opus-5-5", "stream": True, "temperature": 0, "max_tokens": 96,
           "messages": [{"role": "system", "content": "rules"},
                        {"role": "user", "content": [
                            {"type": "text", "text": "TASK"},
                            {"type": "image_url",
                             "image_url": {"url": "data:image/png;base64,QUJD"}}]}]}


class FakeFinal:
    def __init__(self, stop_reason):
        self.stop_reason = stop_reason


class FakeStream:
    def __init__(self, texts, stop_reason, error=None):
        self._texts, self._stop, self._error = texts, stop_reason, error
        self.closed = False

    async def __aenter__(self):
        return self

    async def __aexit__(self, *exc):
        self.closed = True

    @property
    def text_stream(self):
        async def gen():
            for text in self._texts:
                yield text
            if self._error:
                raise self._error
        return gen()

    async def get_final_message(self):
        return FakeFinal(self._stop)


class FakeClient:
    """Stands in for anthropic.AsyncAnthropic: client.beta.messages.stream(**kwargs)."""

    def __init__(self, stream):
        self.beta = self.messages = self
        self._stream = stream
        self.request = None

    def stream(self, **kwargs):
        self.request = kwargs
        return self._stream


class ClaudeTests(unittest.IsolatedAsyncioTestCase):
    def test_request_translation(self):
        request = to_claude_request(PAYLOAD)
        self.assertEqual(request["system"], "rules")
        self.assertEqual(request["max_tokens"], 4096)
        self.assertNotIn("temperature", request)
        self.assertEqual(request["thinking"], {"type": "adaptive"})
        self.assertEqual(request["messages"], [{"role": "user", "content": [
            {"type": "text", "text": "TASK"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png",
                                         "data": "QUJD"}}]}])

    async def collect(self, transport):
        decoder, events = SSEDecoder(), []
        async for chunk in transport.post_stream("/v1/chat/completions", PAYLOAD, "r1"):
            events += decoder.feed(chunk)
        return events

    async def test_stream_is_reemitted_in_openai_format(self):
        stream = FakeStream(["click(", "10,20)"], "end_turn")
        client = FakeClient(stream)
        events = await self.collect(AnthropicTransport(client=client))
        parsed = [json.loads(e) for e in events[:-1]]
        self.assertEqual([p["choices"][0]["delta"].get("content") for p in parsed],
                         ["click(", "10,20)", None])
        self.assertEqual(parsed[-1]["choices"][0]["finish_reason"], "stop")
        self.assertEqual(events[-1], "[DONE]")
        self.assertTrue(stream.closed)
        self.assertEqual(client.request["fallbacks"], "default")
        self.assertEqual(client.request["model"], "claude-opus-5-5")

    async def test_length_refusal_and_errors(self):
        events = await self.collect(AnthropicTransport(
            client=FakeClient(FakeStream(["x"], "max_tokens")), fallbacks=False))
        self.assertEqual(json.loads(events[-2])["choices"][0]["finish_reason"], "length")
        with self.assertRaisesRegex(StreamError, "refusal"):
            await self.collect(AnthropicTransport(client=FakeClient(FakeStream([], "refusal"))))
        with self.assertRaisesRegex(StreamError, "transport_OSError"):
            await self.collect(AnthropicTransport(
                client=FakeClient(FakeStream(["x"], "end_turn", OSError("secret-detail")))))


if __name__ == "__main__":
    unittest.main()
