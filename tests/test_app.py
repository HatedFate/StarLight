"""What the native shells sit on: settings, the session thread, and the agent process."""
import json
import queue
import tempfile
import time
import unittest
from pathlib import Path

from starlight.app.session import Session, Settings

from .sim import simulated_session


async def fake_backend(settings, api_key, check):
    """Stands in for a model server and a desktop, so the app's own code can be driven
    end to end. Not part of StarLight."""
    config, desktop, transport, model, extras = simulated_session()
    return config, transport, model.shutdown, None if check else desktop, extras


def collect(events, until, timeout_s=10.0, on_event=None):
    seen, deadline = [], time.time() + timeout_s
    while time.time() < deadline:
        try:
            event = events.get(timeout=0.1)
        except queue.Empty:
            continue
        seen.append(event)
        if on_event:
            on_event(event)
        if until(event):
            return seen
    raise AssertionError(f"timed out; saw {seen}")


class SettingsTests(unittest.TestCase):
    def test_tests_do_not_touch_the_real_settings_file(self):
        import os
        from starlight.app.session import settings_path
        self.assertEqual(str(settings_path()), os.environ["STARLIGHT_SETTINGS"])
        self.assertIn("starlight-test-", str(settings_path()))

    def test_round_trip_never_stores_a_key_or_an_armed_session(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "nested" / "settings.json"
            settings = Settings(source="provider", provider="gemini", model="m", execute=True)
            settings.save(path)
            text = path.read_text()
            self.assertNotIn("api_key", text)
            loaded = Settings.load(path)
            self.assertEqual((loaded.source, loaded.provider, loaded.model),
                             ("provider", "gemini", "m"))
            self.assertFalse(loaded.execute)
            path.write_text("{not json")
            self.assertEqual(Settings.load(path), Settings())
            path.write_text('{"source": "teleport", "unknown": 1}')
            self.assertEqual(Settings.load(path).source, "server")

    def test_problems_are_reported_before_anything_starts(self):
        self.assertIsNone(Settings().problem())
        self.assertIn("ws://", Settings(server="node:8700").problem())
        self.assertIn("address", Settings(source="endpoint", endpoint="gpu1:8000").problem())
        self.assertIn("model", Settings(source="endpoint").problem())
        self.assertIn("key", Settings(source="provider", model="m").problem())
        self.assertIsNone(Settings(source="provider", model="m").problem("sk-x"))
        self.assertIsNone(Settings(source="provider", model="m", key_env="MY_KEY").problem())
        self.assertIsNone(Settings(source="provider", provider="claude").problem())
        self.assertIn("model", Settings(source="launch").problem())

    def test_settings_become_options(self):
        args = Settings(source="endpoint", endpoint=" http://h:8000 ", model="m",
                        commands="all", coordinates="norm1000").to_options("k")
        self.assertEqual((args.endpoint, args.model, args.api_key, args.provider, args.host),
                         ("http://h:8000", "m", "k", None, None))
        from starlight.bootstrap import session_config
        from starlight.core.config import Config
        config = session_config(Config(), args)
        self.assertTrue(config.dry_run)
        self.assertIn("scroll", config.enabled_commands)
        self.assertEqual(config.coordinate_space, "norm1000")
        named = Settings(source="server", key_env="MY_TOKEN")
        self.assertEqual((named.to_options().token_env, named.to_options().token),
                         ("MY_TOKEN", None))
        self.assertEqual((named.to_options("typed").token_env, named.to_options("typed").token),
                         (None, "typed"))                     # a typed token wins
        launch = Settings(source="launch", model="org/name", host="me@gpu1").to_options()
        self.assertEqual((launch.host, launch.endpoint, launch.engine), ("me@gpu1", None, "auto"))


class SessionTests(unittest.TestCase):
    def setUp(self):
        self.events = queue.Queue()
        self.session = Session(lambda kind, text: self.events.put((kind, text)), fake_backend)
        self.addCleanup(self.session.shutdown)

    def test_simulator_session_runs_a_task_and_ends(self):
        self.session.start(Settings())
        collect(self.events, lambda e: e == ("running", "1"))
        self.session.instruct("Focus Search")
        seen = collect(self.events, lambda e: e[0] == "log" and e[1].startswith("done"))
        self.assertIn(("mode", "verifying"), seen)
        self.session.stop()
        collect(self.events, lambda e: e == ("mode", "paused"))
        self.session.end()
        collect(self.events, lambda e: e == ("running", "0"))
        self.assertFalse(self.session.running)

    def test_check_reports_success_and_failure(self):
        self.session.check(Settings())
        kind, text = collect(self.events, lambda e: e[0] == "check")[-1]
        self.assertIn("stream:      completed", text)
        real = Session(lambda kind, text: self.events.put((kind, text)))   # no stand-in
        self.addCleanup(real.shutdown)
        real.check(Settings(source="endpoint", endpoint="http://127.0.0.1:9", model="m"))
        kind, text = collect(self.events, lambda e: e[0] == "check")[-1]
        self.assertIn("reached:     no", text)
        real.check(Settings(source="server", server="ws://127.0.0.1:9"))
        kind, text = collect(self.events, lambda e: e[0] == "check")[-1]
        self.assertIn("reached:     no", text)

    def test_a_session_that_cannot_start_says_why(self):
        # No real desktop adapter is created here: an unknown provider fails first.
        real = Session(lambda kind, text: self.events.put((kind, text)))   # no stand-in
        self.addCleanup(real.shutdown)
        real.start(Settings(source="provider", provider="nope", model="m"), "k")
        seen = collect(self.events, lambda e: e == ("running", "0"))
        self.assertTrue(any(kind == "error" and "unknown provider" in text
                            for kind, text in seen))
        self.assertFalse(real.running)

    def test_shutdown_is_safe_at_any_time(self):
        self.session.start(Settings())
        collect(self.events, lambda e: e == ("running", "1"))
        self.session.shutdown()
        self.session.shutdown()
        self.assertFalse(self.session._thread.is_alive())


class ServiceTests(unittest.TestCase):
    """The agent process a native shell drives, one JSON object per line."""

    class Out:
        def __init__(self):
            self.events = queue.Queue()

        def write(self, text):
            for line in text.splitlines():
                if line.strip():
                    self.events.put(json.loads(line))

        def flush(self):
            pass

    def setUp(self):
        from starlight.app.service import Service
        self.out = self.Out()
        self.service = Service(self.out, fake_backend, retry_s=0.2)
        self.addCleanup(self.service.close)
        self.seen = []

    def until(self, predicate, timeout_s=10.0):
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            try:
                event = self.out.events.get(timeout=0.1)
            except queue.Empty:
                continue
            self.seen.append(event)
            if predicate(event):
                return event
        self.fail(f"timed out; saw {self.seen[-8:]}")

    def connected(self):
        self.service.handle({"op": "start", "settings": {"source": "server"}, "token": "t"})
        self.until(lambda e: e["event"] == "state" and e["connection"] == "connected")

    def test_hello_reports_the_version(self):
        self.service.handle({"op": "hello", "version": 1})
        self.assertEqual(self.until(lambda e: e["event"] == "hello")["version"], 1)
        self.service.handle({"op": "hello", "version": 99})
        self.assertEqual(self.until(lambda e: e["event"] == "error")["kind"], "version")

    def test_start_connects_and_say_gets_a_reply_and_a_result(self):
        self.connected()
        self.service.handle({"op": "say", "text": "hello"})
        note = self.until(lambda e: e["event"] == "notice" and e["kind"] == "say")
        self.assertIn("simulator", note["text"])
        self.service.handle({"op": "say", "text": "Focus Search"})
        self.until(lambda e: e["event"] == "notice" and e["kind"] == "done")
        self.assertTrue(any(e["event"] == "state" and e["mode"] == "verifying"
                            for e in self.seen))

    def test_text_sent_before_the_connection_is_held(self):
        self.service.handle({"op": "start", "settings": {}, "token": "t"})
        self.service.handle({"op": "say", "text": "Focus Search"})   # not connected yet
        self.until(lambda e: e["event"] == "notice" and e["kind"] == "done")

    def test_a_session_that_ends_is_reopened_until_end(self):
        self.connected()
        self.service.session.end()
        self.until(lambda e: e["event"] == "state" and e["connection"] == "connecting")
        self.until(lambda e: e["event"] == "state" and e["connection"] == "connected")
        self.service.handle({"op": "end"})
        self.until(lambda e: e["event"] == "state" and e["connection"] == "off")
        time.sleep(0.6)
        self.assertFalse(self.service.running)                # and stays off

    def test_stop_then_typing_resumes(self):
        self.connected()
        self.service.handle({"op": "stop"})
        self.until(lambda e: e["event"] == "state" and e["mode"] == "paused")
        self.service.handle({"op": "say", "text": "Click Go"})
        self.until(lambda e: e["event"] == "notice" and e["kind"] == "done")

    def test_bad_requests_are_reported_not_fatal(self):
        import io
        from starlight.app.service import Service
        out = self.Out()
        service = Service(out, fake_backend)
        service.serve(io.StringIO('not json\n{"op": "dance"}\n{"op": "hello", "version": 1}\n'
                                  '{"op": "quit"}\n{"op": "hello", "version": 1}\n'))
        events = []
        while not out.events.empty():
            events.append(out.events.get())
        self.assertEqual([e["event"] for e in events], ["error", "error", "hello"])
        self.assertFalse(service.session._thread.is_alive())  # quit shut it down

    def test_incomplete_settings_are_explained_instead_of_retried(self):
        from starlight.app.service import Service
        out = self.Out()
        service = Service(out, retry_s=0.1)                   # no stand-in: real settings check
        self.addCleanup(service.close)
        service.handle({"op": "start", "settings": {"source": "endpoint", "model": ""}})
        deadline = time.time() + 5
        while time.time() < deadline:
            event = out.events.get(timeout=5)
            if event["event"] == "error":
                break
        self.assertEqual(event["kind"], "settings")
        self.assertFalse(service.keep)


if __name__ == "__main__":
    unittest.main()
