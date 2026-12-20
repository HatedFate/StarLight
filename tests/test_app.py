"""The app: settings, the session thread, and the window driven without a user."""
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


class VoiceTests(unittest.TestCase):
    def run_command(self, code, stop_after=None):
        import sys
        from starlight.app.voice import CommandVoice
        heard, done = [], queue.Queue()
        command = f'"{sys.executable}" -c "{code}"'
        voice = CommandVoice(command, heard.append, done.put)
        self.assertIsNone(voice.unavailable())
        voice.start()
        if stop_after is not None:
            time.sleep(stop_after)
            voice.stop()
        return heard, done.get(timeout=10)

    def test_command_output_becomes_the_transcript(self):
        heard, error = self.run_command("print('focus  the\\nsearch box')")
        self.assertEqual((heard, error), (["focus the search box"], None))

    def test_command_that_hears_nothing_or_fails_is_reported(self):
        heard, error = self.run_command("pass")
        self.assertEqual((heard, error), ([], "nothing was heard"))
        heard, error = self.run_command("import sys; sys.exit('no microphone')")
        self.assertEqual(heard, [])
        self.assertIn("no microphone", error)

    def test_second_press_ends_a_listening_command(self):
        heard, error = self.run_command("import time; time.sleep(30)", stop_after=0.3)
        self.assertEqual(heard, [])
        self.assertIsNotNone(error)

    def test_route_follows_settings_and_platform(self):
        import sys
        from starlight.app import voice
        noop = lambda *_: None
        self.assertIsInstance(voice.make_voice("rec --print", noop, noop), voice.CommandVoice)
        route = voice.make_voice("", noop, noop)
        if sys.platform == "darwin":
            self.assertIsInstance(route, voice.MacDictation)
            self.assertTrue(route.inserts_itself)
        elif sys.platform == "win32":
            self.assertIsInstance(route, voice.WindowsVoiceTyping)
        else:
            self.assertIn("voice_command", route.unavailable())
        missing = voice.CommandVoice("definitely-not-a-program-xyz", noop, lambda e: errors.append(e))
        errors = []
        missing.start()
        self.assertIn("could not run", errors[0])


class FakeVoice:
    name = "fake"
    inserts_itself = True

    def __init__(self):
        self.calls, self.problem = [], None

    def unavailable(self):
        return self.problem

    def start(self):
        self.calls.append("start")

    def stop(self):
        self.calls.append("stop")


class WindowTests(unittest.TestCase):
    def setUp(self):
        try:
            import tkinter as tk
            self.root = tk.Tk()
        except Exception as error:                   # no Tk, or no display
            self.skipTest(f"no window system: {error}")
        self.root.withdraw()
        from starlight.app.window import Window
        self.window = Window(self.root, Settings(), fake_backend)
        self.addCleanup(self._close)

    def _close(self):
        self.window.session.shutdown()
        self.root.destroy()

    def pump(self, until, timeout_s=10.0):
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            self.window.drain()
            self.root.update()
            if until():
                return
            time.sleep(0.02)
        self.fail("timed out; log:\n" + self.window.log.get("1.0", "end"))

    def log(self):
        return self.window.log.get("1.0", "end")

    def test_mic_is_opt_in_and_typing_stays_the_default(self):
        window = self.window
        voice = window.voice = FakeVoice()
        self.assertEqual(str(window.mic_button.cget("state")), "disabled")   # no session yet
        window.on_mic()
        self.assertEqual(voice.calls, [])
        window.on_start()
        self.pump(lambda: window.running)
        self.assertFalse(window.listening)                    # a session starts in text mode
        window.on_mic()
        self.assertEqual((voice.calls, window.listening), (["start"], True))
        self.assertEqual(str(window.mic_button.cget("text")), "Stop mic")
        window.on_mic()
        self.assertEqual((voice.calls, window.listening), (["start", "stop"], False))
        window.on_mic()
        window.handle("voice", "Focus Search")                # a transcript arrives
        window.handle("voice_done", "")
        self.assertEqual(window.vars["task"].get(), "Focus Search")
        self.assertFalse(window.listening)
        window.on_mic()
        window.on_send()                                      # sending also ends listening
        self.assertEqual(voice.calls[-1], "stop")
        self.pump(lambda: "Search focused" in self.log())
        voice.problem = "no voice here"
        window.on_mic()
        self.assertIn("no voice here", self.log())
        self.assertFalse(window.listening)

    def test_thumbnail_is_blank(self):
        self.assertEqual(self.window.thumbnail.find_all(), ())
        self.assertEqual(self.window._icon.width(), 64)

    def test_rows_follow_the_source(self):
        window = self.window
        shown = lambda: {k for k, (_, w) in window.rows.items() if w.winfo_manager()}
        self.assertEqual(shown(), {"source", "server", "api_key"})    # opens on the server
        self.assertEqual(len(window.source_box.cget("values")), 4)    # and offers no simulator
        for index, expected in ((0, {"source", "server", "api_key"}),
                                (1, {"source", "endpoint", "model", "api_key", "key_env"}),
                                (2, {"source", "provider", "model", "api_key", "key_env"}),
                                (3, {"source", "model", "host"})):
            window.source_box.current(index)
            window._on_source()
            self.assertEqual(shown(), expected)
        self.assertEqual(str(window.task_entry.cget("state")), "disabled")

    def test_missing_fields_are_explained_not_started(self):
        self.window.source_box.current(1)
        self.window._on_source()
        self.window.vars["endpoint"].set("gpu1")
        self.window.on_start()
        self.assertIn("http://", self.log())
        self.assertFalse(self.window.session.running)

    def test_a_whole_session_through_the_window(self):
        window = self.window
        window.on_check()
        self.pump(lambda: "stream:      completed" in self.log())
        window.on_start()
        self.pump(lambda: window.running)
        self.assertEqual(str(window.start_button.cget("text")), "End session")
        self.assertEqual(str(window.source_box.cget("state")), "disabled")
        window.vars["task"].set("Focus Search")
        window.on_send()
        self.pump(lambda: "Search focused" in self.log())
        self.assertEqual(window.vars["task"].get(), "")
        window.on_stop()
        self.pump(lambda: window.mode == "paused")
        self.assertEqual(str(window.resume_button.cget("state")), "normal")
        window.on_start()                                    # End session
        self.pump(lambda: not window.running)
        self.assertEqual(str(window.start_button.cget("text")), "Start session")
        self.assertIn("No session running", str(window.status.cget("text")))


if __name__ == "__main__":
    unittest.main()
