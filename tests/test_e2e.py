"""End to end: runtime + simulated desktop + scripted model over the OpenAI stream."""
import asyncio
import unittest

from starlight.cli import main
from starlight.core.clock import SystemClock
from starlight.core.config import Config
from .sim import HashingEmbedder
from starlight.core.records import Mode
from starlight.runtime import Runtime
from .sim import (OraclePolicy, ScriptedPolicy, SimulatedDesktop,
                               focus_completion_check, make_local_transport)


class EndToEndTests(unittest.IsolatedAsyncioTestCase):
    async def start(self, policy, char_delay_s=0.0, **config):
        config.setdefault("dry_run", False)
        config.setdefault("capture_hz", 50)
        self.cfg = Config(**config)
        clock = SystemClock()
        self.desk = SimulatedDesktop(clock)
        transport, self.model = make_local_transport(policy, self.cfg.model,
                                                     char_delay_s=char_delay_s)
        self.rt = Runtime(self.cfg, self.desk, transport, clock=clock,
                          embedder=HashingEmbedder(), completion_check=focus_completion_check)
        self.runner = asyncio.create_task(self.rt.run())

    async def finish(self):
        self.rt.close()
        await asyncio.wait_for(self.runner, 5)
        await self.model.shutdown()

    async def settled(self, *modes, timeout_s=10):
        ok = await self.rt.wait_until(
            lambda: self.rt.controller.mode in modes and not self.rt._normal, timeout_s)
        self.assertTrue(ok, f"mode={self.rt.controller.mode} "
                            f"reason={self.rt.controller.pause_reason}")

    async def test_focus_then_click_with_the_oracle_model(self):
        await self.start(OraclePolicy())
        self.rt.instruct("Focus Search")
        await self.settled(Mode.IDLE)
        self.assertIs(self.desk.focus, self.desk.search)
        self.assertEqual([c["os_xy"] for c in self.desk.clicks()], [(640, 360)])

        self.rt.instruct("Click Go")
        await self.settled(Mode.IDLE)
        self.assertEqual(self.desk.button.clicks, 1)
        self.assertEqual(len(self.desk.clicks()), 2)
        counters = self.rt.metrics.counters
        self.assertEqual(counters["actions_sent"], 2)
        self.assertEqual(counters["duplicate_actions"], 0)
        self.assertEqual(counters["tasks_done"], 2)
        self.assertIsNotNone(self.rt.metrics.percentile("capture_to_dispatch_ns", 95))
        await self.finish()
        self.assertFalse(self.model.has_work())
        self.assertEqual(self.desk.events[-1]["type"], "release_all")

    async def test_modal_is_dismissed_before_the_target_is_clicked(self):
        await self.start(OraclePolicy())
        self.desk.modal_open = True
        self.rt.instruct("Focus Search")
        await self.settled(Mode.IDLE)
        self.assertFalse(self.desk.modal_open)
        self.assertIs(self.desk.focus, self.desk.search)
        self.assertEqual(len(self.desk.clicks()), 2)
        await self.finish()

    async def test_stop_during_slow_generation_sends_nothing(self):
        await self.start(OraclePolicy(), char_delay_s=0.02)
        self.rt.instruct("Focus Search")
        await self.settled(Mode.GENERATING)
        self.rt.stop()
        await self.settled(Mode.PAUSED)
        await asyncio.sleep(0.2)
        self.assertEqual(self.desk.clicks(), [])
        self.assertFalse(self.model.has_work())       # the server request was aborted
        self.assertEqual(self.rt.controller.mode, Mode.PAUSED)

        self.rt.resume()
        await self.settled(Mode.IDLE, timeout_s=20)
        self.assertEqual(len(self.desk.clicks()), 1)
        await self.finish()

    async def test_correction_during_slow_generation_changes_the_target(self):
        await self.start(OraclePolicy(), char_delay_s=0.02)
        self.rt.instruct("Focus Search")
        await self.settled(Mode.GENERATING)
        self.rt.correct("Click Go")
        await self.settled(Mode.IDLE, timeout_s=20)
        self.assertEqual(self.desk.button.clicks, 1)
        self.assertIsNone(self.desk.focus)
        self.assertEqual(len(self.desk.clicks()), 1)
        await self.finish()

    async def test_garbage_model_output_never_reaches_the_desktop(self):
        await self.start(ScriptedPolicy(["sudo rm -rf /\nclick 320 180\n"]))
        self.rt.instruct("Focus Search")
        await self.settled(Mode.PAUSED)
        self.assertTrue(self.rt.controller.pause_reason.startswith("inference_failed"))
        self.assertEqual(self.desk.clicks(), [])
        self.assertEqual(self.rt.metrics.counters["requests"], 2)   # one retry, then pause
        await self.finish()

    async def test_request_deadline_fires_with_a_stalled_model(self):
        await self.start(OraclePolicy(), char_delay_s=0.05,
                         request_deadline_s=0.2)
        self.rt.instruct("Focus Search")
        await self.settled(Mode.PAUSED)
        self.assertEqual(self.rt.controller.pause_reason, "inference_failed:deadline")
        self.assertEqual(self.desk.clicks(), [])
        await asyncio.sleep(0.1)
        self.assertFalse(self.model.has_work())
        await self.finish()

    async def test_external_cancel_still_shuts_down_cleanly(self):
        await self.start(OraclePolicy(), char_delay_s=0.02)
        self.rt.instruct("Focus Search")
        await self.settled(Mode.GENERATING)
        self.runner.cancel()
        await asyncio.gather(self.runner, return_exceptions=True)
        self.assertEqual(self.rt.controller.mode, Mode.CLOSED)
        self.assertIsNone(self.rt.memory.latest)
        self.assertEqual(self.desk.events[-1]["type"], "release_all")
        await asyncio.sleep(0.05)
        self.assertFalse(self.model.has_work())
        await self.model.shutdown()


class EntryPointTests(unittest.TestCase):
    def test_no_arguments_explains_what_to_give(self):
        self.assertEqual(main([]), 2)

    def test_there_is_no_simulation_mode(self):
        with self.assertRaises(SystemExit):
            main(["--simulate"])


if __name__ == "__main__":
    unittest.main()
