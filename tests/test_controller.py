"""Controller and gate: the page 1 trace and every interruption rule."""
import unittest

from starlight.brain.events import (Close, Correction, DeltaEvent, FrameEvent, Instruction,
                                  ReceiptEvent, Resume, Stop, StreamFailed)
from starlight.core.records import Delta, Mode, ReceiptStatus
from .sim import focus_completion_check
from tests.helpers import Rig


def started(rig, text="Focus Search", **kwargs):
    """Instruction given, first frame delivered, one request generating."""
    rig.send(Instruction(text, **kwargs))
    frame = rig.frame()
    assert rig.ctl.mode is Mode.GENERATING
    return frame


class TraceTests(unittest.TestCase):
    def test_trace_one_click(self):
        rig = Rig(initial_revision=4)
        rig.send(Instruction("Focus Search"))
        self.assertEqual(rig.ctl.mode, Mode.READY)
        self.assertEqual(rig.refreshes, 1)

        f81 = rig.frame()                                   # step 1: freeze and submit
        r9 = rig.ctl.active
        self.assertEqual((r9.revision, r9.frame_id), (4, f81.id))
        self.assertEqual(r9.deadline_ns - rig.clock.now(), 10_000_000_000)

        f82 = rig.frame()                                   # step 2: routine frame
        self.assertIs(rig.memory.latest, f82)
        self.assertIs(rig.ctl.active, r9)
        self.assertEqual(len(rig.requests), 1)

        rig.say("cli")                                      # step 3: no early click
        self.assertEqual(rig.clicks(), [])
        rig.say("ck 320 180\n")                             # step 4: gate and dispatch
        self.assertEqual([c["os_xy"] for c in rig.clicks()], [(640, 360)])
        self.assertEqual(rig.ctl.mode, Mode.VERIFYING)
        action, receipt = rig.ctl.pending_action, rig.ctl.pending_receipt
        self.assertEqual(action.request_key, (rig.ctl.session_id, 4, r9.request_id))
        self.assertEqual(action.frame_id, f81.id)
        self.assertEqual(receipt.status, ReceiptStatus.SENT)
        self.assertEqual([status for _, status, _ in rig.gate.journal],
                         [ReceiptStatus.DISPATCHING, ReceiptStatus.SENT])
        self.assertIn(r9.request_id, rig.cancelled)         # stream closed after one line

        f83 = rig.frame()                                   # step 5: verify on a later frame
        final = rig.ctl.receipts[-1]
        self.assertEqual((final.status, final.observed_frame_id),
                         (ReceiptStatus.CONFIRMED, f83.id))
        self.assertEqual(rig.ctl.timeline, [("action", "click 320 180 -> confirmed")])
        r10 = rig.ctl.active
        self.assertEqual(rig.ctl.mode, Mode.GENERATING)
        self.assertNotEqual(r10.request_id, r9.request_id)
        self.assertEqual(r10.frame_id, f83.id)
        self.assertIn("ACTION: click 320 180 -> confirmed", r10.prompt.task_text)

        rig.say('done "Search focused"\n')
        self.assertEqual(rig.ctl.mode, Mode.IDLE)
        self.assertEqual(len(rig.clicks()), 1)
        self.assertEqual(rig.metrics.counters["actions_sent"], 1)
        self.assertEqual(rig.metrics.counters["duplicate_actions"], 0)

    def test_stable_prompt_prefix_between_requests(self):
        rig = Rig()
        started(rig)
        first = rig.requests[-1].prompt
        rig.say("click 320 180\n")
        rig.frame()
        second = rig.requests[-1].prompt
        self.assertEqual(first.system, second.system)
        self.assertTrue(second.task_text.startswith(first.task_text))


class InterruptionTests(unittest.TestCase):
    def test_two_commands_in_one_response_dispatch_once(self):
        rig = Rig()
        started(rig)
        rig.say("click 320 180\nclick 470 180\n")
        self.assertEqual([c["os_xy"] for c in rig.clicks()], [(640, 360)])

    def test_correction_during_decoding(self):
        rig = Rig()
        started(rig)
        old = rig.ctl.active
        rig.say("cli")
        rig.send(Correction("Focus Go instead"))
        self.assertEqual(rig.ctl.revision, old.revision + 1)
        self.assertIn(old.request_id, rig.cancelled)
        self.assertEqual(rig.ctl.mode, Mode.READY)

        rig.say("ck 320 180\n", request=old)                # late output of the old request
        self.assertEqual(rig.clicks(), [])
        self.assertEqual(rig.ctl.mode, Mode.READY)

        rig.frame()
        new = rig.ctl.active
        self.assertEqual(new.revision, old.revision + 1)
        self.assertIn("CORRECTION: Focus Go instead", new.prompt.task_text)
        rig.say("click 320 180\n", request=old)             # still ignored while generating
        self.assertEqual(rig.clicks(), [])
        self.assertEqual(len(rig.metrics.samples["correction_to_next_request_ns"]), 1)

    def test_stop_after_parsing_before_dispatch(self):
        rig = Rig()
        started(rig)
        rig.say("click 320 180\n", hold_dispatch=True)
        self.assertEqual(rig.ctl.mode, Mode.CHECKING)
        rig.send(Stop("stop", rig.clock.now()))
        self.assertEqual(rig.ctl.mode, Mode.PAUSED)
        rig.apply(rig.held)                                 # the queued dispatch now runs
        self.assertEqual(rig.clicks(), [])
        self.assertEqual({e["type"] for e in rig.desk.events}, {"release_all"})
        self.assertEqual(rig.ctl.receipts[-1].reason, "blocked")
        self.assertIsNone(rig.ctl.pending_action)
        rig.frame()
        self.assertEqual(rig.ctl.mode, Mode.PAUSED)         # frames do not restart work
        self.assertEqual(len(rig.requests), 1)
        self.assertEqual(rig.metrics.percentile("stop_to_revocation_ns", 95), 0)

    def test_correction_between_parse_and_dispatch_revokes_the_click(self):
        rig = Rig()
        started(rig)
        rig.say("click 320 180\n", hold_dispatch=True)
        rig.send(Correction("Focus Go instead"))
        self.assertEqual(rig.ctl.mode, Mode.CHECKING)       # reconcile before moving on
        rig.apply(rig.held)
        self.assertEqual(rig.clicks(), [])
        self.assertEqual(rig.ctl.receipts[-1].reason, "stale_revision")
        self.assertEqual(rig.ctl.mode, Mode.READY)

    def test_moved_target_is_rejected_and_context_refreshed(self):
        rig = Rig()
        started(rig, "Click Go")
        rig.desk.move_button(0, 60)
        rig.frame()
        refreshes = rig.refreshes
        rig.say("click 470 180\n")
        self.assertEqual(rig.clicks(), [])
        self.assertEqual(rig.ctl.receipts[-1].reason, "target_moved")
        self.assertEqual(rig.ctl.mode, Mode.READY)
        self.assertEqual(rig.refreshes, refreshes + 1)
        fresh = rig.frame()
        self.assertEqual(rig.ctl.active.frame_id, fresh.id)

    def test_modal_over_target_is_rejected(self):
        rig = Rig()
        started(rig)
        rig.desk.modal_open = True
        rig.frame()
        rig.say("click 320 180\n")
        self.assertEqual(rig.clicks(), [])
        self.assertEqual(rig.ctl.receipts[-1].reason, "modal_changed")
        self.assertEqual(rig.ctl.mode, Mode.READY)

    def test_modal_that_opened_after_the_last_frame_is_still_caught(self):
        rig = Rig()
        started(rig)
        rig.desk.modal_open = True                          # no frame shows it yet
        rig.say("click 320 180\n")
        self.assertEqual(rig.clicks(), [])
        self.assertEqual(rig.ctl.receipts[-1].reason, "modal_changed")

    def test_stale_latest_frame_holds_execution(self):
        rig = Rig()
        started(rig)
        rig.clock.advance(ms=600)
        rig.say("click 320 180\n")
        self.assertEqual(rig.clicks(), [])
        self.assertEqual(rig.ctl.receipts[-1].reason, "no_fresh_frame")

    def test_older_frame_delivered_late_cannot_verify(self):
        rig = Rig()
        rig.desk.focus = rig.desk.search                    # the effect is already visible
        started(rig)
        before = rig.snap()                                 # captured before dispatch
        rig.memory.put(before)
        rig.say("click 320 180\n")
        self.assertEqual(rig.ctl.mode, Mode.VERIFYING)
        rig.send(FrameEvent(before))                        # arrives after dispatch
        self.assertEqual(rig.ctl.mode, Mode.VERIFYING)
        after = rig.frame()
        self.assertEqual(rig.ctl.receipts[-1].observed_frame_id, after.id)

    def test_lost_acknowledgment_pauses_without_retry(self):
        rig = Rig()
        started(rig)
        rig.desk.lose_next_ack = True
        rig.say("click 320 180\n")
        self.assertEqual(rig.ctl.mode, Mode.PAUSED)
        self.assertEqual(rig.ctl.pause_reason, "unknown_outcome")
        self.assertEqual(rig.ctl.pending_receipt.status, ReceiptStatus.UNKNOWN)
        for _ in range(5):
            rig.frame()
        self.assertEqual(len(rig.clicks()), 1)
        self.assertEqual(len(rig.requests), 1)

        rig.send(Resume())                                  # explicit resume reconciles
        self.assertEqual(rig.ctl.mode, Mode.READY)
        self.assertIsNone(rig.ctl.pending_receipt)
        rig.frame()
        self.assertIn("outcome unknown", rig.ctl.active.prompt.task_text)
        self.assertEqual(len(rig.clicks()), 1)

    def test_send_error_pauses_as_unknown(self):
        rig = Rig()
        started(rig)
        rig.desk.fail_next_send = True
        rig.say("click 320 180\n")
        self.assertEqual((rig.ctl.mode, rig.ctl.pause_reason), (Mode.PAUSED, "unknown_outcome"))

    def test_effect_deadline_marks_unknown_and_pauses(self):
        rig = Rig()
        started(rig, "Click background")
        rig.say("click 10 10\n")                            # empty area: nothing will change
        self.assertEqual(rig.ctl.mode, Mode.VERIFYING)
        rig.frame()
        self.assertEqual(rig.ctl.mode, Mode.VERIFYING)
        timer = rig.timers[-1]
        self.assertEqual(timer.deadline_ns - rig.ctl.pending_receipt.sent_ns, 2_000_000_000)
        rig.fire("effect")
        self.assertEqual((rig.ctl.mode, rig.ctl.pause_reason), (Mode.PAUSED, "unknown_outcome"))
        self.assertEqual(len(rig.clicks()), 1)

    def test_correction_while_verifying_keeps_the_pending_receipt(self):
        rig = Rig()
        started(rig)
        rig.say("click 320 180\n")
        rig.send(Correction("Then click Go"))
        self.assertEqual(rig.ctl.mode, Mode.VERIFYING)
        self.assertIsNotNone(rig.ctl.pending_receipt)
        rig.frame()
        self.assertEqual(rig.ctl.receipts[-1].status, ReceiptStatus.CONFIRMED)
        self.assertIn("CORRECTION: Then click Go", rig.ctl.active.prompt.task_text)

    def test_stop_while_verifying_then_resume_reconciles_first(self):
        rig = Rig()
        started(rig)
        rig.say("click 320 180\n")
        rig.send(Stop())
        self.assertEqual(rig.ctl.mode, Mode.PAUSED)
        self.assertEqual(rig.ctl.pending_receipt.status, ReceiptStatus.SENT)
        rig.frame()
        self.assertEqual(rig.ctl.mode, Mode.PAUSED)
        rig.send(Resume())
        self.assertEqual(rig.ctl.mode, Mode.VERIFYING)
        rig.frame()
        self.assertEqual(rig.ctl.receipts[-1].status, ReceiptStatus.CONFIRMED)
        self.assertEqual(len(rig.clicks()), 1)

    def test_close_releases_everything_and_ignores_stale_results(self):
        rig = Rig()
        started(rig)
        old = rig.ctl.active
        rig.say("cli")
        rig.send(Close())
        self.assertEqual(rig.ctl.mode, Mode.CLOSED)
        self.assertIn(old.request_id, rig.cancelled)
        self.assertEqual(rig.desk.events[-1]["type"], "release_all")
        self.assertIsNone(rig.memory.latest)
        self.assertEqual(rig.memory.count, 0)
        self.assertIsNone(rig.ctl.active_frame)

        before = len(rig.requests)
        rig.say("ck 320 180\n", request=old)
        rig.send(DeltaEvent(Delta(*old.key, 9, "", True, "stop")))
        rig.send(Instruction("Focus Search"))
        rig.send(Resume())
        rig.send(FrameEvent(rig.snap()))
        self.assertEqual(rig.ctl.mode, Mode.CLOSED)
        self.assertEqual(len(rig.requests), before)
        self.assertEqual(rig.clicks(), [])

    def test_duplicate_action_id_is_suppressed(self):
        rig = Rig()
        started(rig)
        rig.say("click 320 180\n", hold_dispatch=True)
        held = rig.held[0]
        first = rig.gate.dispatch(held.action, held.frame)
        second = rig.gate.dispatch(held.action, held.frame)
        self.assertEqual(first.status, ReceiptStatus.SENT)
        self.assertEqual((second.status, second.reason), (ReceiptStatus.REJECTED, "duplicate"))
        self.assertEqual(len(rig.clicks()), 1)
        self.assertEqual(rig.metrics.counters["duplicate_actions"], 1)

    def test_orphan_sent_receipt_pauses(self):
        rig = Rig()
        started(rig)
        from starlight.core.records import Receipt
        rig.send(ReceiptEvent(Receipt("nobody", ReceiptStatus.SENT, rig.clock.now())))
        self.assertEqual((rig.ctl.mode, rig.ctl.pause_reason), (Mode.PAUSED, "orphan_receipt"))


class FailureTests(unittest.TestCase):
    def test_request_deadline_retries_once_then_pauses(self):
        rig = Rig()
        started(rig)
        first = rig.ctl.active
        rig.fire("request")
        self.assertEqual(rig.ctl.mode, Mode.READY)
        self.assertIn(first.request_id, rig.cancelled)
        rig.frame()
        second = rig.ctl.active
        self.assertNotEqual(second.request_id, first.request_id)   # fresh id for the retry
        self.assertEqual(second.revision, first.revision)
        rig.fire("request")
        self.assertEqual(rig.ctl.mode, Mode.PAUSED)
        self.assertTrue(rig.ctl.pause_reason.startswith("inference_failed"))
        self.assertEqual(rig.clicks(), [])

    def test_parse_failure_and_broken_stream_fail_closed(self):
        rig = Rig()
        started(rig)
        rig.say("launch missiles\n")
        self.assertEqual(rig.ctl.mode, Mode.READY)
        rig.frame()
        rig.send(StreamFailed(rig.ctl.active.key, "stream_ended_early"))
        self.assertEqual(rig.ctl.mode, Mode.PAUSED)
        self.assertEqual(rig.clicks(), [])

    def test_truncated_output_is_not_executed(self):
        rig = Rig()
        started(rig)
        rig.say("click 320 18", final=True, finish_reason="length")
        self.assertEqual(rig.clicks(), [])
        self.assertEqual(rig.ctl.mode, Mode.READY)

    def test_three_waits_then_pause(self):
        rig = Rig()
        started(rig)
        for _ in range(3):
            rig.say("wait 250\n")
            self.assertEqual(rig.ctl.mode, Mode.WAITING)
            self.assertEqual(rig.timers[-1].deadline_ns - rig.clock.now(), 250_000_000)
            rig.fire("wait")
            self.assertEqual(rig.ctl.mode, Mode.READY)
            rig.frame()
        rig.say("wait 250\n")
        self.assertEqual((rig.ctl.mode, rig.ctl.pause_reason), (Mode.PAUSED, "too_many_waits"))
        self.assertEqual(rig.desk.clicks(), [])

    def test_done_needs_completion_evidence(self):
        rig = Rig(completion_check=focus_completion_check)
        started(rig)
        rig.say('done "Search focused"\n')                  # not true yet
        self.assertEqual(rig.ctl.mode, Mode.READY)
        rig.frame()
        rig.say("click 320 180\n")
        rig.frame()
        rig.say('done "Search focused"\n')
        self.assertEqual(rig.ctl.mode, Mode.IDLE)

    def test_dry_run_sends_nothing(self):
        rig = Rig(dry_run=True)
        started(rig)
        rig.say("click 320 180\n")
        self.assertEqual(rig.clicks(), [])
        self.assertEqual((rig.ctl.mode, rig.ctl.pause_reason), (Mode.PAUSED, "dry_run"))
        self.assertEqual(rig.ctl.receipts[-1].status, ReceiptStatus.DRY_RUN)

    def test_permission_hook_can_deny_or_ask(self):
        rig = Rig(permission=lambda action, frame: "ask")
        started(rig)
        rig.say("click 320 180\n")
        self.assertEqual(rig.clicks(), [])
        self.assertEqual((rig.ctl.mode, rig.ctl.pause_reason), (Mode.PAUSED, "needs_approval"))

    def test_repeated_rejections_pause(self):
        rig = Rig(permission=lambda action, frame: "deny")
        started(rig)
        for _ in range(3):
            rig.say("click 320 180\n")
            self.assertEqual(rig.ctl.mode, Mode.READY)
            rig.frame()
        rig.say("click 320 180\n")
        self.assertEqual((rig.ctl.mode, rig.ctl.pause_reason),
                         (Mode.PAUSED, "too_many_rejections"))
        self.assertEqual(rig.clicks(), [])

    def test_context_overflow_is_an_explicit_pause(self):
        rig = Rig(context_window=400)
        rig.send(Instruction("Focus Search"))
        rig.frame()
        self.assertEqual((rig.ctl.mode, rig.ctl.pause_reason), (Mode.PAUSED, "context_overflow"))


class RepromptTests(unittest.TestCase):
    def test_a_rejected_reply_is_explained_to_the_model_on_the_retry(self):
        rig = Rig(max_inference_retries=2)
        started(rig)
        rig.say("click 320 180 quickly\n")
        self.assertEqual(rig.ctl.mode, Mode.READY)            # a retry, not a pause
        self.assertEqual(rig.clicks(), [])
        rig.frame()
        text = rig.requests[-1].prompt.task_text
        self.assertIn('your reply "click 320 180 quickly" was not a valid reply', text)
        self.assertIn("bad_click_arguments", text)
        rig.say("click 320 180\n")                            # corrected
        self.assertEqual(len(rig.clicks()), 1)

    def test_retries_are_still_limited(self):
        rig = Rig(max_inference_retries=2)
        started(rig)
        for _ in range(3):
            rig.say("nonsense\n")
            if rig.ctl.mode is Mode.READY:
                rig.frame()
        self.assertEqual(rig.ctl.mode, Mode.PAUSED)
        self.assertTrue(rig.ctl.pause_reason.startswith("inference_failed:parse_"))
        self.assertEqual(rig.clicks(), [])


class StructuredReplyTests(unittest.TestCase):
    def test_a_command_object_acts(self):
        rig = Rig()
        started(rig)
        rig.say('{"comm')                                     # arrives in pieces
        rig.say('and": "click 320')
        self.assertEqual(rig.clicks(), [])                    # nothing until it is whole
        rig.say(' 180"}')
        self.assertEqual(len(rig.clicks()), 1)

    def test_a_command_object_acts_as_soon_as_it_is_complete(self):
        rig = Rig()
        started(rig)
        rig.say('{"command": "click 320 180"}\n{"command": "click 1 1"}')
        self.assertEqual([c["os_xy"] for c in rig.clicks()], [(640, 360)])   # first one only

    def test_a_response_is_shown_and_ends_the_turn_without_input(self):
        rig = Rig()
        started(rig, "Hello")
        rig.say('{"response": "Hi! What should I do?"}\n')
        self.assertEqual(rig.ctl.mode, Mode.IDLE)
        self.assertEqual(rig.clicks(), [])
        self.assertEqual((rig.notes[-1].kind, rig.notes[-1].text), ("say", "Hi! What should I do?"))
        self.assertIn(rig.requests[-1].request_id, rig.cancelled)
        rig.send(Instruction("Focus Search"))                 # the next task starts normally
        rig.frame()
        self.assertEqual(rig.ctl.mode, Mode.GENERATING)

    def test_the_prompt_asks_for_the_structure(self):
        system = Rig().ctl.context.system
        self.assertIn('{"kind": "command", "command": "click 320 180"}', system)
        self.assertIn('{"kind": "response", "response":', system)
        self.assertNotIn('{"command"', Rig(reply_format="line").ctl.context.system)

    def test_malformed_objects_fail_closed_and_are_explained(self):
        for reply, reason in (('{"command": "click 320 180", "response": "ok"}',
                               "need_command_or_response"),
                              ('{"note": "hi"}', "need_command_or_response"),
                              ('{"response": ""}', "bad_response"),
                              ('{"command": 5}', "bad_command_value"),
                              ('{"command": "rm -rf /"}', "unknown_verb"),
                              ('{"command": "click 320', "bad_json"),
                              ("[1, 2]", "unknown_verb")):
            rig = Rig(max_inference_retries=1)
            started(rig)
            rig.say(reply, final=True)
            self.assertEqual(rig.clicks(), [], reply)
            self.assertEqual(rig.notes[-1].ids.get("reason"), f"parse_{reason}", reply)
            rig.frame()
            self.assertIn("was not a valid reply", rig.requests[-1].prompt.task_text)

    def test_key_case_and_field_form_are_forgiven_in_lenient_mode(self):
        rig = Rig(parser_lenient=True)
        started(rig)
        rig.say('```json\n{"Command": {"Type": "click", "x": 320, "y": 180}}\n```\n')
        self.assertEqual(len(rig.clicks()), 1)
        rig = Rig()                                           # strict: a string, or nothing
        started(rig)
        rig.say('{"command": {"type": "click", "x": 320, "y": 180}}', final=True)
        self.assertEqual(rig.clicks(), [])

    def test_the_line_format_does_not_read_objects(self):
        rig = Rig(reply_format="line")
        started(rig)
        rig.say('{"command": "click 320 180"}\n')
        self.assertEqual(rig.clicks(), [])


class CutOffReplyTests(unittest.TestCase):
    def test_talk_cut_off_by_the_output_limit_is_still_shown(self):
        rig = Rig()
        started(rig, "hello")
        rig.say('{"response": "I can click, type and scroll for you. Tell me wh',
                final=True, finish_reason="length")
        self.assertEqual(rig.ctl.mode, Mode.IDLE)
        self.assertEqual(rig.notes[-1].kind, "say")
        self.assertEqual(rig.notes[-1].text, "I can click, type and scroll for you. Tell me wh ...")
        self.assertEqual(rig.clicks(), [])

    def test_a_command_cut_off_by_the_output_limit_is_never_run(self):
        for reply in ('{"command": "click 320 18', '{"command": "click 320 180"',
                      '{"response": "', "click 320 18"):
            rig = Rig(max_inference_retries=0)
            started(rig)
            rig.say(reply, final=True, finish_reason="length")
            self.assertEqual(rig.clicks(), [], reply)
            self.assertEqual(rig.ctl.pause_reason, "inference_failed:parse_abnormal_end_length")

    def test_the_log_shows_what_the_model_wrote_and_a_plain_reason(self):
        from starlight.notices import format_notice, pause_hint
        rig = Rig(max_inference_retries=1)
        started(rig)
        rig.say("I think you should click the button\n")
        retry = next(n for n in rig.notes if n.kind == "retry")
        self.assertIn("model wrote: I think you should click the button", format_notice(retry))
        rig.frame()
        rig.say("still not a command\n")
        paused = rig.notes[-1]
        self.assertEqual(paused.kind, "paused")
        self.assertIn("not a valid command or response", pause_hint(paused))
        self.assertNotIn("model wrote", str(rig.ctl.receipts))     # nothing of it is recorded

    def test_the_simulator_answers_within_the_output_limit(self):
        import json
        from starlight.core.config import Config
        from .sim import ChatContext, OraclePolicy
        for text in ("hello", "Open safari", "what can you do?"):
            reply = OraclePolicy()(ChatContext(f"TASK: {text}\nCURRENT 640x360 frame 1", 1))
            self.assertLess(len(reply), Config().max_tokens)
            self.assertIn("response", json.loads(reply))


if __name__ == "__main__":
    unittest.main()
