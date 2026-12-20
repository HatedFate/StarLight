"""Local engine: scheduling, KV blocks, prefix reuse, preemption and the OpenAI stream."""
import asyncio
import base64
import json
import unittest

from starlight.capture.imaging import encode_png
from starlight.records import Image
from starlight_engine import (APIError, AsyncLLM, EngineConfig, EngineCore, EngineRequest,
                          OpenAIServing, SamplingParams)
from starlight_engine.tokenizer import IncrementalDetokenizer, encode_text


def run_core(core, requests):
    """Step the core until idle. Returns {request_id: (text, finish_reason)}."""
    for req in requests:
        core.add_request(req)
    tokens = {r.request_id: [] for r in requests}
    reasons = {}
    for _ in range(100_000):
        if not core.has_work():
            break
        for out in core.step():
            tokens[out.request_id] += out.new_token_ids
            if out.finish_reason:
                reasons[out.request_id] = out.finish_reason
    else:
        raise AssertionError("engine did not finish")
    return {rid: (IncrementalDetokenizer().feed(ids), reasons[rid]) for rid, ids in tokens.items()}


def request(rid, prompt, max_tokens=64):
    return EngineRequest(rid, encode_text(prompt), SamplingParams(max_tokens=max_tokens),
                         context=prompt)


def echo(ctx):
    return f"reply to {ctx[-8:]}"


class SchedulerTests(unittest.TestCase):
    def test_token_budget_chunks_prefill(self):
        core = EngineCore(EngineConfig(max_num_batched_tokens=32), lambda ctx: "ok")
        req = request("a", "x" * 100)
        core.add_request(req)
        progress = []
        outputs = []
        while not outputs:
            outputs = core.step()
            progress.append(req.num_computed_tokens)
        self.assertEqual(progress, [32, 64, 96, 100])
        self.assertEqual(outputs[0].new_token_ids, (ord("o"),))

    def test_many_requests_all_complete_in_order_of_arrival(self):
        core = EngineCore(EngineConfig(max_num_seqs=2), echo)
        reqs = [request(f"r{i}", f"prompt number {i:04d}") for i in range(5)]
        for r in reqs:
            core.add_request(r)
        core.step()
        self.assertEqual([r.request_id for r in core.scheduler.running], ["r0", "r1"])
        while core.has_work():
            core.step()
        self.assertFalse(core.has_work())
        for r in reqs:
            self.assertEqual(IncrementalDetokenizer().feed(r.output_token_ids),
                             echo(r.context))
        self.assertEqual(core.scheduler.kv.pool.num_free, core.scheduler.kv.pool.capacity)

    def test_max_tokens_finishes_with_length(self):
        core = EngineCore(EngineConfig(), lambda ctx: "abcdefghij")
        results = run_core(core, [request("a", "hello", max_tokens=4)])
        self.assertEqual(results["a"], ("abcd", "length"))

    def test_prefix_cache_reuses_blocks_and_does_not_change_output(self):
        shared = "S" * 200
        outputs = {}
        for caching in (True, False):
            core = EngineCore(EngineConfig(enable_prefix_caching=caching), echo)
            first = request("one", shared + "tail-one")
            second = request("two", shared + "tail-two")
            results = run_core(core, [first])
            results.update(run_core(core, [second]))
            outputs[caching] = results
            if caching:
                self.assertEqual(first.num_cached_tokens, 0)
                self.assertEqual(second.num_cached_tokens, 192)   # 12 full blocks of 16
            else:
                self.assertEqual(second.num_cached_tokens, 0)
        self.assertEqual(outputs[True], outputs[False])

    def test_preemption_under_block_pressure_still_gives_correct_output(self):
        # 11 usable blocks (block 0 is the null block); two requests need 8 each at their peak.
        core = EngineCore(EngineConfig(num_blocks=12), lambda ctx: ctx[:1] * 60)
        a, b = request("a", "a" * 60), request("b", "b" * 60)
        results = run_core(core, [a, b])
        self.assertEqual(results["a"], ("a" * 60, "stop"))
        self.assertEqual(results["b"], ("b" * 60, "stop"))
        self.assertGreater(core.scheduler.stats["preemptions"], 0)
        self.assertEqual(core.scheduler.kv.pool.num_free, 11)

    def test_abort_frees_blocks(self):
        core = EngineCore(EngineConfig(), lambda ctx: "x" * 50)
        core.add_request(request("a", "hello world, this is a prompt"))
        core.step()
        self.assertLess(core.scheduler.kv.pool.num_free, core.scheduler.kv.pool.capacity)
        core.abort(["a"])
        self.assertFalse(core.has_work())
        self.assertEqual(core.scheduler.kv.pool.num_free, core.scheduler.kv.pool.capacity)

    def test_admission_rejects_what_can_never_fit(self):
        core = EngineCore(EngineConfig(max_model_len=64), echo)
        with self.assertRaises(ValueError):
            core.add_request(request("long", "x" * 64))
        small = EngineCore(EngineConfig(num_blocks=2), echo)
        with self.assertRaises(ValueError):
            small.add_request(request("big", "x" * 40, max_tokens=8))
        core.add_request(request("dup", "x"))
        with self.assertRaises(ValueError):
            core.add_request(request("dup", "y"))

    def test_lpm_policy_prefers_the_longest_cached_prefix(self):
        shared = "P" * 160
        for policy, expected in (("fcfs", "cold"), ("lpm", "warm")):
            core = EngineCore(EngineConfig(max_num_seqs=1, scheduling_policy=policy), echo)
            run_core(core, [request("seed", shared + "seed")])
            core.add_request(request("cold", "Q" * 160 + "cold"))
            core.add_request(request("warm", shared + "warm"))
            core.step()
            self.assertEqual(core.scheduler.running[0].request_id, expected, policy)


def png_uri(value=7, wh=(56, 28)):
    image = Image(wh, 1, bytes([value]) * (wh[0] * wh[1]))
    return "data:image/png;base64," + base64.b64encode(encode_png(image)).decode()


def payload(text="hello", **extra):
    body = {"model": "m", "stream": True, "max_tokens": 32,
            "messages": [{"role": "system", "content": "sys"},
                         {"role": "user", "content": [
                             {"type": "text", "text": text},
                             {"type": "image_url", "image_url": {"url": png_uri()}}]}]}
    body.update(extra)
    return body


def decode(chunks):
    events = [json.loads(line[6:]) for line in b"".join(chunks).decode().split("\n\n")
              if line.startswith("data: ") and line != "data: [DONE]"]
    text = "".join(e["choices"][0]["delta"].get("content", "") for e in events if e["choices"])
    reason = next(e["choices"][0]["finish_reason"] for e in reversed(events) if e["choices"])
    usage = next((e["usage"] for e in events if "usage" in e), None)
    return text, reason, usage


class ServingTests(unittest.IsolatedAsyncioTestCase):
    async def asyncSetUp(self):
        self.engine = AsyncLLM(EngineConfig(), lambda ctx: "click 3 4\nclick 5 6\n")
        self.serving = OpenAIServing(self.engine, "m")

    async def asyncTearDown(self):
        await self.engine.shutdown()

    async def collect(self, body):
        return [chunk async for chunk in self.serving.chat_completions(body)]

    async def test_stream_has_text_finish_reason_and_done_marker(self):
        chunks = await self.collect(payload())
        self.assertEqual(chunks[-1], b"data: [DONE]\n\n")
        text, reason, _ = decode(chunks)
        self.assertEqual((text, reason), ("click 3 4\nclick 5 6\n", "stop"))

    async def test_stop_string_ends_the_stream_early(self):
        text, reason, _ = decode(await self.collect(payload(stop="\n")))
        self.assertEqual((text, reason), ("click 3 4", "stop"))
        self.assertFalse(self.engine.core.has_work())

    async def test_usage_reports_cached_prefix_on_the_second_request(self):
        opts = {"stream_options": {"include_usage": True}}
        long_text = "stable history " * 20
        _, _, first = decode(await self.collect(payload(long_text, **opts)))
        _, _, second = decode(await self.collect(payload(long_text, **opts)))
        self.assertEqual(first["prompt_tokens_details"]["cached_tokens"], 0)
        self.assertGreater(second["prompt_tokens_details"]["cached_tokens"], 250)
        self.assertEqual(first["prompt_tokens"], second["prompt_tokens"])

    async def test_closing_the_stream_aborts_the_request(self):
        slow = AsyncLLM(EngineConfig(step_delay_s=0.001), lambda ctx: "x" * 500)
        serving = OpenAIServing(slow, "m")
        stream = serving.chat_completions(payload(max_tokens=500))
        seen = 0
        async for _ in stream:
            seen += 1
            if seen == 5:
                break
        await stream.aclose()
        self.assertFalse(slow.core.has_work())
        self.assertEqual(slow.core.scheduler.kv.pool.num_free, slow.core.scheduler.kv.pool.capacity)
        await slow.shutdown()

    async def test_concurrent_streams_do_not_mix(self):
        engine = AsyncLLM(EngineConfig(), lambda ctx: f"answer:{ctx.text[-3:]}")
        serving = OpenAIServing(engine, "m")

        async def one(tag):
            chunks = [c async for c in serving.chat_completions(payload(f"question {tag}"))]
            return decode(chunks)[0]

        tags = [f"{i:03d}" for i in range(6)]
        answers = await asyncio.gather(*(one(tag) for tag in tags))
        await engine.shutdown()
        # The text part is followed by the image, so the policy sees the text it was sent.
        self.assertEqual(answers, [f"answer:{tag}" for tag in tags])

    async def test_bad_requests_are_rejected(self):
        for body in (payload(model="other"), payload(stream=False), payload(max_tokens=0),
                     {"model": "m", "stream": True, "messages": []},
                     {"model": "m", "stream": True, "messages": [
                         {"role": "user", "content": [
                             {"type": "image_url", "image_url": {"url": "http://x/y.png"}}]}]}):
            with self.assertRaises(APIError):
                await self.collect(body)
        self.assertFalse(self.engine.core.has_work())


if __name__ == "__main__":
    unittest.main()
