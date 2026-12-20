"""Engine features beyond basic scheduling: sampler, priorities, cache groups for
different model types, encoder budget, watermark, speculative decoding."""
import math
import unittest

from starlight_engine import (AsyncLLM, CacheGroup, ChatContext, ChatMessage, EngineConfig,
                              EngineCore, EngineRequest, ImagePart, OpenAIServing,
                              SamplingParams, ScriptedBackend, sample)
from starlight_engine.spec_decode import NgramProposer, verify
from starlight_engine.tokenizer import EOS_ID, ByteTokenizer, encode_text
from tests.test_engine import decode, payload

TOK = ByteTokenizer()


def req(rid, prompt, max_tokens=64, **kwargs):
    sampling = kwargs.pop("sampling", None) or SamplingParams(max_tokens=max_tokens)
    return EngineRequest(rid, encode_text(prompt), sampling, context=prompt, **kwargs)


def run(core, requests=(), watch=None):
    """Step until idle. Returns {request_id: text}. watch(core) is called after every step."""
    for r in requests:
        core.add_request(r)
    tokens = {}
    for _ in range(100_000):
        if not core.has_work():
            return {rid: TOK.decode(ids) for rid, ids in tokens.items()}
        for out in core.step():
            tokens.setdefault(out.request_id, []).extend(out.new_token_ids)
        if watch:
            watch(core)
    raise AssertionError("engine did not finish")


def used(core):
    pool = core.scheduler.kv.pool
    return pool.capacity - pool.num_free


class SamplerTests(unittest.TestCase):
    def test_greedy_takes_the_maximum_and_breaks_ties_low(self):
        self.assertEqual(sample({5: 1.0, 3: 2.0, 9: 2.0}, SamplingParams()).token_id, 3)
        self.assertEqual(sample([0.1, 0.9, 0.3], SamplingParams()).token_id, 1)

    def test_seeded_sampling_is_reproducible_and_follows_the_distribution(self):
        params = SamplingParams(temperature=1.0, seed=7)
        logits = {0: math.log(3), 1: 0.0}                    # p(0) = 0.75
        draws = [sample(logits, params, position=i).token_id for i in range(4000)]
        again = [sample(logits, params, position=i).token_id for i in range(4000)]
        self.assertEqual(draws, again)
        self.assertAlmostEqual(draws.count(0) / 4000, 0.75, delta=0.03)
        other = [sample(logits, SamplingParams(temperature=1.0, seed=8), position=i).token_id
                 for i in range(4000)]
        self.assertNotEqual(draws, other)

    def test_truncation(self):
        logits = {0: math.log(3), 1: 0.0}
        for params in (SamplingParams(temperature=1.0, top_k=1),
                       SamplingParams(temperature=1.0, top_p=0.5),
                       SamplingParams(temperature=1.0, min_p=0.5)):
            tokens = {sample(logits, params, position=i).token_id for i in range(300)}
            self.assertEqual(tokens, {0}, params)
        hot = SamplingParams(temperature=50.0, seed=1)
        self.assertEqual({sample(logits, hot, position=i).token_id for i in range(300)}, {0, 1})

    def test_penalties_change_the_choice(self):
        logits = {1: 2.0, 2: 1.9}
        self.assertEqual(sample(logits, SamplingParams()).token_id, 1)
        self.assertEqual(sample(logits, SamplingParams(repetition_penalty=1.5),
                                prompt_ids=[1]).token_id, 2)
        self.assertEqual(sample(logits, SamplingParams(frequency_penalty=0.2),
                                output_ids=[1]).token_id, 2)
        self.assertEqual(sample(logits, SamplingParams(presence_penalty=0.2),
                                output_ids=[1]).token_id, 2)

    def test_logprobs_are_normalized(self):
        got = sample({1: 1.0, 2: 0.0, 3: -1.0}, SamplingParams(logprobs=3))
        self.assertEqual([t for t, _ in got.top_logprobs], [1, 2, 3])
        self.assertAlmostEqual(sum(math.exp(v) for _, v in got.top_logprobs), 1.0)
        self.assertAlmostEqual(got.logprob, got.top_logprobs[0][1])


class PolicyTests(unittest.TestCase):
    def test_priority_orders_admission_then_arrival(self):
        core = EngineCore(EngineConfig(max_num_seqs=1, scheduling_policy="priority"),
                          lambda ctx: "ok")
        order = []
        for r in (req("late", "aaaa", priority=5), req("first", "bbbb", priority=1),
                  req("second", "cccc", priority=1)):
            core.add_request(r)
        while core.has_work():
            order += [o.request_id for o in core.step() if o.finish_reason]
        self.assertEqual(order, ["first", "second", "late"])

    def test_priority_preempts_the_least_important_request(self):
        core = EngineCore(EngineConfig(num_blocks=12, scheduling_policy="priority"),
                          lambda ctx: ctx[:1] * 60)
        low, high = req("low", "l" * 60, priority=9), req("high", "h" * 60, priority=0)
        texts = run(core, [low, high])
        self.assertEqual(texts, {"low": "l" * 60, "high": "h" * 60})
        self.assertGreater(low.num_preemptions, 0)
        self.assertEqual(high.num_preemptions, 0)

    def test_watermark_keeps_blocks_free_on_admission(self):
        peaks = {}
        for watermark in (0.0, 0.7):
            core = EngineCore(EngineConfig(num_blocks=21, watermark=watermark),
                              lambda ctx: "y" * 30)
            peak = [0]
            run(core, [req("a", "a" * 60, 30), req("b", "b" * 60, 30)],
                lambda c: peak.__setitem__(0, max(peak[0], len(c.scheduler.running))))
            peaks[watermark] = peak[0]
        self.assertEqual(peaks, {0.0: 2, 0.7: 1})

    def test_long_prefill_threshold_caps_each_request_but_not_a_lone_one(self):
        cfg = EngineConfig(long_prefill_token_threshold=16)
        alone = EngineCore(cfg, lambda ctx: "ok")
        r = req("a", "x" * 100)
        alone.add_request(r)
        alone.step()
        self.assertEqual(r.num_computed_tokens, 100)
        shared = EngineCore(cfg, lambda ctx: "ok")
        a, b = req("a", "x" * 100), req("b", "y" * 100)
        shared.add_request(a)
        shared.add_request(b)
        shared.step()
        self.assertEqual((a.num_computed_tokens, b.num_computed_tokens), (16, 16))

    def test_cache_salt_separates_prefix_caches(self):
        core = EngineCore(EngineConfig(), lambda ctx: "ok")
        prompt = "shared prompt " * 20
        run(core, [req("a", prompt, cache_salt="tenant-1")])
        same, other = req("b", prompt, cache_salt="tenant-1"), req("c", prompt, cache_salt="t-2")
        run(core, [same])
        run(core, [other])
        self.assertGreater(same.num_cached_tokens, 200)
        self.assertEqual(other.num_cached_tokens, 0)


class CacheGroupTests(unittest.TestCase):
    def test_sliding_window_frees_old_blocks_and_stays_correct(self):
        reply = "0123456789" * 30
        peaks = {}
        for name, groups in (("full", (CacheGroup(),)),
                             ("window", (CacheGroup("sliding_window", 40),))):
            core = EngineCore(EngineConfig(cache_groups=groups), lambda ctx: reply)
            peak = [0]
            texts = run(core, [req("a", "p" * 50, 300)],
                        lambda c: peak.__setitem__(0, max(peak[0], used(c))))
            self.assertEqual(texts["a"], reply, name)
            self.assertEqual(used(core), 0)
            peaks[name] = peak[0]
        self.assertEqual(peaks["full"], 22)                  # ceil(350 / 16)
        self.assertLessEqual(peaks["window"], 5)

    def test_sliding_window_prefix_hit_needs_only_the_window(self):
        core = EngineCore(EngineConfig(cache_groups=(CacheGroup("sliding_window", 40),)),
                          lambda ctx: "ok")
        prompt = "w" * 150 + "tail"
        run(core, [req("a", prompt)])
        again = req("b", prompt)
        self.assertEqual(run(core, [again])["b"], "ok")
        self.assertEqual(again.num_cached_tokens, 144)       # 9 full blocks
        self.assertEqual(again.block_ids, [])

    def test_hybrid_full_and_sliding_agree_on_one_hit_length(self):
        groups = (CacheGroup(), CacheGroup("sliding_window", 40))
        core = EngineCore(EngineConfig(cache_groups=groups), lambda ctx: ctx[-4:] * 5)
        prompt = "h" * 200
        first, second = req("a", prompt + "one."), req("b", prompt + "two.")
        self.assertEqual(run(core, [first])["a"], "one." * 5)
        self.assertEqual(run(core, [second])["b"], "two." * 5)
        self.assertEqual(second.num_cached_tokens, 192)
        self.assertEqual(used(core), 0)

    def test_recurrent_state_group_disables_prefix_reuse_and_survives_preemption(self):
        groups = (CacheGroup(), CacheGroup("state"))
        core = EngineCore(EngineConfig(cache_groups=groups), lambda ctx: "ok")
        prompt = "s" * 200
        run(core, [req("a", prompt)])
        again = req("b", prompt)
        run(core, [again])
        self.assertEqual(again.num_cached_tokens, 0)

        tight = EngineCore(EngineConfig(cache_groups=groups, num_blocks=14),
                           lambda ctx: ctx[:1] * 60)
        a, b = req("a", "a" * 60), req("b", "b" * 60)
        self.assertEqual(run(tight, [a, b]), {"a": "a" * 60, "b": "b" * 60})
        self.assertGreater(tight.scheduler.stats["preemptions"], 0)
        self.assertEqual(used(tight), 0)

    def test_speculation_is_refused_with_a_recurrent_state_group(self):
        with self.assertRaises(ValueError):
            EngineConfig(cache_groups=(CacheGroup("state"),), num_speculative_tokens=2)


def image_request(rid, digest, text="look"):
    ctx = ChatContext((ChatMessage("user", (text, ImagePart(28 * 20, 28 * 15, digest))),))
    ids, items = TOK.apply_chat_template(ctx)
    return EngineRequest(rid, ids, SamplingParams(max_tokens=8), context=ctx, mm_items=items)


class EncoderTests(unittest.TestCase):
    def test_encoder_budget_defers_an_image_to_the_next_step(self):
        core = EngineCore(EngineConfig(max_num_encoder_input_tokens=400), lambda ctx: "ok")
        a, b = image_request("a", b"A" * 32), image_request("b", b"B" * 32)
        self.assertEqual(a.mm_items[0].length, 300)
        core.add_request(a)
        core.add_request(b)
        core.step()
        self.assertEqual(core.backend.images_encoded, 1)
        self.assertEqual(b.num_computed_tokens, b.mm_items[0].offset)   # cut before the image
        core.step()
        self.assertEqual(core.backend.images_encoded, 2)
        run(core)
        self.assertEqual(core.scheduler.encoder._unused.keys(), {b"A" * 32, b"B" * 32})

    def test_the_same_image_is_encoded_once(self):
        core = EngineCore(EngineConfig(enable_prefix_caching=False), lambda ctx: "ok")
        run(core, [image_request("a", b"A" * 32, "first"), image_request("b", b"A" * 32, "second")])
        run(core, [image_request("c", b"A" * 32, "third")])
        self.assertEqual(core.backend.images_encoded, 1)

    def test_encoder_cache_evicts_the_oldest_unused_entry(self):
        core = EngineCore(EngineConfig(encoder_cache_size=600, enable_prefix_caching=False),
                          lambda ctx: "ok")
        for name in (b"A", b"B", b"C"):
            run(core, [image_request(name.decode(), name * 32)])
        self.assertEqual(set(core.scheduler.encoder._size), {b"B" * 32, b"C" * 32})
        self.assertLessEqual(core.scheduler.encoder.used, 600)

    def test_different_images_never_share_a_prefix(self):
        core = EngineCore(EngineConfig(), lambda ctx: "ok")
        run(core, [image_request("a", b"A" * 32)])
        other, same = image_request("b", b"B" * 32), image_request("c", b"A" * 32)
        run(core, [other])
        run(core, [same])
        self.assertLess(other.num_cached_tokens, other.mm_items[0].offset + 16)
        self.assertGreater(same.num_cached_tokens, 250)

    def test_an_image_larger_than_the_encoder_allows_is_rejected(self):
        core = EngineCore(EngineConfig(max_num_encoder_input_tokens=100), lambda ctx: "ok")
        with self.assertRaises(ValueError):
            core.add_request(image_request("a", b"A" * 32))


def cycling_logits(request, output):
    """A small distribution that depends on what was generated so far."""
    if len(output) >= 40:
        return {EOS_ID: 0.0}
    base = 97 + (len(output) * 7 + sum(output[-2:])) % 5
    return {base: 1.5, 97 + (base + 1) % 5: 1.0, 97 + (base + 2) % 5: 0.2}


class SpeculativeTests(unittest.TestCase):
    def test_ngram_proposer(self):
        proposer = NgramProposer(4, 2, 3)
        seq = [1, 2, 3, 4, 5, 6, 9, 9, 2, 3, 4]
        self.assertEqual(proposer.propose(seq), [5, 6, 9, 9])
        self.assertEqual(proposer.propose(seq, limit=2), [5, 6])
        self.assertEqual(proposer.propose([1, 2, 3, 4, 5]), [])
        self.assertEqual(proposer.propose([7, 8, 1, 7, 8]), [1, 7, 8, 8])   # padded
        self.assertEqual(verify([5, 6, 9], [5, 6, 1, 2]), 3)
        self.assertEqual(verify([5, 6], [5, 6, 7]), 3)
        self.assertEqual(verify([5], [4]), 1)

    def test_repetitive_output_takes_fewer_steps_and_is_identical(self):
        reply = "click 320 180\n" * 8
        prompt = "history: click 320 180\nclick 320 180\n"
        results = {}
        for k in (0, 4):
            core = EngineCore(EngineConfig(num_speculative_tokens=k, prompt_lookup_min=3),
                              lambda ctx: reply)
            results[k] = (run(core, [req("a", prompt, 200)])["a"], core.steps,
                          core.scheduler.stats["accepted_tokens"])
            self.assertEqual(used(core), 0)
        self.assertEqual(results[0][0], reply)
        self.assertEqual(results[4][0], reply)
        self.assertLess(results[4][1], results[0][1] / 2)
        self.assertGreater(results[4][2], 60)

    def test_random_sampling_is_unchanged_by_speculation_and_preemption(self):
        sampling = SamplingParams(max_tokens=64, temperature=0.9, seed=11)
        outputs = set()
        for k, blocks in ((0, 4096), (3, 4096), (0, 14), (3, 14)):
            cfg = EngineConfig(num_speculative_tokens=k, prompt_lookup_min=2, num_blocks=blocks)
            core = EngineCore(cfg, ScriptedBackend(None, cfg, logits_fn=cycling_logits))
            texts = run(core, [req("a", "abcde" * 12, sampling=sampling),
                               req("b", "edcba" * 12, sampling=sampling)])
            self.assertEqual(len(texts["a"]), 40)
            outputs.add((texts["a"], texts["b"]))
            if blocks == 14:
                self.assertGreater(core.scheduler.stats["preemptions"], 0)
        self.assertEqual(len(outputs), 1)

    def test_a_wrong_draft_costs_nothing_but_the_step(self):
        core = EngineCore(EngineConfig(num_speculative_tokens=4, prompt_lookup_min=2),
                          lambda ctx: "abXYZ and more")
        self.assertEqual(run(core, [req("a", "abcdef abcdef ab")])["a"], "abXYZ and more")
        stats = core.scheduler.stats
        self.assertGreater(stats["draft_tokens"], stats["accepted_tokens"])


class StopTests(unittest.TestCase):
    def test_stop_token_ids_and_min_tokens(self):
        core = EngineCore(EngineConfig(), lambda ctx: "abc;def")
        stop = SamplingParams(stop_token_ids=(ord(";"),))
        self.assertEqual(run(core, [req("a", "hi", sampling=stop)])["a"], "abc")

        cfg = EngineConfig()
        eager = ScriptedBackend(None, cfg, logits_fn=lambda r, out: {EOS_ID: 5.0, 97: 0.0})
        core = EngineCore(cfg, eager)
        self.assertEqual(run(core, [req("a", "hi")]), {"a": ""})
        self.assertEqual(run(core, [req("b", "hi", sampling=SamplingParams(min_tokens=3))])["b"],
                         "aaa")


class ApiTests(unittest.IsolatedAsyncioTestCase):
    async def test_logprobs_priority_and_validation(self):
        engine = AsyncLLM(EngineConfig(), lambda ctx: "ok")
        serving = OpenAIServing(engine, "m")
        chunks = [c async for c in serving.chat_completions(
            payload(logprobs=True, top_logprobs=2, priority=3, cache_salt="t", seed=5))]
        self.assertEqual(decode(chunks)[:2], ("ok", "stop"))
        self.assertIn(b'"logprobs":{"content":[{"token":"o","logprob":0.0', b"".join(chunks))
        from starlight_engine import APIError
        for bad in ({"top_p": 0}, {"temperature": -1}, {"priority": "high"}, {"seed": 1.5},
                    {"stop_token_ids": ["x"]}):
            with self.assertRaises(APIError):
                [c async for c in serving.chat_completions(payload(**bad))]
        await engine.shutdown()


if __name__ == "__main__":
    unittest.main()
