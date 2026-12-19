"""Exercise the production options serializer with real float32 protobuf fields."""
import contextlib
import unittest
from types import SimpleNamespace
from typing import Any

import backend_pb2 as pb
from strata_grpc_backend import IM_START, StrataBackend


MODELS = ('qwen3.8-flash-next-strata', 'Qwen3.8-Flash-Next-Deep',
          'qwen3.8-flash-next-strata-iq3xxs', 'qwen3.8-flash-next-strata-iq4xs',
          'qwen3.8-flash-next-strata-q4kxl')
HEADER = IM_START + 'assistant\n'


def request(**fields):
    defaults = dict(Prompt=HEADER, Tokens=64, Temperature=.7, TopP=.8,
                    TopK=20, Penalty=1, PresencePenalty=1.5)
    return pb.PredictOptions(**{**defaults, **fields})  # pyright: ignore[reportAttributeAccessIssue]


def backend(name=MODELS[0]) -> Any:
    # Exercise bridge logic without starting GPU processes or a log follower.
    b = StrataBackend.__new__(StrataBackend)
    b.cfg = dict(model_name=name, tool_call_format='native_xml')
    return b


def wire(b, opts):
    fields = b._sampling_keys(opts).split()
    return {k: float(v) for k, v in (pair.split('=') for pair in fields)}


class SamplingTests(unittest.TestCase):
    def test_thinking_corrects_localai_family_defaults_per_request(self):
        for name in MODELS:
            for metadata in ({}, {'enable_thinking': 'true', 'reasoning_effort': 'xhigh'}):
                with self.subTest(model=name, metadata=metadata):
                    opts = request(Metadata=metadata)
                    before = opts.SerializeToString(deterministic=True)
                    keys = wire(backend(name), opts)
                    self.assertEqual(keys, {'temperature': 1, 'top_p': .95, 'top_k': 20})
                    self.assertEqual(opts.SerializeToString(deterministic=True), before)

    def test_selective_overrides_and_greedy_are_preserved(self):
        opts = request(Temperature=0, TopK=39, MinP=.2, FrequencyPenalty=.3, Seed=8)
        keys = wire(backend(), opts)
        self.assertEqual(keys, dict(top_p=.95, top_k=39, min_p=opts.MinP, seed=8,
                                    penalty_freq=opts.FrequencyPenalty, penalty_last_n=64))
        opts = request(Temperature=.70001, TopP=.80001, PresencePenalty=-.5, Penalty=1.1)
        self.assertEqual(wire(backend(), opts), dict(temperature=opts.Temperature, top_p=opts.TopP,
                         top_k=20, penalty_present=-.5, penalty_repeat=opts.Penalty, penalty_last_n=64))

    def test_instruct_and_opt_out_keep_original_values(self):
        for meta in ({'enable_thinking': 'false', 'reasoning_effort': 'xhigh'},
                     {'reasoning_effort': 'none'}, {'strata_sampling': 'passthrough'}):
            with self.subTest(meta=meta):
                opts = request(Metadata=meta)
                self.assertEqual(wire(backend(), opts), dict(temperature=opts.Temperature,
                                 top_p=opts.TopP, top_k=20, penalty_present=1.5, penalty_last_n=64))

    def test_other_models_and_raw_prompts_are_out_of_scope(self):
        self.assertEqual(wire(backend('qwen4-35b-a3b-strata-cuda'), request())['penalty_present'], 1.5)
        self.assertEqual(wire(backend(), request(Prompt='raw completion'))['penalty_present'], 1.5)


CLOSED = '<think>\n\n</think>\n\n'


def probe(name=MODELS[0], responses=((2,),)):
    b = backend(name)
    b.engine = SimpleNamespace(parallel=1, info={'loop_passes': 2})
    b._ensure_loaded = lambda: None
    b.stop_ids, b.think_close_ids = set(), {0}
    b.gen_lock = contextlib.nullcontext()
    b.tok = SimpleNamespace(encode=lambda text, parse_special: list(text.encode()),
                            token_bytes={0: b'</think>', 1: b'work', 2: b'OK'}.get)
    b.turns = []
    outputs = iter(responses)

    def generate(ids, limit, keys, *args):
        b.turns.append((bytes(ids).decode(), keys))
        yield from next(outputs)

    b._generate = generate
    return b


class ChatModeTests(unittest.TestCase):
    def test_direct_answer_uses_canonical_closed_prefix_and_visible_content(self):
        for meta in ({'enable_thinking': 'false'}, {'reasoning_effort': 'none'}):
            with self.subTest(meta=meta):
                b = probe()
                reply = b.Predict(request(Metadata=meta), None)
                self.assertEqual(b.turns[0][0], HEADER + CLOSED)
                self.assertIn(' penalty_present=1.5', b.turns[0][1])
                self.assertEqual(reply.message, b'OK')
                self.assertFalse(any(d.reasoning_content for d in reply.chat_deltas))

    def test_explicit_thinking_wins_and_never_leaks_into_next_turn(self):
        b = probe(responses=((1, 0, 2), (2,)))
        opts = request(Metadata={'enable_thinking': 'true', 'reasoning_effort': 'none'})
        deltas = [d for r in b.PredictStream(opts, None) for d in r.chat_deltas]
        self.assertEqual(''.join(d.reasoning_content for d in deltas), 'work')
        self.assertEqual(''.join(d.content for d in deltas), 'OK')
        self.assertEqual(b.turns[0][0], HEADER + '<think>\n')
        self.assertIn(' temperature=1.0', b.turns[0][1])
        direct = request(Metadata={'enable_thinking': 'false'})
        self.assertEqual(b.Predict(direct, None).message, b'OK')

    def test_structured_direct_template_and_loop_mode_agree(self):
        b = probe(MODELS[1])
        b.cfg['loop_direct_t1'] = True
        opts = request(UseTokenizerTemplate=True, Prompt='', Metadata={'enable_thinking': 'false'})
        opts.Messages.add(role='user', content='Hi')
        usage = b.TokenizeString(opts, None)
        reply = b.Predict(opts, None)
        self.assertEqual(b.turns[0][0], bytes(usage.tokens).decode())
        self.assertTrue(b.turns[0][0].endswith(HEADER + CLOSED))
        self.assertIn(' loop_passes=1', b.turns[0][1])
        self.assertEqual(reply.message, b'OK')

    def test_effort_none_without_flag_also_uses_direct_loop_depth(self):
        b = probe(MODELS[1])
        b.cfg['loop_direct_t1'] = True
        opts = request(Metadata={'reasoning_effort': 'none'})
        self.assertEqual(wire(b, opts).get('loop_passes'), 1)
        opts.Metadata['loop_passes'] = '2'
        self.assertEqual(wire(b, opts)['loop_passes'], 2)

    def test_tools_retry_keeps_closed_prefix_and_sampling(self):
        for structured in (False, True):
            with self.subTest(structured=structured):
                b = probe(MODELS[1], responses=((), (2,)))
                opts = request(UseTokenizerTemplate=structured, Metadata={'enable_thinking': 'false'},
                               Tools='[{"type":"function","function":{"name":"lookup"}}]')
                if structured:
                    opts.Messages.add(role='user', content='Hi')
                deltas = [d for r in b.PredictStream(opts, None) for d in r.chat_deltas]
                self.assertEqual(''.join(d.content for d in deltas), 'OK')
                self.assertEqual(len(b.turns), 2)
                for prompt, keys in b.turns:
                    self.assertTrue(prompt.endswith(HEADER + CLOSED))
                    self.assertIn(' penalty_present=1.5', keys)
