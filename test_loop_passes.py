"""CPU-only regression tests for per-request Strata Loop transport."""
import ast
import json
import re
import unittest
from pathlib import Path
from types import SimpleNamespace

from test_adaptive import AdaptiveHarness

SOURCE = Path(__file__).with_name('strata_grpc_backend.py')
TREE = ast.parse(SOURCE.read_text())
BACKEND = next(n for n in TREE.body if isinstance(n, ast.ClassDef) and n.name == 'StrataBackend')
SAMPLING = next(n for n in BACKEND.body if isinstance(n, ast.FunctionDef) and n.name == '_sampling_keys')
namespace = {'re': re}
exec(compile(ast.Module(body=[SAMPLING], type_ignores=[]), str(SOURCE), 'exec'), namespace)


def keys(metadata=None, loaded=2, direct_t1=False):
    backend = SimpleNamespace(engine=SimpleNamespace(info={'loop_passes': loaded}),
                              _ensure_loaded=lambda: None,
                              cfg={'loop_direct_t1': direct_t1} if direct_t1 is not False else {})
    opts = SimpleNamespace(Temperature=0, TopP=0, TopK=0, MinP=0, Penalty=0,
                           FrequencyPenalty=0, PresencePenalty=0, Seed=0,
                           Metadata=metadata or {})
    return namespace['_sampling_keys'](backend, opts)


class LoopPassTransportTests(unittest.TestCase):
    def test_explicit_t1_uses_engine_key_on_adaptive_solo_wire(self):
        loop_keys = keys({'loop_passes': '1'})
        self.assertEqual(loop_keys, ' loop_passes=1')
        adaptive = AdaptiveHarness()
        self.assertEqual(list(adaptive.engine.adaptive_generate(8, loop_keys, [11, 12])), [11])
        self.assertEqual(adaptive.commands, ['GEN 8 loop_passes=1 11,12'])
    def test_explicit_depth_must_match_loaded_engine_or_stock_t1(self):
        self.assertEqual(keys({'loop_passes': '2'}), ' loop_passes=2')
        for loaded, requested in ((2, '3'), (0, '2'), (1, '2')):
            with self.subTest(loaded=loaded, requested=requested):
                with self.assertRaisesRegex(ValueError, 'loop_passes'):
                    keys({'loop_passes': requested}, loaded)
    def test_malformed_loop_metadata_is_rejected_without_engine_command_injection(self):
        for raw in ('', '0', '-1', '+1', '01', '1.0', '1 seed=999', '2\nGEN 999 1',
                    '99999999999999999999999999999999999999999999999999999999999999999',
                    True, 1):
            with self.subTest(raw=raw):
                with self.assertRaisesRegex(ValueError, 'loop_passes'):
                    keys({'loop_passes': raw})
    def test_explicit_depth_cold_start_checks_info_after_engine_ready(self):
        engine = SimpleNamespace(info={})
        backend = SimpleNamespace(engine=engine, _ensure_loaded=lambda: engine.info.update(loop_passes=2))
        opts = SimpleNamespace(Temperature=0, TopP=0, TopK=0, MinP=0, Penalty=0,
                               FrequencyPenalty=0, PresencePenalty=0, Seed=0,
                               Metadata={'loop_passes': '2'})
        self.assertEqual(namespace['_sampling_keys'](backend, opts), ' loop_passes=2')
    def test_real_predict_options_metadata_reaches_serial_and_stream_wires(self):
        import backend_pb2 as pb
        from test_lifecycle import AbortContext, backend
        for method in ('Predict', 'PredictStream'):
            with self.subTest(method=method):
                b = backend()
                b.engine.info = {'loop_passes': 2}
                opts = pb.PredictOptions(Prompt='solo', Tokens=4, Metadata={'loop_passes': '1'})
                response = getattr(b, method)(opts, AbortContext())
                if method == 'PredictStream':
                    list(response)
                self.assertEqual(b.engine.commands, ['GEN 4 loop_passes=1 1'])
    def test_batch_vision_command_keeps_loop_key_and_image_file(self):
        adaptive = AdaptiveHarness()
        adaptive.engine.adaptive_requests = 1  # another request makes this a slot admission
        embedding = Path('/safe/request.sve')
        self.assertEqual(list(adaptive.engine.adaptive_generate(
            8, keys({'loop_passes': '1'}), [11, 12], embedding)), [111, 121])
        self.assertEqual(adaptive.commands, ['BGENI 0 8 loop_passes=1 /safe/request.sve 11,12'])

    def test_absent_loop_metadata_does_not_override_engine_default(self):
        self.assertEqual(keys({'enable_thinking': 'false'}), '')

    def test_loop_direct_t1_routes_non_thinking_to_stock_single_pass(self):
        self.assertEqual(keys({'enable_thinking': 'false'}, direct_t1=True),
                         ' loop_passes=1')

    def test_loop_direct_t1_ignores_thinking_and_unrelated_metadata(self):
        for meta in ({'enable_thinking': 'true'}, {'enable_thinking': 'yes please'},
                     {'caller': 'keep'}, {}):
            with self.subTest(meta=meta):
                self.assertEqual(keys(meta, direct_t1=True), '')

    def test_loop_direct_t1_needs_a_loaded_loop_engine(self):
        for loaded in (0, 1):
            with self.subTest(loaded=loaded):
                self.assertEqual(keys({'enable_thinking': 'false'}, loaded, True), '')

    def test_explicit_request_depth_beats_loop_direct_t1(self):
        self.assertEqual(keys({'enable_thinking': 'false', 'loop_passes': '2'},
                              direct_t1=True), ' loop_passes=2')
        self.assertEqual(keys({'enable_thinking': 'true', 'loop_passes': '1'},
                              direct_t1=True), ' loop_passes=1')

    def test_config_loop_direct_t1_must_be_boolean_true_to_activate(self):
        namespace['json'] = json
        cases = {'true': True, '"true"': False, 'null': False, '0': False}
        for raw, active in cases.items():
            with self.subTest(raw=raw):
                cfg = json.loads('{' + f'"loop_direct_t1": {raw}' + '}')
                self.assertEqual((cfg.get('loop_direct_t1') is True), active)

    def test_bad_metadata_does_not_cold_load_engine(self):
        engine = SimpleNamespace(info={})
        starts = []
        backend = SimpleNamespace(engine=engine, _ensure_loaded=lambda: starts.append(1))
        opts = SimpleNamespace(Temperature=0, TopP=0, TopK=0, MinP=0, Penalty=0,
                               FrequencyPenalty=0, PresencePenalty=0, Seed=0,
                               Metadata={'loop_passes': '1\nQUIT'})
        with self.assertRaisesRegex(ValueError, 'loop_passes'):
            namespace['_sampling_keys'](backend, opts)
        self.assertEqual(starts, [])


if __name__ == '__main__':
    unittest.main()
