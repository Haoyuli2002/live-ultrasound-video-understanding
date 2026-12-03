import unittest
from types import SimpleNamespace
from .attention_backend import inspect_attention_backend


def fixture(origins):
    modules = []
    for i, origin in enumerate(origins):
        def kernel():
            pass
        kernel.__module__ = origin
        modules.append((str(i), SimpleNamespace(chunk_gated_delta_rule=kernel, causal_conv1d_fn=None)))
    language = SimpleNamespace(named_modules=lambda: iter(modules))
    return SimpleNamespace(model=SimpleNamespace(model=SimpleNamespace(language_model=language)))


class BackendTests(unittest.TestCase):
    def test_fla_accepts_native_convolution_but_not_mixed_fallback(self):
        report = inspect_attention_backend(fixture(['fla.ops.gated_delta_rule.chunk'] * 2), require_fla=True)
        self.assertTrue(report['all_linear_layers_use_fla'])
        self.assertEqual(report['linear_layers'], 2)
        self.assertFalse(any(layer['causal_conv1d'] for layer in report['layers']))
        for origins in ([], ['transformers.models.qwen3_5.modeling_qwen3_5'], ['fla.ops.gated_delta_rule.chunk', 'fallback']):
            with self.subTest(origins=origins):
                with self.assertRaises(RuntimeError):
                    inspect_attention_backend(fixture(origins), require_fla=True)
                self.assertFalse(inspect_attention_backend(fixture(origins))['all_linear_layers_use_fla'])
