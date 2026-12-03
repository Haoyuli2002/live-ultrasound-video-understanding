import unittest

import torch
from lavis.models.blip2_models.Qformer import BertConfig

from .answer import DecisionContext
from .qformer import EventQFormers
from .uniform_history import uniform_history, uniform_history_times


class FakeIndex:
    video_id = 'v'
    shape = (4, 32)
    dtype = torch.float32

    def frame(self, t):
        return t + 0.25, torch.full(self.shape, float(t))


class UniformHistoryTests(unittest.TestCase):
    def test_times(self):
        self.assertEqual(uniform_history_times(0), [])
        self.assertEqual(uniform_history_times(7), list(range(7)))
        times = uniform_history_times(1000)
        self.assertEqual(len(times), 120)
        self.assertEqual((times[0], times[-1]), (0, 999))
        self.assertEqual(times, sorted(set(times)))

    def test_slots_are_chronological_and_causal(self):
        visual, valid, sources = uniform_history(FakeIndex(), 50)
        self.assertEqual(tuple(visual.shape), (1, 3, 24, 4, 32))
        self.assertEqual(valid.sum().item(), 50)
        flat = visual[0][valid[0]][:, 0, 0].tolist()
        self.assertEqual(flat, [float(t) for t in range(50)])
        self.assertEqual([(s['start_s'], s['end_s']) for s in sources], [(0, 24), (24, 48), (48, 50)])
        ctx = DecisionContext('q?', 60, 80, 50, 79, tuple(sources))
        ctx.prompt_parts(type('T', (), {'apply_chat_template': lambda self, m, **k: m[1]['content']})())
        visual, valid, sources = uniform_history(FakeIndex(), 3000)
        self.assertEqual(tuple(visual.shape[:3]), (1, 5, 24))
        self.assertTrue(valid.all())
        self.assertLess(sources[-1]['end_s'], 3001)
        visual, valid, sources = uniform_history(FakeIndex(), 0)
        self.assertEqual((visual.size(1), visual.size(2), sources), (0, 0, []))

    def test_26_plus_4_layout(self):
        cfg = BertConfig(vocab_size=16, hidden_size=24, num_hidden_layers=2, num_attention_heads=4,
                         intermediate_size=32, encoder_width=12, add_cross_attention=True,
                         cross_attention_freq=2, hidden_dropout_prob=0, attention_probs_dropout_prob=0)
        model = EventQFormers(cfg, vision_width=32, llm_width=32, raw_recent_frames=4, recent_window=30)
        self.assertEqual(model.recent_window, 30)
        recent = torch.randn(2, 30, 4, 32)
        visual, valid, _ = uniform_history(FakeIndex(), 200)
        prefix, mask = model(recent, visual.expand(2, -1, -1, -1, -1), event_mask=valid.expand(2, -1, -1))
        self.assertEqual(prefix.shape, (2, 128 + 32 + 4 * 4, 32))
        self.assertTrue(mask.all())
        torch.testing.assert_close(prefix[:, -16:], recent[:, -4:].flatten(1, 2))
        with self.assertRaises(ValueError):
            EventQFormers(cfg, vision_width=32, llm_width=32, raw_recent_frames=4, recent_window=26)


if __name__ == '__main__':
    unittest.main()
