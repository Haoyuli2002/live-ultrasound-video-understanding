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

    def test_uniform64_and_28_frame_boundary(self):
        cfg = BertConfig(vocab_size=16, hidden_size=24, num_hidden_layers=2, num_attention_heads=4,
                         intermediate_size=32, encoder_width=12, add_cross_attention=True,
                         cross_attention_freq=2, hidden_dropout_prob=0, attention_probs_dropout_prob=0)
        model = EventQFormers(cfg, vision_width=32, llm_width=32, raw_recent_frames=4, recent_window=28)
        index = FakeIndex()
        index.eof = 200
        index.detector = type('Detector', (), {'next_second': 201})()
        from .train import prepare_decision
        for now, expected_history in [(0, 0), (27, 0), (28, 1), (200, 64)]:
            row = dict(current_time=now, query_time=0, question='Describe?', target='<WAIT>')
            recent, visual, valid, _, _ = prepare_decision(index, row, model, None, history_frames=64)
            self.assertEqual(len(recent), min(now + 1, 28))
            self.assertEqual(valid.sum().item(), expected_history)
            if expected_history:
                selected = visual[valid][:, 0, 0]
                self.assertEqual(selected[0].item(), 0)
                self.assertEqual(selected[-1].item(), now - 28)
            prefix, mask = model(recent.unsqueeze(0), visual.unsqueeze(0), event_mask=valid.unsqueeze(0))
            self.assertEqual(mask[0, :128].any().item(), bool(expected_history))
            self.assertEqual(mask[0, 128:160].any().item(), len(recent) > 4)
            count = min(4, len(recent)) * index.shape[0]
            torch.testing.assert_close(prefix[0, -count:], recent[-4:].flatten(0, 1))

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
