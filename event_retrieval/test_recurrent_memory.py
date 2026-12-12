import tempfile
import unittest
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
from lavis.models.blip2_models.Qformer import BertConfig

from .recurrent_memory import (CHUNK, ChunkStore, RecurrentQFormers, StreamingMemory, memory_chunks,
                               prepare_recurrent_decision, recent_bounds, recurrent_batch_loss,
                               recurrent_batch_prefix, towers_for)


class FakeIndex:
    shape = (4, 32)
    dtype = torch.float32

    def __init__(self, video_id='v', eof=200, salt=0):
        self.video_id, self.eof, self.salt = video_id, eof, salt
        self.detector = SimpleNamespace(next_second=eof + 1)
        self.reads = 0

    def close(self):
        pass

    def frame(self, t):
        if not 0 <= t <= self.eof:
            raise IndexError(t)
        self.reads += 1
        g = torch.Generator().manual_seed(hash((self.video_id, t, self.salt if t > 150 else 0)) % (2 ** 31))
        return t + 0.25, torch.randn(self.shape, generator=g)


def tiny(short_mode='slide', grad_chunks=8):
    torch.manual_seed(0)
    cfg = BertConfig(vocab_size=16, hidden_size=24, num_hidden_layers=2, num_attention_heads=4,
                     intermediate_size=32, encoder_width=12, add_cross_attention=True, cross_attention_freq=2,
                     hidden_dropout_prob=0, attention_probs_dropout_prob=0)
    model = RecurrentQFormers(cfg, vision_width=32, llm_width=32, raw_recent_frames=4, recent_window=28,
                              grad_chunks=grad_chunks, short_mode=short_mode)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))
    return model


def row(now, video='v', target='<WAIT>'):
    return dict(current_time=now, query_time=0, question='Describe?', target=target, video_id=video)


class RecurrentMemoryTests(unittest.TestCase):
    def test_chunk_counts_and_windows(self):
        self.assertEqual([memory_chunks(t) for t in (0, 23, 24, 47, 48, 100)], [0, 0, 1, 1, 2, 4])
        self.assertEqual(recent_bounds(50, 28, 4, 'slide'), (23, 50))
        self.assertEqual(recent_bounds(10, 28, 4, 'slide'), (0, 10))
        # reset: short starts at the memory end (48) but the 4 newest frames stay direct inputs.
        self.assertEqual(recent_bounds(50, 28, 4, 'reset'), (47, 50))
        self.assertEqual(recent_bounds(70, 28, 4, 'reset'), (48, 70))
        self.assertEqual(recent_bounds(10, 28, 4, 'reset'), (0, 10))

    def test_prepare_is_causal_and_prompt_valid(self):
        towers = tiny()
        index = FakeIndex()
        for now, n, first in [(0, 0, 0), (23, 0, 0), (24, 1, 0), (50.5, 2, 23), (200, 8, 173)]:
            frames, chunks, key, ctx, _ = prepare_recurrent_decision(index, row(now), towers)
            self.assertEqual((len(chunks), ctx.recent_start, ctx.recent_end, len(frames)), (n, first, int(now), int(now) - first + 1))
            self.assertEqual(key, 'v')
            self.assertTrue(all(c.shape == (CHUNK, 4, 32) for c in chunks))
            self.assertLessEqual(CHUNK * n, int(now))
            if n:
                self.assertEqual((ctx.events[0]['start_s'], ctx.events[0]['end_s']), (0, CHUNK * n))
            ctx.prompt_parts(type('T', (), {'apply_chat_template': lambda self, m, **k: m[1]['content']})())

    def test_store_reads_each_chunk_once(self):
        towers, index, store = tiny(), FakeIndex(), ChunkStore()
        for now in (30, 60, 100, 100, 75):
            prepare_recurrent_decision(index, row(now), towers, store=store)
        recent_reads = sum(min(int(t) + 1, 28) for t in (30, 60, 100, 100, 75))
        self.assertEqual(index.reads, recent_reads + 4 * CHUNK)
        a = store.get(index, 'v', 2)
        self.assertIs(a[0], store.get(index, 'v', 1)[0])
        small = ChunkStore(max_bytes=1)
        small.get(FakeIndex('a'), 'a', 1); small.get(FakeIndex('b'), 'b', 1)
        self.assertEqual(list(small.videos), ['b'])

    def test_training_prefix_matches_streaming_and_is_causal(self):
        for mode in ('slide', 'reset'):
            towers = tiny(mode).eval()
            index = FakeIndex()
            times = [0, 23, 24, 30, 47, 48, 95.5, 150]
            examples = [prepare_recurrent_decision(index, row(t), towers, short_mode=mode) for t in times]
            prefix, mask = recurrent_batch_prefix(examples, towers)
            stream = StreamingMemory(towers, 'cpu')
            for i, t in enumerate(times):
                p, m = stream.prefix(index, t)
                valid = m[0]
                torch.testing.assert_close(prefix[i, :p.shape[1]][mask[i, :p.shape[1]]], p[0][valid], rtol=1e-5, atol=1e-6)
                self.assertEqual(int(mask[i, :128].any()), int(memory_chunks(int(t)) > 0))
            # Frames after t=150 differ in this index; nothing at t=150 may change.
            other = FakeIndex(salt=1)
            again = prepare_recurrent_decision(other, row(150), towers, short_mode=mode)
            torch.testing.assert_close(recurrent_batch_prefix([again], towers)[0][0], prefix[-1])

    def test_mixed_videos_batch_equals_single_examples(self):
        towers = tiny().eval()
        a, b = FakeIndex('a'), FakeIndex('b')
        examples = [prepare_recurrent_decision(a, row(60), towers), prepare_recurrent_decision(b, row(30), towers),
                    prepare_recurrent_decision(a, row(130), towers), prepare_recurrent_decision(b, row(10), towers)]
        prefix, mask = recurrent_batch_prefix(examples, towers)
        for i, example in enumerate(examples):
            p, m = recurrent_batch_prefix([example], towers)
            width = p.shape[1]
            torch.testing.assert_close(prefix[i, :width][mask[i, :width]], p[0][m[0]], rtol=1e-5, atol=1e-6)

    def test_truncation_changes_gradients_not_values(self):
        index = FakeIndex()
        grads, values = [], []
        for k in (1, 100):
            towers = tiny(grad_chunks=k).train()
            examples = [prepare_recurrent_decision(index, row(t), towers) for t in (150, 160)]
            prefix, mask = recurrent_batch_prefix(examples, towers)
            values.append(prefix.detach())
            chunks = examples[0][1]
            # Count how many chunk updates were differentiable by probing the gate's graph.
            prefix[mask].sum().backward()
            grads.append(towers.memory_gate.grad.clone())
            self.assertEqual(len(chunks), 6)
        torch.testing.assert_close(values[0], values[1])
        self.assertFalse(torch.allclose(grads[0], grads[1]))
        # Activation checkpointing of the memory updates leaves values and gradients unchanged.
        for flag in (False, True):
            towers = tiny(grad_chunks=3).train()
            towers.checkpoint_memory = flag
            examples = [prepare_recurrent_decision(index, row(t), towers) for t in (150, 100)]
            prefix, mask = recurrent_batch_prefix(examples, towers)
            prefix[mask].square().sum().backward()
            if flag:
                for (n, p), g in zip(towers.named_parameters(), plain):
                    if g is None:
                        self.assertIsNone(p.grad, n)
                    else:
                        torch.testing.assert_close(p.grad, g, rtol=1e-5, atol=1e-7)
            plain = [None if p.grad is None else p.grad.clone() for p in towers.parameters()]

    def test_rollout_gradient_window(self):
        towers = tiny(grad_chunks=2).train()
        seen = []
        original = towers.update_memory

        def spy(memory, chunk):
            seen.append(torch.is_grad_enabled());return original(memory, chunk)
        towers.update_memory = spy
        chunks = [torch.randn(CHUNK, 4, 32) for _ in range(10)]
        towers.rollout(chunks, {7, 9}, 'cpu')
        # Two updates before the earliest needed count (7), at most 2 * 2 in total -> chunks 5..9.
        self.assertEqual(seen, [False] * 5 + [True] * 4)
        seen.clear()
        with torch.no_grad():
            towers.rollout(chunks, {3}, 'cpu')
        self.assertEqual(seen, [False] * 3)

    def test_length_groups(self):
        from .train import length_grouped_rows
        rows = [dict(video_id=v, current_time=t) for v, ts in
                {'a': [5, 300], 'b': [10], 'c': [290, 1], 'd': [20, 15], 'e': [100]}.items() for t in ts]
        out = list(length_grouped_rows(rows, 0, False, 2))
        # Latest times: b 10, d 20, e 100, c 290, a 300 -> [b, d], [e, c], [a].
        self.assertEqual([(r['video_id'], r['current_time']) for r in out],
                         [('b', 10), ('d', 15), ('d', 20), ('c', 1), ('e', 100), ('c', 290), ('a', 5), ('a', 300)])
        shuffled = list(length_grouped_rows(rows, 4, True, 2))
        self.assertEqual(sorted(map(id, shuffled)), sorted(map(id, rows)))
        self.assertEqual(shuffled, list(length_grouped_rows(rows, 4, True, 2)))

    def test_batched_rollout_matches_separate_and_keeps_windows(self):
        towers = tiny(grad_chunks=2).train()
        a = [torch.randn(CHUNK, 4, 32) for _ in range(10)]
        b = [torch.randn(CHUNK, 4, 32) for _ in range(4)]
        calls = []
        original = towers.update_memory

        def spy(memory, chunk):
            calls.append((chunk.shape[0], torch.is_grad_enabled()));return original(memory, chunk)
        towers.update_memory = spy
        both = towers.rollout_many([(a, {7, 9}), (b, {2, 4})], 'cpu')
        # a: grad from chunk 5; b: grad from chunk 0. Steps 0-3 batch both videos (split by grad flag).
        self.assertEqual(calls[:2], [(1, False), (1, True)])
        self.assertEqual(calls[-1], (1, True))
        self.assertEqual(sum(n for n, _ in calls), 13)
        towers.update_memory = original
        sep = [towers.rollout(a, {7, 9}, 'cpu'), towers.rollout(b, {2, 4}, 'cpu')]
        for got, ref in zip(both, sep):
            self.assertEqual(set(got), set(ref))
            for n in ref:
                torch.testing.assert_close(got[n], ref[n], rtol=1e-5, atol=1e-6)

    def test_run_split_trains_memory_video_by_video(self):
        from .test_train import components
        from .train import joint_optimizer, run_split
        times = {'a': [130, 20, 75, 50], 'b': [60, 10, 100], 'c': [40, 90]}

        def execute(workers):
            torch.manual_seed(5)
            bb, _, decoder = components()
            decoder.token_mean_ntp = True
            towers = tiny()
            opt = joint_optimizer(bb, towers, 1e-2, 1e-3)
            before = {n: p.detach().clone() for n, p in towers.named_parameters() if n.startswith('memory_')}
            indexes = {v: FakeIndex(v) for v in times}
            order, store = [], ChunkStore()

            def prepare(index, r, *args, **kw):
                order.append((r['video_id'], r['current_time']))
                return prepare_recurrent_decision(index, r, *args, store=store, **kw)
            with tempfile.TemporaryDirectory() as tmp:
                video = Path(tmp) / 'video.mp4';video.touch()
                rows = [dict(row(t, v, '<WAIT>' if i % 2 else '<ANSWER> w11 w12'), video_path=str(video))
                        for v, ts in times.items() for i, t in enumerate(ts)]
                with patch('event_retrieval.train.EventIndex', side_effect=lambda path, vid, *a, **k: indexes[vid]), \
                     patch('event_retrieval.train.index_source', return_value='fixture'):
                    loss = run_split(rows, Path(tmp), Path(tmp), towers, decoder, opt, seed=3, batch_size=3,
                                     gradient_accumulation=2, prepare=prepare, prefetch_workers=workers,
                                     loss_fn=recurrent_batch_loss, video_group=2)
            changed = [n for n, p in towers.named_parameters() if n in before and not torch.equal(p, before[n])]
            return loss, order, changed, sorted(before)

        loss, order, changed, names = execute(0)
        self.assertTrue(torch.isfinite(torch.tensor(loss)))
        self.assertEqual(sorted(changed), names)
        self.assertEqual(len(order), 9)
        for v, ts in times.items():
            self.assertEqual([t for w, t in order if w == v], sorted(ts))
        # Latest decisions: c 90, b 100, a 130 -> groups [c, b] and [a]; each group merged by time.
        block = [x for x in order if x[0] != 'a']
        self.assertEqual(block, sorted(block, key=lambda x: x[1]))
        a_pos = [i for i, x in enumerate(order) if x[0] == 'a']
        self.assertEqual(a_pos, list(range(a_pos[0], a_pos[0] + 4)))
        # Prefetch threads share the chunk store and give the same result.
        threaded, _, _, _ = execute(2)
        self.assertAlmostEqual(loss, threaded, places=5)

class V2EvaluationTests(unittest.TestCase):
    def test_towers_for_follows_saved_config(self):
        bb = SimpleNamespace(vision_width=32, llm_width=32)
        with patch('event_retrieval.recurrent_memory.RecurrentQFormers.from_instructblip', return_value='v2') as v2, \
             patch('event_retrieval.recurrent_memory.EventQFormers.from_instructblip', return_value='v1') as v1:
            self.assertEqual(towers_for(dict(qformer='q.pth', history_mode='recurrent_memory', memory_grad_chunks=8,
                                             short_mode='reset'), bb), 'v2')
            self.assertEqual(v2.call_args.kwargs, dict(grad_chunks=8, short_mode='reset', vision_width=32, llm_width=32))
            self.assertEqual(towers_for(dict(qformer='q.pth', history_frames=64), bb), 'v1')
            v1.assert_called_once()

    def test_streaming_is_causal_when_time_goes_back(self):
        towers = tiny().eval()
        index = FakeIndex()
        forward = StreamingMemory(towers, 'cpu')
        for t in (10, 60, 130):
            forward.at(index, t)
        back = forward.at(index, 50)
        fresh = StreamingMemory(towers, 'cpu').at(index, 50)
        torch.testing.assert_close(back[0], fresh[0])
        self.assertEqual(back[2:4], (23, 50))
        self.assertEqual([(e['start_s'], e['end_s']) for e in back[4]], [(0, 48)])

    def test_proready_replay_uses_streaming_memory(self):
        from general_video import proready_bench as pb
        towers = tiny().eval()
        index = FakeIndex(eof=80)
        seen = []

        def actions(decoder, items, batch_size):
            seen.extend(items)
            return ['WAIT'] * len(items)
        decoder = SimpleNamespace(generate_batch=lambda items, n, force_answer: [
            dict(answer='w1', text='<ANSWER> w1', finish_reason='eos') for _ in items])
        q = dict(id='q1', video_id='v', source='s', answer_type='open', difficulty='easy', dialogue_id='d',
                 turn_index=0, question='What?', answer='w1', question_timestamp=40, evidence_start=40, evidence_end=45)
        with patch.object(pb, 'GPUFrames', lambda idx: idx), patch.object(pb, 'first_actions', actions):
            records, decisions = pb.replay_video(index, [q], None, towers, decoder, None, stride=1,
                                                 batch_size=4, max_new_tokens=8)
        self.assertEqual(decisions, 41)
        self.assertEqual(records[0]['answer_time'], 80.0)
        self.assertTrue(records[0]['forced_at_end'])
        reference = StreamingMemory(towers, 'cpu')
        for t, (visual, mask, ctx) in zip(range(40, 80), seen):
            prefix, prefix_mask, first, last, sources = reference.at(index, t)
            torch.testing.assert_close(visual, prefix[0])
            self.assertTrue(torch.equal(mask, prefix_mask[0]))
            self.assertEqual((ctx.recent_start, ctx.recent_end, ctx.events), (first, last, sources))


if __name__ == '__main__':
    unittest.main()
