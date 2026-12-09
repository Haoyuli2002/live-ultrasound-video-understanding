"""CPU tests for the offline VLM baseline (no model, no video)."""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from PIL import Image

from offline_baseline import run


class FakeSource:
    def __init__(self, duration, pts_offset=0.03):
        self.duration = duration
        self.offset = pts_offset

    def frames(self, seconds):
        return [(s, max(0.0, s - self.offset), Image.new('RGB', (4, 4))) for s in seconds]


class ScriptedModel:
    """Answers when the current time reaches `ready[task question]`, else WAIT."""

    def __init__(self, ready):
        self.ready, self.prompts = ready, []

    def generate(self, prompts, max_new_tokens):
        outs = []
        for content, images in prompts:
            text = content[-1]['text']
            self.prompts.append((text, len(images), [c['text'] for c in content[:-1] if c['type'] == 'text']))
            q = text.split('Question: ')[1]
            now = float(text.split('current time is ')[1].split(' s.')[0])
            if 'reply with exactly: WAIT' not in text:
                outs.append((f'forced answer for {q} at {now:g}', 'stop', 10))
            elif now >= self.ready[q]:
                outs.append((f'answer for {q} at {now:g}', 'stop', 10))
            else:
                outs.append(('WAIT', 'stop', 10))
        return outs


def task(tid, q, query, answer):
    return dict(task_id=tid, video_id='v', question=q, qa_type='event_notification',
                response_group='immediate' if query == answer else 'delayed', query_time=query,
                answer_time=answer, answer_window=[answer, answer + 3], reference_answer='ref')


def samples_for(x):
    return [dict(sample_id=f"{x['task_id']}@{t}", task_id=x['task_id'], video_id='v',
                 target='<ANSWER> ref' if t == x['answer_time'] else '<WAIT>',
                 meta=dict(current_time=t)) for t in range(x['query_time'], x['answer_time'] + 1)]


class TestSelection(unittest.TestCase):
    def test_short_prefix_keeps_everything(self):
        self.assertEqual(run.select_seconds(list(range(10)), 64, 4), list(range(10)))

    def test_budget_recent_and_unique(self):
        secs = list(range(2626))
        sel = run.select_seconds(secs, 64, 4)
        self.assertEqual(len(sel), 64)
        self.assertEqual(len(set(sel)), 64)
        self.assertEqual(sel[-4:], [2622, 2623, 2624, 2625])
        self.assertEqual(sel[0], 0)
        self.assertEqual(sel, sorted(sel))

    def test_no_banker_rounding_duplicates(self):
        for n in range(65, 400):
            sel = run.select_seconds(list(range(n)), 64, 4)
            self.assertEqual(len(set(sel)), 64, n)

    def test_observed_seconds_causal(self):
        self.assertEqual(run.observed_seconds(5, 100.0), [0, 1, 2, 3, 4, 5])
        self.assertEqual(run.observed_seconds(100.4, 100.4), list(range(0, 101)))


class TestParsing(unittest.TestCase):
    def test_wait_variants(self):
        for s in ['WAIT', ' WAIT.', '<WAIT>', '**WAIT**', 'WAIT - the event has not happened']:
            self.assertEqual(run.parse_decision(s)[0], 'WAIT', s)
        self.assertEqual(run.parse_decision('WAIT - not yet')[1], 'not yet')

    def test_answers_and_invalid(self):
        self.assertEqual(run.parse_decision('Wait, the vessel is visible now.')[0], 'ANSWER')
        self.assertEqual(run.parse_decision('The vessel appears dark.'), ('ANSWER', 'The vessel appears dark.'))
        self.assertEqual(run.parse_decision('WAITING')[0], 'ANSWER')
        self.assertEqual(run.parse_decision('   ')[0], 'INVALID')


class TestReplay(unittest.TestCase):
    def test_clock_matches_parallel_replay(self):
        self.assertEqual(list(run.replay_times(3, 6.5, 4, None)), [3, 4, 5, 6, 6.5])
        self.assertEqual(list(run.replay_times(3, 100.0, 4, 2)), [3, 4, 5, 6])

    def _run(self, tasks, ready, duration=20.0, max_late=None):
        model = ScriptedModel(ready)
        with tempfile.TemporaryDirectory() as d:
            args = SimpleNamespace(frames=64, recent=4, batch_size=3, max_new_tokens=8)
            cache = {}
            runner = run.Runner(model, args, Path(d) / 'calls.jsonl', cache)
            samples = [s for x in tasks for s in samples_for(x)]
            first, last = run.evaluate(runner, {'v': FakeSource(duration)}, tasks, samples, max_late)
            rows = run.question_rows(tasks, cache, first, last, {'v'}, 'fake', {'v': duration})
            summary = run.summarize(rows, samples, cache, args, 'fake')
            runner.close()
            logged = [json.loads(line) for line in (Path(d) / 'calls.jsonl').read_text().splitlines()]
        return rows, summary, model, logged

    def test_timing_classes_and_forced(self):
        tasks = [task('on', 'q_on', 2, 4), task('early', 'q_early', 2, 6), task('late', 'q_late', 2, 3),
                 task('never', 'q_never', 2, 5), task('imm', 'q_imm', 7, 7)]
        ready = dict(q_on=4, q_early=3, q_late=8, q_never=99, q_imm=7)
        rows, summary, model, logged = self._run(tasks, ready)
        r = {x['task_id']: x for x in rows}
        self.assertEqual({k: v['timing'] for k, v in r.items()},
                         dict(on='on_time', early='early', late='late', never='never', imm='on_time'))
        self.assertEqual(r['late']['first_answer_time'], 8)
        self.assertIsNone(r['never']['natural_answer'])
        self.assertEqual(r['never']['replay_last_observed_time'], 20.0)
        # GT point: normal answer when ANSWER there, forced otherwise.
        self.assertFalse(r['on']['forced_used'])
        self.assertTrue(r['late']['forced_used'])
        self.assertEqual(r['late']['gt_answer'], 'forced answer for q_late at 3')
        self.assertEqual(r['early']['gt_answer_source'], 'gt_normal')  # ready since 3, independent call at 6
        self.assertEqual(r['on']['immediate_answer'], 'forced answer for q_on at 2')
        self.assertTrue(all(x['overfit_overlap'] for x in rows))
        # Fixed points: early task answers at WAIT-labelled 3,4,5 -> 3 false triggers.
        self.assertEqual(summary['wait_false_trigger']['n'], 3)
        self.assertEqual(summary['answer_trigger'], dict(n=3, d=5, rate=0.6))
        # Every call is logged once and only sees frames up to its time.
        keys = [(c['task_id'], c['mode'], c['current_time']) for c in logged]
        self.assertEqual(len(keys), len(set(keys)))
        self.assertTrue(all(max(c['frame_pts']) <= c['current_time'] for c in logged))

    def test_replay_protocol(self):
        tasks = [task('on', 'q_on', 2, 4), task('early', 'q_early', 2, 6), task('late', 'q_late', 2, 3),
                 task('never', 'q_never', 2, 5)]
        ready = dict(q_on=4, q_early=3, q_late=8, q_never=99)
        model = ScriptedModel(ready)
        with tempfile.TemporaryDirectory() as d:
            args = SimpleNamespace(frames=64, recent=4, batch_size=3, max_new_tokens=8, protocol='replay')
            cache = {}
            runner = run.Runner(model, args, Path(d) / 'calls.jsonl', cache)
            first, last = run.evaluate(runner, {'v': FakeSource(20.0)}, tasks, [], 30, protocol='replay')
            rows = run.replay_rows(tasks, cache, first, last, set(), 'fake', {'v': 20.0})
            summary = run.summarize(rows, [], cache, args, 'fake')
            runner.close()
        r = {x['task_id']: x for x in rows}
        # Windows are [answer_time, answer_time + 3]: q_late answers at 8 > 6.
        self.assertEqual({k: v['timing'] for k, v in r.items()},
                         dict(on='on_time', early='early', late='late', never='never'))
        self.assertEqual(run.window_timing(7, [4, 7]), 'on_time')
        self.assertEqual(run.window_timing(8, [4, 7]), 'late')
        self.assertEqual(run.window_timing(3, [4, 7]), 'early')
        self.assertEqual(r['early']['graded_answer'], 'forced answer for q_early at 6')
        self.assertEqual(r['late']['graded_answer_source'], 'natural')
        self.assertIsNone(r['never']['graded_answer'])
        # Only replay decides + one forced call for the early task; no query_time forced calls.
        self.assertEqual({k for k in cache if k[1] == 'forced'}, {('early', 'forced', 6.0)})
        self.assertEqual(max(t for (tid, m, t) in cache if tid == 'late'), 8.0)  # stops at first answer
        self.assertEqual(summary['early_forced'], 1)

    def test_prompt_has_timestamps_and_budget(self):
        rows, _, model, _ = self._run([task('a', 'q_a', 150, 150)], dict(q_a=0), duration=200.0)
        text, n_images, labels = model.prompts[0]
        self.assertEqual(n_images, 64)
        self.assertEqual(labels[-1], '[150 s]')
        self.assertIn('asked the question below at 150 s', text)

    def test_batches_span_videos(self):
        model = ScriptedModel(dict(q_a=5, q_b=9))
        with tempfile.TemporaryDirectory() as d:
            args = SimpleNamespace(frames=64, recent=4, batch_size=8, max_new_tokens=8)
            cache = {}
            runner = run.Runner(model, args, Path(d) / 'calls.jsonl', cache)
            a, b = task('a', 'q_a', 2, 5), dict(task('b', 'q_b', 4, 9), video_id='w')
            first, _ = run.evaluate(runner, {'v': FakeSource(20.0), 'w': FakeSource(30.0)}, [a, b], [], None)
            runner.close()
            logged = [json.loads(line) for line in (Path(d) / 'calls.jsonl').read_text().splitlines()]
        self.assertEqual(first, dict(a=5, b=9))
        first_batch = [c for c in logged if c['batch_size'] == 2 and c['mode'] == 'decide']
        self.assertEqual({c['video_id'] for c in first_batch}, {'v', 'w'})
        self.assertTrue(all(c['current_time'] <= 30.0 for c in logged if c['video_id'] == 'w'))

    def test_max_late_cap(self):
        rows, _, _, _ = self._run([task('x', 'q_x', 2, 3)], dict(q_x=10), max_late=2)
        self.assertEqual(rows[0]['timing'], 'never')
        self.assertEqual(rows[0]['replay_last_observed_time'], 5)


if __name__ == '__main__':
    unittest.main()
