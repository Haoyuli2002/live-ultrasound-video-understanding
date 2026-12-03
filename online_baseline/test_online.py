"""CPU checks for the online-baseline scheduling and scoring logic (no models).

Run: python online_baseline/test_online.py
"""
import sys
import types
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from online_baseline.common import action_at, question_rows, replay_stop, summarize  # noqa: E402
from online_baseline.dispider_run import window_plan  # noqa: E402
from online_baseline.videollm_online_run import plan_trunks, trunk_start  # noqa: E402


def task(q, a, tid='t', vid='v', group=None):
    return dict(task_id=tid, video_id=vid, question='Q', qa_type='current_observation',
                response_group=group or ('immediate' if q == a else 'delayed'), query_time=q, answer_time=a,
                reference_answer='R')


class DispiderPlan(unittest.TestCase):
    def test_query_clip_ends_at_query(self):
        plan = window_plan(100, 100, 300.0, history=480, max_late=30)
        post = [p for p in plan if p[3] == 'post']
        self.assertEqual(post[0][1], 100)
        self.assertEqual(post[0][0], 85)
        self.assertEqual([p[1] for p in post], [100, 116])  # 132 > answer_time + 30

    def test_pre_query_history_clipped(self):
        plan = window_plan(40, 40, 300.0, history=480, max_late=30)
        pre = [p for p in plan if p[3] == 'pre']
        self.assertEqual([(s, e) for s, e, _, _ in pre], [(0, 8), (9, 24)])
        for s, e, secs, _ in plan:
            self.assertEqual(len(secs), 16)
            self.assertTrue(all(s <= x <= e for x in secs))
            self.assertEqual(secs, sorted(secs))

    def test_history_budget(self):
        plan = window_plan(1000, 1000, 2000.0, history=480, max_late=30)
        self.assertGreaterEqual(plan[0][0], 520)
        ends = [e for _, e, _, _ in plan]
        self.assertEqual(ends, sorted(ends))
        starts = [s for s, _, _, _ in plan]
        self.assertTrue(all(starts[i + 1] == ends[i] + 1 for i in range(len(plan) - 1)))

    def test_eligible_decision_exists_near_video_end(self):
        plan = window_plan(10, 20, 26.0, history=480, max_late=30)  # last second 25
        post = [e for _, e, _, ph in plan if ph == 'post']
        self.assertEqual(post, [10, 25])


class VideoLLMTrunks(unittest.TestCase):
    def test_trunk_start(self):
        self.assertEqual(trunk_start(100, 360, 120), 0)
        self.assertEqual(trunk_start(360, 360, 120), 0)
        self.assertEqual(trunk_start(479, 360, 120), 0)
        self.assertEqual(trunk_start(480, 360, 120), 120)
        for q in range(0, 3000, 7):
            S = trunk_start(q, 360, 120)
            self.assertTrue(q < 360 and S == 0 or 360 <= q - S < 480)
            # stream (history + answer window <= 101 s) stays within 10 minutes = 1200 frames
            self.assertLessEqual(q - S + 101, 600)

    def test_plan_groups_sorted(self):
        ts = [task(500, 500, 'b'), task(400, 410, 'a'), task(10, 10, 'c')]
        plan = plan_trunks(ts, 360, 120)
        self.assertEqual(list(plan), [('v', 0), ('v', 120)])
        self.assertEqual([x['task_id'] for x in plan[('v', 0)]], ['c', 'a'])


class Scoring(unittest.TestCase):
    def test_same_second_rule(self):
        tr = dict(point_rule='same_second', decisions=[
            dict(t=10.0, responded=False, text=None), dict(t=10.5, responded=True, text='x'),
            dict(t=11.0, responded=False, text=None)])
        self.assertEqual(action_at(tr, 10), (True, 'x'))
        self.assertEqual(action_at(tr, 11), (False, None))
        self.assertEqual(action_at(tr, 12), (None, None))

    def test_rows_and_window_timing(self):
        x = task(100, 120)
        tr = dict(task_id='t', point_rule='next_decision', immediate_answer='imm', forced_gt_answer='f',
                  decisions=[dict(t=100.0, responded=False, text=None), dict(t=116.0, responded=False, text=None),
                             dict(t=132.0, responded=True, text='ans'), dict(t=148.0, responded=False, text=None)])
        (r,) = question_rows([x], {'t': tr}, set(), 'm', {'v': 300.0})
        self.assertEqual(r['timing'], 'late')
        self.assertEqual(r['timing_window'], 'on_time')
        self.assertEqual(r['gt_answer'], 'ans')
        self.assertEqual(r['gt_normal_action'], 'ANSWER')
        samples = [dict(task_id='t', meta=dict(current_time=110), target='<WAIT> x'),
                   dict(task_id='t', meta=dict(current_time=120), target='<ANSWER> y')]
        s = summarize([r], samples, {'t': tr}, 'm')
        self.assertEqual(s['wait_false_trigger']['n'], 0)
        self.assertEqual(s['answer_trigger']['n'], 1)
        self.assertEqual(s['timing_window']['all'], {'on_time': 1})

    def test_forced_gt_and_never(self):
        x = task(10, 10)
        tr = dict(task_id='t', point_rule='same_second', immediate_answer=None, forced_gt_answer='forced',
                  decisions=[dict(t=10.0, responded=False, text=None), dict(t=10.5, responded=False, text=None)])
        (r,) = question_rows([x], {'t': tr}, set(), 'm', {'v': 60.0})
        self.assertEqual((r['timing'], r['gt_answer_source'], r['gt_answer']), ('never', 'gt_forced', 'forced'))

    def test_replay_stop(self):
        self.assertEqual(replay_stop(dict(answer_time=50), 300.0, 30), 80)
        self.assertEqual(replay_stop(dict(answer_time=50), 60.2, 30), 60)


if __name__ == '__main__':
    unittest.main()
