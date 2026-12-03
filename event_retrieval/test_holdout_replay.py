"""Exercise the unified CLI with a deterministic decoder and an already indexed video."""
from contextlib import ExitStack
import json
from pathlib import Path
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from . import parallel_replay as replay


class HoldoutReplayTest(unittest.TestCase):
    def test_first_answer_stops_and_early_answer_only_revisits_gt(self):
        with tempfile.TemporaryDirectory() as name, ExitStack() as stack:
            root = Path(name)
            fit = root / 'fit'
            data = root / 'data' / 'holdout'
            data.mkdir(parents=True)
            fit.mkdir()
            tasks, examples = [], []
            for key, gt in [('early', 2.5), ('ontime', 2.5), ('late', 3), ('timeout', 3), ('never', None), ('false_trigger', None), ('early_gt_answer', 2.5)]:
                task = dict(task_id=key, question=key, query_time=0.5, answer_time=gt, review_horizon=4.75,
                            video_id='video', qa_type='current_observation', reference_answer='blue')
                tasks.append(task)
                for t in [0.5, 1.25] + ([] if gt is None else [gt]):
                    examples.append(dict(task_id=key, sample_id=f'{key}-{t}', video_id='video', question=key,
                                         query_time=0.5, current_time=t, ready=int(t == gt),
                                         answer='blue' if t == gt else '', video_path='video.mp4'))
            (data/'tasks.jsonl').write_text(''.join(json.dumps(t)+'\n' for t in tasks))
            (data/'video_map.json').write_text('{"video":"video.mp4"}')
            forced, natural = [], {}
            def predict(items, budget, force_answer=False):
                predictions = []
                for item in items:
                    _, _, ctx = item
                    pair = (ctx.question, ctx.current_time)
                    if force_answer:
                        self.assertIs(item, natural[pair])
                        forced.append(pair)
                    else:
                        self.assertNotIn(pair, natural)
                        natural[pair] = item
                    answer = force_answer or pair in {('early', 1), ('ontime', 2.5), ('late', 4),
                                                       ('false_trigger', 0.5), ('early_gt_answer', 1), ('early_gt_answer', 2.5)}
                    predictions.append(dict(action='ANSWER' if answer else 'WAIT', answer='blue' if answer else None,
                                            reason=None if answer else 'waiting', finish_reason='eos'))
                return predictions
            def video(rows, model, seed, output, stack, holdout):
                # Video EOF falls before the timeout question reaches GT+30.
                idx = SimpleNamespace(eof=32.75, detector=SimpleNamespace(next_second=33),
                                      frame=lambda t: (t,torch.ones(1,3)))
                return SimpleNamespace(vid='video', sessions={}, clock=replay.VideoClock(rows,32.75,holdout),
                                       index=idx)
            towers = SimpleNamespace(recent_window=30, encode_short=lambda x,mask:(x[:,0],mask[:,:1]))
            decoder = SimpleNamespace(generate_batch=predict)
            cfg = dict(data=str(data.parent))
            stack.enter_context(patch.object(replay, 'load_evaluator', return_value=(cfg,examples,None,None,towers,decoder,2)))
            stack.enter_context(patch.object(replay, 'Video', side_effect=video))
            stack.enter_context(patch.object(replay, 'QwenRelevance'))
            session = stack.enter_context(patch.object(replay, 'QuestionSession'))
            session.return_value.at.return_value=SimpleNamespace(prefix=torch.ones(1,1,3),
                                                                  mask=torch.ones(1,1,dtype=torch.bool),sources=[])
            out = root/'replay'
            stack.enter_context(patch.object(sys,'argv',['replay','--holdout','--run',str(fit),'--output',str(out),
                                                        '--device','cpu','--generation-batch-size','3']))
            replay.main()

            def rows(path):
                return [json.loads(x) for x in path.read_text().splitlines()]
            self.assertCountEqual(forced,[('early',2.5),('late',3),('timeout',3)])
            endpoints = rows(fit/'holdout_predictions.jsonl')
            skipped = {'early-1.25', 'early_gt_answer-1.25', 'false_trigger-1.25'}
            self.assertCountEqual([r['sample_id'] for r in examples if r['sample_id'] not in skipped],
                                  [r['sample_id'] for r in endpoints])
            self.assertEqual(sum(r['forced_used'] for r in endpoints),3)
            summary=json.loads((out/'summary.json').read_text())
            stream=rows(out/'stream_predictions.jsonl')
            post=rows(out/'early_gt_predictions.jsonl')
            self.assertEqual(summary['evaluated_decisions'], len(natural))
            self.assertEqual(len(stream)+len(post),len(natural))
            self.assertCountEqual([(r['task_id'],r['current_time']) for r in post],
                                  [('early',2.5),('early_gt_answer',2.5)])
            self.assertEqual(summary['early_gt_decisions'], 2)
            self.assertEqual(sorted(t for k,t in natural if k=='early'), [0.5,1,2.5])
            self.assertEqual(sorted(t for k,t in natural if k=='false_trigger'), [0.5])
            self.assertEqual(max(t for k,t in natural if k=='ontime'), 2.5)
            self.assertEqual(max(t for k,t in natural if k=='late'), 4)
            judged={r['task']['task_id']:r for r in rows(out/'judge_inputs.jsonl')}
            self.assertEqual([judged[k]['timing'] for k in ['early','ontime','late','timeout','never']],
                             ['early','on_time','late','unanswered','unanswered'])
            self.assertEqual(judged['early']['first_answer_time'],1)
            self.assertEqual(judged['early']['natural_end_s'],1)
            self.assertEqual(judged['early']['replay_end_s'],2.5)
            self.assertEqual(judged['early_gt_answer']['first_answer_time'],1)
            self.assertEqual(judged['false_trigger']['timing'],'false_trigger')
            self.assertEqual(judged['timeout']['last_decision']['current_time'],32.75)
            self.assertEqual(judged['never']['last_decision']['current_time'],4.75)
            quality=json.loads((out/'quality.json').read_text())
            self.assertEqual(quality['dense_stream']['on_time_and_matched'],1)
            self.assertEqual(quality['dense_stream']['forced_matched'],5)
            self.assertEqual(quality['annotated_endpoints']['correct_answer'],2)
            metrics = quality['annotated_endpoints']
            self.assertCountEqual(metrics['skipped_sample_ids'], skipped)
            self.assertEqual(metrics['skipped_wait_after_answer'], 3)
            self.assertEqual(metrics['annotated_wait_total'], metrics['wait_endpoints'] + 3)
