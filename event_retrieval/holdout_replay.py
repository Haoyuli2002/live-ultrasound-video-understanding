"""Derive annotated endpoints and judge records from a single causal holdout replay."""
from bisect import bisect_right
from collections import Counter, defaultdict
import json
import math

from endtoend.answer_metrics import answers_match
from endtoend.data import read_rows
from .eval_overfit import exact


class HoldoutReplay:
    def __init__(self, data, examples):
        self.tasks = {t['task_id']: t for t in read_rows(data / 'tasks.jsonl')}
        self.videos = json.loads((data / 'video_map.json').read_text())
        self.endpoints = defaultdict(list)
        self.extra_times = defaultdict(set)
        self.diagnostic = {}
        self.last_natural = {}
        self.limits = {}
        self.pending_gt = set()
        self.observed_ids = set()
        self.last_tick = {}
        self.expected = len(examples)
        self.counts = Counter()
        for key, task in self.tasks.items():
            gt = task['answer_time']
            if gt is not None:
                self.extra_times[key].add(gt)
        for row in examples:
            key, now = row['task_id'], row['current_time']
            self.endpoints[key, now].append(row)
            self.extra_times[key].add(now)
        self.extra_times = {key: sorted(values) for key, values in self.extra_times.items()}

    def cutoff(self, key, duration):
        task = self.tasks[key]
        gt = task['answer_time']
        horizon = task.get('review_horizon') if gt is None else gt + 30
        times = self.extra_times[key]
        limit = min(duration, times[-1] if horizon is None else horizon)
        if not task['query_time'] <= times[0] <= times[-1] <= limit:
            raise ValueError(f"Annotated time outside replay window for {key}")
        self.limits[key] = limit
        return limit

    def next_tick(self, key, now, action):
        gt = self.tasks[key]['answer_time']
        if key in self.pending_gt:
            if now != gt:
                raise ValueError(f'Expected isolated GT decision for {key} at {gt}, got {now}')
            self.pending_gt.remove(key)
            return None
        if action == 'ANSWER':
            if gt is not None and now < gt:
                self.pending_gt.add(key)
                return gt
            return None
        limit = self.limits[key]
        if now >= limit:
            return None
        times = self.extra_times[key]
        i = bisect_right(times, now)
        return min(math.floor(now) + 1, times[i] if i < len(times) else limit, limit)

    def at_gt(self, key, now):
        return self.tasks[key]['answer_time'] == now

    def observe(self, record, endpoint_stream):
        key, now = record['task_id'], record['current_time']
        previous = self.last_natural.get(key)
        natural = previous is None or previous['action'] != 'ANSWER'
        self.last_tick[key] = now
        if not natural and (key not in self.pending_gt or not self.at_gt(key, now)):
            raise ValueError(f'Unexpected post-answer decision for {key} at {now}')
        if natural:
            self.last_natural[key] = record
        action = record['action']
        if self.at_gt(key, now):
            self.diagnostic[key] = record['answer'] if action == 'ANSWER' else record['forced_answer']
        for row in self.endpoints.get((key, now), ()):
            sample_id = row['sample_id']
            if sample_id in self.observed_ids:
                raise ValueError(f'Duplicate endpoint {sample_id}')
            self.observed_ids.add(sample_id)
            target = '<ANSWER> ' + row['answer'] if row['ready'] else '<WAIT>'
            result = dict(**row, ground_truth=target, action=action, prediction=record['answer'] or record['reason'],
                          finish_reason=record['finish_reason'], retrieved_events=record['retrieved_events'],
                          forced_answer=self.diagnostic.get(key) if self.at_gt(key, now) else None,
                          forced_used=bool(record.get('forced_used')))
            print(json.dumps(result), file=endpoint_stream)
            self.counts['endpoints'] += 1
            label = 'answer' if row['ready'] else 'wait'
            self.counts[label + '_endpoints'] += 1
            self.counts['correct_' + label] += action.lower() == label
        return natural

    def finish(self, run, out, epoch):
        if self.pending_gt or self.last_natural.keys() != self.tasks.keys():
            raise ValueError('Incomplete holdout replay')
        skipped_ids = set()
        skipped_wait = 0
        for (key, now), rows in self.endpoints.items():
            last = self.last_natural[key]
            skipped = last['action'] == 'ANSWER' and now > last['current_time'] and not self.at_gt(key, now)
            for row in rows:
                sample_id = row['sample_id']
                if skipped == (sample_id in self.observed_ids):
                    raise ValueError(f'Unexpected endpoint coverage for {sample_id}')
                if skipped:
                    skipped_ids.add(sample_id)
                    skipped_wait += not row['ready']
        if len(self.observed_ids) + len(skipped_ids) != self.expected:
            raise ValueError('Duplicate annotated sample IDs')
        dense = Counter()
        exact_forced = exact_timed = never = correct_never = 0
        with (out / 'judge_inputs.jsonl').open('x') as stream:
            for key, task in self.tasks.items():
                last = self.last_natural[key]
                when = last['current_time'] if last['action'] == 'ANSWER' else None
                gt = task['answer_time']
                candidate = None
                matched = False
                if gt is None:
                    never += 1
                    correct_never += when is None
                    timing = 'unanswered' if when is None else 'false_trigger'
                else:
                    candidate = self.diagnostic[key]
                    gold, kind = task['reference_answer'], task['qa_type']
                    timing = ('unanswered' if when is None else 'early' if when < gt
                              else 'late' if when > gt else 'on_time')
                    matched = when is not None and answers_match(last['answer'], gold, kind)
                    dense['forced_matched'] += answers_match(candidate, gold, kind)
                    exact_forced += exact(candidate, gold)
                    exact_timed += timing == 'on_time' and exact(last['answer'], gold)
                dense[timing] += 1
                dense['first_answer_matched'] += matched
                dense['on_time_and_matched'] += timing == 'on_time' and matched
                print(json.dumps(dict(task=task, video_path=self.videos[task['video_id']], last_decision=last,
                                      first_answer_time=when, timing=timing, forced_answer_at_gt=candidate,
                                      first_answer_auto_match=matched, natural_end_s=last['current_time'],
                                      replay_end_s=self.last_tick[key], replay_cutoff_s=self.limits[key])), file=stream)
        metrics = {k: self.counts[k] for k in ('endpoints','wait_endpoints','correct_wait','answer_endpoints','correct_answer')}
        metrics.update(annotated_endpoints_total=self.expected, skipped_after_answer=len(skipped_ids),
                       skipped_sample_ids=sorted(skipped_ids), skipped_wait_after_answer=skipped_wait,
                       annotated_wait_total=metrics['wait_endpoints'] + skipped_wait,
                       epoch=epoch, split='holdout', questions=len(self.tasks), first_answer_on_time=dense['on_time'],
                       on_time_and_exact_answer=exact_timed, forced_exact_answer=exact_forced,
                       untriggered=never, correctly_untriggered=correct_never)
        (out / 'holdout_predictions.tmp').replace(run / 'holdout_predictions.jsonl')
        (run / 'holdout_metrics.json').write_text(json.dumps(metrics, indent=2) + '\n')
        quality = dict(annotated_endpoints=metrics, dense_stream=dict(questions=len(self.tasks), **dense),
                       matcher='StreamReady normalized/numeric/short-phrase automatic matching',
                       replay_protocol='stop_at_first_answer_with_early_gt_probe_v1')
        (out / 'quality.json').write_text(json.dumps(quality, indent=2) + '\n')
