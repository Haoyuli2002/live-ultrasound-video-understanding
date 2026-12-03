"""Shared pieces of the online (streaming-native) baselines on the GA4 holdout.

Online models run their own streaming loop; this module only provides:

* holdout loading (tasks / samples / video_map / overlap audit), same files as offline_baseline;
* a decoded-frame cache at 2 fps, 384x384 aspect-preserving pad (VideoLLM-online's native input;
  Dispider takes every second frame, i.e. 1 fps);
* per-task traces -> answers_by_question.jsonl + summary.json with the field names of
  offline_baseline/run.py, so the same Judge and dashboard code read them.

A trace is one task's natural stream after the question: a list of decisions
{t, responded, text, finish_reason}, plus forced answers. How an annotated time t maps to a
decision depends on the model's decision clock (`point_rule`):

* 'same_second' (VideoLLM-online, a decision after every 0.5 s frame): responded at t if any
  decision with floor(time) == t responded;
* 'next_decision' (Dispider, one decision per 16 s window): the first decision at or after t.
"""
import bisect
import hashlib
import json
import math
from collections import Counter
from pathlib import Path

import numpy as np

SCHEMA = 'online_vlm_baseline_v1'
FPS = 2
IMAGE_SIZE = 384


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def timing(first, gt):
    return 'never' if first is None else 'early' if first < gt else 'late' if first > gt else 'on_time'


def last_second(duration):
    """Last integer second with an observable frame (offline_baseline.observed_seconds rule)."""
    return math.ceil(duration) - 1


def replay_stop(task, duration, max_late):
    """Last decision second of a task's natural stream: answer_time + max_late, capped by the video."""
    stop = last_second(duration)
    return stop if max_late is None else min(stop, task['answer_time'] + max_late)


# ---------------------------------------------------------------- holdout

def load_holdout(holdout, overlap_audit=None, videos=None, limit_tasks=None):
    holdout = Path(holdout).resolve(strict=True)
    tasks = read_jsonl(holdout / 'tasks.jsonl')
    samples = read_jsonl(holdout / 'samples.jsonl')
    video_map = json.loads((holdout / 'video_map.json').read_text())
    if videos:
        tasks = [x for x in tasks if x['video_id'] in set(videos)]
    if limit_tasks:
        seen = Counter()
        kept = []
        for x in tasks:
            seen[x['video_id']] += 1
            if seen[x['video_id']] <= limit_tasks:
                kept.append(x)
        tasks = kept
    keep = {x['task_id'] for x in tasks}
    samples = [s for s in samples if s['task_id'] in keep]
    overlap = set(json.loads(Path(overlap_audit).read_text())['videos']) if overlap_audit else set()
    meta = dict(holdout=str(holdout), tasks_sha256=sha256(holdout / 'tasks.jsonl'),
                samples_sha256=sha256(holdout / 'samples.jsonl'))
    return tasks, samples, video_map, overlap, meta


# ---------------------------------------------------------------- frames

def decode_video(path, out_dir, video_id, fps=FPS, size=IMAGE_SIZE):
    """Frame i is the latest decoded frame with PTS <= i / fps, padded to size x size (uint8 RGB).

    Written as <id>.npy (memory-mappable) + <id>.json. Run in a short-lived spawn worker:
    decord retains full-resolution frames and exhausted host RAM in earlier offline runs.
    """
    from decord import VideoReader, cpu
    from PIL import Image, ImageOps
    reader = VideoReader(str(path), ctx=cpu(0), num_threads=2)
    stamps = reader.get_frame_timestamp(np.arange(len(reader)))
    pts = stamps[:, 0].tolist()
    duration = float(stamps[-1, 1])
    n = (last_second(duration) + 1) * fps
    out_dir = Path(out_dir)
    tmp = out_dir / f'{video_id}.tmp.npy'
    images = np.lib.format.open_memmap(tmp, mode='w+', dtype=np.uint8, shape=(n, size, size, 3))
    used = []
    for k in range(n):
        i = bisect.bisect_right(pts, k / fps) - 1
        if i < 0:
            raise ValueError(f'{path}: no observable frame at {k / fps}s')
        rgb = reader[i]
        rgb = rgb.asnumpy() if hasattr(rgb, 'asnumpy') else np.asarray(rgb)
        images[k] = np.asarray(ImageOps.pad(Image.fromarray(rgb).convert('RGB'), (size, size),
                                            method=Image.Resampling.BICUBIC))
        used.append(pts[i])
    images.flush()
    del images, reader
    tmp.replace(out_dir / f'{video_id}.npy')
    (out_dir / f'{video_id}.json').write_text(json.dumps(dict(
        video_id=video_id, source=str(path), fps=fps, size=size, duration=duration, frames=n,
        used_pts=used, rule='frame k = latest frame with PTS <= k/fps; aspect-preserving pad')))
    return video_id


def _decode_job(item):
    return decode_video(*item)


def ensure_frame_cache(video_map, video_ids, cache_dir, workers=4):
    import multiprocessing as mp
    from tqdm import tqdm
    cache_dir = Path(cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    todo = [(str(Path(video_map[v]).resolve(strict=True)), str(cache_dir), v) for v in video_ids
            if not (cache_dir / f'{v}.json').exists()]
    if todo:
        with mp.get_context('spawn').Pool(min(workers, len(todo)), maxtasksperchild=1) as pool:
            for _ in tqdm(pool.imap_unordered(_decode_job, todo), total=len(todo), desc='decode 2fps/384',
                          unit='video', dynamic_ncols=True):
                pass


class Frames:
    """Memory-mapped 2 fps frames of one video. frame(k) is at time k / fps seconds."""

    def __init__(self, cache_dir, video_id):
        meta = json.loads((Path(cache_dir) / f'{video_id}.json').read_text())
        self.fps, self.duration, self.n = meta['fps'], float(meta['duration']), meta['frames']
        self.images = np.load(Path(cache_dir) / f'{video_id}.npy', mmap_mode='r')
        assert self.images.shape[0] == self.n

    def at_second(self, s):
        """Frame at integer second s (clamped into the video)."""
        return self.images[min(max(int(s), 0), self.n // self.fps - 1) * self.fps]


# ---------------------------------------------------------------- traces -> outputs

def action_at(trace, t):
    """(responded, text) of the decision that covers annotated second t."""
    ds = trace['decisions']
    if trace['point_rule'] == 'same_second':
        hit = [d for d in ds if math.floor(d['t']) == t]
        for d in hit:
            if d['responded']:
                return True, d['text']
        return (False, None) if hit else (None, None)
    if trace['point_rule'] == 'next_decision':
        for d in ds:
            if d['t'] >= t:
                return d['responded'], d['text'] if d['responded'] else None
        return None, None
    raise ValueError(trace['point_rule'])


def first_response(trace, query_time):
    for d in trace['decisions']:
        if d['t'] >= query_time and d['responded']:
            return d
    return None


def next_decision_time(trace, t):
    for d in trace['decisions']:
        if d['t'] >= t:
            return d['t']
    return None


def question_rows(tasks, traces, overlap, model_label, durations):
    rows = []
    for x in tasks:
        tr = traces[x['task_id']]
        f = first_response(tr, x['query_time'])
        first_t = math.floor(f['t']) if f else None
        gt_resp, gt_text = action_at(tr, x['answer_time'])
        forced = not gt_resp
        gt_answer = tr.get('forced_gt_answer') if forced else gt_text
        row = dict(
            task_id=x['task_id'], video_id=x['video_id'], question=x['question'], qa_type=x['qa_type'],
            response_group=x['response_group'], query_time=x['query_time'], answer_time=x['answer_time'],
            reference_answer=x['reference_answer'],
            first_answer_time=float(first_t) if f else None,
            first_answer_time_exact=f['t'] if f else None,
            natural_answer=f['text'] if f else None,
            natural_answer_status='generated' if f else 'missing_answer',
            timing=timing(first_t, x['answer_time']),
            replay_last_observed_time=float(tr['decisions'][-1]['t']) if tr['decisions'] else None,
            video_duration=durations[x['video_id']],
            gt_normal_action='ANSWER' if gt_resp else 'WAIT', gt_answer=gt_answer, forced_used=forced,
            gt_answer_source='gt_forced' if forced else 'gt_normal',
            immediate_answer=tr.get('immediate_answer'),
            responses_after_query=sum(d['responded'] for d in tr['decisions'] if d['t'] >= x['query_time']),
            pre_query_responses=tr.get('pre_query_responses', 0),
            history_start=tr.get('history_start'),
            overfit_overlap=x['video_id'] in overlap, model=model_label)
        if tr['point_rule'] == 'next_decision':
            # Coarse decision clock: "on time" = first trigger at the first decision at/after answer_time.
            eligible = next_decision_time(tr, x['answer_time'])
            row['timing_window'] = ('never' if f is None else 'early' if f['t'] < eligible
                                    else 'late' if f['t'] > eligible else 'on_time')
            row['eligible_decision_time'] = eligible
        rows.append(row)
    return rows


def summarize(rows, samples, traces, model_label, extra=None):
    def rate(n, d):
        return dict(n=n, d=d, rate=n / d if d else None)
    pts = Counter()
    for s in samples:
        responded, _ = action_at(traces[s['task_id']], s['meta']['current_time'])
        a = 'INVALID' if responded is None else 'ANSWER' if responded else 'WAIT'
        gold = 'ANSWER' if s['target'].startswith('<ANSWER>') else 'WAIT'
        pts[(gold, a)] += 1
    wait_d = sum(v for (g, _), v in pts.items() if g == 'WAIT')
    ans_d = sum(v for (g, _), v in pts.items() if g == 'ANSWER')
    groups = ('all', 'immediate', 'delayed')
    out = dict(schema_version=SCHEMA, model=model_label, questions=len(rows),
               timing={g: dict(Counter(r['timing'] for r in rows if g == 'all' or r['response_group'] == g))
                       for g in groups},
               on_time=rate(sum(r['timing'] == 'on_time' for r in rows), len(rows)),
               wait_false_trigger=rate(pts[('WAIT', 'ANSWER')], wait_d),
               answer_trigger=rate(pts[('ANSWER', 'ANSWER')], ans_d),
               invalid_at_points=sum(v for (_, a), v in pts.items() if a == 'INVALID'),
               confusion={f'{g}->{a}': v for (g, a), v in sorted(pts.items())},
               forced_used=sum(r['forced_used'] for r in rows),
               responses=sum(sum(d['responded'] for d in t['decisions']) for t in traces.values()),
               truncated_outputs=sum(d.get('finish_reason') == 'length' for t in traces.values()
                                     for d in t['decisions'] if d['responded']),
               note='Semantic scores come from the separate Judge; this file holds timing/action only.')
    if any('timing_window' in r for r in rows):
        out['timing_window'] = {g: dict(Counter(r['timing_window'] for r in rows
                                                if g == 'all' or r['response_group'] == g)) for g in groups}
    out.update(extra or {})
    return out


def write_outputs(out, tasks, samples, traces, overlap, model_label, durations, extra=None):
    out = Path(out)
    rows = question_rows(tasks, traces, overlap, model_label, durations)
    with (out / 'answers_by_question.jsonl').open('w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    summary = summarize(rows, samples, traces, model_label, extra)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    return rows, summary


class TraceStore:
    """Append-only traces.jsonl; a completed task is never re-run on --resume."""

    def __init__(self, path):
        self.path = Path(path)
        self.done = {}
        if self.path.exists():
            for rec in read_jsonl(self.path):
                self.done[rec['task_id']] = rec
        self.f = self.path.open('a')

    def add(self, rec):
        self.done[rec['task_id']] = rec
        self.f.write(json.dumps(rec, ensure_ascii=False) + '\n')
        self.f.flush()

    def close(self):
        self.f.close()
