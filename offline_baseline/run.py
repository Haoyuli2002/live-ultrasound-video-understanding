"""Offline VLM baseline on the streaming holdout.

Each decision re-runs an offline VLM on the causal prefix [0, t] of the video:
at most --frames frames (the latest --recent seconds always included, older
seconds uniformly sampled), each labelled with its timestamp. The model decides
by prompt whether to answer or output WAIT.

--protocol replay (default): natural replay from query_time every second until the
first answer or answer_time + --max-late-seconds. Timing uses answer_window: before it = early
(one forced answer at answer_time is the answer graded), inside it (inclusive) =
on_time, after it = late (both graded as given), no answer by the cap = never.

--protocol full (older runs) adds the following, sharing one call cache:

* natural replay: from query_time every second until the first answer (or the
  video end / --max-late-seconds), mirroring event_retrieval/parallel_replay.py;
* fixed annotated decision points (samples.jsonl evaluation_times), independent;
* forced answers at answer_time when the decision there is WAIT (GT-point
  diagnostic), and at query_time (immediate-answer baseline).

Outputs use the field names of event_retrieval evaluation's answers_by_question.jsonl
so the same Judge pipeline can grade them.
"""
import os

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import argparse
import bisect
import hashlib
import json
import math
import re
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps
from tqdm import tqdm

SCHEMA = "offline_vlm_baseline_v1"
IMAGE_SIZE = 256

DECIDE_INSTRUCTION = (
    "You are watching an ultrasound video as it streams. Above are frames sampled from the start of "
    "the video up to now, each labelled with its time in seconds.\n"
    "The user asked the question below at {query_time:g} s. The current time is {current_time:g} s.\n"
    "If the frames seen so far contain enough visual evidence to answer, reply with the answer only, "
    "in one or two concise sentences. If the evidence has not appeared yet (for example, the event "
    "you are asked to report has not happened yet), reply with exactly: WAIT\n"
    "Question: {question}"
)
FORCED_INSTRUCTION = (
    "You are watching an ultrasound video as it streams. Above are frames sampled from the start of "
    "the video up to now, each labelled with its time in seconds.\n"
    "The user asked the question below at {query_time:g} s. The current time is {current_time:g} s.\n"
    "Answer the question based on the frames seen so far. Reply with the answer only, in one or two "
    "concise sentences.\n"
    "Question: {question}"
)
WAIT_RE = re.compile(r'^[\s"\'`*<\[(]*WAIT\b[\s>\])*"\'`.:!-]*')


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def sha256(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            h.update(block)
    return h.hexdigest()


def observed_seconds(t, duration):
    """Integer seconds observed by decision time t (same rule as replay.observe_until)."""
    return list(range(0, min(math.floor(t), math.ceil(duration) - 1) + 1))


def select_seconds(seconds, budget, recent):
    """Keep the latest `recent` seconds, uniformly sample the rest to fit `budget`."""
    if not 0 < recent <= budget:
        raise ValueError('Need 0 < recent <= budget')
    if len(seconds) <= budget:
        return list(seconds)
    older, keep = seconds[:-recent], seconds[-recent:]
    n = budget - recent
    if n == 0:
        return list(keep)
    # floor(x + 0.5): positions are >= 1 apart, so this never rounds two onto one index.
    idx = np.floor(np.linspace(0, len(older) - 1, n) + 0.5).astype(int)
    return [older[i] for i in idx] + list(keep)


def parse_decision(text):
    """WAIT only when the reply starts with the bare WAIT keyword; empty text is invalid."""
    body = text.strip()
    if not body:
        return 'INVALID', ''
    m = WAIT_RE.match(body)
    if m:
        return 'WAIT', body[m.end():].strip()
    return 'ANSWER', body


def replay_times(query_time, duration, answer_time, max_late):
    """Decision clock of parallel_replay.VideoClock: query_time, +1 s, ..., duration."""
    stop = duration if max_late is None else min(duration, answer_time + max_late)
    t = query_time
    while True:
        yield t
        if t >= stop:
            return
        t = min(math.floor(t) + 1, stop)


def timing(first, gt):
    return 'never' if first is None else 'early' if first < gt else 'late' if first > gt else 'on_time'


def window_timing(first, window):
    """Replay protocol: early before answer_window, on_time inside it (inclusive), late after it."""
    lo, hi = window
    return 'never' if first is None else 'early' if first < lo else 'late' if first > hi else 'on_time'


def decode_video(path, cache_path=None):
    """Decode one video to a 256x256 frame per second: latest frame with PTS <= second.

    One decord reader, sequential reader[i] (the event_retrieval replay access
    pattern). Run it in a short-lived worker process: decord's random-access
    get_batch, and reader[i] on several readers used alternately (cross-video
    batching), retain full-resolution frames (~25 MB each at 4K) and exhausted
    host RAM in jobs 5968161/5968174/5968244/5968969. A worker that exits frees
    all decoder memory. With cache_path, the result is stored as .npz.
    """
    from decord import VideoReader, cpu
    reader = VideoReader(str(path), ctx=cpu(0), num_threads=2)
    stamps = reader.get_frame_timestamp(np.arange(len(reader)))
    pts = stamps[:, 0].tolist()
    duration = float(stamps[-1, 1])
    n = len(observed_seconds(duration, duration))
    images = np.empty((n, IMAGE_SIZE, IMAGE_SIZE, 3), np.uint8)
    used = np.empty(n, np.float64)
    for s in range(n):
        i = bisect.bisect_right(pts, s) - 1
        if i < 0:
            raise ValueError(f'{path}: no observable frame at {s}s')
        rgb = reader[i]
        rgb = rgb.asnumpy() if hasattr(rgb, 'asnumpy') else np.asarray(rgb)
        images[s] = np.asarray(ImageOps.pad(Image.fromarray(rgb).convert('RGB'), (IMAGE_SIZE, IMAGE_SIZE),
                                            method=Image.Resampling.BICUBIC))
        used[s] = pts[i]
    del reader
    if cache_path is not None:
        tmp = Path(str(cache_path) + '.tmp.npz')
        np.savez(tmp, images=images, used=used, duration=np.float64(duration))
        tmp.replace(cache_path)
    return images, used, duration


def _decode_job(item):
    path, cache_path = item
    decode_video(path, cache_path)
    return str(path)


class FrameSource:
    """Pre-decoded 256x256 frames of one video, indexed by integer second."""

    def __init__(self, images, used, duration):
        self.images, self.used, self.duration = images, [float(x) for x in used], float(duration)
        self._pil = {}

    @classmethod
    def load(cls, cache_path):
        with np.load(cache_path) as z:
            return cls(z['images'], z['used'], z['duration'])

    @classmethod
    def from_video(cls, path):
        return cls(*decode_video(path))

    def frames(self, seconds):
        out = []
        for s in seconds:
            if s not in self._pil:
                self._pil[s] = Image.fromarray(self.images[s])
            out.append((s, self.used[s], self._pil[s]))
        return out


def load_sources(video_map, video_ids, cache_dir, workers):
    """Decode each video once in its own process (cached on disk), then load all frames."""
    import multiprocessing as mp
    cache_dir.mkdir(parents=True, exist_ok=True)
    paths = {v: Path(video_map[v]).resolve(strict=True) for v in video_ids}
    cache = {v: cache_dir / f'{v}.npz' for v in video_ids}
    todo = [(str(paths[v]), str(cache[v])) for v in video_ids if not cache[v].exists()]
    if todo:
        with mp.get_context('spawn').Pool(min(workers, len(todo)), maxtasksperchild=1) as pool:
            for _ in tqdm(pool.imap_unordered(_decode_job, todo), total=len(todo), desc='decode videos',
                          unit='video', dynamic_ncols=True):
                pass
    return {v: FrameSource.load(cache[v]) for v in video_ids}


_PREP = {}


def _prep_init(model_path, processor_kwargs, sources):
    """Worker start-up: CPU-only processor; `sources` is inherited through fork (no copy)."""
    import torch
    from transformers import AutoProcessor
    torch.set_num_threads(2)
    proc = AutoProcessor.from_pretrained(model_path)
    proc.tokenizer.padding_side = 'left'
    _PREP.update(proc=proc, kwargs=dict(processor_kwargs or {}), sources=sources)


def _prep_job(specs):
    """specs: [(video_id, seconds, content)] of one batch -> processor output (same call as QwenVLM.prepare)."""
    prompts = [(content, [im for _, _, im in _PREP['sources'][v].frames(secs)]) for v, secs, content in specs]
    return dict(prepare_inputs(_PREP['proc'], prompts, _PREP['kwargs']))


def make_prep_pool(workers, model_path, processor_kwargs, sources):
    """Fork the workers before CUDA is initialised: they inherit the decoded frames and only use the CPU."""
    import atexit
    import multiprocessing.process as mpp
    import shutil
    import tempfile
    import torch.multiprocessing as tmp
    # Tensors come back through Unix sockets created in multiprocessing's temp dir; a long TMPDIR
    # (run directories on scratch) exceeds the socket path limit, so use a short one.
    short = tempfile.mkdtemp(prefix='pymp-', dir='/dev/shm' if Path('/dev/shm').is_dir() else '/tmp')
    atexit.register(shutil.rmtree, short, ignore_errors=True)
    mpp.current_process()._config['tempdir'] = short
    return tmp.get_context('fork').Pool(workers, _prep_init, (str(model_path), processor_kwargs, sources))


def prepare_inputs(processor, prompts, processor_kwargs):
    texts = [processor.apply_chat_template([dict(role='user', content=c)], tokenize=False,
                                           add_generation_prompt=True, enable_thinking=False)
             for c, _ in prompts]
    return processor(text=texts, images=[imgs for _, imgs in prompts], padding=True,
                     return_tensors='pt', **processor_kwargs)


class QwenVLM:
    def __init__(self, path, device, attn=None, processor_kwargs=None):
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor
        self.torch = torch
        self.processor = AutoProcessor.from_pretrained(path)
        self.processor.tokenizer.padding_side = 'left'
        # device_map loads shards straight onto the GPU, so host RAM does not hold a full copy (9B ~ 18 GB).
        kwargs = dict(dtype=torch.bfloat16, device_map={'': device})
        if attn:
            kwargs['attn_implementation'] = attn
        self.model = AutoModelForImageTextToText.from_pretrained(path, **kwargs).eval()
        self.device = device
        # Per-model image options passed to the processor call, e.g. {"crop_to_patches": false} for
        # InternVL so each 256x256 frame is one 448 tile instead of several crops.
        self.processor_kwargs = dict(processor_kwargs or {})

    def generate(self, prompts, max_new_tokens, inputs=None):
        """prompts: list of (content list for the user turn, images); or `inputs` already prepared by a worker."""
        if inputs is None:
            inputs = prepare_inputs(self.processor, prompts, self.processor_kwargs)
        inputs = {k: v.to(self.device) for k, v in dict(inputs).items()}
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, do_sample=False, max_new_tokens=max_new_tokens)
        new = out[:, inputs['input_ids'].shape[1]:]
        eos = self.model.generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos]) | {self.processor.tokenizer.eos_token_id}
        results = []
        lengths = inputs['attention_mask'].sum(1).tolist()
        for row, n in zip(new.tolist(), lengths):
            finish = 'stop' if any(tok in eos for tok in row) else 'length'
            results.append((self.processor.tokenizer.decode(row, skip_special_tokens=True), finish, int(n)))
        return results


def build_content(frames, task, t, mode):
    content = []
    for second, _, _ in frames:
        content.append(dict(type='text', text=f'[{second} s]'))
        content.append(dict(type='image'))
    template = DECIDE_INSTRUCTION if mode == 'decide' else FORCED_INSTRUCTION
    content.append(dict(type='text', text=template.format(
        query_time=task['query_time'], current_time=t, question=task['question'])))
    return content


class Runner:
    def __init__(self, model, args, calls_path, cache):
        self.model, self.args, self.cache = model, args, cache
        self.calls = calls_path.open('a', buffering=1)
        self.progress = None
        self.pool = None  # optional process pool that prepares batches ahead of the GPU (same processor call)

    def run(self, sources, requests, desc=None):
        """requests: (task, mode, t) from any videos; computes missing ones in shared batches.

        With `desc`, shows a tqdm bar over the uncached calls (known total, so ETA is meaningful)."""
        todo, seen = [], set()
        for task, mode, t in requests:
            key = (task['task_id'], mode, float(t))
            if key not in self.cache and key not in seen:
                todo.append((key, task, mode, t))
                seen.add(key)
        # Group similar prompt lengths: fewer padded image tokens per batch.
        todo.sort(key=lambda r: min(math.floor(r[3]) + 1, self.args.frames))
        bs = self.args.batch_size
        bar = tqdm(total=len(todo), desc=desc, unit='call', mininterval=10, dynamic_ncols=True) if desc else None
        chunks = iter(todo[i:i + bs] for i in range(0, len(todo), bs))
        ahead = []

        def submit():
            chunk = next(chunks, None)
            if chunk is None:
                return
            prompts, metas, specs = [], [], []
            for key, task, mode, t in chunk:
                source = sources[task['video_id']]
                secs = select_seconds(observed_seconds(t, source.duration), self.args.frames, self.args.recent)
                if self.pool:
                    frames = [(s, source.used[s], None) for s in secs]
                    specs.append((task['video_id'], secs, build_content(frames, task, t, mode)))
                else:
                    frames = source.frames(secs)
                    prompts.append((build_content(frames, task, t, mode), [im for _, _, im in frames]))
                assert all(pts <= t for _, pts, _ in frames), 'future frame leaked'
                metas.append((key, task, mode, t, frames))
            ahead.append((chunk, prompts, metas, self.pool.apply_async(_prep_job, (specs,)) if self.pool else None))

        for _ in range(max(1, self.args.prep_ahead) if self.pool else 1):
            submit()
        while ahead:
            chunk, prompts, metas, job = ahead.pop(0)
            inputs = job.get() if job else None
            submit()
            start = time.time()
            outs = (self.model.generate(prompts, self.args.max_new_tokens, inputs=inputs) if job
                    else self.model.generate(prompts, self.args.max_new_tokens))
            spent = time.time() - start
            for (key, task, mode, t, frames), (text, finish, prompt_tokens) in zip(metas, outs):
                action, body = parse_decision(text) if mode == 'decide' else (
                    ('ANSWER', text.strip()) if text.strip() else ('INVALID', ''))
                rec = dict(schema_version=SCHEMA, task_id=task['task_id'], video_id=task['video_id'], mode=mode,
                           current_time=float(t), frame_seconds=[s for s, _, _ in frames],
                           frame_pts=[p for _, p, _ in frames], raw_output=text, action=action, body=body,
                           finish_reason=finish, prompt_tokens=prompt_tokens,
                           batch_seconds=round(spent, 3), batch_size=len(chunk))
                self.cache[key] = rec
                self.calls.write(json.dumps(rec, ensure_ascii=False) + '\n')
            if bar:
                bar.update(len(chunk))
            if self.progress:
                self.progress(dict(phase=desc or 'replay', calls_done=len(self.cache),
                                   phase_done=bar.n if bar else None, phase_total=len(todo) if bar else None))
        if bar:
            bar.close()

    def close(self):
        self.calls.close()


def evaluate(runner, sources, tasks, samples, max_late, log=None, protocol='full'):
    # 1. Natural replay: every video's clock advances together, so each round batches all
    #    still-waiting questions across videos.
    state = {x['task_id']: replay_times(x['query_time'], sources[x['video_id']].duration,
                                        x['answer_time'], max_late) for x in tasks}
    now = {tid: next(gen) for tid, gen in state.items()}
    first, last_seen = {}, {}
    by_id = {x['task_id']: x for x in tasks}
    rounds = 0
    # Replay length is unknown in advance (it depends on when the model answers), so the
    # bar counts resolved questions; its ETA is a rough guide, the later phases are exact.
    bar = tqdm(total=len(tasks), desc='1/2 replay: questions resolved' if protocol == 'replay' else '1/3 replay: questions resolved', unit='q', mininterval=10,
               dynamic_ncols=True)
    while now:
        runner.run(sources, [(by_id[tid], 'decide', t) for tid, t in now.items()])
        rounds += 1
        before = len(now)
        nxt = {}
        for tid, t in now.items():
            last_seen[tid] = t
            if runner.cache[(tid, 'decide', float(t))]['action'] == 'ANSWER':
                first[tid] = t
                continue
            t2 = next(state[tid], None)
            if t2 is not None:
                nxt[tid] = t2
        now = nxt
        bar.update(before - len(now))
        bar.set_postfix(round=rounds, waiting=len(now), calls=len(runner.cache), refresh=False)
        if log and (rounds <= 5 or rounds % 50 == 0):
            log(dict(phase='replay', round=rounds, pending=len(now), answered=len(first), calls=len(runner.cache)))
    bar.close()
    if protocol == 'replay':
        # Early answers: one forced answer at answer_time is what gets graded.
        early = [(x, 'forced', x['answer_time']) for x in tasks
                 if x['task_id'] in first and first[x['task_id']] < x['answer_time']]
        runner.run(sources, early, desc='2/2 forced answers at answer_time (early only)')
        if log:
            log(dict(phase='done', rounds=rounds, calls=len(runner.cache)))
        return first, last_seen
    # 2. Fixed annotated decision points, independent of the replay (mostly cache hits).
    runner.run(sources, [(by_id[s['task_id']], 'decide', s['meta']['current_time']) for s in samples],
               desc='2/3 fixed annotated points')
    # 3. Forced answers: GT point when the decision there is not ANSWER; immediate baseline.
    forced = [(x, 'forced', x['answer_time']) for x in tasks
              if runner.cache[(x['task_id'], 'decide', float(x['answer_time']))]['action'] != 'ANSWER']
    runner.run(sources, forced + [(x, 'forced', x['query_time']) for x in tasks], desc='3/3 forced answers')
    if log:
        log(dict(phase='done', rounds=rounds, calls=len(runner.cache)))
    return first, last_seen


def replay_rows(tasks, cache, first, last_seen, overlap, model_label, durations):
    rows = []
    for x in tasks:
        tid = x['task_id']
        f = first.get(tid)
        status = window_timing(f, x['answer_window'])
        nat = cache[(tid, 'decide', float(f))] if f is not None else None
        forced = cache[(tid, 'forced', float(x['answer_time']))] if status == 'early' else None
        graded = forced if forced else nat
        rows.append(dict(
            task_id=tid, video_id=x['video_id'], question=x['question'], qa_type=x['qa_type'],
            response_group=x['response_group'], query_time=x['query_time'], answer_time=x['answer_time'],
            answer_window=x['answer_window'], reference_answer=x['reference_answer'],
            first_answer_time=float(f) if f is not None else None,
            natural_answer=nat['body'] if nat else None,
            natural_answer_status='generated' if nat else 'missing_answer',
            timing=status, replay_last_observed_time=float(last_seen[tid]),
            video_duration=durations[x['video_id']],
            early_forced_answer=forced['body'] if forced else None,
            graded_answer=graded['body'] if graded else None,
            graded_answer_source='forced_at_answer_time' if forced else 'natural' if nat else None,
            overfit_overlap=x['video_id'] in overlap, model=model_label))
    return rows


def question_rows(tasks, cache, first, last_seen, overlap, model_label, durations):
    rows = []
    for x in tasks:
        tid = x['task_id']
        f = first.get(tid)
        nat = cache[(tid, 'decide', float(f))] if f is not None else None
        gt = cache[(tid, 'decide', float(x['answer_time']))]
        forced = gt['action'] != 'ANSWER'
        ans = cache[(tid, 'forced', float(x['answer_time']))] if forced else gt
        imm = cache[(tid, 'forced', float(x['query_time']))]
        rows.append(dict(
            task_id=tid, video_id=x['video_id'], question=x['question'], qa_type=x['qa_type'],
            response_group=x['response_group'], query_time=x['query_time'], answer_time=x['answer_time'],
            reference_answer=x['reference_answer'],
            first_answer_time=float(f) if f is not None else None,
            natural_answer=nat['body'] if nat else None,
            natural_answer_status='generated' if nat else 'missing_answer',
            timing=timing(f, x['answer_time']), replay_last_observed_time=float(last_seen[tid]),
            video_duration=durations[x['video_id']],
            gt_normal_action=gt['action'], gt_answer=ans['body'], forced_used=forced,
            gt_answer_source='gt_forced' if forced else 'gt_normal',
            immediate_answer=imm['body'], overfit_overlap=x['video_id'] in overlap, model=model_label))
    return rows


def summarize(rows, samples, cache, args, model_label):
    def rate(n, d):
        return dict(n=n, d=d, rate=n / d if d else None)
    if getattr(args, 'protocol', 'full') == 'replay':
        return dict(schema_version=SCHEMA, model=model_label, protocol='replay', questions=len(rows),
                    timing={g: dict(Counter(r['timing'] for r in rows if g == 'all' or r['response_group'] == g))
                            for g in ('all', 'immediate', 'delayed')},
                    on_time=rate(sum(r['timing'] == 'on_time' for r in rows), len(rows)),
                    early_forced=sum(r['early_forced_answer'] is not None for r in rows),
                    model_calls=len(cache),
                    truncated_outputs=sum(c['finish_reason'] == 'length' for c in cache.values()),
                    note='Semantic scores come from the separate Judge; this file holds timing/action only.')
    pts = Counter()
    for s in samples:
        a = cache[(s['task_id'], 'decide', float(s['meta']['current_time']))]['action']
        gold = 'ANSWER' if s['target'].startswith('<ANSWER>') else 'WAIT'
        pts[(gold, a)] += 1
    wait_d = sum(v for (g, _), v in pts.items() if g == 'WAIT')
    ans_d = sum(v for (g, _), v in pts.items() if g == 'ANSWER')
    out = dict(schema_version=SCHEMA, model=model_label, questions=len(rows),
               timing={g: dict(Counter(r['timing'] for r in rows if g == 'all' or r['response_group'] == g))
                       for g in ('all', 'immediate', 'delayed')},
               on_time=rate(sum(r['timing'] == 'on_time' for r in rows), len(rows)),
               wait_false_trigger=rate(pts[('WAIT', 'ANSWER')], wait_d),
               answer_trigger=rate(pts[('ANSWER', 'ANSWER')], ans_d),
               invalid_at_points=sum(v for (_, a), v in pts.items() if a == 'INVALID'),
               confusion={f'{g}->{a}': v for (g, a), v in sorted(pts.items())},
               forced_used=sum(r['forced_used'] for r in rows),
               model_calls=len(cache),
               truncated_outputs=sum(c['finish_reason'] == 'length' for c in cache.values()),
               note='Semantic scores come from the separate Judge; this file holds timing/action only.')
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', type=Path, required=True, help='Local HF snapshot (e.g. Qwen3.5-2B)')
    p.add_argument('--model-label', required=True)
    p.add_argument('--holdout', type=Path, required=True, help='Directory with tasks/samples/video_map')
    p.add_argument('--overlap-audit', type=Path, help='overlap_audit.json with overfit-overlap videos')
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--resume', action='store_true', help='Reuse calls.jsonl in an existing output dir')
    p.add_argument('--frames', type=int, default=64)
    p.add_argument('--recent', type=int, default=4)
    p.add_argument('--max-new-tokens', type=int, default=96)
    p.add_argument('--sliding-window', action='store_true',
                   help='1 fps sliding window: show only the latest --frames seconds (sets --recent = --frames) '
                        'and describe the frames that way in the prompt')
    p.add_argument('--batch-size', type=int, default=8)
    p.add_argument('--max-late-seconds', type=float, default=None,
                   help='Stop replay this long after answer_time (default: video end, as in our replay)')
    p.add_argument('--protocol', choices=('replay', 'full'), default='replay',
                   help='replay: one natural replay + forced answer at answer_time for early answers; '
                        'full: also fixed annotated points and forced answers at query_time')
    p.add_argument('--video', action='append', help='Restrict to these video IDs (smoke tests)')
    p.add_argument('--limit-tasks', type=int, help='First N tasks per video (smoke tests)')
    p.add_argument('--device', default='cuda')
    p.add_argument('--attn', default=None, help='attn_implementation, e.g. sdpa')
    p.add_argument('--processor-kwargs', type=json.loads, default={},
                   help='JSON dict passed to the processor call, e.g. \'{"crop_to_patches": false}\' for InternVL')
    p.add_argument('--frame-cache', type=Path, help='Decoded-frame cache dir (default: <output>/../frame_cache)')
    p.add_argument('--decode-workers', type=int, default=4)
    p.add_argument('--prep-workers', type=int, default=0,
                   help='Processes that run the processor for upcoming batches while the GPU generates '
                        '(0 = in the main process, as before). Same inputs, only computed earlier.')
    p.add_argument('--prep-ahead', type=int, default=4, help='Batches prepared ahead (each holds its pixel tensors)')
    args = p.parse_args()
    if args.sliding_window:
        # Only the latest `frames` seconds (1 fps) are shown; say so instead of "from the start of the video".
        global DECIDE_INSTRUCTION, FORCED_INSTRUCTION
        args.recent = args.frames
        old = 'Above are frames sampled from the start of the video up to now, each labelled with its time in seconds.'
        new = (f'Above are the most recent frames of the video, one per second (at most the last {args.frames} '
               'seconds), each labelled with its time in seconds.')
        assert old in DECIDE_INSTRUCTION and old in FORCED_INSTRUCTION
        DECIDE_INSTRUCTION, FORCED_INSTRUCTION = DECIDE_INSTRUCTION.replace(old, new), FORCED_INSTRUCTION.replace(old, new)

    holdout = args.holdout.resolve(strict=True)
    tasks = read_jsonl(holdout / 'tasks.jsonl')
    samples = read_jsonl(holdout / 'samples.jsonl')
    video_map = json.loads((holdout / 'video_map.json').read_text())
    if args.video:
        tasks = [x for x in tasks if x['video_id'] in set(args.video)]
    by_video = defaultdict(list)
    for x in tasks:
        by_video[x['video_id']].append(x)
    if args.limit_tasks:
        by_video = {v: xs[:args.limit_tasks] for v, xs in by_video.items()}
    keep = {x['task_id'] for xs in by_video.values() for x in xs}
    samples = [s for s in samples if s['task_id'] in keep]
    overlap = set(json.loads(args.overlap_audit.read_text())['videos']) if args.overlap_audit else set()

    out = args.output.resolve()
    calls_path = out / 'calls.jsonl'
    cache = {}
    if args.resume:
        if not out.is_dir():
            p.error(f'--resume needs existing {out}')
        prev = json.loads((out / 'config.json').read_text())
        for k in ('frames', 'recent', 'max_new_tokens', 'model'):
            mine = str(getattr(args, k).resolve()) if k == 'model' else getattr(args, k)
            if prev[k] != mine:
                p.error(f'--resume with different {k}: {prev[k]} vs {mine}')
        if calls_path.exists():
            for rec in read_jsonl(calls_path):
                cache[(rec['task_id'], rec['mode'], rec['current_time'])] = rec
        # Settings that may change on resume (replay cap, batch size) are recorded, not rejected.
        prev.setdefault('resumes', []).append(dict(argv=sys.argv, cached_calls=len(cache),
                                                   max_late_seconds=args.max_late_seconds,
                                                   batch_size=args.batch_size, code_sha256=sha256(__file__),
                                                   at=time.strftime('%Y-%m-%dT%H:%M:%S')))
        prev['max_late_seconds'] = args.max_late_seconds
        prev['protocol'] = args.protocol
        (out / 'config.json').write_text(json.dumps(prev, indent=2, ensure_ascii=False) + '\n')
    else:
        out.mkdir(parents=True, exist_ok=False)
        cfg = dict(schema_version=SCHEMA, model=str(args.model.resolve(strict=True)), model_label=args.model_label,
                   holdout=str(holdout), tasks_sha256=sha256(holdout / 'tasks.jsonl'),
                   samples_sha256=sha256(holdout / 'samples.jsonl'), code_sha256=sha256(__file__),
                   frames=args.frames, recent=args.recent, image_size=IMAGE_SIZE, processor_kwargs=args.processor_kwargs,
                   frame_rule='integer seconds 0..floor(t); latest frame with PTS <= second; '
                              'latest `recent` seconds kept, older uniformly sampled; aspect-preserving pad',
                   sliding_window=args.sliding_window, max_new_tokens=args.max_new_tokens, decoding='greedy', batch_size=args.batch_size,
                   max_late_seconds=args.max_late_seconds, protocol=args.protocol, decide_instruction=DECIDE_INSTRUCTION,
                   forced_instruction=FORCED_INSTRUCTION, video_filter=args.video, limit_tasks=args.limit_tasks,
                   argv=sys.argv)
        (out / 'config.json').write_text(json.dumps(cfg, indent=2, ensure_ascii=False) + '\n')

    frame_cache = (args.frame_cache or out.parent / 'frame_cache').resolve()
    sources = load_sources(video_map, sorted(by_video), frame_cache, args.decode_workers)
    pool = make_prep_pool(args.prep_workers, args.model, args.processor_kwargs, sources) if args.prep_workers else None
    model = QwenVLM(args.model, args.device, args.attn, args.processor_kwargs)
    runner = Runner(model, args, calls_path, cache)
    runner.pool = pool
    progress_path, t0 = out / 'progress.json', time.time()

    def progress(rec):
        rec = dict(rec, elapsed_s=round(time.time() - t0, 1), updated=time.strftime('%Y-%m-%dT%H:%M:%S'))
        tmp = progress_path.with_suffix('.tmp')
        tmp.write_text(json.dumps(rec) + '\n')
        tmp.replace(progress_path)
    runner.progress = progress
    durations = {v: s.duration for v, s in sources.items()}
    all_tasks = [x for v in sorted(by_video) for x in by_video[v]]
    start = time.time()

    def log(rec):
        print(json.dumps(dict(rec, elapsed_s=round(time.time() - start, 1))), flush=True)
    first, last_seen = evaluate(runner, sources, all_tasks, samples, args.max_late_seconds, log, args.protocol)
    rows = (replay_rows if args.protocol == 'replay' else question_rows)(all_tasks, cache, first, last_seen, overlap, args.model_label, durations)
    with (out / 'answers_by_question.jsonl').open('w') as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    runner.close()
    summary = summarize(rows, samples, cache, args, args.model_label)
    import torch
    if torch.cuda.is_available():
        summary['peak_gpu_memory_gib'] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    summary['elapsed_s'] = round(time.time() - start, 1)
    (out / 'summary.json').write_text(json.dumps(summary, indent=2) + '\n')
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
