"""Dispider (CVPR 2025, released checkpoint Mar2Ding/Dispider) on the GA4 holdout.

Dispider's native clock: non-overlapping 16 s clips of 16 frames (1 fps); after each clip the
Decision model scores whether to respond, and the Reaction model (Qwen2-7B) answers only on a
trigger. The question is fixed for the whole stream, so every task is its own stream:

* history: the stream starts at max(0, query_time - --history-seconds), so history_recall /
  temporal_comparison questions can see earlier frames (same history budget as VideoLLM-online);
* clips are aligned so one clip ends exactly at query_time (seconds q-15..q); decisions then fall
  at q, q+16, q+32, ... up to answer_time + --max-late-seconds (capped by the video end);
* triggers before query_time are recorded but not answered (the user has not asked yet);
* forced answers (Reaction called without a trigger) at the query clip (immediate baseline) and at
  the first decision at/after answer_time when it did not trigger (GT-point diagnostic).

Frames come from the shared 2 fps / 384 px cache (frame at each integer second). Outputs follow
offline_baseline field names; `timing_window` additionally scores on-time against the first
eligible 16 s decision, since exact-second timing is impossible for most delayed questions.
"""
import os

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import argparse
import json
import math
import sys
import time
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from online_baseline.common import (Frames, TraceStore, ensure_frame_cache, last_second, load_holdout,  # noqa: E402
                                    sha256, write_outputs, SCHEMA)

WINDOW = 16
FRAMES_PER_WINDOW = 16


def window_plan(query_time, answer_time, duration, history, max_late, window=WINDOW):
    """[(start_s, end_s, sample_seconds, phase)], end_s = decision second (inclusive)."""
    q, a = int(query_time), int(answer_time)
    L = last_second(duration)
    stop = L if max_late is None else min(L, a + int(max_late))
    hs = max(0, q - int(history))
    # Pre-query clips end at q-16, q-32, ...; the earliest one is clipped at the history start.
    pre = []
    e = q - window
    while e >= hs:
        pre.append(e)
        e -= window
    plan = [(max(x - window + 1, hs), x, 'pre') for x in sorted(pre)]
    post = []
    e = q
    while e <= stop:
        post.append(e)
        e += window
    if not post:
        post = [min(q, L)]
    if post[-1] < a:
        post.append(stop)
    for i, x in enumerate(post):
        start = x - window + 1 if i == 0 else post[i - 1] + 1
        plan.append((max(start, hs), x, 'post'))
    out = []
    for start, end, phase in plan:
        secs = np.floor(np.linspace(start, end, FRAMES_PER_WINDOW) + 0.5).astype(int).tolist()
        out.append((start, end, secs, phase))
    return out


def run_task(adapter, runtime, task, frames, args, SampledWindow):
    q, a = task['query_time'], task['answer_time']
    plan = window_plan(q, a, frames.duration, args.history_seconds, args.max_late_seconds)
    runtime.reset()
    adapter.reset()
    decisions, pre_triggers, imm, forced_gt = [], 0, None, None
    eligible = next((end for _, end, _, ph in plan if ph == 'post' and end >= a), None)
    tok = runtime.tokenizer

    def react_now():
        text = runtime.react(tuple(adapter.clips), question=adapter.question,
                             committed_trigger_positions=adapter.committed_trigger_positions)
        return text

    for start, end, secs, phase in plan:
        window = SampledWindow(start_s=float(start), end_s=float(end + 1),
                               frames=tuple(frames.at_second(s) for s in secs),
                               timestamps_s=tuple(float(s) for s in secs), complete=True)
        perception = adapter.perceive(window)
        trig = adapter.should_respond(perception, window=window, history=())
        score = adapter.decisions[-1].score
        if phase == 'pre':
            if trig:
                pre_triggers += 1
                adapter._last_decision[2] = True  # user has not asked yet: no Reaction call
            continue
        text = adapter.respond(perception, window=window, history=()) if trig else None
        rec = dict(t=float(end), responded=bool(trig and text), text=text or None, score=score)
        if trig:
            rec['finish_reason'] = 'length' if len(tok(text or '').input_ids) >= args.max_new_tokens else 'stop'
        decisions.append(rec)
        if end == q:
            imm = text if trig and text else react_now()
        if end == eligible and not rec['responded']:
            forced_gt = react_now()
    return dict(task_id=task['task_id'], point_rule='next_decision', decisions=decisions,
                immediate_answer=imm, forced_gt_answer=forced_gt, pre_query_responses=pre_triggers,
                history_start=plan[0][0], windows=len(plan))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', type=Path, required=True, help='Local snapshot of Mar2Ding/Dispider')
    p.add_argument('--dispider-repo', type=Path, required=True, help='Checkout of the official Dispider code')
    p.add_argument('--model-label', default='dispider-online')
    p.add_argument('--holdout', type=Path, required=True)
    p.add_argument('--overlap-audit', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--frame-cache', type=Path, required=True, help='2 fps / 384 px cache dir (shared)')
    p.add_argument('--history-seconds', type=int, default=480)
    p.add_argument('--max-late-seconds', type=float, default=30)
    p.add_argument('--max-new-tokens', type=int, default=256)
    p.add_argument('--decision-kv-cache', choices=('on', 'off'), default='on')
    p.add_argument('--video', action='append')
    p.add_argument('--limit-tasks', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--decode-workers', type=int, default=4)
    args = p.parse_args()

    tasks, samples, video_map, overlap, meta = load_holdout(args.holdout, args.overlap_audit, args.video,
                                                            args.limit_tasks)
    out = args.output.resolve()
    if args.resume:
        prev = json.loads((out / 'config.json').read_text())
        for k in ('history_seconds', 'max_late_seconds', 'max_new_tokens', 'decision_kv_cache'):
            if prev[k] != getattr(args, k):
                p.error(f'--resume with different {k}: {prev[k]} vs {getattr(args, k)}')
        prev.setdefault('resumes', []).append(dict(argv=sys.argv, at=time.strftime('%Y-%m-%dT%H:%M:%S'),
                                                   code_sha256=sha256(__file__)))
        (out / 'config.json').write_text(json.dumps(prev, indent=2) + '\n')
    else:
        out.mkdir(parents=True, exist_ok=False)
        cfg = dict(schema_version=SCHEMA, model=str(args.model.resolve(strict=True)), model_label=args.model_label,
                   dispider_repo=str(args.dispider_repo.resolve()), code_sha256=sha256(__file__),
                   common_sha256=sha256(Path(__file__).with_name('common.py')), **meta,
                   window_seconds=WINDOW, frames_per_window=FRAMES_PER_WINDOW, frame_rate='1 fps (integer seconds)',
                   image_size=384, history_seconds=args.history_seconds, max_late_seconds=args.max_late_seconds,
                   max_new_tokens=args.max_new_tokens, decision_kv_cache=args.decision_kv_cache,
                   decoding='greedy (released Reaction generate)', video_filter=args.video,
                   limit_tasks=args.limit_tasks, argv=sys.argv)
        (out / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')

    vids = sorted({x['video_id'] for x in tasks})
    ensure_frame_cache(video_map, vids, args.frame_cache, args.decode_workers)
    frames = {v: Frames(args.frame_cache, v) for v in vids}

    sys.path.insert(0, str(args.dispider_repo.resolve()))
    from dispider.streaming import DispiderStreamingAdapter, ReleasedPerceptionDecisionReactionBackend, SampledWindow
    import torch
    runtime = ReleasedPerceptionDecisionReactionBackend.from_pretrained(
        str(args.model.resolve()), device='cuda', device_map='auto',
        generation_kwargs={'max_new_tokens': args.max_new_tokens})
    store = TraceStore(out / 'traces.jsonl')
    todo = [x for x in tasks if x['task_id'] not in store.done]
    t0 = time.time()
    for i, x in enumerate(todo):
        adapter = DispiderStreamingAdapter(runtime, x['question'],
                                           enable_decision_kv_cache=args.decision_kv_cache == 'on')
        rec = run_task(adapter, runtime, x, frames[x['video_id']], args, SampledWindow)
        rec['elapsed_s'] = round(time.time() - t0, 1)
        store.add(rec)
        if i < 5 or i % 20 == 0:
            print(json.dumps(dict(done=len(store.done), total=len(tasks), task=x['task_id'],
                                  windows=rec['windows'], elapsed_s=rec['elapsed_s'])), flush=True)
            (out / 'progress.json').write_text(json.dumps(dict(done=len(store.done), total=len(tasks),
                                                               elapsed_s=rec['elapsed_s'])) + '\n')
    store.close()
    traces = {x['task_id']: store.done[x['task_id']] for x in tasks}
    durations = {v: f.duration for v, f in frames.items()}
    extra = dict(peak_gpu_memory_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                 elapsed_s=round(time.time() - t0, 1), decision_clock='16 s windows, decisions at q + 16k')
    _, summary = write_outputs(out, tasks, samples, traces, overlap, args.model_label, durations, extra)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
