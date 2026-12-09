"""Run a trained Event Retrieval checkpoint on the streaming benchmark.

Same protocol as online_baseline (one decision per integer second from query_time until the
first ANSWER or answer_time + max_late; a forced answer at answer_time when the model is silent
there; after an early ANSWER one isolated probe at answer_time). The causal event index is built
on the fly with the training-time drift segmentation (events are retrievable only after they are
confirmed); per-video indexes from the training run are reused read-only when the source video is
identical. Outputs answers_by_question.jsonl / summary.json via online_baseline.common.

    python -m event_retrieval.bench_replay --run <dir with config.json, latest.pt[, index/]> \
        --bench <data dir with tasks.jsonl, samples.jsonl, video_map.json> --output <new dir>
"""
import os

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import argparse
import json
import sys
import time
from collections import defaultdict
from contextlib import ExitStack
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from online_baseline.common import last_second, load_holdout, sha256, write_outputs  # noqa: E402
from event_retrieval.parallel_replay import Video, replay_group  # noqa: E402
from event_retrieval.train import (AnswerDecoder, EventQFormers, Qwen35Backbone,  # noqa: E402
                                   QwenRelevance, restore)


class BenchClock:
    """Per-task stop rule for VideoClock (the `holdout` hook of parallel_replay)."""

    def __init__(self, tasks, max_late):
        self.tasks = {t['task_id']: t for t in tasks}
        self.max_late = max_late
        self.limits = {}
        self.probe = set()

    def cutoff(self, key, duration):
        t = self.tasks[key]
        self.limits[key] = min(last_second(duration), t['answer_time'] + self.max_late)
        return self.limits[key]

    def next_tick(self, key, now, action):
        a = self.tasks[key]['answer_time']
        if key in self.probe:
            self.probe.remove(key)
            return None
        if action == 'ANSWER':
            if now < a:
                self.probe.add(key)
                return a
            return None
        return None if now >= self.limits[key] else int(now) + 1

    def at_gt(self, key, now):
        return self.tasks[key]['answer_time'] == now


@torch.inference_mode()
def load_model(run, device):
    cfg = json.loads((run / 'config.json').read_text())
    path = Path(cfg['model'])
    bb = Qwen35Backbone(path).to(device).eval()
    towers = EventQFormers.from_instructblip(Path(cfg['qformer']), vision_width=bb.vision_width,
                                             llm_width=bb.llm_width).to(device).eval()
    decoder = AnswerDecoder(bb)
    if 'language_adaptation' in cfg:
        from event_retrieval.evaluation_lora import attach
        attach(bb, decoder, cfg['language_adaptation'])
    else:
        bb.model.model.language_model.float()
        bb.model.get_output_embeddings().float()
    epoch = restore(run / 'latest.pt', towers, bb)
    return cfg, path, bb, towers, decoder, epoch


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True, type=Path)
    p.add_argument('--bench', required=True, type=Path)
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--model-label', default='er-v3-qwen35-4b-e1')
    p.add_argument('--videos', type=int, default=8, help='concurrent video streams')
    p.add_argument('--generation-batch-size', type=int, default=16)
    p.add_argument('--retrieval-batch-size', type=int, default=16)
    p.add_argument('--max-new-tokens', type=int, default=256)
    p.add_argument('--max-late-seconds', type=int, default=30)
    p.add_argument('--video', action='append')
    p.add_argument('--limit-tasks', type=int)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()

    run = args.run.resolve(strict=True)
    tasks, samples, video_map, overlap, meta = load_holdout(args.bench, None, args.video, args.limit_tasks)
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'index').mkdir()
    device = torch.device(args.device)
    cfg, path, bb, towers, decoder, epoch = load_model(run, device)
    scorer = QwenRelevance(bb, bf16=cfg.get('bf16', False))
    (out / 'config.json').write_text(json.dumps(dict(
        schema_version='er_benchmark_replay_v1', run=str(run), checkpoint=str((run / 'latest.pt').resolve()),
        epoch=epoch, train_config=cfg, model_label=args.model_label, code_sha256=sha256(__file__), **meta,
        decision_clock='1 s, from query_time; stop at first ANSWER or answer_time + max_late_seconds',
        forced='force_answer decode at answer_time when the natural decision is WAIT; isolated probe at '
               'answer_time after an early ANSWER',
        segmentation='training-time causal drift index (cos 0.02, 2 consecutive s, min 3 s), Top-5 retrieval',
        max_late_seconds=args.max_late_seconds, max_new_tokens=args.max_new_tokens, decoding='greedy',
        videos=args.videos, generation_batch_size=args.generation_batch_size,
        retrieval_batch_size=args.retrieval_batch_size, video_filter=args.video, limit_tasks=args.limit_tasks,
        argv=sys.argv), indent=2) + '\n')

    clock = BenchClock(tasks, args.max_late_seconds)
    by_video = defaultdict(list)
    for x in tasks:
        by_video[x['video_id']].append(dict(x, video_path=video_map[x['video_id']]))
    groups = list(by_video.values())
    recs = defaultdict(list)
    t0 = time.time()
    calls = [0]
    log = (out / 'decisions.jsonl').open('x', buffering=1)

    def emit(r):
        r = dict(r, probe=r['task_id'] in clock.probe)
        recs[r['task_id']].append(r)
        log.write(json.dumps(r, ensure_ascii=False) + '\n')
        calls[0] += 1

    durations = {}
    seed = run / 'index'
    for i in range(0, len(groups), args.videos):
        with ExitStack() as stack:
            vids = [Video(g, path, seed, out / 'index', stack, clock) for g in groups[i:i + args.videos]]
            for v in vids:
                durations[v.vid] = v.clock.duration
            replay_group(vids, bb, towers, decoder, scorer, device, cfg.get('bf16', False),
                         args.generation_batch_size, args.retrieval_batch_size, args.max_new_tokens, emit)
        print(json.dumps(dict(videos_done=min(i + args.videos, len(groups)), videos=len(groups), calls=calls[0],
                              elapsed_s=round(time.time() - t0, 1))), flush=True)
    log.close()

    traces = {}
    for x in tasks:
        rs = recs[x['task_id']]
        natural = [r for r in rs if not r['probe']]
        at_a = [r for r in rs if r['current_time'] == x['answer_time']]
        forced = None
        if at_a:
            r = at_a[-1]
            forced = r['answer'] if r['action'] == 'ANSWER' else r.get('forced_answer')
        traces[x['task_id']] = dict(
            task_id=x['task_id'], point_rule='same_second',
            decisions=[dict(t=r['current_time'], responded=r['action'] == 'ANSWER', text=r['answer'],
                            finish_reason=r['finish_reason'], raw=r['text'],
                            retrieved_events=r['retrieved_events']) for r in natural],
            immediate_answer=next((r['answer'] for r in natural
                                   if r['current_time'] == x['query_time'] and r['action'] == 'ANSWER'), None),
            forced_gt_answer=forced, pre_query_responses=0, history_start=0)
    with (out / 'traces.jsonl').open('x') as f:
        for x in tasks:
            f.write(json.dumps(traces[x['task_id']], ensure_ascii=False) + '\n')
    extra = dict(peak_gpu_memory_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2)
                 if torch.cuda.is_available() else None, elapsed_s=round(time.time() - t0, 1), calls=calls[0],
                 decision_clock='1 s decisions, causal event index')
    _, summary = write_outputs(out, tasks, samples, traces, overlap, args.model_label, durations, extra)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
