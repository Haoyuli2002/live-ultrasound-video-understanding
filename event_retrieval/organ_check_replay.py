"""Replay a trained Event Retrieval checkpoint on organ_check tasks (BENCHMARK_RULES section 8).

Each task becomes two clock entries on the same video stream:
  <id>/stream   the organ-check question, one decision per second from query_time to scope_end - 1;
                an ANSWER does not stop it (the model may report any number of findings);
  <id>/summary  the summary question at scope_end, one decision per second until the first ANSWER
                or scope_end + 3, whichever comes first. No forced answer.
The task closes at scope_end + 3; the rest of the video is not replayed for it. The model has no
access to its own earlier outputs (DecisionContext carries no answer history).

    python -m event_retrieval.organ_check_replay --run <dir with config.json, latest.pt> \
        --tasks cluster_data/benchmark_sbs/batches/organ_check_pilot_v1/organ_check.jsonl \
        --video-dir cluster_data/videos/benchmark_sbs_extra --output <new dir>

Writes decisions.jsonl (every decision) and organ_traces.jsonl (per task: stream and summary
decisions next to the findings and summary key facts, for the Claude judge).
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

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


class OrganCheckClock:
    """Stop rule for VideoClock (the `holdout` hook of parallel_replay)."""

    def __init__(self, entries):
        self.entries = {e['task_id']: e for e in entries}

    def cutoff(self, key, duration):
        e = self.entries[key]
        if e['close_time'] > duration:
            raise ValueError(f"{key}: close_time {e['close_time']} beyond video duration {duration:.2f}")
        return e['close_time']

    def next_tick(self, key, now, action):
        e = self.entries[key]
        if e['role'] == 'summary' and action == 'ANSWER':
            return None
        return None if now >= e['close_time'] else int(now) + 1

    def at_gt(self, key, now):
        return False


def clock_entries(task, video_path):
    s0, s1 = task['scope']
    base = dict(video_id=task['video_id'], video_path=str(video_path), oc_id=task['id'])
    return [dict(base, task_id=f"{task['id']}/stream", role='stream', question=task['question'],
                 query_time=s0, close_time=s1 - 1),
            dict(base, task_id=f"{task['id']}/summary", role='summary', question=task['summary']['question'],
                 query_time=s1, close_time=s1 + 3)]


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--run', required=True, type=Path)
    p.add_argument('--tasks', required=True, type=Path, help='organ_check.jsonl')
    p.add_argument('--video-dir', required=True, type=Path, help='directory with <video_id>.mp4')
    p.add_argument('--output', required=True, type=Path)
    p.add_argument('--model-label', default='er-v3-qwen35-4b-e1')
    p.add_argument('--videos', type=int, default=8, help='concurrent video streams')
    p.add_argument('--generation-batch-size', type=int, default=16)
    p.add_argument('--retrieval-batch-size', type=int, default=16)
    p.add_argument('--max-new-tokens', type=int, default=256)
    p.add_argument('--device', default='cuda')
    args = p.parse_args()

    import torch
    from online_baseline.common import sha256
    from event_retrieval.bench_replay import load_model
    from event_retrieval.parallel_replay import Video, replay_group
    from event_retrieval.train import QwenRelevance

    run = args.run.resolve(strict=True)
    tasks = [json.loads(line) for line in args.tasks.read_text().splitlines() if line.strip()]
    entries = [e for t in tasks for e in clock_entries(t, (args.video_dir / f"{t['video_id']}.mp4").resolve(strict=True))]
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    (out / 'index').mkdir()
    device = torch.device(args.device)
    cfg, path, bb, towers, decoder, epoch = load_model(run, device)
    scorer = QwenRelevance(bb, bf16=cfg.get('bf16', False))
    (out / 'config.json').write_text(json.dumps(dict(
        schema_version='er_organ_check_replay_v1', run=str(run), checkpoint=str((run / 'latest.pt').resolve()),
        epoch=epoch, model_label=args.model_label, tasks=str(args.tasks.resolve()),
        tasks_sha256=sha256(args.tasks), code_sha256=sha256(__file__),
        decision_clock='stream: 1 s from scope_start to scope_end - 1, ANSWER does not stop; '
                       'summary: 1 s from scope_end, stop at first ANSWER or scope_end + 3; no forced answer',
        max_new_tokens=args.max_new_tokens, decoding='greedy', videos=args.videos,
        generation_batch_size=args.generation_batch_size, retrieval_batch_size=args.retrieval_batch_size,
        argv=sys.argv), indent=2) + '\n')

    clock = OrganCheckClock(entries)
    by_video = defaultdict(list)
    for e in entries:
        by_video[e['video_id']].append(e)
    groups = list(by_video.values())
    recs = defaultdict(list)
    t0 = time.time()
    log = (out / 'decisions.jsonl').open('x', buffering=1)

    def emit(r):
        recs[r['task_id']].append(r)
        log.write(json.dumps(r, ensure_ascii=False) + '\n')

    for i in range(0, len(groups), args.videos):
        with ExitStack() as stack:
            vids = [Video(g, path, run / 'index', out / 'index', stack, clock) for g in groups[i:i + args.videos]]
            replay_group(vids, bb, towers, decoder, scorer, device, cfg.get('bf16', False),
                         args.generation_batch_size, args.retrieval_batch_size, args.max_new_tokens, emit)
        print(json.dumps(dict(videos_done=min(i + args.videos, len(groups)), videos=len(groups),
                              decisions=sum(map(len, recs.values())), elapsed_s=round(time.time() - t0, 1))),
              flush=True)
    log.close()

    def slim(rows):
        return [dict(t=r['current_time'], action=r['action'], text=r['answer'], raw=r['text'],
                     finish_reason=r['finish_reason']) for r in rows]

    with (out / 'organ_traces.jsonl').open('x') as f:
        for t in tasks:
            f.write(json.dumps(dict(
                id=t['id'], video_id=t['video_id'], target=t['target'], scope=t['scope'],
                question=t['question'], stream=slim(recs[f"{t['id']}/stream"]),
                findings=[dict(fid=x['fid'], t_appear=x['t_appear'], answer_window=x['answer_window'],
                               key_facts=x['key_facts']) for x in t['findings']],
                summary_question=t['summary']['question'], summary=slim(recs[f"{t['id']}/summary"]),
                summary_window=t['summary']['answer_window'], summary_key_facts=t['summary']['key_facts']),
                ensure_ascii=False) + '\n')
    print(json.dumps(dict(tasks=len(tasks), decisions=sum(map(len, recs.values())),
                          elapsed_s=round(time.time() - t0, 1))))


if __name__ == '__main__':
    main()
