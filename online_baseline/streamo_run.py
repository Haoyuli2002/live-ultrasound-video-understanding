"""Streamo-3B (CVPR 2026, "Streaming Video Instruction Tuning", JiaerX/Streamo_3B) on the benchmark.

Native loop (official inference.py): the stream is a multi-turn chat, one round per second.
Round r is a user turn "<rs-(r+1)s>\n<image>" (frame at second r, 1 fps) and the model replies
with one state token: </Silence>, </Standby>, or "</Response> answer". The question is attached
to the user turn of round query_time; rounds before it are filled with "</Silence>" without
calling the model (as in inference.py). The system prompt is the official SYSTEM text;
MIN_PIXELS=3136 / MAX_PIXELS=100352 as in inference.py and train.sh; greedy decoding.

Per task:
* history: the stream starts at max(0, query_time - --history-seconds); no sliding window
  is needed because a task never exceeds history + (answer_time - query_time) + max_late frames;
* natural decisions from query_time until the first response at/after answer_time, or
  answer_time + --max-late-seconds (capped by the video end);
* forced GT-point answer: if the model did not respond in the round of answer_time, the same
  context is re-run with the assistant turn prefilled with "</Response>" (not added to history).

Frames come from the shared 2 fps / 384 px cache (frame at each integer second). Decisions are
at integer seconds (point_rule 'same_second'). Tasks are interleaved in batches so vLLM can run
several streams at once; each stream keeps its own context, and prefix caching reuses the
unchanged prefix between rounds.
"""
import os

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from online_baseline.common import (Frames, TraceStore, ensure_frame_cache, load_holdout,  # noqa: E402
                                    replay_stop, sha256, write_outputs, SCHEMA)

SYSTEM = '\nYou are a helpful assistant specializing in streaming video analysis. \nYou will receive input frame by frame, each labeled with absolute time intervals \nin the exact format <Xs-Ys> (e.g., <0s-1s>). Follow these rules precisely:\n\n1. Use </Silence> when:\n   - No relevant event has started, OR\n   - The current input is irrelevant to the given question.  \n\n2. Use </Standby> when:\n   - An event is in progress but has not yet completed, OR\n   - The current input is relevant but the question cannot yet be answered.  \n\n3. Use </Response> only when:\n   - An event has fully concluded, OR\n   - The available information is sufficient to fully answer the question.\n   Provide a complete description at this point.  \n\nDo not provide partial answers or speculate beyond the given information.  \nWhenever you deliver an answer, begin with </Response>.\n'  # verbatim from maifoundations/Streamo inference.py
IMG = '<|vision_start|><|image_pad|><|vision_end|>'
RESP, SIL, STB = '</Response>', '</Silence>', '</Standby>'
MIN_PIXELS, MAX_PIXELS = 3136, 100352


def parse(text):
    """(state, answer) from a raw reply (special tokens kept)."""
    t = (text or '').replace('<|im_end|>', '').strip()
    if t.startswith(RESP):
        return 'response', t[len(RESP):].strip()
    if t.startswith(STB):
        return 'standby', None
    if t.startswith(SIL):
        return 'silence', None
    return 'invalid', None


class Stream:
    def __init__(self, task, frames, history, max_late):
        self.task, self.frames = task, frames
        q, a = int(task['query_time']), int(task['answer_time'])
        self.q, self.a = q, a
        self.start = max(0, q - int(history))
        self.stop = max(replay_stop(dict(task, answer_time=a), frames.duration, max_late), q)
        # turns: list of (user_text, assistant_text); one per second from start
        self.turns = [(self.user(r), SIL) for r in range(self.start, q)]
        self.r = q
        self.decisions, self.forced_gt, self.need_forced, self.first = [], None, False, None
        self.done = False

    def user(self, r):
        tag = f'<{r}s-{r + 1}s>\n{IMG}'
        return f"{self.task['question']}\n{tag}" if r == self.q else tag

    def prompt(self, forced=False):
        r = self.r
        parts = [f'<|im_start|>system\n{SYSTEM}<|im_end|>\n']
        for u, a in self.turns:
            parts.append(f'<|im_start|>user\n{u}<|im_end|>\n<|im_start|>assistant\n{a}<|im_end|>\n')
        parts.append(f'<|im_start|>user\n{self.user(r)}<|im_end|>\n<|im_start|>assistant\n')
        if forced:
            parts.append(RESP)
        from PIL import Image
        imgs = [Image.fromarray(self.frames.at_second(s)) for s in range(self.start, r + 1)]
        return dict(prompt=''.join(parts), multi_modal_data=dict(image=imgs))

    def step(self, text, finish):
        """Record the natural decision of round self.r and advance."""
        state, ans = parse(text)
        responded = state == 'response' and bool(ans)
        rec = dict(t=float(self.r), state=state, responded=responded, text=ans if responded else None,
                   raw=text, finish_reason=finish)
        self.decisions.append(rec)
        if responded and self.first is None:
            self.first = self.r
        if self.r == self.a and not responded:
            self.need_forced = True
        if self.need_forced:
            return  # forced call sees the same context as this round; turn appended afterwards
        self._append(text)
        if (self.first is not None and self.r >= self.a) or self.r >= self.stop:
            self.done = True
            return
        self.r += 1

    def _append(self, text):
        self.turns.append((self.user(self.r), (text or '').replace('<|im_end|>', '').strip() or SIL))

    def take_forced(self, text):
        state, ans = parse(RESP + (text or ''))
        self.forced_gt = ans or ''
        self.need_forced = False
        self._append(self.decisions[-1]['raw'])  # the natural reply of this round stays in history
        if (self.first is not None and self.r >= self.a) or self.r >= self.stop:
            self.done = True
        else:
            self.r += 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--model-label', default='streamo-3b')
    p.add_argument('--holdout', type=Path, required=True)
    p.add_argument('--overlap-audit', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--frame-cache', type=Path, required=True)
    p.add_argument('--history-seconds', type=int, default=120)
    p.add_argument('--max-late-seconds', type=float, default=30)
    p.add_argument('--max-new-tokens', type=int, default=256)
    p.add_argument('--streams', type=int, default=8, help='tasks advanced together per generate call')
    p.add_argument('--max-model-len', type=int, default=36864)
    p.add_argument('--gpu-memory-utilization', type=float, default=0.85)
    p.add_argument('--video', action='append')
    p.add_argument('--limit-tasks', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--decode-workers', type=int, default=4)
    args = p.parse_args()

    tasks, samples, video_map, overlap, meta = load_holdout(args.holdout, args.overlap_audit, args.video,
                                                            args.limit_tasks)
    out = args.output.resolve()
    keys = ('history_seconds', 'max_late_seconds', 'max_new_tokens')
    if args.resume:
        prev = json.loads((out / 'config.json').read_text())
        for k in keys:
            if prev[k] != getattr(args, k):
                p.error(f'--resume with different {k}: {prev[k]} vs {getattr(args, k)}')
        prev.setdefault('resumes', []).append(dict(argv=sys.argv, at=time.strftime('%Y-%m-%dT%H:%M:%S'),
                                                   code_sha256=sha256(__file__)))
        (out / 'config.json').write_text(json.dumps(prev, indent=2) + '\n')
    else:
        out.mkdir(parents=True, exist_ok=False)
        cfg = dict(schema_version=SCHEMA, model=str(args.model.resolve(strict=True)), model_label=args.model_label,
                   code_sha256=sha256(__file__), common_sha256=sha256(Path(__file__).with_name('common.py')), **meta,
                   frame_rate='1 fps (integer seconds), one round per second', min_pixels=MIN_PIXELS,
                   max_pixels=MAX_PIXELS, frame_source='shared 2 fps / 384 px padded cache',
                   history_seconds=args.history_seconds, max_late_seconds=args.max_late_seconds,
                   max_new_tokens=args.max_new_tokens, decoding='greedy (vLLM, temperature 0)',
                   forced='assistant turn prefilled with </Response> at answer_time when silent',
                   system_prompt='official inference.py SYSTEM', streams=args.streams,
                   video_filter=args.video, limit_tasks=args.limit_tasks, argv=sys.argv)
        (out / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')

    vids = sorted({x['video_id'] for x in tasks})
    ensure_frame_cache(video_map, vids, args.frame_cache, args.decode_workers)
    frames = {v: Frames(args.frame_cache, v) for v in vids}

    from vllm import LLM, SamplingParams
    max_imgs = max(int(x['query_time']) - max(0, int(x['query_time']) - args.history_seconds)
                   + int(x['answer_time']) - int(x['query_time']) + int(args.max_late_seconds) + 2 for x in tasks)
    llm = LLM(model=str(args.model), max_model_len=args.max_model_len, limit_mm_per_prompt={'image': max_imgs},
              enable_prefix_caching=True, gpu_memory_utilization=args.gpu_memory_utilization,
              mm_processor_kwargs=dict(min_pixels=MIN_PIXELS, max_pixels=MAX_PIXELS), seed=0)
    sp = SamplingParams(temperature=0.0, max_tokens=args.max_new_tokens, skip_special_tokens=False)
    import torch

    store = TraceStore(out / 'traces.jsonl')
    todo = [x for x in tasks if x['task_id'] not in store.done]
    t0, calls = time.time(), 0
    queue = list(todo)
    active = []
    while queue or active:
        while queue and len(active) < args.streams:
            x = queue.pop(0)
            active.append(Stream(x, frames[x['video_id']], args.history_seconds, args.max_late_seconds))
        reqs = [s.prompt(forced=s.need_forced) for s in active]
        outs = llm.generate(reqs, sp, use_tqdm=False)
        calls += len(reqs)
        for s, o in zip(active, outs):
            c = o.outputs[0]
            if s.need_forced:
                s.take_forced(c.text)
            else:
                s.step(c.text, c.finish_reason)
        for s in [s for s in active if s.done]:
            x = s.task
            store.add(dict(task_id=x['task_id'], point_rule='same_second', decisions=s.decisions,
                           immediate_answer=next((d['text'] for d in s.decisions if d['t'] == s.q and d['responded']), None),
                           forced_gt_answer=s.forced_gt, pre_query_responses=0, history_start=s.start,
                           elapsed_s=round(time.time() - t0, 1)))
            active.remove(s)
            print(json.dumps(dict(done=len(store.done), total=len(tasks), task=x['task_id'], calls=calls,
                                  rounds=len(s.decisions), first=s.first, elapsed_s=round(time.time() - t0, 1))),
                  flush=True)
            (out / 'progress.json').write_text(json.dumps(dict(done=len(store.done), total=len(tasks), calls=calls,
                                                               elapsed_s=round(time.time() - t0, 1))) + '\n')
    store.close()
    traces = {x['task_id']: store.done[x['task_id']] for x in tasks}
    durations = {v: f.duration for v, f in frames.items()}
    extra = dict(peak_gpu_memory_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2) if torch.cuda.is_available() else None,
                 elapsed_s=round(time.time() - t0, 1), decision_clock='1 s rounds (official Streamo loop)')
    _, summary = write_outputs(out, tasks, samples, traces, overlap, args.model_label, durations, extra)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
