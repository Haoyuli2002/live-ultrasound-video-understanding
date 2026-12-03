"""VideoLLM-online-8B-v1+ (CVPR 2024) on the GA4 holdout.

Native loop (demo/inference.py LiveInfer): 2 fps frames, 10 tokens per frame (SigLIP CLS + 3x3
pooled); after every frame the LM predicts either the frame-interval token ',' (stay silent) or a
response start; a user query is inserted after the frame at its time and always gets a reply.
Responses are greedy until EOS. The interval-token threshold is the demo's 0.725.

The model is trained on <= 10 min (1200 frames), so each question sees a bounded history:

* trunk streams start at S = k * --trunk-step; a question at q uses the trunk with
  q - S in [--history-seconds, --history-seconds + --trunk-step) (S = 0 for early questions);
* the trunk runs without any query (the model may narrate on its own, as in its training);
* at q the KV cache is forked: the query is inserted after frame q and the branch streams on to
  answer_time + --max-late-seconds; every frame's decision and response is recorded;
* a forced GT-point answer forks the branch after the frame at answer_time and starts a reply
  when the model did not respond in that second.

Decisions at frame times k/2 map to second floor(k/2). Outputs follow offline_baseline names.
"""
import os

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import argparse
import copy
import json
import math
import sys
import time
from collections import defaultdict
from dataclasses import asdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from online_baseline.common import (FPS, Frames, TraceStore, ensure_frame_cache, last_second,  # noqa: E402
                                    load_holdout, replay_stop, sha256, write_outputs, SCHEMA)

INTERVAL_THRESHOLD = 0.725  # demo/inference.py


def trunk_start(query_time, history, step):
    """Trunk start S with query_time - S in [history, history + step), or 0."""
    if query_time < history:
        return 0
    return int((query_time - history) // step) * step


def plan_trunks(tasks, history, step):
    trunks = defaultdict(list)
    for x in tasks:
        trunks[(x['video_id'], trunk_start(x['query_time'], history, step))].append(x)
    return {k: sorted(v, key=lambda x: (x['query_time'], x['task_id'])) for k, v in sorted(trunks.items())}


class Live:
    """Minimal re-implementation of LiveInfer's state machine with forkable state."""

    def __init__(self, model, tokenizer, system_prompt, max_new_tokens, device='cuda'):
        import torch
        self.torch, self.model, self.tok = torch, model, tokenizer
        cfg = model.config
        self.hidden = cfg.hidden_size
        self.interval_id = cfg.frame_token_interval_id
        self.eos = cfg.eos_token_id
        self.nft = cfg.frame_num_tokens
        self.max_new_tokens = max_new_tokens
        t = lambda **kw: tokenizer.apply_chat_template(**kw, return_tensors='pt').to(device)
        self.start_ids = t(conversation=[{'role': 'system', 'content': system_prompt}], add_stream_prompt=True)
        self.stream_prompt_ids = t(conversation=[{}], add_stream_prompt=True)
        self.stream_generation_ids = t(conversation=[{}], add_stream_generation_prompt=True)
        self.query_ids = lambda q: t(conversation=[{'role': 'user', 'content': q}], add_stream_query_prompt=True,
                                     add_generation_prompt=True)
        self.embed = model.get_input_embeddings()

    def new_state(self):
        return dict(past=None, last=self.torch.tensor([[]], device='cuda', dtype=self.torch.long))

    @staticmethod
    def fork(state):
        return dict(past=copy.deepcopy(state['past']), last=state['last'].clone())

    def feed_frame(self, st, frame_embeds):
        torch = self.torch
        if st['past'] is None:
            st['last'] = self.start_ids
        elif st['last'].numel() == 1 and int(st['last']) == self.eos:
            st['last'] = torch.cat([st['last'], self.stream_prompt_ids], dim=1)
        x = torch.cat([self.embed(st['last']).view(1, -1, self.hidden), frame_embeds.view(1, -1, self.hidden)], 1)
        o = self.model(inputs_embeds=x, use_cache=True, past_key_values=st['past'])
        st['past'] = o.past_key_values
        return o.logits[:, -1:]

    def decide(self, st, logits):
        score = logits.float().softmax(dim=-1)
        p_interval = float(score[0, 0, self.interval_id])
        if p_interval < INTERVAL_THRESHOLD:
            score[:, :, self.interval_id] = 0
        st['last'] = score.argmax(dim=-1)
        return int(st['last']) != self.interval_id, p_interval

    def respond(self, st, query=None):
        ids = self.query_ids(query) if query is not None else self.stream_generation_ids
        x = self.embed(ids)
        out, past = [], st['past']
        for _ in range(self.max_new_tokens):
            o = self.model(inputs_embeds=x, past_key_values=past, use_cache=True)
            past = o.past_key_values
            nxt = o.logits[:, -1:].argmax(dim=-1)
            out.append(int(nxt))
            if out[-1] == self.eos:
                break
            x = self.embed(nxt)
        st['past'] = past
        st['last'] = self.torch.tensor([[out[-1]]], device='cuda')
        text = self.tok.decode(out, skip_special_tokens=True, clean_up_tokenization_spaces=True).strip()
        return text, ('stop' if out[-1] == self.eos else 'length')


class EmbedCache:
    """Frame embeddings of one video, computed once in chunks (vision tower inside the model)."""

    def __init__(self, model, frames, chunk=64):
        self.model, self.frames, self.chunk, self.store = model, frames, chunk, {}

    def get(self, k):
        if k not in self.store:
            import torch
            c0 = (k // self.chunk) * self.chunk
            idx = range(c0, min(c0 + self.chunk, self.frames.n))
            x = torch.from_numpy(self.frames.images[c0:idx.stop].copy()).permute(0, 3, 1, 2).cuda()
            with torch.inference_mode():
                emb = self.model.visual_embed(x).split(self.model.config.frame_num_tokens)
            for i, e in zip(idx, emb):
                self.store[i] = e
        return self.store[k]


def run_branch(live, emb, state, task, duration, max_late):
    """State is positioned right after the frame at query_time (before its decision)."""
    q, a = task['query_time'], task['answer_time']
    stop = replay_stop(task, duration, max_late)
    br = live.fork(state)
    text, fin = live.respond(br, task['question'])
    decisions = [dict(t=float(q), responded=bool(text), text=text or None, finish_reason=fin, query=True)]
    imm, forced_gt = text or None, None
    if a == q and not text:
        f2 = live.fork(state)
        forced_gt, _ = live.respond(f2, None)
    k = 2 * q + 1
    last_k = min(FPS * (stop + 1) - 1, emb.frames.n - 1)
    while k <= last_k:
        logits = live.feed_frame(br, emb.get(k))
        t = k / FPS
        responded, p = live.decide(br, logits)
        rec = dict(t=t, responded=False, text=None, p_interval=round(p, 4))
        if responded:
            text, fin = live.respond(br, None)
            rec.update(responded=bool(text), text=text or None, finish_reason=fin)
        decisions.append(rec)
        # GT-point diagnostic: after the last frame of second a, if no response in that second.
        if a > q and k == FPS * a + FPS - 1 and not any(d['responded'] for d in decisions
                                                         if math.floor(d['t']) == a):
            f2 = live.fork(br)
            forced_gt, _ = live.respond(f2, None)
        k += 1
    return decisions, imm, forced_gt


def run_trunk(live, emb, S, trunk_tasks, durations, args, store):
    st = live.new_state()
    narrations = 0
    qs = defaultdict(list)
    for x in trunk_tasks:
        qs[x['query_time']].append(x)
    k = FPS * S
    q_last = max(qs)
    while k <= FPS * q_last:
        logits = live.feed_frame(st, emb.get(k))
        if k % FPS == 0 and k // FPS in qs:
            for x in qs[k // FPS]:
                if x['task_id'] in store.done:
                    continue
                decisions, imm, fgt = run_branch(live, emb, st, x, durations[x['video_id']], args.max_late_seconds)
                store.add(dict(task_id=x['task_id'], point_rule='same_second', decisions=decisions,
                               immediate_answer=imm, forced_gt_answer=fgt, pre_query_responses=narrations,
                               history_start=S))
        responded, _ = live.decide(st, logits)
        if responded:
            text, _ = live.respond(st, None)
            narrations += bool(text)
        k += 1


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--llm', type=Path, required=True, help='Local Meta-Llama-3-8B-Instruct snapshot')
    p.add_argument('--lora', type=Path, help='Local chenjoya/videollm-online-8b-v1plus snapshot '
                   '(omit only for a mechanics smoke test: untrained connector, meaningless outputs)')
    p.add_argument('--repo', type=Path, required=True, help='Checkout of showlab/videollm-online')
    p.add_argument('--model-label', default='videollm-online-8b-v1plus')
    p.add_argument('--holdout', type=Path, required=True)
    p.add_argument('--overlap-audit', type=Path)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--frame-cache', type=Path, required=True)
    p.add_argument('--history-seconds', type=int, default=360)
    p.add_argument('--trunk-step', type=int, default=120)
    p.add_argument('--max-late-seconds', type=float, default=30)
    p.add_argument('--max-new-tokens', type=int, default=256)
    p.add_argument('--attn', default='sdpa')
    p.add_argument('--video', action='append')
    p.add_argument('--limit-tasks', type=int)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--decode-workers', type=int, default=4)
    args = p.parse_args()

    tasks, samples, video_map, overlap, meta = load_holdout(args.holdout, args.overlap_audit, args.video,
                                                            args.limit_tasks)
    out = args.output.resolve()
    keys = ('history_seconds', 'trunk_step', 'max_late_seconds', 'max_new_tokens')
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
        cfg = dict(schema_version=SCHEMA, llm=str(args.llm.resolve(strict=True)), lora=str(args.lora.resolve(strict=True)) if args.lora else None,
                   repo=str(args.repo.resolve()), model_label=args.model_label, code_sha256=sha256(__file__),
                   common_sha256=sha256(Path(__file__).with_name('common.py')), **meta,
                   fps=FPS, image_size=384, interval_threshold=INTERVAL_THRESHOLD, attn=args.attn,
                   **{k: getattr(args, k) for k in keys}, decoding='greedy until EOS',
                   video_filter=args.video, limit_tasks=args.limit_tasks, argv=sys.argv)
        (out / 'config.json').write_text(json.dumps(cfg, indent=2) + '\n')

    vids = sorted({x['video_id'] for x in tasks})
    ensure_frame_cache(video_map, vids, args.frame_cache, args.decode_workers)
    frames = {v: Frames(args.frame_cache, v) for v in vids}
    durations = {v: f.duration for v, f in frames.items()}

    sys.path.insert(0, str(args.repo.resolve()))
    import torch
    from models import build_model_and_tokenizer
    from models.arguments_live import get_args_class
    margs = get_args_class('live1+')(output_dir=str(out / 'tmp'), llm_pretrained=str(args.llm.resolve()),
                                     resume_from_checkpoint=str(args.lora.resolve()) if args.lora else '', attn_implementation=args.attn)
    model, tokenizer = build_model_and_tokenizer(is_training=False, set_vision_inside=True, **asdict(margs))
    model.to('cuda').eval()
    live = Live(model, tokenizer, margs.system_prompt, args.max_new_tokens)

    store = TraceStore(out / 'traces.jsonl')
    t0 = time.time()
    trunks = plan_trunks(tasks, args.history_seconds, args.trunk_step)
    cur_video, emb = None, None
    with torch.inference_mode():
        for n, ((vid, S), ts) in enumerate(trunks.items()):
            if all(x['task_id'] in store.done for x in ts):
                continue
            if vid != cur_video:
                cur_video, emb = vid, EmbedCache(model, frames[vid])
                torch.cuda.empty_cache()
            run_trunk(live, emb, S, ts, durations, args, store)
            rec = dict(trunk=n + 1, trunks=len(trunks), video=vid, start=S, done=len(store.done), total=len(tasks),
                       elapsed_s=round(time.time() - t0, 1))
            print(json.dumps(rec), flush=True)
            (out / 'progress.json').write_text(json.dumps(rec) + '\n')
    store.close()
    traces = {x['task_id']: store.done[x['task_id']] for x in tasks}
    extra = dict(peak_gpu_memory_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                 elapsed_s=round(time.time() - t0, 1), decision_clock='every 0.5 s frame')
    _, summary = write_outputs(out, tasks, samples, traces, overlap, args.model_label, durations, extra)
    print(json.dumps(summary, indent=2))


if __name__ == '__main__':
    main()
