"""Joint training on disjoint Stage3 splits or an explicit QA overfit set."""
import argparse
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from functools import partial
import json
import math
import os
import time
from datetime import timedelta
from pathlib import Path
import random

import torch
import torch.distributed as dist

from endtoend.data import digest, load_examples
from lavis.models.streamready.backbone_qwen3_5 import Qwen35Backbone
from .answer import AnswerDecoder, DecisionContext
from .checkpoint import mid_position, restore, save, save_epoch, retain_epoch
from . import distributed_train
from .progress import TrainingProgress
from .loss_metrics import summarize_ce
from .attention_backend import inspect_attention_backend
from .evaluation_lora import attach as attach_lora
from .index import EventIndex
from .overfit_data import load_overfit
from .qformer import EventQFormers
from .prebuild import prepare_indexes
from .replay import index_source
from .retrieve import QuestionSession, QwenRelevance
from .uniform_history import uniform_history
from .recurrent_memory import CHUNK, SHORT_MODES, ChunkStore, RecurrentQFormers, prepare_recurrent_decision, recurrent_batch_loss
from .workspaces import GENERAL_RUNS, ULTRASOUND_RUNS, training_input, within


def load_split(directory, split):
    rows = load_examples(directory / 'samples.jsonl', directory / 'tasks.jsonl', directory / 'video_map.json')
    if not rows or any(row['split'] != split for row in rows):
        raise ValueError(f"Expected nonempty {split} split in {directory}")
    return rows


def joint_optimizer(backbone, towers, lr, llm_lr, adam8bit=False, full_llm=True):
    # FP32 master parameters and Adam moments. Frozen video encoder stays in its loaded dtype.
    # With LoRA (full_llm=False) the language model stays frozen in its loaded dtype and only the FP32
    # adapter tensors attached beforehand train at llm_lr.
    if full_llm:
        backbone.model.model.language_model.float().requires_grad_(True)
        backbone.model.get_output_embeddings().float().requires_grad_(True)
    if adam8bit:
        # FP32 parameters with blockwise 8-bit moments on the GPU; same betas, eps and decay as AdamW.
        from bitsandbytes.optim import AdamW8bit
        return AdamW8bit([
            dict(params=[p for p in towers.parameters() if p.requires_grad], lr=lr),
            dict(params=[p for p in backbone.model.parameters() if p.requires_grad], lr=llm_lr),
        ], weight_decay=0.01, betas=(0.9, 0.999), eps=1e-8, block_wise=True, min_8bit_size=4096, is_paged=False)
    return torch.optim.AdamW([
        dict(params=[p for p in towers.parameters() if p.requires_grad], lr=lr),
        dict(params=[p for p in backbone.model.parameters() if p.requires_grad], lr=llm_lr),
    ], foreach=False)


def prepare_decision(index, row, towers, scorer, *, retrieval_batch_size=4, history_frames=None):
    now = row['current_time']
    last = min(math.floor(now), index.detector.next_second - 1)
    first = max(0, last + 1 - towers.recent_window)
    if history_frames:
        # Retrieval-free variant: uniformly sample frames observed before the recent window.
        events, valid, sources = uniform_history(index, first, history_frames)
    else:
        history = QuestionSession(index, row['question'], scorer, towers, retrieval_batch_size=retrieval_batch_size)
        ranked = history.rank(now if now == index.eof else math.floor(now))
        events, valid, sources = history.materialize(ranked)
    frames = torch.stack([index.frame(t)[1] for t in range(first, last + 1)])
    ctx = DecisionContext(row['question'], row['query_time'], now, first, last, tuple(sources))
    target = row.get('target')
    if target is None:
        target = '<ANSWER> ' + row['answer'] if row['ready'] else '<WAIT>'
    return frames, events[0], valid[0], ctx, target


def batch_loss(examples, towers, decoder, *, endpoint_weights=None, loss_sums=None, ce_sums=None):
    frames, events, valid, contexts, targets = zip(*examples)
    device = towers.visual_projection.weight.device
    b = len(examples)
    t = max(len(x) for x in frames)
    e = max(x.size(0) for x in events)
    k = max(x.size(1) for x in events)
    patches = frames[0].shape[1:]
    recent = frames[0].new_zeros((b, t, *patches), device=device)
    history = recent.new_zeros((b, e, k, *patches))
    recent_mask = torch.zeros(b, t, dtype=torch.bool, device=device)
    event_mask = torch.zeros(b, e, k, dtype=torch.bool, device=device)
    for i, (clip, slots, mask) in enumerate(zip(frames, events, valid)):
        recent[i, :len(clip)].copy_(clip)
        recent_mask[i, :len(clip)] = True
        history[i, :slots.size(0), :slots.size(1)].copy_(slots)
        event_mask[i, :slots.size(0), :slots.size(1)].copy_(mask)
    prefix, mask = towers(recent, history, recent_mask=recent_mask, event_mask=event_mask)
    return decoder.alignment_loss(prefix, mask, contexts, targets, average_endpoints=True,
                                  endpoint_weights=endpoint_weights, loss_sums=loss_sums, ce_sums=ce_sums)


def decision_loss(index, row, towers, decoder, scorer):
    return batch_loss([prepare_decision(index, row, towers, scorer)], towers, decoder,
                      endpoint_weights=[row.get("loss_weight", 1)])


def batch_step(examples, towers, decoder, optimizer, *, bf16=False, endpoint_weights=None, loss_sums=None,
               accumulation_start=None, finish_update=True, ce_sums=None, loss_fn=None, sync=None):
    tokens_before = loss_sums[1].clone() if accumulation_start is not None else None
    device_type = towers.visual_projection.weight.device.type
    with torch.set_grad_enabled(optimizer is not None), torch.autocast(device_type, dtype=torch.bfloat16, enabled=bf16):
        loss = (loss_fn or batch_loss)(examples, towers, decoder, endpoint_weights=endpoint_weights, loss_sums=loss_sums, ce_sums=ce_sums)
    if not torch.isfinite(loss):
        raise FloatingPointError("Nonfinite event QA loss")
    if optimizer is not None:
        if accumulation_start is None:
            loss.backward()
        else:
            # Recover the microbatch CE sum, then normalize once over the entire update.
            (loss * (loss_sums[1] - tokens_before)).backward()
        if finish_update:
            if accumulation_start is not None:
                tokens = loss_sums[1] - accumulation_start
                if sync is not None:
                    # Data parallel: sum gradients and target tokens over ranks, then one global token mean.
                    tokens = sync(tokens)
                for group in optimizer.param_groups:
                    for parameter in group['params']:
                        if parameter.grad is not None:
                            parameter.grad.div_(tokens)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
    return loss.detach().item()


def ordered_videos(rows, seed, shuffle):
    by_video = {}
    for row in rows:
        by_video.setdefault(row['video_id'], []).append(row)
    videos = list(by_video)
    rng = random.Random(seed)
    if shuffle:
        rng.shuffle(videos)
    for video in videos:
        examples = by_video[video]
        if shuffle:
            rng.shuffle(examples)
        yield video, examples


def video_groups(rows, seed, shuffle, group):
    """v2 order: videos sorted by how far their memory must roll (latest decision time), cut into groups
    of `group` similar-length videos; group order is shuffled for training. Inside a group the decisions of
    all its videos are merged chronologically, so a microbatch holds a few videos at similar times and their
    memories roll together in one batched pass. Returns the groups as lists of rows."""
    if group < 1:
        raise ValueError("Expected a positive video group size")
    by_video = {}
    for row in rows:
        by_video.setdefault(row['video_id'], []).append(row)
    videos = sorted(by_video, key=lambda v: (max(r['current_time'] for r in by_video[v]), v))
    groups = [videos[i:i + group] for i in range(0, len(videos), group)]
    if shuffle:
        random.Random(seed).shuffle(groups)
    out = []
    for members in groups:
        rank = {v: i for i, v in enumerate(members)}
        out.append(sorted((r for v in members for r in by_video[v]), key=lambda r: (r['current_time'], rank[r['video_id']])))
    return out


def length_grouped_rows(rows, seed, shuffle, group):
    for rows_of_group in video_groups(rows, seed, shuffle, group):
        yield from rows_of_group


def rank_shards(rows, seed, shuffle, world, video_group=0):
    """Data parallel order: the single-process units (v2: groups of similar-length videos, v1: one video
    with its decisions) in the same seeded order, each unit assigned whole to the rank that has the fewest
    rows so far. Videos never span ranks, so recurrent memories and index reads stay local."""
    units = (video_groups(rows, seed, shuffle, video_group) if video_group else
             [examples for _, examples in ordered_videos(rows, seed, shuffle)])
    shards = [[] for _ in range(world)]
    for unit in units:
        min(shards, key=len).extend(unit)
    return shards


def _prepared_rows(rows, cache, model_path, towers, scorer, prepare, retrieval_batch_size, seed, shuffle, workers, skip=0, video_group=0, presorted=False):
    """Yield (row, prepared example) in run order. Without workers each video's index is opened once and
    used serially. With workers, CPU-only preparation (no GPU scorer) runs ahead in a thread pool; each task
    opens its own read-only SQLite connection, and results are yielded in exactly the serial order."""
    ordered = (iter(rows) if presorted else length_grouped_rows(rows, seed, shuffle, video_group) if video_group else
               (row for _, examples in ordered_videos(rows, seed, shuffle) for row in examples))
    if skip:
        # Resume inside an epoch: the order is deterministic, drop the rows already trained on.
        ordered = iter([row for row in ordered][skip:])

    def load(index, row):
        if not 0 <= row['current_time'] <= index.eof:
            raise ValueError('Decision outside the indexed video')
        return prepare(index, row, towers, scorer, retrieval_batch_size=retrieval_batch_size)

    def open_index(row):
        video = Path(row['video_path']).resolve(strict=True)
        return closing(EventIndex(cache / (row['video_id'] + '.sqlite'), row['video_id'],
                                  index_source(video, model_path), read_only=True))

    if not workers:
        if skip or video_group or presorted:
            for row in ordered:
                with open_index(row) as index:
                    yield row, load(index, row)
            return
        for video_id, examples in ordered_videos(rows, seed, shuffle):
            with open_index(examples[0]) as index:
                for row in examples:
                    yield row, load(index, row)
        return

    def task(row):
        with open_index(row) as index:
            return load(index, row)

    with ThreadPoolExecutor(workers) as pool:
        inflight = deque()
        for row in ordered:
            inflight.append((row, pool.submit(task, row)))
            if len(inflight) >= 4 * workers:
                head, future = inflight.popleft()
                yield head, future.result()
        while inflight:
            head, future = inflight.popleft()
            yield head, future.result()


def checkpoint_language_layers(backbone):
    """Recompute every language-model decoder layer during backward instead of keeping its activations.
    Same math, roughly one extra forward of compute; only active while gradients are recorded."""
    from torch.utils.checkpoint import checkpoint
    layers = backbone.model.model.language_model.layers
    for layer in layers:
        def run(*args, _forward=layer.forward, **kwargs):
            if torch.is_grad_enabled():
                return checkpoint(_forward, *args, use_reentrant=False, **kwargs)
            return _forward(*args, **kwargs)
        layer.forward = run
    return len(layers)


def example_tokens(example, towers, tokenizer, overhead=200):
    """Approximate sequence length of one prepared example: visual prefix, question, target and template."""
    frames, _, _, ctx, target = example
    visual = 128 + 32 + min(towers.raw_recent_frames, len(frames)) * frames.shape[1]
    return visual + overhead + len(tokenizer.encode(ctx.question, add_special_tokens=False)) + len(tokenizer.encode(target, add_special_tokens=False))


def run_split(rows, cache, model_path, towers, decoder, optimizer=None, seed=0, batch_size=1, bf16=False, retrieval_batch_size=4, metrics=None, gradient_accumulation=1, progress=None, prepare=None, prefetch_workers=0, resume=None, on_update=None, max_batch_tokens=0, loss_fn=None, video_group=0, sync=None, presorted=False):
    """One pass over `rows`. With `sync` (distributed_train.GradSync) `rows` is this rank's shard: every
    optimizer update all-reduces gradients and tokens, the rank joins `sync.updates` updates in total, and the
    returned loss and metrics are global. on_update(processed, loss_sums, ce_sums, updates=n) runs on every
    rank after each update except the last."""

    prepare = prepare or prepare_decision

    backbone = decoder.backbone
    scorer = QwenRelevance(backbone, bf16=bf16)
    towers.train(optimizer is not None)
    loss_sums = (towers.visual_projection.weight.new_zeros(2, dtype=torch.float32)
                 if decoder.token_mean_ntp or (decoder.separate_action_loss and metrics is not None) else None)
    if gradient_accumulation > 1 and (not decoder.token_mean_ntp or optimizer is None):
        raise ValueError("Gradient accumulation requires training with the token-mean NTP objective")
    accumulation_start = loss_sums[1].clone() if gradient_accumulation > 1 or (sync is not None and optimizer is not None) else None
    ce_sums = (torch.zeros(4, 2, device=towers.visual_projection.weight.device, dtype=torch.float64)
               if metrics is not None and decoder.token_mean_ntp else None)
    processed = 0
    updates = 0
    per_update = batch_size * gradient_accumulation
    total_updates = sync.updates if sync is not None and optimizer is not None else math.ceil(len(rows) / per_update)
    total = 0.
    if resume is not None:
        # Continue an interrupted training epoch at an optimizer-update boundary (or a finished rank shard).
        if (optimizer is None or not decoder.token_mean_ntp
                or (resume['processed'] % per_update and resume['processed'] != len(rows))):
            raise ValueError("Mid-epoch resume needs token-mean NTP training at an update boundary")
        processed = resume['processed']
        updates = resume.get('updates', processed // per_update)
        loss_sums.copy_(resume['loss_sums'].to(loss_sums))
        if ce_sums is not None:
            ce_sums.copy_(resume['ce_sums'].to(ce_sums))
        if accumulation_start is not None:
            accumulation_start.copy_(loss_sums[1])
    pending = []
    pending_weights = []
    pending_tokens = []
    # A split-wide denominator keeps the relative weight K even for a singleton batch.
    mean_weight = sum(row.get("loss_weight", 1) for row in rows) / len(rows) if rows else 1

    def after_update(last_loss):
        nonlocal updates
        updates += 1
        if progress is not None:
            shown = processed if sync is None else min(sync.total_rows, updates * per_update * sync.world)
            progress.update(processed=shown, loss=last_loss)
        if on_update is not None and updates < total_updates:
            on_update(processed, loss_sums, ce_sums, updates=updates)

    def flush(finish_update):
        nonlocal total
        last_loss = batch_step(pending, towers, decoder, optimizer, bf16=bf16,
                               endpoint_weights=pending_weights, loss_sums=loss_sums,
                               accumulation_start=accumulation_start, finish_update=finish_update, ce_sums=ce_sums,
                               loss_fn=loss_fn, sync=sync)
        total += len(pending) * last_loss
        if progress is not None and optimizer is None:
            progress.holdout_batch(processed, len(rows))
        if finish_update and accumulation_start is not None:
            accumulation_start.copy_(loss_sums[1])
        pending.clear()
        pending_weights.clear()
        pending_tokens.clear()
        if finish_update and optimizer is not None:
            after_update(last_loss)

    if optimizer is not None:
        optimizer.zero_grad(set_to_none=True)
    for row, example in _prepared_rows(rows, cache, model_path, towers, scorer, prepare, retrieval_batch_size,
                                       seed, optimizer is not None, prefetch_workers, skip=processed, video_group=video_group,
                                       presorted=presorted):
        cost = example_tokens(example, towers, backbone.tokenizer) if max_batch_tokens else 0
        if pending and max_batch_tokens and (len(pending) + 1) * max(max(pending_tokens), cost) > max_batch_tokens:
            # The padded microbatch would exceed the budget: send the current rows first. The
            # optimizer update still covers the same batch_size * gradient_accumulation rows.
            flush(False)
        pending.append(example)
        pending_weights.append(row.get("loss_weight", 1) / mean_weight)
        pending_tokens.append(cost)
        processed += 1
        at_boundary = processed % per_update == 0 or processed == len(rows)
        if len(pending) == batch_size or at_boundary:
            flush(at_boundary)
    if sync is not None and optimizer is not None:
        # This shard is done; join the updates the longer shards still need, with empty gradients.
        while updates < total_updates:
            optimizer.zero_grad(set_to_none=True)
            tokens = sync(torch.zeros((), device=loss_sums.device))
            if tokens.item() > 0:
                for group in optimizer.param_groups:
                    for parameter in group['params']:
                        if parameter.grad is not None:
                            parameter.grad.div_(tokens)
                optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            after_update(None)
    if sync is not None:
        if loss_sums is not None:
            sync.reduce(loss_sums)
        if ce_sums is not None:
            sync.reduce(ce_sums)
    if ce_sums is not None:
        metrics.update(summarize_ce(ce_sums, "train" if optimizer is not None else "holdout"))
    if decoder.token_mean_ntp:
        total_ce, tokens = loss_sums.tolist()
        return total_ce / tokens
    if loss_sums is not None:
        split = "train" if optimizer is not None else "holdout"
        action, body = (loss_sums / len(rows)).tolist()
        metrics.update({f"{split}_action_ce": action, f"{split}_body_ce": body})
    return total / len(rows)


def main(*, general_video=False):
    description = "Train Event Retrieval on general-video manifests." if general_video else __doc__
    parser = argparse.ArgumentParser(description=description)
    for name in ('model', 'qformer', 'run'):
        parser.add_argument('--' + name, type=Path, required=True)
    datasets = parser.add_mutually_exclusive_group(required=True)
    datasets.add_argument('--data', type=Path, help='Disjoint training and holdout manifests')
    if general_video:
        parser.set_defaults(overfit_qa=None)
    else:
        datasets.add_argument('--overfit-qa', type=Path, help='Audited 11-field QA release for memorization')
    parser.add_argument('--save-every', type=int, choices=[1], default=1, help='Retain every epoch checkpoint (required; only 1 is supported)')
    parser.add_argument('--cpu-adamw', action='store_true', help='Keep FP32 AdamW state and updates on CPU')
    parser.add_argument('--require-fla', action='store_true', help='Fail if any Qwen linear-attention layer uses the high-memory torch fallback')
    parser.add_argument('--bf16', action='store_true', help='BF16 autocast for the joint loss; keep FP32 optimizer parameters')
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--holdout-batch-size', type=int, default=16,
                        help='Independent forward-only holdout batch size; does not change training BS or GA')
    parser.add_argument('--holdout-every-steps', type=int, default=0,
                        help='Also compute the forward-only holdout every N optimizer updates (0 = epoch end only); '
                             'written to holdout_steps.jsonl, single-GPU only')
    parser.add_argument('--gradient-accumulation', type=int, help='Microbatches per token-mean NTP optimizer update')
    parser.add_argument('--retrieval-batch-size', type=int, default=4, help='Maximum candidate events per scorer forward')
    parser.add_argument('--epochs', type=int, default=1)
    parser.add_argument('--log-every-steps', type=int, default=10, help='Flush progress to stdout/JSONL every N optimizer updates')
    parser.add_argument('--log-every-seconds', type=float, default=30, help='Also flush on the next batch/update after this many seconds')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--llm-lr', type=float, default=1e-5)
    parser.add_argument('--raw-recent-frames', type=int, choices=(0, 2, 4),
                        help='Direct frames: 2 selects 28+2, 4 selects 20+4, 0 compresses all 24.')
    parser.add_argument('--recent-window', type=int, choices=(24, 28, 30),
                        help='Recent window in 1 FPS frames; with 4 direct frames, windows of 28 and 30 give 24+4 and 26+4.')
    parser.add_argument('--history-frames', type=int,
                        help='Retrieval-free long history: uniformly sample up to N (<=120) frames before the recent window')
    parser.add_argument('--recurrent-memory', action='store_true',
                        help='v2: recurrent long memory updated once per completed 24 s chunk (no uniform history)')
    parser.add_argument('--memory-grad-chunks', type=int, default=8,
                        help='v2: backpropagate through this many chunk updates before the earliest decision of a video')
    parser.add_argument('--video-group', type=int,
                        help='v2: interleave decisions of this many similar-length videos (default: --batch-size)')
    parser.add_argument('--short-mode', choices=SHORT_MODES, default='slide',
                        help='v2: slide keeps the 24+4 recent window; reset starts the short window at the memory end')
    parser.add_argument('--loss-objective', choices=['endpoint', 'action_body', 'ntp'],
                        help='Fresh QA overfit defaults to action_body. Resume uses the saved objective.')
    parser.add_argument('--max-batch-tokens', type=int, default=0,
                        help='Split a training microbatch early when batch x longest example would exceed N tokens (0 = off); updates still use batch-size x gradient-accumulation rows')
    parser.add_argument('--adam8bit', action='store_true', help='bitsandbytes blockwise AdamW8bit moments on the GPU')
    parser.add_argument('--lora-rank', type=int, default=0,
                        help='Train LoRA adapters (this rank) on every language-model projection plus WAIT/ANSWER '
                             'embedding rows instead of the full language model; 0 = full fine-tuning')
    parser.add_argument('--lora-alpha', type=float, help='LoRA scale numerator (default: 2 x rank)')
    parser.add_argument('--llm-checkpointing', action='store_true',
                        help='Activation checkpointing on every language-model layer: recompute in backward '
                             '(same results, about 1/3 more compute, far less activation memory)')
    parser.add_argument('--save-every-updates', type=int, default=0,
                        help='Also save fit/mid.pt every N optimizer updates; --resume continues from it')
    parser.add_argument('--wait-eos', action='store_true',
                        help='Supervise EOS after a bare <WAIT> (resume uses the saved setting)')
    parser.add_argument('--prefetch-workers', type=int, default=0,
                        help='Threads that read and assemble uniform-history examples ahead of the GPU (requires --history-frames); results and order are unchanged')
    parser.add_argument('--seed', type=int, default=0)
    parser.add_argument('--resume', action='store_true', help='Continue after the last completed epoch')
    parser.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    args = parser.parse_args()
    if general_video and not args.resume:
        if args.raw_recent_frames is None:
            args.raw_recent_frames = 2
        if args.loss_objective is None:
            args.loss_objective = "ntp"
    if args.holdout_every_steps < 0:
        parser.error('--holdout-every-steps must be >= 0')
    if min(args.epochs, args.batch_size, args.holdout_batch_size, args.save_every, args.retrieval_batch_size, args.log_every_steps) < 1 or not all(math.isfinite(x) and x > 0 for x in [args.lr, args.llm_lr]):
        parser.error("Expected positive epochs and learning rates")
    if not math.isfinite(args.log_every_seconds) or args.log_every_seconds <= 0:
        parser.error("Logging interval must be finite and positive")
    root = GENERAL_RUNS if general_video else ULTRASOUND_RUNS
    try:
        run = within(args.run, root)
        data = training_input(args.data or args.overfit_qa, general_video)
    except ValueError as error:
        parser.error(str(error))
    objective = args.loss_objective or ('action_body' if args.overfit_qa else 'endpoint')
    raw_recent_frames = args.raw_recent_frames or 0
    if args.save_every_updates < 0:
        parser.error("--save-every-updates must be non-negative")
    if args.resume:
        if not (run / "config.json").is_file():
            parser.error("No saved training configuration to resume")
        previous = json.loads((run / "config.json").read_text())
        raw_recent_frames = previous.get('raw_recent_frames', 0)
        if args.raw_recent_frames is not None and args.raw_recent_frames != raw_recent_frames:
            parser.error("Requested recent frame layout differs from the checkpoint")
        objective = previous.get('loss_objective', 'endpoint')
        for key in ('recent_window', 'history_frames'):
            if getattr(args, key) is not None and getattr(args, key) != previous.get(key):
                parser.error(f"Requested {key} differs from the checkpoint")
            setattr(args, key, previous.get(key))
        if args.recurrent_memory and previous.get('history_mode') != 'recurrent_memory':
            parser.error("Requested --recurrent-memory differs from the checkpoint")
        args.recurrent_memory = previous.get('history_mode') == 'recurrent_memory'
        if args.recurrent_memory:
            args.memory_grad_chunks, args.short_mode = previous['memory_grad_chunks'], previous['short_mode']
            if args.video_group is not None and args.video_group != previous['video_group']:
                parser.error("Requested --video-group differs from the checkpoint")
            args.video_group = previous['video_group']
        if args.loss_objective and args.loss_objective != objective:
            parser.error("Requested loss objective differs from the checkpoint")
        if args.wait_eos and not previous.get('wait_eos'):
            parser.error("Requested --wait-eos differs from the checkpoint")
        args.wait_eos = bool(previous.get('wait_eos'))
        if args.adam8bit != bool(previous.get('adam8bit')):
            parser.error("Requested optimizer differs from the checkpoint")
        saved_lora = previous.get('language_adaptation')
        if args.lora_rank and (not saved_lora or saved_lora['rank'] != args.lora_rank
                               or (args.lora_alpha is not None and saved_lora['alpha'] != args.lora_alpha)):
            parser.error("Requested LoRA configuration differs from the checkpoint")
        if saved_lora:
            args.lora_rank, args.lora_alpha = saved_lora['rank'], saved_lora['alpha']
    ga = args.gradient_accumulation if args.gradient_accumulation is not None else (previous.get('gradient_accumulation', 1) if args.resume else 1)
    if ga < 1 or (ga > 1 and objective != 'ntp'):
        parser.error("Gradient accumulation must be positive and requires NTP for values above one")
    world = int(os.environ.get("WORLD_SIZE", 1))
    rank = int(os.environ.get("RANK", 0))
    # v1 uniform and v2 recurrent histories shard whole videos over ranks (distributed_train.GradSync);
    # only the older retrieval path uses the DDP wrapper, which keeps its single-GPU-only features.
    sharded = world > 1 and bool(args.history_frames or args.recurrent_memory)
    if world > 1 and not sharded and args.holdout_every_steps:
        parser.error("--holdout-every-steps is single-GPU only for the retrieval path")
    if args.lora_rank < 0 or (args.lora_alpha is not None and not (math.isfinite(args.lora_alpha) and args.lora_alpha > 0)):
        parser.error("LoRA rank must be >= 0 and alpha positive")
    if world > 1:
        if objective != "ntp":
            parser.error("Distributed training requires --loss-objective ntp")
        if torch.device(args.device).type != "cuda":
            parser.error("Distributed joint training requires CUDA")
        local_rank = int(os.environ["LOCAL_RANK"])
        torch.cuda.set_device(local_rank)
        args.device = torch.device("cuda", local_rank)
        dist.init_process_group("nccl", device_id=args.device, timeout=timedelta(hours=4))
    if args.overfit_qa:
        weight_answers_by_wait = objective != "ntp"
        if args.resume:
            weight_answers_by_wait = previous.get("answer_weighting") == "wait_count"
        train, holdout = load_overfit(data, weight_answers_by_wait=weight_answers_by_wait), None
        manifests = [data / 'audit.json', *sorted(data.glob('*.jsonl'))]
    else:
        train, holdout = load_split(data, 'train'), load_split(data / 'holdout', 'holdout')
        if {r['video_id'] for r in train} & {r['video_id'] for r in holdout}:
            parser.error("Train and holdout videos overlap")
        manifests = [folder / name for folder in (data, data / 'holdout')
                     for name in ('samples.jsonl', 'tasks.jsonl', 'video_map.json')]
    for path in [*manifests, *{r['video_path'] for r in train + (holdout or [])}]:
        training_input(path, general_video)
    config = dict(model=str(args.model.resolve(strict=True)), qformer=str(args.qformer.resolve(strict=True)),
                  data=str(data), lr=args.lr, llm_lr=args.llm_lr, seed=args.seed, batch_size=args.batch_size,
                  manifests={str(p.relative_to(data)): digest(p) for p in manifests})
    if general_video:
        config["data_domain"] = "general_video"
    if world > 1:
        config.update(world_size=world, effective_batch_size=args.batch_size * world * ga)
    if ga > 1:
        config["gradient_accumulation"] = ga
    if args.history_frames is not None and not 1 <= args.history_frames <= 120:
        parser.error("History frame budget must be in [1, 120]")
    if args.recurrent_memory and args.video_group is None:
        args.video_group = args.batch_size
    if args.recurrent_memory and (args.history_frames is not None or args.memory_grad_chunks < 1 or args.video_group < 1):
        parser.error("--recurrent-memory replaces --history-frames and needs --memory-grad-chunks >= 1")
    if raw_recent_frames:
        config['raw_recent_frames'] = raw_recent_frames
        if not args.resume or 'architecture_version' in previous:
            config['architecture_version'] = 'v3' if raw_recent_frames == 2 else 'v2'
    if args.recent_window is not None:
        config['recent_window'] = args.recent_window
    if args.history_frames is not None:
        config['history_frames'] = args.history_frames
        config['history_mode'] = 'uniform_no_retrieval'
        config['architecture_version'] = f"uniform{args.history_frames}_{(args.recent_window or 24) - raw_recent_frames}+{raw_recent_frames}"
    if args.recurrent_memory:
        config['history_mode'] = 'recurrent_memory'
        config['model_line'] = 'v2'
        config['memory_chunk_seconds'] = CHUNK
        config['memory_grad_chunks'] = args.memory_grad_chunks
        config['short_mode'] = args.short_mode
        config['video_group'] = args.video_group
        config['training_order'] = 'groups of similar-length videos (latest decision time), group order shuffled, decisions chronological within a group'
        config['architecture_version'] = f"recurrent{CHUNK}_{(args.recent_window or 24) - raw_recent_frames}+{raw_recent_frames}"
    if objective != 'endpoint':
        config['loss_objective'] = objective
    if args.wait_eos:
        config['wait_eos'] = True
    adaptation = None
    if args.lora_rank:
        adaptation = dict(method='lora', rank=args.lora_rank,
                          alpha=args.lora_alpha if args.lora_alpha is not None else 2 * args.lora_rank,
                          dropout=0, action_rows=True, frozen_dtype='loaded (bf16)',
                          targets='language-model q/k/v/o, gate/up/down, linear-attention in_proj_qkv/in_proj_z/out_proj')
        config['language_adaptation'] = adaptation
    if args.adam8bit:
        config['adam8bit'] = True
        config['optimizer'] = 'bitsandbytes AdamW8bit blockwise nonpaged'
    if args.overfit_qa:
        config['mode'] = 'overfit'
        if objective == 'ntp':
            config['answer_weighting'] = 'none'
        if weight_answers_by_wait:
            config['answer_weighting'] = 'wait_count'
    if args.retrieval_batch_size != 4:
        config['retrieval_batch_size'] = args.retrieval_batch_size
    if args.cpu_adamw:
        config["cpu_adamw"] = True
    if args.require_fla:
        config["require_fla"] = True
    if args.bf16:
        config["bf16"] = True
    if args.resume:
        if not (run / 'latest.pt').is_file() and not (run / 'mid.pt').is_file():
            parser.error("No completed epoch or mid-epoch checkpoint to resume")
        if world > 1 and not sharded and (run / 'mid.pt').is_file():
            parser.error("Mid-epoch resume supports single-process training only for the retrieval path")
    elif rank == 0:
        run.mkdir(parents=True, exist_ok=False)
    if world > 1:
        dist.barrier()
    cache = run / 'index'
    cache.mkdir(exist_ok=True)
    torch.manual_seed(args.seed)
    backbone = Qwen35Backbone(args.model).to(args.device).eval()
    backend = inspect_attention_backend(backbone, require_fla=args.require_fla)
    if rank == 0:
        (run / 'attention_backend.json').write_text(json.dumps(backend, indent=2) + '\n')
        print(json.dumps(dict(event='attention_backend', **backend)), flush=True)
    if args.recurrent_memory:
        towers = RecurrentQFormers.from_instructblip(args.qformer, vision_width=backbone.vision_width,
                                                     llm_width=backbone.llm_width, raw_recent_frames=raw_recent_frames,
                                                     recent_window=args.recent_window, grad_chunks=args.memory_grad_chunks,
                                                     short_mode=args.short_mode).to(args.device)
        prepare = partial(prepare_recurrent_decision, store=ChunkStore(), short_mode=args.short_mode)
    else:
        towers = EventQFormers.from_instructblip(args.qformer, vision_width=backbone.vision_width,
                                                 llm_width=backbone.llm_width, raw_recent_frames=raw_recent_frames,
                                                 recent_window=args.recent_window).to(args.device)
        prepare = partial(prepare_decision, history_frames=args.history_frames)
    v2 = dict(loss_fn=recurrent_batch_loss, video_group=args.video_group) if args.recurrent_memory else {}
    if args.prefetch_workers < 0 or (args.prefetch_workers and not (args.history_frames or args.recurrent_memory)):
        parser.error('--prefetch-workers needs --history-frames: retrieval scoring uses the GPU and stays serial')
    decoder = AnswerDecoder(backbone, separate_action_loss=objective == "action_body", token_mean_ntp=objective == "ntp",
                            wait_eos=args.wait_eos)
    if adaptation:
        attach_lora(backbone, decoder, adaptation)
        if rank == 0:
            counts = dict(language=sum(p.numel() for p in backbone.model.parameters() if p.requires_grad),
                          towers=sum(p.numel() for p in towers.parameters() if p.requires_grad))
            print(json.dumps(dict(event='lora_attached', **adaptation, trainable=counts)), flush=True)
    if args.llm_checkpointing:
        layers = checkpoint_language_layers(backbone)
        if rank == 0:
            print(json.dumps(dict(event='llm_checkpointing', layers=layers)), flush=True)
    optimizer = joint_optimizer(backbone, towers, args.lr, args.llm_lr, adam8bit=args.adam8bit, full_llm=not adaptation)
    if args.cpu_adamw:
        optimizer = distributed_train.CPUAdamW(optimizer)
    completed = 0
    mid = None
    if args.resume:
        if (run / 'latest.pt').is_file():
            completed = restore(run / 'latest.pt', towers, backbone, optimizer, config)
            if rank == 0:
                retain_epoch(run, completed)
        if (run / 'mid.pt').is_file():
            mid_epoch, mid = mid_position(run / 'mid.pt')
            if mid_epoch != completed + 1:
                parser.error(f"mid.pt is from epoch {mid_epoch}, expected {completed + 1}")
            restore(run / 'mid.pt', towers, backbone, optimizer, config)
    elif rank == 0:
        backbone.tokenizer.save_pretrained(run / 'tokenizer')
        (run / 'config.json').write_text(json.dumps(config, indent=2) + '\n')
    if rank == 0 and holdout is not None:
        # Runtime evaluation batching is not part of model/optimizer compatibility.
        (run / 'holdout_config.json').write_text(json.dumps({
            'batch_size': args.holdout_batch_size, 'gradient_accumulation': 1,
            'backward': False, 'body_ce_includes_eos': True,
        }, indent=2) + '\n')
    group = args.video_group if args.recurrent_memory else 0
    shards, steps_per_epoch = {}, None
    if sharded:
        # Each epoch's shards are fixed by the seed; all epochs share the longest shard's update count.
        for epoch in range(1, args.epochs + 1):
            shards[epoch] = rank_shards(train, args.seed + epoch, True, world, group)
        steps_per_epoch = max(math.ceil(len(s) / (args.batch_size * ga)) for e in shards.values() for s in e)
        holdout_shard = rank_shards(holdout, 0, False, world, group)[rank] if holdout is not None else None
        if rank == 0:
            print(json.dumps(dict(event='rank_shards', world=world, updates_per_epoch=steps_per_epoch,
                                  rows={e: [len(s) for s in v] for e, v in shards.items()},
                                  holdout_rows=None if holdout is None else [len(s) for s in rank_shards(holdout, 0, False, world, group)])), flush=True)
        sync_params = [p for g in optimizer.param_groups for p in g['params']]
    with TrainingProgress(run, examples=len(train), batch_size=args.batch_size, world_size=world,
                          accumulation=ga, epochs=args.epochs, completed_epochs=completed,
                          holdout=holdout is not None, save_every=args.save_every,
                          log_every=args.log_every_steps, log_seconds=args.log_every_seconds, enabled=rank == 0,
                          steps_per_epoch=steps_per_epoch) as progress:
        progress.phase('indexing')
        if rank == 0:
            prepare_indexes(train + (holdout or []), cache, root / 'shared_video_indexes', args.model, backbone)
        if world > 1:
            dist.barrier()
            progress.phase('distributed_setup')
            if not sharded:
                model = distributed_train.wrap_joint_loss(towers, decoder, batch_loss, args.device)
        for epoch in range(completed + 1, args.epochs + 1):
            progress.start_epoch(epoch)
            resume_here = mid if epoch == completed + 1 else None
            if resume_here is not None and sharded:
                if resume_here.get('world_size') != world:
                    parser.error("mid.pt was written with a different number of ranks")
                # Global sums restart on rank zero; the other ranks contribute from here on.
                own = shards[epoch][rank]
                resume_here = dict(resume_here, processed=min(resume_here['updates'] * args.batch_size * ga, len(own)),
                                   loss_sums=resume_here['loss_sums'] * (rank == 0),
                                   ce_sums=None if resume_here['ce_sums'] is None else resume_here['ce_sums'] * (rank == 0))
            if resume_here is not None:
                progress.step += resume_here['updates']
                progress.initial_step = progress.last_logged_step = progress.step
                print(json.dumps(dict(event='mid_epoch_resume', epoch=epoch, processed=resume_here['processed'],
                                      updates=resume_here['updates'])), flush=True)

            def periodic_holdout(epoch=epoch, step=None):
                # Forward-only, so its batch can be far larger than the training microbatch; on OOM it halves and
                # restarts (single process only: a rank-local retry would desynchronise the collectives).
                # RNG state is restored so the training stream does not depend on the evaluation.
                rng = (torch.get_rng_state(), torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None)
                progress.phase('holdout')
                bs, began = args.holdout_batch_size, time.time()
                while True:
                    found = {}
                    try:
                        if sharded:
                            loss = run_split(holdout_shard, cache, args.model, towers, decoder, batch_size=bs, bf16=args.bf16,
                                             retrieval_batch_size=args.retrieval_batch_size, metrics=found, prepare=prepare,
                                             prefetch_workers=args.prefetch_workers, sync=sync, **v2)
                        else:
                            loss = run_split(holdout, cache, args.model, towers, decoder, batch_size=bs, bf16=args.bf16,
                                             retrieval_batch_size=args.retrieval_batch_size, metrics=found, prepare=prepare,
                                             prefetch_workers=args.prefetch_workers, **v2)
                        break
                    except torch.cuda.OutOfMemoryError:
                        if bs == 1 or sharded:
                            raise
                        bs = max(1, bs // 2)
                        torch.cuda.empty_cache()
                towers.train(True)
                torch.set_rng_state(rng[0])
                if rng[1] is not None:
                    torch.cuda.set_rng_state_all(rng[1])
                if rank == 0:
                    row = dict(epoch=epoch, step=progress.step if step is None else step, holdout_loss=loss,
                               holdout_batch_size=bs, seconds=round(time.time() - began, 1), **found)
                    with (run / 'holdout_steps.jsonl').open('a') as output:
                        output.write(json.dumps(row, allow_nan=False) + '\n')
                    print(json.dumps(dict(event='holdout', **row), allow_nan=False), flush=True)
                progress.phase('train')

            def save_mid(processed, loss_sums, ce_sums, updates=None, epoch=epoch):
                # `updates` counts this epoch's optimizer updates; identical on every rank.
                step = (epoch - 1) * progress.steps_per_epoch + updates
                if holdout is not None and args.holdout_every_steps and step % args.holdout_every_steps == 0:
                    periodic_holdout(step=step)
                if args.save_every_updates and step % args.save_every_updates == 0:
                    progress.phase('mid_checkpoint')
                    sums, ces = loss_sums.detach().clone(), None if ce_sums is None else ce_sums.detach().clone()
                    if sharded:
                        sync.reduce(sums)
                        if ces is not None:
                            sync.reduce(ces)
                    if rank == 0:
                        save(run / 'mid.pt', towers, backbone, optimizer, epoch, config, mid=dict(
                            processed=processed if not sharded else updates * args.batch_size * ga * world,
                            updates=updates, world_size=world,
                            loss_sums=sums.cpu(), ce_sums=None if ces is None else ces.cpu()))
                    progress.phase('train')

            metrics = dict(epoch=epoch, train_endpoints=len(train), optimizer_steps=epoch * progress.steps_per_epoch)
            if sharded:
                if resume_here is None:
                    torch.manual_seed(args.seed + epoch * world + rank)
                sync = distributed_train.GradSync(sync_params, updates=steps_per_epoch, total_rows=len(train))
                metrics["train_loss"] = run_split(shards[epoch][rank], cache, args.model, towers, decoder, optimizer, args.seed + epoch,
                                                  args.batch_size, args.bf16, retrieval_batch_size=args.retrieval_batch_size,
                                                  metrics=metrics, gradient_accumulation=ga, progress=progress if rank == 0 else None,
                                                  prepare=prepare, prefetch_workers=args.prefetch_workers, resume=resume_here,
                                                  on_update=save_mid, max_batch_tokens=args.max_batch_tokens, sync=sync,
                                                  presorted=True, **v2)
            elif world > 1:
                torch.manual_seed(args.seed + epoch * world + rank)
                ordered = [r for _, group in ordered_videos(train, args.seed + epoch, True) for r in group]
                metrics["train_loss"] = distributed_train.train_epoch(
                    ordered, cache, args.model, model, optimizer, prepare, args.batch_size, ga,
                    args.bf16, args.retrieval_batch_size, on_update=progress.update if rank == 0 else None, metrics=metrics)
            else:
                metrics["train_loss"] = run_split(train, cache, args.model, towers, decoder, optimizer, args.seed + epoch, args.batch_size, args.bf16,
                                       retrieval_batch_size=args.retrieval_batch_size, metrics=metrics, gradient_accumulation=ga, progress=progress, prepare=prepare,
                                       prefetch_workers=args.prefetch_workers, resume=resume_here, on_update=save_mid,
                                       max_batch_tokens=args.max_batch_tokens, **v2)
            if sharded and holdout is not None:
                progress.phase('holdout')
                metrics['holdout_loss'] = run_split(holdout_shard, cache, args.model, towers, decoder,
                                                    batch_size=args.holdout_batch_size, bf16=args.bf16,
                                                    retrieval_batch_size=args.retrieval_batch_size, metrics=metrics,
                                                    progress=progress if rank == 0 else None, prepare=prepare,
                                                    prefetch_workers=args.prefetch_workers, sync=sync, **v2)
                metrics['holdout_endpoints'] = len(holdout)
                metrics['holdout_batch_size'] = args.holdout_batch_size
                metrics['holdout_batches'] = math.ceil(len(holdout_shard) / args.holdout_batch_size)
            elif rank == 0 and holdout is not None:
                progress.phase('holdout')
                metrics['holdout_loss'] = run_split(holdout, cache, args.model, towers, decoder,
                                                    batch_size=args.holdout_batch_size, bf16=args.bf16,
                                                    retrieval_batch_size=args.retrieval_batch_size, metrics=metrics, progress=progress, prepare=prepare,
                                                    prefetch_workers=args.prefetch_workers, **v2)
                metrics['holdout_endpoints'] = len(holdout)
                metrics['holdout_batch_size'] = args.holdout_batch_size
                metrics['holdout_batches'] = math.ceil(len(holdout) / args.holdout_batch_size)
            if rank == 0:
                progress.phase('checkpoint')
                save_epoch(run, towers, backbone, optimizer, epoch, config)
                # The retained epoch checkpoint supersedes the mid-epoch one.
                (run / 'mid.pt').unlink(missing_ok=True)
            if rank == 0:
                progress.phase('epoch_complete')
                metrics['optimizer_steps'] = progress.step
                with (run / "epoch_metrics.jsonl").open("a") as output:
                    output.write(json.dumps(metrics, allow_nan=False) + "\n")
                print(json.dumps(metrics, allow_nan=False), flush=True)
            if world > 1:
                dist.barrier()
        if world > 1:
            dist.destroy_process_group()
        progress.finish()



if __name__ == '__main__':
    main()
