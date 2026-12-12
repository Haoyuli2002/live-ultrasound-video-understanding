"""v2 streaming history: a recurrent long memory updated once per completed 24 s chunk.

v1 (uniform64_24+4) rebuilds the long prefix at every decision from up to 64 uniformly sampled frames.
v2 keeps one question-independent memory per video:

    m_1 = LongQFormer(chunk_1)
    m_n = m_{n-1} + g * (LongQFormer(chunk_n, m_{n-1}) - m_{n-1})      g = sigmoid(per-query gate)

The long Q-Former's 128 learned queries cross-attend to the 24 x P frame tokens of the new chunk and to
the previous memory (projected into the visual width, with a type embedding). Memory lives in the
Q-Former hidden width; the existing long output projection turns it into the 128 LLM prefix tokens.

At decision second `last` (= floor(current_time)), the memory covers the chunks [0, 24 n) with
n = last // 24, i.e. every chunk whose frames are all observed strictly before `last`. The recent
window is unchanged from v1 in the default 'slide' mode (24 short + 4 direct frames ending at `last`).
In 'reset' mode the short window starts at the end of the memory (24 n) instead, so short and long
never overlap; the newest raw frames are always kept.

Training groups videos of similar length and merges their decisions in time order. A microbatch rolls
the memories of its videos together (one batched pass per chunk) up to their latest decisions; gradients flow through the last `grad_chunks` updates before the earliest
decision of that video in the microbatch (truncated backpropagation), earlier updates run without
gradients. The no-gradient part gives exactly the same values as a full rollout.
"""
from collections import OrderedDict
import math
import threading

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from .answer import DecisionContext
from .qformer import EventQFormers

CHUNK = 24
SHORT_MODES = ('slide', 'reset')


def memory_chunks(last):
    """Number of completed chunks whose frames all precede decision second `last`."""
    return max(0, int(last)) // CHUNK


def recent_bounds(last, recent_window, raw_recent_frames, short_mode='slide'):
    if short_mode not in SHORT_MODES:
        raise ValueError(f"Unknown short mode {short_mode!r}")
    first = max(0, last + 1 - recent_window)
    if short_mode == 'reset':
        # The short window starts where the memory ends; the newest raw frames stay direct inputs.
        first = min(max(first, CHUNK * memory_chunks(last)), max(0, last + 1 - max(1, raw_recent_frames)))
    return first, last


def memory_sources(video_id, n):
    """Prompt/replay description of a memory covering n chunks: one pseudo-event M [0, 24 n)."""
    return (dict(slot=0, video_id=video_id, event_id='M', start_s=0, end_s=CHUNK * n,
                 available_at_s=CHUNK * n, chunks=n, score=None),) if n else ()


def towers_for(cfg, backbone):
    """Q-Former towers matching a saved training config (v2 recurrent memory or v1); restore() loads weights."""
    kwargs = dict(vision_width=backbone.vision_width, llm_width=backbone.llm_width)
    if cfg.get('history_mode') == 'recurrent_memory':
        return RecurrentQFormers.from_instructblip(cfg['qformer'], grad_chunks=cfg['memory_grad_chunks'],
                                                   short_mode=cfg['short_mode'], **kwargs)
    return EventQFormers.from_instructblip(cfg['qformer'], **kwargs)


class ChunkStore:
    """Thread-safe per-video cache of completed chunks [24, P, W], shared by prefetch workers.

    Rows of one video are prepared close together, so each chunk is read from the index once.
    The least recently used videos are dropped beyond `max_bytes` (tensors in flight stay alive)."""

    def __init__(self, max_bytes=4 << 30):
        self.max_bytes = max_bytes
        self.lock = threading.Lock()
        self.videos = OrderedDict()

    def get(self, index, key, n):
        with self.lock:
            entry = self.videos.get(key)
            if entry is None:
                entry = self.videos[key] = (threading.Lock(), [])
            self.videos.move_to_end(key)
        guard, chunks = entry
        with guard:
            while len(chunks) < n:
                k = len(chunks)
                chunks.append(torch.stack([index.frame(t)[1] for t in range(CHUNK * k, CHUNK * (k + 1))]))
            result = tuple(chunks[:n])
        self._evict()
        return result

    def _evict(self):
        with self.lock:
            sizes = {k: sum(c.numel() * c.element_size() for c in v[1]) for k, v in self.videos.items()}
            total = sum(sizes.values())
            while total > self.max_bytes and len(self.videos) > 1:
                key, _ = self.videos.popitem(last=False)
                total -= sizes[key]


def prepare_recurrent_decision(index, row, towers, scorer=None, *, retrieval_batch_size=4, store=None,
                               short_mode='slide'):
    """Example (recent frames, memory chunks, video key, context, target); chunks are shared tensors."""
    now = row['current_time']
    last = min(math.floor(now), index.detector.next_second - 1)
    if last < 0:
        raise ValueError("Decision before the first observed frame")
    n = memory_chunks(last)
    first, last = recent_bounds(last, towers.recent_window, towers.raw_recent_frames, short_mode)
    key = index.video_id
    chunks = (store.get(index, key, n) if store is not None else
              tuple(torch.stack([index.frame(t)[1] for t in range(CHUNK * k, CHUNK * (k + 1))]) for k in range(n)))
    frames = torch.stack([index.frame(t)[1] for t in range(first, last + 1)])
    ctx = DecisionContext(row['question'], row['query_time'], now, first, last, memory_sources(index.video_id, n))
    target = row.get('target')
    if target is None:
        target = '<ANSWER> ' + row['answer'] if row['ready'] else '<WAIT>'
    return frames, chunks, str(key), ctx, target


class RecurrentQFormers(EventQFormers):
    """EventQFormers whose long branch is a recurrent chunk memory (v2)."""

    def __init__(self, config, vision_width, llm_width, *, raw_recent_frames=0, compact_history=True,
                 recent_window=None, grad_chunks=8, short_mode='slide'):
        super().__init__(config, vision_width, llm_width, raw_recent_frames=raw_recent_frames,
                         compact_history=compact_history, recent_window=recent_window)
        if grad_chunks < 1 or short_mode not in SHORT_MODES:
            raise ValueError("Expected grad_chunks >= 1 and a known short mode")
        self.grad_chunks = grad_chunks
        self.short_mode = short_mode
        self.checkpoint_memory = True
        hidden = self.long.queries.shape[-1]
        self.memory_projection = nn.Linear(hidden, config.encoder_width)
        self.memory_type = nn.Parameter(torch.zeros(1, 1, config.encoder_width))
        self.memory_gate = nn.Parameter(torch.zeros(1, self.long.queries.shape[1], 1))

    @classmethod
    def from_instructblip(cls, checkpoint, *, grad_chunks=8, short_mode='slide', **kwargs):
        model = super().from_instructblip(checkpoint, **kwargs)
        model.grad_chunks = grad_chunks
        if short_mode not in SHORT_MODES:
            raise ValueError(f"Unknown short mode {short_mode!r}")
        model.short_mode = short_mode
        return model

    def update_memory(self, memory, chunk):
        """memory [B,Q,H] or None; chunk [B,24,P,V] of observed frames -> new memory [B,Q,H]."""
        if chunk.ndim != 4 or chunk.shape[1] != CHUNK or chunk.shape[-1] != self.visual_projection.in_features:
            raise ValueError(f"Expected [batch, {CHUNK}, patch, vision_width] chunks, got {tuple(chunk.shape)}")
        b = chunk.shape[0]
        tokens = self.visual_projection(chunk.to(self.visual_projection.weight.dtype))
        tokens = tokens + self.frame_positions[:CHUNK, None, :].to(tokens.dtype) + self.event_positions[0].to(tokens.dtype)
        tokens = tokens.flatten(1, 2)
        if memory is not None:
            previous = self.memory_projection(memory.to(self.memory_projection.weight.dtype)) + self.memory_type
            tokens = torch.cat((tokens, previous.to(tokens.dtype)), dim=1)
        mask = torch.ones(tokens.shape[:2], dtype=torch.long, device=tokens.device)
        encoded = self.long.encoder(query_embeds=self.long.queries.expand(b, -1, -1),
                                    encoder_hidden_states=tokens, encoder_attention_mask=mask,
                                    return_dict=True).last_hidden_state
        if memory is None:
            return encoded
        gate = torch.sigmoid(self.memory_gate).to(encoded.dtype)
        return memory.to(encoded.dtype) + gate * (encoded - memory.to(encoded.dtype))

    def rollout(self, chunks, needed, device):
        """Memory after each count in `needed` for one video's chunks (sequence of [24,P,V])."""
        return self.rollout_many([(chunks, needed)], device)[0]

    def rollout_many(self, videos, device):
        """videos: (chunks, needed counts) per video. Memories of all videos advance together, one batched
        long Q-Former pass per chunk step. Per video, updates before `start` run without gradients;
        `start` keeps `grad_chunks` updates before its earliest needed count and at most
        2 * grad_chunks updates in total. Returns {count: memory [Q,H]} per video."""
        grad = torch.is_grad_enabled()
        tops, starts = [], []
        for chunks, needed in videos:
            top = max(needed)
            if top > len(chunks):
                raise ValueError("A decision needs more chunks than were prepared")
            positive = [n for n in needed if n > 0]
            tops.append(top)
            starts.append(max(0, min(positive) - self.grad_chunks, top - 2 * self.grad_chunks) if positive else top)
        memory = [None] * len(videos)
        states = [{} for _ in videos]
        for k in range(max(tops, default=0)):
            active = [v for v in range(len(videos)) if tops[v] > k]
            for differentiable in (False, True):
                ids = [v for v in active if (k >= starts[v]) == differentiable]
                if not ids:
                    continue
                with torch.set_grad_enabled(grad and differentiable):
                    chunk = torch.stack([videos[v][0][k] for v in ids]).to(device, non_blocking=True)
                    previous = None if k == 0 else torch.stack([memory[v] for v in ids])
                    if grad and differentiable and self.checkpoint_memory:
                        # Keep only each update's output; recompute its activations during backward.
                        new = checkpoint(self.update_memory, previous, chunk, use_reentrant=False)
                    else:
                        new = self.update_memory(previous, chunk)
                for j, v in enumerate(ids):
                    memory[v] = new[j]
                    if k + 1 in videos[v][1]:
                        states[v][k + 1] = new[j]
        return states

    def read_memory(self, memory):
        """[B,Q,H] memory (or None for an empty history) -> long prefix and mask."""
        return self.long.output_projection(memory)

    def recurrent_prefix(self, recent, recent_mask, memories):
        """memories: one [Q,H] tensor or None per example."""
        b = recent.shape[0]
        queries, width = self.long.queries.shape[1], self.long.output_projection.out_features
        long = recent.new_zeros(b, queries, width, dtype=self.long.output_projection.weight.dtype)
        long_mask = torch.zeros(b, queries, dtype=torch.bool, device=recent.device)
        present = [i for i, m in enumerate(memories) if m is not None]
        if present:
            read = self.read_memory(torch.stack([memories[i] for i in present]))
            long = long.to(read.dtype).index_copy(0, torch.tensor(present, device=recent.device), read)
            long_mask[present] = True
        short, short_mask = self.encode_short(recent, recent_mask)
        return torch.cat((long.to(short.dtype), short), dim=1), torch.cat((long_mask, short_mask), dim=1)


def recurrent_batch_prefix(examples, towers):
    """Visual prefixes for prepared v2 examples; each video's memory is rolled once for all its examples."""
    frames, chunks, keys, _, _ = zip(*examples)
    device = towers.visual_projection.weight.device
    b = len(examples)
    t = max(len(x) for x in frames)
    recent = frames[0].new_zeros((b, t, *frames[0].shape[1:]), device=device)
    recent_mask = torch.zeros(b, t, dtype=torch.bool, device=device)
    for i, clip in enumerate(frames):
        recent[i, :len(clip)].copy_(clip)
        recent_mask[i, :len(clip)] = True
    memories = [None] * b
    groups = {}
    for i, key in enumerate(keys):
        if chunks[i]:
            groups.setdefault(key, []).append(i)
    videos = [(chunks[max(m, key=lambda i: len(chunks[i]))], {len(chunks[i]) for i in m}) for m in groups.values()]
    for members, states in zip(groups.values(), towers.rollout_many(videos, device)):
        for i in members:
            memories[i] = states[len(chunks[i])]
    return towers.recurrent_prefix(recent, recent_mask, memories)


def recurrent_batch_loss(examples, towers, decoder, *, endpoint_weights=None, loss_sums=None, ce_sums=None):
    """Like train.batch_loss with the v2 prefix."""
    prefix, mask = recurrent_batch_prefix(examples, towers)
    contexts, targets = [e[3] for e in examples], [e[4] for e in examples]
    return decoder.alignment_loss(prefix, mask, contexts, targets, average_endpoints=True,
                                  endpoint_weights=endpoint_weights, loss_sums=loss_sums, ce_sums=ce_sums)


class StreamingMemory:
    """Inference-side state for one video: advance second by second, update once per completed chunk.

    `index` is anything with frame(t) -> (pts, [P,V]) and video_id (an EventIndex, or GPU-resident frames).
    Decisions must not go back in time; if they do, the memory is rebuilt from the start so it stays causal."""

    def __init__(self, towers, device=None):
        self.towers = towers
        self.device = device if device is not None else towers.visual_projection.weight.device
        self.memory, self.chunks = None, 0

    @torch.no_grad()
    def advance(self, index, last):
        n = memory_chunks(last)
        if n < self.chunks:
            self.memory, self.chunks = None, 0
        while self.chunks < n:
            k = self.chunks
            chunk = torch.stack([index.frame(t)[1] for t in range(CHUNK * k, CHUNK * (k + 1))])
            self.memory = self.towers.update_memory(self.memory, chunk.to(self.device).unsqueeze(0))
            self.chunks += 1
        return self.memory

    @torch.no_grad()
    def at(self, index, last):
        """Visual prefix [1,L,D], mask [1,L], recent window (first, last) and sources at decision second `last`."""
        memory = self.advance(index, last)
        first, last = recent_bounds(last, self.towers.recent_window, self.towers.raw_recent_frames,
                                    self.towers.short_mode)
        recent = torch.stack([index.frame(t)[1] for t in range(first, last + 1)]).to(self.device).unsqueeze(0)
        mask = torch.ones(recent.shape[:2], dtype=torch.bool, device=self.device)
        prefix, prefix_mask = self.towers.recurrent_prefix(recent, mask, [None if memory is None else memory[0]])
        return prefix, prefix_mask, first, last, memory_sources(index.video_id, self.chunks)

    def prefix(self, index, now):
        last = min(math.floor(now), index.detector.next_second - 1)
        return self.at(index, last)[:2]
