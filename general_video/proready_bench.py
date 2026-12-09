"""ProReady-QA (StreamReady, CVPR 2026) continuous-replay evaluation for the uniform-history Q-Former.

Protocol
- Frames: the released 1 FPS stream, one image per second (MovieNet: VStream-QA keyframes in
  (shot, img) order; Ego4D: frame%06d.jpg). Image i is second i; counts must equal frames_manifest.json.
- Each question is asked at question_timestamp. From then on the model decides once per second
  (--stride) on the causal stream: recent window + uniformly sampled history, exactly as in training.
  The first <ANSWER> fixes answer_time and the generated answer. A question still waiting at the last
  frame is forced to answer there (served at end of stream, which ARS scores as late).
- Turns are evaluated independently at their own ask time; the model keeps no dialogue memory.
- The StreamReady readiness cue "Answer whenever you are ready." is appended, as in the official config.
- Scoring uses the StreamReady code unchanged: answers_match (normalised exact match, a lower bound for
  free-form answers) and compute_ars (ARS, Accuracy, effective accuracy = Acc x ARS), dialogues averaged.

Only the WAIT/ANSWER token is computed for waiting questions (first-token argmax over the two tags, the
same choice greedy generate() makes); answer text is generated only for questions that answer.
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import re
import time

from event_retrieval.workspaces import GENERAL, GENERAL_RUNS, within

PROREADY = GENERAL / 'benchmarks/proready'
SOURCES = {'movienet': 'proready_qa_movienet.json', 'ego4d': 'proready_qa_ego4d.json'}
FRAME_DIRS = {'movienet': 'movienet_frames', 'ego4d': 'ego4d_frames'}
CUE = "Answer whenever you are ready."
PREPROCESS = 'qwen-pad256-1fps-v1'


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, indent=1))
    tmp.replace(path)


def load_questions(annotations, sources):
    manifest = json.loads((annotations / 'frames_manifest.json').read_text())
    videos = defaultdict(list)
    for source in sources:
        for r in json.loads((annotations / SOURCES[source]).read_text()):
            if r['source'] != source or not r['evidence_start'] > r['question_timestamp']:
                raise ValueError(r['id'])
            videos[r['video_id']].append(r)
    for v in videos.values():
        v.sort(key=lambda r: (r['question_timestamp'], r['id']))
    return dict(videos), manifest


def frame_files(frames, source, video_id, expected):
    """1 FPS images of one video in stream order; refuses a count that disagrees with the manifest."""
    folder = frames / FRAME_DIRS[source] / video_id
    names = [p for p in folder.iterdir() if p.suffix.lower() in ('.jpg', '.jpeg', '.png')]
    shot = re.compile(r'shot_(\d+)_img_(\d+)\.')
    numbered = re.compile(r'(?:frame)?(\d+)\.')
    if all(shot.match(p.name) for p in names):
        names.sort(key=lambda p: tuple(map(int, shot.match(p.name).groups())))
    elif all(numbered.match(p.name) for p in names):
        names.sort(key=lambda p: int(numbered.match(p.name)[1]))
    else:
        raise ValueError(f'{folder}: unrecognised frame names')
    if len(names) != expected:
        raise ValueError(f'{folder}: {len(names)} frames, manifest says {expected}')
    return names


def cache_root(model_path):
    tag = hashlib.sha256(f'{Path(model_path).resolve()}|{PREPROCESS}|jpeg'.encode()).hexdigest()[:16]
    return PROREADY / 'frame_cache' / tag


@contextmanager
def frame_store(files, video_id, model_path, cache_dir):
    """Persistent per-video feature index (encode once, reuse for every checkpoint), exclusively locked."""
    from event_retrieval.index import EventIndex
    digest = hashlib.sha256('\n'.join(f'{p.name}\t{p.stat().st_size}' for p in files).encode()).hexdigest()
    source = ['proready-jpeg', video_id, len(files), digest, str(Path(model_path).resolve()), PREPROCESS]
    cache_dir.mkdir(parents=True, exist_ok=True)
    with (cache_dir / (video_id + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with closing(EventIndex(cache_dir / (video_id + '.sqlite'), video_id, source)) as index:
            yield index


class Images:
    """CPU side, in DataLoader worker processes: JPEG decode + frame_pixels."""
    def __init__(self, files):
        self.files = files

    def __len__(self):
        return len(self.files)

    def __getitem__(self, i):
        from PIL import Image
        from event_retrieval.replay import frame_pixels
        with Image.open(self.files[i]) as image:
            return frame_pixels(image)


def encode_video(index, files, backbone, workers, batch_size=32):
    import torch
    first = index.detector.next_second
    if index.eof is not None:
        return 0
    # Run dirs set a long TMPDIR, but DataLoader workers pass tensors through AF_UNIX sockets created in the
    # temp dir (108-char path limit). Keep only these sockets on a short node-local path.
    import tempfile
    if len(tempfile.gettempdir()) > 60:
        tempfile.tempdir = '/tmp'
    loader = torch.utils.data.DataLoader(
        torch.utils.data.Subset(Images(files), range(first, len(files))), batch_size=batch_size,
        num_workers=workers, prefetch_factor=4 if workers else None, pin_memory=True)
    second = first
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for pixels in loader:
            features = backbone.encode_frames(pixels.cuda(non_blocking=True).unsqueeze(2))[:, 0].cpu()
            seconds = range(second, second + len(features))
            index.push_many(zip(seconds, map(float, seconds), features))
            second += len(features)
    index.finish(len(files))
    return len(files) - first


def first_actions(decoder, items, batch_size):
    """WAIT/ANSWER for each prompt from one forward pass (last position only)."""
    import torch
    backbone = decoder.backbone
    ids = [backbone.tokenizer.convert_tokens_to_ids(t) for t in ('<WAIT>', '<ANSWER>')]
    out = []
    for i in range(0, len(items), batch_size):
        prompts = [decoder._prompt(v, m, c) for v, m, c in items[i:i + batch_size]]
        length = max(map(len, prompts))
        embeddings = prompts[0].new_zeros(len(prompts), length, prompts[0].shape[-1])
        attention = torch.zeros(embeddings.shape[:2], dtype=torch.long, device=embeddings.device)
        for j, p in enumerate(prompts):
            embeddings[j, -len(p):] = p
            attention[j, -len(p):] = 1
        backbone.model.model.rope_deltas = None
        positions = (attention.cumsum(-1) - 1).masked_fill_(attention == 0, 0)
        logits = backbone.model(inputs_embeds=embeddings, attention_mask=attention, position_ids=positions,
                                use_cache=False, return_dict=True, logits_to_keep=1).logits[:, -1, ids]
        out += ['ANSWER' if a > w else 'WAIT' for w, a in logits.float().tolist()]
    return out


class GPUFrames:
    """Whole-video frame features resident on the GPU; replaces per-tick SQLite reads."""
    def __init__(self, index):
        import torch
        rows = index.db.execute("SELECT second, pts, patches FROM frames ORDER BY second").fetchall()
        if [r[0] for r in rows] != list(range(len(rows))):
            raise ValueError('Frame index has gaps')
        self.video_id, self.dtype, self.shape = index.video_id, index.dtype, index.shape
        self.pts = [r[1] for r in rows]
        self.features = torch.stack([torch.frombuffer(bytearray(r[2]), dtype=index.dtype).view(index.shape)
                                     for r in rows]).cuda()

    def recent(self, start, end):
        return self.features[start:end + 1]

    def history(self, first, max_frames, slot_frames=24):
        """Same tensors and sources as event_retrieval.uniform_history.uniform_history, built on the GPU."""
        import torch
        from event_retrieval.uniform_history import uniform_history_times
        times = uniform_history_times(first, max_frames)
        slots = [times[i:i + slot_frames] for i in range(0, len(times), slot_frames)]
        patches, width = self.shape
        visual = self.features.new_zeros(1, len(slots), slot_frames if slots else 0, patches, width)
        valid = torch.zeros(1, len(slots), visual.size(2), dtype=torch.bool, device=visual.device)
        sources = []
        for i, chunk in enumerate(slots):
            visual[0, i, :len(chunk)] = self.features[chunk]
            valid[0, i, :len(chunk)] = True
            end = chunk[-1] + 1
            sources.append(dict(slot=i, video_id=self.video_id, event_id=f"U{i + 1}", start_s=chunk[0], end_s=end,
                                available_at_s=end, representative_s=chunk[len(chunk) // 2], score=None,
                                sample_seconds=list(chunk), source_pts_s=[self.pts[t] for t in chunk]))
        return visual, valid, sources


def replay_video(index, questions, backbone, towers, decoder, history_frames, *, stride, batch_size,
                 max_new_tokens):
    import torch
    from event_retrieval.answer import DecisionContext
    frames = GPUFrames(index)
    last_second = index.detector.next_second - 1
    asked = [min(math.ceil(q['question_timestamp']), last_second) for q in questions]
    pending = sorted(range(len(questions)), key=lambda i: asked[i])
    open_, done, decisions = [], {}, 0
    ticks = sorted(set(range(min(asked), last_second + 1, stride)) | set(asked) | {last_second})
    with torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        for t in ticks:
            while pending and asked[pending[0]] <= t:
                open_.append(pending.pop(0))
            if not open_:
                continue
            start = max(0, t + 1 - towers.recent_window)
            short, short_mask = towers.encode_short(frames.recent(start, t).unsqueeze(0))
            events, valid, sources = frames.history(start, history_frames)
            long_prefix, long_mask = towers.encode_long(events, valid)
            visual = torch.cat((long_prefix, short), dim=1)[0]
            mask = torch.cat((long_mask, short_mask), dim=1)[0]

            def context(i):
                q = questions[i]
                return DecisionContext(f"{q['question']} {CUE}", float(asked[i]), float(t), start, t, tuple(sources))
            final = t == last_second
            actions = ['ANSWER'] * len(open_) if final else first_actions(
                decoder, [(visual, mask, context(i)) for i in open_], batch_size)
            decisions += len(open_)
            answering = [i for i, a in zip(open_, actions) if a == 'ANSWER']
            for j in range(0, len(answering), batch_size):
                chunk = answering[j:j + batch_size]
                generated = decoder.generate_batch([(visual, mask, context(i)) for i in chunk], max_new_tokens,
                                                   force_answer=True)
                for i, g in zip(chunk, generated):
                    done[i] = dict(answer_time=float(t), prediction=g['answer'], raw=g['text'],
                                   finish_reason=g['finish_reason'], forced_at_end=final and t != asked[i])
            open_ = [i for i in open_ if i not in done]
    records = []
    for i, q in enumerate(questions):
        records.append(dict(qa_id=q['id'], video_id=q['video_id'], source=q['source'], task=q['answer_type'],
                            difficulty=q['difficulty'], turn_group=q['dialogue_id'], turn_index=q['turn_index'],
                            question=q['question'], ground_truth=q['answer'],
                            question_timestamp=float(q['question_timestamp']),
                            evidence_start=float(q['evidence_start']), evidence_end=float(q['evidence_end']),
                            **done[i]))
    return records, decisions


def score(records, out):
    from lavis.metrics.ars import compute_ars, format_ars_report
    from lavis.tasks.readiness_vqa import answers_match
    for r in records:
        r['answer_time'] = max(r['answer_time'], r['question_timestamp'])
        r['correct'] = bool(answers_match(r['prediction'], r['ground_truth'], r['task']))
    report = {'all': compute_ars(records)}
    for source in sorted({r['source'] for r in records}):
        report[source] = compute_ars([r for r in records if r['source'] == source])
    report['answer_timing'] = dict(Counter(
        'forced_at_end' if r['forced_at_end'] else 'before_evidence' if r['answer_time'] < r['evidence_start']
        else 'in_window' if r['answer_time'] <= r['evidence_end'] else 'after_window' for r in records))
    write_json(out / 'scores.json', report)
    write_json(out / 'records_scored.json', records)
    for name, summary in report.items():
        if name != 'answer_timing':
            print(f'== {name}\n{format_ars_report(summary)}')
    print('answer timing', report['answer_timing'])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('mode', choices=['audit', 'infer', 'score'])
    parser.add_argument('--annotations', type=Path, default=PROREADY / 'annotations')
    parser.add_argument('--frames', type=Path, default=PROREADY / 'frames')
    parser.add_argument('--sources', nargs='+', choices=sorted(SOURCES), default=['movienet'])
    parser.add_argument('--run', type=Path, help='General-video experiment containing fit/')
    parser.add_argument('--epoch', type=int, default=1)
    parser.add_argument('--stride', type=int, default=1, help='Seconds between readiness decisions')
    parser.add_argument('--batch-size', type=int, default=64, help='Prompts per LLM forward')
    parser.add_argument('--max-new-tokens', type=int, default=48)
    parser.add_argument('--workers', type=int, default=max(1, min(10, len(os.sched_getaffinity(0)) - 2)),
                        help='JPEG decode/preprocess processes feeding the encoder')
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--videos', nargs='*', help='Restrict to these video ids (smoke tests)')
    parser.add_argument('--output-name', default=None, help='Default: proready/epoch_NNNN[_strideS]')
    args = parser.parse_args()
    args.annotations, args.frames = within(args.annotations, PROREADY), within(args.frames, PROREADY)
    videos, manifest = load_questions(args.annotations, args.sources)
    names = sorted(v for v in videos if not args.videos or v in args.videos)
    if args.mode == 'audit':
        for v in names:
            frame_files(args.frames, videos[v][0]['source'], v, manifest[v]['frame_count'])
        print(json.dumps(dict(videos=len(names), questions=sum(len(videos[v]) for v in names),
                              tasks=Counter(q['answer_type'] for v in names for q in videos[v]),
                              frames=sum(manifest[v]['frame_count'] for v in names))))
        return
    if args.run is None or args.epoch < 1 or not 0 <= args.shard < args.shards or args.stride < 1:
        parser.error('infer and score need --run, a positive --epoch/--stride and a valid shard')
    run = within(args.run, GENERAL_RUNS)
    fit = within(run / 'fit', run)
    cfg = json.loads((fit / 'config.json').read_text())
    if cfg.get('data_domain') != 'general_video' or not cfg.get('history_frames'):
        parser.error('Expected a general-video uniform-history configuration')
    name = args.output_name or f'epoch_{args.epoch:04d}' + ('' if args.stride == 1 else f'_stride{args.stride}')
    out = within(run / 'proready' / name, run)
    out.mkdir(parents=True, exist_ok=True)
    if args.mode == 'score':
        records = [r for v in names for r in json.loads((out / f'{v}.json').read_text())['records']]
        score(records, out)
        return
    import torch
    from lavis.models.streamready.backbone_qwen3_5 import Qwen35Backbone
    from event_retrieval.answer import AnswerDecoder
    from event_retrieval.checkpoint import restore
    from event_retrieval.qformer import EventQFormers
    checkpoint = within(fit / f'epoch_{args.epoch:04d}.pt', fit)
    model = Qwen35Backbone(Path(cfg['model'])).to('cuda').eval()
    decoder = AnswerDecoder(model)
    towers = EventQFormers.from_instructblip(cfg['qformer'], vision_width=model.vision_width,
                                             llm_width=model.llm_width).to('cuda').eval()
    restore(checkpoint, towers, model, config=cfg)
    cache = cache_root(cfg['model'])
    for v in names[args.shard::args.shards]:
        target = out / f'{v}.json'
        if target.is_file():
            continue
        questions = videos[v]
        files = frame_files(args.frames, questions[0]['source'], v, manifest[v]['frame_count'])
        began = time.time()
        with frame_store(files, v, cfg['model'], cache) as index:
            encoded = encode_video(index, files, model, args.workers)
            encoded_at = time.time()
            records, decisions = replay_video(index, questions, model, towers, decoder, cfg['history_frames'],
                                              stride=args.stride, batch_size=args.batch_size,
                                              max_new_tokens=args.max_new_tokens)
        write_json(target, dict(video=v, stride=args.stride, cue=CUE, records=records))
        print(json.dumps(dict(video=v, questions=len(questions), frames=len(files), encoded=encoded,
                              encode_s=round(encoded_at - began, 1), decisions=decisions,
                              replay_s=round(time.time() - encoded_at, 1))), flush=True)


if __name__ == '__main__':
    main()
