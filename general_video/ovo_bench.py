"""Evaluate the retrieved-history Q-Former on the released OVO timestamp probes."""
import argparse
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
import fcntl
import hashlib
from itertools import groupby
import json
import math
from pathlib import Path
import re
import sys
import tempfile
from types import SimpleNamespace

from event_retrieval.workspaces import GENERAL_RUNS, OVO, within


def write_json(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False))
    tmp.replace(path)


def load_probes(official):
    sys.path.insert(0, str(official.resolve()))
    from constant import BACKWARD_TASKS, REAL_TIME_TASKS, FORWARD_TASKS
    from utils.OVOBench import OVOBenchOffline
    template = OVOBenchOffline(None)
    rows = json.loads((official / 'data/ovo_bench_new.json').read_text())
    by_video = defaultdict(list)
    gold = {}
    for row in rows:
        task = row['task']
        forward = task in FORWARD_TASKS
        if not forward and task not in BACKWARD_TASKS + REAL_TIME_TASKS:
            raise ValueError(f'Unsupported task {task}')
        for i, probe in enumerate(row['test_info'] if forward else [row]):
            key = f"{row['id']}/{i}"
            if key in gold:
                raise ValueError(f'Duplicate probe {key}')
            now = float(probe['realtime'])
            if not math.isfinite(now) or now < 0:
                raise ValueError(f'Invalid timestamp {key}')
            prompt = template.build_prompt(task, row.get('question'), row.get('options'), row, i)
            by_video[row['video']].append(dict(key=key, at=now, prompt=prompt, task=task,
                                              options=len(row.get('options', []))))
            gold[key] = (row, i)
    for probes in by_video.values():
        probes.sort(key=lambda p: p['at'])
    return rows, by_video, gold


def normalise(probe, decision):
    if decision['action'] != 'ANSWER':
        return None
    body = decision['answer'].strip()
    if probe['task'] in ('SSR', 'CRR'):
        match = re.fullmatch(r'(yes|no|y|n)[.!]?', body, re.I)
        return match[1].capitalize() if match else None
    if probe['task'] == 'REC':
        match = re.fullmatch(r'([0-9]+)[.]?', body)
        return match[1] if match else None
    match = re.fullmatch(r'\(?([A-Z])\)?[.]?', body, re.I)
    if match and ord(match[1].upper()) - ord('A') < probe['options']:
        return match[1].upper()
    return None


@contextmanager
def frame_store(video, name, backbone, cache_dir, tmp):
    """Per-video 1 FPS frame index. With cache_dir it persists across runs and checkpoints: frames are
    encoded once and reused; a later run only encodes seconds beyond what is cached. An exclusive lock
    keeps concurrent evaluations of the same video from writing the same index."""
    from event_retrieval.index import EventIndex
    from event_retrieval.replay import index_source
    if cache_dir is None:
        with tempfile.TemporaryDirectory(dir=tmp) as folder, closing(
                EventIndex(Path(folder) / 'frames.sqlite', video.stem, str(video))) as index:
            yield index
        return
    # The decoder is part of the identity: PyAV frame choice may differ from the decord training cache.
    source = index_source(video, Path(backbone.model_path)) + ['ovo-pyav-floor-pts']
    key = re.sub(r'[^A-Za-z0-9._-]', '_', name)
    cache_dir.mkdir(parents=True, exist_ok=True)
    with (cache_dir / (key + '.lock')).open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        with closing(EventIndex(cache_dir / (key + '.sqlite'), name, source)) as index:
            yield index


def cache_root(model_path):
    """Shared OVO frame cache, one directory per encoder snapshot and preprocessing version."""
    tag = hashlib.sha256(f'{Path(model_path).resolve()}|qwen-pad256-1fps-v1|pyav'.encode()).hexdigest()[:16]
    return OVO / 'frame_cache' / tag


def infer_video(video, probes, backbone, towers, decoder, tmp, history_frames=None, name=None, cache_dir=None):
    import av
    import torch
    from event_retrieval.answer import DecisionContext
    from event_retrieval.index import EventIndex
    from event_retrieval.replay import frame_pixels
    from event_retrieval.retrieve import QuestionSession, QwenRelevance
    from event_retrieval.uniform_history import uniform_history

    scored = []
    with frame_store(video, name or video.stem, backbone, cache_dir, tmp) as index, closing(av.open(str(video))) as media, \
            torch.inference_mode(), torch.autocast('cuda', dtype=torch.bfloat16):
        stream = media.streams.video[0]
        stream.thread_type = 'AUTO'
        stream.codec_context.thread_count = 3
        frames = (f for f in media.decode(stream) if f.pts is not None)
        first = next(frames)
        origin = first.pts * first.time_base
        following, observed = first, None
        eof = index.eof  # a fully cached video needs no decoding at all
        for now, group in groupby(probes, key=lambda p: p['at']):
            while index.detector.next_second <= math.floor(now) and index.eof is None:
                seconds, pixels, timestamps = [], [], []
                for second in range(index.detector.next_second,
                                    min(index.detector.next_second + 16, math.floor(now) + 1)):
                    while following is not None and following.pts * following.time_base - origin <= second:
                        observed, following = following, next(frames, None)
                    pts = float(observed.pts * observed.time_base - origin)
                    if following is None:
                        frame_duration = getattr(observed, 'duration', 0) or 0
                        eof = pts + (float(frame_duration * observed.time_base) if frame_duration
                                     else 1 / float(stream.average_rate or 25))
                        if second >= eof:
                            break
                    seconds.append(second)
                    pixels.append(frame_pixels(observed.to_image()))
                    timestamps.append(pts)
                if pixels:
                    features = backbone.encode_frames(torch.stack(pixels).unsqueeze(2))[:, 0].cpu()
                    index.push_many(zip(seconds, timestamps, features))
                if eof is not None and eof <= now and index.detector.next_second >= math.ceil(eof):
                    index.finish(eof)
            at = min(now, eof) if eof is not None else now
            tick = at if index.eof == at else math.floor(at)
            last = min(math.floor(at), index.detector.next_second - 1)
            start = max(0, last + 1 - towers.recent_window)
            recent = torch.stack([index.frame(t)[1] for t in range(start, last + 1)])
            short, short_mask = towers.encode_short(recent.unsqueeze(0).to('cuda'))
            if history_frames:
                # Retrieval-free variant, identical to training: uniform frames before the recent window.
                events, valid, sources = uniform_history(index, start, history_frames)
                long_prefix, long_mask = towers.encode_long(events.to('cuda'), valid.to('cuda'))
            for p in group:
                if history_frames:
                    prefix, hmask, srcs = long_prefix, long_mask, tuple(sources)
                else:
                    retrieval = QuestionSession(index, p['prompt'], QwenRelevance(backbone), towers,
                                                retrieval_batch_size=8)
                    history = retrieval.at(tick)
                    prefix, hmask, srcs = history.prefix, history.mask, tuple(history.sources)
                context = DecisionContext(p['prompt'], at, at, start, last, srcs)
                visual = torch.cat((prefix, short), dim=1)
                mask = torch.cat((hmask, short_mask), dim=1)
                decision = decoder.generate(visual[0], mask[0], context, max_new_tokens=40)
                scored.append(dict(key=p['key'], at=now, observed_until=at, action=decision['action'],
                                   raw=decision['text'], response=normalise(p, decision)))
    return scored


def score(rows, gold, predictions, out):
    from constant import BACKWARD_TASKS, REAL_TIME_TASKS, FORWARD_TASKS
    from utils.OVOBenchScore import OVOBenchOfflineScore
    if set(gold) != set(predictions):
        raise ValueError(f'Incomplete predictions: {len(predictions)} of {len(gold)}')
    formatted = dict(backward=[], realtime=[], forward=[])
    for row in rows:
        if row['task'] in FORWARD_TASKS:
            for i, probe in enumerate(row['test_info']):
                probe['response'] = predictions[f"{row['id']}/{i}"]['response']
            formatted['forward'].append(row)
        else:
            group = 'backward' if row['task'] in BACKWARD_TASKS else 'realtime'
            formatted[group].append(dict(id=row['id'], video=row['video'], task=row['task'],
                                         question=row['question'], ground_truth=chr(65+row['gt']),
                                         response=predictions[f"{row['id']}/0"]['response']))
    scorer = OVOBenchOfflineScore(SimpleNamespace(model='EventRetrieval'), formatted)
    metrics = {}
    for group, records in formatted.items():
        get = scorer.calculate_score_forward if group == 'forward' else scorer.calculate_score_backward_realtime
        _, tasks = get(records)
        metrics[group] = {k: 100 * sum(v) / len(v) for k, v in tasks.items()}
        expected = {'backward': BACKWARD_TASKS, 'realtime': REAL_TIME_TASKS, 'forward': FORWARD_TASKS}[group]
        if set(tasks) != set(expected):
            raise ValueError(f'Missing task group {group}')
    averages = {g: sum(v.values())/len(v) for g, v in metrics.items()}
    write_json(out/'official_results.json', formatted)
    write_json(out/'scores.json', dict(tasks=metrics, groups=averages, overall=sum(averages.values())/3,
                                       probes=len(gold), unscored_format_or_wait=sum(
                                           r['response'] is None for r in predictions.values())))
    scorer.score()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=['audit','infer','score'])
    parser.add_argument('--official', type=Path, default=OVO/'official')
    parser.add_argument('--media', type=Path, default=OVO/'ovo_bench_source_fec29e3/src_videos')
    parser.add_argument('--run', type=Path, help='General-video experiment containing fit/')
    parser.add_argument('--epoch', type=int, default=1)
    parser.add_argument('--shards', type=int, default=1)
    parser.add_argument('--shard', type=int, default=0)
    parser.add_argument('--no-frame-cache', action='store_true',
                        help='Encode into a temporary index instead of the shared persistent OVO frame cache')
    args = parser.parse_args()
    try:
        args.official = within(args.official, OVO)
        args.media = within(args.media, OVO)
        if args.mode != 'audit':
            if args.run is None or args.epoch < 1:
                parser.error('infer and score require --run and a positive epoch')
            run = within(args.run, GENERAL_RUNS)
            args.fit = within(run/'fit', run)
            checkpoint = within(args.fit/f'epoch_{args.epoch:04d}.pt', args.fit)
            args.output = within(run/'ovo'/f'epoch_{args.epoch:04d}', run)
            cfg = json.loads(within(args.fit/'config.json', args.fit).read_text())
            if cfg.get('data_domain') != 'general_video':
                parser.error('Expected a general-video training configuration')
    except ValueError as error:
        parser.error(str(error))
    rows, videos, gold = load_probes(args.official)
    names = sorted(videos)
    absent = [name for name in names if not (args.media/name).is_file()]
    if absent:
        raise FileNotFoundError(absent[:5])
    if not 0 <= args.shard < args.shards:
        parser.error('Invalid shard')
    if args.mode == 'audit':
        print(json.dumps(dict(videos=len(names), records=len(rows), probes=len(gold),
                              tasks=Counter(p['task'] for group in videos.values() for p in group))))
        return
    args.output.mkdir(exist_ok=True,parents=True)
    files = [args.output / f'video_{i:04d}.json' for i in range(len(names))]
    if args.mode == 'score':
        predictions = {}
        for name, path in zip(names, files):
            data = json.loads(path.read_text())
            if data['video'] != name:
                raise ValueError(path)
            for p in data['probes']:
                if p['key'] in predictions:
                    raise ValueError(p['key'])
                predictions[p['key']] = p
        score(rows,gold,predictions,args.output)
        return
    from lavis.models.streamready.backbone_qwen3_5 import Qwen35Backbone
    from event_retrieval.answer import AnswerDecoder
    from event_retrieval.checkpoint import restore
    from event_retrieval.qformer import EventQFormers
    model = Qwen35Backbone(Path(cfg['model'])).to('cuda').eval()
    decoder = AnswerDecoder(model)
    towers = EventQFormers.from_instructblip(cfg['qformer'],vision_width=model.vision_width,
                                             llm_width=model.llm_width).to('cuda').eval()
    restore(checkpoint,towers,model,config=cfg)
    for i in range(args.shard,len(names),args.shards):
        video = names[i]
        if files[i].is_file():
            continue
        result = infer_video(args.media/video, videos[video], model, towers, decoder, args.output,
                             history_frames=cfg.get('history_frames'), name=video,
                             cache_dir=None if args.no_frame_cache else cache_root(cfg['model']))
        write_json(files[i], dict(video=video, probes=result))
        print(f'{video}: {len(result)} probes complete', flush=True)


if __name__ == '__main__':
    main()
