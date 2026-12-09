"""Prepare immutable per-video SQLite indexes shared by QA runs on scratch."""
from contextlib import ExitStack, closing, contextmanager
from concurrent.futures import ThreadPoolExecutor
from queue import Full, Queue
from threading import Event
from time import monotonic
import bisect
import math
import fcntl
import hashlib
import os
from pathlib import Path
import sqlite3

import numpy as np
from PIL import Image
import torch

from .video_window import source_window
from .causal_decode import CausalReader
from .index import EventIndex, index_identity
from .replay import frame_pixels, index_source


@contextmanager
def _prepare_video(vid, video, cache, shared, model_path, seed_dir):
    source = index_source(video, model_path)
    key = hashlib.sha256(index_identity(vid, source).encode()).hexdigest()
    final = shared / (key + '.sqlite')
    partial = final.with_suffix('.partial')
    local = cache / (vid + '.sqlite')
    with final.with_suffix('.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if final.exists():
            yield None
        else:
            seed = seed_dir / local.name if seed_dir else local
            if not partial.exists() and seed.is_file():
                with closing(EventIndex(seed, vid, source, read_only=True)) as src:
                    with closing(sqlite3.connect(partial)) as dest:
                        src.db.backup(dest)
            with closing(EventIndex(partial, vid, source)) as index:
                yield index
                if index.eof is None:
                    raise ValueError(f"Incomplete index for {vid}")
            os.replace(partial, final)
        with closing(EventIndex(final, vid, source, read_only=True)) as index:
            if index.eof is None:
                raise ValueError(f"Incomplete shared index for {vid}")
        if local.resolve() != final.resolve():
            link = local.with_suffix('.link.tmp')
            link.unlink(missing_ok=True)
            link.symlink_to(final.resolve())
            os.replace(link, local)


def _decode_chunks(video, start, batch_size):
    from decord import VideoReader, cpu, DECORDError

    video, origin, end = source_window(video)
    reader = VideoReader(str(video), ctx=cpu(0), num_threads=1)
    stamps = reader.get_frame_timestamp(np.arange(len(reader)))
    pts = stamps[:, 0].tolist()
    duration = float(stamps[-1, 1])
    if end is not None:
        if end > duration or origin >= duration:
            raise ValueError(f"Window [{origin}, {end}] outside {video} duration {duration}")
        # Include the observed endpoint when it lies on a whole second inside the
        # source. EventIndex requires EOF strictly after the last stored frame.
        duration = end - origin if end == duration else math.nextafter(end - origin, math.inf)
    with ExitStack() as stack:
        fallback = None
        for first in range(start, math.ceil(duration), batch_size):
            meta, pixels = [], []
            for second in range(first, min(first + batch_size, math.ceil(duration))):
                source_time = origin + second
                i = bisect.bisect_right(pts, source_time) - 1
                if i < 0:
                    raise ValueError(f"No observable frame at {second}s")
                if fallback is None:
                    try:
                        rgb = reader[i]
                        image = rgb.asnumpy() if hasattr(rgb, 'asnumpy') else np.asarray(rgb)
                        frame_pts = pts[i]
                    except DECORDError:
                        fallback = stack.enter_context(closing(CausalReader(video, source_time)))
                        print(f'{video.stem}: switching to sequential PTS decoding at {second}s', flush=True)
                if fallback is not None:
                    image, frame_pts = fallback.at(source_time)
                pixels.append(frame_pixels(Image.fromarray(image)))
                local_pts = frame_pts if end is None else max(0.0, min(second, frame_pts - origin))
                meta.append((second, local_pts))
            yield meta, torch.stack(pixels).unsqueeze(2)
    yield duration, None


def _produce(vid, path, start, batch_size, ready, stopped):
    try:
        with closing(_decode_chunks(path, start, batch_size)) as chunks:
            for meta, pixels in chunks:
                while not stopped.is_set():
                    try:
                        ready.put((vid, meta, pixels), timeout=0.2)
                        break
                    except Full:
                        continue
                if stopped.is_set():
                    return
    except Exception as error:
        while not stopped.is_set():
            try:
                ready.put((vid, error, None), timeout=0.2)
                return
            except Full:
                continue


@torch.inference_mode()
def _encode(backbone, pixels):
    start = monotonic()
    features = backbone.encode_frames(pixels)[:, 0].cpu()
    return features, monotonic() - start


def _next_indexes(videos, cache, shared, model_path, seed_dir, on_complete):
    # All slots draw from the same ordered iterator on the coordinator thread.
    for vid, video in videos:
        with _prepare_video(vid, video, cache, shared, model_path, seed_dir) as index:
            if index is not None and index.eof is None:
                yield vid, video, index
        if on_complete is not None:
            on_complete(vid)


def _run_pipeline(slots, backbone, batch_size):
    ready = Queue(maxsize=2)
    stopped = Event()
    active = {}
    pending = None
    started = reported = monotonic()
    wait_time = encode_time = write_time = count = 0
    with ThreadPoolExecutor(len(slots)) as readers, ThreadPoolExecutor(1) as gpu:
        def refill(slot):
            stream = next(slot, None)
            if stream is not None:
                vid, path, index = stream
                producer = readers.submit(_produce, vid, path, index.detector.next_second,
                                          batch_size, ready, stopped)
                active[vid] = slot, index, producer

        try:
            for slot in slots:
                refill(slot)
            while active:
                before = monotonic()
                vid, meta, pixels = ready.get()
                wait_time += monotonic() - before
                if isinstance(meta, Exception):
                    raise meta
                previous, pending = pending, None
                if pixels is not None:
                    pending = vid, meta, gpu.submit(_encode, backbone, pixels)
                if previous is not None:
                    source, timestamps, result = previous
                    features, elapsed = result.result()
                    encode_time += elapsed
                    before = monotonic()
                    active[source][1].push_many((t, pts, f) for (t, pts), f in
                                                zip(timestamps, features, strict=True))
                    write_time += monotonic() - before
                    count += len(timestamps)
                    if monotonic() - reported >= 30:
                        print(f'index pipeline: committed={count} fps={count/(monotonic()-started):.2f} '
                              f'input_wait_s={wait_time:.2f} encode_and_copy_s={encode_time:.2f} '
                              f'sqlite_s={write_time:.2f}', flush=True)
                        reported = monotonic()
                if pixels is None:
                    slot, index, producer = active.pop(vid)
                    producer.result()
                    index.finish(meta)
                    # Advancing publishes and unlocks the finished index before opening another.
                    refill(slot)
        finally:
            stopped.set()


@torch.inference_mode()
def prepare_indexes(rows, cache, shared, model_path, backbone, *, seed_dir=None,
                    parallel_videos=4, encode_batch_size=32, on_complete=None):
    if min(parallel_videos, encode_batch_size) < 1:
        raise ValueError("Expected positive video concurrency and encoder batch size")
    shared.mkdir(parents=True, exist_ok=True)
    videos = {}
    for row in rows:
        video = Path(row['video_path']).resolve(strict=True)
        if videos.setdefault(row['video_id'], video) != video:
            raise ValueError(f"Conflicting paths for video {row['video_id']}")
    # Acquire locks in a consistent order across concurrent training runs.
    ordered = iter(sorted(videos.items()))
    with ExitStack() as stack:
        slots = [stack.enter_context(closing(_next_indexes(ordered, cache, shared, model_path,
                                                           seed_dir, on_complete)))
                 for _ in range(min(parallel_videos, len(videos)))]
        if slots:
            _run_pipeline(slots, backbone, encode_batch_size)
