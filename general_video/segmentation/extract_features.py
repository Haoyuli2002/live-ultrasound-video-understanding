"""Extract 1 FPS Qwen3.5-4B mean-pooled frame vectors for BLIP-Live val videos.

Same features as the 10-video Drift/StreamRAG comparison (frame_pixels -> encode_frames,
FP32 mean over 64 merged patch tokens, 2560 dims). One .npy per video, resumable.
"""
import os
os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
import argparse, json, sys, time
from pathlib import Path
import numpy as np
import torch
from PIL import Image
from decord import VideoReader, bridge, cpu
from event_retrieval.replay import frame_pixels
from lavis.models.streamready.backbone_qwen3_5 import Qwen35Backbone


class Decoded(torch.utils.data.Dataset):
    """CPU side: decode one video and run frame_pixels; runs in DataLoader worker processes."""
    def __init__(self, items):
        self.items = items

    def __len__(self):
        return len(self.items)

    def __getitem__(self, i):
        vid, path = self.items[i]
        torch.set_num_threads(1)
        bridge.set_bridge('native')
        reader = VideoReader(path, ctx=cpu(), num_threads=1)
        stamps = reader.get_frame_timestamp(np.arange(len(reader)))
        assert np.allclose(stamps[:, 0], np.arange(len(reader)), rtol=0, atol=.01), vid
        rgb = reader.get_batch(list(range(len(reader)))).asnumpy()
        return vid, torch.stack([frame_pixels(Image.fromarray(f)) for f in rgb])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--video-map', required=True)
    ap.add_argument('--qwen', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--batch', type=int, default=32, help='frames per GPU encode call')
    ap.add_argument('--workers', type=int, default=max(1, min(10, len(os.sched_getaffinity(0)) - 2)),
                    help='CPU processes for decoding + preprocessing')
    args = ap.parse_args()
    out = Path(args.out); out.mkdir(parents=True, exist_ok=True)
    videos = json.loads(Path(args.video_map).read_text())
    todo = [(v, p) for v, p in sorted(videos.items()) if not (out / f'{v}.npy').exists()]
    print(json.dumps(dict(event='start', total=len(videos), todo=len(todo), workers=args.workers)), flush=True)
    model = Qwen35Backbone(Path(args.qwen)).eval().cuda()
    loader = torch.utils.data.DataLoader(Decoded(todo), batch_size=None, shuffle=False,
                                         num_workers=args.workers, prefetch_factor=4 if args.workers else None,
                                         pin_memory=True, persistent_workers=False)
    t0 = time.time(); done = 0
    with torch.inference_mode():
        for vid, pixels in loader:
            target = out / f'{vid}.npy'
            pooled = []
            for t in range(0, len(pixels), args.batch):
                batch = pixels[t:t + args.batch].cuda(non_blocking=True)
                patches = model.encode_frames(batch.unsqueeze(2))[:, 0].float()
                assert patches.shape[1:] == (64, 2560)
                pooled.append(patches.mean(1).cpu().numpy())
            vectors = np.concatenate(pooled)
            assert len(vectors) == len(pixels) and np.isfinite(vectors).all()
            tmp = out / f'{vid}.tmp.npy'
            np.save(tmp, vectors, allow_pickle=False)
            tmp.rename(target)
            done += 1
            if done % 50 == 0:
                print(json.dumps(dict(new=done, todo=len(todo), elapsed_s=round(time.time() - t0))), flush=True)
    print(json.dumps(dict(event='done', total=len(videos), new=done, elapsed_s=round(time.time() - t0))), flush=True)


if __name__ == '__main__':
    main()
