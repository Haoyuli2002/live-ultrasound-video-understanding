"""Cache frozen Qwen3.5 vision features for every 1 fps decision second.

One file per video: ``<out_dir>/<video_id>.pt`` holding ``feats`` ``[T, 64, 2560]``
(bf16) for seconds ``0 .. T-1`` read from ``frames/<video_id>/<t:05d>.jpg``.
These are the tower's outputs *before* StreamReady's trainable ``vision_proj``,
so caching them does not freeze anything that is trained (upstream does the same
with ``tools/extract_vit_features.py``).

    python -m ultrasound.extract_features --bench-dir ... --out-dir ... --qwen ...
"""
import argparse
import json
import os
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import torch
from PIL import Image

from lavis.models.streamready.backbone_qwen3_5 import Qwen35Backbone
from ultrasound.data import load_splits, stream_length


def _load(path):
    with Image.open(path) as im:
        return im.convert("RGB")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--qwen", required=True)
    ap.add_argument("--image-size", type=int, default=256)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--splits", default="train,val,test")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    wanted = set(args.splits.split(","))
    videos = sorted(v for v, s in load_splits(args.bench_dir).items() if s in wanted)
    bb = Qwen35Backbone(args.qwen, image_size=args.image_size).cuda()
    meta = {"qwen": args.qwen, "image_size": args.image_size,
            "tokens_per_frame": bb.tokens_per_frame(), "vision_width": bb.vision_width}
    with open(os.path.join(args.out_dir, "meta.json"), "w") as f:
        json.dump(meta, f, indent=1)
    pool = ThreadPoolExecutor(args.workers)
    t_start, done = time.time(), 0
    for vi, vid in enumerate(videos):
        dst = os.path.join(args.out_dir, f"{vid}.pt")
        if os.path.exists(dst):
            continue
        T = stream_length(args.bench_dir, vid)
        paths = [os.path.join(args.bench_dir, "frames", vid, f"{t:05d}.jpg") for t in range(T)]
        chunks = []
        # decode the next batch while the GPU encodes the current one
        futs = [pool.submit(_load, p) for p in paths[: args.batch]]
        for start in range(0, T, args.batch):
            imgs = [f.result() for f in futs]
            nxt = paths[start + args.batch: start + 2 * args.batch]
            futs = [pool.submit(_load, p) for p in nxt]
            chunks.append(bb.encode_images(imgs).to(torch.bfloat16).cpu())
        feats = torch.cat(chunks)
        assert feats.shape[0] == T, (vid, feats.shape, T)
        tmp = dst + ".tmp"
        torch.save({"feats": feats, **meta}, tmp)
        os.replace(tmp, dst)
        done += T
        print(f"[{vi + 1}/{len(videos)}] {vid} T={T} {feats.shape} "
              f"{done / max(time.time() - t_start, 1e-6):.1f} frames/s", flush=True)


if __name__ == "__main__":
    main()
