"""Generate causal StreamRAG-style event boundaries and visual evidence on the frozen holdout."""
import argparse
import base64
import io
import json
import math
from pathlib import Path
import sqlite3

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from decord import VideoReader, cpu
from safetensors import safe_open
from transformers.models.internvl.configuration_internvl import InternVLVisionConfig
from transformers.models.internvl.modeling_internvl import InternVLVisionModel


def load_encoder(path):
    config = InternVLVisionConfig(**json.loads((path / "config.json").read_text())["vision_config"])
    config._attn_implementation = "sdpa"
    weights = json.loads((path / "model.safetensors.index.json").read_text())["weight_map"]
    state = {}
    selected = {k: shard for k, shard in weights.items() if k.startswith("vision_tower.")}
    for shard in set(selected.values()):
        with safe_open(path / shard, framework="pt") as source:
            for k in selected:
                if selected[k] == shard:
                    state[k.removeprefix("vision_tower.")] = source.get_tensor(k)
    with torch.device("meta"):
        model = InternVLVisionModel(config)
    model.load_state_dict(state, strict=True, assign=True)
    return model.to("cuda", dtype=torch.bfloat16).eval()


def segment(similarity, n, duration):
    # similarity[j] compares samples j and j+1. Clip end is exclusive.
    start = 0
    events = []
    for now in range(7, n):
        left = max(start, now - 7)
        if now - left < 7:
            continue
        c = similarity[left:now]
        depths = np.zeros(len(c))
        candidates = []
        for j in range(1, len(c) - 1):
            if c[j] <= c[j-1] and c[j] <= c[j+1] and (c[j] < c[j-1] or c[j] < c[j+1]):
                candidates.append(j)
            lo = hi = j
            while lo > 0 and c[lo-1] >= c[lo]:
                lo -= 1
            while hi + 1 < len(c) and c[hi+1] >= c[hi]:
                hi += 1
            depths[j] = (c[lo] + c[hi]) / 2 - c[j]
        threshold = float(depths.mean() + 0.7 * depths.std())
        if not candidates:
            continue
        j = max(candidates, key=lambda i: depths[i])
        if depths[j] > threshold:
            end = left + j + 1
            events.append(dict(start_s=start, end_s=end, available_at_s=now, depth=float(depths[j]),
                               threshold=threshold, similarity=float(c[j]), close_reason="valley"))
            start = end
    events.append(dict(start_s=start, end_s=duration, available_at_s=duration, close_reason="eof"))
    return events


@torch.inference_mode()
def process(path, model, ref, out, vid):
    reader = VideoReader(str(path), ctx=cpu(0), num_threads=3)
    stamps = reader.get_frame_timestamp(np.arange(len(reader)))
    duration = float(stamps[-1, 1])
    samples = np.arange(math.ceil(duration))
    indices = np.searchsorted(stamps[:, 0], samples, side="right") - 1
    if indices.min() < 0:
        raise ValueError(f"{vid}: first frame unavailable at zero")
    means = torch.tensor([0.485, 0.456, 0.406], device="cuda")[None, :, None, None]
    std = torch.tensor([0.229, 0.224, 0.225], device="cuda")[None, :, None, None]
    vectors = []
    thumbs = []
    for batch in range(0, len(indices), 8):
        frames = reader.get_batch(indices[batch:batch+8]).asnumpy()
        pixels = []
        for rgb in frames:
            im = Image.fromarray(rgb)
            pixels.append(np.asarray(im.resize((448, 448), Image.Resampling.BICUBIC)))
            im.thumbnail((320, 210))
            jpeg = io.BytesIO()
            im.save(jpeg, format="JPEG", quality=74)
            thumbs.append(jpeg.getvalue())
        x = torch.from_numpy(np.stack(pixels)).permute(0,3,1,2).to("cuda", dtype=torch.float32)
        x = ((x / 255 - means) / std).bfloat16()
        cls = model(pixel_values=x).last_hidden_state[:,0].float()
        vectors.append(F.normalize(cls, dim=-1).cpu())
    features = torch.cat(vectors)
    sims = (features[1:] * features[:-1]).sum(dim=1).double().numpy()
    if not np.isfinite(sims).all():
        raise ValueError(f"{vid}: nonfinite CLS similarity")
    events = segment(sims, len(samples), duration)
    with sqlite3.connect((ref / (vid + ".sqlite")).resolve(strict=True).as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        original = db.execute("SELECT start,end FROM events ORDER BY start").fetchall()
    result = dict(id=vid, duration_s=duration, sampled_frames=len(samples), events=events,
                  baseline_intervals=original, similarity=sims.tolist())
    (out / (vid + ".json")).write_text(json.dumps(result))
    pics = {str(i):base64.b64encode(thumbs[i]).decode("ascii") for i in range(len(thumbs))}
    (out / (vid + ".thumbs.json")).write_text(json.dumps(pics))
    print(vid, len(samples), len(events), len(original), flush=True)


def process_qwen(ref, out, vid):
    with sqlite3.connect((ref / (vid + ".sqlite")).resolve(strict=True).as_uri() + "?mode=ro&immutable=1", uri=True) as db:
        identity, shape, duration = db.execute("SELECT identity,shape,eof FROM stream").fetchone()
        if "Qwen3.5-9B" not in identity or json.loads(shape) != [64, 4096]:
            raise ValueError(f"Unexpected encoder in {vid}")
        vectors = []
        for sec, raw in db.execute("SELECT second,pooled FROM frames ORDER BY second"):
            x = np.frombuffer(raw, dtype=np.float64)
            if sec != len(vectors) or x.shape != (4096,) or np.linalg.norm(x) == 0:
                raise ValueError(f"Invalid cached pooled frame {vid} at {sec}")
            vectors.append(x / np.linalg.norm(x))
    x = np.stack(vectors)
    sims = np.einsum("ij,ij->i",x[1:],x[:-1])
    if len(x) != math.ceil(duration) or not np.isfinite(sims).all():
        raise ValueError(f"Incomplete Qwen index for {vid}")
    events = segment(sims, len(x), duration)
    (out/(vid+".qwen.json")).write_text(json.dumps(dict(id=vid, duration_s=duration,
        sampled_frames=len(x), events=events, similarity=sims.tolist())))
    print(vid, len(events), flush=True)


def main():
    p = argparse.ArgumentParser()
    for name in ("map", "model", "indexes", "out"):
        p.add_argument("--"+name, required=True, type=Path)
    p.add_argument("--qwen-only", action="store_true", help="Apply the same rule to frozen 9B pooled features in SQLite")
    args = p.parse_args()
    args.out.mkdir(exist_ok=True, parents=True)
    if args.qwen_only:
        for vid in json.loads(args.map.read_text()):
            process_qwen(args.indexes,args.out,vid)
        return
    model = load_encoder(args.model)
    for vid, filename in json.loads(args.map.read_text()).items():
        process(Path(filename), model, args.indexes, args.out, vid)


if __name__ == "__main__":
    main()
