"""Joint StreamReady training on the ultrasound train split, validated each epoch.

Optimisation follows upstream ``train.yaml`` / LAVIS ``linear_warmup_cosine_lr``:
AdamW (0.9, 0.999), lr 2e-5, weight decay 0.05 on weight matrices only, linear
warmup from 1e-8 inside epoch 0, then one cosine value per epoch, 5 epochs.
Upstream warms up for 500 of its ~3,875 updates per epoch (62k samples, batch
16); we keep that fraction of epoch 0 (``--warmup-frac``). bf16 autocast replaces
upstream fp16 AMP (no loss scaler needed). One forward = up to ``--chunk``
questions of one video; ``--accum`` forwards per update.

    python -m ultrasound.train --bench-dir ... --features ... --qwen ... \
        --qformer-init .../instruct_blip_vicuna7b_trimmed.pth --out-dir ... --label-mode real
"""
import argparse
import hashlib
import json
import math
import os
import random
import time

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import torch

from lavis.models.streamready.backbone_qwen3_5 import Qwen35Backbone
from ultrasound.data import build_items, chunk, sample_steps
from ultrasound.metrics import timing_summary
from ultrasound.model import UltrasoundStreamReady

HERE = os.path.dirname(os.path.abspath(__file__))
TAUS = [round(0.05 * i, 2) for i in range(1, 20)]


def source_hashes():
    files = [os.path.join(HERE, f) for f in sorted(os.listdir(HERE)) if f.endswith(".py")]
    files += [os.path.join(HERE, "..", "lavis", "models", "streamready", f)
              for f in ("module.py", "backbone_qwen3_5.py", "readiness.py", "fusion.py",
                        "visual_memory.py", "retrieval.py")]
    files.append(os.path.join(HERE, "..", "lavis", "models", "blip2_models", "Qformer.py"))
    return {os.path.relpath(f, os.path.join(HERE, "..")): hashlib.sha256(open(f, "rb").read()).hexdigest()
            for f in files}


def load_feats(feat_dir, videos):
    out = {}
    for v in videos:
        out[v] = torch.load(os.path.join(feat_dir, f"{v}.pt"), map_location="cpu")["feats"]
    return out


def param_groups(core, wd):
    decay, no_decay = [], []
    for n, p in core.named_parameters():
        if not p.requires_grad:
            continue
        (no_decay if p.ndim < 2 or "bias" in n or "ln" in n or "bn" in n else decay).append(p)
    return [{"params": decay, "weight_decay": wd}, {"params": no_decay, "weight_decay": 0.0}]


def lavis_lr(epoch, step_in_epoch0, args, warmup_steps):
    if epoch == 0:
        return min(args.lr, 1e-8 + (args.lr - 1e-8) * step_in_epoch0 / max(warmup_steps, 1))
    return 0.5 * args.lr * (1 + math.cos(math.pi * epoch / args.epochs))


@torch.no_grad()
def validate(model, items_by_video, feats, args, device):
    model.eval()
    rng = random.Random(0)
    ce, rdy, n_ce, n_rdy = 0.0, 0.0, 0, 0
    curves, wait_items = [], []
    for vid, items in items_by_video.items():
        f = feats[vid]
        last = f.shape[0] - 1
        for it in items:
            sample_steps(it, args.k, rng, last)
            if it.kind == "wait":
                it.ans_step = it.t0  # deterministic answer second for the val loss
        fd = f.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for ch in chunk(items, args.chunk):
                out = model(fd[: max(i.end_step for i in ch) + 1], ch)
                ce += float(out["ce"]) * len(ch)
                n_ce += len(ch)
                if "rdy" in out:
                    rdy += float(out["rdy"]) * sum(i.kind == "wait" for i in ch)
                    n_rdy += sum(i.kind == "wait" for i in ch)
            wait = [it for it in items if it.kind == "wait"]
            if wait:
                curves += model.stream_eval(fd, wait, record_z=False)
                wait_items += wait
    model.train()
    return {"ce": ce / max(n_ce, 1), "rdy": rdy / max(n_rdy, 1),
            "timing": timing_summary(curves, wait_items, TAUS)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench-dir", required=True)
    ap.add_argument("--features", required=True)
    ap.add_argument("--qwen", required=True)
    ap.add_argument("--qformer-init", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--label-mode", choices=["real", "pseudo"], default="real")
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=5)
    ap.add_argument("--lr", type=float, default=2e-5)
    ap.add_argument("--wd", type=float, default=0.05)
    ap.add_argument("--warmup-frac", type=float, default=500 / 3875)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--accum", type=int, default=2)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--max-videos", type=int, default=0, help="debug: limit train/val videos")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    device = torch.device("cuda")

    train_items = build_items(args.bench_dir, "train")
    val_items = build_items(args.bench_dir, "val")
    if args.max_videos:
        train_items = dict(list(train_items.items())[: args.max_videos])
        val_items = dict(list(val_items.items())[: max(1, args.max_videos // 4)])
    feats = load_feats(args.features, list(train_items) + list(val_items))

    backbone = Qwen35Backbone(args.qwen, load_vision=False)
    model = UltrasoundStreamReady(backbone, vision_width=backbone.vision_width,
                                  llm_width=backbone.llm_width, label_mode=args.label_mode)
    init = model.load_qformer_init(args.qformer_init)
    model.to(device)
    model.train()
    opt = torch.optim.AdamW(param_groups(model.core, args.wd), lr=args.lr, betas=(0.9, 0.999))

    n_chunks = sum(len(chunk(v, args.chunk)) for v in train_items.values())
    updates_per_epoch = math.ceil(n_chunks / args.accum)
    warmup_steps = max(1, round(args.warmup_frac * updates_per_epoch))
    cfg = {**vars(args), "updates_per_epoch": updates_per_epoch, "warmup_steps": warmup_steps,
           "n_train_videos": len(train_items), "n_train_items": sum(map(len, train_items.values())),
           "n_val_videos": len(val_items), "n_val_items": sum(map(len, val_items.values())),
           "qformer_init_report": {k: (v if k != "missing" else len(v)) for k, v in init.items()},
           "trainable_params": sum(p.numel() for p in model.core.parameters() if p.requires_grad),
           "source_hashes": source_hashes()}
    json.dump(cfg, open(os.path.join(args.out_dir, "config.json"), "w"), indent=1)
    log = open(os.path.join(args.out_dir, "train_log.jsonl"), "a")
    print(json.dumps({k: cfg[k] for k in ("updates_per_epoch", "warmup_steps", "n_train_items",
                                          "n_val_items", "trainable_params")}), flush=True)

    gstep = 0
    for epoch in range(args.epochs):
        work = []
        for vid, items in train_items.items():
            last = feats[vid].shape[0] - 1
            for it in items:
                sample_steps(it, args.k, rng, last)
            work += [(vid, ch) for ch in chunk(items, args.chunk)]
        rng.shuffle(work)
        t0 = time.time()
        acc = {"loss": 0.0, "ce": 0.0, "rdy": 0.0, "n": 0}
        opt.zero_grad(set_to_none=True)
        for ci, (vid, ch) in enumerate(work):
            end = max(i.end_step for i in ch)
            f = feats[vid][: end + 1].to(device, non_blocking=True)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(f, ch)
            (out["loss"] / args.accum).backward()
            acc["loss"] += float(out["loss"]); acc["ce"] += float(out["ce"])
            acc["rdy"] += float(out.get("rdy", 0.0)); acc["n"] += 1
            if (ci + 1) % args.accum == 0 or ci + 1 == len(work):
                lr = lavis_lr(epoch, gstep + 1 if epoch == 0 else 0, args, warmup_steps)
                for g in opt.param_groups:
                    g["lr"] = lr
                opt.step()
                opt.zero_grad(set_to_none=True)
                gstep += 1
                if gstep % 10 == 0:
                    rec = {"epoch": epoch, "step": gstep, "lr": lr,
                           **{k: acc[k] / max(acc["n"], 1) for k in ("loss", "ce", "rdy")},
                           "sec": round(time.time() - t0, 1),
                           "mem_gb": round(torch.cuda.max_memory_allocated() / 2 ** 30, 1)}
                    log.write(json.dumps(rec) + "\n"); log.flush()
                    print(json.dumps(rec), flush=True)
                    acc = {"loss": 0.0, "ce": 0.0, "rdy": 0.0, "n": 0}
        val = validate(model, val_items, feats, args, device)
        best = val["timing"]["best_tau"]
        rec = {"epoch": epoch, "val_ce": val["ce"], "val_rdy": val["rdy"], "val_auc": val["timing"]["auc"],
               "best_tau": best, "on_time@best": val["timing"]["per_tau"][best]["on_time"] if best else None,
               "on_time@0.35": val["timing"]["per_tau"]["0.35"]["on_time"], "epoch_sec": round(time.time() - t0)}
        print(json.dumps(rec), flush=True)
        log.write(json.dumps({"val": rec}) + "\n"); log.flush()
        json.dump(val, open(os.path.join(args.out_dir, f"val_epoch{epoch}.json"), "w"), indent=1)
        torch.save({"core": model.core.state_dict(), "epoch": epoch, "config": cfg},
                   os.path.join(args.out_dir, f"ckpt_epoch{epoch}.pt"))


if __name__ == "__main__":
    main()
