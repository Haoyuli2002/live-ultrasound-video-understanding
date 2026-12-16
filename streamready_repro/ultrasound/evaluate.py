"""Online answering on val / test with a trained checkpoint.

Per video, one streaming pass (``UltrasoundStreamReady.stream_eval``):

* reactive items answer at ``query_time``;
* wait items answer at the first second from ``query_time`` whose readiness
  probability reaches ``tau``; no trigger by ``answer_window_end + 10`` means
  no answer (scored as a miss; ARS scores it at that last second, as upstream).

Writes ``predictions.jsonl`` (input for the answer judge), ``curves.json`` and
``summary.json`` (timing per category, upstream ARS). Answer content is not
judged here.

    python -m ultrasound.evaluate --ckpt .../ckpt_epoch4.pt --split val --tau from-val
"""
import argparse
import json
import os
from collections import defaultdict

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import torch

from lavis.metrics.ars import compute_ars
from lavis.models.streamready.backbone_qwen3_5 import Qwen35Backbone
from ultrasound.data import build_items
from ultrasound.metrics import first_trigger
from ultrasound.model import UltrasoundStreamReady


def category(it):
    if it.qa_type == "notification":
        return "proactive_interaction"
    if it.kind == "wait":
        return "proactive_qa"
    if it.qa_type in ("observation", "operation"):
        return "current_view"
    return "memory_qa"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--split", choices=["val", "test"], required=True)
    ap.add_argument("--tau", default="from-val", help="float, or from-val (best tau of this epoch's val file)")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--max-new-tokens", type=int, default=128)
    args = ap.parse_args()

    ck = torch.load(args.ckpt, map_location="cpu")
    cfg = ck["config"]
    run_dir = os.path.dirname(os.path.abspath(args.ckpt))
    if args.tau == "from-val":
        val = json.load(open(os.path.join(run_dir, f"val_epoch{ck['epoch']}.json")))
        tau = float(val["timing"]["best_tau"])
    else:
        tau = float(args.tau)
    out_dir = args.out_dir or os.path.join(run_dir, f"eval_{args.split}_epoch{ck['epoch']}_tau{tau:.2f}")
    os.makedirs(out_dir, exist_ok=True)

    device = torch.device("cuda")
    backbone = Qwen35Backbone(cfg["qwen"], load_vision=False)
    model = UltrasoundStreamReady(backbone, vision_width=backbone.vision_width,
                                  llm_width=backbone.llm_width, label_mode=cfg["label_mode"])
    model.core.load_state_dict(ck["core"])
    model.to(device).eval()

    items_by_video = build_items(cfg["bench_dir"], args.split)
    preds, curves, ars_recs = [], {}, []
    for vi, (vid, items) in enumerate(items_by_video.items()):
        feats = torch.load(os.path.join(cfg["features"], f"{vid}.pt"), map_location="cpu")["feats"].to(device)
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            res = model.stream_eval(feats, items, record_z=True)
        for it, r in zip(items, res):
            if it.kind == "reactive":
                t = it.query_time
            else:
                t = first_trigger(r["rdy"], r["first_step"], tau)
                curves[it.qa_id] = {"first_step": r["first_step"],
                                    "prob": [round(float(x), 4) for x in torch.sigmoid(r["rdy"])]}
            answer = None
            if t is not None:
                with torch.autocast("cuda", dtype=torch.bfloat16):
                    answer = model.answer(r["z"][t][None], [it.question], args.max_new_tokens)[0]
            a, b = it.answer_window
            preds.append({"qa_id": it.qa_id, "video_id": vid, "qa_type": it.qa_type, "kind": it.kind,
                          "category": category(it), "query_time": it.query_time,
                          "answer_window": it.answer_window, "answer_time": t,
                          "on_time": t is not None and a <= t <= b, "prediction": answer,
                          "question": it.question, "reference_answer": it.answer})
            ars_recs.append({"answer_time": t if t is not None else r["last_step"],
                             "evidence_start": a, "evidence_end": b, "task": category(it)})
        print(f"[{vi + 1}/{len(items_by_video)}] {vid}: {len(items)} items", flush=True)

    with open(os.path.join(out_dir, "predictions.jsonl"), "w") as f:
        for p in preds:
            f.write(json.dumps(p, ensure_ascii=False) + "\n")
    json.dump(curves, open(os.path.join(out_dir, "curves.json"), "w"))
    by = defaultdict(list)
    for p in preds:
        by[p["category"]].append(p)
    summary = {"ckpt": args.ckpt, "split": args.split, "tau": tau, "n": len(preds),
               "on_time": {c: sum(p["on_time"] for p in v) / len(v) for c, v in by.items()},
               "answered": {c: sum(p["answer_time"] is not None for p in v) / len(v) for c, v in by.items()},
               "ars_wait_items": compute_ars([r for r, p in zip(ars_recs, preds) if p["kind"] == "wait"],
                                             breakdown=False)["ars"],
               "ars_all": compute_ars(ars_recs, breakdown=False)["ars"]}
    json.dump(summary, open(os.path.join(out_dir, "summary.json"), "w"), indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
