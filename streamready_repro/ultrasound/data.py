"""
Ultrasound streaming QA -> StreamReady training / evaluation items.

Sources (all under the benchmark directory ``cluster_data/benchmark_sbs``):

* ``qa.jsonl`` -- merged items; ``batches/qa_sbs_*/qa.jsonl`` -- items of videos
  not merged yet (a video's items come from one place only).
* ``splits.json`` -- video-level train / val / test (``tools/pipeline/make_split.py``).
* ``frames/<video_id>/manifest.jsonl`` -- one line per 1 fps decision second;
  its length is the stream length ``T``.

Times are integer decision seconds; second ``t`` is feature index ``t``.

Item kinds
----------
``reactive`` (``decision_at_query == ANSWER``): answered at ``query_time``; only the
answer loss.

``wait`` (proactive, notification, waiting multi_event): answer time
``t0 = t_appear`` for notification, else ``t_ready``. Each epoch draws
``n = min(k, t0 - query_time, answer_window_end - t0 + 1)`` readiness seconds per
side (REPRO_NOTES.md):

* negatives: ``query_time`` plus ``n - 1`` distinct seconds drawn from
  ``(query_time, t0)``;
* positives: ``t0 .. t0 + n - 1``;
* the answer loss sits on one positive second drawn at random;
* the stream for the item ends at ``t0 + n - 1``.
"""

import glob
import json
import os
import random
from dataclasses import dataclass, field
from typing import Dict, List, Optional


def _read_jsonl(path: str) -> List[dict]:
    with open(path) as f:
        return [json.loads(line) for line in f if line.strip()]


def load_qa(bench_dir: str) -> List[dict]:
    """All QA items: merged file first, then batch files for unmerged videos."""
    rows = _read_jsonl(os.path.join(bench_dir, "qa.jsonl"))
    merged = {r["video_id"] for r in rows}
    for path in sorted(glob.glob(os.path.join(bench_dir, "batches", "qa_sbs_*", "qa.jsonl"))):
        rows.extend(r for r in _read_jsonl(path) if r["video_id"] not in merged)
    return rows


def load_splits(bench_dir: str) -> Dict[str, str]:
    with open(os.path.join(bench_dir, "splits.json")) as f:
        return {v: d["split"] for v, d in json.load(f)["videos"].items()}


def stream_length(bench_dir: str, video_id: str) -> int:
    with open(os.path.join(bench_dir, "frames", video_id, "manifest.jsonl")) as f:
        return sum(1 for line in f if line.strip())


@dataclass
class Item:
    qa_id: str
    video_id: str
    qa_type: str
    kind: str                 # "reactive" or "wait"
    question: str
    answer: str
    query_time: int
    t0: int                   # answer time: query_time (reactive), t_appear / t_ready (wait)
    answer_window: List[int]
    # filled per epoch by sample_steps()
    neg_steps: List[int] = field(default_factory=list)
    pos_steps: List[int] = field(default_factory=list)
    ans_step: int = -1
    end_step: int = -1


def build_items(bench_dir: str, split: str) -> Dict[str, List[Item]]:
    """``{video_id: [Item, ...]}`` for one split, items sorted by query time."""
    splits = load_splits(bench_dir)
    out: Dict[str, List[Item]] = {}
    for r in load_qa(bench_dir):
        if splits.get(r["video_id"]) != split:
            continue
        qt = int(r["query_time"])
        if r["decision_at_query"] == "WAIT":
            kind = "wait"
            t0 = int(r["t_appear"] if r["qa_type"] == "notification" else r["t_ready"])
        else:
            kind = "reactive"
            t0 = qt
        out.setdefault(r["video_id"], []).append(Item(
            qa_id=r["qa_id"], video_id=r["video_id"], qa_type=r["qa_type"], kind=kind,
            question=r["question"], answer=r["reference_answer"], query_time=qt, t0=t0,
            answer_window=[int(x) for x in r["answer_window"]],
        ))
    for items in out.values():
        items.sort(key=lambda it: (it.query_time, it.qa_id))
    return out


def readiness_n(item: Item, k: int) -> int:
    """Seconds per side for a wait item (0 for reactive items)."""
    if item.kind != "wait":
        return 0
    n_neg = item.t0 - item.query_time
    n_pos = item.answer_window[1] - item.t0 + 1
    return max(0, min(k, n_neg, n_pos))


def sample_steps(item: Item, k: int, rng: random.Random, last_step: int) -> Item:
    """Draw this epoch's readiness / answer seconds in place; returns the item.

    ``last_step`` is the last valid feature index of the video (``T - 1``).
    """
    if item.kind == "reactive":
        item.neg_steps, item.pos_steps = [], []
        item.ans_step = item.end_step = min(item.query_time, last_step)
        return item
    n = readiness_n(item, k)
    if n < 1:
        raise ValueError(f"{item.qa_id}: no readiness seconds (t0={item.t0}, qt={item.query_time})")
    pool = list(range(item.query_time + 1, item.t0))
    item.neg_steps = sorted([item.query_time] + rng.sample(pool, n - 1))
    item.pos_steps = list(range(item.t0, item.t0 + n))
    item.ans_step = rng.choice(item.pos_steps)
    item.end_step = item.t0 + n - 1
    if item.end_step > last_step:
        raise ValueError(f"{item.qa_id}: end step {item.end_step} beyond stream end {last_step}")
    return item


def chunk(items: List[Item], size: int) -> List[List[Item]]:
    return [items[i:i + size] for i in range(0, len(items), size)]
