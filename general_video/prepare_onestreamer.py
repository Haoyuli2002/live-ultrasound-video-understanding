"""Build the OneStreamer-Core pilot from pinned local annotation and media indexes."""
import argparse
from collections import Counter, defaultdict
import hashlib
import json
import math
from pathlib import Path
import re
from statistics import median

from endtoend.data import load_examples, summary


ANNOTATIONS = "1e1de4be8a36a1db42ef824e08993c38c275d3a0"
MEDIA = "2f425b62d6042b5e3138b0cf4e6f7d7c123cf23f"
QUOTAS = {"long_alert": 400, "short_alert": 200, "proactive_qa": 600,
          "letter_qa": 400, "answerability": 200, "count": 200}
YT = re.compile(r"(?:ytb_|v_)?([\w-]{11})(?:$|__|\.\d+$|_\d+_\d+|_clip_)", re.ASCII)


def rank(value):
    return hashlib.sha256(("onestreamer-pilot-v1|" + value).encode()).hexdigest()


def parent_key(path):
    name = Path(path).name.removesuffix(".mp4")
    yt = YT.fullmatch(name) or YT.match(name)
    if yt:
        return "youtube/" + yt[1]
    return name


def write_jsonl(path, rows):
    with path.open("w") as stream:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=stream)


def benchmark_keys(base):
    ovo = json.loads((base / "ovo/official/data/ovo_bench_new.json").read_text())
    keys = {"OVO": {parent_key(r["video"]) for r in ovo}}
    keys["ProReady"] = {r["video_name"] for f in (base / "proready/annotations").glob("proready_qa_*.json")
                        for r in json.loads(f.read_text())}
    return keys


def first_outputs(row):
    prompts = {p["id"]: p for p in row.get("prompts", []) if p.get("kind") == "text"}
    seen = set()
    for e in row.get("timeline", []):
        pid = e.get("prompt_id")
        if e["type"] not in ("response", "answer") or pid not in prompts or pid in seen:
            continue
        seen.add(pid)
        p = prompts[pid]
        if p.get("at") is not None and e.get("at") is not None and 0 <= p["at"] <= e["at"]:
            yield p, e


def candidate(row, relative, number, pair, asset):
    p, e = pair
    q, t = p["at"], e["at"]
    answer = e["text"].strip()
    ranges = row.get("video_ranges", [])
    if not answer or len(row["prompts"]) != 1 or len(ranges) != 1:
        return
    start, end = ranges[0]
    if start != 0 or t > end:
        return
    family, _, task, _ = relative.split("/")
    if family == "Proactive_QA" and row["source"] == "MAGQA":
        group = "proactive_qa"
    elif task == "Alerts_and_reminders" and row["source"].startswith("TimeLens"):
        group = "long_alert" if t - q >= 60 else "short_alert"
    elif task == "Counting_QA" and row["source"] == "PerceptionTest" and answer.isdecimal():
        group = "count"
    elif family == "Perception_and_Memory_QA" and row["source"] == "Molmo2-VideoCapQA" and re.fullmatch("[A-Z]", answer) and f"{answer}." in p["text"]:
        group = "answerability" if task == "Answerability_judgment" else "letter_qa"
    else:
        return
    # A midpoint and a late endpoint, sampled strictly before the first output.
    intervals = [(max(math.ceil(q), math.ceil(ev["interval"][0])), min(math.ceil(t)-1, math.floor(ev["interval"][1])))
                 for ev in row["timeline"] if ev["type"] in ("silence", "standby")]
    waits = sorted({point for a, b in intervals if a <= b for point in ((a+b)//2, b)})
    if group in ("proactive_qa", "long_alert", "short_alert") and not waits:
        return
    waits = sorted(set(waits[:1] + waits[-1:]))
    if group == "long_alert":
        first_wait = min(a for a, b in intervals if a <= b)
        waits = sorted({first_wait, *waits})
    return dict(group=group, annotation=relative, line=number, prompt_id=p["id"],
                parent=parent_key(asset["hf_video_path"]), media_key=asset["media_key"],
                question=p["text"], answer=answer, query=q, at=t, waits=waits)


def build(root, benchmarks):
    assets = {}
    manifest_revisions = set()
    for f in sorted((root / "media_index").glob("*/*.manifest.json")):
        m = json.loads(f.read_text())
        manifest_revisions.add(m["annotation_revision"])
        for asset in m["assets"]:
            assets[asset["hf_video_path"]] = asset
    keys = benchmark_keys(benchmarks)
    candidates = defaultdict(list)
    audit = {}
    blocked = defaultdict(set)
    inventory = json.loads((root / "inventory.json").read_text())
    for file in inventory:
        relative = file["path"]
        sources, kinds, delays, matches = Counter(), Counter(), [], Counter()
        checksum = hashlib.sha256()
        with (root / "annotations" / relative).open("rb") as stream:
            for number, line in enumerate(stream, 1):
                checksum.update(line)
                row = json.loads(line)
                sources[row.get("source")] += 1
                paths = [v.get("video_path", "") for v in row.get("videos", [row])]
                matched = set()
                for path in paths:
                    # Include parent directories for EgoQA splits and nested source-video IDs.
                    parts = Path(path).parts
                    ids = {parent_key(path), *(p for p in parts if re.fullmatch(r"[a-f\d-]{36}|tt\d{7,}", p))}
                    for name, known in keys.items():
                        hits = ids & known
                        if hits:
                            blocked[name].update(hits)
                            matched.add(name)
                matches.update(matched)
                kinds.update([row.get("media_type", "multi")])
                pairs = list(first_outputs(row))
                delays.extend(e["at"] - p["at"] for p, e in pairs)
                if matched or "/OneStreamer-Core/" not in relative or len(paths) != 1 or paths[0] not in assets or not row.get("video_ranges"):
                    continue
                for pair in pairs:
                    record = candidate(row, relative, number, pair, assets[paths[0]])
                    if record:
                        candidates[record["group"]].append(record)
        if file.get("lfs") and checksum.hexdigest() != file["lfs"]["oid"]:
            raise ValueError(f"Annotation checksum mismatch: {relative}")
        audit[relative] = dict(records=sum(sources.values()), sources=sources, media=kinds,
                               annotation_bytes=file["size"], sha256=checksum.hexdigest(),
                               timed_first_outputs=len(delays), median_delay=median(delays) if delays else None,
                               delay_ge_60=sum(d >= 60 for d in delays), matched_records=matches)

    out = root / "pilot_v1"
    out.mkdir(exist_ok=True)
    (out / "annotation_stats.json").write_text(json.dumps(audit, indent=2))
    selected = defaultdict(list)
    used = set()
    for group, quota in QUOTAS.items():
        for r in sorted(candidates[group], key=lambda x: rank(x["annotation"] + "#" + str(x["line"]))):
            split = "holdout" if int(rank(r["parent"])[:8], 16) % 10 == 0 else "train"
            group_rows = selected[split, group]
            if r["parent"] in used or len(group_rows) >= (quota // 10 if split == "holdout" else quota):
                continue
            group_rows.append(r)
            used.add(r["parent"])
    sizes = {f["path"]: f["size"] for f in json.loads((root / "media_index/files.json").read_text())}
    by_key = {a["media_key"]: a for a in assets.values()}
    media = {}
    stats = {}
    for split in ("train", "holdout"):
        dest = out / "decisions" if split == "train" else out / "decisions/holdout"
        dest.mkdir(parents=True, exist_ok=True)
        rows = [r for g in QUOTAS for r in selected[split, g]]
        expected = {g: n if split == "train" else n // 10 for g, n in QUOTAS.items()}
        if Counter(r["group"] for r in rows) != expected:
            raise ValueError(f"Insufficient eligible records for {split}")
        tasks, samples, video_map = [], [], {}
        for r in rows:
            vid = r["media_key"]
            asset = by_key[vid]
            media[vid] = asset
            video_map[vid] = str(root / "media" / asset["archive_member"])
            tid = f"onestreamer/{vid}/{r['prompt_id']}"
            qa_type = "event_notification" if r["group"] in ("short_alert","long_alert","proactive_qa") else "current_observation"
            tasks.append(dict(task_id=tid, video_id=vid, question=r["question"], query_time=r["query"],
                              answer_time=r["at"], reference_answer=r["answer"], qa_type=qa_type, split=split))
            for t in [*r["waits"], r["at"]]:
                target = "<ANSWER> " + r["answer"] if t == r["at"] else "<WAIT>"
                samples.append(dict(task_id=tid, video_id=vid, sample_id=f"{tid}@{t}", question=r["question"],
                                    target=target, video_window=[0,t]))
        write_jsonl(dest / "tasks.jsonl", tasks)
        write_jsonl(dest / "samples.jsonl", samples)
        write_jsonl(dest / "selection.jsonl", rows)
        (dest / "video_map.json").write_text(json.dumps(video_map, indent=2))
        examples = load_examples(dest/"samples.jsonl", dest/"tasks.jsonl", dest/"video_map.json")
        stats[split] = dict(**summary(examples), groups=Counter(r["group"] for r in rows))
    write_jsonl(out / "media_plan.jsonl", sorted(media.values(), key=lambda a:a["archive_member"]))
    shards = sorted({a["archive_path"] for a in media.values()})
    report = dict(annotation_revision=ANNOTATIONS, media_revision=MEDIA, media_manifest_annotation_revisions=sorted(manifest_revisions),
                  train_targets=QUOTAS, splits=stats, unique_parent_ids=len(used),
                  archives={s:sizes[s] for s in shards}, selected_media_bytes=sum(a["bytes"] for a in media.values()),
                  full_shard_bytes=sum(sizes[s] for s in shards), matched_benchmark_keys={k:sorted(v) for k,v in blocked.items()},
                  overlap_scope="ID-based only; StreamingBench sample numbers and anonymous OVO names lack source mappings.")
    (out / "config.json").write_text(json.dumps(report, indent=2))
    print(json.dumps(stats))
    print("Selected bytes / full shards:",report["selected_media_bytes"],report["full_shard_bytes"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("cluster_data/general_video/datasets/onestreamer_1m_1e1de4b"))
    parser.add_argument("--benchmarks", type=Path, default=Path("cluster_data/general_video/benchmarks"))
    args = parser.parse_args()
    build(args.root.resolve(), args.benchmarks)
