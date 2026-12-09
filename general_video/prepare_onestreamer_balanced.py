"""Sample four equally sized OneStreamer task families into one native-format training split."""
import argparse
from collections import Counter, defaultdict
from contextlib import ExitStack
from functools import lru_cache
import hashlib
import heapq
import json
import mmap
from pathlib import Path
import random
import re
from tempfile import TemporaryDirectory

from general_video.prepare_onestreamer import ANNOTATIONS, benchmark_keys, parent_key


FAMILIES = ("Perception_and_Memory_QA", "Proactive_Interaction", "Proactive_QA", "Proactive_Caption_Memory")
PER_FAMILY = 50_000
SEED = 20261208
CLIPPED_YOUTUBE = re.compile(r"(?:ytb_|v_)?([a-zA-Z0-9_-]{11})(?:__|_clip_|_segment_|_[a-f0-9]{8,}|\.\d+$|_\d+_\d+)")


@lru_cache(maxsize=16384)
def media_ids(path):
    ids = set()
    for part in Path(path).parts:
        ids.add(parent_key(part))
        m = CLIPPED_YOUTUBE.match(Path(part).stem)
        if m:
            ids.add("youtube/" + m[1])
    # Bare integers are local directory/clip numbers, ambiguous across datasets.
    return {key for key in ids if not key.isdecimal()}


def validation_ids(root, benchmarks):
    groups = benchmark_keys(benchmarks)
    ovo_rows = json.loads((benchmarks / "ovo/official/data/ovo_bench_new.json").read_text())
    for r in ovo_rows:
        groups["OVO"].update(media_ids(Path(r["video"]).name))
    pilot = root / "pilot_v1/decisions/holdout/selection.jsonl"
    groups["OneStreamer_pilot_holdout"] = {json.loads(line)["parent"] for line in pilot.read_text().splitlines()}
    groups["BLIP_val"] = set()
    with (root.parent / "blip_live_pilot2000_0714110/selected.jsonl").open() as stream:
        for line in stream:
            row = json.loads(line)
            if "val" in row["splits"]:
                groups["BLIP_val"].update(media_ids(Path(row["path"]).name))
    return {name: {key for key in keys if not key.isdecimal()} for name, keys in groups.items()}


def semantic_digest(row):
    # Source-local record IDs can differ for the same media, question and supervision.
    payload = {k:v for k,v in row.items() if k not in ("id", "classification", "source")}
    return hashlib.sha256(json.dumps(payload, sort_keys=True, ensure_ascii=False,
                                     separators=(",", ":")).encode()).digest()


def build(root, benchmarks):
    target = root / "balanced_200k_v1"
    if target.exists():
        raise FileExistsError(target)
    inventory = sorted(json.loads((root / "inventory.json").read_text()), key=lambda f:f["path"])
    blocked = validation_ids(root, benchmarks)
    all_blocked = set.union(*blocked.values())
    pools = {family: [] for family in FAMILIES}
    seen = set()
    rng = random.Random(SEED)
    excluded = Counter()
    eligible = Counter()
    blocked_by = Counter()
    for index, file in enumerate(inventory):
        rel = file["path"]
        family = rel.split("/")[0]
        pool = pools[family]
        checksum = hashlib.sha256()
        offset = 0
        with (root / "annotations" / rel).open("rb") as stream:
            for number, line in enumerate(stream, 1):
                start, offset = offset, offset + len(line)
                checksum.update(line)
                row = json.loads(line)
                media = row.get("videos", [row])
                if not media or any(m.get("media_type") not in ("video", "sequence") or not m.get("video_path") for m in media):
                    excluded["non_video_or_missing_media_reference"] += 1
                    continue
                ids = set().union(*(media_ids(m["video_path"]) for m in media))
                if ids & all_blocked:
                    excluded["known_evaluation_id"] += 1
                    blocked_by.update(name for name, keys in blocked.items() if ids & keys)
                    continue
                if not row.get("timeline"):
                    excluded["empty_timeline"] += 1
                    continue
                fingerprint = semantic_digest(row)
                if fingerprint in seen:
                    excluded["duplicate_content"] += 1
                    continue
                seen.add(fingerprint)
                eligible[family] += 1
                item = (rng.getrandbits(128), index, number, start, len(line))
                if len(pool) < PER_FAMILY:
                    heapq.heappush(pool, item)
                elif item > pool[0]:
                    heapq.heapreplace(pool, item)
        if checksum.hexdigest() != file["lfs"]["oid"]:
            raise ValueError(f"Annotation checksum mismatch: {rel}")
    del seen
    if any(len(pool) != PER_FAMILY for pool in pools.values()):
        raise ValueError(f"Insufficient eligible data: {eligible}")
    selection = [r for pool in pools.values() for r in pool]
    rng.shuffle(selection)
    with TemporaryDirectory(dir=root, prefix=".balanced-build-") as temp, ExitStack() as stack:
        out = Path(temp) / "dataset"
        out.mkdir()
        mapped = {}
        for i in sorted({r[1] for r in selection}):
            f = stack.enter_context((root / "annotations" / inventory[i]["path"]).open("rb"))
            mapped[i] = stack.enter_context(mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ))
        stats = defaultdict(Counter)
        media_refs = set()
        with (out / "train.jsonl").open("wb") as train, (out / "provenance.tsv").open("w") as index_file:
            print("train_line\tannotation\tsource_line", file=index_file)
            for i, (_, index, line_number, start, size) in enumerate(selection, 1):
                line = mapped[index][start:start+size].rstrip(b"\r\n")
                row = json.loads(line)
                rel = inventory[index]["path"]
                family, collection, task, _ = rel.split("/")
                stats["family"][family] += 1
                stats["task"][family + "/" + task] += 1
                stats["collection"][collection] += 1
                stats["source"][row["source"]] += 1
                media = row.get("videos", [row])
                for m in media:
                    media_refs.add((collection, m["media_type"], m["video_path"]))
                stats["record_media_type"][row.get("media_type", "multi")] += 1
                train.write(line + b"\n")
                print(i, rel, line_number, sep="\t", file=index_file)
        with (out / "media_refs.jsonl").open("w") as stream:
            for collection, media_type, path in sorted(media_refs):
                print(json.dumps(dict(collection=collection, media_type=media_type, video_path=path)), file=stream)
        # Re-read the deliverable and check each provenance pointer against its native record.
        digest = hashlib.sha256()
        counts = Counter()
        locations = set()
        with (out / "train.jsonl").open("rb") as train:
            for actual, (_, idx, line_number, start, size) in zip(train, selection, strict=True):
                if actual.rstrip(b"\r\n") != mapped[idx][start:start+size].rstrip(b"\r\n"):
                    raise ValueError("Source record mismatch")
                digest.update(actual)
                locations.add((idx, line_number))
                counts[inventory[idx]["path"].split("/")[0]] += 1
        if len(locations) != len(selection) or counts != {k: PER_FAMILY for k in FAMILIES}:
            raise ValueError("Final sample count mismatch")
        report = dict(annotation_revision=ANNOTATIONS, seed=SEED, split="train",
                      records=len(selection), train_bytes=(out / "train.jsonl").stat().st_size,
                      train_sha256=digest.hexdigest(), unique_collection_media_paths=len(media_refs),
                      eligible=eligible, excluded=excluded, excluded_by_id_source=blocked_by,
                      id_filter_scope="Available OVO, ProReady, OneStreamer pilot holdout and BLIP val IDs; anonymous evaluation sources unresolved.",
                      counts=stats)
        (out / "stats.json").write_text(json.dumps(report, indent=2) + "\n")
        out.rename(target)
    print(target)
    print(json.dumps({k:v for k,v in report.items() if k != "counts"}))
    print(dict(stats["record_media_type"]))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("cluster_data/general_video/datasets/onestreamer_1m_1e1de4b"))
    parser.add_argument("--benchmarks", type=Path, default=Path("cluster_data/general_video/benchmarks"))
    args = parser.parse_args()
    build(args.root.resolve(), args.benchmarks)
