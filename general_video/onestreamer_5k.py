"""Prepare the four-family, 5k-question-per-family OneStreamer media-backed trial."""
from collections import Counter, defaultdict
from pathlib import Path
import hashlib
import json
import random
import tarfile
from tempfile import TemporaryDirectory

from endtoend.data import load_examples
from general_video.onestreamer_decisions import convert, encode
from general_video.prepare_onestreamer_balanced import CLIPPED_YOUTUBE
from general_video.prepare_onestreamer import parent_key

BASE = Path("cluster_data/general_video/datasets/onestreamer_1m_1e1de4b/balanced_200k_v1").resolve()
TRIAL = BASE / "trial_5k_per_family_v1"
CORE = "2f425b62d6042b5e3138b0cf4e6f7d7c123cf23f"


def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()


def asset_catalog():
    lookup = {}
    files = {f["path"]: f["size"] for f in json.loads((BASE/"media_download/core_files.json").read_text())}
    for path in sorted((BASE.parent/"media_index").rglob("part*.manifest.json")):
        if path.parent.name in ("Ego4D","EgoQA","StreamForest"):
            continue
        offset = 0
        for a in json.loads(path.read_text())["assets"]:
            ti = tarfile.TarInfo(a["archive_member"])
            ti.size = a["bytes"]
            offset += len(ti.tobuf(format=tarfile.PAX_FORMAT))
            a["offset"] = offset
            offset += (ti.size+511)//512*512
            lookup[a["hf_video_path"]] = a
        if (offset+1024+10239)//10240*10240 != files[a["archive_path"]]:
            raise ValueError(f"Unexpected tar layout in {path}")
    return lookup


def parent(row):
    path = row["video_path"]
    name = Path(path).name.removesuffix(".mp4")
    match = CLIPPED_YOUTUBE.match(name)
    if match:
        return "youtube/" + match[1]
    key = parent_key(path)
    return key if key.startswith("youtube/") else row["source"] + "/" + key


def build():
    if TRIAL.exists():
        raise FileExistsError(TRIAL)
    assets = asset_catalog()
    v2_media = {m["video_id"]:(m["source_local_path"],m["local_path"]) for l in (BASE/"wait_answer_v2/media_plan.jsonl").open() if (m:=json.loads(l))}
    skip={json.loads(l)["train_line"] for l in (BASE/"wait_answer_v2/excluded.jsonl").open()}
    groups=defaultdict(list)
    with (BASE/"train.jsonl").open() as stream:
        for i,line in enumerate(stream,1):
            if i in skip:continue
            r=json.loads(line)
            c=r["classification"]; path=r["video_path"]
            if not (c["collection"]=="OneStreamer-Core" and path in assets or
                    c["collection"]=="Streamo" and c["category"]=="Proactive Interaction" and path.startswith("didemo/")):
                continue
            key=parent(r)
            split="holdout" if int(digest(key)[:8],16)%100<5 else "train"
            groups[c["category"],split].append(i)
    rng=random.Random(20261208)
    for indices in groups.values():rng.shuffle(indices)
    # Reserve extra candidates for rows without a text-linked ANSWER.
    ranks={i:(g,j) for g,ii in groups.items() for j,i in enumerate(ii[:6000 if g[1]=="train" else 120])}
    candidates=defaultdict(list)
    with (BASE/"train.jsonl").open() as stream:
        for i,line in enumerate(stream,1):
            if i not in ranks:continue
            r=json.loads(line);path=r["video_path"];collection=r["classification"]["collection"]
            source_id=digest(encode([collection,path]))
            window=r["video_ranges"][0]
            vid=digest(encode([collection,path,*window])) if window[0] else source_id
            reason,tasks,samples=convert(r,i,vid)
            if reason:continue
            pids=sorted({s["task_id"].split("/")[2] for s in samples if s["target"].startswith("<ANSWER> ")})
            if not pids:continue
            pid=pids[int(digest(str(i))[:8],16)%len(pids)]
            samples=[s for s in samples if s["task_id"].split("/")[2]==pid]
            tids={s["task_id"] for s in samples};tasks=[t for t in tasks if t["task_id"] in tids]
            g,j=ranks[i]
            for t in tasks:t["split"]=g[1]
            a=assets.get(path) if collection=="OneStreamer-Core" else None
            local,mapped=v2_media[vid]
            item=dict(video_id=vid,local_path=str(mapped),source_local_path=str(local),source_path=path,
                      source_type=r["media_type"],source=r["source"],parent=parent(r),archive=a)
            candidates[g].append((j,i,pid,item,tasks,samples))
    with TemporaryDirectory(dir=BASE,prefix=".trial-") as tmp:
        out=Path(tmp)/"trial";out.mkdir()
        media={};stats={};split_parents=defaultdict(set)
        for split,n in [("train",5000),("holdout",50)]:
            dest=out if split=="train" else out/"holdout";dest.mkdir(exist_ok=True)
            maps={};counts=defaultdict(Counter)
            with (dest/"samples.jsonl").open("w") as ss,(dest/"tasks.jsonl").open("w") as tt,(dest/"selection.jsonl").open("w") as qq:
                for (family,s),items in sorted(candidates.items()):
                    if s!=split:continue
                    picked=sorted(items,key=lambda x:x[0])[:n]
                    if len(picked)!=n:raise ValueError((family,s,len(picked)))
                    for _,i,pid,m,tasks,samples in picked:
                        key=m["source_local_path"];media[key]=m;vid=m["video_id"];maps[vid]=m["local_path"]
                        split_parents[split].add(m["parent"])
                        print(encode(dict(train_line=i,prompt_id=pid,family=family,video_id=vid)),file=qq)
                        for t in tasks:print(encode(t),file=tt)
                        for d in samples:print(encode(d),file=ss)
                        counts[family]["questions"]+=1
                        counts[family].update("WAIT" if d["target"]=="<WAIT>" else "ANSWER" for d in samples)
            assert len(counts)==4
            (dest/"video_map.json").write_text(encode(maps))
            examples=load_examples(dest/"samples.jsonl",dest/"tasks.jsonl",dest/"video_map.json")
            stats[split]=dict(counts=counts,decisions=len(examples),media_ids=len(maps))
            del examples
        assert split_parents["train"].isdisjoint(split_parents["holdout"])
        with (out/"media_plan.jsonl").open("w") as fp:
            for m in media.values():print(encode(m),file=fp)
        stats["source_videos"]=len(media)
        stats["core_bytes"]=sum(m["archive"]["bytes"] for m in media.values() if m["archive"])
        stats["upstream_sources"]=Counter(m["source"] for m in media.values())
        (out/"stats.json").write_text(json.dumps(stats,indent=2))
        out.rename(TRIAL);print(json.dumps(stats),flush=True)


if __name__=="__main__":
    build()
