"""Convert the balanced native OneStreamer split to causal Event Retrieval decision rows."""
import argparse
from bisect import bisect_left, bisect_right
from collections import Counter, defaultdict
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory

from endtoend.data import load_examples


def timed(x):
    return isinstance(x, (int, float)) and math.isfinite(x) and x >= 0


def encode(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def convert(row, line, vid):
    ranges = row.get("video_ranges")
    if row.get("videos"):
        return "multiple_media", [], []
    if not ranges or len(ranges) != 1 or not timed(ranges[0][1]):
        return "missing_observation_window", [], []
    start, end = ranges[0]
    if not timed(start) or end < start:
        return "invalid_observation_window", [], []
    prompts = {}
    speech = []
    for p in row.get("prompts", []):
        if not timed(p.get("at")) or not start <= p["at"] <= end or not p.get("text", "").strip():
            return "missing_input_time_or_text", [], []
        if p["kind"] == "text":
            prompts[p["id"]] = p
        elif p["kind"] == "speech":
            speech.append((p["at"], p["text"]))
        else:
            return "unsupported_input_kind", [], []
    if not prompts:
        return "no_timed_question", [], []
    ordered = sorted(prompts, key=lambda pid:prompts[pid]["at"])
    starts = [prompts[pid]["at"] for pid in ordered]
    speech.sort(key=lambda pair:pair[0])
    speech_times = [pair[0] for pair in speech]
    events = defaultdict(lambda:defaultdict(list))
    occupied = set()
    incomplete_prompts = set()
    intervals = []
    for e in row["timeline"]:
        kind = e["type"]
        if kind in ("silence", "standby"):
            a,b = e["interval"]
            if not timed(a) or not timed(b) or a>b:
                return "invalid_state_interval", [], []
            intervals.append((a,b))
            continue
        pid, t = e.get("prompt_id"), e.get("at")
        if kind not in ("response","answer","observe","summary") or not timed(t):
            return "unresolved_output", [], []
        occupied.add(t)
        if pid is None:
            continue
        if pid not in prompts:
            return "unresolved_output", [], []
        if not e.get("text","").strip():
            incomplete_prompts.add(pid)
            continue
        if not prompts[pid]["at"] <= t <= end:
            return "invalid_output_time_or_text", [], []
        text = e["text"].strip()
        if kind in ("observe","summary"):
            text = f"</{kind.capitalize()}> {text}"
        events[pid][t].append(text)
        occupied.add(t)
    outputs = {pid:sorted(es) for pid,es in events.items()}
    decisions = {(pid,t) for pid,es in events.items() for t in es}
    for a,b in intervals:
        lo,hi = max(a,starts[0]),min(b,end)
        if hi<lo:
            continue
        boundaries = [lo,*starts[bisect_right(starts,lo):bisect_right(starts,hi)],hi]
        for left,right in zip(boundaries,boundaries[1:]):
            t = (left+right)/2
            idx = bisect_right(starts,t)-1
            if idx<0 or t in occupied:
                continue
            # A global silence interval does not identify a question when multiple
            # text prompts arrive simultaneously. Keep only unambiguous WAITs.
            if idx>0 and starts[idx-1]==starts[idx]:
                continue
            pid = ordered[idx]
            if pid in incomplete_prompts or (pid in outputs and t > outputs[pid][-1]):
                continue
            decisions.add((pid,t))
    if not decisions:
        return "no_causal_decision", [], []
    @lru_cache(maxsize=None)
    def question(pid, n_speech):
        p = prompts[pid]
        history = []
        for other in ordered:
            old = prompts[other]
            if old["at"]>=p["at"]:
                break
            if old["text"]==p["text"]:
                continue
            history.append((old["at"], "Previous question: "+old["text"]))
            for t, texts in events.get(other,{}).items():
                if t<p["at"]:
                    history.append((t, "Previous output: "+" ".join(texts)))
        history.extend((t, txt) for t,txt in speech[:n_speech])
        history.sort(key=lambda x:x[0])
        context = [txt for _,txt in history]
        if start:
            context.insert(0, f"The clip starts at {start} seconds on the source video timeline. Playback times are relative to that start.")
        return "\n".join([*context,p["text"]])
    tasks, samples = {}, []
    family = row["classification"]["category"]
    qa_type = "current_observation" if family=="Perception&Memory QA" else "event_notification"
    for pid,t in sorted(decisions,key=lambda x:(x[1],x[0])):
        es = outputs.get(pid,[])
        i = bisect_left(es,t)
        at = es[i] if i<len(es) else None
        answer = "\n".join(events[pid][at]) if at is not None else None
        n = bisect_right(speech_times,t)
        q = question(pid,n)
        tid = f"os/{line}/{pid}/{i}/{n}"
        if tid not in tasks:
            tasks[tid] = dict(task_id=tid,video_id=vid,question=q,query_time=prompts[pid]["at"]-start,
                              answer_time=at-start if at is not None else None,reference_answer=answer,qa_type=qa_type,split="train")
        target = "<ANSWER> "+answer if at==t else "<WAIT>"
        samples.append(dict(task_id=tid,video_id=vid,sample_id=f"{tid}@{t}",question=q,video_window=[0,t-start],target=target))
    return None,list(tasks.values()),samples


def build(base):
    out = base / "wait_answer_v2"
    if out.exists():
        raise FileExistsError(out)
    root = base.parent
    assets = {}
    for f in (root/"media_index").glob("*/*.manifest.json"):
        for asset in json.loads(f.read_text())["assets"]:
            assets[asset["hf_video_path"]] = asset["archive_member"]
    counts = defaultdict(Counter)
    video_map = {}
    input_hash = hashlib.sha256()
    expected_hash = json.loads((base/"stats.json").read_text())["train_sha256"]
    with TemporaryDirectory(dir=base,prefix=".decisions-") as work:
        dest = Path(work)/"data"
        dest.mkdir()
        (dest/"windows").mkdir()
        chunk = Path(work)/"check"
        chunk.mkdir()
        pending_tasks, pending_samples, pending_videos = [],[],{}
        with (dest/"tasks.jsonl").open("wb") as all_tasks, (dest/"samples.jsonl").open("wb") as all_samples, (dest/"excluded.jsonl").open("w") as excluded, (dest/"media_plan.jsonl").open("w") as media:
            def flush():
                if not pending_samples:
                    return
                for name,rows in [("samples",pending_samples),("tasks",pending_tasks)]:
                    with (chunk/f"{name}.jsonl").open("w") as stream:
                        for r in rows:
                            print(encode(r),file=stream)
                (chunk/"video_map.json").write_text(encode(pending_videos))
                load_examples(chunk/"samples.jsonl",chunk/"tasks.jsonl",chunk/"video_map.json")
                for name,stream in [("tasks",all_tasks),("samples",all_samples)]:
                    with (chunk/f"{name}.jsonl").open("rb") as src:
                        shutil.copyfileobj(src,stream)
                pending_tasks.clear()
                pending_samples.clear()
                pending_videos.clear()
            for line,raw in enumerate((base/"train.jsonl").open("rb"),1):
                input_hash.update(raw)
                row = json.loads(raw)
                classification = row["classification"]
                collection,path = classification["collection"], row.get("video_path","")
                vid = hashlib.sha256(encode([collection,path]).encode()).hexdigest()
                source_id = vid
                ranges = row.get("video_ranges")
                window = ranges[0] if ranges and len(ranges)==1 and ranges[0][0] else None
                if window:
                    vid = hashlib.sha256(encode([collection,path,*window]).encode()).hexdigest()
                reason,tasks,samples = convert(row,line,vid)
                c = counts[classification["category"]]
                c["input"]+=1
                if reason:
                    print(encode(dict(train_line=line,reason=reason)),file=excluded)
                    c["excluded_"+reason]+=1
                    continue
                if vid not in video_map:
                    mapped = assets.get(path) if collection=="OneStreamer-Core" else None
                    local = root/"media"/mapped if mapped else base/"media"/collection/(source_id+".mp4")
                    source_path = local
                    if window:
                        name = vid + ".os-window.json"
                        spec = dict(source=str(local), start=window[0], end=window[1])
                        (dest/"windows"/name).write_text(encode(spec))
                        local = out/"windows"/name
                    video_map[vid] = str(local)
                    print(encode(dict(video_id=vid,collection=collection,source_path=path,
                                      source_type=row["media_type"],sequence=row.get("sequence"),
                                      source_local_path=str(source_path), source_window=window, local_path=str(local))),file=media)
                pending_tasks.extend(tasks)
                pending_samples.extend(samples)
                pending_videos[vid]=video_map[vid]
                c["converted"]+=1
                c["tasks"]+=len(tasks)
                c.update("WAIT" if s["target"]=="<WAIT>" else "ANSWER" for s in samples)
                if len(pending_samples)>=8000:
                    flush()
            flush()
        if input_hash.hexdigest()!=expected_hash or sum(c["input"] for c in counts.values())!=200000:
            raise ValueError("Unexpected source split")
        (dest/"video_map.json").write_text(encode(video_map))
        report = dict(input_sha256=expected_hash, counts=counts, media_references=len(video_map),
                      validation="All emitted task/sample rows checked in complete-record batches with endtoend.data.load_examples")
        (dest/"stats.json").write_text(json.dumps(report,indent=2)+"\n")
        dest.rename(out)
    print(json.dumps(report))


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--base",type=Path,default=Path("cluster_data/general_video/datasets/onestreamer_1m_1e1de4b/balanced_200k_v1"))
    build(parser.parse_args().base.resolve())
