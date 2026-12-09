"""Fetch selected Core tar members by validated byte range, or extract selected DiDeMo originals."""
import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
from collections import Counter
import hashlib
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tarfile
import time
from threading import Lock
from urllib3.exceptions import HTTPError as StreamError

import requests
from .onestreamer_5k import BASE, TRIAL, CORE


def store(source, dest, length, checksum=None):
    dest.parent.mkdir(parents=True,exist_ok=True)
    tmp=dest.with_name(dest.name+f".{os.getpid()}.partial")
    h=hashlib.sha256();size=0
    try:
        with tmp.open("wb") as target:
            for data in iter(lambda:source.read(1<<20),b""):
                h.update(data);size+=len(data);target.write(data)
        if size!=length or checksum and h.hexdigest()!=checksum:
            raise ValueError(f"Payload mismatch: {dest}")
        tmp.replace(dest)
        return size
    finally:
        tmp.unlink(missing_ok=True)


_rate_lock = Lock()
_next_request = 0.0


def acquire_request_slot():
    global _next_request
    while True:
        with _rate_lock:
            now = time.monotonic()
            delay = _next_request - now
            if delay <= 0:
                _next_request = now + 0.30
                return
        time.sleep(delay)


def pause_requests(seconds):
    global _next_request
    with _rate_lock:
        _next_request = max(_next_request, time.monotonic() + seconds)


def fetch_one(row):
    asset=row["archive"];p=Path(row["source_local_path"])
    if p.exists() and p.stat().st_size==asset["bytes"]:
        with p.open("rb") as f:
            if hashlib.file_digest(f,"sha256").hexdigest()==asset["sha256"]:return 0
    offset=asset["offset"];last=offset+asset["bytes"]-1
    url=f"https://huggingface.co/datasets/yyd7/OneStreamer-Core-SourceVideo/resolve/{CORE}/"+asset["archive_path"]
    attempt = 0
    while True:
        acquire_request_slot()
        try:
            with requests.get(url,params={"member_offset":offset},headers={"Range":f"bytes={offset}-{last}","Accept-Encoding":"identity"},stream=True,timeout=(20,90)) as reply:
                if reply.status_code == 429:
                    pause_requests(float(reply.headers.get("Retry-After", "300")) + 2)
                    continue
                reply.raise_for_status()
                if reply.status_code!=206 or not reply.headers.get("Content-Range","").startswith(f"bytes {offset}-{last}/"):
                    raise ValueError("Unexpected byte range")
                return store(reply.raw,p,asset["bytes"],asset["sha256"])
        except (OSError,ValueError,requests.RequestException,StreamError) as exc:
            attempt += 1
            if attempt == 5:raise
            time.sleep(2**attempt)


def core(rows):
    failures=[]
    rows=sorted((r for r in rows if r["archive"]),key=lambda r:(r["archive"]["archive_path"],r["archive"]["offset"]))
    with ThreadPoolExecutor(12) as pool:
        jobs={pool.submit(fetch_one,r):r for r in rows}
        count=size=0
        for future in as_completed(jobs):
            row=jobs[future]
            try:
                size+=future.result();count+=1
            except Exception as e:
                failures.append(dict(source_path=row["source_path"],error=str(e)))
                print("failed:", row["source_path"], type(e).__name__, flush=True)
            if (count+len(failures))%100==0:
                print(count,len(rows),size,"bytes",len(failures),"failures",flush=True)
    (TRIAL/"core_fetch_failures.json").write_text(json.dumps(failures))
    if failures:raise RuntimeError(f"{len(failures)} downloads failed")
    print("verified",count,flush=True)


def didemo(rows):
    selected={Path(r["source_path"]).stem:Path(r["source_local_path"]) for r in rows if not r["archive"]}
    folder=BASE/"media_download/didemo"
    paths=[folder/f"videos.tar.gz.{n:02}" for n in range(2)]
    if not all(p.is_file() for p in paths):raise FileNotFoundError("DiDeMo source archives incomplete")
    found=set()
    with subprocess.Popen(["cat",*map(str,paths)],stdout=subprocess.PIPE) as joined:
        with tarfile.open(fileobj=joined.stdout,mode="r|gz",bufsize=1<<20) as tar:
            for member in tar:
                key=Path(member.name).stem
                if member.isfile() and key in selected and not Path(member.name).name.startswith("._"):
                    if key in found:raise ValueError(f"Ambiguous source: {member.name}")
                    with tar.extractfile(member) as f:store(f,selected[key],member.size)
                    found.add(key)
        # Drain trailing tar/gzip padding before waiting on cat.
        while joined.stdout.read(1<<20):pass
        if joined.wait()!=0:raise OSError("DiDeMo archive concatenation failed")
    missing=sorted(set(selected)-found)
    (TRIAL/"didemo_missing.json").write_text(json.dumps(missing))
    print("DiDeMo extracted",len(found),"missing",len(missing),flush=True)
    if missing:raise ValueError(missing[:5])


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__);p.add_argument("source",choices=["core","didemo"])
    args=p.parse_args()
    rows=[json.loads(l) for l in (TRIAL/"media_plan.jsonl").open()]
    (core if args.source=="core" else didemo)(rows)
