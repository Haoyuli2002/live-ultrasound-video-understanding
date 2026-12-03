"""Build the portable boundary review from the published holdout results."""
import base64
from html import unescape
import io
import json
from pathlib import Path
import re

from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
REVIEW = ROOT / "results/streamrag_holdout16"
DEST = ROOT / "demo/streamrag-holdout/artifact.html"


def encode_frames(frames):
    """Keep random access to every second, sharing repeated frames within a video."""
    unique = {}
    encoded = []
    order = []
    for jpeg in frames:
        if jpeg not in unique:
            with Image.open(io.BytesIO(base64.b64decode(jpeg))) as image:
                buf = io.BytesIO()
                image.save(buf, "WEBP", quality=68, method=3)
            unique[jpeg] = len(encoded)
            encoded.append(base64.b64encode(buf.getvalue()).decode("ascii"))
        order.append(unique[jpeg])
    return {"images": encoded, "order": order}


def write_preview(catalog):
    """Embed every boundary time and a few visual examples per video."""
    items = []
    for entry in catalog:
        methods = entry["methods"]
        examples = []
        for m, events in enumerate(methods[:2]):
            cuts = events[:-1]
            if not cuts:
                continue
            by_depth = sorted(cuts, key=lambda e: e["depth"])
            selected = [by_depth[len(cuts)//2], by_depth[-1]]
            if entry["id"] == "ODF8ZLr_52s" and m == 0:
                selected = [e for e in cuts if e["end_s"] in (3, 9)]
            for e in selected:
                t = e["end_s"]
                images = []
                for second in (t-1,t,t+1):
                    idx = entry["order"][min(second,len(entry["order"])-1)]
                    image = Image.open(io.BytesIO(base64.b64decode(entry["images"][idx])))
                    image.thumbnail((192,144),Image.Resampling.LANCZOS)
                    buf = io.BytesIO()
                    image.save(buf, "WEBP", quality=54)
                    images.append(base64.b64encode(buf.getvalue()).decode("ascii"))
                examples.append(dict(t=t, m=m, confirm=e["available_at_s"], depth=e["depth"],
                                     threshold=e["threshold"], images=images))
        items.append(dict(id=entry["id"],title=entry["title"],duration=entry["duration"],
                          times=[[e["end_s"] for e in method[:-1]] for method in methods],examples=examples))
    template = Path(__file__).with_name("streamrag_preview.template.html").read_text()
    data = json.dumps(items,ensure_ascii=False,separators=(",",":")).replace("<",r"\u003c")
    DEST.with_name("preview.html").write_text(template.replace("__PREVIEW__",data))


def main():
    report = json.loads((REVIEW / "segments.json").read_text())
    catalog = []
    for result in report["videos"]:
        vid = result["id"]
        page = (REVIEW / (vid + ".html")).read_text()
        data = json.loads(page.split('<script type="application/json" id="dataset">', 1)[1].split("</script>", 1)[0])
        if any(data[key] != result[key] for key in ("id", "events", "qwen", "baseline_intervals")):
            raise ValueError(f"Review page and manifest differ for {vid}")
        if len(data["frames"]) != result["sampled_frames"]:
            raise ValueError(f"Incomplete sampled frames for {vid}")
        title = unescape(re.search(r"<h1>(.*?)</h1>", page).group(1))
        methods = [result["events"], result["qwen"]["events"],
                   [dict(start_s=a, end_s=b) for a,b in result["baseline_intervals"]]]
        catalog.append(dict(id=vid, title=title, duration=result["duration_s"], methods=methods,
                            **encode_frames(data["frames"])))
        print(vid, len(data["frames"]), flush=True)
    def inline(value):
        return json.dumps(value, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c")

    index = [dict(id=entry["id"], title=entry["title"]) for entry in catalog]
    blocks = "\n".join(f'<script type="application/json" id="data-{entry["id"]}">{inline(entry)}</script>'
                       for entry in catalog)
    template = Path(__file__).with_name("streamrag_artifact.template.html").read_text()
    DEST.parent.mkdir(exist_ok=True, parents=True)
    temp = DEST.with_suffix(".tmp")
    temp.write_text(template.replace("__CATALOG__", inline(index)).replace("__VIDEO_BLOCKS__", blocks))
    temp.replace(DEST)
    write_preview(catalog)
    print(DEST, DEST.stat().st_size, flush=True)


if __name__ == "__main__":
    main()

