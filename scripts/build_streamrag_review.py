"""Package offline 1 fps reviews, comparing detected boundaries with the existing 9B index."""
import argparse
import csv
import html
import json
from pathlib import Path
from statistics import median
from zipfile import ZipFile, ZIP_DEFLATED


def main():
    parser = argparse.ArgumentParser()
    for arg in ("parts", "video-map", "out", "zip"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    repo = Path(__file__).resolve().parents[1]
    videos = json.loads(args.video_map.read_text())
    topics = {v["id"]: v["title"] for v in json.loads((repo/"demo/ultrasound-qa/data.json").read_text())["videos"]}
    template = (Path(__file__).with_name("streamrag_review.template.html")).read_text()
    out = args.out
    out.mkdir(exist_ok=True, parents=True)
    catalog = []
    all_events = []
    cards = []
    report = []
    for vid in sorted(videos, key=lambda k: (k != "ODF8ZLr_52s", k)):
        result = json.loads((args.parts / (vid+".json")).read_text())
        frames = json.loads((args.parts / (vid+".thumbs.json")).read_text())
        events = result["events"]
        assert result["id"] == vid and len(frames) == result["sampled_frames"]
        assert events[0]["start_s"] == 0 and events[-1]["end_s"] == result["duration_s"]
        qwen = json.loads((args.parts/(vid+".qwen.json")).read_text())
        assert qwen["id"] == vid and qwen["sampled_frames"] == len(frames)
        assert abs(qwen["duration_s"]-result["duration_s"]) < 0.01
        result["qwen"] = qwen
        for model, model_events in (("InternViT-CLS",events), ("Qwen3.5-9B-pooled",qwen["events"])):
            assert model_events[0]["start_s"] == 0 and model_events[-1]["end_s"] == result["duration_s"]
            for i,e in enumerate(model_events):
                assert e["start_s"] < e["end_s"] <= e["available_at_s"] <= result["duration_s"]
                if i:
                    assert e["start_s"] == model_events[i-1]["end_s"]
                if i+1 < len(model_events):
                    assert e["depth"] > e["threshold"] and e["available_at_s"] >= e["end_s"]+1
                all_events.append(dict(encoder=model, video_id=vid, event_id=f"E{i+1:03d}", **e))
        title = "阑尾与盲肠扫查" if vid=="ODF8ZLr_52s" else topics.get(vid,vid)
        item = dict(video_id=vid, title=title, duration_s=result["duration_s"], events=len(events),
                    qwen_events=len(qwen["events"]),baseline_events=len(result["baseline_intervals"]), median_duration_s=median(e["end_s"]-e["start_s"] for e in events))
        catalog.append(item)
        payload = dict(result, frames=[frames[str(i)] for i in range(len(frames))])
        page = template.replace("__TITLE__",html.escape(title)).replace("__DATA__",json.dumps(payload,separators=(",",":")))
        (out / (vid+".html")).write_text(page)
        cards.append(f'<a href="{vid}.html"><img alt="" src="data:image/jpeg;base64,{frames["0"]}"><div><b>{html.escape(title)}</b><br><small>{vid}</small><p>{result["duration_s"]/60:.1f} 分钟 · InternViT {len(events)} / Qwen {len(qwen["events"])} / 原 {item["baseline_events"]} 段</p></div></a>')
        report.append(result)
    (out/"segments.json").write_text(json.dumps(dict(method=dict(encoder="InternVL3.5-8B-HF vision_tower, final-layer CLS",
        revision="741a7d03020411e666c6109218ab71e08151ef86",qwen_encoder="Qwen3.5-9B 256px 64 visual tokens, spatial mean then normalized (4096d); same SES rule",sampling_fps=1,window_frames=8,tau=0.7,
        similarity="L2-normalized CLS dot product",rule="Use 7 adjacent similarities. Walk monotonically uphill on each side of each interior position. Endpoints have zero depth. Compare local minima to mean + 0.7 population std over all seven depths. Pick deepest qualifying minimum, ties earliest. Restart at the new event start. EOF closes the remaining event.",
        intervals="half-open seconds. end_s is the first sampled second of the new event, except EOF. available_at_s is detection time."),videos=report),separators=(",",":")))
    with (out/"events.csv").open("w",newline="") as f:
        writer=csv.DictWriter(f,fieldnames=["encoder","video_id","event_id","start_s","end_s","available_at_s","close_reason","depth","threshold","similarity"])
        writer.writeheader()
        writer.writerows(all_events)
    (out/"index.html").write_text("""<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>StreamRAG · Holdout 边界回看</title><style>*{box-sizing:border-box}body{max-width:1100px;margin:auto;padding:24px;background:#f5f7f6;color:#18393c;font:16px system-ui,sans-serif}main{display:grid;grid-template-columns:repeat(auto-fit,minmax(220px,1fr));gap:14px}a{color:#006764}main a{overflow:hidden;background:white;border:1px solid #cbd8d7;border-radius:10px;text-decoration:none}main a:hover{border-color:#087a70}a img{width:100%;height:126px;object-fit:contain;background:#161919}a div{padding:12px}small{color:#496463}p{line-height:1.5}</style>
<h1>Holdout 视频边界回看</h1><p>选择视频可逐秒播放实际采样帧、检查边界前后的画面，以及对照当前 9B 索引。</p>"""+
        f'<p>{len(catalog)} 个视频 · InternViT 谷深 {sum(x["events"] for x in catalog)} 段 · Qwen 谷深 {sum(x["qwen_events"] for x in catalog)} 段 · 当前索引 {sum(x["baseline_events"] for x in catalog)} 段。1 fps，窗口 8 帧，阈值倍率 0.7。</p>'+
        '<p><a href="events.csv">下载事件表</a> · <a href="segments.json">切分参数与相似度序列</a></p><main>'+''.join(cards)+'</main></html>')
    members = ["index.html","events.csv","segments.json"] + [v+".html" for v in videos]
    with ZipFile(args.zip,"w",compression=ZIP_DEFLATED,compresslevel=4) as archive:
        for name in members:
            archive.write(out/name,name)
    print(json.dumps(catalog,ensure_ascii=False))


if __name__=="__main__":
    main()

