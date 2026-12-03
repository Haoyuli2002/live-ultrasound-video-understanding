"""Bundle the audited ActivityNet-QA pilot and its original MP4s as one offline page."""
import base64
import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BATCHES = [ROOT / "results/activitynet_qa_pilot3", ROOT / "results/activitynet_qa_batch2"]
HERE = Path(__file__).resolve().parent
PRESENTATION = {
    "GWJw2jR2mTY": "拖地摔倒",
    "AR-VPPtV7ag": "纸牌与饮料",
    "AS0hqTk_mIs": "魔方比赛",
    "4U13LEMIdi4": "猫咪洗脸",
    "5g70tfGYWDk": "网球训练",
    "7t666Y8cLGk": "吹泡泡",
}


def rows(path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def encoded(path):
    return base64.b64encode(path.read_bytes()).decode("ascii")


def load_batch(batch):
    videos = {v["video_id"]: v for v in rows(batch / "videos.jsonl")}
    questions = rows(batch / "qa.jsonl")
    pending_path = batch / "pending.jsonl"
    if pending_path.exists():
        questions.extend(rows(pending_path))
    audited = {r["question_id"]: r for r in rows(batch / "source_audit.jsonl")}
    items = []
    for vid, video in videos.items():
        index = batch / video["frame_index"]
        frames = {r["t"]: index.parent / r["path"] for r in rows(index)}
        tasks = [q for q in questions if q["video_id"] == vid]
        tasks.sort(key=lambda q: q["decision_at_query"] != "WAIT")
        images = {}
        for task in tasks:
            audit = audited[task["source"]["question_id"]]
            evidence = task["evidence_windows"][0]
            ticks = {task["query_time"], task["answer_time"], evidence["start"], evidence["end"],
                     *task["uncertain_times"], *(r["t"] for r in task["wait_reasons"])}
            for t in ticks - images.keys():
                images[t] = "data:image/png;base64," + encoded(frames[t])
            reviews = rows(batch / task["provenance"]["prefix_checks"])
            task.update(zh=audit["question_zh"], note=audit.get("note", ""), ticks=sorted(ticks),
                        reviews=[{k: r[k] for k in ("current_time", "decision", "response")} for r in reviews])
        originals = sorted((r for r in audited.values() if r["video_id"] == vid),
                           key=lambda r: int(r["question_id"].rsplit("_", 1)[1]))
        excluded = [r for r in originals if r["status"] == "abandoned"]
        items.append(dict(name=PRESENTATION[vid], tasks=tasks, excluded=excluded, originals=originals,
                          media=encoded(batch / video["path"]), images=images))
    return items


def main():
    items = [item for batch in BATCHES for item in load_batch(batch)]
    template = (HERE / "template.html").read_text()
    assert template.count("__DATA__") == 1
    payload = json.dumps(items, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    out = HERE / "dist/index.html"
    out.parent.mkdir(exist_ok=True)
    font = "@font-face{font-family:PilotSC;src:url(data:font/ttf;base64," + encoded(HERE / "ui.ttf") + ") format('truetype');font-weight:100 900;font-display:swap}"
    license_text = (ROOT / "demo/ultrasound-qa/OFL.txt").read_text()
    template = template.replace("<style>", "<!-- Embedded font license\n" + license_text + "\n-->\n<style>" + font)
    template = template.replace('"Microsoft YaHei",sans-serif', '"Microsoft YaHei",PilotSC,sans-serif')
    template = template.replace("ui-monospace,monospace", "ui-monospace,PilotSC,monospace")
    out.write_text(template.replace("__DATA__", payload))


if __name__ == "__main__":
    main()
