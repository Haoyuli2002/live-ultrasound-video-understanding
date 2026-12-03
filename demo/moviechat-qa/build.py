"""Build the MovieChat review page from the audited pilot, with gated media loaded separately."""
from pathlib import Path
import json

HERE = Path(__file__).resolve().parent
PILOT = HERE.parents[1] / "results/moviechat_qa_pilot3"


def rows(name):
    return [json.loads(line) for line in (PILOT / (name + ".jsonl")).read_text().splitlines()]


def main():
    data = {name: rows(name) for name in ("videos", "source_audit", "qa", "reviews")}
    for review in data["reviews"]:
        review.pop("visible_pts")
        review.pop("viewed_seconds")
    content = json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", "\\u003c")
    html = (HERE / "template.html").read_text().replace("__DATA__", content)
    (PILOT / "index.html").write_text(html)


if __name__ == "__main__":
    main()
