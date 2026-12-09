"""Resolve a clip descriptor while retaining the source MP4's presentation clock."""
import json
import math
from pathlib import Path


def source_window(path):
    if not path.name.endswith(".os-window.json"):
        return path, 0.0, None
    spec = json.loads(path.read_text())
    start, end = spec["start"], spec["end"]
    if not all(math.isfinite(x) for x in (start, end)) or not 0 <= start <= end:
        raise ValueError(f"Invalid source window in {path}")
    return Path(spec["source"]).resolve(strict=True), start, end
