"""Scratch namespaces for the ultrasound and general-video experiments."""
from pathlib import Path

CLUSTER_DATA = Path("/dss/mcmlscratch/04/ge75vid2/haoyu/live-ultrasound-video-understanding/cluster_data")
ULTRASOUND_RUNS = CLUSTER_DATA / "experiments/event_retrieval"
GENERAL = CLUSTER_DATA / "general_video"
GENERAL_RUNS = GENERAL / "experiments/event_retrieval"
GENERAL_DATA = GENERAL / "datasets"
OVO = GENERAL / "benchmarks/ovo"


def within(path, root):
    path = Path(path).resolve()
    if root not in path.parents:
        raise ValueError(f"{path} must be inside {root}")
    return path


def ultrasound_path(path):
    path = Path(path).resolve()
    if GENERAL in path.parents:
        raise ValueError(f"General-video path cannot be used by the ultrasound workflow: {path}")
    return path


def training_input(path, general_video):
    return within(path, GENERAL_DATA) if general_video else ultrasound_path(path)
