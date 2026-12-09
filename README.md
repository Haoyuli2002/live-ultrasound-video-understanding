# Live Ultrasound Video Understanding

[English](README.md) | [简体中文](README_zh.md)

Streaming video question answering: a model watches a video second by second, waits while the visual evidence is insufficient, and answers when it becomes sufficient. The repository has two active lines of work.

| Line | What | Where |
|---|---|---|
| Streaming ultrasound | A benchmark for streaming ultrasound video understanding (MICCAI submission), and the Event Retrieval model evaluated on it | `main` |
| General video | The same model trained and evaluated on general streaming-video data (OneStreamer, OVO-Bench, ProReady-QA) | branch `general-video` |

## Streaming ultrasound benchmark

- **Rules**: [docs/BENCHMARK_RULES_en.md](docs/BENCHMARK_RULES_en.md) ([中文](docs/BENCHMARK_RULES_zh.md)). Seven question types (observation, recall, comparison, multi-event, operation, proactive, notification), scoring windows on a 1 fps decision clock, an organ-check track and multiple-choice companions.
- **Data**: on scratch under `cluster_data/benchmark_sbs/` (not in Git): `qa.jsonl`, `videos.jsonl`, aligned frames and the per-video authoring tools.
- **Progress**: [progress/](progress/README.md).
- **Judging**: `scripts/judge_text_answers.py`, `scripts/judge_video_answers.py`; `scripts/qa_quality_check.py` flags items for human review.

## Event Retrieval model

Code and documentation: [`event_retrieval/`](event_retrieval/README.md). At each second the language model (Qwen3.5) reads three visual inputs and generates `<WAIT> reason` or `<ANSWER> answer`:

| Input | Content |
|---|---|
| Long Q-Former | The top-5 past events retrieved for the question from a causal per-video event index |
| Short Q-Former | A summary of the recent frames |
| Direct frames | The newest frames as raw visual tokens |

- Evaluation protocol: [event_retrieval/EVALUATION_PROTOCOL_zh.md](event_retrieval/EVALUATION_PROTOCOL_zh.md).
- Benchmark replay: `event_retrieval/bench_replay.py`, `event_retrieval/organ_check_replay.py`.
- Baselines: [`offline_baseline/`](offline_baseline) (offline VLMs called once per second) and [`online_baseline/`](online_baseline) (Dispider, VideoLLM-online, Streamo).
- `endtoend/` and `StreamReady/` are earlier code that the model still imports (data loading, answer matching, backbone test fixtures). Keep them in place.

## General video

`general_video/` lives on the `general-video` branch and reuses the Event Retrieval implementation on `main`; its data and runs are under scratch `cluster_data/general_video/`.

## Setup

```bash
source /dss/dsshome1/04/ge75vid2/miniconda3/etc/profile.d/conda.sh
conda activate ultrasound
export PYTHONPATH="$PWD:$PWD/StreamReady:$PWD/results/streamready_e2e_setup/deps"
python -m unittest event_retrieval.test_train event_retrieval.test_stream \
    offline_baseline.test_run online_baseline.test_online
```

API keys go in `.env` (template: `.env.example`). Data, checkpoints and logs are never committed; see [docs/WORKSPACE.md](docs/WORKSPACE.md) for the layout and [AGENTS.md](AGENTS.md) for the logging and checkpoint rules. Every training submission and commit is recorded in [programs.md](programs.md).

## Demos

`demo/` holds review pages (ultrasound QA explorer, StreamRAG holdout segmentation, ActivityNet-QA, MovieChat, training monitor); large files use Git LFS. `viz/` is the older QA and Stage 1 visualizer.

## Earlier work

The three-stage pipeline (Stage 1 pretraining, Stage 2 visual memory, Stage 3 answerability), the older QA generators, the crawler and their Slurm scripts are in [`archive/legacy_pipeline/`](archive/legacy_pipeline/README.md); their documents are in [docs/archive/](docs/archive/README.md).
