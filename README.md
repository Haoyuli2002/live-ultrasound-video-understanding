# Live Ultrasound Video Understanding

[English](README.md) | [简体中文](README_zh.md)

Streaming video question answering: a model watches a video second by second, waits while the visual evidence is insufficient, and answers when it becomes sufficient. The repository has two active lines of work.

| Line | What | Where |
|---|---|---|
| Streaming ultrasound | A benchmark for streaming ultrasound video understanding (MICCAI submission), and the Event Retrieval model evaluated on it | `main` |
| General video | The same model trained and evaluated on general streaming-video data (Streamo, OneStreamer, OVO-Bench, ProReady-QA) | `general_video/` |

## Start here

Status on 2026-12-14: the benchmark has 89 videos and 1,202 open-ended items (770 with a multiple-choice companion), and no item has been reviewed by a human yet. Five offline models have been scored on all items; the best main-metric score is 10.0%. Model v3.1 is implemented and being trained on the general-video line; it has not been run on the ultrasound benchmark.

**To review the project** (about an hour):

1. This page.
2. The kickoff document, a ten-section overview with a worked example and the preliminary results. It is a private claude.ai page; ask the owner for access. Link in [progress/README.md](progress/README.md).
3. [docs/BENCHMARK_RULES_en.md](docs/BENCHMARK_RULES_en.md): what a benchmark item is and how an answer is scored.
4. [progress/README.md](progress/README.md): current size of the benchmark, the progress records and the review pages.
5. [progress/V3_DESIGN_zh.md](progress/V3_DESIGN_zh.md) (Chinese): the model design and the measurements behind it.

**To start working in the repository** (a new contributor or an AI agent), read in this order:

1. [CLAUDE.md](CLAUDE.md): the two active lines, what is historical, the environment and the conventions.
2. [AGENTS.md](AGENTS.md): binding rules. Update `programs.md` before every training submission and every commit; checkpoints go on scratch; one checkpoint per epoch.
3. [docs/WORKSPACE.md](docs/WORKSPACE.md): what lives where, in the repository and on scratch.
4. The last screen of [programs.md](programs.md): what happened most recently. The file is a long append-only log; read the end, not the whole.
5. For benchmark work: [progress/benchmark_handover_20261214_zh.md](progress/benchmark_handover_20261214_zh.md) (Chinese; current state, scores, open decisions), [docs/BENCHMARK_RULES_en.md](docs/BENCHMARK_RULES_en.md), then [docs/qa_pipeline/README.md](docs/qa_pipeline/README.md) for how items are written and checked.
6. For model work: [event_retrieval/README.md](event_retrieval/README.md), [event_retrieval/EVALUATION_PROTOCOL_zh.md](event_retrieval/EVALUATION_PROTOCOL_zh.md), then [progress/V3_DESIGN_zh.md](progress/V3_DESIGN_zh.md). For general video also [general_video/README.md](general_video/README.md).
7. Run the unit tests in [Setup](#setup) to confirm the environment.

Rules that are easy to break: benchmark videos never enter training data; never commit data, checkpoints or `.env`; do not move `endtoend/`, `StreamReady/` or `results/streamready_e2e_setup/deps`; leave running jobs of other sessions alone; keep the two language versions of the benchmark rules in sync.

## Streaming ultrasound benchmark

- **Rules**: [docs/BENCHMARK_RULES_en.md](docs/BENCHMARK_RULES_en.md) ([中文](docs/BENCHMARK_RULES_zh.md)). Four categories (Proactive QA, Proactive Interaction, Current-view Perception, Memory QA) covering seven question types (observation, recall, comparison, multi-event, operation, proactive, notification). The main metric is the share of items answered on time with a content score of 3, averaged over the four categories. Scoring windows are set on a 1 fps decision clock. There is also an organ-check track and a set of multiple-choice companions.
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

Model lines: **v1** reads uniformly sampled history without retrieval; **v2** keeps a recurrent long memory updated every 24 s; both are trained on the general-video line. **v3** is one model that segments the stream into events, scores which stored events are relevant to a question, and answers while citing the segments it relied on (every event keeps its own 32 tokens); it is a design only, see [progress/V3_DESIGN_zh.md](progress/V3_DESIGN_zh.md). **v3.1** (finalised 2026-12-12; implemented in `event_retrieval/v31*.py`, in training on the general-video line) replaces learned segmentation with fixed 24 s windows: each finished window is encoded once into 32 tokens, the same Qwen scores every window against the question (log P(Yes) − log P(No), trained with binary cross-entropy), and up to 8 windows with a positive score are read in time order. The table above describes the structure used for the ultrasound results so far.

- Evaluation protocol: [event_retrieval/EVALUATION_PROTOCOL_zh.md](event_retrieval/EVALUATION_PROTOCOL_zh.md).
- Benchmark replay: `event_retrieval/bench_replay.py`, `event_retrieval/organ_check_replay.py`.
- Baselines: [`offline_baseline/`](offline_baseline) (offline VLMs called once per second) and [`online_baseline/`](online_baseline) (Dispider, VideoLLM-online, Streamo).
- `endtoend/` and `StreamReady/` are earlier code that the model still imports (data loading, answer matching, backbone test fixtures). Keep them in place.

## General video

`general_video/` reuses the Event Retrieval implementation. The current code is in the working tree on `main` and not committed yet (2026-12-14); the `general-video` branch holds an older version. Data and runs are under scratch `cluster_data/general_video/`. Ultrasound and general-video results are evaluated and reported separately. See [general_video/README.md](general_video/README.md).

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
