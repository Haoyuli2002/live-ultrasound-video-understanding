# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Current work (2026-12-14)

There are two active lines:

1. **Streaming ultrasound** (`main`).
   - **MICCAI streaming ultrasound benchmark.** Rules: `docs/BENCHMARK_RULES_en.md` and `_zh.md`; keep the two in sync. Data: `cluster_data/benchmark_sbs/`. Current state, scores and open decisions: `progress/benchmark_handover_20261214_zh.md`; open tasks: `progress/TODO_zh.md`; per-video construction record: `progress/benchmark_qa_progress_20261204.md`.
   - **Event Retrieval model** (Long / Short Q-Former + Qwen3.5). Code is in `event_retrieval/`; baselines in `offline_baseline/` and `online_baseline/`.
2. **General video**. `general_video/` trains and evaluates the same model on general streaming-video data; it reuses `event_retrieval/`. The current code is in this working tree on `main`, not committed yet (2026-12-14); branch `general-video` holds an older version. Start from `general_video/README.md`.

Progress documents go in `progress/`, which is indexed by `progress/README.md`.

Model lines: v1 = uniform history without retrieval, v2 = recurrent long memory (`event_retrieval/recurrent_memory.py`), v3 = one model for event segmentation, relevance scoring and answering with segment citation (per-event 32-token memory). v3 is a design only (`progress/V3_DESIGN_zh.md`); v3.1 = fixed 24 s windows, each encoded once into 32 tokens, supervised scorer, no segmentation task. v3.1 is implemented (`event_retrieval/v31*.py`) and trained on the general-video line (data/training iterations r02, r03; r04 in training, `general_video/docs/v31_r04_final_zh.md`); it has not been run on the ultrasound benchmark. Mark new runs with `model_line`. The older config field `architecture_version: 'v2'/'v3'` is an unrelated earlier naming.

The following are historical and must not be treated as current:
- the three-stage pipeline in `archive/legacy_pipeline/` (Stage1/2/3, `pretrain/`, the older `QA/` generators, the crawler, the old `scripts/` and `scripts/slurm/`);
- older documents in `docs/archive/`.

`endtoend/` and `StreamReady/` are also earlier work, but `event_retrieval/` and `general_video/` import them (`endtoend.data`, `endtoend.answer_metrics`, StreamReady test fixtures). Do not move or delete them.

Follow root `AGENTS.md`: update `programs.md` before every training submission or commit, and put future checkpoints on scratch.

## Context

Research repo (TUM guided research) for real-time ultrasound video understanding. This checkout lives on the **LRZ AI Systems Slurm cluster** at `/dss/dsshome1/04/ge75vid2/haoyu/live-ultrasound-video-understanding`; edit, test, commit and push directly here.

Most `docs/*.md` are written in Chinese. Match the language of the file you are editing.

## Environment

```bash
source /dss/dsshome1/04/ge75vid2/miniconda3/etc/profile.d/conda.sh
conda activate ultrasound      # `cv2 not found` almost always means this step was skipped
export PYTHONPATH="$PWD:$PWD/StreamReady:$PWD/results/streamready_e2e_setup/deps"
```

API keys live in `.env` (gitignored, template in `.env.example`). Never `export` them manually — `scripts/_env_loader.py` is imported for its side effect by everything that needs them.

## Layout

`docs/WORKSPACE.md` is the reference for what lives where.

```
event_retrieval/     segmentation, causal event index, retrieval, Long/Short Q-Formers, training, replay
offline_baseline/    offline VLMs called once per second on the benchmark
online_baseline/     Dispider, VideoLLM-online, Streamo
scripts/             judge_text_answers.py, judge_video_answers.py, qa_quality_check.py, demo builders
docs/                BENCHMARK_RULES_{en,zh}.md, QA_EVENT_RULES_zh.md, cluster guide
progress/            progress records
cluster_data/        link to scratch: benchmark_sbs/, experiments/, general_video/, videos/  (not in Git)
```

The benchmark's authoring tools are on scratch under `cluster_data/benchmark_sbs/tools/`, not in the repository.

## Running things

Long jobs go through Slurm; `docs/LRZ_CLUSTER_GUIDE.md` has the cluster cheat sheet.

```bash
squeue -u ge75vid2
sacct -j <job_id> --format=JobID,State,ExitCode,Elapsed,MaxRSS

# interactive debugging
srun --partition=mcml-hgx-h100-94x4 --qos=mcml --gres=gpu:1 \
     --cpus-per-task=4 --mem=32G --time=04:00:00 --pty bash
```

Checks (unittest, no pytest):

```bash
python -m unittest event_retrieval.test_train event_retrieval.test_parallel_replay \
    event_retrieval.test_holdout_replay event_retrieval.test_stream \
    offline_baseline.test_run online_baseline.test_online
```

## Conventions worth keeping

- Training/inference entry points set `os.environ.setdefault("TRANSFORMERS_NO_TF", "1")` *before* importing transformers. Keep it at the top of any new entry point.
- `requirements.txt` pins `numpy<2` (and matching pyarrow/pandas/sklearn ranges) — do not relax without checking the environment.
- Some source videos are unreadable by OpenCV; run `scripts/transcode_videos_for_opencv.py` first.
- `cluster_data/`, `logs/`, `results/`, `work/`, checkpoints and all media are gitignored. Never commit data or checkpoints.
- `results/streamready_e2e_setup/deps` is on `PYTHONPATH` for running jobs; do not delete it.
- Benchmark QA text is English; Chinese goes only in `*_zh` fields.
