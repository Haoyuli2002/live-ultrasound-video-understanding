# Live Ultrasound Video Understanding

> **Archived 2026-12-10.** This is the former root README for the three-stage pipeline (Stage 1/2/3, pretraining, the older QA generators). Paths are relative to this directory; links to `docs/` and `demo/` point to the repository root and are not maintained. Current work: [root README](../../README.md).


> **Current work (2026-12-04).** Two active tracks:
> - the MICCAI streaming ultrasound benchmark, with rules in [BENCHMARK_RULES_en](docs/BENCHMARK_RULES_en.md);
> - the Event Retrieval model, in [`event_retrieval/`](event_retrieval/README.md).
>
> Progress records are indexed in [progress/README.md](progress/README.md). Older Stage1/2/3, pretraining and QA v3 documents are in [docs/archive/](docs/archive/README.md); the design and commands below are historical.

Repository layout and data locations: [Workspace](docs/WORKSPACE.md).

**10 视频数据 demo**：见 [本地启动说明](demo/ultrasound-qa/README.md)。安装 Git LFS 并拉取后，运行 `python3 demo/ultrasound-qa/serve.py`，浏览器自动打开；包含 286 条 QA、完整视频与证据帧，无模型或 GPU 依赖。

[English](README.md) | [简体中文](README_zh.md)

A research project on **streaming evidence sufficiency for ultrasound video question answering**: continuously observe a video, wait while visual evidence is insufficient, and answer when sufficient evidence becomes available.

The intended system combines ultrasound domain pretraining, bounded visual memory, and an explicit answerability decision. The repository contains data preparation tools, training and evaluation baselines, and an evolving implementation of this design. It is not yet a complete, validated online clinical system.

## Design and implementation status

The [reference design](docs/archive/live_ultrasound_reference_implementation_final_zh.md) defines the intended three-stage system. [Pipeline commands](docs/archive/HOW_TO_RUN_PIPELINE.md) collect operational examples; some examples still describe legacy baselines. CLI arguments and the status notes below should be checked when reproducing an experiment.

| Component | Intended design | Current implementation |
|---|---|---|
| Data preparation | Video collection, ASR transcription, ASR text cleanup, and clipping | Crawler, ASR, video clipping, filtering, and Qwen3.5-27B segment-level ASR cleanup scripts exist |
| VLM labeling | Classify videos, annotate anatomy and clinical scenarios, and filter by training stage | Qwen3.5 primary labeling, optional Gemini cross-validation, label merging, and pretrain/compression/sft keep-flag filtering exist |
| Stage 1: domain pretraining | Paired `0→start`, `0→end`, and historical-ASR-mask views → one complete narration sentence | New independent `stage1/` data, LoRA training, and visual-control evaluation code; GPU run pending |
| VLM data generation: local/block/global summaries | Generate six ten-second, one whole-minute, and one cumulative visual summary per full minute for Stage 2 | New `stage2.annotate` and `stage2.build_data` code exists; the teacher prompt produces **multi-perspective structured summaries** using a fixed set of seven facet labels. Labels meeting this specification have not yet been generated or reviewed, and old minute-level labels cannot be used directly |
| Stage 2: visual memory | One short-memory token per second; every 60 seconds replace long memory with 60 new tokens; local/global summary supervision | Chronological training, 8-rank DDP (x8 or 2×x4), streaming, validation, and epoch-boundary resume are implemented; GPU run pending |
| QA construction | Annotate `query_time` and earliest sufficient-evidence `answer_time`, with validation | Generation, validation, and WAIT/ANSWER expansion exist; automatic timestamps are candidate annotations, not expert ground truth |
| Stage 3: answerability + QA | `<DECISION>` hidden state → BCE classification; NTP for both WAIT reasons and ANSWER text | Two-model loading, a dedicated BCE head, the documented input order, and single-sample BCE+NTP are implemented; training CLI, generation, and multi-question KV caching remain open |
| Eval | Causal streaming evaluation of answerability, response timing, answer quality, memory retention, and runtime | Pretraining, memory, and QA baseline evaluation scripts exist; the complete online loop and benchmark protocol remain to be implemented and validated |

## Model workflow

ASR supports data preparation, provides Stage 1 targets, and supplies earlier narration in two Stage 1 conditions. Stage 2, Stage 3, and online inference do not receive ASR. Offline annotators may inspect future video to construct labels, but model decisions use only evidence available at the decision time.

### Stage interfaces and handoffs

The three stages use the same **`Qwen/Qwen3.5-2B` backbone**. Stage 2 adds parameters on top of Stage 1. Stage 3 loads two independent copies of the complete Stage 2 state: one frozen memory model and one trainable decision model. Every adapter must use the exact same base model identifier; Qwen3-VL and Qwen3.5 adapters are not interchangeable.

| Stage | New trainable parameters | Produces | Next stage consumes |
|---|---|---|---|
| Stage 1 | LoRA on `q/k/v/o_proj` + `gate/up/down_proj` (`stage1/model.py:65-68`) | LoRA adapter at `stage1_output/final` | Stage 2 base weights |
| Stage 2 | New LoRA **plus** two learnable token embeddings `<SHORT_MEM>` / `<LONG_MEM>` via PEFT `trainable_token_indices` (`stage2/model.py:32-48`) | adapter + resized embeddings at `stage2_output/final`; online memory vectors and optional streamed `.pt` | Stage 3 memory inputs |
| Stage 3 | Frozen Stage 2 memory model plus an independent Stage 2 copy with new LoRA, `<DECISION>`/`<WAIT>`/`<ANSWER>` tokens, and BCE head | Single-sample BCE/NTP interface implemented; complete training and online-inference artifacts remain open | — |

**Stage 1 → Stage 2.** Stage 2 loads the Stage 1 adapter and bakes it into the backbone with `PeftModel.from_pretrained(base, base_adapter).merge_and_unload()` (`stage2/model.py:21-22`), then adds its own LoRA and the two new token rows. The domain knowledge from Stage 1 is therefore frozen into the weights before memory training begins. The merged adapter path is recorded in `training_config.json` so inference can reproduce it (`stage2/stream.py:46-50`).

**What the new tokens are.** `<SHORT_MEM>` and `<LONG_MEM>` are not extra modules; they are two new rows in the embedding table (`stage2/model.py:23-24`) used as learnable **readout query positions**. One `<SHORT_MEM>` after each frame yields that second's short-memory vector (`encode_frame`, `stage2/model.py:50-65`). Sixty `<LONG_MEM>` queries over `[detached old long, current 60 short]` yield 60 new long-memory vectors that fully replace the previous long memory (`update_long`, `stage2/model.py:67-79`). Only the LoRA weights and these two embedding rows receive gradients; the rest of the vocabulary stays frozen.

**Stage 2 → Stage 3.** At inference, `stage2/stream.py` runs the same causal 1-FPS recurrence **without teacher labels** and saves a `.pt` with `snapshots` (per-minute long-memory snapshots), `final_long` (shape `[1, 60, hidden]` once at least one minute elapsed), and `final_short` (shape `[1, k, hidden]`, `k<60`, the current partial minute) (`stage2/stream.py:14-31,62-64`). These are **memory vectors, not text**: the local/block/global text summaries exist only as Stage 2 training targets to make the vectors reconstructable (`reconstruction_loss`, `stage2/model.py:81-102`); Stage 3 consumes the compressed vectors directly as the `[Long memory] [Short memory]` prefix shown in the Stage 3 input diagram below.

**Current Stage 2 → Stage 3 status.** `stage3/model.py` reconstructs the exact base → Stage 1 merge → Stage 2 memory-token/adapter chain for both models. It implements a registered device-safe BCE head, the documented system → memory → question → decision input order, stop-gradient checks, and a single-sample BCE+NTP forward. QA timestamp scheduling, the live two-model training CLI, thresholded text generation, and multi-question KV branching are not implemented. `QA/train/train_summary_decide.py` remains a legacy single-model baseline.

#### Per-stage input / target with examples

Each stage below lists the model input, the supervision target, and one concrete example. Field names match the actual code.

**Stage 1 — domain next-sentence prediction** (`stage1/data.py:105-117`, `stage1/model.py:14-55`)

- **Input**: causal video frames over `[0, video_window_end]` (at most 120 frames per sample within that range) + an `Earlier narration:` block (the historical ASR before the target sentence, or `[ASR MASKED]` in the mask condition) + an instruction line. Each sentence yields **three conditions**: `before_with_asr` (video up to sentence start + historical ASR), `through_with_asr` (video up to sentence end + historical ASR), and `before_mask_asr` (video up to sentence start + masked ASR).
- **Target**: the **same** complete narration sentence (`target`). Only target tokens contribute to the loss; system, frames, historical ASR, and instruction are masked (`model.py:49-51`).

```text
Real example (8V649L5Q368, before_with_asr)
  Input  = frames[0–4.46s] + "Earlier narration: Hi, I'm Dr. John Kugler ... series."
  Target = "Today, we're going to be learning about lung ultrasound."
  before_mask_asr: same Input/Target, but narration → "[ASR MASKED]".
```

**Stage 2 — chronological visual memory** (`stage2/build_data.py`, `stage2/model.py`, `stage2/train.py`)

- **Input**: **silent** video, one frame per completed second (no ASR), processed chronologically.
- **Target** (eight teacher labels per full minute `T`, grouped into one block): six 10-second local summaries `local_sub_summaries`, one `[T-60,T)` block summary `block_summary_target`, and one `[0,T)` cumulative summary `global_summary_target`. Training reconstructs the matching memory vectors (short/block/global) from these texts with loss weights `1:1:1`.
- Each summary is **multi-perspective structured**: the teacher emits labelled clauses using a fixed set of seven facet labels (`View`/`Anatomy`/`Probe`/`Finding`/`Dynamic`/`Measure`/`Change`). Local, block, and global summaries use partly overlapping subsets with different emphases. Their 40/80/90-word limits are current experiment hyperparameters, not values mathematically derived from memory capacity. Annotation retries invalid output, and `stage2.build_data` validates the schema again.

```text
Illustrative example (first minute, block_window=[0,60])
  Input = one frame per second, seconds 0..59 (silent)

  Each loss = reconstruction_loss(memory vectors, target text, kind):
    teacher-forced CE on the target tokens only (memory + prompt masked).

  Lshort  (fires 6x, end of each 10s):
    memory = that 10s's 10 short vectors        e.g. [40,50) -> short[40..49]
    target = "Transverse right-liver view; no focal lesion."    (local[4])
    loss   = CE(target | 10 short vectors)

  Lblock  (fires 1x, at 60s):
    memory = all 60 short vectors of the minute
    target = "This minute: right-liver sweeps complete, no mass."  (block)
    loss   = CE(target | 60 short vectors)

  Lglobal (fires 1x, at 60s):
    memory = 60 NEW long vectors from update_long(prev_long, 60 short)
    target = "So far: right-liver planes scanned, homogeneous."    (global)
    loss   = CE(target | 60 long vectors)

  Per-step update:
    seconds 10,20,30,40,50 -> total = Lshort
    second  60             -> total = Lshort + Lblock + Lglobal   (1:1:1)
```

**Stage 3 — answerability decision + QA** (new scaffold in `stage3/model.py`; `QA/train/train_summary_decide.py` is a legacy baseline)

- **Input**: a shared memory prefix `[system/template][Long memory][Short memory]` + the current question + a `<DECISION>` readout token. Memory comes from Stage 2 `stream.py` vectors and is not rewritten per question.
- **Target**: (1) an answerability binary label `y` (`y=0` insufficient evidence / `y=1` sufficient evidence) supervises the `<DECISION>` logit with BCE; (2) a text target supervised by NTP — `<WAIT>` plus a reason naming the currently missing evidence when `y=0`, or `<ANSWER>` plus a visually supported answer when `y=1`.

```text
Illustrative example — Question: "Is there a stone in the right kidney?"
  Time A (kidney not yet scanned): Input=[memory]+Q+<DECISION>
    → y=0, "<WAIT> Right kidney not shown yet; only liver scanned."
  Time B (kidney shown, echogenic focus): Input=[memory]+Q+<DECISION>
    → y=1, "<ANSWER> Echogenic focus with shadowing in lower pole; likely a stone."
```

### Video collection, ASR transcription, and clipping

Use `UltrasoundCrawler_KeyCode_20260323_v2/` to collect ultrasound videos from YouTube/Bilibili. `QA/prepare/run_prepare.py` runs ASR transcription and video clipping, producing timestamped transcripts and clip metadata for training-sample and QA construction.

### VLM labeling

Before constructing training data, label videos with `scripts/data/classify_ultrasound_video_type_teacher.py`. The primary teacher is Qwen3.5 served through a local vLLM OpenAI-compatible endpoint; Gemini via OpenRouter can provide optional cross-validation. This step determines video type and stage suitability, independently of Stage 2 visual-summary annotation.

| Video label | Meaning | Merged-label keep policy |
|---|---|---|
| `hands_on_ultrasound_teaching` | Hands-on scanning and ultrasound instruction | All three stages |
| `pure_ultrasound_scan` | Ultrasound machine output / cine loop | All three stages |
| `ultrasound_ppt_lecture` | Ultrasound slide lecture | Pretraining only |
| `mixed_ultrasound_teaching` | Mixed scanning, instruction, and slides | Pretraining only; clipping required |
| `ultrasound_image_discussion` | Static ultrasound image discussion | Pretraining only |
| `non_ultrasound_or_irrelevant` | Non-ultrasound or irrelevant content | Drop from all stages |
| `uncertain` | Undetermined type | Drop after merging; review required |

Raw annotations also contain confidence, `anatomy_regions`, `clinical_scenarios`, `scan_views_or_targets`, language and supporting evidence, content flags for real-time ultrasound/probe/patient/slides, estimated ultrasound fraction, teaching value, clipping needs, visual evidence, and `keep_for_pretrain`, `keep_for_compression`, `keep_for_sft`.

The merger uses agreement and confidence differences to select a final label and emits review metadata such as `needs_human_review`. It recomputes keep flags from the final class. Raw teacher labels may retain uncertain videos for pretraining audit or assign different flags to some mixed videos; the merged policy is the table above. Teacher agreement is not expert validation, and filtering does not perform clipping automatically.

### Stage 1: ultrasound domain pretraining

**ASR cleanup before sample construction.** This is an LLM-assisted data-cleaning and light text-polishing step, separate from VLM labeling and Stage 2 teacher supervision. `stage1.clean_asr` takes timestamped Whisper transcript JSON files and a pretrain keep-map of video IDs. It sends only ASR segment text, indices, and timestamps to the local `Qwen/Qwen3.5-27B` vLLM endpoint, with two neighboring segments on each side as text context by default. Neither source video nor audio is sent. For each group of eight segments, the LLM returns one punctuated `clean_text` per segment and explicit `from`/`to`/`reason` records for terminology corrections. The script keeps segment boundaries and timestamps, rejects missing/reordered segments, undeclared lexical edits, and large rewrites, grounds declared corrections at the word level, and processes already-punctuated ASR as well. A malformed or unverifiable response skips only that video (writing no output), records a `"status":"failed"` audit row, and continues; the script exits non-zero when any video failed, so the pipeline stops before merging partial coverage.

Each selected video produces a new transcript JSON: `segments` and `full_text` contain cleaned text; `raw_segments` and, when present, `raw_full_text` preserve the source. `asr_cleaning.term_corrections` and a separate JSONL audit record term edits. Original transcript files are not overwritten. `stage1.data` reads the cleaned `segments`, estimates sentence boundaries/times within ASR segments, and writes the three-condition Stage 1 sample JSONL. The cleaner has only text evidence, so term corrections and timing estimates need review against source audio before training. See [the Stage 1 data flow](stage1/README.md) and [cluster commands](docs/archive/HOW_TO_RUN_PIPELINE.md).

For the current train split, the first GPU pilot cleans only the seven videos that produced no samples, then merges their rows with the existing 186-video baseline. The merge checks coverage of all 193 pretrain-selected videos before the separate Stage 1 training job starts.

The new `stage1/` path creates three matched views for each target sentence `[start,end]`: video `0→start` with earlier ASR, video `0→end` with earlier ASR, and video `0→start` with earlier ASR masked. All predict the same complete sentence; target and later ASR are excluded from the prompt. Up to 120 frames are sampled across each selected interval. The model uses Qwen3.5 LoRA with video-level validation; normal, blank, and shuffled-frame inference checks visual dependence. See [stage1/README.md](stage1/README.md). The earlier `pretrain/` baseline remains available.

### Stage 2: visual-summary supervision and recurrent memory

A teacher VLM generates three targets from silent video clips: ten-second summaries, the current 60-second summary, and the cumulative summary from the video beginning. Each summary uses labelled clauses from the fixed seven-label facet set; the three granularities use partly overlapping subsets with different emphases and explicit word-budget hyperparameters. At each full minute boundary `T`, it writes eight independent labels: six ten-second intervals, one `[T-60,T)` block summary, and one `[0,T)` global summary. Invalid structure is retried during annotation and checked again by the data builder. The annotator sends each video interval directly instead of selecting a fixed set of image frames; the teacher service still decodes and samples video internally, so brief findings need review. Stage 2 does not receive ASR input and trains as follows:

- Process each video chronologically from its beginning, generating one short-memory token per second.
- Every ten seconds, reconstruct the interval's summary from its ten short tokens, compute `Lshort`, and update parameters. Detach and retain these short states until the minute ends.
- Every 60 seconds, reconstruct the whole-minute summary from the current 60 short tokens to compute `Llocal`. Also combine `detach(L_previous) + S_current` to produce 60 new long tokens, then reconstruct the cumulative summary to compute `Lglobal`.
- At the 60-second boundary, sum the final ten seconds' `Lshort`, the current minute's `Llocal`, and the cumulative-history `Lglobal` with weights `1:1:1` for one optimizer update. The preceding 50 seconds' short states participate but receive no gradients from this update.
- Detach the new long memory before carrying it into the next minute and clear the current short memory. Retain only the latest long-memory state, which recursively carries accumulated history.

Training rows contain `local_sub_summaries`, an independent `block_summary_target`, and `global_summary_target`. An incomplete final minute supervises only complete ten-second windows. CPU schedule and gradient tests pass; end-to-end Qwen/LoRA training remains unverified.

### Stage 3: answerability and multi-question KV caching

The Stage 3 model and single-sample loss interface are partially implemented in `stage3/model.py`: exact Stage 2 initialization, frozen-memory loading, stop-gradient enforcement, a device-safe BCE head, and BCE+NTP wiring are present. QA timestamp scheduling, the live two-model training loop, thresholded generation, and multi-question cache management remain open. The existing `QA/train/train_summary_decide.py` is a legacy single-model baseline.

#### Input and causal attention

```text
Shared prefix                         Independent suffix per question
[Fixed system / template] [Long memory] [Short memory] [Question] [<DECISION>]
                                                               |
                                               decision hidden state h_dec
                                                               |
                                                 Linear → logit z → sigmoid
                                                               |
                                                          WAIT / ANSWER
```

Long and Short are continuous memory embeddings. Causal attention lets the final `<DECISION>` position read the current memory and complete question. Persistent memory is maintained from video independently of questions; each question reads the same memory without writing its question-conditioned states back into it. The first baseline uses memory and question only; current raw frames remain an ablation.

#### BCE for `<DECISION>` and NTP for WAIT/ANSWER text

`<DECISION>` is an input readout token, not generated text. Each question at each decision timestamp has a binary label: `y=0` for insufficient evidence and `y=1` for sufficient evidence. **Both WAIT and ANSWER examples receive BCE and NTP supervision**; their text targets differ:

```text
Input: shared memory prefix + Question + <DECISION>
Decision: z = Linear(h_dec)
          L_decision = BCEWithLogitsLoss(z, y)

WAIT   (y=0): text target = <WAIT>   + a specific reason naming missing evidence
ANSWER (y=1): text target = <ANSWER> + a visually supported answer

L_text = NTP(the corresponding text target)
L_stage3 = λ_decision · L_decision + λ_text · L_text
```

Place the target after `<DECISION>` in the assistant output. Next-token prediction (NTP) supervises only output tokens, including the `<WAIT>`/`<ANSWER>` marker and its reason/answer. Mask the fixed prefix, memory, question, `<DECISION>`, and assistant template from text loss. A WAIT reason identifies evidence missing **at the current time** without revealing future visual details or conclusions. Causal attention prevents `<DECISION>` from seeing the later target text, so BCE and NTP can be computed in one training forward.

At inference, use the BCE logit and threshold to select WAIT or ANSWER, then generate the corresponding text from that question's memory snapshot. WAIT returns a marker and specific reason while keeping the question active; ANSWER returns a marker and answer. The selected `<WAIT>`/`<ANSWER>` prefix can be fixed before generating the rest to keep text consistent with the decision. Initially set `λ_decision = λ_text = 1`.

#### Multiple questions: shared prefix, independent decisions

Compute the shared prefix once per decision timestamp, then branch independently for each active question:

```text
Fixed prefix + Long + Short → shared prefix KV cache
                              ├── Q1 + <DECISION> → logit1 → WAIT reason / ANSWER answer1
                              ├── Q2 + <DECISION> → logit2 → WAIT reason / ANSWER answer2
                              └── Q3 + <DECISION> → logit3 → WAIT reason / ANSWER answer3
```

Do not concatenate questions: Q2 must not read Q1. Each question has its own `<DECISION>`, logit, and WAIT-reason/ANSWER-text branch. In the first baseline, finish the memory update and rebuild the shared prefix cache once at each new decision timestamp. Isolate mutable question suffixes so one branch cannot contaminate another's KV state.

#### KV cache updates and invalidation

- **New evidence:** recompute each WAIT question and `<DECISION>` against the new memory prefix; the old question KV does not contain new evidence.
- **Minute boundary:** replacing long memory and clearing short memory invalidates the old prefix cache. Video, model weights, template, or position-configuration changes also invalidate it.
- **Answer generation:** keep the triggering memory snapshot and that question's branch; later video updates must not mutate the in-flight answer state.

Persistent memory embeddings and per-layer attention KV caches are distinct states. This cache reuse is for multi-question inference, not reuse of training graphs across optimizer updates. The implementation should check cached versus full-forward logits and invariance to question order.

## Repository map

```text
stage1/                   New paired-condition Stage 1 implementation
stage2/                   New chronological Stage 2 implementation
stage3/                   Two-model answerability scaffold (BCE + NTP)
pretrain/                  Earlier Stage 1/2 experiments and baselines
  build_samples.py         ASR-supervised sample construction
  train.py / infer.py      Domain pretraining and inference
  build_teacher_memory_summary_samples.py
  memory_dataset.py / memory_collator.py
  train_memory_compression.py / infer_memory_compression.py
  eval_memory_compression.py
QA/                        Temporal QA construction and SFT baselines
  prepare/                 ASR and clipping preparation
  generator.py             Streaming QA candidates with two timestamps
  offline_generator.py     Offline QA candidates
  validator.py             Temporal/evidence validation
  merger.py / run.py        Export, WAIT/ANSWER expansion, pipeline driver
  train/                   Direct QA and memory-based SFT baselines
  eval/                    Baseline inference and prediction analysis
  schema.md                QA and training data schema
scripts/                   Shared helpers and legacy pipeline
  data/                    Video filtering and teacher-summary labeling
  slurm/                   Cluster experiment launchers
src/                       Earlier video-filter/input-mode experiments
notebooks/                 Interactive experiments and walkthroughs
docs/                      Design, commands, and experiment reports
results/                   Local outputs and selected example artifacts
livecc/                    LiveCC reference checkout
UltrasoundCrawler_KeyCode_20260323_v2/
                           YouTube/Bilibili collection tools
```

Local datasets, video maps, checkpoints, and outputs are not all included in the repository. This laptop checkout is intended for code and CPU tests; model weights, CUDA smoke tests, and real training run on the SSH cluster. Commands require valid remote paths when executed there.

## Setup

Install `ffmpeg` and a Python environment compatible with the chosen PyTorch/Transformers stack. GPU training and local teacher serving are intended for a suitable CUDA environment; requirements for individual cluster experiments may differ.

```bash
pip install -r requirements.txt
```

Create a local `.env` from `.env.example` if needed and configure credentials for the steps you use:

- `OPENROUTER_API_KEY`: OpenRouter-backed video annotation and validation.
- `OPENAI_API_KEY`: legacy OpenAI-backed pipeline components.
- Local teacher endpoints: configure the base URL and API-key environment variable accepted by the relevant script.

Shared pipeline helpers load `.env` automatically. Remote annotation calls consume API credits. Keep credentials out of version control.

## Working examples

Run from the repository root and replace example paths with local paths. Video maps use `{video_id: video_path}`. Configure API credentials and start the local teacher endpoint first.

### 0. VLM labeling, video classification, and stage-specific filtering

Run primary labeling, optional Gemini labeling, merging, and filtering in order. For a single teacher, omit the Gemini command and `--validator-audit`. Choose `pretrain`, `compression`, or `sft` for `--stage`.

```bash
python scripts/data/classify_ultrasound_video_type_teacher.py \
  --video-map /path/to/video_path_map.json \
  --output results/video_types/qwen35.jsonl \
  --teacher qwen35 \
  --model Qwen/Qwen3.5-35B-A3B \
  --base-url http://localhost:8000/v1 \
  --api-key-env VLLM_API_KEY \
  --video-fps 0.5 \
  --disable-thinking \
  --resume

python scripts/data/classify_ultrasound_video_type_teacher.py \
  --video-map /path/to/video_path_map.json \
  --output results/video_types/gemini3.jsonl \
  --teacher gemini3 \
  --model google/gemini-3.1-pro-preview \
  --base-url https://openrouter.ai/api/v1 \
  --api-key-env OPENROUTER_API_KEY \
  --video-fps 0.5 \
  --resume

python scripts/data/merge_video_type_teacher_labels.py \
  --primary-audit results/video_types/qwen35.jsonl \
  --validator-audit results/video_types/gemini3.jsonl \
  --output results/video_types/final.jsonl \
  --output-summary results/video_types/summary.json

python scripts/data/filter_by_vlm_video_type.py \
  --video-map /path/to/video_path_map.json \
  --vlm-audit results/video_types/final.jsonl \
  --stage compression \
  --output-keep-map results/video_types/compression_keep.json \
  --output-drop-map results/video_types/compression_drop.json
```

### 1. Prepare and generate temporal QA

Generate transcripts and clips, then pass their paths to the QA driver. See [QA schema](QA/schema.md) for output formats.

```bash
python QA/prepare/run_prepare.py \
  --video /path/to/VIDEO_ID.mp4 \
  --output-dir QA/results \
  --whisper-model base

python QA/run.py \
  --video /path/to/VIDEO_ID.mp4 \
  --transcript QA/results/transcripts/VIDEO_ID.json \
  --clips QA/results/clips/VIDEO_ID_clips.json \
  --out-dir QA/results \
  --validation-mode all \
  --expand-wait-answer
```

### 2. Build Stage 1 samples and train

Start a local vLLM endpoint serving `Qwen/Qwen3.5-27B` and set `VLLM_API_KEY`, or use the [Slurm job](scripts/slurm/run_stage1_qwen35_asr_clean.sbatch), which starts the server and builds samples for one split.

```bash
python -m stage1.clean_asr \
  --transcripts results/transcripts \
  --video-map /path/to/pretrain_keep_videos.json \
  --output-dir results/transcripts_stage1_qwen35_clean \
  --audit-output results/stage1_qwen35_clean_audit.jsonl \
  --resume

python -m stage1.data \
  --transcripts results/transcripts_stage1_qwen35_clean \
  --video-map /path/to/pretrain_keep_videos.json \
  --output stage1/samples.jsonl

python -m stage1.train \
  --model-name Qwen/Qwen3.5-2B \
  --train-jsonl stage1/samples.jsonl \
  --video-path-map /path/to/video_path_map.json \
  --output-dir /path/to/stage1_output \
  --frame-budget 120 \
  --frame-size 224 \
  --epochs 3 \
  --gradient-accumulation-steps 8 \
  --learning-rate 1e-4
```

### 3. Stage 2: visual-summary generation and memory training

The annotator sends exact muted video clips to a video-capable teacher model; the teacher controls its internal frame sampling. Each full minute produces six 10-second, one current-minute, and one cumulative summary. Every summary uses the fixed seven-label facet schema (`View`/`Anatomy`/`Probe`/`Finding`/`Dynamic`/`Measure`/`Change`). Build the blocks, then train with the Stage 1 adapter from the same Qwen3.5 base.

```bash
python -m stage2.annotate \
  --video /path/to/VIDEO_ID.mp4 \
  --video-id VIDEO_ID \
  --model google/gemini-3.1-pro-preview \
  --base-url https://openrouter.ai/api/v1 \
  --api-key-env OPENROUTER_API_KEY \
  --frame-size 224 \
  --output results/teacher_visual_summaries/VIDEO_ID_visual_summaries.jsonl

python -m stage2.build_data \
  --teacher-jsonl results/teacher_visual_summaries/VIDEO_ID_visual_summaries.jsonl \
  --output results/teacher_visual_summaries/VIDEO_ID_memory_samples.jsonl
```

For Qwen3.5 on the cluster's local vLLM, point `--base-url` at the served endpoint, use `--transport video_url`, and place clips in a directory the vLLM server is allowed to read:

```bash
python -m stage2.annotate \
  --video /path/to/VIDEO_ID.mp4 \
  --video-id VIDEO_ID \
  --model Qwen/Qwen3.5-35B-A3B \
  --base-url http://localhost:8000/v1 \
  --api-key-env VLLM_API_KEY \
  --transport video_url \
  --clip-dir /path/allowed/by/vllm/stage2_clips \
  --video-fps 1.0 \
  --output results/teacher_visual_summaries/VIDEO_ID_visual_summaries.jsonl
```

On the cluster, a single slurm script runs the whole flow (serve local vLLM → per-video annotate → build_data → load_blocks validate). It defaults to a single-video smoke run; override `MAX_MODEL_LEN`/`VIDEO_FPS`/`VIDEO_IDS`:

```bash
sbatch --partition=mcml-hgx-a100-80x4 --qos=mcml \
  --export=ALL,MAX_MODEL_LEN=16384,VIDEO_FPS=1.0 \
  scripts/slurm/run_stage2_annotate_build.sbatch
# Full annotation: add VIDEO_IDS="" to process every video in the split
```

```bash
torchrun --standalone --nproc_per_node=8 -m stage2.train \
  --model-name Qwen/Qwen3.5-2B \
  --train-jsonl results/teacher_visual_summaries/VIDEO_ID_memory_samples.jsonl \
  --video-path-map /path/to/video_path_map.json \
  --init-adapter /path/to/stage1_output/final \
  --output-dir /path/to/stage2_output \
  --frame-size 224 \
  --epochs 1 \
  --learning-rate 1e-4
```

This is the direct single-node 8-GPU DDP form. Complete videos are balanced across ranks while
each video's chronological memory recurrence stays on one GPU; validation is
globally reduced and only rank 0 saves checkpoints. On Slurm, use
`scripts/slurm/run_stage2_train_ddp.sbatch`; it defaults to two four-GPU nodes
and can be overridden to one eight-GPU node. Plain `python -m stage2.train`
remains the one-GPU form.

Stage 2 checkpoints once per completed epoch. Re-run the identical command with
`--resume` after preemption; it restores the adapter, memory-token parameters,
optimizer, scheduler, RNG, epoch, and global step. It intentionally does not
resume in the middle of a video or epoch, and rejects changed experiment or
split settings, including a changed DDP world size. Use `best/` for the lowest held-out summed reconstruction loss,
or `final/` for the final epoch.

See [Pipeline commands](docs/archive/HOW_TO_RUN_PIPELINE.md) and the [LRZ cluster guide](docs/LRZ_CLUSTER_GUIDE.md) for full options, inference, and cluster commands.

## Model evaluation goals

Evaluation should establish the contribution of the model and its training objectives. The supporting benchmark must distinguish **whether to answer**, **when to answer**, and **whether the answer is supported**.

- Decision: precision/recall, AUROC/AUPRC, calibration, premature answers, and missed answers.
- Timing: response delay relative to sufficient evidence, including questions that remain unanswerable through the video end.
- Answer quality: correctness, visual grounding, hallucinations, and expert assessment.
- Memory: evidence retention by age, long-history QA, and performance around compression boundaries.
- Runtime: streaming throughput, response latency, peak GPU memory, and the cost of memory updates.

These are evaluation requirements, not completed benchmark results. Automatic teacher/validator outputs need expert validation for a credible test set. Data splits should prevent source-video overlap and, where metadata permit, patient/source leakage. Use matched visual and compute budgets when comparing memory methods.

## Documentation and experiment history

The documents below are archived in `docs/archive/`.


- [Stage 1/2/3 progress and verification checklist (Chinese)](docs/archive/STAGE_1_2_3_PROGRESS_zh.md): dataset, smoke test, full training, and evaluation status.
- [Reference design](docs/archive/live_ultrasound_reference_implementation_final_zh.md): target architecture and semantics.
- [Pipeline commands](docs/archive/HOW_TO_RUN_PIPELINE.md): operational examples.
- [Pretraining V1](docs/archive/pretrain_V1.md) and [full-data V1](docs/archive/Pretrain_Full_V1.md): earlier experiments.
- [Interleaved pretraining](docs/archive/Pretrain_Full_V3_Interleave.md) and [improvement objectives](docs/archive/Pretrain_Improvement_Objectives.md): historical/alternative input objectives.
- [SFT V1](docs/archive/sft_V1.md): reported WAIT-collapse experiment and diagnosis.

Historical documents may use different stage numbering or input policies. They should not be read as proof that the current reference design is fully implemented.

## References and use

- [LiveCC](https://github.com/showlab/livecc): streaming video-language training reference.
- Qwen3.5: the current shared Stage 1/2/3 backbone family.
- [faster-whisper](https://github.com/SYSTRAN/faster-whisper): ASR implementation.

Research use only. Third-party code, models, and source videos retain their respective licenses and usage terms.
