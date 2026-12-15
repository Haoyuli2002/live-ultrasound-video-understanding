# Ultrasound stage data browser

Select a video, stage and sample at `/viz/index.html`. The current catalog uses
actual source rows and never synthesizes missing stage data.

## All videos and ratings

The **All videos & ratings** tab lists all 237 labelled train/eval videos. It
plays each original MP4, filters by video type and the selected Stage's value,
shows the original rating reason, and browses time-aligned data for that video.
Stage 2 contains the 237-video reviewed release (Local, Block and Global).
Stage 3 exposes four existing QA collections separately, covering 130 unique
videos; the visual-first 2026-11-10 collection remains marked as a draft.
Local Stage 1 sample snapshots exist for only two videos. Other videos show an
explicit empty Stage 1 state while retaining their original Stage 1 rating.
New catalogue text is shown in its source language; existing Chinese display
translations for the older demo examples remain available.

`archive/legacy_pipeline/scripts/build_video_library.py` builds `viz/video_library.json` from the
unchanged video labels and local source snapshots in
`viz/data/library_sources/`. `archive/legacy_pipeline/scripts/viz_demo.sh` rebuilds both demo catalogs.
The label and source snapshots are ignored by Git like the other demo data;
when moving the checkout, copy them into `viz/data/` before rebuilding. You can
point the label builder at another file with `VIDEO_LABELS=/path/to/video_labels.json`.
Its source list and SHA256 hashes are saved in the generated JSON. The browser
never changes the original labels or merges distinct Stage 3 QA collections.

- Stage 1: groups the original JSONL rows into matched condition triplets,
  preserving targets/windows/masking. Displays the training template's history
  (last 4000 characters), uniform frame timestamps and the recorded 30-frame,
  224-pixel configuration. No transcript resegmentation or prediction is used.
- Stage 2: shows the six local labels, independent block label and cumulative
  global label per minute. Playback uses each label's actual teacher window.
  Source notes distinguish assistant visual drafts from model-generated labels.
  These are supervision labels, not the student's continuous memory vectors.
- Stage 3: displays existing QA candidate records, original video windows,
  WAIT/ANSWER targets, query/answer times and reference evidence metadata.
  This does not imply that the Stage 3 training pipeline has been completed.

Missing stages have explicit empty states. Partial video coverage is displayed.
The playback buttons show the specified windows; the player itself can also
play the whole video, so it is a review tool, not a restricted training input.
Browser playback can overshoot a stop boundary slightly due to `timeupdate`
frequency; the numeric windows remain the exact label boundaries.

## Build and serve

```bash
# From repo root, use the ultrasound environment or the local virtualenv.
PYTHON=.venv/bin/python bash archive/legacy_pipeline/scripts/viz_demo.sh
# Another port:
PORT=8080 PYTHON=.venv/bin/python bash archive/legacy_pipeline/scripts/viz_demo.sh
# Rebuild only:
SERVE=0 PYTHON=.venv/bin/python bash archive/legacy_pipeline/scripts/viz_demo.sh
```

If the existing server is already running on 8000, rebuild only and reload.
The Range-aware server supports MP4 seeking. For remote use, serve on the SSH
machine and forward its port to the laptop.

`viz/demo_sources.json` lists repo-relative source paths, titles and provenance
notes. Replace/add entries to connect further existing videos or data. The
builder requires real files, rejects incomplete/duplicate Stage 1 triplets and
uses Stage 2's schema validator. All text is rendered as text, not HTML.
`viz/data/` contains local source snapshots and `viz/catalog.json` is generated;
both are ignored by Git. Transfer these source files separately when moving
the demo to a different checkout, or update the config to point at existing
cluster files. Source SHA256 hashes are available in each stage's details.

The former `stage1.visualize_conditions` and `archive/legacy_pipeline/scripts/viz_eval.sh` produce the
legacy single-video `viz/data.json`; they are not the multi-stage entry point.
That old file is retained, but the current page reads `viz/catalog.json`.


## Reviewed Stage 3 batch (2026-11-04)

Ten videos now include 45 English QA tasks: 22 immediate, 22 delayed and one
untriggered WAIT-only task. Train and eval retain their source splits and each
has a 1:1 immediate/delayed ratio among answerable tasks. P3's earlier Stage 3
candidates are replaced by the six reviewed tasks. The separate legacy lung
candidates remain labeled as legacy and are not included in this batch count.

Select Stage 3, then a task and a decision time. The page shows the causal input
prefix, WAIT/ANSWER supervision and waiting reason. Reference answers and
original-resolution evidence are in a collapsed review panel. These are labels,
not live model predictions; the player is an unrestricted review tool.

The batch used original-resolution sampled frames and dense one-second checks
at event boundaries. Review was by the same assistant, not an independent
clinical reviewer. English translation preserves the reviewed times/evidence.
The per-video JSONL files in data/stage3_batch include demo_decisions for display.
Use the canonical train/eval exports for training; do not feed gold metadata,
reference answers or future evidence to the model.


## Reviewed Stage 2 presentation examples (2026-11-05)

The five cards at the top load frozen, visually accepted data for P3FoSFIrfQA,
8V649L5Q368, AH8RcdMQMHA, 9vW1uo7mKDc and 466cDoLdVZQ: 60 block records,
468 supervision targets, four train videos and one independent eval video.
Each card opens a selected minute and a specific 10-second Local. Change the
Local selector, or expand all six; Block uses that minute and Global its prefix.
The kidney example also demonstrates a partial final minute: only complete
10-second Local targets exist there; no Block/Global is synthesized.

The source snapshots are in `viz/data/stage2_reviewed_20261105/`, with their
acceptance manifests, exact-source video hashes and frozen-release provenance.
The previews are copied from original-size frames that were actually inspected;
they are navigation aids. The model-training image size remains a separate setting.
These are supervision annotations, not student reconstructions or clinical expert
adjudications. Stage 1 and Stage 3 retain their existing source records.

Presentation bookmarks now preserve video, stage, block and Local selection in
the URL, for example:
`http://localhost:8000/viz/index.html?video=P3FoSFIrfQA&stage=stage2&sample=1&local=3`.


## English / Chinese display (2026-11-05)

The header language selector covers UI labels, Stage 1 target sentences and
historical ASR, Stage 2 Local/Block/Global supervision, and Stage 3 questions,
answers, trigger rules and waiting reasons. Chinese text is a display translation;
canonical English records, times, masking, source hashes and training exports
are unchanged. Chinese paragraphs offer a collapsed English-source disclosure.
Historical ASR is translated from the exact displayed 4000-character suffix;
truncated prefixes are not reconstructed using hidden text. Unclear ASR wording
is marked rather than silently corrected.

The language choice is remembered locally. A bookmark's `lang=en` or `lang=zh`
overrides the stored preference. Switching retains video, stage, sample, Local
window, Stage 3 decision, playback position and review-panel disclosure state.

`i18n.js` contains interface translations. `content.zh.json` maps exact English
source strings to Chinese display text, including composed ASR histories. The
current catalog's long-text and QA fields have complete translation coverage.
When adding or revising source records, update this dictionary as well; unknown
strings fall back to their original text, never automatic machine translation.
The dictionary is independent of catalog generation and must be shipped with
`index.html`, `app.js`, `style.css` and `i18n.js`. No translation API is used.


## New QA section (2026-11-19)

> 2026-12-15: `scripts/build_new_qa_demo.py`, `scripts/package_new_qa_demo.py` and the `results/stage3_*` folders they read were deleted as outdated (recoverable from git history). This section and "macOS offline new-QA package" are historical; the current benchmark viewer is `cluster_data/benchmark_site/`.

The **New QA / 新版本 QA** section near the top of the existing page independently
loads `viz/new-qa.json`: three training videos, 72 English QA tasks with Chinese
reading translations, and 94 recorded WAIT/ANSWER decisions. It supports video
selection, bilingual search, question/evidence filters, query/answer seeking,
recorded decision selection, and original evidence frames. English remains visible
in Chinese mode. Language switching preserves playback, selection and disclosure.
The `nqa_task` URL parameter bookmarks a task; `#new-version-qa` jumps to the section.

It works even when the older `catalog.json` / `video_library.json` are unavailable.
The other sections keep their existing sources and missing-data behavior. This
section displays sampled-frame self-reviewed annotations, without expert review
or live inference. Its player is an unrestricted review tool, not a causal model
input player; reference answers and evidence can include later frames.

Build and serve this section without rebuilding the older catalogs:

```bash
python3 scripts/build_new_qa_demo.py
python3 scripts/viz_serve.py --directory . --port 8000
# http://localhost:8000/viz/index.html?lang=zh#new-version-qa
```

The builder reads the canonical tasks, decisions, bilingual companion and media
manifest from `results/stage3_visual_dense_3v_v2_20261119/`. It checks exact English
alignment, translation source hashes, decision labels, video identity and evidence
hashes. It writes browser-relative URLs using the existing `cluster_data` link;
no video copies or training-file changes are made. When moving to another machine,
transfer that results directory and make the source videos available under
`cluster_data/videos/train_full295/`, then rebuild. The generated JSON includes
source hashes. For remote viewing, forward the serving host's localhost port over
SSH as for the existing demo.


## macOS offline new-QA package

Build a self-contained local viewer with all three original MP4s and the 92 cited
frames (about 121 MB ZIP):

```bash
python3 scripts/package_new_qa_demo.py
```

The output is `results/local_qa_demo_20261119/Ultrasound-QA-Demo.zip`. It contains
only the new-QA section, 72 bilingual QA tasks and 94 recorded decisions; it does
not need the legacy demo catalogs. URLs are relative to the extracted folder.
Canonical English training files are copied byte-for-byte. The builder refuses
to overwrite an existing package directory; use `--output` for a new destination.

On the Mac, copy the ZIP once, extract it, and double-click `Start.command`.
Python 3 is required; no pip/npm packages are needed. The local server opens the
browser automatically on `127.0.0.1:8765`, or an available port if occupied. Keep
that local terminal open while viewing; Ctrl+C stops it. SSH is not needed after
transfer. To launch manually, run `python3 serve.py` inside the extracted folder.

The current download alias is `/tmp/ultrasound-qa-macos.zip` on
`login-02.ai.lrz.de`. Run this on the Mac (not inside the remote SSH session):

```bash
scp ge75vid2@login-02.ai.lrz.de:/tmp/ultrasound-qa-macos.zip ~/Downloads/
```

The durable ZIP remains in the results directory if the temporary alias is
cleaned. Validation artifacts are in `results/local_qa_demo_20261119/`:
`offline_validation.json`, `offline_desktop.png`, and `check_offline_package.py`.
The ZIP was independently extracted to a path with spaces and all 72 QA were
checked in Chromium with external requests blocked. All three local video seeks,
HTTP Range responses, translations, filters and evidence images passed. Actual
macOS execution has not been verified from this remote Linux session.

## Live StreamReady training monitor

A separate read-only dashboard shows scheduler state, BS64/96 probes, optimizer
updates, answer CE, readiness BCE, generated-answer evaluation, GPU utilization,
device VRAM GiB/percentage, and PyTorch allocated/reserved memory. It reads shared
files from the GPU node; no model or GPU is loaded by the dashboard. GPU sampling
is every 200 ms, the page refreshes every 5 seconds, and scheduler queries are
cached for 30 seconds. Completed runs retain their history. Recent utilization
windows may include initialization, checkpoint writes or evaluation; they are
not labeled pure training utilization. `nvidia-smi` utilization is not FLOPS.

Server on `login-02.ai.lrz.de`, loopback port `8766`. In VS Code Remote SSH,
forward port 8766 and open `http://localhost:8766`. Alternatively on your laptop:

```bash
ssh -N -L 8766:127.0.0.1:8766 ge75vid2@login-02.ai.lrz.de
```

The server metadata, logs, run registry, browser-validation report and screenshots
are under `/dss/mcmlscratch/04/ge75vid2/tmp/streamready_dashboard/`. To restart on
that same login node if its process exits:

```bash
python3 -B -m endtoend.dashboard \
  --runs /dss/mcmlscratch/04/ge75vid2/tmp/streamready_dashboard/runs.json \
  --port 8766
```

The registry explicitly lists readable experiments; HTTP requests cannot provide
arbitrary filesystem paths. The server binds only to 127.0.0.1 and does not start,
stop or alter training jobs. Browser checks cover missing/partial logs, unknown
run rejection, actual running state, completed metrics, charts, run switching,
pause/resume and narrow-screen layout. Screenshots use existing local Chinese
fonts; no external network assets are required.

`new-qa.json` is generated locally and is intentionally not versioned. Regenerate it with `python scripts/build_new_qa_demo.py --help` and the corresponding local QA export before opening the QA viewer. Existing local copies are retained during repository cleanup.


## QA V4 Explorer — ten holdout examples (2026-11-22)

> 2026-12-15: its source `results/stage3_visual_v4_holdout16_20261121` was deleted as outdated, so `scripts/build_qa_examples.py` can no longer rebuild it.

Open `/viz/qa-examples/` or the new **QA V4 Explorer** link on the existing home page.
Ten videos contain 286 original English QA: 73 current observations, 73 history
recalls, 70 notifications and 70 comparisons. The source is the frozen
`results/stage3_visual_v4_holdout16_20261121` export. Example selection covers
cardiac, abdominal, vascular, musculoskeletal and lung imagery; it is a
presentation subset, not a new evaluation split. It retains all QA for each
selected video and does not modify the source records.

Select a video and QA to seek to Query. Buttons seek to Query or Answer, or play
Query through Answer and pause there. For immediate tasks, both labels retain
the same timestamp; the playback button provides three seconds of context on
each side. Historical evidence thumbnails seek to the earlier evidence times.
Search, four-type filtering, shareable video/QA URLs and responsive layouts are
supported. Answers are reference annotations, not live model predictions.
The displayed WAIT/ANSWER state follows the annotation times. Browser stop timing
has frame/event scheduling tolerance; stored timestamps remain exact.

```bash
python3 scripts/build_qa_examples.py
python3 scripts/serve_qa_examples.py --no-open --port 8767
# Open http://127.0.0.1:8767/viz/qa-examples/ on the SAME computer.
```

When running on the remote server, forward port 8767 from that actual connected
host (currently login-03) in VS Code Remote SSH. A remote loopback URL is not a
Mac-local service. The existing Range-aware handler is served with threading so
video reads and UI assets can load concurrently.

For Mac-local use, build a self-contained package (about 412 MB of original videos):

```bash
python3 scripts/build_qa_examples.py --package /path/to/new/output
```

The destination must not already contain `Ultrasound-QA-10-Examples/`. Transfer
`Ultrasound-QA-10-Examples.zip`, unzip on the Mac, and run `python3 serve.py` inside
the extracted folder (or double-click `Start.command`). Python 3 standard library
only; no pip/npm dependencies or SSH connection after transfer. Keep the terminal
open. All ten complete MP4s and cited frames are included; URLs are local to the
package. QA stays English; Chinese UI topic labels are presentation descriptions.

The self-contained UI includes a Noto Sans SC character subset (`qa-ui.ttf`)
under the bundled `OFL.txt`; it makes no external font requests.
The ready-made archive and validation records are in
`results/qa_demo_10v_20261122/`. Browser checks run on Linux Chromium;
native macOS execution has not been tested.
