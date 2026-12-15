# Brief: author benchmark QA + MCQ companions for ONE video (streaming ultrasound benchmark)

You are authoring the benchmark items for a single video. Work only on your video and do not look at other videos' QA. Each video is authored on its own.

## Paths
- `$B` = `/dss/mcmlscratch/04/ge75vid2/haoyu/live-ultrasound-video-understanding/cluster_data/benchmark_sbs`
- `$R` = `/dss/dsshome1/04/ge75vid2/haoyu/live-ultrasound-video-understanding` (repo)
- Environment: `source /dss/dsshome1/04/ge75vid2/miniconda3/etc/profile.d/conda.sh; conda activate ultrasound`
- Source video: `$B/../videos/benchmark_sbs_extra/<VID>.mp4` (720p or 1080p; check its native size)
- Narration transcript: `$B/asr/<VID>.json` (faster-whisper large-v3). `segments` hold `start`, `end`, `text` and per-word times, in **source-video seconds**.
- Aligned frames: `$B/frames/<VID>/` holds `{t:05d}.jpg` (480p) plus `manifest.jsonl`. The manifest maps `decision_s` → `frame_index` and gives the frame the model sees at each second.
- Source-frame crop tool: `$B/tools/pipeline/srcsheet.py`.
  - Usage: `python srcsheet.py VID secs x0,y0,x1,y1 cols tag`.
  - `secs` takes a comma list, and ranges like `a-b` are allowed.
  - The box is in source pixels.
  - It writes `VID_src_tag.jpg` into the **current directory**. Run it from your own work dir, `$W/<TAG>/` (`$W` = `/dss/mcmlscratch/04/ge75vid2/haoyu/live-ultrasound-video-understanding/cluster_data/qa_work`), and create that dir first. View the output with the Read tool.
  - Keep sheets to about 10 tiles or fewer.

## Rules (read first)
- `$R/docs/BENCHMARK_RULES_en.md`, all sections. Section 9 covers MCQ companions.
  - Section 8 (organ_check) is optional and **not** part of this task.

## Reference implementation (copy its structure)
Use `_lp1rKuqzsk` as the model (for the MCQ letter seeding, see `$B/tools/mcq_nes.py`):
- `$B/tools/qa_author_lp1.py`: open items. The `qa()` helper, items, `FLAGS`, and the derive/check section are kept verbatim; change the header docstring, `V`, `DUR`, `OVERLAY` and the items.
- `$B/tools/mcq_lp1.py`: MCQ companions, built on `$B/tools/mcq_lib.py` (do not edit `mcq_lib.py`).
- `$B/batches/qa_sbs_lp1_claude_v1/header.md`: the batch header, in Chinese.
- `$B/batches/qa_sbs_4lb_claude_v1/header.md`: shows the kinds of problems a reviewer found in an earlier round (see its review table). Avoid repeating them.

## 2 fps and fixed windows (from 2026-12-14; overrides older wording below)
- **Look at 2 fps.** The model under test still sees 1 fps, and every time in an item is a whole decision second. You look at whole and half seconds:
  - **Everything at the source resolution (user 2026-12-15):** overview, claims, onsets and WAIT reasons are all read on native-resolution source frames with `srcsheet.py` (use the full frame box `0,0,W,H` for an overview). Do not use the 480 px frames in `$B/frames/` or `$B/frames_half/` for looking at the video; they are kept only for the manifest and the evaluated model;
  - claims, onsets and WAIT reasons: native resolution with `srcsheet.py`, where `12.5` is a half second and `40-46@2` is a range in 0.5 s steps (half-second tiles have a grey label).
  - A half-second frame is the source frame midway between the decision frames of t and t + 1. Use it to settle what happens between two seconds (onset, a brief event, when a movement starts). **Something visible only on a half-second frame is not visible to the model: never build an item on it.** An onset is the first whole second at which the target holds.
- **Reactive items** (observation, operation, recall, comparison, immediate multi_event): `answer_window` is always `[query_time, query_time + 3]` (cut only by the last decision second); pass `aw=[qt, qt + 3]`. Nothing in those seconds may give the answer: if a subtitle, a label or the operator's action shows it there, ask earlier or drop the item.
  - Operation items: the operator's action (`label_windows`) must start after the end of the answer window, so ask at least 4 s before the movement becomes visible (check the start at 2 fps).
- **Proactive items**: proactive and waiting multi_event answer within 10 s from `t_ready`, notifications use the fixed inclusive window `[t_appear, min(t_appear + 3, last decision second)]`, including for transient events. Separate questions may share the same query time, response window and visual evidence.
- **Context for the reviewer.** The reviewer does not get your notes. If an answer can only be checked with seconds outside the evidence windows ("since the probe was lifted", "when it first appeared", "never so far"), list them in `context_windows.json` in the batch dir: `{"<VID>/Q07": [[71, 77]]}`. The review also gets a sparse overview of the video before the query.
- Run `python $B/tools/pipeline/check_window.py <batch dir>` until `errors` is `[]`, and confirm each listed item in your final reply.
- **MCQ companions are written only if the dispatch message asks for them.**

## Hard requirements
0. **Keep token use low.** Crop frames to the ultrasound region and downscale (about 640-800 px wide per frame); put several seconds in one sheet; look only at the seconds that decide an item; do not re-read sheets you have already seen. No API calls.
1. **Source resolution.** Check every claim, onset and WAIT reason on the native-resolution source frames, using `srcsheet.py` and the manifest `frame_index`.
   - Since 2026-12-15 the overview is native resolution too (see "2 fps and fixed windows"); do not judge anything on the 480p frames.
2. **Narration as an aid (rules §1, principle 8).** Read the transcript alongside the frames before writing items.
   - Use it to find where things happen, to learn what the operator is doing and why, and to confirm which structure is on screen.
   - It is never evidence. Every key fact must be visible on the frames. Do not ask anything only the narration states (the evaluated models get no audio).
   - Convert transcript times to decision seconds: something said at source time x can be seen at the earliest at decision second ceil(x). Always confirm the onset on the frames; narration often lags or leads the image.
   - Narration tells you intent, which helps operation and multi_event items. The action itself must still be visible in `label_windows`.
   - Burned-in subtitles stay overlays (requirement 3).
3. **Overlays.**
   - Find every interval with text, labels, arrows, colouring, a title card or a slide. They go in `OVERLAY` and in `text_overlay_intervals`.
   - Evidence windows must not overlap them.
   - Elements that are present the whole time (a static anatomy drawing, orientation captions, a cursor) are not overlay intervals, but no item may rely on them.
   - Do not ask questions whose answer a label or title card gives away.
4. **Names (rules §4, from 2026-12-10).** Default to describing structures by appearance and position (round dark structure, bright line slanting down to the left). A stem may name an organ or a standard view when it is unambiguous on the frames (narration and image agree), as a doctor would ask ("Tell me when the gallbladder is shown along its length"). Findings are always described by appearance ("a bright echo with a shadow behind it", never "a stone"). A name alone is never a key fact.
5. **Onset ambiguity.** If the onset is ambiguous between two adjacent seconds, mark the earlier one, set `onset_tol=1`, and explain why in the note.
   - Pick the onset at the second where the **full** asked-for target first holds, not just a hint of it.
6. **Coverage.**
   - Aim for 7 types × at least 3 items each: observation, notification, operation, comparison, recall, proactive, multi_event.
   - Do not pad. Each type that falls short gets an n and an English + Chinese reason in `qa_coverage`.
   - Recall and comparison items should include both short (≤30 s) and long (>30 s) gaps where the video allows.
6a. **Clinical intent (rules §2.8).** Ask what a doctor scanning would ask, and tag every item with one `clinical_intent`: `view_reached`, `finding_alert`, `dynamic_test`, `multi_view`, `tracking`, `workflow` or `appearance`. The 7 types and their timing rules do not change.
   - Before writing items, list the manoeuvres (compression, breathing, movement, colour on, position change, depth/gain change), the target views, any real abnormality, and the views that can be combined. Build the waiting items on them.
   - Priority: where the video allows, at least one `dynamic_test` (t_ready = the manoeuvre's result is clear), one `multi_view` (waiting multi_event whose last view completes the answer) and one `view_reached` (notification at the second the view is reached). If the video has none of a kind, say why in your final reply.
   - `finding_alert`: a "tell me when you see it" notification only for an abnormality that is really on the frames. With no abnormality, ask after the region is fully scanned (proactive or waiting multi_event; the answer may be "none" only if the whole region was clearly seen).
   - No measurement values (on-screen numbers leak the answer).
   - Write the tags to `clinical_intent.json` in the batch dir (`{"<VID>/Q01": "dynamic_test", ...}`) and run `python $B/tools/pipeline/check_intent.py <batch dir>` until `errors` is `[]`.
7. **Lessons from reviews.** Do not:
   - overclaim shapes ("straight", "two arches") beyond what the frames show;
   - write a recall that can be answered from the current frame at query time;
   - write an operation item whose action cannot be verified from what the doctor actually did next (operator camera or ultrasound). Put the doctor's action in `label_windows`; the answer window is fixed, so ask early enough that the response starts after it (see "2 fps and fixed windows");
   - give duration hints in questions ("a few seconds ago");
   - anchor a comparison to "first …" when the evidence is not the first occurrence;
   - write WAIT reasons that don't match the frame at that second.
   - Needle items (from the _lp1rKuqzsk review):
     - Do not claim the needle tip "touches" or "reaches" a structure unless the tip is separable from the surrounding bright tissue on the source frame.
     - A `when_to_stop` item needs the stop decision to be inferable from the ultrasound image itself. That the doctor then injected is not enough.
     - A label shown earlier that names the target plane counts as leakage for that decision.
   - Proactive items: check the frames between query time and t_appear. If the target briefly shows earlier (view flicker), there is no clean onset, so drop the item.
   - Burned-in subtitles are visual text overlays. List them in `OVERLAY`; no answer may come from them.
   - **Knowledge-answerable items (rules §4.1, user decision 2026-12-10): allowed, but marked.** Prefer asking what only the frames decide (position, side, extent, size on screen, which end, timing). These three kinds are also allowed, as long as the answer matches the frames and what the doctor actually did:
     - `textbook`: the answer is the typical appearance;
     - `exam_order`: an order or comparison that follows the usual exam sequence (kidney before bladder, long axis before short axis, "before the probe was turned");
     - `goal_in_stem`: an operation item whose stem states the goal ("To see this organ lengthwise, how would you move the probe?"). Rule (2026-12-14): if the image at query time leaves only one reasonable next move, do not state a goal; if several moves would be reasonable without one, the stem must state it. The action must be visible in `label_windows`.
     List every such item with its label in your final reply. The main agent records the labels centrally; do not add a field in the scripts.
     Still not allowed: order or names that a title card, chapter card or other on-screen text shows; a stem that gives the answer away beyond a stated goal.
   - Evidence windows only have to support the answer; they may be wider than the minimum.
8. **Language.**
   - English goes in the main fields; Chinese only in the `*_zh` fields.
   - No time expressions in questions, answers, key facts or WAIT reasons. Notes may contain times.
9. **MCQ companions** (sections 9 and 9.2a): one for every non-notification item. You write them.
   - 4 options. Distractor kinds: `other_time` (at least 1 when possible, and it must be a real state from another time in this video, verified) or `flip`. No `absent` options.
   - Every distractor must be **fully** false on the evidence frames. No half-true composites.
   - Every distractor must be a plausible answer for someone who has not seen the video: not ruled out by plain physics or common sense. (For knowledge-answerable items the key may be guessable from ultrasound knowledge; that is allowed.)
   - No majority option: vary the same one or two attributes across all four options (e.g. a 2×2 design), so the correct option does not share more wording with the others than they share with each other. Same length, form and end punctuation.
   - Blind self-check: after writing, read only the stem and the four options. If you would pick the key without the frames, or could rule out two options by common sense, rewrite.
   - If the stem already fixes a side or position, a distractor must not just flip that.
   - All 4 options answer the stem in the same shape.
   - Letters are balanced; `mcq_lib` checks lengths and balance. Run until `errors` is `{}`.
   - Letter order: shuffle a balanced letter list with `random.Random('<VID>')` and pass it to `M()`, as `$B/tools/mcq_nes.py` does, so batches do not share one letter sequence. Record the seed in the script; do not edit `mcq_lib.py`.
10. **Review flags.** Use `FLAGS` for anything you are unsure of, written in English and Chinese.

## What to produce (only these; do NOT edit any shared file)
Everything except the two tool scripts goes in `$B/batches/qa_sbs_<TAG>_claude_v1/`. Create it with `ln -sfn ../../frames frames`.
- `$B/tools/qa_author_<TAG>.py`. Run it with the batch dir until `errors` is `[]`.
- `$B/tools/mcq_<TAG>.py`. Run it with `$B` until `errors` is `{}`. It writes `mcq.jsonl`.
- `clinical_intent.json`: one tag per item (requirement 6a).
- `header.md` in Chinese, in the style of the lp1 header:
  - layout and source-pixel regions;
  - overlay list;
  - key timeline;
  - item and MCQ counts;
  - review flags;
  - "尚未经 GPT-6.2 复核".
- `registry.json`, which the main agent merges. It holds:
  - `videos_row`: same keys as the rows in `$B/videos.jsonl`, including `source` (channel/url from `$B/../video_layout/youtube_discovery/crawl_20261209/pool.jsonl`), `source_sha256`, `fps`, `duration`, `split: "test"`, `anatomy`, `clinical_context`, `valid_us_intervals`, `text_overlay_intervals`, `operator_view_intervals: null`, `note` (English) and `qa_coverage`;
  - `video_order_row`: `{rank, video_id, layout, duration_s, topic, status: "done", source_batch: "youtube_discovery/crawl_20261209"}`. Leave `rank: null`, since the main agent assigns it. `layout` is one of the existing values in `$B/video_order.jsonl`;
  - `segments`: a list of `[start, end, content_kind, caption_en, caption_zh, extra]` covering the whole video with no gaps. `content_kind` is one of `native_us`, `us_with_overlay`, `transition`, `other`. `extra` is `{}` or `{"overlay": [[a, b]]}`. See the `_lp1rKuqzsk` block in `$B/tools/claude_segments.py`.
- No Codex prompt: the external review is a GPT-6.2 frame check run by the main agent (one call per item).

## Do not
- Do not edit `$B/videos.jsonl`, `video_order.jsonl`, `segments_claude.jsonl`, `qa.jsonl`, `tools/claude_segments.py`, `tools/claude_captions.py`, `tools/qa_author.py`, `tools/mcq_lib.py`, or the repo `programs.md`.
- Do not run git, sbatch, srun, scancel or anything that uses a GPU.
- Do not touch other videos' batches.

## Final reply (keep it short; the main agent relays it)
In Chinese, list:
- item table: id, type, clinical_intent, query time, one-line content, flag;
- clinical_intent counts, and for each missing priority intent (dynamic_test, multi_view, view_reached) why the video has none;
- MCQ count and letter balance;
- coverage shortfalls with reasons;
- anything you were unsure of;
- which items you rewrote or dropped under the §4.1 check;
- the knowledge-answerable items with their label (textbook / exam_order / goal_in_stem).
