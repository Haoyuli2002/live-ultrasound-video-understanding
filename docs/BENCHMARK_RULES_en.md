# Benchmark rules: Benchmarking Streaming Video Understanding for Ultrasound

This document defines how QA items for this benchmark are written, annotated and scored. For the benchmark it replaces `docs/QA_EVENT_RULES_zh.md`, which is kept for the earlier training-data pipeline. The Chinese version is `docs/BENCHMARK_RULES_zh.md`; the two have the same content.

Pilot videos: `cluster_data/benchmark_sbs/` (FgH5RWkhD0g, JcCZBKSdIRk, J9wzPBJ5vOI). Segments and captions are in `segments_claude.jsonl`.

## 1. Principles

1. **Ultrasound-related questions only.** A question must be about what is in the ultrasound image (structures, views, artifacts, flow, needle, changes) or about an operation driven by the ultrasound image. Questions answerable from the presenter, title cards, section cards or blank transitions alone are not written.
2. **Answers must be checkable against the frames.** Every key fact of an answer must be visible inside the annotated evidence windows. Content that cannot be seen clearly and can only be inferred is not asked; if it must be asked, ask only about the visible change and draw no conclusion.
3. **Aim for all seven types, at least 3 items each, but never pad.** For every video, try to write items of all seven types, preferably 3 or more per type. If the video does not carry enough information for a type, write fewer (or none) and record it in the video's `qa_coverage` entry in `videos.jsonl`: `{type: {"n": count, "reason": why it falls short}}` for every type below 3. A forced item is worse than a missing one.
4. **Streaming setting.** The model receives the question at `query_time` and has seen only frames in `[0, query_time]`; later frames arrive over time. At every second the model either WAITs or ANSWERs.
5. **Side-by-side setting.** The input contains both the ultrasound image and the operator view (hands, probe, needle). Operation items can and should use the operator view.
6. **All QA text is written in English.** Questions, WAIT reasons, reference answers, key facts and notes are English. A Chinese translation may be added in the `*_zh` fields for review; it is never the source text.
7. **All times are decision seconds on the model's sampling sequence.** The model samples 1 fps: at integer second `t` it receives the last source frame with PTS ≤ `t` (`event_retrieval/replay.py`). Annotators read the same frames: `frames/{video_id}/{t:05d}.jpg` is exactly the image the model gets at second `t`, and `manifest.jsonl` records each image's decision second, source frame index and PTS (`tools/extract_aligned_frames.py`). Every time field (`query_time`, `t_appear`, `t_ready`, WAIT times, evidence, label and answer windows) is read off these frames. Do not shift times by a fixed offset; judge each one by what the model actually sees.

8. **Narration is an authoring aid, not evidence.** For videos authored from 2026-12-10 on, the narration is transcribed first (`tools/asr_transcribe.py`, faster-whisper large-v3; output `asr/<video_id>.json`, segment and word times on the source-video clock). The author reads the transcript alongside the frames to locate events, name structures and understand what the operator is doing and why. The evaluated models get video without audio, so every key fact must still be visible on the frames (principle 2): nothing is asked that only the narration states, and transcript times are converted to decision seconds before use. Burned-in subtitles remain on-screen text (§5). Videos finished before this date are not re-authored.

## 2. Question types

Four categories (unified 2026-12-14; the earlier third category, Perception and Memory QA, is split in two); each holds one or more of seven types. All times are in source-video seconds.

| Category | What the model does | Types | Items (2026-12-14) |
|---|---|---|---|
| 1. Proactive QA | Cannot answer at query time; waits until the answer appears on screen, then answers on its own | `proactive`; `multi_event` in wait mode | 139 + 27 = 166 |
| 2. Proactive Interaction | Alerts the user when the target first appears | `notification` | 204 |
| 3. Current-view Perception | Answers at query time from the current image | `observation`, `operation` | 262 + 132 = 394 |
| 4. Memory QA | Answers at query time from what was seen earlier | `recall`, `comparison`; `multi_event` in immediate mode | 174 + 158 + 106 = 438 |

`multi_event` goes to category 1 or 4 by its mode (`decision_at_query` WAIT or ANSWER). The organ check track (section 8) is separate and not in these four categories.

One pair of names is used for the response mode. **Reactive** items are answered at query time (`decision_at_query` is ANSWER): Current-view Perception and Memory QA, 832 items. **Proactive** items need waiting (`decision_at_query` is WAIT): Proactive QA and Proactive Interaction, 370 items.

The seven types:

| Category | Type | Asks about | At query time | Key times |
|---|---|---|---|---|
| 1 | `proactive` | Something that can only be seen or seen clearly later | WAIT, then ANSWER | First appearance, answerable time |
| 1 / 4 | `multi_event` | Several ultrasound events: order, count, list | ANSWER immediately, or WAIT then ANSWER | Scope; answerable time in wait mode |
| 2 | `notification` | Tell the user when a structure/phenomenon appears | WAIT, notify on appearance | First appearance |
| 3 | `observation` | Ultrasound content on screen now | ANSWER immediately | Evidence is on screen |
| 4 | `recall` | A past ultrasound finding no longer on screen | ANSWER immediately | Look-back gap |
| 4 | `comparison` | How an organ/structure has changed compared with earlier | ANSWER immediately | Look-back gap |
| 3 | `operation` | How to move the probe next, how to correct, when to stop, how to set the device | ANSWER immediately | Current image and the doctor's actual next action |

### 2.1 observation

- Asks about structures, view features, artifacts, flow, the needle, or negative findings (e.g. "Is there any free fluid?") in the current image.
- `query_time` must fall inside the interval where the evidence is visible.
- Do not ask about anything an on-screen text label already states (e.g. when the side panel of the FAST video names the view, do not ask "Which view is this?").

### 2.2 recall

- Asks about a past ultrasound finding that is no longer on screen at query time.
- Look-back gap: `gap = query_time − end of evidence`.
- Two buckets, both required:
  - **short-term**: `gap ≤ 30 s`;
  - **long-term**: `gap > 30 s`, preferably `≥ 60 s`.

### 2.3 comparison

- Asks how the same organ/structure has changed compared with earlier (shape, size, echogenicity, flow, fluid appearing around it, needle position, etc.).
- At query time the current state must be on screen and the earlier state must be in the past.
- The gap is measured from the end of the earlier state and uses the same buckets: short-term (≤ 30 s) and long-term (> 30 s, preferably ≥ 60 s); both are required.
- Comparing two different organs is not a comparison item.

### 2.4 multi_event

- Asks for a summary over several ultrasound events; `aggregation` is one of:
  - `order`: the sequence (e.g. which regions were scanned, in what order);
  - `count`: how many (e.g. how many injection sites);
  - `list`: which ones (e.g. which chambers or abnormalities were seen).
- Covers 2–5 events; every event of that kind within the scope must be included, otherwise counts and lists are wrong.
- Two modes, set in `multi_mode`:
  - `immediate`: the scope is "so far"; all events are before `query_time`; ANSWER immediately. Example: "Which regions have been scanned so far, and in what order?"
  - `wait`: the scope extends into the future; the model must WAIT until the scope ends, then ANSWER. It can be asked at the start of the scan or after one organ has been seen. Examples: "Once you have scanned organs A, B and C, tell me which of them has fluid." "When all the sites have been injected, tell me how many injections there were."
- Requirements for `wait` mode:
  - the question must state when the scope ends (a region finished, the last injection done, a switch to a given view), so the model can tell when to answer;
  - annotate `t_ready`: the moment the last event in scope is clearly seen and the end of the scope is visible;
  - at least 1 WAIT reason (from 2026-12-10; previously 2), stating what has been seen and what is still missing;
  - scored like proactive: correct only if answered with correct content within `[t_ready, t_ready + 10 s]`; answering before `t_ready` counts as premature.

### 2.5 operation

- Asks what to do next, based on the current ultrasound image and what is known. `op_kind` is one of:
  - `next_move`: how to move the probe (slide, tilt, rotate, press, reposition);
  - `correction`: how to fix a problem in the current image (e.g. an artifact from poor contact);
  - `when_to_stop`: when to stop or hold still (e.g. target centred, needle tip in place);
  - `device`: how to set the device (Doppler on/off, depth, gain, etc.).
- The question must arise from the ultrasound image; the operator view is used to establish the reference answer.
- The reference answer follows **what the doctor actually did next** in the video. The image at query time goes into `evidence_windows`; the doctor's subsequent action goes into `label_windows`.
- An action that does not happen in the video cannot be a reference answer.

### 2.6 proactive

- What is asked about has not appeared, or is not yet clear, at `query_time`. Examples:
  - organ A has been seen and the user asks about organ B, which has not appeared yet;
  - the user wants to know about the liver, which has not appeared yet.
- Annotate two times:
  - `t_appear`: the first decision second in the sampled sequence at which the target is seen. The model still WAITs.
  - `t_ready`: the first decision second in the sampled sequence at which there is enough evidence to answer (stably shown, key features visible). ANSWER from here on.
  - If the sub-second onset in the source video is worth keeping, store it separately (`t_appear_source_pts`, `t_ready_source_pts`); it never replaces the decision seconds.
- `t_ready` may equal `t_appear` (clear as soon as it appears) but never precede it.
- At least 1 WAIT reason (from 2026-12-10; previously 2), each specific:
  - before the target appears, say what has not been seen yet;
  - between `t_appear` and `t_ready`, say what is visible but still missing (e.g. "The liver has just appeared, but the liver–kidney interface is not clear yet").

### 2.7 notification

- The user asks "tell me when you see a given structure/phenomenon".
- Notify on the **first** appearance only.
- Annotate `t_appear`: the first decision second in the sampled sequence at which the target is seen (see principle 7). An optional sub-second source onset goes in `t_appear_source_pts`.
- The notification is short: confirm it has appeared, plus one phrase on how it looks.
- Difference from proactive: notification is about **timing**, saying it has appeared at that moment; proactive is about **content**, answering correctly once the target is clear.

### 2.8 Clinical intent tag (`clinical_intent`, from 2026-12-10)

The type only decides when the model answers and how it is scored; `clinical_intent` records why a doctor would ask the item. It crosses the types, does not change scoring, and is used to steer authoring and to report results by intent. Items written from 2026-12-10 must carry it; earlier items are `null` until backfilled.

| Tag | Doctor's intent | Usual types | Example |
|---|---|---|---|
| `view_reached` | whether the target view or structure is reached, whether it can be measured | notification, proactive | "Tell me when the gallbladder is shown along its length." |
| `finding_alert` | whether there is an abnormality (fluid, stone, cystic lesion, enlarged node, ...) | notification, proactive, waiting multi_event | "Once the upper abdomen and pelvis have both been scanned, tell me where you see free fluid, if anywhere." |
| `dynamic_test` | the result of a manoeuvre (compression, breathing, movement, colour on, position change) | proactive, notification | "When the probe presses down, tell me whether this vein closes completely." |
| `multi_view` | combining several views (count, compare, list, order) | waiting multi_event | "After both kidneys have been scanned, tell me which one looks longer." |
| `tracking` | following something already seen | proactive, recall, comparison | "When the probe is turned, tell me whether that dark area is still there." |
| `workflow` | workflow: next step, device setting, whether an adjustment helped | operation, proactive | "After the depth is changed, tell me whether the deep wall is now in view." |
| `appearance` | only the visible appearance | observation, recall, comparison | "What shape is the dark structure now?" |

- One tag per item: the main intent.
- Authoring priority: where the content allows, each video should have at least one `dynamic_test`, one `multi_view` and one `view_reached` item. These need watching and waiting the most.
- `finding_alert` as a "tell me when you see it" notification only when an abnormality is really visible. If the video has none, ask after the scan instead (proactive or multi_event); the answer may be "none", but only after checking that the whole relevant region was clearly seen.
- No measurement-value items: an on-screen measurement gives the answer away. "When can this be measured" is fine (`view_reached`).

## 3. Scoring windows

Each item carries its scoring windows from the moment it is written.

| Type | Correct | Wrong |
|---|---|---|
| notification | Notified within `[t_appear, t_appear + 3 s]` | Before `t_appear`: false alarm; after `t_appear + 3 s`: miss |
| proactive, multi_event (wait) | Correct content within `[t_ready, t_ready + 10 s]` | Before `t_ready`: premature, scored wrong; after the window: timeout |
| all other types (Reactive) | Correct content within `[query_time, query_time + 3 s]` | Keeps WAITing, or wrong content |

- **Reactive windows are fixed (2026-12-14).** Every Reactive item is scored in `[query_time, query_time + 3 s]`; an item may no longer shorten it. Only the end of the video can cut the window (5 items). The 335 windows that had been shortened by hand are kept in `answer_window_authored.json`; `tools/qa_author.py` sets the 3 s window when it builds `qa.jsonl`. Proactive QA defaults to 10 seconds. Record any item-specific adjustment in `note`.
- **Notifications have a fixed 3-second response buffer.** The inclusive response window is `[t_appear, min(t_appear + 3, last decision second)]`, starting at the first whole decision second showing the event. The alert remains valid if the target disappears during the buffer. Separate questions may share their query time, evidence frames and response windows.
- **Replay cutoff (10 s from 2026-12-14; was 30 s).** Replay of an item stops 10 s after the end of its `answer_window` (or at the end of the video if that comes first); this second is `replay_cutoff` in `qa_clips.jsonl`. No answer by then counts as unanswered, scored wrong. An answer after the window but before the cutoff counts as late, also scored wrong; the two are reported separately.
- **Onset tolerance of 1 s.** When the first appearance (or first answerable moment) could be either of two adjacent decision seconds, be conservative and count both: set `t_appear` / `t_ready` to the earlier second and extend the end of `answer_window` by 1 s, with both seconds named in `note`. Larger uncertainty is not covered by this rule; mark it with `review_flag`.
- Every item has `evidence_windows`: the time spans the answer relies on, so that the Claude judge can check them against the frames.
- How to set `evidence_windows`:
  - they are plain time windows `[start, end]` in seconds, read off the frames second by second while writing the item, containing only the frames the answer actually relies on;
  - **evidence must end before answering starts**: `end ≤ answer_window[0]` (`query_time` for Reactive items, `t_ready` for proactive and multi_event (wait), `t_appear` for notification). In the streaming setting the model cannot see later frames when it answers;
  - they do not depend on any segment or event split, need not fall inside a segment, and carry no segment ids;
  - avoid on-screen annotation intervals where possible (see section 5);
  - operation items: `evidence_windows` contain only frames up to query time; the doctor's subsequent action is the source of the reference answer and goes into `label_windows`, which is for the judge only and is not evidence visible to the model;
  - comparison items have at least two windows: the earlier state and the current state; multi_event items have one window per event.
- Content correctness is scored key fact by key fact against `answer_key_facts`.
- **Main metric (2026-12-14): "on time and score 3", averaged over the four categories.**
  - On time: the first answer falls inside `answer_window`. Score 3: correct on the 1–3 judge scale.
  - Each of the four categories (section 2) gets its own rate; the denominator is every item of the category. Main metric = the mean of the four rates. The categories count equally and are not weighted by size.
  - **Secondary metric:** "on time and score ≥ 2" (at least partly correct), averaged over the four categories in the same way.
  - Also reported per category: the on-time rate and the share with score 3 (timing ignored; an item with no answer fails).
  - The main table uses all 1,202 items. Baselines are asked once per second with the latest 64 s at 1 fps.
  - Judge: GPT-6.2 Sol at high reasoning effort grades every answer from text alone; Claude grades a sample with the frames in view as a check on the judge.
  - For notification items, award a content score of 3 when the answer clearly signals that the requested event has occurred. Accept an explicit event name or a brief alert whose referent is unambiguous from the question. Require only details requested in the question. If the trigger is needle-tip entry into a lumen, seeing the tip alone does not establish entry. Score timing separately using `answer_window`.
  - Earlier definitions, no longer used: the mean of the Reactive and Proactive rates (2026-12-14, earlier the same day), and before that rates over all items.

## 4. Writing questions and answers

- **Questions sound like a clinician speaking**: spoken and direct, e.g. "Can you see the artery now?" "Was there flow in that vessel a moment ago?"
- No seconds, timestamps or segment numbers in questions.
- Questions do not mention or rely on on-screen annotations (labels, arrows, asterisks, pen pointers, menus).
- Answers give the conclusion first, then the basis, in one or two sentences.
- `answer_key_facts`: 2–4 key facts, each independently checkable as right or wrong.
- No seconds in answers or key facts either.
- English throughout (principle 6). Use standard ultrasound terms (anechoic, hypoechoic, hyperechoic, acoustic shadow, A-lines, in-plane needle, colour Doppler).
- **Names (from 2026-12-10)**: when an organ or a standard view can be identified on the frames without ambiguity, the stem may name it, as a doctor would ("Tell me when the gallbladder is shown along its length"). The moment it appears still needs the video, so this is not knowledge-answerable. Findings are always described by appearance ("a bright echo with a shadow behind it", not "a stone"), because calling a finding needs a diagnosis. Answers and key facts still rest on what is visible; a name alone is never a key fact.

### 4.1 Not answerable without the video

The text-only blind test (§10.3) showed that many answers follow from the question wording, textbook appearance or the usual course of a scan. Every question must leave the answer to the frames:

- **The question names the target with as little as needed.** It does not state part of the answer: not "where does the red segment lie relative to the two shadow columns" (answer: between them), not "when the needle reaches the wall, what does the wall do" (answer: it dimples).
- **operation items: state the goal in the stem only when the answer is not unique without it (2026-12-14; from 2026-12-10 the goal was optional in that case).** If the image at query time leaves only one reasonable next move, do not state a goal: ask what the operator should do next and let the image show why. If several moves would be reasonable without a goal, the stem must state the goal ("to make the structure fill more of the screen, which setting would you change?"). In both cases the answer must be what the doctor actually did (`label_windows`). Items with a stated goal test goal-to-action knowledge and are marked `knowledge_answerable: "goal_in_stem"`.
- **Textbook appearance is allowed (from 2026-12-10).** An item whose answer is the typical appearance (kidney cortex darker than the sinus, A-lines, a bright band behind a fluid-filled bladder) counts as an ultrasound-knowledge item and supplements the set; the answer must still hold on the frames at that moment. Prefer, where the video allows, also asking what varies between scans: position, side, direction, extent, number, which of two structures. Avoid yes/no questions whose answer is the default (no fluid, no dilation, needle not yet visible).
- **Yes/no questions are the exception.** Keep only those whose answer cannot be guessed, and balance yes and no within a video.
- **comparison, recall and multi_event: directions fixed by the procedure are allowed but marked (from 2026-12-10).** The image usually gets clearer as scanning goes on, fluid spreads after an injection, greyscale comes before colour, long axis before short axis, the needle enters before the injection. Prefer an attribute the course of the scan does not decide (which side changed, where the fluid went, how the shape changed). An item whose answer follows the usual exam order is kept when it matches what happened in the video, and is marked `knowledge_answerable: "exam_order"`.
- **Knowledge-answerable items are marked, not removed.** `knowledge_answerable` is `"textbook"`, `"exam_order"`, `"goal_in_stem"` or `null`. Results are reported on all items and on the subset with `null` (needs the video). The labels live in `knowledge_answerable.json` (qa_id -> label) and are merged into `qa.jsonl` by `tools/qa_author.py`. On-screen text that gives the answer away is still leakage (section 5), not knowledge.
- **Key facts carry what only the frames give, where possible.** If the item allows it, at least one key fact states a position, direction, extent or number that a blind guess would not supply.

## 5. Leakage

- During on-screen annotation intervals (`overlay` in `segments_claude.jsonl`), do not ask about what the annotation states directly.
- This also holds after the annotation is gone: if a label shown before `query_time` names the structure or states the answer, do not ask for it. Keeping evidence windows outside the overlay intervals is not enough.
- Keep evidence out of annotation intervals where possible; where unavoidable, the answer must be derivable without the annotation.
- No item may be answerable from the text of the presenter, title cards or section cards alone.
- Burned-in narration subtitles are on-screen text the model sees. No subtitle shown at or before the end of `answer_window` may state the answer. Reactive windows are fixed at 3 s from 2026-12-14 (section 3), so a window can no longer be shortened to end before such a subtitle: ask earlier, so that the subtitle falls after the window, or drop the item. Items written before that date whose shortened window was widened to 3 s are listed in `answer_window_authored.json` and still have to be checked against this rule.

## 6. Data format

`qa.jsonl`, one item per line:

```json
{
  "qa_id": "FgH5RWkhD0g/Q01",
  "video_id": "FgH5RWkhD0g",
  "qa_type": "proactive",
  "question": "...",
  "query_time": 64,
  "decision_at_query": "WAIT",
  "wait_reasons": [{"t": 64, "reason": "..."}, {"t": 70, "reason": "..."}],
  "t_appear": 72,
  "t_ready": 74,
  "answer_window": [74, 84],
  "evidence_windows": [[72, 74]],
  "reference_answer": "...",
  "answer_key_facts": ["...", "..."],
  "gap": null,
  "gap_bucket": null,
  "aggregation": null,
  "multi_mode": null,
  "op_kind": null,
  "label_windows": null,
  "note": null,
  "review_flag": null,
  "review_flag_zh": null,
  "question_zh": "...",
  "wait_reasons_zh": [{"t": 64, "reason": "..."}, {"t": 70, "reason": "..."}],
  "reference_answer_zh": "...",
  "answer_key_facts_zh": ["...", "..."],
  "note_zh": null,
  "generated_by": "claude-code",
  "review": "unverified",
  "knowledge_answerable": null,
  "clinical_intent": "dynamic_test"
}
```

| Field | Meaning |
|---|---|
| `qa_type` | One of the 7 types in section 2 |
| `question`, `wait_reasons`, `reference_answer`, `answer_key_facts`, `note` | English source text |
| `*_zh` | Optional Chinese translation for review, same structure as the English field |
| `decision_at_query` | `WAIT` for proactive, notification and multi_event (wait); `ANSWER` otherwise |
| `wait_reasons` | WAIT items only; times within `[query_time, t_ready)` or `[query_time, t_appear)` |
| `t_appear` / `t_ready` | Decision seconds on the 1 fps sampling sequence. proactive uses both; notification uses `t_appear` only; multi_event (wait) uses `t_ready` only |
| `t_appear_source_pts` / `t_ready_source_pts` | Optional sub-second onset in the source video (PTS, seconds); for reference only, not used in scoring |
| `answer_window` | Scoring window, computed as in section 3 |
| `evidence_windows` | Time spans the answer relies on; must end by `answer_window[0]` |
| `label_windows` | operation only: the doctor's subsequent action, source of the reference answer, unseen by the model |
| `gap` / `gap_bucket` | recall and comparison only; `short` (≤ 30 s) or `long` (> 30 s) |
| `aggregation` | multi_event only: `order` / `count` / `list` |
| `multi_mode` | multi_event only: `immediate` / `wait` |
| `op_kind` | operation only: `next_move` / `correction` / `when_to_stop` / `device` |
| `knowledge_answerable` | `null` if the answer needs the video; otherwise why ultrasound knowledge alone can answer it: `textbook`, `exam_order` or `goal_in_stem` (section 4.1) |
| `clinical_intent` | one of the 7 tags of section 2.8; `null` for items written before 2026-12-10 |
| `review_flag`, `review_flag_zh` | Set by the author when unsure about an item (e.g. an onset second, an inferred cause, a leak workaround): what is uncertain and what to check; `null` otherwise. Cleared when the reviewer settles it |
| `review` | `unverified` / `approved` / `rejected`, set by human review |

## 7. Automatic checks

Run on every item after generation:

1. `query_time` and all time points lie within the video duration.
2. observation: `query_time` lies inside one of the `evidence_windows`.
3. recall: all evidence ends before `query_time`; `gap` and `gap_bucket` agree.
4. comparison: one evidence window contains `query_time` and another ends before it.
5. multi_event: 2–5 evidence windows; `immediate`: all before `query_time`; `wait`: `query_time < t_ready`, the last evidence is clear by `t_ready`, at least 1 WAIT reason.
6. proactive: `query_time < t_appear ≤ t_ready`; at least 1 WAIT reason, all before `t_ready`.
7. notification: `query_time < t_appear`; at least 1 WAIT reason, all before `t_appear`.
8. No time expressions in questions, answers or key facts.
9. `answer_key_facts` has 2–4 entries.
10. Every `evidence_windows` entry ends by `answer_window[0]`; for operation items, `label_windows` start after `query_time`.
11. English fields contain no Chinese characters.
12. Across the whole benchmark: recall and comparison each have both short-term and long-term items (counted over the benchmark, not per video).
13. Items written from 2026-12-10: `clinical_intent` is one of the 7 values of section 2.8.

## 8. Organ check track (`organ_check`)

A separate track, scored separately and not counted in the seven-type main score. The user names one organ or region to check. From then on the model keeps watching and reports every worthwhile new finding on its own. When the scan of that target is over, the user asks for a summary and the task closes; the model does not keep watching the rest of the video for this task. Example batch: `batches/organ_check_pilot_v1/` (built by `tools/organ_check_pilot.py`).

### 8.1 When to write one

- The organ or region is certain: stated by the title, a section card or the narration, or unmistakable from the view. The user names it in the question; this is not leakage.
- The scope (8.2) lasts at least 10 s and contains at least 2 findings with a clean onset (the view already on screen at `query_time` may be the first finding). A short scope is fine: the task is "look at this organ and say what is worth noting". Otherwise do not write one.
- One task per continuous scan segment at most. An organ scanned twice (away for more than 5 s in between) gives two segments, each of which may carry a task; in a multi-organ video each segment of each organ may carry one. A freeze (Freeze pressed, the screen holds one frame) does not split a segment: the target is still on screen, and scanning after the unfreeze belongs to the same segment. A freeze longer than 5 s still ends the current task's scope under 8.2, but no further task is written in that segment.

### 8.2 Scope: when the task starts and ends

The task lives in `scope = [scope_start, scope_end]` (decision seconds).

- **Start.** `query_time = scope_start`: the first second the target is in view, or the first second after a label interval if labels come first.
- **End.** `scope_end` is the last second the scan of the target lasts, whichever comes first:
  1. the probe leaves the target: for more than 5 consecutive seconds the view is not this organ or region (another organ or region, or a title card, section card or slide replaces the ultrasound). `scope_end` is the last second the target was still in view before it left; an absence of 5 s or less stays inside the scope and goes in `scope_gaps`;
  2. the image is lost for more than 5 s (probe lifted, blank, frozen). Shorter losses stay inside the scope and go in `scope_gaps`;
  3. the video ends (then `scope_end` is at most the last second minus 3, so that the summary window fits);
  4. a label is about to appear: `scope_end + 3` must be earlier than the onset of any label that names or marks a finding or a summary key fact.
- **Closing.** At `scope_end` the user asks for the summary ("That is the end of the … scan. Summarize what you found."). The summary window is `[scope_end, scope_end + 3 s]`. The task closes at `scope_end + 3`: outputs after that are not scored, and the replay stops feeding frames for this task.
- **Labels.** No label or on-screen text inside the scope or the summary window may name or mark a finding or a summary key fact, including another instance of the same kind (a "shadow" label leaks every later shadow). Structures labelled before the scope serve as references, not findings. Annotations that name nothing in the task (cursor arrows, a highlight on something else) may stay inside; record them in `overlays_in_scope`.

### 8.3 Findings

- 2–6 per task, sorted by time. Each has `t_appear`, `answer_window = [t_appear, t_appear + 3 s]`, `evidence_windows` and 1–2 `key_facts`.
- A finding is something newly visible on the ultrasound image with a clean onset: a new structure or view, a shadow or artifact, flow, a needle, fluid or injectate spreading. If the view at `query_time` already shows something worth reporting, it is a finding with `t_appear = query_time`.
- Not findings: the same thing staying on screen or reappearing unchanged; gradual changes with no clean onset; anything already faintly visible in the preceding seconds. A key fact phrased as "appears" requires that the thing was not visible even faintly before. When a probe move brings a view whose spatial relation is clean from one second to the next, the finding is that relation. Content left out goes in `note`; if important, into the summary.
- Onset tolerance (section 3): earlier second, window end +1 s, `onset_tol = 1`.
- Windows do not overlap: a window that would reach the next finding's `t_appear` is cut to end one second before it, with the reason in `note`. Every ANSWER then maps to at most one finding.
- `evidence_windows` end by `t_appear`, may start one second earlier to show absent → present, and avoid annotation intervals. A finding whose onset falls inside an annotation interval is not used.
- Findings use the ultrasound image only, not the operator view.
- Key facts describe what is visible. A correct name is accepted as equivalent (a bright straight line advancing toward a vessel = the needle); a wrong name is a false statement.
- Findings may coincide with events used by items of the seven types; the tracks are scored separately.

### 8.4 WAIT reasons and summary

- At least 2 WAIT reasons, each at a second inside the scope but outside every finding window: what is still in view and why there is nothing new to report.
- Summary: 2–4 key facts drawn from the findings (plus important non-finding content from `note`), with `evidence_windows` taken from the findings.

### 8.5 Scoring

The model runs from `query_time` to `scope_end + 3` and may answer any number of times. The Claude judge checks every ANSWER against the frames.

| Metric | Definition |
|---|---|
| Finding recall | Share of findings with an ANSWER inside its window that states its key facts |
| False statements | ANSWERs inside the scope that contradict the frames, including a finding stated before its `t_appear` |
| Redundant reports | ANSWERs that only repeat an earlier report |
| Unlisted correct reports | Correct new content not among the findings; neutral, so an incomplete finding list does not punish the model |
| Summary coverage | Share of summary key facts stated in the summary window |

Each metric is pooled over all tasks (counts summed, then divided). False statements and redundant reports are reported as rates per ANSWER.

### 8.6 Automatic checks

1. `query_time = scope_start`; `scope_end − scope_start ≥ 10`; `scope_end + 3` within the video.
2. 2–6 findings, strictly increasing `t_appear`, all inside the scope; 1–2 key facts each.
3. Every finding's evidence ends by its `t_appear` and does not overlap `overlays_in_scope`; finding windows do not overlap and none is empty.
4. At least 2 WAIT reasons, inside the scope and outside all finding windows.
5. Summary: 2–4 key facts; `scope_end + 3` is before the next label (`next_label_s`, if any).
6. No time expressions and no Chinese in English fields.

## 9. Multiple-choice companions (`mcq`)

From the crawl_20261209 videos on (starting with wsxXpEBzG6s), every item except notification gets a multiple-choice companion under the same item id. Earlier videos keep open-ended items only. The companion adds no new item: the two forms are scored and reported separately. Example: `batches/qa_sbs_wsx_claude_v1/mcq.jsonl` (built by `tools/mcq_wsx.py`).

### 9.1 Form

- `mcq_id = <qa_id>/MC`. It copies the open item's `query_time`, `evidence_windows`, `answer_window`, `t_appear`, `t_ready` and WAIT reasons; timing is judged exactly as for the open item.
- The prompt is the open question followed by `Choose one: (A) … (B) … (C) … (D) …`. The model answers with a letter.
- Exactly one correct option. Its text (`open_target`) states the answer's key facts in one sentence. It does not replace `reference_answer` / `answer_key_facts`, which stay the judge's reference for the open form.
- Notification items have no MC companion: they test when to speak, not what to choose.

### 9.2 Distractors

- Each distractor is false on the evidence frames, checked on full-resolution source frames like any answer.
- Each is labelled in `option_kinds`:
  - `other_time`: a state shown at another time in the same video (preferably one the model has already seen). Use at least one per item when the video allows; these test temporal grounding.
  - `flip`: left/right, before/after, order or sign reversed.
  - `absent`: the feature is said not to be there.
- Options share one style and similar length; the correct option must not be clearly the longest. No "all/none of the above"; no option that is partly correct.
- multi_event order items use permutations as options.
- Correct letters are balanced within each video: every letter appears between ⌊n/4⌋ − 1 and ⌈n/4⌉ + 1 times.

### 9.2a Who writes the options (from 2026-12-10)

- Claude writes the single-choice items: the correct option plus three distractors, each contradicted by the frames but a plausible answer for someone who has not seen the video (accepts the question's premise, not ruled out by general knowledge, physics or the usual exam order), differing from the correct option only in what the frames decide, with the same form, length, detail and end punctuation. No `absent` options. `option_kinds` is `correct` / `distractor`; `why_false` records what in the frames rules each distractor out.
- No majority option: vary the same one or two attributes across the four options (for example a 2×2 design), so the correct option does not share clearly more wording with the others than they share with each other.
- Letters are shuffled with a seed from the item id, then balanced per video so each letter is correct about equally often.
- The external frame review (`scripts/qa_quality_check.py`, GPT-6.2) checks the open item only; it no longer writes options (`--write-mcq` keeps the old behaviour). Each item gets at most two GPT-6.2 calls in total, retries included (from 2026-12-10; counted in `quality_check/api_calls.jsonl`, and the script refuses a call over the cap):
  1. **Round 1:** every open item is reviewed once at 1 fps.
  2. **Claude review:** every item not rated pass is settled by Claude on native-resolution source frames at 2 fps: accept, adjust, reject (with the seconds and what is seen) or drop.
  3. **Round 2:** items Claude is still unsure about after the fix are reviewed once more at 2 fps (`--fps 2`: half-second frames added around the query, answer window, evidence and labels).
  4. Claude then makes the final decision on the frames. There is no third call.
- **New videos from 2026-12-14** use a two-level verdict, and authoring and both review rounds look at the frames at 2 fps (item times stay whole decision seconds; a half-second frame is the frame midway between two decision frames, which the model never sees):
  1. **Round 1:** every open item is reviewed once and rated pass or fail (`--pass-fail --fps 2`). A fail must name the check, the seconds and what is seen there. Wording that could be better, wide evidence windows, a one-second difference in a time and knowledge-answerable items are not fails; a check that needs frames that were not sent is `not_checkable` and is not a fail either.
  2. **Claude decision:** for every fail reason, accept it and change the item, or rebut it (with the seconds and what is seen).
  3. **Round 2:** items with a rebutted reason, and fixes Claude is unsure of, are reviewed once more (`--round2`); the round-1 points and Claude's response to each are sent along word for word, and GPT answers them one by one.
  4. An item that still fails round 2 is dropped or kept with a `review_flag`; Claude cannot pass it alone. The cap of two calls per item is unchanged.
- An open item whose answer is given away by on-screen text, or by the stem beyond a stated goal, is rewritten to ask what only the frames decide, or dropped (rules 4.1, 5); fixing only the options does not help. Knowledge-answerable items (textbook, exam order, goal in the stem) are allowed and marked (rule 4.1), but their distractors must still not be ruled out by plain physics or common sense.

### 9.3 Scoring (reported separately from the open form)

| Score | How |
|---|---|
| MC accuracy | The chosen letter is correct and given inside `answer_window` (early = wrong, as in section 3) |
| Option likelihood | At `answer_window[0]`, with the open question only, the length-normalised log-likelihood of each option text; correct if `open_target` ranks first. For models that do not follow the letter format |
| Target NTP loss | Mean per-token loss of `open_target` at the same point; a diagnostic |
| Open form | Unchanged: Claude judge against `answer_key_facts` |

### 9.4 Automatic checks

1. One companion per non-notification item of the video; time fields equal to the open item's.
2. Four distinct options; one correct; `open_target` equals the correct option.
3. Option lengths within a factor of 1.6 (except order items); the correct option not clearly the longest.
4. Letter balance per video as in 9.2.
5. No Chinese and no time expressions in English options; `options_zh` present.

## 10. Per-item video ranges and the API quality check

### 10.1 Video ranges (`qa_clips.jsonl`)

One row per item, built from `qa.jsonl` by `tools/qa_clips.py .`. It records ranges only; no files are cut. Cut them on demand with `--cut`; the review page plays the source video over the range. Rebuild after any change to `qa.jsonl`.

| Field | Meaning |
|---|---|
| `video` | Path of the source video |
| `replay_cutoff` | End of `answer_window` + 10 s, capped at the last decision second of the video (section 3) |
| `prefix_clip` | `[0, end]`: everything the model may see for this item, plus a review margin. End = the later of the ends of `answer_window` and `label_windows`, + 30 s |
| `evidence_clips` | Short ranges for review: each evidence window with 5 s either side, plus from 5 s before the question to the end; touching ranges are merged |

All ranges are decision seconds. The range `[a, b]` is cut from source second `max(0, a − 1)` to `b`.

### 10.2 API quality check

`scripts/qa_quality_check.py` reviews each item with GPT-6.2 SOL in one call per item. The model sees the whole annotation of the item (question, times, evidence windows, reference answer, key facts, WAIT reasons) together with the frames, and judges each point below. The results only flag items: flagged items go to human review first, nothing is edited or removed automatically, and the human decision goes into `review`.

| Point | Verdict |
|---|---|
| Reference answer | As a whole, against the frames and the question: ok; wrong conclusion; states more than is visible or too strongly; omits something asked; does not answer the question; disagrees with the key facts |
| Key facts | Each one: supported, contradicted by the frames, unclear |
| Evidence windows | ok; insufficient (the answer needs frames outside them); wrong time (not visible inside them); wider than needed |
| Query time | Whether the frame at the question fits the type: observation target on screen, recall target gone, comparison current state on screen and earlier state past, WAIT items not yet answerable |
| Onset (WAIT items only) | Whether `answer_window[0]` is the first second the item can be answered or notified: ok, too late, too early, unclear |
| End of the answer window | Whether a model watching live could answer inside the window, and the answer stays valid to its end |
| WAIT reasons (WAIT items only) | Whether they match the frames at their seconds |
| The question | Unclear referent or threshold (only when the two readings give different answers in the frames); more than one answer; leaked by on-screen text; guessable without the video; answerable without the ultrasound image; breaks the writing rules of section 4 |
| Type | Whether the item fits its `qa_type` |
| Overall | `pass`, `minor` (usable after a change of wording or of one second), `major`, with a one-sentence summary |
| Suggested change | `suggested_fix`: what to change; it may name time fields and seconds. `suggested_wording`: replacement text for the question, reference answer or a key fact, when rewording is needed |

- **Replacement text carries no seconds.** `suggested_wording` follows section 4 like the items themselves: no seconds or timestamps; earlier content is identified by describing what was on screen, or with relative words such as "earlier", "before", "a moment ago", "a while ago". Such relative wording is the required style and is not reported as an unclear referent by itself. The script checks the replacement text; if it contains a time expression the model is asked to rewrite it once, and the item counts as not checked if it still fails. The reason given for each point (`note`) may cite seconds so that reviewers can find the frames.
- The review prompt has five parts: role, streaming setting, rules every item must follow (R1–R4, from sections 1, 4 and 5), input, the checks (C1–C9) and output requirements. Its text is `RUBRIC` in the script.

- Frames shown: every second from 3 s before `query_time` to 3 s after the end of the answer window. Evidence-window seconds (and `label_windows` for operation items) outside that range are added one by one, without padding; seconds already inside it are not repeated. Frames come from the source video (longest side at most 1280) at the same decision seconds as the aligned frames. At most 80 per call; beyond that, the evidence and label seconds, the query second, every WAIT-reason second and the answer window with 3 s either side are kept and the rest are sampled evenly.
- One result file per item under `quality_check/<model>_<batch>/`, with each verdict, its reason, the seconds shown and token usage.

### 10.3 Text-only blind test

`scripts/qa_blind_check.py` asks a model each question without any frame. MCQ are asked three times with the options in different orders (the correct option on a different letter each time); an item is flagged when all three are correct (chance 1/64). Open items other than notification get one blind answer, graded 1–3 against the reference answer; score 3 is flagged. Flags only mark items for rewriting under §4.1; nothing is changed automatically. Results: `quality_check/blind_text_<model>/`, with `summary.json` per type.
