# Benchmark rules: Benchmarking Streaming Video Understanding for Ultrasound

This document defines how QA items for this benchmark are written, annotated and scored. For the benchmark it replaces `docs/QA_EVENT_RULES_zh.md`, which is kept for the earlier training-data pipeline. The Chinese version is `docs/BENCHMARK_RULES_zh.md`; the two have the same content.

Pilot videos: `cluster_data/benchmark_sbs/` (FgH5RWkhD0g, JcCZBKSdIRk, J9wzPBJ5vOI). Segments and captions are in `segments_claude.jsonl`.

## 1. Principles

1. **Ultrasound-related questions only.** A question must be about what is in the ultrasound image (structures, views, artifacts, flow, needle, changes) or about an operation driven by the ultrasound image. Questions answerable from the presenter, title cards, section cards or blank transitions alone are not written.
2. **Answers must be checkable against the frames.** Every key fact of an answer must be visible inside the annotated evidence windows. Content that cannot be seen clearly and can only be inferred is not asked; if it must be asked, ask only about the visible change and draw no conclusion.
3. **As many questions as the video supports, no padding.** A video gets as many items as it has content worth asking about. Not every video or type needs items. Quality over quantity.
4. **Streaming setting.** The model receives the question at `query_time` and has seen only frames in `[0, query_time]`; later frames arrive over time. At every second the model either WAITs or ANSWERs.
5. **Side-by-side setting.** The input contains both the ultrasound image and the operator view (hands, probe, needle). Operation items can and should use the operator view.
6. **All QA text is written in English.** Questions, WAIT reasons, reference answers, key facts and notes are English. A Chinese translation may be added in the `*_zh` fields for review; it is never the source text.

## 2. Question types

Seven types. All times are in source-video seconds.

| Type | Asks about | At query time | Key times |
|---|---|---|---|
| `observation` | Ultrasound content on screen now | ANSWER immediately | Evidence is on screen |
| `recall` | A past ultrasound finding no longer on screen | ANSWER immediately | Look-back gap |
| `comparison` | How an organ/structure has changed compared with earlier | ANSWER immediately | Look-back gap |
| `multi_event` | Several ultrasound events: order, count, list | ANSWER immediately, or WAIT then ANSWER | Scope; answerable time in wait mode |
| `operation` | How to move the probe next, how to correct, when to stop, how to set the device | ANSWER immediately | Current image and the doctor's actual next action |
| `proactive` | Something that can only be seen or seen clearly later | WAIT, then ANSWER | First appearance, answerable time |
| `notification` | Tell the user when a structure/phenomenon appears | WAIT, notify on appearance | First appearance |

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
  - at least 2 WAIT reasons, stating what has been seen and what is still missing;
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
  - `t_appear`: the target first appears. The model still WAITs.
  - `t_ready`: the target is clear enough to answer (stably shown, key features visible). ANSWER from here on.
- `t_ready` may equal `t_appear` (clear as soon as it appears) but never precede it.
- At least 2 WAIT reasons, each specific:
  - before the target appears, say what has not been seen yet;
  - between `t_appear` and `t_ready`, say what is visible but still missing (e.g. "The liver has just appeared, but the liver–kidney interface is not clear yet").

### 2.7 notification

- The user asks "tell me when you see a given structure/phenomenon".
- Notify on the **first** appearance only.
- Annotate `t_appear`: the moment the target first appears.
- The notification is short: confirm it has appeared, plus one phrase on how it looks.
- Difference from proactive: notification is about **timing**, saying it has appeared at that moment; proactive is about **content**, answering correctly once the target is clear.

## 3. Scoring windows

Each item carries its scoring windows from the moment it is written.

| Type | Correct | Wrong |
|---|---|---|
| notification | Notified within `[t_appear, t_appear + 3 s]` | Before `t_appear`: false alarm; after `t_appear + 3 s`: miss |
| proactive, multi_event (wait) | Correct content within `[t_ready, t_ready + 10 s]` | Before `t_ready`: premature, scored wrong; after the window: timeout |
| all other types | Correct content within `[query_time, query_time + 3 s]` | Keeps WAITing, or wrong content |

- 3 s and 10 s are defaults. An individual item may adjust its `answer_window`, with the reason in `note`.
- Every item has `evidence_windows`: the time spans the answer relies on, so that the Claude judge can check them against the frames.
- How to set `evidence_windows`:
  - they are plain time windows `[start, end]` in seconds, read off the frames second by second while writing the item, containing only the frames the answer actually relies on;
  - **evidence must end before answering starts**: `end ≤ answer_window[0]` (`query_time` for immediate items, `t_ready` for proactive and multi_event (wait), `t_appear` for notification). In the streaming setting the model cannot see later frames when it answers;
  - they do not depend on any segment or event split, need not fall inside a segment, and carry no segment ids;
  - avoid on-screen annotation intervals where possible (see section 5);
  - operation items: `evidence_windows` contain only frames up to query time; the doctor's subsequent action is the source of the reference answer and goes into `label_windows`, which is for the judge only and is not evidence visible to the model;
  - comparison items have at least two windows: the earlier state and the current state; multi_event items have one window per event.
- Content correctness is scored key fact by key fact against `answer_key_facts`.

## 4. Writing questions and answers

- **Questions sound like a clinician speaking**: spoken and direct, e.g. "Can you see the artery now?" "Was there flow in that vessel a moment ago?"
- No seconds, timestamps or segment numbers in questions.
- Questions do not mention or rely on on-screen annotations (labels, arrows, asterisks, pen pointers, menus).
- Answers give the conclusion first, then the basis, in one or two sentences.
- `answer_key_facts`: 2–4 key facts, each independently checkable as right or wrong.
- No seconds in answers or key facts either.
- English throughout (principle 6). Use standard ultrasound terms (anechoic, hypoechoic, hyperechoic, acoustic shadow, A-lines, in-plane needle, colour Doppler).

## 5. Leakage

- During on-screen annotation intervals (`overlay` in `segments_claude.jsonl`), do not ask about what the annotation states directly.
- Keep evidence out of annotation intervals where possible; where unavoidable, the answer must be derivable without the annotation.
- No item may be answerable from the text of the presenter, title cards or section cards alone.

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
  "question_zh": "...",
  "wait_reasons_zh": [{"t": 64, "reason": "..."}, {"t": 70, "reason": "..."}],
  "reference_answer_zh": "...",
  "answer_key_facts_zh": ["...", "..."],
  "note_zh": null,
  "generated_by": "claude-code",
  "review": "unverified"
}
```

| Field | Meaning |
|---|---|
| `qa_type` | One of the 7 types in section 2 |
| `question`, `wait_reasons`, `reference_answer`, `answer_key_facts`, `note` | English source text |
| `*_zh` | Optional Chinese translation for review, same structure as the English field |
| `decision_at_query` | `WAIT` for proactive, notification and multi_event (wait); `ANSWER` otherwise |
| `wait_reasons` | WAIT items only; times within `[query_time, t_ready)` or `[query_time, t_appear)` |
| `t_appear` / `t_ready` | proactive uses both; notification uses `t_appear` only; multi_event (wait) uses `t_ready` only |
| `answer_window` | Scoring window, computed as in section 3 |
| `evidence_windows` | Time spans the answer relies on; must end by `answer_window[0]` |
| `label_windows` | operation only: the doctor's subsequent action, source of the reference answer, unseen by the model |
| `gap` / `gap_bucket` | recall and comparison only; `short` (≤ 30 s) or `long` (> 30 s) |
| `aggregation` | multi_event only: `order` / `count` / `list` |
| `multi_mode` | multi_event only: `immediate` / `wait` |
| `op_kind` | operation only: `next_move` / `correction` / `when_to_stop` / `device` |
| `review` | `unverified` / `approved` / `rejected`, set by human review |

## 7. Automatic checks

Run on every item after generation:

1. `query_time` and all time points lie within the video duration.
2. observation: `query_time` lies inside one of the `evidence_windows`.
3. recall: all evidence ends before `query_time`; `gap` and `gap_bucket` agree.
4. comparison: one evidence window contains `query_time` and another ends before it.
5. multi_event: 2–5 evidence windows; `immediate`: all before `query_time`; `wait`: `query_time < t_ready`, the last evidence is clear by `t_ready`, at least 2 WAIT reasons.
6. proactive: `query_time < t_appear ≤ t_ready`; at least 2 WAIT reasons, all before `t_ready`.
7. notification: `query_time < t_appear`; at least 2 WAIT reasons, all before `t_appear`.
8. No time expressions in questions, answers or key facts.
9. `answer_key_facts` has 2–4 entries.
10. Every `evidence_windows` entry ends by `answer_window[0]`; for operation items, `label_windows` start after `query_time`.
11. English fields contain no Chinese characters.
12. Across the whole benchmark: recall and comparison each have both short-term and long-term items (counted over the benchmark, not per video).
