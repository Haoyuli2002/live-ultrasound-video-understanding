# Brief: settle the GPT-6.2 frame review for ONE video's open QA

`$B` = /dss/mcmlscratch/04/ge75vid2/haoyu/live-ultrasound-video-understanding/cluster_data/benchmark_sbs
`$R` = /dss/dsshome1/04/ge75vid2/haoyu/live-ultrasound-video-understanding (repo)
`$W` = /dss/mcmlscratch/04/ge75vid2/haoyu/live-ultrasound-video-understanding/cluster_data/qa_work (work files)

## Why
GPT-6.2 sol reviewed every open item of this video against its 1 fps source
frames (scripts/qa_quality_check.py, checks C1-C9). Items rated pass are kept.
The items in your worklist were rated minor or major. GPT is often right but
also often too strict, and it only saw 1 fps frames. You decide each point on
the native-resolution source frames at 2 fps (whole and half seconds) over the seconds each GPT point is about.
Each item gets at most two GPT-6.2 calls; the first is used. After your fix you may send items you are still
unsure about to ONE more GPT-6.2 review at 2 fps (the main session runs it, not you). Use that only where a
real doubt remains (e.g. an onset you cannot settle, a structure you cannot name with confidence, a GPT
point you reject but are not sure of); everything else is final now. Fix real problems fully, and where GPT
is wrong, say exactly why.

## Pass/fail protocol (from 2026-12-14; overrides the older wording in this brief)
- Round 1 is run with `--pass-fail --fps 2`: each item is **pass** or **fail**. Your worklist holds the fails. Each has `fail_reasons` (check, seconds, what GPT saw there), `need_seconds` (footage GPT says it was not given) and `remarks` (not failing; act on them only if they are right and cheap).
- For every fail reason decide on native-resolution frames at 2 fps: **accepted** (you changed the item, or dropped it) or **rebutted** (the frames do not show the defect).
- You cannot pass a rebutted item yourself: every item with at least one rebutted reason goes to round 2, and so does an accepted fix you are not sure of. A fix you are sure of is final.
- `gpt_r2_request.json` is a JSON object, one entry per item that goes to round 2:
  `{"<VID>/Q05": {"points": [{"point": "<the fail reason in one sentence, with its seconds>", "decision": "accepted" | "rebutted", "response": "<what you changed, or why the point is wrong: which seconds, what is seen there>", "seconds": [41, 41.5, 42]}], "extra_seconds": [30, 31]}}`
  - one `points` entry per fail reason, in the worklist's order; `seconds` are the frames GPT should look at for that point (whole or half seconds);
  - `extra_seconds`: further decision seconds to send, such as the item's `need_seconds`;
  - write the response as you would to a colleague who will look at those frames: facts on the frames, no appeal to the rules alone. GPT receives it word for word.
- Round 2 answers every point with resolved, withdrawn or still_stands. An item that fails round 2 is dropped or kept with a review flag by the main session; there is no third call.

## Read first
- `/dss/dsshome1/04/ge75vid2/haoyu/live-ultrasound-video-understanding/docs/BENCHMARK_RULES_en.md`: sections 1-5 (incl. 4.1 "not answerable without the video") and 10.2.
- `$R/docs/qa_pipeline/author_brief.md`: paths, the source-frame tool `$B/tools/pipeline/srcsheet.py`, frame/manifest conventions. Its authoring and MCQ parts do NOT apply.
- The rubric GPT used: the `RUBRIC_PF` string (older batches: `RUBRIC`) in `/dss/dsshome1/04/ge75vid2/haoyu/live-ultrasound-video-understanding/scripts/qa_quality_check.py` (do not edit the script).
- Your worklist: `$B/quality_check/worklists/<TAG>.json`. Per item: overall, flags, GPT's summary, per-check notes, per-key-fact verdicts, suggested_fix, suggested_wording, and the seconds GPT was shown. Full records: `$B/quality_check/gpt-6.2-sol_<TAG>/<VID>__QNN.json`.
- Narration `$B/asr/<VID>.json` may help locate events; claims must still be visible on frames.

## Ignore
- `evidence_not_minimal`: a wide evidence window is fine as long as it supports the answer (user decision). Do not trim windows for this.
- Points whose only complaint is that the answer is textbook appearance or guessable from ultrasound knowledge: such items are allowed (rules 4.1, user decision 2026-12-10). Exam-order, goal-in-stem and on-screen-text leaks are still real problems.

## Keep token use low
Crop to the ultrasound region at native resolution, look at 2 fps only over the seconds a GPT point is about, and do not re-read sheets.

## What to do, item by item (only the listed items)
For every GPT point, check it on the frames and decide:
1. **Accept**: fix the item (question, reference answer, key facts, times, WAIT reasons, `*_zh` together). GPT's suggested wording is a hint only; write your own if it is better or more accurate.
2. **Adjust**: the problem is real but GPT's fix is wrong; fix it your way.
3. **Reject**: GPT is wrong on the frames (or misread the rules); give the second(s) and what is seen there.
4. **Drop** the item when no correct, frame-dependent version exists at that moment. No padding, no new items.

Typical real problems: the answer or a key fact says more than is visible
(overclaims; soften or remove it, or make it precise); a key fact not
resolvable on the frames; evidence windows that miss what the answer relies on
(widen them; wide is fine); onset/window end off by more than the 1 s
tolerance (BENCHMARK_RULES; earlier second + extend 1 s for adjacent-second
ambiguity); WAIT reasons that do not match their second; ambiguous referents;
a stem that leaks or makes the answer guessable (section 4.1).

All rules still hold: no seconds in text, no annotation/subtitle leakage,
answer-window rules, evidence ends before answering, English text with Chinese
only in `*_zh`. Re-derive and check every time you change on native-resolution
source frames.

## Files
- Edit only `$B/tools/qa_author_<TAG>.py`. Rerun it with its batch dir until `errors` is `[]` (see how it was run in the script header or author_brief.md). Back up the script first to `$W/<TAG>_gptfix/qa_author_<TAG>.pre.py`.
- Keep qa_ids stable: do not renumber; a dropped item's id just disappears.
- Then bring the MCQs in line: edit `$B/tools/mcq_<TAG>.py` (back it up to `$W/<TAG>_gptfix/mcq_<TAG>.pre.py`) so every kept non-notification item has an MCQ that matches its changed question/answer, dropped items lose theirs, and the MCQ rules of author_brief.md requirement 9 still hold (no absent, no majority option, distractors fully false on the frames, blind self-check). Rerun it until `errors` is `{}`.
- If a change alters what an item is really asking, update its tag in the batch `clinical_intent.json` and rerun `python $B/tools/pipeline/check_intent.py <batch dir>` until `errors` is `[]`. Dropped items lose their tag.
- Do not edit organ_check files or shared files (`$B/qa.jsonl`, `videos.jsonl`, `tools/qa_author.py`, ...). If coverage changes, update the batch `header.md` and `registry.json` `qa_coverage` (n and en/zh reason).
- Write `$B/batches/qa_sbs_<TAG>_claude_v1/gpt_review_r1.md`: per item, each GPT point with accept/adjust/reject/drop, the frame evidence (seconds), and what changed (old -> new text/times).
- Work files in `$W/<TAG>_gptfix/`.
- No API calls, no git, no sbatch/srun/GPU.

## Round-2 request
Write `$B/batches/qa_sbs_<TAG>_claude_v1/gpt_r2_request.json`: a JSON list of qa_ids you want re-reviewed at 2 fps (may be empty), each with a one-line reason in gpt_review_r1.md. Do not list dropped items or items whose only change is a note.

## Final reply (Chinese, short)
Counts (accept/adjust/reject/drop per item), a short table (id, type, GPT problem, decision, change in brief), the list of qa_ids you changed or dropped, the round-2 list with reasons, the list where you rejected every GPT point (with one-line reason), the MCQ count and letter balance after your changes, anything uncertain, and the path of gpt_review_r1.md.
