# Subagent dispatch messages

The main session sends one short message per subagent; everything else is in the briefs. Fill in the `<...>` parts.

## 1. Authoring (one fresh subagent per video, may run in parallel; from 2026-12-14: model Claude Opus 5.5, high effort)

```
Write the benchmark QA for one video by following the brief at
/dss/dsshome1/04/ge75vid2/haoyu/live-ultrasound-video-understanding/docs/qa_pipeline/author_brief.md exactly.

TAG: <tag>. Video: <VID> ("<title>", <source>, <N> decision seconds). Aligned frames and manifest: $B/frames/<VID>/.
Narration: $B/asr/<VID>.json. Source video: /dss/mcmlscratch/04/ge75vid2/haoyu/live-ultrasound-video-understanding/cluster_data/videos/benchmark_sbs_extra/<VID>.mp4.
In video_order_row set source_batch to "<source_batch>".
[If the id starts with "-" or contains one: pass ids as --qa-id=ID where a tool needs them.]

Ask what a doctor scanning would ask and tag every item with a clinical_intent (brief 6a); prefer dynamic_test, multi_view and view_reached items where the video allows.
Look at the video at 2 fps (brief section "2 fps and fixed windows"); all item times are whole decision seconds. Check every claim on native-resolution source frames.
[MCQ companions: write them / do not write them.] Do not call any API,
do not touch git or Slurm, no organ_check. Reply in Chinese, short, as the brief's final-reply section says.
```

## 2. Settling GPT-6.2 round 1 (from 2026-12-14: sent to the SAME subagent that authored the video, with SendMessage; a fresh one only if that agent is gone)

```
Follow the brief at /dss/dsshome1/04/ge75vid2/haoyu/live-ultrasound-video-understanding/docs/qa_pipeline/fix_brief.md
for TAG <tag> (video <VID>, <anatomy>, <layout and overlay notes>). Worklist: $B/quality_check/worklists/<tag>.json (<n> items).
The author's own doubts: <qa_id: doubt; ...>.
Knowledge-answerable items (textbook / exam order / goal in the stem) are allowed (rules 4.1); list them with labels in your reply.
Review on native-resolution frames at 2 fps, fix the open items (and the MCQs if the batch has them), write gpt_review_r1.md and gpt_r2_request.json
in the pass/fail format of the brief (every rebutted point goes to round 2 with your reason and the seconds).
No API calls, no git, no Slurm. Reply in Chinese, short, as the brief says.
```
