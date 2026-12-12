# Subagent dispatch messages

The main session sends one short message per subagent; everything else is in the briefs. Fill in the `<...>` parts.

## 1. Authoring (one fresh subagent per video, may run in parallel)

```
Write the benchmark QA for one video by following the brief at
/dss/dsshome1/04/ge75vid2/haoyu/live-ultrasound-video-understanding/docs/qa_pipeline/author_brief.md exactly.

TAG: <tag>. Video: <VID> ("<title>", <source>, <N> decision seconds). Aligned frames and manifest: $B/frames/<VID>/.
Narration: $B/asr/<VID>.json. Source video: /dss/mcmlscratch/04/ge75vid2/haoyu/live-ultrasound-video-understanding/cluster_data/videos/benchmark_sbs_extra/<VID>.mp4.
In video_order_row set source_batch to "<source_batch>".
[If the id starts with "-" or contains one: pass ids as --qa-id=ID where a tool needs them.]

Ask what a doctor scanning would ask and tag every item with a clinical_intent (brief 6a); prefer dynamic_test, multi_view and view_reached items where the video allows.
Author at 1 fps decision seconds, checking every claim on native-resolution source frames. Do not call any API,
do not touch git or Slurm, no organ_check. Reply in Chinese, short, as the brief's final-reply section says.
```

## 2. Fixing after GPT-6.2 round 1 (one fresh subagent per video)

```
Follow the brief at /dss/dsshome1/04/ge75vid2/haoyu/live-ultrasound-video-understanding/docs/qa_pipeline/fix_brief.md
for TAG <tag> (video <VID>, <anatomy>, <layout and overlay notes>). Worklist: $B/quality_check/worklists/<tag>.json (<n> items).
The author's own doubts: <qa_id: doubt; ...>.
Knowledge-answerable items (textbook / exam order / goal in the stem) are allowed (rules 4.1); list them with labels in your reply.
Review on native-resolution frames at 2 fps, fix the open items and then the MCQs, write gpt_review_r1.md and gpt_r2_request.json.
No API calls, no git, no Slurm. Reply in Chinese, short, as the brief says.
```
