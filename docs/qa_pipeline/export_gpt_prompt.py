"""Regenerate docs/qa_pipeline/gpt_review_prompt.md from scripts/qa_quality_check.py (no API call).
Run from the repo root with the ultrasound env: python docs/qa_pipeline/export_gpt_prompt.py"""
import inspect, json, sys
sys.path.insert(0, "scripts")
import qa_quality_check as qc

out = ["# GPT-6.2 frame review prompt (snapshot)", "",
       "Generated from `scripts/qa_quality_check.py`. The script is the source of truth; regenerate this file after changing it:",
       "`python docs/qa_pipeline/export_gpt_prompt.py`.", "",
       f"- Model: `{qc.MODEL}`, `reasoning_effort=medium`, structured output (JSON schema below), `max_retries=0`.",
       f"- Calls: open review makes one call per item. Cap {qc.CALL_CAP} calls per qa_id over all runs, logged in `quality_check/api_calls.jsonl`.",
       f"- Frames: round 1 at 1 fps, at most {qc.MAX_FRAMES} frames; round 2 with `--fps 2` adds half-second frames, at most {qc.MAX_FRAMES_2FPS}.",
       "- Seconds shown (`plan`):", "", "```", inspect.getdoc(qc.plan), "```", "",
       "## User message", "",
       "`Item: {question, query_time, decision_at_query, wait_reasons, t_appear, t_ready, answer_window, evidence_windows, label_windows, reference_answer, answer_key_facts, ...}` as JSON,",
       "then (round 2 only) the 2 fps note, then for each second `Second <t>` followed by the source frame (`detail: high`).", "",
       "### 2 fps note (round 2)", "", "```", qc.FPS2_NOTE, "```", "",
       "## System prompt (open review, no MCQ writing)", "", "```", qc.RUBRIC_NO_MCQ, "```", "",
       "## Output schema", "", "```json", json.dumps(qc.SCHEMA_NO_MCQ, indent=1, ensure_ascii=False), "```", "",
       "# Pass/fail protocol (from 2026-12-14, `--pass-fail --fps 2`)", "",
       f"Frames: `plan_pf` (the range above, the evidence windows with 2 s on either side, `context_windows`, round-2 seconds) plus half seconds, at most {qc.MAX_FRAMES_2FPS}; "
       f"for recall, comparison and multi_event items up to {qc.OVERVIEW_MAX} small overview frames (`detail: low`) before query_time. "
       "Round 2 (`--round2`) adds `Round 1 points: [...]` and `Author response: [...]` before the frames.", "",
       "## System prompt", "", "```", qc.RUBRIC_PF, "```", "",
       "## Added to the system prompt in round 2", "", "```", qc.ROUND2.strip(), "```", "",
       "## Output schema", "", "```json", json.dumps(qc.SCHEMA_PF, indent=1, ensure_ascii=False), "```", "",
       "# Lean pass/fail protocol for Codex packages (from 2026-12-15, `--pass-fail --lean --fps 2 --export`)", "",
       "Checks only the five fail rules and outputs five fields. Frames: the same as the pass/fail protocol above (full 2 fps).", "",
       "## System prompt", "", "```", qc.RUBRIC_LEAN, "```", "",
       "Round 2 appends the same \"Second round\" text as above.", "",
       "## Output schema", "", "```json", json.dumps(qc.SCHEMA_LEAN, indent=1, ensure_ascii=False), "```", ""]
open("docs/qa_pipeline/gpt_review_prompt.md", "w").write("\n".join(out))
