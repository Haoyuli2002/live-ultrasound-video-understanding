"""Collect every Event Retrieval training run since TRACK_FROM into the training tracker.

Runs are found automatically: any `<root>/<run>/fit/progress.jsonl` whose first record is at or after TRACK_FROM,
under the general-video root or the ultrasound root. `registry.json` beside the output adds labels, hardware and
Slurm job ids, and lists runs that a watcher will start later (they show as waiting until their fit/ appears).

Output (default cluster_data/training_tracker/):
  runs.json    {rows: one row per run, meta: [...]}  status, progress, speed, ETA, latest and epoch losses, alerts
  curves.json  {rows: one row per logged update, meta: [...]}  run, step, loss, EMA loss, seconds per update
  training_tracker.html  standalone snapshot with architecture, model size and domain filters

Usage: python scripts/training_tracker.py [--out DIR]
"""
import argparse
import datetime as dt
import json
import math
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ROOTS = {
    "general": REPO / "cluster_data/general_video/experiments/event_retrieval",
    "ultrasound": REPO / "cluster_data/experiments/event_retrieval",
}
TRACK_FROM = "2026-12-10T22:00:00+00:00"
STALL_MINUTES = 20          # a live run with no progress record for this long is flagged
MAX_POINTS = 400            # curve points kept per run
EMA = 0.9
DONE = {"completed", "epoch_complete"}


def now():
    return dt.datetime.now(dt.timezone.utc)


def parse(ts):
    return dt.datetime.fromisoformat(ts) if ts else None


def read_jsonl(path):
    rows = []
    if path.exists():
        for line in path.read_text().splitlines():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                pass        # a line being written right now
    return rows


def squeue_states():
    """Map job id and job-step id to Slurm state for this user's jobs."""
    states = {}
    for args in (["squeue", "-h", "--me", "-o", "%i %T"], ["squeue", "-h", "--me", "-s", "-o", "%i"]):
        try:
            out = subprocess.run(args, capture_output=True, text=True, timeout=30).stdout
        except (OSError, subprocess.TimeoutExpired):
            continue
        for line in out.splitlines():
            parts = line.split()
            if len(parts) >= 2:
                states[parts[0]] = parts[1]
            elif len(parts) == 1:
                states[parts[0]] = "RUNNING"   # steps print no state column
    return states


def model_name(cfg):
    path = cfg.get("model", "")
    for size in ("0.8B", "2B", "4B", "9B", "27B"):
        if f"Qwen3.5-{size}" in path:
            return f"Qwen3.5 {size}"
    return Path(path).name or "?"


def model_line(cfg):
    if cfg.get("model_line"):
        return cfg["model_line"]
    return "v2" if cfg.get("history_mode") == "recurrent_memory" else "v1"


def r4(x):
    return None if x is None else round(x, 4)


def curve(records, run_id, updates):
    by_step = {r["global_step"]: r for r in records
               if r.get("phase") == "train" and r.get("last_microbatch_loss") is not None}
    if updates:
        # A resumed job can replay updates after the last saved checkpoint.
        losses = {r["step"]: r["train_loss"] for r in updates}
    else:
        losses = {step: r["last_microbatch_loss"] for step, r in by_step.items()}
    out, ema = [], None
    for step, loss in sorted(losses.items()):
        r = by_step.get(step, {})
        ema = loss if ema is None else EMA * ema + (1 - EMA) * loss
        out.append(dict(run=run_id, step=step, loss=round(loss, 5), loss_ema=round(ema, 5),
                        sec_per_update=None if r.get("recent_seconds_per_update") is None else round(r["recent_seconds_per_update"], 2),
                        time=r.get("timestamp")))
    if len(out) > MAX_POINTS:
        stride = len(out) / MAX_POINTS
        keep = sorted({int(i * stride) for i in range(MAX_POINTS)} | {len(out) - 1})
        out = [out[i] for i in keep]
    return out


def run_row(run_id, domain, fit, reg, states, t_now):
    cfg = json.loads((fit / "config.json").read_text()) if (fit / "config.json").exists() else {}
    records = read_jsonl(fit / "progress.jsonl")
    epochs = read_jsonl(fit / "epoch_metrics.jsonl")
    last = records[-1] if records else {}
    first = records[0] if records else {}
    phase = last.get("phase", "waiting")
    job = reg.get("job")
    continuation = reg.get("continuation_job")
    if continuation and states.get(continuation) == "RUNNING":
        job = continuation
    slurm = states.get(job) if job else None
    age_min = (t_now - parse(last["timestamp"])).total_seconds() / 60 if last.get("timestamp") else None

    alerts = []
    if phase == "failed":
        status = "failed"
        alerts.append(f"Training failed: {last.get('error') or 'see logs'}")
    elif phase in DONE:
        status = "done"
    elif not records:
        status = "waiting"
    elif continuation and states.get(continuation) == "PENDING" and not slurm:
        status = "waiting"
    elif job and slurm is None and states:
        status = "stopped"
        alerts.append(f"Slurm {job} is gone but the run never reached completed (last phase {phase})")
    elif age_min is not None and age_min > STALL_MINUTES:
        status = "stalled"
        alerts.append(f"No progress for {age_min:.0f} min (phase {phase})")
    else:
        status = "running"
    losses = [r["last_microbatch_loss"] for r in records if r.get("last_microbatch_loss") is not None]
    if losses and not all(math.isfinite(x) for x in losses):
        alerts.append("Non-finite loss logged")

    ep = epochs[-1] if epochs else {}
    updates = read_jsonl(fit / "train_steps.jsonl")
    pts = curve(records, run_id, updates)
    # Holdout curve: every --holdout-every-steps evaluation (fit/holdout_steps.jsonl) plus each epoch-end holdout.
    held = {h["step"]: h["holdout_loss"] for h in read_jsonl(fit / "holdout_steps.jsonl") if h.get("holdout_loss") is not None}
    held.update({e["optimizer_steps"]: e["holdout_loss"] for e in epochs
                 if e.get("holdout_loss") is not None and e.get("optimizer_steps") is not None})
    holdout_pts = [dict(run=run_id, step=k, holdout_loss=round(v, 5)) for k, v in sorted(held.items())]
    eta = last.get("eta_job_seconds") or last.get("eta_training_updates_seconds")
    row = dict(
        run=run_id, label=reg.get("label") or run_id, domain=domain, status=status, phase=phase,
        model=model_name(cfg) if cfg else reg.get("model", "?"), model_line=model_line(cfg) if cfg else reg.get("model_line", "?"),
        data=reg.get("data") or (Path(cfg.get("data", "")).name if cfg else "?"),
        hardware=reg.get("hardware", ""), job=job or "", slurm_state=slurm or "",
        continuation_job=continuation, continuation_state=states.get(continuation),
        current_coverage=reg.get("current_coverage", False),
        batch=cfg.get("batch_size"), grad_accum=cfg.get("gradient_accumulation"),
        effective_batch=(cfg.get("batch_size") or 0) * (cfg.get("gradient_accumulation") or 1) or None,
        lr=cfg.get("lr"), llm_lr=cfg.get("llm_lr"), architecture=cfg.get("architecture_version", ""),
        step=last.get("global_step"), total_steps=last.get("total_steps"),
        percent=None if last.get("percent") is None else round(last["percent"], 1),
        sec_per_update=None if last.get("recent_seconds_per_update") is None else round(last["recent_seconds_per_update"], 1),
        eta_hours=None if eta is None or status != "running" else round(eta / 3600, 1),
        started=first.get("timestamp", ""), last_update=last.get("timestamp", ""),
        minutes_since_update=None if age_min is None else round(age_min, 1),
        loss_ema=round(pts[-1]["loss_ema"], 3) if pts else None,
        train_latest=pts[-1]["loss"] if pts else None,
        train_loss_source="optimizer_update" if updates else "last_microbatch",
        train_loss=r4(ep.get("train_loss")), holdout_loss=r4(ep.get("holdout_loss")),
        holdout_latest=holdout_pts[-1]["holdout_loss"] if holdout_pts else None,
        holdout_latest_step=holdout_pts[-1]["step"] if holdout_pts else None,
        holdout_wait_action_ce=r4(ep.get("holdout_wait_action_ce")), holdout_answer_action_ce=r4(ep.get("holdout_answer_action_ce")),
        holdout_answer_body_ce=r4(ep.get("holdout_answer_body_ce")),
        alert=" · ".join(alerts), note=reg.get("note", ""), run_dir=str(fit.parent.relative_to(REPO)),
    )
    return row, pts + holdout_pts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=REPO / "cluster_data/training_tracker")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    reg_path = args.out / "registry.json"
    registry = json.loads(reg_path.read_text()) if reg_path.exists() else {}
    states, t_now = squeue_states(), now()

    found = {}
    for domain, root in ROOTS.items():
        for progress in sorted(root.glob("*/fit/progress.jsonl")):
            head = read_jsonl(progress)[:1]
            if head and head[0].get("timestamp", "") >= TRACK_FROM:
                found[progress.parent.parent.name] = (domain, progress.parent)
    for run_id, reg in registry.items():        # registered runs still waiting for their watcher
        domain = reg.get("domain", "general")
        directory = ROOTS[domain] / run_id
        if reg.get("archived_fit") and (directory / reg["archived_fit"]).is_dir():
            found[run_id] = (domain, directory / reg["archived_fit"])
        elif run_id not in found:
            found[run_id] = (domain, directory / "fit")

    rows, curves = [], []
    for run_id, (domain, fit) in found.items():
        if registry.get(run_id, {}).get("hidden"):    # failed or cancelled runs the user removed from the tracker
            continue
        row, pts = run_row(run_id, domain, fit, registry.get(run_id, {}), states, t_now)
        rows.append(row)
        curves.extend(pts)
    order = {"running": 0, "stalled": 1, "stopped": 2, "failed": 3, "waiting": 4, "done": 5}
    rows.sort(key=lambda r: (order.get(r["status"], 9), r["started"] or "~"), reverse=False)

    code = Path(__file__).read_text()
    stamp = t_now.isoformat(timespec="seconds")
    meta = [dict(label="Collected at", value=stamp), dict(label="Tracking runs started since", value=TRACK_FROM),
            dict(label="Runs", value=str(len(rows)))]
    (args.out / "runs.json").write_text(json.dumps(dict(rows=rows, meta=meta + [dict(label="training_tracker.py", value=code, type="code", lang="python")]), allow_nan=False))
    (args.out / "curves.json").write_text(json.dumps(dict(rows=curves, meta=meta + [dict(label="Made by", value="scripts/training_tracker.py (EMA 0.9 of per-update train_loss when available, otherwise last_microbatch_loss; holdout from evaluated steps and epoch metrics)")]), allow_nan=False))
    page_data = json.dumps(dict(at=stamp, runs=rows, curves=curves), ensure_ascii=False, allow_nan=False).replace("<", "\\u003c")
    template = Path(__file__).with_name("training_tracker.template.html").read_text()
    html_tmp = args.out / "training_tracker.html.tmp"
    html_tmp.write_text(template.replace("__TRACKER_DATA__", page_data))
    html_tmp.replace(args.out / "training_tracker.html")
    print(json.dumps(dict(at=stamp, runs=[(r["label"], r["status"], r["step"], r["total_steps"]) for r in rows], curve_points=len(curves))))


if __name__ == "__main__":
    main()
