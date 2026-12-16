"""Timing metrics for readiness curves (no answer judging here).

* trigger: the first second from ``query_time`` whose readiness probability is
  ``>= tau``; ``None`` if it never fires before the item's last step.
* on time: trigger inside ``answer_window`` (benchmark rules section 3).
* AUC: per wait item, readiness at answerable seconds ``[t0, answer_window_end]``
  ranked against seconds ``[query_time, t0)``; averaged over items.
* ARS: upstream ``compute_ars`` with evidence window = ``answer_window``; a
  missing trigger is scored at the item's last step (upstream scores a stream
  that never fires as answering at its last frame).
"""
from typing import Dict, List, Optional, Sequence

import numpy as np
import torch

from lavis.metrics.ars import compute_ars


def first_trigger(rdy_logits: torch.Tensor, first_step: int, tau: float) -> Optional[int]:
    p = torch.sigmoid(rdy_logits.float())
    hit = torch.nonzero(p >= tau).flatten()
    return None if hit.numel() == 0 else first_step + int(hit[0])


def item_auc(rdy_logits: torch.Tensor, first_step: int, t0: int, win_end: int) -> Optional[float]:
    r = rdy_logits.float().numpy()
    steps = np.arange(first_step, first_step + len(r))
    pos = r[(steps >= t0) & (steps <= win_end)]
    neg = r[steps < t0]
    if len(pos) == 0 or len(neg) == 0:
        return None
    diff = pos[:, None] - neg[None, :]
    return float((diff > 0).mean() + 0.5 * (diff == 0).mean())


def timing_summary(curves: Sequence[Dict], items: Sequence, taus: Sequence[float]) -> Dict:
    """``curves[i]`` from ``stream_eval`` for wait item ``items[i]``."""
    aucs = [item_auc(c["rdy"], c["first_step"], it.t0, it.answer_window[1])
            for c, it in zip(curves, items)]
    aucs = [a for a in aucs if a is not None]
    per_tau = {}
    for tau in taus:
        recs, early, late, miss = [], 0, 0, 0
        for c, it in zip(curves, items):
            t = first_trigger(c["rdy"], c["first_step"], tau)
            a, b = it.answer_window
            if t is None:
                miss += 1
                t_eff = c["last_step"]
            else:
                early += t < a
                late += t > b
                t_eff = t
            recs.append({"answer_time": t_eff, "evidence_start": a, "evidence_end": b,
                         "task": it.qa_type})
        n = max(len(recs), 1)
        ars = compute_ars(recs, breakdown=False)
        per_tau[f"{tau:.2f}"] = {"on_time": 1 - (early + late + miss) / n, "early": early / n,
                                 "late": late / n, "miss": miss / n, "ars": ars["ars"]}
    best = max(per_tau, key=lambda k: (per_tau[k]["on_time"], per_tau[k]["ars"])) if per_tau else None
    return {"n": len(items), "auc": float(np.mean(aucs)) if aucs else None,
            "per_tau": per_tau, "best_tau": best}
