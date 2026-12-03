"""Retrieval-free long history: uniformly sampled past frames before the recent window."""
import math

import torch


def uniform_history_times(first, max_frames=120):
    """1 FPS seconds in [0, first) at most max_frames, uniformly spaced and chronological."""
    if max_frames < 1:
        raise ValueError("Expected a positive history frame budget")
    count = max(0, int(first))
    if count <= max_frames:
        return list(range(count))
    return torch.linspace(0, count - 1, max_frames, dtype=torch.float64).round().long().tolist()


def uniform_history(index, first, max_frames=120, slot_frames=24):
    """Pack sampled frames into consecutive slots of slot_frames for the long Q-Former.

    Slot and in-slot positions then encode chronological order. Each slot is reported as a
    pseudo-event so prompts and replay sources keep the covered interval.
    """
    if max_frames > 5 * slot_frames:
        raise ValueError("The long Q-Former holds at most 5 slots")
    times = uniform_history_times(first, max_frames)
    patches, width = index.shape
    slots = [times[i:i + slot_frames] for i in range(0, len(times), slot_frames)]
    visual = torch.zeros(1, len(slots), slot_frames if slots else 0, patches, width, dtype=index.dtype)
    valid = torch.zeros(1, len(slots), visual.size(2), dtype=torch.bool)
    sources = []
    for i, chunk in enumerate(slots):
        pts, frames = zip(*(index.frame(t) for t in chunk))
        visual[0, i, :len(chunk)] = torch.stack(frames)
        valid[0, i, :len(chunk)] = True
        # Interval [first sample, last sample + 1) never reaches the recent window start.
        end = chunk[-1] + 1
        sources.append(dict(slot=i, video_id=index.video_id, event_id=f"U{i + 1}",
                            start_s=chunk[0], end_s=end, available_at_s=end,
                            representative_s=chunk[len(chunk) // 2], score=None,
                            sample_seconds=list(chunk), source_pts_s=list(pts)))
    return visual, valid, sources
