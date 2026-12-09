"""Score causal segmenters against BLIP-Live val response spans (no training).

GT event span = maximal run of consecutive non-blank seconds in a val text_stream.
Methods (all on the same 1 FPS Qwen3.5-4B mean-pooled vectors):
  drift      event_retrieval.segment.OnlineSegmenter, sweep threshold x min_seconds
  streamrag  valley-depth rule of scripts/segment_streamrag_holdout.py, sweep window x k
  fixed      fixed-length chunks (lower-bound control)
Metrics per config:
  seg_per_min, mean_seg_s
  best_tiou      mean over GT spans of max temporal IoU with any segment   (primary)
  intact@0.9     share of GT spans with >=90% of their seconds inside one segment
  purity         for the segment holding most of a span: overlap / segment length
  onset_R@1/@2   share of GT onsets (t>0) with a boundary within +-1 / +-2 s
  confirm_delay  median seconds from boundary to the moment it is confirmed online
"""
import argparse, json, hashlib
from pathlib import Path
import numpy as np
from event_retrieval.segment import segment as drift_segment


def spans_from_stream(stream):
    spans, cur = [], None
    for a, b, text in stream:
        a, b = int(round(a)), int(round(b))
        if text.strip():
            if cur and cur[1] == a:
                cur[1] = b
            else:
                if cur: spans.append(tuple(cur))
                cur = [a, b]
        else:
            if cur: spans.append(tuple(cur)); cur = None
    if cur: spans.append(tuple(cur))
    return spans


def drift_segments(vectors, threshold, min_seconds):
    n = len(vectors)
    ranges, _ = drift_segment(vectors, threshold, min_seconds)
    out = []
    for (s, _), (e, conf) in zip(ranges, ranges[1:] + [(n, n)]):
        out.append((s, e, conf))
    return out


def streamrag_segments(vectors, window=8, k=0.7):
    n = len(vectors)
    u = vectors.astype(np.float64)
    u /= np.maximum(np.linalg.norm(u, axis=1, keepdims=True), 1e-12)
    sim = np.einsum('ij,ij->i', u[:-1], u[1:])
    start, out = 0, []
    span = window - 1
    for now in range(span, n):
        left = max(start, now - span)
        if now - left < span:
            continue
        c = sim[left:now]
        depths = np.zeros(len(c)); cand = []
        for j in range(1, len(c) - 1):
            if c[j] <= c[j-1] and c[j] <= c[j+1] and (c[j] < c[j-1] or c[j] < c[j+1]):
                cand.append(j)
            lo = hi = j
            while lo > 0 and c[lo-1] >= c[lo]: lo -= 1
            while hi + 1 < len(c) and c[hi+1] >= c[hi]: hi += 1
            depths[j] = (c[lo] + c[hi]) / 2 - c[j]
        if not cand:
            continue
        thr = float(depths.mean() + k * depths.std())
        j = max(cand, key=lambda i: depths[i])
        if depths[j] > thr:
            end = left + j + 1
            out.append((start, end, now)); start = end
    out.append((start, n, n))
    return out


def fixed_segments(n, length):
    return [(s, min(s + length, n), min(s + length, n)) for s in range(0, n, length)]


def score(segs_by_video, gt_by_video):
    tious, intact, purity, rec1, rec2, delays = [], [], [], [], [], []
    nseg = total_s = 0
    for vid, segs in segs_by_video.items():
        n = segs[-1][1]
        nseg += len(segs); total_s += n
        bounds = np.array([s for s, _, _ in segs[1:]])
        delays += [c - s for s, _, c in segs[1:]]
        for a, b in gt_by_video[vid]:
            b = min(b, n)
            if b <= a: continue
            best_t, best_o, best_len = 0., 0, 1
            for s, e, _ in segs:
                o = max(0, min(b, e) - max(a, s))
                if o:
                    t = o / (max(b, e) - min(a, s))
                    best_t = max(best_t, t)
                    if o > best_o: best_o, best_len = o, e - s
            tious.append(best_t)
            intact.append(best_o / (b - a) >= 0.9)
            purity.append(best_o / best_len)
            if a > 0:
                d = np.abs(bounds - a).min() if len(bounds) else 1e9
                rec1.append(d <= 1); rec2.append(d <= 2)
    return dict(seg_per_min=round(60 * nseg / total_s, 3), mean_seg_s=round(total_s / nseg, 2),
                best_tiou=round(float(np.mean(tious)), 4), intact_90=round(float(np.mean(intact)), 4),
                purity=round(float(np.mean(purity)), 4), onset_R1=round(float(np.mean(rec1)), 4),
                onset_R2=round(float(np.mean(rec2)), 4),
                confirm_delay_med=float(np.median(delays)) if delays else None,
                n_spans=len(tious), n_onsets=len(rec1))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--val', required=True)
    ap.add_argument('--video-map', required=True)
    ap.add_argument('--features', required=True)
    ap.add_argument('--out', required=True)
    args = ap.parse_args()
    vmap = json.loads(Path(args.video_map).read_text())
    gt, feats = {}, {}
    for line in open(args.val):
        row = json.loads(line)
        user, assistant = row['conversations']
        path = user['content'][0]['video']
        vid = 'blip-' + hashlib.sha256(path.encode()).hexdigest()[:20]
        assert vid in vmap, path
        gt[vid] = spans_from_stream(assistant['content'][0]['text_stream'])
        feats[vid] = np.load(Path(args.features) / f'{vid}.npy')
    assert len(gt) == len(vmap)
    durations = np.array([len(v) for v in feats.values()])
    spans = [b - a for s in gt.values() for a, b in s]
    meta = dict(videos=len(gt), total_hours=round(durations.sum() / 3600, 2),
                duration_s_p50_p90_max=[float(x) for x in np.percentile(durations, [50, 90, 100])],
                gt_spans=len(spans), gt_span_s_p50_p90=[float(x) for x in np.percentile(spans, [50, 90])],
                videos_without_span=sum(not s for s in gt.values()))
    rows = []
    for thr in [0.005, 0.01, 0.015, 0.02, 0.03, 0.04, 0.05, 0.07, 0.1]:
        for ms in [2, 3, 4]:
            segs = {v: drift_segments(x, thr, ms) for v, x in feats.items()}
            rows.append(dict(method='drift', threshold=thr, min_seconds=ms, **score(segs, gt)))
            print(rows[-1], flush=True)
    for w in [6, 8, 12, 16]:
        for k in [0.0, 0.3, 0.7, 1.0, 1.5, 2.0]:
            segs = {v: streamrag_segments(x, w, k) for v, x in feats.items()}
            rows.append(dict(method='streamrag', window=w, k=k, **score(segs, gt)))
            print(rows[-1], flush=True)
    for L in [3, 5, 8, 10, 15, 20, 30]:
        segs = {v: fixed_segments(len(x), L) for v, x in feats.items()}
        rows.append(dict(method='fixed', length=L, **score(segs, gt)))
        print(rows[-1], flush=True)
    Path(args.out).write_text(json.dumps(dict(meta=meta, rows=rows), indent=1))


if __name__ == '__main__':
    main()
