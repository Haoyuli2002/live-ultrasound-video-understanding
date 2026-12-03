"""Find the usable batch size: worst-case 64-frame prompts, full-length generation."""
import os

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")

import argparse
import json
import time
from pathlib import Path

from offline_baseline import run


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--model', type=Path, required=True)
    p.add_argument('--video', type=Path, required=True, help='A long holdout video (>= 64 s)')
    p.add_argument('--batch-sizes', type=int, nargs='+', default=[16, 32, 48, 64, 96, 128])
    p.add_argument('--max-new-tokens', type=int, default=96)
    p.add_argument('--repeats', type=int, default=2)
    p.add_argument('--output', type=Path, required=True)
    p.add_argument('--processor-kwargs', type=json.loads, default={})
    p.add_argument('--frame-cache', type=Path, help='Pre-decoded .npz of the same video (skips decoding)')
    args = p.parse_args()
    import torch
    model = run.QwenVLM(args.model, 'cuda', processor_kwargs=args.processor_kwargs)
    source = (run.FrameSource.load(args.frame_cache) if args.frame_cache
              else run.FrameSource.from_video(args.video.resolve(strict=True)))
    t = min(600, int(source.duration) - 1)
    frames = source.frames(run.select_seconds(run.observed_seconds(t, source.duration), 64, 4))
    task = dict(query_time=t, question='Describe the main structure visible in the ultrasound image now.')
    prompt = (run.build_content(frames, task, t, 'forced'), [im for _, _, im in frames])
    # Force full-length outputs so every row decodes max_new_tokens (worst case).
    orig = model.model.generate
    model.model.generate = lambda **kw: orig(**kw, min_new_tokens=args.max_new_tokens)
    results = []

    def save():
        # Written after every batch size, so a host-RAM kill (job 5968244) keeps what was measured.
        args.output.write_text(json.dumps(dict(gpu=torch.cuda.get_device_name(0), max_new_tokens=args.max_new_tokens,
                                               frames=64, results=results), indent=2) + '\n')
    for bs in args.batch_sizes:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            times = []
            for _ in range(args.repeats):
                torch.cuda.synchronize()
                start = time.time()
                outs = model.generate([prompt] * bs, args.max_new_tokens)
                torch.cuda.synchronize()
                times.append(time.time() - start)
            rec = dict(batch_size=bs, ok=True, prompt_tokens=outs[0][2], seconds=[round(x, 2) for x in times],
                       prompts_per_second=round(bs / min(times), 2),
                       peak_gib=round(torch.cuda.max_memory_allocated() / 2**30, 2),
                       total_gib=round(torch.cuda.get_device_properties(0).total_memory / 2**30, 2))
        except torch.cuda.OutOfMemoryError as e:
            rec = dict(batch_size=bs, ok=False, error=str(e).splitlines()[0][:200])
        results.append(rec)
        save()
        print(json.dumps(rec), flush=True)
        if not rec['ok']:
            break
    save()


if __name__ == '__main__':
    main()
