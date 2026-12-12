"""LoRA training adapters and sharded data-parallel updates (distributed_train.GradSync) for v1/v2 history."""
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import torch
import torch.distributed as dist
import torch.multiprocessing as mp

from .answer import DecisionContext
from .checkpoint import restore, save
from .distributed_train import GradSync
from .evaluation_lora import attach
from .test_train import components
from .train import batch_step, checkpoint_language_layers, joint_optimizer, rank_shards, run_split


def quiet(towers):
    for module in towers.modules():
        if isinstance(module, torch.nn.Dropout):
            module.p = 0.0
    return towers


def examples(n, seed=7):
    generator = torch.Generator().manual_seed(seed)
    ctx = DecisionContext('w10', 0, 4, 0, 4)
    targets = ['<WAIT>', '<ANSWER> w11', '<ANSWER> w12 w13', '<WAIT>', '<ANSWER> w14']
    return [(torch.randn(5, 4, 32, generator=generator), torch.randn(1, 2, 4, 32, generator=generator),
             torch.ones(1, 2, dtype=torch.bool), ctx, targets[i % len(targets)]) for i in range(n)]


def fixtures(video):
    return (patch('event_retrieval.train.EventIndex', return_value=SimpleNamespace(eof=5, close=lambda: None)),
            patch('event_retrieval.train.index_source', return_value='fixture'))


def model(lora):
    torch.manual_seed(42)
    bb, towers, decoder = components()
    decoder.token_mean_ntp = True
    quiet(towers)
    if lora:
        attach(bb, decoder, dict(method='lora', rank=4, alpha=8, action_rows=True))
    adam = joint_optimizer(bb, towers, 1e-3, 1e-3, full_llm=not lora)
    # Plain SGD on the same groups: Adam would turn rounding-level gradient noise into full-size steps.
    opt = torch.optim.SGD([dict(params=g['params'], lr=0.5) for g in adam.param_groups])
    return bb, towers, decoder, opt


def trained(bb, towers):
    return [p.detach().clone() for m in (bb.model, towers) for p in m.parameters() if p.requires_grad]


# Rank 0 has five decisions (two updates of BS2 x GA1 plus a tail), rank 1 two (one update), so rank 1 joins
# the last two updates with empty gradients.
SHARDS = [[0, 1, 2, 3, 4], [5, 6]]
# The same microbatches accumulated in one process (padding inside a microbatch is part of the model input).
UPDATES = [[[0, 1], [5, 6]], [[2, 3]], [[4]]]


def sharded(rank, store, lora, out):
    dist.init_process_group('gloo', init_method=Path(store).as_uri(), rank=rank, world_size=2)
    try:
        prepared = examples(7)
        bb, towers, decoder, opt = model(lora)
        with tempfile.TemporaryDirectory() as tmp:
            video = Path(tmp) / 'video.mp4'
            video.touch()
            rows = [dict(video_id=f'v{k}', video_path=str(video), current_time=4, key=k) for k in SHARDS[rank]]
            seen = []
            sync = GradSync([p for g in opt.param_groups for p in g['params']], updates=3, total_rows=7)
            a, b = fixtures(video)
            with a, b, patch('event_retrieval.train.prepare_decision',
                             side_effect=lambda index, row, *x, **kw: prepared[row['key']]):
                metrics = {}
                loss = run_split(rows, Path(tmp), Path(tmp), towers, decoder, opt, batch_size=2,
                                 gradient_accumulation=1, metrics=metrics, sync=sync, presorted=True,
                                 on_update=lambda processed, sums, ces, updates: seen.append(updates))
        assert seen == [1, 2], seen
        if rank == 0:
            torch.save(dict(params=trained(bb, towers), loss=loss, metrics=metrics), out)
    finally:
        dist.destroy_process_group()


class ShardedTrainingTests(unittest.TestCase):
    def reference(self, lora):
        prepared = examples(7)
        bb, towers, decoder, opt = model(lora)
        sums = towers.visual_projection.weight.new_zeros(2)
        for update in UPDATES:
            start = sums[1].clone()
            for i, micro in enumerate(update):
                batch_step([prepared[k] for k in micro], towers, decoder, opt, loss_sums=sums,
                           accumulation_start=start, finish_update=i == len(update) - 1)
        return trained(bb, towers), (sums[0] / sums[1]).item()

    def check(self, lora):
        params, loss = self.reference(lora)
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / 'rank0.pt'
            # spawn: forking after the reference run's intra-op thread pool started can deadlock the children.
            mp.start_processes(sharded, args=(str(Path(tmp) / 'store'), lora, out), nprocs=2, join=True,
                               start_method='spawn')
            result = torch.load(out)
        self.assertAlmostEqual(result['loss'], loss, places=4)
        self.assertEqual(len(result['params']), len(params))
        for a, b in zip(result['params'], params, strict=True):
            torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)

    def test_sharded_updates_match_global_token_mean_full_finetune(self):
        self.check(lora=False)

    def test_sharded_updates_match_global_token_mean_lora(self):
        self.check(lora=True)

    def test_rank_shards_keep_videos_whole_and_balance(self):
        rows = [dict(video_id=f'v{v}', current_time=t, key=(v, t)) for v, n in enumerate([5, 1, 1, 3, 2, 2])
                for t in range(n)]
        for group in (0, 2):
            shards = rank_shards(rows, 3, True, 2, group)
            self.assertEqual(sorted(r['key'] for s in shards for r in s), sorted(r['key'] for r in rows))
            owners = {}
            for rank, shard in enumerate(shards):
                for r in shard:
                    self.assertEqual(owners.setdefault(r['video_id'], rank), rank)
            self.assertLessEqual(abs(len(shards[0]) - len(shards[1])), 5)
            self.assertEqual(shards, rank_shards(rows, 3, True, 2, group))

    def test_lora_starts_at_base_model_and_trains_only_adapters(self):
        torch.manual_seed(0)
        bb, towers, decoder = components()
        ids = torch.tensor([[3, 5, 6, 9]])
        with torch.no_grad():
            before = bb.model(input_ids=ids).logits
        attach(bb, decoder, dict(method='lora', rank=4, alpha=8, action_rows=True))
        with torch.no_grad():
            after = bb.model(input_ids=ids).logits
        torch.testing.assert_close(after, before)
        opt = joint_optimizer(bb, towers, 1e-3, 1e-3, full_llm=False)
        names = [n for n, p in bb.model.named_parameters() if p.requires_grad]
        self.assertTrue(names and all(n.endswith(('.a.weight', '.b.weight', '.delta')) for n in names), names)
        self.assertEqual(sum(len(g['params']) for g in opt.param_groups),
                         len(names) + sum(1 for p in towers.parameters() if p.requires_grad))

    def test_language_layer_checkpointing_gives_the_same_update(self):
        prepared = examples(4)
        results = []
        for recompute in (False, True):
            bb, towers, decoder, opt = model(lora=True)
            if recompute:
                self.assertGreater(checkpoint_language_layers(bb), 0)
            sums = towers.visual_projection.weight.new_zeros(2)
            batch_step(prepared, towers, decoder, opt, loss_sums=sums, accumulation_start=sums[1].clone(),
                       finish_update=True)
            results.append((trained(bb, towers), sums.clone()))
        torch.testing.assert_close(results[1][1], results[0][1])
        for a, b in zip(results[1][0], results[0][0], strict=True):
            torch.testing.assert_close(a, b)

    def test_lora_checkpoint_round_trip(self):
        bb, towers, decoder, opt = model(lora=True)
        with torch.no_grad():
            for p in bb.model.parameters():
                if p.requires_grad:
                    p.add_(0.01)
        config = dict(model=str(bb.model_path), raw_recent_frames=towers.raw_recent_frames,
                      language_adaptation=dict(method='lora', rank=4, alpha=8, action_rows=True))
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'epoch_0001.pt'
            save(path, towers, bb, opt, 1, config)
            state = torch.load(path, weights_only=True)
            self.assertEqual(state['version'], 2)
            self.assertNotIn('language', state)
            fresh, towers2, decoder2 = components()
            attach(fresh, decoder2, config['language_adaptation'])
            self.assertEqual(restore(path, towers2, fresh, config=config), 1)
        ours = {n: p for n, p in bb.model.named_parameters() if p.requires_grad}
        theirs = {n: p for n, p in fresh.model.named_parameters() if p.requires_grad}
        self.assertEqual(ours.keys(), theirs.keys())
        for name in ours:
            torch.testing.assert_close(ours[name], theirs[name], msg=name)
        for a, b in zip(towers.state_dict().values(), towers2.state_dict().values(), strict=True):
            torch.testing.assert_close(a, b)


if __name__ == '__main__':
    unittest.main()
