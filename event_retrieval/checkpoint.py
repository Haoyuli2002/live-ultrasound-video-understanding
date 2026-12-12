"""Joint training checkpoint, written atomically within the run directory."""
import os
from pathlib import Path

import torch

from .actions import ACTIONS


def token_ids(backbone):
    return {s: backbone.tokenizer.convert_tokens_to_ids(s) for s in ACTIONS}


def save(path, towers, backbone, optimizer, epoch, config, mid=None):
    if config.get("raw_recent_frames", 0) != towers.raw_recent_frames:
        raise ValueError("Checkpoint configuration must record the recent frame layout")
    language = backbone.model.model.language_model
    head = backbone.model.get_output_embeddings()
    tied = head.weight.data_ptr() == backbone.model.get_input_embeddings().weight.data_ptr()
    state = dict(version=1, config=config, epoch=epoch, actions=token_ids(backbone),
                 towers=towers.state_dict(), optimizer=optimizer.state_dict(),
                 cpu_rng=torch.get_rng_state(),
                 gpu_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])
    if config.get("language_adaptation"):
        # LoRA: the frozen language model is the original snapshot; keep only the trained adapter tensors.
        state.update(version=2, language_adapters={name: p.detach() for name, p in backbone.model.named_parameters()
                                                   if p.requires_grad})
    else:
        state.update(language=language.state_dict(), head=None if tied else head.state_dict())
    if mid is not None:
        # Mid-epoch position: samples consumed and running loss sums of the unfinished epoch.
        state['mid'] = mid
    tmp = path.with_suffix('.tmp')
    try:
        torch.save(state, tmp)
        os.replace(tmp, path)
    finally:
        tmp.unlink(missing_ok=True)


def retain_epoch(run, epoch):
    """Archive a legacy regular latest.pt on resume without copying its tensors."""
    latest = run / 'latest.pt'
    archive = run / f'epoch_{epoch:04d}.pt'
    if latest.is_file() and not latest.is_symlink() and not archive.exists():
        os.link(latest, archive)


def save_epoch(run, towers, backbone, optimizer, epoch, config):
    """Keep each epoch immutable and atomically advance a lightweight latest link."""
    archive = run / f'epoch_{epoch:04d}.pt'
    if archive.exists() or archive.is_symlink():
        raise FileExistsError(f'Refusing to overwrite retained checkpoint: {archive}')
    save(archive, towers, backbone, optimizer, epoch, config)
    latest = run / 'latest.pt'
    temporary = run / '.latest.pt.link.tmp'
    try:
        temporary.symlink_to(archive.name)
        os.replace(temporary, latest)
    finally:
        temporary.unlink(missing_ok=True)
    return archive


def mid_position(path):
    """Epoch and in-epoch position stored by a mid-epoch save, without loading the tensors."""
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    return state['epoch'], state['mid']


def restore(path, towers, backbone, optimizer=None, config=None):
    state = torch.load(path, map_location='cpu', weights_only=True, mmap=True)
    if (state['version'] not in (1, 2) or state['actions'] != token_ids(backbone)
            or Path(state['config']['model']).resolve() != Path(backbone.model_path).resolve()):
        raise ValueError("Checkpoint model or action vocabulary mismatch")
    if config is not None and config != state['config']:
        raise ValueError("Training configuration changed since the checkpoint")
    towers.set_raw_recent_frames(state['config'].get('raw_recent_frames', 0), state['config'].get('recent_window'))
    towers.load_state_dict(state['towers'])
    if state['version'] == 2:
        params = {k: p for k, p in backbone.model.named_parameters() if p.requires_grad}
        adapters = state['language_adapters']
        if params.keys() != adapters.keys():
            raise ValueError('Checkpoint adapter layout mismatch')
        with torch.no_grad():
            for name, p in params.items():
                value = adapters[name]
                if p.shape != value.shape or p.dtype != value.dtype:
                    raise ValueError(f'Checkpoint adapter mismatch for {name}')
                p.copy_(value)
    else:
        backbone.model.model.language_model.load_state_dict(state['language'])
        head = backbone.model.get_output_embeddings()
        if state['head'] is None:
            if head.weight.data_ptr() != backbone.model.get_input_embeddings().weight.data_ptr():
                raise ValueError("Checkpoint requires tied language embeddings")
        else:
            head.load_state_dict(state['head'])
    if optimizer is not None:
        optimizer.load_state_dict(state['optimizer'])
        torch.set_rng_state(state['cpu_rng'])
        if state['gpu_rng']:
            torch.cuda.set_rng_state_all(state['gpu_rng'])
    return state['epoch']
