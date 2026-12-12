"""LoRA adapters on the Qwen3.5 language model plus WAIT/ANSWER embedding rows.

Used by training (`--lora-rank`, fresh zero-initialised B so the start equals the base model) and by
evaluation, which recreates the same modules before restore() loads the adapter tensors."""
import torch
from torch import nn
from torch.nn import functional as F


class LowRank(nn.Module):
    def __init__(self, base, rank, alpha):
        super().__init__()
        self.base = base
        self.scale = alpha / rank
        self.a = nn.Linear(base.in_features, rank, bias=False, device=base.weight.device)
        self.b = nn.Linear(rank, base.out_features, bias=False, device=base.weight.device)
        nn.init.zeros_(self.b.weight)

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        out = self.base(x)
        return out + (self.scale * self.b(self.a(x.to(self.a.weight.dtype)))).to(out.dtype)


class ActionRows(nn.Module):
    def __init__(self, base, ids, output):
        super().__init__()
        self.base = base
        self.output = output
        self.register_buffer('ids', torch.tensor(ids, device=base.weight.device))
        self.delta = nn.Parameter(torch.zeros(len(ids), base.weight.shape[-1], device=base.weight.device))

    @property
    def weight(self):
        return self.base.weight

    def forward(self, x):
        out = self.base(x)
        if self.output:
            extra = F.linear(x.to(self.delta.dtype), self.delta)
            return out.index_add(-1, self.ids, extra.to(out.dtype))
        active = x.unsqueeze(-1).eq(self.ids)
        return out + (active.to(out.dtype) @ self.delta.to(out.dtype)).to(out.dtype)


def attach(bb, decoder, config):
    rank, alpha = config['rank'], config['alpha']
    if config['method'] != 'lora' or rank <= 0 or not config['action_rows']:
        raise ValueError('Unsupported Qwen adapter configuration')
    model = bb.model.requires_grad_(False)
    lm = model.model.language_model
    suffixes = {'gate_proj','up_proj','down_proj','q_proj','k_proj','v_proj','o_proj','in_proj_qkv','in_proj_z','out_proj'}
    for path, layer in list(lm.named_modules()):
        if isinstance(layer, nn.Linear) and path.rsplit('.',1)[-1] in suffixes:
            lm.set_submodule(path, LowRank(layer, rank, alpha))
    ids = [decoder.format.tags[k][0] for k in ('WAIT','ANSWER')]
    assert len(set(ids)) == 2 and all(len(x)==1 for x in decoder.format.tags.values())
    ins = ActionRows(model.get_input_embeddings(), ids, False)
    outs = ActionRows(model.get_output_embeddings(), ids, True)
    model.set_input_embeddings(ins)
    model.set_output_embeddings(outs)
