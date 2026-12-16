"""
Transformers 4.x / 5.x compatibility for the vendored BERT Q-Former.

Upstream StreamReady pins transformers 4.45.2. Qwen3.5 needs transformers 5,
which moved or removed a few helpers the Q-Former imports from
``transformers.modeling_utils`` and dropped ``PreTrainedModel.get_head_mask``.
The definitions below are taken from transformers 4.45 so behaviour is unchanged;
the library versions are used whenever they still exist.
"""
from typing import List, Set, Tuple

import torch
from torch import nn

try:  # transformers >= 4.27 keeps these in pytorch_utils
    from transformers.pytorch_utils import apply_chunking_to_forward  # noqa: F401
except ImportError:  # pragma: no cover - older releases
    from transformers.modeling_utils import apply_chunking_to_forward  # noqa: F401

try:
    from transformers.pytorch_utils import prune_linear_layer  # noqa: F401
except ImportError:  # pragma: no cover
    from transformers.modeling_utils import prune_linear_layer  # noqa: F401

try:
    from transformers.pytorch_utils import find_pruneable_heads_and_indices  # noqa: F401
except ImportError:
    def find_pruneable_heads_and_indices(
        heads: List[int], n_heads: int, head_size: int, already_pruned_heads: Set[int]
    ) -> Tuple[Set[int], torch.LongTensor]:
        """Copied from transformers 4.45 ``pytorch_utils``."""
        mask = torch.ones(n_heads, head_size)
        heads = set(heads) - already_pruned_heads
        for head in heads:
            head = head - sum(1 if h < head else 0 for h in already_pruned_heads)
            mask[head] = 0
        mask = mask.view(-1).contiguous().eq(1)
        index: torch.LongTensor = torch.arange(len(mask))[mask].long()
        return heads, index


class HeadMaskMixin:
    """``get_head_mask`` as it was in transformers 4.45 ``ModuleUtilsMixin``."""

    def get_head_mask(self, head_mask, num_hidden_layers: int, is_attention_chunked: bool = False):
        if head_mask is not None:
            head_mask = self._convert_head_mask_to_5d(head_mask, num_hidden_layers)
            if is_attention_chunked is True:
                head_mask = head_mask.unsqueeze(-1)
        else:
            head_mask = [None] * num_hidden_layers
        return head_mask

    def _convert_head_mask_to_5d(self, head_mask, num_hidden_layers):
        if head_mask.dim() == 1:
            head_mask = head_mask.unsqueeze(0).unsqueeze(0).unsqueeze(-1).unsqueeze(-1)
            head_mask = head_mask.expand(num_hidden_layers, -1, -1, -1, -1)
        elif head_mask.dim() == 2:
            head_mask = head_mask.unsqueeze(1).unsqueeze(-1).unsqueeze(-1)
        assert head_mask.dim() == 5, f"head_mask.dim != 5, instead {head_mask.dim()}"
        head_mask = head_mask.to(dtype=self.dtype)
        return head_mask
