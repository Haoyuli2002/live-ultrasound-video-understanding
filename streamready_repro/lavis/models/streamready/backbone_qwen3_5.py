"""
Qwen3.5 backbone -- the frozen host for the ultrasound reproduction.

Same contract as :class:`Qwen2VLBackbone` in ``backbone.py``: a frozen vision tower
whose per-frame tokens feed :class:`StreamReadyModule`, and a frozen language
model that answers from the module's prefix embeddings. Nothing here is trained.

Differences from the Qwen2-VL backbone, all forced by the host model:

* Frames go through Qwen3.5's own image processor (``Qwen2VLImageProcessorFast``),
  which packs patches in the order the tower expects and applies Qwen3.5's
  normalisation (mean = std = 0.5). Frames are resized to a square
  ``image_size`` first, like upstream's ``ResizeVideo((s, s))``; 256 is the
  smallest size the Qwen3.5 image processor accepts (65,536 pixels).
* One frame is one image: the processor repeats it to fill the temporal patch,
  as upstream ``pack_frames`` does for Qwen2-VL.
* The per-frame features are the tower's merged output (``pooler_output`` of
  ``get_image_features``), width ``vision_config.out_hidden_size`` (2560 for
  Qwen3.5-4B), i.e. the same tokens Qwen3.5 itself places in the LLM sequence.
  At 256 x 256 that is 8 x 8 = 64 tokens per frame.
"""

import logging
from typing import List, Optional, Tuple

import torch
import torch.nn as nn


class Qwen35Backbone(nn.Module):
    def __init__(
        self,
        model_path: str,
        torch_dtype: torch.dtype = torch.bfloat16,
        attn_implementation: str = "sdpa",
        load_vision: bool = True,
        image_size: int = 256,
    ):
        super().__init__()
        from transformers import AutoProcessor, AutoTokenizer
        from transformers import Qwen3_5ForConditionalGeneration

        self.model_path = model_path
        self.image_size = int(image_size)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(
            model_path, torch_dtype=torch_dtype, attn_implementation=attn_implementation
        )
        model.eval()
        for p in model.parameters():
            p.requires_grad = False
        self._vision_cfg = model.config.vision_config
        self._text_cfg = getattr(model.config, "text_config", model.config)
        if not load_vision:
            # Training reads cached features, so the tower is dead weight there.
            model.model.visual = None
        self.model = model
        self.tokenizer = AutoTokenizer.from_pretrained(model_path, use_fast=True)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        self.image_processor = (
            AutoProcessor.from_pretrained(model_path).image_processor if load_vision else None
        )
        logging.info(
            "Qwen3.5 backbone %s: vision out width %d, LLM width %d, frozen",
            model_path, self.vision_width, self.llm_width,
        )

    def train(self, mode: bool = True):
        # Frozen host: dropout and friends stay off whatever the wrapper does.
        super().train(False)
        return self

    # ------------------------------------------------------------------ widths
    @property
    def vision_width(self) -> int:
        return int(self._vision_cfg.out_hidden_size)

    @property
    def llm_width(self) -> int:
        return int(self._text_cfg.hidden_size)

    def tokens_per_frame(self, image_size: Optional[int] = None) -> int:
        s = image_size or self.image_size
        unit = self._vision_cfg.patch_size * self._vision_cfg.spatial_merge_size
        if s % unit:
            raise ValueError(f"image_size {s} must be a multiple of {unit}")
        return (s // unit) ** 2

    # ------------------------------------------------------------------ vision
    @torch.no_grad()
    def encode_images(self, images: List) -> torch.Tensor:
        """List of PIL images -> ``[N, tokens_per_frame, vision_width]``.

        Images are resized to ``image_size`` x ``image_size`` here (square,
        aspect ratio not kept, as upstream), then handed to the official
        processor with resizing off so the grid is exactly ``image_size / 32``.
        """
        if self.model.model.visual is None:
            raise RuntimeError("backbone was built with load_vision=False")
        s = self.image_size
        from PIL import Image

        imgs = [im.convert("RGB").resize((s, s), Image.BICUBIC) for im in images]
        inputs = self.image_processor(images=imgs, do_resize=False, return_tensors="pt")
        dev = next(self.model.model.visual.parameters()).device
        out = self.model.model.get_image_features(
            inputs["pixel_values"].to(dev), image_grid_thw=inputs["image_grid_thw"].to(dev)
        )
        feats = torch.stack(list(out.pooler_output), dim=0)
        expected = self.tokens_per_frame()
        if feats.shape[1] != expected:
            raise RuntimeError(f"got {feats.shape[1]} tokens per frame, expected {expected}")
        return feats

    # ---------------------------------------------------------------- language
    def embed_tokens(self, input_ids: torch.Tensor) -> torch.Tensor:
        return self.model.get_input_embeddings()(input_ids)

    def lm_forward(
        self,
        inputs_embeds: torch.Tensor,
        attention_mask: torch.Tensor,
        labels: Optional[torch.Tensor] = None,
    ) -> Tuple[torch.Tensor, Optional[torch.Tensor]]:
        dtype = self.model.get_input_embeddings().weight.dtype
        out = self.model(
            inputs_embeds=inputs_embeds.to(dtype),
            attention_mask=attention_mask,
            labels=labels,
            use_cache=False,
        )
        return out.logits, out.loss

    @torch.no_grad()
    def lm_generate(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor, **kwargs):
        """Greedy generation from embeddings; returns only the new token ids."""
        dtype = self.model.get_input_embeddings().weight.dtype
        return self.model.generate(
            inputs_embeds=inputs_embeds.to(dtype), attention_mask=attention_mask, **kwargs
        )
