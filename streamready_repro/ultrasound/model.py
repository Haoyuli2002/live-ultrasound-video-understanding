"""
StreamReady on streaming ultrasound QA: joint training and online inference.

The StreamReady block is upstream's :class:`StreamReadyModule`, unchanged apart
from the logged ``vision_proj`` fix. This file only decides *which* seconds it
runs at and *what* each loss sees (REPRO_NOTES.md):

* One forward = one video and a set of its questions. The Visual Memory Tree
  does not depend on the question, so it is built once per video and shared;
  each question runs the two Q-Formers against it.
* Before ``query_time`` a question is not asked: frames only enter memory.
* Answer loss (upstream ``_reasoning_loss``): one second per question
  (``Item.ans_step``), through the frozen LLM.
* Readiness loss (wait items only): logits at every second of
  ``[query_time, end_step]``; pairwise ``-log sigmoid(R+ - R-)`` over all n x n
  positive/negative pairs, plus ``lambda_reg`` x mean |delta sigmoid(R)| over
  those seconds. Labels are either the real time labels (``Item.pos_steps`` /
  ``neg_steps``) or upstream-style pseudo labels (the n seconds whose ``z_l``
  best / worst matches a M_V2 centroid). Gradient isolated to ``<RDY>`` + head
  with upstream's surrogate (joint training).
* At seconds where a question only needs a readiness logit, the short branch
  runs without a graph (``z_s`` is an input to the long branch, and the readiness
  gradient may only reach ``<RDY>`` and the head), and the long branch keeps its
  graph for the ``<RDY>`` path. Loss values are unchanged by this.
"""

import contextlib
import logging
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from lavis.models.streamready.fusion import set_long_term_fusion_queries
from lavis.models.streamready.module import StreamReadyModule
from lavis.models.streamready.retrieval import coarse_to_fine_retrieve
from lavis.processors.blip_processors import BlipQuestionProcessor

from ultrasound.data import Item


@contextlib.contextmanager
def _expanded_memory(memory, b: int):
    """Temporarily view a batch-1 memory tree as batch ``b`` (no copy)."""
    names = ("prototypes", "proto_mask", "centroids", "centroid_mask", "cent_proto")
    saved = {n: getattr(memory, n) for n in names}
    try:
        for n, v in saved.items():
            if v is not None:
                setattr(memory, n, v.expand(b, *v.shape[1:]))
        yield
    finally:
        for n, v in saved.items():
            setattr(memory, n, v)


def pairwise_readiness_loss(logits: torch.Tensor, pos_idx, neg_idx, lambda_reg: float):
    """All-pairs ``-log sigmoid(R+ - R-)`` plus temporal L1 smoothing.

    ``logits`` is the readiness logit at consecutive seconds of one question.
    """
    pos = logits[pos_idx]
    neg = logits[neg_idx]
    l_ctr = F.logsigmoid(pos[:, None] - neg[None, :]).mean().neg()
    if logits.numel() > 1:
        r = torch.sigmoid(logits)
        l_reg = (r[1:] - r[:-1]).abs().mean()
    else:
        l_reg = logits.sum() * 0.0
    return l_ctr + lambda_reg * l_reg


class UltrasoundStreamReady(nn.Module):
    def __init__(
        self,
        backbone,
        vision_width: int,
        llm_width: int,
        label_mode: str = "real",
        lambda_reg: float = 0.1,
        readiness_loss_weight: float = 1.0,
        max_txt_len: int = 128,
        max_output_txt_len: int = 256,
        gradient_checkpointing: bool = False,
        **module_kwargs,
    ):
        super().__init__()
        if label_mode not in ("real", "pseudo"):
            raise ValueError(f"label_mode must be real or pseudo, got {label_mode!r}")
        self.backbone = backbone
        self.label_mode = label_mode
        self.lambda_reg = lambda_reg
        self.readiness_loss_weight = readiness_loss_weight
        self.max_txt_len = max_txt_len
        self.max_output_txt_len = max_output_txt_len
        self.text_processor = BlipQuestionProcessor(max_words=50)
        kw = dict(use_contextual_memory=False, use_readiness=True)
        kw.update(module_kwargs)
        self.core = StreamReadyModule(
            vision_width=vision_width, output_width=llm_width,
            max_txt_len=max_txt_len, gradient_checkpointing=gradient_checkpointing, **kw,
        )

    # ------------------------------------------------------------ parameters
    def trainable_state_dict(self) -> Dict[str, torch.Tensor]:
        return {k: v for k, v in self.core.state_dict().items()}

    def load_qformer_init(self, path: str) -> dict:
        """InstructBLIP checkpoint -> both Q-Former branches (upstream
        ``_expand_state_dict_for_dual_branch`` + ``_drop_size_mismatched_keys``)."""
        ckpt = torch.load(path, map_location="cpu")
        sd = ckpt["model"] if "model" in ckpt else ckpt
        new = {}
        for key, value in sd.items():
            if key.startswith("Qformer."):
                tail = key[len("Qformer."):]
                for pre in ("short_qformer.", "long_qformer."):
                    new[pre + tail] = value.clone()
            elif key == "query_tokens":
                new["short_query_tokens"] = value.clone()
                new["long_query_tokens"] = value.clone()
        own = self.core.state_dict()
        dropped = [k for k, v in new.items() if k in own and own[k].shape != v.shape]
        for k in dropped:
            new.pop(k)
        msg = self.core.load_state_dict(new, strict=False)
        unexpected = list(msg.unexpected_keys)
        loaded = [k for k in new if k in own]
        logging.info("Q-Former init from %s: %d tensors loaded, %d shape-mismatched dropped "
                     "(%s), %d unexpected", path, len(loaded), len(dropped), dropped, len(unexpected))
        return {"loaded": len(loaded), "dropped": dropped, "unexpected": unexpected,
                "missing": list(msg.missing_keys)}

    # ------------------------------------------------------------ reasoning
    def _questions(self, items: List[Item]) -> List[str]:
        return [self.text_processor(it.question) for it in items]

    def _reason(self, short_mem, q_toks, q_proto, q_cent, short_grad: bool):
        """Upstream ``_reason_once`` for ``b`` questions sharing one memory.

        Identical maths (Eq. 3, Eqs. 4-5, Eq. 6, ``<RDY>`` head); the only
        differences are the batch-1 memory viewed as batch ``b`` and an optional
        graph-free short branch.
        """
        core = self.core
        b = q_proto.shape[0]
        short_mem = short_mem.expand(b, *short_mem.shape[1:])
        if core.long_term_fusion_mode == "per_layer_matched":
            raise NotImplementedError("only per_layer / post fusion are used here")
        with torch.set_grad_enabled(short_grad and torch.is_grad_enabled()):
            z_s = core._run_branch(core.short_qformer, core.short_query_tokens, short_mem, None, q_toks)
        if core.memory.has_long_term():
            with _expanded_memory(core.memory, b):
                slots, slot_mask = coarse_to_fine_retrieve(
                    q_proto, q_cent,
                    core.memory.prototypes, core.memory.proto_mask,
                    core.memory.centroids, core.memory.centroid_mask,
                    core.memory.cent_proto,
                    core.topk_prototypes, core.topk_centroids,
                )
        else:
            slots, slot_mask = short_mem, None
        extra = core.rdy_token.expand(b, -1, -1).to(z_s.dtype)
        if core.post_fusion is None:
            set_long_term_fusion_queries(core.long_qformer.bert, z_s)
        try:
            out = core._run_branch(core.long_qformer, core.long_query_tokens, slots, slot_mask,
                                   q_toks, extra_query=extra)
        finally:
            if core.post_fusion is None:
                set_long_term_fusion_queries(core.long_qformer.bert, None)
        z_l = out[:, : core.num_query_token, :]
        rdy = core.readiness_head(out[:, core.num_query_token, :])
        if core.post_fusion is not None:
            z_l = core.post_fusion(z_l, z_s)
        return z_l, rdy

    def _project(self, feats: torch.Tensor) -> torch.Tensor:
        """Cached ``[T, N, C_v]`` features -> ``[1, T, N, C_q]`` on the module."""
        f = feats.unsqueeze(0).to(self.core._param_dtype())
        return self.core.vision_proj(f) if self.core.vision_proj is not None else f

    def _sub_toks(self, q_toks, idx: List[int]):
        sub = {k: v[idx] for k, v in q_toks.items()}
        # trim shared padding so sub-batches stay short
        keep = int(sub["attention_mask"].sum(1).max())
        return type(q_toks)({k: v[:, :keep] for k, v in sub.items()})

    def _stream(self, feats, items: List[Item], last_steps: List[int], want_z: str,
                record: Optional[List[set]] = None):
        """Walk the video once for ``items``.

        ``last_steps[i]``: last second item ``i`` runs at. ``want_z``: ``"ans"``
        keeps the graph-carrying ``z_l`` at each item's ``ans_step`` (training);
        ``"record"`` stores detached ``z_l`` at the seconds in ``record[i]``
        (inference). Returns per-item readiness logits (list over seconds from
        ``query_time``), z_l at the answer step, recorded z_l, the detached
        pooled ``z_l`` per second (pseudo labels) and the centroid snapshot at
        each item's last step.
        """
        core = self.core
        device = feats.device
        f = self._project(feats)
        q_toks = core.tokenize_question(self._questions(items), device)
        q_vec = core._question_vector(q_toks, len(items), device)
        q_proto, q_cent = core.query_proj(q_vec)
        core.memory.reset()

        n = len(items)
        rdy = [[] for _ in range(n)]
        zseq = [[] for _ in range(n)]
        z_ans = [None] * n
        z_rec = [dict() for _ in range(n)]
        snap = [None] * n
        end = max(last_steps)
        for step in range(end + 1):
            core.memory.update(f[:, step])
            active = [i for i, it in enumerate(items) if it.query_time <= step <= last_steps[i]]
            if not active:
                continue
            short_mem = core._short_term_live(f, step)
            full = [i for i in active if want_z == "ans" and step == items[i].ans_step]
            light = [i for i in active if i not in full]
            for group, short_grad in ((full, True), (light, False)):
                if not group:
                    continue
                z_l, r = self._reason(short_mem, self._sub_toks(q_toks, group),
                                      q_proto[group], q_cent[group], short_grad)
                for j, i in enumerate(group):
                    rdy[i].append(r[j])
                    zseq[i].append(z_l[j].detach().mean(0))
                    if want_z == "ans" and step == items[i].ans_step:
                        z_ans[i] = z_l[j]
                    if want_z == "record" and record is not None and step in record[i]:
                        z_rec[i][step] = z_l[j].detach()
            for i in active:
                if step == last_steps[i] and core.memory.centroids is not None:
                    snap[i] = (core.memory.centroids.detach().clone(),
                               core.memory.centroid_mask.clone())
        return {"rdy": [torch.stack(x) if x else None for x in rdy], "z_ans": z_ans,
                "z_rec": z_rec, "zseq": [torch.stack(x) if x else None for x in zseq], "snap": snap}

    # ------------------------------------------------------------ losses
    def _reasoning_loss(self, prefix: torch.Tensor, questions: List[str], answers: List[str]):
        """Upstream ``StreamReady._reasoning_loss`` (frozen-decoder cross-entropy)."""
        tok = self.backbone.tokenizer
        device = prefix.device
        atts_prefix = torch.ones(prefix.shape[:-1], dtype=torch.long, device=device)
        tok.padding_side = "right"
        tok.truncation_side = "left"
        text_tokens = tok(questions, return_tensors="pt", padding="longest", truncation=True,
                          max_length=self.max_txt_len).to(device)
        tok.truncation_side = "right"
        out_tokens = tok([a + tok.eos_token for a in answers], return_tensors="pt", padding="longest",
                         truncation=True, max_length=self.max_output_txt_len).to(device)
        ids, atts, in_len = [], [], []
        for i in range(text_tokens.input_ids.size(0)):
            n_in = int(text_tokens.attention_mask[i].sum())
            in_len.append(n_in)
            # upstream drops output_ids[0] (BOS for LLaMA-style tokenizers); Qwen
            # adds no BOS, so the whole answer is kept.
            ids.append(torch.cat([text_tokens.input_ids[i][:n_in], out_tokens.input_ids[i],
                                  text_tokens.input_ids[i][n_in:]]))
            atts.append(torch.cat([text_tokens.attention_mask[i][:n_in], out_tokens.attention_mask[i],
                                   text_tokens.attention_mask[i][n_in:]]))
        ids, atts = torch.stack(ids), torch.stack(atts)
        targets = ids.masked_fill(atts == 0, -100)
        for i, n_in in enumerate(in_len):
            targets[i, :n_in] = -100
        targets = torch.cat([torch.full(atts_prefix.shape, -100, dtype=torch.long, device=device),
                             targets], dim=1)
        embeds = self.backbone.embed_tokens(ids)
        inputs = torch.cat([prefix.to(embeds.dtype), embeds], dim=1)
        mask = torch.cat([atts_prefix, atts], dim=1)
        _, loss = self.backbone.lm_forward(inputs_embeds=inputs, attention_mask=mask, labels=targets)
        return loss

    def _labels(self, i: int, item: Item, out) -> Optional[tuple]:
        """Positive / negative indices into the item's readiness sequence."""
        qt = item.query_time
        if self.label_mode == "real":
            return [s - qt for s in item.pos_steps], [s - qt for s in item.neg_steps]
        n = len(item.pos_steps)
        zseq, snap = out["zseq"][i], out["snap"][i]
        if snap is None or n < 1:
            return None
        cents, cmask = snap
        with torch.autocast(device_type=zseq.device.type, enabled=False):
            z = self.core.query_proj.w_cent(zseq.float())               # [S, C_v]
            pooled = F.normalize(cents[0].mean(dim=1).float(), dim=-1)  # [J, C_v]
            sim = F.normalize(z, dim=-1) @ pooled.T                      # [S, J]
            sim = sim.masked_fill(~cmask[0][None, :], float("-inf")).max(dim=1).values
            sim = torch.nan_to_num(sim, neginf=0.0)
        order = torch.argsort(sim, descending=True).tolist()
        pos, neg = order[:n], order[-n:]
        if set(pos) & set(neg):  # fewer than 2n seconds in the stream
            return None
        return pos, neg

    def forward(self, feats: torch.Tensor, items: List[Item]) -> Dict[str, torch.Tensor]:
        """Joint loss for a set of questions from one video (items pre-sampled)."""
        out = self._stream(feats, items, [it.end_step for it in items], want_z="ans")
        prefix = self.core.output_proj(torch.stack(out["z_ans"]))
        ce = self._reasoning_loss(prefix, self._questions(items), [it.answer for it in items])

        terms, n_pairs = [], 0
        for i, it in enumerate(items):
            if it.kind != "wait" or out["rdy"][i] is None:
                continue
            lab = self._labels(i, it, out)
            if lab is None:
                continue
            pos, neg = lab
            terms.append(pairwise_readiness_loss(out["rdy"][i], pos, neg, self.lambda_reg))
            n_pairs += len(pos) * len(neg)
        losses = {"ce": ce.detach(), "n_pairs": torch.tensor(n_pairs)}
        total = ce
        if terms:
            l_rdy = self.readiness_loss_weight * torch.stack(terms).mean()
            if torch.is_grad_enabled() and l_rdy.requires_grad:
                params = [p for p in self.core.readiness_parameters() if p.requires_grad]
                grads = torch.autograd.grad(l_rdy, params, retain_graph=True, allow_unused=True)
                sur = sum((g.detach() * p).sum() for g, p in zip(grads, params) if g is not None)
                total = total + (sur - sur.detach() + l_rdy.detach() if torch.is_tensor(sur) else l_rdy.detach())
            else:  # validation: value only
                total = total + l_rdy
            losses["rdy"] = l_rdy.detach()
        losses["loss"] = total
        return losses

    # ------------------------------------------------------------ inference
    @torch.no_grad()
    def stream_eval(self, feats: torch.Tensor, items: List[Item], cutoff_pad: int = 10,
                    record_z: bool = True):
        """Readiness curves and recorded ``z_l`` for online answering.

        Reactive items: ``z_l`` at ``query_time``. Wait items: readiness logits
        and ``z_l`` at every second from ``query_time`` to
        ``answer_window_end + cutoff_pad`` (or the stream end).
        """
        last = feats.shape[0] - 1
        last_steps, rec = [], []
        for it in items:
            if it.kind == "reactive":
                ls = min(it.query_time, last)
            else:
                ls = min(it.answer_window[1] + cutoff_pad, last)
            last_steps.append(ls)
            rec.append(set(range(it.query_time, ls + 1)) if record_z else set())
        out = self._stream(feats, items, last_steps, want_z="record", record=rec)
        res = []
        for i, it in enumerate(items):
            r = out["rdy"][i]
            res.append({"qa_id": it.qa_id, "first_step": it.query_time, "last_step": last_steps[i],
                        "rdy": r.float().cpu() if r is not None else None,
                        "z": out["z_rec"][i]})
        return res

    @torch.no_grad()
    def answer(self, z_l: torch.Tensor, questions: List[str], max_new_tokens: int = 128) -> List[str]:
        """Upstream ``_decode``: prefix embeddings + question -> greedy answer."""
        # One question at a time: upstream batches with left padding, which puts
        # pad tokens between the prefix and the question. Same inputs otherwise.
        tok = self.backbone.tokenizer
        prefix_all = self.core.output_proj(z_l.to(self.core._param_dtype()))
        device = prefix_all.device
        answers = []
        for i, q in enumerate(questions):
            t = tok([self.text_processor(q)], return_tensors="pt").to(device)
            emb = self.backbone.embed_tokens(t.input_ids)
            prefix = prefix_all[i:i + 1]
            inputs = torch.cat([prefix.to(emb.dtype), emb], dim=1)
            mask = torch.ones(inputs.shape[:-1], dtype=torch.long, device=device)
            gen = self.backbone.lm_generate(inputs_embeds=inputs, attention_mask=mask, do_sample=False,
                                            max_new_tokens=max_new_tokens,
                                            eos_token_id=tok.eos_token_id, pad_token_id=tok.pad_token_id)
            answers.append(tok.decode(gen[0], skip_special_tokens=True).strip())
        return answers
