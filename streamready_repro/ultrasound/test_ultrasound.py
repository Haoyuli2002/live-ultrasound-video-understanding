"""CPU checks for the ultrasound StreamReady wrapper (python -m unittest ultrasound.test_ultrasound).

Uses the real BERT-base Q-Formers with a small memory and a tiny fake LLM, so it
needs the bert-base-uncased and Qwen3.5 tokenizer files in the HF cache.
"""
import os
import random
import unittest

os.environ.setdefault("TRANSFORMERS_NO_TF", "1")
os.environ.setdefault("HF_HUB_OFFLINE", "1")

import torch
import torch.nn as nn
import torch.nn.functional as F

from ultrasound.data import Item, readiness_n, sample_steps
from ultrasound.model import UltrasoundStreamReady, pairwise_readiness_loss

QWEN = os.environ.get("QWEN35_PATH", "Qwen/Qwen3.5-4B")


class FakeBackbone(nn.Module):
    """Frozen stand-in for Qwen3.5: embedding + linear head, HF-style shifted CE."""

    def __init__(self, width=64):
        super().__init__()
        from transformers import AutoTokenizer
        self.tokenizer = AutoTokenizer.from_pretrained(QWEN)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        v = len(self.tokenizer)
        self.emb = nn.Embedding(v, width)
        self.head = nn.Linear(width, v)
        for p in self.parameters():
            p.requires_grad = False

    def embed_tokens(self, ids):
        return self.emb(ids)

    def lm_forward(self, inputs_embeds, attention_mask, labels=None):
        logits = self.head(inputs_embeds.float())
        loss = None
        if labels is not None:
            loss = F.cross_entropy(logits[:, :-1].reshape(-1, logits.shape[-1]),
                                   labels[:, 1:].reshape(-1), ignore_index=-100)
        return logits, loss


def make_model(label_mode="real"):
    torch.manual_seed(0)
    return UltrasoundStreamReady(
        FakeBackbone(), vision_width=32, llm_width=64, label_mode=label_mode,
        frame_capacity=4, num_centroids=6, num_prototypes=2, topk_prototypes=2, topk_centroids=3,
    )


def items_for(T=16):
    a = Item("v/Q01", "v", "observation", "reactive", "What is on the screen?", "A bright line.",
             query_time=5, t0=5, answer_window=[5, 8])
    b = Item("v/Q02", "v", "proactive", "wait", "Tell me where the vessel is once it appears.",
             "On the left.", query_time=4, t0=10, answer_window=[10, 15])
    c = Item("v/Q03", "v", "notification", "wait", "Tell me when the needle appears.",
             "The needle is in view.", query_time=8, t0=10, answer_window=[10, 13])
    rng = random.Random(0)
    return [sample_steps(it, 4, rng, T - 1) for it in (a, b, c)]


class TestSampling(unittest.TestCase):
    def test_balanced_k4(self):
        rng = random.Random(1)
        it = Item("x", "v", "proactive", "wait", "q", "a", query_time=20, t0=30, answer_window=[30, 40])
        for _ in range(50):
            sample_steps(it, 4, rng, 100)
            self.assertEqual(len(it.neg_steps), 4)
            self.assertIn(20, it.neg_steps)
            self.assertTrue(all(20 <= s < 30 for s in it.neg_steps))
            self.assertEqual(len(set(it.neg_steps)), 4)
            self.assertEqual(it.pos_steps, [30, 31, 32, 33])
            self.assertIn(it.ans_step, it.pos_steps)
            self.assertEqual(it.end_step, 33)

    def test_short_wait_and_short_window(self):
        rng = random.Random(2)
        it = Item("x", "v", "notification", "wait", "q", "a", query_time=8, t0=10, answer_window=[10, 13])
        sample_steps(it, 4, rng, 100)
        self.assertEqual(it.neg_steps, [8, 9])
        self.assertEqual(it.pos_steps, [10, 11])
        it = Item("y", "v", "notification", "wait", "q", "a", query_time=0, t0=10, answer_window=[10, 11])
        self.assertEqual(readiness_n(it, 4), 2)
        it = Item("z", "v", "notification", "wait", "q", "a", query_time=9, t0=10, answer_window=[10, 13])
        sample_steps(it, 4, rng, 100)
        self.assertEqual((it.neg_steps, it.pos_steps, it.ans_step, it.end_step), ([9], [10], 10, 10))


class TestLoss(unittest.TestCase):
    def test_pairwise_value(self):
        logits = torch.tensor([0.0, 0.0, 1.0, 1.0])
        got = pairwise_readiness_loss(logits, [2, 3], [0, 1], 0.1)
        s = torch.sigmoid(torch.tensor(1.0)) - 0.5
        want = -F.logsigmoid(torch.tensor(1.0)) + 0.1 * s / 3
        self.assertAlmostEqual(got.item(), want.item(), places=6)


class TestModel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.T = 16
        torch.manual_seed(1)
        cls.feats = torch.randn(cls.T, 3, 32)

    def test_reason_matches_upstream(self):
        m = make_model().eval()
        core = m.core
        it = items_for(self.T)[1]
        with torch.no_grad():
            f = m._project(self.feats)
            q = core.tokenize_question(m._questions([it]), "cpu")
            qv = core._question_vector(q, 1, "cpu")
            qp, qc = core.query_proj(qv)
            core.memory.reset()
            for step in range(12):
                core.memory.update(f[:, step])
            short = core._short_term_live(f, 11)
            self.assertTrue(torch.equal(short, core.memory.short_term()))
            z_ref, r_ref = core._reason_once(short, q, qp, qc, b=1)
            z, r = m._reason(short, q, qp, qc, short_grad=True)
        self.assertTrue(core.memory.has_long_term())
        torch.testing.assert_close(z, z_ref)
        torch.testing.assert_close(r, r_ref)

    def test_joint_isolation_and_projector(self):
        items = items_for(self.T)
        m = make_model()
        m.train()
        m.zero_grad(set_to_none=True)
        out = m(self.feats, items)
        self.assertTrue(torch.isfinite(out["loss"]))
        self.assertIn("rdy", out)
        self.assertEqual(int(out["n_pairs"]), 4 * 4 + 2 * 2)
        out["loss"].backward()
        g_full = {k: p.grad.clone() for k, p in m.core.named_parameters() if p.grad is not None}
        self.assertIn("vision_proj.weight", g_full)
        self.assertGreater(g_full["vision_proj.weight"].abs().sum().item(), 0)
        head = [k for k in g_full if k.startswith("readiness_head")]
        self.assertTrue(head and all(g_full[k].abs().sum() > 0 for k in head))

        # CE only: same reasoning gradients => readiness loss never reached them
        m2 = make_model()
        m2.load_state_dict(m.state_dict())
        m2.train()
        m2.readiness_loss_weight = 0.0
        m2.zero_grad(set_to_none=True)
        out2 = m2(self.feats, items)
        out2["loss"].backward()
        rdy = {"rdy_token"} | {k for k in g_full if k.startswith("readiness_head")}
        for k, p in m2.core.named_parameters():
            if k in rdy or k not in g_full:
                continue
            torch.testing.assert_close(p.grad, g_full[k], rtol=1e-4, atol=1e-6, msg=k)

    def test_pseudo_mode_runs(self):
        m = make_model("pseudo").train()
        out = m(self.feats, items_for(self.T))
        self.assertTrue(torch.isfinite(out["loss"]))
        out["loss"].backward()

    def test_stream_eval(self):
        m = make_model().eval()
        items = items_for(self.T)
        res = m.stream_eval(self.feats, items, cutoff_pad=10)
        react, pro, notif = res
        self.assertEqual(sorted(react["z"]), [5])
        self.assertEqual(pro["last_step"], self.T - 1)
        self.assertEqual(len(pro["rdy"]), self.T - 1 - 4 + 1)
        self.assertEqual(sorted(notif["z"]), list(range(8, self.T)))


if __name__ == "__main__":
    unittest.main()
