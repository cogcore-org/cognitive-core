from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
import torch.nn as nn

_SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"
if str(_SCRIPTS) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS))

from eval_slot23_6way_cartridges import BGEQueryRouter, train_cartridges_pp_kv


class _TinyTok:
    eos_token_id = 1
    pad_token_id = 0

    def __call__(self, text: str, return_tensors: str | None = None, add_special_tokens: bool = True, truncation: bool = False, max_length: int = 128):
        ids = [(ord(ch) % 29) + 2 for ch in (text or "x")][:max_length]
        if not ids:
            ids = [2]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def apply_chat_template(self, msgs, tokenize: bool = False, add_generation_prompt: bool = True, enable_thinking: bool = False):
        return "\n".join(f"{m['role']}: {m['content']}" for m in msgs)

    def decode(self, ids, skip_special_tokens: bool = True):
        return "".join(chr((int(i) - 2) + 97) for i in ids if int(i) >= 2)


class _TinyBackbone(nn.Module):
    def __init__(self, vocab: int = 32, hidden: int = 16, layers: int = 2) -> None:
        super().__init__()
        self.emb = nn.Embedding(vocab, hidden)
        self.proj = nn.Linear(hidden, hidden)
        self.layers = layers

    def forward(self, input_ids: torch.Tensor, attention_mask=None, position_ids=None, past_key_values=None, use_cache: bool = True):
        h = self.proj(self.emb(input_ids))
        if past_key_values is not None and hasattr(past_key_values, "layers") and len(past_key_values.layers) > 0:
            ctx = sum(ly.keys.mean() + ly.values.mean() for ly in past_key_values.layers)
            h = h + 0.25 * ctx
        return SimpleNamespace(last_hidden_state=h)


class _TinyLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(num_hidden_layers=2)
        self.model = _TinyBackbone()
        self.lm_head = nn.Linear(16, 32, bias=False)

    def forward(self, input_ids: torch.Tensor, attention_mask=None, position_ids=None, past_key_values=None, use_cache: bool = True):
        h = self.model(input_ids=input_ids, attention_mask=attention_mask, position_ids=position_ids, past_key_values=past_key_values, use_cache=use_cache).last_hidden_state
        logits = self.lm_head(h)
        pkv = None
        if use_cache:
            b, s, _ = h.shape
            k = h.view(b, s, 2, 8).transpose(1, 2)
            v = (h * 0.5).view(b, s, 2, 8).transpose(1, 2)
            pkv = [(k, v), (k, v)]
        return SimpleNamespace(logits=logits, past_key_values=pkv)


def test_cartridges_pp_updates_kv_only_and_freezes_base() -> None:
    torch.manual_seed(0)
    mod = _TinyLM()
    tok = _TinyTok()
    before_w = mod.model.proj.weight.detach().clone()
    before_h = mod.lm_head.weight.detach().clone()

    kp, vp, info = train_cartridges_pp_kv(
        mod,
        tok,
        "alpha beta gamma delta",
        [("q1", "ctx alpha q1", "ans1"), ("q2", "ctx beta q2", "ans2")],
        ["unrelated rack serial"],
        [{"question": "2+2", "answer": "#### 4"}],
        num_tokens=4,
        steps=4,
        lr=5e-2,
        device=torch.device("cpu"),
        seed=7,
    )
    assert info["steps"] == 4
    assert len(kp) == 2 and len(vp) == 2
    assert kp[0].shape[2] == 4
    assert torch.equal(mod.model.proj.weight.detach(), before_w)
    assert torch.equal(mod.lm_head.weight.detach(), before_h)
    assert torch.isfinite(kp[0]).all() and torch.isfinite(vp[0]).all()


def test_bge_query_router_mounts_and_bypasses() -> None:
    corpus = np.array([[1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float32)

    def _enc(q: str) -> np.ndarray:
        if "in_domain" in q:
            return np.array([0.95, 0.1, 0.0], dtype=np.float32)
        return np.array([0.0, 0.0, 1.0], dtype=np.float32)

    router = BGEQueryRouter(corpus, _enc, threshold=0.52)
    m_in, s_in, _ = router.should_mount("in_domain ceo question")
    m_out, s_out, _ = router.should_mount("math problem apples")
    assert m_in is True and s_in > 0.9
    assert m_out is False and s_out < 0.1
