"""CPU-only unit tests for Slot 22 Self-Studied KV-Cache Cartridges & compositionality."""

from __future__ import annotations

import sys
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from eval_slot22_4way_cartridges import (
    compose_kv_cartridges,
    generate_with_kv_cartridge,
    load_kv_cartridge,
    save_kv_cartridge,
    split_proper_vs_numeric,
    train_self_study_kv_cartridge,
)


class _DummyTok:
    eos_token_id = 2
    pad_token_id = 0

    def __call__(self, text: str, return_tensors=None, add_special_tokens=False, truncation=False, max_length=64):
        ids = [3 + (ord(c) % 100) for c in str(text)[:max_length]] or [3]
        if return_tensors == "pt":
            return {"input_ids": torch.tensor([ids], dtype=torch.long)}
        return {"input_ids": ids}

    def decode(self, ids, skip_special_tokens=True) -> str:
        return "".join(chr(65 + (int(i) % 26)) for i in ids)

    def apply_chat_template(self, msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False):
        return "\n".join(f"{m['role']}: {m['content']}" for m in msgs) + "\nassistant:"


def test_kv_cartridge_train_save_load_compose_and_decode(tmp_path: Path) -> None:
    torch.manual_seed(0)
    cfg = Qwen3Config(
        vocab_size=128,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    model = Qwen3ForCausalLM(cfg).eval()
    tok = _DummyTok()
    pairs = [
        ("Who leads Vireon?", "Context: Vireon is led by Maren.\nWho leads Vireon?", "Maren"),
        ("Context:\n\nQuestion: Unknown?", "Context:\n\nQuestion: Unknown?", "Insufficient evidence to answer."),
    ]
    k_a, v_a, info = train_self_study_kv_cartridge(
        model, tok, "Vireon is led by Maren.", pairs, num_tokens=8, steps=2, lr=1e-2, device=torch.device("cpu"), seed=1
    )
    assert info["steps"] == 2
    assert len(k_a) == 2 and k_a[0].shape == (1, 2, 8, 8)

    p_a = tmp_path / "kv_a.safetensors"
    save_kv_cartridge(k_a, v_a, p_a, save_dtype=torch.float32)
    kl_a, vl_a, _ms = load_kv_cartridge(p_a, 2, torch.device("cpu"), dtype=torch.float32)
    assert torch.allclose(k_a[0].detach(), kl_a[0], atol=1e-6)

    # Zero-retrain compositionality along sequence dim
    kc, vc = compose_kv_cartridges(kl_a, vl_a, kl_a, vl_a)
    assert kc[0].shape == (1, 2, 16, 8)

    out_unplug = generate_with_kv_cartridge(model, tok, None, None, "Who leads Vireon?", torch.device("cpu"), max_new_tokens=4)
    out_comp = generate_with_kv_cartridge(model, tok, kc, vc, "Who leads Vireon?", torch.device("cpu"), max_new_tokens=4)
    assert isinstance(out_unplug, str) and isinstance(out_comp, str)

    bd = split_proper_vs_numeric(
        [{"question": "Who is the CEO of X?", "answer": "Maren"}, {"question": "What is the annual R&D budget of X?", "answer": "$48M"}],
        [True, False],
    )
    assert bd["proper_noun_acc"] == 1.0 and bd["numeric_acc"] == 0.0
