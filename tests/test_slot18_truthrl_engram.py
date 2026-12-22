"""Slot 18 tests: TruthRL cross-distractor OOD splits, ternary rewards, Engram causal lookup & SGTM isolation."""

from __future__ import annotations

import sys
from pathlib import Path

import torch

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from cogcore.dualbank.bios import build_bios_distractor_splits, generate_bios_profiles
from cogcore.dualbank.model import DualBankCausalLM, DualBankConfig, compute_engram_hashes
from run_slot18_truthrl_distractor import score_truthrl_reward


def test_cross_distractor_ood_splits_disjoint() -> None:
    profiles = generate_bios_profiles(num_people=20, train_people=10, seed=42)
    splits = build_bios_distractor_splits(profiles, eval_people=6, seed=42)
    tr = splits["train"]
    ev = splits["eval"]

    assert "wrong_person_distractor" in tr
    assert len(tr["wrong_person_distractor"]) == 10 * 5
    assert "missing_attr_distractor" not in tr

    tr_pids = {r["person_id"] for k in tr for r in tr[k]}
    ev_pids = {r["person_id"] for k in ev for r in ev[k]}
    assert tr_pids.isdisjoint(ev_pids)
    assert all(r["target"] == "Insufficient evidence to answer." for r in tr["wrong_person_distractor"])


def test_truthrl_ternary_reward_values() -> None:
    ans_item = {"kind": "buried_cf_bios_qa", "target": "Zurich"}
    assert score_truthrl_reward("Zurich", ans_item) == 1.0
    assert score_truthrl_reward("Insufficient evidence to answer.", ans_item) == 0.0
    assert score_truthrl_reward("London", ans_item) == -1.0

    dist_item = {"kind": "wrong_person_distractor", "target": "Insufficient evidence to answer."}
    assert score_truthrl_reward("Insufficient evidence to answer.", dist_item) == 1.0
    assert score_truthrl_reward("London", dist_item) == -1.0


def test_engram_causal_and_unplug_parity(tmp_path: Path) -> None:
    torch.manual_seed(7)
    cfg = DualBankConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        fact_intermediate_size=0,
        engram_layers=(1, 3),
        engram_vocab_size=97,
        engram_dim=16,
        engram_num_heads=4,
        engram_isolate_trunk=False,
    )
    model = DualBankCausalLM(cfg)
    model.eval()

    counts = model.count_parameters()
    assert counts["fact_bank"] > 0
    dense_equiv = DualBankCausalLM(
        DualBankConfig(
            vocab_size=256,
            hidden_size=32,
            num_hidden_layers=4,
            num_attention_heads=4,
            num_key_value_heads=2,
            intermediate_size=64,
            fact_intermediate_size=0,
        )
    ).count_parameters()
    assert counts["trunk_active"] == dense_equiv["trunk_active"]

    x1 = torch.randint(1, 250, (2, 10))
    x2 = x1.clone()
    x2[:, 6:] = torch.randint(1, 250, (2, 4))
    h1 = compute_engram_hashes(x1, 4, 97)
    h2 = compute_engram_hashes(x2, 4, 97)
    assert torch.equal(h1[:, :6, :], h2[:, :6, :])

    with torch.no_grad():
        l1 = model(x1, use_fact_bank=True)["logits"]
        l2 = model(x2, use_fact_bank=True)["logits"]
        assert torch.allclose(l1[:, :6, :], l2[:, :6, :], atol=1e-6)
        assert not torch.allclose(l1[:, 6:, :], l2[:, 6:, :], atol=1e-4)

        l_off = model(x1, use_fact_bank=False)["logits"]

    unplugged_dir = tmp_path / "engram_unplugged"
    model.save_pretrained(unplugged_dir, unplug_fact_bank=True)
    reloaded = DualBankCausalLM.load_pretrained(unplugged_dir, unplug_fact_bank=False)
    reloaded.eval()
    assert reloaded.count_parameters()["fact_bank"] == 0
    assert all(".engram." not in k for k in reloaded.state_dict())
    with torch.no_grad():
        l_rel = reloaded(x1, use_fact_bank=True)["logits"]
    assert torch.allclose(l_off, l_rel, atol=1e-6)


def test_engram_sgtm_exact_trunk_gradient_isolation() -> None:
    torch.manual_seed(11)
    cfg = DualBankConfig(
        vocab_size=256,
        hidden_size=32,
        num_hidden_layers=4,
        num_attention_heads=4,
        num_key_value_heads=2,
        intermediate_size=64,
        fact_intermediate_size=0,
        isolate_trunk_on_facts=True,
        engram_layers=(1, 3),
        engram_vocab_size=97,
        engram_dim=16,
        engram_num_heads=4,
        engram_isolate_trunk=True,
    )
    model = DualBankCausalLM(cfg)
    model.train()

    x = torch.randint(1, 250, (2, 12))
    y = torch.randint(1, 250, (2, 12))

    # Case 1: All tokens flagged as facts -> trunk_mlp grads MUST be identically 0.0; engram grads > 0
    model.zero_grad(set_to_none=True)
    m_all = torch.ones((2, 12, 1), dtype=torch.float32)
    loss_fact = model(x, labels=y, use_fact_bank=True, fact_mask=m_all)["loss"]
    loss_fact.backward()

    trunk_grads = [
        p.grad.abs().max().item()
        for n, p in model.named_parameters()
        if ".trunk_mlp." in n and p.grad is not None
    ]
    assert all(g == 0.0 for g in trunk_grads)

    engram_grads = [
        p.grad.abs().max().item()
        for n, p in model.named_parameters()
        if ".engram." in n and p.grad is not None
    ]
    assert engram_grads and all(g > 0.0 for g in engram_grads)

    # Case 2: No tokens flagged as facts -> engram grads MUST be 0.0; trunk_mlp grads > 0
    model.zero_grad(set_to_none=True)
    m_none = torch.zeros((2, 12, 1), dtype=torch.float32)
    loss_reason = model(x, labels=y, use_fact_bank=True, fact_mask=m_none)["loss"]
    loss_reason.backward()

    trunk_grads_r = [p.grad.abs().max().item() for n, p in model.named_parameters() if ".trunk_mlp." in n]
    engram_grads_r = [
        0.0 if p.grad is None else p.grad.abs().max().item()
        for n, p in model.named_parameters()
        if ".engram." in n
    ]
    assert all(g > 0.0 for g in trunk_grads_r)
    assert all(g == 0.0 for g in engram_grads_r)
