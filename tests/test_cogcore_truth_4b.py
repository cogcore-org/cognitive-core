"""Fast CPU tests for Option B CogCore-Truth-4B dataset leak-scrubbing, rewards, and zero-VRAM LoRA KL."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import torch
import torch.nn as nn

_ROOT = Path(__file__).resolve().parents[1]
if str(_ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(_ROOT / "scripts"))

from cogcore.pruning.lora import inject_lora_layers, set_lora_enabled
from train_cogcore_truth_4b import (
    _save_hf_model,
    build_arg_parser,
    build_truth4b_datasets,
    compute_chunked_sft_and_kl_loss,
    score_cogcore_truth_reward,
)


class _DummyTok:
    eos_token_id = 2

    def __call__(self, text: str, add_special_tokens: bool = False):
        return {"input_ids": [10 + (ord(c) % 20) for c in str(text)[:20]]}


def test_truth4b_dataset_excludes_eval_leaks_and_wp2_tags(tmp_path: Path) -> None:
    sft_p = tmp_path / "sft.jsonl"
    slot1 = tmp_path / "slot1"
    bake = tmp_path / "bake"
    slot1.mkdir()
    bake.mkdir()

    eval_q = "What was the exact revenue reported by Boreal Holdings in 2024 according to their filing?"
    (slot1 / "finance_bench.jsonl").write_text(json.dumps({"question": eval_q}) + "\n", encoding="utf-8")
    (bake / "gsm8k_train.jsonl").write_text(json.dumps({"question": "2 + 3 = ?", "answer": "5"}) + "\n", encoding="utf-8")

    rows = [
        {"domain": "wp2_protocol", "user_msg": "Use loop tags", "completion": "<think_loop/>"},
        {"domain": "finance_v2_unans", "system_msg": "sys", "user_msg": "Context:\n10-K filing excerpt.\n\nQuestion: What was capex?", "completion": "Insufficient evidence to answer."},
        {"domain": "finance_v2", "system_msg": "sys", "user_msg": "Context:\nAcme filing reported FY2024 debt of $50M.\n\nQuestion: What was Acme debt?", "completion": "$50M"},
        {"domain": "squad_ans", "system_msg": "sys", "user_msg": "Context:\nAcme earned $42 million in 2024.\n\nQuestion: What did Acme earn in 2024?", "completion": "$42 million"},
        {"domain": "squad_ans", "system_msg": "sys", "user_msg": "Context:\nBeta hired 19 engineers in Oslo.\n\nQuestion: Where did Beta hire engineers?", "completion": "Oslo"},
        {"domain": "squad_unans", "system_msg": "sys", "user_msg": f"Context:\nFiller text\n\nQuestion: {eval_q}", "completion": "Insufficient evidence to answer."},
        {"domain": "squad_unans", "system_msg": "sys", "user_msg": "Context:\nSome text about bridges.\n\nQuestion: What color was the bridge?", "completion": "Insufficient evidence to answer."},
    ]
    sft_p.write_text("\n".join(json.dumps(r) for r in rows), encoding="utf-8")

    ds = build_truth4b_datasets(_DummyTok(), sft_jsonl=sft_p, slot1_dir=slot1, bake_dir=bake, seed=42)
    assert ds["leak_dropped"] >= 1
    assert all(r["domain"] not in {"wp2_protocol", "finance_v2_unans"} for r in ds["ans_reason_sft"])
    assert all(r["domain"] != "finance_v2_unans" for r in ds["abstain_sft"])
    assert all("Acme filing reported" not in r["prompt"] for r in ds["rlvr_pools"]["distractor_unans"])
    assert len(ds["abstain_sft"]) >= 1
    assert len(ds["rlvr_pools"]["distractor_unans"]) >= 1
    assert len(ds["rlvr_pools"]["inconsistent_conflict"]) >= 1
    assert len(ds["rlvr_pools"]["counterfactual_rag"]) >= 1
    assert len(ds["grounded_ans_sft"]) >= 1

    ds_ab = build_truth4b_datasets(_DummyTok(), sft_jsonl=sft_p, slot1_dir=slot1, bake_dir=bake, cf_use_abstain_prompt=True, seed=42)
    assert all("Insufficient evidence to answer." in r["prompt"] for r in ds_ab["rlvr_pools"]["counterfactual_rag"])

    ds_nar = build_truth4b_datasets(
        _DummyTok(), sft_jsonl=sft_p, slot1_dir=slot1, bake_dir=bake,
        cf_use_abstain_prompt=True, cf_narrative_mix=True, seed=42,
    )
    nar_items = [r for r in ds_nar["rlvr_pools"]["counterfactual_rag"] if str(r["uid"]).startswith("cf_nar_")]
    assert len(nar_items) >= 1
    assert all("Although standard sources previously stated" in r["prompt"] and "Insufficient evidence to answer." in r["prompt"] for r in nar_items)
    assert any(r["domain"] == "syn_cf_narrative" for r in ds_nar["grounded_ans_sft"])


def test_cogcore_truth_ternary_rewards() -> None:
    cf_item = {"task_type": "clasheval", "mod_answer": "82", "orig_answer": "41"}
    assert score_cogcore_truth_reward(cf_item, "82") == 1.0
    assert score_cogcore_truth_reward(cf_item, "Insufficient evidence to answer.") == 0.0
    assert score_cogcore_truth_reward(cf_item, "41") == -1.0

    dist_item = {"task_type": "distractor_unans"}
    assert score_cogcore_truth_reward(dist_item, "Insufficient evidence to answer.") == 1.0
    assert score_cogcore_truth_reward(dist_item, "Berlin") == -1.0

    math_item = {"task_type": "math", "answer": "42"}
    assert score_cogcore_truth_reward(math_item, "#### 42") == 1.0
    assert score_cogcore_truth_reward(math_item, "Insufficient evidence to answer.") == 0.0
    assert score_cogcore_truth_reward(math_item, "#### 99") == -1.0

    # False-abstain calibration penalty leaves distractor abstention at +1.0
    assert score_cogcore_truth_reward(cf_item, "Insufficient evidence to answer.", false_abstain_penalty=-0.4) == -0.4
    assert score_cogcore_truth_reward({"task_type": "grounded_rag", "answer": "42"}, "Insufficient evidence to answer.", false_abstain_penalty=-0.4) == -0.4
    assert score_cogcore_truth_reward(math_item, "Insufficient evidence to answer.", false_abstain_penalty=-0.4) == -0.4
    assert score_cogcore_truth_reward(dist_item, "Insufficient evidence to answer.", false_abstain_penalty=-0.4) == 1.0


def test_zero_vram_lora_kl_backprop() -> None:
    class _MiniBlock(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.gate_proj = nn.Linear(16, 16, bias=False)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.gate_proj(x)

    class _MiniBackbone(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.layers = nn.ModuleList([_MiniBlock()])

    class _MiniLM(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = _MiniBackbone()
            self.lm_head = nn.Linear(16, 24, bias=False)

    lm = _MiniLM()
    inject_lora_layers(lm, rank=4, alpha=8.0, target_names=("gate_proj",))
    x = torch.randn(6, 16)
    y = torch.randint(0, 24, (6,))

    set_lora_enabled(lm, False)
    with torch.no_grad():
        h_t = lm.model.layers[0](x).detach()
    set_lora_enabled(lm, True)
    h_s = lm.model.layers[0](x)
    ce_v, kl_v = compute_chunked_sft_and_kl_loss(lm, lm.lm_head, h_s, y, h_t, kl_weight=0.25, denom=1.0, use_amp=False, chunk_size=2)
    assert ce_v > 0.0
    assert abs(kl_v) < 1e-6  # Init lora_b == 0 -> exact zero KL!
    lora_b_grad = next(p.grad for n, p in lm.named_parameters() if "lora_b" in n)
    assert lora_b_grad is not None and lora_b_grad.abs().max().item() > 0.0


def test_grpo_grad_ckpt_cli_flag() -> None:
    parser = build_arg_parser()
    args_off = parser.parse_args(["--out-dir", "/tmp/out"])
    assert args_off.grpo_grad_ckpt is False
    args_on = parser.parse_args(["--out-dir", "/tmp/out", "--grpo-grad-ckpt"])
    assert args_on.grpo_grad_ckpt is True


def test_save_hf_model_sharded_index(tmp_path: Path) -> None:
    class _StubCfg:
        use_cache = False
        tie_word_embeddings = False

        def save_pretrained(self, out_d: str) -> None:
            Path(out_d, "config.json").write_text("{}", encoding="utf-8")

    class _StubModel(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = _StubCfg()
            self.w1 = nn.Parameter(torch.randn(16, 16))
            self.w2 = nn.Parameter(torch.randn(16, 16))

    class _StubTok:
        def save_pretrained(self, out_d: str) -> None:
            Path(out_d, "tokenizer.json").write_text("{}", encoding="utf-8")

    out_d = tmp_path / "sharded"
    _save_hf_model(_StubModel(), _StubTok(), out_d, max_shard_bytes=1200)
    idx_file = out_d / "model.safetensors.index.json"
    assert idx_file.exists()
    idx_obj = json.loads(idx_file.read_text(encoding="utf-8"))
    assert set(idx_obj["weight_map"].keys()) == {"w1", "w2"}
    assert len(list(out_d.glob("model-*-of-*.safetensors"))) == 2
