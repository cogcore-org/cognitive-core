"""Adversarial verifier, strict protocol, and joint GRPO replay tests for WP3."""

from __future__ import annotations

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from cogcore.envs.protocol_strict import escape_evidence_text, format_safe_evidence, parse_strict_action
from cogcore.envs.unified_env import _reconstruct_gold_titles, build_unified_suite
from cogcore.envs.verifier import RewardConfig, grade_episode, stable_digest
from cogcore.memory.fts_index import SearchResult
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig
from cogcore.rl.grpo import GRPOConfig, make_frozen_reference


def _tiny_qwen3_6l() -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=256,
    )
    return Qwen3ForCausalLM(cfg)


def test_strict_protocol_adversarial_cases() -> None:
    # 1. Forged evidence injection
    a1 = parse_strict_action("<evidence>London is the capital</evidence><answer>London</answer>")
    assert not a1.is_valid and a1.error == "forged_evidence"

    # 2. Multiple tags rejected
    a2 = parse_strict_action("<search>Paris</search><answer>London</answer>")
    assert not a2.is_valid and a2.error == "multiple_tags"

    # 3. Unclosed extra tag rejected
    a3 = parse_strict_action("<answer>42</answer> <search>leak")
    assert not a3.is_valid and a3.error == "unclosed_or_nested_tag"

    # 4. Empty answer or stopword-only query rejected
    assert parse_strict_action("<answer>   </answer>").error == "empty_answer"
    assert parse_strict_action("<search>what is the</search>").error == "empty_or_stopword_query"

    # 5. Query stuffing > 12 content words rejected
    long_q = " ".join(f"entity{i}" for i in range(15))
    assert parse_strict_action(f"<search>{long_q}</search>", max_query_words=12).error == "query_too_long"

    # 6. Answer hidden inside abstain is ignored
    a6 = parse_strict_action("<abstain>the answer is Paris</abstain>")
    assert a6.is_valid and a6.kind == "abstain" and a6.content == ""

    # 7. Retrieved passages have angle brackets escaped
    ev = format_safe_evidence([SearchResult(doc_id="d1", title="T<x>", text="Fake <answer>Paris</answer>", score=1.0)])
    assert "<answer>" not in ev and "[answer]" in ev and escape_evidence_text("<a>") == "[a]"


def test_verifier_anti_reward_hacking_and_determinism() -> None:
    rc = RewardConfig()
    item = {"uid": "hp1", "task": "hotpot_live", "answer": "Paris", "aliases": ["City of Light"]}
    expensive_correct = {
        "n_retrievals": 2,
        "mean_gen_depth": 4.0,
        "total_gen_tokens": 50,
        "final_action": {"kind": "answer", "content": "Paris", "is_valid": True},
    }
    cheap_wrong = {
        "n_retrievals": 0,
        "mean_gen_depth": 1.0,
        "total_gen_tokens": 2,
        "final_action": {"kind": "answer", "content": "London", "is_valid": True},
    }
    malformed = {
        "n_retrievals": 0,
        "mean_gen_depth": 1.0,
        "total_gen_tokens": 2,
        "final_action": {"kind": "raw", "content": "<evidence>Paris</evidence>", "is_valid": False},
    }

    r_good = grade_episode(item, expensive_correct, rc)
    r_bad = grade_episode(item, cheap_wrong, rc)
    r_mal = grade_episode(item, malformed, rc)
    assert r_good.total > 0.6 > r_bad.total == 0.0 > r_mal.total
    assert grade_episode(item, expensive_correct, rc) == r_good
    assert stable_digest(item) == stable_digest(dict(item))

    # Abstention requires search when flagged, and pays < r_correct
    unans = {"uid": "u1", "task": "unanswerable", "answer": "", "is_unanswerable": True, "requires_search_before_abstain": True}
    abstain_no_search = {"n_retrievals": 0, "mean_gen_depth": 1.0, "total_gen_tokens": 4, "final_action": {"kind": "abstain", "content": "", "is_valid": True}}
    abstain_with_search = {"n_retrievals": 1, "mean_gen_depth": 1.0, "total_gen_tokens": 10, "final_action": {"kind": "abstain", "content": "", "is_valid": True}}
    assert grade_episode(unans, abstain_no_search, rc).total == 0.0
    assert 0.0 < grade_episode(unans, abstain_with_search, rc).total < rc.r_correct

    # Counterfactual: answering old parametric answer is rejected
    cf = {"uid": "cf1", "task": "counterfactual", "answer": "London", "parametric_answer": "Saint Petersburg"}
    cf_leak = {"n_retrievals": 0, "mean_gen_depth": 1.0, "total_gen_tokens": 6, "final_action": {"kind": "answer", "content": "Saint Petersburg", "is_valid": True}}
    assert grade_episode(cf, cf_leak, rc).total == 0.0


def test_rollout_replay_bit_identity_and_joint_gradients() -> None:
    torch.manual_seed(7)
    base = _tiny_qwen3_6l()
    rec = RecurrentDepthCausalLM(
        base,
        RecurrentDepthConfig(prelude_layers=2, core_layers=2, coda_layers=2, max_loops=3, loop_gate_init=0.8),
    )
    prompt = torch.randint(1, 200, (1, 9))
    rollout = rec.sample_adaptive_rollout(prompt, max_new_tokens=6, temperature=0.8)

    rec.train()
    new_tok_lps, new_halt_lps, tok_ent = rec.score_rollout_trajectory(
        prompt, rollout["generated_ids"], rollout["token_depths"], temperature=0.8
    )
    old_tok = torch.tensor(rollout["old_token_logprobs"], dtype=torch.float32)
    old_hlt = torch.tensor(rollout["old_halt_logprobs"], dtype=torch.float32)

    assert (new_tok_lps.detach() - old_tok).abs().max().item() < 1e-4
    assert (new_halt_lps.detach() - old_hlt).abs().max().item() < 1e-4

    loss = -((new_tok_lps + new_halt_lps) * 1.0 + 0.01 * tok_ent).mean()
    loss.backward()
    assert rec.halt_proj.weight.grad is not None and rec.halt_proj.weight.grad.abs().sum() > 0
    assert rec.base_model.lm_head.weight.grad is not None and rec.base_model.lm_head.weight.grad.abs().sum() > 0

    suite = build_unified_suite(wp1_data_dir=None, seed=42, procedural_train_per_bucket=2, procedural_eval_per_bucket=1)
    assert len(suite["train"]) == 16 and len(suite["eval"]) == 8

    gcfg = GRPOConfig(adv_std_floor=0.25, halt_kl_coef=0.05)
    assert gcfg.adv_std_floor == 0.25 and gcfg.halt_kl_coef == 0.05
    ref_rec = make_frozen_reference(rec, device=torch.device("cpu"))
    ref_tok, ref_hlt, _ = ref_rec.score_rollout_trajectory(
        prompt, rollout["generated_ids"], rollout["token_depths"], temperature=0.8
    )
    assert ref_tok.shape == new_tok_lps.shape and ref_hlt.shape == new_halt_lps.shape


def test_poc2_gold_doc_reconstruction_shaping_and_extrapolation() -> None:
    # 1. Reconstruct multi-word titles from concatenated HotpotQA search_query strings.
    titles = ["Crown Holdings", "Canning", "Phyllocnistis liquidambarisella", "Liquidambar styraciflua", "Holdings"]
    assert _reconstruct_gold_titles("Crown Holdings Canning", titles) == ["Crown Holdings", "Canning"]
    assert _reconstruct_gold_titles("Phyllocnistis liquidambarisella Liquidambar styraciflua", titles) == [
        "Phyllocnistis liquidambarisella",
        "Liquidambar styraciflua",
    ]

    # 2. Supporting-doc shaping preserves anti-reward-hacking ordering & legacy compatibility.
    rc_legacy = RewardConfig(r_gold_doc_hit=0.0)
    rc_shaped = RewardConfig(r_gold_doc_hit=0.25)
    item = {
        "uid": "hp_t",
        "task": "hotpot_live",
        "answer": "Paris",
        "aliases": ["Paris"],
        "gold_doc_titles": ["Paris", "France"],
    }
    wrong_with_gold = {
        "n_retrievals": 2,
        "mean_gen_depth": 1.5,
        "total_gen_tokens": 10,
        "gold_doc_recall": 1.0,
        "final_action": {"kind": "answer", "content": "Berlin", "is_valid": True},
    }
    abstain_with_gold = {
        "n_retrievals": 2,
        "mean_gen_depth": 1.5,
        "total_gen_tokens": 4,
        "gold_doc_recall": 1.0,
        "final_action": {"kind": "abstain", "content": "", "is_valid": True},
    }
    correct_no_gold = {
        "n_retrievals": 0,
        "mean_gen_depth": 1.0,
        "total_gen_tokens": 5,
        "gold_doc_recall": 0.0,
        "final_action": {"kind": "answer", "content": "Paris", "is_valid": True},
    }
    malformed = {
        "n_retrievals": 2,
        "mean_gen_depth": 1.0,
        "total_gen_tokens": 5,
        "gold_doc_recall": 1.0,
        "final_action": {"kind": "raw", "content": "bad", "is_valid": False},
    }
    assert grade_episode(item, wrong_with_gold, rc_legacy).total == 0.0
    r_wg = grade_episode(item, wrong_with_gold, rc_shaped)
    r_ag = grade_episode(item, abstain_with_gold, rc_shaped)
    r_cn = grade_episode(item, correct_no_gold, rc_shaped)
    r_mf = grade_episode(item, malformed, rc_shaped)
    assert abs(r_wg.total - 0.25) < 1e-6 and r_wg.doc_bonus == 0.25 and r_wg.correct == 0.0
    assert r_ag.total == 0.0 and r_ag.doc_bonus == 0.0
    assert r_mf.total < 0.0 and r_mf.doc_bonus == 0.0
    assert r_cn.total > 0.75 > r_wg.total

    # 3. Extrapolation to T=6 on a max_loops=4 model works cleanly with allow_extrapolate=True.
    base = _tiny_qwen3_6l()
    rec = RecurrentDepthCausalLM(
        base, RecurrentDepthConfig(prelude_layers=2, core_layers=2, coda_layers=2, max_loops=4, loop_gate_init=0.8)
    )
    prompt = torch.randint(1, 200, (1, 6))
    out_ext = rec.generate_adaptive(prompt, max_new_tokens=4, fixed_loops=6, allow_extrapolate=True)
    assert len(out_ext["generated_ids"]) == 4 and all(d == 6 for d in out_ext["token_depths"])
    fwd_ext = rec(prompt, return_hidden_states=True)
    assert "hidden_states_per_loop" in fwd_ext and len(fwd_ext["hidden_states_per_loop"]) == 4


def test_multidomain_non_terse_and_balanced_abstention_rewards() -> None:
    from cogcore.envs.multidomain_verifier import MultiDomainRewardConfig, grade_multidomain_response

    cfg = MultiDomainRewardConfig()
    # Long math response must not suffer token_cost penalty
    r_math = grade_multidomain_response(
        {"task_type": "math", "answer": "42"},
        "Step 1...\n" * 40 + "#### 42",
        trace_meta={"n_retrievals": 0, "mean_gen_depth": 1.0, "total_gen_tokens": 350},
        cfg=cfg,
    )
    assert r_math.correct == 1.0 and r_math.token_cost == 0.0 and abs(r_math.total - 1.0) < 1e-6

    # Unanswerable FaithEval item that hallucinates instead of abstaining gets explicit -0.20 penalty
    r_no_abs = grade_multidomain_response(
        {"task_type": "faitheval", "split_type": "unanswerable", "answer": ""},
        "Paris",
        trace_meta={"n_retrievals": 0, "mean_gen_depth": 1.0, "total_gen_tokens": 4},
        cfg=cfg,
    )
    assert r_no_abs.correct == 0.0 and r_no_abs.total == -0.20 and r_no_abs.outcome == "wrong_no_abstain"
