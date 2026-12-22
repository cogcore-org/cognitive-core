"""CPU-only unit tests for WP2 RecurrentDepthCausalLM identity init, gradients, and adaptive decode."""

from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from cogcore.common.checkpoint import AtomicCheckpointer
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig
from cogcore.recurrent.tasks import generate_wp2_suite


def _tiny_qwen3_6l() -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
    )
    return Qwen3ForCausalLM(cfg)


def test_step0_exact_identity() -> None:
    torch.manual_seed(0)
    base = _tiny_qwen3_6l()
    base.eval()
    x = torch.randint(1, 200, (2, 10))
    mask = torch.ones_like(x)
    with torch.no_grad():
        base_logits = base(input_ids=x, attention_mask=mask).logits

    rec = RecurrentDepthCausalLM(
        base,
        RecurrentDepthConfig(prelude_layers=2, core_layers=2, coda_layers=2, max_loops=3),
    )
    rec.eval()
    with torch.no_grad():
        logits_t1 = rec(input_ids=x, attention_mask=mask, num_loops=1)["logits"]

    # Default loop_gate_init=0.5 still preserves exact step-0 identity at T=1.
    assert torch.allclose(base_logits, logits_t1, atol=1e-5)

    rec_zero = RecurrentDepthCausalLM(
        base,
        RecurrentDepthConfig(prelude_layers=2, core_layers=2, coda_layers=2, max_loops=3, loop_gate_init=0.0),
    )
    rec_zero.eval()
    with torch.no_grad():
        logits_t3_zero = rec_zero(input_ids=x, attention_mask=mask, num_loops=3)["logits"]
    assert torch.allclose(base_logits, logits_t3_zero, atol=1e-5)


def test_recurrent_gradient_flow_and_halting_distribution() -> None:
    torch.manual_seed(1)
    base = _tiny_qwen3_6l()
    rec = RecurrentDepthCausalLM(
        base,
        RecurrentDepthConfig(prelude_layers=2, core_layers=2, coda_layers=2, max_loops=3),
    )
    rec.train()

    x = torch.randint(1, 200, (2, 10))
    labels = x.clone()
    labels[:, :4] = -100

    out = rec(input_ids=x, labels=labels)
    assert torch.isfinite(out["loss"])
    assert 1.0 <= out["mean_depth"] <= 3.0
    assert abs(sum(out["exit_probs_mean"]) - 1.0) < 1e-3

    opt = torch.optim.AdamW(rec.parameters(), lr=1e-3)
    gates_before = rec.loop_gates.detach().clone()

    out["loss"].backward()
    assert rec.loop_gates.grad is not None and torch.isfinite(rec.loop_gates.grad).all()
    assert rec.halt_proj.weight.grad is not None and rec.halt_proj.weight.grad.abs().sum() > 0
    assert rec.base_model.model.layers[2].mlp.down_proj.weight.grad is not None
    opt.step()
    assert not torch.allclose(gates_before, rec.loop_gates)


def test_adaptive_generation_and_checkpoint_roundtrip(tmp_path: Path) -> None:
    torch.manual_seed(2)
    base = _tiny_qwen3_6l()
    rec = RecurrentDepthCausalLM(
        base,
        RecurrentDepthConfig(prelude_layers=2, core_layers=2, coda_layers=2, max_loops=3),
    )
    rec.eval()
    prompt = torch.randint(1, 200, (1, 8))
    res = rec.generate_adaptive(prompt, max_new_tokens=5, halt_threshold=0.7)
    assert len(res["generated_ids"]) == 5
    assert len(res["token_depths"]) == 5
    assert all(1 <= d <= 3 for d in res["token_depths"])
    assert rec.estimate_forward_flops_per_token(2.0) > rec.estimate_forward_flops_per_token(1.0)

    ckpt = AtomicCheckpointer(tmp_path / "wp2_ckpt", keep_last=1, keep_best=1)
    opt = torch.optim.AdamW(rec.parameters(), lr=1e-4)
    ckpt_dir = ckpt.save(
        step=1, model=rec, optimizer=opt, scheduler=None, data_cursor=0, metrics={"loss": 1.0}, manifest={}
    )
    rec2 = RecurrentDepthCausalLM(
        _tiny_qwen3_6l(),
        RecurrentDepthConfig(prelude_layers=2, core_layers=2, coda_layers=2, max_loops=3),
    )
    ckpt.load(ckpt_dir, rec2)
    rec2.eval()
    with torch.no_grad():
        assert torch.allclose(rec(prompt)["logits"], rec2(prompt)["logits"], atol=1e-5)

    suite = generate_wp2_suite(seed=42, train_per_bucket=5, eval_per_bucket=2)
    assert len(suite["train"]) == 40
    assert len(suite["eval"]) == 16
    assert {ex.task for ex in suite["eval"]} == {"graph_walk", "fsm_walk"}
    assert {ex.difficulty for ex in suite["eval"]} == {1, 2, 3, 4}
    assert all(len(ex.loop_completions) == 4 for ex in suite["eval"])


def test_progressive_loop_supervision_gradients() -> None:
    torch.manual_seed(3)
    base = _tiny_qwen3_6l()
    rec = RecurrentDepthCausalLM(
        base,
        RecurrentDepthConfig(prelude_layers=2, core_layers=2, coda_layers=2, max_loops=3),
    )
    rec.train()
    x = torch.randint(1, 200, (2, 10))
    labels = x.clone()
    labels[:, :5] = -100
    loop_labels = labels.unsqueeze(1).repeat(1, 3, 1)
    loop_labels[:, 0, 5:] = torch.randint(1, 200, (2, 5))
    loop_labels[:, 1, 5:] = torch.randint(1, 200, (2, 5))

    out = rec(input_ids=x, labels=labels, loop_labels=loop_labels)
    assert torch.isfinite(out["loss"])
    assert "pls_ce" in out and out["pls_ce"] > 0.0

    out["loss"].backward()
    assert rec.loop_gates.grad is not None and rec.loop_gates.grad.abs().sum() > 0
    assert rec.halt_proj.weight.grad is not None and rec.halt_proj.weight.grad.abs().sum() > 0


def test_qwen3_5_hybrid_recurrent_and_core_cache_equivalence() -> None:
    from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM

    torch.manual_seed(11)
    # 1. Fixed-loop Core cache exact equivalence on Qwen3
    q3 = _tiny_qwen3_6l().eval()
    rec3 = RecurrentDepthCausalLM(q3, RecurrentDepthConfig(2, 2, 2, max_loops=3, loop_gate_init=0.4)).eval()
    prompt = torch.randint(1, 200, (1, 6))
    out_t1 = rec3.generate_adaptive(prompt, max_new_tokens=6, fixed_loops=1)
    assert len(out_t1["generated_ids"]) == 6
    out_adap = rec3.generate_adaptive(prompt, max_new_tokens=6, halt_threshold=0.65)
    assert len(out_adap["generated_ids"]) == 6

    # Verify next token from generate_adaptive(fixed_loops=2) matches direct forward(num_loops=2) logits
    with torch.no_grad():
        fwd_logits = rec3(prompt, num_loops=2)["logits"]
        expected_tok0 = int(fwd_logits[0, -1].argmax().item())
    out_t2 = rec3.generate_adaptive(prompt, max_new_tokens=4, fixed_loops=2)
    assert out_t2["generated_ids"][0] == expected_tok0

    # 2. Full Qwen3_5 hybrid support (GatedDeltaNet linear_attention + full_attention + 3D RoPE)
    cfg35 = Qwen3_5TextConfig(
        vocab_size=256,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        linear_num_key_heads=2,
        linear_num_value_heads=4,
        linear_key_head_dim=8,
        linear_value_head_dim=8,
        linear_conv_kernel_dim=4,
        layer_types=[
            "linear_attention",
            "linear_attention",
            "linear_attention",
            "full_attention",
            "linear_attention",
            "full_attention",
        ],
    )
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    q35 = Qwen3_5ForCausalLM(cfg35).to(dev)
    rec35 = RecurrentDepthCausalLM(q35, RecurrentDepthConfig(2, 2, 2, max_loops=3)).to(dev)
    rec35.eval()
    prompt35 = prompt.to(dev)
    with torch.no_grad():
        base_logits = q35(input_ids=prompt35).logits
        t1_logits = rec35(input_ids=prompt35, num_loops=1)["logits"]
        assert torch.allclose(base_logits, t1_logits, atol=1e-5)

    res35 = rec35.generate_adaptive(prompt35, max_new_tokens=5, halt_threshold=0.7)
    assert len(res35["generated_ids"]) == 5

    # Gradient check on Qwen3_5 recurrent forward
    rec35.train()
    labels = prompt35.clone()
    labels[:, :2] = -100
    tr_out = rec35(input_ids=prompt35, labels=labels)
    assert torch.isfinite(tr_out["loss"])
    tr_out["loss"].backward()
    assert rec35.loop_gates.grad is not None and rec35.halt_proj.weight.grad is not None
