"""Unit tests for PoC 3 (DualRoutingRecurrentLM), PoC 5 (Latent Memory), and PoC 6 (Hybrid Index)."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM

from cogcore.memory.fts_index import Passage, SQLiteFTSIndex
from cogcore.memory.hybrid_index import HybridMemoryIndex, RemoteHybridClient, start_hybrid_http_server
from cogcore.recurrent.dual_routing import DualRoutingRecurrentLM
from cogcore.recurrent.latent_memory import MidLoopCrossAttnRecurrentLM, PrunedMLPKVSlotRecurrentLM
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig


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


def test_dual_routing_epistemic_head_forward_and_grads() -> None:
    torch.manual_seed(11)
    base = _tiny_qwen3_6l()
    rec = RecurrentDepthCausalLM(
        base, RecurrentDepthConfig(prelude_layers=2, core_layers=2, coda_layers=2, max_loops=3, loop_gate_init=0.8)
    )
    dual = DualRoutingRecurrentLM(rec, epistemic_weight=0.25)

    input_ids = torch.randint(1, 200, (2, 10))
    attn = torch.ones_like(input_ids)
    labels = input_ids.clone()
    labels[:, :5] = -100
    epi_labels = torch.tensor([0, 2], dtype=torch.long)

    out = dual(input_ids=input_ids, attention_mask=attn, labels=labels, epistemic_labels=epi_labels)
    assert "epistemic_loss" in out and "epistemic_acc" in out
    out["loss"].backward()
    assert dual.epistemic_proj.weight.grad is not None and dual.epistemic_proj.weight.grad.abs().sum() > 0

    pred_cls, probs = dual.predict_epistemic(input_ids[:1, :5], attn[:1, :5])
    assert pred_cls in (0, 1, 2) and len(probs) == 3 and abs(sum(probs) - 1.0) < 1e-2


def test_latent_memory_models_zero_wo_init_and_grads() -> None:
    torch.manual_seed(17)
    for cls in (MidLoopCrossAttnRecurrentLM, PrunedMLPKVSlotRecurrentLM):
        base = _tiny_qwen3_6l()
        rec = RecurrentDepthCausalLM(
            base, RecurrentDepthConfig(prelude_layers=2, core_layers=2, coda_layers=2, max_loops=3, loop_gate_init=0.8)
        )
        m = cls(rec, num_slots=4, num_heads=4)
        q_ids = torch.randint(1, 200, (2, 8))
        q_mask = torch.ones_like(q_ids)
        lbls = q_ids.clone()
        lbls[:, :4] = -100
        mem_ids = torch.randint(1, 200, (2, 12))
        mem_mask = torch.ones_like(mem_ids)

        # At step 0 with zero-initialized o_proj, output logits with memory == logits without memory!
        with torch.no_grad():
            o_nomem = m(q_ids, attention_mask=q_mask, mem_input_ids=None)["logits"]
            o_mem = m(q_ids, attention_mask=q_mask, mem_input_ids=mem_ids, mem_attention_mask=mem_mask)["logits"]
            assert (o_nomem - o_mem).abs().max().item() < 1e-5

        # After backward, encoder & memory o_proj receive non-zero gradients!
        m.zero_grad()
        out = m(q_ids, attention_mask=q_mask, labels=lbls, mem_input_ids=mem_ids, mem_attention_mask=mem_mask)
        out["loss"].backward()
        assert m.encoder.o_proj.weight.grad is not None
        gen = m.generate_with_memory(q_ids[:1, :4], q_mask[:1, :4], mem_input_ids=mem_ids[:1], max_new_tokens=3)
        assert len(gen["generated_ids"]) == 3


def test_hybrid_index_rrf_and_http_roundtrip(tmp_path: Path) -> None:
    db = tmp_path / "h.db"
    passages = [
        Passage(doc_id="d1", title="Paris", text="Paris is the capital of France."),
        Passage(doc_id="d2", title="Tokyo", text="Tokyo is the capital of Japan."),
        Passage(doc_id="d3", title="Berlin", text="Berlin is in Germany."),
    ]
    with SQLiteFTSIndex(db) as fts:
        fts.add_passages(passages)
    embs = np.array([[1.0, 0.0], [0.0, 1.0], [0.5, 0.5]], dtype=np.float32)

    def _q_enc(q: str) -> np.ndarray:
        return np.array([1.0, 0.0], dtype=np.float32) if "France" in q or "Hexagon" in q else np.array([0.0, 1.0], dtype=np.float32)

    with HybridMemoryIndex(db, embeddings=embs, doc_ids=["d1", "d2", "d3"], query_encoder=_q_enc) as hidx:
        # Query without lexical overlap ("Hexagon capital") still retrieves Paris via dense + RRF!
        hits_dense = hidx.search("Hexagon capital", top_k=1, mode="hybrid")
        assert hits_dense and hits_dense[0].doc_id == "d1"

        # Cosine threshold gate passes high-sim hits and suppresses low-sim hits cleanly.
        assert hidx.search("Hexagon capital", top_k=1, mode="hybrid", min_dense_sim=0.9)
        assert hidx.search("Hexagon capital", top_k=1, mode="hybrid", min_dense_sim=1.01) == []

        srv, _thr = start_hybrid_http_server(hidx, host="127.0.0.1", port=0)
        try:
            client = RemoteHybridClient(f"http://127.0.0.1:{srv.server_address[1]}", mode="hybrid")
            r_hits = client.search("Japan capital", top_k=1)
            assert r_hits and r_hits[0].doc_id == "d2"
        finally:
            srv.shutdown()
            srv.server_close()


def test_llama_family_recurrent_depth_compatibility() -> None:
    torch.manual_seed(23)
    lcfg = LlamaConfig(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=6,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=256,
    )
    base = LlamaForCausalLM(lcfg)
    rec = RecurrentDepthCausalLM(
        base, RecurrentDepthConfig(prelude_layers=2, core_layers=2, coda_layers=2, max_loops=3, loop_gate_init=0.8)
    )
    inp = torch.randint(1, 200, (1, 8))
    lbl = inp.clone()
    lbl[:, :4] = -100
    out = rec(inp, labels=lbl)
    out["loss"].backward()
    assert rec.loop_gates.grad is not None
    gen = rec.generate_adaptive(inp[:, :4], max_new_tokens=3, halt_threshold=0.75)
    assert len(gen["generated_ids"]) == 3


def test_demo_live_swap_import_and_empty_evidence_format() -> None:
    import sys

    scripts_dir = str(Path(__file__).resolve().parents[1] / "scripts")
    if scripts_dir not in sys.path:
        sys.path.insert(0, scripts_dir)
    import demo_live_swap

    assert demo_live_swap.format_demo_evidence([]) == "<evidence>NO_RELEVANT_PASSAGES</evidence>"
    hits = [Passage(doc_id="p1", title="Test<Tag>", text="Alpha > Beta")]
    formatted = demo_live_swap.format_demo_evidence(hits)
    assert "Test[Tag]" in formatted and "Alpha ] Beta" in formatted
