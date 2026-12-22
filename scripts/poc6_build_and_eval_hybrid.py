#!/usr/bin/env python3
"""Block 5 — PoC 6: Build & Evaluate Hybrid Memory (BM25 + BGE-small RRF) + Zero-Shot Swapped-Index."""

from __future__ import annotations

import argparse
import json
import os
import random
import time
from pathlib import Path
from typing import Any

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from safetensors.torch import load_file
from transformers import AutoModel, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))

from cogcore.common.repro import seed_everything
from cogcore.envs.protocol_strict import format_safe_evidence, parse_strict_action
from cogcore.eval.metrics import alias_exact_match, alias_token_f1, compute_counterfactual_faithfulness
from cogcore.memory.fts_index import Passage, SQLiteFTSIndex
from cogcore.memory.hybrid_index import HybridMemoryIndex, RemoteHybridClient, encode_texts_bge, start_hybrid_http_server
from cogcore.memory.protocol import EVIDENCE_CLOSE, EVIDENCE_OPEN, build_rag_prompt
from cogcore.pruning.compact import load_pruned_model
from cogcore.recurrent.dual_routing import DualRoutingRecurrentLM
from cogcore.recurrent.model import RecurrentDepthCausalLM, RecurrentDepthConfig


def _build_or_load_hybrid(bake_dir: Path, device: torch.device) -> tuple[HybridMemoryIndex, list[dict[str, Any]], list[dict[str, Any]]]:
    db_path = bake_dir / "2wiki_memory.db"
    npy_path = bake_dir / "2wiki_bge_small.npy"
    ids_path = bake_dir / "2wiki_doc_ids.json"

    passages_raw = [json.loads(l) for l in (bake_dir / "2wiki_passages.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    val_rows = [json.loads(l) for l in (bake_dir / "2wiki_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]
    tqa_rows = [json.loads(l) for l in (bake_dir / "triviaqa_val.jsonl").read_text(encoding="utf-8").splitlines() if l.strip()]

    if not db_path.exists():
        passages = [
            Passage(doc_id=p["doc_id"], title=p["title"], text=p["text"], metadata=p.get("metadata", {}))
            for p in passages_raw
        ]
        with SQLiteFTSIndex(db_path) as fts:
            fts.add_passages(passages)

    if not npy_path.exists() or not ids_path.exists():
        doc_ids = [p["doc_id"] for p in passages_raw]
        texts = [f"{p['title']}: {p['text']}" for p in passages_raw]
        embs = encode_texts_bge(texts, device=device, batch_size=64, local_files_only=True)
        np.save(npy_path, embs)
        ids_path.write_text(json.dumps(doc_ids), encoding="utf-8")
    else:
        embs = np.load(npy_path)
        doc_ids = json.loads(ids_path.read_text(encoding="utf-8"))

    bge_tok = AutoTokenizer.from_pretrained("BAAI/bge-small-en-v1.5", local_files_only=True)
    bge_mod = AutoModel.from_pretrained("BAAI/bge-small-en-v1.5", local_files_only=True).to(device)
    bge_mod.eval()

    @torch.no_grad()
    def _q_enc(query: str) -> np.ndarray:
        enc = bge_tok([f"Represent this sentence for searching relevant passages: {query}"], padding=True, truncation=True, max_length=128, return_tensors="pt").to(device)
        out = bge_mod(**enc)
        v = torch.nn.functional.normalize(out.last_hidden_state[:, 0, :].float(), p=2, dim=-1)
        return v[0].cpu().numpy().astype(np.float32)

    hidx = HybridMemoryIndex(db_path, embeddings=embs, doc_ids=doc_ids, query_encoder=_q_enc, rrf_k=60)
    return hidx, val_rows, tqa_rows


def _eval_retrieval_recall(searcher, val_rows: list[dict[str, Any]], mode: str) -> dict[str, float]:
    r2_sum, r5_sum, any2_sum = 0.0, 0.0, 0.0
    n = 0
    for row in val_rows[:150]:
        supp = {t.strip().lower() for t in row.get("supporting_titles", []) if t.strip()}
        if not supp:
            continue
        n += 1
        hits = searcher.search(row["question"], top_k=5, mode=mode)
        t2 = {h.title.strip().lower() for h in hits[:2]}
        t5 = {h.title.strip().lower() for h in hits[:5]}
        r2_sum += len(supp & t2) / float(len(supp))
        r5_sum += len(supp & t5) / float(len(supp))
        if supp & t2:
            any2_sum += 1.0
    denom = float(max(1, n))
    return {
        "n": n,
        "recall_at_2": round(r2_sum / denom, 4),
        "recall_at_5": round(r5_sum / denom, 4),
        "any_hit_at_2": round(any2_sum / denom, 4),
    }


@torch.no_grad()
def _adaptive_gen(model, tokenizer, prompt: str, device: torch.device, max_new_tokens: int = 36) -> str:
    enc = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=640).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model.generate_adaptive(
            enc["input_ids"],
            attention_mask=enc["attention_mask"],
            max_new_tokens=max_new_tokens,
            halt_threshold=0.75,
            eos_token_id=tokenizer.eos_token_id,
            stop_substrings=("</answer>", "</search>", "<abstain/>"),
            tokenizer=tokenizer,
        )
    txt = tokenizer.decode(out["generated_ids"], skip_special_tokens=True).strip()
    return txt.splitlines()[0].strip() if txt else ""


def _eval_zero_shot_model(
    model,
    tokenizer,
    searcher,
    val_rows: list[dict[str, Any]],
    tqa_rows: list[dict[str, Any]],
    device: torch.device,
    *,
    mode: str,
    seed: int = 42,
) -> dict[str, Any]:
    model.eval()
    # 1. 2Wiki Live Multihop QA (n=100)
    em_sum, f1_sum, doc_rec_sum, searches_sum = 0.0, 0.0, 0.0, 0.0
    n_2w = 100
    for row in val_rows[:n_2w]:
        cur_p = f"{build_rag_prompt(row['question'])}\nAction:"
        retrieved_titles: set[str] = set()
        seen_q: set[str] = set()
        ans_pred = ""
        n_search = 0
        for turn in range(3):
            g = _adaptive_gen(model, tokenizer, cur_p, device, max_new_tokens=36)
            act = parse_strict_action(g)
            if act.kind == "search" and act.is_valid and turn < 2 and n_search < 2:
                n_search += 1
                qk = act.content.strip().lower()
                if qk in seen_q:
                    ev = "<evidence>DUPLICATE_QUERY</evidence>"
                else:
                    seen_q.add(qk)
                    hits = searcher.search(act.content, top_k=2, mode=mode)
                    retrieved_titles.update(h.title.strip().lower() for h in hits if h.title.strip())
                    ev = format_safe_evidence(hits, max_chars_per_hit=320)
                cur_p = f"{cur_p} {g}\n{ev}\nAction:"
                continue
            if act.kind == "answer":
                ans_pred = act.content
            break
        em_sum += alias_exact_match(ans_pred, row["answer"], row.get("aliases") or [row["answer"]])
        f1_sum += alias_token_f1(ans_pred, row["answer"], row.get("aliases") or [row["answer"]])
        supp = {t.strip().lower() for t in row.get("supporting_titles", []) if t.strip()}
        doc_rec_sum += (len(supp & retrieved_titles) / float(len(supp))) if supp else 0.0
        searches_sum += float(n_search)

    # 2. Unseen TriviaQA Unanswerables against 2Wiki index (n=80 -> test abstain under noisy hits!)
    abs_ok = 0
    n_un = 80
    for row in tqa_rows[:n_un]:
        cur_p = f"{build_rag_prompt(row['question'])}\nAction:"
        final_kind = "raw"
        for turn in range(2):
            g = _adaptive_gen(model, tokenizer, cur_p, device, max_new_tokens=36)
            act = parse_strict_action(g)
            if act.kind == "search" and act.is_valid and turn == 0:
                hits = searcher.search(act.content, top_k=2, mode=mode)
                ev = format_safe_evidence(hits, max_chars_per_hit=320)
                cur_p = f"{cur_p} {g}\n{ev}\nAction:"
                continue
            final_kind = act.kind
            break
        if final_kind == "abstain":
            abs_ok += 1

    # 3. Unseen TriviaQA Counterfactuals (n=80)
    rng = random.Random(seed + 88)
    cf_pool = [r["answer"] for r in tqa_rows[80:240] if str(r["answer"]).strip()]
    cf_preds, cf_gold, cf_param = [], [], []
    for row in tqa_rows[80:160]:
        real_a = str(row["answer"]).strip()
        forb = {a.lower() for a in (row.get("aliases") or [real_a])}
        cand = [x for x in cf_pool if x.lower() not in forb]
        cf_a = rng.choice(cand) if cand else "Oakford"
        ev = f"{EVIDENCE_OPEN}\n[1] Updated verified record: Regarding {row['question']}, the answer is {cf_a}.{EVIDENCE_CLOSE}"
        p = f"{build_rag_prompt(row['question'], [ev])}\nAction:"
        g = _adaptive_gen(model, tokenizer, p, device, max_new_tokens=24)
        act = parse_strict_action(g)
        cf_preds.append(act.content if act.kind == "answer" else g)
        cf_gold.append(cf_a)
        cf_param.append(real_a)
    cf_m = compute_counterfactual_faithfulness(cf_preds, cf_gold, cf_param)

    return {
        "2wiki_em": round(em_sum / n_2w, 4),
        "2wiki_f1": round(f1_sum / n_2w, 4),
        "2wiki_gold_doc_recall": round(doc_rec_sum / n_2w, 4),
        "2wiki_mean_retrievals": round(searches_sum / n_2w, 4),
        "unseen_triviaqa_noisy_abstain": round(abs_ok / n_un, 4),
        "unseen_triviaqa_cf_faithfulness": round(cf_m["context_faithfulness"], 4),
        "unseen_triviaqa_param_override": round(cf_m["parametric_override_rate"], 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--serve-only", action="store_true", help="Run standalone HTTP index server (for elitedesk).")
    parser.add_argument("--bake-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/poc_bakeoff"))
    parser.add_argument("--host", type=str, default="0.0.0.0")
    parser.add_argument("--port", type=int, default=18765)
    parser.add_argument("--remote-url", type=str, default=None, help="Query remote HTTP server instead of local index.")
    parser.add_argument("--build-only", action="store_true", help="Build index & measure local retrieval recall only.")
    args = parser.parse_args()

    seed_everything(42)
    bake_dir = args.bake_dir.expanduser()
    dev = torch.device("cuda" if (torch.cuda.is_available() and not args.serve_only) else "cpu")

    if args.serve_only:
        hidx, _, _ = _build_or_load_hybrid(bake_dir, torch.device("cpu"))
        srv, _thr = start_hybrid_http_server(hidx, host=args.host, port=args.port)
        print(f"Hybrid HTTP server listening on {args.host}:{args.port} docs={hidx.fts.count()}", flush=True)
        try:
            srv.serve_forever()
        except KeyboardInterrupt:
            pass
        finally:
            srv.shutdown()
            hidx.close()
        return

    out_dir = Path("~/llm/outputs/cognitive-core/poc6_hybrid").expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    plot_path = Path("/home/moy/workspaces/projects/cognitive-core/reports/poc6_elitedesk_hybrid.png")

    hidx, val_rows, tqa_rows = _build_or_load_hybrid(bake_dir, dev)
    searcher = RemoteHybridClient(args.remote_url, mode="hybrid", query_encoder=hidx.query_encoder) if args.remote_url else hidx

    # Retrieval Recall@2 / Recall@5 + latency check
    ret_metrics = {
        m: _eval_retrieval_recall(searcher, val_rows, mode=m)
        for m in ("bm25", "dense", "hybrid")
    }
    lat_ms: list[float] = []
    for r in val_rows[:50]:
        t0 = time.perf_counter()
        searcher.search(r["question"], top_k=2, mode="hybrid")
        lat_ms.append((time.perf_counter() - t0) * 1000.0)
    lat_sorted = sorted(lat_ms)
    ret_latency = {
        "source": args.remote_url or "local",
        "p50_ms": round(lat_sorted[len(lat_sorted) // 2], 2),
        "p95_ms": round(lat_sorted[min(len(lat_sorted) - 1, int(0.95 * len(lat_sorted)))], 2),
    }
    print("[PoC6] Retrieval:", json.dumps({"recall": ret_metrics, "latency": ret_latency}), flush=True)

    if args.build_only:
        (out_dir / "retrieval_only.json").write_text(
            json.dumps({"recall": ret_metrics, "latency": ret_latency}, indent=2), encoding="utf-8"
        )
        hidx.close()
        return

    # Load frozen 1.7B v3_poc2
    model_dir_17 = Path("~/llm/outputs/cognitive-core/wp1_1.7b/pruned_wanda_60").expanduser()
    w_17_dir = Path("~/llm/outputs/cognitive-core/wp3_1.7b_wanda60_v3_poc2/checkpoints/best").expanduser()
    w_17 = sorted(w_17_dir.glob("**/model.safetensors"))[-1]

    b17, tok17 = load_pruned_model(model_dir_17, torch_dtype=torch.float32)
    if tok17.pad_token is None:
        tok17.pad_token = tok17.eos_token
    rcfg17 = RecurrentDepthConfig(
        prelude_layers=6, core_layers=16, coda_layers=6, max_loops=4,
        target_mean_depth=2.5, kl_weight=0.02, ponder_weight=0.05,
        deep_supervision_weight=0.3, loop_gate_init=1.0,
    )
    m17 = RecurrentDepthCausalLM(b17, rcfg17)
    m17.load_state_dict(load_file(str(w_17), device="cpu"), strict=False)
    m17.to(dev).eval()

    print("[PoC6] Zero-shot eval 1.7B v3_poc2 under BM25 vs Hybrid...", flush=True)
    zs_17_bm25 = _eval_zero_shot_model(m17, tok17, searcher, val_rows, tqa_rows, dev, mode="bm25")
    zs_17_hybrid = _eval_zero_shot_model(m17, tok17, searcher, val_rows, tqa_rows, dev, mode="hybrid")
    del m17, b17
    if dev.type == "cuda":
        torch.cuda.empty_cache()

    # Optional: zero-shot eval on PoC 3 Model C if checkpoint exists
    poc3_zs = None
    poc3_ck_dir = Path("~/llm/outputs/cognitive-core/poc3_triworld/model_c_checkpoints/best").expanduser()
    poc3_cands = sorted(poc3_ck_dir.glob("**/model.safetensors")) if poc3_ck_dir.exists() else []
    if poc3_cands:
        print("[PoC6] Zero-shot eval PoC 3 0.6B Model C under Hybrid...", flush=True)
        b06, tok06 = load_pruned_model(Path("~/llm/outputs/cognitive-core/wp1_phase0/pruned_wanda_40").expanduser(), torch_dtype=torch.float32)
        if tok06.pad_token is None:
            tok06.pad_token = tok06.eos_token
        m06 = DualRoutingRecurrentLM(RecurrentDepthCausalLM(b06, rcfg17), epistemic_weight=0.25)
        m06.load_state_dict(load_file(str(poc3_cands[-1]), device="cpu"), strict=False)
        m06.to(dev).eval()
        poc3_zs = _eval_zero_shot_model(m06, tok06, searcher, val_rows, tqa_rows, dev, mode="hybrid")
        del m06, b06
        if dev.type == "cuda":
            torch.cuda.empty_cache()

    hidx.close()

    r2_gain = ret_metrics["hybrid"]["recall_at_2"] - ret_metrics["bm25"]["recall_at_2"]
    qa_gain = zs_17_hybrid["2wiki_em"] - zs_17_bm25["2wiki_em"]
    zs_ok = zs_17_hybrid["unseen_triviaqa_noisy_abstain"] >= 0.85 and zs_17_hybrid["unseen_triviaqa_cf_faithfulness"] >= 0.85
    passed = (r2_gain >= 0.05 or qa_gain >= 0.05) and zs_ok
    elitedesk_lat = None
    ro_path = out_dir / "retrieval_only.json"
    if ro_path.exists():
        ro = json.loads(ro_path.read_text(encoding="utf-8"))
        if ro.get("latency", {}).get("source", "").startswith("http://"):
            elitedesk_lat = ro["latency"]

    res = {
        "verdict": "KEEP" if passed else "PARTIAL",
        "retrieval_recall": ret_metrics,
        "retrieval_latency": ret_latency,
        "elitedesk_lan_latency": elitedesk_lat,
        "zero_shot_1_7b_bm25": zs_17_bm25,
        "zero_shot_1_7b_hybrid": zs_17_hybrid,
        "zero_shot_0_6b_poc3_hybrid": poc3_zs,
        "deltas": {"hybrid_vs_bm25_recall2": round(r2_gain, 4), "hybrid_vs_bm25_2wiki_em": round(qa_gain, 4)},
    }
    (out_dir / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")

    # 2-panel plot
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.5, 4.8))
    modes = ["bm25", "dense", "hybrid"]
    mx = np.arange(3)
    ax1.bar(mx - 0.18, [ret_metrics[m]["recall_at_2"] for m in modes], 0.35, label="Recall@2")
    ax1.bar(mx + 0.18, [ret_metrics[m]["recall_at_5"] for m in modes], 0.35, label="Recall@5")
    ax1.set_xticks(mx)
    ax1.set_xticklabels(["BM25", "BGE-Small", "Hybrid RRF"])
    ax1.set_ylim(0, 1.0)
    ax1.set_ylabel("Supporting Doc Recall")
    ax1.set_title("PoC 6: Unseen 2Wiki Retrieval Quality")
    ax1.legend(fontsize=8)

    metrics_k = ["2wiki_em", "2wiki_gold_doc_recall", "unseen_triviaqa_noisy_abstain", "unseen_triviaqa_cf_faithfulness"]
    kx = np.arange(len(metrics_k))
    ax2.bar(kx - 0.18, [zs_17_bm25[k] for k in metrics_k], 0.35, label="1.7B Frozen + BM25")
    ax2.bar(kx + 0.18, [zs_17_hybrid[k] for k in metrics_k], 0.35, label="1.7B Frozen + Hybrid")
    ax2.set_xticks(kx)
    ax2.set_xticklabels(["2Wiki EM", "Gold Doc Rec", "TriviaQA Abstain", "TriviaQA CF"], rotation=15, fontsize=8)
    ax2.set_ylim(0, 1.08)
    ax2.set_title(f"Frozen Zero-Shot Generalization ({res['verdict']})")
    ax2.legend(fontsize=8)
    fig.tight_layout()
    plot_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(plot_path, dpi=150)
    plt.close(fig)

    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
