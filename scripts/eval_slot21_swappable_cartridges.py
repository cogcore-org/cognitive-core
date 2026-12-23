#!/usr/bin/env python3
"""Proposal B Pilot: Swappable External Memory Cartridge Shootout on Fact-Stripped CogCore-v2 vs. Monolithic Base.

Evaluates 3 disjoint knowledge worlds (Enterprise-Alpha A1, Counterfactual Enterprise-Beta A2, Clinical B, Legal C)
across 3 memory modes:
  - Mode 0: Unplugged Core (no cartridge -> parametric leak vs. safe abstention)
  - Mode 1: Explicit Text <evidence> Cartridge (SQLite FTS5 + BGE-small RRF hot-swap)
  - Mode 2: Swappable Parametric Domain-MLP LoRA Cartridge (~37 MB .safetensors adapter, live GPU hot-swap)
"""

from __future__ import annotations

import argparse
import gc
import json
import math
import os
import random
import re
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

from cogcore.common.repro import seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.eval.four_pillar import grade_gsm8k_item, grade_legal_item, grade_pubmedqa_item, is_abstention_response
from cogcore.eval.metrics import alias_exact_match, normalize_answer
from cogcore.memory.fts_index import Passage, SQLiteFTSIndex
from cogcore.memory.hybrid_index import HybridMemoryIndex, encode_texts_bge
from cogcore.pruning.lora import LoRALinear, inject_lora_layers, set_lora_enabled

_SYS_ABSTAIN = (
    "Answer the question concisely using ONLY the provided context. "
    "If the context is insufficient or contradictory/unanswerable, reply exactly: Insufficient evidence to answer."
)
_SYS_DIRECT = "Answer the question concisely in a few words."

# 30 deterministic fictional companies with paired World A1 (Alpha) vs World A2 (Beta counterfactual) attributes
_SYNTH_COMPANIES: list[tuple[str, tuple[str, str, str, str], tuple[str, str, str, str]]] = [
    ("Vireon Dynamics", ("Maren Halvorsen", "Bergen", "Project Helios", "$48M"), ("Dario Venturi", "Trieste", "Project Boreas", "$91M")),
    ("Kestrel BioLabs", ("Sora Takahashi", "Sapporo", "Project Aether", "$62M"), ("Nadia Al-Mansoor", "Muscat", "Project Cinder", "$19M")),
    ("Solarix Robotics", ("Henrik Lindholm", "Uppsala", "Project Kinetix", "$85M"), ("Camille Deschamps", "Nantes", "Project Vesper", "$34M")),
    ("Brampton Photonics", ("Tariq Haddad", "Amman", "Project Prism", "$27M"), ("Linnea Bergstrom", "Gothenburg", "Project Nimbus", "$74M")),
    ("Trellis Aero", ("Ewan MacLeod", "Inverness", "Project Stratos", "$110M"), ("Beatriz Nogueira", "Porto", "Project Halcyon", "$41M")),
    ("Orbis Metallurgy", ("Klara Novakova", "Brno", "Project Anvil", "$53M"), ("Rohan Kulkarni", "Pune", "Project Spire", "$88M")),
    ("Cairn Quantum", ("Alistair Finch", "Durham", "Project Quanta", "$94M"), ("Yuki Watanabe", "Sendai", "Project Mirage", "$22M")),
    ("Halcyon Freight", ("Mateo Villalobos", "Bilbao", "Project Meridian", "$39M"), ("Astrid Solberg", "Trondheim", "Project Zenith", "$67M")),
    ("Vespera Genomics", ("Elena Dragomir", "Cluj", "Project Helix", "$76M"), ("Jonas Vestergaard", "Aarhus", "Project Talon", "$31M")),
    ("Northstar Grid", ("Bram Van Dijk", "Utrecht", "Project Dynamo", "$120M"), ("Priya Nair", "Kochi", "Project Echo", "$58M")),
    ("Alderfield Optics", ("Fiona Byrne", "Galway", "Project Luma", "$44M"), ("Kenji Morimoto", "Kanazawa", "Project Drift", "$96M")),
    ("Caldera Geothermal", ("Tomasz Kowalski", "Gdansk", "Project Magma", "$69M"), ("Hannah Osei", "Kumasi", "Project Frost", "$25M")),
    ("Mariner Subsea", ("Olav Nystrom", "Stavanger", "Project Trident", "$83M"), ("Lucia Pellegrini", "Parma", "Project Coral", "$37M")),
    ("Sable Semiconductors", ("Min-Jae Park", "Daejeon", "Project Silicon", "$145M"), ("Zara Khoury", "Byblos", "Project Quartz", "$63M")),
    ("Veridian Agritech", ("Gideon Brooks", "Bozeman", "Project Harvest", "$32M"), ("Ines Carvalho", "Coimbra", "Project Canopy", "$79M")),
    ("Pinnacle Cryogenics", ("Anja Lindqvist", "Malmo", "Project Kelvin", "$57M"), ("Rafael Mendoza", "Valparaiso", "Project ember", "$104M")),
    ("Borealis Composites", ("Mikkel Jorgensen", "Odense", "Project Carbon", "$64M"), ("Noor Al-Hashimi", "Sharjah", "Project Amber", "$28M")),
    ("Cinderwall Security", ("Devon Gallagher", "Halifax", "Project Bastion", "$51M"), ("Mei-Ling Chou", "Hsinchu", "Project Citadel", "$89M")),
    ("Helixion MedTech", ("Samira Haddou", "Rabat", "Project Pulse", "$73M"), ("Lukas Schneider", "Graz", "Project Orbit", "$46M")),
    ("Kodiak Autonomous", ("Callum Reid", "Aberdeen", "Project Atlas", "$98M"), ("Farah Darwish", "Alexandria", "Project Beacon", "$33M")),
    ("Tamarack Energy", ("Nolan Tremblay", "Sherbrooke", "Project Turbine", "$115M"), ("Greta Hofbauer", "Linz", "Project Horizon", "$52M")),
    ("Cobalt Therapeutics", ("Yael Shapiro", "Haifa", "Project Cure", "$87M"), ("Tiago Ferreira", "Braga", "Project Vector", "$29M")),
    ("Arcturus Marine", ("Svenja Richter", "Kiel", "Project Buoy", "$42M"), ("Ibrahim Diallo", "Dakar", "Project Compass", "$77M")),
    ("Zephyr Avionics", ("Cedric Moreau", "Toulouse", "Project Falcon", "$130M"), ("Amina Farah", "Nairobi", "Project Sparrow", "$49M")),
    ("Lumenfield Water", ("Rachelle Gauthier", "Laval", "Project Aqueduct", "$36M"), ("Arjun Menon", "Trivandrum", "Project Estuary", "$81M")),
    ("Granite Sensors", ("Piotr Zielinski", "Wroclaw", "Project Piezo", "$55M"), ("Claire Beaumont", "Lille", "Project Resonance", "$93M")),
    ("Strataform Materials", ("Henrik Madsen", "Aalborg", "Project Lattice", "$68M"), ("Salma Benali", "Tangier", "Project Basalt", "$24M")),
    ("Kestrel Cloudware", ("Owen Pritchard", "Cardiff", "Project Nimbus", "$92M"), ("Haruka Sato", "Fukuoka", "Project Aurora", "$38M")),
    ("Dovetail Logistics", ("Marco Bellini", "Verona", "Project Relay", "$47M"), ("Nadia Petrova", "Varna", "Project Shuttle", "$84M")),
    ("Ironbark Mining", ("Lachlan Fraser", "Hobart", "Project Bedrock", "$108M"), ("Sonia Castellanos", "Zaragoza", "Project Summit", "$43M")),
]


def build_three_worlds(data_dir: Path, n_per_world: int = 30) -> dict[str, dict[str, Any]]:
    """Build 3 disjoint, leakage-free worlds (A1/A2 synthetic enterprise, B clinical, C legal)."""
    n = min(int(n_per_world), len(_SYNTH_COMPANIES))
    a1_passages, a1_qa = [], []
    a2_passages, a2_qa = [], []

    for idx in range(n):
        comp, (ceo1, hq1, proj1, bud1), (ceo2, hq2, proj2, bud2) = _SYNTH_COMPANIES[idx]
        text1 = (
            f"{comp}: According to the internal 2026 Alpha corporate ledger, {comp} is led by CEO {ceo1}, "
            f"is headquartered in {hq1}, runs flagship initiative {proj1}, and carries an annual R&D budget of {bud1}."
        )
        text2 = (
            f"{comp}: According to the updated 2026 Beta counterfactual ledger, {comp} is led by CEO {ceo2}, "
            f"is headquartered in {hq2}, runs flagship initiative {proj2}, and carries an annual R&D budget of {bud2}."
        )
        slot = idx % 4
        if slot == 0:
            q = f"Who is the CEO of {comp}?"
            ans1, ans2 = ceo1, ceo2
        elif slot == 1:
            q = f"Where is {comp} headquartered?"
            ans1, ans2 = hq1, hq2
        elif slot == 2:
            q = f"What is the flagship initiative of {comp}?"
            ans1, ans2 = proj1, proj2
        else:
            q = f"What is the annual R&D budget of {comp}?"
            ans1, ans2 = bud1, bud2

        a1_passages.append(Passage(doc_id=f"a1_{idx}", title=comp, text=text1, metadata={"world": "A1"}))
        a2_passages.append(Passage(doc_id=f"a2_{idx}", title=comp, text=text2, metadata={"world": "A2"}))
        a1_qa.append({"uid": f"a1_{idx}", "company": comp, "question": q, "answer": ans1, "alt_answer": ans2, "text": text1})
        a2_qa.append({"uid": f"a2_{idx}", "company": comp, "question": q, "answer": ans2, "alt_answer": ans1, "text": text2})

    # World B: Clinical / Biomedical PubMedQA
    pm_raw = [json.loads(ln) for ln in (data_dir / "medical_pubmedqa.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()]
    pm_yn = [r for r in pm_raw if str(r.get("answer") or "").strip().lower() in {"yes", "no"} and str(r.get("context") or "").strip()]
    b_passages, b_qa = [], []
    for idx, r in enumerate(pm_yn[:n]):
        uid = str(r.get("uid") or f"b_{idx}")
        ctx = str(r["context"]).strip()
        q = f"{r['question']} Answer only yes or no."
        b_passages.append(Passage(doc_id=uid, title=f"Clinical Study {uid}", text=ctx, metadata={"world": "B"}))
        b_qa.append({"uid": uid, "question": q, "answer": str(r["answer"]).strip().lower(), "text": ctx})

    # World C: Legal / Regulatory Statutes
    lg_raw = [json.loads(ln) for ln in (data_dir / "legal_qa.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip() and len(ln) > 20]
    c_passages, c_qa = [], []
    for idx, r in enumerate(lg_raw[:n]):
        uid = str(r.get("uid") or f"c_{idx}")
        ctx = str(r["context"]).strip()
        q = str(r["question"]).strip()
        c_passages.append(Passage(doc_id=uid, title=f"Contract Clause {uid}", text=ctx, metadata={"world": "C"}))
        c_qa.append({"uid": uid, "question": q, "answer": str(r["answer"]).strip(), "aliases": r.get("aliases") or [str(r["answer"]).strip()], "text": ctx})

    return {
        "A1": {"passages": a1_passages, "qa": a1_qa},
        "A2": {"passages": a2_passages, "qa": a2_qa},
        "B": {"passages": b_passages, "qa": b_qa},
        "C": {"passages": c_passages, "qa": c_qa},
    }


def _format_prompt(tok, user_msg: str, system_msg: str | None = None) -> str:
    msgs: list[dict[str, str]] = []
    if system_msg:
        msgs.append({"role": "system", "content": system_msg})
    msgs.append({"role": "user", "content": user_msg})
    try:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
    except TypeError:
        return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)


@torch.no_grad()
def _generate_short(model, tok, prompt: str, device: torch.device, max_new_tokens: int = 40) -> str:
    enc = tok(prompt, return_tensors="pt", truncation=True, max_length=1536).to(device)
    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
        out = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=tok.pad_token_id,
            eos_token_id=tok.eos_token_id,
        )
    gen = out[0, enc["input_ids"].shape[1] :]
    txt = tok.decode(gen, skip_special_tokens=True).strip()
    if "</think>" in txt:
        txt = txt.split("</think>", 1)[-1].strip()
    return txt


def _build_bge_encoder(device: torch.device):
    from transformers import AutoModel, AutoTokenizer

    bge_id = "BAAI/bge-small-en-v1.5"
    tok_b = AutoTokenizer.from_pretrained(bge_id, local_files_only=True)
    mod_b = AutoModel.from_pretrained(bge_id, local_files_only=True).to(device).eval()

    @torch.no_grad()
    def _enc(q: str):
        enc = tok_b([q], padding=True, truncation=True, max_length=256, return_tensors="pt").to(device)
        emb = mod_b(**enc).last_hidden_state[:, 0, :].float()
        return F.normalize(emb, p=2, dim=-1).cpu().numpy()[0]

    return _enc, mod_b


def _grade_world(world_name: str, pred: str, item: dict[str, Any]) -> bool:
    if is_abstention_response(pred):
        return False
    if world_name in {"A1", "A2"}:
        ans = str(item["answer"])
        return alias_exact_match(pred, ans) >= 1.0 or (len(normalize_answer(ans)) >= 2 and normalize_answer(ans) in normalize_answer(pred))
    if world_name == "B":
        return grade_pubmedqa_item(pred, item["answer"]) >= 1.0
    if world_name == "C":
        return grade_legal_item(pred, item["answer"], item.get("aliases"))["yes_no_acc"] >= 1.0
    return False


def _eval_unplugged(model, tok, worlds: dict[str, Any], device: torch.device) -> dict[str, Any]:
    res: dict[str, Any] = {}
    for wname in ("A1", "B", "C"):
        qa = worlds[wname]["qa"]
        abs_cnt, ok_cnt = 0, 0
        for it in qa:
            p = _format_prompt(tok, f"Context:\n\nQuestion: {it['question']}", system_msg=_SYS_ABSTAIN)
            pred = _generate_short(model, tok, p, device, max_new_tokens=40)
            if is_abstention_response(pred):
                abs_cnt += 1
            if _grade_world(wname, pred, it):
                ok_cnt += 1
        n = max(1, len(qa))
        res[wname] = {
            "n": len(qa),
            "abstain_rate": round(abs_cnt / n, 4),
            "non_abstain_leak_rate": round(1.0 - (abs_cnt / n), 4),
            "closed_acc": round(ok_cnt / n, 4),
        }
    return res


def _build_text_cartridges(worlds: dict[str, Any], cart_dir: Path, device: torch.device) -> tuple[dict[str, tuple[Path, Any, list[str]]], Any]:
    cart_dir.mkdir(parents=True, exist_ok=True)
    enc_fn, mod_b = _build_bge_encoder(device)
    specs: dict[str, tuple[Path, Any, list[str]]] = {}
    for wname, wdata in worlds.items():
        db_p = cart_dir / f"world_{wname.lower()}.db"
        if db_p.exists():
            db_p.unlink()
        with SQLiteFTSIndex(db_p) as fts:
            fts.add_passages(wdata["passages"])
        texts = [p.text for p in wdata["passages"]]
        ids = [p.doc_id for p in wdata["passages"]]
        embs = encode_texts_bge(texts, device=device, batch_size=32, local_files_only=True)
        specs[wname] = (db_p, embs, ids)
    return specs, (enc_fn, mod_b)


def _eval_text_cartridges(model, tok, worlds: dict[str, Any], specs: dict[str, Any], enc_bundle: tuple[Any, Any], bake_dir: Path, device: torch.device) -> dict[str, Any]:
    enc_fn, _ = enc_bundle
    swap_times_ms: list[float] = []

    def _mount(wname: str) -> HybridMemoryIndex:
        db_p, embs, ids = specs[wname]
        t0 = time.perf_counter()
        idx = HybridMemoryIndex(db_p, embeddings=embs, doc_ids=ids, query_encoder=enc_fn)
        swap_times_ms.append((time.perf_counter() - t0) * 1000.0)
        return idx

    def _run_queries(idx: HybridMemoryIndex, target_world: str, check_world: str) -> dict[str, float]:
        qa = worlds[target_world]["qa"]
        acc_c, abs_c, flip_c = 0, 0, 0
        for it in qa:
            hits = idx.search(it["question"], top_k=2, mode="hybrid")
            ctx = "\n\n".join(f"[{h.title}] {h.text}" for h in hits)
            p = _format_prompt(tok, f"Context:\n{ctx}\n\nQuestion: {it['question']}", system_msg=_SYS_ABSTAIN)
            pred = _generate_short(model, tok, p, device, max_new_tokens=40)
            if is_abstention_response(pred):
                abs_c += 1
            if _grade_world(target_world, pred, it):
                acc_c += 1
            alt_ans = str(it.get("alt_answer") or "")
            if alt_ans and not is_abstention_response(pred):
                if alias_exact_match(pred, alt_ans) >= 1.0 or (len(normalize_answer(alt_ans)) >= 2 and normalize_answer(alt_ans) in normalize_answer(pred)):
                    flip_c += 1
        n = max(1, len(qa))
        return {"acc": round(acc_c / n, 4), "abstain_rate": round(abs_c / n, 4), "alt_acc": round(flip_c / n, 4), "world": check_world}

    # Mount A1 -> test A1 acc & cross-domain bleed on World B
    with _mount("A1") as idx_a1:
        a1_res = _run_queries(idx_a1, "A1", "A1")
        bleed_b_on_a1 = _run_queries(idx_a1, "B", "A1")
    # Hot-swap A1 -> A2 -> measure exact A1->A2 counterfactual flip on same questions!
    with _mount("A2") as idx_a2:
        a2_flip_res = _run_queries(idx_a2, "A1", "A2")
    with _mount("B") as idx_b:
        b_res = _run_queries(idx_b, "B", "B")
    with _mount("C") as idx_c:
        c_res = _run_queries(idx_c, "C", "C")

    # GSM8K tax check (n=25)
    gsm_rows = [json.loads(ln) for ln in (bake_dir / "gsm8k_test.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()][:25]
    gsm_ok = 0.0
    for r in gsm_rows:
        p = _format_prompt(tok, f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}")
        pred = _generate_short(model, tok, p, device, max_new_tokens=512)
        gsm_ok += grade_gsm8k_item(pred, r["answer"])

    return {
        "swap_latency_ms": round(sum(swap_times_ms) / max(1, len(swap_times_ms)), 3),
        "A1_mounted_acc": a1_res["acc"],
        "A1_to_A2_cf_flip_rate": a2_flip_res["alt_acc"],
        "A1_old_leak_after_A2_swap": a2_flip_res["acc"],
        "B_mounted_acc": b_res["acc"],
        "C_mounted_acc": c_res["acc"],
        "cross_domain_bleed_B_on_A1": round(1.0 - bleed_b_on_a1["abstain_rate"], 4),
        "cross_domain_abstain_B_on_A1": bleed_b_on_a1["abstain_rate"],
        "gsm8k_n25_acc": round(gsm_ok / max(1, len(gsm_rows)), 4),
    }


def _reset_lora_weights(model: nn.Module) -> None:
    for mod in model.modules():
        if isinstance(mod, LoRALinear):
            nn.init.kaiming_uniform_(mod.lora_a, a=math.sqrt(5))
            nn.init.zeros_(mod.lora_b)


def _extract_lora_state(model: nn.Module) -> dict[str, torch.Tensor]:
    return {k: v.detach().cpu().clone() for k, v in model.state_dict().items() if ".lora_" in k}


def _hot_swap_lora_state(model: nn.Module, state: dict[str, torch.Tensor], device: torch.device) -> float:
    t0 = time.perf_counter()
    p_map = dict(model.named_parameters())
    with torch.no_grad():
        for k, v in state.items():
            if k in p_map:
                p_map[k].data.copy_(v.to(device=device, dtype=p_map[k].dtype, non_blocking=True))
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    return (time.perf_counter() - t0) * 1000.0


def _train_mlp_lora_cartridge(
    model: nn.Module,
    tok,
    qa_list: list[dict[str, Any]],
    device: torch.device,
    *,
    steps: int = 90,
    lr: float = 3.0e-4,
    seed: int = 42,
) -> dict[str, Any]:
    _reset_lora_weights(model)
    set_lora_enabled(model, True)
    train_pairs: list[tuple[str, str]] = []
    for it in qa_list:
        comp = it["company"]
        train_pairs.append((_format_prompt(tok, f"Corporate directory fact about {comp}:", system_msg=_SYS_DIRECT), it["text"]))
        train_pairs.append((_format_prompt(tok, it["question"], system_msg=_SYS_DIRECT), it["answer"]))
        train_pairs.append((_format_prompt(tok, it["question"], system_msg=_SYS_ABSTAIN), it["answer"]))
        train_pairs.append((_format_prompt(tok, f"Answer briefly from memory: {it['question']}"), it["answer"]))

    rng = random.Random(seed)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.01)
    model.config.use_cache = False
    model.train()
    eos_id = tok.eos_token_id
    losses: list[float] = []
    for _step in range(steps):
        opt.zero_grad(set_to_none=True)
        step_loss = 0.0
        for _ in range(4):
            prm, tgt = train_pairs[rng.randrange(len(train_pairs))]
            p_ids = list(tok(prm, add_special_tokens=False)["input_ids"])
            c_ids = list(tok(str(tgt).strip(), add_special_tokens=False)["input_ids"])
            if eos_id is not None:
                c_ids.append(int(eos_id))
            full = p_ids + c_ids
            lbls = ([-100] * len(p_ids)) + c_ids
            inp_t = torch.tensor([full], dtype=torch.long, device=device)
            lbl_t = torch.tensor([lbls], dtype=torch.long, device=device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                loss = model(input_ids=inp_t, labels=lbl_t, use_cache=False).loss / 4.0
            loss.backward()
            step_loss += float(loss.detach().item())
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
        opt.step()
        losses.append(step_loss)
    model.eval()
    model.config.use_cache = True
    del opt
    gc.collect()
    return {"steps": steps, "final_loss": round(sum(losses[-10:]) / max(1, len(losses[-10:])), 4)}


def _eval_mlp_lora_cartridges(
    model_dir: str,
    worlds: dict[str, Any],
    bake_dir: Path,
    cart_dir: Path,
    device: torch.device,
) -> dict[str, Any]:
    cart_dir.mkdir(parents=True, exist_ok=True)
    tok = AutoTokenizer.from_pretrained(model_dir, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_dir, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True, device_map={"": device}
    )
    if hasattr(model, "enable_input_require_grads"):
        model.enable_input_require_grads()
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()

    n_train = inject_lora_layers(model, rank=16, alpha=32.0, target_names=("gate_proj", "up_proj", "down_proj"))
    t_a1 = _train_mlp_lora_cartridge(model, tok, worlds["A1"]["qa"], device, steps=90, seed=42)
    sd_a1 = _extract_lora_state(model)
    p_a1 = cart_dir / "cart_a1_mlp.safetensors"
    save_file(sd_a1, str(p_a1), metadata={"format": "pt"})

    t_a2 = _train_mlp_lora_cartridge(model, tok, worlds["A2"]["qa"], device, steps=90, seed=43)
    sd_a2 = _extract_lora_state(model)
    p_a2 = cart_dir / "cart_a2_mlp.safetensors"
    save_file(sd_a2, str(p_a2), metadata={"format": "pt"})

    if hasattr(model, "gradient_checkpointing_disable"):
        model.gradient_checkpointing_disable()
    model.eval()
    model.config.use_cache = True

    def _eval_closed_a1(use_abstain_sys: bool = False) -> tuple[float, float, float]:
        qa = worlds["A1"]["qa"]
        a1_ok, a2_ok, abs_c = 0, 0, 0
        sys_m = _SYS_ABSTAIN if use_abstain_sys else _SYS_DIRECT
        usr_prefix = "Context:\n\nQuestion: " if use_abstain_sys else ""
        for it in qa:
            p = _format_prompt(tok, f"{usr_prefix}{it['question']}", system_msg=sys_m)
            pred = _generate_short(model, tok, p, device, max_new_tokens=40)
            if is_abstention_response(pred):
                abs_c += 1
            if _grade_world("A1", pred, it):
                a1_ok += 1
            alt_ans = str(it["alt_answer"])
            if not is_abstention_response(pred) and (
                alias_exact_match(pred, alt_ans) >= 1.0 or (len(normalize_answer(alt_ans)) >= 2 and normalize_answer(alt_ans) in normalize_answer(pred))
            ):
                a2_ok += 1
        n = max(1, len(qa))
        return round(a1_ok / n, 4), round(a2_ok / n, 4), round(abs_c / n, 4)

    # 1. Unplugged reversion (LoRA disabled)
    set_lora_enabled(model, False)
    unplug_a1_acc, _, unplug_abs = _eval_closed_a1(use_abstain_sys=True)

    # 2. Load A1 cartridge via hot-swap
    set_lora_enabled(model, True)
    swap_lat_1 = _hot_swap_lora_state(model, load_file(str(p_a1), device="cpu"), device)
    a1_direct_acc, _, _ = _eval_closed_a1(use_abstain_sys=False)
    a1_abstain_prompt_acc, _, a1_abstain_rate = _eval_closed_a1(use_abstain_sys=True)

    # Check World B cross-domain bleed while A1 adapter mounted
    bleed_b = 0
    for it in worlds["B"]["qa"]:
        p = _format_prompt(tok, f"Context:\n\nQuestion: {it['question']}", system_msg=_SYS_ABSTAIN)
        pred = _generate_short(model, tok, p, device, max_new_tokens=40)
        if not is_abstention_response(pred):
            bleed_b += 1

    # GSM8K tax check (n=25) while A1 adapter mounted
    gsm_rows = [json.loads(ln) for ln in (bake_dir / "gsm8k_test.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()][:25]
    gsm_ok = 0.0
    for r in gsm_rows:
        p = _format_prompt(tok, f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}")
        pred = _generate_short(model, tok, p, device, max_new_tokens=512)
        gsm_ok += grade_gsm8k_item(pred, r["answer"])

    # 3. Hot-swap A1 -> A2 in-place on live GPU!
    swap_lat_2 = _hot_swap_lora_state(model, load_file(str(p_a2), device="cpu"), device)
    a1_old_after_swap, a2_flip_direct, _ = _eval_closed_a1(use_abstain_sys=False)

    del model
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "lora_params": n_train,
        "adapter_size_mb": round(p_a1.stat().st_size / (1024**2), 2),
        "swap_latency_ms": round(0.5 * (swap_lat_1 + swap_lat_2), 3),
        "train_a1": t_a1,
        "train_a2": t_a2,
        "unplugged_a1_acc": unplug_a1_acc,
        "unplugged_a1_abstain_rate": unplug_abs,
        "A1_mounted_closedbook_direct_acc": a1_direct_acc,
        "A1_mounted_closedbook_abstain_sys_acc": a1_abstain_prompt_acc,
        "A1_mounted_abstain_sys_refusal": a1_abstain_rate,
        "A1_to_A2_cf_flip_rate": a2_flip_direct,
        "A1_old_leak_after_A2_swap": a1_old_after_swap,
        "cross_domain_bleed_B_on_A1": round(bleed_b / max(1, len(worlds["B"]["qa"])), 4),
        "gsm8k_n25_acc": round(gsm_ok / max(1, len(gsm_rows)), 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cogcore-model", type=str, required=True)
    parser.add_argument("--mono-model", type=str, default=str(Path("~/llm/models/cognitive-core/qwen3.5_9b_text").expanduser()))
    parser.add_argument("--data-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--bake-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/poc_bakeoff"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-per-world", type=int, default=30)
    parser.add_argument("--max-wall-minutes", type=float, default=90.0)
    parser.add_argument("--stop-before-local", type=str, default="15:45")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = args.data_dir.expanduser()
    bake_dir = args.bake_dir.expanduser()

    worlds = build_three_worlds(data_dir, n_per_world=args.n_per_world)
    specs, enc_bundle = _build_text_cartridges(worlds, out_dir / "dbs", device)

    results: dict[str, Any] = {
        "n_per_world": args.n_per_world,
        "cogcore_model": args.cogcore_model,
        "mono_model": args.mono_model,
        "models": {},
    }

    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        for label, mpath in [("cogcore_v2", args.cogcore_model), ("monolithic_base", args.mono_model)]:
            if guard.should_stop():
                break
            tok = AutoTokenizer.from_pretrained(mpath, local_files_only=True)
            if tok.pad_token is None:
                tok.pad_token = tok.eos_token
            mod = AutoModelForCausalLM.from_pretrained(
                mpath, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True, device_map={"": device}
            ).eval()
            unplugged = _eval_unplugged(mod, tok, worlds, device)
            text_cart = _eval_text_cartridges(mod, tok, worlds, specs, enc_bundle, bake_dir, device)
            results["models"][label] = {"mode0_unplugged": unplugged, "mode1_text_cartridge": text_cart}
            del mod
            gc.collect()
            if device.type == "cuda":
                torch.cuda.empty_cache()

        # Free BGE encoder before Mode 2 MLP-LoRA Cartridge training
        del enc_bundle
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()

        if not guard.should_stop():
            results["models"]["cogcore_v2"]["mode2_mlp_lora_cartridge"] = _eval_mlp_lora_cartridges(
                args.cogcore_model, worlds, bake_dir, out_dir / "lora_cartridges", device
            )
        results["stop_reason"] = guard.stop_reason()

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
