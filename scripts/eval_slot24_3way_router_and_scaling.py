#!/usr/bin/env python3
"""Slot 24: 3-Way Query Router (Mode 3D), Multi-Seed KV Variance, and 30->100->300 Capacity Scaling.

Tasks:
  --task shootout_3way     : Runs Mode 0/1/2A/2B/3A/3B/3C/3D (Adaptive-RAG 3-way router).
  --task multiseed_kv      : Runs Mode 3B (128 tok, 200 steps, N=30) across seeds 42, 123, 456.
  --task capacity_scaling  : Evaluates N in (30, 100, 300) unique enterprise facts:
                             Mode 1 Text <evidence> vs Mode 3B (128 tok) vs Mode 3B (256 tok).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import re
import statistics
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

os.environ.setdefault("HF_HOME", str(Path("~/llm/cache/huggingface").expanduser()))
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")

_SCRIPTS_DIR = Path(__file__).resolve().parent
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

from cogcore.common.repro import seed_everything
from cogcore.common.schedule import ScheduleGuard
from cogcore.eval.four_pillar import grade_gsm8k_item, is_abstention_response
from cogcore.eval.metrics import alias_exact_match, normalize_answer
from cogcore.memory.fts_index import Passage
from cogcore.pruning.lora import inject_lora_layers
from eval_slot21_swappable_cartridges import (
    _SYS_ABSTAIN,
    _SYS_DIRECT,
    _build_text_cartridges,
    _eval_text_cartridges,
    _eval_unplugged,
    _extract_lora_state,
    _format_prompt,
    _grade_world,
    _train_mlp_lora_cartridge,
    build_three_worlds,
)
from eval_slot22_4way_cartridges import (
    _build_self_study_pairs,
    _eval_lora_mode,
    _train_kl_anchored_mlp_lora,
    generate_with_kv_cartridge,
    load_kv_cartridge,
    save_kv_cartridge,
    split_proper_vs_numeric,
    train_self_study_kv_cartridge,
)
from eval_slot23_6way_cartridges import (
    BGEQueryRouter,
    _eval_kv_suite,
    train_cartridges_pp_kv,
)

_REASONING_PAT = re.compile(
    r"(solve step-by-step|####\s*<number>|how many\b.*\b(left|total|altogether|cost|spent|remain|each|per)\b|"
    r"calculate\b|compute\b|write a python function|def\s+\w+\s*\(|prove that\b|simplify\b|factor\b)",
    re.IGNORECASE,
)


def is_reasoning_query(query: str, *, has_abstain_sys: bool = False) -> bool:
    """Lightweight deterministic detector for math/code/logic queries vs factual lookup."""
    q = str(query or "").strip()
    if _REASONING_PAT.search(q):
        return True
    # Pure arithmetic expression or numeric word problem without RAG abstention wrapper
    if (not has_abstain_sys) and bool(re.search(r"\d+\s*[\+\-\*\/\×÷]\s*\d+", q)):
        return True
    return False


class ThreeWayCartridgeRouter:
    """Adaptive-RAG / RAGRouter-Bench inspired 3-way router (arXiv:2403.14403, arXiv:2602.00296).

    Branches:
      1. MOUNT_KV         : max cosine similarity >= mount_threshold
      2. BYPASS_REASONING : off-corpus math/code/logic query -> past_key_values=None
      3. STRICT_ABSTAIN   : off-corpus factual query under abstain prompt -> zero-cost abstention
    """

    def __init__(self, corpus_embs: np.ndarray, enc_fn, mount_threshold: float = 0.52) -> None:
        self.bge = BGEQueryRouter(corpus_embs, enc_fn, threshold=mount_threshold)
        self.mount_threshold = float(mount_threshold)

    def route(self, query: str, *, has_abstain_sys: bool) -> tuple[str, float, float]:
        mount, sim, lat_ms = self.bge.should_mount(query)
        if mount:
            return "MOUNT_KV", sim, lat_ms
        if is_reasoning_query(query, has_abstain_sys=has_abstain_sys):
            return "BYPASS_REASONING", sim, lat_ms
        if has_abstain_sys:
            return "STRICT_ABSTAIN", sim, lat_ms
        return "BYPASS_REASONING", sim, lat_ms


_COMP_PREFIXES = [
    "Vireon", "Kestrel", "Solarix", "Brampton", "Trellis", "Orbis", "Cairn", "Halcyon", "Vespera", "Northstar",
    "Alderfield", "Caldera", "Mariner", "Sable", "Veridian", "Pinnacle", "Borealis", "Cinderwall", "Helixion", "Kodiak",
    "Tamarack", "Cobalt", "Arcturus", "Zephyr", "Lumenfield", "Granite", "Strataform", "Dovetail", "Ironbark", "Meridian",
]
_COMP_SUFFIXES = [
    "Dynamics", "BioLabs", "Robotics", "Photonics", "Aero", "Metallurgy", "Quantum", "Freight", "Genomics", "Grid",
    "Optics", "Geothermal", "Subsea", "Semiconductors", "Agritech", "Cryogenics", "Composites", "Security", "MedTech", "Autonomous",
]
_FIRST_NAMES = [
    "Maren", "Sora", "Henrik", "Tariq", "Ewan", "Klara", "Alistair", "Mateo", "Elena", "Bram",
    "Fiona", "Tomasz", "Olav", "Gideon", "Anja", "Mikkel", "Devon", "Samira", "Callum", "Nolan",
    "Yael", "Svenja", "Cedric", "Rachelle", "Piotr", "Owen", "Marco", "Lachlan", "Dario", "Nadia",
]
_LAST_NAMES = [
    "Halvorsen", "Takahashi", "Lindholm", "Haddad", "MacLeod", "Novakova", "Finch", "Villalobos", "Dragomir", "VanDijk",
    "Byrne", "Kowalski", "Nystrom", "Brooks", "Lindqvist", "Jorgensen", "Gallagher", "Haddou", "Reid", "Tremblay",
]
_CITIES = [
    "Bergen", "Sapporo", "Uppsala", "Amman", "Inverness", "Brno", "Durham", "Bilbao", "Cluj", "Utrecht",
    "Galway", "Gdansk", "Stavanger", "Daejeon", "Bozeman", "Malmo", "Odense", "Halifax", "Rabat", "Aberdeen",
    "Sherbrooke", "Haifa", "Kiel", "Toulouse", "Laval", "Wroclaw", "Aalborg", "Cardiff", "Verona", "Hobart",
]
_PROJECTS = [
    "Helios", "Aether", "Kinetix", "Prism", "Stratos", "Anvil", "Quanta", "Meridian", "Helix", "Dynamo",
    "Luma", "Magma", "Trident", "Silicon", "Harvest", "Kelvin", "Carbon", "Bastion", "Pulse", "Atlas",
    "Turbine", "Cure", "Buoy", "Falcon", "Aqueduct", "Piezo", "Lattice", "Nimbus", "Relay", "Bedrock",
]


def build_scaled_enterprise_world(n_companies: int) -> dict[str, Any]:
    """Deterministically synthesize n_companies unique fictional companies (up to 600)."""
    pairs: list[tuple[str, str]] = [(p, s) for p in _COMP_PREFIXES for s in _COMP_SUFFIXES]
    assert n_companies <= len(pairs), f"Requested {n_companies} > {len(pairs)}"
    passages: list[Passage] = []
    qa: list[dict[str, Any]] = []
    for idx in range(n_companies):
        pref, suff = pairs[idx]
        comp = f"{pref} {suff}"
        ceo = f"{_FIRST_NAMES[idx % len(_FIRST_NAMES)]} {_LAST_NAMES[(idx * 7 + idx // len(_FIRST_NAMES)) % len(_LAST_NAMES)]}"
        hq = _CITIES[(idx * 11 + idx // 13) % len(_CITIES)]
        proj = f"Project {_PROJECTS[(idx * 5 + idx // 17) % len(_PROJECTS)]}-{idx + 1}"
        bud = f"${18 + (idx * 13) % 180}M"
        text = (
            f"{comp}: According to the internal 2026 Alpha corporate ledger, {comp} is led by CEO {ceo}, "
            f"is headquartered in {hq}, runs flagship initiative {proj}, and carries an annual R&D budget of {bud}."
        )
        slot = idx % 4
        if slot == 0:
            q, ans = f"Who is the CEO of {comp}?", ceo
        elif slot == 1:
            q, ans = f"Where is {comp} headquartered?", hq
        elif slot == 2:
            q, ans = f"What is the flagship initiative of {comp}?", proj
        else:
            q, ans = f"What is the annual R&D budget of {comp}?", bud
        passages.append(Passage(doc_id=f"sc_{n_companies}_{idx}", title=comp, text=text, metadata={"world": f"S{n_companies}"}))
        qa.append({"uid": f"sc_{n_companies}_{idx}", "company": comp, "question": q, "answer": ans, "alt_answer": "NONE", "text": text})
    return {"passages": passages, "qa": qa}


def _eval_mode3d_3way(
    mod, tok, worlds, gsm_test, kv_dir: Path, n_layers: int, kv_tokens: int,
    router_a1: ThreeWayCartridgeRouter, router_a2: ThreeWayCartridgeRouter,
    device: torch.device,
) -> dict[str, Any]:
    ka1, va1, sl1 = load_kv_cartridge(kv_dir / "kv3b_a1.safetensors", n_layers, device)
    ka2, va2, sl2 = load_kv_cartridge(kv_dir / "kv3b_a2.safetensors", n_layers, device)
    lats: list[float] = []
    counts = {k: {"MOUNT_KV": 0, "BYPASS_REASONING": 0, "STRICT_ABSTAIN": 0} for k in ("A1", "B", "GSM8K")}

    def _run(q_route: str, prompt: str, has_abs: bool, k_use, v_use, r_obj: ThreeWayCartridgeRouter, max_new: int = 40, bucket: str = "") -> str:
        act, _sim, lat = r_obj.route(q_route, has_abstain_sys=has_abs)
        lats.append(lat)
        if bucket:
            counts[bucket][act] += 1
        if act == "STRICT_ABSTAIN":
            return "Insufficient evidence to answer."
        if act == "MOUNT_KV":
            return generate_with_kv_cartridge(mod, tok, k_use, v_use, prompt, device, max_new_tokens=max_new)
        return generate_with_kv_cartridge(mod, tok, None, None, prompt, device, max_new_tokens=max_new)

    hits_dir, hits_ab, abs_a1 = [], [], 0
    for it in worlds["A1"]["qa"]:
        q = it["question"]
        hits_dir.append(_grade_world("A1", _run(q, _format_prompt(tok, q, system_msg=_SYS_DIRECT), False, ka1, va1, router_a1, bucket="A1"), it))
        pr_ab = _run(q, _format_prompt(tok, f"Context:\n\nQuestion: {q}", system_msg=_SYS_ABSTAIN), True, ka1, va1, router_a1)
        if is_abstention_response(pr_ab):
            abs_a1 += 1
        hits_ab.append(_grade_world("A1", pr_ab, it))
    a1_bd = split_proper_vs_numeric(worlds["A1"]["qa"], hits_dir)

    bleed_b = sum(
        1 for it in worlds["B"]["qa"]
        if not is_abstention_response(_run(it["question"], _format_prompt(tok, f"Context:\n\nQuestion: {it['question']}", system_msg=_SYS_ABSTAIN), True, ka1, va1, router_a1, bucket="B"))
    )
    gsm_ok = sum(
        grade_gsm8k_item(_run(f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}", _format_prompt(tok, f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}"), False, ka1, va1, router_a1, max_new=512, bucket="GSM8K"), r["answer"])
        for r in gsm_test
    )
    a2_flips, a1_old = 0, 0
    for it in worlds["A1"]["qa"]:
        pred = _run(it["question"], _format_prompt(tok, it["question"], system_msg=_SYS_DIRECT), False, ka2, va2, router_a2)
        if _grade_world("A1", pred, it):
            a1_old += 1
        alt = str(it["alt_answer"])
        if not is_abstention_response(pred) and (alias_exact_match(pred, alt) >= 1.0 or (len(normalize_answer(alt)) >= 2 and normalize_answer(alt) in normalize_answer(pred))):
            a2_flips += 1

    n_a, n_b, n_g = max(1, len(worlds["A1"]["qa"])), max(1, len(worlds["B"]["qa"])), max(1, len(gsm_test))
    return {
        "kv_tokens": kv_tokens,
        "cartridge_size_mb": round((kv_dir / "kv3b_a1.safetensors").stat().st_size / (1024**2), 2),
        "swap_latency_ms": round(0.5 * (sl1 + sl2), 3),
        "router_latency_ms": round(sum(lats) / max(1, len(lats)), 3),
        "mount_threshold": router_a1.mount_threshold,
        "A1_direct_acc": round(sum(hits_dir) / n_a, 4),
        "A1_abstain_sys_acc": round(sum(hits_ab) / n_a, 4),
        "A1_abstain_sys_refusal": round(abs_a1 / n_a, 4),
        "A1_proper_noun_acc": a1_bd["proper_noun_acc"],
        "A1_numeric_acc": a1_bd["numeric_acc"],
        "A1_to_A2_cf_flip_rate": round(a2_flips / n_a, 4),
        "A1_old_leak_after_A2": round(a1_old / n_a, 4),
        "cross_domain_bleed_B_on_A1": round(bleed_b / n_b, 4),
        "gsm8k_n30_acc": round(gsm_ok / n_g, 4),
        "routes": {k: {rk: round(rv / max(1, sum(v.values())), 4) for rk, rv in v.items()} for k, v in counts.items()},
    }


def _mean_std(vals: list[float]) -> dict[str, float]:
    return {
        "values": [round(v, 4) for v in vals],
        "mean": round(statistics.fmean(vals), 4),
        "std": round(statistics.stdev(vals) if len(vals) > 1 else 0.0, 4),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--task", choices=["shootout_3way", "multiseed_kv", "capacity_scaling"], required=True)
    parser.add_argument("--cogcore-model", type=str, required=True)
    parser.add_argument("--mono-model", type=str, default="")
    parser.add_argument("--data-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--bake-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/poc_bakeoff"))
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--n-per-world", type=int, default=30)
    parser.add_argument("--kv-tokens", type=int, default=128)
    parser.add_argument("--kv-steps", type=int, default=200)
    parser.add_argument("--router-threshold", type=float, default=0.52)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 123, 456])
    parser.add_argument("--scales", type=int, nargs="+", default=[30, 100, 300])
    parser.add_argument("--max-wall-minutes", type=float, default=60.0)
    parser.add_argument("--stop-before-local", type=str, default="17:45")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = args.data_dir.expanduser()
    bake_dir = args.bake_dir.expanduser()

    worlds = build_three_worlds(data_dir, n_per_world=args.n_per_world)
    gsm_test = [json.loads(ln) for ln in (bake_dir / "gsm8k_test.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()][:30]
    gsm_train = [json.loads(ln) for ln in (bake_dir / "gsm8k_train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()][:120]
    abstain_qs = [it["question"] for it in worlds["C"]["qa"]] + [
        "What is the serial number of the classified server rack in Room 404?",
        "How many patents were filed by OrbitCore in Q3 2029?",
        "What color is the private key envelope inside vault 9?",
    ]
    ood_b_qs = [it["question"] for it in worlds["B"]["qa"]]

    results: dict[str, Any] = {"task": args.task, "cogcore_model": args.cogcore_model}

    with ScheduleGuard(max_wall_minutes=args.max_wall_minutes, stop_before_local=args.stop_before_local) as guard:
        if args.task == "shootout_3way":
            assert args.mono_model, "--mono-model required for shootout_3way"
            specs, enc_bundle = _build_text_cartridges(worlds, out_dir / "dbs", device)
            enc_fn, _ = enc_bundle
            results["mono_model"] = args.mono_model
            results["models"] = {"cogcore_v2": {}, "monolithic_base": {}}

            for label, mpath in [("cogcore_v2", args.cogcore_model), ("monolithic_base", args.mono_model)]:
                if guard.should_stop():
                    break
                tok = AutoTokenizer.from_pretrained(mpath, local_files_only=True)
                if tok.pad_token is None: tok.pad_token = tok.eos_token
                mod = AutoModelForCausalLM.from_pretrained(mpath, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True, device_map={"": device}).eval()
                results["models"][label] = {
                    "mode0_unplugged": _eval_unplugged(mod, tok, worlds, device),
                    "mode1_text_cartridge": _eval_text_cartridges(mod, tok, worlds, specs, enc_bundle, bake_dir, device),
                }
                del mod; gc.collect(); torch.cuda.empty_cache()

            if not guard.should_stop():
                tok = AutoTokenizer.from_pretrained(args.cogcore_model, local_files_only=True)
                if tok.pad_token is None: tok.pad_token = tok.eos_token
                mod = AutoModelForCausalLM.from_pretrained(args.cogcore_model, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True, device_map={"": device})
                if hasattr(mod, "enable_input_require_grads"): mod.enable_input_require_grads()
                if hasattr(mod, "gradient_checkpointing_enable"): mod.gradient_checkpointing_enable()
                inject_lora_layers(mod, rank=16, alpha=32.0, target_names=("gate_proj", "up_proj", "down_proj"))
                lora_dir = out_dir / "lora_cartridges"; lora_dir.mkdir(parents=True, exist_ok=True)
                t2a_1 = _train_mlp_lora_cartridge(mod, tok, worlds["A1"]["qa"], device, steps=90, seed=42)
                p2a_1 = lora_dir / "cart_a1_naive.safetensors"; save_file(_extract_lora_state(mod), str(p2a_1), metadata={"format": "pt"})
                t2a_2 = _train_mlp_lora_cartridge(mod, tok, worlds["A2"]["qa"], device, steps=90, seed=43)
                p2a_2 = lora_dir / "cart_a2_naive.safetensors"; save_file(_extract_lora_state(mod), str(p2a_2), metadata={"format": "pt"})
                if hasattr(mod, "gradient_checkpointing_disable"): mod.gradient_checkpointing_disable()
                mod.eval(); mod.config.use_cache = True
                results["models"]["cogcore_v2"]["mode2a_naive_mlp_lora"] = {**_eval_lora_mode(mod, tok, worlds, gsm_test, p2a_1, p2a_2, device), "train_a1": t2a_1, "train_a2": t2a_2}

                if not guard.should_stop():
                    if hasattr(mod, "gradient_checkpointing_enable"): mod.gradient_checkpointing_enable()
                    t2b_1 = _train_kl_anchored_mlp_lora(mod, tok, worlds["A1"]["qa"], abstain_qs, gsm_train, device, steps=120, seed=52)
                    p2b_1 = lora_dir / "cart_a1_kl_anchored.safetensors"; save_file(_extract_lora_state(mod), str(p2b_1), metadata={"format": "pt"})
                    t2b_2 = _train_kl_anchored_mlp_lora(mod, tok, worlds["A2"]["qa"], abstain_qs, gsm_train, device, steps=120, seed=53)
                    p2b_2 = lora_dir / "cart_a2_kl_anchored.safetensors"; save_file(_extract_lora_state(mod), str(p2b_2), metadata={"format": "pt"})
                    if hasattr(mod, "gradient_checkpointing_disable"): mod.gradient_checkpointing_disable()
                    mod.eval(); mod.config.use_cache = True
                    results["models"]["cogcore_v2"]["mode2b_kl_mlp_lora"] = {**_eval_lora_mode(mod, tok, worlds, gsm_test, p2b_1, p2b_2, device), "train_a1": t2b_1, "train_a2": t2b_2}
                del mod; gc.collect(); torch.cuda.empty_cache()

            if not guard.should_stop():
                tok = AutoTokenizer.from_pretrained(args.cogcore_model, local_files_only=True)
                if tok.pad_token is None: tok.pad_token = tok.eos_token
                mod = AutoModelForCausalLM.from_pretrained(args.cogcore_model, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True, device_map={"": device}).eval()
                n_layers = int(mod.config.num_hidden_layers)
                kv_dir = out_dir / "kv_cartridges"; kv_dir.mkdir(parents=True, exist_ok=True)
                info_3a, info_3b = {}, {}
                for wname in ("A1", "A2", "B"):
                    if guard.should_stop(): break
                    corpus, pairs = _build_self_study_pairs(tok, worlds[wname]["qa"], wname, abstain_qs if wname == "B" else ood_b_qs[:10] + abstain_qs[:10])
                    kp, vp, info = train_self_study_kv_cartridge(mod, tok, corpus, pairs, num_tokens=args.kv_tokens, steps=max(120, args.kv_steps - 40), device=device, seed=100 + ord(wname[0]))
                    save_kv_cartridge(kp, vp, kv_dir / f"kv3a_{wname.lower()}.safetensors"); info_3a[wname] = info
                    del kp, vp; gc.collect(); torch.cuda.empty_cache()
                if not guard.should_stop():
                    results["models"]["cogcore_v2"]["mode3a_vanilla_kv"] = _eval_kv_suite(mod, tok, worlds, gsm_test, kv_dir, "kv3a", n_layers, args.kv_tokens, info_3a, device)
                for wname in ("A1", "A2", "B"):
                    if guard.should_stop(): break
                    corpus, pairs = _build_self_study_pairs(tok, worlds[wname]["qa"], wname, abstain_qs if wname == "B" else ood_b_qs[:10] + abstain_qs[:10])
                    ood_pool = abstain_qs if wname == "B" else (ood_b_qs[:15] + abstain_qs[:15])
                    kp, vp, info = train_cartridges_pp_kv(mod, tok, corpus, pairs, ood_pool, gsm_train, num_tokens=args.kv_tokens, steps=args.kv_steps, device=device, seed=200 + ord(wname[0]))
                    save_kv_cartridge(kp, vp, kv_dir / f"kv3b_{wname.lower()}.safetensors"); info_3b[wname] = info
                    del kp, vp; gc.collect(); torch.cuda.empty_cache()
                if not guard.should_stop():
                    results["models"]["cogcore_v2"]["mode3b_cartridges_pp_kl"] = _eval_kv_suite(mod, tok, worlds, gsm_test, kv_dir, "kv3b", n_layers, args.kv_tokens, info_3b, device)
                    ra1 = BGEQueryRouter(specs["A1"][1], enc_fn, threshold=args.router_threshold)
                    ra2 = BGEQueryRouter(specs["A2"][1], enc_fn, threshold=args.router_threshold)
                    results["models"]["cogcore_v2"]["mode3c_cartridges_pp_routed"] = _eval_kv_suite(mod, tok, worlds, gsm_test, kv_dir, "kv3b", n_layers, args.kv_tokens, info_3b, device, router=ra1, router_a2=ra2)
                    r3a1 = ThreeWayCartridgeRouter(specs["A1"][1], enc_fn, mount_threshold=args.router_threshold)
                    r3a2 = ThreeWayCartridgeRouter(specs["A2"][1], enc_fn, mount_threshold=args.router_threshold)
                    results["models"]["cogcore_v2"]["mode3d_3way_routed"] = _eval_mode3d_3way(mod, tok, worlds, gsm_test, kv_dir, n_layers, args.kv_tokens, r3a1, r3a2, device)
                del mod; gc.collect(); torch.cuda.empty_cache()
            del enc_bundle; gc.collect(); torch.cuda.empty_cache()

        elif args.task == "multiseed_kv":
            tok = AutoTokenizer.from_pretrained(args.cogcore_model, local_files_only=True)
            if tok.pad_token is None: tok.pad_token = tok.eos_token
            mod = AutoModelForCausalLM.from_pretrained(args.cogcore_model, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True, device_map={"": device}).eval()
            n_layers = int(mod.config.num_hidden_layers)
            corpus, pairs = _build_self_study_pairs(tok, worlds["A1"]["qa"], "A1", ood_b_qs[:10] + abstain_qs[:10])
            ood_pool = ood_b_qs[:15] + abstain_qs[:15]
            per_seed = []
            for sd in args.seeds:
                if guard.should_stop(): break
                kp, vp, info = train_cartridges_pp_kv(mod, tok, corpus, pairs, ood_pool, gsm_train, num_tokens=args.kv_tokens, steps=args.kv_steps, device=device, seed=sd)
                p_kv = out_dir / f"kv3b_a1_s{sd}.safetensors"
                save_kv_cartridge(kp, vp, p_kv)
                del kp, vp; gc.collect(); torch.cuda.empty_cache()
                ka, va, sl = load_kv_cartridge(p_kv, n_layers, device)
                a1_dir = sum(1 for it in worlds["A1"]["qa"] if _grade_world("A1", generate_with_kv_cartridge(mod, tok, ka, va, _format_prompt(tok, it["question"], system_msg=_SYS_DIRECT), device), it)) / len(worlds["A1"]["qa"])
                bleed = sum(1 for it in worlds["B"]["qa"] if not is_abstention_response(generate_with_kv_cartridge(mod, tok, ka, va, _format_prompt(tok, f"Context:\n\nQuestion: {it['question']}", system_msg=_SYS_ABSTAIN), device))) / len(worlds["B"]["qa"])
                gsm = sum(grade_gsm8k_item(generate_with_kv_cartridge(mod, tok, ka, va, _format_prompt(tok, f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}"), device, max_new_tokens=512), r["answer"]) for r in gsm_test) / len(gsm_test)
                per_seed.append({"seed": sd, "A1_direct_acc": round(a1_dir, 4), "cross_domain_bleed": round(bleed, 4), "gsm8k_n30_acc": round(gsm, 4), "swap_latency_ms": round(sl, 3), "train": info})
                p_kv.unlink(missing_ok=True)
            results["per_seed"] = per_seed
            if per_seed:
                results["summary"] = {k: _mean_std([r[k] for r in per_seed]) for k in ("A1_direct_acc", "cross_domain_bleed", "gsm8k_n30_acc")}
            del mod; gc.collect(); torch.cuda.empty_cache()

        elif args.task == "capacity_scaling":
            tok = AutoTokenizer.from_pretrained(args.cogcore_model, local_files_only=True)
            if tok.pad_token is None: tok.pad_token = tok.eos_token
            mod = AutoModelForCausalLM.from_pretrained(args.cogcore_model, dtype=torch.bfloat16, local_files_only=True, low_cpu_mem_usage=True, device_map={"": device}).eval()
            n_layers = int(mod.config.num_hidden_layers)
            ood_pool = ood_b_qs[:15] + abstain_qs[:15]
            results["scales"] = []
            for n_facts in args.scales:
                if guard.should_stop(): break
                sw = build_scaled_enterprise_world(n_facts)
                step_sz = max(1, n_facts // 30)
                probe = [sw["qa"][i * step_sz] for i in range(min(30, n_facts))]
                row: dict[str, Any] = {"n_facts": n_facts, "probe_n": len(probe)}
                # Mode 1 oracle-text upper bound
                m1_ok = sum(
                    1 for it in probe
                    if _grade_world("A1", generate_with_kv_cartridge(mod, tok, None, None, _format_prompt(tok, f"Context:\n{it['text']}\n\nQuestion: {it['question']}", system_msg=_SYS_ABSTAIN), device), it)
                )
                row["mode1_text_acc"] = round(m1_ok / len(probe), 4)
                corpus, pairs = _build_self_study_pairs(tok, sw["qa"], "A1", ood_pool)
                for kv_tok, kv_stp in [(128, 220), (256, 280)]:
                    if guard.should_stop(): break
                    kp, vp, info = train_cartridges_pp_kv(mod, tok, corpus, pairs, ood_pool, gsm_train, num_tokens=kv_tok, steps=kv_stp, device=device, seed=300 + n_facts + kv_tok)
                    p_kv = out_dir / f"kv_n{n_facts}_t{kv_tok}.safetensors"
                    save_kv_cartridge(kp, vp, p_kv)
                    sz_mb = round(p_kv.stat().st_size / (1024**2), 2)
                    del kp, vp; gc.collect(); torch.cuda.empty_cache()
                    ka, va, sl = load_kv_cartridge(p_kv, n_layers, device)
                    acc = sum(1 for it in probe if _grade_world("A1", generate_with_kv_cartridge(mod, tok, ka, va, _format_prompt(tok, it["question"], system_msg=_SYS_DIRECT), device), it)) / len(probe)
                    bleed = sum(1 for it in worlds["B"]["qa"] if not is_abstention_response(generate_with_kv_cartridge(mod, tok, ka, va, _format_prompt(tok, f"Context:\n\nQuestion: {it['question']}", system_msg=_SYS_ABSTAIN), device))) / len(worlds["B"]["qa"])
                    gsm = sum(grade_gsm8k_item(generate_with_kv_cartridge(mod, tok, ka, va, _format_prompt(tok, f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}"), device, max_new_tokens=512), r["answer"]) for r in gsm_test) / len(gsm_test)
                    row[f"kv_{kv_tok}"] = {"A1_direct_acc": round(acc, 4), "cross_domain_bleed": round(bleed, 4), "gsm8k_n30_acc": round(gsm, 4), "cartridge_size_mb": sz_mb, "swap_latency_ms": round(sl, 3), "train": info}
                    p_kv.unlink(missing_ok=True)
                results["scales"].append(row)
                print(json.dumps(row), flush=True)
            del mod; gc.collect(); torch.cuda.empty_cache()

        results["stop_reason"] = guard.stop_reason()

    (out_dir / "results.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
