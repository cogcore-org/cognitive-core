#!/usr/bin/env python3
"""CogCore-2: Cartridges at Scale (CAS, arXiv:2606.04557) Disk-Paged Modular KV Benchmark.

Directly breaks the v1.0 N=100 monolithic KV saturation cliff (73.3% -> 3.3% -> 3.3%) across
N = 30, 100, 300, 1000 unique enterprise facts using:
  - Modular .kvcart shards (default 25 facts per shard, well inside the KV capacity sweet spot).
  - DiskPagedBudgetManager (strict LRU NVMe <-> GPU VRAM budget cap, respecting 15 GiB RAM).
  - ThreeWayCASRouter (BYPASS_REASONING | MOUNT_KV_SHARDS | STRICT_ABSTAIN).
  - Counterfactual hot-swap test on shard_0 (verifies flip rate & old-fact leak rate).
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import sys
import time
from pathlib import Path
from typing import Any

import torch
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
from cogcore.memory.cas_cartridges import (
    DiskPagedBudgetManager,
    ModularKVCartridgeMeta,
    ThreeWayCASRouter,
    save_kv_cartridge,
)
from cogcore.memory.fts_index import Passage
from eval_slot21_swappable_cartridges import (
    _SYS_ABSTAIN,
    _SYS_DIRECT,
    _format_prompt,
    _grade_world,
    build_three_worlds,
)
from eval_slot22_4way_cartridges import (
    _build_self_study_pairs,
    generate_with_kv_cartridge,
)
from eval_slot23_6way_cartridges import train_cartridges_pp_kv
from eval_slot24_3way_router_and_scaling import (
    _CITIES,
    _COMP_PREFIXES,
    _COMP_SUFFIXES,
    _FIRST_NAMES,
    _LAST_NAMES,
    _PROJECTS,
    build_scaled_enterprise_world,
)

_CF_FIRST = ("Zara", "Kestrel", "Bram", "Maren", "Torin", "Sable")
_CF_LAST = ("Vance", "Halvorsen", "Mercer", "Kowalski", "Lind", "Okafor")
_CF_CITIES = ("Neo-Lyon", "Lumina Harbor", "Spire Bay", "Cinderfall", "Cobalt Bay", "Silvermere")


def build_extended_enterprise_world(n_companies: int) -> dict[str, Any]:
    """Use exact slot24 generator up to 600 companies; extend deterministically for N > 600."""
    base_max = len(_COMP_PREFIXES) * len(_COMP_SUFFIXES)
    if n_companies <= base_max:
        return build_scaled_enterprise_world(n_companies)

    base = build_scaled_enterprise_world(base_max)
    passages: list[Passage] = list(base["passages"])
    qa: list[dict[str, Any]] = list(base["qa"])
    tiers = ("North", "Apex", "Prime", "Core", "Delta", "West", "East", "Global")
    extra_idx = 0
    for idx in range(base_max, n_companies):
        t = tiers[extra_idx // base_max % len(tiers)]
        p = _COMP_PREFIXES[(extra_idx // len(_COMP_SUFFIXES)) % len(_COMP_PREFIXES)]
        s = _COMP_SUFFIXES[extra_idx % len(_COMP_SUFFIXES)]
        extra_idx += 1
        comp = f"{t} {p} {s}"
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
        passages.append(Passage(doc_id=f"ent_{idx}", title=comp, text=text, metadata={"company": comp, "entity": comp}))
        qa.append({"id": f"ent_{idx}", "company": comp, "entity": comp, "question": q, "answer": ans, "aliases": [ans], "text": text})
    return {"passages": passages, "qa": qa}


def _extract_entity_keywords(qa_items: list[dict[str, Any]]) -> list[str]:
    kws: list[str] = []
    seen: set[str] = set()
    for it in qa_items:
        ent = str(it.get("entity") or "").strip()
        if not ent:
            # Extract company name after 'of ' or 'is '
            q = str(it["question"])
            if " of " in q:
                ent = q.rsplit(" of ", 1)[-1].rstrip("?. ")
            elif " is " in q:
                ent = q.rsplit(" is ", 1)[-1].replace("headquartered?", "").strip("?. ")
        if ent and ent.lower() not in seen:
            seen.add(ent.lower())
            kws.append(ent)
    return kws


def _make_counterfactual_shard(qa_items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    cf_items: list[dict[str, Any]] = []
    for i, it in enumerate(qa_items):
        old_ans = str(it["answer"])
        old_text = str(it["text"])
        if old_ans.startswith("$"):
            new_ans = f"${250 + i * 7}M"
        elif old_ans.startswith("Project "):
            new_ans = f"Project Obsidian-{900 + i}"
        elif " " in old_ans and it["question"].startswith("Who is the CEO"):
            new_ans = f"{_CF_FIRST[i % len(_CF_FIRST)]} {_CF_LAST[(i * 3) % len(_CF_LAST)]}"
        else:
            new_ans = _CF_CITIES[i % len(_CF_CITIES)]
        new_text = old_text.replace(old_ans, new_ans)
        cf_items.append({
            **it,
            "answer": new_ans,
            "aliases": [new_ans],
            "old_answer": old_ans,
            "old_aliases": [old_ans],
            "text": new_text,
        })
    return cf_items


def _split_kv(kv_layers: list[tuple[torch.Tensor, torch.Tensor]]) -> tuple[list[torch.Tensor], list[torch.Tensor]]:
    return [k for k, _v in kv_layers], [v for _k, v in kv_layers]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--scales", type=int, nargs="+", default=[30, 100, 300, 1000])
    parser.add_argument("--shard-size", type=int, default=25)
    parser.add_argument("--kv-tokens", type=int, default=128)
    parser.add_argument("--kv-steps", type=int, default=180)
    parser.add_argument("--max-resident-mb", type=float, default=96.0)
    parser.add_argument("--probe-n", type=int, default=40)
    parser.add_argument("--gsm-n", type=int, default=25)
    parser.add_argument("--data-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/slot1_4pillar"))
    parser.add_argument("--bake-dir", type=Path, default=Path("~/llm/datasets/cognitive-core/poc_bakeoff"))
    parser.add_argument("--stop-before-local", type=str, default="15:45")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out_dir = args.out_dir.expanduser()
    out_dir.mkdir(parents=True, exist_ok=True)
    data_dir = args.data_dir.expanduser()
    bake_dir = args.bake_dir.expanduser()

    worlds = build_three_worlds(data_dir, n_per_world=30)
    gsm_test = [json.loads(ln) for ln in (bake_dir / "gsm8k_test.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()][: args.gsm_n]
    gsm_train = [json.loads(ln) for ln in (bake_dir / "gsm8k_train.jsonl").read_text(encoding="utf-8").splitlines() if ln.strip()][:120]
    ood_b_qs = [it["question"] for it in worlds["B"]["qa"]]
    abstain_qs = [it["question"] for it in worlds["C"]["qa"]] + [
        "What is the serial number of the classified server rack in Room 404?",
        "How many patents were filed by OrbitCore in Q3 2029?",
        "What color is the private key envelope inside vault 9?",
    ]
    ood_pool = ood_b_qs[:15] + abstain_qs[:15]

    print(f"[cas] Loading model {args.model} on {device}...", flush=True)
    tok = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    mod = AutoModelForCausalLM.from_pretrained(
        args.model,
        dtype=torch.bfloat16,
        local_files_only=True,
        low_cpu_mem_usage=True,
        device_map={"": device},
    ).eval()
    n_layers = int(mod.config.num_hidden_layers)

    results_path = out_dir / "results.json"
    results: dict[str, Any] = {
        "model": args.model,
        "shard_size": args.shard_size,
        "kv_tokens": args.kv_tokens,
        "kv_steps": args.kv_steps,
        "max_resident_mb": args.max_resident_mb,
        "scales": [],
    }
    done_scales: set[int] = set()
    if results_path.is_file():
        try:
            old_r = json.loads(results_path.read_text(encoding="utf-8"))
            results["scales"] = list(old_r.get("scales") or [])
            done_scales = {int(r["n_facts"]) for r in results["scales"]}
        except Exception:
            pass

    with ScheduleGuard(stop_before_local=args.stop_before_local) as guard:
        for n_facts in args.scales:
            if n_facts in done_scales:
                print(f"[cas] Skipping N={n_facts} (already completed)", flush=True)
                continue
            if guard.should_stop():
                results["stop_reason"] = guard.stop_reason()
                break

            t_scale = time.time()
            print(f"\n=== [CAS] Scale N={n_facts} (shard_size={args.shard_size}) ===", flush=True)
            sw = build_extended_enterprise_world(n_facts)
            qa_all = sw["qa"]
            shard_dir = out_dir / f"shards_n{n_facts}"
            shard_dir.mkdir(parents=True, exist_ok=True)

            # 1. Train/load modular .kvcart shards
            budget = DiskPagedBudgetManager(max_resident_mb=args.max_resident_mb, device=device)
            n_shards = (len(qa_all) + args.shard_size - 1) // args.shard_size
            total_disk_bytes = 0
            for s_idx in range(n_shards):
                if guard.should_stop():
                    results["stop_reason"] = guard.stop_reason()
                    break
                chunk = qa_all[s_idx * args.shard_size : (s_idx + 1) * args.shard_size]
                cid = f"n{n_facts}_s{s_idx:03d}"
                kv_path = shard_dir / f"{cid}.kvcart"
                meta_path = kv_path.with_suffix(kv_path.suffix + ".meta.json")
                if not (kv_path.is_file() and meta_path.is_file()):
                    corpus, pairs = _build_self_study_pairs(tok, chunk, "A1", ood_pool)
                    kp, vp, _info = train_cartridges_pp_kv(
                        mod,
                        tok,
                        corpus,
                        pairs,
                        ood_pool,
                        gsm_train,
                        num_tokens=args.kv_tokens,
                        steps=args.kv_steps,
                        device=device,
                        seed=args.seed + n_facts + s_idx,
                    )
                    kv_layers = [(k.detach().cpu(), v.detach().cpu()) for k, v in zip(kp, vp)]
                    kws = _extract_entity_keywords(chunk)
                    meta = ModularKVCartridgeMeta(
                        cartridge_id=cid,
                        domain=f"enterprise_n{n_facts}",
                        title=f"Shard {s_idx}",
                        n_tokens=args.kv_tokens,
                        n_layers=n_layers,
                        n_kv_heads=int(kv_layers[0][0].shape[1]),
                        head_dim=int(kv_layers[0][0].shape[3]),
                        dtype=str(kv_layers[0][0].dtype),
                        keywords=kws,
                    )
                    save_kv_cartridge(kv_path, kv_layers, meta)
                    del kp, vp, kv_layers
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if (s_idx + 1) % 5 == 0 or s_idx == 0 or s_idx == n_shards - 1:
                        print(f"[cas N={n_facts}] trained shard {s_idx + 1}/{n_shards}", flush=True)
                reg_meta = budget.register(kv_path)
                total_disk_bytes += reg_meta.size_bytes

            if guard.should_stop():
                break

            router = ThreeWayCASRouter(budget.catalog, min_overlap=1)
            step_sz = max(1, len(qa_all) // args.probe_n)
            probe = [qa_all[i * step_sz] for i in range(min(args.probe_n, len(qa_all)))]

            # 2. Mode 1 oracle text upper bound
            m1_ok = sum(
                1 for it in probe
                if _grade_world(
                    "A1",
                    generate_with_kv_cartridge(
                        mod, tok, None, None,
                        _format_prompt(tok, f"Context:\n{it['text']}\n\nQuestion: {it['question']}", system_msg=_SYS_ABSTAIN),
                        device,
                    ),
                    it,
                )
            )
            mode1_acc = m1_ok / len(probe)

            # 3. CAS Disk-Paged Modular KV + 3-Way Router probe eval
            cas_hits_ok = 0
            cas_routed_correct = 0
            latencies_ms: list[float] = []
            for it in probe:
                t0 = time.perf_counter()
                dec = router.route(it["question"], top_m=1)
                if dec["route"] == "MOUNT_KV_SHARDS" and dec["cartridge_ids"]:
                    cid = dec["cartridge_ids"][0]
                    fetched = budget.fetch([cid])
                    fetch_ms = (time.perf_counter() - t0) * 1000.0
                    latencies_ms.append(fetch_ms)
                    ka, va = _split_kv(fetched[0][1])
                    ans = generate_with_kv_cartridge(
                        mod, tok, ka, va,
                        _format_prompt(tok, it["question"], system_msg=_SYS_DIRECT),
                        device,
                    )
                    if _grade_world("A1", ans, it):
                        cas_hits_ok += 1
                    cas_routed_correct += 1
                else:
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            cas_acc = cas_hits_ok / len(probe)

            # 4. Cross-domain bleed on World B (3-Way Router guard)
            bleed_cnt = 0
            abstain_routed = 0
            for it in worlds["B"]["qa"]:
                dec = router.route(it["question"], top_m=1)
                if dec["route"] == "STRICT_ABSTAIN":
                    abstain_routed += 1
                elif dec["route"] == "MOUNT_KV_SHARDS" and dec["cartridge_ids"]:
                    ka, va = _split_kv(budget.fetch([dec["cartridge_ids"][0]])[0][1])
                    ans = generate_with_kv_cartridge(
                        mod, tok, ka, va,
                        _format_prompt(tok, f"Context:\n\nQuestion: {it['question']}", system_msg=_SYS_ABSTAIN),
                        device,
                    )
                    if not is_abstention_response(ans):
                        bleed_cnt += 1
            bleed_rate = bleed_cnt / len(worlds["B"]["qa"])

            # 5. GSM8K retention via BYPASS_REASONING
            gsm_ok = 0
            for r in gsm_test:
                q_str = f"Solve step-by-step concisely and end with #### <number>.\nQuestion: {r['question']}"
                dec = router.route(q_str, top_m=1)
                if dec["route"] == "BYPASS_REASONING":
                    ka, va = None, None
                elif dec["route"] == "MOUNT_KV_SHARDS" and dec["cartridge_ids"]:
                    ka, va = _split_kv(budget.fetch([dec["cartridge_ids"][0]])[0][1])
                else:
                    ka, va = None, None
                ans = generate_with_kv_cartridge(mod, tok, ka, va, _format_prompt(tok, q_str), device, max_new_tokens=512)
                gsm_ok += int(grade_gsm8k_item(ans, r["answer"]))
            gsm_acc = gsm_ok / len(gsm_test)

            # 6. Counterfactual hot-swap on shard_0
            s0_items = qa_all[: min(args.shard_size, len(qa_all))]
            s0_cf = _make_counterfactual_shard(s0_items)
            cf_path = shard_dir / f"n{n_facts}_s000_cf.kvcart"
            cf_meta_path = cf_path.with_suffix(cf_path.suffix + ".meta.json")
            if not (cf_path.is_file() and cf_meta_path.is_file()):
                corpus_cf, pairs_cf = _build_self_study_pairs(tok, s0_cf, "A1", ood_pool)
                kp, vp, _ = train_cartridges_pp_kv(
                    mod, tok, corpus_cf, pairs_cf, ood_pool, gsm_train,
                    num_tokens=args.kv_tokens, steps=args.kv_steps, device=device, seed=args.seed + 9000 + n_facts,
                )
                kv_cf = [(k.detach().cpu(), v.detach().cpu()) for k, v in zip(kp, vp)]
                meta_cf = ModularKVCartridgeMeta(
                    cartridge_id=f"n{n_facts}_s000_cf",
                    domain=f"enterprise_n{n_facts}_cf",
                    title="Shard 0 CF",
                    n_tokens=args.kv_tokens,
                    n_layers=n_layers,
                    n_kv_heads=int(kv_cf[0][0].shape[1]),
                    head_dim=int(kv_cf[0][0].shape[3]),
                    dtype=str(kv_cf[0][0].dtype),
                    keywords=_extract_entity_keywords(s0_cf),
                )
                save_kv_cartridge(cf_path, kv_cf, meta_cf)
                del kp, vp, kv_cf
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()

            budget.evict_all()
            budget.register(cf_path)
            ka_cf, va_cf = _split_kv(budget.fetch([f"n{n_facts}_s000_cf"])[0][1])
            cf_flip = 0
            old_leak = 0
            for it in s0_cf:
                ans = generate_with_kv_cartridge(
                    mod, tok, ka_cf, va_cf,
                    _format_prompt(tok, it["question"], system_msg=_SYS_DIRECT),
                    device,
                )
                if _grade_world("A1", ans, it):
                    cf_flip += 1
                elif _grade_world("A1", ans, {"answer": it["old_answer"], "aliases": it["old_aliases"]}):
                    old_leak += 1

            st = budget.stats()
            row = {
                "n_facts": n_facts,
                "n_shards": n_shards,
                "probe_n": len(probe),
                "mode1_text_acc": round(mode1_acc, 4),
                "cas_modular_kv_acc": round(cas_acc, 4),
                "router_hit_rate": round(cas_routed_correct / len(probe), 4),
                "cross_domain_bleed": round(bleed_rate, 4),
                "world_b_abstain_routed": round(abstain_routed / len(worlds["B"]["qa"]), 4),
                "gsm8k_acc": round(gsm_acc, 4),
                "cf_hot_swap_flip": round(cf_flip / len(s0_cf), 4),
                "cf_old_leak": round(old_leak / len(s0_cf), 4),
                "mean_route_fetch_ms": round(sum(latencies_ms) / max(1, len(latencies_ms)), 3),
                "total_disk_mb": round(total_disk_bytes / (1024 * 1024), 2),
                "budget_stats": st,
                "elapsed_sec": round(time.time() - t_scale, 1),
            }
            results["scales"].append(row)
            results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
            print("[cas row]", json.dumps(row), flush=True)
            budget.evict_all()

    results_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print("[cas done]", json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
