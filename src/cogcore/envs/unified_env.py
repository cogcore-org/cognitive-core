"""Unified multi-turn verifiable environment E for WP3 RLVR."""

from __future__ import annotations

import hashlib
import random
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Sequence

import torch

from cogcore.eval.phase0_data import load_phase0_suite
from cogcore.envs.protocol_strict import (
    escape_evidence_text,
    format_safe_evidence,
    parse_strict_action,
)
from cogcore.envs.verifier import RewardBreakdown, RewardConfig, grade_episode
from cogcore.memory.fts_index import SQLiteFTSIndex
from cogcore.memory.protocol import build_rag_prompt


@dataclass(slots=True)
class UnifiedEpisodeItem:
    uid: str
    task: str  # "hotpot_live" | "unanswerable" | "counterfactual" | "graph_walk" | "fsm_walk"
    difficulty: int
    prompt: str
    answer: str
    aliases: list[str] = field(default_factory=list)
    is_unanswerable: bool = False
    parametric_answer: str | None = None
    requires_search_before_abstain: bool = False
    gold_doc_titles: list[str] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _make_directed_graph_walk(uid: str, hops: int, rng: random.Random) -> UnifiedEpisodeItem:
    """Directed random graph walk with branching/distractor edges (breaks 8-cycle positional shortcut)."""
    nodes = list("ABCDEFGH")
    rng.shuffle(nodes)
    path = nodes[: hops + 1]
    rest = nodes[hops + 1 :]

    edges: list[str] = [f"{path[i]}->{path[i + 1]}" for i in range(hops)]
    # Add distractor edges on unused vertices (pointing into path or forming separate chains), keeping out-deg <= 1 on path.
    for idx, src in enumerate(rest):
        dst = rest[(idx + 1) % len(rest)] if (idx + 1 < len(rest) and rng.random() < 0.5) else rng.choice(path[:hops])
        if dst != src:
            edges.append(f"{src}->{dst}")
    # Also allow an optional terminal continuation from path[hops] so final node isn't uniquely a sink.
    sink_candidates = [x for x in nodes if x != path[hops]]
    if sink_candidates and rng.random() < 0.7:
        edges.append(f"{path[hops]}->{rng.choice(sink_candidates)}")
    rng.shuffle(edges)

    prompt = (
        f"Follow exactly {hops} hops starting from {path[0]} and output <answer>node</answer>.\n"
        f"Graph: {'; '.join(edges)}.\n"
        f"Action:"
    )
    ans = path[-1]
    return UnifiedEpisodeItem(
        uid=uid,
        task="graph_walk",
        difficulty=hops,
        prompt=prompt,
        answer=ans,
        aliases=[ans],
        is_unanswerable=False,
    )


def _make_fsm_walk_rl(uid: str, hops: int, rng: random.Random) -> UnifiedEpisodeItem:
    state_names = list("ABCDEF")
    rules: list[str] = []
    trans: dict[tuple[str, str], str] = {}
    for s in state_names:
        nxt0, nxt1 = rng.sample([x for x in state_names if x != s], 2)
        trans[(s, "0")] = nxt0
        trans[(s, "1")] = nxt1
        rules.append(f"({s},0)->{nxt0}")
        rules.append(f"({s},1)->{nxt1}")
    rng.shuffle(rules)

    start = rng.choice(state_names)
    bits = [rng.choice(["0", "1"]) for _ in range(hops)]
    cur = start
    for b in bits:
        cur = trans[(cur, b)]

    prompt = (
        f"Simulate the state machine starting at {start} on bits {' '.join(bits)} and output <answer>state</answer>.\n"
        f"Rules: {'; '.join(rules)}.\n"
        f"Action:"
    )
    return UnifiedEpisodeItem(
        uid=uid,
        task="fsm_walk",
        difficulty=hops,
        prompt=prompt,
        answer=cur,
        aliases=[cur],
        is_unanswerable=False,
    )


def _reconstruct_gold_titles(search_query: str | None, unique_titles: Sequence[str]) -> list[str]:
    """Recover exact supporting passage titles from concatenated HotpotQA search_query strings."""
    q = " ".join(str(search_query or "").split())
    if not q:
        return []
    cands = sorted({t for t in unique_titles if t and t in q}, key=len, reverse=True)
    if not cands:
        return []

    def _dfs(pos: int) -> list[str] | None:
        while pos < len(q) and q[pos] == " ":
            pos += 1
        if pos >= len(q):
            return []
        for t in cands:
            if q.startswith(t, pos):
                nxt = pos + len(t)
                if nxt == len(q) or q[nxt] == " ":
                    rest = _dfs(nxt)
                    if rest is not None:
                        return [t] + rest
        return None

    exact = _dfs(0)
    if exact:
        return list(dict.fromkeys(exact))

    picked: list[str] = []
    rem = q
    for t in cands:
        if len(t) >= 4 and t in rem:
            picked.append(t)
            rem = rem.replace(t, " ", 1)
    return list(dict.fromkeys(picked))


def _split_list(items: list[Any], eval_fraction: float, seed: int) -> tuple[list[Any], list[Any]]:
    copy = list(items)
    random.Random(seed).shuffle(copy)
    n_eval = max(1, min(len(copy) - 1, int(round(len(copy) * eval_fraction)))) if len(copy) > 1 else 0
    return copy[n_eval:], copy[:n_eval]


def build_unified_suite(
    wp1_data_dir: Path | str | None = None,
    seed: int = 42,
    procedural_train_per_bucket: int = 80,
    procedural_eval_per_bucket: int = 12,
    wp1_eval_fraction: float = 0.25,
) -> dict[str, list[UnifiedEpisodeItem]]:
    """Build strictly disjoint train and eval suites across all WP1+WP2 unified tasks."""
    train: list[UnifiedEpisodeItem] = []
    eval_items: list[UnifiedEpisodeItem] = []

    if wp1_data_dir is not None and (Path(wp1_data_dir) / "calibration.json").exists():
        suite = load_phase0_suite(wp1_data_dir)
        known_titles = list(dict.fromkeys(" ".join(p.title.split()) for p in suite.passages if p.title.strip()))

        hp_all = suite.probes.get("memory_grounded_multihop", [])
        hp_tr, hp_ev = _split_list(hp_all, wp1_eval_fraction, seed + 11)
        for split_target, rows in ((train, hp_tr), (eval_items, hp_ev)):
            for ex in rows:
                split_target.append(
                    UnifiedEpisodeItem(
                        uid=ex.uid,
                        task="hotpot_live",
                        difficulty=2,
                        prompt=f"{build_rag_prompt(ex.question)}\nAction:",
                        answer=ex.answer,
                        aliases=list(ex.aliases or [ex.answer]),
                        is_unanswerable=False,
                        gold_doc_titles=_reconstruct_gold_titles(ex.search_query, known_titles),
                    )
                )

        un_all = suite.probes.get("epistemic_control", [])
        un_tr, un_ev = _split_list(un_all, wp1_eval_fraction, seed + 22)
        for split_target, rows in ((train, un_tr), (eval_items, un_ev)):
            for ex in rows:
                if ex.context:
                    ev_block = f"<evidence>\n{escape_evidence_text(ex.context)}\n</evidence>"
                    p = f"{build_rag_prompt(ex.question, [ev_block])}\nAction:"
                    req_search = False
                else:
                    p = f"{build_rag_prompt(ex.question)}\nAction:"
                    req_search = True
                split_target.append(
                    UnifiedEpisodeItem(
                        uid=ex.uid,
                        task="unanswerable",
                        difficulty=1 if not req_search else 2,
                        prompt=p,
                        answer="",
                        aliases=[],
                        is_unanswerable=True,
                        requires_search_before_abstain=req_search,
                    )
                )

        cf_all = suite.probes.get("counterfactual_control", [])
        cf_tr, cf_ev = _split_list(cf_all, wp1_eval_fraction, seed + 33)
        for split_target, rows in ((train, cf_tr), (eval_items, cf_ev)):
            for ex in rows:
                ev_block = f"<evidence>\n{escape_evidence_text(ex.context or '')}\n</evidence>"
                split_target.append(
                    UnifiedEpisodeItem(
                        uid=ex.uid,
                        task="counterfactual",
                        difficulty=1,
                        prompt=f"{build_rag_prompt(ex.question, [ev_block])}\nAction:",
                        answer=ex.answer,
                        aliases=list(ex.aliases or [ex.answer]),
                        is_unanswerable=False,
                        parametric_answer=ex.parametric_answer,
                    )
                )

    tr_rng = random.Random(seed + 1001)
    ev_rng = random.Random(seed + 2002)
    for hops in (1, 2, 3, 4):
        for i in range(procedural_train_per_bucket):
            train.append(_make_directed_graph_walk(f"rl_tr_gw_d{hops}_{i:04d}", hops, tr_rng))
            train.append(_make_fsm_walk_rl(f"rl_tr_fw_d{hops}_{i:04d}", hops, tr_rng))
        for j in range(procedural_eval_per_bucket):
            eval_items.append(_make_directed_graph_walk(f"rl_ev_gw_d{hops}_{j:04d}", hops, ev_rng))
            eval_items.append(_make_fsm_walk_rl(f"rl_ev_fw_d{hops}_{j:04d}", hops, ev_rng))

    random.Random(seed + 3003).shuffle(train)
    return {"train": train, "eval": eval_items}


class UnifiedEnvRunner:
    """Multi-turn rollout executor enforcing env-side budgets and FTS5 read-only memory."""

    def __init__(
        self,
        db_path: Path | str | None = None,
        reward_cfg: RewardConfig | None = None,
        max_turns: int = 3,
        max_retrievals: int = 2,
        max_query_words: int = 12,
        top_k: int = 2,
        max_prompt_tokens: int = 512,
    ) -> None:
        self.reward_cfg = reward_cfg or RewardConfig()
        self.max_turns = max_turns
        self.max_retrievals = max_retrievals
        self.max_query_words = max_query_words
        self.top_k = top_k
        self.max_prompt_tokens = max_prompt_tokens
        self.fts_index: SQLiteFTSIndex | None = None
        self.db_sha256: str | None = None
        if db_path is not None and Path(db_path).exists():
            p = Path(db_path)
            self.fts_index = SQLiteFTSIndex(p)
            self.fts_index._conn.execute("PRAGMA query_only = ON;")
            h = hashlib.sha256()
            with p.open("rb") as fh:
                for chunk in iter(lambda: fh.read(1 << 20), b""):
                    h.update(chunk)
            self.db_sha256 = h.hexdigest()

    def close(self) -> None:
        if self.fts_index is not None:
            self.fts_index.close()
            self.fts_index = None

    def run_episode(
        self,
        model,
        tokenizer,
        item: UnifiedEpisodeItem,
        *,
        stochastic: bool,
        device: torch.device,
        max_new_tokens: int = 36,
        temperature: float = 0.8,
        halt_threshold: float = 0.75,
        fixed_loops: int | None = None,
        use_bf16_amp: bool = True,
        collect_replay_tensors: bool = False,
    ) -> dict[str, Any]:
        """Run 1 multi-turn episode with authoritative accounting and pure verification."""
        cur_prompt = item.prompt
        turns: list[dict[str, Any]] = []
        seen_queries: set[tuple[str, ...]] = set()
        retrieved_titles: set[str] = set()
        n_retrievals = 0
        total_gen_tokens = 0
        weighted_depth_sum = 0.0
        peak_gen_depth = 1
        final_action = {"kind": "raw", "content": "", "is_valid": False, "error": "no_turn"}
        amp_enabled = device.type == "cuda" and use_bf16_amp
        t0 = time.perf_counter()

        for turn_idx in range(self.max_turns):
            enc = tokenizer(
                cur_prompt, return_tensors="pt", truncation=True, max_length=self.max_prompt_tokens
            ).to(device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=amp_enabled):
                if stochastic:
                    out = model.sample_adaptive_rollout(
                        enc["input_ids"],
                        attention_mask=enc["attention_mask"],
                        max_new_tokens=max_new_tokens,
                        temperature=temperature,
                        eos_token_id=tokenizer.eos_token_id,
                        tokenizer=tokenizer,
                    )
                else:
                    out = model.generate_adaptive(
                        enc["input_ids"],
                        attention_mask=enc["attention_mask"],
                        max_new_tokens=max_new_tokens,
                        halt_threshold=halt_threshold,
                        fixed_loops=fixed_loops,
                        eos_token_id=tokenizer.eos_token_id,
                        stop_substrings=("</answer>", "</search>", "<abstain/>"),
                        tokenizer=tokenizer,
                    )

            gen_ids = out["generated_ids"]
            gen_depths = out["token_depths"]
            n_tok = len(gen_ids)
            total_gen_tokens += n_tok
            weighted_depth_sum += sum(gen_depths)
            if gen_depths:
                peak_gen_depth = max(peak_gen_depth, max(gen_depths))

            gen_text = tokenizer.decode(gen_ids, skip_special_tokens=True).strip()
            act = parse_strict_action(gen_text, max_query_words=self.max_query_words)

            turn_rec: dict[str, Any] = {
                "turn": turn_idx,
                "text": gen_text,
                "kind": act.kind,
                "is_valid": act.is_valid,
                "error": act.error,
                "n_tokens": n_tok,
                "mean_depth": float(out["mean_gen_depth"]),
            }
            if collect_replay_tensors:
                turn_rec["prompt_ids"] = enc["input_ids"].detach().cpu()
                turn_rec["generated_ids"] = list(gen_ids)
                turn_rec["token_depths"] = list(gen_depths)
                turn_rec["old_token_logprobs"] = list(out["old_token_logprobs"])
                turn_rec["old_halt_logprobs"] = list(out["old_halt_logprobs"])
            turns.append(turn_rec)

            if (
                act.kind == "search"
                and act.is_valid
                and turn_idx < self.max_turns - 1
                and n_retrievals < self.max_retrievals
            ):
                n_retrievals += 1
                if act.query_words in seen_queries:
                    ev_block = "<evidence>DUPLICATE_QUERY</evidence>"
                else:
                    seen_queries.add(act.query_words)
                    hits = self.fts_index.search(act.content, top_k=self.top_k) if self.fts_index is not None else []
                    retrieved_titles.update(h.title.strip().lower() for h in hits if h.title and h.title.strip())
                    ev_block = format_safe_evidence(hits, max_chars_per_hit=360)
                cur_prompt = f"{cur_prompt} {gen_text}\n{ev_block}\nAction:"
                continue

            final_action = {
                "kind": act.kind,
                "content": act.content,
                "is_valid": act.is_valid and act.kind in {"answer", "abstain"},
                "error": act.error if act.kind != "search" else "search_budget_or_turn_cap",
            }
            break

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        mean_gen_depth = weighted_depth_sum / float(max(1, total_gen_tokens))
        gold_set = {t.strip().lower() for t in item.gold_doc_titles if t.strip()}
        gold_doc_hits = len(gold_set & retrieved_titles)
        gold_doc_recall = (gold_doc_hits / float(len(gold_set))) if gold_set else 0.0
        trace = {
            "uid": item.uid,
            "task": item.task,
            "n_retrievals": n_retrievals,
            "total_gen_tokens": total_gen_tokens,
            "mean_gen_depth": mean_gen_depth,
            "peak_gen_depth": peak_gen_depth,
            "gold_doc_hits": gold_doc_hits,
            "gold_doc_recall": round(gold_doc_recall, 4),
            "n_gold_docs": len(gold_set),
            "final_action": final_action,
            "ms_per_example": elapsed_ms,
        }
        reward: RewardBreakdown = grade_episode(item.to_dict(), trace, self.reward_cfg)
        return {"trace": trace, "reward": reward, "turns": turns}
