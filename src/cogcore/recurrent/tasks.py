"""Procedural multi-difficulty reasoning tasks for WP2 (Direct vs. Explicit CoT vs. Latent Loops)."""

from __future__ import annotations

import random
from dataclasses import dataclass


@dataclass(slots=True)
class WP2Example:
    uid: str
    task: str
    difficulty: int
    prompt: str
    answer: str
    cot_completion: str
    direct_completion: str
    loop_completions: tuple[str, ...] = ()


def _make_graph_walk(uid: str, hops: int, rng: random.Random) -> WP2Example:
    nodes = list("ABCDEFGH")
    rng.shuffle(nodes)
    edges = [f"{nodes[i]}->{nodes[(i + 1) % 8]}" for i in range(8)]
    rng.shuffle(edges)

    states = [nodes[k] for k in range(1, hops + 1)]
    ans = states[-1]
    cot_steps = [f"Hop {k}: {nodes[k - 1]}->{nodes[k]}." for k in range(1, hops + 1)]

    prompt = (
        f"Follow exactly {hops} hops starting from {nodes[0]} and output <answer>node</answer>.\n"
        f"Graph: {'; '.join(edges)}.\n"
        f"Action:"
    )
    loop_comps = tuple(f" <answer>{states[min(t, hops) - 1]}</answer>" for t in range(1, 5))
    return WP2Example(
        uid=uid,
        task="graph_walk",
        difficulty=hops,
        prompt=prompt,
        answer=ans,
        cot_completion=" " + " ".join(cot_steps) + f" <answer>{ans}</answer>",
        direct_completion=f" <answer>{ans}</answer>",
        loop_completions=loop_comps,
    )


def _make_fsm_walk(uid: str, hops: int, rng: random.Random) -> WP2Example:
    state_names = list("ABCDEF")
    trans: dict[tuple[str, str], str] = {}
    rules: list[str] = []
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
    states: list[str] = []
    cot_steps: list[str] = []
    for step_idx, b in enumerate(bits, start=1):
        prev = cur
        cur = trans[(cur, b)]
        states.append(cur)
        cot_steps.append(f"Step {step_idx}: ({prev},{b})->{cur}.")

    ans = states[-1]
    prompt = (
        f"Simulate the state machine starting at {start} on bits {' '.join(bits)} and output <answer>state</answer>.\n"
        f"Rules: {'; '.join(rules)}.\n"
        f"Action:"
    )
    loop_comps = tuple(f" <answer>{states[min(t, hops) - 1]}</answer>" for t in range(1, 5))
    return WP2Example(
        uid=uid,
        task="fsm_walk",
        difficulty=hops,
        prompt=prompt,
        answer=ans,
        cot_completion=" " + " ".join(cot_steps) + f" <answer>{ans}</answer>",
        direct_completion=f" <answer>{ans}</answer>",
        loop_completions=loop_comps,
    )


def generate_wp2_suite(
    seed: int = 42,
    train_per_bucket: int = 250,
    eval_per_bucket: int = 40,
) -> dict[str, list[WP2Example]]:
    """Generate disjoint train/eval WP2 suites across difficulties d in {1, 2, 3, 4}."""
    rng = random.Random(seed)
    train: list[WP2Example] = []
    eval_items: list[WP2Example] = []

    for hops in (1, 2, 3, 4):
        for i in range(train_per_bucket):
            train.append(_make_graph_walk(f"tr_gw_d{hops}_{i:04d}", hops, rng))
            train.append(_make_fsm_walk(f"tr_fw_d{hops}_{i:04d}", hops, rng))
        for j in range(eval_per_bucket):
            eval_items.append(_make_graph_walk(f"ev_gw_d{hops}_{j:04d}", hops, rng))
            eval_items.append(_make_fsm_walk(f"ev_fw_d{hops}_{j:04d}", hops, rng))

    rng.shuffle(train)
    return {"train": train, "eval": eval_items}
