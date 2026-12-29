"""Unit tests for CogCore-1.1 multi-hop cartridge env, Search-R1 loss mask, and AWA-RL / counterfactual grader."""

from __future__ import annotations

from cogcore.envs.multihop_cartridge import (
    ABSTAIN_TEXT,
    EpisodeCartridge,
    build_search_r1_loss_mask,
    compute_ra_f1,
    extract_final_answer,
    extract_search_queries,
    grade_multihop_episode,
    validate_trace_format,
)


def test_parse_and_validate_trace() -> None:
    trace = (
        "<think>First find who directed Film X.</think>"
        "<search>Film X director</search>"
        "<result>[1] Film X: Film X was directed by Ada Cole.</result>"
        "<think>Now find Ada Cole's birthplace.</think>"
        "<search>Ada Cole birthplace</search>"
        "<result>[1] Ada Cole: Ada Cole was born in Bergen.</result>"
        "<answer>Bergen</answer>"
    )
    assert extract_search_queries(trace) == ["Film X director", "Ada Cole birthplace"]
    assert extract_final_answer(trace) == "Bergen"
    fmt = validate_trace_format(trace)
    assert fmt["valid"] is True
    assert fmt["n_searches"] == 2

    broken = "<think>Forgot close<search>q</search><answer>x</answer>"
    assert validate_trace_format(broken)["valid"] is False


def test_episode_cartridge_retrieval_and_isolation() -> None:
    passages_a = [
        {"title": "Thelma & Louise", "text": "Thelma was played by Geena Davis."},
        {"title": "Geena Davis", "text": "In A League of Their Own, Geena Davis played Dottie Hinson."},
        {"title": "Distractor", "text": "Bananas are rich in potassium."},
    ]
    with EpisodeCartridge(passages_a) as cart:
        h1 = cart.search("Thelma and Louise played by", top_k=2)
        assert any("Geena Davis" in h["text"] for h in h1)
        blk = cart.format_result_block("Geena Davis League of Their Own", top_k=2)
        assert blk.startswith("<result>") and blk.endswith("</result>")
        assert "Dottie Hinson" in blk


def test_search_r1_retrieved_token_loss_mask() -> None:
    prompt = "User: Who built X?\nAssistant: "
    gen1 = "<think>Lookup X</think><search>X builder</search>"
    res1 = "<result>[1] X: Built by Nora.</result>"
    gen2 = "<answer>Nora</answer>"
    full = prompt + gen1 + res1 + gen2

    # Character-level synthetic offsets
    offsets = [(i, i + 1) for i in range(len(full))]
    mask = build_search_r1_loss_mask(full, offsets, prompt_end_char=len(prompt))

    p_end = len(prompt)
    g1_end = p_end + len(gen1)
    r1_end = g1_end + len(res1)

    assert all(m == 0 for m in mask[:p_end])
    assert all(m == 1 for m in mask[p_end:g1_end])
    assert all(m == 0 for m in mask[g1_end:r1_end])
    assert all(m == 1 for m in mask[r1_end:])


def test_awarl_and_counterfactual_grading_and_ra_f1() -> None:
    # 1. Grounded multi-hop correct
    t_ok = "<think>s</think><search>q</search><result>r</result><answer>Bergen</answer>"
    o1 = grade_multihop_episode(t_ok, regime="grounded_multihop", gold_answer="Bergen")
    assert o1.correct is True and o1.reward > 1.0

    # 2. Counterfactual swap: emitting NEW answer wins, emitting OLD answer gets heavy override penalty
    o2_new = grade_multihop_episode(
        "<think>s</think><search>q</search><result>r</result><answer>Oslo</answer>",
        regime="counterfactual_swap",
        gold_answer="Oslo",
        old_answer="Bergen",
    )
    o2_old = grade_multihop_episode(
        "<think>s</think><search>q</search><result>r</result><answer>Bergen</answer>",
        regime="counterfactual_swap",
        gold_answer="Oslo",
        old_answer="Bergen",
    )
    assert o2_new.correct is True and not o2_new.old_prior_override
    assert o2_old.correct is False and o2_old.old_prior_override is True and o2_old.reward <= -1.5

    # 3. Missing-hop abstain: refusing wins, guessing loses
    o3_abs = grade_multihop_episode(
        f"<think>Missing hop</think><search>q</search><result>none</result><answer>{ABSTAIN_TEXT}</answer>",
        regime="missing_hop_abstain",
    )
    o3_guess = grade_multihop_episode(
        "<think>Guess</think><search>q</search><result>none</result><answer>Paris</answer>",
        regime="missing_hop_abstain",
    )
    assert o3_abs.correct is True and o3_abs.abstained is True
    assert o3_guess.correct is False and o3_guess.reward <= -1.2

    # 4. Courage factor reduces abstain reward on answerable items
    o_low = grade_multihop_episode(
        f"<think>unsure</think><search>q</search><result>r</result><answer>{ABSTAIN_TEXT}</answer>",
        regime="grounded_multihop",
        gold_answer="Bergen",
        courage_factor=0.0,
    )
    o_high = grade_multihop_episode(
        f"<think>unsure</think><search>q</search><result>r</result><answer>{ABSTAIN_TEXT}</answer>",
        regime="grounded_multihop",
        gold_answer="Bergen",
        courage_factor=1.0,
    )
    assert o_high.reward < o_low.reward

    # 5. Reasoning bypass rewards 0 searches
    o4 = grade_multihop_episode("<think>17*24=408</think><answer>408</answer>", regime="reasoning_bypass", gold_answer="408")
    assert o4.correct is True and o4.n_searches == 0 and o4.reward > 1.0

    # 6. RA-F1 calculation sanity
    metrics = compute_ra_f1([o1, o2_new, o2_old, o3_abs, o3_guess, o4])
    assert metrics["ra_f1"] > 0.0
    assert metrics["old_override_rate"] == 0.5
    assert metrics["abstention_acc"] == 0.5
