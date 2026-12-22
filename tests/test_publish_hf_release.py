"""CPU unit tests for scripts/publish_hf_release.py offline manifest validation."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def _load_publish_mod():
    p = Path(__file__).resolve().parents[1] / "scripts" / "publish_hf_release.py"
    spec = importlib.util.spec_from_file_location("publish_hf_release", p)
    mod = importlib.util.module_from_spec(spec)
    assert spec is not None and spec.loader is not None
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def test_validate_target_pruning_report_flag(tmp_path: Path) -> None:
    mod = _load_publish_mod()
    card = tmp_path / "card.md"
    card.write_text("# test card\n", encoding="utf-8")

    # Standard drop-in model dir (no pruning_report.json)
    dropin_dir = tmp_path / "dropin"
    dropin_dir.mkdir()
    (dropin_dir / "config.json").write_text("{}", encoding="utf-8")
    (dropin_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (dropin_dir / "model.safetensors").write_bytes(b"stub")

    t_pruned = mod.ReleaseTarget(
        repo_name="CogCore-0.1-Pruned",
        local_dir=dropin_dir,
        card_path=card,
        license_id="apache-2.0",
        summary="pruned test",
        require_pruning_report=True,
    )
    res_pruned = mod.validate_target(t_pruned, org="test-org")
    assert res_pruned["status"] == "error"
    assert "Missing pruning_report.json" in res_pruned["errors"]

    t_dropin = mod.ReleaseTarget(
        repo_name="CogCore-1-4B-Qwen3-Truth",
        local_dir=dropin_dir,
        card_path=card,
        license_id="apache-2.0",
        summary="dropin test",
        require_pruning_report=False,
    )
    res_dropin = mod.validate_target(t_dropin, org="test-org")
    assert res_dropin["status"] == "ok"
    assert res_dropin["errors"] == []


def test_get_release_targets_v1_and_v01() -> None:
    mod = _load_publish_mod()
    names = {t.repo_name: t for t in mod.get_release_targets()}
    assert len(names) == 18
    for dropin in (
        "CogCore-1-7.9B-Qwen3.5",
        "CogCore-1-7.2B-Qwen3.5-Compact",
        "CogCore-1-3.2B-Qwen3.5-Compact",
        "CogCore-1-3.5B-Qwen3",
        "CogCore-1-3.0B-Qwen3-Compact",
        "CogCore-1-2.8B-Llama3.2",
        "CogCore-1-2.3B-Llama3.2-Compact",
        "CogCore-1-2.3B-Llama3.2-Strict",
        "CogCore-1-9B-Qwen3.5-Truth",
        "CogCore-1-4B-Qwen3.5-Truth",
        "CogCore-1-4B-Qwen3-Truth",
        "CogCore-1-4B-Qwen3-Truth-MaxConflict",
        "CogCore-1-3B-Llama3.2-Truth",
    ):
        assert dropin in names
        assert names[dropin].require_pruning_report is False
    for legacy in (
        "CogCore-0.1-6.5B-Qwen3.5-NonUniform",
        "CogCore-0.1-6.5B-Qwen3.5-NonUniform-Soup",
        "CogCore-0.1-3.8B-Qwen3.5-NonUniform",
        "CogCore-0.1-2.2B-Llama3.2-NonUniform",
        "CogCore-0.1-1.9B-SmolLM3-NonUniform",
    ):
        assert legacy in names
        assert names[legacy].require_pruning_report is True
    assert names["CogCore-1-2.8B-Llama3.2"].license_id == "llama3.2"
    assert names["CogCore-1-3B-Llama3.2-Truth"].license_id == "llama3.2"
    assert names["CogCore-0.1-2.2B-Llama3.2-NonUniform"].license_id == "llama3.2"
