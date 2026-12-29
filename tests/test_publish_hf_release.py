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

    dropin_dir = tmp_path / "dropin"
    dropin_dir.mkdir()
    (dropin_dir / "config.json").write_text("{}", encoding="utf-8")
    (dropin_dir / "tokenizer.json").write_text("{}", encoding="utf-8")
    (dropin_dir / "model.safetensors").write_bytes(b"stub")

    t_pruned = mod.ReleaseTarget(
        repo_name="CogCore-1.1-Pruned",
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
        repo_name="CogCore-1.1-3.5B-Qwen3",
        local_dir=dropin_dir,
        card_path=card,
        license_id="apache-2.0",
        summary="dropin test",
        require_pruning_report=False,
    )
    res_dropin = mod.validate_target(t_dropin, org="test-org")
    assert res_dropin["status"] == "ok"
    assert res_dropin["errors"] == []


def test_validate_target_extra_files(tmp_path: Path) -> None:
    mod = _load_publish_mod()
    card = tmp_path / "card.md"
    card.write_text("# test card\n", encoding="utf-8")
    d = tmp_path / "m"
    d.mkdir()
    (d / "config.json").write_text("{}", encoding="utf-8")
    (d / "tokenizer.json").write_text("{}", encoding="utf-8")
    (d / "model.safetensors").write_bytes(b"stub")

    t_missing = mod.ReleaseTarget(
        repo_name="CogCore-1.2-Test",
        local_dir=d,
        card_path=card,
        license_id="apache-2.0",
        summary="extra test",
        require_pruning_report=False,
        extra_files=((tmp_path / "missing.npz", "probes/sufficiency_probe.npz"),),
    )
    res_missing = mod.validate_target(t_missing, org="test-org")
    assert res_missing["status"] == "error"
    assert any("missing.npz" in e for e in res_missing["errors"])

    probe = tmp_path / "ok.npz"
    probe.write_bytes(b"npzdata")
    t_ok = mod.ReleaseTarget(
        repo_name="CogCore-1.2-Test",
        local_dir=d,
        card_path=card,
        license_id="apache-2.0",
        summary="extra test ok",
        require_pruning_report=False,
        extra_files=((probe, "probes/sufficiency_probe.npz"),),
    )
    res_ok = mod.validate_target(t_ok, org="test-org")
    assert res_ok["status"] == "ok"
    assert res_ok["extra_files"] == ["probes/sufficiency_probe.npz"]


def test_get_release_targets_v1_2_v1_1_and_v1_0() -> None:
    mod = _load_publish_mod()

    v12 = {t.repo_name: t for t in mod.get_v1_2_release_targets()}
    assert set(v12.keys()) == {"CogCore-1.2-7.9B-Qwen3.5", "CogCore-1.2-3.5B-Qwen3"}
    assert v12["CogCore-1.2-3.5B-Qwen3"].gguf_filename == "cogcore-1.2-3.5b-qwen3-q4_k_m.gguf"
    for target in v12.values():
        assert target.license_id == "apache-2.0"
        assert target.require_pruning_report is False
        assert target.card_path.is_file()
        assert len(target.extra_files) == 3

    v11 = {t.repo_name: t for t in mod.get_v1_1_release_targets()}
    assert set(v11.keys()) == {"CogCore-1.1-7.9B-Qwen3.5", "CogCore-1.1-3.5B-Qwen3"}
    assert v11["CogCore-1.1-3.5B-Qwen3"].gguf_filename == "cogcore-1.1-3.5b-qwen3-q4_k_m.gguf"
    for target in v11.values():
        assert target.license_id == "apache-2.0"
        assert target.require_pruning_report is False
        assert target.card_path.is_file()

    v10 = {t.repo_name: t for t in mod.get_v1_0_release_targets()}
    assert set(v10.keys()) == {
        "CogCore-1.0-7.9B-Qwen3.5",
        "CogCore-1.0-3.5B-Qwen3",
        "CogCore-1.0-9B-Qwen3.5-Truth",
        "CogCore-1.0-4B-Qwen3-Truth",
    }
    assert v10["CogCore-1.0-3.5B-Qwen3"].gguf_filename == "cogcore-1.0-3.5b-qwen3-q4_k_m.gguf"
    for target in v10.values():
        assert target.license_id == "apache-2.0"
        assert target.require_pruning_report is False
        assert target.card_path.is_file()
