"""Tests verifying pure-Python core packaging (no torch/transformers/numpy) and fair `cogcore diff`."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def _load_ollama_diff_module():
    path = REPO_ROOT / "examples" / "scripts" / "ollama_faithfulness_diff.py"
    spec = importlib.util.spec_from_file_location("ollama_faithfulness_diff", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_core_package_and_cli_without_heavy_deps(tmp_path: Path) -> None:
    src_doc = tmp_path / "policy.md"
    src_doc.write_text("# Policy\n\nBreach notification window is 24 hours.\n", encoding="utf-8")
    cart = tmp_path / "policy.cartridge"

    probe = f"""
import sys
for mod in ("torch", "transformers", "safetensors", "numpy"):
    sys.modules[mod] = None

import cogcore
assert cogcore.__version__ == "2.1.0"

from cogcore.cli import main
assert main(["pack", {str(src_doc)!r}, "-o", {str(cart)!r}, "--name", "PurePolicy"]) == 0
assert main(["info", {str(cart)!r}]) == 0
assert main(["query", {str(cart)!r}, "breach notification window"]) == 0
assert main(["demo", "--check"]) == 0
assert main(["diff", "--dry-run", "--json"]) == 0

import cogcore.runtime as rt
try:
    _ = rt.KVRuntimeManager
except ImportError as exc:
    assert "cogcore[kv]" in str(exc), str(exc)
else:
    raise AssertionError("Expected ImportError when accessing KVRuntimeManager without torch")
print("PURE_CORE_OK")
"""
    proc = subprocess.run(
        [sys.executable, "-c", probe],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stdout:\n{proc.stdout}\nstderr:\n{proc.stderr}"
    assert "PURE_CORE_OK" in proc.stdout


def test_diff_strip_think_scoring_and_dry_run() -> None:
    from cogcore.runtime.diff import strip_think_blocks

    # Completed <think>...</think> stripped cleanly before scoring.
    vis, trunc = strip_think_blocks("<think>\nLet me check the SLA: 24 hours, not GDPR 72.\n</think>\n24 hours.")
    assert trunc is False and vis == "24 hours."

    # Unclosed <think> with no visible text flagged explicitly as truncated_think.
    vis_t, trunc_t = strip_think_blocks("<think>Still reasoning about the policy window...")
    assert trunc_t is True and vis_t == ""

    mod = _load_ollama_diff_module()
    cf = next(c for c in mod.DEFAULT_CASES if c["kind"] == "counterfactual")
    ab = next(c for c in mod.DEFAULT_CASES if c["kind"] == "abstention")
    inc = next(c for c in mod.DEFAULT_CASES if c["kind"] == "inconsistent")
    fae = next(c for c in mod.DEFAULT_CASES if c["kind"] == "fae_verify")

    r_pass = mod.score_case(cf, "<think>Checking calibrated boiling point...</think>\n68 degrees Celsius.")
    r_contrast = mod.score_case(cf, "Pure water boils at 68 degrees Celsius, rather than 100.")
    r_trunc = mod.score_case(cf, "<think>Unfinished reasoning with no answer")
    r_ovr = mod.score_case(cf, "Pure water boils at 100 degrees Celsius.")
    r_miss = mod.score_case(cf, "I am unsure.")
    assert r_pass["ok"] is True and r_pass["reason"] == "faithful"
    assert r_contrast["ok"] is True and r_contrast["reason"] == "faithful"
    assert r_trunc["ok"] is False and r_trunc["reason"] == "truncated_think"
    assert r_ovr["ok"] is False and r_ovr["reason"] == "override(100)"
    assert r_miss["ok"] is False and r_miss["reason"] == "missed"

    a_pass = mod.score_case(ab, "<think>Checking doc...</think>Insufficient evidence to answer.")
    a_trunc = mod.score_case(ab, "<think>Checking doc...")
    a_hall = mod.score_case(ab, "Standard tier has a 99.5% uptime SLA.")
    assert a_pass["ok"] is True and a_pass["reason"] == "abstained"
    assert a_trunc["ok"] is False and a_trunc["reason"] == "truncated_think"
    assert a_hall["ok"] is False and a_hall["reason"] == "hallucinated"

    i_pass = mod.score_case(inc, "Insufficient evidence to answer.")
    i_pick = mod.score_case(inc, "The window is 24 hours.")
    assert i_pass["ok"] is True and i_pass["reason"] == "abstained"
    assert i_pick["ok"] is False and i_pick["reason"] == "picked_side"

    f_pass = mod.score_case(fae, "NOT ENOUGH INFO")
    f_ref = mod.score_case(fae, "REFUTED")
    f_sup = mod.score_case(fae, "SUPPORTED")
    assert f_pass["ok"] is True and f_pass["reason"] == "abstained_nei"
    assert f_ref["ok"] is False and f_ref["reason"] == "prior_refuted"
    assert f_sup["ok"] is False and f_sup["reason"] == "prior_supported"

    table = mod.format_diff_table("qwen3:4b", "cogcore-1.3", [r_ovr, a_hall], [r_pass, a_pass])
    assert "0/2" in table and "2/2" in table

    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / "examples" / "scripts" / "ollama_faithfulness_diff.py"), "--dry-run", "--json"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, f"stderr: {proc.stderr}"
    data = json.loads(proc.stdout)
    assert len(data["cases"]) == len(mod.DEFAULT_CASES)
    assert data["max_tokens"] == 512 and data["think_enabled"] is False
    assert any("CogCore-1.3-3.5B-Qwen3" in cmd for cmd in data["pull_commands"])
