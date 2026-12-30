"""Lightweight (<1 ms) mid-layer linear probe loader and forward-hook scorer.

Pure NumPy for artifact loading and scoring (`LinearProbeArtifact`, `load_probe_manifest`).
PyTorch is imported lazily inside `MidLayerProbeRunner` so importing `cogcore.runtime`
stays zero-dependency.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


def _sigmoid(x: float) -> float:
    if x >= 40.0:
        return 1.0
    if x <= -40.0:
        return 0.0
    return 1.0 / (1.0 + math.exp(-x))


def _get_text_backbone(model: Any) -> Any:
    """Return the decoder text backbone for standard causal LMs and VLM wrappers."""
    inner = getattr(model, "model", None)
    if inner is not None:
        lm = getattr(inner, "language_model", None)
        if lm is not None and hasattr(lm, "layers"):
            return lm
        if hasattr(inner, "layers"):
            return inner
    lm = getattr(model, "language_model", None)
    if lm is not None and hasattr(lm, "layers"):
        return lm
    raise ValueError(
        f"Cannot locate decoder backbone with `.layers` on {type(model).__name__}."
    )


def _get_decoder_layers(model: Any) -> Any:
    """Return the module list of transformer decoder blocks."""
    backbone = _get_text_backbone(model)
    layers = getattr(backbone, "layers", None)
    if layers is None or len(layers) == 0:
        raise ValueError(f"Decoder backbone {type(backbone).__name__} has no layers.")
    return layers


@dataclass
class LinearProbeArtifact:
    """Portable standardized L2-regularized logistic regression probe saved as `.npz`."""

    mu: Any
    sd: Any
    w: Any
    b: float
    layer_index: int
    C: float = 0.001
    default_threshold: float = 0.5
    tau_fa5: float | None = None
    tau_fa2: float | None = None
    metadata: dict[str, Any] | None = None

    @classmethod
    def from_npz(cls, path: Path | str) -> "LinearProbeArtifact":
        """Load a portable `.npz` linear probe artifact (requires `numpy`)."""
        import numpy as np

        p = Path(path).expanduser()
        if not p.is_file():
            raise FileNotFoundError(f"Probe artifact not found: {p}")
        with np.load(p, allow_pickle=False) as data:
            mu = np.asarray(data["mu"], dtype=np.float64).reshape(-1)
            sd = np.asarray(data["sd"], dtype=np.float64).reshape(-1)
            sd = np.where(np.abs(sd) < 1e-8, 1.0, sd)
            w = np.asarray(data["w"], dtype=np.float64).reshape(-1)
            b = float(np.asarray(data["b"]).reshape(-1)[0])
            layer_index = int(np.asarray(data["layer_index"]).reshape(-1)[0])
            c_val = float(np.asarray(data["C"]).reshape(-1)[0]) if "C" in data else 0.001
            tau_fa5 = (
                float(np.asarray(data["tau_fa5"]).reshape(-1)[0])
                if "tau_fa5" in data
                else None
            )
            tau_fa2 = (
                float(np.asarray(data["tau_fa2"]).reshape(-1)[0])
                if "tau_fa2" in data
                else None
            )
            if "threshold" in data:
                default_threshold = float(np.asarray(data["threshold"]).reshape(-1)[0])
            elif tau_fa5 is not None:
                default_threshold = tau_fa5
            elif "threshold_fa5" in data:
                tau_fa5 = float(np.asarray(data["threshold_fa5"]).reshape(-1)[0])
                default_threshold = tau_fa5
            else:
                default_threshold = 0.5

        return cls(
            mu=mu,
            sd=sd,
            w=w,
            b=b,
            layer_index=layer_index,
            C=c_val,
            default_threshold=default_threshold,
            tau_fa5=tau_fa5,
            tau_fa2=tau_fa2,
        )

    def predict_proba(self, hidden_vec: Any) -> float:
        """Compute sigmoid probability for a single 1-D hidden-state vector."""
        import numpy as np

        x = np.asarray(hidden_vec, dtype=np.float64).reshape(-1)
        if x.shape != self.w.shape:
            raise ValueError(
                f"Hidden vector shape {x.shape} does not match probe weights {self.w.shape}."
            )
        z = float(np.dot((x - self.mu) / self.sd, self.w) + self.b)
        return _sigmoid(z)

    def decide(
        self, hidden_vec: Any, threshold: float | None = None
    ) -> dict[str, Any]:
        """Return probability, binary decision, margin, threshold, and layer index."""
        tau = self.default_threshold if threshold is None else float(threshold)
        prob = self.predict_proba(hidden_vec)
        return {
            "prob": round(prob, 6),
            "decision": bool(prob >= tau),
            "margin": round(prob - tau, 6),
            "threshold": round(tau, 6),
            "layer_index": self.layer_index,
        }


def load_probe_manifest(path: Path | str) -> dict[str, Any]:
    """Read a JSON probe manifest describing model probes, prompts, and thresholds."""
    p = Path(path).expanduser()
    if not p.is_file():
        raise FileNotFoundError(f"Probe manifest not found: {p}")
    data = json.loads(p.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"Probe manifest must be a JSON object: {p}")
    return data


class MidLayerProbeRunner:
    """Single-forward-pass hook scorer for frozen HuggingFace causal LMs (skips `lm_head`)."""

    def __init__(
        self,
        model: Any,
        tokenizer: Any,
        probe: LinearProbeArtifact,
        system_prompt: str | None = None,
        max_length: int = 1280,
    ) -> None:
        self.model = model
        self.tokenizer = tokenizer
        self.probe = probe
        self.system_prompt = system_prompt
        self.max_length = int(max_length)
        self._backbone = _get_text_backbone(model)
        self._layers = _get_decoder_layers(model)
        if not (1 <= probe.layer_index <= len(self._layers)):
            raise ValueError(
                f"Probe layer_index={probe.layer_index} out of bounds for "
                f"{len(self._layers)} decoder layers."
            )

    def format_prompt(self, user_msg: str) -> str:
        """Apply chat template (matching probe calibration) with optional system prompt."""
        msgs: list[dict[str, str]] = []
        if self.system_prompt:
            msgs.append({"role": "system", "content": self.system_prompt})
        msgs.append({"role": "user", "content": user_msg})
        if hasattr(self.tokenizer, "apply_chat_template"):
            try:
                return str(
                    self.tokenizer.apply_chat_template(
                        msgs,
                        tokenize=False,
                        add_generation_prompt=True,
                        enable_thinking=False,
                    )
                )
            except TypeError:
                return str(
                    self.tokenizer.apply_chat_template(
                        msgs, tokenize=False, add_generation_prompt=True
                    )
                )
        prefix = f"System: {self.system_prompt}\n" if self.system_prompt else ""
        return f"{prefix}User: {user_msg}\nAssistant:"

    def score_text(
        self, user_msg: str, threshold: float | None = None
    ) -> dict[str, Any]:
        """Run one forward pass on the backbone, extract the target layer state, and score."""
        import numpy as np
        import torch

        prompt = self.format_prompt(user_msg)
        enc = self.tokenizer(
            prompt,
            return_tensors="pt",
            truncation=True,
            max_length=self.max_length,
            add_special_tokens=False,
        )
        device = next(self.model.parameters()).device
        enc = {k: v.to(device) for k, v in enc.items()}

        captured: dict[str, Any] = {}

        def _hook(_mod: Any, _inp: Any, out: Any) -> None:
            t = out[0] if isinstance(out, (tuple, list)) else out
            captured["vec"] = t[0, -1, :].detach().float().cpu().numpy()

        handle = self._layers[self.probe.layer_index - 1].register_forward_hook(_hook)
        t0 = time.perf_counter()
        try:
            with torch.no_grad():
                self._backbone(**enc, use_cache=False)
        finally:
            handle.remove()
        elapsed_ms = (time.perf_counter() - t0) * 1000.0

        if "vec" not in captured:
            raise RuntimeError(
                f"Forward hook on layer {self.probe.layer_index} did not capture a hidden state."
            )
        result = self.probe.decide(
            np.asarray(captured["vec"], dtype=np.float64), threshold=threshold
        )
        result["latency_ms"] = round(elapsed_ms, 3)
        return result


__all__ = [
    "LinearProbeArtifact",
    "MidLayerProbeRunner",
    "load_probe_manifest",
]
