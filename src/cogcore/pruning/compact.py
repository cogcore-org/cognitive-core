"""Physical SwiGLU MLP compaction and pruned checkpoint serialization."""

from __future__ import annotations

import gc
import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
from safetensors.torch import load_file, safe_open, save_file
from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

from cogcore.pruning.scoring import _get_text_backbone, get_decoder_layers


@dataclass
class PruneReport:
    method: str
    prune_ratio_requested: float
    prune_ratio_actual: float
    original_intermediate_size: int
    kept_intermediate_size: int
    params_before: int
    params_after: int
    mlp_params_before: int
    mlp_params_after: int
    kept_indices_per_layer: list[list[int]]
    kept_intermediate_sizes: list[int] | None = None
    kept_layer_indices: list[int] | None = None
    kept_orig_indices_per_layer: list[list[int]] | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def compose_original_indices(
    prev_orig_per_layer: Sequence[Sequence[int]] | None,
    new_local_per_layer: Sequence[Sequence[int]],
) -> list[list[int]]:
    """Map iterative local surviving indices back to original Stage-0 neuron indices."""
    if prev_orig_per_layer is None:
        return [[int(i) for i in row] for row in new_local_per_layer]
    if len(prev_orig_per_layer) != len(new_local_per_layer):
        raise ValueError(f"Layer count mismatch: {len(prev_orig_per_layer)} vs {len(new_local_per_layer)}")
    composed: list[list[int]] = []
    for prev_row, loc_row in zip(prev_orig_per_layer, new_local_per_layer):
        composed.append([int(prev_row[int(loc_i)]) for loc_i in loc_row])
    return composed


def quantize_linear_layers_nf4(
    model: nn.Module,
    *,
    skip_names: Sequence[str] = ("lm_head",),
    compute_dtype: torch.dtype = torch.bfloat16,
    target_device: str | torch.device | None = None,
) -> int:
    """Convert nn.Linear modules in-place to 4-bit NF4 Linear4bit (supports non-uniform widths)."""
    import bitsandbytes as bnb

    replaced = 0
    skip_set = {str(s) for s in skip_names}

    def _convert(module: nn.Module, prefix: str = "") -> None:
        nonlocal replaced
        for child_name, child in list(module.named_children()):
            full_name = f"{prefix}.{child_name}" if prefix else child_name
            if isinstance(child, nn.Linear) and child_name not in skip_set and full_name not in skip_set:
                w_cpu = child.weight.detach().to("cpu", dtype=compute_dtype).contiguous()
                has_bias = child.bias is not None
                b_cpu = child.bias.detach().to("cpu", dtype=compute_dtype).contiguous() if has_bias else None
                q_lin = bnb.nn.Linear4bit(
                    child.in_features,
                    child.out_features,
                    bias=has_bias,
                    compute_dtype=compute_dtype,
                    compress_statistics=True,
                    quant_type="nf4",
                )
                q_lin.weight = bnb.nn.Params4bit(
                    w_cpu,
                    requires_grad=False,
                    quant_type="nf4",
                    compress_statistics=True,
                )
                if b_cpu is not None:
                    q_lin.bias = nn.Parameter(b_cpu, requires_grad=False)
                if target_device is not None:
                    q_lin = q_lin.to(target_device)
                setattr(module, child_name, q_lin)
                del child, w_cpu, b_cpu
                replaced += 1
            else:
                _convert(child, full_name)

    _convert(model)
    if target_device is not None:
        model.to(target_device)
    gc.collect()
    return replaced


def _count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def _count_mlp_params(layers: nn.ModuleList) -> int:
    return sum(p.numel() for layer in layers for p in layer.mlp.parameters())


def compute_non_uniform_prune_ratios(
    num_layers: int,
    target_avg_ratio: float,
    *,
    edge_fraction: float = 0.15,
    edge_scale: float = 0.5,
) -> list[float]:
    """Allocate gentler pruning to early/late syntax/logic layers and heavier pruning to middle factual layers."""
    if num_layers <= 2 or target_avg_ratio <= 0.0:
        return [float(target_avg_ratio)] * num_layers
    n_edge = max(1, int(round(num_layers * edge_fraction)))
    if 2 * n_edge >= num_layers:
        return [float(target_avg_ratio)] * num_layers
    weights: list[float] = []
    for idx in range(num_layers):
        if idx < n_edge or idx >= num_layers - n_edge:
            weights.append(edge_scale)
        else:
            weights.append(1.0)
    mean_w = sum(weights) / float(len(weights))
    ratios = [min(0.85, max(0.05, float(target_avg_ratio) * (w / mean_w))) for w in weights]
    return ratios


def _slice_linear_out(src: nn.Linear, keep_idx: torch.Tensor) -> nn.Linear:
    dst = nn.Linear(
        src.in_features,
        int(keep_idx.numel()),
        bias=src.bias is not None,
        device=src.weight.device,
        dtype=src.weight.dtype,
    )
    with torch.no_grad():
        dst.weight.copy_(src.weight.index_select(0, keep_idx.to(src.weight.device)))
        if src.bias is not None and dst.bias is not None:
            dst.bias.copy_(src.bias.index_select(0, keep_idx.to(src.bias.device)))
    return dst


def _slice_linear_in(src: nn.Linear, keep_idx: torch.Tensor) -> nn.Linear:
    dst = nn.Linear(
        int(keep_idx.numel()),
        src.out_features,
        bias=src.bias is not None,
        device=src.weight.device,
        dtype=src.weight.dtype,
    )
    with torch.no_grad():
        dst.weight.copy_(src.weight.index_select(1, keep_idx.to(src.weight.device)))
        if src.bias is not None and dst.bias is not None:
            dst.bias.copy_(src.bias)
    return dst


def compact_swiglu_mlps(
    model: nn.Module,
    scores: torch.Tensor,
    prune_ratio: float,
    method: str = "contrastive_taylor",
    min_neurons: int = 16,
    align_multiple: int = 8,
    non_uniform: bool = False,
    per_layer_ratios: Sequence[float] | None = None,
) -> PruneReport:
    """Physically shrink SwiGLU MLP projections (uniformly or per-layer non-uniformly)."""
    if not (0.0 <= prune_ratio < 1.0):
        raise ValueError(f"prune_ratio must be in [0.0, 1.0), got {prune_ratio}")

    layers = get_decoder_layers(model)
    num_layers = len(layers)
    layer_widths = [int(layer.mlp.down_proj.in_features) for layer in layers]
    orig_inter = max(layer_widths)
    if scores.shape[0] != num_layers:
        raise ValueError(f"scores rows {scores.shape[0]} != num_layers {num_layers}")

    if per_layer_ratios is not None:
        if len(per_layer_ratios) != num_layers:
            raise ValueError(f"per_layer_ratios length {len(per_layer_ratios)} != {num_layers}")
        ratios = [float(r) for r in per_layer_ratios]
    elif non_uniform:
        ratios = compute_non_uniform_prune_ratios(num_layers, float(prune_ratio))
    else:
        ratios = [float(prune_ratio)] * num_layers

    params_before = _count_params(model)
    mlp_params_before = _count_mlp_params(layers)

    kept_indices_per_layer: list[list[int]] = []
    kept_sizes: list[int] = []
    for layer_idx, layer in enumerate(layers):
        mlp = layer.mlp
        cur_w = layer_widths[layer_idx]
        r_l = max(0.0, min(0.95, ratios[layer_idx]))
        target_keep = int(round(cur_w * (1.0 - r_l)))
        target_keep = max(min(min_neurons, cur_w), target_keep)
        if align_multiple > 1 and target_keep >= align_multiple and r_l > 0.0:
            target_keep = max(align_multiple, (target_keep // align_multiple) * align_multiple)
        target_keep = min(cur_w, target_keep)

        if target_keep == cur_w:
            keep_idx = torch.arange(cur_w, dtype=torch.long)
        else:
            _, top_idx = torch.topk(scores[layer_idx, :cur_w].cpu(), k=target_keep, largest=True)
            keep_idx = top_idx.sort().values
        kept_indices_per_layer.append(keep_idx.tolist())
        kept_sizes.append(target_keep)

        if target_keep < cur_w:
            mlp.gate_proj = _slice_linear_out(mlp.gate_proj, keep_idx)
            mlp.up_proj = _slice_linear_out(mlp.up_proj, keep_idx)
            mlp.down_proj = _slice_linear_in(mlp.down_proj, keep_idx)
            if hasattr(mlp, "intermediate_size"):
                mlp.intermediate_size = target_keep

    uniform_keep = len(set(kept_sizes)) == 1
    avg_keep = sum(kept_sizes) // max(1, len(kept_sizes))
    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    if uniform_keep:
        if cfg is not None and hasattr(cfg, "intermediate_size"):
            cfg.intermediate_size = kept_sizes[0]
        if text_cfg is not None and hasattr(text_cfg, "intermediate_size"):
            text_cfg.intermediate_size = kept_sizes[0]

    params_after = _count_params(model)
    mlp_params_after = _count_mlp_params(layers)
    actual_ratio = 1.0 - (sum(kept_sizes) / float(max(1, sum(layer_widths))))

    return PruneReport(
        method=method,
        prune_ratio_requested=float(prune_ratio),
        prune_ratio_actual=float(actual_ratio),
        original_intermediate_size=orig_inter,
        kept_intermediate_size=kept_sizes[0] if uniform_keep else avg_keep,
        params_before=params_before,
        params_after=params_after,
        mlp_params_before=mlp_params_before,
        mlp_params_after=mlp_params_after,
        kept_indices_per_layer=kept_indices_per_layer,
        kept_intermediate_sizes=kept_sizes,
    )


def _reindex_layer_ids(layers: nn.ModuleList) -> None:
    for new_idx, layer in enumerate(layers):
        if hasattr(layer, "layer_idx"):
            layer.layer_idx = new_idx
        for sub_name in ("self_attn", "linear_attn"):
            sub = getattr(layer, sub_name, None)
            if sub is not None and hasattr(sub, "layer_idx"):
                sub.layer_idx = new_idx


def compact_drop_layers(
    model: nn.Module,
    keep_layer_indices: Sequence[int],
) -> dict[str, Any]:
    """Physically drop unselected middle decoder layers and re-index remaining layers/configs."""
    backbone = _get_text_backbone(model)
    layers = get_decoder_layers(model)
    n_orig = len(layers)
    keep = sorted({int(i) for i in keep_layer_indices})
    if not keep or keep[0] < 0 or keep[-1] >= n_orig:
        raise ValueError(f"Invalid keep_layer_indices={keep} for {n_orig} layers")

    params_before = _count_params(model)
    backbone.layers = nn.ModuleList([layers[i] for i in keep])
    _reindex_layer_ids(backbone.layers)

    cfg = getattr(model, "config", None)
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    for c in [c for c in (cfg, text_cfg) if c is not None]:
        if hasattr(c, "num_hidden_layers"):
            c.num_hidden_layers = len(keep)
        if getattr(c, "layer_types", None) is not None and len(c.layer_types) == n_orig:
            c.layer_types = [c.layer_types[i] for i in keep]

    params_after = _count_params(model)
    return {
        "layers_before": n_orig,
        "layers_after": len(keep),
        "kept_layer_indices": keep,
        "params_before": params_before,
        "params_after": params_after,
    }


def save_pruned_model(
    model: nn.Module,
    tokenizer,
    report: PruneReport | dict[str, Any],
    out_dir: Path | str,
    *,
    max_shard_bytes: int = 3_200_000_000,
) -> Path:
    """Save physically compacted Hugging Face model via low-RAM streaming safetensors shards."""
    dest = Path(out_dir)
    dest.mkdir(parents=True, exist_ok=True)
    for old_f in list(dest.glob("*.safetensors")) + list(dest.glob("model.safetensors.index.json")):
        old_f.unlink()

    # Record exact current layer widths in case layer-dropping ran after MLP pruning
    layers = get_decoder_layers(model)
    rep_dict = report.to_dict() if hasattr(report, "to_dict") else dict(report)
    rep_dict["kept_intermediate_sizes"] = [int(layer.mlp.down_proj.in_features) for layer in layers]

    cfg = getattr(model, "config", None)
    if cfg is not None:
        cfg.use_cache = True
        cfg.save_pretrained(str(dest))
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.save_pretrained(str(dest))
    if tokenizer is not None:
        tokenizer.save_pretrained(str(dest))

    sd = model.state_dict()
    text_cfg = getattr(cfg, "text_config", cfg) if cfg is not None else None
    tied = bool(getattr(cfg, "tie_word_embeddings", False) or getattr(text_cfg, "tie_word_embeddings", False))
    skip_tied_head = tied and (
        "lm_head.weight" in sd
        and ("model.embed_tokens.weight" in sd or "model.language_model.embed_tokens.weight" in sd)
    )

    tmp_shards: list[tuple[Path, list[str]]] = []
    cur_shard: dict[str, torch.Tensor] = {}
    cur_bytes = 0
    total_bytes = 0

    def _flush() -> None:
        nonlocal cur_shard, cur_bytes
        if not cur_shard:
            return
        tmp_p = dest / f".tmp_shard_{len(tmp_shards):05d}.safetensors"
        save_file(cur_shard, str(tmp_p), metadata={"format": "pt"})
        tmp_shards.append((tmp_p, list(cur_shard.keys())))
        cur_shard.clear()
        cur_bytes = 0
        gc.collect()

    for key, val in sd.items():
        if skip_tied_head and key == "lm_head.weight":
            continue
        t_cpu = val.detach().to(device="cpu").contiguous()
        t_bytes = t_cpu.numel() * t_cpu.element_size()
        if cur_shard and (cur_bytes + t_bytes > int(max_shard_bytes)):
            _flush()
        cur_shard[key] = t_cpu
        cur_bytes += t_bytes
        total_bytes += t_bytes
    _flush()

    n_shards = len(tmp_shards)
    if n_shards == 1:
        tmp_shards[0][0].rename(dest / "model.safetensors")
    elif n_shards > 1:
        weight_map: dict[str, str] = {}
        for idx, (tmp_p, keys) in enumerate(tmp_shards, start=1):
            final_name = f"model-{idx:05d}-of-{n_shards:05d}.safetensors"
            tmp_p.rename(dest / final_name)
            for k in keys:
                weight_map[k] = final_name
        index_obj = {"metadata": {"total_size": total_bytes}, "weight_map": weight_map}
        (dest / "model.safetensors.index.json").write_text(json.dumps(index_obj, indent=2), encoding="utf-8")

    (dest / "pruning_report.json").write_text(
        json.dumps(rep_dict, indent=2), encoding="utf-8"
    )
    return dest


def _apply_per_layer_mlp_shapes(model: nn.Module, kept_sizes: Sequence[int]) -> None:
    layers = get_decoder_layers(model)
    if len(layers) != len(kept_sizes):
        raise ValueError(f"Model layers ({len(layers)}) != kept_intermediate_sizes ({len(kept_sizes)})")
    for layer, width in zip(layers, kept_sizes):
        mlp = layer.mlp
        w = int(width)
        if int(mlp.down_proj.in_features) == w:
            continue
        mlp.gate_proj = nn.Linear(mlp.gate_proj.in_features, w, bias=mlp.gate_proj.bias is not None, device=mlp.gate_proj.weight.device, dtype=mlp.gate_proj.weight.dtype)
        mlp.up_proj = nn.Linear(mlp.up_proj.in_features, w, bias=mlp.up_proj.bias is not None, device=mlp.up_proj.weight.device, dtype=mlp.up_proj.weight.dtype)
        mlp.down_proj = nn.Linear(w, mlp.down_proj.out_features, bias=mlp.down_proj.bias is not None, device=mlp.down_proj.weight.device, dtype=mlp.down_proj.weight.dtype)
        if hasattr(mlp, "intermediate_size"):
            mlp.intermediate_size = w


def _load_safetensors_state_dict(src: Path) -> dict[str, torch.Tensor]:
    idx_file = src / "model.safetensors.index.json"
    if idx_file.exists():
        weight_map = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
        state: dict[str, torch.Tensor] = {}
        for shard in sorted(set(weight_map.values())):
            state.update(load_file(str(src / shard), device="cpu"))
        return state
    single = src / "model.safetensors"
    if single.exists():
        return load_file(str(single), device="cpu")
    raise FileNotFoundError(f"No model.safetensors found in {src}")


def load_pruned_model(
    model_dir: Path | str,
    torch_dtype: torch.dtype | None = None,
    device_map: str | None = None,
    load_in_4bit: bool = False,
):
    """Reload a physically compacted CausalLM (uniform or non-uniform MLPs, BF16 or 4-bit NF4)."""
    src = Path(model_dir)
    config = AutoConfig.from_pretrained(str(src))
    rep_path = src / "pruning_report.json"
    kept_sizes: list[int] | None = None
    if rep_path.exists():
        rep = json.loads(rep_path.read_text(encoding="utf-8"))
        kept_sizes = rep.get("kept_intermediate_sizes")

    is_non_uniform = kept_sizes is not None and len(set(kept_sizes)) > 1
    if is_non_uniform:
        assert kept_sizes is not None
        load_dev = "cpu" if load_in_4bit else (device_map if (device_map and device_map != "auto") else "cpu")
        with torch.device("meta"):
            model = AutoModelForCausalLM.from_config(config)
            _apply_per_layer_mlp_shapes(model, kept_sizes)

        idx_file = src / "model.safetensors.index.json"
        if idx_file.exists():
            weight_map = json.loads(idx_file.read_text(encoding="utf-8")).get("weight_map", {})
            shard_files = [src / s for s in sorted(set(weight_map.values()))]
        else:
            single = src / "model.safetensors"
            if not single.exists():
                raise FileNotFoundError(f"No model.safetensors found in {src}")
            shard_files = [single]

        for sf in shard_files:
            shard_sd: dict[str, torch.Tensor] = {}
            with safe_open(str(sf), framework="pt", device=str(load_dev)) as handle:
                for k in handle.keys():
                    t = handle.get_tensor(k)
                    if torch_dtype is not None and t.is_floating_point():
                        t = t.to(torch_dtype)
                    shard_sd[k] = t
            model.load_state_dict(shard_sd, strict=False, assign=True)
            del shard_sd
            gc.collect()

        # Re-initialize non-persistent rotary buffers (inv_freq) on target device so no meta buffers remain
        backbone = _get_text_backbone(model)
        text_cfg = getattr(config, "text_config", config)
        if hasattr(backbone, "rotary_emb"):
            rotary_cls = type(backbone.rotary_emb)
            try:
                backbone.rotary_emb = rotary_cls(config=text_cfg).to(load_dev)
            except TypeError:
                backbone.rotary_emb = rotary_cls(config=text_cfg, device="cpu").to(load_dev)
        if getattr(text_cfg, "tie_word_embeddings", True) and hasattr(model, "tie_weights"):
            model.tie_weights()
        if load_in_4bit:
            tgt_dev = device_map if (device_map and device_map != "auto") else None
            quantize_linear_layers_nf4(model, compute_dtype=(torch_dtype or torch.bfloat16), target_device=tgt_dev)
    elif load_in_4bit:
        from transformers import BitsAndBytesConfig

        bnb_cfg = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=(torch_dtype or torch.bfloat16),
        )
        model = AutoModelForCausalLM.from_pretrained(
            str(src),
            config=config,
            quantization_config=bnb_cfg,
            device_map=device_map or "cuda:0",
        )
    else:
        model = AutoModelForCausalLM.from_pretrained(
            str(src),
            config=config,
            dtype=torch_dtype,
            device_map=device_map,
            low_cpu_mem_usage=bool(device_map is not None),
        )
    tokenizer = None
    if (src / "tokenizer_config.json").exists() or (src / "tokenizer.json").exists():
        tokenizer = AutoTokenizer.from_pretrained(str(src))
    return model, tokenizer
