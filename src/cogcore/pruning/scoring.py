"""Neuron importance scoring for differential MLP stripping (WP1)."""

from __future__ import annotations

from typing import Sequence

import torch
import torch.nn as nn


def get_decoder_layers(model: nn.Module) -> nn.ModuleList:
    """Locate transformer decoder layers on Qwen3/Qwen3.5/SmolLM3/Gemma/Llama CausalLMs or VLMs."""
    inner = getattr(model, "model", model)
    # Handle multimodal VLMs where text backbone lives at model.language_model
    if hasattr(inner, "language_model"):
        inner = inner.language_model
    layers = getattr(inner, "layers", None)
    if layers is None or not isinstance(layers, nn.ModuleList):
        raise ValueError(f"Cannot locate decoder layers on {type(model).__name__}")
    return layers


def _get_text_backbone(model: nn.Module) -> nn.Module:
    inner = getattr(model, "model", model)
    if hasattr(inner, "language_model"):
        inner = inner.language_model
    return inner


def _resolve_mlp_inter_size(layers: nn.ModuleList) -> int:
    return int(layers[0].mlp.down_proj.in_features)


def _tokenize_batches(
    tokenizer,
    texts: Sequence[str],
    batch_size: int,
    max_length: int,
) -> list[dict[str, torch.Tensor]]:
    batches: list[dict[str, torch.Tensor]] = []
    for start in range(0, len(texts), batch_size):
        chunk = list(texts[start : start + batch_size])
        if not chunk:
            continue
        enc = tokenizer(
            chunk,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        batches.append(enc)
    return batches


def _compute_taylor_importance(
    model: nn.Module,
    layers: nn.ModuleList,
    batches: Sequence[dict[str, torch.Tensor]],
    device: torch.device,
) -> torch.Tensor:
    num_layers = len(layers)
    layer_widths = [int(layer.mlp.down_proj.in_features) for layer in layers]
    max_inter = max(layer_widths)
    accum = torch.zeros((num_layers, max_inter), dtype=torch.float64)
    token_counts = torch.zeros(num_layers, dtype=torch.float64)

    saved_req_grad: list[tuple[torch.nn.Parameter, bool]] = []
    for param in model.parameters():
        saved_req_grad.append((param, param.requires_grad))
        param.requires_grad_(False)

    had_gc = bool(getattr(model, "is_gradient_checkpointing", False))
    backbone = _get_text_backbone(model)
    embed_fn = getattr(backbone, "embed_tokens", None)
    if embed_fn is None:
        # Toy/non-HF fallback: allow grads on MLP weights only so backward works.
        for layer in layers:
            for param in layer.mlp.parameters():
                param.requires_grad_(True)
    elif hasattr(model, "gradient_checkpointing_enable") and not had_gc:
        try:
            model.gradient_checkpointing_enable()
        except Exception:
            pass

    was_training = model.training
    model.eval()
    handles = []
    pending_x: dict[int, torch.Tensor] = {}

    def _make_pre_hook(layer_idx: int):
        w = layer_widths[layer_idx]

        def _pre_hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            x = inputs[0]
            if not x.requires_grad:
                return
            pending_x[layer_idx] = x.detach()

            def _grad_hook(grad: torch.Tensor) -> None:
                act = pending_x.get(layer_idx)
                if act is None:
                    return
                sal = (act.float() * grad.detach().float()).abs()
                flat = sal.reshape(-1, w)
                accum[layer_idx, :w] += flat.sum(dim=0).cpu().double()
                token_counts[layer_idx] += flat.shape[0]

            x.register_hook(_grad_hook)

        return _pre_hook

    try:
        for idx, layer in enumerate(layers):
            handles.append(layer.mlp.down_proj.register_forward_pre_hook(_make_pre_hook(idx)))

        use_amp = device.type == "cuda"
        lm_head = getattr(model, "lm_head", None)
        can_chunk_lm = embed_fn is not None and lm_head is not None
        for batch in batches:
            model.zero_grad(set_to_none=True)
            input_ids = batch["input_ids"].to(device)
            attention_mask = batch["attention_mask"].to(device)
            labels = input_ids.clone()
            labels[attention_mask == 0] = -100
            shift_labels = labels[:, 1:].contiguous()
            mask = shift_labels != -100
            if can_chunk_lm and mask.any():
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    inputs_embeds = embed_fn(input_ids).detach().requires_grad_(True)
                    h = backbone(
                        inputs_embeds=inputs_embeds,
                        attention_mask=attention_mask,
                        use_cache=False,
                    ).last_hidden_state[:, :-1, :]
                h_valid = h[mask]
                y_valid = shift_labels[mask]
                n_val = int(y_valid.numel())
                h_det = h_valid.detach().requires_grad_(True)
                for c0 in range(0, n_val, 64):
                    c1 = min(n_val, c0 + 64)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                        logits_c = lm_head(h_det[c0:c1]).float()
                        ce_c = torch.nn.functional.cross_entropy(logits_c, y_valid[c0:c1], reduction="sum") / float(n_val)
                    ce_c.backward()
                    del logits_c, ce_c
                assert h_det.grad is not None
                h_valid.backward(h_det.grad)
                del inputs_embeds, h, h_valid, h_det
            else:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                    out = model(input_ids=input_ids, attention_mask=attention_mask, labels=labels)
                out.loss.backward()
            pending_x.clear()
        model.zero_grad(set_to_none=True)
    finally:
        for h in handles:
            h.remove()
        if not had_gc and hasattr(model, "gradient_checkpointing_disable"):
            try:
                model.gradient_checkpointing_disable()
            except Exception:
                pass
        for param, orig in saved_req_grad:
            param.requires_grad_(orig)
        model.train(was_training)
        if device.type == "cuda":
            torch.cuda.empty_cache()

    scores = torch.zeros((num_layers, max_inter), dtype=torch.float32)
    for idx, w in enumerate(layer_widths):
        raw = (accum[idx, :w] / max(1.0, float(token_counts[idx].item()))).float()
        scores[idx, :w] = raw / max(1e-8, float(raw.mean().item()))
    return scores


def _compute_wanda_importance(
    model: nn.Module,
    layers: nn.ModuleList,
    batches: Sequence[dict[str, torch.Tensor]],
    device: torch.device,
) -> torch.Tensor:
    num_layers = len(layers)
    layer_widths = [int(layer.mlp.down_proj.in_features) for layer in layers]
    max_inter = max(layer_widths)
    sq_sum = torch.zeros((num_layers, max_inter), dtype=torch.float64)
    token_counts = torch.zeros(num_layers, dtype=torch.float64)

    was_training = model.training
    model.eval()
    handles = []

    def _make_pre_hook(layer_idx: int):
        w = layer_widths[layer_idx]

        def _pre_hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...]) -> None:
            flat = inputs[0].detach().float().reshape(-1, w)
            sq_sum[layer_idx, :w] += (flat * flat).sum(dim=0).cpu().double()
            token_counts[layer_idx] += flat.shape[0]

        return _pre_hook

    try:
        for idx, layer in enumerate(layers):
            handles.append(layer.mlp.down_proj.register_forward_pre_hook(_make_pre_hook(idx)))
        with torch.no_grad():
            for batch in batches:
                input_ids = batch["input_ids"].to(device)
                attention_mask = batch["attention_mask"].to(device)
                model(input_ids=input_ids, attention_mask=attention_mask)
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    scores = torch.zeros((num_layers, max_inter), dtype=torch.float32)
    for idx, w in enumerate(layer_widths):
        rms_x = torch.sqrt(sq_sum[idx, :w] / max(1.0, float(token_counts[idx].item()))).float()
        wn = layers[idx].mlp.down_proj.weight.detach().float().norm(dim=0).cpu()
        raw = wn * rms_x
        scores[idx, :w] = raw / max(1e-8, float(raw.mean().item()))
    return scores


def _compute_magnitude_scores(layers: nn.ModuleList) -> torch.Tensor:
    layer_widths = [int(layer.mlp.down_proj.in_features) for layer in layers]
    max_inter = max(layer_widths)
    out = torch.zeros((len(layers), max_inter), dtype=torch.float32)
    for idx, (layer, w) in enumerate(zip(layers, layer_widths)):
        mlp = layer.mlp
        g_norm = mlp.gate_proj.weight.detach().float().norm(dim=1).cpu()
        u_norm = mlp.up_proj.weight.detach().float().norm(dim=1).cpu()
        d_norm = mlp.down_proj.weight.detach().float().norm(dim=0).cpu()
        out[idx, :w] = g_norm + u_norm + d_norm
    return out


def score_mlp_neurons(
    model: nn.Module,
    tokenizer,
    fact_texts: Sequence[str],
    reason_texts: Sequence[str],
    method: str = "contrastive_taylor",
    lam: float = 1.0,
    batch_size: int = 4,
    max_length: int = 256,
    device: str | torch.device | None = None,
    seed: int = 42,
) -> torch.Tensor:
    """Score SwiGLU intermediate neurons with shape [num_layers, max_intermediate_size]."""
    layers = get_decoder_layers(model)
    num_layers = len(layers)
    inter_size = max(int(l.mlp.down_proj.in_features) for l in layers)
    target_device = torch.device(device) if device is not None else next(model.parameters()).device

    if method == "random":
        gen = torch.Generator(device="cpu").manual_seed(seed)
        return torch.rand((num_layers, inter_size), generator=gen, dtype=torch.float32)

    if method == "magnitude":
        return _compute_magnitude_scores(layers)

    reason_batches = _tokenize_batches(tokenizer, reason_texts, batch_size=batch_size, max_length=max_length)
    if not reason_batches:
        raise ValueError("reason_texts must contain at least one non-empty sequence.")

    if method == "wanda_reason":
        return _compute_wanda_importance(model, layers, reason_batches, target_device)

    if method == "wanda_contrastive":
        fact_batches = _tokenize_batches(tokenizer, fact_texts, batch_size=batch_size, max_length=max_length)
        if not fact_batches:
            raise ValueError("fact_texts must contain at least one non-empty sequence.")
        i_reason = _compute_wanda_importance(model, layers, reason_batches, target_device)
        i_fact = _compute_wanda_importance(model, layers, fact_batches, target_device)
        return i_reason - float(lam) * i_fact

    if method == "ratio_wanda_contrastive":
        fact_batches = _tokenize_batches(tokenizer, fact_texts, batch_size=batch_size, max_length=max_length)
        if not fact_batches:
            raise ValueError("fact_texts must contain at least one non-empty sequence.")
        i_reason = _compute_wanda_importance(model, layers, reason_batches, target_device)
        i_fact = _compute_wanda_importance(model, layers, fact_batches, target_device)
        alpha = float(lam) if lam != 1.0 else 0.35
        return (i_reason + 1e-4) / torch.pow(i_fact + 1e-4, alpha)

    if method == "contrastive_taylor":
        fact_batches = _tokenize_batches(tokenizer, fact_texts, batch_size=batch_size, max_length=max_length)
        if not fact_batches:
            raise ValueError("fact_texts must contain at least one non-empty sequence.")
        i_reason = _compute_taylor_importance(model, layers, reason_batches, target_device)
        i_fact = _compute_taylor_importance(model, layers, fact_batches, target_device)
        return i_reason - float(lam) * i_fact

    if method == "ratio_taylor_contrastive":
        fact_batches = _tokenize_batches(tokenizer, fact_texts, batch_size=batch_size, max_length=max_length)
        if not fact_batches:
            raise ValueError("fact_texts must contain at least one non-empty sequence.")
        i_reason = _compute_taylor_importance(model, layers, reason_batches, target_device)
        i_fact = _compute_taylor_importance(model, layers, fact_batches, target_device)
        alpha = float(lam) if lam != 1.0 else 0.35
        return (i_reason + 1e-4) / torch.pow(i_fact + 1e-4, alpha)

    raise ValueError(f"Unknown pruning scoring method: {method!r}")


@torch.no_grad()
def score_layer_block_influence(
    model: nn.Module,
    tokenizer,
    reason_texts: Sequence[str],
    *,
    batch_size: int = 2,
    max_length: int = 256,
    device: str | torch.device | None = None,
) -> list[float]:
    """Compute ShortGPT Block Influence BI(l) = 1 - E[cos(h_in, h_out)] on reasoning texts.

    Lower BI means the layer barely changes representations and is safer to drop/merge.
    """
    layers = get_decoder_layers(model)
    n_layers = len(layers)
    target_device = torch.device(device) if device is not None else next(model.parameters()).device
    batches = _tokenize_batches(tokenizer, reason_texts, batch_size=batch_size, max_length=max_length)
    if not batches:
        return [1.0] * n_layers

    was_training = model.training
    model.eval()
    cos_sums = [0.0] * n_layers
    tok_counts = [0] * n_layers
    handles = []

    def _make_hook(l_idx: int):
        def _hook(_mod: nn.Module, inputs: tuple[torch.Tensor, ...], output: Any) -> None:
            h_in = inputs[0]
            h_out = output[0] if isinstance(output, tuple) else output
            x_in = h_in.detach().float().reshape(-1, h_in.shape[-1])
            x_out = h_out.detach().float().reshape(-1, h_out.shape[-1])
            cos = torch.nn.functional.cosine_similarity(x_in, x_out, dim=-1)
            cos_sums[l_idx] += float(cos.sum().item())
            tok_counts[l_idx] += int(cos.numel())

        return _hook

    try:
        for i, layer in enumerate(layers):
            handles.append(layer.register_forward_hook(_make_hook(i)))
        for batch in batches:
            model(
                input_ids=batch["input_ids"].to(target_device),
                attention_mask=batch["attention_mask"].to(target_device),
                use_cache=False,
            )
    finally:
        for h in handles:
            h.remove()
        model.train(was_training)

    return [1.0 - (cos_sums[i] / float(max(1, tok_counts[i]))) for i in range(n_layers)]
