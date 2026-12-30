"""Native disk-paged modular KV cartridge (.kvcart) runtime for Cognitive Core.

Wires Cartridges at Scale (CAS, arXiv:2606.04557) + prompt-aligned disjoint OOD abstention
directly into the public `cogcore` CLI, Python API, and MCP server:
  - KVRuntimeManager: LRU disk-paged mount/swap/unplug/status + 3-way CAS router.
  - pack_kv_cartridge: pack PDF/MD/TXT/HTML/JSON/CSV/code sources into a self-studied .kvcart.
  - query_kv_cartridge: route query, page shard(s) under memory cap, and generate with prefix KV.
    Supports model_id="demo://kv-offline" for fast deterministic zero-GPU verification.
"""

from __future__ import annotations

import math
import random
import re
import time
from pathlib import Path
from typing import Any, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F

from cogcore.memory.cas_cartridges import (
    DiskPagedBudgetManager,
    ModularKVCartridgeMeta,
    ThreeWayCASRouter,
    _kv_nbytes,
    concatenate_kv_prefixes,
    dequantize_kv_int4,
    is_packed_int4_kv,
    load_kv_cartridge,
    load_kv_cartridge_meta,
    save_kv_cartridge,
    stitch_kv_prefixes,
)
from cogcore.runtime.cartridge import ABSTAIN_TEXT, _collect_files, _content_tokens, _extract_passages_from_file
from cogcore.runtime.probes import LinearProbeArtifact, _get_decoder_layers

_SYS_GROUNDED = (
    "Answer the question concisely using ONLY the provided context. "
    f"If the context is insufficient or contradictory/unanswerable, reply exactly: {ABSTAIN_TEXT}"
)
_SYS_V2_POLICY = (
    "You are Cognitive Core, a strict evidence-grounded reasoning assistant. "
    "Answer concisely using ONLY the provided evidence shards ([S1], [S2], ...). "
    "Do NOT rely on outside knowledge or prior assumptions. "
    "When two dated policy shards conflict, the newer effective date governs. "
    "If two equal-authority sources directly contradict each other, reply starting with: CONFLICT: "
    f"If the evidence is insufficient to answer, reply exactly: {ABSTAIN_TEXT}"
)
CONFLICT_OVERRIDE_TEXT = "CONFLICT: equal-authority sources disagree."

_DEFAULT_OOD_TRAIN_QS: tuple[str, ...] = (
    "What is the company's policy on personal cryptocurrency wallets in 2029?",
    "What is the CEO's home street address according to this document?",
    "What exact dollar penalty did the regulator impose in Q4 2031?",
    "How many quantum processors were delivered to the Mars facility?",
    "What is the private encryption key escrow passcode?",
    "What was the employee cafeteria menu price for salmon in 2025?",
)


def _format_chat(tok: Any, user_msg: str, system_msg: str = _SYS_GROUNDED) -> str:
    msgs = [{"role": "system", "content": system_msg}, {"role": "user", "content": user_msg}]
    if hasattr(tok, "apply_chat_template") and getattr(tok, "chat_template", None):
        try:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True, enable_thinking=False)
        except TypeError:
            return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    return f"{system_msg}\n\n{user_msg}\nAssistant:"


def _resolve_device(device: str) -> torch.device:
    if device == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(device)


def _build_dynamic_cache(
    k_list: Sequence[torch.Tensor],
    v_list: Sequence[torch.Tensor],
    *,
    dtype: torch.dtype,
) -> Any:
    from transformers import DynamicCache

    cache = DynamicCache()
    for li, (kt, vt) in enumerate(zip(k_list, v_list)):
        cache.update(kt.to(dtype=dtype), vt.to(dtype=dtype), li)
    return cache


def _extract_auto_qa_pairs(corpus_text: str, title: str, max_pairs: int = 12) -> list[tuple[str, str]]:
    """Derive concise grounded self-study QA pairs from factual sentences when none are supplied."""
    sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+|\n+", corpus_text) if len(s.strip()) >= 20]
    pairs: list[tuple[str, str]] = []
    for sent in sentences:
        clean = re.sub(r"^#+\s*", "", sent).strip()
        if not clean:
            continue
        # Simple numeric/policy/clause heuristic for high-signal auto-QA
        m_is = re.match(r"^([^:.,;]{3,65}?)\s+(?:is|are|must be|shall be)\s+(.{3,100}?)\.?$", clean, re.I)
        if m_is:
            subj, obj = m_is.group(1).strip(), m_is.group(2).strip().rstrip(".")
            pairs.append((f"According to {title}, what about {subj}?", clean))
        elif re.search(r"\b\d+(?:\.\d+)?\s*(?:hours?|days?|months?|years?|%|USD|\$|€|ms|GB|MB)\b", clean, re.I):
            toks = sorted(_content_tokens(clean))[:4]
            kw = " ".join(toks) if toks else title
            pairs.append((f"What does {title} specify regarding {kw}?", clean))
        if len(pairs) >= max_pairs:
            break
    if not pairs and sentences:
        pairs.append((f"Summarize the key facts in {title}.", " ".join(sentences[:3])[:260]))
    return pairs[:max_pairs]


def _extract_keywords(text: str, title: str, limit: int = 24) -> list[str]:
    counts: dict[str, int] = {}
    for tok in _content_tokens(f"{title} {text}"):
        if len(tok) >= 3 or tok.isdigit():
            counts[tok] = counts.get(tok, 0) + 1
    ranked = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
    return [k for k, _ in ranked[:limit]]


def _load_sources(sources: Sequence[str | Path], chunk_words: int = 180) -> tuple[str, list[str]]:
    paths = _collect_files([Path(s).expanduser() for s in sources])
    if not paths:
        raise FileNotFoundError("No supported source documents found for kv-pack.")
    texts: list[str] = []
    titles: list[str] = []
    for p in paths:
        passages = _extract_passages_from_file(p, chunk_words=chunk_words, overlap_words=24)
        for ps in passages:
            texts.append(ps.text)
            titles.append(ps.title)
    if not texts:
        raise ValueError("Source files contained no extractable text.")
    return "\n\n".join(texts), titles


def _get_rotary_emb(model: Any) -> Any | None:
    """Locate the decoder rotary embedding module if present."""
    inner = getattr(model, "model", None)
    if inner is not None:
        lm = getattr(inner, "language_model", None)
        if lm is not None and getattr(lm, "rotary_emb", None) is not None:
            return lm.rotary_emb
        if getattr(inner, "rotary_emb", None) is not None:
            return inner.rotary_emb
    return getattr(model, "rotary_emb", None)


def _get_no_rope_layers(model: Any) -> list[int]:
    """Return layer indices that omit RoPE (e.g., SmolLM3 NoPE layers), if declared."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return []
    nrl = getattr(cfg, "no_rope_layers", None)
    if not nrl:
        return []
    return [i for i, flag in enumerate(nrl) if int(flag) == 0]


def _extract_past_kv(past: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
    if hasattr(past, "layers") and len(past.layers) > 0:
        return [(ly.keys.detach().cpu(), ly.values.detach().cpu()) for ly in past.layers]
    if hasattr(past, "key_cache") and len(past.key_cache) > 0:
        return [(k.detach().cpu(), v.detach().cpu()) for k, v in zip(past.key_cache, past.value_cache)]
    return [(k.detach().cpu(), v.detach().cpu()) for k, v in past]


def pack_kv_cartridge(
    sources: Sequence[str | Path],
    output_path: str | Path,
    model_id: str,
    *,
    name: str | None = None,
    domain: str = "custom",
    kv_tokens: int = 128,
    steps: int = 160,
    lr: float = 1.5e-2,
    device: str = "auto",
    qa_pairs: Sequence[tuple[str, str]] | None = None,
    ood_abstain_qs: Sequence[str] | None = None,
    seed: int = 42,
    pack_mode: str = "self_study",
    max_prefill_tokens: int = 4096,
    store_source_text: bool = True,
    max_source_chars: int = 32000,
) -> dict[str, Any]:
    """Pack source documents into a modular .kvcart + sidecar .meta.json.

    pack_mode:
      - "self_study"   : compact gradient-distilled prefix KV (CAS).
      - "prefill_bf16" : single-pass BF16 prefill KV (exact parity, <0.5s).
      - "prefill_int4" : single-pass prefill KV saved with nibble-packed INT4 (~3.8x smaller).
    """
    if pack_mode not in ("self_study", "prefill_bf16", "prefill_int4"):
        raise ValueError(f"Unsupported pack_mode: {pack_mode}")
    random.seed(seed)
    torch.manual_seed(seed)
    out_p = Path(output_path).expanduser()
    out_p.parent.mkdir(parents=True, exist_ok=True)
    title = (name or out_p.stem).strip()
    corpus_text, _titles = _load_sources(sources)
    keywords = _extract_keywords(corpus_text, title)
    src_text = corpus_text[:max_source_chars] if store_source_text else ""
    src_truncated = bool(store_source_text and len(corpus_text) > max_source_chars)
    quant_mode = "int4" if pack_mode == "prefill_int4" else "none"

    if model_id == "demo://kv-offline":
        # Lightweight deterministic CPU stub for zero-GPU testing & CI verification.
        stub_kv = [(torch.zeros((1, 2, kv_tokens, 8), dtype=torch.float32), torch.zeros((1, 2, kv_tokens, 8), dtype=torch.float32))]
        meta = ModularKVCartridgeMeta(
            cartridge_id=re.sub(r"[^a-zA-Z0-9._-]+", "_", title).strip("_").lower() or out_p.stem,
            domain=domain,
            title=title,
            n_tokens=kv_tokens,
            n_layers=1,
            n_kv_heads=2,
            head_dim=8,
            dtype="float32",
            keywords=keywords,
            quant_mode=quant_mode,
            pack_mode=pack_mode,
            source_text=src_text,
            source_text_truncated=src_truncated,
            prefill_truncated=False,
        )
        saved = save_kv_cartridge(out_p, stub_kv, meta, quant_mode=quant_mode)
        return load_kv_cartridge_meta(saved).to_dict()

    from transformers import AutoModelForCausalLM, AutoTokenizer

    dev = _resolve_device(device)
    tok = AutoTokenizer.from_pretrained(model_id)
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
        low_cpu_mem_usage=True,
        device_map={"": dev} if dev.type == "cuda" else None,
    )
    if dev.type != "cuda":
        model = model.to(dev)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    model_dtype = next(model.parameters()).dtype
    n_layers = int(model.config.num_hidden_layers)

    if pack_mode in ("prefill_bf16", "prefill_int4"):
        t0 = time.perf_counter()
        raw_ids = tok(corpus_text, add_special_tokens=False)["input_ids"]
        prefill_truncated = len(raw_ids) > max_prefill_tokens
        enc = tok(corpus_text, return_tensors="pt", truncation=True, max_length=max_prefill_tokens, add_special_tokens=False)
        inp = enc["input_ids"].to(dev)
        with torch.no_grad():
            try:
                pkv = model(input_ids=inp, use_cache=True, logits_to_keep=1).past_key_values
            except TypeError:
                pkv = model(input_ids=inp, use_cache=True).past_key_values
        kv_layers = _extract_past_kv(pkv)
        n_tok = int(kv_layers[0][0].shape[-2])
        meta = ModularKVCartridgeMeta(
            cartridge_id=re.sub(r"[^a-zA-Z0-9._-]+", "_", title).strip("_").lower() or out_p.stem,
            domain=domain,
            title=title,
            n_tokens=n_tok,
            n_layers=len(kv_layers),
            n_kv_heads=int(kv_layers[0][0].shape[1]),
            head_dim=int(kv_layers[0][0].shape[3]),
            dtype=str(kv_layers[0][0].dtype),
            keywords=keywords,
            quant_mode=quant_mode,
            pack_mode=pack_mode,
            source_text=src_text,
            source_text_truncated=src_truncated,
            prefill_truncated=prefill_truncated,
        )
        saved = save_kv_cartridge(out_p, kv_layers, meta, quant_mode=quant_mode)
        res = load_kv_cartridge_meta(saved).to_dict()
        res["pack_elapsed_sec"] = round(time.perf_counter() - t0, 3)
        res["path"] = str(saved)
        return res

    pairs = list(qa_pairs) if qa_pairs else _extract_auto_qa_pairs(corpus_text, title)
    if not pairs:
        raise ValueError("Unable to derive self-study QA pairs from source documents.")

    # Warm-start (K, V) from actual KV states of corpus_text
    enc_init = tok(corpus_text, return_tensors="pt", truncation=True, max_length=max(kv_tokens, 512))
    init_ids = enc_init["input_ids"].to(dev)
    if init_ids.shape[1] < kv_tokens:
        reps = (kv_tokens + init_ids.shape[1] - 1) // init_ids.shape[1]
        init_ids = init_ids.repeat(1, reps)[:, :kv_tokens]
    else:
        init_ids = init_ids[:, :kv_tokens]

    with torch.no_grad():
        pkv = model(input_ids=init_ids, use_cache=True).past_key_values
        k_params = nn.ParameterList()
        v_params = nn.ParameterList()
        for li in range(n_layers):
            if hasattr(pkv, "layers"):
                kt, vt = pkv.layers[li].keys, pkv.layers[li].values
            else:
                kt, vt = pkv[li]
            k_params.append(nn.Parameter(kt.detach().to(device=dev, dtype=torch.float32).clone()))
            v_params.append(nn.Parameter(vt.detach().to(device=dev, dtype=torch.float32).clone()))

    opt = torch.optim.AdamW(list(k_params) + list(v_params), lr=lr, weight_decay=0.0)
    warmup = max(1, steps // 10)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt,
        lambda s: float(s + 1) / float(warmup)
        if s < warmup
        else 0.1 + 0.9 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, (s - warmup) / float(max(1, steps - warmup))))),
    )

    backbone = getattr(model, "model", model)
    lm_head = model.lm_head
    eos_id = getattr(tok, "eos_token_id", None)
    abstain_pool = list(ood_abstain_qs) if ood_abstain_qs else list(_DEFAULT_OOD_TRAIN_QS)
    rng = random.Random(seed)
    t0 = time.perf_counter()

    def _chunked_kl_ce(h_s: torch.Tensor, h_t: torch.Tensor, y_val: torch.Tensor, kl_w: float, ce_w: float, denom: float) -> float:
        n_val = int(y_val.numel())
        h_det = h_s.detach().requires_grad_(True)
        tot = 0.0
        for c0 in range(0, n_val, 32):
            c1 = min(n_val, c0 + 32)
            s_log = lm_head(h_det[c0:c1]).float()
            with torch.no_grad():
                t_log = lm_head(h_t[c0:c1]).float()
            kl = F.kl_div(F.log_softmax(s_log, dim=-1), F.softmax(t_log, dim=-1), reduction="sum")
            ce = F.cross_entropy(s_log, y_val[c0:c1], reduction="sum")
            loss = (kl_w * kl + ce_w * ce) / float(max(1, n_val) * denom)
            loss.backward()
            tot += float(loss.detach().item())
        assert h_det.grad is not None
        h_s.backward(h_det.grad)
        return tot

    def _fwd_student(p_ids: list[int], c_ids: list[int]) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        full_s = p_ids + c_ids
        lbl_s = ([-100] * len(p_ids)) + c_ids
        s_lbl = torch.tensor(lbl_s[1:], dtype=torch.long, device=dev)
        s_mask = s_lbl != -100
        if not s_mask.any():
            return None, None
        s_inp = torch.tensor([full_s], dtype=torch.long, device=dev)
        q_len = int(s_inp.shape[1])
        cache = _build_dynamic_cache(k_params, v_params, dtype=model_dtype)
        attn = torch.ones((1, kv_tokens + q_len), dtype=torch.long, device=dev)
        pos = torch.arange(kv_tokens, kv_tokens + q_len, dtype=torch.long, device=dev).unsqueeze(0)
        h_s = backbone(input_ids=s_inp, attention_mask=attn, position_ids=pos, past_key_values=cache, use_cache=True).last_hidden_state[0, :-1, :][s_mask]
        return h_s, s_lbl[s_mask]

    for _step in range(steps):
        opt.zero_grad(set_to_none=True)
        # 2 on-context self-study micro-batches
        for _ in range(2):
            q_txt, ans_txt = pairs[rng.randrange(len(pairs))]
            s_prm = _format_chat(tok, f"Question: {q_txt}")
            t_prm = _format_chat(tok, f"Context:\n{corpus_text[:4500]}\n\nQuestion: {q_txt}")
            p_ids = list(tok(s_prm, add_special_tokens=False, truncation=True, max_length=512)["input_ids"])
            tp_ids = list(tok(t_prm, add_special_tokens=False, truncation=True, max_length=1536)["input_ids"])
            c_ids = list(tok(str(ans_txt).strip(), add_special_tokens=False, truncation=True, max_length=192)["input_ids"])
            if eos_id is not None:
                c_ids.append(int(eos_id))
            t_lbl = torch.tensor(([-100] * len(tp_ids)) + c_ids, dtype=torch.long, device=dev)[1:]
            t_mask = t_lbl != -100
            if not t_mask.any():
                continue
            with torch.no_grad():
                h_t = backbone(input_ids=torch.tensor([tp_ids + c_ids], dtype=torch.long, device=dev), use_cache=False).last_hidden_state[0, :-1, :][t_mask]
            h_s, y_val = _fwd_student(p_ids, c_ids)
            if h_s is not None and y_val is not None:
                nv = min(int(y_val.numel()), int(h_t.shape[0]))
                _chunked_kl_ce(h_s[:nv], h_t[:nv], y_val[:nv], kl_w=0.75, ce_w=0.25, denom=3.5)

        # Prompt-aligned OOD abstention replay (question_only, 1.5x weight)
        ab_q = abstain_pool[rng.randrange(len(abstain_pool))]
        ab_p = _format_chat(tok, f"Question: {ab_q}")
        ap_ids = list(tok(ab_p, add_special_tokens=False, truncation=True, max_length=512)["input_ids"])
        ac_ids = list(tok(ABSTAIN_TEXT, add_special_tokens=False, truncation=True, max_length=64)["input_ids"])
        if eos_id is not None:
            ac_ids.append(int(eos_id))
        a_lbl = torch.tensor(([-100] * len(ap_ids)) + ac_ids, dtype=torch.long, device=dev)[1:]
        a_mask = a_lbl != -100
        if a_mask.any():
            with torch.no_grad():
                h_ta = backbone(input_ids=torch.tensor([ap_ids + ac_ids], dtype=torch.long, device=dev), use_cache=False).last_hidden_state[0, :-1, :][a_mask]
            h_sa, y_va = _fwd_student(ap_ids, ac_ids)
            if h_sa is not None and y_va is not None:
                nv = min(int(y_va.numel()), int(h_ta.shape[0]))
                _chunked_kl_ce(h_sa[:nv], h_ta[:nv], y_va[:nv], kl_w=0.50, ce_w=0.50, denom=3.5 / 1.5)

        torch.nn.utils.clip_grad_norm_(list(k_params) + list(v_params), 1.0)
        opt.step()
        sched.step()

    kv_layers = [(k.detach().to(device="cpu", dtype=model_dtype), v.detach().to(device="cpu", dtype=model_dtype)) for k, v in zip(k_params, v_params)]
    meta = ModularKVCartridgeMeta(
        cartridge_id=re.sub(r"[^a-zA-Z0-9._-]+", "_", title).strip("_").lower() or out_p.stem,
        domain=domain,
        title=title,
        n_tokens=kv_tokens,
        n_layers=n_layers,
        n_kv_heads=int(kv_layers[0][0].shape[1]),
        head_dim=int(kv_layers[0][0].shape[3]),
        dtype=str(kv_layers[0][0].dtype),
        keywords=keywords,
        quant_mode="none",
        pack_mode="self_study",
        source_text=src_text,
    )
    saved = save_kv_cartridge(out_p, kv_layers, meta)
    res = load_kv_cartridge_meta(saved).to_dict()
    res["pack_elapsed_sec"] = round(time.perf_counter() - t0, 2)
    res["qa_pair_count"] = len(pairs)
    res["path"] = str(saved)
    return res


class KVRuntimeManager:
    """Thread-friendly manager for disk-paged .kvcart shards with 3-way CAS routing."""

    def __init__(self, max_resident_mb: float = 96.0, *, device: str | torch.device = "cpu") -> None:
        self.device = torch.device(device)
        self.budget = DiskPagedBudgetManager(max_resident_mb=max_resident_mb, device=self.device)
        self.swap_count = 0
        self._paths: dict[str, Path] = {}
        self._model_cache: dict[tuple[str, str], tuple[Any, Any, torch.device]] = {}

    def get_or_load_model(self, model_id: str, *, device: str = "auto") -> tuple[Any, Any, torch.device]:
        """Return a cached (model, tokenizer, device) tuple, loading from disk only on cache miss."""
        dev = _resolve_device(device)
        key = (model_id, str(dev))
        cached = self._model_cache.get(key)
        if cached is not None:
            return cached

        from transformers import AutoModelForCausalLM, AutoTokenizer

        tok = AutoTokenizer.from_pretrained(model_id)
        if tok.pad_token is None:
            tok.pad_token = tok.eos_token
        model = AutoModelForCausalLM.from_pretrained(
            model_id,
            dtype=torch.bfloat16 if dev.type == "cuda" else torch.float32,
            low_cpu_mem_usage=True,
            device_map={"": dev} if dev.type == "cuda" else None,
        )
        if dev.type != "cuda":
            model = model.to(dev)
        model.eval()
        entry = (model, tok, dev)
        self._model_cache[key] = entry
        return entry

    def unload_models(self) -> int:
        """Clear all cached HF models from memory and release unused CUDA cache if present."""
        count = len(self._model_cache)
        self._model_cache.clear()
        if count and torch.cuda.is_available():
            torch.cuda.empty_cache()
        return count

    def register_kv(self, path: str | Path) -> dict[str, Any]:
        p = Path(path).expanduser().resolve()
        meta = self.budget.register(p)
        self._paths[meta.cartridge_id] = p
        return meta.to_dict()

    def register_dir(self, dir_path: str | Path) -> list[dict[str, Any]]:
        dp = Path(dir_path).expanduser()
        out = []
        for p in sorted(dp.glob("*.kvcart")):
            if p.with_suffix(p.suffix + ".meta.json").is_file():
                out.append(self.register_kv(p))
        return out

    def swap_kv(self, new_path: str | Path, *, old_id: str | None = None) -> dict[str, Any]:
        """Stage and validate replacement .kvcart before mutating prior catalog or resident state."""
        resolved = Path(new_path).expanduser().resolve()
        new_meta = load_kv_cartridge_meta(resolved)
        # Validate payload loads cleanly (and fits budget) before touching existing state.
        staged_payload, _ = load_kv_cartridge(resolved, device=self.budget.device, dequantize=False)
        staged_nbytes = _kv_nbytes(staged_payload)
        if self.budget.strict_budget and staged_nbytes > self.budget.max_resident_bytes:
            raise MemoryError(
                f"Replacement cartridge {new_meta.cartridge_id!r} ({staged_nbytes / (1024 * 1024):.2f} MiB) "
                f"exceeds max_resident_mb={self.budget.max_resident_bytes / (1024 * 1024):.2f} MiB."
            )
        if old_id and old_id in self._paths:
            self.unplug(old_id)
        else:
            # Clear both resident caches and stale catalog entries so old docs cannot remain routable.
            self.unplug_all()
        self._paths[new_meta.cartridge_id] = resolved
        self.budget._catalog[new_meta.cartridge_id] = (resolved, new_meta)
        self.budget._evict_for(staged_nbytes, protected={new_meta.cartridge_id})
        if self.budget.strict_budget and self.budget._resident_bytes + staged_nbytes > self.budget.max_resident_bytes:
            raise MemoryError(
                f"Protected working set ({(self.budget._resident_bytes + staged_nbytes) / (1024 * 1024):.2f} MiB) "
                f"exceeds max_resident_mb={self.budget.max_resident_bytes / (1024 * 1024):.2f} MiB."
            )
        self.budget._resident[new_meta.cartridge_id] = (staged_payload, staged_nbytes)
        self.budget._resident.move_to_end(new_meta.cartridge_id)
        self.budget._resident_bytes += staged_nbytes
        self.budget.misses += 1
        self.swap_count += 1
        return {"mounted": new_meta.to_dict(), "swap_count": self.swap_count, "budget": self.budget.stats()}

    def unplug(self, cartridge_id: str) -> dict[str, Any]:
        self._paths.pop(cartridge_id, None)
        self.budget._catalog.pop(cartridge_id, None)
        if cartridge_id in self.budget._resident:
            _kv, nbytes = self.budget._resident.pop(cartridge_id)
            self.budget._resident_bytes -= nbytes
            self.budget.evictions += 1
        return {"unplugged": cartridge_id, "budget": self.budget.stats()}

    def unplug_all(self) -> dict[str, Any]:
        n_evicted = self.budget.evict_all()
        n_cat = len(self._paths)
        self._paths.clear()
        self.budget._catalog.clear()
        return {"unplugged_count": n_cat, "evicted_resident": n_evicted, "budget": self.budget.stats()}

    def route_query(self, query: str, *, top_k: int = 1) -> dict[str, Any]:
        t0 = time.perf_counter()
        router = ThreeWayCASRouter(self.budget.catalog, min_overlap=1)
        decision = router.route(query, top_m=top_k)
        decision["router_latency_ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return decision

    def status(self) -> dict[str, Any]:
        return {
            "swap_count": self.swap_count,
            "catalog_ids": sorted(self._paths.keys()),
            "catalog": [m.to_dict() for m in self.budget.catalog.values()],
            "cached_models": sorted(k[0] for k in self._model_cache),
            "budget": self.budget.stats(),
        }


def query_kv_cartridge(
    manager: KVRuntimeManager,
    query: str,
    model_id: str,
    *,
    max_new_tokens: int = 64,
    device: str = "auto",
    top_k: int = 1,
    sufficiency_probe_path: str | Path | None = None,
    sufficiency_threshold: float | None = None,
    precedence_probe_path: str | Path | None = None,
    precedence_threshold: float | None = None,
    verify_policy_conflict: bool = False,
    use_rope_stitch: bool = True,
    system_prompt: str | None = None,
) -> dict[str, Any]:
    """Route a query through ThreeWayCASRouter, page .kvcart shard(s) under budget, and decode.

    Supports:
      - Nibble-packed INT4 .kvcart decompression on the fly.
      - Exact RoPE-delta stitching across multiple independent KV shards.
      - Optional <1 ms mid-layer Sufficiency Probe gating (zero extra forward passes).
      - Optional Selective Joint Re-Prefill + Precedence Probe gating when
        verify_policy_conflict=True and >=2 shards with stored source_text are mounted.
    """
    t_req0 = time.perf_counter()
    decision = manager.route_query(query, top_k=top_k)
    route = decision["route"]
    cids = list(decision["cartridge_ids"])
    t_fetch0 = time.perf_counter()
    fetched = manager.budget.fetch(cids) if route == "MOUNT_KV_SHARDS" and cids else []
    fetch_ms = (time.perf_counter() - t_fetch0) * 1000.0
    quant_modes = {cid: manager.budget.catalog[cid].quant_mode for cid in cids if cid in manager.budget.catalog}

    if route == "STRICT_ABSTAIN":
        return {
            "answer": ABSTAIN_TEXT,
            "route": route,
            "mounted_ids": [],
            "fetch_ms": round(fetch_ms, 3),
            "ttft_ms": 0.0,
            "total_request_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
            "router_latency_ms": decision["router_latency_ms"],
            "probe_sufficiency": None,
            "probe_precedence": None,
            "probe_escalated": False,
            "used_joint_prefill": False,
            "joint_prefill_ms": 0.0,
            "quant_modes": quant_modes,
            "budget": manager.budget.stats(),
        }

    # Fail closed if policy verification is requested on truncated plaintext sidecars.
    if verify_policy_conflict and route == "MOUNT_KV_SHARDS" and len(cids) >= 2:
        truncated_cids = [
            cid for cid in cids
            if cid in manager.budget.catalog and getattr(manager.budget.catalog[cid], "source_text_truncated", False)
        ]
        if truncated_cids:
            names = ", ".join(truncated_cids)
            return {
                "answer": f"CONFLICT: incomplete source sidecar ({names}); full document re-read required.",
                "route": route,
                "mounted_ids": cids,
                "fetch_ms": round(fetch_ms, 3),
                "ttft_ms": 0.0,
                "total_request_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
                "router_latency_ms": decision["router_latency_ms"],
                "probe_sufficiency": None,
                "probe_precedence": None,
                "probe_escalated": True,
                "used_joint_prefill": False,
                "joint_prefill_ms": 0.0,
                "quant_modes": quant_modes,
                "budget": manager.budget.stats(),
            }

    if model_id == "demo://kv-offline":
        if route == "BYPASS_REASONING":
            ans = f"[demo bypass] {query}"
        else:
            titles = ", ".join(manager.budget.catalog[cid].title for cid in cids)
            ans = f"[demo kv-mounted: {titles}]"
        return {
            "answer": ans,
            "route": route,
            "mounted_ids": cids,
            "fetch_ms": round(fetch_ms, 3),
            "ttft_ms": 0.5,
            "total_request_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
            "router_latency_ms": decision["router_latency_ms"],
            "probe_sufficiency": None,
            "probe_precedence": None,
            "probe_escalated": False,
            "used_joint_prefill": False,
            "joint_prefill_ms": 0.0,
            "quant_modes": quant_modes,
            "budget": manager.budget.stats(),
        }

    model, tok, dev = manager.get_or_load_model(model_id, device=device)
    model_dtype = next(model.parameters()).dtype

    can_joint = (
        verify_policy_conflict
        and route == "MOUNT_KV_SHARDS"
        and len(cids) >= 2
        and all(bool(manager.budget.catalog[cid].source_text.strip()) for cid in cids)
    )
    probe_suff_res: dict[str, Any] | None = None
    probe_prec_res: dict[str, Any] | None = None
    used_joint = False
    joint_prefill_ms = 0.0
    p_len = 0

    def _run_with_optional_hook(
        probe_path: str | Path | None,
        threshold: float | None,
        fwd_fn: Any,
    ) -> tuple[Any, dict[str, Any] | None]:
        if probe_path is None:
            return fwd_fn(), None
        art = LinearProbeArtifact.from_npz(probe_path)
        layers = _get_decoder_layers(model)
        if not (1 <= art.layer_index <= len(layers)):
            raise ValueError(f"Probe layer_index={art.layer_index} out of bounds for {len(layers)} layers.")
        captured: dict[str, Any] = {}

        def _hook(_mod: Any, _inp: Any, out_h: Any) -> None:
            t = out_h[0] if isinstance(out_h, (tuple, list)) else out_h
            captured["vec"] = t[0, -1, :].detach().float().cpu().numpy()

        handle = layers[art.layer_index - 1].register_forward_hook(_hook)
        try:
            res = fwd_fn()
        finally:
            handle.remove()
        if "vec" not in captured:
            return res, None
        return res, art.decide(captured["vec"], threshold=threshold)

    if can_joint:
        used_joint = True
        sys_msg = system_prompt or _SYS_V2_POLICY
        shard_blocks = "\n".join(
            f"[S{si + 1}]\n{manager.budget.catalog[cid].source_text.strip()}\n"
            for si, cid in enumerate(cids)
        )
        joint_user = f"Evidence Shards:\n{shard_blocks}\nQuestion: {query}\nShort Answer:"
        prompt = _format_chat(tok, joint_user, system_msg=sys_msg)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        with torch.no_grad():
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            out, probe_prec_res = _run_with_optional_hook(
                precedence_probe_path,
                precedence_threshold,
                lambda: model(input_ids=ids, use_cache=True),
            )
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            joint_prefill_ms = (time.perf_counter() - t0) * 1000.0
            ttft_ms = joint_prefill_ms
            if probe_prec_res is not None and probe_prec_res["decision"]:
                shard_labels = [
                    {"cartridge_id": cid, "title": manager.budget.catalog[cid].title}
                    if cid in manager.budget.catalog
                    else {"cartridge_id": cid, "title": cid}
                    for cid in cids
                ]
                return {
                    "answer": CONFLICT_OVERRIDE_TEXT,
                    "route": route,
                    "mounted_ids": cids,
                    "escalated_shards": shard_labels,
                    "fetch_ms": round(fetch_ms, 3),
                    "ttft_ms": round(ttft_ms, 2),
                    "total_request_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
                    "router_latency_ms": decision["router_latency_ms"],
                    "probe_sufficiency": None,
                    "probe_precedence": probe_prec_res,
                    "probe_escalated": True,
                    "used_joint_prefill": True,
                    "joint_prefill_ms": round(joint_prefill_ms, 2),
                    "quant_modes": quant_modes,
                    "budget": manager.budget.stats(),
                }
    else:
        sys_msg = system_prompt or (_SYS_GROUNDED if route == "MOUNT_KV_SHARDS" else "Answer concisely.")
        prompt = _format_chat(tok, f"Question: {query}" if route == "MOUNT_KV_SHARDS" else query, system_msg=sys_msg)
        ids = tok(prompt, return_tensors="pt", add_special_tokens=False)["input_ids"].to(dev)
        q_len = int(ids.shape[1])

        with torch.no_grad():
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            t0 = time.perf_counter()
            if fetched:
                deq_list: list[list[tuple[torch.Tensor, torch.Tensor]]] = []
                for _cid, payload in fetched:
                    if is_packed_int4_kv(payload):
                        deq_list.append(dequantize_kv_int4(payload, dtype=model_dtype, device=dev))
                    else:
                        deq_list.append([(k.to(device=dev, dtype=model_dtype).clone(), v.to(device=dev, dtype=model_dtype).clone()) for k, v in payload])
                rotary = _get_rotary_emb(model) if (use_rope_stitch and len(deq_list) >= 2) else None
                no_rope = _get_no_rope_layers(model) if rotary is not None else None
                composed = stitch_kv_prefixes(deq_list, rotary_emb=rotary, no_rope_layers=no_rope) if rotary is not None else concatenate_kv_prefixes(deq_list)
                ks = [k for k, _ in composed]
                vs = [v for _, v in composed]
                dc = _build_dynamic_cache(ks, vs, dtype=model_dtype)
                p_len = int(ks[0].shape[-2])
                attn = torch.ones((1, p_len + q_len), device=dev, dtype=torch.long)
                pos = torch.arange(p_len, p_len + q_len, device=dev, dtype=torch.long).unsqueeze(0)
                out, probe_suff_res = _run_with_optional_hook(
                    sufficiency_probe_path,
                    sufficiency_threshold,
                    lambda: model(input_ids=ids, past_key_values=dc, attention_mask=attn, position_ids=pos, use_cache=True),
                )
            else:
                p_len = 0
                out = model(input_ids=ids, use_cache=True)
            if dev.type == "cuda":
                torch.cuda.synchronize(dev)
            ttft_ms = (time.perf_counter() - t0) * 1000.0
            if probe_suff_res is not None and probe_suff_res["decision"]:
                return {
                    "answer": ABSTAIN_TEXT,
                    "route": route,
                    "mounted_ids": cids,
                    "fetch_ms": round(fetch_ms, 3),
                    "ttft_ms": round(ttft_ms, 2),
                    "total_request_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
                    "router_latency_ms": decision["router_latency_ms"],
                    "probe_sufficiency": probe_suff_res,
                    "probe_precedence": None,
                    "probe_escalated": True,
                    "used_joint_prefill": False,
                    "joint_prefill_ms": 0.0,
                    "quant_modes": quant_modes,
                    "budget": manager.budget.stats(),
                }

    with torch.no_grad():
        gen_ids: list[int] = []
        nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        eos_id = getattr(tok, "eos_token_id", None)
        cur_len = p_len + int(ids.shape[1])
        use_ext_pos = bool(fetched and not used_joint)
        for _ in range(max_new_tokens):
            tid = int(nxt.item())
            if eos_id is not None and tid == int(eos_id):
                break
            gen_ids.append(tid)
            cur_len += 1
            if use_ext_pos:
                attn_s = torch.ones((1, cur_len), device=dev, dtype=torch.long)
                pos_s = torch.tensor([[cur_len - 1]], device=dev, dtype=torch.long)
                out = model(input_ids=nxt, past_key_values=out.past_key_values, attention_mask=attn_s, position_ids=pos_s, use_cache=True)
            else:
                out = model(input_ids=nxt, past_key_values=out.past_key_values, use_cache=True)
            nxt = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)

    ans = tok.decode(gen_ids, skip_special_tokens=True).strip()
    return {
        "answer": ans,
        "route": route,
        "mounted_ids": cids,
        "fetch_ms": round(fetch_ms, 3),
        "ttft_ms": round(ttft_ms, 2),
        "total_request_ms": round((time.perf_counter() - t_req0) * 1000.0, 2),
        "router_latency_ms": decision["router_latency_ms"],
        "probe_sufficiency": probe_suff_res,
        "probe_precedence": probe_prec_res,
        "probe_escalated": False,
        "used_joint_prefill": used_joint,
        "joint_prefill_ms": round(joint_prefill_ms, 2),
        "quant_modes": quant_modes,
        "budget": manager.budget.stats(),
    }
