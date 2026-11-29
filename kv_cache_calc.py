#!/usr/bin/env python3
"""Calculate KV-cache size for a HuggingFace model configuration.

The calculation is for the standard K/V cache of decoder attention:

    bytes/token = num_layers * 2 * num_kv_heads * head_dim * bytes_per_element

For MLA models (for example DeepSeek V2/V3) the compressed latent cache is
used instead:

    bytes/token = num_layers * (kv_lora_rank + qk_rope_head_dim) * bytes_per_element

This is a model-configuration calculator.  The actual server may use a
different KV-cache dtype, a sliding-window cache, a page allocator, or an
architecture-specific layout; those caveats are printed as warnings.

Examples
--------
  python3 kv_cache_calc.py Qwen/Qwen3-14B
  python3 kv_cache_calc.py Qwen/Qwen3-14B --context-lengths 8192,32768,131072
  python3 kv_cache_calc.py Qwen/Qwen3-14B --dtype fp8_e4m3 \
      --context-lengths 1048576 --batch-size 128 --json-out runs/kv.json
  python3 kv_cache_calc.py /models/Qwen3-14B --local-files-only
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

from transformers import AutoConfig

DEFAULT_CONTEXTS = "1024,4096,8192,32768,131072"

DTYPE_BYTES: Dict[str, int] = {
    "float16": 2,
    "bfloat16": 2,
    "float32": 4,
    "float64": 8,
    "fp8_e4m3": 1,
    "fp8_e5m2": 1,
    "int8": 1,
    "uint8": 1,
}

DTYPE_ALIASES: Dict[str, str] = {
    "fp16": "float16",
    "half": "float16",
    "bf16": "bfloat16",
    "float": "float32",
    "fp32": "float32",
    "double": "float64",
    "fp64": "float64",
    "fp8": "fp8_e4m3",
    "float8_e4m3fn": "fp8_e4m3",
    "float8_e4m3": "fp8_e4m3",
    "e4m3": "fp8_e4m3",
    "float8_e5m2": "fp8_e5m2",
    "e5m2": "fp8_e5m2",
    "uint8": "uint8",
}

DTYPE_CHOICES = ("auto", "float16", "bfloat16", "float32", "float64",
                 "fp8", "fp8_e4m3", "fp8_e5m2", "int8", "uint8")


def human_bytes(value: float) -> str:
    value = float(value)
    units = ("B", "KiB", "MiB", "GiB", "TiB", "PiB")
    index = 0
    while abs(value) >= 1024.0 and index < len(units) - 1:
        value /= 1024.0
        index += 1
    if index == 0:
        return "%d B" % int(round(value))
    return "%.3f %s" % (value, units[index])


def _first_attr(config: Any, names: Sequence[str]) -> Any:
    for name in names:
        value = getattr(config, name, None)
        if value is not None:
            return value
    return None


def _as_positive_int(value: Any, label: str) -> int:
    try:
        out = int(value)
    except Exception:
        raise SystemExit("%s must be an integer (got %r)" % (label, value))
    if out <= 0:
        raise SystemExit("%s must be > 0 (got %r)" % (label, value))
    return out


def _parse_contexts(args: argparse.Namespace) -> List[int]:
    values: List[int] = []
    if args.context_lengths:
        for piece in args.context_lengths.replace(" ", ",").split(","):
            piece = piece.strip()
            if not piece:
                continue
            try:
                value = int(piece, 0)
            except ValueError:
                raise SystemExit("invalid context length %r" % piece)
            if value <= 0:
                raise SystemExit("context lengths must be > 0 (got %r)" % piece)
            values.append(value)
    for value in args.context_length or []:
        if value <= 0:
            raise SystemExit("context lengths must be > 0 (got %r)" % value)
        values.append(int(value))
    if not values:
        raise SystemExit("no context lengths specified")
    return sorted(set(values))


def _normalize_dtype_name(value: Any) -> Optional[str]:
    if value is None:
        return None
    text = str(value).strip().lower()
    if text in ("", "none", "auto", "torch.auto"):
        return None
    text = text.replace("torch.", "").replace("-", "_")
    text = DTYPE_ALIASES.get(text, text)
    if text in DTYPE_BYTES:
        return text
    return None


def _resolve_dtype(args: argparse.Namespace, config: Any,
                   warnings: List[str]) -> Tuple[str, int]:
    if args.dtype != "auto":
        name = _normalize_dtype_name(args.dtype)
        if name is None:
            raise SystemExit("unsupported --dtype %r" % args.dtype)
        return name, DTYPE_BYTES[name]

    # Prefer an explicit KV-cache dtype, then the model dtype.  Configs from
    # newer transformers expose `dtype`; older ones expose `torch_dtype`.
    for attr in ("kv_cache_dtype", "dtype", "torch_dtype"):
        raw = getattr(config, attr, None)
        name = _normalize_dtype_name(raw)
        if name is not None:
            return name, DTYPE_BYTES[name]

    warnings.append(
        "model config has no usable dtype; assuming bfloat16. "
        "Pass --dtype explicitly if the server uses another KV-cache dtype."
    )
    return "bfloat16", DTYPE_BYTES["bfloat16"]


def _load_config(args: argparse.Namespace) -> Any:
    kwargs: Dict[str, Any] = {
        "revision": args.revision,
        "local_files_only": args.local_files_only,
        "trust_remote_code": args.trust_remote_code,
    }
    if args.hf_token:
        kwargs["token"] = args.hf_token
    try:
        return AutoConfig.from_pretrained(args.model, **kwargs)
    except OSError as exc:
        offline_env = os.environ.get("HF_HUB_OFFLINE", "").lower() in ("1", "true", "yes")
        hint = ""
        if args.local_files_only or offline_env:
            hint = (
                "\n\nThe model config is not in the local HuggingFace cache for this "
                "Python environment, and network access is disabled.\n"
                "Options:\n"
                "  1. Run once without --local-files-only (and without HF_HUB_OFFLINE=1) "
                "to download the config.\n"
                "  2. Pre-download the repository with huggingface-cli and pass the "
                "local directory as the model argument.\n"
                "  3. Set HF_HOME to the cache containing the model config."
            )
        raise SystemExit("could not load model config %r: %s%s"
                         % (args.model, exc, hint)) from exc


def _count_attention_layers(config: Any, total_layers: int,
                            warnings: List[str]) -> int:
    """Count attention layers when a hybrid model exposes layer_types.

    Linear-attention/Mamba layers do not have a standard K/V cache and their
    recurrent state is not included in this calculator.
    """
    layer_types = getattr(config, "layer_types", None)
    if not isinstance(layer_types, (list, tuple)) or not layer_types:
        return total_layers

    names = [str(item).strip().lower().replace("-", "_") for item in layer_types]
    attention_names = {
        "full_attention", "full", "attention", "self_attention",
        "sliding_attention", "sliding", "global_attention",
    }
    n_attention = sum(1 for item in names if item in attention_names)
    if n_attention == 0:
        return total_layers
    if n_attention != total_layers:
        warnings.append(
            "model has %d/%d layers marked as attention; only those layers are "
            "included in the KV-cache formula. Linear-attention/Mamba state and "
            "hybrid-cache overhead are not included."
            % (n_attention, total_layers)
        )
    return n_attention


@dataclass
class KVCacheFormula:
    mode: str
    total_layers: int
    attention_layers: int
    num_attention_heads: Optional[int]
    num_kv_heads: Optional[int]
    head_dim: Optional[int]
    kv_lora_rank: Optional[int]
    qk_rope_head_dim: Optional[int]
    dtype: str
    dtype_bytes: int
    bytes_per_token_per_layer: float
    bytes_per_token: float
    formula: str
    warnings: List[str]


def _build_formula(config: Any, dtype: str, dtype_bytes: int,
                   warnings: List[str]) -> KVCacheFormula:
    total_layers = _as_positive_int(
        _first_attr(config, ("num_hidden_layers", "n_layer", "num_layers", "n_layers")),
        "num_hidden_layers",
    )
    num_heads = _first_attr(
        config, ("num_attention_heads", "n_heads", "num_heads"))
    hidden_size = _first_attr(config, ("hidden_size", "n_embd", "d_model"))
    if num_heads is not None:
        num_heads = _as_positive_int(num_heads, "num_attention_heads")
    elif hidden_size is None:
        raise SystemExit("config has no num_attention_heads or hidden_size")

    attention_layers = _count_attention_layers(config, total_layers, warnings)

    kv_lora_rank = _first_attr(config, ("kv_lora_rank",))
    qk_rope_head_dim = _first_attr(
        config, ("qk_rope_head_dim", "rope_head_dim", "qk_rope_dim"))

    # MLA-family models store a compressed latent + rope key rather than
    # explicit per-head K/V tensors.
    if kv_lora_rank is not None:
        kv_lora_rank = _as_positive_int(kv_lora_rank, "kv_lora_rank")
        rope_dim = int(qk_rope_head_dim) if qk_rope_head_dim is not None else 0
        if rope_dim < 0:
            raise SystemExit("qk_rope_head_dim must be >= 0")
        if rope_dim == 0:
            warnings.append(
                "kv_lora_rank is present but qk_rope_head_dim was not found; "
                "the latent cache is calculated without the rope-key term."
            )
        per_layer = float((kv_lora_rank + rope_dim) * dtype_bytes)
        per_token = per_layer * attention_layers
        return KVCacheFormula(
            mode="mla",
            total_layers=total_layers,
            attention_layers=attention_layers,
            num_attention_heads=num_heads,
            num_kv_heads=None,
            head_dim=None,
            kv_lora_rank=kv_lora_rank,
            qk_rope_head_dim=rope_dim,
            dtype=dtype,
            dtype_bytes=dtype_bytes,
            bytes_per_token_per_layer=per_layer,
            bytes_per_token=per_token,
            formula="attention_layers * (kv_lora_rank + qk_rope_head_dim) * dtype_bytes",
            warnings=warnings,
        )

    if num_heads is None:
        raise SystemExit("config has no num_attention_heads for a standard K/V cache")

    num_kv_heads = _first_attr(
        config, ("num_key_value_heads", "num_kv_heads", "n_head_kv", "kv_heads"))
    if num_kv_heads is None:
        num_kv_heads = num_heads
        warnings.append(
            "config has no num_key_value_heads; assuming multi-head attention "
            "(num_kv_heads = num_attention_heads)."
        )
    else:
        num_kv_heads = _as_positive_int(num_kv_heads, "num_key_value_heads")

    head_dim = _first_attr(
        config, ("head_dim", "attention_head_dim", "kv_head_dim"))
    if head_dim is None:
        if hidden_size is None:
            raise SystemExit("config has neither head_dim nor hidden_size")
        head_dim = int(hidden_size) // num_heads
    else:
        if isinstance(head_dim, (list, tuple)):
            values = sorted({int(x) for x in head_dim})
            if len(values) != 1:
                raise SystemExit("config has varying attention_head_dim: %r" % (head_dim,))
            head_dim = values[0]
        head_dim = _as_positive_int(head_dim, "head_dim")

    per_layer = float(2 * num_kv_heads * head_dim * dtype_bytes)
    per_token = per_layer * attention_layers
    return KVCacheFormula(
        mode="gqa",
        total_layers=total_layers,
        attention_layers=attention_layers,
        num_attention_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=int(head_dim),
        kv_lora_rank=None,
        qk_rope_head_dim=None,
        dtype=dtype,
        dtype_bytes=dtype_bytes,
        bytes_per_token_per_layer=per_layer,
        bytes_per_token=per_token,
        formula="attention_layers * 2 * num_kv_heads * head_dim * dtype_bytes",
        warnings=warnings,
    )


def _build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Calculate KV-cache size for a HuggingFace model config.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("model",
                   help="HuggingFace repo id (e.g. Qwen/Qwen3-14B) or local config directory")
    p.add_argument("--context-lengths", default=DEFAULT_CONTEXTS,
                   help="comma-separated context token counts")
    p.add_argument("--context-length", type=int, action="append", default=[],
                   help="additional context length; may be repeated")
    p.add_argument("--batch-size", type=int, default=1,
                   help="number of sequences to size for")
    p.add_argument("--page-size", type=int, default=1,
                   help="cache page/block size in tokens; context is rounded up per sequence")
    p.add_argument("--dtype", choices=DTYPE_CHOICES, default="auto",
                   help="KV-cache element dtype; auto reads the model config")
    p.add_argument("--revision", default=None,
                   help="HuggingFace revision to load")
    p.add_argument("--local-files-only", action="store_true",
                   help="only use an already-cached model config; never access the Hub")
    p.add_argument("--trust-remote-code", action="store_true",
                   help="allow custom model config code")
    p.add_argument("--hf-token", default=None,
                   help="optional HuggingFace token for gated/private repos")
    p.add_argument("--json-out", default="",
                   help="write the calculation to JSON")
    return p


def _context_table(args: argparse.Namespace, formula: KVCacheFormula,
                   contexts: Sequence[int]) -> List[Dict[str, Any]]:
    batch = args.batch_size
    page_size = args.page_size
    rows: List[Dict[str, Any]] = []
    for context in contexts:
        blocks = (context + page_size - 1) // page_size
        allocated = blocks * page_size
        per_seq = formula.bytes_per_token * allocated
        batch_total = per_seq * batch
        rows.append({
            "context_tokens": context,
            "allocated_tokens": allocated,
            "blocks": blocks,
            "per_token_bytes": formula.bytes_per_token,
            "per_sequence_bytes": per_seq,
            "per_sequence_human": human_bytes(per_seq),
            "batch_bytes": batch_total,
            "batch_human": human_bytes(batch_total),
            "batch_size": batch,
        })
    return rows


def _print_result(args: argparse.Namespace, config: Any,
                  formula: KVCacheFormula, rows: Sequence[Dict[str, Any]]) -> None:
    print("model:       %s" % args.model)
    print("config:      %s (model_type=%s)"
          % (config.__class__.__name__, getattr(config, "model_type", "?")))
    if args.revision:
        print("revision:    %s" % args.revision)
    print("attention:   %d/%d layers, %s heads, %s"
          % (formula.attention_layers, formula.total_layers,
             formula.num_attention_heads if formula.num_attention_heads is not None else "?",
             "MLA latent cache" if formula.mode == "mla" else "GQA/MHA K/V cache"))
    if formula.mode == "mla":
        print("MLA dims:    kv_lora_rank=%s qk_rope_head_dim=%s"
              % (formula.kv_lora_rank, formula.qk_rope_head_dim))
    else:
        print("K/V:         kv_heads=%s head_dim=%s"
              % (formula.num_kv_heads, formula.head_dim))
    print("KV dtype:    %s (%d byte%s/element)"
          % (formula.dtype, formula.dtype_bytes,
             "" if formula.dtype_bytes == 1 else "s"))
    print("per token:   %s" % human_bytes(formula.bytes_per_token))
    print("per layer:   %s/token" % human_bytes(formula.bytes_per_token_per_layer))
    print("formula:     %s" % formula.formula)
    print("page size:   %d token%s | batch: %d sequence%s"
          % (args.page_size, "" if args.page_size == 1 else "s",
             args.batch_size, "" if args.batch_size == 1 else "s"))
    print()
    print("%12s %12s %14s %16s %16s"
          % ("context", "allocated", "KV/token", "KV/sequence", "KV/batch"))
    for row in rows:
        print("%12d %12d %14s %16s %16s"
              % (row["context_tokens"], row["allocated_tokens"],
                 human_bytes(row["per_token_bytes"]),
                 row["per_sequence_human"], row["batch_human"]))
    print()
    print("Binary units: KiB/MiB/GiB.  KV/sequence uses allocated tokens after page rounding.")
    if formula.warnings:
        print("\nwarnings:")
        for warning in formula.warnings:
            print("  - %s" % warning)


def _max_context(config: Any) -> Optional[int]:
    for name in ("max_position_embeddings", "max_seq_len", "max_sequence_length",
                 "model_max_length"):
        value = getattr(config, name, None)
        if isinstance(value, int) and value > 0:
            return value
    return None


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = _build_parser().parse_args(argv)
    if args.batch_size < 1:
        raise SystemExit("--batch-size must be >= 1")
    if args.page_size < 1:
        raise SystemExit("--page-size must be >= 1")
    contexts = _parse_contexts(args)

    config = _load_config(args)
    warnings: List[str] = []
    dtype, dtype_bytes = _resolve_dtype(args, config, warnings)
    formula = _build_formula(config, dtype, dtype_bytes, warnings)

    max_context = _max_context(config)
    if max_context is not None and max(contexts) > max_context:
        warnings.append(
            "requested context (%d) exceeds max_position_embeddings (%d); "
            "the formula still computes the full-cache size."
            % (max(contexts), max_context)
        )
    sliding_window = _first_attr(config, ("sliding_window", "sliding_window_size"))
    if isinstance(sliding_window, int) and sliding_window > 0:
        warnings.append(
            "model declares sliding_window=%d; actual servers may cap the cache "
            "below the full context size." % sliding_window
        )

    rows = _context_table(args, formula, contexts)
    _print_result(args, config, formula, rows)

    if args.json_out:
        result = {
            "model": args.model,
            "revision": args.revision,
            "config_class": config.__class__.__name__,
            "model_type": getattr(config, "model_type", None),
            "mode": formula.mode,
            "formula": formula.formula,
            "dtype": formula.dtype,
            "dtype_bytes": formula.dtype_bytes,
            "total_layers": formula.total_layers,
            "attention_layers": formula.attention_layers,
            "num_attention_heads": formula.num_attention_heads,
            "num_kv_heads": formula.num_kv_heads,
            "head_dim": formula.head_dim,
            "kv_lora_rank": formula.kv_lora_rank,
            "qk_rope_head_dim": formula.qk_rope_head_dim,
            "bytes_per_token": formula.bytes_per_token,
            "batch_size": args.batch_size,
            "page_size": args.page_size,
            "contexts": rows,
            "warnings": warnings,
        }
        out = Path(args.json_out).expanduser()
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n",
                       encoding="utf-8")
        print("\nwrote JSON: %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
