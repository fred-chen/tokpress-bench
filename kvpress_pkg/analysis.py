"""Pure cache-attribution analysis over archived tokspress results.

Nothing here talks to a server: it reads a result file and the engine adaptor,
so old runs can be re-analysed after the rules change.
"""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence

from .adaptors.base import Adaptor, Attribution, Telemetry
from .telemetry import diff_counters

TIER_ORDER = ("device", "host", "storage", "mixed", "miss", "unavailable")


def analyze_samples(samples: Sequence[Dict[str, Any]],
                    adaptor: Adaptor,
                    target_prompt_tokens: int) -> List[Attribution]:
    return [adaptor.classify(sample, target_prompt_tokens) for sample in samples]


def summarize(attributions: Sequence[Attribution]) -> Dict[str, Any]:
    counts = {tier: 0 for tier in TIER_ORDER}
    tokens = {tier: 0 for tier in TIER_ORDER}
    confidence = {"high": 0, "low": 0, "none": 0}
    backends: Dict[str, int] = {}
    ignored = 0
    for item in attributions:
        counts[item.tier] = counts.get(item.tier, 0) + 1
        tokens[item.tier] = tokens.get(item.tier, 0) + (item.cached_tokens or 0)
        confidence[item.confidence] = confidence.get(item.confidence, 0) + 1
        if item.storage_backend:
            backends[item.storage_backend] = backends.get(
                item.storage_backend, 0) + 1
        ignored += item.ignored_tokens
    return {
        "requests": len(attributions),
        "tier_counts": {k: v for k, v in counts.items() if v},
        "tier_tokens": {k: v for k, v in tokens.items() if v},
        "confidence": {k: v for k, v in confidence.items() if v},
        "storage_backends": backends,
        "ignored_tokens_below_threshold": ignored,
    }


def cross_check_sglang(attributions: Sequence[Attribution],
                       before: Optional[Telemetry],
                       after: Optional[Telemetry]) -> Dict[str, Any]:
    """Compare per-request SGLang attribution with metric counter deltas."""
    if before is None or after is None:
        return {"available": False, "reason": "no telemetry snapshots"}
    delta = diff_counters(before, after,
                          "sglang:prefill_effective_tokens_total")
    if not delta:
        return {"available": False,
                "reason": "sglang:prefill_effective_tokens_total not sampled"}
    from_metrics = {
        "device": int(delta.get("device_hit", 0)),
        "host": int(delta.get("host_hit", 0)),
        "storage": int(delta.get("storage_hit", 0)),
        "input": int(delta.get("input", 0)),
    }
    from_samples = {
        "device": sum(item.device for item in attributions),
        "host": sum(item.host for item in attributions),
        "storage": sum(item.storage for item in attributions),
    }
    consistent = all(from_metrics[key] == from_samples[key]
                     for key in ("device", "host", "storage"))
    return {
        "available": True,
        "consistent": consistent,
        "from_metrics": from_metrics,
        "from_samples": from_samples,
        "note": ("metric counter deltas lag behind log intervals; a small "
                 "mismatch is expected if the run finished inside one interval")
        if not consistent else "",
    }


def preflight(adaptor: Adaptor, detection: Any,
              telemetry: Optional[Telemetry]) -> List[str]:
    probe_view = {
        "server_info": detection.server_info,
        "metrics": detection.metrics,
        "version": detection.version,
        "owned_by": detection.owned_by,
    }
    return adaptor.preflight(probe_view, telemetry)
