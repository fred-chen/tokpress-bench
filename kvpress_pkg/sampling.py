"""Recommended concurrency ladders from what the engine REPORTS.

detect knows the tier sizes (device_tokens, host_tokens, storage_total_tokens)
and the caller tells it the workload geometry (prompt M, decode N, turns K,
fresh user tokens L per turn).  One conversation occupies its RECORDED round
whole -- prefix plus what it is generating -- so a tier saturates when that
footprint no longer fits C times:

    K_tier = floor(safety * cumulative_tokens(tier) / footprint)

The benefit interval of a tier is the concurrency range its presence is what
serves -- (K_previous, K_tier].  A ladder worth running guarantees, per tier
with a finite interval:

  * at least `min_points` samples INSIDE that interval (a two-point interval
    cannot show a knee -- three points can show a slope), and
  * a sample immediately below and immediately above each saturation point
    (the knee is between them; a point ON it is included too when it is a
    legal concurrency).

Storage reports no total through the engine (mooncake is bounded by its
cluster config, not by anything /server_info will say).  Two rules keep its
benefit band sampled anyway:

  * if the backend config names its segment size (mooncake's
    `global_segment_size`) and the engine anchored bytes-per-token elsewhere
    (hicache_size GiB <-> host_tokens), the budget is CONVERTED -- an
    estimated knee, clearly labelled and included in `estimated`;
  * when the size truly cannot be known, the open-ended band past the last
    finite knee still gets at least `min_points` geometric probes -- a
    benefit interval with one point is a coin flip, not a measurement.

Either way at least `min_points` samples land past the last finite knee
(degradation slope), within --max-concurrency.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

TIERS: Sequence[Tuple[str, str]] = (
    ("device", "device_tokens"),
    ("host", "host_tokens"),
    ("storage", "storage_total_tokens"),
)


def _parse_size(text: Any) -> Optional[float]:
    """16e9 bytes from "16gb", "16 GiB", "16" or a bare number; None if the
    string is not a size at all."""
    if isinstance(text, (int, float)) and not isinstance(text, bool):
        return float(text)
    t = str(text or "").strip().lower().replace(" ", "")
    if not t:
        return None
    for suf, mult in (("tib", 1024.0 ** 4), ("gib", 1024.0 ** 3),
                      ("mib", 1024.0 ** 2), ("kib", 1024.0),
                      ("tb", 1e12), ("gb", 1e9), ("mb", 1e6), ("kb", 1e3),
                      ("b", 1.0)):
        if t.endswith(suf):
            t = t[:-len(suf)]
            try:
                return float(t) * mult
            except ValueError:
                return None
    try:
        return float(t)
    except ValueError:
        return None


def _bytes_per_token(cache: Dict[str, Any]) -> Optional[float]:
    """The engine's OWN bytes/token ratio: hicache_size sized the host pool
    that reports host_tokens -- the same KV layout every tier stores."""
    ht = cache.get("host_tokens")
    gib = cache.get("hicache_size_gib")
    if (isinstance(ht, (int, float)) and ht > 0
            and isinstance(gib, (int, float)) and gib > 0):
        return gib * (1024.0 ** 3) / float(ht)
    return None


def footprint(prompt: int, decode: int, turns: int = 1,
              new_prompt: int = 0) -> int:
    """Tokens one conversation holds while its recorded (last) round runs:
    M + (K-1)*(N+L) of prefix plus the N tokens it is generating -- the same
    geometry capacity sweeps measure, so the ladders agree with K bounds."""
    return int(prompt) + (max(1, int(turns)) - 1) * (
        int(decode) + int(new_prompt or 0)) + int(decode)


def saturations(cache: Dict[str, Any], per_request: int,
                safety: float = 0.9) -> List[Tuple[str, Optional[int]]]:
    """K per tier from the CUMULATIVE budget (host holds what device spills,
    storage holds what host spills), mirroring the sweep's warm_target maths.
    None = that tier reports no size (unknown or unbounded)."""
    out: List[Tuple[str, Optional[int]]] = []
    total = 0.0
    for name, key in TIERS:
        tok = cache.get(key)
        if not isinstance(tok, (int, float)) or tok <= 0:
            out.append((name, None))
            continue
        total += float(tok)
        out.append((name, max(1, int(math.floor(safety * total
                                               / per_request)))))
    return out


def _fill(ints: List[int], lo: int, hi: int, min_points: int) -> List[int]:
    """Grow the in-interval set until min_points by splitting its largest
    gap -- midpoints first, because a knee between two kept points is
    bracketed by them."""
    while len(ints) < min_points and len(ints) < hi - lo + 1:
        bounds = [lo - 1] + ints + [hi + 1]
        g = max(range(len(bounds) - 1), key=lambda i: bounds[i + 1]
                - bounds[i])
        if bounds[g + 1] - bounds[g] <= 1:
            break
        ints = sorted(set(ints) | {(bounds[g] + bounds[g + 1]) // 2})
    return ints


def recommend(cache: Dict[str, Any], prompt: int, decode: int,
              turns: int = 1, new_prompt: int = 0, safety: float = 0.9,
              cap: int = 512, min_points: int = 3) -> Dict[str, Any]:
    """The list plus the reasoning behind every point, so a human can argue
    with it and --concurrency can consume it verbatim."""
    per = footprint(prompt, decode, turns, new_prompt)
    out: Dict[str, Any] = {
        "footprint_tokens": per,
        "geometry": {"prompt": int(prompt), "decode": int(decode),
                     "turns": max(1, int(turns)),
                     "new_prompt_tokens": int(new_prompt or 0)},
        "safety": float(safety),
        "saturation": {},
        "benefit_intervals": {},
        "concurrency": [],
        "notes": [],
        "estimated": [],
    }
    if per <= 0:
        out["notes"].append("footprint is not positive; nothing to plan")
        return out
    points = set()
    if cap >= 1:
        points.add(1)                       # the no-contention baseline
    prev = 0
    last_finite = 0
    total = 0.0
    open_band: Optional[str] = None
    for name, key in TIERS:
        k: Optional[int] = None
        tok = cache.get(key)
        if isinstance(tok, (int, float)) and tok > 0:
            total += float(tok)
            k = max(1, int(math.floor(safety * total / per)))
        elif name == "storage" and cache.get("storage_attached"):
            bpt = _bytes_per_token(cache)
            seg = _parse_size((cache.get("storage_config") or {}).get(
                "global_segment_size"))
            if bpt and seg:
                est_tokens = seg / bpt
                total += est_tokens
                k = max(1, int(math.floor(safety * total / per)))
                out["estimated"].append("storage")
                out["notes"].append(
                    "storage K is ESTIMATED: global_segment_size=%s at "
                    "%.1f KiB/token (engine's own hicache_size %s GiB = %s "
                    "host tokens) -> ~%s tok of L3 budget"
                    % ((cache.get("storage_config") or {}).get(
                        "global_segment_size"), bpt / 1024.0,
                       cache.get("hicache_size_gib"),
                       "{:,}".format(int(cache["host_tokens"])),
                       "{:,.0f}".format(est_tokens)))
                if str((cache.get("storage_config") or {}).get(
                        "enable_ssd_offload")).lower() in ("true", "1"):
                    out["notes"].append(
                        "ssd offload is on: the SSD tier sits BEYOND the "
                        "estimated segment budget; probes past K also "
                        "sample it")
        if k is None:
            out["saturation"][name] = None
            if name == "storage" and cache.get("storage_attached"):
                # present but unmeasurable: an OPEN benefit band -- it still
                # owes the caller min_points of probes past the last knee
                out["benefit_intervals"][name] = [prev + 1, None]
                open_band = name
                out["notes"].append(
                    "storage is attached but reports no size and no "
                    "convertible segment config: its benefit band "
                    "(%d, inf) is sampled by geometric probes only"
                    % prev)
            else:
                out["benefit_intervals"][name] = None
                out["notes"].append(
                    "%s reports no size: no saturation, no benefit interval"
                    % name)
            continue
        out["saturation"][name] = k
        if k <= prev:
            out["benefit_intervals"][name] = None
            out["notes"].append(
                "%s adds no rows over the tier above it (K=%d): its benefit "
                "interval is empty" % (name, k))
            prev = k
            continue
        out["benefit_intervals"][name] = [prev + 1, k]
        # bracket the knee: one point below, on, and above the saturation
        for c in (k - 1, k, k + 1):
            if 1 <= c <= cap:
                points.add(c)
        if k - 1 < 1:
            out["notes"].append(
                "%s saturates at K=%d: nothing exists below the knee to "
                "sample" % (name, k))
        inside = _fill(sorted(p for p in points if prev < p <= k),
                       prev + 1, k, min_points)
        points.update(inside)
        prev = k
        last_finite = k
    dropped = 0
    if last_finite:
        # past the last finite knee -- the open storage band, or simply the
        # degradation slope of the deepest bounded tier -- keep the same
        # promise: min_points samples, geometric so the band spreads out
        # instead of hugging the knee
        d = max(2, int(math.ceil(last_finite * 0.5)))
        guard = last_finite
        while len([p for p in points if last_finite < p <= cap]) < min_points:
            nxt = guard + d
            if nxt > cap:
                out["notes"].append(
                    "only %d point(s) fit past K=%d within --max-concurrency"
                    "=%d (raise it to widen the %s band)"
                    % (len([p for p in points if last_finite < p <= cap]),
                       last_finite, cap, open_band or "degradation"))
                break
            points.add(nxt)
            guard = nxt
            d *= 2
    clamped = sorted(p for p in points if 1 <= p <= cap)
    dropped = len([p for p in points if p > cap])
    if dropped:
        out["notes"].append(
            "%d point(s) above --max-concurrency=%d dropped"
            % (dropped, cap))
    out["concurrency"] = clamped
    return out
