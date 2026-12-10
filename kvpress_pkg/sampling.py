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

Storage normally reports no total (mooncake is bounded by cluster config,
not by the engine) -- that tier gets no fake endpoint, only a note and the
degradation probe past the last finite saturation.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

TIERS: Sequence[Tuple[str, str]] = (
    ("device", "device_tokens"),
    ("host", "host_tokens"),
    ("storage", "storage_total_tokens"),
)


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
    }
    if per <= 0:
        out["notes"].append("footprint is not positive; nothing to plan")
        return out
    sats = saturations(cache, per, safety)
    points = set()
    if cap >= 1:
        points.add(1)                       # the no-contention baseline
    prev = 0
    last_finite = 0
    for name, k in sats:
        out["saturation"][name] = k
        if k is None:
            out["benefit_intervals"][name] = None
            out["notes"].append(
                "%s reports no size: no finite saturation, so no bounded "
                "benefit interval (treated as unbounded)" % name)
            continue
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
        # the degradation probe past the last finite knee: how fast does the
        # curve fall once even the deepest reported tier is over capacity
        tail = min(cap, max(last_finite + 2,
                            int(round(1.5 * last_finite))))
        if tail > last_finite + 1:
            points.add(tail)
    clamped = sorted(p for p in points if 1 <= p <= cap)
    dropped = len([p for p in points if p > cap])
    if dropped:
        out["notes"].append(
            "%d point(s) above --max-concurrency=%d dropped"
            % (dropped, cap))
    out["concurrency"] = clamped
    return out
