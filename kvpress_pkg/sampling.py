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

Storage is UNBOUNDED SPACE (the user's rule): its real capacity is never
sized -- not by /server_info, not by converting the backend's segment
config.  Where an L3 exists, its hit band (K_last_finite, inf) simply owes
`min_points` geometric probes -- a benefit interval with one point is a
coin flip, not a measurement -- and the probe walk stops only at
--max-concurrency (with a note saying how many fit).  The same "min_points
past the last finite knee" promise holds for fully bounded ladders too, so
the degradation slope is always measurable.
"""
from __future__ import annotations

import importlib.util
import math
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

TIERS: Sequence[Tuple[str, str]] = (
    ("device", "device_tokens"),
    ("host", "host_tokens"),
    ("storage", "storage_total_tokens"),
)


def scenario_geometry(name: str):
    """Resolve a capacity-sweep scenario -- a name ("coding"), an alias
    ("编程"), or the custom M+N shape ("8193+128") -- to (label, M, N).

    The table lives in e2e/cache_benefit.py (SCENARIO_TABLE and its aliases,
    the single source of truth the sweeps themselves plan with); it is
    loaded lazily by file path -- the module defines helpers with no
    import-time side effects -- so detect stays a standalone package
    command until someone actually asks for a scenario."""
    raw = str(name).strip()
    m = re.match(r"^(\d+)\+(\d+)$", raw)
    if m:
        return None, int(m.group(1)), int(m.group(2))
    path = (Path(__file__).resolve().parent.parent
            / "e2e" / "cache_benefit.py")
    if not path.is_file():
        raise ValueError("not found (%s); pass M+N like 8193+128 instead"
                         % path)
    spec = importlib.util.spec_from_file_location("_scen_table", path)
    if spec is None or spec.loader is None:
        raise ValueError("cannot load the scenario table from %s" % path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    key = mod.SCENARIO_ALIASES.get(raw.lower(), raw.lower())
    table = getattr(mod, "SCENARIO_TABLE", {})
    if key not in table:
        raise ValueError("unknown; known: %s (or M+N like 8193+128)"
                         % ", ".join(sorted(table)))
    label, pr, dec = table[key]
    return str(label), int(pr), int(dec)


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
        if name == "storage":
            # unbounded space by policy: even a reported total is not a knee
            # to plan against -- the hit band is open and gets its probes
            out["saturation"][name] = None
            if cache.get("storage_attached") or (
                    isinstance(tok, (int, float)) and tok > 0):
                out["benefit_intervals"][name] = [prev + 1, None]
                open_band = name
                out["notes"].append(
                    "storage is treated as unbounded space (its capacity is "
                    "not modeled): its hit band (%d, inf) is sampled by %d "
                    "geometric probes" % (prev, min_points))
            else:
                out["benefit_intervals"][name] = None
                out["notes"].append(
                    "no storage tier reported: nothing past the last knee "
                    "but the degradation probes")
            continue
        if k is None:
            out["saturation"][name] = None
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
