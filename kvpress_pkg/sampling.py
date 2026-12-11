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

import math
from typing import Any, Dict, List, Optional, Sequence, Tuple

TIERS: Sequence[Tuple[str, str]] = (
    ("device", "device_tokens"),
    ("host", "host_tokens"),
    ("storage", "storage_total_tokens"),
)


def review(user_points: Sequence[int],
           rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """Grade a ladder someone actually plans to run against the SAME
    guarantees `recommend` enforces: min_points inside each finite benefit
    interval, and a sample on both sides of every finite knee.  Returns
    structured findings -- formatting is each caller's voice (the sweep
    prints Chinese, detect English).  Adjacency is not demanded of a
    hand-rolled ladder: one point below the knee and one above make the
    slope measurable; adjacency is what the recommended ladder adds."""
    pts = sorted(int(p) for p in user_points)
    out: List[Dict[str, Any]] = []
    for tier, iv in rec["benefit_intervals"].items():
        if not iv or iv[1] is None:
            continue                       # unknown/open band: nothing to
        lo, hi = iv                        # grade against a finite promise
        need = min(3, hi - lo + 1)
        inside = [p for p in pts if lo <= p <= hi]
        if len(inside) < need:
            out.append({"tier": tier, "kind": "interval", "lo": lo,
                        "hi": hi, "need": need, "have": len(inside)})
        if not any(p <= hi - 1 for p in pts):
            out.append({"tier": tier, "kind": "below", "knee": hi})
        if not any(p >= hi + 1 for p in pts):
            out.append({"tier": tier, "kind": "above", "knee": hi})
    # the tail is a guarantee too, not a stylistic choice: the recommended
    # ladder always ends with >=3 geometric probes past the LAST finite
    # knee -- that is what makes the beyond-the-knee slope measurable.  A
    # ladder with nothing above the knee already gets the "above" finding;
    # this one grades the thin case (some tail, but too few to see a trend).
    finite = [(t, iv) for t, iv in rec["benefit_intervals"].items()
              if iv and iv[1] is not None]
    if finite:
        last_tier, last_iv = finite[-1]
        knee = last_iv[1]
        need = min(3, sum(1 for p in rec["concurrency"] if p > knee))
        have = sum(1 for p in pts if p > knee)
        if need and 0 < have < need:
            out.append({"tier": last_tier, "kind": "tail", "knee": knee,
                        "need": need, "have": have})
    return out


def guarantees(user_points: Sequence[int],
               rec: Dict[str, Any]) -> List[Dict[str, Any]]:
    """What a PASSED review actually checked, per finite benefit interval:
    points inside the band, points on both sides of the knee, and (last
    tier only) the thickness of the tail past the last knee.  Callers print
    this next to their "ok" so a pass reads as "the guarantees are covered",
    never as "identical to the recommended points" -- a hand-rolled ladder
    passes by covering the same ground, not by copying the ladder."""
    pts = sorted(int(p) for p in user_points)
    rows: List[Dict[str, Any]] = []
    for tier, iv in rec["benefit_intervals"].items():
        if not iv or iv[1] is None:
            continue
        lo, hi = iv
        rows.append({"tier": tier, "band": [lo, hi],
                     "inside": [p for p in pts if lo <= p <= hi],
                     "bracket": [sum(1 for p in pts if p <= hi - 1),
                                 sum(1 for p in pts if p >= hi + 1)]})
    if rows:
        rows[-1]["tail"] = sum(1 for p in pts if p > rows[-1]["band"][1])
    return rows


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
        # degenerate geometry: keep the SHAPE complete (every consumer can
        # read saturation[tier] unconditionally), carry only the empties
        out["saturation"] = {n: None for n, _ in TIERS}
        out["benefit_intervals"] = {n: None for n, _ in TIERS}
        out["notes"].append("footprint is not positive; nothing to plan")
        return out
    points = set()
    if cap >= 1:
        points.add(1)                       # the no-contention baseline
    prev = 0
    last_finite = 0
    total = 0.0
    open_band: Optional[str] = None
    arm_pts: set = set()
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
        # -- plus a geometric arm at ~1.3x, because the 0.9 safety derate
        # pulls K below the un-derated crossing (K+1 can be the LAST
        # fitting point, leaving the actual jump unsampled)
        for c in (k - 1, k, k + 1, int(math.ceil(k * 1.3))):
            if 1 <= c <= cap:
                points.add(c)
        if k + 1 <= cap:
            arm_pts.add(int(math.ceil(k * 1.3)))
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
        while len([p for p in points if last_finite < p <= cap
                   and p not in arm_pts]) < min_points:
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
    # knee estimates carry error: never leave a hole wider than ~1.6x
    # between consecutive samples inside the bounded region, or the actual
    # transition hides between two clusters (geometric midpoints)
    bridged = 0
    while bridged < 200 and last_finite:
        seq = sorted(p for p in points if 1 <= p <= last_finite)
        hole = None
        for a, b in zip(seq, seq[1:]):
            if b > max(int(math.ceil(a * 1.6)), a + 2):
                hole = (a, b)
                break
        if hole is None:
            break
        mid = int(round(math.sqrt(hole[0] * hole[1])))
        if mid <= hole[0] or mid >= hole[1]:
            mid = (hole[0] + hole[1]) // 2
        points.add(mid)
        bridged += 1
    if bridged:
        out["notes"].append(
            "bridged %d gap(s) wider than 1.6x with geometric midpoints "
            "(knee estimates carry error; a transition must not hide "
            "between two clusters)" % bridged)
    clamped = sorted(p for p in points if 1 <= p <= cap)
    dropped = len([p for p in points if p > cap])
    if dropped:
        out["notes"].append(
            "%d point(s) above --max-concurrency=%d dropped"
            % (dropped, cap))
    out["concurrency"] = clamped
    return out
