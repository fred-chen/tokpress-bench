#!/usr/bin/env python3
"""e2e #1 — cache-tier benefit ladder: recompute vs device/host/storage hits.

Renamed from ttft_benefit.py (2026-12-04): beyond TTFT it now reports the
end-to-end PREFILL and DECODE token/s benefit of every hit tier against
recompute, and sweeps three dimensions, each a comma-separated list:

    --prompt-tokens   prefix lengths        (default 51201)
    --concurrency     concurrent requests   (default 1)
    --decode-tokens   decode lengths        (default 8)

Built on top of the core tools only: every request round is one
``kvpress run`` subprocess call and every cold reset is one
``kvpress control drop_cache --include-storage`` (device + host + L3 keys
all cleared, so each repeat measures a genuine recompute on the SAME
dataset rows — no offset juggling needed).

Round protocol per (length, concurrency, decode) cell, per repeat:

    recompute   drop_cache --include-storage -> run        tier=miss
    device hit  warm round (same window) -> run            tier=device
    host hit    run --cache-layer host (place) -> run      tier=host
    storage hit run --cache-layer storage(place) -> run    tier=storage

Report layout: organised per scenario (or parameter group); inside
each group the three benefit classes are sub-sections (TTFT / decode
TPOT / end-to-end total latency), each a concurrency-rowed matrix;
cross-unit comparison charts facet by scenario and show every swept
concurrency (grouped bars plus speedup-vs-concurrency and
TPOT-vs-concurrency polylines); the length-trend cross-chart uses the
reference (lowest) concurrency.  Default coverage: coding only with
concurrency sweep 1/2/4/8 (--scenario / --concurrency override).
Deterministic SVG charts
(grouped bars, log-axis trend lines) under runs/charts/<stamp>/,
dark-mode aware.

Output: console + runs/e2e-cache-benefit-<stamp>.md/.json/.html +
charts + index.  `--render-only runs/<run>.json` re-renders md/html/
index/charts from a saved JSON without touching the engine (backfills
TPOT/latency from the per-round analysis files when missing).

Usage:
    ./e2e/cache_benefit.py --config experiments/ttft-benefit-ai4090.toml
    ./e2e/cache_benefit.py --config ... --prompt-tokens 8192,51201,200000
    ./e2e/cache_benefit.py --config ... --concurrency 1,4 --decode-tokens 1,64
    ./e2e/cache_benefit.py --config ... --dry-plan          # no network
    ./e2e/cache_benefit.py --config ... -- --decode-tokens 8   # passthrough

Python stdlib only; no imports from kvpress itself (black-box by design —
an e2e script must survive internal refactors).
"""

from __future__ import annotations

import argparse
import html as html_mod
import json
import os
import re
import socket
import statistics
import subprocess
import sys
import time
from collections import deque
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

ROOT = Path(__file__).resolve().parent.parent
KVPRESS = ROOT / "kvpress"

import importlib.util as _ilu  # noqa: E402  (sibling, shared report-series helpers)
_spec = _ilu.spec_from_file_location("report_series", Path(__file__).resolve().parent / "report_series.py")
report_series = _ilu.module_from_spec(_spec)
_spec.loader.exec_module(report_series)
RUNS = ROOT / "runs"

LAYERS = ("device", "host", "storage")
# default concurrency sweep: single-request latency (1), small batch (2),
# moderate batch (4) and shallow queueing (8); narrow or widen with
# --concurrency.  Default scenario coverage is coding only (--scenario
# widens, 'all' takes the full six).
DEFAULT_CONCURRENCY = [1, 2, 4, 8]
DEFAULT_SCENARIO = "coding"
SCENARIOS = ("miss",) + LAYERS
# measured rounds reported in the tier tables (warm/place are informational)
MEASURED = SCENARIOS

# Typical workloads from the token-profile slide (03/22): context = average
# input tokens, decode = average output tokens.  Order = slide order.
SCENARIO_TABLE = {
    "coding": ("编程 (Coding)", 56000, 700),
    "agent": ("智能体 (Agent)", 35000, 1000),
    "chat": ("多轮对话", 3000, 350),
    "math": ("数学推理", 400, 4000),
    "doc": ("文档理解", 45000, 900),
    "sci": ("科学研究", 60000, 5000),
}
SCENARIO_ALIASES = {
    "编程": "coding", "智能体": "agent", "多轮对话": "chat",
    "数学推理": "math", "文档理解": "doc", "科学研究": "sci",
    "programming": "coding", "multi-turn": "chat", "multiturn": "chat",
    "multi_turn": "chat", "math_reasoning": "math", "document": "doc",
    "research": "sci", "scientific": "sci",
}
# L3 clear is ASYNC and can LOSE races: the master may still serve a
# remove_all'd prefix for tens of seconds, and the previous cell's storage
# round re-backs KV while its own async SSD-offload migration can resurrect
# keys after the removal (2026-12-04: miss 2s and 20s after 200-OK purges
# both storage-hit; 30s+ idle purge then measured a genuine 10.9s recompute).
# Fixed sleeps are guesses, so the ladder SELF-HEALS: a miss round that
# attributes to anything but `miss` triggers settle -> re-purge -> longer
# grace -> re-run, up to MISS_RETRIES times (contaminated attempts cost
# <1s each; a clean cold round costs the full recompute).  The tier gate
# and --strict remain the backstop if contamination somehow persists.
PRE_SETTLE_S = 5
PURGE_GRACE_S = 15
MISS_RETRIES = 2
RETRY_EXTRA_WAIT_S = 30


def log(msg: str) -> None:
    print("[e2e.cache] %s" % msg, file=sys.stderr, flush=True)


def _die(msg: str, code: int = 2) -> None:
    print("[e2e.cache] FATAL: %s" % msg, file=sys.stderr)
    sys.exit(code)


def _fmt_dur(secs: float) -> str:
    """Seconds -> h:mm:ss (or mm:ss under an hour)."""
    secs = int(max(0.0, secs))
    h, rem = divmod(secs, 3600)
    m, s = divmod(rem, 60)
    return "%d:%02d:%02d" % (h, m, s) if h else "%02d:%02d" % (m, s)


class Progress:
    """Ladder progress accounting: completed vs planned steps and rounds,
    elapsed wall time, and an ETA for what is left.

    Every planned step (wait / control / run) counts toward the step
    ledger; a run step that never executes (capacity-blocked) is dropped
    from the round total instead of being counted as done.  The ETA
    blends the overall pace with a recent-steps window so early fast
    cells (short contexts) do not keep promising an unrealistic finish
    time once long-decode cells start dominating.
    """

    def __init__(self, total_steps: int, total_rounds: int):
        self.total_steps = total_steps
        self.total_rounds = total_rounds
        self.steps_done = 0
        self.rounds_done = 0
        self.t0 = time.monotonic()
        self._marks = deque(maxlen=9)   # cumulative elapsed at each tick

    def skip_round(self) -> None:
        """A planned run step will never execute: shrink the round total."""
        self.total_rounds = max(0, self.total_rounds - 1)

    def done(self, is_run: bool) -> None:
        self.steps_done += 1
        if is_run:
            self.rounds_done += 1
        self._marks.append(self.elapsed())

    def elapsed(self) -> float:
        return time.monotonic() - self.t0

    def eta_seconds(self) -> Optional[float]:
        left = self.total_steps - self.steps_done
        if not self.steps_done:
            return None
        overall = self.elapsed() / self.steps_done
        if len(self._marks) >= 3:
            recent = (self._marks[-1] - self._marks[0]) / (len(self._marks) - 1)
            pace = 0.5 * overall + 0.5 * recent
        else:
            pace = overall
        return pace * left

    def line(self) -> str:
        eta = self.eta_seconds()
        return ("progress %d/%d steps (%d left) · rounds %d/%d · elapsed "
                "%s · eta %s"
                % (self.steps_done, self.total_steps,
                   self.total_steps - self.steps_done,
                   self.rounds_done, self.total_rounds,
                   _fmt_dur(self.elapsed()),
                   "~" + _fmt_dur(eta) if eta is not None else "—"))


def split_passthrough(argv: Optional[List[str]]) -> tuple:
    """Everything after the first `--` goes to every `kvpress run` step;
    argparse must never see it (it would reject foreign flags)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1:]
    return argv, []


def load_config(config_path: Path) -> Dict[str, Any]:
    try:
        import tomllib  # py3.11+
    except ImportError:  # pragma: no cover
        try:
            import tomli as tomllib  # type: ignore
        except ImportError:
            _die("reading the config needs Python 3.11+ or 'tomli'")
    with open(config_path, "rb") as fh:
        data = tomllib.load(fh)
    target = data.get("target") or {}
    if not target.get("endpoint"):
        _die("%s has no [target].endpoint" % config_path)
    return data


def parse_int_list(name: str, raw: str) -> List[int]:
    try:
        values = [int(x) for x in raw.split(",") if x.strip()]
    except ValueError:
        _die("--%s expects comma-separated integers, got %r" % (name, raw))
    if not values:
        _die("--%s is empty" % name)
    if any(v < 1 for v in values):
        _die("--%s values must be >= 1" % name)
    if name == "prompt-tokens" and any(v < 256 for v in values):
        # short contexts are legitimate (scenarios include 400-token math);
        # below-chunked-prefill host/L3 misses are handled by structural
        # skip + gate, not by a blanket floor (2026-12-04 8192 lesson)
        _die("--prompt-tokens values must be >= 256")
    return values


# custom workload spec: <prompt>+<decode>, e.g. 56001+700.  The old dash form
# (56001-700) is still parsed -- command lines and notes from earlier runs use
# it -- but it is no longer what the help or the docs teach.
SPEC_RE = re.compile(r"^(\d+)\s*(?:\+|-)\s*(\d+)$")


def spec_label(length: int, decode: int) -> str:
    return "自定义 %d×%d tok" % (length, decode)


def parse_unit_tokens(raw: Optional[str], default: str = "coding"
                      ) -> List[Tuple[Optional[str], int, int]]:
    """Parse a --scenario list into ordered (scenario|None, prompt, decode)
    units.  Two spellings, mixable in one comma list:

        coding, agent      predefined scenarios (lengths from SCENARIO_TABLE)
        56001+700          a custom workload: prompt tokens + decode tokens

    A custom spec is returned with scenario=None, i.e. exactly what a manual
    length sweep produces, so both spellings share cell names, chart facets
    and capacity maths.  'all' expands to every named scenario.
    """
    out: List[Tuple[Optional[str], int, int]] = []
    for raw in str(raw or default).split(","):
        tok = raw.strip()
        if not tok:
            continue
        m = SPEC_RE.match(tok)
        if m:
            pr, dec = int(m.group(1)), int(m.group(2))
            if pr < 256:
                _die("--scenario 自定义规格 %r 的 prompt 长度 %d < 256："
                     "太短的前缀在本引擎上测不出层级差异" % (tok, pr))
            if dec < 1:
                _die("--scenario 自定义规格 %r 的 decode 长度必须 >= 1" % tok)
            out.append((None, pr, dec))
            continue
        sid = SCENARIO_ALIASES.get(tok.lower(), SCENARIO_ALIASES.get(tok,
                                                                    tok))
        if sid == "all":
            out.extend((k, v[1], v[2]) for k, v in SCENARIO_TABLE.items())
            continue
        if sid not in SCENARIO_TABLE:
            _die("无法解析 --scenario 的 %r：既不是场景名（可选 %s，或 all），"
                 "也不是自定义规格（形如 56001+700 = prompt+decode）"
                 % (tok, ", ".join(SCENARIO_TABLE)))
        out.append((sid, int(SCENARIO_TABLE[sid][1]),
                    int(SCENARIO_TABLE[sid][2])))
    seen, uniq = set(), []
    for spec in out:
        if spec not in seen:
            seen.add(spec)
            uniq.append(spec)
    return uniq


def _unit_label(args, scen: Optional[str], length: int,
                decode: int) -> Optional[str]:
    """Display name of one measured unit: a named scenario, a custom
    '<prompt>+<decode>' spec passed via --scenario, or None so the caller
    keeps its own length-based fallback (manual sweeps look unchanged)."""
    if scen:
        return args.scenario_labels.get(scen, scen)
    return (getattr(args, "spec_labels", None) or {}).get((length, decode))


def cell_name(scenario: Optional[str], length: int, conc: int,
              decode: int) -> str:
    return "%slen%dxc%dxd%d" % (("%s-" % scenario) if scenario else "",
                                length, conc, decode)


def structural_tiers(length: int, layers, chunked: Optional[int],
                     page: Optional[int]) -> List[str]:
    """host/L3 tiers that can NEVER match this context on this engine.
    A page-aligned prefix below chunked_prefill_size never matches host/L3
    (measured 2026-12-04: prompt 8192 -> aligned 8128 < 8192 -> placement
    "succeeds" but every hit round recomputes).  Returns the tiers to skip
    (no place/hit rounds; rows render as n/a structural)."""
    if not chunked:
        return []
    aligned = length - (length % max(1, int(page or 1)))
    if aligned >= chunked:
        return []
    return [l for l in ("host", "storage") if l in layers]


_DETECT_CACHE: Dict[str, Any] = {}


def detect_engine(endpoint: str) -> Optional[Dict[str, Any]]:
    """One read-only `kvpress detect`; the whole document is kept, because the
    report must show the engine and every cache layer's capacity (a benefit
    number without them is unattributable).  None when the probe fails.
    Cached per endpoint so the threshold lookup and the report share one call."""
    if endpoint in _DETECT_CACHE:
        return _DETECT_CACHE[endpoint]
    try:
        proc = subprocess.run(
            [str(KVPRESS), "detect", "--endpoint", endpoint, "--json"],
            capture_output=True, text=True, timeout=90)
        if proc.returncode != 0:
            return None
        doc = json.loads(proc.stdout) or None
    except Exception:                                # noqa: BLE001
        doc = None
    _DETECT_CACHE[endpoint] = doc
    return doc


def _as_int(v: Any) -> Optional[int]:
    return int(v) if isinstance(v, (int, float)) else None


def engine_tier_threshold(endpoint: str) -> Tuple[Optional[int],
                                                  Optional[int]]:
    """(chunked_prefill_size, page_size) from one fresh engine detect;
    (None, None) when the engine does not expose them or detect fails."""
    info = (detect_engine(endpoint) or {}).get("server_info") or {}
    return _as_int(info.get("chunked_prefill_size")), _as_int(info.get("page_size"))


def build_steps(args, stamp: str) -> List[Dict[str, Any]]:
    """For every (length, concurrency, decode) cell, every repeat: the full
    cold ladder.  drop_cache --include-storage resets device+host+L3, so the
    same dataset window may be reused by every cell and repeat."""
    steps: List[Dict[str, Any]] = []
    for scen, length, conc, decode in args.cell_specs:
        cell = cell_name(scen, length, conc, decode)
        structural = structural_tiers(length, args.layers,
                                      args.tier_threshold, args.tier_page)
        for rep in range(1, args.repeats + 1):
                    def lab(scenario: str) -> str:
                        return "e2e-cb-%s-%s-r%d-%s" % (stamp, cell, rep,
                                                        scenario)

                    def run(scenario: str, extra: Optional[List[str]] = None
                            ) -> Dict[str, Any]:
                        return {"kind": "run", "scenario": scenario,
                                "repeat": rep, "cell": cell,
                                "label": lab(scenario),
                                "args": ["run", "--config", str(args.config),
                                         "--label", lab(scenario),
                                         "--prompt-tokens", str(length),
                                         "--num-requests", str(conc),
                                         "--decode-tokens", str(decode)]
                                        + (extra or [])}

                    steps.append({"kind": "wait", "seconds": PRE_SETTLE_S,
                                  "repeat": rep, "cell": cell,
                                  "reason": "settle before purge"})
                    steps.append({"kind": "control", "scenario": "drop",
                                  "repeat": rep, "cell": cell,
                                  "args": ["control", "drop_cache",
                                           "--include-storage",
                                           "--endpoint", args.endpoint]})
                    steps.append({"kind": "wait", "seconds": PURGE_GRACE_S,
                                  "repeat": rep, "cell": cell,
                                  "reason": "L3 remove_all propagation"})
                    steps.append(run("miss"))
                    if "device" in args.layers:
                        steps.append(run("warm-device"))
                        steps.append(run("device"))
                    for layer in LAYERS:
                        if layer == "device" or layer not in args.layers:
                            continue
                        if layer in structural:
                            continue   # cannot match on this engine
                        steps.append(run("place-" + layer,
                                         ["--cache-layer", layer]))
                        steps.append(run(layer))
    for step in steps:
        if step["kind"] == "run":
            if args.passthrough:
                step["args"] = step["args"] + list(args.passthrough)
            if args.verbose:
                step["args"] = step["args"] + ["--verbose"]
    return steps


class StepPlacementFailed(Exception):
    """A --cache-layer placement round was refused by the engine's
    cache-layer budget gate (e.g. host tier cannot absorb the squeeze at
    this concurrency x context: measured 2026-12-05 on ai4090, conc 8 x
    56k -> host_used 414464 + fillers 656768 + warm 448000 > host_total
    1313600).  The ladder degrades that layer to n/a instead of dying:
    the gate is the engine telling the truth about capacity."""


def latest_analysis(label: str, since: float) -> Optional[Path]:
    newest, newest_t = None, since
    for p in RUNS.glob("kvpress-%s-*.analysis.json" % label):
        mtime = p.stat().st_mtime
        if mtime >= newest_t:
            newest, newest_t = p, mtime
    return newest


def measure_step(step: Dict[str, Any]) -> Dict[str, Any]:
    argv = [str(KVPRESS)] + step["args"]
    log("$ " + " ".join("./kvpress" if a == str(KVPRESS) else a
                        for a in argv))
    started = time.time() - 0.001
    proc = subprocess.run(argv, capture_output=True, text=True)
    if proc.returncode != 0 and step["kind"] == "control" \
            and "Flush cache failed" in (proc.stdout + proc.stderr):
        # the engine answers 400 while a request is still in flight; the
        # previous round usually just finished.  Wait briefly and retry
        # twice; a persistent refusal means a real concurrent user.
        for attempt in (1, 2):
            time.sleep(10 * attempt)
            log("flush refused; retry %d/2" % attempt)
            proc = subprocess.run(argv, capture_output=True, text=True)
            if proc.returncode == 0:
                break
    if proc.returncode != 0:
        if step["kind"] == "run" \
                and step.get("scenario", "").startswith("place-"):
            raise StepPlacementFailed(
                (proc.stdout[-600:] + proc.stderr[-600:]).strip()[-400:])
        _die("step %s failed (rc=%d)\n%s\n%s"
             % (step.get("label") or step["args"][0], proc.returncode,
                proc.stdout[-2000:], proc.stderr[-2000:]))
    if step["kind"] == "control":
        return {"scenario": "drop", "repeat": step["repeat"],
                "cell": step["cell"], "expected_tier": None,
                "tier_ok": True, "tiers": []}

    path = latest_analysis(step["label"], started)
    if path is None:
        _die("no analysis JSON produced for label %s" % step["label"])
    doc = json.loads(path.read_text())
    summary = (doc.get("run") or {}).get("summary") or {}
    ttft = summary.get("ttft_ms") or {}
    attribs = doc.get("attributions") or []
    tiers = [a.get("tier") for a in attribs]
    cfg = (doc.get("run") or {}).get("config") or {}
    measured = step["scenario"] in MEASURED
    # end-to-end throughput, server-measured (wall-clock definitions:
    # prefill = prompt tokens / wall, decode = completion tokens / wall).
    # Fall back across the two equivalent prefill keys older/newer builds
    # may emit.
    prefill_tps = summary.get("prefill_tokens_per_s")
    if prefill_tps is None:
        prefill_tps = summary.get("prompt_tokens_per_s")
    tpot = (summary.get("tpot_ms") or {}).get("mean")
    lat = (summary.get("latency_ms") or {}).get("mean")
    return {
        "scenario": step["scenario"], "repeat": step["repeat"],
        "cell": step["cell"],
        "label": step["label"], "analysis_path": str(path),
        "ttft_mean_ms": ttft.get("mean"), "ttft_p50_ms": ttft.get("p50"),
        "ttft_p95_ms": ttft.get("p95"),
        "prefill_tokens_per_s": prefill_tps,
        "decode_tokens_per_s": summary.get("completion_tokens_per_s"),
        "tpot_ms": tpot,
        "latency_ms": lat,
        "tiers": tiers,
        # warm/place rounds are not hit measurements: their own TTFT/tier
        # is informational (a warm round recomputing by design is normal)
        "expected_tier": step["scenario"] if measured else None,
        "tier_ok": True if not measured else bool(tiers) and all(
            t == step["scenario"] for t in tiers),
        "cached_total": sum(int(a.get("cached_tokens") or 0)
                            for a in attribs),
        "prompt_tokens": cfg.get("prompt_tokens"),
        "requests": len(tiers),
        "confidence": [a.get("confidence") for a in attribs],
    }


def aggregate(measurements: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for scenario in SCENARIOS:
        runs = [m for m in measurements if m["scenario"] == scenario]
        if not runs:
            continue
        means = [m["ttft_mean_ms"] for m in runs if m["ttft_mean_ms"]]
        pre = [m["prefill_tokens_per_s"] for m in runs
               if m["prefill_tokens_per_s"]]
        dec = [m["decode_tokens_per_s"] for m in runs
               if m["decode_tokens_per_s"]]
        tp = [m["tpot_ms"] for m in runs if m.get("tpot_ms")]
        lat = [m["latency_ms"] for m in runs if m.get("latency_ms")]
        out[scenario] = {
            "repeats": len(runs),
            "ttft_mean_ms": statistics.median(means) if means else None,
            "per_repeat_ms": [round(m["ttft_mean_ms"] or 0, 1)
                              for m in runs],
            "prefill_tokens_per_s": (statistics.median(pre)
                                     if pre else None),
            "decode_tokens_per_s": (statistics.median(dec)
                                    if dec else None),
            "tpot_ms": statistics.median(tp) if tp else None,
            "latency_ms": statistics.median(lat) if lat else None,
            "tier_ok": all(m["tier_ok"] for m in runs),
            "tiers": sorted({t for m in runs for t in m["tiers"]}),
            "cached_total": max(m["cached_total"] for m in runs),
            "prompt_tokens": runs[-1]["prompt_tokens"],
            "analysis_paths": [m["analysis_path"] for m in runs],
        }
    return out


def benefits(agg: Dict[str, Any]) -> Dict[str, Any]:
    miss = (agg.get("miss") or {}).get("ttft_mean_ms")
    miss_pre = (agg.get("miss") or {}).get("prefill_tokens_per_s")
    miss_dec = (agg.get("miss") or {}).get("decode_tokens_per_s")
    miss_tp = (agg.get("miss") or {}).get("tpot_ms")
    miss_lat = (agg.get("miss") or {}).get("latency_ms")
    rows: Dict[str, Any] = {}
    prev = miss
    prev_name = "recompute"
    order = [l for l in ("storage", "host", "device") if l in agg]
    for layer in order:  # worst-hit layer first: marginal gain vs above
        tt = agg[layer]["ttft_mean_ms"]
        if tt is None or prev is None:
            continue
        pre = agg[layer].get("prefill_tokens_per_s")
        dec = agg[layer].get("decode_tokens_per_s")
        rows[layer] = {
            "ttft_mean_ms": tt,
            "gain_vs_recompute_ms": round(miss - tt, 1) if miss else None,
            "speedup_vs_recompute_x": round(miss / tt, 2) if miss and tt
                                      else None,
            "gain_vs_recompute_pct":
                round(100.0 * (miss - tt) / miss, 1) if miss else None,
            "gain_vs_above_ms": round(prev - tt, 1),
            "above": prev_name,   # compat alias of "below"
            # how much FASTER this layer is than the slower layer below
            # it: (below - this) / below, positive percent
            "gain_vs_below_pct":
                round(100.0 * (prev - tt) / prev, 1) if prev and tt
                else None,
            "below": prev_name,   # slower layer compared against
            "prefill_tokens_per_s": pre,
            "prefill_x_vs_recompute":
                round(pre / miss_pre, 1) if pre and miss_pre else None,
            "decode_tokens_per_s": dec,
            "decode_x_vs_recompute":
                round(dec / miss_dec, 2) if dec and miss_dec else None,
            "tpot_ms": agg[layer].get("tpot_ms"),
            "tpot_x_vs_recompute":
                round(miss_tp / agg[layer]["tpot_ms"], 2)
                if miss_tp and agg[layer].get("tpot_ms") else None,
            "latency_ms": agg[layer].get("latency_ms"),
            "latency_x_vs_recompute":
                round(miss_lat / agg[layer]["latency_ms"], 2)
                if miss_lat and agg[layer].get("latency_ms") else None,
        }
        prev, prev_name = tt, layer
    return {"miss_ms": miss,
            "miss_prefill_tokens_per_s": miss_pre,
            "miss_decode_tokens_per_s": miss_dec,
            "miss_tpot_ms": miss_tp,
            "miss_latency_ms": miss_lat,
            "layers": rows}


def verdict_lines(ben: Dict[str, Any]) -> List[str]:
    """ONE factual read-line for the ladder (slowest-hit layer first).
    Replaces the old multi-bullet prose that just repeated the table and
    used confusing wording (边际递增/累计降低/收益大头)."""
    seq = list(ben.get("layers", {}).items())
    if len(seq) < 2:
        return []
    marg: List[Tuple[str, Optional[float]]] = []
    prev_name = "重算"
    for i, (layer, row) in enumerate(seq):
        g = (row["gain_vs_recompute_ms"] if i == 0
             else row["gain_vs_above_ms"])
        marg.append(("%s→%s" % (prev_name, layer), g))
        prev_name = layer
    big = max(marg, key=lambda kv: kv[1] or 0.0)
    vals = [v for _n, v in marg]
    inv = next(((marg[i][0], marg[i][1], marg[i + 1][0], marg[i + 1][1])
                for i in range(len(vals) - 1)
                if (vals[i] or 0) < (vals[i + 1] or 0)), None)
    if inv:
        return ["判读：大头在“别重算”（%s +%s ms），但 %s（+%s ms）大于前"
                "一级 %s（+%s ms）——该场景 HBM 驻留仍有显著增量。"
                % (big[0], _f(big[1]), inv[2], _f(inv[3]), inv[0],
                   _f(inv[1]))]
    return ["判读：边际收益逐级递减——大头在“别重算”（%s +%s ms），越往高"
            "速层增量越小。" % (big[0], _f(big[1]))]

def _f(v: Optional[float]) -> str:
    return "-" if v is None else ("%s" % round(v, 1))


def _f2(v: Optional[float]) -> str:
    return "-" if v is None else ("%.2f" % v)


def _fp(v: Optional[float]) -> str:
    return "—" if v is None else ("%.1f%%" % v)


def _x(v: Optional[float]) -> str:
    return "-" if v is None else "%.2f×" % v


def _gate(a: Dict[str, Any]) -> str:
    if not a:
        return "—"
    return "✅" if a.get("tier_ok") else "❌ %s" % a.get("tiers")


def _place_achieved(label: str) -> Optional[str]:
    """'achieved' verdict from the latest cache-layer receipt of a place
    round (kvpress writes kvpress-cache-layer-<label>-<ts>.json under runs/);
    None when the receipt is unreadable."""
    try:
        cands = sorted(RUNS.glob("kvpress-cache-layer-%s-*.json" % label))
        if not cands:
            return None
        return json.loads(cands[-1].read_text()).get("achieved")
    except Exception:                                # noqa: BLE001
        return None


def parse_cell(cell: str) -> Tuple[int, int, int]:
    parts = cell.split("x")
    return (int(parts[0][3:]), int(parts[1][1:]), int(parts[2][1:]))


def _stamp_human(stamp: str) -> str:
    try:
        import datetime as _dt
        return _dt.datetime.strptime(stamp, "%Y%m%d-%H%M%S").strftime(
            "%Y-%m-%d %H:%M:%S")
    except Exception:                                # noqa: BLE001
        return stamp


def _dash(v: Optional[float]) -> str:
    """Unmeasured/absent values render as one consistent em dash."""
    return "—" if v is None else _f(v)


def _sp_x(ben: Dict[str, Any], r: Dict[str, Any]) -> Optional[float]:
    """Saved speedup multiple; older saved rows (schema /3) lack the field,
    so recompute it from miss_ms."""
    x = r.get("speedup_vs_recompute_x")
    if x is None:
        miss, tt = ben.get("miss_ms"), r.get("ttft_mean_ms")
        if miss and tt:
            x = round(miss / tt, 2)
    return x


def _common_prefix(names: List[str]) -> str:
    """Longest shared filename prefix, cut back to a '-' boundary so the
    stripped evidence names stay readable."""
    if not names:
        return ""
    lo, hi = min(names), max(names)
    i = 0
    while i < len(lo) and i < len(hi) and lo[i] == hi[i]:
        i += 1
    p = lo[:i]
    return p[:p.rfind("-") + 1] if "-" in p else ""


CHART_COLORS = {"recompute": "#9aa4b2", "device": "#2da44e",
                "host": "#2f6feb", "storage": "#d29922"}
# Categorical colours for series that are NOT a cache tier -- most often the
# runs of a `--compare` chart, which are named after the run.  Without this
# every unknown series fell back to the same grey, so only the legend could
# tell the lines apart.
SERIES_PALETTE = ("#c9543f", "#2f6feb", "#2da44e", "#8250df", "#d29922",
                  "#1b7c83", "#bf3989", "#e36209", "#57606a", "#0b6fa4",
                  "#7a4f01", "#3f8f3f")


def series_color_map(names: Sequence[str]) -> Dict[str, str]:
    """name -> hex, distinct within one chart.  Tier names keep the
    CHART_COLORS meaning; anything else takes the next palette colour no other
    series of this chart already uses."""
    out: Dict[str, str] = {}
    used = set()
    pending: List[str] = []
    for name in names:
        if name in out:
            continue
        c = CHART_COLORS.get(name)
        if c and c not in used:
            out[name] = c
            used.add(c)
        else:
            pending.append(name)
    j = 0
    for name in pending:
        while j < len(SERIES_PALETTE) and SERIES_PALETTE[j] in used:
            j += 1
        c = SERIES_PALETTE[j] if j < len(SERIES_PALETTE) else "#57606A"
        out[name] = c
        used.add(c)
        j += 1
    return out
CHART_FONT = ("-apple-system,'PingFang SC','Microsoft YaHei',system-ui,"
              "sans-serif")
# Internal SVG stylesheet: light values mirror the attribute defaults; the
# dark media query flips text/grid/axis so charts stay legible both as an
# <img> (md/GitHub) and when inlined into the HTML report.
CHART_STYLE = (".main{fill:#1c1e21}.sub{fill:#57606a}"
               ".grid{stroke:#d0d7de}.axis{stroke:#8b949e}"
               "@media (prefers-color-scheme:dark){.main{fill:#e6edf3}"
               ".sub{fill:#9da7b3}.grid{stroke:#30363d}.axis{stroke:#6e7681}}")


def _fmt_s(ms: Optional[float]) -> str:
    """Compact seconds label for ms inputs."""
    if ms is None:
        return "—"
    s = ms / 1000.0
    if s >= 10:
        return "%.0fs" % s
    if s >= 1:
        return "%.1fs" % s
    return "%.2fs" % s


def _fmt_x(v: Optional[float]) -> str:
    return "—" if v is None else "%.2f×" % v


def _fmt_ms1(v: Optional[float]) -> str:
    return "—" if v is None else "%.1f" % v


def _fmt_i(v: Optional[float]) -> str:
    return "—" if v is None else "%.0f" % v


def _fmt_rps(v: Optional[float]) -> str:
    if v is None:
        return "—"
    return ("%.2f" % v) if v < 10 else ("%.1f" % v)


def _esc(t: str) -> str:
    return html_mod.escape(str(t), quote=False)


def _y_scale(vals: List[float], ylog: bool, mt: float, ph: float,
             top_box: Tuple[float, float]):
    """Return (Y(v), ticks[(value,label)])."""
    import math as _m
    if ylog:
        lo = _m.floor(_m.log10(max(min(vals), 1e-9)))
        hi = _m.ceil(_m.log10(max(vals)))
        if hi <= lo:
            hi = lo + 1
        span = float(hi - lo)

        def Y(v, lo=lo, span=span):
            return mt + ph * (1 - (_m.log10(max(v, 1e-9)) - lo) / span)
        ticks = []
        for e in range(int(lo), int(hi) + 1):
            t = 10.0 ** e
            lbl = ("%gs" % (t / 1000.0)) if t >= 1000 else ("%g" % t)
            if t < 1000:
                lbl = "%gms" % t
            ticks.append((t, lbl))
        return Y, ticks
    top = top_box[1]
    step = 10.0 ** _m.floor(_m.log10(top / 4.0))
    for mult in (1, 2, 2.5, 5, 10):
        if top / (step * mult) <= 5.5:
            step *= mult
            break
    ticks, t = [], 0.0
    while t <= top + 1e-9:
        ticks.append((t, "%.4g" % t))
        t += step

    def Y(v, top=top):
        return mt + ph * (1 - v / top)
    return Y, ticks


def svg_grouped_bars(cats: List[str], series: List[Tuple[str, List]],
                     ylog: bool, fmt, title: str = "", w: int = 1080,
                     h: int = 400) -> str:
    cmap = series_color_map([n for n, _vs in series])
    vals = [v for _n, vs in series for v in vs if v]
    if not vals or not cats:
        return ""
    ml, mr, mt, mb = 58, 14, 44, 58
    pw, ph = w - ml - mr, h - mt - mb
    top = max(vals) * (1.0 if ylog else 1.18)
    Y, ticks = _y_scale(vals, ylog, mt, ph, (0, top))
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" '
         'style="width:100%%;max-width:%dpx;height:auto;font-family:%s">'
         '<style>%s</style>' % (w, h, w, CHART_FONT, CHART_STYLE)]
    if title:
        p.append('<text x="%d" y="22" font-size="13" class="sub" fill="#57606a">%s</text>'
                 % (ml, _esc(title)))
    lx = w - mr
    for name, _vs in reversed(series):
        tw = 16 + 7 * len(name) + 18
        lx -= tw
        p.append('<rect x="%.1f" y="10" width="12" height="12" rx="2" '
                 'fill="%s"/>' % (lx, cmap.get(name, "#57606a")))
        p.append('<text x="%.1f" y="20" font-size="12" class="main" fill="#1c1e21">%s</text>'
                 % (lx + 16, _esc(name)))
    for tv, lbl in ticks:
        y = Y(tv)
        if mt - 1 <= y <= mt + ph + 1:
            p.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" '
                     'class="grid" stroke="#d0d7de" stroke-width="1"/>' % (ml, y, w - mr, y))
            p.append('<text x="%d" y="%.1f" font-size="11" text-anchor="end" '
                     'class="sub" fill="#57606a">%s</text>' % (ml - 8, y + 4, _esc(lbl)))
    p.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" class="axis" stroke="#8b949e" '
             'stroke-width="1.5"/>' % (ml, mt + ph, w - mr, mt + ph))
    gw = pw / float(len(cats))
    nser = len(series)
    bw = gw * 0.76 / nser
    for i, cat in enumerate(cats):
        gx = ml + i * gw + gw * 0.12
        for j, (name, vs) in enumerate(series):
            v = vs[i] if i < len(vs) else None
            if not v:
                continue
            x = gx + j * bw
            y = Y(v)
            p.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" '
                     'rx="2" fill="%s"><title>%s: %s</title></rect>'
                     % (x, y, max(bw - 2.5, 2.0), mt + ph - y,
                        cmap.get(name, "#57606a"), _esc(name),
                        _esc(fmt(v))))
            p.append('<text x="%.1f" y="%.1f" font-size="10" '
                     'text-anchor="middle" class="sub" fill="#57606a">%s</text>'
                     % (x + (bw - 2.5) / 2, y - 4, _esc(fmt(v))))
        p.append('<text x="%.1f" y="%.1f" font-size="12" text-anchor="middle" '
                 'class="main" fill="#1c1e21">%s</text>'
                 % (ml + i * gw + gw / 2, h - mb + 22, _esc(cat)))
    p.append("</svg>")
    return "".join(p)


def svg_panel_bars(panels: List[Tuple[str, List[str],
                                      List[Tuple[str, List]]]],
                   ylog: bool, fmt, title: str = "",
                   w: int = 1080) -> str:
    """Faceted grouped bars: one panel per scenario/unit, categories =
    concurrency clusters, series = tiers.  One shared Y scale and legend;
    panels tile up to 3 per row so two scenarios sit side by side.  Bar
    value labels render only while they still fit the bar width."""
    cmap = series_color_map([n for _hd, _cs, sers in panels
                            for n, _vs in sers])
    allv = [v for _hd, _cs, sers in panels
            for _n, vs in sers for v in vs if v]
    if not allv or not panels:
        return ""
    cols = min(len(panels), 3)
    prow = (len(panels) + cols - 1) // cols
    ml, mr, mt, mb = 58, 14, 46, 10
    gap, ph, head_h, xlab = 26.0, 200.0, 20.0, 28.0
    h = int(mt + prow * (head_h + ph + xlab + 6) + mb)
    panel_w = (w - ml - mr - gap * (cols - 1)) / cols
    Y0, ticks = _y_scale(allv, ylog, 0.0, ph,
                         (0, max(allv) * (1.0 if ylog else 1.18)))
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" '
         'style="width:100%%;max-width:%dpx;height:auto;font-family:%s">'
         '<style>%s</style>' % (w, h, w, CHART_FONT, CHART_STYLE)]
    if title:
        p.append('<text x="%d" y="22" font-size="13" class="sub" '
                 'fill="#57606a">%s</text>' % (ml, _esc(title)))
    lx = w - mr
    for name, _vs in reversed(panels[0][2]):
        tw = 16 + 7 * len(name) + 18
        lx -= tw
        p.append('<rect x="%.1f" y="10" width="12" height="12" rx="2" '
                 'fill="%s"/>' % (lx, cmap.get(name, "#57606A")))
        p.append('<text x="%.1f" y="20" font-size="12" class="main" '
                 'fill="#1c1e21">%s</text>' % (lx + 16, _esc(name)))
    for idx, (hd, cats, sers) in enumerate(panels):
        r_, c_ = divmod(idx, cols)
        px = ml + c_ * (panel_w + gap)
        pt = mt + head_h + r_ * (head_h + ph + xlab + 6)
        p.append('<text x="%.1f" y="%.1f" font-size="12" class="main" '
                 'fill="#1c1e21">%s</text>' % (px, pt - 7, _esc(hd)))
        for tv, lbl in ticks:
            yy = Y0(tv)
            if -0.5 <= yy <= ph + 0.5:
                p.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" '
                         'class="grid" stroke="#d0d7de" stroke-width="1"/>'
                         % (px, pt + yy, px + panel_w, pt + yy))
                if c_ == 0:
                    p.append('<text x="%d" y="%.1f" font-size="11" '
                             'text-anchor="end" class="sub" fill="#57606a">'
                             '%s</text>' % (ml - 8, pt + yy + 4, _esc(lbl)))
        p.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" '
                 'class="axis" stroke="#8b949e" stroke-width="1.5"/>'
                 % (px, pt + ph, px + panel_w, pt + ph))
        gw = panel_w / float(len(cats))
        bw = gw * 0.8 / len(sers)
        show_lbl = bw >= 12
        for i, cat in enumerate(cats):
            gx = px + i * gw + gw * 0.10
            for j, (name, vs) in enumerate(sers):
                v = vs[i] if i < len(vs) else None
                if not v:
                    continue
                y = pt + Y0(v)
                p.append('<rect x="%.1f" y="%.1f" width="%.1f" '
                         'height="%.1f" rx="2" fill="%s"><title>%s · %s: '
                         '%s</title></rect>'
                         % (gx + j * bw, y, max(bw - 2.5, 2.0),
                            pt + ph - y, cmap.get(name, "#57606A"),
                            _esc(hd), _esc(name), _esc(fmt(v))))
                if show_lbl:
                    p.append('<text x="%.1f" y="%.1f" font-size="9" '
                             'text-anchor="middle" class="sub" '
                             'fill="#57606a">%s</text>'
                             % (gx + j * bw + (bw - 2.5) / 2, y - 3,
                                _esc(fmt(v))))
            p.append('<text x="%.1f" y="%.1f" font-size="11" '
                     'text-anchor="middle" class="main" fill="#1c1e21">'
                     'c%s</text>' % (px + i * gw + gw / 2, pt + ph + 17,
                                      _esc(str(cat))))
    p.append("</svg>")
    return "".join(p)


def svg_panel_lines(panels: List[Tuple[str, List,
                                       List[Tuple[str, List]]]],
                    ylog: bool, fmt, title: str = "",
                    w: int = 1080) -> str:
    """Faceted polylines: one panel per scenario/unit, x = concurrency,
    one line per tier series.  Shared Y scale + legend; None values split
    a line into segments; point labels alternate heights so sibling series
    stay readable where lines converge."""
    cmap = series_color_map([n for _hd, _cs, sers in panels
                            for n, _vs in sers])
    allv = [v for _hd, _cs, sers in panels
            for _n, vs in sers for v in vs if v]
    if not allv or not panels:
        return ""
    if max(len(cs) for _h, cs, _s in panels) < 2:
        return ""
    cols = min(len(panels), 3)
    prow = (len(panels) + cols - 1) // cols
    ml, mr, mt, mb = 58, 14, 46, 10
    gap, ph, head_h, xlab = 26.0, 200.0, 20.0, 28.0
    h = int(mt + prow * (head_h + ph + xlab + 6) + mb)
    panel_w = (w - ml - mr - gap * (cols - 1)) / cols
    Y0, ticks = _y_scale(allv, ylog, 0.0, ph,
                         (0, max(allv) * (1.0 if ylog else 1.18)))
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" '
         'style="width:100%%;max-width:%dpx;height:auto;font-family:%s">'
         '<style>%s</style>' % (w, h, w, CHART_FONT, CHART_STYLE)]
    if title:
        p.append('<text x="%d" y="22" font-size="13" class="sub" '
                 'fill="#57606a">%s</text>' % (ml, _esc(title)))
    lx = w - mr
    for name, _vs in reversed(panels[0][2]):
        tw = 16 + 7 * len(name) + 18
        lx -= tw
        p.append('<rect x="%.1f" y="10" width="12" height="12" rx="2" '
                 'fill="%s"/>' % (lx, cmap.get(name, "#57606A")))
        p.append('<text x="%.1f" y="20" font-size="12" class="main" '
                 'fill="#1c1e21">%s</text>' % (lx + 16, _esc(name)))
    for idx, (hd, cats, sers) in enumerate(panels):
        r_, c_ = divmod(idx, cols)
        px = ml + c_ * (panel_w + gap)
        pt = mt + head_h + r_ * (head_h + ph + xlab + 6)
        p.append('<text x="%.1f" y="%.1f" font-size="12" class="main" '
                 'fill="#1c1e21">%s</text>' % (px, pt - 7, _esc(hd)))
        for tv, lbl in ticks:
            yy = Y0(tv)
            if -0.5 <= yy <= ph + 0.5:
                p.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" '
                         'class="grid" stroke="#d0d7de" stroke-width="1"/>'
                         % (px, pt + yy, px + panel_w, pt + yy))
                if c_ == 0:
                    p.append('<text x="%d" y="%.1f" font-size="11" '
                             'text-anchor="end" class="sub" fill="#57606a">'
                             '%s</text>' % (ml - 8, pt + yy + 4, _esc(lbl)))
        p.append('<line x1="%.1f" y1="%.1f" x2="%.1f" y2="%.1f" '
                 'class="axis" stroke="#8b949e" stroke-width="1.5"/>'
                 % (px, pt + ph, px + panel_w, pt + ph))
        n = len(cats)
        pad = 26.0
        xs = ([px + panel_w / 2] if n == 1 else
              [px + pad + i * (panel_w - 2 * pad) / (n - 1)
               for i in range(n)])
        for j, (name, vs) in enumerate(sers):
            color = cmap.get(name, "#57606A")
            seg: List[str] = []
            for i in range(n):
                v = vs[i] if i < len(vs) else None
                if v:
                    x, y = xs[i], pt + Y0(v)
                    seg.append("%.1f,%.1f" % (x, y))
                    p.append('<circle cx="%.1f" cy="%.1f" r="3.2" '
                             'fill="%s"><title>%s · %s · c%s: %s</title>'
                             '</circle>'
                             % (x, y, color, _esc(hd), _esc(name),
                                _esc(str(cats[i])), _esc(fmt(v))))
                    continue
                if len(seg) > 1:
                    p.append('<polyline points="%s" fill="none" '
                             'stroke="%s" stroke-width="2.2"/>'
                             % (" ".join(seg), color))
                seg = []
            if len(seg) > 1:
                p.append('<polyline points="%s" fill="none" '
                         'stroke="%s" stroke-width="2.2"/>'
                         % (" ".join(seg), color))
        if n <= 8:
            # per-concurrency label slots: stacked top-down so converging
            # lines never overlap; labels take their series colour
            for i in range(n):
                col = []
                for name, vs in sers:
                    v = vs[i] if i < len(vs) else None
                    if v:
                        col.append((Y0(v), name, v))
                col.sort()
                prev = None
                for yy, name, v in col:
                    ly = pt + yy - 9
                    if prev is not None and ly < prev + 11.0:
                        ly = prev + 11.0
                    p.append('<text x="%.1f" y="%.1f" font-size="9.5" '
                             'text-anchor="middle" class="sub" fill="%s">'
                             '%s</text>'
                             % (xs[i], ly, cmap.get(name, "#57606A"),
                                _esc(fmt(v))))
                    prev = ly
        for i, cat in enumerate(cats):
            p.append('<text x="%.1f" y="%.1f" font-size="11" '
                     'text-anchor="middle" class="main" fill="#1c1e21">'
                     'c%s</text>' % (xs[i], pt + ph + 17, _esc(str(cat))))
    p.append("</svg>")
    return "".join(p)


def svg_lines(xcats: List[str], series: List[Tuple[str, List]], ylog: bool,
              title: str = "", w: int = 1080, h: int = 380) -> str:
    cmap = series_color_map([n for n, _vs in series])
    vals = [v for _n, vs in series for v in vs if v]
    if not vals or len(xcats) < 2:
        return ""
    ml, mr, mt, mb = 58, 14, 44, 58
    pw, ph = w - ml - mr, h - mt - mb
    Y, ticks = _y_scale(vals, ylog, mt, ph, (0, max(vals) * 1.18))
    p = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" '
         'style="width:100%%;max-width:%dpx;height:auto;font-family:%s">'
         '<style>%s</style>' % (w, h, w, CHART_FONT, CHART_STYLE)]
    if title:
        p.append('<text x="%d" y="22" font-size="13" class="sub" fill="#57606a">%s</text>'
                 % (ml, _esc(title)))
    lx = w - mr
    for name, _vs in reversed(series):
        tw = 16 + 7 * len(name) + 18
        lx -= tw
        p.append('<rect x="%.1f" y="10" width="12" height="12" rx="2" '
                 'fill="%s"/>' % (lx, cmap.get(name, "#57606a")))
        p.append('<text x="%.1f" y="20" font-size="12" class="main" fill="#1c1e21">%s</text>'
                 % (lx + 16, _esc(name)))
    for tv, lbl in ticks:
        y = Y(tv)
        if mt - 1 <= y <= mt + ph + 1:
            p.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" '
                     'class="grid" stroke="#d0d7de" stroke-width="1"/>' % (ml, y, w - mr, y))
            p.append('<text x="%d" y="%.1f" font-size="11" text-anchor="end" '
                     'class="sub" fill="#57606a">%s</text>' % (ml - 8, y + 4, _esc(lbl)))
    p.append('<line x1="%d" y1="%.1f" x2="%d" y2="%.1f" class="axis" stroke="#8b949e" '
             'stroke-width="1.5"/>' % (ml, mt + ph, w - mr, mt + ph))
    n = len(xcats)
    xs = [ml + pw * (i + 0.5) / n for i in range(n)]
    for i, cat in enumerate(xcats):
        p.append('<text x="%.1f" y="%.1f" font-size="12" text-anchor="middle" '
                 'class="main" fill="#1c1e21">%s</text>'
                 % (xs[i], h - mb + 22, _esc(cat)))
    for name, vs in series:
        color = cmap.get(name, "#57606a")
        seg: List[str] = []
        for i, v in enumerate(vs):
            if v:
                seg.append("%.1f,%.1f" % (xs[i], Y(v)))
            elif seg:
                p.append('<polyline points="%s" fill="none" stroke="%s" '
                         'stroke-width="2"/>' % (" ".join(seg), color))
                seg = []
        if seg:
            p.append('<polyline points="%s" fill="none" stroke="%s" '
                     'stroke-width="2"/>' % (" ".join(seg), color))
        for i, v in enumerate(vs):
            if v:
                p.append('<circle cx="%.1f" cy="%.1f" r="3.5" fill="%s">'
                         '<title>%s @ %s: %s</title></circle>'
                         % (xs[i], Y(v), color, _esc(name), _esc(xcats[i]),
                            _esc(_fmt_s(v) if name != "x" else str(v))))
    p.append("</svg>")
    return "".join(p)


def _chart_rows(args, cells, order):
    """Per-row chart data: label, sort key, concurrency, group, recompute
    metrics, per-layer metrics (None when structurally/capacity skipped)."""
    shown = [l for l in ("device", "host", "storage") if l in args.layers]
    rows = []
    for cell, scen, length, conc, decode in order:
        agg = cells[cell]["aggregate"]
        ben = cells[cell]["benefits"]
        st = cells[cell].get("structural") or []
        cb = cells[cell].get("capacity_blocked") or []
        rc = agg.get("miss") or {}
        label = (_unit_label(args, scen, length, decode)
                 or "%d tok×c%d×d%d" % (length, conc, decode))
        row = {"label": label, "sort": (length, conc, decode),
               "conc": conc, "group": (scen, length, decode),
               "rec": {"ttft": rc.get("ttft_mean_ms"),
                       "tpot": rc.get("tpot_ms"),
                       "lat": rc.get("latency_ms"),
                       "dtps": rc.get("decode_tokens_per_s"),
                       "ptps": rc.get("prefill_tokens_per_s")},
               "layers": {}}
        for l in shown:
            ar = agg.get(l) or {}
            r = (ben.get("layers") or {}).get(l)
            if l in st or l in cb or not r:
                row["layers"][l] = None
                continue
            row["layers"][l] = {
                "ttft": r.get("ttft_mean_ms"), "spx": _sp_x(ben, r),
                "tpot": ar.get("tpot_ms"), "lat": ar.get("latency_ms"),
                "dtps": ar.get("decode_tokens_per_s"),
                "ptps": r.get("prefill_tokens_per_s")}
        rows.append(row)
    return shown, rows


def _charts(stamp: str, args, cells, order) -> Dict[str, str]:
    """Deterministic SVG charts for this run -> {relpath: svg text}.
    Benefit charts (TTFT bars/speedup, TPOT, throughput, total-latency
    speedup) facet per scenario and cover every swept concurrency when
    >1 concurrency ran; single-concurrency runs keep the flat cross-unit
    layout.  The length-trend cross-chart uses the reference (lowest)
    concurrency.  Charts without data are omitted (the renderer embeds
    only the keys present)."""
    shown, rows = _chart_rows(args, cells, order)
    out: Dict[str, str] = {}
    ref = min(r["conc"] for r in rows)
    rows_ref = [r for r in rows if r["conc"] == ref]
    cats = [r["label"] for r in rows_ref]

    def ser(key, layer=None, rs=None):
        rs = rows_ref if rs is None else rs
        vals = []
        for r in rs:
            src = r["rec"] if layer is None else r["layers"].get(layer)
            vals.append(src.get(key) if src else None)
        return vals

    def totx(rs):
        series = []
        for l in shown:
            vals = []
            for r in rs:
                rl = r["rec"].get("lat")
                src = r["layers"].get(l)
                cl = src.get("lat") if src else None
                vals.append(round(rl / cl, 2) if rl and cl else None)
            series.append((l, vals))
        return series

    # scenario facets shared by every panel chart; multi = sweep of >1
    # concurrency (single concurrency keeps the flat cross-unit layout)
    groups: Dict[tuple, List[dict]] = {}
    for r in rows:
        groups.setdefault(r["group"], []).append(r)
    multi = len({r["conc"] for r in rows}) > 1
    facets: List[Tuple[str, List[dict]]] = []
    for gkey, rs in groups.items():
        sc, length, decode = gkey
        glabel = (_unit_label(args, sc, length, decode)
                  or "len %d tok×d%d" % (length, decode))
        facets.append((glabel, sorted(rs, key=lambda r: r["conc"])))

    def fcats(rs):
        return [r["conc"] for r in rs]

    def fser(key, rs, layer=None):
        vals = []
        for r in rs:
            src = r["rec"] if layer is None else r["layers"].get(layer)
            vals.append(src.get(key) if src else None)
        return vals

    def tput_s(rs, layer=None):
        """Whole-request tok/s: (prompt+completion)/wall == ptps+dtps."""
        vals = []
        for r in rs:
            src = r["rec"] if layer is None else r["layers"].get(layer)
            p = src.get("ptps") if src else None
            d = src.get("dtps") if src else None
            vals.append(round(p + d) if (p and d) else None)
        return vals

    def rps_s(rs, layer=None):
        """Sustainable req/s: concurrency / single-request wall (s)."""
        vals = []
        for r in rs:
            src = r["rec"] if layer is None else r["layers"].get(layer)
            lat = src.get("lat") if src else None
            vals.append(round(1000.0 * r["conc"] / lat, 4)
                        if lat else None)
        return vals

    # 1) TTFT bars: facet per scenario, one cluster per concurrency
    if multi:
        panels = [(gl, fcats(rs),
                   [("recompute", fser("ttft", rs))] +
                   [(l, fser("ttft", rs, l)) for l in shown])
                  for gl, rs in facets]
        svg = svg_panel_bars(panels, True, _fmt_s,
                             "TTFT 按场景分面 × 并发聚柱 × 层（对数轴）")
    else:
        series = [("recompute", ser("ttft"))] + \
                 [(l, ser("ttft", l)) for l in shown]
        svg = svg_grouped_bars(cats, series, True, _fmt_s,
                               "TTFT 按单元 × 层（对数轴）")
    if svg:
        out["ttft-bars.svg"] = svg
    # 2) TTFT speedup bars + 2b) speedup-vs-concurrency polylines
    if multi:
        panels = [(gl, fcats(rs),
                   [(l, fser("spx", rs, l)) for l in shown])
                  for gl, rs in facets]
        svg = svg_panel_bars(panels, False, _fmt_x,
                             "TTFT 加速倍数 vs 重算 · 场景分面 × 并发")
        if svg:
            out["ttft-speedup-bars.svg"] = svg
        svg = svg_panel_lines(panels, False, _fmt_x,
                              "TTFT 加速倍数随并发走势（每层一条折线）")
        if svg:
            out["ttft-speedup-vs-conc.svg"] = svg
    else:
        series = [(l, ser("spx", l)) for l in shown]
        svg = svg_grouped_bars(cats, series, False, _fmt_x,
                               "TTFT 加速倍数 vs 重算（×）")
        if svg:
            out["ttft-speedup-bars.svg"] = svg
    # 3) TTFT trend vs context length (log lines, x sorted by length)
    rows_s = sorted(rows_ref, key=lambda r: r["sort"])
    cats_s = [r["label"] for r in rows_s]
    series = [("recompute", ser("ttft", rs=rows_s))] + \
             [(l, ser("ttft", l, rs=rows_s)) for l in shown]
    svg = svg_lines(cats_s, series, True, "TTFT 随上下文长度走势（对数轴）")
    if svg:
        out["ttft-trend.svg"] = svg
    # 4) TPOT bars: flat at low concurrency, diverging under load (prefill
    #    chunks of incoming requests interleave with decode steps)
    if multi:
        panels = [(gl, fcats(rs),
                   [("recompute", fser("tpot", rs))] +
                   [(l, fser("tpot", rs, l)) for l in shown])
                  for gl, rs in facets]
        svg = svg_panel_bars(panels, False, _fmt_ms1,
                             "TPOT 每输出 token 耗时（ms） · 场景分面 × 并发")
        if svg:
            out["tpot-bars.svg"] = svg
        svg = svg_panel_lines(panels, False, _fmt_ms1,
                              "TPOT 随并发走势（每层一条折线，ms）")
        if svg:
            out["tpot-vs-conc.svg"] = svg
    else:
        series = [("recompute", ser("tpot"))] + \
                 [(l, ser("tpot", l)) for l in shown]
        svg = svg_grouped_bars(cats, series, False, _fmt_ms1,
                               "TPOT 每输出 token 耗时（ms）——层间应基本持平")
        if svg:
            out["tpot-bars.svg"] = svg
    # 5) end-to-end total-latency speedup bars + 5b) vs-concurrency lines
    if multi:
        panels = [(gl, fcats(rs), totx(rs)) for gl, rs in facets]
        svg = svg_panel_bars(panels, False, _fmt_x,
                             "端到端总时延加速 vs 重算 · 场景分面 × 并发")
        if svg:
            out["total-bars.svg"] = svg
        svg = svg_panel_lines(panels, False, _fmt_x,
                              "端到端总时延加速随并发走势（每层一条折线）")
        if svg:
            out["total-speedup-vs-conc.svg"] = svg
    else:
        svg = svg_grouped_bars(cats, totx(rows_ref), False, _fmt_x,
                               "端到端总时延加速 vs 重算（×）")
        if svg:
            out["total-bars.svg"] = svg
    # 6) wall-caliber throughput: token/s is the headline benefit, plus
    #    sustainable req/s (arrival rate) for capacity planning
    tp_specs = [
        ("prefill-tps-bars.svg", "prefill-tps-vs-conc.svg", "ptps",
         "端到端 prefill 吞吐（prompt tok/s，wall 口径）",
         "端到端 prefill 吞吐随并发走势（prompt tok/s）"),
        ("decode-tps-bars.svg", "decode-tps-vs-conc.svg", "dtps",
         "端到端 decode 吞吐（completion tok/s，wall 口径）",
         "端到端 decode 吞吐随并发走势（completion tok/s）"),
        ("total-tps-bars.svg", "total-tps-vs-conc.svg", "tput",
         "整请求吞吐（prompt+completion tok/s，wall 口径）",
         "整请求吞吐随并发走势（prompt+completion tok/s）"),
    ]
    for bars_key, lines_key, metric, bars_ttl, lines_ttl in tp_specs:
        if metric == "tput":
            getter = tput_s
        else:
            getter = (lambda rs, layer=None, _m=metric:
                      fser(_m, rs, layer))
        if multi:
            panels = [(gl, fcats(rs),
                       [("recompute", getter(rs))] +
                       [(l, getter(rs, l)) for l in shown])
                      for gl, rs in facets]
            svg = svg_panel_bars(panels, False, _fmt_i, bars_ttl)
            if svg:
                out[bars_key] = svg
            svg = svg_panel_lines(panels, False, _fmt_i, lines_ttl)
            if svg:
                out[lines_key] = svg
        else:
            series = [("recompute", getter(rows_ref))] + \
                     [(l, getter(rows_ref, l)) for l in shown]
            svg = svg_grouped_bars(cats, series, False, _fmt_i, bars_ttl)
            if svg:
                out[bars_key] = svg
    if multi:
        panels = [(gl, fcats(rs),
                   [("recompute", rps_s(rs))] +
                   [(l, rps_s(rs, l)) for l in shown])
                  for gl, rs in facets]
        svg = svg_panel_lines(panels, False, _fmt_rps,
                              "每秒可服务请求数随并发走势（req/s，wall 口径）")
        if svg:
            out["rps-vs-conc.svg"] = svg
    # 7) per-unit concurrency sweeps: superseded by the scenario-facet
    #    panels above (every concurrency is on every main chart now).
    return {"charts/%s/%s" % (stamp, k): v for k, v in out.items()}


def write_charts(stamp: str, args, cells, order) -> int:
    n = 0
    for rel, svg in _charts(stamp, args, cells, order).items():
        p = RUNS / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(svg, encoding="utf-8")
        n += 1
    return n


def _backfill_tpots(m: Dict[str, Any], decode: int) -> None:
    """Saved runs (schema /3~/4) lack tpot/latency; recover from the
    per-round analysis file, else derive from wall-caliber tok/s."""
    if m.get("tpot_ms") is not None and m.get("latency_ms") is not None:
        return
    p = Path(m.get("analysis_path") or "")
    if p.is_file():
        try:
            s = (json.loads(p.read_text()).get("run") or {}).get("summary") \
                or {}
            if m.get("tpot_ms") is None:
                m["tpot_ms"] = (s.get("tpot_ms") or {}).get("mean")
            if m.get("latency_ms") is None:
                m["latency_ms"] = (s.get("latency_ms") or {}).get("mean")
        except Exception:                                # noqa: BLE001
            pass
    dtp = m.get("decode_tokens_per_s")
    if (m.get("latency_ms") is None and dtp and decode
            and m.get("requests") == 1):
        m["latency_ms"] = decode * 1000.0 / dtp
    if (m.get("tpot_ms") is None and m.get("latency_ms") is not None
            and dtp and decode):
        m["tpot_ms"] = max((m["latency_ms"] - (m.get("ttft_mean_ms") or 0))
                           / decode, 0.05)


def render_markdown(stamp: str, args, cells: Dict[str, Dict[str, Any]],
                    order: List[Tuple[str, Optional[str], int, int,
                                      int]]) -> str:
    shown = [l for l in ("device", "host", "storage") if l in args.layers]
    scen_mode = getattr(args, "mode", None) == "scenario"
    unit = "场景" if scen_mode else "参数组合"
    charts = _charts(stamp, args, cells, order)
    L: List[str] = []
    A = L.append

    def who_of(cell, scen):
        w = args.scenario_labels.get(scen, scen) if scen else cell
        if any(m.get("expected_tier") and not m.get("tier_ok")
               for m in cells[cell]["measurements"]):
            w += " ⚠"
        return w

    # ---- groups: (scenario, length, decode) -> [(cell, conc, decode)] ----
    groups: Dict[tuple, List[Tuple[str, int, int]]] = {}
    gorder: List[tuple] = []
    for cell, scen, length, conc, decode in order:
        key = (scen, length, decode)
        if key not in groups:
            groups[key] = []
            gorder.append(key)
        groups[key].append((cell, conc, decode))
    ref_conc = min(c for _g in groups.values() for _cl, c, _dd in _g)
    all_conc = sorted({c for _g in groups.values() for _cl, c, _dd in _g})

    # ---- derived summary stats: removed with the summary section ----------

    def _cross(keys_alt):
        """Cross-unit comparison block: scenario facets × all concurrencies
        when sweeping, flat reference-concurrency view otherwise."""
        if len(all_conc) > 1:
            A("跨%s对比（覆盖全部并发 %s：每个%s一个分面，分面内柱组/折线"
              "按并发排布——场景差异看分面间，并发走势看分面内；上下文长度"
              "走势图取参考并发 %d 行）。"
              % (unit, "/".join(str(c) for c in all_conc), unit, ref_conc))
        else:
            A("跨%s对比（并发 %d，每请求最干净视图）。" % (unit, ref_conc))
        A("")
        for key, alt in keys_alt:
            rp = "charts/%s/%s" % (stamp, key)
            if rp in charts:
                A("![%s](%s)" % (alt, rp))
                A("")

    def _ghead(gi, gkey, cat):
        scen, length, decode = gkey
        members = sorted(groups[gkey], key=lambda t: t[1])
        label = (_unit_label(args, scen, length, decode)
                 or "len %d tok" % length)
        A("### %d.%d %s · 上下文 %d tok · 输出 %d tok · 并发 %s"
          % (cat, gi, label, length, decode,
             "/".join(str(c) for _cl, c, _dd in members)))
        A("")
        return members, label

    A("# KV 缓存分层收益报告 · %s" % _stamp_human(stamp))
    A("")
    A("- 引擎 `%s` · 配置 `%s`" % (args.endpoint, args.config))
    if scen_mode:
        A("- 模式：场景模拟 · %s %s · 并发扫描 %s · 每组 %d 轮 · 测量层 %s"
          % ("混合工作负载" if (getattr(args, "spec_labels", None)
                             and args.scenario_ids) else
             ("场景" if not getattr(args, "spec_labels", None) else
              "自定义规格"),
             "、".join(_unit_label(args, sc, l, d) or spec_label(l, d)
                       for sc, l, d in (getattr(args, "unit_specs", None)
                                        or [(k, SCENARIO_TABLE[k][1],
                                             SCENARIO_TABLE[k][2])
                                            for k in args.scenario_ids])),
             "/".join(str(x) for x in args.concurrency_list),
             args.repeats, "、".join(args.layers)))
    else:
        A("- 模式：参数扫描 · 上下文 %s tok · 并发扫描 %s · 输出 %s tok · "
          "每组 %d 轮 · 测量层 %s"
          % (",".join(str(x) for x in args.prompt_list),
             "/".join(str(x) for x in args.concurrency_list),
             ",".join(str(x) for x in args.decode_list),
             args.repeats, "、".join(args.layers)))
    if args.tier_threshold:
        A("- 引擎参数：chunked_prefill_size %s · page_size %s —— 对齐后上"
          "下文低于阈值时 host/L3 不可命中，记 “—”（§4）"
          % (args.tier_threshold, args.tier_page))
    A("- 结构：三大收益类为大类（**TTFT** §1 / **decode** §2 / **端到端总"
      "收益** §3），类内按%s分子节；每类以 tok/s 图与表打头（decode 子节另"
      "见 TPOT，总收益节另见每秒可服务请求数 req/s）；口径见 §4。" % unit)
    A("")
    L.extend(report_series.engine_block(getattr(args, "detection", None), None,
                                        "live detect（本次运行）"))

    # ---- 1. TTFT 收益 ------------------------------------------------------
    A("## 1. 一、TTFT 收益分析")
    A("")
    _cross((("prefill-tps-bars.svg",
             "图：prefill 吞吐 · 场景分面 × 并发（prompt tok/s，wall 口径）"),
            ("prefill-tps-vs-conc.svg",
             "图：prefill 吞吐随并发走势（每层一条折线）"),
            ("ttft-bars.svg",
             "图：TTFT · 场景分面 × 并发聚柱 × 层（对数轴）"),
            ("ttft-speedup-bars.svg", "图：TTFT 加速倍数 · 场景 × 并发"),
            ("ttft-speedup-vs-conc.svg",
             "图：TTFT 加速倍数随并发走势（每层一条折线）"),
            ("ttft-trend.svg",
             "图：TTFT 随上下文长度走势（对数轴，参考并发）")))
    for gi, gkey in enumerate(gorder, 1):
        members, label = _ghead(gi, gkey, 2)
        scen, length, decode = gkey
        A("**prefill 吞吐（tok/s，wall 口径）**：prompt ÷ wall（服务端实"
          "测，含首 token 前全部等待）；× = 重算 ÷ 本层。")
        A("")
        A("| 并发 | recompute (tok/s) | %s |"
          % " | ".join("%s (tok/s·×)" % l for l in shown))
        A("|---" * (len(shown) + 2) + "|")
        for cell, conc, _decode in members:
            ben = cells[cell]["benefits"]
            st = cells[cell].get("structural") or []
            cb = cells[cell].get("capacity_blocked") or []
            mps = (cells[cell]["aggregate"].get("miss") or {}
                   ).get("prefill_tokens_per_s")
            row_cells = []
            for l in shown:
                r = ben["layers"].get(l)
                if l in st or l in cb or not r:
                    row_cells.append("—")
                    continue
                row_cells.append("%s · %s"
                                 % (_f0(r.get("prefill_tokens_per_s")),
                                    _x(r.get("prefill_x_vs_recompute"))))
            A("| %d | %s | %s |"
              % (conc, _f0(mps) if mps else "—", " | ".join(row_cells)))
        A("")
        A("| 并发 | recompute (ms) | %s | 未测原因 |"
          % " | ".join("%s (ms·×)" % l for l in shown))
        A("|---" * (len(shown) + 3) + "|")
        for cell, conc, _decode in members:
            agg = cells[cell]["aggregate"]
            ben = cells[cell]["benefits"]
            st = cells[cell].get("structural") or []
            cb = cells[cell].get("capacity_blocked") or []
            row_cells = []
            for l in shown:
                if l in st or l in cb or l not in ben["layers"]:
                    row_cells.append("—")
                    continue
                r = ben["layers"][l]
                row_cells.append("%s · %s" % (_dash(r["ttft_mean_ms"]),
                                              _x(_sp_x(ben, r))))
            reasons = (["%s：结构性" % "/".join(st)] if st else []) + \
                      ["%s：容量门禁" % l for l in cb]
            A("| %d | %s | %s | %s |"
              % (conc,
                 _dash((agg.get("miss") or {}).get("ttft_mean_ms")),
                 " | ".join(row_cells), "；".join(reasons)))
        A("")
        for cell, conc, _decode in members:
            for line in verdict_lines(cells[cell]["benefits"]):
                A("- **并发 %d** — %s" % (conc, line))
        st = cells[members[0][0]].get("structural") or []
        if st:
            aligned = length - (length % max(1, args.tier_page or 1))
            A("- 注：host/storage 全并发未测——对齐后 %d < chunked_prefill "
              "%s，结构性不可命中（§4）。" % (aligned, args.tier_threshold))
        A("")

    # ---- 2. decode 收益 ----------------------------------------------------
    A("## 2. 二、decode 收益分析")
    A("")
    _cross((("decode-tps-bars.svg",
             "图：decode 吞吐 · 场景分面 × 并发（completion tok/s，wall 口径）"),
            ("decode-tps-vs-conc.svg",
             "图：decode 吞吐随并发走势（每层一条折线）"),
            ("tpot-bars.svg", "图：TPOT · 场景分面 × 并发聚柱（ms）"),
            ("tpot-vs-conc.svg", "图：TPOT 随并发走势（每层一条折线）")))
    for gi, gkey in enumerate(gorder, 1):
        members, label = _ghead(gi, gkey, 3)
        A("**decode 吞吐（tok/s，wall 口径）**：completion ÷ wall；× = "
          "重算 ÷ 本层。")
        A("")
        A("| 并发 | recompute (tok/s) | %s |"
          % " | ".join("%s (tok/s·×)" % l for l in shown))
        A("|---" * (len(shown) + 2) + "|")
        for cell, conc, _decode in members:
            ben = cells[cell]["benefits"]
            st = cells[cell].get("structural") or []
            cb = cells[cell].get("capacity_blocked") or []
            mds = (cells[cell]["aggregate"].get("miss") or {}
                   ).get("decode_tokens_per_s")
            row_cells = []
            for l in shown:
                r = ben["layers"].get(l)
                if l in st or l in cb or not r:
                    row_cells.append("—")
                    continue
                row_cells.append("%s · %s"
                                 % (_f0(r.get("decode_tokens_per_s")),
                                    _x(r.get("decode_x_vs_recompute"))))
            A("| %d | %s | %s |"
              % (conc, _f0(mds) if mds else "—", " | ".join(row_cells)))
        A("")
        A("TPOT = 每输出 token 耗时（服务端 `tpot_ms.mean`）；× = 重算 ÷ "
          "本层（≈1.00× 即与重算同速）。")
        A("")
        A("| 并发 | recompute TPOT (ms) | %s |"
          % " | ".join("%s (ms·×)" % l for l in shown))
        A("|---" * (len(shown) + 2) + "|")
        tpot_any = False
        cell_tpots: List[float] = []
        tier_diff_g = 0.0
        for cell, conc, _decode in members:
            agg = cells[cell]["aggregate"]
            st = cells[cell].get("structural") or []
            cb = cells[cell].get("capacity_blocked") or []
            mtp = (agg.get("miss") or {}).get("tpot_ms")
            cell_tpots = [mtp] if mtp else []
            row_cells = []
            for l in shown:
                tp = (agg.get(l) or {}).get("tpot_ms")
                if l in st or l in cb or not tp or not mtp:
                    row_cells.append("—")
                    continue
                tpot_any = True
                cell_tpots.append(tp)
                row_cells.append("%.1f · %.2f×" % (tp, mtp / tp))
            if len(cell_tpots) >= 2:      # tier spread within one concurrency
                tier_diff_g = max(tier_diff_g, 100.0 *
                                  (max(cell_tpots) - min(cell_tpots)) /
                                  min(cell_tpots))
            A("| %d | %s | %s |"
              % (conc, "%.1f" % mtp if mtp else "—", " | ".join(row_cells)))
        A("")
        if tpot_any and tier_diff_g:
            A("- 结论：并发 %d 时各层 TPOT 基本持平（纯 decode 带宽瓶颈）；并发"
              "越高，重算组被新请求 prefill 块插队挤占越重、TPOT 恶化快于命中组"
              "（本%s同一并发下 TPOT 最大层间差 ≤%.1f%%，并发维度上的整体恶"
              "化幅度见分面图纵轴）；decode 阶段“收益”= TTFT 节省摊进整请求 "
              "wall + 高并发下命中组的混批干扰差——见 §3 端到端总收益。"
              % (ref_conc, unit, tier_diff_g))
        elif not tpot_any:
            A("- （本组数据缺 TPOT 且无法回填；wall 口径 decode 吞吐见上"
              "表。）")
        A("")

    # ---- 3. 端到端总收益 ----------------------------------------------------
    A("## 3. 三、端到端总收益分析")
    A("")
    _cross((("total-tps-bars.svg",
             "图：整请求吞吐 · 场景分面 × 并发（prompt+completion tok/s）"),
            ("total-tps-vs-conc.svg",
             "图：整请求吞吐随并发走势（每层一条折线）"),
            ("rps-vs-conc.svg",
             "图：每秒可服务请求数随并发走势（req/s，每层一条折线）"),
            ("total-bars.svg", "图：端到端总时延加速 · 场景分面 × 并发"),
            ("total-speedup-vs-conc.svg",
             "图：端到端总时延加速随并发走势（每层一条折线）")))
    for gi, gkey in enumerate(gorder, 1):
        members, label = _ghead(gi, gkey, 4)
        A("总时延 = 单请求端到端时延（服务端 `latency_ms.mean`，≈ TTFT + "
          "全部 decode 阶段）；总 × = 重算 ÷ 本层。")
        A("")
        A("| 并发 | recompute 总时延 (ms) | %s |"
          % " | ".join("%s (ms·总×)" % l for l in shown))
        A("|---" * (len(shown) + 2) + "|")
        g_latx: List[float] = []
        for cell, conc, _decode in members:
            agg = cells[cell]["aggregate"]
            st = cells[cell].get("structural") or []
            cb = cells[cell].get("capacity_blocked") or []
            mlat = (agg.get("miss") or {}).get("latency_ms")
            row_cells = []
            for l in shown:
                lat = (agg.get(l) or {}).get("latency_ms")
                if l in st or l in cb or not lat or not mlat:
                    row_cells.append("—")
                    continue
                g_latx.append(round(mlat / lat, 2))
                row_cells.append("%.1f · %.2f×" % (lat, mlat / lat))
            A("| %d | %s | %s |"
              % (conc, "%.1f" % mlat if mlat else "—", " | ".join(row_cells)))
        A("")
        if g_latx:
            lo, hi = min(g_latx), max(g_latx)
            A("- 结论：总时延加速 %s。收益占整请求的比例由 prefill 占比"
              "决定：输出越长，TTFT 节省越摊薄，总 × 越接近 1。"
              % ("%.2f–%.2f×" % (lo, hi) if lo != hi else "%.2f×" % lo))
        A("")

    # ---- 4. 方法与口径 ------------------------------------------------------
    A("## 4. 方法与口径")
    A("")
    A("- 流程（每组每轮）：`drop_cache --include-storage` 清空三层 → "
      "冷跑同批数据得 recompute 基线 → 以 `--cache-layer X` 把同一前缀挤入"
      "第 X 层（放置轮，本身是冷跑，不计入结果）→ 紧随其后的不带任何 flag "
      "的测量轮读取命中；device 命中另有紧邻预热轮。所有 TTFT 均来自测量轮。"
      "并发扫描 = 同一组数据以 num_requests=%s 各跑一遍（缺省 %s，"
      "`--concurrency` 可覆盖）。"
      % ("/".join(str(x) for x in args.concurrency_list),
         "/".join(str(x) for x in DEFAULT_CONCURRENCY)))
    A("- 指标口径：TTFT = 首 token 时延（`ttft_ms.mean`）；TPOT = 每输出 "
      "token 耗时（`tpot_ms.mean`）；总时延 = 单请求端到端（`latency_ms."
      "mean`）；prefill/decode/整请求 tok/s = prompt、completion、"
      "prompt+completion 各 ÷ wall（服务端实测，同一 wall，三率自洽）；"
      "可服务请求数 req/s = 并发 ÷ 单请求 wall（封闭压测稳态到达率，与整请"
      "求 tok/s 成正比，比例 = 每请求 token 数）。历史运行缺 TPOT/总时延时"
      "从逐轮 analysis 文件回填，文件亦缺时由端到端 tok/s 推导（误差 <1%）。")
    A("- 验证：每轮命中层由 analysis JSON `attributions[].tier` 判定（服务"
      "端 sglext 证据，非标签推断）；✅ = 与标称一致；⚠ 时该 TTFT 不应引用"
      "（`--strict` 以退出码 3 终止）。")
    gate_total = gate_ok = 0
    for cell, _sc, _l, _c, _d in order:
        for m in cells[cell]["measurements"]:
            if m.get("expected_tier"):
                gate_total += 1
                gate_ok += 1 if m.get("tier_ok") else 0
    if gate_total:
        A("- 归属验证（本轮）：%d/%d 个测量轮命中层与标称一致%s；⚠ 项相应 "
          "TTFT 不应引用，逐轮明细见证据链。"
          % (gate_ok, gate_total,
             " ✅" if gate_ok == gate_total else "，未过项见证据链 ⚠"))
    if args.repeats == 1:
        A("- 每组单轮（repeats=1）：同组各层用同批数据，横向可比；绝对值"
          "的跨运行波动请以 repeats>1 复核。")
    A("- 加速倍数 = 重算 ÷ 命中；矩阵单元格为「ms · ×」或「tok/s · ×」；"
      "未测层记 “—” 并在「未测原因」列注明。")
    A("- 结构性 “—”：页对齐上下文 < chunked_prefill_size 时 host/L3 永不"
      "匹配（2026-12-05 探针实测：8128→0 命中、8960→全中、≥10240 匹配至最"
      "后一个 prefill chunk 之前，见 runs/probe-chunk-gate*.log），故跳过"
      "其放置/命中轮；device 层按页匹配，不受影响。")
    A("- 容量门禁 “—”：host 放置是驻留语义，warm+fillers+残留 > host 总"
      "量时引擎预算门禁拒绝，该层未测，降并发可解锁。storage 放置是 L2 中"
      "转语义（write_back 先备份到 L3 再释放 L2 页），不受 host 容量门禁"
      "约束；其上限是 L3 容量，由归属 tier 实测证明。")
    A("- place-storage 快捷路径：该 cell 本轮 place-host 回执为 squeezed "
      "时，storage 放置降级为一次 drop_cache（写回 ack 已把 warm 链式备份进 "
      "L3，省一次冷重算与 filler 灌入；回执 JSON 记 "
      "storage_shortcut_repeats），host 被容量门禁拒绝/跳过的 cell 仍走全量 "
      "transit 路径；storage hit 轮照常以归属 tier 证明 L3 确实有货。")
    A("- 吞吐收敛：命中轮 wall 少整段重算，prefill × 与 decode × 同时被放"
      "大；decode 越长首段节省占比越小，两个 × 向 1 收敛；req/s 与整请求 "
      "tok/s 同比例放大（计费视角看 tok/s，容量规划看 req/s）。")
    A("- 图表：`runs/charts/%s/*.svg` 由本报告数据确定性生成（纯 SVG，无外"
      "部依赖，暗色自适应）；三大收益节均以 tok/s 图打头（商业计费视角），"
      "总收益节另配每秒可服务请求数（req/s）走势；多并发时主图按「每场景一"
      "个分面、分面内按并发聚柱/走线」组织并配随并发折线；TPOT/时延图随"
      "后；上下文长度走势图取参考并发（最低并发）行。" % (stamp,))
    A("- 数据文件：`runs/` 下同戳 `.json`（结构化全量，schema /4）与每轮 "
      "`.analysis.json`（逐请求明细 + tier 证据）。")
    A("")

    # ---- 5. 证据链 ----------------------------------------------------------
    A("## 5. 证据链（每轮原始数据文件）")
    A("")
    names = [Path(m["analysis_path"]).name
             for cell, _sc, _l, _c, _d in order
             for m in cells[cell]["measurements"]
             if m["scenario"] != "drop"]
    pref = _common_prefix(names)
    if pref:
        A("文件名公共前缀 `%s`、行内已给出的组合/轮/repeat、以及本轮结束"
          "时刻的日期（=运行戳）均已省略；点文件名直接打开该轮 analysis 回"
          "执（本页由 runs/ 目录提供）。place-* 行为挤层冷跑（其 TTFT 非测"
          "量数据，tier 为冷值属预期）。" % pref)
        A("")
    A("| 组合 | 轮 | repeat | 归属 tier | cached/输入 tok | TTFT (ms) "
      "| 数据文件 |")
    A("|---|---|---|---|---|---|---|")
    for cell, _sc, _l, _c, _d in order:
        for m in cells[cell]["measurements"]:
            if m["scenario"] == "drop":
                continue
            nm = Path(m["analysis_path"]).name
            shown = nm[len(pref):] if pref else nm
            marker = "-r%d-" % m["repeat"]
            cut = shown.find(marker)
            if cut != -1:
                shown = shown[cut + len(marker):]
            # run date is implied by the stamp header: keep HHMMSS only
            shown = re.sub(r"\d{8}-(\d{6})", r"\1", shown)
            A("| %s | %s | %d | %s%s | %s/%s | %s | [`%s`](./%s) |"
              % (cell, m["scenario"], m["repeat"],
                 ",".join(m["tiers"]) or "-",
                 "" if m["tier_ok"] else " ⚠",
                 m["cached_total"], m["prompt_tokens"],
                 _dash(m["ttft_mean_ms"]), shown, nm))
    A("")
    gates = [m for cell, _sc, _l, _c, _d in order
             for m in cells[cell]["measurements"]
             if m.get("expected_tier") and not m["tier_ok"]]
    if gates:
        A("⚠ **归属门禁未过**：%s——相应 TTFT 不应对应标称层，勿直接引用"
          "（--strict 下脚本会以此退出）。"
          % "、".join("%s/%s(r%d)→%s" % (m["cell"], m["scenario"],
                                          m["repeat"],
                                          ",".join(m["tiers"]))
                      for m in gates))
        A("")
    return "\n".join(L)


def _f0(v: Optional[float]) -> str:
    return "-" if v is None else ("%.0f" % v)


REPORT_SERVER_PORT = 8388


def out_html_name(out_md: Path) -> str:
    return out_md.name


def md_to_html(md: str) -> str:
    """Tiny deterministic Markdown subset -> HTML.  Covers exactly what
    render_markdown emits: h1/h2, bullet lists, pipe tables, bold, inline
    code.  No third-party deps (e2e stays stdlib-only)."""
    out: List[str] = []
    in_ul = False
    in_table = False

    def close_ul():
        nonlocal in_ul
        if in_ul:
            out.append("</ul>")
            in_ul = False

    def close_table():
        nonlocal in_table
        if in_table:
            out.append("</tbody></table>")
            in_table = False

    def inline(text: str) -> str:
        esc = html_mod.escape(text, quote=False)
        esc = re.sub(r"`([^`]+)`", r"<code>\1</code>", esc)
        esc = re.sub(r"\*\*([^*]+)\*\*", r"<b>\1</b>", esc)
        esc = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)",
                     r'<a href="\2">\1</a>', esc)
        return esc

    for line in md.splitlines():
        t = line.strip()
        if not t:
            close_ul(); close_table()
            continue
        m_img = re.fullmatch(r"!\[([^\]]*)\]\(([^)\s]+)\)", t)
        if m_img:
            close_ul(); close_table()
            out.append('<figure style="margin:16px 0"><img class="chart" '
                       'src="%s" alt="%s" style="max-width:100%%;'
                       'height:auto"><figcaption class="meta">%s'
                       '</figcaption></figure>'
                       % (html_mod.escape(m_img.group(2), quote=True),
                          html_mod.escape(m_img.group(1)),
                          html_mod.escape(m_img.group(1))))
            continue
        if t.startswith("# "):
            close_ul(); close_table()
            out.append("<h1>%s</h1>" % inline(t[2:]))
        elif t.startswith("#### "):
            close_ul(); close_table()
            out.append("<h4>%s</h4>" % inline(t[5:]))
        elif t.startswith("### "):
            close_ul(); close_table()
            out.append("<h3>%s</h3>" % inline(t[4:]))
        elif t.startswith("## "):
            close_ul(); close_table()
            out.append("<h2>%s</h2>" % inline(t[3:]))
        elif t.startswith("- "):
            close_table()
            if not in_ul:
                out.append("<ul>"); in_ul = True
            out.append("<li>%s</li>" % inline(t[2:]))
        elif t.startswith("|"):
            close_ul()
            cells = [c.strip() for c in t.strip("|").split("|")]
            if all(re.fullmatch(r":?-{3,}:?", c) for c in cells):
                continue                      # separator row
            if not in_table:
                out.append("<table><thead><tr>"
                           + "".join("<th>%s</th>" % inline(c)
                                     for c in cells)
                           + "</tr></thead><tbody>")
                in_table = True
            else:
                out.append("<tr>" + "".join("<td>%s</td>" % inline(c)
                                            for c in cells) + "</tr>")
        else:
            close_ul(); close_table()
            out.append("<p>%s</p>" % inline(t))
    close_ul(); close_table()
    return "\n".join(out)


HTML_CSS = """
:root { color-scheme: light dark; }
body { font: 15px/1.65 -apple-system, 'PingFang SC', 'Microsoft YaHei',
       system-ui, sans-serif; max-width: 1100px; margin: 24px auto;
       padding: 0 18px; color: #1c1e21; background: #fafbfc; }
h1 { border-bottom: 3px solid #2f6feb; padding-bottom: 8px; }
h2 { margin-top: 34px; border-left: 4px solid #2f6feb; padding-left: 10px; }
h3 { margin-top: 26px; font-size: 1.06em; }
h4 { margin-top: 20px; font-size: 1em; color: #2f6feb; }
table { border-collapse: collapse; margin: 12px 0; width: 100%;
        font-variant-numeric: tabular-nums; }
th, td { border: 1px solid #d0d7de; padding: 6px 10px; text-align: left; }
th { background: #eef2f8; }
tbody tr:hover { background: #f6f9ff; }
code { background: #eef1f4; border-radius: 4px; padding: 1px 5px;
       font: 0.85em ui-monospace, 'SF Mono', Menlo, monospace;
       overflow-wrap: anywhere; }
td:last-child code { white-space: nowrap; }
a { color: #2f6feb; text-decoration: none; }
a:hover { text-decoration: underline; }
ul { padding-left: 22px; }
.chart { border: 1px solid #d0d7de; border-radius: 8px; background: #fff;
        padding: 6px; }
.chart svg { display: block; }
.banner { display: flex; gap: 12px; flex-wrap: wrap; margin: 18px 0 6px; }
.banner a { text-decoration: none; background: #2f6feb; color: #fff;
            padding: 9px 16px; border-radius: 8px; font-weight: 600; }
.banner a:hover { background: #1f57d0; }
.meta { color: #57606a; font-size: 13px; }
.series { display: flex; gap: 10px; flex-wrap: wrap; margin: 14px 0 2px; }
.series a, .series .on { padding: 7px 14px; border-radius: 999px;
            font-weight: 600; font-size: 14px; }
.series a { background: #eef2f8; color: #2f6feb;
            border: 1px solid #d0d7de; }
.series a:hover { background: #dde7f6; text-decoration: none; }
.series .on { background: #2f6feb; color: #fff; }
@media (prefers-color-scheme: dark) {
  body { background: #0d1117; color: #e6edf3; }
  th { background: #1d2733; } th, td { border-color: #30363d; }
  tbody tr:hover { background: rgba(121,184,255,.09); }
  code { background: #21262d; } .meta { color: #8b949e; }
  a { color: #58a6ff; }
  .chart { border-color: #30363d; background: #0d1117; }
  .series a { background: #16202c; color: #58a6ff;
              border-color: #30363d; }
  .series a:hover { background: #1d2b3d; }
  .series .on { background: #2f6feb; color: #fff; }
}
"""


def _inline_chart_imgs(body: str, stamp: str) -> str:
    """Replace <img class="chart" src="charts/..."> with the SVG content
    inlined so the page cascade (and the SVG's own dark-mode <style>)
    definitely applies in the web report."""
    def _sub(m):
        try:
            svg = (RUNS / m.group(1)).read_text(encoding="utf-8")
        except OSError:
            return m.group(0)
        return '<div class="chart">%s</div>' % svg
    return re.sub(r'<img class="chart" src="([^"]+)"[^>]*>', _sub, body)


def _load_viewer():
    """Sibling module, imported by path like report_series (no package)."""
    import importlib.util as _ilu
    spec = _ilu.spec_from_file_location("report_viewer",
                                        ROOT / "e2e" / "viewer.py")
    if spec is None or spec.loader is None:          # pragma: no cover
        raise SystemExit("cannot load e2e/viewer.py")
    mod = _ilu.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


vw = _load_viewer()


def emit_html(stamp: str, args, md: str, out_md: Path, out_json: Path,
              served_name: str) -> Path:
    banner = (
        '<div class="banner">'
        '<a href="%s" download>下载 Markdown 报告</a>'
        '<a href="%s" download>下载 JSON 数据</a>'
        '<a href="./benefit-viewer.html?run=%s">在数据浏览器里打开'
        '（可与其他运行对比）</a>'
        '<a href="./cache-benefit.html">返回本系列中心（缓存收益阶梯）</a>'
        '</div>'
        '<div class="meta">本页面与下载链接由 <code>http.server</code> 从 '
        '<code>runs/</code> 目录提供服务；直接以文件打开时相对链接同样有效。'
        '· 生成于 %s</div>' % (html_mod.escape(out_md.name),
                               html_mod.escape(out_json.name),
                               html_mod.escape(out_json.name),
                               time.strftime("%Y-%m-%d %H:%M:%S")))
    body = _inline_chart_imgs(md_to_html(md), stamp)
    doc = ("<!DOCTYPE html><html lang=zh><head><meta charset=utf-8>"
           "<meta name=viewport content='width=device-width,initial-scale=1'>"
           "<title>e2e cache benefit — %s</title><style>%s</style></head>"
           "<body>%s\n%s\n%s\n</body></html>"
           % (stamp, HTML_CSS, report_series.switcher_bar("cache-benefit"),
              banner, body))
    path = out_md.with_suffix(".html")
    path.write_text(doc, encoding="utf-8")
    return path


def collect_history(runs_dir: Path) -> List[Dict[str, Any]]:
    """Every e2e report run found on disk, newest first.  Covers the
    cache-benefit series and its ttft-benefit predecessor; unreadable
    JSON degrades to a bare row (the files stay linked)."""
    hist: List[Dict[str, Any]] = []
    seen = set()
    for pat in ("e2e-cache-benefit-*.json", "e2e-ttft-benefit-*.json"):
        for jp in sorted(runs_dir.glob(pat)):
            stamp = None
            for prefix in ("e2e-cache-benefit-", "e2e-ttft-benefit-"):
                if jp.stem.startswith(prefix):
                    stamp = jp.stem[len(prefix):]
            if stamp is None or stamp in seen:
                continue
            seen.add(stamp)
            try:
                d = json.loads(jp.read_text())
            except Exception:
                d = {}
            scans = []
            for key in ("prompt_tokens", "concurrency", "decode_tokens"):
                v = d.get(key)
                if isinstance(v, list):
                    scans.append("/".join(str(x) for x in v))
                elif v is not None:
                    scans.append(str(v))
            cells = d.get("cells")
            if isinstance(cells, dict):
                meas = [m for c in cells.values()
                        for m in (c.get("measurements") or [])]
            else:
                meas = d.get("measurements") or []
            gate_bad = gate_total = 0
            for m in meas:
                if m.get("expected_tier"):
                    gate_total += 1
                    if not m.get("tier_ok"):
                        gate_bad += 1
            hist.append({
                "stamp": stamp, "json": jp,
                "md": jp.with_suffix(".md"), "html": jp.with_suffix(".html"),
                "endpoint": d.get("endpoint") or "-",
                "repeats": d.get("repeats"),
                "scan": " × ".join(scans) or "-",
                "gate_bad": gate_bad, "gate_total": gate_total,
            })
    hist.sort(key=lambda r: r["stamp"], reverse=True)
    return hist


def emit_index(runs_dir: Path, current_md: Optional[Path] = None,
               current_json: Optional[Path] = None) -> Path:
    """runs/cache-benefit.html -- this series' page, now a DATA BROWSER.

    It used to inline the newest report and a history table: a frozen snapshot
    that could not show a run written after the page was generated, nor two runs
    side by side.  The page now carries no data at all: it lists every payload
    from runs/report-catalogue.json and draws whatever the reader ticks (several
    runs at once, dashed apart).  The static per-run HTML is unchanged and stays
    the archive artefact.

    `current_md`/`current_json` are kept for call-site compatibility: the
    catalogue is rebuilt from what is on disk, so the newest run is always in it.
    """
    path = vw.refresh(runs_dir, "benefit", css=HTML_CSS,
                      switcher=report_series.switcher_bar("cache-benefit"),
                      home_switcher=report_series.switcher_bar("home"))
    return path


def _port_open(port: int, host: str = "127.0.0.1") -> bool:
    try:
        with socket.create_connection((host, port), 0.3):
            return True
    except OSError:
        return False


def lan_ips() -> List[str]:
    ips = set()
    try:                                    # default-route interface IP
        sk = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        sk.connect(("8.8.8.8", 80))
        ips.add(sk.getsockname()[0])
        sk.close()
    except OSError:
        pass
    try:
        for info in socket.getaddrinfo(socket.gethostname(), None,
                                       socket.AF_INET):
            if not info[4][0].startswith("127."):
                ips.add(info[4][0])
    except OSError:
        pass
    return sorted(ips)


def _retire_report_server(runs_dir: Path, port: int) -> None:
    """Free the port from OUR previous detached server (an older bare
    `http.server`, or a self-healing one from an interrupted session whose
    pid file survived).  Only the recorded pid is touched, and only when its
    command line still says it is a report server; anything else that merely
    holds the port is left alone and serve_report walks up instead."""
    try:
        pid = int((runs_dir / "report-server.pid").read_text().strip())
    except (OSError, ValueError):
        return
    try:
        cmd = subprocess.run(["ps", "-p", str(pid), "-o", "command="],
                             capture_output=True, text=True,
                             timeout=2).stdout
    except Exception:                              # noqa: BLE001
        return
    if "http.server" not in cmd and "report_server.py" not in cmd:
        return
    try:
        os.kill(pid, 15)
    except OSError:
        return
    for _ in range(12):
        if not _port_open(port):
            log("report server pid %d 已让位（清单自愈版接管）" % pid)
            return
        time.sleep(0.25)


def serve_report(runs_dir: Path, page_name: str, want_port: int,
                 enabled: bool) -> Optional[int]:
    """Detached catalogue-aware report server (`e2e/report_server.py`, our
    `http.server` subclass) over runs/.  Reuses an existing report server
    ONLY when the probe answers with our marker header -- a bare
    `http.server` from an older build serves a frozen catalogue and is
    retired instead.  Otherwise binds want_port, walking a few ports up on
    collision.  Returns the serving port."""
    if not enabled:
        return None
    def _urls(port: int) -> List[str]:
        """Printable links.  Both paths (fresh server and reuse) must print
        them: the earlier version only did it after starting a server, so a
        run that reused a live one ended with just a port number."""
        return ["http://%s:%d/%s" % (h, port, page_name)
                for h in ["127.0.0.1"] + lan_ips()]

    port = want_port
    if _port_open(port):
        try:                                # ours already running? reuse
            from urllib.request import urlopen
            with urlopen("http://127.0.0.1:%d/%s" % (port, page_name),
                         timeout=1.5) as resp:
                if (resp.status == 200
                        and resp.headers.get("X-KVPress-Report")):
                    log("reusing report server on port %d" % port)
                    _print_urls(_urls, port)
                    return port
        except Exception:
            pass                            # port busy with something else
        _retire_report_server(runs_dir, port)
    for candidate in range(want_port, want_port + 10):
        if _port_open(candidate):
            continue
        port = candidate
        break
    else:
        log("no free port in %d..%d; skipping server"
            % (want_port, want_port + 9))
        return None
    log_file = open(runs_dir / "report-server.log", "ab")
    proc = subprocess.Popen(
        [sys.executable,
         str(Path(__file__).resolve().parent / "report_server.py"),
         str(runs_dir), str(port)],
        stdout=log_file, stderr=log_file, start_new_session=True)
    (runs_dir / "report-server.pid").write_text(str(proc.pid))
    for _ in range(20):
        if _port_open(port):
            break
        time.sleep(0.25)
    else:
        log("server did not come up on %d (see runs/report-server.log)"
            % port)
        return None
    log("report server pid %d on 0.0.0.0:%d (runs/report-server.log)"
        % (proc.pid, port))
    _print_urls(_urls, port)
    return port


def _print_urls(urls_fn, port: int) -> None:
    for url in urls_fn(port):
        log("  view: %s" % url)
    log("  首页: http://127.0.0.1:%d/  （两个系列的全部运行）" % port)


def _split_cell_name(cname: str) -> Tuple[Optional[str], int, int, int]:
    """coding-len56000xc1xd700 -> (coding, 56000, 1, 700); manual
    len51201xc1xd8 -> (None, ...)."""
    m = re.fullmatch(r"(?:([a-z]+)-)?len(\d+)xc(\d+)xd(\d+)", cname)
    if m:
        return m.group(1), int(m.group(2)), int(m.group(3)), int(m.group(4))
    return None, 0, 1, 0


def render_only(json_path: Path) -> int:
    """Re-render md/html/index for a saved schema-/4 run JSON: restyle or
    repair past reports without touching the engine.  Overwrites the .md
    and .html siblings; the JSON (source of truth) stays untouched."""
    if not json_path.is_file():
        _die("render-only: file not found: %s" % json_path)
    d = json.loads(json_path.read_text(encoding="utf-8"))
    if not str(d.get("schema", "")).startswith("kvpress.e2e.cache-benefit/"):
        _die("render-only: %s is not a cache-benefit run JSON" % json_path)
    if not isinstance(d.get("cells"), dict):
        _die("render-only: JSON has no per-cell data; cannot re-render")
    stamp = d.get("stamp") or json_path.stem.split("-", 3)[-1]

    class _A:
        pass

    args = _A()
    args.config = Path(d.get("config") or "-")
    args.endpoint = d.get("endpoint") or "-"
    args.mode = d.get("mode") or "manual"
    sc = d.get("scenarios") or {}
    args.scenario_ids = list(sc)
    args.scenario_labels = {k: (v or {}).get("label", k) for k, v in sc.items()}
    args.spec_labels = {(int(v.get("prompt_tokens") or 0),
                         int(v.get("decode_tokens") or 0)):
                        (v or {}).get("label") or spec_label(
                            int(v.get("prompt_tokens") or 0),
                            int(v.get("decode_tokens") or 0))
                        for v in (d.get("specs") or {}).values()}
    args.unit_specs = []
    tt = d.get("tier_threshold") or {}
    args.tier_threshold = tt.get("chunked_prefill_size")
    args.tier_page = tt.get("page_size")
    args.detection = (d.get("detection")
                      or report_series.find_detection(d))
    args.prompt_list = d.get("prompt_tokens") or []
    args.decode_list = d.get("decode_tokens") or []
    args.concurrency_list = d.get("concurrency") or [1]
    args.repeats = d.get("repeats") or 1
    args.layers = d.get("layers") or ["device", "host", "storage"]
    args.passthrough = []

    cells: Dict[str, Any] = {}
    order: List[Tuple[str, Optional[str], int, int, int]] = []
    for cname, c in d["cells"].items():
        scen0, length, conc, decode = _split_cell_name(cname)
        scen = c.get("scenario") or scen0
        cells[cname] = {
            "aggregate": c.get("aggregate") or {},
            "benefits": c.get("benefits") or {},
            "measurements": c.get("measurements") or [],
            "structural": c.get("structural_tiers") or [],
            "capacity_blocked": c.get("capacity_blocked") or [],
            "scenario": scen,
        }
        order.append((cname, scen, length, conc, decode))
    for cell, _sc, _len, _c, _decode in order:
        for m in cells[cell]["measurements"]:
            _backfill_tpots(m, _decode)
        cells[cell]["aggregate"] = aggregate(cells[cell]["measurements"])
        cells[cell]["benefits"] = benefits(cells[cell]["aggregate"])
    n_ch = write_charts(stamp, args, cells, order)
    if n_ch:
        log("charts: %d svg -> runs/charts/%s/" % (n_ch, stamp))
    md = render_markdown(stamp, args, cells, order)
    out_md = json_path.with_suffix(".md")
    out_md.write_text(md, encoding="utf-8")
    out_html = emit_html(stamp, args, md, out_md, json_path,
                         out_html_name(out_md))
    emit_index(RUNS, out_md, json_path)
    log("re-rendered: %s" % out_md)
    log("re-rendered: %s" % out_html)
    return 0

def main(argv: Optional[List[str]] = None) -> int:
    argv, passthrough = split_passthrough(argv)
    ap = argparse.ArgumentParser(
        prog="cache_benefit.py",
        description="e2e cache-tier benefit ladder on tokpress+kvpress "
                    "(TTFT + end-to-end prefill/decode token/s; see module "
                    "docstring for the round protocol)")
    ap.add_argument("--config", required=False, type=Path,
                    help="experiment TOML (same file `kvpress run` takes; "
                         "dataset/endpoint base; swept points override it)")
    ap.add_argument("--scenario", default=None, metavar="LIST",
                    help="scenario simulation: comma list of coding,agent,"
                         "chat,math,doc,sci (Chinese labels/aliases ok, "
                         "'all' = every scenario) OR custom specs written "
                         "<prompt>+<decode> such as 56001+700 -- the two "
                         "spellings mix freely ('coding,56001+700').  "
                         "Scenarios carry their "
                         "own context+decode lengths (token-profile slide); "
                         "mutually exclusive with --prompt-tokens/"
                         "--decode-tokens; --concurrency may combine "
                         "(default %s).  With NO scenario and NO length/"
                         "concurrency flags at all: coding only, conc "
                         "sweep)"
                         % ",".join(str(x) for x in DEFAULT_CONCURRENCY))
    ap.add_argument("--prompt-tokens", default=None, metavar="LIST",
                    help="comma-separated prefix lengths to sweep "
                         "(manual mode default 51201)")
    ap.add_argument("--concurrency", default=None, metavar="LIST",
                    help="comma-separated num_requests (concurrent rows) "
                         "to sweep (default %s)"
                         % ",".join(str(x) for x in DEFAULT_CONCURRENCY))
    ap.add_argument("--decode-tokens", default=None, metavar="LIST",
                    help="comma-separated decode lengths to sweep "
                         "(manual mode default 8)")
    ap.add_argument("--tier-threshold", type=int, default=None,
                    metavar="N",
                    help="override chunked_prefill_size used for structural "
                         "host/L3 skip detection (default: read from the "
                         "engine's server_info)")
    ap.add_argument("--repeats", type=int, default=1,
                    help="full ladder repetitions per cell (median)")
    ap.add_argument("--layers", default="device,host,storage",
                    help="comma list subset of device,host,storage")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero if any measured round attributes to "
                         "a tier other than its scenario")
    ap.add_argument("--serve-port", type=int, default=REPORT_SERVER_PORT,
                    metavar="PORT",
                    help="http.server port over runs/ (default %d; "
                         "reuses an alive report server)"
                         % REPORT_SERVER_PORT)
    ap.add_argument("--no-serve", action="store_true",
                    help="generate the HTML report but do not start/reuse "
                         "the HTTP server")
    ap.add_argument("--render-only", type=Path, metavar="JSON",
                    default=None,
                    help="re-render md/html/index for a saved run JSON "
                         "(schema /4) without touching the engine, then "
                         "exit; --config not required")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--dry-plan", action="store_true",
                    help="print the ordered command plan and exit "
                         "(no network at all)")
    args = ap.parse_args(argv)
    args.passthrough = passthrough
    if passthrough:
        print("[e2e.cache] passthrough to every run step: %s"
              % " ".join(passthrough), file=sys.stderr)

    if args.render_only:
        return render_only(args.render_only)

    args.layers = [l.strip() for l in args.layers.split(",") if l.strip()]
    bad = set(args.layers) - set(LAYERS)
    if bad:
        _die("unknown layer(s): %s (choose from %s)"
             % (",".join(sorted(bad)), ",".join(LAYERS)))
    if args.config is None or not args.config.is_file():
        _die("--config is required (experiment TOML); got: %s"
             % args.config)
    cfg = load_config(args.config)
    args.endpoint = str((cfg.get("target") or {})["endpoint"])
    scen_given = args.scenario is not None
    manual_given = (args.prompt_tokens is not None
                    or args.decode_tokens is not None
                    or args.concurrency is not None)
    if scen_given and (args.prompt_tokens is not None
                       or args.decode_tokens is not None):
        _die("--scenario 与 --prompt-tokens / --decode-tokens 互斥：场景自带"
             "上下文长度与 decode 长度（%s）。--concurrency 可与场景组合。"
             % "，".join("%s=%s/%s" % (k, v[1], v[2])
                         for k, v in SCENARIO_TABLE.items()))
    if scen_given or not manual_given:
        args.mode = "scenario"
        units = parse_unit_tokens(args.scenario, DEFAULT_SCENARIO)
        args.unit_specs = units
        args.scenario_ids = [u[0] for u in units if u[0]]
        args.scenario_labels = {k: SCENARIO_TABLE[k][0]
                                for k in args.scenario_ids}
        # only --scenario dash specs get the "自定义" name: flag-driven
        # manual sweeps keep their existing length-based labels verbatim
        args.spec_labels = {(l, d): spec_label(l, d)
                            for sc, l, d in units if sc is None}
        args.concurrency_list = (
            parse_int_list("concurrency", args.concurrency)
            if args.concurrency is not None else DEFAULT_CONCURRENCY)
    else:
        args.mode = "manual"
        args.scenario_ids = []
        args.scenario_labels = {}
        args.spec_labels = {}
        args.unit_specs = []
        args.prompt_list = (
            parse_int_list("prompt-tokens", args.prompt_tokens)
            if args.prompt_tokens is not None else [51201])
        args.decode_list = (
            parse_int_list("decode-tokens", args.decode_tokens)
            if args.decode_tokens is not None else [8])
        args.concurrency_list = (
            parse_int_list("concurrency", args.concurrency)
            if args.concurrency is not None else DEFAULT_CONCURRENCY)
    if args.mode == "scenario":
        args.cell_specs = [(sc, l, c, d) for sc, l, d in args.unit_specs
                           for c in args.concurrency_list]
    else:
        args.cell_specs = [(None, l, c, d) for l in args.prompt_list
                           for c in args.concurrency_list
                           for d in args.decode_list]
    args.prompt_list = list(dict.fromkeys(l for _s, l, _c, _d
                                          in args.cell_specs))
    args.concurrency_list = list(dict.fromkeys(c for _s, _l, c, _d
                                               in args.cell_specs))
    args.decode_list = list(dict.fromkeys(d for _s, _l, _c, d
                                           in args.cell_specs))
    if args.tier_threshold is not None or args.dry_plan:
        # CLI override wins; dry-plan stays offline (no engine detect)
        args.tier_threshold, args.tier_page = args.tier_threshold, None
        args.detection = None
    else:
        args.tier_threshold, args.tier_page = engine_tier_threshold(
            args.endpoint)
        # the same detect the threshold came from, kept for the report
        args.detection = _DETECT_CACHE.get(args.endpoint)
    # explicit passthrough --decode-tokens would collide with the swept
    # value (last flag wins in kvpress): refuse instead of silent surprise.
    for i, flag in enumerate(args.passthrough):
        if flag == "--decode-tokens":
            _die("decode length is swept by --decode-tokens LIST; "
                 "remove it from the passthrough section")
        if flag in ("--prompt-tokens", "--num-requests"):
            _die("%s is swept by --prompt-tokens/--concurrency; remove it "
                 "from the passthrough section" % flag)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    if args.concurrency is None:
        log("default concurrency sweep %s -> %d cells (narrow with "
            "--concurrency for quick runs)"
            % ("/".join(str(x) for x in DEFAULT_CONCURRENCY),
               len(args.cell_specs)))
    steps = build_steps(args, stamp)

    if args.dry_plan:
        print("# dry-plan: %d steps (cells: %s)"
              % (len(steps), ", ".join(
                  cell_name(sc, l, c, d)
                  for sc, l, c, d in args.cell_specs)))
        for i, s in enumerate(steps, 1):
            if s["kind"] == "wait":
                print("%3d. # wait %ds (%s)" % (i, s["seconds"], s["reason"]))
            else:
                print("%3d. %s"
                      % (i, " ".join(["./kvpress"] + s["args"])))
        return 0

    cells: Dict[str, Dict[str, Any]] = {}
    order: List[Tuple[str, Optional[str], int, int, int]] = []
    for scen, length, conc, decode in args.cell_specs:
        cell = cell_name(scen, length, conc, decode)
        if cell not in cells:
            cells[cell] = {
                "measurements": [], "scenario": scen,
                "capacity_blocked": [],
                "structural": structural_tiers(
                    length, args.layers, args.tier_threshold,
                    args.tier_page)}
            order.append((cell, scen, length, conc, decode))

    # place-host receipts that fully squeezed: the write-back ack already
    # chained the L3 backup, so place-storage for the SAME cell+repeat can
    # collapse to a drop_cache (no warm recompute, no fillers).
    host_squeezed = set()

    prog = Progress(len(steps), sum(1 for s in steps
                                    if s["kind"] == "run"))
    log("plan: %d steps · %d kvpress rounds across %d cells -- every "
        "round prints a progress line"
        % (prog.total_steps, prog.total_rounds, len(args.cell_specs)))

    for step in steps:
        if step["kind"] == "wait":
            log("%s: wait %ds (%s)"
                % (step["cell"], step["seconds"], step["reason"]))
            time.sleep(step["seconds"])
            prog.done(False)
            continue
        blocked = cells[step["cell"]].get("capacity_blocked") or []
        if step["kind"] == "run" and step["scenario"] in blocked:
            log("%s: skipping %s hit round (placement gate refused)"
                % (step["cell"], step["scenario"]))
            prog.skip_round()
            prog.done(False)
            continue
        if (step["kind"] == "run" and step["scenario"] == "place-storage"
                and (step["cell"], step["repeat"]) in host_squeezed):
            log("%s r%d place-storage SHORTCUT: L3 copy already chained by "
                "place-host's write-back -- dropping device+host only (no "
                "warm recompute, no fillers)"
                % (step["cell"], step["repeat"]))
            measure_step({"kind": "control", "scenario": "drop",
                          "repeat": step["repeat"], "cell": step["cell"],
                          "args": ["control", "drop_cache",
                                   "--endpoint", args.endpoint]})
            cells[step["cell"]].setdefault(
                "storage_shortcut", []).append(step["repeat"])
            time.sleep(PRE_SETTLE_S)
            prog.done(True)
            continue
        try:
            m = measure_step(step)
        except StepPlacementFailed as exc:
            layer = step["scenario"][len("place-"):]
            cells[step["cell"]].setdefault("capacity_blocked",
                                           []).append(layer)
            log("%s: %s placement refused by the engine budget gate -- "
                "hit round skipped, row degrades to n/a (capacity). "
                "gate said: %s" % (step["cell"], layer,
                                   str(exc).replace("\n", " ")[:200]))
            prog.done(True)
            log(prog.line())
            continue
        if step["kind"] == "run" and step["scenario"] == "place-host":
            ach = _place_achieved(step["label"])
            if ach == "squeezed":
                host_squeezed.add((step["cell"], step["repeat"]))
            elif ach:
                log("%s r%d place-host achieved=%s -- place-storage will run "
                    "the full squeeze path" % (step["cell"], step["repeat"],
                                               ach))
        # self-heal a contaminated cold baseline (see PURGE_GRACE_S comment)
        if step["kind"] == "run" and step["scenario"] == "miss" \
                and not m["tier_ok"]:
            for attempt in range(1, MISS_RETRIES + 1):
                m["expected_tier"] = None    # superseded, evidence-only
                cells[step["cell"]]["measurements"].append(m)
                log("%s miss contaminated (tier=%s); re-purge, wait %ds "
                    "(retry %d/%d)" % (step["cell"],
                                       ",".join(m["tiers"]) or "-",
                                       RETRY_EXTRA_WAIT_S, attempt,
                                       MISS_RETRIES))
                time.sleep(RETRY_EXTRA_WAIT_S)
                measure_step({"kind": "control", "scenario": "drop",
                              "repeat": step["repeat"],
                              "cell": step["cell"],
                              "args": ["control", "drop_cache",
                                       "--include-storage",
                                       "--endpoint", args.endpoint]})
                time.sleep(PURGE_GRACE_S)
                retry = dict(step)
                retry["label"] = step["label"] + "-retry%d" % attempt
                retry["args"] = [a.replace(step["label"], retry["label"])
                                 for a in step["args"]]
                m = measure_step(retry)
                if m["tier_ok"]:
                    break
        cells[step["cell"]]["measurements"].append(m)
        if step["kind"] == "run" and step["scenario"].startswith("place-"):
            log("placed %s; measuring the hit round next"
                % step["scenario"][len("place-"):])
        elif step["kind"] == "run" and m["scenario"] in MEASURED:
            log("%s r%d %-7s ttft=%sms pre=%s/s dec=%s/s tier=%s%s"
                % (m["cell"], m["repeat"], m["scenario"],
                   _f(m["ttft_mean_ms"]),
                   _f0(m["prefill_tokens_per_s"]),
                   _f0(m["decode_tokens_per_s"]),
                   ",".join(m["tiers"]) or "-",
                   "" if m["tier_ok"] else " ⚠"))
        prog.done(step["kind"] == "run")
        if step["kind"] == "run":
            log(prog.line())

    log("ladder finished: %d/%d steps · %d/%d rounds · total elapsed %s"
        % (prog.steps_done, prog.total_steps, prog.rounds_done,
           prog.total_rounds, _fmt_dur(prog.elapsed())))

    for cell in cells:
        cells[cell]["aggregate"] = aggregate(cells[cell]["measurements"])
        cells[cell]["benefits"] = benefits(cells[cell]["aggregate"])

    md = render_markdown(stamp, args, cells, order)
    n_charts = write_charts(stamp, args, cells, order)
    if n_charts:
        log("charts: %d svg -> runs/charts/%s/" % (n_charts, stamp))
    out_md = RUNS / ("e2e-cache-benefit-%s.md" % stamp)
    out_json = RUNS / ("e2e-cache-benefit-%s.json" % stamp)
    out_md.write_text(md)
    out_json.write_text(json.dumps({
        "schema": "kvpress.e2e.cache-benefit/4", "stamp": stamp,
        "config": str(args.config), "endpoint": args.endpoint,
        "mode": args.mode,
        "detection": getattr(args, "detection", None),
        "scenarios": {k: {"label": SCENARIO_TABLE[k][0],
                          "prompt_tokens": SCENARIO_TABLE[k][1],
                          "decode_tokens": SCENARIO_TABLE[k][2]}
                      for k in args.scenario_ids},
        "specs": {"%d-%d" % (l, d): {"label": spec_label(l, d),
                                     "prompt_tokens": l, "decode_tokens": d}
                  for (l, d) in sorted(
                      getattr(args, "spec_labels", {}) or {})},
        "tier_threshold": {"chunked_prefill_size": args.tier_threshold,
                           "page_size": args.tier_page},
        "prompt_tokens": args.prompt_list,
        "concurrency": args.concurrency_list,
        "decode_tokens": args.decode_list,
        "repeats": args.repeats, "layers": args.layers,
        "cells": {c: {"aggregate": cells[c]["aggregate"],
                      "benefits": cells[c]["benefits"],
                      "scenario": cells[c].get("scenario"),
                      "structural_tiers": cells[c].get("structural") or [],
                      "capacity_blocked":
                          cells[c].get("capacity_blocked") or [],
                      "storage_shortcut_repeats":
                          cells[c].get("storage_shortcut") or [],
                      "measurements": [m for m in cells[c]["measurements"]
                                       if m["scenario"] != "drop"]}
                  for c in cells},
    }, ensure_ascii=False, indent=2, default=str))

    out_html = emit_html(stamp, args, md, out_md, out_json,
                         out_html_name(out_md))
    index_path = emit_index(RUNS, out_md, out_json)
    port = serve_report(RUNS, out_html.name, args.serve_port,
                        enabled=not args.no_serve)

    print(md)
    log("report: %s" % out_md)
    log("data:   %s" % out_json)
    log("html:   %s" % out_html)
    log("index:  %s  (报告中心：最近一次 + 历史列表)" % index_path)
    if port:
        host = lan_ips()[0] if lan_ips() else "127.0.0.1"
        log("open:   http://%s:%d/       (报告中心：最近一次 + 历史)"
            % (host, port))
        log("        http://%s:%d/%s  (本次运行独立页)"
            % (host, port, out_html.name))

    failed = [m for cell in cells for m in cells[cell]["measurements"]
              if m["expected_tier"] and not m["tier_ok"]]
    if failed and args.strict:
        _die("attribution gate failed for: %s"
             % ", ".join("%s/%s(r%d)=%s"
                         % (m["cell"], m["scenario"], m["repeat"],
                            ",".join(m["tiers"])) for m in failed), code=3)
    return 0


if __name__ == "__main__":
    sys.exit(main())
