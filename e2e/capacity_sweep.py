#!/usr/bin/env python3
"""e2e capacity sweep — 缓存层级组合能撑住多少并发请求。

问题：HBM 容量有限。当并发请求各自带不同的前缀、工作集超过 HBM 能容纳
的前缀数时，超出的请求在真实部署里「哪儿都没有副本」，只能整段重算；
于是每请求平均 TTFT 陡升、端到端时间变长、decode 速度被拖慢。再往下加
一层 host（L2）、再加一层 storage（L3），能多撑的并发就更多。

怎么「模拟」三种部署（黑盒、只有一个引擎实例，不重启它）：

  用「预热多少个不同前缀」来表达每种部署的可服务上限 K：
    hbm : K = HBM 容量 ÷ 每请求 KV
    l2  : K = (HBM + L2 池)  ÷ 每请求 KV
    l3  : K = 不限（storage 视作足够大；可用 --warm-cap 封顶）
  每格流程：冷重置 → 预热前 K 个前缀（分块 run）→ 并发 C 发同一批行。
  第 i 个请求用数据集第 i 行（tokspress --dataset-offset 0 --num-requests C
  ⇒ 每请求一行），所以：
    i < K  → 命中缓存的请求（HBM / L2 / L3，由逐请求 tier 归属给出）
    i >= K → 从未被发送过的行 ⇒ 任何层级都没有副本 ⇒ 真重算
  这正是真实部署在同一并发下的样子：能装下的前缀命中，装不下的重算。
  三种部署的差别就落在「K 多大」上，其余全部相同、可比。

为什么这样不会有「误命中」：
  - 每格开始前 control drop_cache --include-storage 清空 HBM+L2+L3，
    并留 settle/grace 让异步清空落地；
  - 测量轮的命中来自本轮之前那次预热，逐请求 attributions[].tier 是服务端
    自报的证据（不是标签推断）；
  - 若某请求命中的层比该档「允许的层」更深（例如 hbm 档却报 host），说明
    预热数超过了容量推算，报告标 ⚠ 并以 --strict 退出 3。

Default coverage: coding scenario, concurrency 1/2/4/8/16/32/64, three
profiles.  Report is a separate artefact from e2e/cache_benefit.py:
runs/e2e-capacity-<stamp>.{md,html,json} + runs/charts-capacity/<stamp>/,
with its own centre page runs/capacity-index.html.

Usage:
  ./e2e/capacity_sweep.py --config experiments/ttft-benefit-ai4090.toml
  ./e2e/capacity_sweep.py --config ... --dry-plan          # 离线看计划
  ./e2e/capacity_sweep.py --render-only runs/e2e-capacity-<stamp>.json
"""
import argparse
import importlib.util
import json
import math
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent


def _load_core():
    """Import the sibling report script for its shared primitives (SVG chart
    builders, markdown→HTML shell, Progress, scenario table, paths).

    Same file-path import the test-suite uses; the module has no import-time
    side effects beyond defining those helpers.
    """
    path = HERE / "cache_benefit.py"
    spec = importlib.util.spec_from_file_location("cache_benefit", path)
    if spec is None or spec.loader is None:      # pragma: no cover
        raise SystemExit("cannot load %s" % path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cb = _load_core()
_rs_spec = importlib.util.spec_from_file_location(
    "report_series", HERE / "report_series.py")
rs = importlib.util.module_from_spec(_rs_spec)
_rs_spec.loader.exec_module(rs)          # sibling, shared report-series bits
RUNS = cb.RUNS
KVPRESS = cb.KVPRESS

SCHEMA = "kvpress.e2e.capacity-sweep/1"

DEFAULT_CONCURRENCY = [1, 2, 4, 8, 16, 32, 64]
DEFAULT_SCENARIO = "coding"

# profile -> (label, tiers it may legitimately hit, tiers whose tokens count
# toward its warm budget).  storage is unbounded by default: an L3 copy is
# addressable for as long as the backend keeps it, so l3 is capped only by
# --warm-cap / the concurrency itself.
PROFILES: Dict[str, Dict[str, Any]] = {
    "hbm": {"label": "仅 HBM", "tiers": ("device",),
            "budget": ("device",), "color": "#c9543f"},
    "l2": {"label": "HBM + L2", "tiers": ("device", "host"),
           "budget": ("device", "host"), "color": "#2f6feb"},
    "l3": {"label": "HBM + L2 + L3", "tiers": ("device", "host", "storage"),
           "budget": ("device", "host", "storage"), "color": "#2da44e"},
}
PROFILE_ORDER = ("hbm", "l2", "l3")
IDEAL_LABEL = "理想（全命中）"
IDEAL_COLOR = "#9aa4b2"

# chart palette: add the profile labels next to the tier colours the shared
# chart builders already know (they fall back to grey for unknown names).
cb.CHART_COLORS.update({PROFILES[p]["label"]: PROFILES[p]["color"]
                        for p in PROFILE_ORDER})
cb.CHART_COLORS[IDEAL_LABEL] = IDEAL_COLOR

TIER_PREFIX = ("sglang:", "vllm:")
LAYER_ORDER = ("device", "host", "storage")


# --------------------------------------------------------------- utilities --
def log(msg: str) -> None:
    print(msg, flush=True)


def _die(msg: str, code: int = 2):
    print(msg, file=sys.stderr)
    raise SystemExit(code)


def _num(value: Any) -> Optional[float]:
    """Numeric metric value; labelled metric families collapse to their sum
    (single-series gauges are plain numbers, multi-label ones are dicts)."""
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value)
    if isinstance(value, dict):
        vals = [_num(v) for v in value.values()]
        vals = [v for v in vals if v is not None]
        return sum(vals) if vals else None
    return None


def _metric(metrics: Dict[str, Any], name: str) -> Optional[float]:
    for prefix in TIER_PREFIX + ("",):
        v = _num(metrics.get(prefix + name))
        if v is not None:
            return v
    return None


def _median(vals: Sequence[float]) -> Optional[float]:
    vals = sorted(v for v in vals if isinstance(v, (int, float)))
    if not vals:
        return None
    mid = len(vals) // 2
    return float(vals[mid]) if len(vals) % 2 else \
        (vals[mid - 1] + vals[mid]) / 2.0


def _mean(vals: Sequence[Optional[float]]) -> Optional[float]:
    vals = [v for v in vals if isinstance(v, (int, float))]
    return sum(vals) / len(vals) if vals else None


def _f1(v: Optional[float]) -> str:
    return "—" if v is None else "%.1f" % v


def _pct(num: Optional[float], den: Optional[float]) -> str:
    if not num or not den:
        return "—"
    return "%.0f%%" % (100.0 * num / den)


# ------------------------------------------------------------- capacities --
def probe_capacities(endpoint: str, *, offline: bool = False,
                     cache_from: Optional[Path] = None
                     ) -> Tuple[Dict[str, Any], str]:
    """(tokens per tier + source, engine name).  One read-only detect when
    online; offline reads the newest cached detect in runs/."""
    doc: Dict[str, Any] = {}
    if offline:
        want = (endpoint or "").rstrip("/")
        for jp in sorted(RUNS.glob("*.analysis.json"), reverse=True):
            try:
                det = (json.loads(jp.read_text(encoding="utf-8"))
                       .get("detection") or {})
            except Exception:                        # noqa: BLE001
                continue
            if (det.get("server_info") or det.get("metrics")) is None:
                continue
            if not det.get("server_info") and not det.get("metrics"):
                continue
            same = (det.get("endpoint") or "").rstrip("/") == want
            if doc and not same:
                continue
            doc, cache_from = det, jp
            if same:
                break
        source = "cached detect (%s)" % (cache_from.name if cache_from
                                         else "none found")
    else:
        started = time.time()
        proc = subprocess.run([str(KVPRESS), "detect", "--endpoint", endpoint,
                               "--json"], capture_output=True, text=True,
                              timeout=90)
        if proc.returncode != 0:
            _die("detect failed (rc=%d)\n%s"
                 % (proc.returncode, proc.stderr[-800:]))
        doc = json.loads(proc.stdout)
        del started
        source = "live detect"

    server_info = doc.get("server_info") or {}
    metrics = doc.get("metrics") or {}
    device = _num(server_info.get("max_total_num_tokens"))
    host = _metric(metrics, "hicache_host_total_tokens")
    storage = _metric(metrics, "hicache_storage_total_tokens")
    caps = {"device_tokens": device, "host_tokens": host,
            "storage_tokens": storage,
            "chunked_prefill_size": _num(server_info.get(
                "chunked_prefill_size")),
            "page_size": _num(server_info.get("page_size")),
            "engine": doc.get("engine"),
            "version": doc.get("version")}
    return caps, source


def degenerate_workloads(caps: Dict[str, Any],
                         workloads: Dict[str, Dict[str, Any]]
                         ) -> List[Tuple[Dict[str, Any], int]]:
    """Workloads whose page-aligned prefix can NEVER match on this engine.

    Measured rule (2026-12-05 probe, 8 points): a hit covers
    ``chunk * (ceil(aligned/chunk) - 1)`` tokens -- the requesting
    request's own last prefill chunk is always recomputed.  So a prefix at
    or below one chunk matches ZERO tokens in EVERY tier, device included
    (2026-12-08 run 102017 confirmed it empirically: prompt 8192 on a
    chunked_prefill_size=8192 engine gave miss x N in all 21 cells, all
    three deployments identical, no knee anywhere).  This is reported and
    annotated in the run and in the report, never blocked: "adding L2 or
    L3 changes nothing here" is itself an answer.
    """
    chunk = caps.get("chunked_prefill_size")
    if not chunk:
        return []                              # engine didn't say: no claim
    page = int(caps.get("page_size") or 1)
    bad = []
    for wl in workloads.values():
        aligned = (int(wl["prompt"]) // page) * page
        if aligned <= int(chunk):
            bad.append((wl, aligned))
    return bad


def warm_target(profile: str, conc: int, caps: Dict[str, Any],
                per_request_tokens: int, safety: float
                ) -> Optional[int]:
    """How many distinct prefixes this profile can be expected to keep warm.
    None = unbounded (profile's budget has no finite tier)."""
    if per_request_tokens <= 0:
        return None
    allowed = PROFILES[profile]["budget"]
    total = 0.0
    for tier in allowed:
        tokens = caps.get("%s_tokens" % tier)
        if tokens is None:
            if tier == "storage":
                return None                       # L3 treated as unbounded
            return None                           # unknown tier: no estimate
        total += float(tokens)
    if total <= 0:
        return None
    return max(1, int(math.floor(safety * total / per_request_tokens)))


def resolve_warm(args, profile: str, conc: int,
                 per_request: int) -> Optional[int]:
    """warm count for one cell: capacity estimate, explicit override, cap.
    per_request is the WORKLOAD's prompt+decode: K = capacity ÷ per-request
    KV, so a manual length changes the budget and must never reuse the
    scenario's pre-computed number."""
    if args.capacity and profile in args.capacity:
        k: Optional[int] = args.capacity[profile]
    else:
        k = warm_target(profile, conc, args.caps, per_request, args.safety)
    if k is None:
        k = conc if args.warm_cap is None else min(conc, args.warm_cap)
    else:
        k = min(k, conc)
    if args.warm_cap is not None:
        k = min(k, args.warm_cap)
    return int(max(0, k))


# ------------------------------------------------------------------- steps --
def cell_name(wl: Dict[str, Any], profile: str, conc: int) -> str:
    """Scenario cells keep the historic '<scen>-<profile>-len..xc..xd..'
    shape; manual cells have no scenario prefix."""
    if wl.get("scenario"):
        return (f"{wl['scenario']}-{profile}-len{wl['prompt']}"
                f"xc{conc}xd{wl['decode']}")
    return (f"{profile}-len{wl['prompt']}xc{conc}xd{wl['decode']}")


def build_steps(args, stamp: str) -> List[Dict[str, Any]]:
    """Flat step list grouped into execution units.  One unit = one repeat
    of one cell: cold reset (control) -> warm chunks -> measured wave.  The
    executor re-runs the whole unit when either phase proves the purge was
    incomplete, and a repeat re-issues the cold reset as well (re-measuring
    a still-warm cell would silently turn cold rows into hits)."""
    steps: List[Dict[str, Any]] = []
    for wid, wl in args.workloads.items():
        prompt, decode = int(wl["prompt"]), int(wl["decode"])
        per_request = prompt + decode
        for profile in args.profiles:
            for conc in args.concurrency:
                cell = cell_name(wl, profile, conc)
                k = resolve_warm(args, profile, conc, per_request)
                tag = "cap-%s-%s-%s" % (stamp, profile, wid)
                for rep in range(max(1, int(args.repeats))):
                    sfx = "" if rep == 0 else "-r%d" % rep
                    steps.append({"kind": "control", "cell": cell,
                                  "label": "%s-c%d%s" % (tag, conc, sfx),
                                  "settle": args.settle, "grace": args.grace,
                                  "rounds": 0})
                    off = 0
                    chunk = max(1, int(args.warm_chunk))
                    while off < k:
                        n = min(chunk, k - off)
                        steps.append({"kind": "warm", "cell": cell,
                                      "label": "%s-c%d-w%d%s"
                                               % (tag, conc, off, sfx),
                                      "offset": off, "n": n, "warm": off,
                                      "rounds": 0})
                        off += n
                    steps.append({"kind": "measure", "cell": cell,
                                  "rep": rep, "workload": wid,
                                  "label": "%s-c%d-meas%s"
                                           % (tag, conc, sfx),
                                  "n": conc, "warm": k, "rounds": 1})
    return steps


# ------------------------------------------------------------------ runner --
def _kvpress_argv(args, extra: Sequence[str]) -> List[str]:
    argv = [str(KVPRESS), "run"]
    if args.config:
        argv += ["--config", str(args.config)]
    if args.endpoint:
        argv += ["--endpoint", args.endpoint]
    for key in ("model", "dataset", "api_key"):
        val = getattr(args, key, None)
        if val:
            argv += ["--" + key.replace("_", "-"), str(val)]
    return argv + list(extra)


def run_step(args, step: Dict[str, Any]) -> Dict[str, Any]:
    """Execute one step; returns parsed measurement for measure steps."""
    kind = step["kind"]
    if kind == "wait":
        log("wait %ss (%s)" % (step["seconds"], step["cell"]))
        time.sleep(float(step["seconds"]))
        return {}

    if kind == "control":
        argv = [str(KVPRESS), "control", "drop_cache",
                "--endpoint", args.endpoint, "--include-storage"]
        log("$ ./kvpress control drop_cache --include-storage")
        started = time.time() - 0.001
        proc = subprocess.run(argv, capture_output=True, text=True)
        for attempt in (1, 2):
            if proc.returncode == 0:
                break
            if "Flush cache failed" not in (proc.stdout + proc.stderr):
                break
            time.sleep(10 * attempt)
            log("flush refused; retry %d/2" % attempt)
            proc = subprocess.run(argv, capture_output=True, text=True)
        if proc.returncode != 0:
            _die("drop_cache failed (rc=%d)\n%s\n%s"
                 % (proc.returncode, proc.stdout[-600:], proc.stderr[-600:]))
        return {"dropped_at": time.time(), "elapsed": time.time() - started}

    _scenario, _profile, length, _conc, decode = parse_cell(step["cell"])
    # warm rounds are prefill-only: the prefix KV is what a later hit reads,
    # and 700 decode tokens per warm request would only add queue time.
    dec = 1 if kind == "warm" else decode
    # NOTE: never pass --capture-raw here.  The tier attribution reads the
    # engine's sglext.cached_tokens_details out of the raw reply extras; an
    # override to "none" makes EVERY attribution "unavailable" and blinds
    # the whole protocol (learned the hard way on run 022223).  The
    # experiment TOML carries capture_raw = "first".
    # --prompt-tokens MUST be passed: the experiment TOML carries its own
    # (51201 on ai4090) and would silently override the scenario length,
    # which would also skew the K = capacity / per-request-token maths.
    extra = ["--label", step["label"],
             "--prompt-tokens", str(length),
             "--dataset-offset", str(step.get("offset", 0)),
             "--num-requests", str(step["n"]),
             "--decode-tokens", str(dec)]
    argv = _kvpress_argv(args, extra)
    log("$ " + " ".join("./kvpress" if a == str(KVPRESS) else a
                        for a in argv))
    started = time.time() - 0.001
    proc = subprocess.run(argv, capture_output=True, text=True)
    if proc.returncode != 0:
        _die("step %s failed (rc=%d)\n%s\n%s"
             % (step["label"], proc.returncode, proc.stdout[-1500:],
                proc.stderr[-1500:]))
    path = cb.latest_analysis(step["label"], started)
    if path is None:
        _die("no analysis JSON for label %s" % step["label"])
    meas = parse_measurement(path, step.get("warm"))
    got = meas.get("prompt_tokens")
    if got is not None and int(got) != int(length):
        _die("引擎实际用了 %s tok 前缀，本次要求 %d：容量折算"
             "（K = 容量 ÷ 每请求 KV）不成立，中止。检查 --config 与 "
             "--prompt-tokens 传递链。" % (got, length), 6)
    return meas


def parse_cell(cell: str) -> Tuple[Optional[str], str, int, int, int]:
    """'coding-hbm-len56000xc8xd700' -> (coding, hbm, 56000, 8, 700).
    Manual (no scenario) cells start with the profile:
    'hbm-len51201xc8xd8' -> (None, hbm, 51201, 8, 8)."""
    m = re.fullmatch(r"(?:([a-z]+)-)?(hbm|l2|l3)-len(\d+)xc(\d+)xd(\d+)",
                     cell)
    if not m:
        return None, "hbm", 0, 0, 0
    scen, profile, length, conc, decode = m.groups()
    return scen, profile, int(length), int(conc), int(decode)


def workload_id(scenario: Optional[str], prompt: int, decode: int) -> str:
    """Stable key for one workload: a scenario name, or a manual length."""
    return scenario or ("len%dxd%d" % (prompt, decode))


def workload_label(scenario: Optional[str], prompt: int, decode: int) -> str:
    if scenario and scenario in cb.SCENARIO_TABLE:
        return cb.SCENARIO_TABLE[scenario][0]
    return "自定义 %d×%d tok" % (prompt, decode)


def parse_measurement(path: Path, warm: Optional[int]) -> Dict[str, Any]:
    """Per-request metrics + tier evidence out of one kvpress analysis.

    ``false_hits`` is the contamination signal: requests at row >= warm
    (never touched after the cold reset) that the server nonetheless
    attributed to a cache tier.  warm rounds pass warm=0 so every hit in
    them counts -- a warm round must recompute by construction, a hit
    there proves a stale replica survived the purge.  attributions are
    built in sample order (analysis.analyze_samples), so index == row.
    """
    doc = json.loads(path.read_text(encoding="utf-8"))
    run = doc.get("run") or {}
    summary = run.get("summary") or {}
    attribs = doc.get("attributions") or []
    samples: List[Dict[str, Any]] = []
    result_path = run.get("result_path")
    if result_path:
        rp = ROOT / result_path if not Path(result_path).is_absolute() \
            else Path(result_path)
        if rp.is_file():
            try:
                samples = (json.loads(rp.read_text(encoding="utf-8"))
                           .get("samples") or [])
            except Exception:                        # noqa: BLE001
                samples = []
    ok_samples = [s for s in samples if s.get("ok")]
    tiers = [a.get("tier") for a in attribs]
    floor = int(warm or 0)
    # device/host/storage are PROVEN copies; miss/unavailable are not hits.
    # "unavailable" (engine gave no cache fields) must never trigger the
    # purge-repair retry storm -- it is tracked as `unproven` instead.
    false_hits = [i for i, t in enumerate(tiers)
                  if i >= floor and t in LAYER_ORDER]
    unproven = sum(1 for t in tiers if t not in LAYER_ORDER + ("miss",))
    hit_tokens = {tier: sum(int(a.get(tier) or 0) for a in attribs)
                  for tier in LAYER_ORDER}
    ttft = summary.get("ttft_ms") or {}
    lat = summary.get("latency_ms") or {}
    tpot = summary.get("tpot_ms") or {}
    prefill_tps = summary.get("prefill_tokens_per_s")
    if prefill_tps is None:
        prefill_tps = summary.get("prompt_tokens_per_s")
    dec_tps = summary.get("completion_tokens_per_s")
    agg = None
    if prefill_tps is not None and dec_tps is not None:
        agg = prefill_tps + dec_tps
    per_req_decode = [s.get("output_tokens_per_s") for s in ok_samples]
    per_req_wall = [s.get("latency_ms") for s in ok_samples]
    per_req_ttft = [s.get("ttft_ms") for s in ok_samples]
    cfg = (run.get("config") or {})
    return {
        "analysis_path": str(path),
        "result_path": result_path,
        "prompt_tokens": cfg.get("prompt_tokens"),
        "requests": len(tiers) or summary.get("requests"),
        "ok": summary.get("ok"),
        "warmed": warm,
        "ttft_mean_ms": ttft.get("mean"),
        "ttft_p50_ms": ttft.get("p50"),
        "ttft_p95_ms": ttft.get("p95"),
        "ttft_max_ms": ttft.get("max"),
        "wall_mean_ms": lat.get("mean"),
        "wall_p50_ms": lat.get("p50"),
        "wall_p95_ms": lat.get("p95"),
        "tpot_mean_ms": tpot.get("mean"),
        "decode_tps_mean": _mean(per_req_decode),
        "decode_tps_wall": dec_tps,
        "prefill_tps_wall": prefill_tps,
        "agg_tps": agg,
        "per_req_wall_mean": _mean(per_req_wall),
        "per_req_ttft_mean": _mean(per_req_ttft),
        "wall_s": summary.get("wall_s"),
        "rps": summary.get("rps"),
        "prompt_tokens_total": summary.get("prompt_tokens_total"),
        "cached_tokens_total": summary.get("cached_tokens_total"),
        "cache_hit_token_rate": summary.get("cache_hit_token_rate"),
        "tiers": tiers,
        "false_hits": false_hits,
        "unproven": unproven,
        "tier_counts": _count(tiers),
        "tier_tokens": hit_tokens,
        "samples": len(samples),
        "warnings": doc.get("warnings") or [],
    }


def _count(tiers: Sequence[Any]) -> Dict[str, int]:
    out: Dict[str, int] = {}
    for t in tiers:
        key = str(t) if t else "unknown"
        out[key] = out.get(key, 0) + 1
    return out


def _sorted_tiers(counts: Dict[str, int]) -> List[Tuple[str, int]]:
    order = {t: i for i, t in enumerate(LAYER_ORDER + ("miss", "unknown"))}
    return sorted(counts.items(), key=lambda kv: (order.get(kv[0], 99),
                                                  kv[0]))


def _hits(measure: Dict[str, Any], profile: str) -> int:
    allowed = PROFILES[profile]["tiers"]
    return sum(int(measure.get("tier_counts", {}).get(t, 0))
               for t in allowed)


def _beyond(measure: Dict[str, Any], profile: str) -> int:
    """Requests served from a tier deeper than the profile allows (a false
    hit: the warm count overshot what this tier set can really hold)."""
    ceiling = max(LAYER_ORDER.index(t) for t in PROFILES[profile]["tiers"])
    n = 0
    for tier in measure.get("tier_counts", {}):
        if tier in LAYER_ORDER and LAYER_ORDER.index(tier) > ceiling:
            n += int(measure["tier_counts"][tier])
    return n


# ------------------------------------------------------------- aggregation --
def summarise_cell(cell: str, profile: str, scenario: Optional[str],
                   conc: int, warm: Optional[int],
                   runs: List[Dict[str, Any]], measure: Dict[str, Any],
                   workload: Optional[str] = None) -> Dict[str, Any]:
    hits = _hits(measure, profile)
    beyond = _beyond(measure, profile)
    contam = sum(1 for m in runs if m.get("false_hits")) \
        + (1 if measure.get("false_hits") else 0)
    unproven = int(measure.get("unproven") or 0) \
        + sum(int(m.get("unproven") or 0) for m in runs)
    return {
        "cell": cell,
        "scenario": scenario,
        "workload": workload or workload_id(scenario,
                                            int(measure.get("prompt_tokens")
                                                or 0), 0),
        "profile": profile,
        "conc": conc,
        "warm_target": warm,
        "warm_runs": runs,
        "measure": measure,
        "hits": hits,
        "nohit": max(0, int(measure.get("requests") or 0) - hits),
        "beyond": beyond,
        "false_hits": list(measure.get("false_hits") or []),
        "contaminated": contam,
        "unproven": unproven,
        "all_served": hits >= int(measure.get("requests") or 0) > 0,
    }


def render_markdown(args, stamp: str, cells: List[Dict[str, Any]],
                    charts: Dict[str, str]) -> str:
    A = _append
    lines: List[str] = []
    multi = len(args.workloads) > 1
    wlist = "、".join(
        "%s（前缀 %d + decode %d ⇒ 每请求 KV %d tok）"
        % (w["label"], w["prompt"], w["decode"], w["prompt"] + w["decode"])
        for w in args.workloads.values())
    A(lines, "# 容量阶梯：缓存层级组合 × 并发 —— 每请求指标怎么塌")
    A(lines, "")
    A(lines, "- 目标：同一份工作集（每请求一个**不同**前缀）在并发 "
      "%s 下，%s（共 %d 种部署）各能撑住多少并发；越界之后每请求平均 "
      "TTFT / decode 速度 / 端到端时间怎么变。"
      % ("/".join(str(c) for c in args.concurrency),
         "、".join("**%s**" % PROFILES[p]["label"] for p in args.profiles),
         len(args.profiles)))
    A(lines, "- 工作负载（%s）：%s" % ("场景模式" if args.mode == "scenario"
                                    else "手动模式", wlist))
    A(lines, "- 端点：%s · 引擎：%s %s · 配置：`%s`"
      % (args.endpoint, args.caps.get("engine") or "-",
         args.caps.get("version") or "", args.config or "-"))
    A(lines, "- 容量来源：%s" % args.capacity_source)
    A(lines, "")

    # ---- 0. verdict + capacity derivation --------------------------------
    A(lines, "## 0. 速览：每一档能撑住多少并发")
    A(lines, "")
    head = "| 工作负载 | 部署 | 预热上限 K | 可全服务的并发 | 最大命中/请求 |" \
        " 最大并发格 TTFT | 端到端 |" if multi else \
        "| 部署 | 预热上限 K | 可全服务的并发 | 最大命中/请求 | " \
        "最大并发格 TTFT | 端到端 |"
    A(lines, head)
    A(lines, "|---" * (7 if multi else 6) + "|")
    for wid, wl in args.workloads.items():
        pr = wl["prompt"] + wl["decode"]
        for profile in args.profiles:
            k = _profile_k(args, profile, max(args.concurrency), pr)
            ktxt = "不限" if k is None else str(k)
            if k is not None and k >= max(args.concurrency):
                ktxt = "%d（≥ 最大并发 %d，全覆盖）" % (k, max(args.concurrency))
            top = _find_any(cells, wid, profile)
            full = _full_served_upto(cells, wid, profile, args.concurrency)
            hits = top["hits"] if top else None
            reqs = top["measure"].get("requests") if top else None
            row = ([wl["label"]] if multi else []) + [
                PROFILES[profile]["label"], ktxt,
                ("≤ %d" % full) if full else "—",
                "%d/%s" % (hits, reqs) if top else "—",
                cb._fmt_s(top["measure"].get("ttft_mean_ms")) if top else "—",
                cb._fmt_s(top["measure"].get("wall_mean_ms")) if top else "—"]
            A(lines, "| %s |" % " | ".join(row))
    A(lines, "")
    verdict = _verdict(cells, args)
    if verdict:
        for v in verdict:
            A(lines, v)
            A(lines, "")
    A(lines, "**容量推算依据**")
    A(lines, "")
    wlist2 = list(args.workloads.values())
    A(lines, "| 累计层级 | 可用 token | %s | 来源 |"
      % " | ".join("折算前缀数（%s）" % w["label"] for w in wlist2))
    A(lines, "|" + "---|" * (len(wlist2) + 3))
    dev = args.caps.get("device_tokens")
    host = args.caps.get("host_tokens")
    sto = args.caps.get("storage_tokens")
    cum = 0.0
    rows = [("device (HBM)", dev, "`/server_info.max_total_num_tokens`"),
            ("+ host (L2)", host, "`/metrics sglang:hicache_host_total_tokens`"),
            ("+ storage (L3)", sto, "后端不上报总量（Mooncake 视作足够大）")]
    for label, tok, src in rows:
        if tok is not None:
            cum += float(tok)
            ttxt = _thousands(cum)
            ks = [str(max(0, int(math.floor(args.safety * cum
                                           / (w["prompt"] + w["decode"])))))
                  for w in wlist2]
        else:
            ttxt = ("%s（累计）" % _thousands(cum)) if label.startswith("+") \
                else "—"
            ks = ["不限"] * len(wlist2)
        A(lines, "| %s | %s | %s | %s |" % (label, ttxt, " | ".join(ks), src))
    A(lines, "")
    A(lines, "安全系数 %.2f（留出引擎自身开销与在飞 KV 的余量）。K 是**预热"
      "目标**；实测命中数见 §4，越界即标 ⚠。" % args.safety)
    A(lines, "")
    unm = getattr(args, "unmatchable", None) or {}
    unm = {w: a for w, a in unm.items() if w in args.workloads}
    if unm:
        A(lines, "**注意（不可命中负载）**：%s 的前缀在本引擎上不超出一个 "
          "prefill chunk，读侧匹配覆盖 `chunk × (⌈对齐长度/chunk⌉ − 1)` 恒为 "
          "0 ⇒ **三层皆不可命中**，所以三档部署的曲线必然重合、看不到拐点。"
          "这不是故障也不是拒跑，而是该负载的真实结论：这里只剩重算基线，"
          "层级差异要等前缀超过 `chunked_prefill_size` 才显现。"
          % "、".join("%s（对齐 %d）" % (args.workloads[w]["label"], a)
                      for w, a in unm.items()))
        A(lines, "")

    # ---- 1..3 per-request metrics ----------------------------------------
    _metric_block(lines, args, cells, charts, stamp,
                  key="ttft_mean_ms", chart="ttft-vs-conc.svg",
                  chart_alt="图：每请求平均 TTFT 随并发（对数轴，各档部署）",
                  title="1. 一、TTFT 随并发",
                  fmt=cb._fmt_s,
                  note="TTFT = 首 token 时延（`ttft_ms.mean`，逐请求平均）。"
                       "超出 K 的请求没有副本可读，只能整段重算 ⇒ 曲线陡升。")
    _metric_block(lines, args, cells, charts, stamp,
                  key="decode_tps_mean", chart="decode-tps-vs-conc.svg",
                  chart_alt="图：每请求 decode 速度随并发（completion tok/s）",
                  title="2. 二、decode 速度随并发",
                  fmt=cb._fmt_i,
                  note="decode 速度 = 每请求 `output_tokens_per_s` 的平均"
                       "（= 1000 ÷ TPOT）。并发越高、批内 decode 越挤，速度"
                       "下降与缓存层级无关；重算把队列拖长会进一步压低它。")
    _metric_block(lines, args, cells, charts, stamp,
                  key="wall_mean_ms", chart="wall-vs-conc.svg",
                  chart_alt="图：每请求端到端完成时间随并发（对数轴）",
                  title="3. 三、端到端完成时间随并发",
                  fmt=cb._fmt_s,
                  note="端到端 = `latency_ms.mean`（发送 → 流结束，含 prefill "
                       "+ decode）。命中与否的差别在这里最直观。")

    # ---- 4. throughput / servable concurrency -----------------------------
    A(lines, "## 4. 四、可服务并发与吞吐")
    A(lines, "")
    for chart, alt in (("hits-vs-conc.svg",
                        "图：命中缓存的请求数随并发（与理想全命中对比）"),
                       ("agg-tps-vs-conc.svg",
                        "图：整请求吞吐随并发（prompt+completion tok/s，"
                        "wall 口径）")):
        rp = "charts-capacity/%s/%s" % (stamp, chart)
        if rp in charts:
            A(lines, "![%s](%s)" % (alt, rp))
            A(lines, "")
    for wid, wl in args.workloads.items():
        if multi:
            A(lines, "#### %s" % wl["label"])
            A(lines, "")
        A(lines, "| 并发 | %s |"
          % " | ".join("%s 命中 | 整请求 tok/s" % PROFILES[pp]["label"]
                       for pp in args.profiles))
        A(lines, "|---" + "|---" * (2 * len(args.profiles)) + "|")
        for conc in args.concurrency:
            row = [str(conc)]
            for profile in args.profiles:
                cell = _find(cells, wid, profile, conc)
                if not cell:
                    row += ["—", "—"]
                    continue
                m = cell["measure"]
                row.append("%d/%d%s" % (cell["hits"],
                                        m.get("requests") or 0,
                                        " ⚠" if cell["beyond"] else ""))
                row.append(cb._fmt_i(m.get("agg_tps")))
            A(lines, "| %s |" % " | ".join(row))
        A(lines, "")
    A(lines, "「命中」= 逐请求 tier 归属落在该档允许层内的请求数。**⚠ 的两种"
      "含义**：(a) 越界命中——hbm 档却报 host 等，说明预热数超出容量推算；"
      "(b) 假命中——第 K 行之后本应无副本的请求报了命中（或预热轮命中），"
      "说明冷重置不彻底，自愈重试后仍污染。两类都会使该格指标偏乐观，"
      "详见 §6 的 false_hits。")
    A(lines, "")

    # ---- 5. method --------------------------------------------------------
    A(lines, "## 5. 五、方法与口径")
    A(lines, "")
    A(lines, "- 不可命中不是错误：前缀（页对齐后）不超过 "
      "`chunked_prefill_size` 时读侧匹配覆盖恒为 0，三档部署曲线重合；脚本"
      "照常跑完并在 §0 标注，因为「加 L2/L3 也一样」本身就是答案。")
    A(lines, "- 覆盖模式：**%s**。%s"
      % ("场景模式（`--scenario`）" if args.mode == "scenario"
         else "手动模式（`--prompt-tokens` / `--decode-tokens`；与 --scenario "
              "互斥，长度自带，K 按各自长度分别折算）",
         "场景自带上下文与 decode 长度。" if args.mode == "scenario"
         else "每个长度组合是独立的工作负载，各自一份 K 与一组曲线。"))
    A(lines, "- 每格流程：`drop_cache --include-storage` 清空三层 → grace "
      "%ss → 预热前 K 个前缀（每块 ≤%d 行，**prefill-only**："
      "`--decode-tokens 1`，命中只依赖前缀 KV）→ 并发 C 测量轮。"
      % (args.grace, args.warm_chunk))
    A(lines, "- 冷重置自愈：L3 清空是异步的且有竞态（实测 purge 返回 200 后 "
      "仍可能 <30s 复活键）。协议内置两处**不可能命中**的信号：预热轮的每一行"
      "都是 purge 后首碰（理应全 miss）、测量轮的第 K 行之后从未被发送过"
      "（理应全 miss）。任何一处报了命中 ⇒ purge 不完整：等 30s 让在飞备份"
      "落地 → 再 purge → 再等 grace → 整格重跑（上限 2 次）；仍污染则该格"
      "带 false_hits 证据进报告并标 ⚠。")
    A(lines, "- 工作集：测量轮用 `--dataset-offset 0 --num-requests C`，"
      "**第 i 个请求用数据集第 i 行**，因此是 C 个不同前缀，不是同一前缀"
      "发 C 次——只有这样才能撑出容量压力。")
    A(lines, "- 每请求命中层由服务端自报证据判定（`attributions[].tier`，"
      "sglext 计数），不是标签推断；`miss` = 无可读副本、整段重算。"
      "归属证据来自原始响应 extras，**实验 TOML 必须配 "
      "`capture_raw = first`**——脚本刻意不覆盖该键；若引擎未回传缓存字段，tier 记 "
      "`unavailable`：不算命中、也不触发 purge 自愈重试（那是未知的证据，"
      "不是污染的证据），报告以 ◌ 标注。")
    A(lines, "- 模拟的真实含义：真实部署里「装不下的前缀」本来就没有任何副本，"
      "只能重算。本测试里第 K 行之后的行从未被发送过，同样三层皆无副本 ⇒ "
      "重算代价与真实部署一致。三档部署的差别只体现在 K 上。")
    A(lines, "- **仅 HBM 档的口径下限**：本引擎底下真实存在 L2/L3，高并发"
      "测量波把 HBM 灌满时会把预热前缀**挤到 host**（真实 HBM-only 部署里"
      "它们会直接消失、必须重算）。这类「比该档更深的命中」由越界门禁标 ⚠，"
      "所以仅 HBM 档在高并发处的数字是**偏乐观**的估计，读曲线时以此为方向。")
    A(lines, "- 指标：TTFT / TPOT / latency 取 `summary.*.mean`（逐请求平均，"
      "不是总时延）；decode 速度取逐请求 `output_tokens_per_s` 的均值；"
      "整请求 tok/s = prompt+completion ÷ wall（服务端实测）。")
    A(lines, "- 图表：`runs/charts-capacity/%s/*.svg` 由本报告数据确定性生成"
      "（纯 SVG，暗色自适应）；每工作负载一个分面，分面内各档部署各一条线。"
      % stamp)
    A(lines, "- 数据文件：同戳 `.json`（结构化全量）与逐轮 `kvpress-*.analysis.json`"
      "（逐请求明细 + tier 证据）。")
    A(lines, "")

    # ---- 6. evidence ------------------------------------------------------
    A(lines, "## 6. 六、证据链（每格测量轮）")
    A(lines, "")
    A(lines, "| %s部署 | 并发 | K(预热) | 命中/请求 | TTFT ms | TTFT p95 | "
      "decode tok/s | 端到端 ms | tier 归属 | 文件 |"
      % ("工作负载 | " if multi else ""))
    A(lines, "|---" * (11 if multi else 10) + "|")
    for cell in sorted(cells, key=lambda c: (c.get("workload") or "",
                                             c["profile"], c["conc"])):
        A(lines, "| %s%s%s | %d | %s | %d/%d | %s | %s | %s | %s | %s "
              "| `%s` |"
          % ("%s | " % args.workloads[cell["workload"]]["label"] if multi
             else "",
             PROFILES[cell["profile"]]["label"],
             " ⚠" if cell["beyond"] or cell.get("false_hits") else "",
             cell["conc"],
             "—" if cell["warm_target"] is None else cell["warm_target"],
             cell["hits"], cell["measure"].get("requests") or 0,
             _f1(cell["measure"].get("ttft_mean_ms")),
             _f1(cell["measure"].get("ttft_p95_ms")),
             _f1(cell["measure"].get("decode_tps_mean")),
             _f1(cell["measure"].get("wall_mean_ms")),
             ",".join("%s×%d" % (k, v) for k, v in
                      _sorted_tiers(cell["measure"].get("tier_counts") or {}))
             or "-",
             Path(cell["measure"]["analysis_path"]).name))
    A(lines, "")
    unknown = [c for c in cells if c.get("unproven")]
    if unknown:
        A(lines, "◌ **无法证明归属**：%s —— 引擎未回传缓存字段"
          "（`capture_raw` 必须为 first，见 §5）；这些格的命中数只计"
          "**已证明**的副本，unavailable 请求按未命中处理，指标偏保守。"
          % "、".join("%s/c%d（%d 请求）" % (PROFILES[c["profile"]]["label"],
                                            c["conc"], c["unproven"])
                      for c in unknown))
        A(lines, "")
    bad = [c for c in cells if c["beyond"]]
    if bad:
        A(lines, "⚠ **越界命中**：%s —— 相应格的 K 超过该档真实容量，"
          "指标偏乐观，勿直接引用（--strict 下脚本退出 3）。"
          % "、".join("%s/c%d" % (PROFILES[c["profile"]]["label"], c["conc"])
                      for c in bad))
        A(lines, "")
    dirty = [c for c in cells if c.get("false_hits")]
    if dirty:
        A(lines, "⚠ **假命中（冷重置不彻底）**：%s —— 第 K 行之后仍出现"
          "命中，自愈重试后依旧；这些格的重算占比被低估，勿直接引用。"
          % "、".join("%s/c%d（行 %s）" % (PROFILES[c["profile"]]["label"],
                                          c["conc"],
                                          ",".join(map(str,
                                                      c["false_hits"][:4])))
                      for c in dirty))
        A(lines, "")
    return "\n".join(lines)


def _append(buf: List[str], text: str) -> None:
    buf.append(text)


def _thousands(v: Optional[float]) -> str:
    if v is None:
        return "—"
    return "{:,}".format(int(v))


def _k_int(tokens: Optional[float], per_req: int, safety: float) -> str:
    if tokens is None or per_req <= 0:
        return "—"
    return "%d" % max(0, int(math.floor(safety * tokens / per_req)))


def _profile_k(args, profile: str, conc: int,
               per_request: Optional[int] = None) -> Optional[int]:
    if args.capacity and profile in args.capacity:
        return args.capacity[profile]
    if per_request is None:
        per_request = args.per_request_tokens
    return warm_target(profile, conc, args.caps, per_request, args.safety)


def _wl(args, wid: str) -> Dict[str, Any]:
    return (getattr(args, "workloads", None) or {}).get(wid) or {}


def _wl_pr(args, wid: str) -> int:
    wl = _wl(args, wid)
    pr = int(wl.get("prompt") or 0) + int(wl.get("decode") or 0)
    return pr or int(args.per_request_tokens or 0)


def _find(cells, workload: Optional[str], profile: str,
          conc: int) -> Optional[Dict[str, Any]]:
    for cell in cells:
        if cell["profile"] != profile or cell["conc"] != conc:
            continue
        if workload is None or cell.get("workload") == workload:
            return cell
    return None


def _metric_block(lines: List[str], args, cells, charts: Dict[str, str],
                  stamp: str, *, key: str, chart: str, chart_alt: str,
                  title: str, fmt, note: str) -> None:
    A = _append
    A(lines, "## %s" % title)
    A(lines, "")
    rp = "charts-capacity/%s/%s" % (stamp, chart)
    if rp in charts:
        A(lines, "![%s](%s)" % (chart_alt, rp))
        A(lines, "")
    else:
        A(lines, "（本指标无图：数据不足。）")
        A(lines, "")
    multi = len(args.workloads) > 1
    for wid, wl in args.workloads.items():
        if multi:
            A(lines, "#### %s" % wl["label"])
            A(lines, "")
        A(lines, "| 并发 | %s |"
          % " | ".join("%s（命中/请求）" % PROFILES[pp]["label"]
                       for pp in args.profiles))
        A(lines, "|---" + "|---" * len(args.profiles) + "|")
        for conc in args.concurrency:
            row = [str(conc)]
            for profile in args.profiles:
                cell = _find(cells, wid, profile, conc)
                if not cell:
                    row.append("—")
                    continue
                m = cell["measure"]
                val = m.get(key)
                shown = "—" if val is None else fmt(val)
                row.append("%s（%d/%d%s）"
                           % (shown, cell["hits"], m.get("requests") or 0,
                              " ⚠" if cell["beyond"] else ""))
            A(lines, "| %s |" % " | ".join(row))
        A(lines, "")
    A(lines, note)
    A(lines, "")


def _find_any(cells, workload: Optional[str],
              profile: str) -> Optional[Dict[str, Any]]:
    got = [c for c in cells if c["profile"] == profile
           and (workload is None or c.get("workload") == workload)]
    return max(got, key=lambda c: c["conc"]) if got else None


def _full_served_upto(cells, workload: Optional[str], profile: str,
                      concs: Sequence[int]) -> Optional[int]:
    """Largest concurrency whose wave was entirely cache-served."""
    best = None
    for conc in sorted(concs):
        cell = _find(cells, workload, profile, conc)
        if cell and cell.get("all_served"):
            best = conc
        elif cell:
            break
    return best


def _verdict(cells, args) -> List[str]:
    """One-sentence reading per workload, derived from the cells."""
    out: List[str] = []
    multi = len(args.workloads) > 1
    for wid, wl in args.workloads.items():
        parts = []
        for profile in args.profiles:
            cell = _find_any(cells, wid, profile)
            if not cell:
                continue
            full = _full_served_upto(cells, wid, profile, args.concurrency)
            top = _find(cells, wid, profile, max(args.concurrency))
            if full and full >= max(args.concurrency):
                parts.append("**%s** 在全部并发下都命中（c%d 仍有 %d/%d）"
                             % (PROFILES[profile]["label"],
                                max(args.concurrency), cell["hits"],
                                cell["measure"].get("requests") or 0))
            elif full:
                tail = ""
                if top and not top.get("all_served"):
                    tail = "；c%d 时只命中 %d/%d，平均 TTFT %s" % (
                        max(args.concurrency), top["hits"],
                        top["measure"].get("requests") or 0,
                        cb._fmt_s(top["measure"].get("ttft_mean_ms")))
                parts.append("**%s** 可全服务到 c%d%s"
                             % (PROFILES[profile]["label"], full, tail))
            else:
                parts.append("**%s** 没有任何并发档全部命中"
                             % PROFILES[profile]["label"])
        if parts:
            out.append(("结论（%s）：" % wl["label"] if multi else "结论：")
                       + "；".join(parts) + "。")
    return out


# ------------------------------------------------------------------ charts --
def _series_for(cells, args, key: str, wid: str,
                concs: Sequence[int]) -> List[Tuple[str, List]]:
    out = []
    for profile in args.profiles:
        vals = []
        for conc in concs:
            cell = _find(cells, wid, profile, conc)
            vals.append(None if not cell else cell["measure"].get(key))
        out.append((PROFILES[profile]["label"], vals))
    return out


def _hits_series(cells, args, wid: str,
                 concs: Sequence[int]) -> List[Tuple[str, List]]:
    sers = []
    for profile in args.profiles:
        vals = []
        for conc in concs:
            cell = _find(cells, wid, profile, conc)
            vals.append(None if not cell else cell["hits"])
        sers.append((PROFILES[profile]["label"], vals))
    sers.append((IDEAL_LABEL, [float(c) for c in concs]))
    return sers


CHART_SPECS = (
    ("ttft_mean_ms", "ttft-vs-conc.svg", True, cb._fmt_s,
     "每请求平均 TTFT 随并发（对数轴）"),
    ("decode_tps_mean", "decode-tps-vs-conc.svg", False, cb._fmt_i,
     "每请求 decode 速度随并发（completion tok/s）"),
    ("wall_mean_ms", "wall-vs-conc.svg", True, cb._fmt_s,
     "每请求端到端完成时间随并发（对数轴）"),
    ("agg_tps", "agg-tps-vs-conc.svg", False, cb._fmt_i,
     "整请求吞吐随并发（prompt+completion tok/s，wall 口径）"))


def write_charts(args, stamp: str, cells: List[Dict[str, Any]]
                 ) -> Dict[str, str]:
    """One SVG per metric; every workload becomes a facet (panel) inside
    it.  (Facets used to be written one-per-call into the same filename,
    so a multi-scenario run silently kept only the last scenario's chart.)
    """
    panels: Dict[str, List[Tuple[str, List, List[Tuple[str, List]]]]] = {}
    hits_panels = []
    for wid, wl in args.workloads.items():
        concs = [c for c in args.concurrency
                 if _find(cells, wid, args.profiles[0], c)]
        if not concs:
            continue
        for key, fname, ylog, _fmt, _ttl in CHART_SPECS:
            panels.setdefault(fname, []).append(
                (wl["label"], concs, _series_for(cells, args, key, wid, concs)))
        hits_panels.append(
            (wl["label"], concs, _hits_series(cells, args, wid, concs)))
    out: Dict[str, str] = {}
    for key, fname, ylog, fmt, ttl in CHART_SPECS:
        if panels.get(fname):
            svg = cb.svg_panel_lines(panels[fname], ylog, fmt, ttl)
            if svg:
                out[fname] = svg
    if hits_panels:
        svg = cb.svg_panel_lines(
            hits_panels, False,
            lambda v: "—" if v is None else "%d" % round(v),
            "命中缓存的请求数随并发（与理想全命中对比）")
        if svg:
            out["hits-vs-conc.svg"] = svg
    if not out:
        return {}
    base = RUNS / "charts-capacity" / stamp
    base.mkdir(parents=True, exist_ok=True)
    written = {}
    for name, svg in out.items():
        (base / name).write_text(svg, encoding="utf-8")
        written["charts-capacity/%s/%s" % (stamp, name)] = svg
    return written


# ------------------------------------------------------------------- report --
def emit_html(stamp: str, md: str, out_md: Path,
              out_json: Path) -> Path:
    banner = (
        '<div class="banner">'
        '<a href="%s" download>下载 Markdown 报告</a>'
        '<a href="%s" download>下载 JSON 数据</a>'
        '<a href="./capacity-index.html">容量报表中心</a>'
        '</div>'
        '<div class="meta">本页由 <code>http.server</code> 从 '
        '<code>runs/</code> 提供服务 · 生成于 %s</div>'
        % (out_md.name, out_json.name,
           time.strftime("%Y-%m-%d %H:%M:%S")))
    body = cb._inline_chart_imgs(cb.md_to_html(md), stamp)
    doc = ("<!DOCTYPE html><html lang=zh><head><meta charset=utf-8>"
           "<meta name=viewport content='width=device-width,initial-scale=1'>"
           "<title>e2e capacity sweep — %s</title><style>%s</style></head>"
           "<body>%s\n%s\n%s\n</body></html>"
           % (stamp, cb.HTML_CSS, rs.switcher_bar("capacity"), banner, body))
    path = out_md.with_suffix(".html")
    path.write_text(doc, encoding="utf-8")
    return path


def write_index(stamp: str) -> Path:
    """runs/capacity-index.html -- this series' centre (switcher bar, latest
    sweep inlined, full history table), plus a refresh of the portal at
    runs/index.html that lists every e2e report series."""
    centre = rs.write_center(
        RUNS, css=cb.HTML_CSS, title="e2e 容量阶梯 · 报告中心",
        heading="e2e 容量阶梯 · 报告中心",
        intro="层级组合 × 并发：每请求 TTFT / decode 速度 / 端到端时间随"
              "并发的塌方曲线（并列系列：缓存收益阶梯）",
        active="capacity", current_stamp=stamp,
        inline=lambda html_body: cb._inline_chart_imgs(html_body, stamp))
    rs.portal(RUNS, cb.HTML_CSS)
    return centre


def write_bundle(args, stamp: str, cells: List[Dict[str, Any]]) -> Path:
    charts = write_charts(args, stamp, cells)
    md = render_markdown(args, stamp, cells, charts)
    payload = {
        "schema": SCHEMA,
        "version": "1.0",
        "stamp": stamp,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": str(args.config) if args.config else None,
        "endpoint": args.endpoint,
        "engine": args.caps.get("engine"),
        "mode": args.mode,
        "workloads": {wid: dict(wl) for wid, wl in args.workloads.items()},
        "concurrency": list(args.concurrency),
        "profiles": list(args.profiles),
        "capacities": args.caps,
        "capacity_source": args.capacity_source,
        "per_request_tokens": args.per_request_tokens,
        "safety": args.safety,
        "settle": args.settle,
        "grace": args.grace,
        "warm_chunk": args.warm_chunk,
        "warm_cap": args.warm_cap,
        "capacity_override": args.capacity,
        "unmatchable": dict(getattr(args, "unmatchable", None) or {}),
        "charts": list(charts),
        "cells": {c["cell"]: c for c in cells},
    }
    out_json = RUNS / ("e2e-capacity-%s.json" % stamp)
    out_json.write_text(json.dumps(payload, ensure_ascii=False, indent=2)
                        + "\n", encoding="utf-8")
    out_md = RUNS / ("e2e-capacity-%s.md" % stamp)
    out_md.write_text(md, encoding="utf-8")
    emit_html(stamp, md, out_md, out_json)
    index = write_index(stamp)
    log("[capacity] report : %s" % out_md.with_suffix(".html"))
    log("[capacity] data   : %s" % out_json)
    log("[capacity] centre : %s" % index)
    log("[capacity] portal : %s" % (RUNS / rs.HOME_FILE))
    return out_json


# ----------------------------------------------------------------- render --
class _Args:
    pass


def _args_from_doc(doc: Dict[str, Any]) -> Any:
    """Rebuild the render-time argument namespace from a saved JSON so a
    past run re-renders without any engine traffic.  Reads the `workloads`
    block; older JSONs (pre manual-mode) only carry `scenarios`, which is a
    subset of the same idea, so it is upgraded in place."""
    a = _Args()
    a.config = doc.get("config")
    a.endpoint = doc.get("endpoint") or "-"
    a.caps = doc.get("capacities") or {}
    a.capacity_source = doc.get("capacity_source") or "saved run"
    a.concurrency = doc.get("concurrency") or DEFAULT_CONCURRENCY
    a.profiles = doc.get("profiles") or list(PROFILE_ORDER)
    wls = doc.get("workloads")
    if not wls:                                   # legacy scenario-only JSON
        wls = {}
        for wid, v in (doc.get("scenarios") or {}).items():
            v = v or {}
            pr, dec = int(v.get("prompt") or 0), int(v.get("decode") or 0)
            wls[wid] = {"id": wid, "scenario": wid, "label":
                        v.get("label") or wid, "prompt": pr, "decode": dec}
    a.workloads = wls
    a.mode = doc.get("mode") or "scenario"
    first = next(iter(wls.values()), {"prompt": 0, "decode": 0})
    a.scenario_prompt = int(first.get("prompt") or 0)
    a.scenario_decode = int(first.get("decode") or 0)
    a.per_request_tokens = int(doc.get("per_request_tokens")
                               or (a.scenario_prompt + a.scenario_decode))
    a.safety = float(doc.get("safety") or 0.9)
    a.settle = doc.get("settle") or 5
    a.grace = doc.get("grace") or 15
    a.warm_chunk = doc.get("warm_chunk") or 8
    a.warm_cap = doc.get("warm_cap")
    a.capacity = doc.get("capacity_override")
    a.allow_unproven = False
    if not a.caps.get("chunked_prefill_size"):
        # payloads recorded before the geometry was stored: the same detect
        # lives in every per-round analysis file on disk (offline read)
        for c in (doc.get("cells") or {}).values():
            ap = ((c.get("measure") or {}).get("analysis_path") or "")
            if not ap:
                continue
            cand = [Path(ap), ROOT / ap, RUNS / Path(ap).name]
            f = next((x for x in cand if x.is_file()), None)
            if f is None:
                continue
            try:
                si = (json.loads(f.read_text(encoding="utf-8"))
                      .get("detection") or {}).get("server_info") or {}
            except Exception:                        # noqa: BLE001
                continue
            for key in ("chunked_prefill_size", "page_size"):
                if _num(si.get(key)) is not None:
                    a.caps[key] = _num(si.get(key))
            if a.caps.get("chunked_prefill_size"):
                break
    a.unmatchable = doc.get("unmatchable")
    if a.unmatchable is None:
        # runs recorded before the annotation existed: the condition is
        # derivable from the capacities + workload lengths
        a.unmatchable = {w["id"]: aligned for w, aligned
                         in degenerate_workloads(a.caps, a.workloads)}
    return a


def render_only(json_path: Path) -> int:
    if not json_path.is_file():
        _die("render-only: file not found: %s" % json_path)
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    if not str(doc.get("schema", "")).startswith(
            "kvpress.e2e.capacity-sweep/"):
        _die("render-only: %s is not a capacity-sweep JSON" % json_path)
    stamp = doc.get("stamp") or json_path.stem.replace("e2e-capacity-", "")
    args = _args_from_doc(doc)
    cells = list((doc.get("cells") or {}).values())
    if not cells:
        _die("render-only: JSON has no cells")
    for c in cells:
        if not c.get("workload"):
            # pre-workload runs keyed everything on the scenario, and those
            # scenario ids ARE the workload ids resolve_coverage would make
            pr = int(c.get("per_request") or args.per_request_tokens)
            c["workload"] = c.get("scenario") or workload_id(
                None, pr, 0)
        c.setdefault("per_request", args.per_request_tokens)
    charts = write_charts(args, stamp, cells)
    md = render_markdown(args, stamp, cells, charts)
    out_json = json_path
    out_md = json_path.with_suffix(".md")
    out_md.write_text(md, encoding="utf-8")
    emit_html(stamp, md, out_md, out_json)
    write_index(stamp)
    log("[capacity] re-rendered: %s" % out_md)
    log("[capacity] re-rendered: %s" % out_md.with_suffix(".html"))
    return 0


# --------------------------------------------------------------------- main --
def _parse_unit_tokens(raw: str) -> List[Tuple[Optional[str], int, int]]:
    """--scenario accepts two forms, mixable in one comma list:

        coding, agent            predefined scenarios (own lengths)
        56001-700                a custom workload: 56001 prompt tokens,
                                 700 decode tokens (dash-separated)

    Parsing lives in cache_benefit.parse_unit_tokens so both e2e scripts
    accept exactly the same spelling; custom specs come back scenario-less,
    i.e. identical to what --prompt-tokens/--decode-tokens produce, so both
    share cell names, chart facets and the capacity maths (K = capacity ÷
    (prompt + decode)).
    """
    return cb.parse_unit_tokens(raw, DEFAULT_SCENARIO)


def resolve_coverage(args) -> None:
    """Same mental model as cache_benefit.py (#1):

      * nothing given            -> scenario mode, coding (its own lengths)
      * --scenario [...]         -> scenario mode (+ --concurrency as a sweep)
      * --prompt-tokens / --decode-tokens given
                                 -> manual mode: sweep lengths x concurrency
      * --concurrency alone      -> manual mode too (lengths fall back to
                                    51201 x 8, exactly like #1)
      * --scenario AND a length flag -> refused: a scenario carries its own
                                    context + decode length
    """
    scen_given = args.scenario is not None
    len_given = (args.prompt_tokens is not None
                 or args.decode_tokens is not None)
    manual_given = len_given or args.concurrency is not None
    if scen_given and len_given:
        _die("--scenario 与 --prompt-tokens / --decode-tokens 互斥：场景自带"
             "上下文长度与 decode 长度（%s）。--concurrency 可与场景组合。"
             % "，".join("%s=%s/%s" % (k, v[1], v[2])
                         for k, v in cb.SCENARIO_TABLE.items()))
    conc_list = (cb.parse_int_list("concurrency", args.concurrency)
                 if args.concurrency is not None
                 else list(DEFAULT_CONCURRENCY))
    conc_list = sorted({max(1, int(c)) for c in conc_list})
    specs: List[Tuple[Optional[str], int, int]] = []
    if scen_given or not manual_given:
        args.mode = "scenario"
        specs.extend(_parse_unit_tokens(args.scenario))
    else:
        args.mode = "manual"
        prompts = (cb.parse_int_list("prompt-tokens", args.prompt_tokens)
                   if args.prompt_tokens is not None else [51201])
        decodes = (cb.parse_int_list("decode-tokens", args.decode_tokens)
                   if args.decode_tokens is not None else [8])
        prompts = [max(1, int(x)) for x in prompts]
        decodes = [max(1, int(x)) for x in decodes]
        for pr in prompts:
            for dec in decodes:
                specs.append((None, pr, dec))
    args.concurrency = conc_list
    workloads: Dict[str, Dict[str, Any]] = {}
    for scen, pr, dec in specs:
        wid = workload_id(scen, pr, dec)
        workloads[wid] = {"id": wid, "scenario": scen, "label":
                          workload_label(scen, pr, dec), "prompt": pr,
                          "decode": dec}
    args.workloads = workloads
    # the longest workload drives the dry-plan cost and the default K line
    args.per_request_tokens = max(w["prompt"] + w["decode"]
                                  for w in workloads.values())
    first = next(iter(workloads.values()))
    args.scenario_prompt = first["prompt"]
    args.scenario_decode = first["decode"]


def _parse_capacity(raw: Optional[str]) -> Optional[Dict[str, int]]:
    if not raw:
        return None
    out: Dict[str, int] = {}
    for part in str(raw).split(","):
        part = part.strip()
        if not part:
            continue
        if "=" not in part:
            _die("--capacity expects profile=N pairs, got %r" % part)
        key, val = part.split("=", 1)
        key = key.strip()
        if key not in PROFILES:
            _die("--capacity: unknown profile %r" % key)
        try:
            out[key] = int(val)
        except ValueError:
            _die("--capacity: %r is not an integer" % val)
    return out or None


def plan_cost(args, cells: Sequence[Dict[str, Any]]) -> Tuple[int, int]:
    """(预填 token 估算, 测量轮格数) — warm prefills plus the cold tail each
    measured wave has to recompute."""
    tokens = 0
    for cell in cells:
        pr = cell.get("per_request") or args.per_request_tokens
        k = cell["warm_target"]
        warmed = cell["conc"] if k is None else min(k, cell["conc"])
        tokens += warmed * pr
        tokens += max(0, cell["conc"] - warmed) * pr
    return tokens, len(cells)


def _print_dry_plan(args, cells: Sequence[Dict[str, Any]],
                    steps: Sequence[Dict[str, Any]]) -> None:
    log("# dry-plan: %d cells · %d steps · %d measured waves"
        % (len(cells), len(steps), sum(1 for s in steps
                                       if s["kind"] == "measure")))
    log("# endpoint : %s" % (args.endpoint or "-"))
    log("# engine   : %s %s" % (args.caps.get("engine") or "-",
                                args.caps.get("version") or ""))
    log("# capacity : %s" % args.capacity_source)
    for tier in ("device", "host", "storage"):
        tok = args.caps.get("%s_tokens" % tier)
        log("#   %-8s %s tokens" % (tier, "unbounded (backend does not report)"
                                    if tok is None else _thousands(tok)))
    custom = [w for w in args.workloads.values() if not w["scenario"]]
    log("# coverage   : %s" % (
        ("scenario（场景表长度 + %d 条自定义 <prompt>-<decode> 规格）"
         % len(custom)) if (args.mode == "scenario" and custom) else
        "scenario（长度取自场景表）" if args.mode == "scenario" else
        "manual（%s；长度 %s）" % (
            "显式给出长度" if (args.prompt_tokens or args.decode_tokens)
            else "仅给 --concurrency，长度退回默认",
            " ".join(str(w["prompt"]) + "x" + str(w["decode"])
                     for w in args.workloads.values()))))
    top_c = max(args.concurrency)
    for wid, wl in args.workloads.items():
        pr = wl["prompt"] + wl["decode"]
        ks = []
        for profile in args.profiles:
            k = _profile_k(args, profile, top_c, pr)
            ks.append("%s K=%s" % (PROFILES[profile]["label"],
                                   "unbounded" if k is None else k))
        log("#   %-22s prompt %-6d decode %-5d KV %-6d | %s"
            % (wl["label"], wl["prompt"], wl["decode"], pr, " · ".join(ks)))
    for cell in cells:
        log("#   %-40s warm=%-3s conc=%d"
            % (cell["cell"], cell["warm_target"], cell["conc"]))
    tokens, waves = plan_cost(args, cells)
    est = tokens / 6000.0 + waves * 20.0
    log("# rough cost: ≈ %s prefill tokens + %d measured waves "
        "≈ %.0f min at 6k tok/s (scales with --concurrency / --warm-cap)"
        % (_thousands(tokens), waves, est / 60.0))


def serve_report(stamp: str, args) -> Optional[int]:
    """Same detached http.server as the cache-benefit series: its probe
    page answers from the shared runs/ root, so an already-running report
    server is reused and both centres come up on one port."""
    return cb.serve_report(RUNS, "e2e-capacity-%s.html" % stamp,
                           args.serve_port, not args.no_serve)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(
        description="e2e capacity sweep: how many concurrent requests each "
                    "cache-tier set can serve before per-request metrics "
                    "collapse (separate report from e2e/cache_benefit.py)")
    ap.add_argument("--config", type=Path, default=None,
                    help="experiment TOML (same file `kvpress run` takes)")
    ap.add_argument("--endpoint", default=None,
                    help="override endpoint (otherwise from --config)")
    ap.add_argument("--model", default=None)
    ap.add_argument("--dataset", default=None)
    ap.add_argument("--api-key", dest="api_key", default=None)
    ap.add_argument("--scenario", default=None, metavar="LIST",
                    help="comma list of coding,agent,chat,math,doc,sci, "
                         "'all', or custom specs written <prompt>-<decode> "
                         "such as 56001-700 (default %s); named scenarios "
                         "carry their own lengths, custom specs carry the "
                         "lengths you give.  Mutually exclusive with "
                         "--prompt-tokens / --decode-tokens (same rule as "
                         "cache_benefit.py); giving either length flag "
                         "switches to manual mode, where a length not given "
                         "falls back to 51201 x 8" % DEFAULT_SCENARIO)
    ap.add_argument("--prompt-tokens", default=None, metavar="LIST",
                    help="manual mode: comma-separated prefix lengths to "
                         "sweep (default 51201); K is re-derived per length")
    ap.add_argument("--decode-tokens", default=None, metavar="LIST",
                    help="manual mode: comma-separated decode lengths to "
                         "sweep (default 8)")
    ap.add_argument("--concurrency", default=None, metavar="LIST",
                    help="comma list of concurrent requests (default %s)"
                         % ",".join(str(c) for c in DEFAULT_CONCURRENCY))
    ap.add_argument("--profiles", default=",".join(PROFILE_ORDER),
                    help="comma subset of hbm,l2,l3 (default all three)")
    ap.add_argument("--capacity", default=None, metavar="hbm=N,l2=N,l3=N",
                    help="override the warm-prefix budget per profile "
                         "(default: derived from engine capacity)")
    ap.add_argument("--safety", type=float, default=0.9,
                    help="capacity derating factor (default 0.9)")
    ap.add_argument("--warm-chunk", type=int, default=8,
                    help="warm at most N prefixes per kvpress run (default 8)")
    ap.add_argument("--warm-cap", type=int, default=None,
                    help="hard cap on warmed prefixes (bounds runtime for the "
                         "unbounded L3 profile)")
    ap.add_argument("--settle", type=int, default=5,
                    help="seconds to wait before the cold reset (default 5)")
    ap.add_argument("--grace", type=int, default=30,
                    help="seconds to wait after the cold reset (default 30;"
                         " the 12-04 probe found <30s is not reliably cold)")
    ap.add_argument("--repeats", type=int, default=1,
                    help="measured waves per cell; median across repeats "
                         "(default 1)")
    ap.add_argument("--strict", action="store_true",
                    help="exit 3 when a cell hit a tier deeper than its "
                         "profile allows")
    ap.add_argument("--allow-unproven", action="store_true",
                    help="do not abort when a warm round comes back entirely"
                         " 'unavailable' (engine gave no cache fields: the "
                         "sweep would have no hit evidence at all)")
    ap.add_argument("--no-serve", action="store_true",
                    help="skip starting/reusing the report server (by "
                         "default the sweep ends by serving runs/ and "
                         "printing the URLs, like cache_benefit.py)")
    ap.add_argument("--serve-port", type=int, default=cb.REPORT_SERVER_PORT,
                    help="http.server port over runs/ (default %d, shared "
                         "with the cache-benefit series)"
                         % cb.REPORT_SERVER_PORT)
    ap.add_argument("--dry-plan", action="store_true",
                    help="print the plan and stop; no engine traffic")
    ap.add_argument("--render-only", type=Path, default=None, metavar="JSON",
                    help="re-render a saved run's report offline")
    args = ap.parse_args(argv)

    if args.render_only:
        return render_only(args.render_only)

    # config / endpoint / dataset
    if args.config:
        cfg = cb.load_config(args.config)
        target = cfg.get("target") or {}
        run_cfg = cfg.get("run") or {}
        args.endpoint = args.endpoint or target.get("endpoint")
        args.model = args.model or target.get("model")
        args.dataset = args.dataset or run_cfg.get("dataset")
        if args.api_key is None:
            args.api_key = target.get("api_key")
    if not args.endpoint:
        _die("--endpoint (or --config with [target].endpoint) is required")

    args.profiles = [p.strip() for p in str(args.profiles).split(",")
                     if p.strip()]
    for p in args.profiles:
        if p not in PROFILES:
            _die("unknown profile %r (choose from hbm,l2,l3)" % p)
    args.capacity = _parse_capacity(args.capacity)
    resolve_coverage(args)          # scenarios vs manual lengths (see above)

    caps, source = probe_capacities(args.endpoint, offline=args.dry_plan)
    args.caps = caps
    args.capacity_source = source

    # Unmatchable prefixes are a RESULT, not a refusal: on this engine a
    # page-aligned prefix <= chunked_prefill_size matches zero tokens in
    # every tier, so all three deployments necessarily give identical
    # curves.  Say so up front, then keep going.
    bad = degenerate_workloads(args.caps, args.workloads)
    args.unmatchable = {w["id"]: aligned for w, aligned in bad}
    if bad:
        chunk = int(args.caps["chunked_prefill_size"])
        detail = "、".join("%s（对齐后 %d ≤ chunk %d）"
                          % (w["label"], aligned, chunk)
                          for w, aligned in bad)
        log("NOTE: 这些负载在本引擎任何层都不可能命中：%s" % detail)
        log("      命中覆盖 = chunk × (⌈对齐长度/chunk⌉ − 1)，一个 chunk 以内"
            "恒为 0 ⇒ 三档部署必然相同、看不到拐点。继续跑，这就是该负载的"
            "结论（纯重算基线）；想看拐点用 ≥ 2×chunk（%d）的前缀。"
            % (2 * chunk))

    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    steps = build_steps(args, stamp)
    # one probe cell per (workload, profile, concurrency)
    cells = [{"cell": s["cell"],
              "workload": s.get("workload"),
              "scenario": parse_cell(s["cell"])[0],
              "profile": parse_cell(s["cell"])[1],
              "conc": parse_cell(s["cell"])[3],
              "per_request": _wl_pr(args, s.get("workload")),
              "warm_target": s.get("warm")}
             for s in steps if s["kind"] == "measure"]

    if args.dry_plan:
        if args.caps.get("device_tokens") is None and args.capacity is None:
            log("# WARNING: no cached detect found -- capacities unknown; "
                "warm counts below assume every profile can hold all "
                "concurrency.  Pass --capacity hbm=N,l2=N,l3=N (or run a "
                "real sweep once) for exact numbers.")
        _print_dry_plan(args, cells, steps)
        return 0

    log("plan: %d cells · %d steps · %d measured waves across %d profile(s) "
        "-- every measured wave prints a progress line"
        % (len(cells), len(steps),
           sum(1 for s in steps if s["kind"] == "measure"),
           len(args.profiles)))
    # steps = every planned action (cold reset + warm chunks + waves);
    # rounds = the subset that actually sends requests (warm chunks count:
    # they are real prefills, not bookkeeping).  Measured waves are counted
    # separately below -- conflating them made the line read "rounds 21/21"
    # while only a third of the plan had run.
    prog = cb.Progress(len(steps),
                       sum(1 for x in steps if x["kind"] in ("warm",
                                                             "measure")))
    state = {"waves": 0,
             "waves_total": sum(1 for x in steps if x["kind"] == "measure")}

    def _pline() -> str:
        return "%s · 测量波 %d/%d" % (prog.line(), state["waves"],
                                     state["waves_total"])

    def _account_retry(unit: Dict[str, Any]) -> None:
        """A re-run unit executes steps the plan never counted: grow every
        total so the ledger stays honest instead of showing 6/3 steps or
        waves 22/21."""
        prog.total_steps += 1 + len(unit["warms"]) + 1
        prog.total_rounds += len(unit["warms"]) + 1
        state["waves_total"] += 1
    per_cell: Dict[str, Dict[str, Any]] = {}
    cell_order: List[str] = []

    def _bucket(cell: str) -> Dict[str, Any]:
        if cell not in per_cell:
            scen, profile, _l, conc, _d = parse_cell(cell)
            per_cell[cell] = {"scenario": scen, "profile": profile,
                              "conc": conc, "warm": None,
                              "workload": None, "warm_runs": [],
                              "measures": []}
            cell_order.append(cell)
        return per_cell[cell]

    MAX_ATTEMPTS = 3            # 1 planned try + 2 purge-repair retries

    def _repair_wait(unit: Dict[str, Any]) -> None:
        """Self-heal a false-hit unit: the L3 purge is async and can lose
        races (12-04 lesson: keys resurrect <30s after a purge 200, or when
        a previous wave's backup lands after remove_all).  Let in-flight
        backups settle, purge again, wait the grace out, re-run the unit."""
        log("  false hits: waiting 30s for in-flight backups to settle")
        time.sleep(30)
        run_step(args, unit["control"])
        prog.done(False)
        log("  grace %ss before retry" % unit["control"]["grace"])
        time.sleep(float(unit["control"]["grace"]))

    def _execute_unit(unit: Dict[str, Any]) -> Optional[Dict[str, Any]]:
        """Cold reset -> warm chunks -> measure.  A hit where a hit is
        impossible (warm round, or measured row >= warm) means the cache
        was not actually cold: redo the whole unit.  Returns the measure."""
        bucket = _bucket(unit["cell"])
        measure = None
        for attempt in range(MAX_ATTEMPTS):
            if attempt:
                _account_retry(unit)
                _repair_wait(unit)
            else:
                run_step(args, unit["control"])
                log("  grace %ss" % unit["control"]["grace"])
                time.sleep(float(unit["control"]["grace"]))
                prog.done(False)          # the planned control step
            warm_ok = True
            measure = None
            for ws in unit["warms"]:
                meas = run_step(args, ws)
                prog.done(True)
                bucket["warm_runs"].append({
                    "n": ws["n"], "offset": ws["offset"],
                    "ttft_mean_ms": meas.get("ttft_mean_ms"),
                    "requests": meas.get("requests"),
                    "tier_counts": meas.get("tier_counts"),
                    "false_hits": meas.get("false_hits"),
                    "analysis_path": meas.get("analysis_path"),
                })
                log(_pline())
                if (meas.get("requests") and not args.allow_unproven
                        and int(meas.get("unproven") or 0)
                        == int(meas["requests"])):
                    _die(
                        "预热门（冷重置后首碰）全部归属 unavailable —— 引擎"
                        "没有回传缓存字段，整场测试的命中证据都会失明。\n"
                        "检查：① 实验 TOML 的 [run] capture_raw 必须是 "
                        "\"first\"（本脚本刻意不覆盖它，传 --capture-raw none "
                        "是致命的）；② 引擎侧需暴露 cached_tokens_details。\n"
                        "第 1 格就停，是为了不再白烧两小时。确认无误后重跑；"
                        "确实要忽略此门禁则加 --allow-unproven。\n"
                        "context: %s" % ws["label"], 4)
                if meas.get("false_hits"):
                    log("  warm chunk %s reported %d hit(s) after a cold "
                        "reset (rows %s)" % (ws["label"],
                                             len(meas["false_hits"]),
                                             meas["false_hits"][:8]))
                    warm_ok = False
                    break
            if not warm_ok:
                if attempt + 1 < MAX_ATTEMPTS:
                    continue
                log("  warm phase still contaminated after %d tries; "
                    "results for %s carry the false_hits evidence"
                    % (MAX_ATTEMPTS, unit["cell"]))
                return None
            meas = run_step(args, unit["measure"])
            prog.done(True)
            state["waves"] += 1          # executed waves: a discarded retry
            log(_pline())                # still consumed engine time
            measure = meas
            if meas.get("false_hits"):
                log("  cold rows %s hit a cache tier in %s"
                    % (meas["false_hits"][:8], unit["cell"]))
                if attempt + 1 < MAX_ATTEMPTS:
                    continue
                log("  still contaminated after %d tries; %s is marked"
                    % (MAX_ATTEMPTS, unit["cell"]))
            bucket["contaminated_attempts"] = attempt
            bucket["measures"].append(meas)
            return measure
        return measure

    i = 0
    while i < len(steps):
        step = steps[i]
        if step["kind"] != "control":
            prog.done(step["kind"] == "measure")
            i += 1
            continue
        unit = {"cell": step["cell"], "control": step, "warms": [],
                "measure": None}
        j = i + 1
        while j < len(steps) and steps[j]["kind"] != "control":
            if steps[j]["kind"] == "warm":
                unit["warms"].append(steps[j])
            else:
                unit["measure"] = steps[j]
            j += 1
        if unit["measure"] is not None:
            bucket = _bucket(unit["cell"])
            bucket["warm"] = unit["measure"].get("warm")
            bucket["workload"] = unit["measure"].get("workload")
            _execute_unit(unit)
        i = j

    ordered = []
    for cell in cell_order:
        bucket = per_cell[cell]
        if not bucket["measures"]:
            continue
        merged = _merge_repeats(bucket["measures"])
        ordered.append(summarise_cell(cell, bucket["profile"],
                                      bucket["scenario"], bucket["conc"],
                                      bucket["warm"], bucket["warm_runs"],
                                      merged, workload=bucket["workload"]))
    if not ordered:
        _die("没有任何测量波完成（0 格）：中止，不产出空报告。\n"
             "线索见上方日志（预热门归属/门禁/引擎拒绝）。数据文件仍在 "
             "runs/kvpress-cap-%s-*.analysis.json。" % stamp, 5)
    out_json = write_bundle(args, stamp, ordered)
    serve_report(stamp, args)
    log("capacity sweep finished: %d cells · elapsed %s"
        % (len(ordered), cb._fmt_dur(prog.elapsed())))
    bad = [c for c in ordered if c["beyond"] or c.get("false_hits")]
    if args.strict and bad:
        log("STRICT: %d cell(s) breached the protocol (deeper-tier hits "
            "or false hits on cold rows): %s"
            % (len(bad), "、".join(c["cell"] for c in bad)))
        return 3
    return 0


def _merge_repeats(measurements: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Median across repeats for the scalar metrics; last tier evidence."""
    if len(measurements) == 1:
        return measurements[0]
    keys = ("ttft_mean_ms", "ttft_p50_ms", "ttft_p95_ms", "wall_mean_ms",
            "wall_p95_ms", "tpot_mean_ms", "decode_tps_mean", "agg_tps",
            "prefill_tps_wall", "decode_tps_wall", "cache_hit_token_rate")
    out = dict(measurements[-1])
    for key in keys:
        vals = [m.get(key) for m in measurements
                if isinstance(m.get(key), (int, float))]
        if vals:
            out[key] = _median(vals)
    out["repeats"] = len(measurements)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
