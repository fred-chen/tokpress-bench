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
runs/e2e-capacity-<stamp>[-<run-label>].{md,html,json} and
runs/charts-capacity/<stamp>/,
with its own centre page runs/capacity-index.html.

Usage:
  ./e2e/capacity_sweep.py --config experiments/ttft-benefit-ai4090.toml
  ./e2e/capacity_sweep.py --config ... --plan          # 离线看计划
  ./e2e/capacity_sweep.py --render-only runs/e2e-capacity-<stamp>.json
"""
import argparse
import importlib.util
import json
import math
import re
import os
import subprocess
import sys
import tempfile
import time
from collections import OrderedDict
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
_vw_spec = importlib.util.spec_from_file_location(
    "report_viewer", HERE / "viewer.py")
vw = importlib.util.module_from_spec(_vw_spec)
_vw_spec.loader.exec_module(vw)          # sibling: data/presentation split
RUNS = cb.RUNS
KVPRESS = cb.KVPRESS
_DETECT_DOC: Dict[str, Any] = {}

SCHEMA = "kvpress.e2e.capacity-sweep/1"

# Default sweep: low-end-dense fixed ladder -- fine at the bottom where the
# ratio gaps are largest, 4-step through the knee region these engines
# actually show (HBM ~4-5 rows, HBM+L2 ~14 rows for the coding workload),
# straight over the saturation plateau.  --concurrency overrides verbatim.
DEFAULT_CONCURRENCY = [1, 2, 4, 8, 12, 16, 20, 24, 28, 32]
DEFAULT_SCENARIO = "coding"

# profile -> (label, tiers it may legitimately hit, tiers whose tokens count
# toward its warm budget).  storage is unbounded by default: an L3 copy is
# addressable for as long as the backend keeps it, so l3 is capped only by
# --warm-cap / the concurrency itself.
PROFILES: Dict[str, Dict[str, Any]] = {
    # HBM is always there, so every deployment is "HBM plus these tiers".
    "device": {"label": "仅 HBM（device）", "tiers": ("device",),
               "budget": ("device",), "color": "#c9543f",
               "missing": ("host", "storage")},
    "device+host": {"label": "HBM + L2（device+host）",
                    "tiers": ("device", "host"),
                    "budget": ("device", "host"), "color": "#2f6feb",
                    "missing": ("storage",)},
    # Not measurable on a host-enabled engine: the engine has no run-time way
    # to make the L2 tier invisible (flush takes device AND host together;
    # `evict_host()` exists in the tree cache but is not exposed as a route),
    # so warmed rows spilled into host would be served from host and the wave
    # would measure device+host, not device+storage.  Refused rather than
    # quietly reporting a modelled stand-in.
    "device+storage": {"label": "HBM + L3（device+storage）",
                       "tiers": ("device", "storage"),
                       "budget": ("device", "storage"), "color": "#2da44e",
                       "missing": ("host",),
                       "unavailable": "需要运行时把 KV 挤进 storage 后单独丢弃 host 层缓存的能力："
                                      "引擎只有 device+host 一起清的 /flush_cache，"
                                      "没有只清 host 的路由（tree_cache.evict_host 未被暴露）。"
                                      "要做这条线请重启引擎时关掉 host 层（不开 hierarchical cache "
                                      "或 host 仅作搬运），然后跑默认直跑模式，在浏览器页多选对比。"},
    "device+host+storage": {"label": "HBM + L2 + L3（全开）",
                            "tiers": ("device", "host", "storage"),
                            "budget": ("device", "host", "storage"),
                            "color": "#57606a", "missing": ()},
    # Full-recompute baseline: the wave runs on an EMPTY cache with no warmup,
    # so every prompt token is computed again.  It is not a tier the engine
    # has -- it is the zero line that the tier ladder is measured against
    # (`tiers: ()` = no cache hit is legitimate, so any hit here is
    # contamination from an incomplete reset, not a saving).
    "nocache": {"label": "无 KV 缓存（全重算基准）", "tiers": (),
                "budget": (), "color": "#1f2328", "missing": ()},
    # default mode (no --tiers): no capacity emulation at all, one curve
    # engine is currently configured as.  Every tier counts as a hit, so the
    # run makes no claim about WHICH level served it -- it only reports what
    # the engine said, which is exactly what a manual A/B of engine settings
    # needs.  Not in PROFILE_ORDER, so ordinary sweeps never pick it up.
    # flat mode is a single deployment measured as-is; it has no name to show,
    # so its label is empty and every table/chart drops the deployment column
    # (a report that repeats "当前部署（未分层）" 20 times says nothing).
    "live": {"label": "",
             "tiers": ("device", "host", "storage"),
             "budget": ("device", "host", "storage"), "color": "#8250df"},
}
DEFAULT_SAFETY = 0.9
DEFAULT_WARM_CHUNK = 8
# the ladder, named after the engine's own tiers (device = HBM only,
# host = +L2, storage = +L3): --tiers device,host,storage
PROFILE_ORDER = ("device", "device+host", "device+storage",
                 "device+host+storage", "nocache")
# what the run-time isolation of each line can and cannot guarantee, in one
# sentence each -- printed in §8 so a reader knows what "device+host" means
# physically here
# the lines a sweep can run today (device+storage needs a host-tier drop the
# engine does not expose); used by the report, the docs and the test fixtures
# the cache-tier ladder (opt-in via --tiers).  `nocache` is deliberately NOT
# here: it is the full-recompute reference line, only run when named, and
# nothing else (fixtures, docs, the "which lines can I run" hint) should pick
# it up by accident.
AVAILABLE_PROFILES = [x for x in PROFILE_ORDER
                      if not PROFILES[x].get("unavailable")
                      and x != "nocache"]
# everything --tiers accepts today, for the error hint
ISOLATION_NOTE = {
    "nocache": "链开头 flush device+host 并清空 L3，然后**不预热**直接跑该轮："
               "这一波每个 token 都现算，是「完全没有 KV 缓存」的基准线。"
               "任何命中都说明重置没做干净，按越界计入。",
    "device": "链开头 flush device+host 并清空 L3，然后只预热 HBM 装得下的 K 行；"
              "但 L2 无法在运行时摘除，波内被挤进 host 的行仍会被 host 兜住，"
              "这些行由 §9 的「越界」逐格计入。",
    "device+host": "链开头 flush + 清空 L3；越界（storage 代劳）行数逐格计入。",
    "device+host+storage": "引擎原样，无需隔离；这是所有线的上界参照。",
}
# older payloads and hand-written command lines used hbm/dev/l2/l3, and the
# bare tier names host/storage; both spellings resolve to a deployment
PROFILE_ALIASES = {
    "device": "device", "dev": "device", "hbm": "device",
    "host": "device+host", "l2": "device+host", "device+host": "device+host",
    "storage": "device+storage", "l3": "device+host+storage",
    "device+storage": "device+storage",
    "all": "device+host+storage", "full": "device+host+storage",
    "nocache": "nocache", "no-cache": "nocache", "none": "nocache",
    "recompute": "nocache",
    "device+host+storage": "device+host+storage",
}
# cell names / payloads written earlier used bare tier tokens, and there they
# always meant the cumulative ladder
CELL_PROFILE_MAP = dict(PROFILE_ALIASES)
CELL_PROFILE_MAP.update({"storage": "device+host+storage",
                         "l3": "device+host+storage",
                         "all": "device+host+storage"})
IDEAL_LABEL = "理想（全命中）"
IDEAL_COLOR = "#9aa4b2"

# chart palette: add the profile labels next to the tier colours the shared
# chart builders already know (they fall back to grey for unknown names).
cb.CHART_COLORS.update({PROFILES[p]["label"]: PROFILES[p]["color"]
                        for p in PROFILES})   # incl. the derived reference line
# the HBM+L3 line carries a （折算） marker wherever its latencies were
# modelled; keep it coloured like its unmarked twin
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


def _percentile(vals: Sequence[float], pct: float) -> Optional[float]:
    """Nearest-rank percentile, used only for the modelled distribution."""
    vals = sorted(v for v in vals if isinstance(v, (int, float)))
    if not vals:
        return None
    idx = min(len(vals) - 1, max(0, int(math.ceil(pct / 100.0 * len(vals))) - 1))
    return float(vals[idx])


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

    global _DETECT_DOC
    _DETECT_DOC = doc          # the ladder call replays THIS, no second probe
    server_info = doc.get("server_info") or {}
    metrics = doc.get("metrics") or {}
    # kvpress already resolves the tiers (adaptor.cache_tiers): same metric
    # names, plus the semantics of a storage backend that reports no total.
    # Older detects (and the mock) predate the block, so keep the fallback.
    cache = doc.get("cache") or {}

    def _pick(primary, fallback):
        return primary if primary is not None else fallback

    # kvpress already resolves the tiers (Adaptor.cache_tiers): the same metric
    # names, plus the semantics of a storage backend that reports no total.
    # Detections written before that block (and the mock engine) fall back to
    # reading server_info / metrics here.
    device = _pick(_num(cache.get("device_tokens")),
                   _num(server_info.get("max_total_num_tokens")))
    host = _pick(_num(cache.get("host_tokens")),
                 _metric(metrics, "hicache_host_total_tokens"))
    storage = _pick(_num(cache.get("storage_total_tokens")),
                    _metric(metrics, "hicache_storage_total_tokens"))
    # Which tiers this engine actually HAS.  A plain engine (no --enable-
    # hierarchical-cache, no storage backend) reports neither, and there the
    # sweep must neither clear L3 nor offer an L2 line -- on 2026-12-09 a run
    # against an a100 endpoint without L2/L3 died on the L3 clear returning 400.
    if not doc:
        # offline with nothing cached: the engine's layers are UNKNOWN, not
        # "device only".  Absence of evidence must not become evidence of
        # absence -- the validator below refuses lines only on real evidence.
        layers = []
    elif cache.get("layers"):
        layers = list(cache["layers"])
    else:
        layers = ["device"]
        if ((server_info.get("enable_hierarchical_cache")
             and ((server_info.get("hicache_size") or 0) > 0
                  or (server_info.get("hicache_ratio") or 0) > 0))
                or (host or 0) > 0):
            layers.append("host")
        if server_info.get("hicache_storage_backend") or (storage or 0) > 0:
            layers.append("storage")
    caps = {"cache_layers": layers,
            # the report renders this verbatim: engine/version, per-layer
            # capacity, page/chunk, hicache settings
            "detection": doc,
            "device_tokens": device, "host_tokens": host,
            "storage_tokens": storage,
            "chunked_prefill_size": _num(server_info.get(
                "chunked_prefill_size")),
            "page_size": _num(server_info.get("page_size")),
            "engine": doc.get("engine"),
            "version": doc.get("version")}
    return caps, source


def _storage_state(caps: Dict[str, Any]):
    """(attached, backend, reported_total) for the L3 tier.

    A bare "未上报" hides whether the engine has L3 at all: "no storage
    backend attached" and "mooncake attached, backend reports no total"
    used to print identically.  kvpress detect separates the two (backend
    name + "no total reported (bounded by the backend's own config)" vs
    "no storage backend attached"); the plan and the report say the same
    thing.  Reads the detect document when the run carries one (live probe
    or saved payload), else falls back to the tier list caps resolved.
    """
    det = caps.get("detection") or {}
    cache = det.get("cache") or {}
    si = det.get("server_info") or {}
    backend = (cache.get("storage_backend")
               or si.get("hicache_storage_backend") or "")
    layers = ((det.get("capabilities") or {}).get("cache_layers")
              or caps.get("cache_layers") or [])
    tok = _num(cache.get("storage_total_tokens"))
    if tok is None:
        tok = _num(caps.get("storage_tokens"))
    attached = (bool(backend) or cache.get("storage_attached") is True
                or "storage" in layers)
    return attached, backend, tok


def degenerate_workloads(caps: Dict[str, Any],
                         workloads: Dict[str, Dict[str, Any]],
                         replay: bool = False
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
        # what must beat one chunk is the prefix a round can find ALREADY
        # CACHED, i.e. the previous round's whole prompt (M+(K-2)N) -- not the
        # round's own longer prompt, whose fresh tail is prefilled anyway
        aligned = (hit_prefix(wl, replay) // page) * page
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
    if profile == "nocache":
        return 0                    # nothing may be warm: this IS full recompute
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
# --------------------------------- multi-turn conversation model ----------
DEFAULT_TURNS = 2


def turns_of(wl: Dict[str, Any]) -> int:
    """Conversation rounds in one cell.  Rounds 1..K-1 are warming (never
    recorded); round K is the recorded one."""
    # an absent key means the run predates this model, NOT "use today's
    # default": re-rendering an old payload must reproduce the old numbers
    return max(1, int(wl.get("turns") or 1))


def turn_prompt(wl: Dict[str, Any], turn: int) -> int:
    """Prompt length of `turn` (1-based): M + (turn-1)*(N+L).

    Each round after the first grows by the engine's OWN answer (N replayed
    ids, the KV the previous round just wrote) plus L fresh dataset tokens
    (the new user message -- zero for the pure answer-chaining shape).  The
    runner interleaves them in true conversation order: slice(M) + answer +
    new-L + answer + new-L ..., so the recorded request arrives with exactly
    the prefix its earlier rounds built -- the real multi-turn / agent /
    coding shape, no longer an approximation of it.
    """
    n = int(wl["decode"]) + int(wl.get("new_prompt") or 0)
    return int(wl["prompt"]) + (int(turn) - 1) * n


def measured_prompt(wl: Dict[str, Any]) -> int:
    return turn_prompt(wl, turns_of(wl))


def hit_prefix(wl: Dict[str, Any], replay: bool = False) -> int:
    """Longest prefix the recorded turn can find already cached.

    dataset-continuation (tiered mode, legacy flat): the previous turn's
    whole prompt, M+(K-2)N -- its decoded tail is the model's own tokens and
    diverges from the dataset's, so the request cannot match past the slice.

    replay (flat conversation mode): the warm rounds replay the engine's OWN
    answers, so the previous round leaves EXACTLY the recorded round's full
    prompt in the tree: M+(K-1)N.  One full generation deeper, which is what
    makes no-purge chaining sound -- every cell measures a first pass through
    content its own warm wave just wrote.
    """
    k = turns_of(wl)
    if k == 1:
        return int(wl["prompt"])
    return measured_prompt(wl) if replay else turn_prompt(wl, k - 1)


def flat_replay(args) -> bool:
    """Flat conversation mode on replay continuation -- the regime where cells
    may share the cache (see plan_chains).  Tiered mode and dataset-
    continuation flat keep the per-cell cold reset."""
    return (bool(getattr(args, "flat", False))
            and str(getattr(args, "continuation", "dataset")) == "replay")


def row_footprint(wl: Dict[str, Any]) -> int:
    """KV one conversation occupies while the recorded turn runs: its prompt
    plus the N tokens it is generating.  This is what capacity is divided by,
    so a longer conversation means fewer rows fit."""
    return measured_prompt(wl) + int(wl["decode"])


def cell_name(wl: Dict[str, Any], profile: str, conc: int) -> str:
    """Scenario cells keep the historic '<scen>-<profile>-len..xc..xd..'
    shape; manual cells have no scenario prefix."""
    # the turn count is part of the cell's IDENTITY: a 2-turn cell measures a
    # different experiment than a 1-turn cell of the same length, and --resume
    # must never treat one as the other.  Legacy names (and legacy payloads)
    # simply have no suffix, which parses as turns=1.
    tail = "" if turns_of(wl) == 1 else "t%d" % turns_of(wl)
    if wl.get("scenario"):
        return (f"{wl['scenario']}-{profile}-len{wl['prompt']}"
                f"xc{conc}xd{wl['decode']}{tail}")
    return (f"{profile}-len{wl['prompt']}xc{conc}xd{wl['decode']}{tail}")


MAX_ATTEMPTS = 3                # 1 planned try + 2 purge-repair retries,
                                # per chain (module scope: the report quotes it)


def _chunks(low: int, high: int, chunk: int) -> List[Tuple[int, int]]:
    return [(off, min(chunk, high - off)) for off in
            range(low, high, max(1, int(chunk)))]


def plan_chains(args, stamp: str) -> List[Dict[str, Any]]:
    """The execution strategy: chain the cells so already-computed KV is
    reused wherever that is provably clean, instead of purging and
    re-prefilling it once per cell.

    Rows are dataset positions.  Cell (profile, C) needs rows [0, K) resident
    and rows [K, C) never computed, with K = min(capacity rows, C).  A wave at
    concurrency C touches exactly rows [0, C).  Let M = the highest row ever
    touched inside the current chain (since its cold reset).  Then the next
    cell may INHERIT that state iff

        K >= M          -- its cold range [K, C) lies beyond everything ever
                           computed, and its warm range only needs the delta
                           rows [M, K), which are first touches since the
                           purge, so both impossible-hit probes stay valid.

    Otherwise the previous wave polluted exactly the rows this cell needs
    cold, and only a real reset will do.  That is physics, not conservatism:
    it is why cells are visited by ascending concurrency and, within one
    concurrency, by ascending K -- the cell with cold rows must run before a
    sibling that would warm them.

    Cells with an identical (K, C) are the SAME experiment -- the engine has
    no notion of "deployment"; a profile only decides which tiers count as a
    hit and which as beyond -- so one wave measures all of them and the tier
    evidence is attributed per profile afterwards.  Repeats follow the same
    logic: a fully served wave can be re-issued on the spot (same state, so
    it samples wave-to-wave noise), while a wave with cold rows must redo its
    purge + warm first, because its own first run made those rows warm.
    """
    chunk = max(1, int(args.warm_chunk))
    reps = max(1, int(args.repeats))
    chains: List[Dict[str, Any]] = []
    # --resume: cells already measured in the earlier run are carried over,
    # so they must not appear in the plan at all (no purge, no warm, no wave)
    skip = getattr(args, "skip_cells", None) or set()

    for wid, wl in args.workloads.items():
        turns_n = turns_of(wl)
        # capacity is divided by what a conversation ACTUALLY occupies while
        # the recorded round runs (its prompt plus the tokens it is generating)
        per_request = row_footprint(wl)
        # flat mode with a conversation warms exactly the rows it records:
        # C users each send round 1, then the same C are measured on round 2.
        flat_multi = bool(getattr(args, "flat", False)) and turns_n >= 2
        prof_set = getattr(args, "plan_profiles", None) or args.profiles
        grid = getattr(args, "plan_concurrency", None) or args.concurrency
        rep_cell = cell_name(wl, args.profiles[0], max(args.concurrency))
        tag = "cap-%s-%s" % (stamp, wid)
        # (warm rows, concurrency, solo) -- `solo` marks the full-recompute
        # line: it must never share a wave (a shared wave would inherit the
        # other line's warm rows) and never inherit a chain's state either.
        jobs: Dict[Tuple[int, int, str], List[str]] = {}
        for profile in prof_set:
            for conc in grid:
                if (wid, profile, conc) in skip:
                    continue
                # flat mode measures the wave itself: no prefix is warmed,
                # so K=0 and the chain rule gives every cell its own cold
                # reset (nothing may hit -- that is the point of the curve)
                if flat_multi:
                    k = conc
                elif getattr(args, "flat", False):
                    k = 0        # single-shot flat: nothing is warmed, nothing
                                 # may hit -- that is what the curve measures
                else:
                    k = resolve_warm(args, profile, conc, per_request)
                jobs.setdefault((k, conc,
                                 "nocache" if profile == "nocache" else ""),
                                []).append(cell_name(wl, profile, conc))

        def _purge(cid: str, suffix: str = "") -> Dict[str, Any]:
            return {"kind": "control", "action": "drop_cache",
                    "cell": rep_cell, "chain": cid,
                    "label": "%s-%s-purge%s" % (tag, cid, suffix),
                    "settle": args.settle, "grace": args.grace,
                    "rounds": 0}

        def _warm(cid: str, off: int, n: int, k: int,
                  suffix: str = "") -> List[Dict[str, Any]]:
            # "warm": 0 -- EVERY warm row is a first touch since the purge
            # (chain deltas only cover untouched rows), so any hit in a warm
            # round proves the state was not cold.  The old per-cell planner
            # used the chunk offset as the floor, which let a stale replica on
            # a low row slip through chunk 2 and beyond.
            if turns_n == 1:
                return [{"kind": "warm", "cell": rep_cell, "chain": cid,
                         "label": "%s-%s-w%d%s" % (tag, cid, off, suffix),
                         "offset": off, "n": n, "warm": 0, "rounds": 0}]
            # A conversation: rounds 1..K-1 are real turns (each decodes N,
            # because what it produces is what the next turn continues from --
            # here, as the dataset's own continuation, see turn_prompt).  Only
            # round K is recorded.  Every round is a first touch since the
            # purge for these rows, so a hit in any of them still proves the
            # state was not cold: `warm: 0` keeps that gate on all of them.
            return [{"kind": "warm", "cell": rep_cell, "chain": cid,
                     "label": "%s-%s-w%dt%d%s" % (tag, cid, off, t, suffix),
                     "offset": off, "n": n, "rounds": 0,
                     "turn": t, "prompt_tokens": turn_prompt(wl, t),
                     "decode_tokens": int(wl["decode"]),
                     # round 1 is a first touch since the purge: ANY hit there
                     # proves the reset did not happen, so the floor is row 0.
                     # Round t>=2 is a conversation continuation: its own rows
                     # are SUPPOSED to hit the round before them, so the floor
                     # moves to k -- a hit at row >= k (a row this cell never
                     # sent) is still contamination, a hit below it is physics.
                     "warm": 0 if t == 1 else int(k)}
                    for t in range(1, turns_n)]

        def _conv_round_wave(cid: str, conc: int, names: List[str],
                             wl: Dict[str, Any], t: int, turns_n: int,
                             npl: int, inherited: bool) -> Dict[str, Any]:
            """One RECORDED round (2..K): the same C rows, the prefix grown
            by round t-1's answer (+ L fresh tokens); every round but the
            last records its own answer as the next round's material."""
            w = {"step": _wave(cid, conc, conc, names),
                 "k": conc, "c": conc, "cells": list(names),
                 "in_place": True, "redos": [],
                 "inherited": inherited, "needs_cont": True, "turn": t}
            st = w["step"]
            st["turn"] = t
            # _wave built this step for the FINAL round; a middle round
            # states its own (shorter) prompt -- the echo guard validates
            # every wave against exactly what THIS round sends
            st["prompt_tokens"] = turn_prompt(wl, t)
            # the dataset stage stays the ORIGINAL slice M: everything past
            # it is replayed answer + fresh interleaved tokens, supplied by
            # the runner from the chained ids files (+ --new-prompt-tokens).
            # Without the explicit slice the dataset stage would run the
            # round's FULL prompt length and the tail would push one decode
            # beyond it (20261210: 56700+700=57400, caught by the engine-echo
            # guard before any cell was written)
            st["slice_tokens"] = turn_prompt(wl, 1)
            if turns_n > 2:
                # every recorded round writes analysis/result files; without
                # the round stamp in the label they would overwrite each
                # other (K == 2 keeps the legacy bare label intact)
                st["label"] += "-r%d" % t
            if npl > 0:
                st["new_prompt_tokens"] = npl
            if t < turns_n:
                st["record_output_ids"] = True
            # entry direction ALTERNATES with the round, because a round
            # must hit against the residency tail the PREVIOUS round left
            # -- the rows it touched LAST.  Warm (round 1) runs ascending,
            # its tail sits at the high rows, so round 2 descends into it;
            # round 2 then leaves its tail at the LOW rows, so round 3 must
            # ascend -- descending again would front-load the evicted head,
            # whose full re-prefill evicts the resident tail before those
            # rows themselves arrive (20261210 g1 c30 measured exactly that
            # asymmetry: ascending after ascending warmed = 0/30 hits with
            # ~4.6 rows resident).  Inside capacity every order hits
            # everything; past the knee this keeps the measurement
            # conservative and deterministic.  K == 2 therefore keeps the
            # historic single descending wave byte-identical.
            st["order"] = "desc" if t % 2 == 0 else "asc"
            return w

        def _wave(cid: str, k: int, conc: int, cells: List[str],
                  suffix: str = "") -> Dict[str, Any]:
            # A wave is shared by the cells that coincide on (K, C), so L3 may
            # only be emptied in front of it when NO cell in it belongs to a
            # deployment that has an L3 -- the user's device+host line must not
            # be rescued by storage, and the full-open line must keep its L3.
            no_l3 = all("storage" not in PROFILES[parse_cell(c)[1]]["tiers"]
                        for c in cells) and bool(
                # an engine without a backend has nothing to clear; the route
                # answers 400 there and that absence is not a failure
                "storage" in (getattr(args, "caps", None) or {}).get(
                    "cache_layers", ["device", "host", "storage"]))
            return {"kind": "measure", "cell": cells[0], "cells": list(cells),
                    "clear_l3": no_l3,
                    "chain": cid, "k": k, "c": conc, "warm": k,
                    "workload": wid, "rep": 0, "rounds": 1,
                    # K in the label: one chain can hold two waves at the
                    # same concurrency (a cold-tail cell then a fully served
                    # sibling), and identical labels would make the second
                    # overwrite the first run's analysis files
                    "label": "%s-%s-c%dk%d%s"
                             % (tag, cid, conc, k, suffix),
                    "n": conc, "offset": 0,
                    # a conversation states its own (longer) prompt; the legacy
                    # single-round shape stays byte-identical so old payloads
                    # and old expectations mean exactly what they meant
                    **({} if turns_n == 1 else {
                        "turn": turns_n,
                        "prompt_tokens": measured_prompt(wl),
                        "decode_tokens": int(wl["decode"])})}

        # ---------------- replay flat: ONE conversation chain per workload
        #
        # The user-facing semantics (原始需求): round 1 warms C rows; the
        # recorded round replays EACH ROW'S OWN ANSWER from the warm wave as
        # its prompt tail.  A cell's wave therefore measures a first pass
        # through exactly what its own warm wave wrote -- what earlier cells
        # left in the cache is the same conversations at the same or shallower
        # depth and cannot change any request's hit depth.  The consequence is
        # the one this branch exists for: NO purge between cells.  One cold
        # reset per workload opens the chain (its first cell's round-1 warm
        # keeps the warm=0 gate -- it proves the reset happened); cells then
        # run warm->measure in ascending concurrency, sharing nothing but the
        # tree.  Dataset-continuation flat and tiered mode keep per-cell /
        # per-chain resets: there, a re-sent turn-2 prompt WOULD match its own
        # previous pass and silently deepen every hit.
        conv_flat = (flat_multi and flat_replay(args)
                     and any((wid, pf, cc) not in skip
                             for pf in prof_set for cc in grid))
        if conv_flat:
            cid = "ch%d" % len(chains)
            grid_seq = sorted(grid)
            first_conc = next(cc for cc in grid_seq
                              if any((wid, pf, cc) not in skip
                                     for pf in prof_set))
            cells_seq: List[Dict[str, Any]] = []
            warms_all: List[Dict[str, Any]] = []
            waves_all: List[Dict[str, Any]] = []
            warm_rows_total = 0
            for conc in grid_seq:
                names = [cell_name(wl, pf, conc) for pf in prof_set
                         if (wid, pf, conc) not in skip]
                if not names:
                    continue
                sfx = "-c%d" % conc
                npl = int(getattr(args, "new_prompt_tokens", 0) or 0)
                # round 1 is the ONLY warm round: every later round is a
                # recorded one (the run reports the mean over rounds 2..K),
                # and its chunked answers are the raw material they replay.
                r1: List[Dict[str, Any]] = []
                for off, n in _chunks(0, conc, chunk):
                    st = _warm(cid, off, n, conc, sfx)[0]
                    st["record_output_ids"] = True
                    if conc != first_conc:
                        # only the chain's very first warm round may claim
                        # "nothing here may hit"
                        st["gate"] = "none"
                    r1.append(st)
                rounds: List[List[Dict[str, Any]]] = [r1]
                warms_all.extend(r1)
                conv_waves: List[Dict[str, Any]] = []
                for t in range(2, turns_n + 1):
                    conv_waves.append(
                        _conv_round_wave(cid, conc, names, wl, t, turns_n,
                                         npl, bool(waves_all)))
                waves_all.extend(conv_waves)
                warm_rows_total += conc
                cells_seq.append({"conc": conc, "k": conc, "cells": names,
                                  "rounds": rounds, "wave": conv_waves[0],
                                  "waves": conv_waves})
            chains.append({"id": cid, "workload": wid,
                           "purge": _purge(cid), "warms": warms_all,
                           "waves": waves_all, "warm_rows": warm_rows_total,
                           "max_k": max([e["conc"] for e in cells_seq] or [0]),
                           "solo": False, "flat_conv": True,
                           "cells_seq": cells_seq})
            continue

        cur: Optional[Dict[str, Any]] = None
        m = 0
        for (k, conc, solo), shared in sorted(jobs.items(),
                                              key=lambda kv: (kv[0][1], kv[0][0],
                                                              kv[0][2])):
            if cur is None or k < m or flat_multi or solo or cur.get("solo"):
                # a new chain: the id must come from the chain count, and it
                # is stamped into every label of THIS chain only (an earlier
                # draft recomputed it per job, so inherited waves were
                # labelled with the NEXT chain's id and could collide)
                cid = "ch%d" % len(chains)
                cur = {"id": cid, "workload": wid, "purge": _purge(cid),
                       "warms": [], "waves": [], "warm_rows": 0, "max_k": 0,
                       "solo": bool(solo)}
                chains.append(cur)
                m = low = 0
            else:
                cid = cur["id"]
                low = m
            for off, n in _chunks(low, k, chunk):
                cur["warms"].extend(_warm(cid, off, n, k))
            cur["warm_rows"] += max(0, k - low)
            cur["max_k"] = max(cur["max_k"], k)
            m = max(m, k)
            wave = {"step": _wave(cid, k, conc, shared), "k": k, "c": conc,
                    "cells": list(shared), "in_place": k >= conc,
                    "redos": []}
            if not wave["in_place"]:
                for rep in range(1, reps):
                    sfx = "-r%d" % rep
                    wave["redos"].append({
                        "purge": _purge(cid, sfx), "cell": shared[0],
                        "warms": [st for off, n in _chunks(0, k, chunk)
                                  for st in _warm(cid, off, n, k, sfx)],
                        "wave": _wave(cid, k, conc, shared, sfx)})
            wave["inherited"] = bool(cur["waves"])
            cur["waves"].append(wave)
            m = max(m, conc)
        for ch in chains:
            if ch["workload"] != wid or ch.get("flat_conv"):
                continue
            ch["repair_warms"] = [st for off, n in
                                  _chunks(0, ch["max_k"], chunk)
                                  for st in _warm(ch["id"], off, n,
                                                  ch["max_k"])]
    return chains


def _flatten(chains: Sequence[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Flat step ledger in execution order (plan, progress totals)."""
    steps: List[Dict[str, Any]] = []
    for ch in chains:
        steps.append(ch["purge"])
        steps.extend(ch["warms"])
        for w in ch["waves"]:
            if w["step"].get("clear_l3"):
                steps.append({"kind": "control", "action": "clear_storage",
                              "cell": w["step"]["cell"], "chain": ch["id"],
                              "label": "%s-clearl3" % w["step"]["label"],
                              "settle": 0, "grace": 0, "rounds": 0})
            steps.append(w["step"])
    for ch in chains:
        for w in ch["waves"]:
            for unit in w["redos"]:
                steps.append(unit["purge"])
                steps.extend(unit["warms"])
                steps.append(unit["wave"])
    return steps


def build_steps(args, stamp: str) -> List[Dict[str, Any]]:
    """Back-compatible flat view of the plan (kept for --plan callers and
    the progress ledger); the executor walks plan_chains directly."""
    return _flatten(plan_chains(args, stamp))


# ------------------------------------------------------------------ runner --
def _kvpress_argv(args, extra: Sequence[str]) -> List[str]:
    argv = [str(KVPRESS), "run"]
    if args.config:
        argv += ["--config", str(args.config)]
    if args.endpoint:
        argv += ["--endpoint", args.endpoint]
    if getattr(args, "request_timeout", None):
        # kvpress's own default is 3600 s; a lower value turns a starved request
        # into a fast, visible failure instead of a 10-minute stall
        argv += ["--timeout", "%g" % float(args.request_timeout)]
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
        # `drop_cache --include-storage` is the cold reset (device + host + L3);
        # `clear_storage` is the L3-only emptying a deployment without storage
        # needs in front of its waves, device and host copies left alone.
        action = step.get("action") or "drop_cache"
        argv = [str(KVPRESS), "control", action, "--endpoint", args.endpoint]
        if action == "drop_cache":
            argv += ["--include-storage"]
        log("$ ./kvpress control %s%s"
            % (action, " --include-storage" if action == "drop_cache" else ""))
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
            if action != "drop_cache":
                # an engine without the route, or a busy backend: the wave is
                # still a measurement of this engine, and §8/§9 count how much
                # of it came from a tier the deployment should not have
                log("  WARN %s failed (rc=%d) —— 本波可能仍有 storage 兜底"
                    % (action, proc.returncode))
                return {"cleared": False, "elapsed": time.time() - started}
            _die("drop_cache failed (rc=%d)\n%s\n%s"
                 % (proc.returncode, proc.stdout[-600:], proc.stderr[-600:]))
        return {"dropped_at": time.time(), "elapsed": time.time() - started,
                "cleared": True}

    _scenario, _profile, length, _conc, decode = parse_cell(step["cell"])
    # warm rounds are prefill-only: the prefix KV is what a later hit reads,
    # and 700 decode tokens per warm request would only add queue time.
    # a multi-turn step carries its own geometry: turn t prompts M+(t-1)*N and
    # decodes the workload's N (its output is what the next turn continues
    # from).  Steps without these keys are the legacy shape: warm rounds are
    # prefill-only (dec=1) because their only job was to plant prefix KV.
    dec = int(step.get("decode_tokens")
              or (1 if kind == "warm" else decode))
    # NOTE: never pass --capture-raw here.  The tier attribution reads the
    # engine's sglext.cached_tokens_details out of the raw reply extras; an
    # override to "none" makes EVERY attribution "unavailable" and blinds
    # the whole protocol (learned the hard way on run 022223).  The
    # experiment TOML carries capture_raw = "first".
    # --prompt-tokens MUST be passed: the experiment TOML carries its own
    # (51201 on ai4090) and would silently override the scenario length,
    # which would also skew the K = capacity / per-request-token maths.
    length = int(step.get("prompt_tokens") or length)
    # continuation steps: --prompt-tokens is the DATASET SLICE (the row
    # prefix every round starts from); the sent prompt is slice + replayed
    # answer, and `length` above stays the expected SENT total (validated
    # against the per-sample echoes below)
    slice_len = int(step.get("slice_tokens") or length)
    extra = ["--label", step["label"],
             "--prompt-tokens", str(slice_len),
             "--dataset-offset", str(step.get("offset", 0)),
             "--num-requests", str(step["n"]),
             "--decode-tokens", str(dec)]
    for cf in step.get("prefix_ids") or []:
        extra += ["--prefix-ids", str(cf)]
    if int(step.get("new_prompt_tokens") or 0) > 0:
        extra += ["--new-prompt-tokens", str(int(step["new_prompt_tokens"]))]
    if step.get("record_output_ids"):
        extra += ["--record-output-ids"]
    if step.get("order"):
        extra += ["--order", str(step["order"])]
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
    if step.get("gate") == "none":
        # replay chain: a warm round for a row an earlier cell touched is
        # SUPPOSED to hit -- no floor exists that contamination could cross
        meas["false_hits"] = []
    got = meas.get("prompt_tokens")
    if got is not None and int(got) != int(length):
        _die("引擎实际用了 %s tok 前缀，本次要求 %d：容量折算"
             "（K = 容量 ÷ 每请求 KV）不成立，中止。检查 --config 与 "
             "--prompt-tokens 传递链。" % (got, length), 6)
    return meas


def cell_turns(cell: str) -> int:
    """Turn count encoded in a cell name (absent = the legacy single turn)."""
    m = re.search(r"t(\d+)$", cell)
    return int(m.group(1)) if m else 1


def parse_cell(cell: str) -> Tuple[Optional[str], str, int, int, int]:
    """'coding-hbm-len56000xc8xd700' -> (coding, hbm, 56000, 8, 700).
    Manual (no scenario) cells start with the profile:
    'hbm-len51201xc8xd8' -> (None, hbm, 51201, 8, 8)."""
    alt = "|".join(re.escape(x) for x in list(PROFILES) + sorted(
        set(CELL_PROFILE_MAP) - set(PROFILES)))
    m = re.fullmatch(r"(?:([a-z]+)-)?(%s)-len(\d+)xc(\d+)xd(\d+)(?:t\d+)?"
                     % alt, cell)
    if not m:
        # Never guess: an earlier version fell back to ("hbm", 0, 0, 0), which
        # turned every unknown profile (e.g. the flat-mode "live" cells) into
        # a silent hbm cell with concurrency 0.
        raise ValueError("无法解析格名 %r：应为 [场景-]<profile>-len<p>xc<c>"
                         "xd<d>，profile ∈ %s" % (cell, "/".join(PROFILES)))
    scen, profile, length, conc, decode = m.groups()
    # old cells were named coding-l2-len..; report them under the current
    # vocabulary so one renderer handles both generations
    return (scen, CELL_PROFILE_MAP.get(profile, profile),
            int(length), int(conc), int(decode))


def workload_id(scenario: Optional[str], prompt: int, decode: int,
                turns: int = 1, new_prompt: int = 0) -> str:
    """Stable key for one workload: a scenario name, or a manual length.

    The round count belongs in the IDENTITY: 2 rounds of M/N measures a
    different experiment than 1 round of the same M/N, and no report may
    fold the two into one facet (nor may a --resume treat one as the other).
    """
    base = scenario or ("len%dxd%d" % (prompt, decode))
    if int(new_prompt or 0) > 0:
        base += "+n%d" % int(new_prompt)
    return base if turns <= 1 else "%s-t%d" % (base, turns)


def workload_label(scenario: Optional[str], prompt: int, decode: int,
                   turns: int = 1, new_prompt: int = 0) -> str:
    """Display name.  Rounds are part of what the reader is looking at: the
    recorded data is the MEAN over rounds 2..K, on prefixes each round grew
    by the engine's answer plus L fresh tokens (last round's prompt =
    M + (K-1)*(N+L)), not the M written after the ×."""
    base = (cb.SCENARIO_TABLE[scenario][0]
            if scenario and scenario in cb.SCENARIO_TABLE
            else "自定义 %d×%d tok" % (prompt, decode))
    if turns <= 1:
        return base
    grow = decode + int(new_prompt or 0)
    tail = ("，每轮新增提示 %d" % int(new_prompt)) if int(new_prompt or 0) \
        else ""
    last = prompt + (turns - 1) * grow
    if turns == 2 and not int(new_prompt or 0):
        # the classic single-record shape: byte-identical to every payload
        # and report written before the round-mean model
        return "%s ×2 轮（记录第 2 轮，前缀 %d）" % (base, last)
    if turns == 2:
        return "%s ×2 轮（记录第 2 轮，前缀 %d%s）" % (base, last, tail)
    return "%s ×%d 轮（记录第 2..%d 轮均值，末轮前缀 %d%s）" % (
        base, turns, turns, last, tail)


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
    # a "mixed" row gets its pages from several tiers, so the single `tier`
    # label cannot answer "is this row served by THIS deployment" -- keep the
    # per-row split and let the accounting ask exactly that
    row_components = [{t: int(a.get(t) or 0) for t in LAYER_ORDER}
                      for a in attribs]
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
    # the config echo is the DATASET SLICE; a continuation request sent that
    # slice plus the replayed answer, and the ledger/capacity maths must see
    # the sent length.  Per-sample targets are authoritative when present
    # (older files carry them too, where sent == slice, so this is additive).
    sent = [int(s.get("prompt_tokens_target") or 0) for s in samples
            if s.get("ok")]
    sent_max = max(sent) if sent else 0
    return {
        "analysis_path": str(path),
        "result_path": result_path,
        # which engine this wave actually ran against: a salvage needs it to
        # prove the files belong to this run's endpoint
        "endpoint": cfg.get("endpoint"),
        # did this wave's requests carry stage-2 prefixes?
        "continuation": bool(cfg.get("prefix_ids")),
        "prompt_tokens": sent_max or cfg.get("prompt_tokens"),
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
        # millisecond twin of wall_s: the shared SVG builder labels log ticks in
        # ms, so a plain-seconds series would be drawn against "1ms..1s" labels
        "wall_span_ms": (None if summary.get("wall_s") is None
                         else summary.get("wall_s") * 1000.0),
        "rps": summary.get("rps"),
        "prompt_tokens_total": summary.get("prompt_tokens_total"),
        "cached_tokens_total": summary.get("cached_tokens_total"),
        "cache_hit_token_rate": summary.get("cache_hit_token_rate"),
        "tiers": tiers,
        # aligned with `tiers` (both in sample order): the raw material for
        # the "what if this tier did not exist" model
        "row_ttft": [sp.get("ttft_ms") for sp in samples],
        "false_hits": false_hits,
        "unproven": unproven,
        "tier_counts": _count(tiers),
        "row_components": row_components,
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


def plabel(profile: str, args=None) -> str:
    """Deployment label.  One accessor so tables, charts and §9 all read the
    same wording.  Empty for the flat single-deployment run."""
    return PROFILES[profile]["label"]


def dlab(profile: str, args=None, fallback: str = "实测") -> str:
    """Non-empty label for a column header / chart legend."""
    return plabel(profile, args) or fallback


def _served_sets(measure: Dict[str, Any], profile: str
                 ) -> Tuple[List[Dict[str, int]], set]:
    """(per-row tier split, tiers this deployment may legitimately read)."""
    allowed = set(PROFILES[profile]["tiers"])
    return list(measure.get("row_components") or []), allowed


def _hits(measure: Dict[str, Any], profile: str) -> int:
    """Requests this deployment can actually serve from cache.

    Per row, exact when the split is known: the row counts iff every cached
    page came from a tier the deployment has.  `mixed` used to be counted as
    a miss, which understated the L2/L3 lines -- a mixed row in the c16 cell
    had 55936/56000 tokens cached (99.9%), i.e. a full hit spread over two
    tiers.
    """
    comps, allowed = _served_sets(measure, profile)
    if comps:
        n = 0
        for c in comps:
            cached = sum(c.values())
            if cached <= 0:
                continue
            if all(v == 0 for t, v in c.items() if t not in allowed):
                n += 1
        return n
    counts = measure.get("tier_counts", {})
    n = sum(int(counts.get(t, 0)) for t in allowed)
    # legacy payload without the per-row split: mixed means pages from more
    # than one tier, so it can only be a hit if this deployment has several
    if len(allowed) > 1:
        n += int(counts.get("mixed", 0))
    return n


def _beyond(measure: Dict[str, Any], profile: str) -> int:
    """Requests served partly from a tier the deployment does not have (the
    warm count overshot what this tier set can really hold)."""
    comps, allowed = _served_sets(measure, profile)
    if comps:
        return sum(1 for c in comps
                   if any(v > 0 for t, v in c.items() if t not in allowed))
    tiers = PROFILES[profile]["tiers"]
    # a deployment with no tiers at all (the full-recompute line) has ceiling
    # -1: every cached tier is "beyond", because nothing may be cached there.
    ceiling = max((LAYER_ORDER.index(t) for t in tiers), default=-1)
    n = 0
    for tier in measure.get("tier_counts", {}):
        if tier in LAYER_ORDER and LAYER_ORDER.index(tier) > ceiling:
            n += int(measure["tier_counts"][tier])
    return n


def _multi_tier_rows(measure: Dict[str, Any]) -> int:
    """Rows whose cached pages came from more than one tier (reported so a
    reader can see how much of a 'hit' was stitched across levels)."""
    return sum(1 for c in (measure.get("row_components") or [])
               if sum(1 for v in c.values() if v > 0) > 1)


# ------------------------------------------------------------- aggregation --
def summarise_cell(cell: str, profile: str, scenario: Optional[str],
                   conc: int, warm: Optional[int],
                   runs: List[Dict[str, Any]], measure: Dict[str, Any],
                   workload: Optional[str] = None,
                   chain: Optional[str] = None, shared_by: int = 1,
                   inherited: bool = False) -> Dict[str, Any]:
    # multi-round cells carry AVERAGED tier evidence: the count is a mean,
    # kept integral for the tables (per-round exact numbers live in
    # measure["rounds_detail"])
    hits = int(round(_hits(measure, profile)))
    beyond = int(round(_beyond(measure, profile)))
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
        "chain": chain,
        "shared_by": int(shared_by or 1),
        "inherited": bool(inherited),
    }




def _reuse_tag(cell: Dict[str, Any]) -> str:
    if cell.get("origin"):
        return "沿用 %s" % cell["origin"]
    """Where the measured wave's KV came from: a fresh cold reset, an
    inherited chain state, and whether one wave served several deployments."""
    bits = []
    if cell.get("chain"):
        bits.append(cell["chain"])
    bits.append("继承" if cell.get("inherited") else "冷重置")
    if int(cell.get("shared_by") or 1) > 1:
        bits.append("共享×%d" % int(cell["shared_by"]))
    if "wave" in (cell.get("rep_kinds") or []):
        bits.append("重复波")
    return "·".join(bits)


def render_markdown(args, stamp: str, cells: List[Dict[str, Any]],
                    charts: Dict[str, str]) -> str:
    A = _append
    lines: List[str] = []
    multi = len(args.workloads) > 1
    wlist = "、".join(
        "%s（前缀 %d + decode %d ⇒ 每请求 KV %d tok）"
        % (w["label"], w["prompt"], w["decode"], row_footprint(w))
        for w in args.workloads.values())
    flat_mode = bool(getattr(args, "flat", False))
    A(lines, "# %s" % (("无预热·全量重算曲线：场景 × 并发"
                        if getattr(args, "no_warmup", False)
                        else "直跑曲线：场景 × 并发") if flat_mode else
                       "缓存扩容性能：每加一层缓存，能多撑多少并发、"
                       "性能掉多少（场景 × 并发）"))
    A(lines, "")
    if flat_mode:
        A(lines, "- 目标：同一份工作集（每请求一个**不同**前缀）在并发 "
          "%s 下，这台引擎各能撑住多少并发；越界之后每请求平均 TTFT / "
          "decode 速度 / 端到端时间怎么变。"
          % "/".join(str(c) for c in args.concurrency))
    else:
        A(lines, "- 目标：同一份工作集（每请求一个**不同**前缀）在并发 "
          "%s 下，%s（共 %d 种部署）各能撑住多少并发；越界之后每请求平均 "
          "TTFT / decode 速度 / 端到端时间怎么变。"
          % ("/".join(str(c) for c in args.concurrency),
             "、".join("**%s**" % plabel(p, args) for p in args.profiles),
             len(args.profiles)))
    A(lines, "- 工作负载（%s）：%s" % ("场景模式" if args.mode == "scenario"
                                    else "手动模式", wlist))
    A(lines, "- 端点：%s · 引擎：%s %s · 配置：`%s`"
      % (args.endpoint, args.caps.get("engine") or "-",
         args.caps.get("version") or "", args.config or "-"))
    A(lines, "- 容量来源：%s" % args.capacity_source)
    A(lines, "")
    lines.extend(rs.engine_block(args.caps.get("detection"), args.caps,
                                 "%s（本次运行）" % (args.capacity_source or "")))
    A(lines, "")

    # ---- 0. verdict + capacity derivation --------------------------------
    runs_hist = list(getattr(args, "resume_from", None) or [])
    kept = int(getattr(args, "kept_cells", 0) or 0)
    if runs_hist and kept:
        A(lines, "- **本运行含补跑合并**：沿用 %s 的 %d 格 + 本次新测 %d 格。"
          "沿用格的证据文件（`*.analysis.json`）时间戳属于原运行；两次运行的容"
          "量口径、端点与形态完全一致才允许合并（不一致会直接拒跑）。§9 的"
          "「波次来源」列把沿用格标成 `沿用 <stamp>`。"
          % ("、".join("%s（%s，%d 格）" % (r["stamp"], r.get("at") or "—",
                                        r.get("cells") or 0)
                   for r in runs_hist), kept,
             len(cells) - kept))
        A(lines, "")
    if not flat_mode and args.profiles:
        A(lines, "**三条线在哪里分开**（并发越过某层的容量，那一层的收益才谈得上）")
        A(lines, "")
        A(lines, "| 负载 | HBM 饱和并发 | +L2 累计饱和并发 | 本网格最大并发 |"
          " 结论 |")
        A(lines, "|---|---|---|---|---|")
        top = max(args.concurrency)
        for w in list(args.workloads.values()):
            pr = int(w["prompt"]) + int(w["decode"])
            dev = args.caps.get("device_tokens")
            host = args.caps.get("host_tokens")
            d_rows = int(dev // pr) if dev and pr > 0 else None
            h_rows = int((dev + host) // pr) if dev and host and pr > 0 \
                else None
            if h_rows is None:
                verdict = "容量未知，无法预判"
            elif top <= (d_rows or 0):
                verdict = ("全部落在 HBM 未饱和区 ⇒ 三条线预期**重合**；"
                           "并发要超过 %d 才看得到任何一层的收益" % d_rows)
            elif top <= h_rows:
                has_l3 = any("storage" in PROFILES[p]["tiers"]
                             for p in args.profiles)
                verdict = ("越过 HBM 饱和点（%d）但不到 L2 饱和点（%d）⇒ 能看"
                           "到 L2 的收益；**引擎不会去读 L3**，%s"
                           % (d_rows, h_rows,
                              "含 L3 的那条线在此区间必然与 device+host 重合"
                              if has_l3 else "本场没有含 L3 的部署线"))
            else:
                verdict = ("越过 L2 饱和点（%d）⇒ L3 会被真正读到，三条线各有"
                           "实测依据" % h_rows)
            A(lines, "| %s | %s | %s | %d | %s |"
              % (w["label"], "—" if d_rows is None else d_rows,
                 "—" if h_rows is None else h_rows, top, verdict))
        A(lines, "")
    A(lines, "## 0. 速览：%s" % ("实测汇总" if flat_mode else
                                "每一档能撑住多少并发"))
    A(lines, "")
    if flat_mode:
        head = ("| 工作负载 | 可全服务的并发 | 最大命中/请求 | 最大并发格 TTFT "
                "| 端到端 |" if multi else
                "| 可全服务的并发 | 最大命中/请求 | 最大并发格 TTFT | 端到端 |")
        A(lines, head)
        A(lines, "|---" * (5 if multi else 4) + "|")
    else:
        head = "| 工作负载 | 部署 | 预热上限 K | 可全服务的并发 | 最大命中/请求 |" \
            " 最大并发格 TTFT | 端到端 |" if multi else \
            "| 部署 | 预热上限 K | 可全服务的并发 | 最大命中/请求 | " \
            "最大并发格 TTFT | 端到端 |"
        A(lines, head)
        A(lines, "|---" * (7 if multi else 6) + "|")
    for wid, wl in args.workloads.items():
        # same number the plan divides capacity by (a conversation holds its
        # prompt plus every round's decode), or this table would advertise a
        # warm cap the run never used
        pr = row_footprint(wl)
        for profile in args.profiles:
            if getattr(args, "flat", False):
                ktxt, full = "—（不分层，不预热）", None
            elif profile == "nocache":
                ktxt, full = "0（不预热，全重算）", None
            else:
                k = _profile_k(args, profile, max(args.concurrency), pr)
                ktxt = "不限" if k is None else str(k)
                if k is not None and k >= max(args.concurrency):
                    ktxt = "%d（前缀存得下；**同时能跑几路是另一回事**，见下）" \
                        % (k,)
                full = _full_served_upto(cells, wid, profile,
                                         args.concurrency)
            top = _find_any(cells, wid, profile)
            hits = top["hits"] if top else None
            reqs = top["measure"].get("requests") if top else None
            row = ([wl["label"]] if multi else []) + (
                [] if flat_mode else [plabel(profile, args), ktxt]) + [
                ("≤ %d" % full) if full else "—",
                "%d/%s" % (hits, reqs) if top else "—",
                # ⚠ = this wave was fed by a tier the line lacks, so this TTFT
                # is an optimistic number, not "what it costs without that tier"
                ("%s%s" % (cb._fmt_s(top["measure"].get("ttft_mean_ms")),
                           " ⚠" if _missing_tier_tokens(top["measure"],
                                                        profile) else ""))
                if top else "—",
                cb._fmt_s(top["measure"].get("wall_mean_ms")) if top else "—"]
            A(lines, "| %s |" % " | ".join(row))
    A(lines, "")
    verdict = _verdict(cells, args)
    if verdict:
        for v in verdict:
            A(lines, v)
            A(lines, "")
    for c in _caveats(cells, args):
        A(lines, c)
        A(lines, "")
    flat = getattr(args, "flat", False)
    if flat:
        A(lines, "**引擎现状（仅作记录：直跑模式不按容量折算 K%s）**"
          % ("；每格自己预热前 %d 轮" % (max(
              (turns_of(wl) for wl in args.workloads.values()), default=1) - 1)
             if max((turns_of(wl) for wl in args.workloads.values()),
                    default=1) > 1 else "，也不预热任何前缀"))
        A(lines, "")
        A(lines, "| 累计层级 | 可用 token | 来源 |")
        A(lines, "|---|---|---|")
        for tier, src in (("device", "`/server_info.max_total_num_tokens`"),
                          ("host", "`/metrics sglang:hicache_host_total_"
                                   "tokens`"),
                          ("storage", "后端不上报总量")):
            tok = args.caps.get("%s_tokens" % tier)
            if tier == "storage":
                att, bk, stok = _storage_state(args.caps)
                if not att:
                    A(lines, "| %s | %s | %s |"
                      % (tier, "未接（引擎没有这一层）", "—"))
                    continue
                if stok is None:
                    A(lines, "| %s | %s | %s |"
                      % (tier, "已接 %s（后端不报总容量）" % (bk or "？"),
                         src))
                    continue
            A(lines, "| %s | %s | %s |"
                % (tier, "未上报（无此层或开放段）" if tok is None
                   else _thousands(tok), src))
        A(lines, "")
    else:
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
        att, bk, _stok = _storage_state(args.caps)
        sto_src = ("未接（引擎没有这一层）" if not att else
                   ("%s · 后端不上报总量（视作足够大）" % bk if bk
                    else "后端不上报总量（视作足够大）"))
        rows = [("device (HBM)", dev,
                 "`/server_info.max_total_num_tokens`"),
                ("+ host (L2)", host,
                 "`/metrics sglang:hicache_host_total_tokens`"),
                ("+ storage (L3)", sto, sto_src)]
        for label, tok, src in rows:
            if tok is not None:
                cum += float(tok)
                ttxt = _thousands(cum)
                ks = []
                for w in wlist2:
                    # rows per tier at THIS workload's footprint: prompt plus
                    # every round's decode, because the conversation holds them
                    pr = row_footprint(w)
                    # a payload without lengths (older or hand-trimmed JSON)
                    # must still render: no claim instead of a crash
                    ks.append("—" if pr <= 0 else str(max(
                        0, int(math.floor(args.safety * cum / pr)))))
            else:
                if label.startswith("+ storage") and not att:
                    ttxt, ks = "—", ["—"] * len(wlist2)
                else:
                    ttxt = ("%s（累计）" % _thousands(cum)) \
                        if label.startswith("+") else "—"
                    ks = ["不限"] * len(wlist2)
            A(lines, "| %s | %s | %s | %s |"
              % (label, ttxt, " | ".join(ks), src))
        A(lines, "")
        A(lines, "安全系数 %.2f（留出引擎自身开销与在飞 KV 的余量）。K 是**"
          "预热目标**；实测命中数见 §7，越界即标 ⚠。" % args.safety)
        # K answers "how many prefixes can this deployment KEEP".  It is NOT
        # the concurrency it can SERVE: a wave of C conversations needs C
        # working sets resident in HBM at the same instant, and with a
        # conversation the previous round's branch is still in the tree taking
        # room as well.  A bigger L2 cannot lift that -- attention runs on HBM,
        # so a host hit only counts once it has been copied back.  Say the
        # number out loud, or a reader takes "K=255 ≥ 128" to mean c128 is safe.
        row_tk = max((row_footprint(w) for w in args.workloads.values()),
                     default=0)
        dev = (args.caps or {}).get("device_tokens")
        if dev and row_tk:
            conv_tk = row_tk * (2 if max(
                (turns_of(w) for w in args.workloads.values()),
                default=1) >= 2 else 1)
            A(lines, "- **K 是「存得住多少前缀」，不是「能同时跑多少并发」**。一次并发 "
                  "C 的波要在 HBM 里同时放下 C 份正在跑的对话工作集；多轮形态下上一"
                  "轮那条分支也还在树里占位 ⇒ 每场对话约 **%d tok** ⇒ 这台引擎**同时约"
                  " %d 路**（HBM 共 %s tok）。C 超过它，必然有请求重算，**L2 开到多大都"
                  "救不了**：L2 决定「存不存得住」，而 attention 只能在 HBM 上跑，host 的"
                  "命中必须先搬回 HBM 才算数。实测拐点见 §7。"
                  % (conv_tk, int(dev // conv_tk), _thousands(int(dev))))
        A(lines, "")
    unm = getattr(args, "unmatchable", None) or {}
    unm = {w: a for w, a in unm.items() if w in args.workloads}
    if unm and not flat:
        A(lines, "**注意（不可命中负载）**：%s 的前缀在本引擎上不超出一个 "
          "prefill chunk，读侧匹配覆盖 `chunk × (⌈对齐长度/chunk⌉ − 1)` 恒为 "
          "0 ⇒ **三层皆不可命中**，所以三档部署的曲线必然重合、看不到拐点。"
          "这不是故障也不是拒跑，而是该负载的真实结论：这里只剩重算基线，"
          "层级差异要等前缀超过 `chunked_prefill_size` 才显现。"
          % "、".join("%s（对齐 %d）" % (args.workloads[w]["label"], a)
                      for w, a in unm.items()))
        A(lines, "")
    elif unm and flat:
        A(lines, "**注意**：%s 能被命中的前缀不超过一个 prefill chunk（记录轮"
          "可命中的是上一轮的整个前缀）；即使多轮也命中不了，指标照常统计。"
          % "、".join(args.workloads[w]["label"] for w in unm))
        A(lines, "")


    cut = [c for c in cells if _timeout_cut(c)]
    to_s = _timeout_used(args, cut)
    if cut:
        lost = sum(int((c["measure"].get("requests") or 0))
                   - int(c["measure"].get("ok") or 0) for c in cut)
        A(lines, "**† 客户端超时截断（不是完成时间）**：%s 共 %d 格有请求撞上"
          " tokpress 的 %.0fs ReadTimeout（合计 %d 个请求没返回）。这些格会一直"
          "等到客户端放弃，整波 wall 停在 ≈%.0fs、`ok < requests`，于是由 wall"
          " 归一化的指标（各 tokens/s、整波完成时间）都被**按分钟级的空等窗口**"
          "除过一次——它们是下限，不是这一档的真实吞吐/完成时间。看这些点时"
          "请同时看命中列：命中已掉下来的格，说明确实撑不住；命中还满、只是"
          "个别请求挂死的格，说明瓶颈在单请求（或客户端），而不是缓存容量。"
          % ("、".join("c%s" % c["conc"] for c in
                       sorted(cut, key=lambda x: x["conc"])), len(cut),
             to_s, lost, to_s))
        A(lines, "")

    # ---- 1..6 the six trend charts, in this order ------------------------
    for n, (key, chart, _ylog, fmt, ttl) in enumerate(CHART_SPECS, start=1):
        _metric_block(lines, args, cells, charts, stamp,
                      key=key, chart=chart,
                      chart_alt="图：%s" % ttl,
                      title="%d. %s、%s" % (n, _NUMERALS[n - 1],
                                            METRIC_TITLES[key]),
                      fmt=fmt, note=METRIC_NOTES[key])

    # ---- 7. servable concurrency / hits -----------------------------------
    A(lines, "## 7. 七、可服务并发与命中")
    A(lines, "")
    for chart, alt in (("hits-vs-conc.svg",
                        "图：命中缓存的请求数随并发（与理想全命中对比）"),):
        rp = "charts-capacity/%s/%s" % (stamp, chart)
        if rp in charts:
            A(lines, "![%s](%s)" % (alt, rp))
            A(lines, "")
    for wid, wl in args.workloads.items():
        if multi:
            A(lines, "#### %s" % wl["label"])
            A(lines, "")
        A(lines, "| 并发 | %s |"
          % " | ".join("%s | 整请求 tok/s | 整波完成"
                       % ("%s（命中）" % dlab(pp, args))
                       for pp in args.profiles))
        A(lines, "|---" + "|---" * (3 * len(args.profiles)) + "|")
        for conc in args.concurrency:
            row = [str(conc)]
            for profile in args.profiles:
                cell = _find(cells, wid, profile, conc)
                if not cell:
                    row += ["—", "—", "—"]
                    continue
                m = cell["measure"]
                row.append("%d/%d%s%s" % (cell["hits"],
                                          m.get("requests") or 0,
                                          " ⚠" if cell["beyond"] else "",
                                          " †" if _timeout_cut(cell) else ""))
                row.append(cb._fmt_i(m.get("agg_tps")))
                row.append(cb._fmt_s(m.get("wall_span_ms")))
            A(lines, "| %s |" % " | ".join(row))
        A(lines, "")
    A(lines, "**「整波完成」= `wall_s`**：这一轮从派发第一个请求到最后一个"
      "请求结束的墙钟秒数（含排队与互相争用），**不是每请求时延**。并发越高"
      "它随「最后一个排队的请求」增长；和「每请求端到端」一起看，才知道是"
      "单个请求变慢，还是整体被排队拖住。")
    A(lines, "")
    A(lines, "「命中」= 逐请求 tier 归属落在该档允许层内的请求数。**⚠ 的两种"
      "含义**：(a) 越界命中——hbm 档却报 host 等，说明预热数超出容量推算；"
      "(b) 假命中——第 K 行之后本应无副本的请求报了命中（或预热轮命中），"
      "说明冷重置不彻底，自愈重试后仍污染。两类都会使该格指标偏乐观，"
      "详见 §9 的 false_hits。")
    A(lines, "")

    # ---- 5. method --------------------------------------------------------
    A(lines, "## 8. 八、方法与口径")
    A(lines, "")
    A(lines, "- **只统计测量波（预热之后的那一轮）**：曲线与表格里的每个数字都"
      "只来自该格的测量调用本身 —— `requests` = 该格并发数 C、`prompt_tokens` = "
      "记录轮的前缀长度；预热轮是**独立调用**，只出现在 §9 的「预热 N 行」证据"
      "与 payload 的 `warm_runs` 里，不进任何 TTFT/TPOT/吞吐/完成时间。"
      "`--repeats` 的重复波是测量波的重复（同一状态再跑一遍取均值），也不含预热。")
    if cut or getattr(args, "request_timeout", None):
        src = ("`--request-timeout`" if getattr(args, "request_timeout", None)
               else ("从被截断格的 wall 反推：旧载荷没记超时值"
                     if cut else "kvpress 的 `--timeout` 默认值"))
        A(lines, "- **单请求超时 %gs**（%s）：超过就判失败，整波 wall 停在超时"
          "值并标 †。所以带 † 的格只说明「这一档有请求比 %gs 还慢」，不代表整波"
          "正常完成。" % (to_s, src, to_s))
    if "nocache" in args.profiles:
        A(lines, "- **`无 KV 缓存（全重算基准）` 线**：每个会话先 flush device+host、"
          "清空 L3，然后**不预热**直接跑记录轮（K=0），于是这一波每个 prompt token "
          "都现算。它的命中恒为 0；若出现命中会按「越界」标 ⚠（说明重置没做干净，"
          "不是命中收益）。它与各档部署是并列的参考线：差值就是缓存本身值多少。")
    A(lines, "- 不可命中不是错误：前缀（页对齐后）不超过 "
      "`chunked_prefill_size` 时读侧匹配覆盖恒为 0，三档部署曲线重合；脚本"
      "照常跑完并在 §0 标注，因为「加 L2/L3 也一样」本身就是答案。")
    A(lines, "- 覆盖模式：**%s**。%s"
      % ("场景模式（`--scenario`）" if args.mode == "scenario"
         else "手动模式（`--prompt-tokens` / `--decode-tokens`；与 --scenario "
              "互斥，长度自带，K 按各自长度分别折算）",
         "场景自带上下文与 decode 长度。" if args.mode == "scenario"
         else "每个长度组合是独立的工作负载，各自一份 K 与一组曲线。"))
    rounds = max((turns_of(wl) for wl in args.workloads.values()), default=1)
    conv = flat_replay(args) and rounds > 1
    if rounds > 1:
        A(lines, "- **每格是一场 %d 轮对话**（`--turns %d`）：并发 C 个请求 = C 个"
              "用户，第 t 轮发前缀 M+(t-1)N、解码 N；第 1..%d 轮只用来把 KV 写"
              "进缓存，**只有第 %d 轮被记录**（TTFT 与时延）。所以记录的那一条到"
              "达时，前缀比第一轮长了 %d 个 token，而它理论上能命中的只有**上一轮"
              "的整个前缀 M+(K-2)N**，本轮新加的那 N 个必然重算。"
              % (rounds, rounds, rounds - 1, rounds,
                 (rounds - 1) * max(int(wl["decode"])
                                    for wl in args.workloads.values())))
        if conv:
            A(lines, "- **每轮新增的 N 个 token 是引擎上一轮实际回吐的那 N 个**"
                  "（tokpress 以 `return_token_ids` 记回流式里的 output ids，下一轮"
                  "逐字回放）。所以记录轮请求的前缀，正是它的预热轮刚刚整条写进树"
                  "的内容——**命中深度 = 整个请求前缀（减去最后一个不完整 chunk）**，"
                  "与真实多轮对话一致；也正因此，格与格之间不需要清缓存（见下）。")
        else:
            A(lines, "- **每轮新增的 N 个 token 取的是数据集同一行的后续 token**，不是"
                  "引擎真的解码出来的那 N 个（这是不改动引擎的代价）。真对话里上一轮解码"
                  "的 KV 已经在树里、能一并命中，本模型命不中 ⇒ **比真对话保守一个 N**，"
                  "只会低估收益，不会高估。")
        A(lines, "- 容量折算按**记录轮真正占用**的行大小 M+%dN（前缀 + 正在生成的 "
              "N）来除，所以对话越长、装得下的行数越少。" % rounds)
        A(lines, "")

    if getattr(args, "flat", False):
        A(lines, "- **直跑模式（默认）**，replay 续写：不折算 "
              "K，**一条链只做一次冷重置**——`drop_cache --include-storage` → "
              "grace 之后，各并发档按升序连着跑：每格 = 第 1..K-1 轮预热波 → 第 "
              "K 轮记录波，**格间不清缓存**；记录波按行号**从高到低**入场——"
              "预热在树上留住的是最后触碰的尾部行，升序入场会让前排重算在尾部"
              "行被准入前就把它们挤出（g1 c30 实测 0/30，理论保底本有 ~4 行）。"
              "这在 replay 口径下是干净的：记录轮"
              "请求的前缀由**本格的预热轮刚刚写成**，早先格子留下的是同一批会话"
              "的等深/更深副本——命中深度由请求自身封顶，多出来的树内容既进不了"
              "这次命中、也只是同一会话的旁支；旧行的预热因此变成便宜的恢复，省"
              "下的正是这些重复 prefill。第 2..K 轮都是记录轮，报告数字取它们的"
              "**均值**（逐轮原值在 rounds_detail）；每轮的前缀在上一轮回答之后"
              "拼接 L 个新增提示词 token（`--new-prompt-tokens`，默认 0 = 纯回"
              "答续写）。tier 归属照实记录（那是**真命中**：上一轮回吐的 KV 被这"
              "一轮读到），但直跑没有「部署」概念，不作层级结论；跨配置比较在浏"
              "览器页多选曲线；dataset 口径是分层模式的口径，`--resume` 按各运行"
              "自己的记录沿用其口径。"
              if conv else
              "- **直跑模式（默认）**：不折算 K、**格间不复"
              "用**——每格自己 `drop_cache --include-storage` → grace →（多轮"
              "形态下）第 1..K-1 轮的预热波 → 第 K 轮的测量波，C 个请求各带一条"
              "绝不相同的 row。每格自带一次冷重置是语义要求而非浪费：上一格留下的"
              "副本会污染下一个并发档的起点。tier 归属照实记录（多轮形态下那是"
              "**真命中**：上一轮写进去的 KV 被这一轮读到），但直跑没有「部署」概"
              "念，不作层级结论；跨配置比较在浏览器页多选曲线。"
              if max((turns_of(wl) for wl in args.workloads.values()),
                     default=1) > 1 else
              "- **直跑模式（默认）**：不折算 K、不预热。"
              "`drop_cache --include-storage` → grace → 一次并发 C 的波（C 个绝不"
              "相同的前缀）。链式条件 `K ≥ M` 在 K=0 时只有 M=0 成立 ⇒ **每格自带"
              "一次冷重置**，这是语义要求而非浪费：任何残留副本都会污染下一个并发"
              "档。tier 归属照实记录，只当「清理是否彻底」的证据，不作层级结论；"
              "跨运行比较在浏览器页多选进行。")
    if runs_hist and kept:
        A(lines, "- **补跑（`--resume`）只跑缺的格**：沿用格不进规划，所以没有"
              " purge、没有预热、没有波。链式复用**只在本次新测的格之间**成立——"
              "沿用格背后的引擎状态早已不在，它们不提供任何可继承的 KV，因此每"
              "条新链照例从一次真实冷重置开始。")
    A(lines, "- 每格流程：并发 C 的测量轮请求数据集行 `[0,C)`；该格要求行 "
      "`[0,K)` 常驻、行 `[K,C)` **从未算过**（K = 容量折算的预热行数）。"
      "预热带 **prefill-only**（`--decode-tokens 1`，命中只依赖前缀 KV），"
      "每块 ≤%d 行。" % args.warm_chunk)
    cost = getattr(args, "cost", None) or {}
    chained = bool(getattr(args, "chain_plan", None))
    _cost = getattr(args, "cost", None) or {}
    reused = chained and int(_cost.get("purges") or 0) < int(
        _cost.get("naive_purges") or 0)
    if conv:
        A(lines, "- 执行策略：**replay 链**——每个负载只做**一次**冷重置，之后"
              "各并发档按升序连着跑「预热轮 → 记录轮」，**格间不清缓存**。"
              "记录轮请求的前缀就是**本格预热轮**刚写进树的内容（数据集前缀 + "
              "引擎自己回吐的 N 个 token 逐字回放）；更早格子留下的只是同一批"
              "会话的等深/更深副本——命中深度由请求自身封顶，不因此改变。旧行"
              "的预热因此是按 ~20k tok/s 恢复而非重算，省下的正是这些重复 "
              "prefill。冷重置后第 1 格的预热轮仍带 warm=0 门禁：那里任何命中"
              "都说明重置不彻底，整链重做。")
        A(lines, "")
    else:
        A(lines, "- 执行策略：**%s**（%s）。行是数据集位置，一"
          "个并发 C 的波只触碰行 `[0,C)`；记 M = 本链内已触碰过的最高行号，则下"
          "一格当 **K ≥ M** 时可直接继承链内状态（它需要的冷行 `[K,C)` 落在所有"
          "算过的行之外，需要热行只需补增量 `[M,K)`，增量行仍是重置后的首次触碰），"
          "否则说明上一波污染了它必须冷的行 ⇒ 另起一链做真正的冷重置。格子按并发"
          "升序、同并发按 K 升序访问：先测带冷尾的格子，它的冷尾顺带把同并发"
          "「全服务」格子的预热行算好（免费）。降序不可行：c64 之后行 10..63 已"
          "热，c16(K=10) 就测不到自己的冷尾了。"
          % ("链式复用" if reused else "逐格冷重置",
         "复用可证明干净的 KV：增量预热、按链共享波次" if reused else
         ("本场没有**跨格**复用的 KV（直跑每格自成一条链：格内预热轮与测量波连着"
          "跑，格与格之间一律冷重置），所以每格各自冷重置" if chained else
          "本运行每格独立：各自 drop_cache、各自预热、各自测量，没有"
          "跨格复用")))
    if not chained:
        A(lines, "- 本运行无复用账：payload 缺 `chains`/`cost` 字段，是逐格"
          "形态的产物；同一 `(K,C)` 的格子在链式形态下由一次共享波测量。")
    if reused:
        A(lines, "- 复用带来一处置换：当 K 恰好吃满某层预算时，该层能装的"
          "行数正好等于预热行数，**哪几行留在层内取决于最近使用顺序**，而"
          "链内波次会重排这个顺序。实测该效应方向偏保守（命中行数只会略少、"
          "TTFT 只会略高，差异量级不超过同参数重复运行自身的散布），受影响的"
          "格会被 ⚠ 标出、tier 明细可查；全服务格不受影响（所有行都命中即"
          "可）。")
    if cost:
        A(lines, "- 本场执行账：冷重置 **%d 次**、冷 prefill **%d 行**、"
          "热恢复 %d 行、测量波 %d 次。两条不可能命中探针照常布防：预热"
          "增量行必须是重置后首碰，测量的冷行必须落在未触碰区间内；任一探针"
          "报警即整链重跑（上限 %d 次）。"
          % (cost.get("purges", 0), cost.get("cold_rows", 0),
             cost.get("hit_rows", 0), cost.get("waves", 0), MAX_ATTEMPTS))
    if not flat_mode:
        A(lines, "- **每档部署怎么保证物理干净**（HBM 永远在，所以每档都是「HBM + "
              "这些层」）：每条链开头 `drop_cache --include-storage` = flush "
              "device+host + 清空 L3，然后只预热该档装得下的 K 行，其余 "
              "C−K 行用从未执行过的新请求补齐（并发超出容量就排队，脚本不要求"
              "全部容纳）。")
        for prof in args.profiles:
            note = ISOLATION_NOTE.get(prof)
            if note:
                A(lines, "  - `%s`：%s" % (prof, note))
        spilled = sum(int(c.get("beyond") or 0) for c in cells)
        A(lines, "  - 运行时**没有**只清 host 层的路由（`/flush_cache` 把 device"
              " 与 host 一起清；`tree_cache.evict_host` 存在但未暴露），所以 L2 "
              "无法在跑动中摘除。本场共 **%d 行**由本部署不该有的层代劳，逐格见 "
              "§9 的「越界」列与注记——这些行的时延比该档部署的真实值**偏乐观**。"
              % spilled)
        layers = (getattr(args, "caps", None) or {}).get("cache_layers")
        if layers is not None and "storage" not in layers:
            A(lines, "- 这台引擎**没有挂 L3**（探测到 cache_layers=%s）：本场不"
                  "存在 storage 干扰，也就不需要波前清 L3 的步骤。"
                  % ("/".join(layers) or "?"))
        clears = int(getattr(args, "l3_clears", 0) or 0)
        fails = int(getattr(args, "l3_clear_failures", 0) or 0)
        if clears:
            A(lines, "  - 不含 L3 的部署线，**每次测量波前把 L3 清空**（"
                  "`kvpress control clear_storage` → `/hicache/storage-backend"
                  "/clear`，只清 storage，device/host 副本不动）：本场执行 "
                  "%d 次%s。" % (clears, "、失败 %d 次（该波可能仍有 storage 兜底）"
                              % fails if fails else "、全部成功"))
        A(lines, "- `device+storage`（HBM+L3，无 L2）需要上述能力，因此本脚本"
              "**暂不提供**：`--tiers device+storage` 会直接报错说明原因。要测这"
              "条线请重启引擎时关掉 host 层，跑默认直跑模式，在浏览器页与本场"
              "多选叠加（那是实测值，不是折算值）。")
    if reused:
        A(lines, "- 同一 `(K,C)` 的格子是**同一个实验**：引擎不认识「部署」，"
          "部署只决定哪些层算命中、哪些算越界。因此一次共享波同时测量它们，"
          "§9 的「波次来源」列标 `共享×n`，各档的命中/越界仍从同一份 tier "
          "证据分别归属。")
    A(lines, "- grace **%ss 不缩短**：12-04 实测 purge 返回 200 后 2s 与 20s "
      "的探测轮仍报 storage 命中（20s 是假冷点），≥30s 才真冷。省时间的办法是"
      "**少重置**，不是缩短安全等待。" % args.grace)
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
    A(lines, "- 数据文件：同名 `.json`（结构化全量，文件名带 `--run-label`）与逐轮 `kvpress-*.analysis.json`"
      "（逐请求明细 + tier 证据）。")
    A(lines, "")

    # ---- 6. evidence ------------------------------------------------------
    A(lines, "## 9. 九、证据链（每格测量轮）")
    A(lines, "")
    # a flat run has no deployment column: naming the one line everywhere was
    # pure noise (the ⚠ marker then rides on the concurrency cell)
    flat_col = bool(getattr(args, "flat", False))
    A(lines, "| %s%s并发 | K(预热) | 波次来源 | 命中/请求 | TTFT ms | "
      "TTFT p95 | decode tok/s | 端到端 ms | tier 归属 | 文件 |"
      % ("工作负载 | " if multi else "", "" if flat_col else "部署 | "))
    A(lines, "|" + "---|" * ((10 if flat_col else 11) + (1 if multi else 0)))
    for cell in sorted(cells, key=lambda c: (c.get("workload") or "",
                                             c["profile"], c["conc"])):
        bad_mark = " ⚠" if cell["beyond"] or cell.get("false_hits") else ""
        tiers = (",".join("%s×%d" % (k, v) for k, v in
                          _sorted_tiers(cell["measure"].get("tier_counts")
                                        or {})) or "-")
        if _multi_tier_rows(cell["measure"]):
            tiers += " ⟵ %d 行跨层拼页" % _multi_tier_rows(cell["measure"])
        if cell.get("beyond"):
            tiers += " ⟵ %d 行由本部署没有的层代劳" % cell["beyond"]
        row = [args.workloads[cell["workload"]]["label"]] if multi else []
        if not flat_col:
            row.append(PROFILES[cell["profile"]]["label"] + bad_mark)
        row += [str(cell["conc"]) + (bad_mark if flat_col else ""),
                "—" if cell["warm_target"] is None else str(cell["warm_target"]),
                _reuse_tag(cell),
                "%d/%d" % (cell["hits"], cell["measure"].get("requests") or 0),
                _f1(cell["measure"].get("ttft_mean_ms")),
                _f1(cell["measure"].get("ttft_p95_ms")),
                _f1(cell["measure"].get("decode_tps_mean")),
                _f1(cell["measure"].get("wall_mean_ms")),
                tiers,
                "`%s`" % Path(cell["measure"]["analysis_path"]).name]
        rd = cell["measure"].get("rounds_detail") or []
        if len(rd) > 1:
            row[-1] = "共 %d 轮，逐轮见下表" % len(rd)
        A(lines, "| %s |" % " | ".join(row))
    detail = [(c, c["measure"].get("rounds_detail") or [])
              for c in cells
              if len(c["measure"].get("rounds_detail") or []) > 1]
    if detail:
        A(lines, "")
        A(lines, "**逐轮明细** —— 上表数字 = 各记录轮的均值；第 1 轮只预热，"
                 "不计入。")
        A(lines, "")
        A(lines, "| 格 | 轮 | 前缀 tok | 命中/请求 | TTFT ms | 端到端 ms | "
                 "证据 |")
        A(lines, "|---|---|---|---|---|---|---|")
        for c, rd in detail:
            for d in rd:
                A(lines, "| %s | 第 %s 轮 | %s | %s | %s | %s | `%s` |"
                  % (c["cell"], d.get("turn"),
                     d.get("prompt_tokens") if d.get("prompt_tokens")
                     else "—",
                     "%d/%s" % (int(round(_hits(d, c["profile"]))),
                                d.get("requests") or 0),
                     _f1(d.get("ttft_mean_ms")), _f1(d.get("wall_mean_ms")),
                     Path(d.get("analysis_path") or "?").name))
    A(lines, "")
    unknown = [c for c in cells if c.get("unproven")]
    if unknown:
        A(lines, "◌ **无法证明归属**：%s —— 引擎未回传缓存字段"
          "（`capture_raw` 必须为 first，见 §8）；这些格的命中数只计"
          "**已证明**的副本，unavailable 请求按未命中处理，指标偏保守。"
          % "、".join("%s/c%d（%d 请求）" % (
              PROFILES[c["profile"]]["label"] or "直跑",
              c["conc"], c["unproven"])
                      for c in unknown))
        A(lines, "")
    bad = [c for c in cells if c["beyond"]]
    if bad:
        A(lines, "⚠ **越界命中**：%s —— 相应格的 K 超过该档真实容量，"
          "指标偏乐观，勿直接引用（--strict 下脚本退出 3）。"
          % "、".join("%s/c%d" % (PROFILES[c["profile"]]["label"] or "直跑",
                                 c["conc"])
                      for c in bad))
        A(lines, "")
    dirty = [c for c in cells if c.get("false_hits")]
    if dirty:
        A(lines, "⚠ **假命中（冷重置不彻底）**：%s —— 第 K 行之后仍出现"
          "命中，自愈重试后依旧；这些格的重算占比被低估，勿直接引用。"
          % "、".join("%s/c%d（行 %s）" % (
              PROFILES[c["profile"]]["label"] or "直跑",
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
    pr = row_footprint(wl) if wl else 0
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
          % " | ".join("%s（命中/请求）" % dlab(pp, args)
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
                val = _metric_value(cell, key)
                shown = "—" if val is None else fmt(val)
                row.append("%s（%d/%d%s%s）"
                           % (shown, cell["hits"], m.get("requests") or 0,
                              " ⚠" if cell["beyond"] else "",
                              " †" if _timeout_cut(cell) else ""))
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


def _missing_tier_tokens(measure: Optional[Dict[str, Any]],
                         profile: str) -> int:
    """Tokens of a measured wave that a tier this deployment LACKS supplied.

    A `device` line measured on an engine that has L2 is not an HBM-only
    measurement: the KV still came out of host, just cheaper than recomputing
    it.  The row counts (`beyond`) already say "a row the deployment should not
    have served"; this is the same leak in TOKENS, which is what the latency is
    made of.
    """
    if not measure or profile not in PROFILES:
        return 0
    have = set(PROFILES[profile]["tiers"])
    toks = measure.get("tier_tokens") or {}
    return int(sum(v or 0 for t, v in toks.items() if t not in have))


def _caveats(cells, args) -> List[str]:
    """Say out loud that a line's TTFT was measured WITH the other tiers.

    On one engine `--tiers` cannot withhold a tier: it can only decline to
    count its hits.  So a deployment missing L2 still gets its KV from L2 --
    and, below the point where the working set exceeds HBM, that is also the
    only honest answer (both configurations keep everything resident and both
    curves SHOULD coincide).  The difference between "with L2" and "without"
    appears where a wave no longer fits in HBM, and only two engine
    configurations can measure it.
    """
    if getattr(args, "flat", False):
        return []

    def prompt_total(conc: int) -> float:
        """Prompt tokens the wave actually sent: one row_footprint per request,
        counted ONCE even though two sibling cells share the same wave."""
        seen, total = set(), 0
        for c in cells:
            if int(c["conc"]) != conc:
                continue
            wid = c.get("workload") or ""
            if wid in seen:
                continue
            wl = args.workloads.get(wid) or {}
            if wl:
                seen.add(wid)
                total += int(conc) * row_footprint(wl)
        return float(total or conc)

    lines: List[str] = []
    for profile in args.profiles:
        rows = []
        for c in cells:
            if c["profile"] != profile:
                continue
            tok = _missing_tier_tokens(c["measure"], profile)
            if tok:
                rows.append((int(c["conc"]), tok))
        if not rows:
            continue
        worst = max(rows, key=lambda kv: kv[1])
        share = 100.0 * worst[1] / max(1.0, prompt_total(worst[0]))
        lack = [t for t in ("host", "storage")
                if t not in set(PROFILES[profile]["tiers"])]
        lines.append(
            "- **%s 线的 TTFT 不是「没有 %s」的时延**：本场它缺 %s，但引擎上有，"
            "测量波里最多有 **%s tok**（c%d，占该波 prompt 的 %d%%）由 %s 供给了，"
            "这些行被记成「越界」。所以这条线的时延是**乐观值**（它测的是一台挂着 "
            "%s 的引擎），不能当作去掉 %s 之后的性能。工作集一旦超过 HBM，无 %s 的"
            "配置必须整段重算，差别就在这里产生 —— 要真实差值只能在**两种引擎配置**"
            "上各跑一场，再在浏览器页叠加两条曲线（`--tiers` 单台引擎给不出"
            "这一项）。"
            % (dlab(profile, args), "+".join(lack), "+".join(lack),
               _thousands(worst[1]), worst[0], int(round(share)),
               "+".join(lack), "+".join(lack), "+".join(lack),
               "+".join(lack)))
    return lines


def _verdict(cells, args) -> List[str]:
    """One-sentence reading per workload, derived from the cells."""
    out: List[str] = []
    multi = len(args.workloads) > 1
    if getattr(args, "flat", False):
        # No tier claim to make: report the curve and the hit count only.
        for wid, wl in args.workloads.items():
            got = [c for c in cells if c.get("workload") == wid]
            if not got:
                continue
            top = max(got, key=lambda c: c["conc"])
            hit = sum(int(c["hits"] or 0) for c in got)
            req = sum(int((c["measure"] or {}).get("requests") or 0)
                      for c in got)
            out.append("%s**直跑**：%d 个并发档全部实测；总命中 "
                       "%d/%d 请求%s。曲线是「当前引擎配置下 场景×并发」的"
                       "绝对值，层级归因不适用；换引擎参数再跑一次，在浏览器页叠加对比。"
                       % ("%s：" % wl["label"] if multi else "",
                          len(got), hit, req,
                          "" if hit == 0 else
                          "（非 0：说明冷重置后仍有副本，比较时注意）"
                          if req else ""))
        return out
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
                             % (dlab(profile, args),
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
                             % (dlab(profile, args), full, tail))
            else:
                parts.append("**%s** 没有任何并发档全部命中"
                             % dlab(profile, args))
        if parts:
            out.append(("结论（%s）：" % wl["label"] if multi else "结论：")
                       + "；".join(parts) + "。")
        # The single most common misreading of this report: the lines look
        # "not measured" because they lie exactly on top of each other.  Below
        # the smallest deployment's warm cap the (K, C) of every line coincide,
        # so the engine runs ONE wave and each line is a different ledger over
        # the same requests -- identical TTFT is arithmetic, not a gap.
        shared = sorted({int(c["conc"]) for c in cells
                         if c.get("workload") == wid
                         and int(c.get("shared_by") or 1) > 1})
        apart = sorted(set(args.concurrency) - set(shared))
        if len(args.profiles) > 1 and shared:
            out.append(
                "读图提醒：%s 这些并发档上，各档部署是**同一次实测**（预热行数与"
                "并发都相同 ⇒ 引擎只跑一波），按各自口径记账后 TTFT 必然一模一样，"
                "曲线重合不是没测到。%s两条线的实际差别在命中/越界（§7）以及 %s。"
                % ("、".join("c%d" % x for x in shared),
                   "共用上限 %d 行，超过才分波。"
                   % max(int(c.get("warm_target") or 0) for c in cells
                         if int(c["conc"]) == max(shared))
                   if apart else "本次所有并发都在上限之内，所以全程共用实测。",
                   "、".join("c%d" % x for x in apart) if apart
                   else "没有更高的档"))
    return out


# ------------------------------------------------------------------ charts --
def _measure_value(measure: Optional[Dict[str, Any]], key: str):
    """Metric from a `measure` dict, deriving what old payloads lack.

    `wall_span_ms` is a millisecond twin of `wall_s` (the shared SVG builder
    labels log ticks in ms).  Payloads written before it existed still carry
    `wall_s`, so the span chart works for them instead of silently vanishing.
    """
    v = (measure or {}).get(key)
    if v is None and key == "wall_span_ms":
        ws = (measure or {}).get("wall_s")
        v = None if ws is None else ws * 1000.0
    return v


def _metric_value(cell: Optional[Dict[str, Any]], key: str):
    return _measure_value((cell or {}).get("measure"), key)


def _series_for(cells, args, key: str, wid: str,
                concs: Sequence[int]) -> List[Tuple[str, List]]:
    out = []
    for profile in args.profiles:
        vals = []
        for conc in concs:
            cell = _find(cells, wid, profile, conc)
            vals.append(None if not cell else _metric_value(cell, key))
        out.append((dlab(profile, args), vals))
    return out


def _hits_series(cells, args, wid: str,
                 concs: Sequence[int]) -> List[Tuple[str, List]]:
    sers = []
    for profile in args.profiles:
        vals = []
        for conc in concs:
            cell = _find(cells, wid, profile, conc)
            vals.append(None if not cell else cell["hits"])
        sers.append((dlab(profile, args), vals))
    sers.append((IDEAL_LABEL, [float(c) for c in concs]))
    return sers


# tokpress's per-request timeout (`--timeout`, default 3600 s since 2026-12-09:
# 600 s was too short for the slowest cells, so a merely-slow request was being
# cut and reported as a timeout).  A cell that had a request hit it keeps
# running until the client gives up, so its `wall_s` is ~3600 s and every
# wall-normalised rate for that cell is truncated, not measured.
CLIENT_TIMEOUT_S = 3600.0


def _timeout_used(args, cut: Sequence[Dict[str, Any]]) -> float:
    """The per-request timeout this run was measured with.

    `--request-timeout` when given; otherwise the plateau the cut cells sit on
    (payloads written before that field existed still carry the wall they were
    truncated at); otherwise kvpress's default.
    """
    if getattr(args, "request_timeout", None):
        return float(args.request_timeout)
    walls = [c["measure"].get("wall_s") for c in cut]
    walls = [w for w in walls if w]
    return float(round(min(walls))) if walls else CLIENT_TIMEOUT_S


def _timeout_cut(cell: Dict[str, Any]) -> bool:
    """Was this cell cut short by the client timeout?  Then its wall span (and
    every tok/s derived from it) is a floor, not a completion time."""
    m = cell.get("measure") or {}
    ok, req = m.get("ok"), m.get("requests")
    if ok is None or req is None or int(ok) >= int(req):
        return False
    return any("timeout" in str(w).lower()
               for w in (m.get("warnings") or []))


def _fmt_ms(v: Optional[float]) -> str:
    """One token's worth of time in ms (TPOT is ~10-50 ms, not seconds)."""
    if v is None:
        return "—"
    return ("%.0fms" % v) if v >= 100 else ("%.1fms" % v)


_NUMERALS = "一二三四五六七八九十"

METRIC_TITLES = {
    "agg_tps": "总 tokens/s 随并发",
    "prefill_tps_wall": "prefill tokens/s 随并发",
    "decode_tps_wall": "decode tokens/s 随并发",
    "ttft_mean_ms": "TTFT 随并发",
    "tpot_mean_ms": "TPOT 随并发",
    "wall_span_ms": "完成所有请求的时间随并发",
}

METRIC_NOTES = {
    "agg_tps": "总 tokens/s = `agg_tps`（prefill + decode，wall 口径）。并发"
               "越高总量越大，直到引擎被占满；曲线走平或下垂就是天花板。",
    "prefill_tps_wall": "prefill tok/s = `prompt_tokens_per_s`（wall 口径）。"
               "命中越多，真正要算的 token 越少、这条越高；超出 K 后重算把"
               "大量 token 塞回 prefill，曲线会反过来抬升。",
    "decode_tps_wall": "decode tok/s = `completion_tokens_per_s`（wall 口径，"
               "整波合计）。注意它不是「每请求 decode 速度」：并发越高，"
               "合起来通常还在涨，而每个请求各自在变慢（看 TPOT）。",
    "ttft_mean_ms": "TTFT = 首 token 时延（`ttft_ms.mean`，逐请求平均）。"
               "超出 K 的请求没有副本可读，只能整段重算 ⇒ 曲线陡升。",
    "tpot_mean_ms": "TPOT = 每输出 token 的时间（`tpot_ms.mean`，ms/token）。"
               "并发越高批内越挤，TPOT 越大——它是 decode 被摊薄的直接证据。",
    "wall_span_ms": "完成所有请求的时间 = `wall_s`（这一轮从派发到最后一个请求"
               "结束，含排队与互相争用）。它随「最后一个排队的请求」增长；"
               "和每请求时延一起看，才知道是单个请求变慢，还是整体被排队拖住。"
               "带 † 的格是被客户端超时截断的，曲线在这里封顶，"
               "而不是真的只用了这么久。",
}

CHART_SPECS = (
    ("agg_tps", "agg-tps-vs-conc.svg", False, cb._fmt_i,
     "总 tokens/s 随并发（prefill+decode，wall 口径）"),
    ("prefill_tps_wall", "prefill-tps-vs-conc.svg", False, cb._fmt_i,
     "prefill tokens/s 随并发（wall 口径）"),
    ("decode_tps_wall", "decode-wall-tps-vs-conc.svg", False, cb._fmt_i,
     "decode tokens/s 随并发（wall 口径）"),
    ("ttft_mean_ms", "ttft-vs-conc.svg", True, cb._fmt_s,
     "每请求平均 TTFT 随并发（对数轴）"),
    ("tpot_mean_ms", "tpot-vs-conc.svg", True, _fmt_ms,
     "每请求 TPOT 随并发（ms/token，对数轴）"),
    # how long the whole wave takes, not one request: this is the curve that
    # answers "at what concurrency does finishing everybody stop being cheap"
    ("wall_span_ms", "span-vs-conc.svg", True, cb._fmt_s,
     "完成所有请求的时间随并发（该轮从派发到全部结束，对数轴）"))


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


def _series_name(doc: Dict[str, Any], used: set) -> str:
    base = str(doc.get("label") or "").strip() or str(doc.get("stamp") or "run")
    name, n = base, 2
    while name in used:
        name = "%s(%d)" % (base, n)
        n += 1
    used.add(name)
    return name


CMP_METRICS = (
    ("ttft_mean_ms", "每请求平均 TTFT", "low", cb._fmt_s, True,
     "ttft-vs-conc.svg"),
    ("decode_tps_mean", "decode 速度", "high", cb._fmt_i, False,
     "decode-vs-conc.svg"),
    ("wall_mean_ms", "端到端完成时间", "low", cb._fmt_s, True,
     "wall-vs-conc.svg"),
    ("wall_span_ms", "整波完成时间（完成所有请求）", "low", cb._fmt_s, True,
     "span-vs-conc.svg"),
    ("agg_tps", "整请求吞吐（prompt+completion）", "high", cb._fmt_i, False,
     "agg-vs-conc.svg"),
)


def build_payload(args, stamp: str, cells: List[Dict[str, Any]],
                  charts: Optional[Dict[str, str]] = None) -> Dict[str, Any]:
    """The run JSON -- the single source of truth every renderer, --resume
    and the viewer reads.  Factored out of write_bundle so the executor can
    checkpoint it after every chain: an engine crash then loses at most the
    wave it died inside, never the whole run."""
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
        # the vocabulary the browser needs to label and to judge a line: which
        # tiers each deployment has, and which it is missing
        "profile_meta": {name: {"label": PROFILES[name]["label"],
                                "tiers": list(PROFILES[name]["tiers"]),
                                "missing": list(PROFILES[name].get("missing")
                                                or [])}
                         for name in PROFILES},
        "capacities": {k: v for k, v in args.caps.items() if k != "detection"},
        "detection": args.caps.get("detection"),
        "capacity_source": args.capacity_source,
        "per_request_tokens": args.per_request_tokens,
        "safety": args.safety,
        "settle": args.settle,
        "grace": args.grace,
        "warm_chunk": args.warm_chunk,
        "warm_cap": args.warm_cap,
        "capacity_override": args.capacity,
        "warmup": not bool(getattr(args, "no_warmup", False)),
        "new_prompt_tokens": int(getattr(args, "new_prompt_tokens", 0)
                                 or 0),
        "cost": dict(getattr(args, "cost", None) or {}),
        "flat": bool(getattr(args, "flat", False)),
        # the run's own per-request timeout (kvpress's --timeout).  None means
        # kvpress's default 3600 s; the report and the page name whichever was
        # used when they mark a † cell.
        "request_timeout": (float(args.request_timeout)
                            if getattr(args, "request_timeout", None)
                            else None),
        # part of the run's identity: --resume and the viewer need to know how
        # many rounds produced these numbers
        "turns": int(getattr(args, "turns", None) or 1),
        # replay | dataset: which tokens a round continues from; part of the
        # run's identity, --resume refuses across it
        "continuation": str(getattr(args, "continuation", "dataset")
                            or "dataset"),
        "l3_clears": int(getattr(args, "l3_clears", 0) or 0),
        "l3_clear_failures": int(getattr(args, "l3_clear_failures", 0) or 0),
        "label": (getattr(args, "run_label", None) or ""),
        "chains": list(getattr(args, "chain_plan", None) or []),
        "unmatchable": dict(getattr(args, "unmatchable", None) or {}),
        "resumed_runs": list(getattr(args, "resume_from", None) or []),
        "kept_cells": int(getattr(args, "kept_cells", 0) or 0),
        "charts": list(charts or {}),
        "cells": {c["cell"]: c for c in cells},
    }
    return payload


def _wid_slug(wid: str) -> str:
    return re.sub(r"[^0-9A-Za-z._+-]+", "-", str(wid))


def run_files(args, stamp: str,
              set_wids: Optional[List[str]] = None) -> Dict[str, Path]:
    """ONE RESULT FILE PER SCENARIO, named after what it carries.

    Single scenario:  e2e-capacity-<运行名>-<场景>.json
    M+N combined run: e2e-capacity-<运行名>-<M+N>-<场景>.json for every
    scenario -- the combo segment names the RUN (so the files of one mixed
    sweep group together and carry the full specification in their names),
    the tail names WHICH scenario this file is.  A run is no longer one
    bundle plus hidden facets: these files are the canonical records.
    """
    base = run_stem(stamp, getattr(args, "run_label", None),
                    getattr(args, "out_stem", None))
    wids = sorted(set_wids if set_wids is not None
                  else (getattr(args, "workloads", None) or {}))
    if not wids:
        return {}
    slugs = {w: _wid_slug(w) for w in wids}
    combo = "+".join(slugs[w] for w in wids)
    if len(wids) == 1:
        return {wids[0]: RUNS / ("%s-%s.json" % (base, combo))}
    return {w: RUNS / ("%s-%s-%s.json" % (base, combo, slugs[w]))
            for w in wids}


def payload_for(payload: Dict[str, Any], wid: str) -> Dict[str, Any]:
    """One scenario's file out of the whole-run payload.  `scenario_set`
    records the run's full combination -- the same fact the file name's
    combo segment spells -- so a lone file still says what run made it."""
    p = dict(payload)
    p["scenario_set"] = sorted(payload.get("scenario_set")
                               or payload.get("workloads") or {})
    wls = payload.get("workloads") or {}
    p["workloads"] = {wid: dict(wls[wid])} if wid in wls else {}
    p["cells"] = {k: v for k, v in (payload.get("cells") or {}).items()
                  if (v.get("workload") or "") == wid}
    return p


def _legacy_paths(args, stamp: str) -> List[Path]:
    """Pre-contract combined bundle (+ its md): one file for the whole run.
    Superseded by the per-scenario files; write paths delete them on sight."""
    stem = run_stem(stamp, getattr(args, "run_label", None),
                    getattr(args, "out_stem", None))
    return [RUNS / (stem + ".json"), RUNS / (stem + ".md")]


def run_json_path(args, stamp: str) -> Path:
    # legacy single-bundle name; kept only so old call sites keep compiling
    stem = run_stem(stamp, getattr(args, "run_label", None),
                    getattr(args, "out_stem", None))
    return RUNS / (stem + ".json")


def checkpoint_run(args, stamp: str,
                   cells: List[Dict[str, Any]]) -> Path:
    """Crash insurance, called after every completed chain: rewrite ONLY the
    JSON (no md/html/index -- a partial report must never look final).  It
    carries `partial: true`; the final write_bundle clears it.  A chain that
    produced no measurement writes nothing: a failed run stays a run with no
    output, exactly like before."""
    fresh = {c["cell"] for c in cells}
    carried = []
    for row in (getattr(args, "resume_rows", None) or []):
        if row.get("cell") in fresh:
            continue
        row = dict(row)
        row.setdefault("origin", getattr(args, "resume_stamp", ""))
        carried.append(row)
    rows = carried + list(cells)
    if not rows:
        return run_json_path(args, stamp)
    payload = build_payload(args, stamp, rows)
    payload["partial"] = True
    paths = run_files(args, stamp,
                      sorted({(r.get("workload") or "") for r in rows}
                             | set(payload.get("workloads") or {})))
    out = None
    for wid, jp in paths.items():
        p = payload_for(payload, wid)
        jp.write_text(json.dumps(p, ensure_ascii=False, indent=2)
                      + "\n", encoding="utf-8")
        out = out or jp
    return out or run_json_path(args, stamp)


def write_bundle(args, stamp: str, cells: List[Dict[str, Any]]) -> Path:
    payload = build_payload(args, stamp, cells)
    payload.pop("partial", None)
    paths = run_files(args, stamp)
    first = None
    for wid, jp in sorted(paths.items()):
        args_w = _args_scoped(args, wid)
        cells_w = [c for c in cells if (c.get("workload") or "") == wid]
        # per-scenario chart dir: two workloads must not overwrite each
        # other's single-facet panels under one shared filename
        p = payload_for(payload, wid)
        p["charts"] = []
        jp.write_text(json.dumps(p, ensure_ascii=False, indent=2)
                      + "\n", encoding="utf-8")
        log("[capacity] 场景数据: %s" % jp.name)
        first = first or jp
    for old in _legacy_paths(args, stamp):
        if old.is_file():
            old.unlink()
            log("[capacity] 旧合并文件已移除: %s（按场景文件取代）"
                % old.name)
    removed = vw.clean_runs_facets(RUNS)
    log("[capacity] 结果面只有 JSON；页面与目录由报告服务器按请求现生成"
        "（浏览器 HTML 在 e2e/viewer.py，是代码不是产物）%s"
        % ("；顺手清除旧残留 %d 个" % removed if removed else ""))
    return first or run_json_path(args, stamp)


def _args_scoped(args, wid: str):
    import copy as _copy
    a = _copy.copy(args)
    a.workloads = {wid: args.workloads[wid]}
    return a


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
    a.caps = dict(doc.get("capacities") or {})
    # payloads written before the detect doc was stored get it back from the
    # analysis files their cells point at (read-only, no engine traffic)
    det = doc.get("detection") or rs.find_detection(doc)
    if det:
        a.caps["detection"] = det
    a.capacity_source = doc.get("capacity_source") or "saved run"
    # a resumed run says so in its report; the render-time args get the fact
    # back from the payload so in-memory (and offline) renders keep the line
    a.resume_from = list(doc.get("resumed_runs") or [])
    a.kept_cells = int(doc.get("kept_cells") or 0)
    a.concurrency = doc.get("concurrency") or DEFAULT_CONCURRENCY
    a.profiles = [CELL_PROFILE_MAP.get(p, p)
                  for p in (doc.get("profiles") or list(PROFILE_ORDER))]
    a.flat = bool(doc.get("flat"))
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
    a.no_warmup = not bool(doc.get("warmup", True))
    a.new_prompt_tokens = int(doc.get("new_prompt_tokens") or 0)
    # a run recorded before the conversation model exists (or with
    # --turns 1) is that shape; --resume must continue the SAME experiment, so
    # the turn count comes from the payload unless --turns is passed explicitly
    a.turns = int(doc.get("turns") or 1)
    a.continuation = str(doc.get("continuation") or "dataset")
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
    a.cost = doc.get("cost") or {}
    a.flat = bool(doc.get("flat"))
    a.run_label = doc.get("label") or ""
    a.l3_clears = int(doc.get("l3_clears") or 0)
    a.l3_clear_failures = int(doc.get("l3_clear_failures") or 0)
    a.chain_plan = doc.get("chains") or []
    a.unmatchable = doc.get("unmatchable")
    if a.unmatchable is None:
        # runs recorded before the annotation existed: the condition is
        # derivable from the capacities + workload lengths
        a.unmatchable = {w["id"]: aligned for w, aligned
                         in degenerate_workloads(a.caps, a.workloads,
                                                 flat_replay(a))}
    return a


def _cell_key(row: Dict[str, Any]) -> Tuple[Any, str, int]:
    return (row.get("workload"), row.get("profile"), int(row["conc"]))


def _resume_doc(path: str) -> Optional[Dict[str, Any]]:
    """A --resume payload read EARLY (defaults come from the experiment being
    continued): JSON path, bare stamp, or None when neither resolves yet
    (load_resume does the loud version, including the salvage fallback)."""
    cand = Path(str(path))
    if not cand.is_file() and "/" not in str(path):
        cand = RUNS / ("e2e-capacity-%s.json" % path)
    try:
        return json.loads(cand.read_text(encoding="utf-8"))
    except Exception:                                # noqa: BLE001
        pass
    if "/" not in str(path) and not str(path).endswith(".json"):
        # a run IS its per-scenario files now: a bare stamp resolves
        # through their merged payload (read-only; load_resume stays the
        # loud version with the salvage fallback)
        merged = _merge_scenario_files(str(path))
        return merged[0] if merged else None
    return None


def _payload_turns(path: str) -> int:
    """Turn count of a --resume payload (1 for runs recorded before the
    conversation model).  Read-only; load_resume reports the real errors."""
    try:
        doc = json.loads(Path(path).read_text(encoding="utf-8"))
    except Exception:                                # noqa: BLE001
        return 1
    turns = int(doc.get("turns") or 0)
    if turns:
        return turns
    # a payload that predates the top-level field still records it per workload
    rounds = [int((w or {}).get("turns") or 0)
              for w in (doc.get("workloads") or {}).values()]
    rounds = [r for r in rounds if r >= 1]
    return max(rounds) if rounds else 1


_WAVE_RE = re.compile(
    r"^kvpress-cap-(\d{8}-\d{6})-(.+)-(ch\d+)-c(\d+)k(-?\d+)"
    r"(?:-r(\d+))?-(\d{8}-\d{6})\.analysis\.json$")
_WARM_RE = re.compile(
    r"^kvpress-cap-(\d{8}-\d{6})-(.+)-(ch\d+)-w(\d+)(?:t(\d+))?"
    r"-\d{8}-\d{6}\.analysis\.json$")


def salvage_from_analysis(args, stamp: str) -> Optional[Dict[str, Any]]:
    """Rebuild the cells of a run that died before it wrote its JSON.

    The evidence never lived in that JSON: every completed wave -- and every
    warm round -- wrote its own `kvpress-cap-*.analysis.json` the moment it
    finished.  The label re-states the plan coordinates (workload, chain,
    conc, K), and parse_measurement + summarise_cell turn the files back into
    exactly the cell rows a bundle would have carried.  Which deployments a
    wave belongs to is re-derived from the SAME resolve_warm the planner used
    (a wave is shared by precisely the profiles whose K it equals), so a
    salvaged run skips exactly the cells -- and only the cells -- that really
    completed.  Returns None when the stamp owns no wave files at all."""
    waves: Dict[Tuple[str, str, int, int], List[Tuple[int, Path]]] = {}
    warms: Dict[Tuple[str, str], List[Tuple[int, int, Path]]] = {}
    endpoints: set = set()
    for f in sorted(RUNS.glob("kvpress-cap-%s-*.analysis.json" % stamp)):
        m = _WAVE_RE.match(f.name)
        if m:
            _st, wid, cid, conc, k, rep, _ts = m.groups()
            waves.setdefault((wid, cid, int(conc), int(k)),
                             []).append((int(rep or 0), f))
            continue
        m = _WARM_RE.match(f.name)
        if m:
            _st, wid, cid, off, turn, = m.groups()
            warms.setdefault((wid, cid),
                             []).append((int(off), int(turn or 1), f))
    if not waves:
        return None
    cells: Dict[str, Any] = {}
    skipped: List[str] = []
    log("[capacity] salvage：在 runs/ 找到 stamp %s 的 %d 个波文件 / %d 个"
        "预热文件" % (stamp, sum(len(v) for v in waves.values()),
                    sum(len(v) for v in warms.values())))
    for (wid, cid, conc, k), rep_files in sorted(waves.items()):
        wl = (args.workloads or {}).get(wid)
        if not wl:
            skipped.append("%s/c%d（负载不在本次网格里）" % (wid, conc))
            continue
        if getattr(args, "flat", False):
            profiles = ["live"]
        else:
            pr = row_footprint(wl)
            prof_pool = getattr(args, "plan_profiles", None) or args.profiles
            profiles = [pf for pf in prof_pool
                        if resolve_warm(args, pf, conc, pr) == k]
            if not profiles:            # e.g. a nocache wave (k is always 0)
                profiles = [pf for pf in prof_pool
                            if pf == "nocache" and k == 0]
        if not profiles:
            if getattr(args, "flat", False):
                # flat direct-run: K is the concurrency itself (or 0 single
                # shot) and there is exactly one deployment; trust the wave
                profiles = ["live"]
            else:
                skipped.append("%s/%s/c%d（没有任何档位的 K=%d；若崩溃那次是"
                               "直跑，请加 --flat）" % (wid, cid, conc, k))
                continue
        measures = [parse_measurement(f, k) for _r, f in
                    sorted(rep_files, key=lambda x: x[0])]
        measures = [m for m in measures if m.get("requests")]
        if not measures:
            skipped.append("%s/%s/c%d（分析文件不可读）" % (wid, cid, conc))
            continue
        endpoints.update(str((m.get("endpoint") or ""))
                         for m in measures if m.get("endpoint"))
        warm_runs = []
        for off, turn, wf in sorted(warms.get((wid, cid), [])):
            if off >= max(k, 0):
                continue                 # this cell only reads rows < K
            try:
                wm = parse_measurement(wf, 0 if turn == 1 else k)
            except Exception:            # noqa: BLE001
                continue
            warm_runs.append({"n": wm.get("requests"), "offset": off,
                              "ttft_mean_ms": wm.get("ttft_mean_ms"),
                              "requests": wm.get("requests"),
                              "tier_counts": wm.get("tier_counts"),
                              "false_hits": wm.get("false_hits"),
                              "analysis_path": wm.get("analysis_path")})
        merged = _merge_repeats(measures)
        for pf in profiles:
            cell = cell_name(wl, pf, conc)
            row = summarise_cell(cell, pf, wl.get("scenario"), conc, k,
                                 warm_runs, merged, workload=wid,
                                 chain=cid, shared_by=len(profiles),
                                 inherited=False)
            row["rep_kinds"] = ["salvaged"] * len(measures)
            cells[cell] = row
    for why in skipped:
        log("[capacity] salvage 跳过：%s" % why)
    if not cells:
        return None
    ep = sorted(endpoints)
    doc = {
        "schema": SCHEMA, "version": "1.0", "stamp": stamp,
        "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "config": str(args.config) if args.config else None,
        # real identity check: the endpoint the waves actually ran against
        "endpoint": ep[0] if len(ep) == 1 else (args.endpoint or ""),
        "engine": args.caps.get("engine"),
        "mode": args.mode,
        "workloads": {w: dict(v) for w, v in (args.workloads or {}).items()},
        "concurrency": list(args.concurrency or []),
        "profiles": list(args.profiles or []),
        "capacities": {t: args.caps.get(t) for t in
                       ("device_tokens", "host_tokens", "storage_tokens")},
        "capacity_source": args.capacity_source,
        "safety": args.safety, "flat": bool(getattr(args, "flat", False)),
        "capacity_override": args.capacity or None,
        "turns": int(getattr(args, "turns", None) or 1),
        # replay waves recorded continuation in their run config; everything
        # written before the mode exists is dataset by definition
        "continuation": "replay" if any(
            (c.get("measure") or {}).get("continuation")
            for c in cells.values()) else "dataset",
        "label": "", "salvaged": True,
        "cells": cells,
    }
    log("[capacity] salvage：从崩溃运行 %s 的 %d 个完成波 + %d 个预热文件"
        "重建了 %d 格（endpoint %s）；本次将跳过这些格，其余重测"
        % (stamp, len(waves), sum(len(v) for v in warms.values()),
           len(cells), doc["endpoint"]))
    return doc


def _merge_scenario_files(tok: str):
    """Every per-scenario file of one run, merged back into a whole.

    A run IS its scenario files now; `--resume <stamp-or-stem>` therefore
    collects `e2e-capacity-<tok>*.json`, drops legacy facets (`split_of`)
    and foreign schemas, and unions their cells/workloads.  Legacy single
    bundles match the same glob and need no special case: one file, one
    doc.  Metadata comes from the file that measured the most cells.
    """
    docs = []
    for c in [RUNS / ("e2e-capacity-%s.json" % tok)] + sorted(
            RUNS.glob("e2e-capacity-%s-*.json" % tok)):
        if not c.is_file():
            continue
        try:
            d = json.loads(c.read_text(encoding="utf-8"))
        except Exception:                             # noqa: BLE001
            continue
        if d.get("split_of") or d.get("kind") == "compare":
            continue
        if not str(d.get("schema", "")).startswith(
                "kvpress.e2e.capacity-sweep/"):
            continue
        docs.append((c, d))
    if not docs:
        return None
    if len(docs) == 1:
        c, d = docs[0]
        return d, c                        # same (doc, path) shape as below
    doc = dict(max(docs, key=lambda t: len(t[1].get("cells") or {}))[1])
    cells, wls = {}, {}
    for _, d in docs:
        wls.update(d.get("workloads") or {})
        cells.update(d.get("cells") or {})
    doc["workloads"] = wls
    doc["cells"] = cells
    doc["scenario_set"] = sorted(wls) or sorted(
        {(c or {}).get("workload") or "" for c in cells.values()} - {""})
    path = min((c for c, _ in docs), key=lambda p: p.name)
    log("[capacity] --resume 合并 %d 份按场景结果文件：%s"
        % (len(docs), "、".join(sorted(c.name for c, _ in docs))))
    return doc, path


def load_resume(args) -> None:
    """`--resume <run>`: continue an existing run instead of repeating it.

    Cells that already have a measurement are carried over untouched; only
    the missing ones (a concurrency point that was left out, a workload or a
    tier added later) get executed, and the report is rewritten under the
    SAME stamp so the series keeps one entry per experiment.

    Carrying data over is only honest when both halves describe the same
    experiment, so the capacity regime is compared field by field and a
    difference is refused rather than silently blended: mixing two K
    derivations, two endpoints or flat with tiered into one ladder would
    produce a curve that no single engine configuration ever produced.
    """
    salvaged = False
    doc = None
    path = Path(str(args.resume))
    tok = str(args.resume)
    if not path.is_file() and "/" not in tok and not tok.endswith(".json"):
        merged = _merge_scenario_files(tok)
        if merged is not None:
            doc, path = merged
    if doc is None and not path.is_file():
        # no bundle JSON -- typical after a crash (or Ctrl-C) mid-run: the
        # per-chain checkpoint covers NEW crashes, but a run killed before
        # this feature, or between checkpoint and first chain, leaves only
        # the wave files.  Rebuild the run from them instead of refusing.
        m = re.search(r"\d{8}-\d{6}", str(args.resume))
        doc = salvage_from_analysis(args, m.group(0)) if m else None
        if doc is None:
            if m and list(RUNS.glob("kvpress-cap-%s-*.analysis.json"
                                    % m.group(0))):
                _die("salvage 没能认下 stamp %s 的任何波文件：上方给出了每格"
                     "的跳过理由。最常见的是负载口径不一致（--scenario/"
                     "--turns/--dataset 必须与崩溃那次相同）"
                     % m.group(0))
            _die("--resume 找不到运行文件：%s（给 JSON 路径或 stamp，或"
                 "崩溃运行的 stamp -- 有 kvpress-cap-<stamp>-* 分析文件即可"
                 "salvage）" % args.resume)
        salvaged = True
    elif doc is None:
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:                      # noqa: BLE001
            _die("--resume 读不了 %s：%s" % (path, exc))
    if not str(doc.get("schema", "")).startswith("kvpress.e2e.capacity-sweep/"):
        _die("%s 不是 capacity-sweep 的运行 JSON" % path.name)
    if salvaged:
        # the waves ARE the record: salvage rebuilt the regime from their
        # run configs (--prefix-ids or not).  the pre-load default cannot
        # know -- adopt what the evidence says before the gate compares
        args.continuation = (str(doc.get("continuation") or "")
                             or args.continuation)
    if doc.get("kind") == "compare":
        _die("%s 是对比报表，不能被补跑" % path.name)
    if doc.get("split_of"):
        _die("%s 是按场景切分的数据切面（split_of=%s），不能作补跑起点；"
             "请用完整 bundle：--resume %s"
             % (path.name, doc["split_of"],
                str(doc["split_of"]).replace("e2e-capacity-", "", 1)))
    # carried rows are keyed by (workload, profile, conc); a run written under
    # the old vocabulary would otherwise never match the plan and every cell
    # would be re-measured while the stale-named one is merged in as a duplicate
    before = {c.get("profile") for c in (doc.get("cells") or {}).values()}
    normalise_doc_profiles(doc)
    after = {c.get("profile") for c in (doc.get("cells") or {}).values()}
    if before != after:
        log("NOTE: 沿用格的档位名已按当前词表归一：%s → %s"
            % ("、".join(sorted(before)), "、".join(sorted(after))))
    old_rows = [r for r in (doc.get("cells") or {}).values()
                if (r.get("measure") or {}).get("requests")]
    if not old_rows:
        _die("%s 没有可沿用的测量（0 格）" % path.name)

    bad: List[str] = []
    if doc.get("endpoint") != args.endpoint:
        bad.append("端点 %s → %s" % (doc.get("endpoint"), args.endpoint))
    if bool(doc.get("flat")) != bool(args.flat):
        bad.append("形态 %s → %s" % ("分层" if doc.get("flat") else "直跑",
                                  "分层" if args.flat else "直跑"))
    if float(doc.get("safety") or 0) != float(args.safety):
        bad.append("安全系数 %s → %s" % (doc.get("safety"), args.safety))
    if (doc.get("capacity_override") or None) != (args.capacity or None):
        bad.append("容量覆盖 %s → %s"
                   % (doc.get("capacity_override"), args.capacity))
    old_npl = int(doc.get("new_prompt_tokens") or 0)
    if old_npl != int(getattr(args, "new_prompt_tokens", 0) or 0):
        bad.append("每轮新增提示词 %d → %d（前缀形状不同，两套格子不在同一条"
                   "曲线上）" % (old_npl,
                                int(getattr(args, "new_prompt_tokens", 0)
                                    or 0)))
    old_warm = bool(doc.get("warmup", True))
    if old_warm == bool(getattr(args, "no_warmup", False)):
        bad.append("预热口径 %s → %s（不预热的全量重算与预热阶梯不在同一条"
                   "曲线上）" % ("预热" if old_warm else "不预热",
                               "不预热" if args.no_warmup else "预热"))
    old_cont = str(doc.get("continuation") or "dataset")
    if old_cont != str(getattr(args, "continuation", "dataset")):
        bad.append("续写口径 %s → %s（replay 的命中比 dataset 深一整轮，"
                   "两套口径的格子不在同一条曲线上）"
                   % (old_cont, getattr(args, "continuation", "dataset")))
    old_caps = doc.get("capacities") or {}
    for tier in ("device_tokens", "host_tokens", "storage_tokens"):
        if old_caps.get(tier) != args.caps.get(tier):
            bad.append("%s %s → %s" % (tier, old_caps.get(tier),
                                       args.caps.get(tier)))
    for row in old_rows:
        wid = row.get("workload")
        wl = (args.workloads or {}).get(wid)
        if not wl:
            continue
        m = row.get("measure") or {}
        # the recorded number is the RECORDED round's prompt (M+(K-1)N), not
        # the workload's base M: comparing it against wl["prompt"] made every
        # multi-round resume look like a changed experiment
        old_pr = int(m.get("prompt_tokens") or 0)
        want_pr = measured_prompt(wl) if old_pr else 0
        if old_pr and want_pr and old_pr != want_pr:
            bad.append("负载 %s 的前缀长度 %d → %d"
                       % (wid, old_pr, want_pr))
    if salvaged:
        log("NOTE: salvage 沿用格的容量按本次 detect 记录（崩溃运行没有 bundle "
            "可对照）；端点与前缀口径已按分析文件逐项核对")
    if bad:
        _die("无法补跑 %s：口径已变（%s）。把两套阈值/两台引擎并到一条阶梯上会"
             "得到任何一次引擎配置都没真正跑出来的曲线；请开一次新的运行，"
             "再在浏览器页做跨运行对比" % (path.name, "；".join(bad)))

    old_ev = (doc.get("capacities") or {}).get("version")
    if old_ev and str(old_ev) != str(args.caps.get("version") or ""):
        log("NOTE: 沿用格的引擎版本是 %s，本次是 %s（容量口径一致，K 不受影响）"
            % (old_ev, args.caps.get("version")))
    reps = max(1, int(args.repeats))
    thin = [r for r in old_rows if len(r.get("rep_kinds") or []) < reps]
    if thin and reps > 1:
        log("NOTE: %d 个沿用格的重复波少于本次要求的 %d 次，不补测重复波；"
            "要重测请开新运行" % (len(thin), reps))

    # merging into an existing run must not spawn a second file next to it:
    # the file being resumed is the run's identity (the viewer lists it)
    _slug = run_slug(getattr(args, "run_label", None))
    if salvaged:
        # the crashed run never wrote a bundle, so there is nothing to keep
        # the old name for: the stamp (what the wave files carry) + this
        # run's label is the identity a fresh run would have produced
        args.out_stem = "e2e-capacity-%s%s" % (
            doc.get("stamp"), ("-" + _slug) if _slug else "")
    else:
        # the resumed file IS the run's identity; under the per-scenario
        # naming its BASE (stem without the combo/scenario segments) is what
        # out_stem must pin, so the merge lands on the same family
        args.out_stem = _base_stem_of(
            path.stem, sorted(doc.get("scenario_set")
                              or (doc.get("workloads") or {})))
        if _slug and not args.out_stem.endswith("-" + _slug):
            log("NOTE: 本次 --run-label=%s 与文件名后缀不一致 —— 合并后的报告仍"
                "写回 %s*.json 这一族（运行身份不变），新名字只进报表标题与"
                " JSON 的 label 字段"
                % (args.run_label, args.out_stem))
    args.resume_stamp = str(doc.get("stamp") or path.stem.replace(
        "e2e-capacity-", ""))
    args.resume_rows = old_rows
    args.resume_from = (list(doc.get("resumed_runs") or []) + [
        {"stamp": args.resume_stamp,
         "cells": len(old_rows),
         "at": doc.get("generated_at") or ""}])[-8:]
    if not (args.run_label or ""):
        args.run_label = doc.get("label") or ""


def normalise_doc_profiles(doc: Dict[str, Any]) -> Dict[str, Any]:
    """Rewrite the retired profile spellings (hbm / l2 / l3 / dev) in a loaded
    payload to the current keys, so one renderer serves both generations.
    Cell NAMES keep their old text (they are evidence labels); only the
    profile field used for lookups is mapped."""
    # In stored cell names the bare `storage` / `l3` tokens always meant the
    # CUMULATIVE ladder (device+host+storage); on the command line the same
    # bare token means the device+storage deployment.  Two maps, no ambiguity.
    if doc.get("profiles"):
        doc["profiles"] = sorted(
            {CELL_PROFILE_MAP.get(p, p) for p in doc["profiles"]},
            key=lambda x: (list(PROFILE_ORDER) + ["live"]).index(x))
    for c in (doc.get("cells") or {}).values():
        c["profile"] = CELL_PROFILE_MAP.get(c.get("profile"),
                                           c.get("profile"))
    return doc


def backfill_evidence(doc: Dict[str, Any]) -> int:
    """Recover per-row evidence for payloads written before it was stored, and
    re-derive the counts from it.  Offline reads of the analysis/result files
    this run already wrote -- no engine traffic.

    Returns how many cells' counts changed.  `mixed` rows are why this
    matters: they used to count as misses, which understated the L2/L3 lines.
    """
    # payloads recorded before the per-row evidence was stored: recover the
    # tier split (so hit accounting is exact for `mixed` rows) and the
    # per-request latencies (so the HBM+L3 line can be modelled at all).
    # Offline reads of the files this run already wrote -- no engine traffic.
    for c in (doc.get("cells") or {}).values():
        m = c.get("measure") or {}
        ap = m.get("analysis_path") or ""
        f = next((x for x in ([Path(ap), ROOT / ap, RUNS / Path(ap).name]
                              if ap else []) if x.is_file()), None)
        if f is not None and not m.get("row_components"):
            try:
                attribs = (json.loads(f.read_text(encoding="utf-8"))
                           .get("attributions") or [])
            except Exception:                        # noqa: BLE001
                attribs = []
            if attribs:
                m["row_components"] = [
                    {t: int(at.get(t) or 0) for t in LAYER_ORDER}
                    for at in attribs]
        if not m.get("row_ttft"):
            rp = m.get("result_path")
            rpath = (Path(rp) if rp and Path(rp).is_absolute()
                     else (ROOT / rp if rp else None))
            if rpath is not None and rpath.is_file():
                try:
                    m["row_ttft"] = [
                        x.get("ttft_ms") for x in
                        (json.loads(rpath.read_text(encoding="utf-8"))
                         .get("samples") or [])]
                except Exception:                    # noqa: BLE001
                    pass
    # re-derive the counts the payload stored whenever better evidence is now
    # available: the stored number was produced by the accounting of the run's
    # own day (e.g. `mixed` rows once counted as misses)
    changed = 0
    for c in (doc.get("cells") or {}).values():
        m = c.get("measure") or {}
        if not m.get("row_components"):
            continue
        hits = _hits(m, c["profile"])
        beyond = _beyond(m, c["profile"])
        req = int(m.get("requests") or 0)
        if hits != c.get("hits") or beyond != c.get("beyond"):
            c["hits"], c["beyond"] = hits, beyond
            c["nohit"] = max(0, req - hits)
            c["all_served"] = hits >= req > 0
            changed += 1
    return changed


def render_only(json_path: Path) -> int:
    if not json_path.is_file():
        _die("render-only: file not found: %s" % json_path)
    doc = json.loads(json_path.read_text(encoding="utf-8"))
    if not str(doc.get("schema", "")).startswith(
            "kvpress.e2e.capacity-sweep/"):
        _die("render-only: %s is not a capacity-sweep JSON" % json_path)
    if doc.get("split_of"):
        _die("render-only: %s 是数据切面，渲染请用完整 bundle（%s）"
             % (json_path.name, doc["split_of"]))
    stamp = doc.get("stamp") or json_path.stem.replace("e2e-capacity-", "")
    normalise_doc_profiles(doc)
    args = _args_from_doc(doc)
    # re-rendering rewrites THIS run's per-scenario files: the run's own
    # stem is rebuilt from stamp+label (custom --out-stem runs are handled
    # below by trimming the scenario segments off the given filename)
    args.run_label = doc.get("label")
    args.out_stem = None
    stale = 0
    for w in (doc.get("workloads") or {}).values():
        # a payload written before the round count reached the display name
        # still records `turns`; the reader needs to know which round the curve
        # is, so the label is recomputed exactly like a fresh run would
        want = workload_label(w.get("scenario"), int(w.get("prompt") or 0),
                              int(w.get("decode") or 0), turns_of(w))
        if want and w.get("label") != want:
            w["label"] = want
            stale += 1
    recounted = backfill_evidence(doc)
    # the engine/detect card: payloads written before it was stored get it from
    # the analysis files their cells point at, and it is persisted so the
    # browser pages (which cannot read analyses) show the same card
    found = doc.get("detection") or rs.find_detection(doc)
    recorded = bool(found) and not doc.get("detection")
    if recorded:
        doc["detection"] = found
        log("[capacity] 从本运行的 analysis 回补引擎探测结果（引擎/每层容量）")
    if stale or recounted or recorded:
        # the payload stores what its own build believed; --render-only and --resume
        # read it back, so a report that disagrees with its own JSON is a trap
        json_path.write_text(json.dumps(doc, ensure_ascii=False, indent=2)
                             + "\n", encoding="utf-8")
    if stale:
        log("[capacity] 按当前口径重写负载标签并存回：%d 个（补上轮数与被记录的"
            "那一轮）" % stale)
    if recounted:
        log("[capacity] 按逐请求证据重算命中数：%d 格（mixed 行此前被算作未命中）"
            % recounted)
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
    wls = doc.setdefault("workloads", {})
    for c in cells:
        wid = c.get("workload") or ""
        if wid and wid not in wls:
            # pre-workload payloads: synthesise the workload record from
            # its cells so naming and rendering have what they need
            pr = int(c.get("per_request") or args.per_request_tokens)
            wls[wid] = {"id": wid, "label": wid,
                        "scenario": c.get("scenario"),
                        "prompt": pr, "decode": int(c.get("decode") or 0)}
    args.workloads = wls
    set_wids = sorted(doc.get("scenario_set") or wls)
    # identity is by RESOLVED path: a relative invocation of an already
    # migrated file must not read as "some other file" and delete itself
    paths = run_files(args, stamp, set_wids)
    here = json_path.resolve()
    if here not in {p.resolve() for p in paths.values()}:
        args.out_stem = _base_stem_of(json_path.stem, set_wids)
        paths = run_files(args, stamp, set_wids)
    written = []
    for wid, jp in sorted(paths.items()):
        cells_w = [c for c in cells if (c.get("workload") or "") == wid]
        if not cells_w:
            continue
        args_w = _args_scoped(args, wid)
        scope = "%s/%s" % (stamp, _wid_slug(wid))
        p = payload_for(doc, wid)
        p["charts"] = []
        jp.write_text(json.dumps(p, ensure_ascii=False, indent=2)
                      + "\n", encoding="utf-8")
        written.append(jp.name)
        log("[capacity] re-rendered: %s" % jp.name)
    if not written:
        _die("render-only: JSON has no cells")
    if here not in {p.resolve() for p in paths.values()}:
        # the input was the legacy combined bundle: the per-scenario files
        # just written supersede it
        for old in (json_path, json_path.with_suffix(".md")):
            if old.is_file():
                old.unlink()
                log("[capacity] 旧合并文件已移除: %s（按场景文件取代）"
                    % old.name)
    vw.clean_runs_facets(json_path.parent)
    return 0


def _base_stem_of(stem: str, wids: List[str]) -> str:
    """Recover the run stem from a per-scenario filename: trim the own
    scenario tail, then the M+N combo segment."""
    for w in sorted(wids, key=len, reverse=True):
        suf = "-" + _wid_slug(w)
        if stem.endswith(suf):
            stem = stem[:-len(suf)]
            break
    combo = "+".join(_wid_slug(w) for w in sorted(wids))
    if len(wids) > 1 and stem.endswith("-" + combo):
        stem = stem[:-len("-" + combo)]
    return stem


# --------------------------------------------------------------------- main --
def _parse_unit_tokens(raw: str) -> List[Tuple[Optional[str], int, int]]:
    """--scenario accepts two forms, mixable in one comma list:

        coding, agent            predefined scenarios (own lengths)
        56001+700                a custom workload: 56001 prompt tokens
                                 plus 700 decode tokens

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
    conc_list = (sorted({max(1, int(c)) for c in
                         cb.parse_int_list("concurrency", args.concurrency)})
                 if args.concurrency is not None else None)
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
        rounds = int(getattr(args, "turns", None) or DEFAULT_TURNS)
        wid = workload_id(scen, pr, dec, rounds,
                          int(getattr(args, "new_prompt_tokens", 0) or 0))
        npl = int(getattr(args, "new_prompt_tokens", 0) or 0)
        workloads[wid] = {"id": wid, "scenario": scen, "label":
                          workload_label(scen, pr, dec, rounds, npl),
                          "prompt": pr, "decode": dec, "turns": rounds,
                          "new_prompt": npl}
    args.workloads = workloads
    # the longest workload drives the plan cost and the default K line
    args.per_request_tokens = max(row_footprint(w)
                                  for w in workloads.values())
    first = next(iter(workloads.values()))
    args.scenario_prompt = first["prompt"]
    args.scenario_decode = first["decode"]


def plan_cost(args, cells: Sequence[Dict[str, Any]],
              chains: Sequence[Dict[str, Any]]) -> Dict[str, int]:
    """Plan totals under the chain strategy and under the naive one (reset +
    re-warm per cell), so --plan can show what chaining buys.

    Cold rows are re-prefilled at the engine's measured serial prefill rate
    (5.17k tok/s on ai4090, 2026-12-08: concurrency does NOT speed prefill up
    -- chunked prefill is serial); hit rows only restore KV (~20k tok/s from
    host).  Waves are charged their own rows; the 35s per reset is the
    documented settle+purge+grace floor, never shortened to save time.
    """
    reps = max(1, int(args.repeats))

    def step_tokens(wl: Dict[str, Any], st: Dict[str, Any]) -> int:
        """What one step asks the engine to compute: its own prompt length
        plus the tokens it decodes.  With a conversation each round has its
        own length (M, M+N, ...), so pricing rows at a single average would
        under-count the warming rounds -- which is most of the work."""
        pr = int(st.get("prompt_tokens") or wl["prompt"])
        dec = int(st.get("decode_tokens")
                  or (1 if st.get("kind") == "warm" else wl["decode"]))
        return int(st["n"]) * (pr + dec)

    out = {"cold_rows": 0, "hit_rows": 0, "waves": 0, "purges": 0,
           "l3_clears": 0, "cold_tokens": 0, "hit_tokens": 0,
           "naive_cold_rows": 0, "naive_hit_rows": 0, "naive_waves": 0,
           "naive_purges": 0, "naive_cold_tokens": 0}
    for ch in chains:
        wl = args.workloads[ch["workload"]]
        foot = row_footprint(wl)          # what one row costs in the recorded round
        if ch.get("flat_conv"):
            # replay chain: one purge; each cell re-walks its rows at this
            # concurrency, but rows an earlier cell already warmed come back
            # as restores (~20k tok/s), not prefill.  What is genuinely cold
            # is the frontier's growth: conc - previous conc rows.
            prev_c = 0
            out["purges"] += 1
            for entry in ch["cells_seq"]:
                c = entry["conc"]
                walk = 0                   # what one row costs across the
                for r in entry["rounds"]:  # cell's warm rounds (sent prompt
                    if r:                  # + decoded answer, every round)
                        st0 = r[0]
                        walk += int(st0.get("prompt_tokens")
                                    or wl["prompt"]) \
                            + int(st0.get("decode_tokens") or wl["decode"])
                fresh = max(0, c - prev_c)
                out["cold_rows"] += fresh
                out["cold_tokens"] += fresh * walk
                out["hit_rows"] += min(prev_c, c)
                out["hit_tokens"] += min(prev_c, c) * walk
                prev_c = max(prev_c, c)
                nrec = len(entry.get("waves") or [entry["wave"]])
                out["waves"] += nrec + (reps - 1 if entry["wave"]["in_place"]
                                        else 0)
                out["hit_rows"] += c * nrec * reps
                out["hit_tokens"] += c * nrec * reps * foot
            continue
        for st in ch["warms"]:
            # every warm row is a first touch: full prefill, no restore
            out["cold_tokens"] += step_tokens(wl, st)
        out["cold_rows"] += ch["warm_rows"]
        out["purges"] += 1
        for w in ch["waves"]:
            out["waves"] += 1
            if w["step"].get("clear_l3"):
                # the cost is one detect + one POST, but it is a real engine
                # call in front of the wave, so it is counted and priced
                out["l3_clears"] += 1
            out["cold_rows"] += max(0, w["c"] - w["k"])
            out["hit_rows"] += min(w["k"], w["c"])
            out["cold_tokens"] += max(0, w["c"] - w["k"]) * foot
            out["hit_tokens"] += min(w["k"], w["c"]) * foot
            if w["in_place"]:
                out["waves"] += reps - 1
                out["hit_rows"] += (reps - 1) * w["c"]
                out["hit_tokens"] += (reps - 1) * w["c"] * foot
            out["purges"] += len(w["redos"])
            out["waves"] += len(w["redos"])
            for unit in w["redos"]:
                # a redo is a fresh chain unit: purge, re-warm cold, then the
                # same split of hit rows and cold tail
                out["cold_tokens"] += sum(step_tokens(wl, st)
                                          for st in unit["warms"])
                out["cold_tokens"] += max(0, w["c"] - w["k"]) * foot
                out["hit_tokens"] += min(w["k"], w["c"]) * foot
    for cell in cells:
        # hand-built cell lists (tests, older callers) may not name a workload
        wl = args.workloads.get(cell.get("workload") or "") or {}
        foot = row_footprint(wl) if wl else 0
        out["naive_purges"] += 1
        out["naive_waves"] += 1
        out["naive_cold_rows"] += cell["conc"]          # warm + cold tail
        out["naive_cold_tokens"] += cell["conc"] * foot
        out["naive_hit_rows"] += 0
    return out


def _kvpress_recommend(args, wl, replay_path):
    """The recommended ladder for one workload, asked of `kvpress detect`
    as a subprocess (the same call boundary every other kvpress feature
    crosses: argv in, JSON out -- e2e imports nothing from kvpress_pkg).
    replay_path replays the detection this plan already read, so the ladder
    and the plan agree without a second probe and without any network."""
    argv = [str(KVPRESS), "detect", "--endpoint", args.endpoint or "-",
            "--prompt-tokens", str(wl["prompt"]),
            "--decode-tokens", str(wl["decode"]),
            "--turns", str(turns_of(wl)),
            "--new-prompt-tokens", str(int(wl.get("new_prompt") or 0)),
            "--safety", "%g" % float(args.safety),
            "--concurrency", ",".join(str(c) for c in args.concurrency),
            "--json"]
    if replay_path:
        argv += ["--from-analysis", str(replay_path)]
    try:
        proc = subprocess.run(argv, capture_output=True, text=True,
                              timeout=60)
        return (json.loads(proc.stdout) or {}).get("recommend") \
            if proc.returncode == 0 else None
    except (OSError, ValueError, subprocess.TimeoutExpired):
        return None


def _ladder_issues_zh(findings):
    """The Chinese voice of kvpress detect's review findings -- the grading
    itself happens inside kvpress (detect grades with the same function it
    recommends with); this only words the findings for the plan."""
    issues = []
    for f in findings:
        if f["kind"] == "interval":
            issues.append("%s 收益区间 %d-%d 只有 %d 点（建议 ≥%d）"
                          % (f["tier"], f["lo"], f["hi"], f["have"],
                             f["need"]))
        elif f["kind"] == "below":
            issues.append("%s 拐点 %d 之前没有样本" % (f["tier"], f["knee"]))
        elif f["kind"] == "above":
            issues.append("%s 拐点 %d 之后没有样本" % (f["tier"], f["knee"]))
        else:
            issues.append("%s 拐点 %d 之外只有 %d 个降段样本（建议 ≥%d，"
                          "否则看不到越界后的劣化斜率）"
                          % (f["tier"], f["knee"], f["have"], f["need"]))
    return issues


def _guarantees_zh(rows):
    """What a passed review verified -- printed so the ✓ enumerates its
    guarantees instead of reading like "equals the recommended ladder"."""
    parts = []
    for r in rows:
        seg = "%s 区间 %d-%d 内 %d 点（拐点上下 %d/%d）" % (
            r["tier"], r["band"][0], r["band"][1], len(r["inside"]),
            r["bracket"][0], r["bracket"][1])
        if "tail" in r:
            seg += "，最后拐点外降段 %d 点" % r["tail"]
        parts.append(seg)
    return " · ".join(parts)


def _log_recommended_ladders(args) -> None:
    """Recommended sampling points per workload, obtained by INVOKING
    `kvpress detect --json`.  Works for --dry-run (caps fresh from the live
    probe) and --plan (caps from the cached detect): both stash the
    detection document, and the call replays it via --from-analysis --
    the plan never touches the engine for a ladder it can be handed."""
    if args.caps.get("device_tokens") is None or not _DETECT_DOC:
        log("# 推荐采样点：容量未知（没有 detect 文档可回放），跳过；"
            "--dry-run 现场探测（只读）或跑一场真实扫描后就有")
        return
    replay = None
    try:
        with tempfile.NamedTemporaryFile(
                "w", suffix=".analysis.json", delete=False) as tf:
            json.dump({"detection": _DETECT_DOC}, tf)
            replay = tf.name
    except OSError:
        replay = None
    try:
        log("# 推荐采样点（kvpress detect 现算；可直接抄进 --concurrency）")
        for wl in args.workloads.values():
            rec = _kvpress_recommend(args, wl, replay)
            if not rec or int(rec.get("footprint_tokens") or 0) <= 0:
                continue     # a placeholder workload says nothing about
                             # geometry; the workloads with one print below
            sat = rec["saturation"]
            bands = rec["benefit_intervals"]
            log("#   %s 足迹 %s tok · K device=%s host=%s storage=%s"
                " · 推荐 %s"
                % (wl["id"], _thousands(rec["footprint_tokens"]),
                   sat["device"] if sat["device"] is not None else "--",
                   sat["host"] if sat["host"] is not None else "--",
                   "∞" if bands.get("storage") else "未挂载",
                   ",".join(str(p) for p in rec["concurrency"])))
            rv = rec.get("review") or {}
            issues = _ladder_issues_zh(rv.get("findings") or [])
            gsum = _guarantees_zh(rv.get("guarantees") or [])
            log("#     本次 %s：%s"
                % (",".join(str(c) for c in args.concurrency),
                   ("保证达标 ✓（指逐条满足推荐的采样保证，不要求与推荐"
                    "点逐点相同）：" + gsum) if not issues
                   else "；".join(issues)))
    finally:
        if replay:
            try:
                os.unlink(replay)
            except OSError:
                pass


def _print_plan(args, cells: Sequence[Dict[str, Any]],
                    steps: Sequence[Dict[str, Any]],
                    chains: Sequence[Dict[str, Any]]) -> None:
    log("# plan: %d cells · %d steps · %d measured waves"
        % (len(cells), len(steps), sum(1 for s in steps
                                       if s["kind"] == "measure")))
    log("# endpoint : %s" % (args.endpoint or "-"))
    log("# engine   : %s %s" % (args.caps.get("engine") or "-",
                                args.caps.get("version") or ""))
    log("# capacity : %s" % args.capacity_source)
    for tier in ("device", "host"):
        tok = args.caps.get("%s_tokens" % tier)
        log("#   %-8s %s tokens" % (tier, "未上报（无此层或开放段）"
                                    if tok is None else _thousands(tok)))
    att, bk, stok = _storage_state(args.caps)
    if not att:
        log("#   storage  未接（引擎没有这一层）")
    elif stok is not None:
        log("#   storage  已接 %s · %s tokens"
            % (bk or "？", _thousands(int(stok))))
    else:
        log("#   storage  已接 %s（后端不报总容量）" % (bk or "？"))
    custom = [w for w in args.workloads.values() if not w["scenario"]]
    log("# coverage   : %s" % (
        ("scenario（场景表长度 + %d 条自定义 <prompt>+<decode> 规格）"
         % len(custom)) if (args.mode == "scenario" and custom) else
        "scenario（长度取自场景表）" if args.mode == "scenario" else
        "manual（%s；长度 %s）" % (
            "显式给出长度" if (args.prompt_tokens or args.decode_tokens)
            else "仅给 --concurrency，长度退回默认",
            " ".join(str(w["prompt"]) + "x" + str(w["decode"])
                     for w in args.workloads.values()))))
    _log_recommended_ladders(args)
    top_c = max(args.concurrency)
    asked = getattr(args, "plan_profiles", None) or args.profiles
    if asked != args.profiles:
        log("# 本次只扩测 %s；%s 沿用已有格子"
            % ("、".join(asked),
               "、".join(x for x in args.profiles if x not in asked)))
    for wid, wl in args.workloads.items():
        # the SAME number plan_chains divides capacity by: a conversation
        # occupies its prompt plus the tokens it is generating.  Printing
        # prompt+decode here would show a K the run never used.
        pr = row_footprint(wl)
        ks = []
        for profile in asked:          # K only matters for what gets measured
            if profile == "nocache":   # nothing is ever warmed
                ks.append("%s K=0（不预热）" % dlab(profile, args))
                continue
            k = None if pr <= 0 else _profile_k(args, profile, top_c, pr)
            ks.append("%s K=%s" % (dlab(profile, args),
                                   ("0（不预热）" if profile == "nocache"
                    else ("unbounded" if k is None else k))))
        log("#   %-22s prompt %-6d decode %-5d KV %-6d | %s"
            % (wl["label"], wl["prompt"], wl["decode"],
             # what K is divided by: the recorded round's footprint
             row_footprint(wl), " · ".join(ks)))
    conv = flat_replay(args) and max(
        (turns_of(wl) for wl in args.workloads.values()), default=1) >= 2
    single_shot = max((turns_of(wl) for wl in args.workloads.values()),
                      default=1) <= 1
    log("# 形态：%s" % (
        ("直跑（默认）：replay 续写——第 t 轮前缀 = 上一轮前缀 ⊕ 引擎回吐"
         " N ⊕ 新增提示词 L（数据集连续段，本次 L=%d）；记录第 2..K 轮取"
         "均值；一条实测曲线"
         % int(getattr(args, "new_prompt_tokens", 0) or 0) if conv else
         "直跑（dataset 续写）：不折算 K、格间不复用，一条实测曲线"
         if not single_shot else
         "直跑（默认）：不折算 K、不预热，一条实测曲线")
        if args.flat else
        "分层 --tiers %s" % ",".join(args.profiles)))
    log("# 执行策略：%s" % (
        "replay 链：每个负载一次冷重置，之后每格 预热(第1..K-1轮)→记录(第K轮) "
        "按并发升序连着跑，格间不清缓存，记录波按轮次奇偶交替入场方向（偶数轮"
        "降序、奇数轮升序——每一轮都先打上一轮留在驻留尾的行）——记录轮请求的"
        "正是自己预热轮刚写进树的内容，更早格子留下"
        "的只是同会话的等深/更深副本，不改变命中深度"
        if conv else
        "每格自成一条链：格内按轮发（第 1..K-1 轮预热 → 第 K 轮记录），格与格"
        "之间一律冷重置" if getattr(args, "flat", False) and max(
            (turns_of(wl) for wl in args.workloads.values()), default=1) >= 2
        else "链式复用（并发升序、同并发按 warm 升序；warm ≥ 链内已触碰行上限"
             "则继承状态并只增量预热，否则另起一链冷重置）"))
    for ch in chains:
        wl = args.workloads[ch["workload"]]
        # with a conversation the warm rows are walked turn by turn, so the
        # step count (not just the row count) is what tells you the cost
        rounds = max(turns_of(wl) for wl in args.workloads.values()) \
            if args.workloads else 1
        warm_note = ("增量预热 %d 行" % ch["warm_rows"] if rounds == 1 else
                     "预热 %d 行×1 轮 + 记录波×%d（报告取均值）"
                     % (ch["warm_rows"], rounds - 1))
        log("#   %s [%s] 冷重置1 · %s · 波 %d"
            % (ch["id"], wl["label"], warm_note, len(ch["waves"])))
        for w in ch["waves"]:
            who = "、".join(PROFILES[parse_cell(c)[1]]["label"]
                            for c in w["cells"])
            log("#      c%-3d warm=%-4s 共享 %d 档部署(%s)%s%s"
                % (w["c"], w["k"], len(w["cells"]), who,
                   "" if w["k"] >= w["c"] else
                   "  ← 冷尾 %d 行" % (w["c"] - w["k"]),
                   " · 波前清 L3" if w["step"].get("clear_l3") else ""))
    cost = plan_cost(args, cells, chains)
    tokens = cost["cold_tokens"]
    est = (tokens / 5170.0 + cost["hit_tokens"] / 20000.0
           + cost["purges"] * 35.0 + cost.get("l3_clears", 0) * 4.0)
    log("# 执行账：冷重置 %d 次 · 冷 prefill %d 行 · 热恢复 %d 行 · "
        "测量波 %d 次 · 波前清空 L3 %d 次"
        % (cost["purges"], cost["cold_rows"], cost["hit_rows"],
           cost["waves"], cost.get("l3_clears", 0)))
    log("# 预计：≈ %s" % cb._fmt_dur(est))
    log("#           冷 prefill %s tok @5.17k tok/s + 命中恢复 %d 行 "
        "(%s tok) @20k tok/s + %d 次冷重置 ×35s · 共 %d 波（并发不加速 "
        "prefill，已实测 5.17k tok/s）"
        % (_thousands(tokens), cost["hit_rows"],
           _thousands(cost["hit_tokens"]), cost["purges"], cost["waves"]))


LABEL_SAFE_RE = re.compile(r"[^A-Za-z0-9._-]+")


def run_slug(label: Optional[str]) -> str:
    """File-name-safe form of --run-label ("a100 l1", "hicache-on/2" ->
    a100-l1, hicache-on-2)."""
    if not label:
        return ""
    return LABEL_SAFE_RE.sub("-", str(label)).strip("-.")[:48].strip("-.")


def run_stem(stamp: str, label: Optional[str] = None,
             base: Optional[str] = None) -> str:
    """`runs/<stem>.{json,md,html}` for one run.

    The label belongs in the FILE NAME, not only in the payload: a run is
    identified by what it measured ("a100-l1+l2"), and stamp-only names leave a
    folder of a dozen `e2e-capacity-2026*.json` files that nothing but opening
    the JSONs can tell apart.  A resume or --render-only passes `base` (the file it is
    continuing), so one run stays exactly one file even when the label changes.
    """
    stem = base or ("e2e-capacity-%s" % stamp)
    slug = run_slug(label)
    if base:
        # a resume or --render-only continues an EXISTING file, and that name is
        # the run's identity (--resume, --render-only and the report server all
        # point at it).  A different --run-label then updates the report's series
        # name but must not move the file, or one run ends up as two copies.
        return base
    if slug:
        stem = "%s-%s" % (stem, slug)
    return stem


def serve_report(stamp: str, args) -> Optional[int]:
    """Same detached report server as the cache-benefit series.  The printed
    URL is a DEEP LINK into the viewer (`capacity-index.html?run=<file>`):
    a finished sweep owns data, not a page -- one browser page draws every
    run and lets several sit on the same chart."""
    names = [p.name for p in run_files(args, stamp).values()]
    page = "capacity-index.html"
    if names:
        from urllib.parse import quote
        page += "?run=" + quote(min(names))
    return cb.serve_report(RUNS, page, args.serve_port, not args.no_serve)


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
                         "such as 56001+700 (default %s); named scenarios "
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
    ap.add_argument("--request-timeout", type=float, default=None,
                    metavar="SECONDS",
                    help="per-request timeout passed to kvpress (default: "
                         "kvpress's own 3600 s).  A hung request otherwise "
                         "costs an hour per cell; lower it to fail fast -- a cell "
                         "cut this way is reported as a timeout, not as a "
                         "completed wave")
    ap.add_argument("--dry-run", action="store_true",
                    help="probe the engine (read-only), print the plan "
                         "with the concurrency points in effect, and send "
                         "nothing")
    ap.add_argument("--concurrency", default=None, metavar="LIST",
                    help="comma list of concurrency points to sweep "
                         "(default: %s)"
                         % ",".join(str(c) for c in DEFAULT_CONCURRENCY))
    ap.add_argument("--warm-chunk", type=int, default=DEFAULT_WARM_CHUNK,
                    help="warm at most N prefixes per kvpress run (default 8)")
    ap.add_argument("--settle", type=int, default=5,
                    help="seconds to wait before the cold reset (default 5)")
    ap.add_argument("--grace", type=int, default=30,
                    help="seconds to wait after the cold reset (default 30;"
                         " the 12-04 probe found <30s is not reliably cold)")
    ap.add_argument("--no-warmup", action="store_true",
                    help="measure each concurrency point WITHOUT the warm "
                         "phase: one fresh wave, every row recomputed from "
                         "scratch (a cold reset runs before every point, "
                         "since a cold wave may not ride the previous "
                         "point's KV).  Implies --turns 1")
    ap.add_argument("--new-prompt-tokens", dest="new_prompt_tokens",
                    type=int, default=0, metavar="L",
                    help="new user tokens each round after the first: the "
                         "prompt of round t is [round t-1's prompt] + [the "
                         "engine's own answer of round t-1 (replayed ids)] "
                         "+ [L fresh dataset tokens].  0 (default) is the "
                         "pure answer-chaining shape.  Recorded metrics are "
                         "the MEAN over rounds 2..K (--turns 2: one warm, "
                         "one recorded -- exactly one round recorded)")
    ap.add_argument("--turns", type=int, default=None, metavar="K",
                    help="conversation rounds per cell (default 2): rounds "
                         "1..K-1 only warm the cache, round K is the recorded "
                         "one.  Round t sends prefix M+(t-1)*N and decodes N, "
                         "so the recorded request arrives with a prefix the "
                         "previous round just grew -- which is what has to "
                         "still be resident to be a hit.  Use --turns 1 for "
                         "the single-shot shape (warm the exact prefix, then "
                         "measure it)")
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
    ap.add_argument("--plan", "--dry-plan", action="store_true",
                    help=argparse.SUPPRESS)
    ap.add_argument("--refresh-detect", action="store_true",
                    help="with --plan: ask the engine what it has RIGHT "
                         "NOW (GET /server_info and /metrics only, still no "
                         "requests) instead of trusting the newest cached "
                         "detect.  Use it after restarting the server: a "
                         "plan built from a pre-restart detect sizes the "
                         "deployments against hardware that is no longer "
                         "there")
    ap.add_argument("--run-label", default=None, metavar="NAME",
                    help="name this run (e.g. hicache-on / l3-off); used as "
                         "its series name on the viewer pages (default: the "
                         "timestamp)")
    ap.add_argument("--resume", default=None, metavar="RUN",
                    help="continue an existing run (JSON path or stamp) "
                         "instead of repeating it: cells already measured are "
                         "carried over untouched and only the missing ones "
                         "(a concurrency point left out, a workload or tier "
                         "added later) are executed, into the SAME stamp.  "
                         "Refused when the capacity regime, endpoint or "
                         "flat/tiered mode differs -- that data belongs in a "
                         "new run, overlaid in the viewer")
    ap.add_argument("--render-only", type=Path, default=None, metavar="JSON",
                    help="re-render a saved run's report offline")
    args = ap.parse_args(argv)

    # Resolved before ANYTHING reads a workload: the round count is part of the
    # workload identity (cell names, capacity maths, step shapes), and a
    # resumed run continues the experiment it started, so its turn count comes
    # from the payload unless the user says otherwise.
    if args.turns is None:
        args.turns = _payload_turns(args.resume) if args.resume \
            else DEFAULT_TURNS
    if args.turns < 1:
        _die("--turns 至少 1（1 = 单轮老形态：预热什么就测什么）")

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

    # ONE mode: walk the concurrency ladder against the engine as it
    # stands (the old `--tiers` deployment ladder is gone -- its payloads
    # still render in the viewer, they are just no longer producible).
    # `--no-warmup` runs the same ladder WITHOUT the warm phase: every row
    # is recomputed, one cold reset per point (physics: a cold wave may
    # not ride on the previous wave's KV).
    args.profiles = ["nocache" if args.no_warmup else "live"]
    args.flat = True
    args.safety = DEFAULT_SAFETY
    args.capacity = None
    args.capacity_override = None
    args.warm_cap = None
    args.repeats = 1
    if args.no_warmup:
        if int(args.turns or 1) > 1:
            log("NOTE: --no-warmup 全量重算不做多轮会话，--turns 收敛为 1")
        args.turns = 1
    # continuation regime follows the mode: a warmed conversation chain
    # replays the engine's own answers; a no-warmup run has nothing to
    # replay (fresh dataset rows, every wave recomputes).  A resumed run
    # inherits its recorded regime and the gate below keeps the curve pure.
    if args.no_warmup:
        args.continuation = "dataset"
    elif args.resume:
        args.continuation = (_resume_doc(args.resume)
                             or {}).get("continuation") or "dataset"
    else:
        args.continuation = "replay"

    resolve_coverage(args)          # scenarios vs manual lengths (see above)

    caps, source = probe_capacities(
        args.endpoint, offline=args.plan and not args.refresh_detect)

    args.caps = caps
    args.capacity_source = source

    # the default sweep is a fixed low-end-dense list; an explicit
    # --concurrency has always won verbatim and still does
    if args.concurrency is None:
        args.concurrency = list(DEFAULT_CONCURRENCY)
        log("[capacity] 并发采样点用默认 %d 档：%s（--concurrency 可覆盖）"
            % (len(args.concurrency),
               ",".join(map(str, args.concurrency))))

    if args.resume:
        load_resume(args)
        # the carried cells widen the reported grid (and the axes the report
        # iterates), but never the plan: they are in skip_cells below
        carried = {r["profile"] for r in args.resume_rows}
        # --tiers on a resume means "extend THESE lines, carry the rest": a
        # line the user did not ask for keeps its old cells and gets no new
        # ones, otherwise a resume quietly re-measures deployments they only
        # wanted to see again.  The report still shows every line.
        args.plan_profiles = [x for x in PROFILE_ORDER if x in args.profiles]
        if args.flat:
            args.plan_profiles = ["live"]
        args.plan_concurrency = list(args.concurrency)
        idle = [x for x in carried if x not in args.plan_profiles]
        if idle:
            log("NOTE: 未指定但将沿用的部署：%s —— 只带入已有格子，不扩测"
                % "、".join(idle))
        args.profiles = ([x for x in PROFILE_ORDER if x in carried
                          or x in args.profiles]
                         + (["live"] if "live" in carried else []))
        for r in args.resume_rows:
            wid = r["workload"]
            if wid and wid not in args.workloads:
                m = r.get("measure") or {}
                dec = int(m.get("decode_tokens") or 0)
                k = cell_turns(r["cell"]) if r.get("cell") else int(
                    args.turns or 1)
                # what the payload recorded is turn K's prompt; the geometry
                # helpers need the BASE length M
                pr = int(m.get("prompt_tokens") or 0) - (k - 1) * dec
                args.workloads[wid] = {
                    "id": wid, "scenario": r.get("scenario"),
                    "label": workload_label(r.get("scenario"), pr, dec, k),
                    "prompt": pr, "decode": dec, "turns": k}
        args.concurrency = sorted(set(args.concurrency) | {
            int(r["conc"]) for r in args.resume_rows})
        args.skip_cells = {_cell_key(r) for r in args.resume_rows}

    # Unmatchable prefixes are a RESULT, not a refusal: on this engine a
    # page-aligned prefix <= chunked_prefill_size matches zero tokens in
    # every tier, so all three deployments necessarily give identical
    # curves.  Say so up front, then keep going.
    # The conversation grows each round's prompt by N, and every round's tokens
    # have to come from somewhere: the dataset's own row.  `rows< R>-len<L>` in
    # the file name states L, so refuse here instead of letting the engine fail
    # minutes into the run.
    ds_name = str(getattr(args, "dataset", "") or "")
    m_len = re.search(r"rows(\d+)-len(\d+)", ds_name)
    if m_len and args.workloads:
        row_len = int(m_len.group(2))
        over = [wl for wl in args.workloads.values()
                if measured_prompt(wl) > row_len]
        if over:
            wl = over[0]
            fit = 1 + (row_len - int(wl["prompt"])) // max(1, int(wl["decode"]))
            _die("数据集每行只有 %d tok（%s），而 %d 轮的最后一轮要发 %d tok 前缀"
                 "（M+(K-1)N = %d+(%d-1)×%d）。把 --turns 降到 ≤%d，或换每行更长"
                 "的数据集。" % (row_len, Path(ds_name).name, turns_of(wl),
                                 measured_prompt(wl), wl["prompt"],
                                 turns_of(wl), wl["decode"], max(1, fit)))

    bad = degenerate_workloads(args.caps, args.workloads, flat_replay(args))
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

    if args.dry_run:
        # read-only: engine probed, nothing sent
        log("[capacity] dry-run：只探测与折算，不发送任何负载（并发 %s）"
            % ",".join(map(str, args.concurrency)))
        _log_recommended_ladders(args)
        return 0

    stamp = getattr(args, "resume_stamp", None) or time.strftime(
        "%Y%m%d-%H%M%S", time.localtime())
    chains = plan_chains(args, stamp)
    steps = _flatten(chains)
    reps = max(1, int(args.repeats))
    # one probe cell per (workload, profile, concurrency); a shared wave
    # contributes every sibling it measured
    _seen: Dict[str, Dict[str, Any]] = {}
    for ch in chains:
        for w in ch["waves"]:
            for cell in w["cells"]:
                _seen.setdefault(cell, {
                    "cell": cell, "workload": w["step"]["workload"],
                    "scenario": parse_cell(cell)[0],
                    "profile": parse_cell(cell)[1],
                    "conc": parse_cell(cell)[3],
                    "per_request": _wl_pr(args, w["step"]["workload"]),
                    "warm_target": w["k"], "chain": ch["id"],
                    "shared_by": len(w["cells"])})
    cells = list(_seen.values())

    if args.plan:
        if args.caps.get("device_tokens") is None and args.capacity is None:
            log("# WARNING: no cached detect found -- capacities unknown; "
                "warm counts below assume every profile can hold all "
                "concurrency.  Run `kvpress detect --endpoint <ep>` once "
                "(read-only) or a real sweep, then re-plan for exact "
                "numbers.")
        if getattr(args, "resume_rows", None):
            log("# 补跑 %s：沿用已有 %d 格（不重跑），本次待跑 %d 格"
                % (args.resume_stamp, len(args.resume_rows), len(cells)))
            if not cells:
                log("# 网格已全部有数据，无需补跑")
        _print_plan(args, cells, steps, chains)
        return 0

    # ONE line of bookkeeping (same plan_cost as the plan footer):
    # exactly what will run.  No comparison against other protocols --
    # the tool states its own plan, it does not advertise history.
    cost = plan_cost(args, cells, chains)
    log("plan: %d cells · %d 链 · 冷重置 %d 次 · 冷 prefill %d 行"
        "（另 %d 行为热恢复）· 测量波 %d 次"
        % (len(cells), len(chains), cost["purges"], cost["cold_rows"],
           cost["hit_rows"], cost["waves"]))
    # steps = every planned action (cold reset + warm chunks + waves);
    # rounds = the subset that actually sends requests.  Measured waves are
    # counted separately -- conflating them made the line read "rounds 21/21"
    # while only a third of the plan had run.
    prog = cb.Progress(len(steps),
                       sum(1 for x in steps if x["kind"] in ("warm",
                                                             "measure")))
    state = {"waves": 0, "l3_clears": 0, "l3_clear_failures": 0,
             "waves_total": sum(1 for x in steps if x["kind"] == "measure")}

    def _pline() -> str:
        return "%s · 测量波 %d/%d" % (prog.line(), state["waves"],
                                     state["waves_total"])

    per_cell: Dict[str, Dict[str, Any]] = {}
    cell_order: List[str] = []

    def _bucket(cell: str) -> Dict[str, Any]:
        if cell not in per_cell:
            scen, profile, _l, conc, _d = parse_cell(cell)
            per_cell[cell] = {"scenario": scen, "profile": profile,
                              "conc": conc, "warm": None,
                              "workload": None, "warm_runs": [],
                              "chain": None, "shared_by": 1,
                              "inherited": False,
                              "rep_kinds": [], "measures": []}
            cell_order.append(cell)
        return per_cell[cell]


    def _purge(step: Dict[str, Any], retry: bool = False) -> None:
        """Cold reset.  The L3 purge is async and can lose races (12-04
        lesson: keys resurrect <30s after a purge 200, and 20s was measured
        to be a FALSE-COLD point), so the grace is a validated floor and is
        never shortened -- the strategy saves by purging less often."""
        if retry:
            log("  false hits: waiting 30s for in-flight backups to settle")
            time.sleep(30)
        run_step(args, step)
        prog.done(False)
        log("  grace %ss" % step["grace"])
        time.sleep(float(step["grace"]))

    def _warm_all(warms: Sequence[Dict[str, Any]],
                  sink: List[Dict[str, Any]]) -> bool:
        """Warm rows are first touches since the purge: any hit here proves
        the state was not cold, and the whole chain has to be redone."""
        for ws in warms:
            meas = run_step(args, ws)
            prog.done(True)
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
            sink.append({"n": ws["n"], "offset": ws["offset"],
                         "ttft_mean_ms": meas.get("ttft_mean_ms"),
                         "requests": meas.get("requests"),
                         "tier_counts": meas.get("tier_counts"),
                         "false_hits": meas.get("false_hits"),
                         "analysis_path": meas.get("analysis_path")})
            if meas.get("false_hits"):
                log("  warm chunk %s reported %d hit(s) after a cold reset "
                    "(rows %s) -- the chain's reset was incomplete"
                    % (ws["label"], len(meas["false_hits"]),
                       meas["false_hits"][:8]))
                return False
        return True

    def _run_wave(wave: Dict[str, Any], suffix: str = "",
                  kind: str = "planned") -> Dict[str, Any]:
        step = dict(wave["step"])
        if suffix:
            step["label"] += suffix
            step["rep"] = int(suffix[2:])
        if step.get("clear_l3"):
            # every cell in this wave belongs to a deployment without an L3,
            # so nothing here may be rescued by storage
            res = run_step(args, {"kind": "control", "action": "clear_storage",
                                  "cell": step["cell"],
                                  "chain": step.get("chain"),
                                  "label": step["label"] + "-clearl3",
                                  "settle": 0, "grace": 0, "rounds": 0})
            # the clear is a declared step of the wave, so it advances the
            # ledger too (a round, unlike the purge: no prefill rounds in it)
            prog.done(False)
            state["l3_clears"] = int(state.get("l3_clears", 0)) + 1
            if res.get("cleared") is False:
                state["l3_clear_failures"] = int(
                    state.get("l3_clear_failures", 0)) + 1
        meas = run_step(args, step)
        if step.get("turn"):
            meas["turn"] = int(step["turn"])
            meas["wave_label"] = step["label"]
        prog.done(True)
        state["waves"] += 1
        log(_pline())
        for cell in wave["cells"]:
            b = _bucket(cell)
            b["measures"].append(meas)
            b["warm"] = wave["k"]
            b["workload"] = step["workload"]
            b["chain"] = step["chain"]
            b["shared_by"] = len(wave["cells"])
            b["inherited"] = bool(wave.get("inherited"))
            b["rep_kinds"].append(kind)
        return meas

    def _ordered_rows() -> List[Dict[str, Any]]:
        """summarise every cell with at least one completed wave, in plan
        order -- shared by the per-chain checkpoint and the final bundle."""
        rows: List[Dict[str, Any]] = []
        for cell in cell_order:
            bucket = per_cell[cell]
            if not bucket["measures"]:
                continue
            merged = _merge_repeats(bucket["measures"])
            row = summarise_cell(cell, bucket["profile"],
                                 bucket["scenario"], bucket["conc"],
                                 bucket["warm"], bucket["warm_runs"],
                                 merged, workload=bucket["workload"],
                                 chain=bucket.get("chain"),
                                 shared_by=bucket.get("shared_by", 1),
                                 inherited=bucket.get("inherited"))
            row["rep_kinds"] = list(bucket.get("rep_kinds") or [])
            rows.append(row)
        return rows

    def _conv_result_path(meas: Dict[str, Any], label: str) -> Path:
        rp = str(meas.get("result_path") or "")
        if not rp:
            _die("续写链拿不到 %s 的 tokpress 结果文件（result_path 为空）："
                 "下一轮的 prompt 尾就是这一轮的回吐，缺文件即断链" % label)
        f = Path(rp)
        return f if f.is_absolute() else ROOT / f

    def _conv_check_replies(path: Path, ws: Dict[str, Any],
                            n_dec: int) -> None:
        """Every row must answer with EXACTLY --decode-tokens ids: the next
        round's prompt is made of nothing else, so a short answer (early EOS)
        or a lost stream is a broken experiment, not a shorter prompt."""
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception as exc:                       # noqa: BLE001
            _die("续写链读不到结果文件 %s：%s" % (path, exc))
        want = set(range(int(ws.get("offset", 0)),
                         int(ws.get("offset", 0)) + int(ws["n"])))
        seen = {int(sm.get("dataset_row", -1)): (sm.get("output_ids") or [])
                for sm in (doc.get("samples") or [])
                if int(sm.get("dataset_row", -1)) in want}
        bad = ["row %d：%s" % (r, "无 output_ids（请求失败或引擎未回吐 token id）"
                               if not seen.get(r) else
                               "回了 %d 个 token，要求恰好 %d"
                               % (len(seen[r]), n_dec))
               for r in sorted(want)
               if len(seen.get(r) or []) != n_dec]
        if bad:
            _die("replay 续写要求每轮恰好回吐 decode=%d 个 token：\n  %s\n"
                 "最常见原因是实验 TOML 未开 ignore_eos（引擎提前停表）或流"
                 "被中断。下一轮的前缀就是这些 token 本身，缺一个都不能测；"
                 "context: %s" % (n_dec, "\n  ".join(bad[:8]), ws["label"]), 6)

    def _run_flat_conv(ch: Dict[str, Any],
                       chain_cells: List[str]) -> None:
        """One purge, then warm->measure per cell, never purging in between.
        Continuation files are threaded at run time: round t reads round t-1's
        result (same row window), the recorded round reads the last warm
        round.  Only the first cell's round-1 warm carries the gate (warm=0:
        a hit there proves the purge lied) -- every other warm round is
        EXPECTED to hit, that is what the chain pays nothing for."""
        n_dec = int(args.workloads[ch["workload"]]["decode"])
        for attempt in range(MAX_ATTEMPTS):
            for cell in chain_cells:
                per_cell.pop(cell, None)
            if attempt:
                prog.total_steps += 1 + len(ch["warms"]) + len(ch["waves"])
                prog.total_rounds += len(ch["warms"]) + len(ch["waves"])
                state["waves_total"] += len(ch["waves"])
            _purge(ch["purge"], retry=bool(attempt))
            dirty = False
            for entry in ch["cells_seq"]:
                sink: List[Dict[str, Any]] = []
                prev: Dict[int, Path] = {}
                for t, rsteps in enumerate(entry["rounds"], start=1):
                    cur: Dict[int, Path] = {}
                    for ws in rsteps:
                        if ws.get("needs_cont"):
                            src = prev.get(ws["offset"])
                            if src is None:
                                _die("internal：续写链第 %d 轮 offset %d 没有"
                                     "上游结果可接" % (t, ws["offset"]))
                            ws["prefix_ids"] = [src]
                        meas = run_step(args, ws)
                        prog.done(True)
                        log(_pline())
                        if (meas.get("requests")
                                and not args.allow_unproven
                                and int(meas.get("unproven") or 0)
                                == int(meas["requests"])):
                            _die("预热轮（replay 链）全部归属 unavailable —— "
                                 "引擎没有回传缓存字段，整条链的命中证据都会失明。"
                                 "检查实验 TOML [run] capture_raw=\"first\" "
                                 "与引擎的 cached_tokens_details。\n"
                                 "context: %s" % ws["label"], 4)
                        sink.append({"n": ws["n"], "offset": ws["offset"],
                                     "ttft_mean_ms": meas.get("ttft_mean_ms"),
                                     "requests": meas.get("requests"),
                                     "tier_counts": meas.get("tier_counts"),
                                     "false_hits": meas.get("false_hits"),
                                     "analysis_path":
                                         meas.get("analysis_path")})
                        if meas.get("false_hits"):
                            log("  冷重置后第 1 格预热报 %d 个命中（rows %s）"
                                "—— 重置不彻底，整链重做"
                                % (len(meas["false_hits"]),
                                   meas["false_hits"][:8]))
                            dirty = True
                            break
                        rp = _conv_result_path(meas, ws["label"])
                        _conv_check_replies(rp, ws, n_dec)
                        cur[ws["offset"]] = rp
                    prev = cur
                    if dirty:
                        break
                # every prior round's answer feeds every later round: the
                # cumulative ids files, in conversation order -- the runner
                # replays them as one growing prefix (+ the fresh L-token
                # segments it reads from the dataset row itself)
                stages = list(prev.values())
                for cell in entry["waves"][0]["cells"]:
                    _bucket(cell)["warm_runs"] = list(sink)
                if dirty:
                    break
                for w in entry["waves"]:
                    st = w["step"]
                    st["prefix_ids"] = list(stages)
                    meas = _run_wave(w, kind="planned")
                    if meas.get("false_hits"):
                        log("  第 %d 轮记录波在冷行报 %d 个命中（rows %s）"
                            "—— 重置不彻底，整链重做"
                            % (int(st.get("turn") or 0),
                               len(meas["false_hits"]),
                               meas["false_hits"][:8]))
                        dirty = True
                        break
                    if st.get("record_output_ids"):
                        rp = _conv_result_path(meas, st["label"])
                        _conv_check_replies(rp, st, n_dec)
                        stages.append(rp)
                if dirty:
                    break
            if not dirty:
                break

    for ch in chains:
        chain_cells = [c for w in ch["waves"] for c in w["cells"]]
        warm_log: List[Dict[str, Any]] = []
        clean = False
        if ch.get("flat_conv"):
            _run_flat_conv(ch, chain_cells)
        for attempt in range(0 if ch.get("flat_conv") else MAX_ATTEMPTS):
            for cell in chain_cells:         # a discarded try stays in the
                per_cell.pop(cell, None)     # log, never in the aggregates
            if attempt:
                prog.total_steps += (1 + len(ch["repair_warms"])
                                     + len(ch["waves"])
                                     + sum(1 for w in ch["waves"]
                                           if w["step"].get("clear_l3")))
                prog.total_rounds += len(ch["repair_warms"]) + len(ch["waves"])
                state["waves_total"] += len(ch["waves"])
            _purge(ch["purge"], retry=bool(attempt))
            warm_log = []
            warms = ch["warms"] if not attempt else ch["repair_warms"]
            if not _warm_all(warms, warm_log):
                continue
            dirty = False
            for w in ch["waves"]:
                meas = _run_wave(w)
                if meas.get("false_hits"):
                    log("  cold rows %s hit a cache tier in chain %s wave "
                        "c%d -- redoing the chain"
                        % (meas["false_hits"][:8], ch["id"], w["c"]))
                    dirty = True
                    break
            if not dirty:
                clean = True
                break
        if not clean:
            log("  chain %s still contaminated after %d tries; its cells "
                "carry the false_hits evidence" % (ch["id"], MAX_ATTEMPTS))
            for w in ch["waves"]:            # keep the evidence, marked
                if not _bucket(w["cells"][0])["measures"]:
                    for cell in w["cells"]:
                        b = _bucket(cell)
                        b["warm"] = w["k"]
                        b["workload"] = w["step"]["workload"]
                        b["chain"] = ch["id"]
                        b["shared_by"] = len(w["cells"])
                        b["inherited"] = bool(w.get("inherited"))
        for w in ch["waves"]:
            b_rows = [r for r in warm_log if int(r["offset"]) < w["k"]]
            for cell in w["cells"]:
                _bucket(cell)["warm_runs"] = list(b_rows)
        # Repeats on an established state: a fully served wave can simply run
        # again (same rows, same residency -> this samples wave-to-wave noise,
        # which the earlier per-profile duplicates showed at +/-3-10%).  A
        # wave with cold rows cannot: its own run made those rows warm, so its
        # repeats redo reset + warm below.
        for w in ch["waves"]:
            if not w["in_place"]:
                continue
            for rep in range(1, reps):
                # the repeat re-runs the wave, so it also re-clears L3 when the
                # wave belongs to a deployment without storage
                prog.total_steps += 1 + (1 if w["step"].get("clear_l3") else 0)
                prog.total_rounds += 1
                state["waves_total"] += 1
                _run_wave(w, suffix="-r%d" % rep, kind="wave")
        for w in ch["waves"]:
            for unit in w["redos"]:
                for attempt in range(MAX_ATTEMPTS):
                    if attempt:
                        prog.total_steps += (2 if unit["wave"].get("clear_l3")
                                             else 1) + len(unit["warms"]) + 1
                        prog.total_rounds += len(unit["warms"]) + 1
                        state["waves_total"] += 1
                    _purge(unit["purge"], retry=bool(attempt))
                    # the redo's own warm rounds are part of this cell's
                    # evidence chain, not a throw-away
                    sink = _bucket(unit["wave"]["cells"][0])["warm_runs"]
                    if not _warm_all(unit["warms"], sink):
                        continue
                    meas = _run_wave({"step": unit["wave"], "k": w["k"],
                                      "c": w["c"], "cells": w["cells"]},
                                     kind="unit")
                    if meas.get("false_hits") and attempt + 1 < MAX_ATTEMPTS:
                        continue
                    break

        # crash insurance: the JSON that --resume (or a salvage) reads grows
        # chain by chain, so an engine crash loses at most the wave it died
        # inside.  JSON only -- a half-finished report must never exist.
        ck = checkpoint_run(args, stamp, _ordered_rows())
        if not state.get("ck_logged"):
            state["ck_logged"] = True
            log("[capacity] 崩溃保险：按场景的结果 JSON 随链增量落盘"
                "（首份 %s），中断后 --resume %s 可续跑"
                % (ck.name, stamp))

    args.l3_clears = int(state.get("l3_clears", 0))
    args.l3_clear_failures = int(state.get("l3_clear_failures", 0))
    args.cost = plan_cost(args, cells, chains)
    args.chain_plan = [{"id": ch["id"], "workload": ch["workload"],
                        "warm_rows": ch["warm_rows"],
                        "waves": [{"c": w["c"], "k": w["k"],
                                   "cells": list(w["cells"]),
                                   "inherited": bool(w["inherited"])}
                                  for w in ch["waves"]]}
                       for ch in chains]
    ordered = _ordered_rows()
    carried: List[Dict[str, Any]] = []
    if getattr(args, "resume_rows", None):
        # rows from the earlier run, tagged so §9 can say where each number
        # came from; a cell measured twice (should not happen: the planner
        # skipped them) is won by this run's fresher measurement
        fresh = {r["cell"] for r in ordered}
        for row in args.resume_rows:
            if row["cell"] in fresh:
                continue
            row = dict(row)
            row["origin"] = args.resume_stamp
            carried.append(row)
        log("[capacity] 补跑合并：沿用 %s 的 %d 格 + 本次新测 %d 格"
            % (args.resume_stamp, len(carried), len(ordered)))
        ordered = carried + ordered
    args.kept_cells = len(carried)
    if not ordered:
        _die("没有任何测量波完成（0 格）：中止，不产出空报告。\n"
             "线索见上方日志（预热门归属/门禁/引擎拒绝）。数据文件仍在 "
             "runs/kvpress-cap-%s-*.analysis.json。" % stamp, 5)
    out_json = write_bundle(args, stamp, ordered)
    serve_report(stamp, args)
    log("capacity sweep finished: %d cells · elapsed %s"
        % (len(ordered), cb._fmt_dur(prog.elapsed())))
    return 0


def _merge_repeats(measurements: List[Dict[str, Any]]) -> Dict[str, Any]:
    """Combine the waves that measure ONE cell -- today that means the
    recorded conversation rounds 2..K -- into the reported numbers.

    The MEAN is the contract (每一轮的平均值): round means averaged across
    rounds, tier evidence averaged too (a round that hit deeper than another
    shows as a fractional average -- the honest reading of "usually served"),
    false_hits union.  Per-round exact values stay in rounds_detail; nothing
    is thrown away."""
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
            out[key] = _mean(vals)
    tcs = [m.get("tier_counts") or {} for m in measurements]
    if any(tcs):
        out["tier_counts"] = {
            t: round(sum(float(tc.get(t) or 0) for tc in tcs) / len(tcs), 2)
            for t in sorted({t for tc in tcs for t in tc})}
    fh: List[Any] = []
    for m in measurements:
        fh.extend(m.get("false_hits") or [])
    out["false_hits"] = fh
    out["unproven"] = int(round(sum(float(m.get("unproven") or 0)
                                    for m in measurements)
                                / len(measurements)))
    out["rounds_detail"] = [
        {"turn": m.get("turn"), "label": m.get("wave_label"),
         "prompt_tokens": m.get("prompt_tokens"),
         "requests": m.get("requests"), "ttft_mean_ms": m.get("ttft_mean_ms"),
         "wall_mean_ms": m.get("wall_mean_ms"),
         "tpot_mean_ms": m.get("tpot_mean_ms"),
         "tier_counts": m.get("tier_counts"),
         "false_hits": list(m.get("false_hits") or []),
         "analysis_path": m.get("analysis_path")}
        for m in measurements]
    out["repeats"] = len(measurements)
    return out


if __name__ == "__main__":
    raise SystemExit(main())
