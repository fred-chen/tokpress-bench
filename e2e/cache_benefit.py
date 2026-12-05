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

Per cell the report shows:
  * TTFT benefit vs recompute       TTFT_miss  - TTFT_layer
  * marginal gain vs the layer above it, with the diminishing-return verdict
and at the end, across all cells:
  * end-to-end prefill tok/s and decode tok/s per tier, each as an
    x-multiple over the recompute baseline (server-measured summary:
    prefill_tokens_per_s / completion_tokens_per_s from the analysis JSON).

Output: console + runs/e2e-cache-benefit-<stamp>.md + .json.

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
import re
import socket
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

ROOT = Path(__file__).resolve().parent.parent
KVPRESS = ROOT / "kvpress"
RUNS = ROOT / "runs"

LAYERS = ("device", "host", "storage")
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


def engine_tier_threshold(endpoint: str) -> Tuple[Optional[int],
                                                  Optional[int]]:
    """(chunked_prefill_size, page_size) from one fresh engine detect;
    (None, None) when the engine does not expose them or detect fails."""
    try:
        proc = subprocess.run(
            [str(KVPRESS), "detect", "--endpoint", endpoint, "--json"],
            capture_output=True, text=True, timeout=60)
        if proc.returncode != 0:
            return None, None
        info = json.loads(proc.stdout).get("server_info") or {}
        cp, pg = info.get("chunked_prefill_size"), info.get("page_size")
        return (int(cp) if isinstance(cp, (int, float)) else None,
                int(pg) if isinstance(pg, (int, float)) else None)
    except Exception:                                # noqa: BLE001
        return None, None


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
    return {
        "scenario": step["scenario"], "repeat": step["repeat"],
        "cell": step["cell"],
        "label": step["label"], "analysis_path": str(path),
        "ttft_mean_ms": ttft.get("mean"), "ttft_p50_ms": ttft.get("p50"),
        "ttft_p95_ms": ttft.get("p95"),
        "prefill_tokens_per_s": prefill_tps,
        "decode_tokens_per_s": summary.get("completion_tokens_per_s"),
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
        out[scenario] = {
            "repeats": len(runs),
            "ttft_mean_ms": statistics.median(means) if means else None,
            "per_repeat_ms": [round(m["ttft_mean_ms"] or 0, 1)
                              for m in runs],
            "prefill_tokens_per_s": (statistics.median(pre)
                                     if pre else None),
            "decode_tokens_per_s": (statistics.median(dec)
                                    if dec else None),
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
        }
        prev, prev_name = tt, layer
    return {"miss_ms": miss,
            "miss_prefill_tokens_per_s": miss_pre,
            "miss_decode_tokens_per_s": miss_dec,
            "layers": rows}


def diminishing(ben: Dict[str, Any]) -> List[str]:
    """Human verdict on the marginal-gain ladder (recompute worst)."""
    lines: List[str] = []
    seq = [(l, r) for l, r in ben["layers"].items()]  # storage→host→device
    if not seq:
        return ["no layers measured"]
    first = seq[0][1]["gain_vs_recompute_ms"]
    lines.append("%s 比重算快 %s×（降低 %s ms）—— 层级缓存的收益大头"
                 % (seq[0][0],
                    _f2(seq[0][1].get("speedup_vs_recompute_x")),
                    _f(first)))
    prev_marginal = first
    monotone = True
    for layer, row in seq[1:]:
        marginal = row["gain_vs_above_ms"]
        word = "递减" if marginal < prev_marginal else "递增"
        if marginal >= prev_marginal:
            monotone = False
        lines.append("%s 比 %s 再快 %s ms（累计降低 %s ms，边际%s）"
                     % (layer, row["above"], _f(marginal),
                        _f(row["gain_vs_recompute_ms"]), word))
        prev_marginal = marginal
    if monotone and len(seq) > 1:
        lines.append("结论：越往高速层，边际收益递减——大头在“别重算”，"
                     "其次在“别落 L3”，HBM 驻留的增量最小。")
    return lines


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


def parse_cell(cell: str) -> Tuple[int, int, int]:
    parts = cell.split("x")
    return (int(parts[0][3:]), int(parts[1][1:]), int(parts[2][1:]))


def render_markdown(stamp: str, args, cells: Dict[str, Dict[str, Any]],
                    order: List[Tuple[str, int, int, int]]) -> str:
    L = []
    L.append("# e2e cache-tier benefit ladder — %s" % stamp)
    L.append("")
    L.append("- config: `%s` · endpoint `%s`" % (args.config, args.endpoint))
    if getattr(args, "mode", None) == "scenario":
        L.append("- 模式：场景模拟（%s）· 并发 %s · repeats %d · layers %s"
                 % (", ".join(args.scenario_ids),
                    ",".join(str(x) for x in args.concurrency_list),
                    args.repeats, ",".join(args.layers)))
        if args.tier_threshold:
            L.append("- 引擎阈值：chunked_prefill_size=%s · page_size=%s "
                     "—— 对齐后上下文低于阈值的 cell 跳过 host/L3 放置与"
                     "命中轮（行标 n/a 结构性）"
                     % (args.tier_threshold, args.tier_page))
        else:
            L.append("- 引擎阈值：未暴露 chunked_prefill_size —— 结构性跳过"
                     "关闭；短上下文的 host/L3 未命中仍由归属门禁捕获")
    else:
        L.append("- 扫描：prompt tokens %s · 并发 %s · decode %s · repeats "
                 "%d · layers %s"
                 % (",".join(str(x) for x in args.prompt_list),
                    ",".join(str(x) for x in args.concurrency_list),
                    ",".join(str(x) for x in args.decode_list),
                    args.repeats, ",".join(args.layers)))
    L.append("- 方法：每个 repeat 以 `control drop_cache --include-storage` 清空"
             " device+host+L3 起步（真冷重算基线，同 rows 可复用）；每层 = "
             "place 轮（`--cache-layer X` 挤层）→ 同窗口零 flag 测量轮；"
             "device 命中另有紧邻预热轮；全部数据来自服务端确认的 measurement 轮。")
    L.append("")

    # overview matrix
    L.append("## 总览（各 cell 的 TTFT mean，ms）")
    L.append("")
    shown = [l for l in ("device", "host", "storage") if l in args.layers]
    L.append("| 场景 | 长度 | 并发 | decode | recompute | " + " | ".join(
        "%s hit" % l for l in shown) + " | 归属 |")
    L.append("|---" * (len(shown) + 6) + "|")
    for cell, scen, length, conc, decode in order:
        agg = cells[cell]["aggregate"]
        gates = [_gate(agg.get(s)) for s in ("miss",) + tuple(shown)]
        gates = [g for g in gates if g != "—"]
        ok = all(g == "✅" for g in gates)
        L.append("| %s | %d | %d | %d | %s | %s | %s |"
                 % (args.scenario_labels.get(scen, scen) if scen else "—",
                    length, conc, decode,
                    _f((agg.get("miss") or {}).get("ttft_mean_ms")),
                    " | ".join(_f((agg.get(l) or {}).get("ttft_mean_ms"))
                               for l in shown),
                    "✅" if ok else "⚠ 见明细"))
    L.append("")

    # per-cell detail
    for cell, scen, length, conc, decode in order:
        agg = cells[cell]["aggregate"]
        ben = cells[cell]["benefits"]
        structural = cells[cell].get("structural") or []
        title = ("## 场景 %s · 长度 %d · 并发 %d · decode %d"
                 % (args.scenario_labels.get(scen, scen), length, conc,
                    decode) if scen else
                 "## 长度 %d · 并发 %d · decode %d" % (length, conc, decode))
        L.append(title)
        L.append("")
        L.append("| 层 | TTFT mean (ms) | 相对重算节省 (ms) | 加速倍数 "
                 "| 相对下层增益 | 归属验证 |")
        L.append("|---|---|---|---|---|---|")
        miss_row = agg.get("miss") or {}
        L.append("| recompute (miss) | %s | — | 1× | — | %s |"
                 % (_f(miss_row.get("ttft_mean_ms")), _gate(miss_row)))
        for layer in ("device", "host", "storage"):
            if layer not in args.layers:
                continue
            if layer in structural:
                L.append("| %s hit | n/a（结构性） | — | — | — | n/a |"
                         % layer)
                continue
            if layer in (cells[cell].get("capacity_blocked") or []):
                L.append("| %s hit | n/a（容量门禁） | — | — | — | n/a |"
                         % layer)
                continue
            if layer not in ben["layers"]:
                continue
            r = ben["layers"][layer]
            # savings are latency DROPS: minus sign; multiplier reads
            # xx.xx×; the marginal column is a POSITIVE percent = how
            # much faster this layer is than the layer below it
            L.append("| %s hit | %s | -%s | %s× | %s (vs %s) | %s |"
                     % (layer, _f(r["ttft_mean_ms"]),
                        _f(r["gain_vs_recompute_ms"]),
                        _f2(r.get("speedup_vs_recompute_x")),
                        _fp(r.get("gain_vs_below_pct")), r["below"],
                        _gate(agg[layer])))
        L.append("")
        if structural:
            aligned = length - (length % max(1, args.tier_page or 1))
            L.append("- 结构性说明：对齐后上下文 %d < chunked_prefill_size "
                     "%s → host/L3 无法匹配（放置成功也测不到命中），已跳过"
                     "其 place/命中轮；device 轮不受影响。"
                     % (aligned, args.tier_threshold))
            L.append("")
        capb = cells[cell].get("capacity_blocked") or []
        if capb:
            L.append("- 容量门禁说明：%s 的放置被引擎 cache-layer 预算门禁"
                     "拒绝（warm+fillers+write-through 残留 > host 总量；"
                     "并发×上下文越大越容易触发），命中轮跳过，行标 n/a"
                     "（容量门禁）。降低 --concurrency 或上下文可解锁。"
                     % "、".join(capb))
            L.append("")
        L.append("边际收益：")
        for line in diminishing(ben):
            L.append("- %s" % line)
        L.append("")
        # per-repeat spread
        spread = {s: agg[s]["per_repeat_ms"] for s in SCENARIOS
                  if s in agg and agg[s]["repeats"] > 1}
        if spread:
            L.append("- repeats 明细（ms/轮均值）："
                     + "；".join("%s=%s" % (s, spread[s]) for s in
                                 ("miss", "device", "host", "storage")
                                 if s in spread))
            L.append("")

    # end-to-end throughput benefit across all cells
    L.append("## 端到端吞吐收益（相对重算，服务端实测口径）")
    L.append("")
    L.append("prefill tok/s = prompt tokens ÷ wall（含首 token 前的全部等待），"
             "decode tok/s = completion tokens ÷ wall；均为 analysis JSON "
             "`run.summary` 的服务端计时，×为相对同 cell 重算轮的倍数。")
    L.append("")
    L.append("| 长度 | 并发 | decode | 层 | prefill tok/s | 相对重算 "
             "| decode tok/s | 相对重算 |")
    L.append("|---|---|---|---|---|---|---|---|")
    for cell, scen, length, conc, decode in order:
        agg = cells[cell]["aggregate"]
        ben = cells[cell]["benefits"]
        miss = agg.get("miss") or {}
        if miss:
            L.append("| %d | %d | %d | recompute (基准) | %s | 1× | %s | 1× |"
                     % (length, conc, decode,
                        _f0(miss.get("prefill_tokens_per_s")),
                        _f0(miss.get("decode_tokens_per_s"))))
        for layer in ("device", "host", "storage"):
            if layer not in args.layers or layer not in ben["layers"]:
                continue
            r = ben["layers"][layer]
            L.append("| %d | %d | %d | %s hit | %s | %s | %s | %s |"
                     % (length, conc, decode, layer,
                        _f0(r.get("prefill_tokens_per_s")),
                        _x(r.get("prefill_x_vs_recompute")),
                        _f0(r.get("decode_tokens_per_s")),
                        _x(r.get("decode_x_vs_recompute"))))
    L.append("")
    L.append("口径说明：两个 tok/s 都是 completion/prompt ÷ wall 的端到端"
             "值。命中轮的 wall 少了整段重算，所以 prefill × 和 decode × 同"
             "时被放大；纯逐 token 解码速度各层同速（TPOT≈恒定，见各轮 "
             "analysis 的 tpot_ms）。decode 越长，首段节省在 wall 中占比越小，"
             "两个 × 都向 1 收敛——这是端到端口径的诚实体现。")
    L.append("")

    if getattr(args, "mode", None) == "scenario":
        L.append("## 场景汇总（相对重算的加速倍数）")
        L.append("")
        L.append("| 场景 | 上下文 | 并发 | decode | recompute ms "
                 "| device | host | storage | 备注 |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for cell, scen, length, conc, decode in order:
            agg = cells[cell]["aggregate"]
            ben = cells[cell]["benefits"]
            structural = cells[cell].get("structural") or []

            def _xs(layer):
                if layer in structural:
                    return "n/a"
                if layer in (cells[cell].get("capacity_blocked") or []):
                    return "n/a"
                r = (ben.get("layers") or {}).get(layer)
                if r and r.get("speedup_vs_recompute_x"):
                    return "%.2f×" % r["speedup_vs_recompute_x"]
                return "—"
            L.append("| %s | %d | %d | %d | %s | %s | %s | %s | %s |"
                     % (args.scenario_labels.get(scen, scen), length, conc,
                        decode,
                        _f((agg.get("miss") or {}).get("ttft_mean_ms")),
                        _xs("device"), _xs("host"), _xs("storage"),
                        "host/L3 结构性跳过" if structural else ""))
        L.append("")

    # evidence appendix
    L.append("## 证据链")
    L.append("")
    L.append("| cell | scenario | repeat | tier(s) | cached/窗口 | TTFT mean "
             "| analysis |")
    L.append("|---|---|---|---|---|---|---|")
    for cell, _sc, _l, _c, _d in order:
        for m in cells[cell]["measurements"]:
            if m["scenario"] == "drop":
                continue
            window = "%s×%s" % (m["prompt_tokens"], m["requests"])
            L.append("| %s | %s | %d | %s%s | %s/%s | %s | `%s` |"
                     % (cell, m["scenario"], m["repeat"],
                        ",".join(m["tiers"]) or "-",
                        "" if m["tier_ok"] else " ⚠",
                        m["cached_total"], window,
                        _f(m["ttft_mean_ms"]),
                        Path(m["analysis_path"]).name))
    L.append("")
    gates = [m for cell, _sc, _l, _c, _d in order
             for m in cells[cell]["measurements"]
             if m["expected_tier"] and not m["tier_ok"]]
    if gates:
        L.append("⚠ **归属门禁未过**：%s——相应 TTFT 不应对应标称层，"
                 "勿直接引用（--strict 下脚本会以此退出）。"
                 % "、".join("%s/%s(r%d)→%s" % (m["cell"], m["scenario"],
                                                m["repeat"],
                                                ",".join(m["tiers"]))
                             for m in gates))
        L.append("")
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
        return esc

    for line in md.splitlines():
        t = line.strip()
        if not t:
            close_ul(); close_table()
            continue
        if t.startswith("# "):
            close_ul(); close_table()
            out.append("<h1>%s</h1>" % inline(t[2:]))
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
table { border-collapse: collapse; margin: 12px 0; width: 100%;
        font-variant-numeric: tabular-nums; }
th, td { border: 1px solid #d0d7de; padding: 6px 10px; text-align: left; }
th { background: #eef2f8; }
tbody tr:nth-child(even) { background: #f3f5f8; }
code { background: #eef1f4; border-radius: 4px; padding: 1px 5px;
       font: 0.85em ui-monospace, 'SF Mono', Menlo, monospace;
       word-break: break-all; }
ul { padding-left: 22px; }
.banner { display: flex; gap: 12px; flex-wrap: wrap; margin: 18px 0 6px; }
.banner a { text-decoration: none; background: #2f6feb; color: #fff;
            padding: 9px 16px; border-radius: 8px; font-weight: 600; }
.banner a:hover { background: #1f57d0; }
.meta { color: #57606a; font-size: 13px; }
@media (prefers-color-scheme: dark) {
  body { background: #0d1117; color: #e6edf3; }
  th { background: #1d2733; } th, td { border-color: #30363d; }
  tbody tr:nth-child(even) { background: #151b23; }
  code { background: #21262d; } .meta { color: #8b949e; }
}
"""


def emit_html(stamp: str, args, md: str, out_md: Path, out_json: Path,
              served_name: str) -> Path:
    banner = (
        '<div class="banner">'
        '<a href="%s" download>下载 Markdown 报告</a>'
        '<a href="%s" download>下载 JSON 数据</a>'
        '<a href="./index.html">返回报告中心（最近一次 + 历史列表）</a>'
        '</div>'
        '<div class="meta">本页面与下载链接由 <code>http.server</code> 从 '
        '<code>runs/</code> 目录提供服务；直接以文件打开时相对链接同样有效。'
        '· 生成于 %s</div>' % (html_mod.escape(out_md.name),
                               html_mod.escape(out_json.name),
                               time.strftime("%Y-%m-%d %H:%M:%S")))
    body = md_to_html(md)
    doc = ("<!DOCTYPE html><html lang=zh><head><meta charset=utf-8>"
           "<meta name=viewport content='width=device-width,initial-scale=1'>"
           "<title>e2e cache benefit — %s</title><style>%s</style></head>"
           "<body>%s\n%s\n</body></html>"
           % (stamp, HTML_CSS, banner, body))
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
    """runs/index.html -- the report center http.server serves at `/`:
    the latest run rendered inline, then a history table linking every
    past run (view HTML/MD, download MD/JSON)."""
    hist = collect_history(runs_dir)
    latest_md = current_md if (current_md and current_md.is_file()) else None
    if latest_md is None:
        cands = sorted(runs_dir.glob("e2e-cache-benefit-*.md"))
        latest_md = cands[-1] if cands else None
    body = ""
    latest_stamp = "-"
    if latest_md is not None:
        latest_stamp = latest_md.stem
        for prefix in ("e2e-cache-benefit-", "e2e-ttft-benefit-"):
            if latest_md.stem.startswith(prefix):
                latest_stamp = latest_md.stem[len(prefix):]
        try:
            body = md_to_html(latest_md.read_text())
        except Exception:
            body = "<p>(报告正文读取失败)</p>"
    banner = ""
    if current_md is not None and current_md.is_file():
        links = ['<a href="%s" download>下载本次 Markdown</a>'
                 % html_mod.escape(current_md.name)]
        if current_json is not None and current_json.is_file():
            links.append('<a href="%s" download>下载本次 JSON</a>'
                         % html_mod.escape(current_json.name))
        if latest_md is not None and latest_md.with_suffix(".html").is_file():
            links.append('<a href="%s">本次运行独立页</a>'
                         % html_mod.escape(latest_md.with_suffix(".html").name))
        banner = '<div class="banner">%s</div>' % "".join(links)
    rows = []
    for h in hist:
        if not h["gate_total"]:
            gate = "—"
        elif h["gate_bad"]:
            gate = "⚠ %d/%d 轮归属失败" % (h["gate_bad"], h["gate_total"])
        else:
            gate = "✅ %d/%d" % (h["gate_total"], h["gate_total"])
        if h["html"].is_file():
            view = '<a href="%s">HTML</a>' % html_mod.escape(h["html"].name)
        elif h["md"].is_file():
            view = '<a href="%s">MD</a>' % html_mod.escape(h["md"].name)
        else:
            view = "—"
        dl = []
        if h["md"].is_file():
            dl.append('<a href="%s" download>md</a>'
                      % html_mod.escape(h["md"].name))
        if h["json"].is_file():
            dl.append('<a href="%s" download>json</a>'
                      % html_mod.escape(h["json"].name))
        rows.append("<tr><td>%s</td><td><code>%s</code></td><td>%s</td>"
                    "<td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>"
                    % (html_mod.escape(h["stamp"]),
                       html_mod.escape(str(h["endpoint"])),
                       html_mod.escape(h["scan"]),
                       h["repeats"] if h["repeats"] is not None else "-",
                       gate, view, " ".join(dl) or "—"))
    table = ""
    if rows:
        table = ('<table><thead><tr><th>运行 (stamp)</th><th>endpoint</th>'
                 "<th>扫描 (len×conc×dec)</th><th>repeats</th>"
                 "<th>归属门禁</th><th>查看</th><th>下载</th></tr></thead>"
                 "<tbody>%s</tbody></table>" % "".join(rows))
    else:
        table = "<p>（暂无历史报告——跑一次 <code>cache_benefit.py</code> 就会出现在这里）</p>"
    doc = ("<!DOCTYPE html><html lang=zh><head><meta charset=utf-8>"
           "<meta name=viewport content='width=device-width,initial-scale=1'>"
           "<title>e2e 缓存收益 · 报告中心</title><style>%s</style></head>"
           "<body><h1>e2e 缓存收益 · 报告中心</h1>"
           '<div class="meta">服务器根目录 <code>runs/</code> · 共 %d 次运行'
           " · 生成于 %s</div>"
           "<h2>最近一次运行：%s</h2>%s%s"
           "<h2>历史结果（新 → 旧，共 %d 次）</h2>%s"
           "</body></html>"
           % (HTML_CSS, len(hist), time.strftime("%Y-%m-%d %H:%M:%S"),
              html_mod.escape(latest_stamp), banner, body, len(hist), table))
    path = runs_dir / "index.html"
    path.write_text(doc, encoding="utf-8")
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


def serve_report(runs_dir: Path, page_name: str, want_port: int,
                 enabled: bool) -> Optional[int]:
    """Detached `python3 -m http.server 0.0.0.0` over runs/.  Reuses an
    existing report server (probes our page); otherwise binds want_port,
    walking a few ports up on collision.  Returns the serving port."""
    if not enabled:
        return None
    port = want_port
    if _port_open(port):
        try:                                # ours already running? reuse
            from urllib.request import urlopen
            with urlopen("http://127.0.0.1:%d/%s" % (port, page_name),
                         timeout=1.5) as resp:
                if resp.status == 200:
                    log("reusing report server on port %d" % port)
                    return port
        except Exception:
            pass                            # port busy with something else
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
        [sys.executable, "-m", "http.server", str(port),
         "--bind", "0.0.0.0", "--directory", str(runs_dir)],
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
    for host in ["127.0.0.1"] + lan_ips():
        log("  view: http://%s:%d/%s" % (host, port, page_name))
    return port


def main(argv: Optional[List[str]] = None) -> int:
    argv, passthrough = split_passthrough(argv)
    ap = argparse.ArgumentParser(
        prog="cache_benefit.py",
        description="e2e cache-tier benefit ladder on tokpress+kvpress "
                    "(TTFT + end-to-end prefill/decode token/s; see module "
                    "docstring for the round protocol)")
    ap.add_argument("--config", required=True, type=Path,
                    help="experiment TOML (same file `kvpress run` takes; "
                         "dataset/endpoint base — swept points override it)")
    ap.add_argument("--scenario", default=None, metavar="LIST",
                    help="scenario simulation: comma list of coding,agent,"
                         "chat,math,doc,sci (Chinese labels/aliases ok, "
                         "'all' = every scenario).  Scenarios carry their "
                         "own context+decode lengths (token-profile slide); "
                         "mutually exclusive with --prompt-tokens/"
                         "--decode-tokens; --concurrency may combine "
                         "(default 1).  With NO scenario and NO length/"
                         "concurrency flags at all: all scenarios, conc 1")
    ap.add_argument("--prompt-tokens", default=None, metavar="LIST",
                    help="comma-separated prefix lengths to sweep "
                         "(manual mode default 51201)")
    ap.add_argument("--concurrency", default=None, metavar="LIST",
                    help="comma-separated num_requests (concurrent rows) "
                         "to sweep (default 1)")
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
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--dry-plan", action="store_true",
                    help="print the ordered command plan and exit "
                         "(no network at all)")
    args = ap.parse_args(argv)
    args.passthrough = passthrough
    if passthrough:
        print("[e2e.cache] passthrough to every run step: %s"
              % " ".join(passthrough), file=sys.stderr)

    args.layers = [l.strip() for l in args.layers.split(",") if l.strip()]
    bad = set(args.layers) - set(LAYERS)
    if bad:
        _die("unknown layer(s): %s (choose from %s)"
             % (",".join(sorted(bad)), ",".join(LAYERS)))
    if not args.config.is_file():
        _die("config not found: %s" % args.config)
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
        ids: List[str] = []
        for raw in (args.scenario or "all").split(","):
            raw = raw.strip()
            if not raw:
                continue
            if raw.lower() == "all":
                ids = list(SCENARIO_TABLE)
                break
            sid = SCENARIO_ALIASES.get(raw.lower(),
                                       SCENARIO_ALIASES.get(raw, raw))
            if sid not in SCENARIO_TABLE:
                _die("unknown scenario %r (valid: %s, or 'all')"
                     % (raw, ", ".join(SCENARIO_TABLE)))
            if sid not in ids:
                ids.append(sid)
        args.scenario_ids = ids
        args.scenario_labels = {k: SCENARIO_TABLE[k][0] for k in ids}
        args.concurrency_list = (
            parse_int_list("concurrency", args.concurrency)
            if args.concurrency is not None else [1])
    else:
        args.mode = "manual"
        args.scenario_ids = []
        args.scenario_labels = {}
        args.prompt_list = (
            parse_int_list("prompt-tokens", args.prompt_tokens)
            if args.prompt_tokens is not None else [51201])
        args.decode_list = (
            parse_int_list("decode-tokens", args.decode_tokens)
            if args.decode_tokens is not None else [8])
        args.concurrency_list = (
            parse_int_list("concurrency", args.concurrency)
            if args.concurrency is not None else [1])
    if args.mode == "scenario":
        args.cell_specs = [
            (sc, SCENARIO_TABLE[sc][1], c, SCENARIO_TABLE[sc][2])
            for sc in args.scenario_ids for c in args.concurrency_list]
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
    else:
        args.tier_threshold, args.tier_page = engine_tier_threshold(
            args.endpoint)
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

    for step in steps:
        if step["kind"] == "wait":
            log("%s: wait %ds (%s)"
                % (step["cell"], step["seconds"], step["reason"]))
            time.sleep(step["seconds"])
            continue
        blocked = cells[step["cell"]].get("capacity_blocked") or []
        if step["kind"] == "run" and step["scenario"] in blocked:
            log("%s: skipping %s hit round (placement gate refused)"
                % (step["cell"], step["scenario"]))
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
            continue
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

    for cell in cells:
        cells[cell]["aggregate"] = aggregate(cells[cell]["measurements"])
        cells[cell]["benefits"] = benefits(cells[cell]["aggregate"])

    md = render_markdown(stamp, args, cells, order)
    out_md = RUNS / ("e2e-cache-benefit-%s.md" % stamp)
    out_json = RUNS / ("e2e-cache-benefit-%s.json" % stamp)
    out_md.write_text(md)
    out_json.write_text(json.dumps({
        "schema": "kvpress.e2e.cache-benefit/4", "stamp": stamp,
        "config": str(args.config), "endpoint": args.endpoint,
        "mode": args.mode,
        "scenarios": {k: {"label": SCENARIO_TABLE[k][0],
                          "prompt_tokens": SCENARIO_TABLE[k][1],
                          "decode_tokens": SCENARIO_TABLE[k][2]}
                      for k in args.scenario_ids},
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
