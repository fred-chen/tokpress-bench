#!/usr/bin/env python3
"""e2e #1 — pure TTFT benefit ladder: recompute vs device/host/storage hit.

Built on top of the core tools only: every request round is one
``kvpress run`` subprocess call and every cold reset is one
``kvpress control drop_cache --include-storage`` (device + host + L3 keys
all cleared, so each repeat measures a genuine recompute on the SAME
dataset rows — no offset juggling needed).

Round protocol per (prompt-tokens, concurrency) cell, per repeat:

    recompute   drop_cache --include-storage -> run        tier=miss
    device hit  warm round (same window) -> run            tier=device
    host hit    run --cache-layer host (place) -> run      tier=host
    storage hit run --cache-layer storage(place) -> run    tier=storage

Sweeps: --prompt-tokens 51201[,…] and --concurrency 1[,…] — every
combination runs its own full ladder and gets its own benefit summary,
so the tier gains can be compared across prefix sizes and batch widths.

Per cell the report shows:
  * benefit vs recompute          TTFT_miss   - TTFT_layer
  * gain vs the layer above it    TTFT_above  - TTFT_layer
and the overall diminishing-return verdict.

Output: console + runs/e2e-ttft-benefit-<stamp>.md + .json.

Usage:
    ./e2e/ttft_benefit.py --config experiments/ttft-benefit-ai4090.toml
    ./e2e/ttft_benefit.py --config ... --prompt-tokens 8192,51201,200000
    ./e2e/ttft_benefit.py --config ... --concurrency 1,4 --repeats 2 --strict
    ./e2e/ttft_benefit.py --config ... --dry-plan          # no network
    ./e2e/ttft_benefit.py --config ... -- --decode-tokens 8   # passthrough

Python stdlib only; no imports from kvpress itself (black-box by design —
an e2e script must survive internal refactors).
"""

from __future__ import annotations

import argparse
import json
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


def log(msg: str) -> None:
    print("[e2e.ttft] %s" % msg, file=sys.stderr, flush=True)


def _die(msg: str, code: int = 2) -> None:
    print("[e2e.ttft] FATAL: %s" % msg, file=sys.stderr)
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
    if name == "prompt-tokens" and any(v < 256 for v in values):
        _die("--prompt-tokens values must be >= 256 (page-aligned tiers "
             "and the L3 match threshold need real prefixes; short prompts "
             "measure recomputes, see the 8192 lesson of 2026-12-04)")
    if any(v < 1 for v in values):
        _die("--%s values must be >= 1" % name)
    return values


def cell_name(length: int, conc: int) -> str:
    return "len%dxc%d" % (length, conc)


def build_steps(args, stamp: str) -> List[Dict[str, Any]]:
    """For every (length, conc) cell, every repeat: full cold ladder.
    drop_cache --include-storage resets device+host+L3, so the same dataset
    window may be reused by every cell and repeat."""
    steps: List[Dict[str, Any]] = []
    for length in args.prompt_list:
        for conc in args.concurrency_list:
            cell = cell_name(length, conc)
            for rep in range(1, args.repeats + 1):
                def lab(scenario: str) -> str:
                    return "e2e-ttftb-%s-%s-r%d-%s" % (stamp, cell, rep,
                                                       scenario)

                def run(scenario: str, extra: Optional[List[str]] = None
                        ) -> Dict[str, Any]:
                    return {"kind": "run", "scenario": scenario,
                            "repeat": rep, "cell": cell,
                            "label": lab(scenario),
                            "args": ["run", "--config", str(args.config),
                                     "--label", lab(scenario),
                                     "--prompt-tokens", str(length),
                                     "--num-requests", str(conc)]
                                    + (extra or [])}

                steps.append({"kind": "control", "scenario": "drop",
                              "repeat": rep, "cell": cell,
                              "args": ["control", "drop_cache",
                                       "--include-storage",
                                       "--endpoint", args.endpoint]})
                steps.append(run("miss"))
                if "device" in args.layers:
                    steps.append(run("warm-device"))
                    steps.append(run("device"))
                for layer in LAYERS:
                    if layer == "device" or layer not in args.layers:
                        continue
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
    ttft = (doc.get("run") or {}).get("summary", {}).get("ttft_ms") or {}
    attribs = doc.get("attributions") or []
    tiers = [a.get("tier") for a in attribs]
    cfg = (doc.get("run") or {}).get("config") or {}
    measured = step["scenario"] in SCENARIOS
    return {
        "scenario": step["scenario"], "repeat": step["repeat"],
        "cell": step["cell"],
        "label": step["label"], "analysis_path": str(path),
        "ttft_mean_ms": ttft.get("mean"), "ttft_p50_ms": ttft.get("p50"),
        "ttft_p95_ms": ttft.get("p95"),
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
        out[scenario] = {
            "repeats": len(runs),
            "ttft_mean_ms": statistics.median(means) if means else None,
            "per_repeat_ms": [round(m["ttft_mean_ms"] or 0, 1)
                              for m in runs],
            "tier_ok": all(m["tier_ok"] for m in runs),
            "tiers": sorted({t for m in runs for t in m["tiers"]}),
            "cached_total": max(m["cached_total"] for m in runs),
            "prompt_tokens": runs[-1]["prompt_tokens"],
            "analysis_paths": [m["analysis_path"] for m in runs],
        }
    return out


def benefits(agg: Dict[str, Any]) -> Dict[str, Any]:
    miss = (agg.get("miss") or {}).get("ttft_mean_ms")
    rows: Dict[str, Any] = {}
    prev = miss
    prev_name = "recompute"
    order = [l for l in ("storage", "host", "device") if l in agg]
    for layer in order:  # worst-hit layer first: marginal gain vs above
        tt = agg[layer]["ttft_mean_ms"]
        if tt is None or prev is None:
            continue
        rows[layer] = {
            "ttft_mean_ms": tt,
            "gain_vs_recompute_ms": round(miss - tt, 1) if miss else None,
            "gain_vs_recompute_pct":
                round(100.0 * (miss - tt) / miss, 1) if miss else None,
            "gain_vs_above_ms": round(prev - tt, 1),
            "above": prev_name,   # the layer above AMONG THOSE MEASURED
        }
        prev, prev_name = tt, layer
    return {"miss_ms": miss, "layers": rows}


def diminishing(ben: Dict[str, Any]) -> List[str]:
    """Human verdict on the marginal-gain ladder (recompute worst)."""
    lines: List[str] = []
    seq = [(l, r) for l, r in ben["layers"].items()]  # storage→host→device
    if not seq:
        return ["no layers measured"]
    first = seq[0][1]["gain_vs_recompute_ms"]
    lines.append("%s 相对重算已拿回 %s ms（+%s%%）—— 层级缓存的收益大头"
                 % (seq[0][0], _f(first),
                    _f(seq[0][1]["gain_vs_recompute_pct"])))
    prev_marginal = first
    monotone = True
    for layer, row in seq[1:]:
        marginal = row["gain_vs_above_ms"]
        word = "递减" if marginal < prev_marginal else "递增"
        if marginal >= prev_marginal:
            monotone = False
        lines.append("%s 比 %s 再快 %s ms（累计相对重算 +%s ms，边际%s）"
                     % (layer, row["above"], _f(marginal),
                        _f(row["gain_vs_recompute_ms"]), word))
        prev_marginal = marginal
    if monotone and len(seq) > 1:
        lines.append("结论：越往高速层，边际收益递减——大头在“别重算”，"
                     "其次在“别落 L3”，HBM 驻留的增量最小。")
    return lines


def _f(v: Optional[float]) -> str:
    return "-" if v is None else ("%s" % round(v, 1))


def _gate(a: Dict[str, Any]) -> str:
    if not a:
        return "—"
    return "✅" if a.get("tier_ok") else "❌ %s" % a.get("tiers")


def render_markdown(stamp: str, args, cells: Dict[str, Dict[str, Any]],
                    order: List[Tuple[str, int, int]]) -> str:
    L = []
    L.append("# e2e TTFT benefit ladder — %s" % stamp)
    L.append("")
    L.append("- config: `%s` · endpoint `%s`" % (args.config, args.endpoint))
    L.append("- 扫描：prompt tokens %s · 并发 %s · repeats %d · layers %s"
             % (",".join(str(x) for x in args.prompt_list),
                ",".join(str(x) for x in args.concurrency_list),
                args.repeats, ",".join(args.layers)))
    L.append("- 方法：每个 repeat 以 `control drop_cache --include-storage` 清空"
             " device+host+L3 起步（真冷重算基线，同 rows 可复用）；每层 = "
             "place 轮（`--cache-layer X` 挤层）→ 同窗口零 flag 测量轮；"
             "device 命中另有紧邻预热轮；全部 TTFT 来自服务端确认的 measurement 轮。")
    L.append("")

    # overview matrix
    L.append("## 总览（各 cell 的 TTFT mean，ms）")
    L.append("")
    shown = [l for l in ("device", "host", "storage") if l in args.layers]
    L.append("| 长度 | 并发 | recompute | " + " | ".join(
        "%s hit" % l for l in shown) + " | 归属 |")
    L.append("|---" * (len(shown) + 4) + "|")
    for cell, length, conc in order:
        agg = cells[cell]["aggregate"]
        gates = [_gate(agg.get(s)) for s in ("miss",) + tuple(shown)]
        gates = [g for g in gates if g != "—"]
        ok = all(g == "✅" for g in gates)
        L.append("| %d | %d | %s | %s | %s |"
                 % (length, conc, _f((agg.get("miss") or {}).get(
                        "ttft_mean_ms")),
                    " | ".join(_f((agg.get(l) or {}).get("ttft_mean_ms"))
                               for l in shown),
                    "✅" if ok else "⚠ 见明细"))
    L.append("")

    # per-cell detail
    for cell, length, conc in order:
        agg = cells[cell]["aggregate"]
        ben = cells[cell]["benefits"]
        L.append("## 长度 %d · 并发 %d" % (length, conc))
        L.append("")
        L.append("| 层 | TTFT mean (ms) | 相对重算收益 (ms) | 相对重算 (%) "
                 "| 相对上层增益 (ms) | 归属验证 |")
        L.append("|---|---|---|---|---|---|")
        miss_row = agg.get("miss") or {}
        L.append("| recompute (miss) | %s | 基准 0 | — | — | %s |"
                 % (_f(miss_row.get("ttft_mean_ms")), _gate(miss_row)))
        for layer in ("device", "host", "storage"):
            if layer not in args.layers or layer not in ben["layers"]:
                continue
            r = ben["layers"][layer]
            L.append("| %s hit | %s | +%s | +%s%% | +%s (vs %s) | %s |"
                     % (layer, _f(r["ttft_mean_ms"]),
                        _f(r["gain_vs_recompute_ms"]),
                        _f(r["gain_vs_recompute_pct"]),
                        _f(r["gain_vs_above_ms"]), r["above"],
                        _gate(agg[layer])))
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

    # evidence appendix
    L.append("## 证据链")
    L.append("")
    L.append("| cell | scenario | repeat | tier(s) | cached/窗口 | TTFT mean "
             "| analysis |")
    L.append("|---|---|---|---|---|---|---|")
    for cell, _l, _c in order:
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
    gates = [m for cell, _l, _c in order for m in cells[cell]["measurements"]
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


def main(argv: Optional[List[str]] = None) -> int:
    argv, passthrough = split_passthrough(argv)
    ap = argparse.ArgumentParser(
        prog="ttft_benefit.py",
        description="e2e TTFT benefit ladder on tokpress+kvpress (see "
                    "module docstring for the round protocol)")
    ap.add_argument("--config", required=True, type=Path,
                    help="experiment TOML (same file `kvpress run` takes; "
                         "dataset/endpoint base — swept points override it)")
    ap.add_argument("--prompt-tokens", default="51201", metavar="LIST",
                    help="comma-separated prefix lengths to sweep "
                         "(default 51201)")
    ap.add_argument("--concurrency", default="1", metavar="LIST",
                    help="comma-separated num_requests (concurrent rows) "
                         "to sweep (default 1)")
    ap.add_argument("--repeats", type=int, default=1,
                    help="full ladder repetitions per cell (median)")
    ap.add_argument("--layers", default="device,host,storage",
                    help="comma list subset of device,host,storage")
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero if any measured round attributes to "
                         "a tier other than its scenario")
    ap.add_argument("--verbose", action="store_true")
    ap.add_argument("--dry-plan", action="store_true",
                    help="print the ordered command plan and exit "
                         "(no network at all)")
    args = ap.parse_args(argv)
    args.passthrough = passthrough
    if passthrough:
        print("[e2e.ttft] passthrough to every run step: %s"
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
    args.prompt_list = parse_int_list("prompt-tokens", args.prompt_tokens)
    args.concurrency_list = parse_int_list("concurrency", args.concurrency)

    stamp = time.strftime("%Y%m%d-%H%M%S")
    steps = build_steps(args, stamp)

    if args.dry_plan:
        print("# dry-plan: %d steps (cells: %s)"
              % (len(steps), ", ".join(
                  cell_name(l, c) for l in args.prompt_list
                  for c in args.concurrency_list)))
        for i, s in enumerate(steps, 1):
            print("%3d. %s" % (i, " ".join(["./kvpress"] + s["args"])))
        return 0

    cells: Dict[str, Dict[str, Any]] = {}
    order: List[Tuple[str, int, int]] = []
    for length in args.prompt_list:
        for conc in args.concurrency_list:
            cell = cell_name(length, conc)
            if cell not in cells:
                cells[cell] = {"measurements": []}
                order.append((cell, length, conc))

    for step in steps:
        m = measure_step(step)
        cells[step["cell"]]["measurements"].append(m)
        if step["kind"] == "run" and step["scenario"].startswith("place-"):
            log("placed %s; measuring the hit round next"
                % step["scenario"][len("place-"):])
        elif step["kind"] == "run" and m["scenario"] in SCENARIOS:
            log("%s r%d %-7s ttft=%sms tier=%s%s"
                % (m["cell"], m["repeat"], m["scenario"],
                   _f(m["ttft_mean_ms"]), ",".join(m["tiers"]) or "-",
                   "" if m["tier_ok"] else " ⚠"))

    for cell in cells:
        cells[cell]["aggregate"] = aggregate(cells[cell]["measurements"])
        cells[cell]["benefits"] = benefits(cells[cell]["aggregate"])

    md = render_markdown(stamp, args, cells, order)
    out_md = RUNS / ("e2e-ttft-benefit-%s.md" % stamp)
    out_json = RUNS / ("e2e-ttft-benefit-%s.json" % stamp)
    out_md.write_text(md)
    out_json.write_text(json.dumps({
        "schema": "kvpress.e2e.ttft-benefit/2", "stamp": stamp,
        "config": str(args.config), "endpoint": args.endpoint,
        "prompt_tokens": args.prompt_list,
        "concurrency": args.concurrency_list,
        "repeats": args.repeats, "layers": args.layers,
        "cells": {c: {"aggregate": cells[c]["aggregate"],
                      "benefits": cells[c]["benefits"],
                      "measurements": [m for m in cells[c]["measurements"]
                                       if m["scenario"] != "drop"]}
                  for c in cells},
    }, ensure_ascii=False, indent=2, default=str))

    print(md)
    log("report: %s" % out_md)
    log("data:   %s" % out_json)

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
