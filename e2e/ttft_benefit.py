#!/usr/bin/env python3
"""e2e #1 — pure TTFT benefit ladder: recompute vs device/host/storage hit.

Built on top of the core tools only: every request round is one
``kvpress run`` subprocess call (plus one ``kvpress control drop_cache``
per cold baseline), exactly the flow documented in the training deck:

    recompute  drop_cache -> run (same rows, cold)         tier=miss
    device hit  warm round (same rows) -> run right after  tier=device
    host hit   run --cache-layer host  (place)  ->  run    tier=host
    storage hit run --cache-layer storage(place)  ->  run  tier=storage

Every measured round carries the dataset row(s) and engine-confirmed
attribution from the analysis JSON, so each TTFT number is traceable to
one response.  The report summarises, per layer:

  * benefit vs recompute          TTFT_miss   - TTFT_layer
  * gain vs the layer above it    TTFT_above  - TTFT_layer   (device→host
    →storage: how much less you save once KV has slid one tier down)

Output: console + runs/e2e-ttft-benefit-<stamp>.md + .json.

Usage:
    ./e2e/ttft_benefit.py --config experiments/sglang-ai4090.toml
    ./e2e/ttft_benefit.py --config ... --repeats 3 --strict
    ./e2e/ttft_benefit.py --config ... --dry-plan          # no network
    ./e2e/ttft_benefit.py --config ... -- --decode-tokens 8   # passthrough

Python stdlib only; no imports from kvpress itself (black-box by design —
an e2e script must survive internal refactors).
"""

from __future__ import annotations

import argparse
import json
import os
import statistics
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

ROOT = Path(__file__).resolve().parent.parent
KVPRESS = ROOT / "kvpress"
RUNS = ROOT / "runs"

# ladder, fastest first; the measured hit rounds must attribute to these
LAYERS = ("device", "host", "storage")
# how each measured round is produced
SCENARIOS = ("miss",) + LAYERS


def log(msg: str) -> None:
    print("[e2e.ttft] %s" % msg, file=sys.stderr, flush=True)


def _die(msg: str, code: int = 2) -> None:
    print("[e2e.ttft] FATAL: %s" % msg, file=sys.stderr)
    sys.exit(code)


def load_target(config_path: Path) -> Dict[str, Any]:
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
    return target


def build_steps(args, stamp: str) -> List[Dict[str, Any]]:
    # L3 is not cleared by drop_cache, so each repeat may need its own
    # untouched dataset row: --offset-stride shifts the whole repeat.
    rep_extra: Dict[int, List[str]] = {}
    if args.offset_stride:
        base = int(args.base_offset)
        for rep in range(1, args.repeats + 1):
            rep_extra[rep] = ["--dataset-offset",
                              str(base + (rep - 1) * args.offset_stride)]
    """One repeat = cold-drop, miss (recompute baseline), device warm+hit,
    then place+hit per lower layer.  Order is the KV's natural descent."""
    steps: List[Dict[str, Any]] = []
    for rep in range(1, args.repeats + 1):
        def lab(scenario: str) -> str:
            return "e2e-ttftb-%s-r%d-%s" % (stamp, rep, scenario)

        steps.append({"kind": "control", "scenario": "drop", "repeat": rep,
                      "args": ["control", "drop_cache", "--endpoint",
                               args.endpoint]})
        # miss round: cold => full recompute baseline.  Do NOT rely on it to
        # warm the device tier: right after a restart (low device-pool
        # pressure) the KV sinks to host/storage faster than the ~1s gap
        # between two CLI invocations — observed live on 2026-12-04: a
        # back-to-back miss->device round measured a genuine recompute.
        # The device hit therefore gets its own warm-up round, fired with
        # zero wait before the measuring round.
        steps.append({"kind": "run", "scenario": "miss", "repeat": rep,
                      "label": lab("miss"),
                      "args": ["run", "--config", str(args.config),
                               "--label", lab("miss")]})
        if "device" in args.layers:
            steps.append({"kind": "run", "scenario": "warm-device",
                          "repeat": rep, "label": lab("warm-device"),
                          "args": ["run", "--config", str(args.config),
                                   "--label", lab("warm-device")]})
        steps.append({"kind": "run", "scenario": "device", "repeat": rep,
                      "label": lab("device"),
                      "args": ["run", "--config", str(args.config),
                               "--label", lab("device")]})
        for layer in LAYERS:
            if layer == "device" or layer not in args.layers:
                continue
            steps.append({"kind": "run", "scenario": "place-" + layer,
                          "repeat": rep, "label": lab("place-" + layer),
                          "args": ["run", "--config", str(args.config),
                                   "--label", lab("place-" + layer),
                                   "--cache-layer", layer]})
            steps.append({"kind": "run", "scenario": layer, "repeat": rep,
                          "label": lab(layer),
                          "args": ["run", "--config", str(args.config),
                                   "--label", lab(layer)]})
    for step in steps:
        if step["kind"] == "run":
            # passthrough + --verbose are `run`-only; `control` has neither
            step["args"] = step["args"] + rep_extra.get(step["repeat"], [])
            if args.passthrough:
                step["args"] = step["args"] + list(args.passthrough)
            if args.verbose:
                step["args"] = step["args"] + ["--verbose"]
    # The detect cache (30 min) must not straddle a server restart that
    # changed the flags we gate on (e.g. enable-cache-report): refresh once
    # up front, every later step then reuses the fresh cached document.
    if steps and steps[0]["kind"] == "control":
        steps[0]["args"] = steps[0]["args"] + ["--refresh"]
    return steps


def latest_analysis(label: str, since: float) -> Optional[Path]:
    newest, newest_t = None, since
    for p in RUNS.glob("kvpress-%s-*.analysis.json" % label):
        mtime = p.stat().st_mtime
        if mtime >= newest_t:
            newest, newest_t = p, mtime
    return newest


def measure_step(step: Dict[str, Any], args) -> Dict[str, Any]:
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
             % (step.get("label") or "drop_cache", proc.returncode,
                proc.stdout[-2000:], proc.stderr[-2000:]))
    if step["kind"] == "control":
        return {"scenario": step["scenario"], "repeat": step["repeat"]}

    path = latest_analysis(step["label"], started)
    if path is None:
        _die("no analysis JSON produced for label %s" % step["label"])
    doc = json.loads(path.read_text())
    ttft = (doc.get("run") or {}).get("summary", {}).get("ttft_ms") or {}
    attribs = doc.get("attributions") or []
    tiers = [a.get("tier") for a in attribs]
    cfg = (doc.get("run") or {}).get("config") or {}
    return {
        "scenario": step["scenario"], "repeat": step["repeat"],
        "label": step["label"], "analysis_path": str(path),
        "ttft_mean_ms": ttft.get("mean"), "ttft_p50_ms": ttft.get("p50"),
        "ttft_p95_ms": ttft.get("p95"),
        "tiers": tiers,
        # warm/place rounds are not hit measurements: their own TTFT/tier
        # is informational (a warm round recomputing by design is normal)
        "expected_tier": step["scenario"] if step["scenario"] in
                         SCENARIOS else None,
        "tier_ok": True if step["scenario"] not in SCENARIOS
                   else bool(tiers) and all(t == step["scenario"]
                                            for t in tiers),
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
    prev = miss  # descending ladder: miss -> storage -> host -> device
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
            "above": ("recompute" if prev is miss else _prev_name(order, layer)),
        }
        prev = tt
    # fix "above" names (storage above is miss, host above storage, ...)
    above_map = {"storage": "recompute", "host": "storage",
                 "device": "host"}
    for layer, row in rows.items():
        row["above"] = above_map[layer]
    return {"miss_ms": miss, "layers": rows}


def _prev_name(order: List[str], layer: str) -> str:
    i = order.index(layer)
    return order[i - 1] if i > 0 else "recompute"


def diminishing(ben: Dict[str, Any]) -> List[str]:
    """Human verdict on the marginal-gain ladder (recompute worst)."""
    lines: List[str] = []
    seq = [(l, r) for l, r in ben["layers"].items()]  # storage→host→device
    if not seq:
        return ["no layers measured"]
    first = seq[0][1]["gain_vs_recompute_ms"]
    lines.append("L3(storage) 相对重算已拿回 %s ms —— 这是层级缓存的全部收益大头"
                 % _f(first))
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


def render_markdown(stamp: str, args, agg: Dict[str, Any],
                    ben: Dict[str, Any], measurements: List[Dict[str, Any]]
                    ) -> str:
    L = []
    L.append("# e2e TTFT benefit ladder — %s" % stamp)
    L.append("")
    L.append("- config: `%s` · endpoint `%s` · repeats %d · layers %s"
             " · offset %s%s"
             % (args.config, args.endpoint, args.repeats,
                ",".join(args.layers), args.base_offset,
                (" stride %d" % args.offset_stride)
                if args.offset_stride else ""))
    L.append("- 方法：每层 = place 轮（`--cache-layer X` 挤层）→ 同 rows 测量轮"
             "（无 flag）；miss 轮 = drop_cache 后首发；device 命中另有紧邻的"
             "预热轮（重启后 KV 下沉快于 CLI 间隔，miss 轮不能兼任预热）；"
             "全部 TTFT 来自服务端确认的 measurement 轮。")
    L.append("")
    L.append("| 层 | TTFT mean (ms) | 相对重算收益 (ms) | 相对重算 (%) "
             "| 相对上层增益 (ms) | 归属验证 |")
    L.append("|---|---|---|---|---|---|")
    miss_row = agg.get("miss") or {}
    L.append("| recompute (miss) | %s | 基准 0 | — | — | %s |"
             % (_f(miss_row.get("ttft_mean_ms")),
                "✅" if miss_row.get("tier_ok") else
                ("❌ %s" % miss_row.get("tiers") if miss_row else "—")))
    for layer in ("device", "host", "storage"):
        if layer not in ben["layers"]:
            continue
        r = ben["layers"][layer]
        a = agg[layer]
        L.append("| %s hit | %s | +%s | +%s%% | +%s (vs %s) | %s |"
                 % (layer, _f(r["ttft_mean_ms"]),
                    _f(r["gain_vs_recompute_ms"]),
                    _f(r["gain_vs_recompute_pct"]),
                    _f(r["gain_vs_above_ms"]), r["above"],
                    "✅" if a["tier_ok"] else "❌ %s" % a["tiers"]))
    L.append("")
    L.append("## 边际收益")
    L.append("")
    for line in diminishing(ben):
        L.append("- %s" % line)
    L.append("")
    L.append("## 证据链")
    L.append("")
    L.append("| scenario | repeat | tier(s) | cached/prompt | TTFT mean "
             "| analysis |")
    L.append("|---|---|---|---|---|---|")
    for m in measurements:
        if m["scenario"] == "drop":
            continue
        L.append("| %s | %d | %s%s | %s/%s | %s | `%s` |"
                 % (m["scenario"], m["repeat"], ",".join(m["tiers"]) or "-",
                    "" if m["tier_ok"] else " ⚠",
                    m["cached_total"], m["prompt_tokens"],
                    _f(m["ttft_mean_ms"]),
                    Path(m["analysis_path"]).name))
    gates = [m for m in measurements
             if m["scenario"] in SCENARIOS and not m["tier_ok"]]
    if gates:
        L.append("")
        L.append("⚠ **归属门禁未过**：%s——相应 TTFT 不应对应标称层，"
                 "勿直接引用（--strict 下脚本会以此退出）。"
                 % "、".join("%s(r%d)→%s" % (m["scenario"], m["repeat"],
                                             ",".join(m["tiers"]))
                             for m in gates))
    L.append("")
    return "\n".join(L)


def split_passthrough(argv: Optional[List[str]]) -> tuple:
    """Everything after the first `--` goes to every `kvpress run` step;
    argparse must never see it (it would reject foreign flags)."""
    argv = list(sys.argv[1:] if argv is None else argv)
    if "--" in argv:
        i = argv.index("--")
        return argv[:i], argv[i + 1:]
    return argv, []


def main(argv: Optional[List[str]] = None) -> int:
    argv, passthrough = split_passthrough(argv)
    ap = argparse.ArgumentParser(
        prog="ttft_benefit.py",
        description="e2e TTFT benefit ladder on tokpress+kvpress (see "
                    "module docstring for the round protocol)")
    ap.add_argument("--config", required=True, type=Path,
                    help="experiment TOML (same file `kvpress run` takes)")
    ap.add_argument("--repeats", type=int, default=1,
                    help="full ladder repetitions (median over repeats)")
    ap.add_argument("--layers", default="device,host,storage",
                    help="comma list subset of device,host,storage")
    ap.add_argument("--offset-stride", type=int, default=0, metavar="N",
                    help="repeat r uses dataset_offset = base + (r-1)*N. "
                         "drop_cache does NOT clear L3: with stride 0 every "
                         "repeat after the first recomputes a prefix the "
                         "previous repeat parked in storage, so its 'miss' "
                         "is really a storage hit (tier gate flags it). "
                         "Use >= 12 (filler walk spans 11 rows).")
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
    target = load_target(args.config)
    args.endpoint = str(target["endpoint"])
    try:
        import tomllib
    except ImportError:  # pragma: no cover
        import tomli as tomllib
    with open(args.config, "rb") as fh:
        args.base_offset = int((tomllib.load(fh).get("run") or {})
                               .get("dataset_offset", 0))

    stamp = time.strftime("%Y%m%d-%H%M%S")
    steps = build_steps(args, stamp)

    if args.dry_plan:
        print("# dry-plan: %d steps, endpoint %s" % (len(steps),
                                                     args.endpoint))
        for i, s in enumerate(steps, 1):
            print("%2d. %s" % (i, " ".join([str(KVPRESS)] + s["args"])))
        return 0

    measurements: List[Dict[str, Any]] = []
    for step in steps:
        measurements.append(measure_step(step, args))
        if step["kind"] == "run" and step["scenario"].startswith("place-"):
            log("placed %s; measuring the hit round next"
                % step["scenario"][len("place-"):])
        elif step["kind"] == "run":
            m = measurements[-1]
            log("r%d %-7s ttft=%sms tier=%s%s"
                % (m["repeat"], m["scenario"], _f(m["ttft_mean_ms"]),
                   ",".join(m["tiers"]) or "-",
                   "" if m["tier_ok"] else " ⚠"))

    agg = aggregate(measurements)
    ben = benefits(agg)
    md = render_markdown(stamp, args, agg, ben, measurements)

    out_md = RUNS / ("e2e-ttft-benefit-%s.md" % stamp)
    out_json = RUNS / ("e2e-ttft-benefit-%s.json" % stamp)
    out_md.write_text(md)
    out_json.write_text(json.dumps({
        "schema": "kvpress.e2e.ttft-benefit/1", "stamp": stamp,
        "config": str(args.config), "endpoint": args.endpoint,
        "repeats": args.repeats, "layers": args.layers,
        "aggregate": agg, "benefits": ben,
        "measurements": [m for m in measurements if m["scenario"] != "drop"],
    }, ensure_ascii=False, indent=2, default=str))

    print(md)
    log("report: %s" % out_md)
    log("data:   %s" % out_json)

    failed = [m for m in measurements
              if m.get("scenario") in LAYERS + ("miss",) and not m["tier_ok"]]
    if failed and args.strict:
        _die("attribution gate failed for: %s"
             % ", ".join("%s(r%d)=%s" % (m["scenario"], m["repeat"],
                                         ",".join(m["tiers"]))
                         for m in failed), code=3)
    return 0


if __name__ == "__main__":
    sys.exit(main())
