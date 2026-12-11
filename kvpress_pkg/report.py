"""Markdown/JSON rendering for kvpress analyses."""

from __future__ import annotations

import json
import time
import unicodedata
from pathlib import Path
from typing import Any, Dict, List, Sequence


def _fmt(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return ("%.3f" % value).rstrip("0").rstrip(".")
    if isinstance(value, dict):
        return ", ".join("%s=%s" % (key or "*", _fmt(item))
                         for key, item in sorted(value.items())) or "-"
    if isinstance(value, (list, tuple)):
        return ", ".join(_fmt(item) for item in value) or "-"
    return str(value)


def _escape(value: Any) -> str:
    """Table-cell text: no newlines or column separators."""
    text = _fmt(value)
    return (text.replace("|", "\\|")
                .replace("\r", " ")
                .replace("\n", "<br>"))


def _display_width(text: str) -> int:
    """Approximate terminal display width, including CJK wide characters."""
    width = 0
    for char in text:
        if unicodedata.combining(char):
            continue
        if char == "\t":
            width += 4
            continue
        width += 2 if unicodedata.east_asian_width(char) in ("W", "F") else 1
    return width


def _pad(text: str, width: int) -> str:
    return text + " " * max(0, width - _display_width(text))


def _table(headers: Sequence[str], rows: Sequence[Sequence[Any]]) -> str:
    """Column-aligned Markdown: valid Markdown, readable in a terminal.

    Padding is measured in display columns so CJK labels keep their columns
    straight.  Very long cells (for example a whole metric label set) are
    shortened so one row cannot blow the table out.
    """
    limit = 200
    def cell(value: Any) -> str:
        text = _escape(value)
        return text if _display_width(text) <= limit else text[:limit] + "..."

    escaped_headers = [cell(header) for header in headers]
    escaped_rows = [[cell(value) for value in row] for row in rows]
    widths = []
    for column in range(len(escaped_headers)):
        candidates = [_display_width(escaped_headers[column])]
        for row in escaped_rows:
            if column < len(row):
                candidates.append(_display_width(row[column]))
        widths.append(max(3, max(candidates)))

    lines = [
        "| " + " | ".join(_pad(text, widths[i])
                          for i, text in enumerate(escaped_headers)) + " |",
        "| " + " | ".join("-" * width for width in widths) + " |",
    ]
    for row in escaped_rows:
        cells = [row[i] if i < len(row) else "" for i in range(len(widths))]
        lines.append("| " + " | ".join(_pad(text, widths[i])
                                       for i, text in enumerate(cells)) + " |")
    return "\n".join(lines)


def _metric_rows(metrics: Dict[str, Any]) -> List[List[Any]]:
    rows: List[List[Any]] = []
    for name, value in sorted(metrics.items()):
        if isinstance(value, dict):
            parts = ", ".join("%s=%s" % (k or "*", _fmt(v))
                              for k, v in sorted(value.items()))
            rows.append([name, parts])
        else:
            rows.append([name, _fmt(value)])
    return rows


def _prefill_tps(sample: Dict[str, Any]) -> Any:
    """Phase rate: server-confirmed prompt tokens ÷ TTFT (on hits this is the
    load-back path, so the number legitimately soars)."""
    prompt = sample.get("prompt_tokens_server")
    ttft = sample.get("ttft_ms")
    if (sample.get("ok") and isinstance(prompt, (int, float)) and prompt > 0
            and isinstance(ttft, (int, float)) and ttft > 0):
        return round(prompt * 1000.0 / ttft, 1)
    return None


def _decode_ms(sample: Dict[str, Any]) -> Any:
    """Decode phase wall time: end-to-end wall minus TTFT."""
    lat = sample.get("latency_ms")
    ttft = sample.get("ttft_ms")
    if (sample.get("ok") and isinstance(lat, (int, float))
            and isinstance(ttft, (int, float))):
        return round(lat - ttft, 1)
    return None


def render_markdown(analysis: Dict[str, Any],
                    samples: Sequence[Dict[str, Any]] = ()) -> str:
    """Minimal console report: TTFT/latency, cache tiers, per-request.

    Everything else (engine evidence, telemetry, cross-check, warnings) is in
    the analysis JSON written next to the tokspress result.
    """
    detection = analysis.get("detection") or {}
    run = analysis.get("run") or {}
    summary = run.get("summary") or {}
    config = run.get("config") or {}
    attribution = analysis.get("attribution") or {}
    lines: List[str] = []

    endpoint = detection.get("endpoint") or "-"
    model = (run.get("config") or {}).get("model") or "-"
    lines.append("%s · %s · %s · %s req (%s ok)"
                 % (detection.get("engine") or "-",
                    detection.get("confidence") or "-",
                    endpoint, summary.get("requests", "-"),
                    summary.get("ok", "-")))
    del model  # model lives in the result file; keep the header short
    lines.append("")

    stat_headers = ["metric", "n", "mean", "p50", "p90", "p95", "p99",
                    "min", "max"]
    stat_rows: List[List[Any]] = []
    for label, key in (("TTFT (ms)", "ttft_ms"), ("Latency (ms)", "latency_ms")):
        block = summary.get(key) or {}
        stat_rows.append([
            label, block.get("n", 0),
            block.get("mean"), block.get("p50"), block.get("p90"),
            block.get("p95"), block.get("p99"), block.get("min"),
            block.get("max"),
        ])
    tpot_block = summary.get("tpot_ms") or {}
    has_decode = bool(tpot_block.get("n"))
    if has_decode:
        stat_rows.append([
            "TPOT (ms)", tpot_block.get("n", 0),
            tpot_block.get("mean"), tpot_block.get("p50"),
            tpot_block.get("p90"), tpot_block.get("p95"),
            tpot_block.get("p99"), tpot_block.get("min"),
            tpot_block.get("max"),
        ])
    if has_decode:
        out_block = summary.get("output_tokens_per_s") or {}
        stat_rows.append([
            "TPS", out_block.get("n", 0),
            out_block.get("mean"), out_block.get("p50"),
            out_block.get("p90"), out_block.get("p95"),
            out_block.get("p99"), out_block.get("min"),
            out_block.get("max"),
        ])
    lines.append("#### TTFT / TPOT / Latency / TPS")
    lines.append(_table(stat_headers, stat_rows))
    lines.append("")

    rate = summary.get("cache_hit_token_rate")
    wall_rows = [
        ["wall time (s)", summary.get("wall_s")],
        ["requests (ok / total)", "%s / %s" % (summary.get("ok", "-"),
                                               summary.get("requests", "-"))],
        ["prefill tokens (server)", summary.get("prompt_tokens_total")],
        ["cache-hit tokens", summary.get("cached_tokens_total")],
        ["prefill compute tokens", summary.get("prefill_compute_tokens")],
        ["decode tokens", summary.get("decode_tokens_total")],
        ["cache hit rate (tokens)",
         None if rate is None else "%.2f%%" % (rate * 100)],
        ["aggregate TPS (prefill, wall)",
         summary.get("prefill_tokens_per_s")],
        ["aggregate TPS (decode, wall)",
         summary.get("completion_tokens_per_s")],
        ["requests/s", summary.get("rps")],
    ]
    lines.append("#### Wall-clock totals")
    lines.append(_table(("metric", "value"), wall_rows))
    lines.append("")

    tier_rows = [[tier, count,
                  (attribution.get("tier_tokens") or {}).get(tier, 0)]
                 for tier, count in (attribution.get("tier_counts") or {}).items()]
    lines.append("#### Cache tiers")
    lines.append(_table(("cache", "requests", "cached tokens"),
                        tier_rows or [["-", 0, 0]]))
    if "unavailable" in (attribution.get("tier_counts") or {}):
        lines.append("")
        lines.append("note: this engine exposes no per-request tier split; "
                     "see analysis.json")
    lines.append("")

    attributions = analysis.get("attributions") or []
    sample_rows: List[List[Any]] = []
    for index, sample in enumerate(samples):
        attribution_row = (attributions[index]
                           if index < len(attributions) else {})
        prompt = "%s / %s" % (sample.get("prompt_tokens_target", "-"),
                              sample.get("prompt_tokens_server", "-"))
        error = sample.get("error")
        def capacity(key: str) -> Any:
            value = attribution_row.get(key)
            return "-" if value is None else value

        tpot = sample.get("tpot_ms")
        sample_rows.append([
            sample.get("index", "-"),
            sample.get("dataset_row", "-"),
            "ok" if sample.get("ok") else "FAILED",
            prompt,
            sample.get("ttft_ms"),
            _prefill_tps(sample),
            tpot,
            sample.get("output_tokens_per_s"),
            _decode_ms(sample),
            sample.get("latency_ms"),
            sample.get("completion_tokens"),
            capacity("device"),
            capacity("host"),
            capacity("storage"),
            attribution_row.get("tier", "-"),
            "-" if not error else str(error)[:60],
        ])
    if sample_rows:
        ok_samples = [s for s in samples if s.get("ok")]

        def _avg(key: str) -> Any:
            vals = [s.get(key) for s in ok_samples
                    if isinstance(s.get(key), (int, float))]
            return round(sum(vals) / len(vals), 3) if vals else None

        def _avg_fn(fn) -> Any:
            vals = [fn(s) for s in ok_samples]
            vals = [v for v in vals if v is not None]
            return round(sum(vals) / len(vals), 1) if vals else None

        def _total(key: str) -> Any:
            vals = [s.get(key) for s in ok_samples
                    if isinstance(s.get(key), (int, float))]
            return round(sum(vals), 3) if vals else None

        sample_rows.append([
            "total/avg", "-", "-", _total("prompt_tokens_server"),
            _avg("ttft_ms"), _avg_fn(_prefill_tps),
            _avg("tpot_ms"), _avg("output_tokens_per_s"),
            _avg_fn(_decode_ms), _avg("latency_ms"),
            _total("completion_tokens"),
            _total("device"), _total("host"), _total("storage"),
            "-", "-",
        ])
    lines.append("#### Per-request")
    lines.append(_table(
        ("#", "row", "status", "prompt (target/server)",
         "prefill ms (TTFT)", "prefill tok/s", "TPOT ms", "decode tok/s",
         "decode ms", "wall ms", "completion", "device", "host",
         "storage", "tier", "error"),
        sample_rows or [["-"] * 16]))
    lines.append("")
    lines.append("prefill tok/s = prompt (server) ÷ TTFT — phase rate; on hits "
                 "this is the load-back path. decode tok/s = 1000 ÷ TPOT. "
                 "decode ms = wall − TTFT. wall = request send → stream end.")
    lines.append("")

    lines.append("files:")
    lines.append("  %s" % run.get("result_path"))
    if analysis.get("analysis_path"):
        lines.append("  %s" % analysis["analysis_path"])
    if analysis.get("warnings"):
        lines.append("#### Warnings")
        for warning in analysis["warnings"]:
            lines.append("- %s" % warning)
    return "\n".join(lines)

def write_analysis(label: str, analysis: Dict[str, Any]) -> Path:
    runs = Path("runs")
    runs.mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S", time.localtime())
    path = runs / ("kvpress-%s-%s.analysis.json" % (label, stamp))
    path.write_text(json.dumps(analysis, ensure_ascii=False, indent=2) + "\n",
                    encoding="utf-8")
    return path
