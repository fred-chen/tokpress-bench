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


def _total_tps(sample: Dict[str, Any]) -> Any:
    """Whole-request rate: (prompt + completion) tokens / wall."""
    prompt = sample.get("prompt_tokens_server")
    lat = sample.get("latency_ms")
    comp = sample.get("completion_tokens")
    if (sample.get("ok") and isinstance(prompt, (int, float))
            and isinstance(lat, (int, float)) and lat > 0
            and isinstance(comp, (int, float))):
        return round((prompt + comp) * 1000.0 / lat, 1)
    return None


def _hit_rate(sample: Dict[str, Any]) -> Any:
    """Per-request cache-hit rate in percent: cached / prompt (server)."""
    prompt = sample.get("prompt_tokens_server")
    cached = sample.get("cached_tokens")
    if (sample.get("ok") and isinstance(prompt, (int, float)) and prompt > 0
            and isinstance(cached, (int, float)) and cached >= 0):
        return round(cached * 100.0 / prompt, 2)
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

    ok_samples = [s for s in samples if s.get("ok")]
    attributions = analysis.get("attributions") or []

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

    stat_headers = ["metric", "n", "mean", "p50", "p75", "p95", "p99",
                    "min", "max"]

    def _stat_row(label: str, key: str, scale: float = 1.0) -> List[Any]:
        block = summary.get(key) or {}
        vals = [block.get(k)
                for k in ("mean", "p50", "p75", "p95", "p99", "min", "max")]
        return ([label, block.get("n", 0)]
                + [None if v is None else round(v * scale, 3) for v in vals])

    # ---- 1. throughput ---------------------------------------------------
    lines.append("#### 1. 吞吐分析")
    lines.append("")
    lines.append("总量按整波 wall 折算；per-request 平均 = 各成功请求自身速率"
                 "的均值。decode 速率只统计解码超过 1 个 token 的请求"
                 "（prefill 模式下为空）。")
    lines.append("")
    lines.append(_table(
        ("指标", "总量", "per-request 平均"),
        [["tokens/s", summary.get("total_tokens_per_s"),
          _avg_fn(_total_tps)],
         ["prefill tokens/s", summary.get("prefill_tokens_per_s"),
          _avg_fn(_prefill_tps)],
         ["decode tokens/s", summary.get("completion_tokens_per_s"),
          _avg("output_tokens_per_s")]]))
    lines.append("")
    tps_rows = [[sample.get("index", "-"), _total_tps(sample),
                 _prefill_tps(sample), sample.get("output_tokens_per_s")]
                for sample in samples]
    tps_rows.append(["total/avg", _avg_fn(_total_tps),
                     _avg_fn(_prefill_tps), _avg("output_tokens_per_s")])
    lines.append(_table(("#", "tokens/s", "prefill tok/s", "decode tok/s"),
                        tps_rows))
    lines.append("")

    # ---- 2. TTFT -----------------------------------------------------------
    lines.append("#### 2. TTFT 时延分析")
    lines.append("")
    lines.append(_table(
        ("#", "TTFT (ms)", "basis"),
        [[sample.get("index", "-"), sample.get("ttft_ms"),
          sample.get("ttft_basis") or "-"]
         for sample in samples] or [["-", "-", "-"]]))
    lines.append("")
    lines.append(_table(stat_headers, [_stat_row("TTFT (ms)", "ttft_ms")]))
    lines.append("")

    # ---- 3. request completion time ------------------------------------------
    lines.append("#### 3. 请求完成时间分析")
    lines.append("")
    lines.append("总完成时间（wall，首请求发出 → 末请求完成）：%s s"
                 "（成功 %s / 失败 %s）"
                 % (_fmt(summary.get("wall_s")), summary.get("ok", "-"),
                    summary.get("failed", "-")))
    lines.append("")
    lines.append(_table(
        ("#", "完成时间 ms", "状态", "error"),
        [[sample.get("index", "-"), sample.get("latency_ms"),
          "ok" if sample.get("ok") else "FAILED",
          "-" if not sample.get("error") else str(sample["error"])[:60]]
         for sample in samples] or [["-", "-", "-", "-"]]))
    lines.append("")
    lines.append(_table(stat_headers,
                        [_stat_row("完成时间 (ms)", "latency_ms")]))
    lines.append("")

    # ---- 4. cache hit rate ------------------------------------------------------
    lines.append("#### 4. 命中率分析")
    lines.append("")
    rate = summary.get("cache_hit_token_rate")
    if rate is None:
        lines.append("引擎未上报 cached tokens，命中率不可用。")
    else:
        lines.append("总命中率（按 token 加权）：%s（cached %s / prompt %s tok）"
                     % ("%.2f%%" % (rate * 100),
                        summary.get("cached_tokens_total", "-"),
                        summary.get("prompt_tokens_total", "-")))
    lines.append("")
    tier_rows = [[tier, count,
                  (attribution.get("tier_tokens") or {}).get(tier, 0)]
                 for tier, count in (attribution.get("tier_counts") or {}).items()]
    lines.append(_table(("cache", "requests", "cached tokens"),
                        tier_rows or [["-", 0, 0]]))
    if "unavailable" in (attribution.get("tier_counts") or {}):
        lines.append("")
        lines.append("note: this engine exposes no per-request tier split; "
                     "see analysis.json")
    lines.append("")

    hit_rows: List[List[Any]] = []
    for index, sample in enumerate(samples):
        attribution_row = (attributions[index]
                           if index < len(attributions) else {})

        def capacity(key: str) -> Any:
            value = attribution_row.get(key)
            return "-" if value is None else value

        hit_rows.append([
            sample.get("index", "-"),
            _hit_rate(sample),
            capacity("device"),
            capacity("host"),
            capacity("storage"),
            attribution_row.get("tier", "-"),
        ])
    hit_rows.append(["total/avg", _avg_fn(_hit_rate), _total("device"),
                     _total("host"), _total("storage"), "-"])
    lines.append(_table(("#", "命中率", "device", "host", "storage", "tier"),
                        hit_rows))
    lines.append("")
    if (summary.get("cache_hit_rate") or {}).get("n"):
        lines.append(_table(
            stat_headers,
            [_stat_row("命中率 (%)", "cache_hit_rate", scale=100.0)]))
        lines.append("")
    lines.append("tokens/s = (prompt + completion) ÷ wall；prefill tok/s = "
                 "prompt (server) ÷ TTFT（命中时这是回载路径，数值合法地高）；"
                 "decode tok/s = 1000 ÷ TPOT；")
    lines.append("命中率 = cached ÷ prompt (server)；完成时间 wall = 请求发出"
                 " → 流结束。")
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
