"""report_series — 报告中心里并列的报告系列（cache_benefit 与 capacity_sweep 共用）。

两份 e2e 报表是**并列**关系：同一台 http.server（根目录 runs/）下，
`index.html`（缓存收益阶梯）与 `capacity-index.html`（容量阶梯）各有中心页，
页面顶部用同一组切换按钮直达对方。本模块只放两边都需要、又不该互相 import
的公共件：系列清单、容量系列的磁盘发现、切换按钮与历史表渲染、中心页外壳。
"""
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import html as html_mod
import json
import time

SERIES: List[Dict[str, str]] = [
    {"key": "cache-benefit", "label": "缓存收益阶梯", "index": "index.html",
     "desc": "逐层强制放置：TTFT 与端到端 tok/s 相对重算的收益"},
    {"key": "capacity", "label": "容量阶梯", "index": "capacity-index.html",
     "desc": "层级组合 × 并发：每请求指标随并发的塌方曲线"},
]

CAPACITY_PREFIX = "e2e-capacity-"


def switcher_bar(active: str) -> str:
    """Top-of-page pill bar linking every report series; the active series
    renders as a highlighted, non-clickable pill."""
    pills = []
    for s in SERIES:
        if s["key"] == active:
            pills.append('<span class="on">%s</span>'
                         % html_mod.escape(s["label"]))
        else:
            pills.append('<a href="./%s">%s</a>'
                         % (html_mod.escape(s["index"]),
                            html_mod.escape(s["label"])))
    return '<div class="series">%s</div>' % "".join(pills)


def collect_capacity(runs_dir: Path) -> List[Dict[str, Any]]:
    """Every capacity-sweep run on disk, newest first (stamp desc).
    Unreadable JSON degrades to a bare row; files stay linked."""
    out: List[Dict[str, Any]] = []
    for jp in sorted(runs_dir.glob(CAPACITY_PREFIX + "*.json"),
                     reverse=True):
        stamp = jp.stem[len(CAPACITY_PREFIX):]
        try:
            d = json.loads(jp.read_text(encoding="utf-8"))
        except Exception:                            # noqa: BLE001
            d = {}
        wls = d.get("workloads") or d.get("scenarios") or {}
        scenarios = "、".join(
            (v or {}).get("label", k) for k, v in wls.items()) or "—"
        cells = d.get("cells") or {}
        flagged = sum(1 for c in cells.values()
                      if isinstance(c, dict)
                      and (c.get("beyond") or c.get("false_hits")))
        out.append({
            "stamp": stamp,
            "endpoint": d.get("endpoint") or "—",
            "scenarios": scenarios,
            "concurrency": "/".join(str(c) for c in d.get("concurrency") or [])
                           or "—",
            "cells": len(cells),
            "flagged": flagged,
            "md": jp.with_suffix(".md"),
            "html": jp.with_suffix(".html"),
            "json": jp,
        })
    return out


def capacity_pointer(runs_dir: Path) -> str:
    """One-line index.html → capacity-series pointer: what exists on disk
    right now, without the capacity script having re-rendered anything."""
    runs = collect_capacity(runs_dir)
    if not runs:
        return ("<div class='meta'>并列系列：<a href='./capacity-index.html'>"
                "容量阶梯</a>（暂无运行——跑一次 <code>capacity_sweep.py</code>"
                " 就会出现在那里）</div>")
    bad = sum(1 for r in runs if r["flagged"])
    return ("<div class='meta'>并列系列：<a href='./capacity-index.html'>"
            "容量阶梯</a> · 共 %d 次运行，最近 %s（并发 %s · %d 格%s）"
            "</div>"
            % (len(runs), html_mod.escape(runs[0]["stamp"]),
               html_mod.escape(runs[0]["concurrency"]), runs[0]["cells"],
               " · ⚠%d" % bad if bad else ""))


def capacity_history_table(runs_dir: Path) -> str:
    """History table for the capacity centre page (new → old)."""
    runs = collect_capacity(runs_dir)
    if not runs:
        return ("<p>（暂无历史报告——跑一次 <code>capacity_sweep.py</code> "
                "就会出现在这里）</p>")
    rows = []
    for r in runs:
        if r["html"].is_file():
            view = '<a href="%s">HTML</a>' % html_mod.escape(r["html"].name)
        elif r["md"].is_file():
            view = '<a href="%s">MD</a>' % html_mod.escape(r["md"].name)
        else:
            view = "—"
        dl = []
        if r["md"].is_file():
            dl.append('<a href="%s" download>md</a>'
                      % html_mod.escape(r["md"].name))
        if r["json"].is_file():
            dl.append('<a href="%s" download>json</a>'
                      % html_mod.escape(r["json"].name))
        gate = "—" if not r["cells"] else (
            "⚠ %d/%d 格标记" % (r["flagged"], r["cells"]) if r["flagged"]
            else "✅ %d 格" % r["cells"])
        rows.append("<tr><td>%s</td><td><code>%s</code></td><td>%s</td>"
                    "<td>%s</td><td>%s</td><td>%s</td><td>%s</td></tr>"
                    % (html_mod.escape(r["stamp"]),
                       html_mod.escape(str(r["endpoint"])),
                       html_mod.escape(r["scenarios"]),
                       html_mod.escape(r["concurrency"]),
                       gate, view, " ".join(dl) or "—"))
    return ("<table><thead><tr><th>运行 (stamp)</th><th>endpoint</th>"
            "<th>场景</th><th>并发</th><th>门禁/标记</th><th>查看</th>"
            "<th>下载</th></tr></thead><tbody>%s</tbody></table>"
            % "".join(rows))


def write_center(runs_dir: Path, *, css: str, title: str, heading: str,
                 intro: str, active: str, current_stamp: str,
                 inline: Callable[[str], str]) -> Path:
    """A report centre page: switcher, latest run inlined, full history.

    The latest capacity run's markdown is converted and passed through
    ``inline(md_html_body)``, which rewrites relative chart <img> tags to
    inline SVG (each caller passes its own _inline_chart_imgs).  A run
    whose files cannot be read degrades to the history table alone.
    """
    body = ""
    runs = collect_capacity(runs_dir)
    md = runs_dir / ("%s%s.md" % (CAPACITY_PREFIX, current_stamp))
    if current_stamp == "-" and runs:
        md = runs[0]["md"]
    if md.is_file():
        try:
            body = inline(md_html(md.read_text(encoding="utf-8")))
        except Exception:                            # noqa: BLE001
            body = ""
    doc = ("<!DOCTYPE html><html lang=zh><head><meta charset=utf-8>"
           "<meta name=viewport content='width=device-width,initial-scale=1'>"
           "<title>%s</title><style>%s</style></head>"
           "<body>%s<h1>%s</h1>"
           '<div class="meta">%s · 服务器根目录 <code>runs/</code> · 生成于 %s'
           "</div>"
           "<h2>最近一次运行：%s</h2>%s"
           "<h2>历史结果（新 → 旧）</h2>%s"
           "</body></html>"
           % (html_mod.escape(title), css, switcher_bar(active),
              html_mod.escape(heading), intro,
              time.strftime("%Y-%m-%d %H:%M:%S"),
              html_mod.escape((runs[0]["stamp"] if runs else current_stamp)),
              body,
              capacity_history_table(runs_dir)))
    path = runs_dir / "capacity-index.html"
    path.write_text(doc, encoding="utf-8")
    return path


def md_html(md_text: str) -> str:
    """Markdown → HTML without importing the sibling script (kept lazy so
    this module stays import-cheap and cycle-free)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "cache_benefit", Path(__file__).resolve().parent / "cache_benefit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                       # type: ignore
    return mod.md_to_html(md_text)
