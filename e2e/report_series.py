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

HOME_FILE = "index.html"

SERIES: List[Dict[str, str]] = [
    {"key": "cache-benefit", "label": "缓存收益阶梯",
     "index": "cache-benefit.html", "prefix": "e2e-cache-benefit-",
     "desc": "逐层强制放置（device / host / storage）：每层相对重算与相对"
             "上一层的 TTFT、端到端 prefill/decode tok/s 收益。",
     "script": "e2e/cache_benefit.py"},
    {"key": "capacity", "label": "容量阶梯",
     "index": "capacity-index.html", "prefix": "e2e-capacity-",
     "desc": "场景 × 并发曲线。默认直跑（不假设层级配置，一条「当前部署」曲线，"
             "适合改引擎参数前后各跑一次再 --compare 合并）；加 --tiers "
             "device,host,storage 则测容量阶梯：各档能撑住多少并发、越界后"
             "每请求 TTFT、decode 速度、端到端时间怎么塌。",
     "script": "e2e/capacity_sweep.py"},
]

CAPACITY_PREFIX = "e2e-capacity-"


def _scan(runs_dir: Path, prefixes: List[str]) -> List[Dict[str, Any]]:
    """Runs of one series on disk, newest first, from their JSON payloads
    (unreadable JSON degrades to a bare row so the files stay linked)."""
    seen: set = set()
    out: List[Dict[str, Any]] = []
    for prefix in prefixes:
        for jp in sorted(runs_dir.glob(prefix + "*.json"), reverse=True):
            stamp = jp.stem[len(prefix):]
            if stamp in seen:
                continue
            seen.add(stamp)
            try:
                d = json.loads(jp.read_text(encoding="utf-8"))
            except Exception:                        # noqa: BLE001
                d = {}
            if d.get("kind") == "compare":
                # a merged comparison report, not a single sweep
                runs = d.get("runs") or []
                out.append({
                    "stamp": stamp,
                    "endpoint": (runs[0].get("endpoint") if runs
                                 else d.get("endpoint")) or "—",
                    "runs_md": jp.with_suffix(".md"),
                    "runs_html": jp.with_suffix(".html"),
                    "runs_json": jp,
                    "detail": "对比 %d 次运行 · 基准 %s%s" % (
                        len(runs), d.get("baseline") or "—",
                        " · %s" % d["label"] if d.get("label") else ""),
                })
                continue
            wls = d.get("workloads") or d.get("scenarios") or {}
            out.append({
                "stamp": stamp,
                "endpoint": d.get("endpoint") or "—",
                "runs_md": jp.with_suffix(".md"),
                "runs_html": jp.with_suffix(".html"),
                "runs_json": jp,
                "detail": "并发 %s · %d 负载 · %d 格" % (
                    "/".join(str(c) for c in d.get("concurrency") or []) or "—",
                    len(wls), len(d.get("cells") or {})),
            })
    out.sort(key=lambda r: r["stamp"], reverse=True)
    return out


def collect_benefit(runs_dir: Path) -> List[Dict[str, Any]]:
    return _scan(runs_dir, ["e2e-cache-benefit-", "e2e-ttft-benefit-"])


def collect_capacity_runs(runs_dir: Path) -> List[Dict[str, Any]]:
    return _scan(runs_dir, [CAPACITY_PREFIX])


def portal(runs_dir: Path, css: str) -> Path:
    """The landing page at `/` (index.html): one card per e2e report
    series -- what it measures, which script writes it, how many runs exist
    and a direct link to the newest one.  Adding a third e2e script means
    adding one SERIES entry; this page and the switcher pick it up."""
    cards = []
    for entry in SERIES:
        runs = (_scan(runs_dir, [entry["prefix"]])
                if entry["prefix"] != CAPACITY_PREFIX
                else collect_capacity_runs(runs_dir))
        if entry["prefix"] == "e2e-cache-benefit-":
            runs = collect_benefit(runs_dir)
        latest = runs[0] if runs else None
        body = ("<div class='meta'>暂无运行 · 跑一次 <code>%s</code> 就会出现在这里</div>"
                % html_mod.escape(entry["script"]) if not latest else
                "<div class='meta'>共 %d 次运行 · 最近 <code>%s</code> · <code>%s</code><br>"
                "%s</div>"
                % (len(runs), html_mod.escape(latest["stamp"]),
                   html_mod.escape(str(latest["endpoint"])),
                   html_mod.escape(latest["detail"])))
        links = ("<div class='banner'><a href='./%s'>进入%s中心</a></div>"
                 % (html_mod.escape(entry["index"]),
                    html_mod.escape(entry["label"])))
        if latest and latest["runs_html"].is_file():
            links += ("<div class='meta'>最新明细：<a href='./%s'>HTML</a>"
                      " · <a href='./%s' download>md</a> · "
                      "<a href='./%s' download>json</a></div>"
                      % (html_mod.escape(latest["runs_html"].name),
                         html_mod.escape(latest["runs_md"].name),
                         html_mod.escape(latest["runs_json"].name)))
        cards.append("<div class='card'><h2>%s</h2>%s%s</div>"
                     % (html_mod.escape(entry["label"]),
                        html_mod.escape(entry["desc"]), body + links))
    doc = ("<!DOCTYPE html><html lang=zh><head><meta charset=utf-8>"
           "<meta name=viewport content='width=device-width,initial-scale=1'>"
           "<title>e2e 报告首页</title><style>%s"
           ".card{border:1px solid #d0d7de;border-radius:12px;padding:6px "
           "18px 14px;margin:18px 0;background:#fff}"
           ".card h2{margin-top:14px;border-left:4px solid #2f6feb;"
           "padding-left:10px}"
           "@media (prefers-color-scheme:dark){.card{border-color:#30363d;"
           "background:#111826}}</style></head>"
           "<body><h1>e2e 报告首页</h1>"
           '<div class="meta">同一台 http.server（根目录 <code>runs/</code>）'
           "上的 %d 类报告，点击进入各自中心页查看明细与历史 · 生成于 %s"
           "</div>%s</body></html>"
           % (css, len(SERIES), time.strftime("%Y-%m-%d %H:%M:%S"),
              "".join(cards)))
    path = runs_dir / HOME_FILE
    path.write_text(doc, encoding="utf-8")
    return path


def switcher_bar(active: str) -> str:
    """Top-of-page pill bar linking every report series; the active series
    renders as a highlighted, non-clickable pill."""
    pills = ['<a class="home" href="./index.html">报告首页</a>']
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
