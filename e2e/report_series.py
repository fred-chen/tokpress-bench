"""report_series — 报告中心里并列的报告系列（cache_benefit 与 capacity_sweep 共用）。

两份 e2e 报表是**并列**关系：同一台 http.server（根目录 runs/）下各有数据
浏览器页（`capacity-index.html` 缓存扩容性能、`cache-benefit.html` 缓存收益阶梯），
页面顶部用同一组切换按钮直达对方；`index.html` 是统一入口——直接在首页选数据
文件，按 payload 类型转到对应系列的页面（见 e2e/viewer.py），不再是两选一的菜单。
本模块只放两边都需要、又不该互相 import 的公共件：系列清单、容量系列的磁盘发现、
切换按钮与历史表渲染。
"""
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional
import html as html_mod
import json
import time

HOME_FILE = "index.html"
ROOT_DIR = Path(__file__).resolve().parent.parent

SERIES: List[Dict[str, str]] = [
    {"key": "cache-benefit", "label": "缓存收益阶梯",
     "index": "cache-benefit.html", "prefix": "e2e-cache-benefit-",
     "desc": "逐层强制放置（device / host / storage）：每层相对重算与相对"
             "上一层的 TTFT、端到端 prefill/decode tok/s 收益。",
     "script": "e2e/cache_benefit.py"},
    {"key": "capacity", "label": "缓存扩容性能",
     "index": "capacity-index.html", "prefix": "e2e-capacity-",
     "desc": "每加一层缓存（HBM → +L2 → +L3）能多撑多少并发、越界后推理性能"
             "（TTFT / 吞吐 / TPOT / 整波完成时间）怎么退化。默认直跑（不假设"
             "层级配置，一条「当前部署」曲线，适合改引擎参数前后各跑一次再 "
             "--compare 合并）；加 --tiers device,host,storage 则按容量分层测。",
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
            if d.get("split_of"):          # per-scenario data facet
                continue                   # not a run of its own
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


def switcher_bar(active: str) -> str:
    """Top-of-page pill bar linking every report series; the active series
    renders as a highlighted, non-clickable pill."""
    if active in ("", "home", HOME_FILE):
        pills = ['<span class="on">报告首页</span>']
    else:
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
        if d.get("split_of"):              # data facet, not its own run
            continue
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
                "缓存扩容性能</a>（暂无运行——跑一次 <code>capacity_sweep.py</code>"
                " 就会出现在那里）</div>")
    bad = sum(1 for r in runs if r["flagged"])
    return ("<div class='meta'>并列系列：<a href='./capacity-index.html'>"
            "缓存扩容性能</a> · 共 %d 次运行，最近 %s（并发 %s · %d 格%s）"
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


# ------------------------------------------------------- engine / detect --
# Both reports must say WHICH engine they measured and how big each cache layer
# is: without it a "cache tier" number is unattributable (the same curve means
# something else on a 656k-token HBM than on a 3M-token one).  Everything here
# comes from one read-only `kvpress detect`, stored in the payload.
LAYER_LABELS = (("device", "HBM（device）"), ("host", "L2（host）"),
                ("storage", "L3（storage）"))
# stable display order: a transposed compare table must not reorder itself
# depending on which run happens to have which layer
ENGINE_ROW_ORDER = ("引擎 / 版本", "端点", "模型", "推理配置", "HBM（device）",
                    "L2（host）", "L3（storage）", "分层缓存（L2/L3）",
                    "页 / 预填充块", "可控制项", "探测")


def _row_rank(label: str) -> int:
    return (ENGINE_ROW_ORDER.index(label)
            if label in ENGINE_ROW_ORDER else len(ENGINE_ROW_ORDER))


def _tok(v: Any) -> str:
    if v is None:
        return "—"
    if isinstance(v, float) and not v.is_integer():
        return "{:,.1f}".format(v)
    return "{:,.0f}".format(float(v))


def _server(det: Dict[str, Any]) -> Dict[str, Any]:
    return (det or {}).get("server_info") or {}


def _metrics(det: Dict[str, Any]) -> Dict[str, Any]:
    return (det or {}).get("metrics") or {}


def _metric_int(det: Dict[str, Any], name: str) -> Optional[float]:
    v = _metrics(det).get(name)
    if isinstance(v, dict):                       # labelled family -> sum
        try:
            return float(sum(x for x in v.values() if isinstance(x, (int, float))))
        except (TypeError, ValueError):
            return None
    return float(v) if isinstance(v, (int, float)) else None


def layer_tokens(det: Optional[Dict[str, Any]],
                 caps: Optional[Dict[str, Any]] = None) -> Dict[str, Optional[float]]:
    """Per-tier capacity in tokens: prefer the detect doc, fall back to the
    caps dict older payloads carry."""
    det = det or {}
    caps = caps or {}
    si = _server(det)
    cache = det.get("cache") or {}
    device = cache.get("device_tokens")
    if device is None:
        device = si.get("max_total_num_tokens")
    if device is None:
        device = caps.get("device_tokens")
    host = cache.get("host_tokens")
    if host is None:
        host = _metric_int(det, "hicache_host_total_tokens")
    if host is None:
        host = _metric_int(det, "sglang:hicache_host_total_tokens")
    if host is None:
        host = caps.get("host_tokens")
    storage = cache.get("storage_total_tokens")
    if storage is None:
        storage = _metric_int(det, "hicache_storage_total_tokens")
    if storage is None:
        storage = caps.get("storage_tokens")
    return {"device": device, "host": host, "storage": storage}


def engine_rows(det: Optional[Dict[str, Any]],
                caps: Optional[Dict[str, Any]] = None,
                source: Optional[str] = None) -> List[Tuple[str, str]]:
    """(label, value) pairs for the engine card / table."""
    det = det or {}
    caps = caps or {}
    si = _server(det)
    caps_ = det.get("capabilities") or {}
    toks = layer_tokens(det, caps)
    engine = det.get("engine") or caps.get("engine")
    version = det.get("version") or caps.get("version")
    models = det.get("models") or []
    model = models[0] if models else None
    model_path = si.get("model_path")
    rows: List[Tuple[str, str]] = []
    if engine:
        bits = [str(engine)]
        if version:
            bits.append(str(version))
        if det.get("confidence"):
            bits.append("detect 置信度 %s" % det["confidence"])
        rows.append(("引擎 / 版本", " · ".join(bits)))
    if det.get("endpoint") or caps.get("endpoint"):
        rows.append(("端点", str(det.get("endpoint") or caps.get("endpoint"))))
    if model or model_path:
        m = model or ""
        if model_path and model_path != model:
            m = ("%s（%s）" % (m, model_path)) if m else str(model_path)
        rows.append(("模型", m))
    if si.get("context_length") or si.get("kv_cache_dtype") or si.get("tp_size"):
        bits = []
        if si.get("context_length"):
            bits.append("上下文 %s tok" % _tok(si["context_length"]))
        if si.get("kv_cache_dtype"):
            bits.append("KV %s" % si["kv_cache_dtype"])
        if si.get("tp_size"):
            bits.append("tp%s/pp%s" % (si.get("tp_size"),
                                       si.get("pp_size") or 1))
        rows.append(("推理配置", " · ".join(bits)))
    # one row per cache layer -- the point of the whole report
    for key, label in LAYER_LABELS:
        v = toks.get(key)
        layers = caps_.get("layers") or caps.get("cache_layers") or []
        if v:
            txt = "%s tok" % _tok(v)
            if key == "storage" and si.get("hicache_storage_backend"):
                txt += "（%s）" % si["hicache_storage_backend"]
            rows.append((label, txt))
        elif key == "storage" and si.get("hicache_storage_backend"):
            rows.append((label, "%s（后端不报总容量）"
                         % si["hicache_storage_backend"]))
        elif key in layers:
            rows.append((label, "有这一层，但引擎没报总容量"))
        elif layers:
            rows.append((label, "无（这台引擎没开这一层）"))
        elif det or caps:
            rows.append((label, "引擎没报"))
    if toks.get("host") or si.get("enable_hierarchical_cache"):
        bits = ["%s" % ("开" if si.get("enable_hierarchical_cache")
                        else "关")]
        if si.get("hicache_ratio"):
            bits.append("ratio %s" % si["hicache_ratio"])
        if si.get("hicache_io_backend"):
            bits.append("io %s" % si["hicache_io_backend"])
        if si.get("hicache_write_policy"):
            bits.append("写回 %s" % si["hicache_write_policy"])
        rows.append(("分层缓存（L2/L3）", " · ".join(bits)))
    if si.get("page_size") or si.get("chunked_prefill_size"):
        bits = []
        if si.get("page_size"):
            bits.append("page %s" % _tok(si["page_size"]))
        if si.get("chunked_prefill_size"):
            bits.append("chunked_prefill %s" % _tok(si["chunked_prefill_size"]))
        if si.get("max_prefill_tokens"):
            bits.append("max_prefill %s" % _tok(si["max_prefill_tokens"]))
        rows.append(("页 / 预填充块", " · ".join(bits)))
    ctl = caps_.get("control") or []
    if ctl or si.get("disable_radix_cache") is not None:
        bits = []
        if ctl:
            bits.append("可控制：" + " / ".join(str(c) for c in ctl))
        if si.get("disable_radix_cache"):
            bits.append("radix cache 已关闭")
        if bits:
            rows.append(("可控制项", " · ".join(bits)))
    when = det.get("probed_at")
    if when:                      # the source string alone is not evidence
        rows.append(("探测", " · ".join(x for x in (when, source) if x)))
    return rows


def engine_block(det: Optional[Dict[str, Any]],
                 caps: Optional[Dict[str, Any]] = None,
                 source: Optional[str] = None,
                 note: Optional[str] = None) -> List[str]:
    """Markdown lines for the engine card: a small two-column table plus the
    one sentence that says where the numbers come from."""
    rows = sorted(engine_rows(det, caps, source), key=lambda kv: _row_rank(kv[0]))
    head: List[str] = ["**引擎与缓存（detect 结果）**", ""]
    if not rows:
        head.append("> 这次运行没有留下引擎探测结果（旧数据文件）；"
                    "重跑一次即可看到引擎型号、每层缓存容量与页/chunk 口径。")
        head.append("")
        return head
    head.append("| 项 | 值 |")
    head.append("|---|---|")
    for k, v in rows:
        head.append("| %s | %s |" % (k, v))
    head.append("")
    head.append("> %s" % (note or "每层容量来自一次只读的 `kvpress detect`；"
                                 "报告里的 K（预热行数）就是按这些数字折算的。"))
    head.append("")
    return head


def engine_compare_block(runs: List[Tuple[str, Dict[str, Any],
                                           Dict[str, Any]]],
                         sources: Optional[Dict[str, str]] = None) -> List[str]:
    """Transposed engine table for a --compare report: one column per run."""
    sources = sources or {}
    rows_by_run = [engine_rows(det, caps, sources.get(name))
                   for name, det, caps in runs]
    labels: List[str] = []
    for rows in rows_by_run:
        for k, _v in rows:
            if k not in labels:
                labels.append(k)
    labels.sort(key=_row_rank)
    if not labels:
        return []
    out = ["**引擎与缓存（detect 结果）**", "",
           "| 项 | %s |" % " | ".join(name for name, _d, _c in runs),
           "|" + "---|" * (len(runs) + 1)]
    for label in labels:
        cells = []
        for rows in rows_by_run:
            val = next((v for k, v in rows if k == label), "—")
            cells.append(val)
        out.append("| %s | %s |" % (label, " | ".join(cells)))
    out += ["", "> 每列是那次运行自带的 detect 结果；容量决定每档部署的 K，"
            "所以跨引擎/跨容量的对比必须先对齐这张表。", ""]
    return out


def find_detection(payload: Dict[str, Any]) -> Optional[Dict[str, Any]]:
    """Detect doc from a payload, or -- for payloads written before it was
    stored -- from any analysis file the cells point at.  Read-only."""
    det = payload.get("detection")
    if det:
        return det
    caps = payload.get("capacities") or {}
    if isinstance(caps.get("detection"), dict):
        return caps["detection"]
    for cell in (payload.get("cells") or {}).values():
        if not isinstance(cell, dict):
            continue
        # capacity-sweep cells carry one `measure`; cache-benefit cells carry a
        # list of `measurements` (one per repeat)
        holders = [cell.get("measure")] + list(cell.get("measurements") or [])
        for measure in holders:
            path = (measure or {}).get("analysis_path")
            if not path:
                continue
            try:
                p = Path(path)
                doc = json.loads((p if p.is_absolute() else ROOT_DIR / p)
                                 .read_text(encoding="utf-8"))
            except Exception:                        # noqa: BLE001
                continue
            d = doc.get("detection")
            if d:
                return d
    return None


def md_html(md_text: str) -> str:
    """Markdown → HTML without importing the sibling script (kept lazy so
    this module stays import-cheap and cycle-free)."""
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        "cache_benefit", Path(__file__).resolve().parent / "cache_benefit.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)                       # type: ignore
    return mod.md_to_html(md_text)
