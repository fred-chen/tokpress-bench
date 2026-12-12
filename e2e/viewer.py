"""Shared data/presentation split for the two e2e report series.

There used to be one frozen `e2e-*.html` per run: markdown converted on the
server, charts baked into SVG.  A snapshot is fine as an archive but useless
for exploring -- comparing runs meant regenerating a report server-side, and a
run that appeared after a page was written stayed invisible to it.  Both work-
arounds are gone: `--compare` was removed (the page IS the comparator) and
per-run HTML emission too, so a run is now pure data and THIS page is the only
renderer.  Old per-run pages still open if they are on disk; nothing new
writes them.

This module carries only the PRESENTATION.  The page it writes contains no run
data at all: it starts empty, lists whatever payloads the catalogue knows about,
and once the user picks one or more of them it fetches them with `fetch()` and
draws tables and charts in the browser.  One page therefore serves yesterday's
and tomorrow's runs, and any number of them side by side.

Two series, one catalogue
-------------------------
    runs/index.html                the loader at `/` (any series)
    runs/report-catalogue.json     what exists (rewritten after every run)
    runs/capacity-index.html       capacity sweeps   (e2e/multi_turn_gain.py)
    runs/cache-benefit.html        cache benefit     (e2e/tier_hit_gain.py)

The home page has no per-series buttons: you pick data files there, and it
dispatches on the payload's `schema` -- one series goes straight to that
series' page (`?runs=` preselected), a mixed set is drawn on the home page
itself.  The series pages filter the catalogue by their own series, and their
renderer also accepts a payload of the other series.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

CATALOGUE_NAME = "report-catalogue.json"
HOME_NAME = "index.html"

# (series id, payload prefixes, schema prefixes)
SERIES: List[Dict[str, Any]] = [
    {"id": "capacity", "page": "capacity-index.html",
     "alias": "capacity-viewer.html",
     "prefixes": ("multi-turn-gain-", "e2e-capacity-"),
     "schemas": ("kvpress.e2e.capacity-sweep/",),
     "title": "e2e 多轮会话收益分析 · 数据浏览器"},
    {"id": "benefit", "page": "cache-benefit.html",
     "alias": "benefit-viewer.html",
     "prefixes": ("tier-hit-gain-", "e2e-cache-benefit-",
                  "e2e-ttft-benefit-"),
     "schemas": ("kvpress.e2e.cache-benefit/",
                 "kvpress.e2e.ttft-benefit/"),
     "title": "e2e 缓存收益阶梯 · 数据浏览器"},
]

# Same vocabulary as multi_turn_gain.PROFILES; payloads also carry
# `profile_meta`, so a page from an older checkout still labels a newer run.
DEFAULT_PROFILE_META: Dict[str, Dict[str, Any]] = {
    "device": {"label": "仅 HBM（device）", "tiers": ["device"],
               "missing": ["host", "storage"]},
    "device+host": {"label": "HBM + L2（device+host）",
                    "tiers": ["device", "host"], "missing": ["storage"]},
    "device+storage": {"label": "HBM + L3（device+storage）",
                       "tiers": ["device", "storage"], "missing": ["host"]},
    "device+host+storage": {"label": "HBM + L2 + L3（全开）",
                            "tiers": ["device", "host", "storage"],
                            "missing": []},
    # flat runs are one deployment measured as-is: no name to show
    "live": {"label": "",
             "tiers": ["device", "host", "storage"], "missing": []},
}


def _series_for(path_name: str) -> Optional[Dict[str, Any]]:
    for ser in SERIES:
        if any(path_name.startswith(p) for p in ser["prefixes"]):
            return ser
    return None


# --------------------------------------------------------------- catalogue --
def _capacity_entry(path: Path, doc: Dict[str, Any]) -> Dict[str, Any]:
    cells = list((doc.get("cells") or {}).values())
    return {
        "file": path.name, "series": "capacity",
        "stamp": doc.get("stamp") or path.stem,
        "label": doc.get("label") or "",
        "flat": bool(doc.get("flat")),
        "turns": int(doc.get("turns") or 1),
        "endpoint": doc.get("endpoint"),
        "engine": doc.get("engine"),
        "cells": len(cells),
        "concurrency": sorted({int(c.get("conc") or 0) for c in cells}),
        "profiles": list(doc.get("profiles") or []),
        "workloads": [str((w or {}).get("label") or wid)
                      for wid, w in (doc.get("workloads") or {}).items()],
        "generated_at": doc.get("generated_at"),
    }


def _benefit_entry(path: Path, doc: Dict[str, Any]) -> Dict[str, Any]:
    cells = list((doc.get("cells") or {}).values())
    scen = [str((s or {}).get("label") or k)
            for k, s in (doc.get("scenarios") or {}).items()]
    specs = [str((s or {}).get("label") or k)
             for k, s in (doc.get("specs") or {}).items()]
    conc = set()
    for c in cells:
        key = str(c.get("_key") or "")
        if "xc" in key:
            try:
                conc.add(int(key.split("xc", 1)[1].split("xd", 1)[0]))
            except ValueError:
                pass
    return {
        "file": path.name, "series": "benefit",
        "stamp": doc.get("stamp") or path.stem,
        "label": "、".join(scen + specs),
        "flat": False, "turns": 1,
        "endpoint": doc.get("endpoint"),
        "engine": None,
        "cells": len(cells),
        "concurrency": sorted(x for x in conc if x),
        "layers": list(doc.get("layers") or []),
        "workloads": scen + specs,
        "generated_at": None,
    }


def build_catalogue(runs_dir: Path) -> Dict[str, Any]:
    """Every loadable payload, newest first, reusing entries for unchanged files.

    `--compare` payloads are skipped (facets, not cells), and so are
    per-scenario split files (`split_of`): one run is one row, whatever
    copies of its data exist for external tooling.  A payload is
    ~130 KB and there are hundreds of analysis files next to them, so an entry is
    reused while size+mtime are unchanged instead of re-reading every JSON.
    """
    runs_dir = Path(runs_dir)
    previous: Dict[str, Dict[str, Any]] = {}
    cpath = runs_dir / CATALOGUE_NAME
    if cpath.is_file():
        try:
            prev = json.loads(cpath.read_text(encoding="utf-8"))
            # /2: per-scenario facets (split_of) stay out of the catalogue.
            # A /1 catalogue may still list them, so it is rebuilt from the
            # payloads instead of trusted for cache reuse.
            if prev.get("schema") == "kvpress.e2e.report-catalogue/2":
                for entry in (prev.get("runs") or []):
                    previous[str(entry.get("file"))] = entry
        except Exception:                              # noqa: BLE001
            previous = {}

    entries: List[Dict[str, Any]] = []
    seen = set()
    for ser in SERIES:
        for prefix in ser["prefixes"]:
            for path in runs_dir.glob(prefix + "*.json"):
                if path.name in seen:
                    continue
                seen.add(path.name)
                try:
                    stat = path.stat()
                except OSError:
                    continue
                mtime = time.strftime("%Y-%m-%d %H:%M:%S",
                                      time.localtime(stat.st_mtime))
                cached = previous.get(path.name)
                if (cached and cached.get("size") == stat.st_size
                        and cached.get("mtime") == mtime
                        and cached.get("series") == ser["id"]):
                    entries.append(cached)
                    continue
                try:
                    doc = json.loads(path.read_text(encoding="utf-8"))
                except Exception:                      # noqa: BLE001
                    continue
                schema = str(doc.get("schema", ""))
                # the FILE NAME already decides the series; the schema check
                # only guards against a foreign payload that happens to share
                # the prefix (hand-written fixtures carry no schema at all)
                if schema and not any(schema.startswith(p)
                                      for p in ser["schemas"]):
                    continue
                if doc.get("split_of"):
                    continue          # per-scenario facet: the bundle already
                                      # lists these cells; the facet is the
                                      # external-tool contract, not a run
                if not isinstance(doc.get("cells"), dict) or not doc["cells"]:
                    continue                            # compare / malformed
                if ser["id"] == "capacity":
                    entry = _capacity_entry(path, doc)
                else:
                    for key, cell in doc["cells"].items():
                        if isinstance(cell, dict):
                            cell["_key"] = key
                    entry = _benefit_entry(path, doc)
                entry.update({"size": stat.st_size, "mtime": mtime})
                entries.append(entry)
    entries.sort(key=lambda e: (e.get("mtime") or "", e.get("file") or ""),
                 reverse=True)
    return {"schema": "kvpress.e2e.report-catalogue/2",
            "generated_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
            "runs": entries}


def write_catalogue(runs_dir: Path) -> Path:
    runs_dir = Path(runs_dir)
    path = runs_dir / CATALOGUE_NAME
    path.write_text(json.dumps(build_catalogue(runs_dir), ensure_ascii=False,
                               indent=2) + "\n", encoding="utf-8")
    return path


# -------------------------------------------------------------------- HTML --
_CSS = """
.wrap { max-width: 1240px; }
.bar { display: flex; gap: 8px; align-items: center; flex-wrap: wrap;
       margin: 14px 0 18px; }
button, .btn { font: inherit; padding: 5px 12px; border-radius: 6px;
       border: 1px solid #b8c2d0; background: #fff; color: #1c1e21;
       cursor: pointer; text-decoration: none; display: inline-block; }
button:hover, .btn:hover { background: #eef2f8; }
button.primary { background: #2f6feb; border-color: #2f6feb; color: #fff; }
button.primary:hover { background: #2459c4; }
button:disabled { opacity: .45; cursor: default; }
#status { color: #57606a; font-size: .9em; }
.hint, .warn { color: #57606a; font-size: .92em; }
.warn { color: #b3541e; }
.pick { max-height: 340px; overflow: auto; border: 1px solid #d0d7de;
        border-radius: 8px; padding: 6px 10px; background: #fff; }
.pick table { margin: 4px 0; }
.pick td, .pick th { font-size: .9em; padding: 4px 8px; }
.pick th { white-space: nowrap; }
.tag { display: inline-block; font-size: .78em; padding: 0 6px; border-radius: 4px;
       background: #eef2f8; color: #3a4a5e; margin-left: 4px; }
.tag.flat { background: #fdeee9; color: #a3402a; }
.chips { display: flex; gap: 6px; flex-wrap: wrap; margin: 6px 0 14px; }
.chip { border: 1px solid #2f6feb; color: #2f6feb; background: #f2f6ff;
        border-radius: 14px; padding: 2px 10px; font-size: .86em; }
.legend { display: flex; flex-wrap: wrap; gap: 10px 18px; margin: 4px 0 8px;
          font-size: .88em; }
.legend i { display: inline-block; width: 22px; height: 3px;
            vertical-align: middle; margin-right: 6px; border-radius: 2px; }
.plot { background: #fff; border: 1px solid #e3e8ef; border-radius: 10px;
        padding: 6px 8px 2px; margin: 8px 0 18px; overflow-x: auto; }
.plot svg { display: block; }
#out table { display: block; overflow-x: auto; white-space: nowrap; }
#out h2 { margin-top: 32px; }
#out h3 { margin-top: 22px; }
/* capacity report blocks: one banner per big block, a ruled sub-heading per
   chart.  The accent lives in --blk so the dark block below only restyles it
   -- same one-line pattern the base sheet uses for its own colours. */
:root { --blk: #2563eb; }
.ax-t { display: flex; align-items: center; gap: 6px; margin: 12px 0 2px; }
.ax-l { font-size: 11px; color: #8b949e; }
.ax-b { font-size: 11px; padding: 2px 10px; border-radius: 999px;
        border: 1px solid #d0d7de; background: transparent; color: inherit;
        cursor: pointer; }
.ax-b.on { border-color: var(--blk); color: var(--blk); font-weight: 600; }
svg.measurable { cursor: crosshair; user-select: none; -webkit-user-select: none; }
.blk-h { display: flex; align-items: baseline; gap: 12px; margin: 34px 0 6px;
         padding-bottom: 7px; border-bottom: 2px solid;
         border-image: linear-gradient(90deg, var(--blk), transparent) 1; }
.blk-no { font: 700 28px/1 ui-monospace, "SF Mono", Menlo, Consolas, monospace;
          color: var(--blk); }
.blk-t { font-size: 20px; font-weight: 600; }
.blk-tag { font-size: 11px; letter-spacing: 2px; text-transform: uppercase;
           color: #6a737d; }
.blk-sub { font-size: 14px; font-weight: 600; margin: 18px 0 4px;
           border-left: 3px solid var(--blk); padding-left: 9px; }
h5.blk-sub { margin-top: 18px; }
.empty { border: 1px dashed #c6cfda; border-radius: 10px; padding: 26px;
         text-align: center; color: #6a737d; background: #fbfcfe; }
td.num { font-variant-numeric: tabular-nums; }
.bar .sep { color: #8a93a0; font-size: .86em; margin: 0 2px 0 10px; }
.bar input { padding: 5px 8px; border: 1px solid #b8c2d0; border-radius: 6px;
             font: inherit; min-width: 180px; }
button.sbtn.on, button.fbtn.on { background: #2f6feb; border-color: #2f6feb;
             color: #fff; }
#picker table td, #picker table th { white-space: nowrap; }
#picker tr.frow { cursor: pointer; }
#picker tr.frow:hover td { background: #f2f6ff; }
#picker tr.frow:focus-within td { background: #f2f6ff; }
.plot svg text { fill: #57606a; }
/* the viewer shell owns its components: the base CSS dark block covers the
   report pages, but .pick/.plot/buttons/tags are defined HERE, in light
   only -- under prefers-color-scheme dark they stayed white panels carrying
   the page's LIGHT-INHERITED text (white on white).  Full dark counterpart:
   every surface, border and grey here has a dark twin. */
@media (prefers-color-scheme: dark) {
  :root { --blk: #4f8ff7; }
  .blk-tag { color: #8b949e; }
  .pick { background: #0d1117; border-color: #30363d; }
  .plot { background: #0d1117; border-color: #30363d; }
  .plot svg text { fill: #9aa4b2; }
  .plot svg line[stroke="#e8edf3"] { stroke: #1d2733; }
  .plot svg line[stroke="#c6cfda"] { stroke: #3d444d; }
  #status { color: #8b949e; }
  .hint, .warn { color: #8b949e; }
  .warn { color: #e3b341; }
  button, .btn { background: #21262d; border-color: #30363d;
                 color: #e6edf3; }
  button:hover, .btn:hover { background: #2d333b; }
  button.primary { background: #1f6feb; border-color: #1f6feb;
                   color: #fff; }
  button.primary:hover { background: #388bfd; }
  button.sbtn.on, button.fbtn.on { background: #1f6feb;
                   border-color: #1f6feb; color: #fff; }
  .bar input { background: #0d1117; border-color: #30363d;
               color: #e6edf3; }
  .tag { background: #1d2733; color: #a8c7fa; }
  .tag.flat { background: #2d1d16; color: #f0a58a; }
  .chip { background: #16202c; color: #58a6ff; border-color: #30363d; }
  .empty { background: #10161f; border-color: #30363d; color: #8b949e; }
  .pick td, .pick th { border-color: #30363d; }
  #picker tr.frow:hover td, #picker tr.frow:focus-within td {
      background: rgba(121,184,255,.09); }
  .bar .sep { color: #6e7681; }
}
"""

_JS = r"""
const CATALOGUE = "report-catalogue.json";
const SERIES = window.__SERIES__;
const LAYER_COLORS = { miss: "#6a737d", device: "#d1495b",
                       "device+host": "#2f6feb", host: "#2f6feb",
                       storage: "#2ea043", "device+storage": "#2ea043",
                       "device+host+storage": "#8250df", mixed: "#8250df",
                       live: "#6a737d", nocache: "#8957e5" };
// categorical fallback for series that would otherwise share a colour (two
// runs of the same deployment): a chart must be readable by colour, not only
// by decoding dash patterns
const SERIES_COLORS = ["#2f6feb", "#c9543f", "#2ea043", "#d29922",
                       "#8250df", "#1b7c83", "#bf3989", "#e36209",
                       "#0b6fa4", "#7a4f01", "#3f8f3f", "#6e40c9"];
/* neutral greys: fine for ONE line (latency bands read as context), a
   readability failure as soon as two lines share the plot -- the two greys
   only differ by luminance, and the eye cannot pair a curve to a legend
   chip across hues it does not contain */
const GRAYISH = new Set(["#6a737d", "#57606a"]);
const STATE = { catalogue: null, runs: [], files: [],
                sort: "time_desc", filterSeries: "", q: "",
                profileMeta: window.__PROFILE_META__ || null };

const $ = (id) => document.getElementById(id);
const esc = (s) => String(s == null ? "" : s).replace(/[&<>"']/g,
  (m) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;",
            "'": "&#39;" })[m]);
const fmtTok = (n) => (n == null || !isFinite(n)) ? "—"
  : Number(n).toLocaleString("en-US", { maximumFractionDigits: 0 });
const fmtDur = (ms) => {
  if (ms == null || !isFinite(ms)) return "—";
  const s = ms / 1000;
  if (s >= 3600) return (s / 3600).toFixed(1) + "h";
  if (s >= 120) return (s / 60).toFixed(1) + "m";
  if (s >= 1) return s.toFixed(2) + "s";
  return Math.round(ms) + "ms";
};
/* axis formatters for duration charts: ONE unit (seconds) across every
   tick so equal visual gaps stay equal ratios -- fmtDur's ms/s/m/h mix made
   the same 1-2-5 decade read like different scales */
const fmtSecV = (s) => {
  if (s == null || !isFinite(s)) return "—";
  const v = s >= 100 ? Math.round(s)
          : s >= 10 ? Math.round(s * 10) / 10
          : Math.round(s * 100) / 100;
  return String(v) + "s";
};
const fmtSec = (ms) => (ms == null || !isFinite(ms)) ? "—" : fmtSecV(ms / 1000);
const fmtSpan = (s) => {
  /* `measure.wall_s` is a wall SPAN in seconds, not a latency in ms */
  if (s == null || !isFinite(s)) return "—";
  if (s >= 3600) return (s / 3600).toFixed(1) + "h";
  if (s >= 120) return (s / 60).toFixed(1) + "m";
  if (s >= 10) return Math.round(s) + "s";
  if (s >= 1) return s.toFixed(1) + "s";
  return Math.round(s * 1000) + "ms";
};
const fmtTps = (v) => (v == null || !isFinite(v)) ? "—"
  : Math.round(v).toLocaleString("en-US");
const fmtMs = (v) => (v == null || !isFinite(v)) ? "—"
  : (v >= 100 ? Math.round(v) + "ms" : v.toFixed(1) + "ms");
const fmtPct = (v, sign) => (v == null || !isFinite(v)) ? "—"
  : (sign && v > 0 ? "+" : "") + Number(v).toFixed(1) + "%";
async function jget(url) {
  const r = await fetch(url, { cache: "no-store" });
  if (!r.ok) throw new Error(url + " → HTTP " + r.status);
  return await r.json();
}
const setStatus = (s) => { $("status").textContent = s || ""; };

function seriesOf(doc) {
  return String(doc.schema || "").indexOf("capacity-sweep") >= 0
    ? "capacity" : "benefit";
}
function seriesPage(series) {
  return (window.__PAGES__ || {})[series] || null;
}
function routeTarget(runs) {
  /* the home page has no per-series buttons: a set of one kind goes straight
     to that series' page, a mixed set is drawn here instead */
  const kinds = [...new Set(runs.map((r) => r.series))];
  return kinds.length === 1 ? seriesPage(kinds[0]) : null;
}
function profMeta(key) {
  const m = STATE.profileMeta || {};
  return m[key] || { label: key, tiers: ["device"], missing: [] };
}
function labelOf(run) {
  const d = run.doc || {};
  return d.label || run.label || d.stamp || run.file;
}
function dashStyle(color, dash) {
  /* dashes are gone: every series is identified by its colour, so the swatch
     is a plain solid bar (the `dash` argument stays for old call sites) */
  return "background:" + color;
}

/* ---- generic line chart -------------------------------------------------- */
function niceTicks(lo, hi) {
  const step0 = (hi - lo) / 4 || 1;
  const mag = Math.pow(10, Math.floor(Math.log10(step0)));
  const step = [1, 2, 2.5, 5, 10].map((s) => s * mag)
    .find((s) => s >= step0) || mag * 10;
  const out = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-9; v += step) {
    out.push(Number(v.toFixed(10)));
  }
  return out;
}
function logBound(v, dir) {
  /* round a log axis bound to 1/2/5 x 10^k instead of a full decade: a TPOT
     curve topping out at 175 ms should end at 200, not 1000 */
  const e = Math.floor(Math.log10(v));
  const mant = v / Math.pow(10, e);
  const steps = [1, 2, 2.5, 5, 10];
  if (dir > 0) {
    const s = steps.find((x) => x >= mant - 1e-9) || 10;
    return Number((s * Math.pow(10, e)).toPrecision(12));
  }
  const s = steps.slice().reverse().find((x) => x <= mant + 1e-9) || 1;
  return Number((s * Math.pow(10, e)).toPrecision(12));
}
function logTicks(lo, hi) {
  const t = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi));
       e += 1) {
    [1, 2, 5].forEach((m) => {
      const v = Number((m * Math.pow(10, e)).toPrecision(12));
      if (v >= lo - 1e-9 && v <= hi + 1e-9) t.push(v);
    });
  }
  return t;
}
function measAttrs(lo, hi, log, top, bot, l, r, fmt) {
  /* measurement-line hook: the pixel<->value round trip lives in a data-y
     JSON attr so ONE delegated handler serves every chart frame */
  if (fmt == null || !isFinite(lo) || !isFinite(hi) || hi <= lo) return "";
  return " class='measurable' data-y='" + JSON.stringify({
    lo: lo, hi: hi, log: !!log, top: top, bot: bot, l: l, r: r, fmt: fmt,
    unit: { tps: "tok/s" }[fmt] || "" }) + "'";
}
(function () {
  const NS = "http://www.w3.org/2000/svg";
  const MFMT = { sec: fmtSec, secv: fmtSecV, ms: fmtMs, tps: fmtTps,
                 pct: (v) => v.toFixed(0) + "%" };
  let drag = null;
  function pt(svg, ev) {
    const r = svg.getBoundingClientRect(), vb = svg.viewBox.baseVal;
    return { x: (ev.clientX - r.left) * vb.width / r.width,
             y: (ev.clientY - r.top) * vb.height / r.height };
  }
  function val(d, y) {
    const t = Math.min(1, Math.max(0, (d.bot - y) / (d.bot - d.top)));
    return d.log ? Math.pow(10, Math.log10(d.lo) +
             t * (Math.log10(d.hi) - Math.log10(d.lo)))
        : d.lo + t * (d.hi - d.lo);
  }
  function draw(d) {
    d.line.setAttribute("y1", d.y);
    d.line.setAttribute("y2", d.y);
    d.label.setAttribute("y", d.y < d.top + 14 ? d.y + 16 : d.y - 6);
    d.label.textContent = MFMT[d.fmt](val(d, d.y)) +
      (d.unit ? " " + d.unit : "");
  }
  function hook(svg) {
    let d = svg.__meas;
    if (d) return d;
    d = JSON.parse(svg.getAttribute("data-y"));
    d.svg = svg;
    d.line = document.createElementNS(NS, "line");
    d.line.setAttribute("x1", d.l);
    d.line.setAttribute("x2", d.r);
    d.line.setAttribute("stroke", "currentColor");
    d.line.setAttribute("stroke-dasharray", "7 5");
    d.line.setAttribute("stroke-opacity", ".55");
    d.line.setAttribute("stroke-width", "1.2");
    d.label = document.createElementNS(NS, "text");
    d.label.setAttribute("x", d.r - 2);
    d.label.setAttribute("text-anchor", "end");
    d.label.setAttribute("font-size", "11.5");
    d.label.setAttribute("font-weight", "600");
    d.label.setAttribute("fill", "currentColor");
    d.label.setAttribute("style",
      "paint-order:stroke;stroke:#fff;stroke-width:3px");
    svg.appendChild(d.line);
    svg.appendChild(d.label);
    svg.__meas = d;
    return d;
  }
  document.addEventListener("mousedown", (ev) => {
    const t = ev.target;
    const svg = t.closest ? t.closest("svg.measurable") : null;
    if (!svg || !svg.getAttribute("data-y")) return;
    const p = pt(svg, ev), base = JSON.parse(svg.getAttribute("data-y"));
    if (p.x < base.l - 2 || p.x > base.r + 2 ||
        p.y < base.top - 2 || p.y > base.bot + 2) return;
    ev.preventDefault();
    const d = hook(svg);
    Object.assign(d, base);
    d.y = Math.min(d.bot, Math.max(d.top, p.y));
    draw(d);
    drag = d;
  });
  document.addEventListener("mousemove", (ev) => {
    if (!drag) return;
    const p = pt(drag.svg, ev);
    drag.y = Math.min(drag.bot, Math.max(drag.top, p.y));
    draw(drag);
    ev.preventDefault();
  });
  document.addEventListener("mouseup", () => { drag = null; });
  document.addEventListener("dblclick", (ev) => {
    const t = ev.target;
    const svg = t.closest ? t.closest("svg.measurable") : null;
    if (!svg || !svg.__meas) return;
    svg.__meas.line.remove();
    svg.__meas.label.remove();
    svg.__meas = null;
  });
})();
function lineChart(opts) {
  const W = opts.width || 880, H = opts.height || 340;
  const m = { l: 70, r: 18, t: 14, b: 46 };
  const xs = opts.xs || [];
  const all = [];
  (opts.series || []).forEach((s) => s.points.forEach((p) => {
    if (p && p.y != null && isFinite(p.y)) all.push(p.y);
  }));
  if (!all.length) return '<p class="empty">没有可画的数据点</p>';
  const rawMax = Math.max.apply(null, all);
  let lo = Math.min.apply(null, all), hi = Math.max.apply(null, all);
  if (opts.log) {
    lo = logBound(Math.max(lo, 1e-3), -1);
    hi = logBound(hi, +1);
    if (hi === lo) hi = lo * 10;
  } else {
    lo = opts.floor == null ? 0 : opts.floor;
    hi = (hi || 1) * 1.06;
  }
  const yOf = (v) => {
    const t = opts.log
      ? (Math.log10(Math.max(v, lo)) - Math.log10(lo)) /
        (Math.log10(hi) - Math.log10(lo))
      : (v - lo) / (hi - lo);
    return H - m.b - t * (H - m.t - m.b);
  };
  const xOf = (i) => xs.length <= 1
    ? m.l + (W - m.l - m.r) / 2
    : m.l + i * (W - m.l - m.r) / (xs.length - 1);
  const ticks = opts.log ? logTicks(lo, hi) : niceTicks(lo, hi);
  if (!opts.log && isFinite(rawMax) && hi > lo &&
      !ticks.some((t) => Math.abs(t - rawMax) < (hi - lo) * 0.04)) {
    ticks.push(rawMax);
    ticks.sort((a, b) => a - b);
  }
  let out = '<svg viewBox="0 0 ' + W + " " + H + '" width="' + W +
            '" height="' + H + '"' + measAttrs(lo, hi, opts.log, m.t,
            H - m.b, m.l, W - m.r, opts.yTag) + '>';
  ticks.forEach((v) => {
    const y = yOf(v).toFixed(1);
    out += '<line x1="' + m.l + '" x2="' + (W - m.r) + '" y1="' + y +
      '" y2="' + y + '" stroke="#e8edf3"/>';
    out += '<text x="' + (m.l - 8) + '" y="' + (Number(y) + 4) +
      '" text-anchor="end" font-size="11" fill="#6a737d">' +
      esc(opts.yFmt ? opts.yFmt(v) : fmtTok(v)) + "</text>";
  });
  xs.forEach((x, i) => {
    out += '<text x="' + xOf(i).toFixed(1) + '" y="' + (H - m.b + 18) +
      '" text-anchor="middle" font-size="11" fill="#57606a">c' +
      esc(x) + "</text>";
  });
  /* axis units live ON the axes: a titled card is scrolled away by the time
     the eye reaches an axis, and a bare 15,000 answers to nobody */
  if (opts.yUnit) {
    const cy = (m.t + H - m.b) / 2;
    out += '<text transform="rotate(-90 13 ' + cy.toFixed(1) + ')" x="13" y="' +
      cy.toFixed(1) + '" text-anchor="middle" font-size="11">' +
      esc(opts.yUnit) + "</text>";
  }
  if (opts.xUnit) out += '<text x="' + ((m.l + W - m.r) / 2).toFixed(1) +
    '" y="' + (H - 6) + '" text-anchor="middle" font-size="11">' +
    esc(opts.xUnit) + "</text>";
  const allMarks = [];
  (opts.series || []).forEach((ser, sidx) => {
    const dash = ser.dash ? ' stroke-dasharray="' + ser.dash + '"' : "";
    let d = "", pen = false;
    ser.points.forEach((p, i) => {
      if (!p || p.y == null || !isFinite(p.y)) { pen = false; return; }
      d += (pen ? " L" : " M") + xOf(i).toFixed(1) + " " + yOf(p.y).toFixed(1);
      pen = true;
    });
    if (d) {
      out += '<path d="' + d + '" fill="none" stroke="' + ser.color +
        '" stroke-width="2"' + dash + "/>";
    }
    ser.points.forEach((p, i) => {
      if (!p || p.y == null || !isFinite(p.y)) return;
      // a client-timeout-truncated point is hollow: its level is the timeout
      // cutoff, not a measurement, and a filled dot made the plateau read as
      // a real (and wildly oscillating) value
      out += '<circle cx="' + xOf(i).toFixed(1) + '" cy="' + yOf(p.y).toFixed(1) +
        '" r="3.4" fill="' + (p.cut ? "#fff" : ser.color) + '" stroke="' +
        ser.color + '" stroke-width="' + (p.cut ? 2 : 0) + '"><title>' +
        esc(ser.name + " · c" + xs[i] + " · " +
            (opts.yFmt ? opts.yFmt(p.y) : fmtTok(p.y)) +
            (p.cut ? "（客户端超时截断：≥" + (p.cutS || timeoutS(ser.doc || {})) +
                     "s，不是真实完成时间）" : "")) +
        "</title></circle>";
    });
    // large transitions (>=1.5x): collect the take-off and landing point
    // values; a point that lands one jump and launches the next is labeled
    // once (dedupe by series+point)
    ser.points.forEach((p, i) => {
      if (i === 0 || !p || p.y == null || !isFinite(p.y)) return;
      const q = ser.points[i - 1];
      if (!q || q.y == null || !isFinite(q.y)) return;
      const a = Math.min(q.y, p.y), b = Math.max(q.y, p.y);
      if (b < a * 1.5) return;
      [[i - 1, q.y], [i, p.y]].forEach((iv) => {
        const ix = iv[0], py = yOf(iv[1]);
        const nb = ser.points[ix - 1], na = ser.points[ix + 1];
        const dPrev = nb && nb.y != null && isFinite(nb.y)
          ? py - yOf(nb.y) : null;      // + : neighbour below the point
        const dNext = na && na.y != null && isFinite(na.y)
          ? py - yOf(na.y) : null;
        const prevHigh = dPrev != null && dPrev < 0;
        const nextHigh = dNext != null && dNext < 0;
        // always ABOVE the point, horizontally floated away from the
        // segment that owns the space above it (left-high line -> drift
        // right; right-high line -> drift left; peak/plateau -> centered)
        const dx = prevHigh && !nextHigh ? 14
          : nextHigh && !prevHigh ? -14 : 0;
        allMarks.push({ dk: sidx + ":" + ix,
                        x: xOf(ix) + dx, y: py, v: iv[1],
                        high: prevHigh && nextHigh,
                        t: (opts.yFmt || fmtTok)(iv[1]), color: ser.color });
      });
    });
    // the series PEAK is always labeled: the reader should not have to
    // hunt for a line's best value (g3's c16 peak had no label because
    // nothing around it moved by 1.5x)
    let mi = -1, mv = -Infinity;
    ser.points.forEach((p, i) => {
      if (p && p.y != null && isFinite(p.y) && p.y > mv) { mv = p.y; mi = i; }
    });
    if (mi >= 0) {
      allMarks.push({ dk: sidx + ":peak" + mi, x: xOf(mi), y: yOf(mv),
                      v: mv, high: true,
                      t: (opts.yFmt || fmtTok)(mv), color: ser.color });
    }
  });
  // stack the labels per concurrency ACROSS series so coinciding lines
  // (g2/g3 at c13/c15/c41) never print on top of each other
  const seenPt = {}, byx = {};
  allMarks.forEach((mk) => {
    if (seenPt[mk.dk]) return;
    seenPt[mk.dk] = true;
    (byx[mk.x.toFixed(1)] = byx[mk.x.toFixed(1)] || []).push(mk);
  });
  Object.keys(byx).forEach((k) => {
    let prev = -1e9;
    // near-coincident points read as one blob: keep ONE label per cluster,
    // showing the larger value (and its series colour)
    const kept = [];
    byx[k].sort((a2, b2) => a2.y - b2.y).forEach((mk) => {
      const last = kept[kept.length - 1];
      if (last && Math.abs(mk.y - last.y) < 12) {
        if (mk.v > last.v) kept[kept.length - 1] = mk;
      } else {
        kept.push(mk);
      }
    });
    kept.forEach((mk) => {
      const ly0 = mk.high ? mk.y - 13 : mk.y - 9;
      let ly = ly0;
      if (ly < prev + 11) ly = prev + 11;
      prev = ly;
      out += '<text x="' + mk.x.toFixed(1) + '" y="' + ly.toFixed(1) +
        '" text-anchor="middle" font-size="11" font-weight="600" ' +
        'style="paint-order:stroke;stroke:#fff;' +
        'stroke-width:2.5px;fill:' + mk.color + '">' +
        esc(mk.t) + "</text>";
    });
  });
  out += '<line x1="' + m.l + '" x2="' + (W - m.r) + '" y1="' + (H - m.b) +
    '" y2="' + (H - m.b) + '" stroke="#c6cfda"/></svg>';
  return out;
}
function legend(series) {
  return '<div class="legend">' + series.map((s) =>
    '<span><i style="' + dashStyle(s.color, s.dash) + '"></i>' +
    esc(s.name) + "</span>").join("") + "</div>";
}
function colorizeSeries(series) {
  /* Keep a tier's own colour while it is unambiguous; the moment two series
     share a colour (same deployment in two runs) give every series a distinct
     hue so the chart reads without decoding dashes. */
  const seen = new Set();
  const clash = series.some((s) => {
    if (seen.has(s.color)) return true;
    seen.add(s.color);
    return false;
  }) || series.some((s) => GRAYISH.has(s.color));
  if (clash) {
    series.forEach((s, i) => {
      s.color = SERIES_COLORS[i % SERIES_COLORS.length];
    });
  }
  return series;
}
function chartBlock(xs, series, opts) {
  if (!series.length) return '<p class="empty">没有可画的数据点</p>';
  colorizeSeries(series);
  return legend(series) + '<div class="plot">' + lineChart(Object.assign({
    xs: xs, series: series }, opts)) + "</div>";
}

/* ---- bar family (capacity blocks) ----------------------------------------
   barsBlock / stackBlock / pctlBlock draw the same visual grammar as
   lineChart — identical frame, ticks, unit labels, grid colours, so the new
   blocks sit in the same page styles in both themes. They share barFrame()
   for the geometry; none of them is used by the benefit page. */
function barFrame(opts) {
  const W = opts.width || 1080, H = opts.height || 300;
  const m = { l: 70, r: 18, t: 22, b: 46 };
  const xs = opts.xs || [];
  const all = opts.all || [];
  const yFmt = opts.yFmt || fmtTok;
  if (!all.length) return null;
  const lo = opts.floor == null ? 0 : opts.floor;
  let hi = Math.max.apply(null, all);
  if (!(hi > lo)) hi = (lo || 1) * 2;
  hi = hi * 1.08;
  const ticks = niceTicks(lo, hi);
  if (ticks.length) hi = Math.max(hi, ticks[ticks.length - 1]);
  const yOf = (v) => H - m.b - ((v - lo) / (hi - lo)) * (H - m.t - m.b);
  const group = (W - m.l - m.r) / xs.length;
  let out = '<svg viewBox="0 0 ' + W + " " + H + '" width="' + W +
            '" height="' + H + '"' + measAttrs(lo, hi, opts.log, m.t,
            H - m.b, m.l, W - m.r, opts.yTag) + '>';
  ticks.forEach((v) => {
    const y = yOf(v).toFixed(1);
    out += '<line x1="' + m.l + '" x2="' + (W - m.r) + '" y1="' + y +
      '" y2="' + y + '" stroke="#e8edf3"/>';
    out += '<text x="' + (m.l - 8) + '" y="' + (Number(y) + 4) +
      '" text-anchor="end" font-size="11" fill="#6a737d">' +
      esc(yFmt(v)) + "</text>";
  });
  xs.forEach((x, i) => {
    out += '<text x="' + (m.l + (i + 0.5) * group).toFixed(1) + '" y="' +
      (H - m.b + 18) + '" text-anchor="middle" font-size="11"' +
      ' fill="#57606a">c' + esc(x) + "</text>";
  });
  if (opts.yUnit) {
    const cy = (m.t + H - m.b) / 2;
    out += '<text transform="rotate(-90 13 ' + cy.toFixed(1) + ')" x="13" y="' +
      cy.toFixed(1) + '" text-anchor="middle" font-size="11">' +
      esc(opts.yUnit) + "</text>";
  }
  if (opts.xUnit) out += '<text x="' + ((m.l + W - m.r) / 2).toFixed(1) +
    '" y="' + (H - 6) + '" text-anchor="middle" font-size="11">' +
    esc(opts.xUnit) + "</text>";
  return { out: out, W: W, H: H, m: m, group: group, yOf: yOf, yFmt: yFmt,
           yTop: m.t + 11 };
}
function barEnd(f) {
  return f.out + '<line x1="' + f.m.l + '" x2="' + (f.W - f.m.r) + '" y1="' +
    (f.H - f.m.b) + '" y2="' + (f.H - f.m.b) + '" stroke="#c6cfda"/></svg>';
}
function barLabel(x, y, txt, f) {
  /* value label above the bar; clamped so the first/last column cannot hang
     its text outside the plot frame */
  const cx = Math.min(Math.max(x, f.m.l + 16), f.W - f.m.r - 16);
  return '<text x="' + cx.toFixed(1) + '" y="' + Math.max(y, f.yTop).toFixed(1) +
    '" text-anchor="middle" font-size="9.5" opacity=".85">' + esc(txt) +
    "</text>";
}
/* grouped bars: one group per x, one bar per series; bar width is capped and
   gapped (≥2px) so a busy ladder cannot merge into a wall */
function barsBlock(xs, series, opts) {
  opts = opts || {};
  if (!series.length || !xs.length) return '<p class="empty">没有可画的数据点</p>';
  colorizeSeries(series);
  const all = [];
  series.forEach((s) => s.points.forEach((p) => {
    if (p && p.y != null && isFinite(p.y)) all.push(p.y);
  }));
  if (!all.length) return '<p class="empty">没有可画的数据点</p>';
  const f = barFrame({ xs: xs, all: all, floor: opts.floor, yFmt: opts.yFmt,
                       yUnit: opts.yUnit, xUnit: opts.xUnit,
                       height: opts.height || 300 });
  const n = series.length;
  const slot = Math.min(28, (f.group - 10) / n);
  const bw = Math.max(3, slot - 2);
  series.forEach((s, si) => {
    xs.forEach((x, xi) => {
      const p = s.points[xi];
      if (!p || p.y == null || !isFinite(p.y)) return;
      const x0 = f.m.l + xi * f.group + (f.group - slot * n) / 2 + si * slot;
      const y0 = f.yOf(p.y), yb = f.yOf(0);
      f.out += '<rect x="' + x0.toFixed(1) + '" y="' + Math.min(y0, yb).toFixed(1) +
        '" width="' + bw.toFixed(1) + '" height="' + Math.abs(yb - y0).toFixed(1) +
        '" fill="' + s.color + '" rx="2"><title>' +
        esc(s.name + " · c" + x + " · " + f.yFmt(p.y)) + "</title></rect>" +
        barLabel(x0 + bw / 2, y0 - 4, f.yFmt(p.y), f);
    });
  });
  return legend(series) + '<div class="plot">' + barEnd(f) + "</div>";
}
/* stacked bars: points[i].y of every layer stacks at index i (token counts);
   fixed colours, no axis rescaling — the top label IS the stack total */
function stackBlock(xs, series, opts) {
  opts = opts || {};
  if (!series.length || !xs.length) return '<p class="empty">没有可画的数据点</p>';
  const sums = [];
  xs.forEach((x, xi) => {
    let v = 0, any = false;
    series.forEach((s) => {
      const p = s.points && s.points[xi];
      if (p && p.y != null && isFinite(p.y)) { v += p.y; any = true; }
    });
    if (any) sums.push(v);
  });
  if (!sums.length) return '<p class="empty">没有可画的数据点</p>';
  const f = barFrame({ xs: xs, all: sums, floor: opts.floor, yFmt: opts.yFmt,
                       yUnit: opts.yUnit, xUnit: opts.xUnit,
                       height: opts.height || 300 });
  const bw = Math.min(44, f.group - 14);
  xs.forEach((x, xi) => {
    const x0 = f.m.l + xi * f.group + (f.group - bw) / 2;
    let acc = 0, any = false;
    series.forEach((s) => {
      const p = s.points && s.points[xi];
      if (!p || p.y == null || !isFinite(p.y)) return;
      const y1 = f.yOf(acc), y2 = f.yOf(acc + p.y);
      f.out += '<rect x="' + x0.toFixed(1) + '" y="' + y2.toFixed(1) +
        '" width="' + bw.toFixed(1) + '" height="' + Math.max(0, y1 - y2).toFixed(1) +
        '" fill="' + s.color + '"><title>' + esc(s.name + " · c" + x +
        " · " + f.yFmt(p.y)) + "</title></rect>";
      acc += p.y; any = true;
    });
    if (any) f.out += barLabel(x0 + bw / 2, f.yOf(acc) - 4, f.yFmt(acc), f);
  });
  return legend(series) + '<div class="plot">' + barEnd(f) + "</div>";
}
/* quantile band bars: per x and per named set one narrow column drawn from
   p50 up to p99 (the spread), with p75/p95 as ticks inside, a dot at p50 and
   a cap at p99.  y is log: p50..p99 spans can be an order of magnitude and a
   linear axis would hide the whole body in the baseline.  A set missing ANY
   of the four quantiles (old payloads!) is skipped for that x. */
function pctlBlock(xs, psets, opts) {
  opts = opts || {};
  if (!psets.length || !xs.length) return '<p class="empty">没有可画的数据点</p>';
  const yFmt = opts.yFmt || fmtSec;
  const all = [];
  const clean = psets.map((s) => ({ name: s.name, color: s.color,
    points: (s.points || []).map((p) => {
      if (!p) return null;
      const q = {};
      PCTLS.forEach((c) => {
        const v = p[c.p];
        if (v != null && isFinite(v)) q[c.p] = v;
      });
      if (!Object.keys(q).length) return null;
      Object.keys(q).forEach((k) => all.push(q[k]));
      return q;
    }) }));
  if (!all.length) return '<p class="empty">没有分位数数据（旧数据文件无此字段）</p>';
  let lo = Math.min.apply(null, all), hi = Math.max.apply(null, all);
  lo = logBound(Math.max(lo, 1e-3), -1);
  hi = logBound(hi, +1);
  if (hi === lo) hi = lo * 10;
  const H = opts.height || 320, W = 1080;
  const m = { l: 70, r: 18, t: 22, b: 46 };
  const yOf = (v) => H - m.b - ((Math.log10(Math.max(v, lo)) - Math.log10(lo)) /
    (Math.log10(hi) - Math.log10(lo))) * (H - m.t - m.b);
  const ticks = logTicks(lo, hi);
  const group = (W - m.l - m.r) / xs.length;
  const slot = Math.min(26, (group - 10) / clean.length);
  const bw = Math.max(5, slot - 3);
  let svg = '<svg viewBox="0 0 ' + W + " " + H + '" width="' + W +
            '" height="' + H + '"' + measAttrs(lo, hi, true, m.t,
            H - m.b, m.l, W - m.r, "sec") + '>';
  ticks.forEach((v) => {
    const y = yOf(v).toFixed(1);
    svg += '<line x1="' + m.l + '" x2="' + (W - m.r) + '" y1="' + y +
      '" y2="' + y + '" stroke="#e8edf3"/>';
    svg += '<text x="' + (m.l - 8) + '" y="' + (Number(y) + 4) +
      '" text-anchor="end" font-size="11" fill="#6a737d">' +
      esc(yFmt(v)) + "</text>";
  });
  xs.forEach((x, i) => {
    svg += '<text x="' + (m.l + (i + 0.5) * group).toFixed(1) + '" y="' +
      (H - m.b + 18) + '" text-anchor="middle" font-size="11"' +
      ' fill="#57606a">c' + esc(x) + "</text>";
  });
  if (opts.yUnit) {
    const cy = (m.t + H - m.b) / 2;
    svg += '<text transform="rotate(-90 13 ' + cy.toFixed(1) + ')" x="13" y="' +
      cy.toFixed(1) + '" text-anchor="middle" font-size="11">' +
      esc(opts.yUnit) + "</text>";
  }
  if (opts.xUnit) svg += '<text x="' + ((m.l + W - m.r) / 2).toFixed(1) +
    '" y="' + (H - 6) + '" text-anchor="middle" font-size="11">' +
    esc(opts.xUnit) + "</text>";
  const line = (x1, y1, x2, y2, color, wd, dash) => '<line x1="' +
    x1.toFixed(1) + '" y1="' + y1.toFixed(1) + '" x2="' + x2.toFixed(1) +
    '" y2="' + y2.toFixed(1) + '" stroke="' + color + '" stroke-width="' + wd +
    (dash ? '" stroke-dasharray="' + dash + '"' : "") + '"/>';
  clean.forEach((s, si) => {
    xs.forEach((x, xi) => {
      const p = s.points[xi];
      if (!p) return;
      const cx = m.l + xi * group + (group - slot * clean.length) / 2 +
        si * slot + slot / 2;
      const vs = PCTLS.map((c) => p[c.p]).filter((v) => v != null);
      if (!vs.length) return;
      const yLo = yOf(Math.min.apply(null, vs));
      const yHi = yOf(Math.max.apply(null, vs));
      const tip = PCTLS.filter((c) => p[c.p] != null).map(
        (c) => c.label + " " + yFmt(p[c.p])).join(" / ");
      svg += '<rect x="' + (cx - bw / 2).toFixed(1) + '" y="' + yHi.toFixed(1) +
        '" width="' + bw.toFixed(1) + '" height="' +
        Math.max(1, yLo - yHi).toFixed(1) +
        '" fill="' + s.color + '" opacity=".32" rx="1"><title>' + esc(
          s.name + " · c" + x + " · " + tip) + "</title></rect>";
      // cap at the band top; every AVAILABLE quantile gets its own tick
      svg += line(cx - bw / 2 - 1, yHi, cx + bw / 2 + 1, yHi, s.color, 2);
      PCTLS.forEach((c) => {
        if (p[c.p] == null) return;
        const yq = yOf(p[c.p]);
        if (c.p === "p50") {
          svg += line(cx, yHi, cx, yLo, s.color, 1) +
            '<circle cx="' + cx.toFixed(1) + '" cy="' + yq.toFixed(1) +
            '" r="3" fill="' + s.color + '"/>';
        } else {
          svg += line(cx - bw / 2, yq, cx + bw / 2, yq,
                      s.color, 1.2, "3 2");
        }
      });
    });
  });
  svg += '<line x1="' + m.l + '" x2="' + (W - m.r) + '" y1="' + (H - m.b) +
    '" y2="' + (H - m.b) + '" stroke="#c6cfda"/></svg>';
  const shown = clean.filter((s) => s.points.some((p) => p));
  return legend(shown.length ? shown : psets) +
    '<div class="plot">' + svg + "</div>";
}

/* ---- picker -------------------------------------------------------------- */
function badge(run) {
  let t = run.series === "benefit"
    ? '<span class="tag">收益阶梯</span>' : "";
  if ((run.turns || 1) > 1) t += '<span class="tag">' + run.turns + " 轮</span>";
  return t;
}
const SORT_KEYS = ["time_desc", "time_asc", "name", "series"];

function fileOrder(runs, sort) {
  /* newest first by default; mtime is "YYYY-mm-dd HH:MM:SS" so it sorts as text */
  const time = (r) => String(r.mtime || "");
  const cmp = {
    time_desc: (a, b) => time(b).localeCompare(time(a)),
    time_asc: (a, b) => time(a).localeCompare(time(b)),
    name: (a, b) => String(a.file).localeCompare(String(b.file)),
    series: (a, b) => String(a.series).localeCompare(String(b.series)) ||
      time(b).localeCompare(time(a)),
  }[sort];
  return runs.slice().sort(cmp || ((a, b) => time(b).localeCompare(time(a))));
}
function fileFilter(runs, opts) {
  const needle = String((opts || {}).q || "").trim().toLowerCase();
  const series = (opts || {}).series || "";
  return runs.filter((r) => (series ? r.series === series : true) &&
    (!needle || ((r.file + " " + (r.label || "") + " " + (r.stamp || ""))
      .toLowerCase().indexOf(needle) >= 0)));
}
function openURL(run) {
  /* one file -> the page of its own series, preselected */
  const page = seriesPage(run.series);
  return page ? page + "?run=" + encodeURIComponent(run.file) : null;
}
function homeRows() {
  return fileOrder(fileFilter(STATE.files || [], {
    series: STATE.filterSeries, q: STATE.q }), STATE.sort);
}
function markButtons() {
  document.querySelectorAll("[data-sort]").forEach((b) => {
    b.classList.toggle("on", b.getAttribute("data-sort") === STATE.sort);
  });
  document.querySelectorAll("[data-series]").forEach((b) => {
    b.classList.toggle("on",
      (b.getAttribute("data-series") || "") === (STATE.filterSeries || ""));
  });
}
function concRange(run) {
  /* a file index does not need the whole concurrency ladder: first..last plus
     the count, with the full list in the tooltip */
  const cs = run.concurrency || [];
  const full = cs.map((c) => "c" + c).join(",");
  if (cs.length <= 2) return esc(full);
  return '<span title="' + esc(full) + '">c' + cs[0] + "…c" +
    cs[cs.length - 1] + "（" + cs.length + " 档）</span>";
}
function renderHomeList() {
  const rows = homeRows();
  const total = (STATE.files || []).length;
  if (!rows.length) {
    $("picker").innerHTML = '<p class="hint">' + (total
      ? "没有符合筛选条件的文件。"
      : "暂无运行：跑一次对应的 e2e 脚本之后，数据文件会出现在这里。") +
      "</p>";
  } else {
    let h = "<table><thead><tr><th>修改时间</th><th>类别</th>" +
      "<th>数据文件</th><th>系列名</th><th>并发档</th><th>格数</th>" +
      "</tr></thead><tbody>";
    rows.forEach((run) => {
      const href = openURL(run);
      h += '<tr class="frow" data-href="' + esc(href || "") + '"' +
        ' tabindex=0><td>' + esc(run.mtime || "") + "</td><td>" +
        badge(run) + '</td><td><a href="' + esc(href || "#") + '"><code>' +
        esc(run.file) + "</code></a></td><td>" +
        esc(run.label || run.stamp) + "</td><td>" + concRange(run) +
        '</td><td class="num">' + (run.cells || 0) + "</td></tr>";
    });
    h += "</tbody></table>" +
      '<p class="hint">点一行即进入该文件对应的页面（多轮会话收益分析 → 容量页，' +
      "缓存收益 → 收益页）；到那边可以再勾选多个文件做对比。排序/筛选只" +
      "影响本列表。</p>";
    $("picker").innerHTML = h;
    document.querySelectorAll("#picker tr.frow").forEach((tr) => {
      const href = tr.getAttribute("data-href");
      tr.addEventListener("click", (ev) => {
        if (!href || (ev.target.closest && ev.target.closest("a"))) return;
        location.href = href;
      });
      tr.addEventListener("keydown", (ev) => {
        if (href && ev.key === "Enter") location.href = href;
      });
    });
  }
  markButtons();
  const st = $("status");
  if (st) {
    st.textContent = "共 " + total + " 个数据文件" +
      (rows.length === total ? "" : "（筛出 " + rows.length + " 个）");
  }
}
function pickerRows() {
  /* this series' files, narrowed by the keyword box in the toolbar --
     the box filters the list above it, it no longer loads anything by
     name (the catalogue is the only source of files) */
  return fileFilter((STATE.files || []).filter((r) => r.series === SERIES),
                    { q: STATE.q });
}
function renderPicker() {
  const mine = (STATE.files || []).filter((r) => r.series === SERIES);
  if (!mine.length) {
    $("picker").innerHTML = '<p class="hint">暂无运行：跑一次对应的 e2e 脚本' +
      "之后，数据文件会出现在这里。</p>";
    return;
  }
  const rows = pickerRows();
  if (!rows.length) {
    $("picker").innerHTML = '<p class="hint">没有符合筛选条件的文件（共 ' +
      mine.length + " 个）。清空关键字看全部。</p>";
    return;
  }
  const loaded = {};
  (STATE.runs || []).forEach((r) => { loaded[r.file] = true; });
  let h = "<table><thead><tr><th></th><th>数据文件</th><th>系列名</th>" +
    "<th>类别</th><th>并发档</th><th>格数</th><th>修改时间</th>" +
    "</tr></thead><tbody>";
  rows.forEach((run, i) => {
    const sid = "pick" + i;
    h += '<tr><td><input type=checkbox id="' + sid + '" data-file="' +
      esc(run.file) + '"' + (loaded[run.file] ? " checked" : "") +
      '></td><td><label for="' + sid + '"><code>' +
      esc(run.file) + "</code></label></td><td>" +
      esc(run.label || run.stamp) + "</td><td>" + badge(run) + "</td><td>" +
      (run.concurrency || []).map((c) => "c" + c).join(",") + "</td>" +
      '<td class="num">' + (run.cells || 0) + "</td><td>" +
      esc(run.mtime || "") + "</td></tr>";
  });
  h += "</tbody></table>";
  h += '<p class="hint">同一张图里可以选多个文件：<b>每个系列一种颜色</b>（同一' +
    "部署的不同运行也会分到不同颜色），曲线都是浏览器现在就从" +
    "这些 JSON 画出来的。已加载的文件保持勾选；刷新清单不会丢这个状态。</p>";
  $("picker").innerHTML = h;
  setStatus("清单里本系列 " + mine.length + " 个运行" +
    (rows.length === mine.length ? "" : "（筛出 " + rows.length + " 个）"));
}
async function refreshCatalogue() {
  setStatus("读取清单…");
  try {
    const cat = await jget(CATALOGUE + "?t=" + Date.now());
    STATE.catalogue = cat;
    STATE.files = cat.runs || [];
    if (SERIES === null) {
      renderHomeList();
      return;
    }
    renderPicker();
  } catch (e) {
    $("picker").innerHTML = '<p class="warn">读不到清单 <code>' + CATALOGUE +
      "</code>（" + esc(e.message) + "）。若本页不在 <code>runs/</code> 下，" +
      "请把页面和 JSON 放在同一目录，然后点「刷新清单」。</p>";
    setStatus("清单不可用");
  }
}

/* ---- load / clear -------------------------------------------------------- */
function selectedFiles() {
  const out = [];
  document.querySelectorAll("#picker input[type=checkbox]:checked")
    .forEach((el) => out.push(el.getAttribute("data-file")));
  return out;
}
async function loadFiles(files) {
  // the selection is the WHOLE truth: runs whose file is no longer checked
  // drop out here, so unchecking + 加载选中 removes its series
  const wantSet = new Set(files.filter(Boolean));
  STATE.runs = STATE.runs.filter((r) => wantSet.has(r.file));
  const want = files.filter((f) => f &&
    !STATE.runs.some((r) => r.file === f));
  if (!want.length) {
    renderPicker();
    render();
    setStatus("已加载 " + STATE.runs.length + " 个运行（与勾选一致）");
    return;
  }
  setStatus("加载 " + want.length + " 个文件…");
  const got = await Promise.all(want.map(async (f) => {
    try { return { file: f, doc: await jget(f) }; }
    catch (e) { return { file: f, error: e.message }; }
  }));
  const bad = [];
  got.forEach((g) => {
    if (g.error) { bad.push({ file: g.file, why: g.error }); return; }
    if (!g.doc.cells) {
      bad.push({ file: g.file,
                 why: "不是单次运行的数据（对比报表或数据切面）" });
      return;
    }
    if (g.doc.profile_meta) {
      STATE.profileMeta = Object.assign({}, STATE.profileMeta || {},
                                       g.doc.profile_meta);
    }
    g.series = seriesOf(g.doc);
    STATE.runs.push(g);
  });
  if (SERIES === null) {                       // home page: route by kind
    const target = routeTarget(STATE.runs);
    if (target) {
      setStatus("按数据类型转到 " + target + " …");
      const files = STATE.runs.map((r) => encodeURIComponent(r.file));
      location.replace(target + "?runs=" + files.map(encodeURIComponent)
          .join(","));
      return;
    }
    if (STATE.runs.length > 1) {
      setStatus("两类数据混选：在本页一起显示（每个系列一种颜色）");
    }
  }
  if (SERIES !== null) renderPicker();   // loaded files stay checked
  render();
  setStatus("已加载 " + STATE.runs.length + " 个运行" + (bad.length
    ? "；失败 " + bad.length + " 个：" + bad.map((b) => b.file).join(", ") : ""));
}
function clearAll() {
  STATE.runs = [];
  document.querySelectorAll("#picker input[type=checkbox]")
    .forEach((el) => { el.checked = false; });
  $("out").hidden = true;
  $("out").innerHTML = "";
  setStatus("已清空（页面回到无数据状态）");
}

/* ---- shared bits --------------------------------------------------------- */
function engineDet(doc) {
  if (!doc) return null;
  if (doc.detection) return doc.detection;
  const caps = doc.capacities || {};
  return caps.detection || null;
}
function tokN(v) {
  return (v == null || !isFinite(Number(v)))
    ? null : Number(v).toLocaleString("en-US");
}
function engineRows(doc) {
  /* engine + every cache layer, straight from the payload's detect document;
     older payloads only carry the per-tier token counts, so fall back to those */
  const det = engineDet(doc) || {};
  const caps = (doc && doc.capacities) || {};
  const si = det.server_info || {};
  const cap = det.capabilities || {};
  const rows = [];
  const eng = det.engine || caps.engine;
  if (eng) rows.push(["引擎 / 版本", [eng, det.version || caps.version]
    .filter(Boolean).join(" ")]);
  const ep = det.endpoint || (doc && doc.endpoint);
  if (ep) rows.push(["端点", ep]);
  const models = det.models || [];
  const model = models[0] || si.model_path;
  if (model) rows.push(["模型", model + (si.context_length
    ? "（上下文 " + tokN(si.context_length) + " tok）" : "")]);
  const cfg = [];
  if (si.kv_cache_dtype) cfg.push("KV " + si.kv_cache_dtype);
  if (si.tp_size) cfg.push("tp" + si.tp_size + "/pp" + (si.pp_size || 1));
  if (cfg.length) rows.push(["推理配置", cfg.join(" · ")]);
  const tiers = [["HBM（device）", "device"], ["L2（host）", "host"],
                 ["L3（storage）", "storage"]];
  tiers.forEach(([label, key]) => {
    const v = tokN(caps[key + "_tokens"]);
    const layers = (cap.layers || caps.cache_layers || []);
    if (v) rows.push([label, v + " tok"]);
    else if (key === "storage" && si.hicache_storage_backend) {
      rows.push([label, si.hicache_storage_backend + "（后端不报总容量）"]);
    } else if (layers.indexOf(key) >= 0) {
      rows.push([label, "有这一层，但引擎没报总容量"]);
    } else {
      rows.push([label, "无（这台引擎没开这一层）"]);
    }
  });
  if (si.enable_hierarchical_cache != null) {
    const bits = [si.enable_hierarchical_cache ? "分层缓存开" : "分层缓存关"];
    if (si.hicache_ratio) bits.push("ratio " + si.hicache_ratio);
    if (si.hicache_io_backend) bits.push("io " + si.hicache_io_backend);
    if (si.hicache_write_policy) bits.push("写回 " + si.hicache_write_policy);
    rows.push(["分层缓存", bits.join(" · ")]);
  }
  const pg = [];
  if (si.page_size) pg.push("page " + tokN(si.page_size));
  if (si.chunked_prefill_size) {
    pg.push("chunked_prefill " + tokN(si.chunked_prefill_size));
  }
  if (pg.length) rows.push(["页 / 预填充块", pg.join(" · ")]);
  if (det.probed_at) rows.push(["探测时间", det.probed_at]);
  return rows;
}
const SCENARIO_HIT = { coding: 85, agent: 70, chat: 50,
                       math: 10, doc: 25, sci: 30 };
function scenarioInfo(run) {
  /* 场景描述（首个工作负载）：测量轮输入 / 输出长度 / 模拟命中率。
     命名场景的命中率来自场景内置表（与 tier_hit_gain.SCENARIO_HIT 一致）；
     自定义规格由 L 反推；turns=1 或无新增段即未模拟。 */
  const w = Object.values(run.doc.workloads || {})[0] || {};
  const turns = Math.max(1, Number(w.turns || 1));
  const L = Number(w.new_prompt || 0);
  const N = Number(w.decode || 0);
  const input = Number(w.prompt || 0) + (turns - 1) * (N + L);
  const sid = String(w.scenario || "");
  const tbl = SCENARIO_HIT[sid];
  let hit;
  if (!w.prompt && !sid) hit = null;
  else if (turns < 2 || L === 0) hit = "未模拟（无新增段，全命中口径）";
  else if (tbl != null) hit = tbl + "%（场景内置）";
  else hit = Math.round(100 * (1 - L / input)) + "%（由 L 推导）";
  return { label: w.label || sid || null,
           input: input > 0 ? input : null, decode: N || null, hit: hit };
}
function engineBlock(runs) {
  const infos = runs.map(scenarioInfo);
  const rowSets = runs.map((r) => engineRows(r.doc));
  const keys = [];
  rowSets.forEach((rows) => rows.forEach(([k]) => {
    if (keys.indexOf(k) < 0) keys.push(k);
  }));
  const noDetect = runs.filter((r, i) => !rowSets[i].length)
    .map((r) => labelOf(r));
  let h = "<h4>引擎与缓存（detect 结果" +
    (runs.length > 1 ? "，各运行合并对比" : "") + "）</h4>";
  h += '<table class="eng"><thead><tr><th>项目</th>' +
    runs.map((r) => "<th>" + esc(labelOf(r)) + "</th>").join("") +
    "</tr></thead><tbody>";
  const srow = (label, get) => "<tr><th>" + esc(label) + "</th>" +
    infos.map((i) => "<td>" + esc(get(i)) + "</td>").join("") + "</tr>";
  h += srow("场景", (i) => i.label || "—");
  h += srow("输入长度（测量轮）",
            (i) => (i.input ? tokN(i.input) + " tok" : "—"));
  h += srow("输出长度", (i) => (i.decode ? tokN(i.decode) + " tok" : "—"));
  h += srow("模拟命中率", (i) => (i.hit == null ? "—" : i.hit));
  keys.forEach((k) => {
    h += "<tr><th>" + esc(k) + "</th>" + rowSets.map((rows) => {
      const hit = rows.find(([kk]) => kk === k);
      return "<td>" + esc(hit ? hit[1] : "—") + "</td>";
    }).join("") + "</tr>";
  });
  h += "</tbody></table>";
  if (noDetect.length) {
    h += '<p class="hint">这' +
      (noDetect.length > 1 ? "些数据文件" : "份数据文件") + "（" +
      esc(noDetect.join("、")) + "）没带引擎探测结果（旧文件）；重跑一次或 " +
      "--render-only 之后即可显示引擎型号与每层缓存容量。</p>";
  }
  return h;
}
function summaryTable(runs) {
  let h = "<table><thead><tr><th>系列</th><th>数据文件</th><th>时间戳</th>" +
    "<th>端点</th><th>形态</th><th>负载/场景</th><th>并发档</th><th>格数</th>" +
    "</tr></thead><tbody>";
  runs.forEach((r) => {
    const d = r.doc;
    const wl = Object.keys(d.workloads || {}).map((k) =>
      (d.workloads[k] || {}).label || k).join("、") ||
      Object.keys(d.scenarios || {}).map((k) =>
        (d.scenarios[k] || {}).label || k).join("、");
    h += "<tr><td><b>" + esc(labelOf(r)) + "</b></td><td><code>" +
      esc(r.file) + "</code></td><td>" + esc(d.stamp || "") + "</td><td>" +
      esc(d.endpoint || "") + "</td><td>" +
      (r.series === "benefit" ? "收益阶梯（" + ((d.layers || []).join(" → ") ||
        "?") + "）" : ((d.turns || 1) > 1 ? d.turns + " 轮" : "")) +
      "</td><td>" + esc(wl) + "</td><td>" +
      [...new Set(Object.keys(d.cells || {}).map((k) => {
        const m = /xc(\d+)xd/.exec(k); return m ? Number(m[1]) : 0;
      }))].filter((x) => x).sort((a, b) => a - b)
        .map((c) => "c" + c).join(",") + "</td>" +
      '<td class="num">' + Object.keys(d.cells || {}).length +
      "</td></tr>";
  });
  return h + "</tbody></table>";
}

/* ---- capacity renderer --------------------------------------------------- */
function capCells(run) {
  return Object.values(run.doc.cells || {});
}
function capWlLabel(run, cell) {
  const w = (run.doc.workloads || {})[cell.workload];
  return (w && w.label) || cell.workload || "?";
}
function capWlKey(run, cell) {
  /* Panels group by workload SHAPE -- scenario + prompt + decode -- not by
     the display label.  A --no-warmup run of a workload (turns=1) and the
     warm runs of the same workload (turns=2) describe the SAME ladder of
     requests, and putting them on one chart is exactly the comparison the
     runs were made for (recompute baseline vs hit curves).  The label,
     with its turns wording, still shows: the shortest one titles the
     panel, all of them are listed under it, and every series name carries
     its run's label. */
  const w = (run.doc.workloads || {})[cell.workload] || {};
  // Panels group by the workload ID's shape stem: strip the recorded-turns
  // (-t2) and fresh-L (+n8400) suffixes and a no-warmup baseline
  // ("coding-t1") lands on the same panels as its warm hit-rate runs
  // ("coding+n8400-t2") -- that recompute-vs-hits comparison is exactly
  // why the runs were made.  Different shapes (len16385xd128 vs coding)
  // still get their own panel sets.
  const id = String(cell.workload || w.id || "");
  const stem = id.replace(/-t\d+$/, "").replace(/\+n\d+$/, "");
  return (cell.scenario || w.scenario || "") + ":" + (stem || id);
}
function capAt(run, wlKey, prof, conc) {
  return capCells(run).find((c) => capWlKey(run, c) === wlKey &&
    c.profile === prof && Number(c.conc) === conc) || null;
}
function capLeak(cell, prof) {
  const tiers = profMeta(prof).tiers || [];
  const toks = (cell && cell.measure && cell.measure.tier_tokens) || {};
  let n = 0;
  Object.keys(toks).forEach((t) => {
    if (tiers.indexOf(t) < 0) n += Number(toks[t] || 0);
  });
  return n;
}
const X_UNIT_CONC = "并发请求数";
/* the old CAP_METRICS flat-tile list is gone: the capacity page is now four
   big blocks (吞吐 / TTFT / 完成时间 / 命中率) assembled inside capRender */

const CLIENT_TIMEOUT_S = 3600;  // kvpress's default; payload may override
function timeoutS(doc) {
  const t = Number((doc || {}).request_timeout);
  return t > 0 ? t : CLIENT_TIMEOUT_S;
}
function cutTimeoutS(cells, doc) {
  /* old payloads predate request_timeout: the wall they were truncated at IS
     the timeout they ran with, so read it off the cut cells */
  const walls = (cells || []).filter(capTimeout)
    .map((c) => Number((c.measure || {}).wall_s)).filter((v) => v > 0);
  return walls.length ? Math.round(Math.min.apply(null, walls))
    : timeoutS(doc || {});
}
function capTimeout(cell) {
  /* the request hit tokpress's --timeout: the wave ran until the client gave
     up, so wall-normalised rates for this cell are floors, not measurements */
  const m = (cell && cell.measure) || {};
  const ok = m.ok, req = m.requests;
  if (ok == null || req == null || Number(ok) >= Number(req)) return false;
  return (m.warnings || []).some((w) =>
    String(w).toLowerCase().indexOf("timeout") >= 0);
}
function capValue(cell, key) {
  const m = (cell && cell.measure) || {};
  const v = m[key];
  return (v == null || !isFinite(Number(v))) ? null : Number(v);
}
function seriesName(r, pf) {
  /* a flat run's profile has no label: the series is just the run */
  const l = profMeta(pf).label;
  return l ? labelOf(r) + " · " + l : labelOf(r);
}
function capSeries(runs, xs, profs, wid, key) {
  const out = [];
  runs.forEach((r, ri) => profs.forEach((pf) => {
    const pts = xs.map((c) => {
      const cell = capAt(r, wid, pf, c);
      return { y: capValue(cell, key), cut: capTimeout(cell),
               cutS: capTimeout(cell)
                 ? Math.round(Number((cell.measure || {}).wall_s)) : null };
    });
    if (!pts.some((p) => p && p.y != null)) return;
    out.push({ name: seriesName(r, pf),
      color: LAYER_COLORS[pf] || "#555", doc: r.doc,
      points: pts });
  }));
  return out;
}
function capTable(runs, xs, wid, key, fmt, markLeak) {
  let h = "<table><thead><tr><th>系列</th>" +
    xs.map((c) => "<th>c" + c + "</th>").join("") + "</tr></thead><tbody>";
  runs.forEach((r) => (r.doc.profiles || []).forEach((pf) => {
    if (!xs.some((c) => capAt(r, wid, pf, c))) return;
    h += "<tr><td>" + esc(seriesName(r, pf)) +
      "</td>" + xs.map((c) => {
        const cell = capAt(r, wid, pf, c);
        if (!cell) return '<td class="num">—</td>';
        return '<td class="num">' + fmt(capValue(cell, key)) +
          (markLeak && capLeak(cell, pf) ? " ⚠" : "") +
          (capTimeout(cell) ? " †" : "") + "</td>";
      }).join("") + "</tr>";
  }));
  return h + "</tbody></table>";
}

/* ---- capacity block scaffolding ------------------------------------------
   Each workload section is four big blocks (吞吐 / TTFT / 完成时间 / 命中率):
   a banner (blk-h), numbered sub-reports (blk-sub), charts and tables in the
   existing styles.  Per-cell quantiles (ttft_p50_ms … wall_p99_ms) are newer
   than the payload schema: an old file simply has no keys and every missing
   value prints —. */
const PCTLS = [
  { p: "p50", label: "P50" }, { p: "p75", label: "P75" },
  { p: "p95", label: "P95" }, { p: "p99", label: "P99" }];
/* stable distinct colour per (run, profile) series, shared by every chart of
   a section so a deployment reads the same everywhere */
function capPalette(runs, profs) {
  const pal = {}, pairs = [];
  runs.forEach((r) => profs.forEach((pf) => {
    if (!pairs.some((x) => x.r === r && x.pf === pf)) pairs.push({ r: r, pf: pf });
  }));
  let clash = false;
  const cols = {};
  pairs.forEach((x) => {
    const c = LAYER_COLORS[x.pf] || "#555";
    if (cols[x.pf] && cols[x.pf] !== c) clash = true;
    cols[x.pf] = c;
  });
  if (clash || pairs.some((x) => GRAYISH.has(cols[x.pf]))) {
    pairs.forEach((x, i) => {
      pal[x.r.file + "|" + x.pf] = SERIES_COLORS[i % SERIES_COLORS.length];
    });
  } else {
    pairs.forEach((x) => { pal[x.r.file + "|" + x.pf] = cols[x.pf]; });
  }
  return (r, pf) => pal[r.file + "|" + pf] || LAYER_COLORS[pf] || "#555";
}
function blk(no, t, tag) {
  return '<div class="blk-h"><span class="blk-no">' + no +
    '</span><span class="blk-t">' + esc(t) +
    '</span><span class="blk-tag">' + esc(tag) + "</span></div>";
}
function sub(t) { return '<h5 class="blk-sub">' + t + "</h5>"; }
function axChart(renderFn) {
  /* per-chart Y-axis mode: log by default, one click to a uniform axis --
     a uniform axis flattens a 0.1s..200s span, so both views stay one
     click away instead of one being wrong */
  const id = "ax" + (++AX_SEQ);
  AX_REG[id] = renderFn;
  return '<div class="ax-t"><span class="ax-l">Y 轴</span>' +
    '<button type="button" class="ax-b on" id="' + id + '-log" ' +
    "onclick=\"axSet('" + id + "','log')\">对数</button>" +
    '<button type="button" class="ax-b" id="' + id + '-lin" ' +
    "onclick=\"axSet('" + id + "','lin')\">均匀</button>" +
    '</div><div id="' + id + '">' + renderFn("log") + "</div>";
}
function axSet(id, mode) {
  const renderFn = AX_REG[id], el = document.getElementById(id);
  if (renderFn && el) el.innerHTML = renderFn(mode);
  const lg = document.getElementById(id + "-log"),
        ln = document.getElementById(id + "-lin");
  if (lg) lg.className = "ax-b" + (mode === "log" ? " on" : "");
  if (ln) ln.className = "ax-b" + (mode === "lin" ? " on" : "");
}
const AX_REG = {};
let AX_SEQ = 0;
function capLineMet(runs, xs, profs, wid, key, mode) {
  const s = capSeries(runs, xs, profs, wid, key);
  if (!s.length) return "";
  const logy = (key === "ttft_mean_ms" || key === "tpot_mean_ms" ||
                key === "wall_s") && mode !== "lin";
  return chartBlock(xs, s, { log: logy,
    yTag: key === "wall_s" ? "secv"
        : (key === "ttft_mean_ms" ? "sec"
        : (key === "tpot_mean_ms" ? "ms" : "tps")),
    yFmt: key === "wall_s" ? (v) => fmtSecV(v)
      : (key === "ttft_mean_ms" ? fmtSec
      : (key === "tpot_mean_ms" ? fmtMs : fmtTps)),
    yUnit: key === "wall_s" ? "s（秒）" : (key === "ttft_mean_ms" ? "s（秒）"
      : (key === "tpot_mean_ms" ? "ms/token" : "tokens/s")),
    xUnit: X_UNIT_CONC,
    height: (key === "ttft_mean_ms" || key === "wall_s") ? 480
            : (key === "tpot_mean_ms" ? 420 : 340) });
}
function capHitsSeries(runs, xs, profs, wid, colorOf) {
  const out = [];
  runs.forEach((r) => profs.forEach((pf) => {
    const pts = xs.map((c) => {
      const cell = capAt(r, wid, pf, c);
      if (!cell) return null;
      const req = Number(((cell.measure || {}).requests) || 0);
      return { y: req ? 100 * Number(cell.hits || 0) / req : null };
    });
    if (pts.some((p) => p && p.y != null)) {
      out.push({ name: seriesName(r, pf), color: colorOf(r, pf),
                 points: pts });
    }
  }));
  return out;
}
/* one P50/P75/P95/P99 table: rows = every (run, profile) series, groups of
   four quantile columns per concurrency step; missing keys print — */
function capPctlTable(runs, xs, wid, prefix, colorOf) {
  /* only the quantiles this data actually carries get columns */
  const qs = PCTLS.filter((c) => runs.some((r) => capCells(r).some(
    (cell) => capWlKey(r, cell) === wid &&
              capValue(cell, prefix + "_" + c.p + "_ms") != null)));
  if (!qs.length) return "";
  let h = "<table><thead><tr><th>系列</th>" + xs.map((c) =>
    qs.map((q) => "<th>c" + c + " " + q.label + "</th>").join("")
  ).join("") + "</tr></thead><tbody>";
  let any = false;
  runs.forEach((r) => (r.doc.profiles || []).forEach((pf) => {
    const cells = xs.map((c) => capAt(r, wid, pf, c));
    if (!cells.some((x) => x)) return;
    any = true;
    h += '<tr><td><i class="legend" style="display:inline-block;width:10px;' +
      "height:10px;border-radius:2px;margin-right:6px;vertical-align:middle;" +
      'background:' + colorOf(r, pf) + '"></i>' + esc(seriesName(r, pf)) +
      "</td>" + xs.map((c) => {
        const cell = capAt(r, wid, pf, c);
        return qs.map((q) => '<td class="num">' +
          (cell ? fmtSec(capValue(cell, prefix + "_" + q.p + "_ms")) : "—") +
          "</td>").join("");
      }).join("") + "</tr>";
  }));
  return any ? h + "</tbody></table>" : "";
}
function capPctlBlock(runs, xs, profs, wid, prefix, colorOf) {
  const sets = [];
  runs.forEach((r) => profs.forEach((pf) => {
    const pts = xs.map((c) => {
      const cell = capAt(r, wid, pf, c);
      if (!cell) return null;
      return { p50: capValue(cell, prefix + "_p50_ms"),
               p75: capValue(cell, prefix + "_p75_ms"),
               p95: capValue(cell, prefix + "_p95_ms"),
               p99: capValue(cell, prefix + "_p99_ms") };
    });
    if (pts.some((p) => p)) {
      sets.push({ name: seriesName(r, pf), color: colorOf(r, pf),
                  points: pts });
    }
  }));
  return sets.length
    ? pctlBlock(xs, sets, { yFmt: fmtSec, yUnit: "s（秒）",
                            xUnit: X_UNIT_CONC, height: 480 })
    : '<p class="empty">这份数据没有分位数字段（旧数据文件）</p>';
}

function capRender(runs) {
  const out = [engineBlock(runs)];
  const wids = [], titles = {};
  runs.forEach((r) => capCells(r).forEach((c) => {
    const k = capWlKey(r, c);
    if (wids.indexOf(k) < 0) wids.push(k);
    const l = capWlLabel(r, c);
    if ((titles[k] = titles[k] || []).indexOf(l) < 0) titles[k].push(l);
  }));
  wids.forEach((wid) => {
    const xset = [], profs = [];
    runs.forEach((r) => capCells(r).forEach((c) => {
      if (capWlKey(r, c) !== wid) return;
      xset.push(Number(c.conc));
      if (profs.indexOf(c.profile) < 0) profs.push(c.profile);
    }));
    const xs = [...new Set(xset)].sort((a, b) => a - b);
    const colorOf = capPalette(runs, profs);
    const body = [];

    // ██ 1 · throughput: the four trend charts, then a same-concurrency
    // cross-comparison of the aggregate rate as grouped bars
    body.push(blk(1, "吞吐分析", "THROUGHPUT"));
    [["1.1", "总 tokens/s（prefill + decode，wall 口径）", "agg_tps"],
     ["1.2", "prefill tokens/s（wall 口径）", "prefill_tps_wall"],
     ["1.3", "decode tokens/s（wall 口径，整波合计）", "decode_tps_wall"],
     ["1.4", "每请求 TPOT（ms/token）", "tpot_mean_ms"]].forEach((row) => {
      const ch = row[2] === "tpot_mean_ms"
        ? axChart((m) => capLineMet(runs, xs, profs, wid, row[2], m))
        : capLineMet(runs, xs, profs, wid, row[2]);
      if (!ch) return;
      body.push(sub(row[0] + " " + row[1]) + ch +
        capTable(runs, xs, wid, row[2],
                 row[2] === "ttft_mean_ms" ? fmtSec
                 : (row[2] === "tpot_mean_ms" ? fmtMs : fmtTps), false));
    });
    // rebuild the bar series with palette colours (capSeries colours by
    // profile only; the palette disambiguates same-profile multiple runs)
    const bs = [];
    runs.forEach((r) => profs.forEach((pf) => {
      const pts = xs.map((c) => ({ y: capValue(capAt(r, wid, pf, c), "agg_tps") }));
      if (pts.some((p) => p.y != null)) {
        bs.push({ name: seriesName(r, pf), color: colorOf(r, pf), points: pts });
      }
    }));
    if (bs.length) {
      body.push(sub("1.5 同并发横评 · 总 tokens/s（每并发档一组柱）") +
        barsBlock(xs, bs, { yFmt: fmtTps, yUnit: "tokens/s",
                            yTag: "tps",
                            xUnit: X_UNIT_CONC, height: 300 }));
    }

    // ██ 2 · TTFT latency: mean trend + P50→P99 band + quantile table
    body.push(blk(2, "TTFT 时延分析", "TTFT LATENCY"));
    if (capSeries(runs, xs, profs, wid, "ttft_mean_ms").length) {
      body.push(sub("2.1 每请求 TTFT 随并发（均值）") +
        axChart((m) => capLineMet(runs, xs, profs, wid, "ttft_mean_ms", m)) +
        capTable(runs, xs, wid, "ttft_mean_ms", fmtSec, true));
    }
    body.push(sub("2.2 TTFT 分位数区间（P50→P99）") +
      capPctlBlock(runs, xs, profs, wid, "ttft", colorOf));
    body.push(sub("2.3 TTFT 分位数表") +
      capPctlTable(runs, xs, wid, "ttft", colorOf));

    // ██ 3 · completion time: whole-wave wall + per-request wall quantiles
    body.push(blk(3, "请求完成时间分析", "COMPLETION TIME"));
    if (capSeries(runs, xs, profs, wid, "wall_s").length) {
      body.push(sub("3.1 整波完成时间随并发") +
        axChart((m) => capLineMet(runs, xs, profs, wid, "wall_s", m)) +
        capTable(runs, xs, wid, "wall_s", (v) => fmtSecV(v), false));
    }
    body.push(sub("3.2 完成时间分位数区间（P50→P99）") +
      capPctlBlock(runs, xs, profs, wid, "wall", colorOf));
    body.push(sub("3.3 完成时间分位数表") +
      capPctlTable(runs, xs, wid, "wall", colorOf));

    // ██ 4 · cache hit: full-hit share as bars, the hits table, and the
    // hit-token make-up per tier (stacked) with its breakdown table
    body.push(blk(4, "命中率分析", "CACHE HIT"));
    {
      const TIERS = ["device", "host", "storage"];
      const tierAt = (r, pf, c, t) => {
        const cell = capAt(r, wid, pf, c);
        const tk = cell && (cell.measure || {}).tier_tokens;
        const v = tk ? Number(tk[t] || 0) : 0;
        return v > 0 ? v : null;
      };
      // 4.1 / 4.2: two aggregations of the SAME per-request cached-token
      // evidence -- the mean of each request's own hit ratio, and the
      // batch ratio (sum hit / sum prompt).  They diverge exactly when
      // requests are partially served, which is the interesting case.
      [["4.1", "每请求平均 token 命中率", "hit_rate_request_pct"],
       ["4.2", "整批 token 命中率（Σ命中 / Σprompt）",
        "hit_rate_tokens_pct"]].forEach((row) => {
        const ser = capSeries(runs, xs, profs, wid, row[2]);
        if (!ser.length) return;
        body.push(sub(row[0] + " " + row[1]) +
          chartBlock(xs, ser, { log: false, floor: 0,
                                yFmt: (v) => v.toFixed(1) + "%",
                                yTag: "pct", yUnit: "占比（%）",
                                xUnit: X_UNIT_CONC, height: 320 }) +
          capTable(runs, xs, wid, row[2], (v) => v.toFixed(1) + "%",
                   false));
      });
      let t4 = sub("4.3 tier 明细（tokens）") +
        "<table><thead><tr><th>系列</th>" +
        xs.map((c) => TIERS.map((t) => "<th>c" + c + " " + t +
          "</th>").join("")).join("") +
        "</tr></thead><tbody>" +
        runs.map((r) => (r.doc.profiles || []).map((pf) => {
          if (!xs.some((c) => capAt(r, wid, pf, c))) return "";
          return "<tr><td>" + esc(seriesName(r, pf)) +
            "</td>" + xs.map((c) => TIERS.map((t) => {
              const v = tierAt(r, pf, c, t);
              return '<td class="num">' + (v == null ? "—" : fmtTok(v)) +
                "</td>";
            }).join("")).join("") + "</tr>";
        }).join("")).join("") + "</tbody></table>";
      body.push(t4);
    }
    // one shape, many labels: the shortest wins the title, every variant
    // is still named (1 轮的 recalc 基线与 ×2 轮的命中曲线同图共存)
    const ls = titles[wid] || [];
    const title = ls.length
      ? ls.slice().sort((a, b) => a.length - b.length)[0] : wid;
    const note = ls.length > 1
      ? "<p class=hint>本图包含形态：" +
        ls.map((s) => "<b>" + esc(s) + "</b>").join("；") +
        " —— 各序列名自带其运行的轮次。</p>"
      : "";
    out.push("<h3>" + esc(title) + "</h3>" + note + body.join(""));
  });

  runs.forEach((r) => {
    const d = r.doc;
    if ((d.turns || 1) > 1) {
      out.push("<li><b>" + esc(labelOf(r)) + "</b>：每格是 " + d.turns +
        " 轮对话，只记录第 " + d.turns + " 轮，能命中的是上一轮前缀。</li>");
    }
    const cutCells = capCells(r).filter(capTimeout);
    const cut = cutCells.map((c) => Number(c.conc)).sort((a, b) => a - b);
    if (cut.length) {
      const cutS = cutTimeoutS(cutCells, r.doc);
      out.push('<li class="warn"><b>' + esc(labelOf(r)) + "</b>：c" +
        cut.join("、c") + " 有请求撞上 tokpress 的 " + cutS +
        "s ReadTimeout（`ok < requests`）：整波 wall 停在 ≈" +
        cutS + "s，所以这些格的各 tokens/s 与整波完成时间都被" +
        "空等窗口除过一次，是**下限**而不是真实吞吐/完成时间（表里标 †）。" +
        "命中还满的格说明瓶颈在单请求或客户端，不是缓存容量。</li>");
    }
    const shared = [...new Set(capCells(r)
      .filter((c) => Number(c.shared_by || 1) > 1)
      .map((c) => Number(c.conc)))].sort((a, b) => a - b);
    if (shared.length && !d.flat) {
      out.push("<li><b>" + esc(labelOf(r)) + "</b>：c" +
        shared.join("、c") + " 是多档部署的<b>同一波实测</b>（预热行数与并发"
        + "相同），按各自口径记账 ⇒ TTFT 必然相同。</li>");
    }
    (d.profiles || []).forEach((p) => {
      const miss = profMeta(p).missing || [];
      if (!miss.length) return;
      let worst = 0, at = null;
      capCells(r).forEach((c) => {
        if (c.profile !== p) return;
        const leak = capLeak(c, p);
        if (leak > worst) { worst = leak; at = c.conc; }
      });
      if (!worst) return;
      out.push('<li class="warn"><b>' + esc(labelOf(r)) + " · " +
        esc(profMeta(p).label) + "</b>：缺 " + esc(miss.join("+")) +
        "，本波最多有 <b>" + fmtTok(worst) + " tok</b>（c" + at +
        "）由它缺少的层供给 ⇒ 该点偏乐观，不能当作去掉那些层后的时延。要"
        + '真实差值只能两种引擎配置各跑一场，在本页把曲线叠加。</li>');
    });
    const caps = d.capacities || {};
    if (caps.cache_layers) {
      out.push("<li><b>" + esc(labelOf(r)) + "</b>：引擎层 = <code>" +
        esc((caps.cache_layers || []).join(" / ") || "?") + "</code>" +
        (caps.device_tokens ? "，HBM " + fmtTok(caps.device_tokens) + " tok"
          : "") + (caps.host_tokens ? "，L2 " + fmtTok(caps.host_tokens) + " tok"
          : "") + (caps.storage_tokens ? "，L3 " + fmtTok(caps.storage_tokens)
          : "") + "。</li>");
    }
  });
  return out;
}

/* ---- cache-benefit renderer ---------------------------------------------- */
const LAYER_ORDER = ["miss", "device", "host", "storage", "mixed"];
function benKey(run, key) {
  const cell = (run.doc.cells || {})[key] || {};
  const m = /^(?:([a-z]+)-)?len(\d+)xc(\d+)xd(\d+)$/.exec(key);
  return { key: key, cell: cell,
    scenario: m ? m[1] : null,
    prompt: m ? Number(m[2]) : 0,
    conc: m ? Number(m[3]) : 0,
    decode: m ? Number(m[4]) : 0,
    layers: Object.keys(cell.aggregate || {}) };
}
function benLabel(run, k) {
  const d = run.doc;
  const scen = k.scenario ? (d.scenarios || {})[k.scenario] : null;
  if (scen && scen.label) return scen.label;
  const spec = (d.specs || {})[k.prompt + "-" + k.decode];
  return (spec && spec.label) ||
    ("自定义 " + k.prompt + "×" + k.decode + " tok");
}
function benRender(runs) {
  const out = [engineBlock(runs)];
  const facets = [];
  runs.forEach((r) => Object.keys(r.doc.cells || {}).forEach((key) => {
    const k = benKey(r, key);
    const fid = (k.scenario || "") + "|" + k.prompt + "|" + k.decode;
    if (!facets.some((f) => f.id === fid)) {
      facets.push({ id: fid, label: benLabel(r, k) });
    }
  }));
  facets.forEach((f) => {
    const xs = [];
    runs.forEach((r) => Object.keys(r.doc.cells || {}).forEach((key) => {
      const k = benKey(r, key);
      const fid = (k.scenario || "") + "|" + k.prompt + "|" + k.decode;
      if (fid === f.id) xs.push(k.conc);
    }));
    const uniq = [...new Set(xs)].sort((a, b) => a - b);
    const layers = [];
    runs.forEach((r) => Object.keys(r.doc.cells || {}).forEach((key) => {
      const k = benKey(r, key);
      const fid = (k.scenario || "") + "|" + k.prompt + "|" + k.decode;
      if (fid !== f.id) return;
      k.layers.forEach((l) => { if (layers.indexOf(l) < 0) layers.push(l); });
    }));
    layers.sort((a, b) => LAYER_ORDER.indexOf(a) - LAYER_ORDER.indexOf(b));

    const ttft = [], tps = [];
    runs.forEach((r, ri) => layers.forEach((l) => {
      const one = uniq.map((c) => {
        const key = Object.keys(r.doc.cells || {}).find((k) => {
          const kk = benKey(r, k);
          return (kk.scenario || "") + "|" + kk.prompt + "|" + kk.decode ===
            f.id && kk.conc === c;
        });
        if (!key) return null;
        const agg = (r.doc.cells[key].aggregate || {})[l] || {};
        return { y: agg.ttft_mean_ms == null ? null
          : Number(agg.ttft_mean_ms) };
      });
      if (one.some((p) => p && p.y != null)) {
        ttft.push({ name: labelOf(r) + " · " + l,
          color: LAYER_COLORS[l] || "#555",
              points: one });
      }
      const two = uniq.map((c) => {
        const key = Object.keys(r.doc.cells || {}).find((k) => {
          const kk = benKey(r, k);
          return (kk.scenario || "") + "|" + kk.prompt + "|" + kk.decode ===
            f.id && kk.conc === c;
        });
        if (!key) return null;
        const agg = (r.doc.cells[key].aggregate || {})[l] || {};
        return { y: agg.decode_tokens_per_s == null ? null
          : Number(agg.decode_tokens_per_s) };
      });
      if (two.some((p) => p && p.y != null)) {
        tps.push({ name: labelOf(r) + " · " + l,
          color: LAYER_COLORS[l] || "#555",
              points: two });
      }
    }));
    if (!ttft.length) return;
    out.push("<h3>" + esc(f.label) + "</h3>" +
      "<h4>每请求 TTFT（对数轴）</h4>" +
      chartBlock(uniq, ttft, { log: true, yFmt: fmtSec, yUnit: "s（秒）",
                               xUnit: X_UNIT_CONC, height: 320 }) +
      "<h4>每请求 decode 速度</h4>" +
      chartBlock(uniq, tps, { yFmt: (v) => v.toFixed(0) + " tok/s",
                              yUnit: "tok/s", xUnit: X_UNIT_CONC,
                              height: 240 }));

    ["ttft", "gain"].forEach((kind) => {
      out.push("<h4>" + (kind === "ttft" ? "TTFT（降幅相对重算）" :
        "decode 速度") + "</h4>");
      let h = "<table><thead><tr><th>运行 · 并发</th>" +
        layers.map((l) => "<th>" + esc(l) + "</th>").join("") +
        "</tr></thead><tbody>";
      runs.forEach((r) => uniq.forEach((c) => {
        const key = Object.keys(r.doc.cells || {}).find((k) => {
          const kk = benKey(r, k);
          return (kk.scenario || "") + "|" + kk.prompt + "|" + kk.decode ===
            f.id && kk.conc === c;
        });
        if (!key) return;
        const cell = r.doc.cells[key];
        h += "<tr><td>" + esc(labelOf(r)) + " · c" + c + "</td>" +
          layers.map((l) => {
            const agg = (cell.aggregate || {})[l] || {};
            const ben = ((cell.benefits || {}).layers || {})[l] || {};
            if (kind === "ttft") {
              return '<td class="num">' + fmtDur(agg.ttft_mean_ms) +
                (ben.gain_vs_recompute_pct == null ? "" : " (" +
                  fmtPct(-Math.abs(ben.gain_vs_recompute_pct)) + ")") +
                "</td>";
            }
            return '<td class="num">' +
              (agg.decode_tokens_per_s == null ? "—"
                : Number(agg.decode_tokens_per_s).toFixed(1)) + "</td>";
          }).join("") + "</tr>";
      }));
      out.push(h + "</tbody></table>");
    });
  });

  runs.forEach((r) => {
    const d = r.doc;
    const thr = d.tier_threshold || {};
    if (thr.chunked_prefill_size || thr.page_size) {
      out.push("<li><b>" + esc(labelOf(r)) + "</b>：chunked_prefill_size=" +
        esc(thr.chunked_prefill_size) + "，page_size=" + esc(thr.page_size) +
        "（页对齐前缀不超过一个 chunk 时 host/L3 恒不可命中）。</li>");
    }
    let blocked = 0, shortcut = 0, structural = 0;
    Object.values(d.cells || {}).forEach((c) => {
      if ((c.capacity_blocked || []).length) blocked += 1;
      if ((c.storage_shortcut_repeats || []).length) shortcut += 1;
      if ((c.structural_tiers || []).length) structural += 1;
    });
    if (blocked) out.push('<li class="warn">' + blocked +
      " 个格因容量不足被阻断（capacity_blocked）：该层装不下这一格的工作集，" +
      "指标按实记录，不作为该层的结论。</li>");
    if (shortcut) out.push('<li class="warn">' + shortcut +
      " 个格出现 L3 抄近路（storage_shortcut_repeats），归属需要人工复核。</li>");
    if (structural) out.push("<li>" + structural +
      " 个格的结构性不可命中层（structural_tiers）已在表内标注。</li>");
  });
  return out;
}

/* ---- render -------------------------------------------------------------- */
function render() {
  if (!STATE.runs.length) {
    $("out").hidden = true; $("out").innerHTML = ""; return;
  }
  $("out").hidden = false;
  const cap = STATE.runs.filter((r) => r.series === "capacity");
  const ben = STATE.runs.filter((r) => r.series === "benefit");
  let h = "<h2>1. 已加载的运行</h2>" +
    '<div class="chips">' + STATE.runs.map((r) =>
      '<span class="chip"><b>' + esc(labelOf(r)) + "</b> · " +
      esc(r.file) + "</span>").join("") + "</div>" + summaryTable(STATE.runs);
  if (cap.length) {
    h += "<h2>2. 多轮会话收益分析（4 大块：吞吐 / TTFT / 完成时间 / 命中率）</h2>" +
      capRender(cap).join("");
  }
  if (ben.length) {
    h += "<h2>" + (cap.length ? 3 : 2) +
      ". 缓存收益阶梯（各层收益随并发）</h2>" + benRender(ben).join("");
  }
  h += "<h2>口径提醒</h2><ul>" +
    capRender(cap).filter((x) => /^<li/.test(x)).join("") +
    benRender(ben).filter((x) => /^<li/.test(x)).join("") +
    "</ul>";
  $("out").innerHTML = h;
  if (STATE.runs.length) {
    $("out").scrollIntoView({ behavior: "smooth", block: "start" });
  }
}

/* ---- wiring -------------------------------------------------------------- */
document.addEventListener("DOMContentLoaded", () => {
  const q = new URLSearchParams(location.search);
  if ($("refresh")) $("refresh").addEventListener("click", refreshCatalogue);

  if (SERIES === null) {                 // home: single click -> series page
    document.querySelectorAll("[data-sort]").forEach((b) => {
      b.addEventListener("click", () => {
        STATE.sort = b.getAttribute("data-sort");
        renderHomeList();
      });
    });
    document.querySelectorAll("[data-series]").forEach((b) => {
      b.addEventListener("click", () => {
        STATE.filterSeries = b.getAttribute("data-series") || "";
        renderHomeList();
      });
    });
    if ($("q")) {
      $("q").addEventListener("input", () => {
        STATE.q = $("q").value;
        renderHomeList();
      });
    }
    refreshCatalogue();
    return;
  }

  const pre = (q.get("runs") || q.get("run") || "").split(",")
    .map((s) => s.trim()).filter(Boolean);
  if ($("load")) $("load").addEventListener(
    "click", () => loadFiles(selectedFiles()));
  if ($("clear")) $("clear").addEventListener("click", clearAll);
  if ($("q")) {
    $("q").addEventListener("input", () => {
      STATE.q = $("q").value;
      renderPicker();
    });
  }
  refreshCatalogue().then(() => { if (pre.length) loadFiles(pre); });
});
"""


def render_page(*, series: Optional[str], css: str, switcher: str = "",
                profile_meta: Optional[Dict[str, Dict[str, Any]]] = None,
                ) -> str:
    """One series' page as a string.  It contains NO run data on purpose."""
    ser = (next(s for s in SERIES if s["id"] == series)
           if series is not None else
           {"title": "e2e 报告 · 数据浏览器", "page": HOME_NAME})
    meta = dict(DEFAULT_PROFILE_META)
    meta.update(profile_meta or {})
    pages = {s["id"]: s["page"] for s in SERIES}

    if series is None:                      # home: a one-click file index
        body = (
            "<p class=hint>下面是 <code>runs/</code> 里的数据文件，每次运行"
            "一个。<b>点一行就进入该文件对应的页面</b>（多轮会话收益分析 → 容量页，"
            "缓存收益 → 收益页）；到了那边还能再勾选多个文件做对比。"
            "本页不含数据，列表与统计都在浏览器里从 "
            "<code>" + CATALOGUE_NAME + "</code> 现取。</p>"
            "<div class=bar>"
            "<button id=refresh>刷新清单</button>"
            "<span class=sep>排序</span>"
            "<button class=sbtn data-sort=time_desc>最新优先</button>"
            "<button class=sbtn data-sort=time_asc>最早优先</button>"
            "<button class=sbtn data-sort=name>文件名</button>"
            "<button class=sbtn data-sort=series>按系列</button>"
            "<span class=sep>筛选</span>"
            "<button class=fbtn data-series=\"\">全部</button>"
            "<button class=fbtn data-series=capacity>多轮会话收益分析</button>"
            "<button class=fbtn data-series=benefit>缓存收益阶梯</button>"
            "<input id=q placeholder=\"搜文件名 / 系列名\">"
            "<span id=status></span></div>"
            "<div id=picker class=pick><p class=hint>暂无运行：正在扫描…</p>"
            "</div>")
    else:                                   # series page: multi-select browser
        body = (
            "<p class=hint>本页<b>不含数据</b>：一开始是空的。选中 "
            "<code>runs/</code> 下的数据文件后，表格与曲线全部由浏览器现在就"
            "地从 JSON 画出来；可同时选多个运行做对比（每个系列一种颜色，"
            "同一部署的不同运行也会分到不同颜色）。</p>"
            "<div class=bar>"
            "<button id=refresh>刷新清单</button>"
            "<button id=load class=primary>加载选中</button>"
            "<button id=clear>清空</button>"
            "<input id=q placeholder=\"输入关键字筛选上面的文件"
            "（文件名 / 系列名 / 时间戳）\" "
            "style=\"flex:1;min-width:240px;padding:5px 8px;"
            "border:1px solid #b8c2d0;border-radius:6px;font:inherit\">"
            "<span id=status></span></div>"
            "<h2>选择数据文件</h2>"
            "<div id=picker class=pick><p class=hint>暂无运行：正在扫描…</p>"
            "</div>"
            "<section id=out hidden></section>")

    head = ("<!DOCTYPE html><html lang=zh><head><meta charset=utf-8>"
            "<meta name=viewport content='width=device-width,initial-scale=1'>"
            "<title>" + ser["title"] + "</title>"
            "<style>" + css + _CSS + "</style></head><body class=wrap>" +
            switcher + "<h1>" + ser["title"] + "</h1>" + body +
            "<p class=meta>数据与展现分离：本页由 <code>e2e/viewer.py</code> "
            "生成、不含任何运行数据；清单是 <code>runs/" + CATALOGUE_NAME +
            "</code>，数据是 <code>runs/*.json</code>；三者都由 "
            "<code>http.server</code> 直接提供。</p>"
            # these must be plain globals: assigning STATE here would run
            # before the renderer defines STATE and fail silently (profMeta then
            # falls back to a one-tier default and mislabels every deployment)
            "<script>window.__SERIES__ = " + json.dumps(series) +
            "; window.__PAGES__ = " + json.dumps(pages) +
            "; window.__PROFILE_META__ = " + json.dumps(meta,
                                                         ensure_ascii=False) +
            ";</script>"
            "<script>" + _JS + "</script></body></html>")
    return head


def write_page(runs_dir: Path, series: Optional[str], *, css: str,
               switcher: str = "",
               profile_meta: Optional[Dict[str, Dict[str, Any]]] = None,
               page_name: Optional[str] = None,
               ) -> Dict[str, Path]:
    """Write a series page (and its stable alias), or the home loader."""
    runs_dir = Path(runs_dir)
    html = render_page(series=series, css=css, switcher=switcher,
                       profile_meta=profile_meta)
    if series is None:
        path = runs_dir / (page_name or HOME_NAME)
        path.write_text(html, encoding="utf-8")
        return {path.name: path}
    ser = next(s for s in SERIES if s["id"] == series)
    paths = {}
    for name in {page_name or ser["page"], ser["alias"]}:
        path = runs_dir / name
        path.write_text(html, encoding="utf-8")
        paths[name] = path
    return paths


def clean_runs_facets(runs_dir: Path) -> int:
    """Keep runs/ a directory of JSON results and nothing else.

    No e2e path writes the markdown facet, the chart files, the series pages
    or the catalogue any more: the report server answers every page and the
    catalogue FROM THIS CODE at request time -- the viewer HTML ships in
    the repo, it is not a run artefact.  Builds before that rule left those
    files behind, so the sweep removes the whole legacy set (per-run .md,
    both series' pages and aliases, the home loader, the catalogue
    snapshot, the chart dirs) -- idempotent, returns how many went away."""
    runs_dir = Path(runs_dir)
    removed = 0

    def _gone(f: Path) -> None:
        nonlocal removed
        if f.is_file():
            f.unlink()
            removed += 1

    for f in sorted(runs_dir.glob("*.md")):
        _gone(f)
    names = {"index.html", CATALOGUE_NAME}
    for ser in SERIES:
        names.add(ser["page"])
        if ser.get("alias"):
            names.add(ser["alias"])
    for name in names:
        _gone(runs_dir / name)
    for chart_dir in (runs_dir / "charts-capacity",
                      runs_dir / "charts-benefit"):
        if chart_dir.is_dir():
            shutil.rmtree(chart_dir, ignore_errors=True)
            removed += 1
    return removed


def refresh(runs_dir: Path, series: str, *, css: str, switcher: str = "",
            profile_meta: Optional[Dict[str, Dict[str, Any]]] = None,
            home_switcher: str = "",
            ) -> Path:
    """Catalogue + this series' page + the home loader.

    Writes `runs/index.html` too: the landing page at `/` is the same browser,
    not a menu, so it has to be refreshed with the catalogue as well.
    """
    write_catalogue(runs_dir)
    write_page(runs_dir, series, css=css, switcher=switcher,
               profile_meta=profile_meta)
    write_page(runs_dir, None, css=css, switcher=home_switcher,
               profile_meta=profile_meta)
    return Path(runs_dir) / next(s for s in SERIES
                                 if s["id"] == series)["page"]
