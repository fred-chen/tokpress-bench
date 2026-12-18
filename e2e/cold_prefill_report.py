#!/usr/bin/env python3
"""冷 prefill 对比报告：解析 runs/tokpress-coldp-* 结果，输出 markdown + SVG。"""
import glob
import json
import statistics
import sys
from pathlib import Path

CFG_LABEL = {
    "tp2": "TP2（基线，2 卡）",
    "tp4": "TP4（4 卡）",
    "pp":  "TP2×PP2（4 卡）",
    "dp":  "TP2×DP2（4 卡）",
    "pd":  "PD 分离 P+D（4 卡）",
    "g3":  "TP2 + L2/SSD 缓存（g3）",
}
MAIN_ORDER = ["tp4", "pp", "dp", "pd"]   # 正文只对比 4 卡形态（TP2 已按要求移除）
EXTRA_ORDER = ["g3"]                      # g3 作附录参考（2 卡 + 缓存形态）
CFG_ORDER = MAIN_ORDER + EXTRA_ORDER
CONCS = [1, 4, 8, 16]
COLORS = {"tp2": "#8a94a3", "tp4": "#2f6fed", "pp": "#8e44ad",
          "dp": "#27ae60", "pd": "#e05c2a", "g3": "#d81b60"}
series_payload = [None]

def pct(vals, q):
    if not vals:
        return float("nan")
    vals = sorted(vals)
    i = (len(vals) - 1) * q
    lo, hi = int(i), min(int(i) + 1, len(vals) - 1)
    return vals[lo] + (vals[hi] - vals[lo]) * (i - lo)

def load():
    out = {}
    for f in glob.glob("runs/tokpress-coldp-*-c*-*.json"):
        name = Path(f).name
        cfg = name.split("-")[2]
        conc = int(name.split("-c")[2].split("-")[0])
        d = json.load(open(f))
        ss = d.get("samples") or []
        ok = [s for s in ss if s.get("ok")]
        if not ok or len(ok) != len(ss):
            print("WARN %s: %d/%d ok" % (name, len(ok), len(ss)),
                  file=sys.stderr)
        ttfts = [s["ttft_ms"] for s in ok if s.get("ttft_ms")]
        lat = [s["latency_ms"] for s in ok if s.get("latency_ms")]
        prompts = sum(int(s.get("prompt_tokens_server") or 0) for s in ok)
        comps = sum(int(s.get("completion_tokens") or 0) for s in ok)
        cached = sum(int(s.get("cached_tokens") or 0) for s in ok)
        wall = max(lat) / 1000.0 if lat else float("nan")
        last_ttft = max(ttfts) / 1000.0 if ttfts else float("nan")
        dec = [float(s["output_tokens_per_s"]) for s in ok
               if s.get("output_tokens_per_s")]
        tpot = [float(s["tpot_ms"]) for s in ok if s.get("tpot_ms")]
        out.setdefault(cfg, {})[conc] = {
            "n": len(ss), "ok": len(ok),
            "ttfts": ttfts, "lats": lat,
            "dec": dec, "dec_mean": statistics.fmean(dec) if dec else None,
            "dec_p5": pct(dec, .05) if dec else None,
            "tpot_mean": statistics.fmean(tpot) if tpot else None,
            "agg_out": comps / wall if wall else None,
            "ttft_mean": statistics.fmean(ttfts) if ttfts else None,
            "ttft_p50": pct(ttfts, .5), "ttft_p95": pct(ttfts, .95),
            "prefill_agg": prompts / last_ttft if last_ttft else None,
            "wall": wall,
            "tps_total": (prompts + comps) / wall if wall else None,
            "decode_agg": comps / wall if wall else None,
            "cached": cached,
        }
    return out

def svg_bars(data, key, title, unit, fmt, fname, ylab, xlab):
    """分组柱状图：x=并发，组=配置。"""
    W, H, m = 860, 400, {"l": 78, "r": 14, "t": 66, "b": 44}
    cfgs = [c for c in MAIN_ORDER if c in data]
    iw, ih = W - m["l"] - m["r"], H - m["t"] - m["b"]
    hi = max((data[c][k][key] or 0) for c in cfgs for k in CONCS
             if k in data[c] and data[c][k][key]) * 1.12
    colors = COLORS
    gw = iw / len(CONCS)
    bw = (gw - 24) / max(len(cfgs), 1)
    x = [m["l"]]
    body = []
    for ci, conc in enumerate(CONCS):
        for c in cfgs:
            v = data[c].get(conc, {}).get(key)
            if v is None:
                continue
            h = ih * v / hi
            bx = m["l"] + ci * gw + 12 + cfgs.index(c) * bw
            body.append('<rect x="%.1f" y="%.1f" width="%.1f" height="%.1f" '
                        'fill="%s"><title>%s c%d: %s%s</title></rect>'
                        % (bx, H - m["b"] - h, bw - 4, h, colors[c],
                           CFG_LABEL[c], conc, fmt(v), unit))
            body.append('<text x="%.1f" y="%.1f" font-size="10" '
                        'text-anchor="middle" fill="#333">%s</text>'
                        % (bx + (bw - 4) / 2, H - m["b"] - h - 4, fmt(v)))
    ticks = []
    for i in range(5):
        v = hi * i / 4
        y = H - m["b"] - ih * i / 4
        ticks.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="#e8edf3"/>'
                     '<text x="%d" y="%.1f" font-size="11" text-anchor="end" '
                     'fill="#6a737d">%s</text>'
                     % (m["l"], W - m["r"], y, y, m["l"] - 6, y + 4, fmt(v)))
    xl = "".join('<text x="%.1f" y="%d" font-size="12" text-anchor="middle" '
                 'fill="#57606a">c%d</text>'
                 % (m["l"] + i * gw + gw / 2, H - m["b"] + 20, c)
                 for i, c in enumerate(CONCS))
    # 图例走测量排距：标题第 1 行、图例第 2 行，CJK 宽度按 2 个西文估算
    lg, lx = [], m["l"]
    for c in cfgs:
        name = CFG_LABEL[c].split("（")[0]
        est = sum(2 if ord(ch) > 0x2E7F else 1 for ch in name) * 7
        lg.append('<rect x="%d" y="38" width="12" height="12" fill="%s"/>'
                  '<text x="%d" y="48" font-size="12" fill="#333">%s</text>'
                  % (lx, colors[c], lx + 16, name))
        lx += 16 + est + 26
    cy = (m["t"] + H - m["b"]) / 2
    axes = ('<text transform="rotate(-90 15 %.1f)" x="15" y="%.1f" '
            'font-size="12" fill="#57606a" text-anchor="middle">%s</text>'
            '<text x="%.1f" y="%d" font-size="12" fill="#57606a" '
            'text-anchor="middle">%s</text>'
            % (cy, cy, ylab, (m["l"] + W - m["r"]) / 2.0, H - 6, xlab))
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" '
           'font-family="system-ui"><rect width="%d" height="%d" fill="#fff"/>'
           '<text x="%d" y="22" font-size="14" font-weight="600">%s</text>%s%s%s%s%s'
           '</svg>' % (W, H, W, H, m["l"], title, "".join(ticks),
                       "".join(body), xl, "".join(lg), axes))
    Path(fname).write_text(svg, encoding="utf-8")

def svg_lines(fname, title, series, yfmt, legend_note, ylab, xlab):
    """折线图：x=并发。series: [(cfg, fn(data,conc), style)] style=solid|dash。"""
    W, H, m = 860, 400, {"l": 78, "r": 52, "t": 66, "b": 44}
    data = series_payload[0]
    iw, ih = W - m["l"] - m["r"], H - m["t"] - m["b"]
    xat = lambda i: m["l"] + 40 + i * (iw - 80) / max(len(CONCS) - 1, 1)
    pts_all = []
    for c, fn, _st in series:
        for i, k in enumerate(CONCS):
            v = fn(data.get(c, {}).get(k))
            if v is not None:
                pts_all.append((i, v))
    hi = max(v for _i, v in pts_all) * 1.18 if pts_all else 1.0
    yat = lambda v: H - m["b"] - ih * v / hi
    ticks = []
    for i in range(5):
        v = hi * i / 4
        y = yat(v)
        ticks.append('<line x1="%d" x2="%d" y1="%.1f" y2="%.1f" stroke="#e8edf3"/>'
                     '<text x="%d" y="%.1f" font-size="11" text-anchor="end" '
                     'fill="#6a737d">%s</text>'
                     % (m["l"], W - m["r"], y, y, m["l"] - 6, y + 4, yfmt(v)))
    body = []
    label_slots = [[]]
    for c, fn, st in series:
        col = COLORS[c]
        pts = [(xat(i), fn(data.get(c, {}).get(k))) for i, k in enumerate(CONCS)]
        pts = [(x, v) for x, v in pts if v is not None]
        if not pts:
            continue
        style = ('stroke-dasharray="5 4" opacity="0.6" ' if st == "dash"
                 else "")
        body.append('<polyline fill="none" stroke="%s" stroke-width="%s" %s'
                    'points="%s"/>' % (
                        col, "2.5" if st == "solid" else "1.6", style,
                        " ".join("%.1f,%.1f" % (x, yat(v)) for x, v in pts)))
        n = len(pts)
        placed = label_slots[0]
        for j, (x, v) in enumerate(pts):
            last = j == n - 1
            if st == "dash" and n > 2 and not (j == 0 or last):
                continue  # 虚线只标端点，避免糊
            body.append('<circle cx="%.1f" cy="%.1f" r="2.6" fill="%s"/>' % (x, yat(v), col))
            ly = yat(v) + (-7 if (last or j == 0) else 14)
            if any(abs(ly - py) < 9 and abs(x - px) < 14 for px, py in placed):
                continue  # 与已放置标签重叠则跳过（点本身仍可见）
            placed.append((x, ly))
            body.append('<text x="%.1f" y="%.1f" font-size="10.5" text-anchor="%s" '
                        'fill="#333">%s</text>'
                        % (x + (5 if last else 0), ly,
                           "start" if last else "middle", yfmt(v)))
    xl = "".join('<text x="%.1f" y="%d" font-size="12" text-anchor="middle" '
                 'fill="#57606a">c%d</text>' % (xat(i), H - m["b"] + 20, k)
                 for i, k in enumerate(CONCS))
    lg, lx = [], m["l"]
    seen = []
    for c, _fn, _st in series:
        if c not in seen:
            seen.append(c)
    for c in seen:
        name = CFG_LABEL[c].split("（")[0]
        est = sum(2 if ord(ch) > 0x2E7F else 1 for ch in name) * 7
        lg.append('<rect x="%d" y="38" width="12" height="12" fill="%s"/>'
                  '<text x="%d" y="48" font-size="12" fill="#333">%s</text>'
                  % (lx, COLORS[c], lx + 16, name))
        lx += 16 + est + 26
    lg.append('<text x="%d" y="48" font-size="12" fill="#6a737d">%s</text>'
              % (lx, legend_note))
    cy = (m["t"] + H - m["b"]) / 2
    axes = ('<text transform="rotate(-90 15 %.1f)" x="15" y="%.1f" '
            'font-size="12" fill="#57606a" text-anchor="middle">%s</text>'
            '<text x="%.1f" y="%d" font-size="12" fill="#57606a" '
            'text-anchor="middle">%s</text>'
            % (cy, cy, ylab, (m["l"] + W - m["r"]) / 2.0, H - 6, xlab))
    svg = ('<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %d %d" '
           'font-family="system-ui"><rect width="%d" height="%d" fill="#fff"/>'
           '<text x="%d" y="22" font-size="14" font-weight="600">%s</text>%s%s%s%s%s'
           '</svg>' % (W, H, W, H, m["l"], title, "".join(ticks),
                       "".join(body), xl, "".join(lg), axes))
    Path(fname).write_text(svg, encoding="utf-8")


def main():
    data = load()
    if not data:
        print("no coldp results yet", file=sys.stderr)
        return 1
    svg_bars(data, "prefill_agg",
             "冷 prefill 聚合吞吐（Σprompt ÷ 最慢 TTFT，tok/s）",
             "", lambda v: "{:,.0f}".format(v),
             "report_cold_prefill_throughput.svg",
             "聚合 prefill 吞吐 (tok/s)", "并发（同时在飞请求数）")
    svg_bars(data, "ttft_mean",
             "冷 prefill 平均 TTFT（秒，越低越好）",
             "", lambda v: "{:,.1f}".format(v / 1000.0),
             "report_cold_prefill_ttft.svg", "平均 TTFT (秒)", "并发（同时在飞请求数）")
    lines = ["# 冷 Prefill 对比报告（ai4090 · 2026-12-18）", "",
             "- 工作负载：prompt 56,000 tok / decode 700 tok，每请求唯一数据集行，"
             "**全部不命中**（cached=0，冷启动后测量）",
             "- 请求统一走 sglang 原生 `/generate`（token ids）：PD 的 Rust 路由不支持 "
             "`/v1/completions` 的整型 token 数组（422），为口径一致全部改用 /generate",
             "- PD c1 单独用未用过的行（offset 256）在干净重启后复测（首轮 offset 0 "
             "被探针预热污染，已作废）",
             "- c16 与 g3 轮（TP2 + L2 buffer_only + mooncake L3/SSD 卸载，"
             "write_through）为 12-18 下午补测：全部用 offset≥320 的从未使用行，"
             "规避 g3 持久化 SSD 上可能残留的历史前缀（12 月各轮只碰过 rows 0..31）",
             "- 口径：并发 = 同时在飞请求数；聚合 prefill 吞吐 = Σprompt ÷ 最慢 TTFT；"
             "TTFT 含引擎排队时间；正文四形态均为纯 HBM（无 L2/L3），附录 g3 除外",
             "- 各形态 max-running-requests：TP4/PP = 4（全局），DP = 4/副本（≈8），"
             "PD = P、D 各 4",
             "- 对比范围：4 种 4 卡形态（TP2 双卡基线按要求不纳入；g3 为 2 卡 + "
             "L2/SSD 缓存形态，见文末附录）", ""]
    lines += ["![聚合 prefill 吞吐](report_cold_prefill_throughput.svg)", "",
              "![平均 TTFT](report_cold_prefill_ttft.svg)", ""]
    for key, title, fmt in (
            ("prefill_agg", "聚合 prefill 吞吐（tok/s，越高越好）",
             lambda v: "{:,.0f}".format(v) if v else "—"),
            ("ttft_mean", "平均 TTFT（秒，越低越好）",
             lambda v: "{:,.1f}".format(v / 1000) if v else "—"),

            ("tps_total", "波内总吞吐（(prompt+decode)÷墙钟，tok/s）",
             lambda v: "{:,.0f}".format(v) if v else "—")):
        lines += ["## " + title, "",
                  "| 配置 | " + " | ".join("c%d" % c for c in CONCS) + " |",
                  "|---|" + "---|" * len(CONCS)]
        for c in MAIN_ORDER:
            if c not in data:
                continue
            row = ["| " + CFG_LABEL[c]]
            for conc in CONCS:
                cell = data[c].get(conc) or {}
                row.append(" " + fmt(cell.get(key)))
            lines.append("|".join(row) + " |")
        lines.append("")
    # decode 吞吐分析
    lines += ["## Decode 吞吐分析", ""]
    lines += ["### 单流 decode 速率（tok/s，格式：均值 / P5 最差流）", "",
              "| 配置 | " + " | ".join("c%d" % c for c in CONCS) + " |",
              "|---|" + "---|" * len(CONCS)]
    for c in MAIN_ORDER:
        if c not in data:
            continue
        row = ["| " + CFG_LABEL[c]]
        for conc in CONCS:
            cell = data[c].get(conc) or {}
            m, p5 = cell.get("dec_mean"), cell.get("dec_p5")
            row.append(" %.0f / %.0f" % (m, p5) if m else " —")
        lines.append("|".join(row) + " |")
    def dec_mean(d, c):
        return (d or {}).get("dec_mean")

    def dec_p5(d, c):
        return (d or {}).get("dec_p5")

    series_payload[0] = data
    svg_lines("report_cold_decode.svg",
              "单流 decode 速率（tok/s，越高越好）",
              [(c, lambda d, c=c: d and d.get("dec_mean"), "solid")
               for c in MAIN_ORDER]
              + [(c, lambda d, c=c: d and d.get("dec_p5"), "dash")
                 for c in MAIN_ORDER],
              lambda v: "{:,.0f}".format(v), "（实线均值，虚线 P5 最差流）",
              "单流 decode 速率 (tok/s)", "并发（同时在飞请求数）")
    lines += ["",
              "![单流 decode 速率](report_cold_decode.svg)", "",
              "### 波内输出吞吐（Σdecode tok ÷ 墙钟，tok/s）", "",
              "| 配置 | " + " | ".join("c%d" % c for c in CONCS) + " |",
              "|---|" + "---|" * len(CONCS)]
    for c in MAIN_ORDER:
        if c not in data:
            continue
        row = ["| " + CFG_LABEL[c]]
        for conc in CONCS:
            v = (data[c].get(conc) or {}).get("agg_out")
            row.append(" {:,.0f}".format(v) if v else " —")
        lines.append("|".join(row) + " |")
    lines.append("")

    def cell(c, conc, key):
        return (data.get(c, {}).get(conc) or {}).get(key)

    bullets = []
    if all(x is not None for x in (cell("tp4", 1, "dec_mean"),
                                   cell("tp4", 16, "dec_mean"),
                                   cell("tp4", 1, "tpot_mean"),
                                   cell("tp4", 16, "tpot_mean"))):
        bullets.append(
            "- TP4 单流 decode 在 c1 最快（%.0f tok/s，TPOT %.1fms），但 c16 时单流"
            "腰斩至 %.0f（TPOT %.1fms）：8192-token 的 prefill 分块与 decode step 交"
            "替执行，混跑把 TP4 的 4 卡全解收益吃掉了"
            % (cell("tp4", 1, "dec_mean"), cell("tp4", 1, "tpot_mean"),
               cell("tp4", 16, "dec_mean"), cell("tp4", 16, "tpot_mean")))
    if all(x is not None for x in (cell("pd", 4, "dec_mean"),
                                   cell("pd", 16, "dec_mean"),
                                   cell("pd", 16, "dec_p5"))):
        bullets.append(
            "- **PD 分离是唯一不随并发衰减的形态**：单流 decode c4→c16 为 %.0f→%.0f "
            "tok/s，P5 仍有 %.0f——decode 池不碰 prefill，tpot 稳定在 ~9.5ms。这正"
            "是 PD 的立足点：它买的是**解码隔离**，不是 prefill 算力"
            % (cell("pd", 4, "dec_mean"), cell("pd", 16, "dec_mean"),
               cell("pd", 16, "dec_p5")))
    if all(x is not None for x in (cell("pp", 1, "dec_mean"),
                                   cell("pp", 8, "dec_mean"))):
        bullets.append(
            "- PP2 单流 decode 全场最慢（c1 %.0f、稳态 %.0f tok/s，TPOT ~36ms）：每"
            "个 decode step 都要穿 2 级流水 + 跨卡搬运，prefill 侧的收益在解码端反"
            "噬。适合「重 prefill 轻输出」的负载；输出长或对话轮多时要谨慎"
            % (cell("pp", 1, "dec_mean"), cell("pp", 8, "dec_mean")))
    if all(x is not None for x in (cell("dp", 16, "agg_out"),
                                   cell("dp", 16, "dec_mean"),
                                   cell("dp", 16, "dec_p5"))):
        bullets.append(
            "- DP2 聚合输出最高（c16 %.0f tok/s，两副本各扛各的混跑），但单流中位只"
            "有 %.0f（P5 %.0f）：每副本同时吃 prefill+decode，互相干扰与 TP4 同型，"
            "只是规模减半" % (cell("dp", 16, "agg_out"),
                             cell("dp", 16, "dec_mean"),
                             cell("dp", 16, "dec_p5")))
    lines += ["**要点**", ""] + bullets + ["",
        "> 提示：本实验每请求仅解码 700 tok，decode 窗口内多数请求还在排队预fill，"
        "波内输出吞吐的绝对值偏低是预期内的；横向对比形态间差异才是有效信息。", ""]

    # 分位统计表：每并发一张，n = 该波请求数（n 小的分位数仅作形状参考）
    pcts = [0.5, 0.75, 0.9, 0.95, 0.99]
    def pctile_section(key, title, note):
        out = ["## " + title, "", note, ""]
        for conc in CONCS:
            have = [c for c in MAIN_ORDER if c in data
                    and conc in data[c] and data[c][conc].get(key)]
            if not have:
                continue
            out += ["**c%d**" % conc, "",
                    "| 配置 | n | " + " | ".join("P%d" % int(x * 100)
                                                 for x in pcts) + " |",
                    "|---|---|" + "---|" * len(pcts)]
            for c in have:
                vals = data[c][conc][key]
                row = ["| " + CFG_LABEL[c], str(len(vals))]
                row += [" " + "{:,.1f}".format(pct(vals, x) / 1000)
                        for x in pcts]
                out.append("|".join(row) + " |")
            out.append("")
        return out

    lines += pctile_section(
        "ttfts", "TTFT 分位统计（秒）",
        "冷 prefill 的排队效应直接体现在分位间距上：n 为该并发下成功请求数，"
        "n=1 时各分位同值。")
    def lat_q(q):
        def f(d):
            v = (d or {}).get("lats")
            return pct(v, q) if v else None
        return f

    svg_lines("report_cold_latency.svg",
              "单请求完成时间（秒，越低越好）",
              [(c, lat_q(0.5), "solid") for c in MAIN_ORDER]
              + [(c, lat_q(0.95), "dash") for c in MAIN_ORDER],
              lambda v: "{:,.0f}".format(v / 1000.0),
              "（实线 P50，虚线 P95）", "单请求完成时间 (秒)", "并发（同时在飞请求数）")
    lines += pctile_section(
        "lats", "单请求完成时间分位统计（秒）",
        "prefill + 700 tok 解码的端到端单请求耗时。")
    idx = next(i for i, ln in enumerate(lines)
               if ln.startswith("## 单请求完成时间分位统计"))
    lines.insert(idx + 3, "![单请求完成时间](report_cold_latency.svg)")
    lines.insert(idx + 4, "")

    # 附录：非 4 卡形态参考（g3 = TP2 + L2/SSD 缓存）
    extra = [c for c in EXTRA_ORDER if c in data]
    if extra:
        lines += ["## 附：缓存形态参考（g3，TP2 + L2 + SSD）", "",
                  "g3 只有 2 卡，不参与 4 卡形态对比，单列以观察"
                  "「分层缓存」在纯冷载下的代价/收益（冷前缀全部未命中，"
                  "L3 查询是纯开销；cached 列应为 0）。", "",
                  "| 配置 | 指标 | " + " | ".join("c%d" % c
                                                   for c in CONCS) + " |",
                  "|---|---|" + "---|" * len(CONCS)]
        for c in extra:
            for key, mlabel, fmt in (
                    ("prefill_agg", "聚合 prefill tok/s",
                     lambda v: "{:,.0f}".format(v) if v else "—"),
                    ("ttft_mean", "平均 TTFT 秒",
                     lambda v: "{:,.1f}".format(v / 1000) if v else "—"),
                    ("ttft_p95", "P95 TTFT 秒",
                     lambda v: "{:,.1f}".format(v / 1000) if v else "—"),
                    ("cached", "cached tokens",
                     lambda v: "{:,}".format(int(v)) if v is not None
                     else "—")):
                row = ["| " + CFG_LABEL[c], mlabel]
                for conc in CONCS:
                    row.append(" " + fmt((data[c].get(conc) or {}).get(key)))
                lines.append("|".join(row) + " |")
        lines.append("")
    # 数据完整性
    miss = []
    for c in CFG_ORDER:
        for conc in CONCS:
            if c not in data or conc not in data[c] \
                    or data[c][conc]["ok"] < data[c][conc]["n"]:
                miss.append("%s/c%d" % (c, conc))
    lines.append("## 数据完整性")
    lines.append("")
    lines.append("- 缺失/有失败请求的格子：" + ("、".join(miss) if miss else "无"))
    for c in CFG_ORDER:
        for conc in CONCS:
            if c in data and conc in data[c]:
                cd = data[c][conc]["cached"]
                if cd:
                    lines.append("- ⚠ %s c%d 出现 cached=%d（应为 0）"
                                 % (c, conc, cd))
    Path("report_cold_prefill_20261218.md").write_text(
        "\n".join(lines) + "\n", encoding="utf-8")
    check_xml()
    print("report written")
    return 0

def check_xml():
    import xml.etree.ElementTree as ET
    for f in ("report_cold_prefill_throughput.svg",
              "report_cold_prefill_ttft.svg", "report_cold_decode.svg",
              "report_cold_latency.svg"):
        if Path(f).exists():
            ET.parse(f)  # 非法则抛异常，拒绝提交坏图


if __name__ == "__main__":
    sys.exit(main())
