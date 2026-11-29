#!/usr/bin/env python3
"""Generate the tokpress/kvpress training deck pages as SVG (960x540)."""

from pathlib import Path

W, H = 960, 540
M = 64
FONT = "PingFang SC, Helvetica Neue, Arial, sans-serif"
MONO = "SFMono-Regular, Menlo, monospace"

INK = "#16202C"
MUTED = "#6B7A8A"
FAINT = "#8A97A6"
ACCENT = "#0E7C7B"
ACCENT_SOFT = "#E3F1F0"
AMBER = "#C9772F"
CARD = "#FFFFFF"
LINE = "#E1E6EC"
BG = "#F6F7F9"
DARK = "#0F1E33"
DARK_SOFT = "#22364C"

TOTAL = 14
OUT = Path(__file__).resolve().parent / "pages"


def esc(s):
    return s.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def cw(ch, size):
    o = ord(ch)
    if ch == " ":
        return 0.30 * size
    if o > 0x2E80 or ch in "，。、；：！？（）【】「」%·—…":
        return 1.0 * size
    if ch in "iljtfrI.,:;|!`'()/":
        return 0.33 * size
    if ch in "mwMW@":
        return 0.86 * size
    return 0.58 * size


def tw(s, size):
    return sum(cw(c, size) for c in s)


CLOSING = "，。、；：！？）】」…%"


def _tokens(s):
    """Split into latin words (unbreakable) and CJK single characters."""
    toks, i = [], 0
    while i < len(s):
        ch = s[i]
        if ch == " ":
            toks.append(" ")
            i += 1
            continue
        if ord(ch) > 0x2E80 or ch in "，。、；：！？（）【】「」":
            toks.append(ch)
            i += 1
            continue
        j = i
        while j < len(s) and s[j] != " " and ord(s[j]) <= 0x2E80:
            j += 1
        toks.append(s[i:j])
        i = j
    return toks


def wrap(s, maxw, size):
    lines, cur = [], ""
    for tok in _tokens(s):
        if tok == " ":
            cur += " "
            continue
        if tw(cur + tok, size) <= maxw:
            cur += tok
            continue
        stripped = cur.rstrip()
        if tok in CLOSING:
            # hanging punctuation: never start a line with it
            if stripped:
                lines.append(stripped + tok)
                cur = ""
            elif lines:
                lines[-1] += tok
            else:
                cur = tok
            continue
        if stripped:
            lines.append(stripped)
        cur = tok
    if cur.strip():
        lines.append(cur.rstrip())
    return lines


def text(x, y, s, size=14, fill=INK, weight=400, anchor="start",
         family=FONT, ls=None, opacity=None):
    attrs = [
        f'x="{x:.2f}"', f'y="{y:.2f}"', f'font-family="{family}"',
        f'font-size="{size}"', f'fill="{fill}"',
    ]
    if weight != 400:
        attrs.append(f'font-weight="{weight}"')
    if anchor != "start":
        attrs.append(f'text-anchor="{anchor}"')
    # letter-spacing is unsupported by the Slide renderer; never emit it.
    if opacity is not None:
        attrs.append(f'opacity="{opacity}"')
    if family == MONO:
        # Keep alignment/indentation: consecutive spaces collapse in SVG.
        s = s.replace(" ", "\u00a0")
    return f"<text {' '.join(attrs)}>{esc(s)}</text>"


def para(x, y, s, maxw, size=14, fill=INK, lh=None, weight=400, family=FONT):
    lh = lh or size * 1.55
    out = []
    for i, line in enumerate(wrap(s, maxw, size)):
        out.append(text(x, y + i * lh, line, size, fill, weight, family=family))
    return "\n".join(out)


def rect(x, y, w, h, fill=CARD, stroke=LINE, rx=12, sw=1, opacity=None):
    op = f' opacity="{opacity}"' if opacity is not None else ""
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{rx}" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="{sw}"{op}/>')


def rule(x1, y, x2, color=LINE, sw=1, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x1}" y1="{y}" x2="{x2}" y2="{y}" '
            f'stroke="{color}" stroke-width="{sw}"{d}/>')


def vline(x, y1, y2, color=LINE, sw=1, dash=None):
    d = f' stroke-dasharray="{dash}"' if dash else ""
    return (f'<line x1="{x}" y1="{y1}" x2="{x}" y2="{y2}" '
            f'stroke="{color}" stroke-width="{sw}"{d}/>')


def arrow(x1, y, x2, color=ACCENT, sw=1.6):
    head = 6
    return "\n".join([
        rule(x1, y, x2 - head, color, sw),
        (f'<path d="M{x2 - head:.1f},{y - 5:.1f} L{x2:.1f},{y:.1f} '
         f'L{x2 - head:.1f},{y + 5:.1f} Z" fill="{color}"/>'),
    ])


def badge(cx, cy, s, r=11, fill=ACCENT_SOFT, color=ACCENT, size=11):
    return "\n".join([
        f'<circle cx="{cx}" cy="{cy}" r="{r}" fill="{fill}"/>',
        text(cx, cy + size * 0.36, s, size, color, 600, "middle", family=MONO),
    ])


def pill(x, y, w, h, label, size=12, color="#A9BCCD", stroke="#2A3F56"):
    return "\n".join([
        f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="{h / 2}" '
        f'fill="none" stroke="{stroke}" stroke-width="1"/>',
        text(x + w / 2, y + h / 2 + size * 0.36, label, size, color, 400, "middle"),
    ])


def head(page, eyebrow, title, dek=None, dark=False):
    ink = "#FFFFFF" if dark else INK
    sub = "#8FA3B8" if dark else MUTED
    acc = "#28B6AE" if dark else ACCENT
    parts = [
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="{DARK if dark else BG}"/>',
        text(M, 58, eyebrow, 10.5, acc, 600, ls=1.8),
        text(M, 92, title, 29, ink, 600),
    ]
    if dek:
        parts.append(text(M, 118, dek, 13, sub, 400))
    return "\n".join(parts)


def foot(page, dark=False):
    color = "#5D7186" if dark else "#A7B2BF"
    return "\n".join([
        rule(M, 496, W - M, "#243A52" if dark else "#E4E8ED"),
        text(M, 516, "tokpress · kvpress — deterministic token-id runner", 9.5, color),
        text(W - M, 516, f"{page:02d} / {TOTAL}", 9.5, color, 500, "end"),
    ])


def svg(page, body, eyebrow, title, dek=None, dark=False):
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}">',
        head(page, eyebrow, title, dek, dark),
        body,
        foot(page, dark),
        "</svg>",
    ])


# ---------------------------------------------------------------- page 1
def p1():
    parts = [
        f'<rect x="0" y="0" width="{W}" height="{H}" fill="{DARK}"/>',
        text(M, 56, "TOOL TRAINING · SGLANG / VLLM", 10.5, "#28B6AE", 600, ls=2.2),
        f'<rect x="{M}" y="72" width="52" height="3" fill="#28B6AE"/>',
        text(M, 244, "tokpress", 88, "#FFFFFF", 600),
        text(M, 292, "确定性 Token-ID 发送器 + 原始回执归档", 22, "#CBD5E1", 400),
        text(M, 322, "发送与引擎解耦 · 原文透传 · 可复现口径", 13, "#8FA3B8", 400),
        pill(M, 352, 168, 34, "固定 prompt token 数"),
        pill(M + 180, 352, 204, 34, "原文透传 · 引擎无关"),
        pill(M + 396, 352, 118, 34, "发送并发 128"),
        text(M, 452, "tokpress send", 13, "#FFFFFF", 500, family=MONO),
        text(M + 118, 452, "·", 13, "#4E6580", 400),
        text(M + 136, 452, "kvpress run", 13, "#FFFFFF", 500, family=MONO),
        text(W - M, 452, "v0.1.0", 12, "#8FA3B8", 400, "end"),
    ]
    # hero: three cache slabs with an upward promotion spine
    slabs = [
        ("HBM", "device · 纳秒级", 170),
        ("Host", "L2 · CPU 内存", 252),
        ("L3", "storage · 远端池", 334),
    ]
    for name, sub, y in slabs:
        parts.append(rect(600, y, 256, 48, "#152A42", "#2A4360", 8, 1))
        parts.append(text(614, y + 21, name, 13, "#E6EEF6", 600, family=MONO))
        parts.append(text(614, y + 37, sub, 10, "#7E93A9"))
        for i in range(9):
            parts.append(
                f'<circle cx="{782 + i * 8}" cy="{y + 24}" r="2.6" '
                f'fill="{"#28B6AE" if name == "HBM" else "#3E5A78"}"/>'
            )
    parts.append(
        (f'<path d="M880,388 L880,206" stroke="#28B6AE" stroke-width="1.4" '
         f'stroke-dasharray="5 5" fill="none"/>')
    )
    parts.append('<path d="M880,196 L875,208 L885,208 Z" fill="#28B6AE"/>')
    parts.append(text(880, 414, "命中回填 / promote", 10, "#5E7C96", 400, "middle"))
    parts.append(text(600, 150, "同一段 prefix 在三级缓存间迁移", 10.5, "#6F8499"))
    return "\n".join([
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{W}" height="{H}" '
        f'viewBox="0 0 {W} {H}">',
        "\n".join(parts),
        foot(1, dark=True),
        "</svg>",
    ])


# ---------------------------------------------------------------- page 2
def p2():
    cards = [
        ("01", "长度不可控",
         "文本 prompt 会被 tokenizer 与模板加工，长度难以锁死，A/B 两次运行对不上。"),
        ("02", "命中不可见",
         "只测总延迟，判断不出这次命中在 HBM、Host 还是 L3，优化无从下手。"),
        ("03", "口径不统一",
         "不同工具对 TTFT、cache 命中与并发的定义不同，结果无法横向比较。"),
    ]
    parts = []
    for i, (no, t, body) in enumerate(cards):
        x = M + i * 272
        parts.append(rect(x, 150, 256, 158))
        parts.append(text(x + 24, 180, no, 10.5, ACCENT, 600, family=MONO))
        parts.append(text(x + 24, 212, t, 16, INK, 600))
        parts.append(para(x + 24, 240, body, 208, 12.5, MUTED, lh=21))
    parts.append(rect(M, 372, 832, 66, CARD, LINE, 10))
    parts.append(f'<rect x="{M}" y="372" width="4" height="66" rx="2" fill="{ACCENT}"/>')
    parts.append(text(M + 28, 405, "做法：只发 token id，读服务端自报的命中明细，统一 TTFT 口径。",
                      14.5, INK, 500))
    parts.append(text(M + 28, 425, "长度、命中、延迟三件事都变成可逐条核对的数字。", 11.5, MUTED))
    return svg(2, "\n".join(parts), "WHY",
               "为什么要做一把专用的尺子",
               "普通压测工具给不出「可比性」与「命中层级」")


def p3():
    cols = [
        (M, "输入确定性", "INPUT", [
            ("统一数据集",
             "所有运行读同一份 .ids，内容由哈希锁定。"),
            ("规范化输入长度",
             "每个请求取满 prompt_tokens 个 id，服务端回读 usage 校验。"),
            ("请求集固定",
             "num_requests 个请求全部在途；行号 offset+i 顺序取用，绝不循环。"),
        ]),
        (496, "输出确定性", "OUTPUT", [
            ("decode 长度固定",
             "max_tokens + ignore_eos，输出 token 数恒等于设定值。"),
            ("贪心解码",
             "temperature=0、top_p=1，argmax 采样，无随机性。"),
            ("服务端关闭预测解码",
             "spec decode 每步产出 token 数不定，需在部署侧关闭。"),
        ]),
    ]
    parts = []
    for x, title, tag, items in cols:
        parts.append(rect(x, 146, 400, 250))
        parts.append(f'<rect x="{x}" y="146" width="400" height="3" rx="1.5" '
                     f'fill="{ACCENT}"/>')
        parts.append(text(x + 24, 188, title, 17, INK, 600))
        parts.append(text(x + 376, 188, tag, 10, FAINT, 600, "end", family=MONO))
        for j, (t, d) in enumerate(items):
            y = 228 + j * 56
            parts.append(f'<circle cx="{x + 31}" cy="{y - 4}" r="3" fill="{ACCENT}"/>')
            parts.append(text(x + 46, y, t, 13.5, INK, 600))
            parts.append(para(x + 46, y + 20, d, 328, 11, MUTED, lh=16))
    parts.append(rect(M, 416, 832, 58, CARD, LINE, 10))
    parts.append(text(M + 22, 450, "其他手段", 12.5, ACCENT, 600))
    parts.append(vline(174, 430, 460, LINE))
    extras = [
        ("固定种子 + 哈希", "PCG64 生成 · sha256 校验"),
        ("行不循环", "首 token 全局唯一"),
        ("失败不重试", "避免 cache 状态漂移"),
        ("参数全显式", "未知键直接退出"),
    ]
    for i, (t, d) in enumerate(extras):
        x = 198 + i * 176
        parts.append(text(x, 442, t, 11.5, INK, 600))
        parts.append(text(x, 460, d, 10, MUTED))
    return svg(3, "\n".join(parts), "DESIGN PRINCIPLE",
               "设计原则只有一个：确定性",
               "输入与输出都可复现，差异才可归因于 cache")


def p4():
    parts = []
    # wrapper layer
    parts.append(rect(M, 146, 832, 120, "#FBFCFD", LINE, 10))
    parts.append(text(M + 22, 172, "KVPRESS · 引擎探针层（唯一懂引擎）", 10.5, ACCENT, 600, ls=1.2))
    wrap = ["detect", "adaptor", "telemetry", "analysis", "control"]
    for i, name in enumerate(wrap):
        x = M + 22 + i * 152
        parts.append(rect(x, 190, 138, 56, CARD, LINE, 8))
        parts.append(text(x + 69, 214, name, 11.5, INK, 600, "middle", family=MONO))
        parts.append(text(x + 69, 232, "kvpress", 8.5, FAINT, 400, "middle"))
    # core layer
    parts.append(rect(M, 300, 832, 120, CARD, ACCENT, 10, 1.4))
    parts.append(text(M + 22, 326, "TOKPRESS · 发送器（零引擎知识）", 10.5, ACCENT, 600, ls=1.2))
    core = ["dataset", "send", "精确校验", "计时", "原始回执"]
    for i, name in enumerate(core):
        x = M + 22 + i * 152
        parts.append(rect(x, 344, 138, 56, "#F7FBFA", ACCENT_SOFT, 8))
        parts.append(text(x + 69, 368, name, 11.5, INK, 600, "middle", family=MONO))
        parts.append(text(x + 69, 386, "tokpress", 8.5, FAINT, 400, "middle"))
    # arrows / notes
    parts.append(arrow(M + 416, 286, M + 416 + 0.1, ACCENT))
    parts.append(vline(M + 416, 270, 300, ACCENT, 1.4))
    parts.append(text(M + 430, 288, "subprocess + 结果文件", 10, ACCENT, 500))
    parts.append(para(M, 438, "依赖只向下：kvpress 读 tokspress 的结果、调它的 CLI；tokpress 不 import kvpress，也不知道 SGLang/vLLM 的名字。", 500, 11, MUTED, lh=17))
    parts.append(rect(600, 430, 296, 38, "#FFFFFF", LINE, 8))
    parts.append(text(616, 454, "单独拷走 tokpress 依然完整可用", 10, INK, 500))
    return svg(4, "\n".join(parts), "ARCHITECTURE",
               "两层：发送器不知道引擎，探针层不知道 payload",
               "tokpress 只管发得准、存得全；kvpress 只管引擎侧的探测与分析")


def p5():
    parts = [
        rect(64, 150, 150, 42, CARD, ACCENT_SOFT, 8),
        text(139, 176, "tokpress", 12.5, INK, 600, "middle", family=MONO),
        rect(376, 150, 150, 42, CARD, LINE, 8),
        text(451, 176, "kvpress", 12.5, INK, 600, "middle", family=MONO),
        vline(139, 192, 214, "#C3CFDA", 1.2),
        rule(106, 214, 279, "#C3CFDA", 1.2),
        vline(106, 214, 236, "#C3CFDA", 1.2),
        vline(279, 214, 236, "#C3CFDA", 1.2),
        vline(451, 192, 236, "#C3CFDA", 1.2),
        rect(64, 236, 128, 40, CARD, LINE, 8),
        text(128, 261, "send", 11.5, INK, 600, "middle", family=MONO),
        rect(206, 236, 146, 40, CARD, LINE, 8),
        text(279, 261, "dataset", 11.5, INK, 600, "middle", family=MONO),
        rect(376, 236, 150, 40, CARD, LINE, 8),
        text(451, 261, "detect", 11.5, INK, 600, "middle", family=MONO),
        text(128, 296, "发请求 + 归档", 9.5, MUTED, 400, "middle"),
        text(279, 296, "make / show / convert", 9.5, MUTED, 400, "middle"),
        text(451, 296, "探引擎 + 能力", 9.5, MUTED, 400, "middle"),
        text(M, 336, "正常路径只有一条：", 12, INK, 500),
        text(M, 360, "kvpress run --config exp.toml", 11, ACCENT, 500, family=MONO),
        text(M, 384, "它自己探测引擎，不需要 --engine。", 10.5, MUTED),
        text(M, 406, "tokpress send 可单独使用；kvpress 不能绕过它发请求。", 10.5, MUTED),
    ]
    parts.append(rect(440, 320, 456, 128, CARD, LINE, 10))
    parts.append(text(464, 344, "run / analyze / control", 11.5, INK, 600))
    rows = [
        ("run", "探测 → 发送 → 采集 → 报告"),
        ("analyze", "只读结果文件，重算层级"),
        ("control", "显式子命令 · 审计留痕"),
    ]
    for i, (a, b) in enumerate(rows):
        y = 370 + i * 20
        parts.append(text(464, y, a, 10, ACCENT, 500, family=MONO))
        parts.append(text(560, y, b, 10, MUTED))
    return svg(5, "\n".join(parts), "CLI",
               "两个可执行：发送器与探针层解耦",
               "tokpress 可独立使用；kvpress 默认自动探测引擎")


def p6():
    parts = []
    rows_y = [150, 182, 228, 260, 292, 324]
    heights = [26, 40, 26, 26, 26, 26]
    labels = ["row 0", "row 1", "row 2", "row 3", "row 4", "row 5"]
    for i, (y, h, lab) in enumerate(zip(rows_y, heights, labels)):
        hi = i == 1
        parts.append(rect(96, y, 388, h, CARD if not hi else "#F4FBFA",
                          ACCENT if hi else LINE, 4, 1.6 if hi else 1))
        parts.append(text(88, y + h / 2 + 3.5, lab, 9.5, MUTED, 500, "end", family=MONO))
        if hi:
            cells = ["id 0", "id 1", "id 2", "…", "id 8191"]
            cw_ = [56, 56, 56, 40, 76]
            cx = 100
            for c, w in zip(cells, cw_):
                parts.append(text(cx + w / 2, y + h / 2 + 3.5, c, 9.5, ACCENT, 500, "middle", family=MONO))
                cx += w
                if c != "id 8191":
                    parts.append(vline(cx - 6, y + 8, y + h - 8, "#CDE6E3"))
        else:
            for k in range(12):
                parts.append(vline(110 + k * 30, y + 8, y + h - 8, "#EDF1F5"))
    parts.append(vline(492, 150, 350, "#CFDCE6", 1, "4 4"))
    parts.append(text(500, 158, "row_count", 9.5, MUTED, 500, family=MONO))
    parts.append(text(500, 174, "= 128", 9.5, MUTED, 500, family=MONO))
    parts.append(text(120, 384, "⋮ 共 128 行，行优先排列", 10, FAINT))
    parts.append(text(96, 414, "每行 1,000,000 个 id × 4 B = 4 MB；载荷 ≈ 512 MB", 11, MUTED))
    parts.append(text(96, 436, "行优先 · 小端 uint32 · mmap 只读访问", 11, MUTED))

    # metadata card
    parts.append(rect(560, 150, 336, 236, CARD, LINE, 10))
    parts.append(text(580, 176, "元数据（内嵌文件尾部）", 13, INK, 600))
    parts.append(text(580, 194, "format: tokpress.ids/1", 10, FAINT, 400, family=MONO))
    fields = [
        ("dtype / endian", "uint32 / little"),
        ("row_count / row_len", "128 / 1000000"),
        ("dataset_sha256", "de9aa41a…"),
        ("first_token_ids", "[148511, 148109, …]"),
        ("tokenizer.name", "Qwen/Qwen3-14B"),
        ("tokenizer.class", "Qwen2Tokenizer"),
        ("seed", "1234"),
    ]
    for i, (k, v) in enumerate(fields):
        y = 220 + i * 22
        parts.append(text(580, y, k, 9.5, MUTED, 500, family=MONO))
        parts.append(text(724, y, v, 9.5, INK, 500, family=MONO))
    parts.append(text(580, 372, "[payload][json][len][TOKPRESS]", 9.5, ACCENT, 500, family=MONO))
    parts.append(para(560, 408, "首 token 列表用来确认「行间不共享 prefix」；哈希用来确认跨机一致。",
                      336, 10.5, MUTED, lh=16))

    parts.append(rect(M, 444, 832, 40, "#FFFFFF", LINE, 8))
    parts.append(text(M + 20, 469,
                      "哈希与文件名不含元数据；prompt_tokens = 8192 即取每行前 8192 个 id，请求 i 只用 row offset+i。",
                      11.5, INK, 500))
    return svg(6, "\n".join(parts), "DATA",
               "数据集长什么样：单一 .ids 文件",
               "载荷 + 内嵌元数据；dataset_sha256 只覆盖载荷")


def p7():
    cards = [
        ("01", "固定种子", "PCG64 + seed 决定全部 id，同版本 numpy 下逐字节复现。"),
        ("02", "首 token 唯一", "每行首 token 互不相同，跨行请求不会共享前缀。"),
        ("03", "行不循环", "请求 i 只用 row i；行数决定上限，不会悄悄复用。"),
        ("04", "mmap 只读", "512 MB 用 memmap 读取，不整块载入常驻内存。"),
        ("05", "tokenizer 绑定", "id 只在生成它的词表里成立，换模型必须重建。"),
        ("06", "内容寻址", "文件名含 sha256 尾 8 位；dataset_sha256 + ids_sha256 让漂移可见。"),
    ]
    parts = []
    for i, (no, t, body) in enumerate(cards):
        x = M + (i % 3) * 284
        y = 146 + (i // 3) * 146
        parts.append(rect(x, y, 264, 128))
        parts.append(text(x + 22, y + 30, no, 10, ACCENT, 600, family=MONO))
        parts.append(text(x + 46, y + 30, t, 14.5, INK, 600))
        parts.append(para(x + 22, y + 58, body, 220, 11.5, MUTED, lh=18))
    return svg(7, "\n".join(parts), "DESIGN RATIONALE",
               "这些设计各自解决什么问题",
               "每条约束都对应一种真实会出错的场景")


def p8():
    steps = [
        ("校验 dataset", "读内嵌元数据，核对 dataset_sha256"),
        ("选行", "row = dataset_offset + i，首 token 必须唯一"),
        ("截取 id", "每行前 prompt_tokens 个 id"),
        ("编码并发送", "只有 prompt 数组 + max_tokens"),
        ("流式读取", "首个非空内容块即 TTFT"),
        ("判定样本", "token 精确性 / 命中层级 / 失败原因"),
    ]
    parts = [vline(76, 160, 400, "#DCE4EC", 1)]
    for i, (t, d) in enumerate(steps):
        y = 168 + i * 46
        parts.append(badge(76, y, str(i + 1), 11, CARD, ACCENT, 10.5))
        parts.append(f'<circle cx="76" cy="{y}" r="11" fill="none" stroke="{ACCENT}" stroke-width="1"/>')
        parts.append(text(102, y - 3, t, 13.5, INK, 600))
        parts.append(text(102, y + 15, d, 10.5, MUTED))
    # right code panel
    parts.append(rect(500, 150, 396, 246, "#0F1E33", "#0F1E33", 10))
    parts.append(text(524, 178, "请求体", 10, "#5E7C96", 600, ls=1.2))
    code = [
        ("POST /v1/completions", "#4FD1C5"),
        ('{ "prompt": [148511, 1203, ...],', "#D6E4F0"),
        ('  "max_tokens": 1,', "#D6E4F0"),
        ('  "stream": true,', "#D6E4F0"),
        ('  "stream_options": {"include_usage": true},', "#D6E4F0"),
        ('  "return_cached_tokens_details": true }', "#D6E4F0"),
    ]
    for i, (line, color) in enumerate(code):
        parts.append(text(524, 208 + i * 19, line, 10, color, 400, family=MONO))
    parts.append(rule(524, 332, 872, "#27405C"))
    parts.append(text(524, 356, "样本字段", 10, "#5E7C96", 600, ls=1.2))
    parts.append(text(524, 378, "ttft_ms · latency_ms · completion_tokens", 9.5, "#8FA9C4", 400, family=MONO))
    parts.append(rect(500, 412, 396, 44, "#FFFFFF", LINE, 8))
    parts.append(text(520, 438, "失败不重试；长度不一致即该样本失败", 10.5, MUTED))
    parts.append(text(524, 400, "return_cached_tokens_details 由 kvpress 注入", 8.5, "#5E7C96", 400))
    return svg(8, "\n".join(parts), "LIFECYCLE",
               "一次 tokpress send 的六个步骤",
               "从哈希校验到样本判定，全程无隐式动作")


def p9():
    parts = []
    axis_y = 190
    parts.append(rule(96, axis_y, 800, "#CFD8E3"))
    for x, lab in ((120, "t0 发出"), (360, "首个内容块"), (720, "流结束")):
        parts.append(vline(x, axis_y - 5, axis_y + 5, "#CFD8E3"))
        parts.append(text(x, axis_y + 22, lab, 10, MUTED, 400, "middle"))
    # TTFT bracket above
    parts.append(rule(120, 160, 360, ACCENT, 1.4))
    parts.append(vline(120, 160, 168, ACCENT, 1.4))
    parts.append(vline(360, 160, 168, ACCENT, 1.4))
    parts.append(text(240, 148, "TTFT", 11, ACCENT, 600, "middle", family=MONO))
    # latency bracket below
    parts.append(rule(120, 262, 720, "#9DB4C4", 1.4))
    parts.append(vline(120, 254, 262, "#9DB4C4", 1.4))
    parts.append(vline(720, 254, 262, "#9DB4C4", 1.4))
    parts.append(text(420, 282, "latency（含全部输出 token）", 10.5, MUTED, 400, "middle"))
    # bars
    parts.append(f'<rect x="120" y="172" width="240" height="6" rx="3" fill="{ACCENT}" opacity="0.85"/>')
    parts.append(f'<rect x="120" y="232" width="600" height="6" rx="3" fill="#C9DEE3"/>')

    # left card
    parts.append(rect(M, 296, 392, 140, CARD, LINE, 10))
    parts.append(text(M + 24, 324, "token 精确性", 14, INK, 600))
    parts.append(text(M + 24, 350, "每次响应回读 usage.prompt_tokens，", 11.5, MUTED))
    parts.append(text(M + 24, 368, "与配置不一致即判失败，退出码 1。", 11.5, MUTED))
    parts.append(text(M + 24, 410, "10240 / 10240  ✓", 11, ACCENT, 600, family=MONO))
    # right card: tier table
    parts.append(rect(480, 296, 416, 140, CARD, LINE, 10))
    parts.append(text(504, 322, "命中层级判定", 14, INK, 600))
    tiers = [("device", "HBM"), ("host", "CPU 内存"), ("storage", "L3 · Mooncake 等")]
    for i, (k, v) in enumerate(tiers):
        y = 348 + i * 19
        parts.append(text(504, y, k, 9.5, ACCENT, 500, family=MONO))
        parts.append(text(584, y, v, 9.5, MUTED))
    parts.append(text(504, 405, "miss：cached < max(16, 2% × prompt_tokens)", 9.5, FAINT, 400, family=MONO))
    parts.append(text(504, 423, "三层只有 SGLang 能报；vLLM 只给总数", 9.5, FAINT))
    return svg(9, "\n".join(parts), "MEASUREMENT",
               "怎么算、怎么判：TTFT 与命中口径",
               "每个数字都能追到一次响应里的原始字段")


def p10():
    cards = [
        ("result.json", "schema + config + dataset + summary + 逐请求样本与原始块",
         "tokpress · runs/"),
        ("result.csv", "逐请求一行，含 cached_tokens / http_status",
         "tokpress · runs/"),
        ("analysis.json", "引擎探测证据 + 层级归属 + telemetry + 告警",
         "kvpress · runs/"),
    ]
    parts = []
    for i, (t, body, flag) in enumerate(cards):
        x = M + i * 284
        parts.append(rect(x, 146, 264, 118, CARD, LINE, 10))
        parts.append(text(x + 22, 176, t, 14, INK, 600, family=MONO))
        parts.append(para(x + 22, 200, body, 220, 11, MUTED, lh=17))
        parts.append(text(x + 22, 248, flag, 9.5, ACCENT, 500, family=MONO))
    # snippet
    parts.append(rect(M, 288, 560, 168, "#FFFFFF", LINE, 10))
    parts.append(text(M + 22, 312, "stdout · Markdown 报告片段", 10, FAINT, 600, ls=0.8))
    lines = [
        "### tokpress run report",
        "| metric        | n   | mean    | p95     |",
        "| TTFT (ms)     | 4.0 | 543.382 | 807.857 |",
        "",
        "#### Cache attribution   (kvpress)",
        "| tier    | requests | cached tokens |",
        "| storage | 3        | 20408         |",
    ]
    for i, line in enumerate(lines):
        parts.append(text(M + 22, 340 + i * 20, line, 9.5, INK, 400, family=MONO))
    # right card
    parts.append(rect(640, 288, 256, 168, CARD, LINE, 10))
    parts.append(text(662, 314, "命名与退出码", 13, INK, 600))
    parts.append(text(662, 340, "文件名自动加时间戳", 10.5, MUTED))
    parts.append(text(662, 358, "result-a100-20261114-011225.json", 9, ACCENT, 400, family=MONO))
    parts.append(text(662, 388, "0", 10.5, ACCENT, 600, family=MONO))
    parts.append(text(680, 388, "全部成功且 token 精确", 10.5, MUTED))
    parts.append(text(662, 414, "1", 10.5, AMBER, 600, family=MONO))
    parts.append(text(680, 414, "有失败 / 长度不匹配", 10.5, MUTED))
    return svg(10, "\n".join(parts), "OUTPUTS",
               "输出：可机读，也可直接贴进文档",
               "同一次运行，三种消费方式")


def p11():
    parts = [rect(M, 148, 400, 268, "#FFFFFF", LINE, 10),
             text(M + 20, 174, "[request]", 12, ACCENT, 600, family=MONO)]
    bench = [
        'endpoint = "http://host:8002"',
        'model = "Qwen3-14B"',
        'timeout = 600.0',
        "",
        'prompt_tokens = 8192',
        'num_requests = 4',
        "",
        'mode = "prefill"',
    ]
    for i, line in enumerate(bench):
        parts.append(text(M + 20, 202 + i * 18, line, 9.5, INK, 400, family=MONO))
    parts.append(rect(480, 148, 416, 226, "#FFFFFF", LINE, 10))
    parts.append(text(500, 174, "[dataset]", 12, ACCENT, 600, family=MONO))
    gen = [
        'path = "datasets/dataset-Qwen3-14B-rows128-len1000000-6a89afd6"',
        "offset = 0",
    ]
    for i, line in enumerate(gen):
        parts.append(text(500, 202 + i * 18, line, 9.5, INK, 400, family=MONO))
    parts.append(text(500, 274, "两个 section，各管一摊", 11.5, INK, 600))
    parts.append(para(500, 296, "tokpress 只管怎么发、怎么测；dataset 只管读哪份、从第几行开始。",
                      376, 10.5, MUTED, lh=17))
    parts.append(text(500, 344, "路径由 dataset make 生成 · offset 决定本次行号", 10, FAINT))
    parts.append(text(500, 366, "kvpress: [run]/[target]/[telemetry]，每项都有同名 CLI 参数", 10, ACCENT, 500, family=MONO))
    parts.append(rect(M, 432, 832, 34, "#FFFFFF", LINE, 8))
    parts.append(text(M + 20, 454, "CLI 覆盖配置；未知 section/key、null、类型错误都会在发请求前退出。",
                      10.5, MUTED))
    return svg(11, "\n".join(parts), "CONFIG",
               "配置：两个 section 各管一摊",
               "TOML，键名即参数名，命令行优先")


def p12():
    rows = [
        ("1", "生成数据集", "./tokpress dataset make --tokenizer Qwen/Qwen3-14B",
         "→ datasets/dataset-Qwen3-14B-rows128-len1000000-6a89afd6.ids（≈ 512 MB）"),
        ("2", "一次实验", "./kvpress run --config experiments/sglang-19000.toml",
         "→ 自动探测引擎；tokpress 发请求；kvpress 出 analysis.json + 报告"),
        ("3", "只发一次", "./tokpress send --config config.sglang.toml --dataset-offset 8 --num-requests 4",
         "→ 用第 8..11 行，4 个请求同时在途；不涉及引擎探测"),
    ]
    parts = []
    for i, (no, t, cmd, res) in enumerate(rows):
        y = 150 + i * 104
        parts.append(badge(76, y + 14, no, 11, ACCENT_SOFT, ACCENT, 10.5))
        parts.append(text(102, y + 19, t, 13.5, INK, 600))
        parts.append(rect(102, y + 30, 794, 40, DARK, DARK, 8))
        parts.append(text(120, y + 55, cmd, 10, "#9FE8E0", 400, family=MONO))
        parts.append(text(102, y + 86, res, 10, MUTED))
    parts.append(text(102, 470, "更多：--dry-run 只校验计划 · --mode decode --decode-tokens 128 · --capture-raw all",
                      10, FAINT))
    return svg(12, "\n".join(parts), "QUICK START",
               "上手三步",
               "先造数据，再测量，最后按需变体")


def p13():
    cards = [
        ("01", "客户端 CPU", "1M token 的 JSON 编码在事件循环里串行，长 prompt 的 TTFT 会被抬高。"),
        ("02", "page_size", "命中按页对齐取整：16 时 8192 → 8176，这不是缓存缺失。"),
        ("03", "跨层命中", "一次请求可同时拿到 host 与 storage 的 token，按最慢层归类。"),
        ("04", "不测容量", "tokpress 不探测 HBM 能装多少 token；kvpress 只记录 /server_info。"),
        ("05", "词表绑定", "不同 tokenizer 的 id 不可混用；换模型必须重建 dataset。"),
        ("06", "引擎覆盖", "初版只支持 SGLang / vLLM；探测不到就失败，不降级。"),
    ]
    parts = []
    for i, (no, t, body) in enumerate(cards):
        x = M + (i % 3) * 284
        y = 146 + (i // 3) * 132
        parts.append(rect(x, y, 264, 116))
        parts.append(text(x + 22, y + 30, no, 10, AMBER, 600, family=MONO))
        parts.append(text(x + 46, y + 30, t, 14, INK, 600))
        parts.append(para(x + 22, y + 56, body, 220, 10.5, MUTED, lh=17))
    parts.append(rect(M, 424, 832, 46, CARD, LINE, 10))
    parts.append(f'<rect x="{M}" y="424" width="4" height="46" rx="2" fill="{ACCENT}"/>')
    parts.append(text(M + 26, 452, "它回答「这个前缀现在在哪一层、延迟多少」，不回答「池子有多大」。",
                      13, INK, 500))
    return svg(13, "\n".join(parts), "LIMITS",
               "边界与已知限制",
               "知道它不测什么，比多测一个数字更重要")




def p14():
    cards = [
        ("SGLang", "0.5.22", "/server_info + sglang: 前缀",
         "sglext.cached_tokens_details", "device / host / storage"),
        ("vLLM", "0.31.0", "/version + vllm: 前缀",
         "usage.prompt_tokens_details", "只有总数，无层级"),
        ("其它引擎", "—", "无匹配证据",
         "—", "拒绝运行，不降级"),
    ]
    parts = []
    for i, (name, ver, probe, field, tier) in enumerate(cards):
        x = M + i * 284
        parts.append(rect(x, 146, 264, 150, CARD, LINE, 10))
        parts.append(text(x + 22, 176, name, 15, INK, 600, family=MONO))
        parts.append(text(x + 22, 196, ver, 9.5, FAINT, 400, family=MONO))
        parts.append(text(x + 22, 220, "探测证据", 8.5, FAINT, 600, ls=0.8))
        parts.append(para(x + 22, 236, probe, 220, 10, MUTED, lh=15))
        parts.append(text(x + 22, 262, "层级来源", 8.5, FAINT, 600, ls=0.8))
        parts.append(para(x + 22, 278, field + " → " + tier, 220, 10,
                          ACCENT, lh=15))
    # detection flow
    flow = ["/v1/models", "/server_info", "/version", "/metrics"]
    parts.append(text(M, 330, "探测只做只读 GET，绝不触碰控制路由", 12, INK, 600))
    for i, path in enumerate(flow):
        x = M + i * 196
        parts.append(rect(x, 344, 176, 36, "#F7FBFA", ACCENT_SOFT, 8))
        parts.append(text(x + 88, 368, path, 10.5, ACCENT, 500, "middle", family=MONO))
    parts.append(text(M, 404, "SGLang 的 /flush_cache 接受 GET：一次“能力探测”就会清空缓存。", 10.5, MUTED))
    parts.append(text(M, 424, "因此控制能力只按引擎推导，执行时才验证路由，404 → unsupported。", 10.5, MUTED))
    parts.append(rect(M, 444, 832, 34, "#FFFFFF", LINE, 8))
    parts.append(text(M + 20, 466, "结论：kvpress run 不需要 --engine；探测结果带证据链与置信度，缓存 30 分钟。",
                      10.5, INK, 500))
    return svg(14, "\n".join(parts), "ENGINE DETECTION",
               "自动探测：两条证据链，一张能力表",
               "SGLang 给三层，vLLM 给总数；其它引擎明确拒绝")

PAGES = [p1, p2, p3, p4, p5, p6, p7, p8, p9, p10, p11, p12, p13, p14]


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    for i, fn in enumerate(PAGES, start=1):
        path = OUT / f"page-{i:02d}.svg"
        path.write_text(fn(), encoding="utf-8")
        print("wrote", path)


if __name__ == "__main__":
    main()
