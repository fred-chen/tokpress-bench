# tokpress / kvpress 培训 Deck — Spec

## Deck constants
- Page: 960 × 540 px, light theme (dark cover). Margins: left/right 64, top 56, bottom 44.
- Palette: bg `#F6F7F9`, ink `#16202C`, muted `#6B7A8A`, faint `#8A97A6`,
  accent `#0E7C7B` (teal), accent-soft `#E3F1F0`, amber `#C9772F`,
  card `#FFFFFF`, line `#E1E6EC`, dark cover `#0F1E33`.
- Font: `PingFang SC, Helvetica Neue, Arial, sans-serif`; code `SFMono-Regular, Menlo, monospace`.
- Type roles: eyebrow 10.5, title 29, dek 13, card title 14–15, body 11–12,
  table 9.5–11, footer 9.5.
- Footer left: `tokpress · kvpress — deterministic token-id runner`; right `NN / 14`.
- Every page: one core message.

## Page list (14 pages)

1. **Cover（深色）** — wordmark `tokpress`；副标题「确定性 Token-ID 发送器 + 原始回执归档」；
   chips：固定 prompt token 数 / 原文透传 · 引擎无关 / 发送并发 128；
   footer：`tokpress send · kvpress run` + `v0.1.0`；右侧三层 cache slab。
2. **Why** — 三张卡（长度不可控 / 命中不可见 / 口径不统一）+ 结论带。
3. **Determinism** — 输入确定性（统一数据集 / 规范化长度 / 请求集固定）+
   输出确定性（decode 长度固定 / 贪心 / 关预测解码）+ 其他手段带。
4. **两层架构** — 上 KVPRESS（detect/adaptor/telemetry/analysis/control），
   下 TOKPRESS（dataset/send/精确校验/计时/原始回执）；依赖只向下。
5. **CLI** — tokpress → send / dataset；kvpress → detect；右卡 run/analyze/control；
   正常路径 `kvpress run --config`，无需 `--engine`。
6. **数据集结构** — `.ids` 单文件；载荷 + 内嵌元数据；magic `TOKPRESS`；
   `dataset_sha256` 只覆盖载荷；行/列示意。
7. **设计理由** — 固定种子 / 首 token 唯一 / 行不循环 / mmap / tokenizer 绑定 / 内容寻址。
8. **生命周期** — send 六步；请求体只含 `prompt` ids；`return_cached_tokens_details`
   由 kvpress 注入；TTFT = 首个内容块。
9. **测量口径** — TTFT/latency 时间轴；token 精确性；层级表（device/host/storage/miss）；
   阈值 `max(16, 2%)`；三层只有 SGLang 能报。
10. **输出** — result.json / result.csv / analysis.json 三卡；Markdown 片段；
    命名带时间戳；退出码 0/1。
11. **配置** — `[request]` + `[dataset]`；kvpress 用 `[run]/[target]/[telemetry]`，每项都有同名 CLI 参数（CLI 优先，config 可省略）。
12. **上手三步** — dataset make → kvpress run → tokpress send 变体。
13. **边界** — 客户端 CPU / page_size / 跨层 / 不测容量 / 词表绑定 / 引擎覆盖（仅 SGLang/vLLM）。
14. **自动探测** — SGLang / vLLM / 其它引擎三卡；只读探测四端点；
    「SGLang /flush_cache 接受 GET，探测不能碰控制路由」；结论带。

## 生成流程
- `python3 deck/build_pages.py` 生成 `deck/pages/page-NN.svg`
- `univer_compile_svg` 逐页编译进 `tokpress-training.univer`（worktree）
- `univer_lint` 全页零 findings，`univer_export` 导出 `tokpress-training.pptx`
