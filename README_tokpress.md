# tokpress

确定性 token-id 发送器 + 原始回执归档。它是整个工具链的**核心**：只负责把固定的
token id 精确打给一个 OpenAI 兼容的 `/v1/completions` 端点，并把服务端回来的东西
原样存下来。

tokpress **不知道**引擎是 SGLang 还是 vLLM，不做缓存分层判断，不调用任何引擎控制
接口。引擎探测、层级归属、telemetry、跨引擎报告在 `kvpress`（见
[README_kvpress.md](README_kvpress.md)）。

## 快速开始

```bash
# 1) 生成固定数据集（内容寻址，同名即同内容）
./tokpress dataset make --tokenizer Qwen/Qwen3-14B
#    -> datasets/dataset-Qwen3-14B-rows512-len1000000-6a89afd6.ids

# 2) 查看元数据
./tokpress dataset show datasets/dataset-Qwen3-14B-rows512-len1000000-6a89afd6.ids

# 3) 发送
./tokpress send \
  --dataset datasets/dataset-Qwen3-14B-rows512-len1000000-6a89afd6.ids \
  --prompt-tokens 8192 --num-requests 8 \
  --endpoint http://192.0.2.10:19000 --model qwen3.8-27b-int4 \
  --request-extra '{"return_cached_tokens_details": true}'
```

或用 TOML：`./tokpress send --config config.sglang.toml`。

## 确定性保证

| 约束 | 实现 |
|---|---|
| 每个请求 token 数相同 | 一律取数据集行的前 `prompt_tokens` 个 id，服务端回报数不符即判失败 |
| 请求之间内容不同 | 请求 *i* 用第 `offset + i` 行，**绝不循环** |
| 输入可复现 | 数据集内容寻址（`dataset_sha256` 只覆盖 ids 载荷），文件名带 sha8 |
| 解码确定性 | `temperature=0`、`top_p=1`、不传 seed（贪心） |
| 无隐式重试 | 失败就是失败，不会悄悄重发 |

## 数据集格式

```text
<name>-<sha8>.ids
┌────────────────────────────┬──────────────┬─────────┬──────────┐
│ ids 载荷 (rows×row_len×4B) │ 元数据 JSON  │ u32 长度 │ TOKPRESS │
└────────────────────────────┴──────────────┴─────────┴──────────┘
```

- 载荷：行主序、little-endian `uint32`，`rows × row_len` 个 id；
- 元数据：生成参数、tokenizer 指纹、`dataset_sha256` 等，**不参与哈希**；
- 文件名后缀 = `dataset_sha256` 前 8 位十六进制。

子命令：

```bash
./tokpress dataset make    --tokenizer <HF id|目录> [--rows 512] [--row-tokens 1000000] [--seed 1234]
./tokpress dataset show    <file.ids> [--json] [--verify]
./tokpress dataset convert <old.bin>          # 旧文件只换 footer，载荷不动
```

`make` 的默认输出基名是 `datasets/dataset-<slug>-rows<N>-len<M>`，最终文件名自动加
`-<sha8>.ids`。相同参数（tokenizer/rows/row-tokens/seed）永远得到同一个文件名。

## send 参数

| 参数 | 说明 |
|---|---|
| `--endpoint` | 服务端基址；`.../v1` 会自动去掉 |
| `--model` | 模型名；空则从 `/v1/models` 自动取 |
| `--dataset` | 数据集 `.ids` 文件（必填，或用 `[dataset].path`） |
| `--dataset-offset` | 起始行；请求 *i* 用 `offset+i` |
| `--prompt-tokens` | 每请求 token id 数，必须 ≤ 行宽 |
| `--num-requests` | 请求数 = 同时在途并发数（1..128） |
| `--mode` | `prefill`（`max_tokens=1`）或 `decode` |
| `--decode-tokens` | decode 的 `max_tokens` |
| `--prefix-ids` | 第二段的 ids 文件，可重复；见「三段式前缀」 |
| `--order asc\|desc` | 一波内各行的**发出**顺序（默认 asc）。回放场景用 desc：
  预热波留在缓存里的是它**最后触碰**的尾部行；记录波若升序入场，前排未命中的
  行会现场重算，其写入按 LRU 把还没入场的尾部热行挤掉——升序 30 行在纯 HBM
  引擎实测 0/30 命中，降序先收驻留尾部 |
| `--transport-retries` | `2`：重试**确定从未到达服务器**的失败（DNS 解析失败/连接被拒/连接超时，且未收到任何流式字节）——重试绝无重复执行之虞，一次网络抖动不再报废整波（c20 曾因 22ms 的 DNS 瞬断丢一行 ids 断送 28 分钟的链）。HTTP 错误与读超时不重试（已消耗服务端算力）；`0` 关闭 |
| `--record-output-ids[=FILE]` | 把引擎生成的 ids 记进结果（`output_ids`）；completions 协议下自动带 `return_token_ids`（sglang 字段）。给 `=FILE` 时还把 `{行号: ids}` 写到**这个确切路径**——下一轮直接 `--prefix-ids FILE`，不用去找带时间戳的结果文件（路径必须用 `=` 绑定） |
| `--request-extra` | 附加请求体字段（JSON），可重复、深合并；引擎专属字段只走这里 |
| `--capture-raw` | `none` / `first`（默认，存首尾事件+usage/sglext/meta_info）/ `all`（另写 `-events.jsonl.gz`） |
| `--label` | 结果文件名标签 |
| `--api-key` | Bearer；否则读 `TOKPRESS_API_KEY` / `OPENAI_API_KEY` |
| `--verify-dataset` / `--no-verify-dataset` | 发送前重算载荷 sha256（**默认关**：文件名摘要已隐含内容身份，共享前缀数据集首尾采样即可） |
| `--dry-run` / `--verbose` | 只打印计划 / 详细日志 |

`--request-extra` 不允许覆盖 `prompt` 和 `stream`：显式 token-id 输入与流式回执是
这个工具的契约。

## 三段式前缀（多轮对话回放）

一次请求的 prompt 由三段构成，tokpress 只依赖这个模型本身，不认识任何上层脚本：

```text
prompt = [ 第一段 dataset 固定前缀 ] + [ 第二段 --prefix-ids 指定的 ids ] → 引擎 decode 出新 ids（第三段）
```

- 第一段：`--dataset` + `--dataset-offset` + `--prompt-tokens`，请求 *i* 取行
  `offset+i` 的前 `prompt-tokens` 个 id；
- 第二段：**可以整体缺失**（不给 `--prefix-ids` 就是单段 prompt，行为与从前完全
  一致）；给了则窗口内每个请求都必须有自己的前缀 ids，缺一行直接报错（列出缺的
  行号）——半途而废的对话不如不续；
- 第三段：本轮 decode 的产物。加 `--record-output-ids` 后它被记进结果的
  `output_ids`，正是下一轮第二段最自然的来源：「模型上一轮真正说了什么」，而不是
  数据集里碰巧排在后面的 token。

第二段 ids 文件的四种形态（自动识别，多个文件按给定顺序合并、后者覆盖前者）：

| 形态 | 行的对应方式 |
|---|---|
| tokpress 结果 JSON（`samples[].output_ids`，只认 ok 且有 ids 的行） | 按 `dataset_row` 绝对行号 |
| JSON 对象 `{"5": [123, 456], ...}`（`--record-output-ids=FILE` 写出的就是它） | 键 = 绝对行号 |
| JSON 数组 `[[123], [456, 7], ...]` | 下标 = 请求序号（窗口从 `--dataset-offset` 起） |
| 文本文件（每行一个 id 列表，空格/逗号分隔） | 行号 = 请求序号（同上） |

形态按**内容**嗅探，与文件后缀无关（`.ids` 名字里放 JSON 映射也认）。

两轮对话的完整例子（纯 tokpress，不经任何上层）：

```bash
# 第 1 轮：C 个请求只发数据集前缀；回答 ids 同时写进固定文件名 t1.ids.json
./tokpress send --dataset datasets/x.ids --prompt-tokens 16385 --decode-tokens 128 \
    --num-requests 4 --endpoint http://ai4090:30000 --label t1 \
    --record-output-ids=t1.ids.json
# 第 2 轮：同一窗口，第二段 = 第 1 轮各行自己的回答；实际发送 16385+128=16513
./tokpress send --dataset datasets/x.ids --prompt-tokens 16385 --decode-tokens 128 \
    --num-requests 4 --endpoint http://ai4090:30000 --label t2 \
    --record-output-ids=t2.ids.json --prefix-ids t1.ids.json
```

`--record-output-ids` 不带 `=FILE` 同样成立：ids 只进结果 JSON 的样本里。指定
FILE 时结果的 `outputs.prefix_ids` 列出该路径；引擎一个 id 都没回吐则直接报错，
不会留下空文件；部分行失败会告警（下一轮按行号补全即可）。

注意两段式的请求里 `--prompt-tokens` 仍然是**数据集那一段**的长度（记账单位不变），
实发总长看每条样本的 `prompt_tokens_target`（= target + `prefix2_tokens`）。
`--api generate` 的流本来就带 `output_ids`，`--record-output-ids` 在两个 API 下
都可用；completions 协议下它靠 sglang 的 `return_token_ids` 取 ids（流式的
delta 与 cumulative 两种形态都会正确折叠）。

## 输出

每次运行必然写一对文件到 `runs/`，报表末尾打印路径：

```text
runs/tokpress-<label>-<stamp>.json
runs/tokpress-<label>-<stamp>.csv
runs/tokpress-<label>-<stamp>-events.jsonl.gz   # 仅 --capture-raw all
```

JSON 结构（`tokpress.result/1`）：

```json
{
  "schema": "tokpress.result/1",
  "version": "0.1.0",
  "run": {"label": "...", "endpoint": "...", "model": "...",
          "model_source": "cli|auto|empty", "config_digest": "sha256:..."},
  "dataset": {"path": "...", "dataset_sha256": "...", "rows": 512, "row_len": 1000000},
  "summary": {"ok": 8, "failed": 0, "wall_s": 0.42,
              "ttft_ms": {...}, "latency_ms": {...},
              "cached_tokens_total": 4032},
  "samples": [{
    "index": 0, "dataset_row": 0, "ids_sha256": "...", "ok": true,
    "http_status": 200, "error": null,
    "prompt_tokens_target": 8192, "prompt_tokens_server": 8192, "token_exact": true,
    "ttft_ms": 543.2, "ttft_basis": "content",
    "first_chunk_ms": 540.1, "first_content_ms": 543.2, "last_content_ms": 550.0,
    "latency_ms": 560.0, "tpot_ms": null,
    "completion_tokens": 1, "completion_tokens_estimated": false,
    "prefix2_tokens": 0, "output_ids": [382, 2746],
    "cached_tokens": 4032,
    "extras": {"blocks": {"usage": {...}, "sglext": {...}},
               "first_event": {...}, "last_event": {...}}
  }]
}
```

- `extras.blocks` 按事件里出现的键**原样**保存（同名键后者覆盖），`first_event` /
  `last_event` 保留首尾事件。新引擎的私有块直接进这里，因此加引擎不需要改 tokpress。
- `cached_tokens` 只取标准字段 `usage.prompt_tokens_details.cached_tokens`；服务端
  不报就是 `null`（`summary.cached_tokens_total` 也随之是 `null`）。
- 没有 `cache_source`、没有 `cached_device/host/storage`——层级归属属于 `kvpress`。

## 关于缓存分层

tokpress 只能看到服务端给出的总数。**三层的拆分（device/host/storage）只有 SGLang
提供**（`sglext.cached_tokens_details`，需要 `--enable-cache-report`）；vLLM 只给
总数，甚至可能完全不给。所以不要把层级判断写进 tokpress，用 `kvpress`。

## 测试

```bash
# 测试需要 httpx / numpy / pytest；若系统 Python 受 PEP 668 保护，用 venv：
python3 -m venv /tmp/kvtest-venv
/tmp/kvtest-venv/bin/pip install pytest httpx numpy
/tmp/kvtest-venv/bin/python -m pytest tests -q
```
