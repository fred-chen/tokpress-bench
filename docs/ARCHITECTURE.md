# 架构：tokpress（发送器） + kvpress（引擎探针）

## 1. 分层与依赖方向

```text
┌─────────────────────────────────────────────────────────────┐
│ kvpress                                                     │
│   detect ──► adaptor(sglang|vllm)                           │
│   telemetry（/metrics、/server_info）                        │
│   analysis（层级归属，纯函数）                                │
│   report（Markdown + analysis.json）                         │
│   control（统一动作：drop_cache/pause/resume/sleep/wake）    │
└───────────────▲──────────────────────────────┬──────────────┘
                │ 读 runs/*.json                │ subprocess
                │                              ▼
┌───────────────┴─────────────────────────────────────────────┐
│ tokpress                                                    │
│   dataset make/show/convert                                 │
│   send：确定性 token-id 请求、计时、精确 token 校验           │
│   归档原始回执（usage / sglext / meta_info / 首尾事件）       │
└─────────────────────────────────────────────────────────────┘
```

依赖只能向下：`kvpress` 依赖 tokpress 的**文件契约**，tokpress 不 import kvpress，
也不知道任何引擎名。把 `tokpress` 单独拷到另一台机器仍然完整可用。

## 2. 三条不变量（CI/评审时用 grep 守住）

1. `tokpress` 源码不出现 `sglang|vllm|sglext|cached_tokens_details`；
2. `tokpress` 不产生层级结论：结果里没有 `cache_source` / `cached_device|host|storage`；
3. `kvpress` 不自行构造推理请求：所有 prompt 都经 `tokpress send` 发出。

第三条的现实收益：一次实验里所有请求体都能在 tokspress 的结果文件里逐字节复盘，
不用在两个工具里各拼一次 payload。

## 3. 契约

### 3.1 数据集 `tokpress.ids/1`

```text
[payload: rows×row_len×4B little-endian uint32][metadata JSON][u32 len][TOKPRESS]
```

只有 payload 参与 `dataset_sha256`；文件名 = `<base>-<sha8>.ids`。旧版 footer 由
`tokpress dataset convert` 改写，payload 与哈希不变。

### 3.2 运行结果 `tokpress.result/1`

关键字段：`run.config_digest`（确定性相关输入的哈希）、`summary`、`samples[]`。
每个 sample 的 `extras` 是**原始块**，没有归一化：

```json
"extras": {"blocks": {"usage": {...}, "sglext": {...}},
           "first_event": {...}, "last_event": {...}}
```

`blocks` 是“事件里所有顶层对象字段”的原样合并（同名键后者覆盖），不含任何引擎名。

新引擎的私有字段可以直接出现在 `extras` 里；分析层不需要 tokpress 增加字段。

### 3.3 分析结果 `kvpress.analysis/1`

`detection`（引擎/置信度/证据/能力） + `run`（原始汇总 + 结果路径） +
`attribution(s)` + `cross_check` + `aggregate_cache` + `telemetry` + `warnings`。

归属规则只读结果文件，因此可以在不重跑的情况下重算历史 run。

## 4. 探测设计

只读四步：`/v1/models`、`/server_info`、`/version`、`/metrics`。

- SGLang：`/server_info` 的 `max_total_num_tokens`/`model_path`，或 `sglang:` 指标前缀；
- vLLM：`vllm:` 指标前缀，或 `/version` + `owned_by=vllm`；
- 同时命中 → 冲突，报错（通常是混合后端网关）；
- 都不命中 → 报错并列出证据链。

**探测绝不访问控制路由。** SGLang 的 `/flush_cache` 接受 GET，一次能力探测就会清空
缓存；这一点在实际实例上验证过，因此能力表由引擎身份推导，控制路由的存在性只在
真正执行动作时判断（404/405 → unsupported）。

探测不缓存：每条命令都实时探测，引擎重启/换参数立即反映。

## 5. Adaptor 接口

```python
class Adaptor:
    name: str
    def capabilities(probe) -> Capabilities
    def request_extras(probe) -> dict            # 变成 tokspress --request-extra
    def telemetry_metrics(metrics_text) -> dict
    def telemetry_server_info(doc) -> dict
    def classify(sample, target_tokens) -> Attribution
    def preflight(probe, telemetry) -> list[str]
    def control_routes() -> dict[canonical_action, engine_path]
    def squeeze_state(probe, telemetry) -> SqueezeState | None
    def squeeze_plan(state, warm_tokens, chunk_tokens) -> SqueezePlan | None
    def filler_hit_delta(before, after) -> float | None
    def offload_load_bytes(telemetry) -> float | None
```

`Attribution = {tier, cached_tokens, device, host, storage, storage_backend,
confidence, ignored_tokens, evidence}`，其中 `tier ∈ {miss, device, host, storage,
mixed, unavailable}`。

新增引擎只需：新增 `adaptors/<name>.py`、在 `detect` 的判定规则里加一条证据、在
`adaptors/__init__.py` 注册。tokpress 完全不动。

`SqueezeState` 只放引擎上报的容量/占用/宿主缓冲字段（含 `estimated`：指标缺失
时按 capacity 兜底），`SqueezePlan` 只放 `target_tokens/chunk_tokens/block_size/
reserve_tokens/reason`；具体公式留在 adaptor，驱动层不出现引擎分支。
`Capabilities.cache_layers`（device/host/storage 子集）是 `--cache-layer` 的准入门。

## 6. 归属与交叉校验

- 阈值：命中小于 `max(16, 2% × prompt_tokens)` 视为 miss（共享 special token）；
- SGLang：`sglext.cached_tokens_details` 给出三层；同时与
  `sglang:prefill_effective_tokens_total{mode=input|device_hit|host_hit|storage_hit}`
  的增量比对，不一致 → `confidence=low` + warning（指标按 log interval 更新，存在
  合理滞后）；
- vLLM：没有层级就不编造。给 `tier=unavailable`，把
  `vllm:prefix_cache_hits_total` / `queries_total` 的增量作为聚合证据写入报告。

## 7. cache-layer 驱动

`kvpress_pkg/cache_layer.py` 是唯一的组合操作（`run --cache-layer host|storage`）：

- **host**：按 `squeeze_plan` 调 `tokpress send` 灌 filler，不自己构造 payload。
  核心不变量是“累计服务端确认的新分配 token 达到 target”；filler 行永远取自
  warm 窗口之外的 dataset 行（不需要也无法枚举引擎里 warm 的完整集合）；整行
  已缓存的行跳过，部分命中照常计入。验证是严格 host 判定
  （`device==0 且 host>0`）；落到 L3 记 `past_host`。
- **storage**：按 `hicache_write_policy` 分流。write_through：备份在 warm
  请求完成时已在途，直接 `drop_cache`（SGLang `/flush_cache` 在 PD router 上
  广播全部 worker；device+host 失效、L3 存活）。write_back：先按 host 方式
  挤出（写回 ack 链接 L3 备份），备份落盘后再 drop——drop 的耐心随写入量
  放大（flush 门禁在 `ongoing_backup>0` 时拒绝，重试至预算耗尽）。**L2 对
  storage 目标是中转（conveyor）不是驻留层**：write_back 驱逐 L2 前先写
  L3，因此 host 容不下 warm+fillers 也放行（回执 `host_transit: true` +
  warning）；L2 驻留容量门禁只对 `--cache-layer host` 生效（驻留是它的
  语义本身）。storage 的真实上限是 L3 容量，由下一次无 flag 回放的 tier
  列证明，不在此处臆测。vLLM 无 storage 层，能力门直接拒绝。

SGLang 验证走 `cached_tokens_details`；vLLM 没有层级，只比较
`kv_offload_load_bytes_total` 增量。HBM 里会留下 filler，这是淘汰式挤出的固有
限制。PD router 的 worker 常缺 `/metrics`：`squeeze_state` 退化为容量兜底
（`estimated=true` + warning）。

**confirm-then-place-then-replay**：回放的 miss 会重新计算并污染被测状态，且
PD prefill 对 radix 的提交迟到 1~2 个请求。verify 开启时先重发 warm 窗口直到
服务端确认其缓存可见（`doc["warm_visible"]`，最多 3 次），再放置，最后只做一
次权威回放；仅当确认成功才把 achieved 从分配结论升级为安置结论
（`squeezed-to-host`/`squeezed-reloaded`/`past-host`/`evicted-lost`/
`dropped-to-storage`/`dropped-lost`）。某些构建把下层重载页计入 device，因此
“分配数已达 target + 回放 cached>0”本身即算 HBM 之下命中的证据
（`squeezed-reloaded`）。

## 8. 失败模式

| 场景 | 行为 |
|---|---|
| 探测不到引擎 | 失败退出，打印证据链，不降级 |
| 混合后端网关 | 检测到冲突证据即失败 |
| 鉴权失败 | 明确报错，不再尝试其它路径 |
| 控制路由未注册 | `unsupported`，不重试、不猜测 |
| 指标端点缺失 | telemetry 记 error，不影响 run 与归属 |
| 服务端不报 cached tokens | `tier=unavailable`，汇总里 `cached_tokens_total=null` |

## 9. 测试

`tests/` 用 stdlib mock engine 覆盖两种方言：

- `test_contract`：schema、精确 token、extras 原样、CSV 无层级列、`--request-extra`
  不得覆盖 prompt；
- `test_detect`：两种引擎识别、未知引擎拒绝、探测缓存；
- `test_analysis`：device/mixed/miss/unavailable、阈值、vLLM 不冒充层级；
- `test_e2e`：`kvpress run` 两种引擎、控制动作门控；
- `test_cache_layer`：两种引擎的挤出计划、能力门控、mock 端到端 host/storage
  安置与回放验证，PD router（`/generate` 传输、容量兜底、drop_cache 广播）与
  非 PD router 的端到端。

```bash
python3 -m pytest tests -q
```
