# kvpress

`tokpress` 的引擎感知包装层：

1. **自动探测**端点背后是 SGLang 还是 vLLM（不需要命令行指定引擎）；
2. 生成该引擎需要的请求参数（例如 SGLang 的 `return_cached_tokens_details`）；
3. 调用 `tokpress` 发送确定性请求；
4. 采集引擎 telemetry，从回执的原始块里做缓存层级归属；
5. 可选地执行**受门控**的引擎控制动作（flush/reset）。

初版只支持 **SGLang** 和 **vLLM**。探测不到就明确失败，不会退化成“一个能跑但没有
层级信息的通用适配器”。

## 为什么要拆开

SGLang 的 `/server_info` 与 `sglext.cached_tokens_details` 能给出 `device / host /
storage` 三层命中；vLLM（本版本实测 0.31.0）只在响应里可能给
`usage.prompt_tokens_details.cached_tokens` 一个总数，且其部署未必开启。把这种差异
放进发送器会让它变成一个引擎分支集合。因此：

- `tokpress`：零引擎知识，只透传原始字段；
- `kvpress`：唯一懂引擎的地方，层级归属是**读取结果文件后的纯函数**，旧 run 可以
  离线重算。

## 自动探测

`kvpress detect` 只发只读 GET：`/v1/models`、`/server_info`、`/version`、`/metrics`。
**绝不访问控制路由**——SGLang 的 `/flush_cache` 同时接受 GET，一次“能力探测”就会
清空缓存并毁掉下一轮 cold 基线。

判定规则：

| 证据 | 结论 | 置信度 |
|---|---|---|
| `/server_info` 含 `max_total_num_tokens` 或 `/metrics` 有 `sglang:` 前缀 | sglang | high |
| `/metrics` 有 `vllm:` 前缀，或 `/version` + `owned_by=vllm` | vllm | high / medium |
| 两者同时成立（常见于混合后端网关） | 直接报错，拒绝猜测 | — |
| 都不成立 | 报错并列出证据链 | — |

每次命令都实时探测（GET /v1/models、/server_info、/metrics），
不使用任何检测缓存——引擎重启、换启动参数后下一条命令立即反映新状态。

```bash
./kvpress detect --endpoint http://192.0.2.10:19000
./kvpress detect --endpoint http://192.0.2.10:8000 --json
```

## 能力矩阵（实测）

| 能力 | SGLang 0.5.22 | vLLM 0.31.0 |
|---|---|---|
| 层级拆分 | `sglext.cached_tokens_details`（需 `--enable-cache-report`） | 无 |
| 命中总数 | `usage.prompt_tokens_details.cached_tokens` | 可能缺省 |
| telemetry | `/server_info`、`/metrics`（`prefill_effective_tokens_total{mode=...}`） | `/metrics`（`cache_config_info`、`prefix_cache_hits_total`、`spec_decode_*`、`engine_sleep_state`） |
| 控制 | `drop_cache`、`pause`、`resume` | `drop_cache`、`sleep`、`wake`（随部署，可能 404） |
| `--cache-layer` 安置 | `kv_evictable/available` + HiCache 指标 | `kv_cache_usage_perc` + native offload 指标 |
| 预测解码告警 | `speculative_algorithm` | `vllm:spec_decode_num_drafts_total` |

SGLang 的层级归属会与 metrics 增量**交叉校验**：逐请求 `device/host/storage` 之和
应等于 `prefill_effective_tokens_total` 对应 mode 的增量；不一致会在报告里标 warning。

vLLM 的命中无法按请求归属：报告给 `tier=unavailable, confidence=low`，并把
`prefix_cache_hits_total` / `queries_total` 的增量放进 “Aggregate cache counters”。

## run

```bash
./kvpress run --config experiments/sglang-19000.toml
```

```toml
[run]
label = "sglang-19000"
dataset = "datasets/dataset-...-b8e33ef4.ids"
prompt_tokens = 4096
num_requests = 1
dataset_offset = 0        # 请求 i 用第 offset+i 行，行不循环
capture_raw = "first"
verify_dataset = false

[target]
endpoint = "http://192.0.2.10:19000"
model = "qwen3.8-27b-int4"      # 空则走 /v1/models

[telemetry]
metrics = true
server_info = true

```

`[run].dataset_offset` 与 `[run].num_requests` 一起决定本次取哪些行：
请求 *i* 使用数据集第 `offset+i` 行，**绝不循环**；`offset + num_requests` 超过
`row_count` 时 `tokpress` 在发请求前就报错。扫描式实验可以每条命令递增 offset：

```bash
./kvpress run --config experiments/sglang-19000.toml --dataset-offset 8  --label sweep-08
./kvpress run --config experiments/sglang-19000.toml --dataset-offset 16 --label sweep-16
```

流程：探测 → 组装 `tokpress send`（注入 adaptor 的 `--request-extra`）→ 采前快照 →
执行 → 读新结果文件 → 采后快照 → 归属 → 写
`runs/kvpress-<label>-<stamp>.analysis.json` 并打印 Markdown。

## analyze（不重跑）

```bash
./kvpress analyze runs/tokpress-*.json                       # 按 run.endpoint 重新探测
./kvpress analyze runs/tokpress-*.json --engine sglang       # 离线，不联网
```

归属规则升级后可以直接重算历史结果。

### run 的参数覆盖

### 参数覆盖与纯命令行运行

`--config` 是可选的：`[run]` / `[target]` / `[telemetry]` 里的每一项都有同名 CLI
参数，**CLI 优先于 TOML**。只给必要项也能跑：

```bash
./kvpress run \
  --endpoint http://192.0.2.10:19000 --model qwen3.8-27b-int4 \
  --dataset datasets/dataset-...-b8e33ef4.ids \
  --prompt-tokens 4096 --num-requests 4 --dataset-offset 0 \
  --capture-raw first
```

| TOML | CLI | 说明 |
| --- | --- | --- |
| `[run].dataset` | `--dataset` | 数据集 `.ids` |
| `[run].prompt_tokens` | `--prompt-tokens` | 每请求 token 数 |
| `[run].num_requests` | `--num-requests` | 在途请求数（1–128） |
| `[run].dataset_offset` | `--dataset-offset` | 起始行，行不循环 |
| `[run].decode_tokens` | `--decode-tokens` | decode 的 max_tokens |
| `[run].label` | `--label` | 输出文件标签 |
| `[run].capture_raw` | `--capture-raw` | `none` / `first` / `all` |
| `[run].request_extra` | `--request-extra` | 可重复；整体替换 TOML 列表 |
| `[run].verify_dataset` | `--verify-dataset` / `--no-verify-dataset` | 发送前校验哈希（默认关） |
| `[target].endpoint` | `--endpoint` | 服务地址 |
| `[target].model` | `--model` | 模型名 |
| `[target].api_key` | `--api-key` | Bearer token |
| `[target].timeout` | `--timeout` | 请求超时（秒） |
| `[target].insecure` | `--insecure` / `--no-insecure` | 跳过 TLS 校验 |
| `[telemetry].metrics` | `--metrics` / `--no-metrics` | 采集 `/metrics` |
| `[telemetry].server_info` | `--server-info` / `--no-server-info` | 采集 `/server_info` |

扫描实验示例：

```bash
./kvpress run --config experiments/sglang-19000.toml --dataset-offset 8 --num-requests 4
```

## control

```bash
./kvpress control drop_cache --endpoint http://192.0.2.10:19000 --dry-run
./kvpress control drop_cache --endpoint http://192.0.2.10:19000
```

动作名是引擎无关的；具体路由由 adaptor 决定，用户不需要记 `/flush_cache` 还是
`/reset_prefix_cache`。

| 动作 | 支持的引擎 | 效果 |
| --- | --- | --- |
| `drop_cache` | SGLang / vLLM | 让**引擎内存里**的前缀缓存失效（SGLang 为 HBM+host，vLLM 为 GPU 块）；不做任何跨层搬运 |
| `pause` | SGLang | 停止接纳新请求，在途请求挂起直到 `resume` |
| `resume` | SGLang | 恢复调度 |
| `sleep` | vLLM | 引擎休眠并释放 GPU 内存（需 `--enable-sleep-mode` 启动） |
| `wake` | vLLM | 唤醒休眠引擎并恢复内存 |

### drop_cache 到底做了什么

**不是把 KV 从 HBM「挤」到 L2/L3，也不是删除所有层的 KV。** 它是让引擎内存里的前缀
缓存失效，不产生任何数据搬运：

- **SGLang** 走 `POST /flush_cache`：重置 radix tree、清空 device KV pool 与 host
  内存池、清空 allocator，并 `empty_cache()` 释放 CUDA 缓存。有在途请求时引擎
  会拒绝（HTTP 400），不会偷偷只清一半。
- **vLLM** 走 `POST /reset_prefix_cache`：丢弃 prefix cache 的哈希/块映射并把块放回
  空闲队列；KV 内存池本身仍然分配着，也不做 offload。

关键差异在 **L3**：

- SGLang 的 HiCache 存储后端（本机是 Mooncake）**不会被 `/flush_cache` 清空**。
  如果之前是 `write_through`，这些 KV 仍然留在 L3；下一次请求可能直接命中 L3
  （报告里 `tier=storage`），而不是冷启动。本工具实测到过这种情况：flush 之后
  第一次请求的 `cached_tokens=4032`、`tier=storage`。
- 需要真正的冷启动时，再加 `--include-storage`：

```bash
./kvpress control drop_cache --endpoint http://192.0.2.10:19000 --include-storage
```

该选项在 SGLang 上追加 `POST /hicache/storage-backend/clear`。注意它清的是**整个
存储后端**（Mooncake 的 keyspace），会影响共用该后端的其它实例，通常只应在独占
测试环境使用。vLLM 没有对应的清理路由，传该选项会直接报错。

- `control` 子命令即显式意图，不再要求额外的确认参数；
- `--dry-run` 只解析引擎与路由（含 `--include-storage` 的第二个路由），不发送请求；
- 每次动作前后各采一次 telemetry，审计写 `runs/control-<action>-<stamp>.json`；
- 路由未注册（404/405）时返回 `unsupported`，不做猜测性重试。

## run --cache-layer：把本次 run 的 KV 放到 host / storage

`run` 正常发完 warm 请求后，把**这批请求**的 KV 安置到指定层级；落点是否成立，
由紧接着不带 `--cache-layer` 的重放给出（服务端 tier 回执）。`device` 是默认值（什么都不做）；能力不支持时直接拒绝，不会静默降级。

```bash
./kvpress run --config experiments/sglang-router.toml --cache-layer host
./kvpress run --config experiments/sglang-router.toml --cache-layer storage
```

放置完**就地收手**，kvpress 不做任何回放验证：任何命中 L2/L3 的重放都必须
`load_back` 回 HBM 才能 prefill（**读即搬运**），自证成功的同一时刻就毁掉了
落点状态——验证本来就没有无损的回放。落点证明 = 紧接着用同一 prompt 再跑一次
（见下 A/B 两步），那一发既是证据也是收益本身。

- `--cache-preflush`（默认开）：测量请求前先 `drop_cache`，实验从空缓存开始，
  可重复执行。`--no-cache-preflush` 关闭（闸门仍生效）。

`--cache-layer storage` 的放置方式跟随推理引擎的写策略（探测自
`/server_info` 的 `hicache_write_policy`，记录在 placement 报告的
`write_policy` 字段）：

- **write_through / write_through_selective**：warm 完成即回写 host 并异步
  备份 L3，等 settle 后 `drop_cache` 作废 device+host 即可（不用挤）。
- **write_back**：数据在逐出前只存在于 HBM；逐出的回写 ack 才触发异步 L3
  备份。warm 后直接 drop 会丢掉唯一副本，所以 kvpress 自动改走组合路径：
  先按 `--cache-layer host` 的方式挤（filler 触发逐出回写）→ 等 L3 备份落定
  → 再 `drop_cache`（`ongoing_backup` 未清零时 flush 门会拒绝，最多重试 3
  次）。挤不干净（`partial`）时残留在 device 的 warm 副本会被 drop 销毁，
  下一发重放的 tier 列会如实暴露落点，不会静默假测。

### 两步评估某层的收益（推荐用法）

```bash
# A：放置。run 结束后 KV 留在 L2（不带 verify 则不消费落点）
./kvpress run --endpoint ... --dataset-offset 127 --prompt-tokens 51201 \
    --decode-tokens 700 --cache-layer host
# B：同 prompt 原样重跑（不加 --cache-layer）——这一发就是验证 + 测量：
#    Per-request 的 tier 列应为 host，TTFT 对比 A 的 cold prefill 即 L2 收益
./kvpress run --endpoint ... --dataset-offset 127 --prompt-tokens 51201 \
    --decode-tokens 700
```

注意 B 自己会把 KV 拉回 HBM（读即搬运）；要再次做 L2 实验须重跑 A。
`achieved` 是分配计数级的（`squeezed`/`partial`/`failed`/`dropped`），落点以
B 的 tier 列为准。

### host：精确压力挤出（eviction-fill）

两版引擎都没有“把 KV 从 HBM 搬到 host”的公开命令，SGLang 的 `/flush_cache` 是
删除而不是下沉，所以 host 层用**按容量计划的最小挤出**：

- **SGLang**：warm 行是 device 上最新的条目；只需填满空闲槽
  `F = sglang:kv_available_tokens`、再分配“比 warm 更老”的部分
  `max(0, E − warm)`（`E = sglang:kv_evictable_tokens`）加一个 page，warm 必然
  开始淘汰：`target = F + max(0, E − warm) + page`（按 capacity 封顶）。
- **vLLM**：同一公式，`free = (1 − usage_perc) × kv_cache_size_tokens`，
  按 `block_size` 向下对齐。
- 指标缺失（PD router 的 worker 没开 `--enable-metrics`）时退化为**容量兜底
  计划**：假设服务空闲独占，按 `max_total_num_tokens` 灌满整个 device 池，
  报告中 `estimated=true` 并有显式 warning。

filler 行**保证不是 warm 行**：从 dataset 里取 warm 窗口
`[dataset_offset, dataset_offset+num_requests)` 之外的行（默认从窗口末尾起、到
尾部回绕），分批（`--filler-chunk`，默认 64000，受模型上下文截断）经
`tokpress send` 发出；每批用服务端回执统计**实际新分配**的 token
（`cached_tokens` 分类，vLLM 用 `prefix_cache_hits_total` 增量），整行已被缓存
则跳过（连续 32 行无新分配即停止），达到 target 即停。服务
running/waiting 非 0 直接拒绝。

**L2 预算规则（write_through 部署必读）**：`write_through` 下每个 filler token
插入的同时就在 L2 写一份副本（挤出量与 L2 占用 1:1 绑定），而 warm 的 L2
副本是**整批里最老的条目**（先于所有 filler 写入；device 命中不会刷新 host
LRU）。因此只要 L2 发生任何溢出，最先被淘汰的必然是目标本身——这是算术，
不是概率。工具据此做两件事：

1. **默认 preflush**：测量请求发出前先 `drop_cache` 清空 device+host，L2
   余量恢复为全容量；随后 cold 预热（主请求本身）、挤出、验证，整轮与之前
   实验留下的缓存残渣无关，**同一命令可重复执行**。
2. **硬预算闸门**：挤出前核算
   `host_used + fillers + warm ≤ host_total`，不满足直接拒绝并报出三个数
   （此时无论怎么挤都保不住 L2 落点），提示扩 L2（`--hicache-size` /
   `--hicache-ratio`）或改用 `write_through_selective`（filler 单次触达不到
   备份阈值，L2 占用为零）。`--no-cache-preflush` 不豁免该闸门。write_back
   部署下 filler 留在 device 不进 L2，该闸门偏保守但安全。

注意 preflush 会丢弃实例上的既有缓存（含之前实验的行）——需要保留现场时用
`--no-cache-preflush`，代价是落点受历史残渣影响。

**L3 残渣与 filler 行选择**：`drop_cache` 不清 L3。若 filler 行的 KV 还留在
Mooncake 里（此前实验写过），在 `prefetch_policy=wait_complete` 下每次 filler
请求都会把命中前缀**全量 load-back 进 host**——L2 消耗按发送 token 计而不是
按 device 新增计（实测 93% 命中的行：4.6K device 挤出量对应 64K L2 占用）。
因此：filler 行从 warm 窗口**向下**（行号递减）遍历——工具与历史实验都从
0 向上消耗，高行号最新鲜；单行命中率 ≥75% 直接跳过；每批发送前核算
`累计served + 本批 ≤ host_total − host_used`，越界即停（继续只会溢出 L2
并优先淘汰最老的 warm 副本）。三者在 report 中分别体现为 `rows_used` 降序、
`rows_skipped_cached`、`host_budget_exhausted`。

### achieved 结局码

`achieved` 只描述放置动作本身：`squeezed`（挤走量达成）/ `partial` / `failed` /
`nothing-to-squeeze`（device 本来为空）/ `dropped`（drop_cache 成功）。
**落点结论不在这里**——它属于下一发重放：tier 列给出 `host`/`storage`/`miss`，
那就是 KV 真正所在的位置。

### storage：drop_cache 下沉（只属于 SGLang + HiCache L3）

write_through 下 `--cache-layer storage` 不灌 filler：直接调用 control 的
`drop_cache`（SGLang `/flush_cache`，PD router 会广播到全部 worker），使 device
与 host 层同时失效，而 L3（Mooncake）不受影响——KV 只留在 storage（write_back
下自动改走挤+drop，见上）。默认 preflush 同样生效：主请求是 cold 全量 prefill
（测量可重复），落点证明由下一发不带 `--cache-layer` 的重放完成。vLLM 的
native offload 到 CPU 为止，没有 storage 层，直接拒绝。

### 全部层级都不命中时的排障

如果放置后的重放（不带 `--cache-layer` 的 A/B 第二步）在 write_through /
write_back 两种策略下都全量重算、tier 列从不出现 `host` 或 `storage`，说明
该部署的**下层数据通路**没有工作，而不是挤出算术的问题（算术由服务端确认的
新分配数背书）。按序检查：

1. 给 worker 加 `--enable-metrics`，看 `sglang:hicache_host_total_tokens` /
   `hicache_host_used_tokens`：total=0 或 used 恒 0 → host 池根本没分配成功；
2. 服务端日志搜 `KV subtree dropped without backup` /
   `write_back: backup failed`（host 空间不足或备份失败时逐树丢弃）；
3. 试改 `--hicache-io-backend`（本部署用 kernel + page_first 布局）；
4. 摘掉 `--hicache-storage-backend` 重启做隔离：host 命中恢复 → 是 L3 挂载
   路径的问题；仍不命中 → 引擎版本的 demote/host 检索缺陷；
5. L3（Mooncake）读侧：确认 storage master（本部署 127.0.0.1:50051）健康——
   本部署从未返回过一次 storage 命中。

### PD 分离与非 PD 分离

- 非 PD：直接探测 sglang/vLLM 实例，`/v1/completions` + token id。
- 未开 `--enable-cache-report` 的 sglang：completions 传输在这类部署上拿不到
  逐请求缓存明细（usage 里没有 `prompt_tokens_details`，实测请求级 extra 也
  无效），探测时自动切 `--api generate`（`/generate` 的
  `cached_tokens_details` 不受该开关影响）；
- PD（sgl-router）：`/server_info` 返回 `router_manager` 时自动读 `/workers`，
  选 **prefill worker** 作为 cache 状态来源（KV 留在 prefill 的 radix cache）；
  router 的 completions 会拒绝 token-id 数组（实测 422），工具自动切换
  `tokpress --api generate`（`/generate` + `input_ids`）；`drop_cache` 走 router
  的 `/flush_cache`（广播所有 worker）。decode worker 没有前缀缓存，不参与。

报告：`runs/kvpress-cache-layer-<label>-<stamp>.json`
（`kvpress.cache_layer/1`），包含请求层级、计划/filler 进度、drop_cache 审计、
回放样本（device/host/storage 明细）、before/after 状态和全部 warning。

## mooncake bench / mooncake purge：绕过推理栈直压 Mooncake

两个子命令让 kvpress 自己扮演引擎的客户端角色，直接对 Mooncake 集群做压测与清理。
`--endpoint` 仍然填推理引擎的 API 地址——它只被用来**定位** mooncake：detect 走一次
现有探测管线，由对应引擎的 adapter 从引擎自己暴露的配置里解析出 master 地址
（SGLang 读 `/server_info` 的 `hicache_storage_backend_extra_config`；vLLM 尽力从
`kv_transfer_config` 解析）。**端口是解析出来的，不是写死的**：50051（rpc）与
9003（admin/metrics）只是 Mooncake 的出厂默认值，解析链为
「引擎暴露的配置 → `--master/--metrics-port` 显式指定 → 出厂默认」，解析结果还会
用 `GET /health` 活体确认；引擎不暴露地址时（vLLM 常见）命令会明确提示改用
`--master HOST:PORT`。

```bash
# 压测：写 512 个 1MB 对象 + 回读校验，4 并发，前后各采一次 master 计数器
./kvpress mooncake bench --endpoint http://ai4090:30000/v1 --objects 512 --value-size 1mb --concurrency 4

# 按时长跑：每阶段 30 秒，读+写+存在性
./kvpress mooncake bench --endpoint http://ai4090:30000/v1 --seconds 30 --phases put,get,exist

# 清空：先不带 --yes 看计划（会打印当前 keys / mem / ssd 与影响范围）
./kvpress mooncake purge --endpoint http://ai4090:30000/v1
# 确认后执行（集群级破坏操作！）
./kvpress mooncake purge --endpoint http://ai4090:30000/v1 --yes
```

要点：

- **使用前提：在 mooncake master / 引擎所在节点上执行**。工具启动前会核对解析出的
  master 主机与本机的 hostname/IP 是否一致，不同机直接 exit 2。原因：段的 TE 端点
  常以 `localhost:PORT` 注册（sglang 默认 `LOCAL_HOSTNAME=localhost`），副本一旦
  落到这些段，跨机压测会全军覆没；即使注册干净，跨机测到的也是网络路径而非
  mooncake 本身。确要从别的机器跑（如段均以可路由地址注册、或有意测跨机带宽）用
  `--allow-remote` 显式越过。`mooncake purge` 同此前提（虽然它只走管理面 HTTP，
  远程也能执行——统一前提避免误操作扩散到错误的集群）。
- **读分层统计（DRAM vs SSD offload）**：读阶段报告附 `Read tier split` 表——offload
  命中数与取回耗时直接归因自 wheel 客户端自己的 fetch 日志行（每次 offload 读恰好一行、
  同步打印于调用内，经 fd 级捕获按阶段汇总，零额外 RPC），`DRAM = reads - offload`。
  注意：计数是精确的，分层延迟/吞吐是可加模型分解（DRAM 行吸收了 wheel 未记录的 offload
  额外开销，属上界；offload 行相应为下界；REST 通道无信号，表自动缺席）。
- **后端层放置镜像（NoF / DFS / DRAM）**：put 的副本放置默认**镜像引擎自己的
  `hicache_storage_backend_extra_config`**（`replica_num` / `nof_replica_num` /
  `dfs_replica_num`，经 `ReplicateConfig` 传给 `put_batch`），CLI 可用
  `--replica-num / --nof-replica-num / --dfs-replica-num` 覆盖；只指定后端层副本数时
  隐含 `replica_num=0`（与引擎的 nof/dfs-only 形态一致）。背景（2026-12-05 a100 实测）：
  引擎 `global_segment_size=0` 的 master 上 DRAM 总量为 0，wheel 默认放置（DRAM 副本）
  只能落进 bench 客户端自己挂的 segment，填满即被 master LRU 驱逐——8192×1MB 的压测
  实测 7292 个被驱逐、读取全部失败且被误标为 sha256 mismatch。镜像放置 + 下述三道
  防线让这类失败要么不发生、要么一眼可读。
- **容量预检**：开跑前用 master `/metrics` 的层级 gauge（DRAM / NVMe-oF / DFS 的
  allocated 与 total）核对 `objects × value_size` 是否放得下，放不下直接给出带数字的
  warning（含"减 objects 或改用后端层放置"的建议），不再让压测在驱逐泥潭里跑完。
- **放置预检（backend-tier preflight）**：请求了 NoF/DFS 副本时，正式压测前先用
  1 个 4KB probe put 验证数据面真能落到该层；失败立即抛出可操作的 BenchError——
  标准 PyPI wheel **编译时无 USE_NOF**（NoF 写返回 -800 "no initiator in this
  process"），DFS master 可能对普通客户端拒绝同步写（-1601 DFS_SERVICE_UNAVAILABLE）。
  这两种失败过去会表现为几千条逐 key 报错。
- **驱逐感知的完整性归因**：get/exist 失败不再一律标 "sha256 mismatch"——失败 key
  会用 `batch_is_exist` 复核（计时窗口之外，不污染延迟），absent → `evicted/missing`、
  存在但哈希不符 → `sha256 mismatch`；Integrity 表新增两行分类计数，且当 master
  eviction 计数增量与失败数吻合时，Warnings 直接给出"容量墙而非数据损坏"的结论。
- **层级可见性**：报告的 `Detected mooncake configuration` / `Master counters` /
  新增 `Storage tiers` 表会解析并展示 master 的 **NVMe-oF SSD 与 DFS 层**（此前只认
  Mem/SSD Storage 两段，TB 级数字还会触发解析 bug 截断后续字段——已修，`_SIZE_MULT`
  补全 t/p）；`/metrics` 的 `nof_segment_*{segment=...}` 逐命名空间明细一并入表。
  `Read tier split` 在放置为后端层专属时输出 `NVMe-oF (placement)` 行，否则沿用
  offload 日志归因，并在可用时采样 `get_offload_rpc_read_count()` 作为后端读计数佐证。
- **传输协议/设备镜像**：`setup()` 的 protocol 与 rdma_devices 默认取引擎暴露配置
  （nof 引擎常见 `protocol=rdma` + `device_name=mlx5_x`；此前设备位恒为空串，
  rdma master 下必然连不上），`--protocol / --rdma-device` 可覆盖。

### 案例：a100（10.128.58.20）的 NoF/DFS 后端 —— 宿主机能力边界（2026-12-05 实测）

该端点（sglang :19000，`sglang-nof-portable` 容器）当前挂 **NoF master
19771/19772**：`Mem Storage 0/0`（引擎 `global_segment_size=0`）+ `NVMe-oF SSD
1.4TB/10.9TB`（4 个 RDMA 命名空间，192.168.10.100/20.100:4420）+ 5600 万 keys；
更早（12-04 16:59 用户压测时）引擎挂的是 **DFS master 19781/19782**
（`DFS 26GB/12TB files=192`，`/datapool/mooncake_dfs_meta`，`dfs_replica_num=1`）。
在**宿主机**上用标准 PyPI wheel（`mooncake-transfer-engine-non-cuda 0.3.14`）实测：

| 目标层 | 结果 | 原因 |
|---|---|---|
| NVMe-oF | ✗ put rc=-800 | wheel 编译无 USE_NOF，"no initiator in this process"；引擎用的是自构建 `mooncake_transfer_engine-0.3.12.post1-cp312`（容器内，`MC_STORE_REGISTER_SPDK=1` + 大页） |
| DFS | ✗ put rc=-1601 | master 拒绝普通客户端同步写（DFS_SERVICE_UNAVAILABLE）；客户端本地挂载该路径亦被拒（UNABLE_OFFLOAD） |
| DRAM | △ | 只有 bench 客户端自己挂的 segment 可写（master DRAM 总量 0），测不到后端 |

宿主机 glibc < 2.38，自构建 cp312 wheel（需 GLIBC_2.38/GLIBCXX_3.4.32）在宿主机
无法 import；大页（~99GB free）与 NoF fabric 路由（enp141s0/enp186s0）宿主机都具备，
缺的只是兼容的 wheel 运行环境。**要压后端层：进引擎容器跑 bench，或在具备
USE_NOF 构建的节点上跑**；工具侧的放置镜像/预检/归因已就位，换对 wheel 即测得。

### NoF 压测配方（已在 a100 引擎容器内实测跑通，2026-12-05）

NoF 数据面对客户端有硬性要求（全部实测坐实）：**USE_NOF 构建的 wheel** +
SPDK 环境（`MC_STORE_REGISTER_SPDK=1` 等）+ **大页-backed 的注册缓冲**——
wheel 的 put_batch 暂存内存没进 SPDK 翻译表（rc=-800 "No translation for
ptr"），普通 malloc 页注册大页域会被 `ibv_reg_mr` 拒绝；且 NoF 副本的
`remove` 被租约/复制任务守卫拒绝（-706），清理必须 `force=True`。
工具已内置整条 **NoF 零拷贝路径**（`NofDataPath`）：MAP_HUGETLB 缓冲 →
`register_buffer` → `batch_put_from/batch_get_into` + ReplicateConfig，
与引擎集成层（`mooncake_nof_store.py`）同款调用形态；`batch_get_into`
按"读回字节数"判成功（实测成功返回 `[1048576]` 而非 0）。

```bash
# 在 a100 宿主机上（代码已在容器 /tmp/kvpress-bench）：
docker exec -w /tmp/kvpress-bench sglang-nof-portable \
  /opt/sglang/bin/python ./kvpress mooncake bench \
  --endpoint http://127.0.0.1:19000 \
  --objects 64 --value-size 1mb --segment-size 0 \
  --phases put_batch,get_batch,batch_is_exist
```

放置自动镜像引擎（`replica_num=0 nof_replica_num=1`，报告 placement 行
标注来源）；预检先投 1 个 probe key 验证 NoF 写路径；`--segment-size 0`
（纯客户端）可少一次 master segment 挂载 RPC。实测（2026-12-05）：
4 对象单发 put/get/exist 全 4/4（get sha256 全验通过，NoF 读 ~3ms/MB）；
64 对象批处理三相全 64/64（put 3.08ms/项、get 2.12ms/项），清理 64/64
（force remove），Read tier split 全部归因 `NVMe-oF (placement)`。

已知边界：① `--seconds` 计时模式暂不支持 NoF 放置（注册缓冲回收未实现，
显式拒绝）；② master 高负载下偶发 RPC 超时（task_poll_failed，实测为
瞬时现象，重跑即可）；③ 大页是消耗品——bench 客户端按
`并发×(value+batch×value)` 占用空闲大页，耗尽时预检前即报带指引的
BenchError（预留大页是管理员动作，工具只消费不配置）。
- **数据面双通道，自动降级**（`--transport auto|native|rest`）：

  | 通道 | 条件 | 说明 |
  |---|---|---|
  | **native** | 本机装得动 wheel。requirements 默认装 **`mooncake-transfer-engine-non-cuda`**：压测客户端只搬主机内存对象，不碰 GPU，no-CUDA 构建在无驱动的 Linux 上直接可用（CUDA 构建 `mooncake-transfer-engine` 与之同名同版本、互斥，仅当你想逐字节对齐引擎侧构建时才换装；两者都别装进引擎自己的环境） | `MooncakeDistributedStore`，与 SGLang 挂 HiCache 同款（requirements 已带 `mooncake-transfer-engine`，PyPI 仅 manylinux 轮子 cp310–cp314，故标了 `sys_platform == "linux"`，macOS 自动跳过安装） |
  | **rest** | 无 wheel，但集群有可连通的 Store REST 服务 | 纯 HTTP（`PUT /api/put` / `GET /api/get` / `GET /api/exist` / `DELETE /api/remove`），kvpress 端零额外依赖。服务由 wheel 自带，在**任意挂了 wheel 的机器/容器**上起一个即可：`python -m mooncake.mooncake_store_service --port 8080 --config <mooncake 配置>`；自动探测引擎主机与 master 主机的 8080（`--rest-url/--rest-port` 可显式指定） |

  两通道数值**不可互相比较**（REST 每操作多一次 HTTP+JSON 往返，且对象体上限
  100MB——服务侧 aiohttp 限制），报告会标注所用通道。REST 对象值走 JSON 文本，
  bench 因此使用 ASCII 值缓冲（native 同用，不影响校验）。两通道都不可达时
  exit 2，错误信息会列出探测过的候选与起服务的命令。
- **reader-only 直读现存量**：`--phases get,exist`（或 batch 读）不带写阶段时，自动改读
  集群**现有 keyspace**——经 master `GET /get_all_keys` 枚举（纯文本一行一键），随机抽样
  `--objects` 个键测读延迟/带宽；外部值不做 sha256（无法预知内容），以 found/misses 计
  在位率（miss 通常是驱逐竞态，不算失败）；全程零写入零删除，不碰别人的数据。适合
  「L3 已热、只想看读路径性能」的场景。
- `purge` 纯管理面 HTTP，任何平台可用（不需要 wheel，也不需要 REST 服务）。
- **stderr 噪声说明**：wheel 的 C++ 客户端在部分路径上**无条件打 INFO**（如每次 SSD
  offload 取回一行 `Time taken for batch_get_into_offload_object_internal`，
  real_client.cpp:9003），且该库副本不认 `GLOG_minloglevel`（store 副本认）。工具因此
  在压测期间做 **fd 级 stderr 转发**：全量原始日志存入报告旁的
  `runs/mooncake-bench-<label>-<stamp>.client.log`，终端只回显 WARNING/ERROR/FATAL 行
  （`--verbose` 恢复全显）；客户端 teardown 也被收纳进 sidecar。排查异常时先看这个
  文件，它比终端完整。另有偶发
  `W... Batch <id> is still busy; cleanup has been deferred`——传输引擎的 batch 句柄
  回收竞态（调用已返回、完成回调尚在收尾），后台线程每 100ms 自动补收，无数据影响、
  无泄漏、不影响报告数字；出现频率随并发与批量升高属正常。
- **管理面只读**：压测的监控全部来自 `GET /metrics` / `/metrics/summary` /
  `/get_segments_detail` 的前后快照 diff（keys、mem/ssd 用量、每秒 Put/Get 速率、
  逐出计数）。整个 mooncake 子命令里唯一的写路由是 purge 的
  `POST /api/v1/remove_all`，且只在 `--yes` 之后发出——**不带 `--yes` 永远只打印
  计划**。remove_all 会删除整个 keyspace 并通知所有在线客户端清掉本地与 SSD 盘上
  副本；若执行时没有任何在线客户端，盘上文件可能残留，报告会给出 `ssd_paths`
  的本机可见性检查结果。共享集群上请先确认没有别人在用这个 master。
- **bench 输出**（stdout Markdown + `runs/mooncake-bench-<label>-<时间>.md/.json`）：
  每阶段 ops / ok / fail、吞吐 ops/s 与 MB/s、延迟 mean/p50/p90/p95/p99/min/max
  （默认剔除前 10% 预热样本，`--warmup` 可调）、GET 全量 sha256 完整性、
  master 计数器 before→after diff。收尾默认删除本次写入的全部 key
  （`--keep-keys` 保留）。报告文件与 `run` 的 `tokpress-*` / `kvpress-*` 完全隔离。
- **批量阶段**：`--phases` 支持 `put_batch,get_batch,batch_is_exist`，**两种写法均可**（`batch_put/batch_get` 作为别名自动归一，报告统一用 wheel 原生名；各 wheel 版本拼写本就混用，方法解析器同样双写候选探测）。原生
  `put_batch/get_batch/batch_is_exist`，兼容 batch_*/*_batch 两种命名；REST 服务
  没有批量路由，批量阶段要求 native 通道）。`--batch-size`（默认 32）设定每次
  批量调用的对象数；键布局按整批轮转分配，除全局余数外每批都是满批。
  主表的批量阶段延迟是**按对象摊算值**（批耗时/批内对象数，与单操作列同单位可
  直接对比），另出「Batch detail」表给出整批延迟 mean/p50/p95/p99/max、批次数与
  items/s。读侧校验对批内每个对象逐一 sha256（整批任何一项缺失/失配计为整批
  失败并在错误样例中列出）。master `/metrics/summary` 快照里自带
  「Batch Requests (Req/Item 每秒)」计数段，可与报告交叉印证批量确实生效。
- vLLM 部署即使不支持 `control --include-storage`，`mooncake purge` 依然可用：
  它走的是 master 管理面，与引擎无关。

## 输出

`kvpress run` 的 console 报表分 4 大块：

1. `#### 1. 吞吐分析`：总 tokens/s、总 prefill tokens/s、总 decode tokens/s
   （按 wall 折算）+ 各自的 per-request 平均；per-request 表逐请求给出
   tokens/s、prefill tok/s、decode tok/s（含 total/avg 行）；
2. `#### 2. TTFT 时延分析`：per-request TTFT + n、mean、P50/P75/P95/P99、
   min/max；
3. `#### 3. 请求完成时间分析`：总完成时间（wall）+ per-request 完成时间
   （含状态与 error）+ 同一组分位数；
4. `#### 4. 命中率分析`：总命中率（token 加权）、分层命中（tier、请求数、
   cached tokens）、per-request 命中率与 **device / host / storage 各自的
   命中 token 数**。

分位数口径 P50/P75/P95/P99（p90 仍留在 JSON，报表不再展示）。

`tokpress` 自己的完整报告不会打到 console；需要细节时看结果文件，或加
`--verbose` 让探测与 telemetry 过程输出到 stderr。

`runs/kvpress-<label>-<stamp>.analysis.json`（`kvpress.analysis/1`）保留全部细节：

- `detection`：引擎、置信度、证据链、能力；
- `run.summary`：来自 tokspress 的原始汇总 + `result_path`；
- `attribution` / `attributions`：每请求 tier、token 数、confidence、证据；
- `cross_check`：SGLang 的指标交叉校验；
- `aggregate_cache`：vLLM 的聚合计数器增量；
- `telemetry.before/after`、`preflight`（确定性告警）、`warnings`。

## 已知边界

- 探测依赖非标准端点，引擎版本差异大；全部“存在才用”，失败 fail closed。
- 网关/混合后端只能给出低置信度并显式警告，不承诺“引擎均一”。
- 控制动作改变服务端状态，只在显式授权下执行。
- vLLM 的 `prompt_tokens_details` 是否出现取决于部署参数，报告会明确标注 unknown。

## run 的两段式前缀透传

`kvpress run --record-output-ids[=FILE]` 与 `--prefix-ids FILE`（可重复）是 tokpress 同名功能的开关：前者把引擎生成的 ids 记进结果（`=FILE` 用 `=` 绑定，还把 `{行号: ids}` 另写到该确切路径，供下一轮 `--prefix-ids` 直接引用），后者把 ids 文件里的前缀拼到每条数据集切片之后（详见 README_tokpress.md「三段式前缀」）。两者都要求 sglang 引擎（ids 的流式回吐靠它的 `return_token_ids`）。
