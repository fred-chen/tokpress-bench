# e2e — 核心工具之上的端到端测试

系列脚本：每个都是**黑盒**——只通过 `./kvpress` / `./tokpress` CLI 驱动真实
推理引擎端点（不 import kvpress 内部模块，内部重构不影响它们），
产出控制台摘要 + `runs/e2e-<name>-<stamp>.md/.json` 双报告。

## #1 `ttft_benefit.py` — 纯 TTFT 收益阶梯

测 storage / host / HBM(device) 命中相对**重算**的 TTFT 收益，以及每层相对
**上一层**的边际收益（收益递减验证）。一个脚本跑完整条阶梯。

每层的轮次协议（与培训 deck 的方法一致，每个数字可追到一次服务端确认响应）：

| 场景 | 轮次 | 预期归属 |
|---|---|---|
| recompute | `control drop_cache` → `run`（cold 首发，同时为 device 预热） | `miss` |
| device hit | 紧接同 rows 再 `run` | `device` |
| host hit | `run --cache-layer host`（挤层安置）→ `run` | `host` |
| storage hit | `run --cache-layer storage`（按写策略安置）→ `run` | `storage` |

测量轮**不带任何 flag**、同 rows 同参数——屏幕上 TTFT 的变化就是证据；
每轮用 analysis JSON 的 `attributions[].tier` 做归属门禁，错位即 ⚠
（`--strict` 直接非零退出）。

```bash
./e2e/ttft_benefit.py --config experiments/sglang-ai4090.toml            # 完整阶梯
./e2e/ttft_benefit.py --config ... --repeats 3 --strict                  # 3 轮取中位
./e2e/ttft_benefit.py --config ... --dry-plan                            # 只打印计划
./e2e/ttft_benefit.py --config ... --layers host,storage                 # 子集
./e2e/ttft_benefit.py --config ... -- --decode-tokens 8                  # 透传 run 参数
```

首次正式报告（`runs/e2e-ttft-benefit-20261204-144912.md`，repeats=3，
51201 tokens，offset 301/313/325，全部归属 ✅）：
recompute 11061ms → storage 664ms（+94.0%）→ host 316ms（再 +348ms）→
device 222ms（再 +94ms）——边际收益递减。

注意：host/storage 安置默认 `drop_cache` 预清（`kvpress` 自带），
整条阶梯约 4~7 个请求轮，跑动期间勿在本集群并发其它负载。

## 环境前提（首跑教训，2026-12-04）

1. **device 命中归属依赖 cache-report**：服务端未开
   `--enable-cache-report` 时，completions 响应的 `usage` 没有
   `prompt_tokens_details.cached_tokens`，device-hit 轮会被判成 `miss`
   并触发归属门禁。ai4090:30000 于 2026-12-04 14:01 实测已带该 flag
   （device/hot 归属 `sglext.cached_tokens_details` 验证通过）。
   注意 detect 有 30 分钟缓存：服务端中途重启换配置，跑前
   `./kvpress detect --endpoint … --refresh` 刷一下。
2. **drop_cache 不能与进行中的请求并发**：引擎在忙时对 `/flush_cache`
   返回 HTTP 400 "Flush cache failed"。e2e 脚本是集群上唯一写入者时
   不要并发跑两个 e2e / bench；撞上就等前一个跑完。
