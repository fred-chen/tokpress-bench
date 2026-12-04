# e2e — 核心工具之上的端到端测试

系列脚本：每个都是**黑盒**——只通过 `./kvpress` / `./tokpress` CLI 驱动真实
推理引擎端点（不 import kvpress 内部模块，内部重构不影响它们），
产出控制台摘要 + `runs/e2e-<name>-<stamp>.md/.json/.html` 三件套报告。

## #1 `cache_benefit.py` — 缓存层收益阶梯（TTFT + 端到端吞吐）

测 storage / host / HBM(device) 命中相对**重算**的 TTFT 收益，每层相对
**上一层**的边际收益（收益递减验证），以及报告末尾跨全部扫描点的
**端到端 prefill tok/s 与 decode tok/s 收益**（服务端 wall 口径，相对重算
的 ×倍数）。一个脚本跑完三维扫描：`--prompt-tokens` × `--concurrency` ×
`--decode-tokens`，均为逗号列表（默认 51201 / 1 / 8）。
（原名 ttft_benefit.py，2026-12-04 更名，因已不止 TTFT。）

每个 repeat 以 `control drop_cache --include-storage` 起步——device + host +
L3（Mooncake）全部 KV 键清空，因此重算轮是**真冷**，同一批 dataset rows
可以在所有扫描点、所有 repeat 之间安全复用（无需换 offset）。

轮次协议（与培训 deck 的方法一致，每个数字可追到一次服务端确认响应）：

| 场景 | 轮次 | 预期归属 |
|---|---|---|
| recompute | `drop_cache --include-storage` → `run`（cold 首发） | `miss` |
| device hit | 独立预热轮（零等待）→ `run` | `device` |
| host hit | `run --cache-layer host`（挤层安置）→ `run` | `host` |
| storage hit | `run --cache-layer storage`（按写策略安置）→ `run` | `storage` |

测量轮**不带任何 flag**、同 rows 同参数——屏幕上 TTFT 的变化就是证据；
每轮用 analysis JSON 的 `attributions[].tier` 做归属门禁，错位即 ⚠
（`--strict` 直接非零退出）。

每个 (长度 × 并发 × decode) 组合跑完整阶梯，各自出收益汇总；报告含
跨组合 TTFT 总览矩阵与吞吐收益总表。透传区不能再放 `--prompt-tokens /
--num-requests / --decode-tokens`（与扫描维冲突，脚本直接拒收）。

```bash
./e2e/cache_benefit.py --config experiments/ttft-benefit-ai4090.toml        # 51201×1×8
./e2e/cache_benefit.py --config ... --prompt-tokens 16384,51201,200000      # 长度扫描
./e2e/cache_benefit.py --config ... --concurrency 1,4                       # 并发扫描
./e2e/cache_benefit.py --config ... --decode-tokens 1,64,256                # decode 扫描
./e2e/cache_benefit.py --config ... --repeats 3 --strict                    # 3 轮取中位
./e2e/cache_benefit.py --config ... --dry-plan                              # 只打印计划
./e2e/cache_benefit.py --config ... --layers host,storage                   # 子集
```

**HTML 汇报与报告中心**：跑完后自动生成同名 `.html`（总览矩阵、收益表、
吞吐表、证据链的深色/自适应页面）+ 刷新 `runs/index.html` **报告中心**，
并以 `python3 -m http.server --bind 0.0.0.0`（默认端口 8388，`--serve-port`
可改，`--no-serve` 关闭）在 `runs/` 上起一个**脱离脚本存活**的报告服务器：

- **`http://<host>:8388/` = 报告中心**：最近一次运行整页内嵌（含本次
  md/json 下载按钮与独立页链接），下方是**历史结果表**（新 → 旧）：每次
  运行的 stamp、endpoint、扫描参数（len×conc×dec）、repeats、归属门禁
  状态（✅ n/n 或 ⚠ 失败轮数）、查看（HTML/MD）与下载（md/json）链接
  ——覆盖 cache-benefit 系列与其前身 ttft-benefit 的全部历史报告；
- 每次运行自己的 `.html` 顶部有"返回报告中心"回链与本次产物下载按钮；
- 控制台打印报告中心与本次独立页的 127.0.0.1/局域网 URL；
- 端口上已有本服务器时直接复用；被其它程序占用则顺延端口。

**报告口径**（2026-12-05 起）：TTFT 收益列用**负号**表示降低（如
`-10839.1 ms`），倍数收益一律 **xx.xx×**（加速倍数 = 重算 TTFT ÷ 命中
TTFT），不再使用百分比。

**注意**：监听所有 IP 意味着 `runs/` 全部实验产物对局域网可读，共享网络
请自行评估（防火墙/改端口/`--no-serve`）。

代表结果（`runs/e2e-ttft-benefit-20261204-144912.md`，51201×1，repeats=3，
全部归属 ✅）：recompute 11061ms → storage 664ms（+94.0%）→ host 316ms
（再 +348ms）→ device 222ms（再 +94ms）——边际收益递减。

注意：host/storage 安置默认 `drop_cache` 预清（`kvpress` 自带），
整条阶梯约 4~7 个请求轮，跑动期间勿在本集群并发其它负载。

## 环境前提（首跑教训，2026-12-04）

1. **device 命中归属依赖 cache-report**：服务端未开
   `--enable-cache-report` 时，completions 响应的 `usage` 没有
   `prompt_tokens_details.cached_tokens`，device-hit 轮会被判成 `miss`
   并触发归属门禁。ai4090:30000 于 2026-12-04 14:01 实测已带该 flag
   （device/hot 归属 `sglext.cached_tokens_details` 验证通过）。
   kvpress 现在每条命令都实时探测引擎（检测缓存已移除，2026-12-04），
   中途重启/换配置立即生效，无需 refresh 参数。
2. **drop_cache 不能与进行中的请求并发**：引擎在忙时对 `/flush_cache`
   返回 HTTP 400 "Flush cache failed"。e2e 脚本是集群上唯一写入者时
   不要并发跑两个 e2e / bench；撞上就等前一个跑完。
3. **前缀长度下限**：页对齐后的前缀若低于 chunked_prefill_size（本机
   8192），host/L3 安置成功但测量轮不匹配、全按重算计（12-04 的 8192
   教训）。脚本对 <256 直接拒收，建议扫描值 ≥ 16384。
4. **`--include-storage` 是全局清理**：清空 Mooncake 里所有 KV 键
   （不只本次 rows），跑前确认集群没有别人依赖 L3 数据。
5. **L3 purge 是异步的且有竞态**：`drop_cache --include-storage` 返回
   200 后 master 侧 remove_all 仍可能数十秒不生效；上一 cell 存储轮的
   异步备份/SSD 迁移还可能复活键（12-04 实测：purge 后 2s、20s 的 miss
   轮都仍 storage 命中，≥30s 空闲后才是真冷）。阶梯因此内置自愈：
   miss 轮归属异常 → 加等 30s → 重 purge → 重跑（上限 2 次），归属
   门禁与 `--strict` 兜底；被取代的污染尝试只进证据链（不参与聚合）。
