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

**报告口径与结构**（2026-12-06 rev3）：大类 = **三大收益类**——§2 TTFT
收益、§3 decode 收益、§4 端到端总收益；**类内按场景（手动模式按参数组合）
分子节**，每子节为**并发做行**的矩阵：TTFT 子节 = 时延矩阵 + prefill 吞吐
矩阵（tok/s · ×，wall 口径）+ 并发扫描图 + 判读行；decode 子节 = TPOT 矩阵
+ decode 吞吐矩阵 + 层间差结论；总收益子节 = 总时延矩阵 + 并发扫描图 +
结论。每大类开头有**跨场景对比图块**（参考并发 = 最低并发）。§1 摘要
（全并发范围区间 + 吞吐区间）→ §5 方法与口径 → §6 证据链。图表为纯 SVG
（暗色自适应、内联进 HTML）。加速倍数一律 **xx.xx×**（= 重算 ÷ 命中）。
`--render-only runs/<run>.json` 用当前版式重渲染历史运行（自动回填
TPOT/总时延；不触引擎，JSON 为事实源不改写）。

**注意**：监听所有 IP 意味着 `runs/` 全部实验产物对局域网可读，共享网络
请自行评估（防火墙/改端口/`--no-serve`）。

代表结果（`runs/e2e-ttft-benefit-20261204-144912.md`，51201×1，repeats=3，
全部归属 ✅）：recompute 11061ms → storage 664ms（+94.0%）→ host 316ms
（再 +348ms）→ device 222ms（再 +94ms）——边际收益递减。

注意：host/storage 安置默认 `drop_cache` 预清（`kvpress` 自带），
整条阶梯约 4~7 个请求轮，跑动期间勿在本集群并发其它负载。

## 场景模拟（token 画像六类典型负载）

场景表取自培训 deck 的「推理场景 Token 画像」（03/22）：上下文 = 平均输入
token，decode = 平均输出 token。

| id | 场景 | 上下文 | decode | 别名 |
|---|---|---|---|---|
| coding | 编程 (Coding) | 56,000 | 700 | 编程 / programming |
| agent | 智能体 (Agent) | 35,000 | 1,000 | 智能体 |
| chat | 多轮对话 | 3,000 | 350 | 多轮对话 / multi-turn |
| math | 数学推理 | 400 | 4,000 | 数学推理 / math_reasoning |
| doc | 文档理解 | 45,000 | 900 | 文档理解 / document |
| sci | 科学研究 | 60,000 | 5,000 | 科学研究 / research |

```bash
./e2e/cache_benefit.py --config ... --scenario coding,agent     # 指定场景
./e2e/cache_benefit.py --config ... --scenario all              # 等价于缺省
./e2e/cache_benefit.py --config ...                             # 缺省 = coding × 并发 1/2/4/8
./e2e/cache_benefit.py --config ... --scenario coding --concurrency 4   # 场景 × 并发组合
```

规则：

- **场景与长度参数互斥**：`--scenario` 与 `--prompt-tokens` / `--decode-tokens`
  同时出现直接报错（场景自带上下文与 decode 长度）；`--concurrency` **可以**
  与场景组合（缺省并发扫描 **1/2/4/8**，`--concurrency` 可覆盖）。
- **缺省只跑 coding**：命令行既无场景也无长度/并发参数时，只跑 coding
  × 并发扫描 1/2/4/8（4 组合，分钟级起步），repeats 1；六场景全遍历需显式
  `--scenario all`（18 组合、数百轮，小时级）。报告按场景组织
  （三大收益为子分类，见「报告口径与结构」）。
- **手动模式**：给了任一长度/并发/输出参数即回到手动扫描（默认 51201 tok
  × 并发扫描 × 8 tok），逗号列表语义与旧版一致。
- **结构性跳过**：引擎 `server_info.chunked_prefill_size`（detect 实时读取，
  可用 `--tier-threshold` 覆盖）决定 host/L3 匹配下限——页对齐后上下文低于
  它的 cell（如 ai4090 上的 math 400、chat 3000）**跳过 host/L3 的放置与
  命中轮**（放置成功也永远测不到命中，12-04 的 8192 教训），报告行标
  `—`（结构性）并在「未测原因」列注明；device 轮不受影响，归属门禁照常。引擎未暴露
  该字段时结构性跳过关闭，短上下文的未命中仍由门禁捕获。
- **读侧匹配规则（2026-12-05 探针实验，8 点）**：host/L3 命中覆盖 =
  对齐前缀中「命中请求自身最后一个 prefill chunk 之前」的全部——
  `match = 8192×(⌈aligned/8192⌉−1)`（16384→8192、17408→16384、
  10240/11264/12288→8192、8128→0；host/storage 同规则）。唯一例外：
  768-token 尾块（8960）两次复现全量匹配（疑小尾节点并入备份链）。
  含义：结构性跳过（aligned<chunk 必 miss）正确；阈值之上贴近 chunk 的
  prompt 命中是部分覆盖（末 chunk 始终重算），阶梯 TTFT 是真实值。
- **容量门禁降级**：host 放置是**驻留语义**（warm+fillers 必须容得下），
  引擎预算门禁拒绝时（如 ai4090 host_total 1.31M 上 conc 8×56k）该层命中
  轮跳过、行标 `—（容量门禁）`——优雅降级而非中断；降 `--concurrency`
  可解锁。storage 放置是 **L2 中转语义**（kvpress 2026-12-06 起 host 容量
  不再拒绝，页流经过 L2 进 L3），其上限是 L3 容量，由归属门禁的 tier
  实测证明。
- **place-storage 快捷路径**：挤 storage 只需 filler 填满 **HBM**（一个
  device 池）——warm 被逐出 device 的写回 ack 已把 KV 链式备份进 L3，host
  不需要灌满（filler 也不该灌到 host，多灌只会加重 L3 写压力）。阶梯据此
  做了运行时优化：同 cell 本轮 place-host 回执 `squeezed` 时，place-storage
  退化为一次 `drop_cache`（~20s，省一整次冷重算 + filler 灌入 + 备份等待；
  高并发长上下文单 cell 可省 10–15 分钟），JSON 记 `storage_shortcut_repeats`；
  host 放置失败/跳过/结构性跳过的 cell 仍走全量 transit 路径。storage hit 轮
  照常以归属 tier 证明 L3 有货，快捷路径若判断错误会暴露为 ⚠ 而非静默。
- **运行时长**：decode 长度参与每一轮（miss/warm/device/place/命中都解码），
  sci 的 5,000 token × 8 并发 × 7 轮是小时级 cell；做全遍历前先用
  `--dry-plan` 看步数、按场景子集拆分。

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
