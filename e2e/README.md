# e2e — 核心工具之上的端到端测试

系列脚本：每个都是**黑盒**——只通过 `./kvpress` / `./tokpress` CLI 驱动真实
推理引擎端点（不 import kvpress 内部模块，内部重构不影响它们），
产出控制台摘要 + 数据文件 `runs/e2e-<name>-<stamp>.json`（外加 `.md` 文本
存档与按场景结果文件）；展示统一走观察器页，**每次运行不再生成单独的 HTML**。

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

**报告中心与观察器**：跑完刷新 `runs/index.html` **报告中心**与各系列观察器
页，并以自带的 `e2e/report_server.py`（`http.server` 子类；目录请求按磁盘现况
即时重建，手删/改名数据文件后刷新即真实；默认端口 8388，`--serve-port` 可改，
`--no-serve` 关闭）在 `runs/` 上起一个**脱离脚本存活**的报告服务器：

- **`http://<host>:8388/` = 报告中心**：数据文件索引（一行一个运行，
  最新在前，带排序/筛选），点一行进对应系列观察器页并预选该文件；
- 每次运行不再产自己的 `.html`：跑完打印的查看 URL 就是观察器深链
  （`capacity-index.html?run=<file>` / `cache-benefit.html?run=<file>`），
  图表和表格全部由观察器页从 JSON 现场绘制；历史上的每场独立页仍可直接
  访问文件路径，但已无入口引用，想清掉直接删即可；
- **按场景的结果文件**：每次运行产出**每个场景一份结果 JSON**，文件名带
  场景名：`runs/e2e-capacity-<运行名>-<场景>.json`；M+N 混跑时运行名段携带
  完整组合（`...-<A>+<B>-<A>.json` 与 `...-<A>+<B>-<B>.json`），一眼看出
  哪些文件同属一场、各装哪个场景，payload 里同步记录 `scenario_set`。
  横跨场景的合并 bundle 已取消：`--resume <stamp>` 会把一场的所有场景文件
  合并成整体续跑、写回同一族文件；对旧 bundle 执行 `--render-only` 即完成
  迁移（生成按场景文件并移除旧合并文件与旧 md）；
- 控制台打印报告中心与本次运行深链的 127.0.0.1/局域网 URL；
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

## 报表页：数据与展现分离（两个脚本共用）

两个系列的 HTML 都不再内嵌任何一次运行的数据，页面一开始是空的：

| 页面 | 由谁刷新 | 用法 |
| --- | --- | --- |
| `runs/index.html`（`/`） | 两个脚本都会刷新 | **文件索引**：一行一个数据文件，默认最新在前；有排序按钮（最新/最早/文件名/按系列）、系列筛选和文本搜索。**点一行就进入该文件对应系列的页面**（`?run=` 预选），不需要先选"容量"还是"收益" |
| `runs/capacity-index.html`（别名 `capacity-viewer.html`） | `capacity_sweep.py`（每次跑完 / `--render-only`） | 缓存扩容性能数据浏览器：勾选 `runs/e2e-capacity-*.json`（可多选对比） |
| `runs/cache-benefit.html`（别名 `benefit-viewer.html`） | `cache_benefit.py`（每次跑完） | 缓存收益阶梯数据浏览器：勾选 `runs/e2e-cache-benefit-*.json`（可多选对比） |

- 页面本体由 `e2e/viewer.py` 生成，**不含数据**；清单是
  `runs/report-catalogue.json`（每次运行后重写，旧的 `cmp-*` 不进去，
  因为它是一组 facet 而不是 cells）。首页与系列页都在浏览器里 `fetch()`
  这份清单；选中文件后再取对应的 JSON 就地画表/画图。
- 首页是**单选**语义（点一行 = 打开一个文件，跳到它的系列页）；要多个
  文件同图对比，就在落地的那一页继续勾选。
- 一次可以选多个文件：**每个系列一种颜色**（同一部署的不同运行也会各自分到
  一种颜色），图例里能直接对上每条线。
  所以「这次和上次比」「有 L2 和没 L2 比」都不需要另行生成对比报表。
- 一次运行只产数据（每场景一份结果 JSON + 同名 `.md` 文本存档与图表 svg）：
  观察器页就是唯一渲染器，完成 URL 即深链
  `capacity-index.html?run=<file>` / `cache-benefit.html?run=<file>`。
- 必须走 `http.server`（根目录 `runs/`）：`fetch()` 同源，`file://` 打不开
  JSON。跑完脚本会自动起/复用服务器并打印地址。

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

- **`--scenario` 的两种写法可混用**：预定义场景名（`coding` / `agent` /
  `chat` / `math` / `doc` / `sci`，接受中文名与别名、`all`）**以及自定义规格
  `<prompt>+<decode>`**，例如 `--scenario coding,56001+700` 跑「编程场景 + 一
  个 56001 token 前缀 / 700 token 输出的自定义负载」。横杠前是 prompt 长度、
  横杠后是 decode 长度（prompt 须 ≥256）。自定义规格与场景共用同一套轮次协议
  与报表分面，其负载名为 `自定义 56001×700 tok`；它产生的格名与手动模式
  （`--prompt-tokens 56001 --decode-tokens 700`）**完全一致**（`len56001xc1
  xd700`），所以两种写法可互相替代、也可与场景混排。解析实现在
  `cache_benefit.parse_unit_tokens`，`capacity_sweep` 直接复用它，两个脚本
  接受的写法严格相同。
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

## #2 `capacity_sweep.py` — 场景 × 并发曲线（直跑；`--no-warmup` 全量重算）

回答的问题：HBM 容量有限。并发请求各带**不同**前缀时，工作集一旦超过引擎装
得下的量，后排请求只能整段重算。脚本在**你自己配好的引擎**上沿并发梯子跑一
条曲线（每请求平均 TTFT、decode 速度、端到端时间），要跨配置对比就改引擎参
数再跑一场，在观察器页把多场叠成一张图。

> 分层模式（`--tiers`）已移除：它要求脚本替引擎假装不同硬件配置，而真实的
> 层级对比用改引擎配置 + 多场叠加更诚实。**旧的分层 payload 依然可以
> `--render-only` 重渲染、在观察器页照常查看**——只是不再能生产。

**默认形状：一次预热、一次记录**（`--turns 2`）。每个负载一条链：一次冷重置
（`drop_cache --include-storage`）之后按并发升序，每档先跑**第 1 轮预热波**，
再跑**记录轮**（第 2..K 轮，`--num-requests C` 一次提交、全部在飞，按行降序
入场以保住上一轮留下的驻留尾部）。格与格共用同一次冷重置——前一格留下的只
是同会话的等深/更深副本，不改变命中深度；报告的「波次来源」列写出每格的链
与继承。

**三段式轮次模型**（`--new-prompt-tokens L`，默认 0）。第 t 轮发出的 prompt
由三段拼成：**[初始前缀 M] ⊕ [上一轮引擎实际回吐的 N 个 token（链式 ids 文件
回放）] ⊕ [L 个新增提示词 token]**——新增段从数据集行里 M+N 之后的位置起
**连续取段**（引擎回吐不占数据集位置），一轮比一轮长 `N+L`。L=0 是纯回答续
写；L>0 就是真实的多轮对话/agent/coding 形状：每一轮都带着上一轮的回答与新
的用户输入（工具结果、diff、追加问题）。**报告数字 = 第 2..K 轮的均值**
（第 1 轮只预热不计入；逐轮原值在 `rounds_detail` 与 §9 逐轮明细表，payload
记录 `new_prompt_tokens`，文件名带 `+nL` 段）。`--resume` 对 L 变化直接拒
跑——前缀形状不同的两套格子不在同一条曲线上。

**`--no-warmup`：不预热的全量重算**。每档一次冷重置（+引擎挂了 L3 时波前
`clear_storage`）之后直接跑一批发自数据集的新请求，**每个 prompt token 都
现算**，没有任何预热轮（`--turns` 收敛为 1）。任何命中都说明重置没做干净，
按污染处理。预热阶梯和全量重算阶梯是两条不同的曲线，`--resume` 跨不过去
（口径闸门直接拒）。

单请求超时默认 **3600s**（kvpress 的 `--timeout`；600s 太短，会把"慢"误判成
"挂死"）。`--request-timeout 180` 可把所有 kvpress 调用的超时临时调小：挂死
的请求**快速失败**（整波 wall 停在 180s 并标 †），代价是「慢但有效」的请求也
可能被判失败——只在确实有挂死问题时用。

**引擎现状**：容量来自一次只读探测（`server_info.max_total_num_tokens` =
HBM、`/metrics sglang:hicache_host_total_tokens` = L2、mooncake 上报 = L3），
写进 §0 作为记录，**不折算、不限制任何波次**。直跑报告只陈述引擎自己说的
命中层级（device/host/storage），不下"哪一层是瓶颈"的结论——那是多场叠加后
人来做的事。

**污染与归属**：测量波里若某行（本该从未算过）报命中，判为污染——自动重新
purge、整链重跑（最多 3 次尝试），修不干净就带 ⚠ 标记把数据照写（数据是量
出来的）；`false_hits` 与重试次数进 payload 与 §5。引擎没回缓存字段时每次
归因都是"无法证明"，默认在第一格就中止（跑了也只会交付空报告），
`--allow-unproven` 保留旧行为继续跑并把格标记出来。

产物与 `--resume`/`--render-only` 的按场景文件契约见上文「报表页」一节
（每个场景一份结果 JSON，M+N 组合进运行名段）。

**采样点不用猜**：`kvpress detect --endpoint … --prompt-tokens M
--decode-tokens N [--turns K] [--new-prompt-tokens L]` 会按**现测的层级容量**
算出每层的饱和并发 `K_tier = floor(safety × 累计容量 ÷ 末轮足迹)`（足迹 =
三段式模型的末轮前缀 + 本轮回吐，与报告 §0 的 K 线同源），并给出推荐并发梯
子：**每层收益区间 (K_前一层, K_该层] 内至少 3 个点、每个饱和点前后各一个**
（拐点两侧都有样本才能看出斜率），最后一个有限饱和点之后**仍保持至少 3 个
递远探针**（退化段的斜率也要量得出来）。**L3 一律按无界开放空间处理**——
真实容量不折算、不建模（引擎不报、后端配置也不算数），命中区间取
`(K_host, ∞)` 开区间，区间内按等比递远放 3 个探针，步长翻倍，撞到
`--max-concurrency` 时 note 说明实际放进了几个。`--json` 里整段在
`recommend` 键下，`concurrency` 列表可直接喂 `--concurrency`。

场景名同样可用：`--scenario coding`（或 agent/chat/math/doc/sci、中文别名、
自定义 `M+N` 形如 `8193+128`）自动填 M/N——`kvpress detect` 与 `kvpress run`
都认这个参数，表与 capacity_sweep 同源（cache_benefit 的 SCENARIO_TABLE），
显式 `--prompt-tokens/--decode-tokens` 优先于场景，run 里场景顶掉 TOML 值会
在 stderr 说明。

```
# 先让 detect 按引擎现状给一条推荐梯子（几何用场景名或 M+N 给）
./kvpress detect --endpoint http://ai4090:30000 --scenario coding --turns 2
# → points 1,3,4,5,11,12,13,18,30 …（直接抄进 --concurrency）

# 现状引擎跑一条默认梯子（10 档并发 × 场景负载，每场自动起报告服务器）
./e2e/capacity_sweep.py --config configs/x.toml --scenario coding --turns 2

# 手选长度与并发
./e2e/capacity_sweep.py --config ... --prompt-tokens 8193,32001 \
    --decode-tokens 128 --concurrency 1,4,8,16,32

# 不预热：每个并发点全量重算的基线曲线
./e2e/capacity_sweep.py --config ... --scenario coding --no-warmup

# 崩溃/中断后：按 stamp 合并该场全部场景文件续跑（只跑缺的格）
./e2e/capacity_sweep.py --config ... --scenario coding --turns 2 --resume 20261210-183643

# 零引擎流量：看计划（格数、链、冷重置次数、预计时长）
./e2e/capacity_sweep.py --endpoint http://h:30000 --dry-plan --scenario coding

# 旧 payload 重渲染（含已移除的分层时代的运行；不再发任何请求）
./e2e/capacity_sweep.py --render-only runs/e2e-capacity-<运行名>-<场景>.json

# 跨配置对比的正确姿势：
# 1) 现状跑一场；2) 改引擎参数再跑同一条网格（--run-label 起个名）；
# 3) 打开 http://127.0.0.1:8388/ 勾选两场，曲线表格就地叠画。
```

## 环境前提（首跑教训，2026-12-04）

1. **device 命中归属依赖 cache-report**：服务端未开
   `--enable-cache-report` 时，completions 响应的 `usage` 没有
   `prompt_tokens_details.cached_tokens`，device-hit 轮会被判成 `miss`
   并触发归属门禁。ai4090:30000 于 2026-12-04 14:01 实测已带该 flag
   （device/hot 归属 `sglext.cached_tokens_details` 验证通过）。
   kvpress 现在每条命令都实时探测引擎（检测缓存已移除，2026-12-04），
   中途重启/换配置立即生效，无需 refresh 参数。
2. **没挂 L2/L3 的引擎是"直跑"的引擎，不是"分层"的引擎**：这类端点上
   `/hicache/storage-backend/clear` 返回 **HTTP 400**（"not enabled"）。那是**没
   有这一层**，不是失败——`drop_cache --include-storage` 现在会打印
   `storage:  skipped -- no L3 storage backend is attached` 并继续（2026-12-09
   一次 a100 直跑因为把 400 当致命错误，在 flush 已经成功之后被整体杀掉）。
   引擎没有的层，计划里就**不生成**对应的清理步骤，也不会因此报错。
3. **drop_cache 不能与进行中的请求并发**：引擎在忙时对 `/flush_cache`
   返回 HTTP 400 "Flush cache failed"。e2e 脚本是集群上唯一写入者时
   不要并发跑两个 e2e / bench；撞上就等前一个跑完。
4. **前缀长度下限**：页对齐后的前缀若低于 chunked_prefill_size（本机
   8192），host/L3 安置成功但测量轮不匹配、全按重算计（12-04 的 8192
   教训）。脚本对 <256 直接拒收，建议扫描值 ≥ 16384。
5. **`--include-storage` 是全局清理**：清空 Mooncake 里所有 KV 键
   （不只本次 rows），跑前确认集群没有别人依赖 L3 数据。
6. **L3 purge 是异步的且有竞态**：`drop_cache --include-storage` 返回
   200 后 master 侧 remove_all 仍可能数十秒不生效；上一 cell 存储轮的
   异步备份/SSD 迁移还可能复活键（12-04 实测：purge 后 2s、20s 的 miss
   轮都仍 storage 命中，≥30s 空闲后才是真冷）。阶梯因此内置自愈：
   miss 轮归属异常 → 加等 30s → 重 purge → 重跑（上限 2 次），归属
   门禁自己兜底（修不干净就带 ⚠ 照写）；被取代的污染尝试只进证据链
   （不参与聚合）。
7. **重启过引擎就别信 `--dry-plan` 的默认容量**：`--dry-plan` 按设计不发请求，
   容量取自 `runs/` 里**最近一份**该端点的 detect——刚挂上/刚拆掉 L2 的话，那份
   缓存还是重启前的硬件，计划会按不存在的层来算（2026-12-09 实测：端点重启后
   新挂了 L2，计划吃的仍是 40 分钟前的无 L2 快照）。加 `--refresh-detect` 就是**只读地现问一次**（GET
   `/server_info` + `/metrics`，照样不发推理请求），`# capacity : live detect`
   那行会告诉你它用的是现探的还是一份缓存（缓存名带时间戳，一眼能看出多旧）。
