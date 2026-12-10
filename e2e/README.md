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
- **按场景的数据切面**：每次运行（以及每次 `--render-only` 重渲染）还会写
  `runs/e2e-capacity-<运行名>-<场景>.json`——每个负载一份、文件名含场景名，
  `cells` 只含该负载，`split_of` 指回正身 bundle。中心页把切面从列表里跳过，
  `--resume`/`--render-only` 拒收切面（补跑与对比永远认完整 bundle）；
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

## 报表页：数据与展现分离（两个脚本共用）

两个系列的 HTML 都不再内嵌任何一次运行的数据，页面一开始是空的：

| 页面 | 由谁刷新 | 用法 |
| --- | --- | --- |
| `runs/index.html`（`/`） | 两个脚本都会刷新 | **文件索引**：一行一个数据文件，默认最新在前；有排序按钮（最新/最早/文件名/按系列）、系列筛选和文本搜索。**点一行就进入该文件对应系列的页面**（`?run=` 预选），不需要先选"容量"还是"收益" |
| `runs/capacity-index.html`（别名 `capacity-viewer.html`） | `capacity_sweep.py`（每次跑完 / `--render-only`） | 缓存扩容性能数据浏览器：勾选 `runs/e2e-capacity-*.json`（可多选对比） |
| `runs/cache-benefit.html`（别名 `benefit-viewer.html`） | `cache_benefit.py`（每次跑完） | 缓存收益阶梯数据浏览器：勾选 `runs/e2e-cache-benefit-*.json`（可多选对比） |

- 页面本体由 `e2e/viewer.py` 生成，**不含数据**；清单是
  `runs/report-catalogue.json`（每次运行后重写，`--compare` 产物不进去，
  因为它是一组 facet 而不是 cells）。首页与系列页都在浏览器里 `fetch()`
  这份清单；选中文件后再取对应的 JSON 就地画表/画图。
- 首页是**单选**语义（点一行 = 打开一个文件，跳到它的系列页）；要多个
  文件同图对比，就在落地的那一页继续勾选。
- 一次可以选多个文件：**每个系列一种颜色**（同一部署的不同运行也会各自分到
  一种颜色），图例里能直接对上每条线。
  所以「这次和上次比」「有 L2 和没 L2 比」不再需要 `--compare` 重新出报表。
- 静态的 `e2e-capacity-<stamp>.html` 仍作为存档产物保留，页首有
  「在数据浏览器里打开（可与其他运行对比）」，链接是
  `capacity-viewer.html?run=<file>` / `benefit-viewer.html?run=<file>`，
  打开即预选该文件。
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

## #2 `capacity_sweep.py` — 场景 × 并发曲线（默认直跑；`--tiers` 做分层部署对比）

回答的问题：HBM 容量有限。并发请求各带**不同**前缀时，工作集一旦超过某一层
能装的前缀数，装不下的请求在真实部署里只能整段重算。**默认跑的是直跑曲线**
（场景 × 并发，不感知任何层级配置）——脚本的基本用法就是让你在**自己改好的引擎
配置**下跑出曲线，再用 `--compare` 把多次运行合成一张图。`--tiers` 是另一件
事：在**已经挂好 L2/L3 的引擎上**，一次自动化地实测出几种部署各自的表现，
省掉"改引擎配置 → 重启 → 再跑一遍"。每请求平均 TTFT 陡升、端到端变长、decode
被队列拖慢；HBM 饱和之前这些拐点都不会出现——几条线本来就该重合。

**一条 `--tiers` 值 = 一种部署，写成「HBM + 它有的层」**（HBM 永远在，不能抛开）：

| `--tiers` 取值 | 部署含义 | K（预热行数） | 命中的层 | 现在能跑吗 |
|---|---|---|---|---|
| `device` | 只有 HBM | HBM ÷ 每请求 KV | device | ✅ |
| `device+host` | HBM+L2 | (HBM + host 池) ÷ 每请求 KV | device / host | ✅ |
| `device+storage` | HBM+L3（无 L2） | (HBM + storage) ÷ 每请求 KV，storage 不上报总量即不限 | device / storage | ❌ 见下 |
| `device+host+storage` | 三层全开 | 不限（= 并发数） | device / host / storage | ✅ |
| `nocache` | **完全没有 KV 缓存**（全重算） | 0（不预热） | 无（命中恒为 0） | ✅ |

多条线用逗号分隔（`--tiers device,device+host`），`+` 表示同一部署内叠加的层。
单请求超时默认 **3600s**（kvpress 的 `--timeout`；600s 太短，会把"慢"误判成
"挂死"）。`--request-timeout 180` 可以把所有 kvpress 调用的超时临时调小：挂死的
请求会**快速失败**（整波 wall 停在 180s 并标 †，报告里写的也是 180s），代价是
「慢但有效」的请求也可能被判失败——只在确实有挂死问题时用。
`nocache` 是**并列的基准线**（不是部署上的一层）：它先 flush device+host、清空
L3，然后**不预热**直接跑同一轮，所以每个 prompt token 都现算；每条并发单独起链
（不能跟别的线共享波次，否则会继承别人的预热行）。任何命中都说明重置没做干净，
按「越界」标 ⚠。和其它线放一起跑就是「缓存本身值多少」的直接对照。
旧写法 `hbm`/`dev`→`device`、`host`/`l2`→`device+host`、`all`→`device+host+storage`
仍接受；**旧 JSON 里裸写的 `storage`/`l3` 当年是累计口径**，读取时归到
`device+host+storage`，不会被冒充成"没有 L2"的部署。

**每档怎么保证物理上像那个部署**：每条链开头 `drop_cache --include-storage`
（= flush device+host + 清空 L3），然后只预热该档装得下的 K 行，并发超出的
`C−K` 行用**从未执行过的新请求**补齐；脚本不要求并发全被容纳，排队就排队，
测的就是这台引擎在该配置下的真实表现。

**波前清 L3**：一条测量波如果被"没有 L3"的部署独占（该波所有格都属于 `device`
或 `device+host`），执行前会先 `kvpress control clear_storage`（→
`POST /hicache/storage-backend/clear`，**只清 storage**，device/host 副本不动）
——这是 `drop_cache --include-storage` 做不到的（那个先 flush 整棵树，预热就白做了）。
与全开线共享的波**不清**（它需要 L3 副本）；引擎没挂 L3 时这一步**整个不生成**
（`cache_layers` 里没有 storage），不会去敲那个返回 400 的路由。清了几次、失败几次都写进 payload 与
§5；清空失败不中断整场，只提示该波可能仍有 storage 兜底。

**`device+storage` 为什么暂时不给**：它要求"把 KV 挤进 L3 之后单独丢掉 host 层
缓存"，而这台引擎运行时只有 device+host 一起清的 `/flush_cache`，没有只清 host
的路由（`tree_cache.evict_host()` 存在但没暴露成接口）。预热行一旦被挤进 host
就会被 host 兜住，测出来的是 `device+host` 而不是 `device+storage`——这种数不如
不给。所以 `--tiers device+storage` 直接报错并说明原因。要测这条线：重启引擎时
关掉 host 层（不开 hierarchical cache，或 host 仅作搬运），跑默认直跑模式，
再用 `--compare` 与其它场合并，那是实测值而不是折算值。

`device` 线同理受"运行时摘不掉 L2"影响：波内被挤进 host 的行仍会被 host 兜住，
这些行的时延比真实"只有 HBM"偏乐观。报表如实给：§6 每格标 `⟵ n 行由本部署没有
的层代劳`，§5 给出全场总数。**脚本不改这些实测时延**——数字是量出来的。

报表 §0 会自动算出并写出**各条线在哪里分开**（用引擎自己上报的容量除以每请求
KV）：例如 16385+1 负载下 HBM 约 40 行饱和、HBM+L2 约 120 行饱和，而网格最大
并发只有 64 ⇒ §0 直接写"能看到 L2 的收益；**引擎不会去读 L3**，含 L3 的那条线
在此区间必然与 `device+host` 重合"。想看到"L2 收益骤降而 L3 还撑住"那段，并发
必须开到 L2 硬点以上（本例 >120）。



容量来自一次只读 `kvpress detect`：`server_info.max_total_num_tokens`
（HBM）、`/metrics sglang:hicache_host_total_tokens`（L2）；按 `--safety`
（默认 0.9）折算后除以每请求 KV（前缀 + decode）。`--capacity device=N,host=N,storage=N`
可覆盖（例如换引擎/换前缀长度时手算）。

每格要求：并发 C 的测量轮（`--num-requests C` 一次提交，全部同时在飞）请求
数据集行 `[0,C)`，该格要求行 `[0,K)` **常驻**、行 `[K,C)` **从未算过**
（K = 容量折算的预热行数）；预热带最多 K 行、每块 ≤ `--warm-chunk` 行、
prefill-only。链的开头做一次真冷重置：`drop_cache --include-storage` 清三层
→ grace **30s**（12-04 实测 purge 返回 200 后 **2s 与 20s 的探测轮仍报
storage 命中，20s 是假冷点**，≥30s 才真冷；省时间的办法是少重置，不是缩短
这个安全等待）。
测量轮用 `--dataset-offset 0 --num-requests C`，第 i 个请求用数据集第 i 行
（`tokspress` 的行偏移语义），因此是 C 个**不同**前缀：

- `i < K` → 命中（tier 由逐请求 `attributions[].tier` 服务端自报）；
- `i ≥ K` → 这些行**从未被发送过** ⇒ 三层皆无副本 ⇒ 真重算。

这就是真实部署在同一并发下的样子（装得下的命中、装不下的重算），三档的
差别只落在 K 上。注意行号在**波次开始前**就决定了谁命中谁重算，K 行与
C−K 行是同一波并发跑完再按请求平均的，不是「先跑 K 个再跑 C−K 个」两段拼。

**冷保证（防误命中）三层机制**——「C−K 行一定不命中」不是假设出来的：

1. **选行保证本格内不命中**：第 ≥K 行在本格 purge 之后从未被任何轮发送，
   本格不可能给它制造副本；
2. **冷重置保证跨格/跨运行不命中**：每格起步 `drop_cache --include-storage`
   （不含 L3 的部署线另在每次测量波前 `clear_storage` 只清 L3，见 §#2）
   把 device + host + Mooncake 全部 KV 键清空（同一数据集跨运行可复现，
   所以历史运行留下的持久化 KV 也在清理范围内）；
   另有**归因失明门禁**：预热门若整轮全部 `unavailable`（引擎没回传缓存
   字段，022223 的教训），第 1 格就退出 4 并说明修法，绝不跑完两小时交出
   空表；若一场扫描一格的测量波都没完成，退出 5 且不产出报告（`--allow-unproven`
   可显式绕过前者，代价是命中数按未命中保守计、报告以 ◌ 标注）。

3. **不可能命中的信号 + 自愈**：两个构造上「理应全 miss」的探针——预热轮
   的每一行（purge 后首碰）与测量轮的第 ≥K 行——逐请求归属一旦报了命中，
   即证明 purge 被异步竞态打败（在飞备份落在 remove_all 之后）：等 30s 让
   在飞备份落地 → 再 purge → 再等 grace → **整格重跑**（上限 2 次）；仍
   污染则该格带 `false_hits` 证据进报告并标 ⚠。另有越界门禁：命中比该档
   更深的层（`device` 档报 host）标 ⚠。两类异常 `--strict` 都退出 3。

**归属证据依赖 `capture_raw`**：逐请求 tier 从原始响应 extras 里解析
`sglext.cached_tokens_details`。脚本刻意**不**覆盖 `capture_raw`（实验 TOML
须为 `first`）；若配成 `none`，全部归属变 `unavailable`——不算命中、不触发
自愈重试（未知 ≠ 污染），但整场测试就废了（022223 实跑教训，报告以 ◌ 标注
并说明指标偏保守）。

覆盖模式与 #1 `cache_benefit.py` **同一套心智模型**：

| 命令行 | 模式 | 结果 |
|---|---|---|
| 什么都不给 | 场景 | `coding` × **自动并发**（按 detect 容量与负载折算，≥8 档） |
| `--scenario coding,agent` | 场景 | 两个工作负载，各自长度、各自 K |
| `--scenario all` | 场景 | 六场景（math/chat 见下方结构性提示） |
| `--scenario coding,56001+700` | 场景 | 命名场景 + 自定义负载（`prompt+decode`），与 #1 同语法；旧的 `56001-700` 连字符写法仍能解析，但不再作为文档写法 |
| `--concurrency 4` | 手动 | 退回默认长度 51201×8（与 #1 同规则） |
| `--prompt-tokens 20000,56000 --decode-tokens 700` | 手动 | 长度 × 并发扫描，K 按各长度分别折算 |
| `--scenario … --prompt-tokens …` | — | **互斥报错**：场景自带上下文与 decode 长度 |

`--concurrency` 在两种模式下都只是扫描轴，可与 `--scenario` 共存。手动模式下
每个长度组合是一个独立 **workload**：独立 K、独立报表子表（`#### 负载名`）、
独立图表分面；`K = 容量 ÷ (该负载 prompt + decode)`，短上下文装得更多，拐点
自然更靠后。

```bash
./e2e/capacity_sweep.py --config experiments/ttft-benefit-ai4090.toml   # 缺省
./e2e/capacity_sweep.py --config ... --serve                            # 跑完起/复用 8388 报表服务器
./e2e/capacity_sweep.py --config ... --dry-plan                        # 只打印计划（离线、无引擎流量）
./e2e/capacity_sweep.py --endpoint ... --dry-run                # 只探测+打印自动并发梯与区间归属（在线、零负载）
./e2e/capacity_sweep.py --config ... --concurrency 1,8,32,64,128  # 显式并发梯（细/粗自选）
./e2e/capacity_sweep.py --config ... --prompt-tokens 20000,56000 --decode-tokens 700  # 手动长度扫描
./e2e/capacity_sweep.py --config ... --tiers device,device+host       # 只跑两条线
./e2e/capacity_sweep.py --config ... --tiers device,device+host,device+host+storage \
    --capacity device=10,host=31                                      # 手算 K
./e2e/capacity_sweep.py --config ... --warm-cap 32                     # 给 L3 档封顶，省时间
./e2e/capacity_sweep.py --render-only runs/e2e-capacity-<stamp>[-label].json  # 离线重渲染
```

规则与注意：

- **0 命中也是结论，脚本永不因此拒跑**：读侧匹配覆盖 =
  `chunk × (⌈对齐长度/chunk⌉ − 1)`（12-05 探针），前缀（页对齐后）不超过一个
  chunk 时**恒为 0**，三层皆不可命中 ⇒ 三档部署曲线必然重合、看不到拐点。
  脚本照常跑完，只在开跑前打一条 `NOTE`、在报表 §0 加一条说明（旧运行
  JSON 缺几何字段时，`--render-only` 会从磁盘上的逐轮 analysis 回补，不发
  引擎请求）。实测案例：20261208-102017（`--prompt-tokens 8192`，正好等于
  本机 chunk）21 格全 `miss×N`、三档 TTFT 52/53/53s 完全一致——「加 L2/L3
  也一样」本身就是答案。想看拐点用 ≥ 2×chunk（16384+）的前缀；另注意短
  前缀（如 chat 3000）在 HBM 里能装 ~176 个，64 并发内同样看不到拐点。
- **缺省覆盖**：`--scenario coding`（前缀 56,000 tok + decode 700 tok）×
  **固定并发梯 1/2/4/8/12/16/20/24/28/32**——低端更密（收益比值差最大处都在
  小并发），拐点区带过（ai4090 口径：HBM ≈4 行、HBM+L2 ≈14 行，4/8 与
  12/16 正好夹住两道边），饱和平台之后到 32 即止。显式 `--concurrency`
  逗号给点、原样生效；`--dry-run` 只读探测 + 打印生效点位，不发送任何负载。
  数据集行数必须 ≥ 最大并发（rows512 对 32 绰绰有余；要更大先
  `tokpress dataset make`）。按 detect 容量折算采样点的 auto 阶梯已移除
  （实测鸡肋：显式点位 + 本文的容量口径手算更快）。
- **运行时长**：decode 长度参与每一轮（miss/warm/device/place/命中都解码），
  sci 的 5,000 token × 8 并发 × 7 轮是小时级 cell；做全遍历前先用
  `--dry-plan` 看步数、按场景子集拆分。

## #2 `capacity_sweep.py` — 场景 × 并发曲线（默认直跑；`--tiers` 做分层部署对比）

回答的问题：HBM 容量有限。并发请求各带**不同**前缀时，工作集一旦超过某一层
能装的前缀数，装不下的请求在真实部署里只能整段重算。**默认跑的是直跑曲线**
（场景 × 并发，不感知任何层级配置）——脚本的基本用法就是让你在**自己改好的引擎
配置**下跑出曲线，再用 `--compare` 把多次运行合成一张图。`--tiers` 是另一件
事：在**已经挂好 L2/L3 的引擎上**，一次自动化地实测出几种部署各自的表现，
省掉"改引擎配置 → 重启 → 再跑一遍"。每请求平均 TTFT 陡升、端到端变长、decode
被队列拖慢；HBM 饱和之前这些拐点都不会出现——几条线本来就该重合。

**一条 `--tiers` 值 = 一种部署，写成「HBM + 它有的层」**（HBM 永远在，不能抛开）：

| `--tiers` 取值 | 部署含义 | K（预热行数） | 命中的层 | 现在能跑吗 |
|---|---|---|---|---|
| `device` | 只有 HBM | HBM ÷ 每请求 KV | device | ✅ |
| `device+host` | HBM+L2 | (HBM + host 池) ÷ 每请求 KV | device / host | ✅ |
| `device+storage` | HBM+L3（无 L2） | (HBM + storage) ÷ 每请求 KV，storage 不上报总量即不限 | device / storage | ❌ 见下 |
| `device+host+storage` | 三层全开 | 不限（= 并发数） | device / host / storage | ✅ |
| `nocache` | **完全没有 KV 缓存**（全重算） | 0（不预热） | 无（命中恒为 0） | ✅ |

多条线用逗号分隔（`--tiers device,device+host`），`+` 表示同一部署内叠加的层。
单请求超时默认 **3600s**（kvpress 的 `--timeout`；600s 太短，会把"慢"误判成
"挂死"）。`--request-timeout 180` 可以把所有 kvpress 调用的超时临时调小：挂死的
请求会**快速失败**（整波 wall 停在 180s 并标 †，报告里写的也是 180s），代价是
「慢但有效」的请求也可能被判失败——只在确实有挂死问题时用。
`nocache` 是**并列的基准线**（不是部署上的一层）：它先 flush device+host、清空
L3，然后**不预热**直接跑同一轮，所以每个 prompt token 都现算；每条并发单独起链
（不能跟别的线共享波次，否则会继承别人的预热行）。任何命中都说明重置没做干净，
按「越界」标 ⚠。和其它线放一起跑就是「缓存本身值多少」的直接对照。
旧写法 `hbm`/`dev`→`device`、`host`/`l2`→`device+host`、`all`→`device+host+storage`
仍接受；**旧 JSON 里裸写的 `storage`/`l3` 当年是累计口径**，读取时归到
`device+host+storage`，不会被冒充成"没有 L2"的部署。

**每档怎么保证物理上像那个部署**：每条链开头 `drop_cache --include-storage`
（= flush device+host + 清空 L3），然后只预热该档装得下的 K 行，并发超出的
`C−K` 行用**从未执行过的新请求**补齐；脚本不要求并发全被容纳，排队就排队，
测的就是这台引擎在该配置下的真实表现。

**波前清 L3**：一条测量波如果被"没有 L3"的部署独占（该波所有格都属于 `device`
或 `device+host`），执行前会先 `kvpress control clear_storage`（→
`POST /hicache/storage-backend/clear`，**只清 storage**，device/host 副本不动）
——这是 `drop_cache --include-storage` 做不到的（那个先 flush 整棵树，预热就白做了）。
与全开线共享的波**不清**（它需要 L3 副本）；引擎没挂 L3 时这一步**整个不生成**
（`cache_layers` 里没有 storage），不会去敲那个返回 400 的路由。清了几次、失败几次都写进 payload 与
§5；清空失败不中断整场，只提示该波可能仍有 storage 兜底。

**`device+storage` 为什么暂时不给**：它要求"把 KV 挤进 L3 之后单独丢掉 host 层
缓存"，而这台引擎运行时只有 device+host 一起清的 `/flush_cache`，没有只清 host
的路由（`tree_cache.evict_host()` 存在但没暴露成接口）。预热行一旦被挤进 host
就会被 host 兜住，测出来的是 `device+host` 而不是 `device+storage`——这种数不如
不给。所以 `--tiers device+storage` 直接报错并说明原因。要测这条线：重启引擎时
关掉 host 层（不开 hierarchical cache，或 host 仅作搬运），跑默认直跑模式，
再用 `--compare` 与其它场合并，那是实测值而不是折算值。

`device` 线同理受"运行时摘不掉 L2"影响：波内被挤进 host 的行仍会被 host 兜住，
这些行的时延比真实"只有 HBM"偏乐观。报表如实给：§6 每格标 `⟵ n 行由本部署没有
的层代劳`，§5 给出全场总数。**脚本不改这些实测时延**——数字是量出来的。

报表 §0 会自动算出并写出**各条线在哪里分开**（用引擎自己上报的容量除以每请求
KV）：例如 16385+1 负载下 HBM 约 40 行饱和、HBM+L2 约 120 行饱和，而网格最大
并发只有 64 ⇒ §0 直接写"能看到 L2 的收益；**引擎不会去读 L3**，含 L3 的那条线
在此区间必然与 `device+host` 重合"。想看到"L2 收益骤降而 L3 还撑住"那段，并发
必须开到 L2 硬点以上（本例 >120）。



容量来自一次只读 `kvpress detect`：`server_info.max_total_num_tokens`
（HBM）、`/metrics sglang:hicache_host_total_tokens`（L2）；按 `--safety`
（默认 0.9）折算后除以每请求 KV（前缀 + decode）。`--capacity device=N,host=N,storage=N`
可覆盖（例如换引擎/换前缀长度时手算）。

每格要求：并发 C 的测量轮（`--num-requests C` 一次提交，全部同时在飞）请求
数据集行 `[0,C)`，该格要求行 `[0,K)` **常驻**、行 `[K,C)` **从未算过**
（K = 容量折算的预热行数）；预热带最多 K 行、每块 ≤ `--warm-chunk` 行、
prefill-only。链的开头做一次真冷重置：`drop_cache --include-storage` 清三层
→ grace **30s**（12-04 实测 purge 返回 200 后 **2s 与 20s 的探测轮仍报
storage 命中，20s 是假冷点**，≥30s 才真冷；省时间的办法是少重置，不是缩短
这个安全等待）。
测量轮用 `--dataset-offset 0 --num-requests C`，第 i 个请求用数据集第 i 行
（`tokspress` 的行偏移语义），因此是 C 个**不同**前缀：

- `i < K` → 命中（tier 由逐请求 `attributions[].tier` 服务端自报）；
- `i ≥ K` → 这些行**从未被发送过** ⇒ 三层皆无副本 ⇒ 真重算。

这就是真实部署在同一并发下的样子（装得下的命中、装不下的重算），三档的
差别只落在 K 上。注意行号在**波次开始前**就决定了谁命中谁重算，K 行与
C−K 行是同一波并发跑完再按请求平均的，不是「先跑 K 个再跑 C−K 个」两段拼。

**冷保证（防误命中）三层机制**——「C−K 行一定不命中」不是假设出来的：

1. **选行保证本格内不命中**：第 ≥K 行在本格 purge 之后从未被任何轮发送，
   本格不可能给它制造副本；
2. **冷重置保证跨格/跨运行不命中**：每格起步 `drop_cache --include-storage`
   （不含 L3 的部署线另在每次测量波前 `clear_storage` 只清 L3，见 §#2）
   把 device + host + Mooncake 全部 KV 键清空（同一数据集跨运行可复现，
   所以历史运行留下的持久化 KV 也在清理范围内）；
   另有**归因失明门禁**：预热门若整轮全部 `unavailable`（引擎没回传缓存
   字段，022223 的教训），第 1 格就退出 4 并说明修法，绝不跑完两小时交出
   空表；若一场扫描一格的测量波都没完成，退出 5 且不产出报告（`--allow-unproven`
   可显式绕过前者，代价是命中数按未命中保守计、报告以 ◌ 标注）。

3. **不可能命中的信号 + 自愈**：两个构造上「理应全 miss」的探针——预热轮
   的每一行（purge 后首碰）与测量轮的第 ≥K 行——逐请求归属一旦报了命中，
   即证明 purge 被异步竞态打败（在飞备份落在 remove_all 之后）：等 30s 让
   在飞备份落地 → 再 purge → 再等 grace → **整格重跑**（上限 2 次）；仍
   污染则该格带 `false_hits` 证据进报告并标 ⚠。另有越界门禁：命中比该档
   更深的层（`device` 档报 host）标 ⚠。两类异常 `--strict` 都退出 3。

**归属证据依赖 `capture_raw`**：逐请求 tier 从原始响应 extras 里解析
`sglext.cached_tokens_details`。脚本刻意**不**覆盖 `capture_raw`（实验 TOML
须为 `first`）；若配成 `none`，全部归属变 `unavailable`——不算命中、不触发
自愈重试（未知 ≠ 污染），但整场测试就废了（022223 实跑教训，报告以 ◌ 标注
并说明指标偏保守）。

覆盖模式与 #1 `cache_benefit.py` **同一套心智模型**：

| 命令行 | 模式 | 结果 |
|---|---|---|
| 什么都不给 | 场景 | `coding` × **自动并发**（按 detect 容量与负载折算，≥8 档） |
| `--scenario coding,agent` | 场景 | 两个工作负载，各自长度、各自 K |
| `--scenario all` | 场景 | 六场景（math/chat 见下方结构性提示） |
| `--scenario coding,56001+700` | 场景 | 命名场景 + 自定义负载（`prompt+decode`），与 #1 同语法；旧的 `56001-700` 连字符写法仍能解析，但不再作为文档写法 |
| `--concurrency 4` | 手动 | 退回默认长度 51201×8（与 #1 同规则） |
| `--prompt-tokens 20000,56000 --decode-tokens 700` | 手动 | 长度 × 并发扫描，K 按各长度分别折算 |
| `--scenario … --prompt-tokens …` | — | **互斥报错**：场景自带上下文与 decode 长度 |

`--concurrency` 在两种模式下都只是扫描轴，可与 `--scenario` 共存。手动模式下
每个长度组合是一个独立 **workload**：独立 K、独立报表子表（`#### 负载名`）、
独立图表分面；`K = 容量 ÷ (该负载 prompt + decode)`，短上下文装得更多，拐点
自然更靠后。

```bash
./e2e/capacity_sweep.py --config experiments/ttft-benefit-ai4090.toml   # 缺省
./e2e/capacity_sweep.py --config ... --serve                            # 跑完起/复用 8388 报表服务器
./e2e/capacity_sweep.py --config ... --dry-plan                        # 只打印计划（离线、无引擎流量）
./e2e/capacity_sweep.py --endpoint ... --dry-run                # 只探测+打印自动并发梯与区间归属（在线、零负载）
./e2e/capacity_sweep.py --config ... --concurrency 1,8,32,64,128  # 显式并发梯（细/粗自选）
./e2e/capacity_sweep.py --config ... --prompt-tokens 20000,56000 --decode-tokens 700  # 手动长度扫描
./e2e/capacity_sweep.py --config ... --tiers device,device+host       # 只跑两条线
./e2e/capacity_sweep.py --config ... --tiers device,device+host,device+host+storage \
    --capacity device=10,host=31                                      # 手算 K
./e2e/capacity_sweep.py --config ... --warm-cap 32                     # 给 L3 档封顶，省时间
./e2e/capacity_sweep.py --render-only runs/e2e-capacity-<stamp>[-label].json  # 离线重渲染
```

规则与注意：

- **0 命中也是结论，脚本永不因此拒跑**：读侧匹配覆盖 =
  `chunk × (⌈对齐长度/chunk⌉ − 1)`（12-05 探针），前缀（页对齐后）不超过一个
  chunk 时**恒为 0**，三层皆不可命中 ⇒ 三档部署曲线必然重合、看不到拐点。
  脚本照常跑完，只在开跑前打一条 `NOTE`、在报表 §0 加一条说明（旧运行
  JSON 缺几何字段时，`--render-only` 会从磁盘上的逐轮 analysis 回补，不发
  引擎请求）。实测案例：20261208-102017（`--prompt-tokens 8192`，正好等于
  本机 chunk）21 格全 `miss×N`、三档 TTFT 52/53/53s 完全一致——「加 L2/L3
  也一样」本身就是答案。想看拐点用 ≥ 2×chunk（16384+）的前缀；另注意短
  前缀（如 chat 3000）在 HBM 里能装 ~176 个，64 并发内同样看不到拐点。
- **缺省覆盖**：`--scenario coding`（前缀 56,000 tok + decode 700 tok）×
  **自动并发**。不传 `--concurrency` 时，扫描点不再是固定阶梯，而是由
  detect 到的各层容量和本次负载的每请求 KV 占用（前缀+decode）折算出来的
  **命中区间边界**：`K = floor(safety × 容量 ÷ 占用)`（与 §0 的预热上限 K
  同一套算术），于是一定同时采到 `(K, K+1)` 这一对——HBM 装满的最后一格和
  第一格溢出，拐点就夹在它们中间。规则：每个命中区间（HBM / +L2 / +L3 开放
  区）2~3 个点。**区间之外的两种世界要分开对待**：引擎挂了 storage（容量
  不限，TB 级）时，越过最后一条边仍然全部命中、性能不再塌——开放区从
  `K+1` 起步按 ~1.25×、2× 外扩取 **3 个点**即止（不可能也没有必要去扫
  开放区的临界点）；
  引擎**没有** storage（只有 l1 或 l1+l2）时，越过最后一条边就是整段重算，
  「性能塌成什么样」正是报表的结论所在——退化区默认照采 3 点
  （K+1 / 1.25K / 2K），并发多大都要扫到。唯一硬墙是数据集行数（rowsNNN
  截住 c>NNN 的波，文件名里自动识别）。**没有并发上限参数**：梯子该停就
  停，容量小并发就小，不存在为了凑到 128 而存在的点。多负载取并集；
  总点数不足 8 时在**比值**间隙最大处补几何中点（预热行数与耗时都随并发涨，
  所以补点尽量落在低并发段）。可调项只剩总数 `--conc-min-points`（默认
  8）与每区间目标 `--conc-per-band`（默认 3）。
  例（占用 8321、HBM 798,848、L2 1,110,624、rows512）：
  **c1/43/86/87/146/206/207/258** —— 86|87 与 206|207 成对跨住两道悬崖；
  尾巴 207/258 的含义随引擎而异：挂 storage 时是**开放区**（仍全命中、3 点
  即止，2.5× 边界的第三点 c516 被 rows512 截掉），不挂时是**退化区**（全部
  重算，正是报表要的结论）。小容量自然小并发：ai4090（HBM 262,144、
  L2 524,352）跑 coding×2 轮（占用 57,400 ⇒ 边界 4/12）只给
  **c1/2/4/5/8/12/13/15/30**——不会为凑 128 多花一行预热。detect 拿不到
  容量时退回固定阶梯 1/4/8/…/128；**前缀 ≤ chunk 恒不命中**（如
  chunk=8192 的引擎跑对齐后 ≤8192 的前缀：c1 就全 miss，容量边界是空刻度，
  越过 K 也无变化）时用低位等比梯 **1/2/4/8/16/32/48/64**——这里没有缓存
  拐点，但纯重算基线有**算力饱和**拐点（吞吐爬到打平，实测多在 c32~64），
  平台之后每格都是同一个答案，按墙钟计费，到此为止。显式
  `--concurrency` 完全绕过以上逻辑，报表只呈现实际取的点。跑前先
  `--dry-run`：只读探测 + 打印选点与每个点落在哪个命中区间（配显式
  `--concurrency` 时同样可用，用来检查你给的点夹没夹住边界），不发送任何
  负载。数据集行数必须 ≥ 最大并发（`rows128` 正好够 128；要更大得先
  `tokspress dataset make`）。
- **运行时长**：缓存扩容性能的代价主要在预热（每格 K 个全新前缀的冷 prefill）。
  满并发阶梯 + 三档部署的满跑约 **8 小时量级**；默认 10 档 × 三档部署约 30 格，
  replay 续写下热行只付恢复成本，一场通常 1~2 小时量级。
  先 `--dry-plan` 看格数与预热行数，或用 `--warm-cap` 收敛再做全量。
- **`--repeats N` 是整格重复**（重复冷重置 → 预热 → 测量，不是复用暖态），
  多轮取中位；复用暖态的重复会把「冷请求」变成命中，结果不可用。
- **三层导航，缺省自动起服务器**：`runs/` 由同一台 http.server 服务
  （默认 8388），两个脚本**跑完都自动启动或复用**它并打印全部可访问地址
  （`--no-serve` 关闭）。页面分三层：
  | 层 | 文件 | 内容 |
  |---|---|---|
  | 首页 `/` | `index.html` | **按 e2e 脚本类型分类**，每个系列一张卡片：测什么、哪个脚本产出、共几次运行、最近一次的 stamp/endpoint/并发/负载/格数，以及进入中心页与直连最新明细（HTML/md/json） |
  | 首页 `/` | `index.html` | 数据文件索引：一行一个运行（默认最新在前，带排序/筛选），**点一行进对应系列页** |
  | 系列页 | `cache-benefit.html` · `capacity-index.html` | 该系列的数据浏览器：勾选一个或多个数据文件，同图对比 |
  | 单份报告 | `e2e-<series>-<stamp>.html` | 单次运行的静态存档（图表 + 证据链） |
  三层之间顶部共享同一组按钮（报告首页 · 缓存收益阶梯 · 缓存扩容性能，当前
  项高亮）。新增第三个 e2e 脚本只需在 `e2e/report_series.py` 的 `SERIES`
  加一条，切换按钮与首页的系列筛选自动出现（数据文件属于哪一类由 payload
  的 `schema` 判定，见 `e2e/viewer.py`）。共享件都在 `report_series.py`，
  两个脚本互不 import。
- **引擎与缓存（detect）**：两份报表的正文开头都有一张表，写清这次测的是哪台
  引擎、各层缓存到底多大：引擎/版本、端点、模型与上下文、KV dtype、tp/pp、
  HBM 容量、L2 host 池（含 hicache ratio/io/写回策略）、L3 后端（后端不报总容量
  时如实写出来）、page/chunked_prefill、可控制项与探测时间。数字来自一次只读的
  `kvpress detect`（老数据文件会从本运行的 analysis 回补并写回 payload），
  所以浏览器页面里也能看到同一张表；`--compare` 报表把它转置成一个运行一列。
- **报告结构**：§0 速览（每档能全服务到多少并发 + 容量推算 + 一句结论）、
  然后按固定顺序给出六条趋势图（每条一场景一分面，分面内每档一条线，并附
  该指标的逐档数值表）：§1 总 tokens/s（prefill+decode，wall 口径）、
  §2 prefill tokens/s、§3 decode tokens/s（wall 口径）、§4 TTFT、§5 TPOT、
  §6 完成所有请求的时间（`wall_s`：该轮派发到全部结束）；§7 可服务并发与
  命中（`hits-vs-conc.svg` 另附「理想全命中」参考线 + 命中/吞吐/整波表）、
  §8 方法与口径、§9 证据链（逐格 tier 归属 + **波次来源**（冷重置/继承/
  共享×n/重复波）+ 文件）。
- **† 标记**：某格有请求撞上 tokpress 的 `--timeout`（默认 3600 s）时，整波
  wall 停在 ≈超时值、`ok < requests`，凡由 wall 归一化的指标（各 tokens/s、
  整波完成时间）都被空等窗口除过一次 ⇒ 是**下限**，不是该档真实值。报告会
  标 † 并逐格说明；别把那条陡降读成容量拐点。旧 payload 没记超时值时，报表
  会从被截断格的 wall 反推它当年用的超时（例如 600 s）。
- **共享口径**：SVG 图表原语、markdown→HTML 外壳、场景表与 `Progress`
  直接复用 `cache_benefit.py`（同一文件路径 import），两份报告视觉一致；
  本脚本不改动 #1 的任何行为。
- 与 #1 互补：#1 固定工作集、逐层**强制放置**测「命中相对重算的收益」；
  #2 不强制放置，用**容量**表达每档部署的可服务上限，测「只加一层能多撑多远」。

### 执行策略：链式复用（无开关，内建）

时间实测（`16385+1` 全场 21 格 32m28s）：**预热冷 prefill 57%、冷重置等待
37%、测量波本身只占 5.5%**。并发并不加速 prefill（chunked prefill 串行，
实测 5.17k tok/s 恒定），所以省时间的唯一办法是**少算冷前缀、少做重置**。

记 M = 本链内已触碰过的最高行号（一个并发 C 的波只触碰行 `[0,C)`）：

- 下一格 **K ≥ M** ⇒ 直接继承链内状态：它需要的冷行 `[K,C)` 落在所有算过的
  行之外，需要的热行只补增量 `[M,K)`（仍是重置后首次触碰）；
- 否则（上一波污染了它必须冷的行）⇒ 另起一链做真正的冷重置；
- 格子按**并发升序、同并发按 K 升序**访问：先测带冷尾的格子，它的冷尾顺带把
  同并发「全服务」格子的预热行算好（免费）。降序不可行：c64 之后行 10..63
  已热，c16(K=10) 就再也测不到自己的冷尾。
- 同一 `(K,C)` 的格子是**同一个实验**（引擎不认识「部署」，部署只决定哪些层
  算命中、哪些算越界）⇒ 一次共享波同时测量，§6「波次来源」列标 `共享×n`，
  各档命中/越界仍从同一份 tier 证据分别归属。
- 重复轮的代价按波的类型分档：**全服务波**原地再发一波（同状态，测的是波次
  间噪声，早期逐格数据给出 ±3~10%）；**带冷尾的波**必须重做重置+预热，因为它
  自己那一跑已经把冷尾算热了。

两条不可能命中探针**一字不改**：预热行（含增量行）仍是重置后首碰 ⇒ 报命中即
污染；测量行的冷区仍在未触碰区间内。任一报警 ⇒ 整链重跑（上限 3 次），被丢弃
的尝试只留在日志与证据链、不进聚合。

**A/B 实测（同参数 `16385+1`）**：逐格 32m28s vs 链式 **4m20s（7.5×）**，
21 格全测完、0 假命中、0 次自愈重跑。逐格 TTFT 差：20 格在 ±10% 内（逐格协议
自己三份重复之间的散布是 ±3~24%，所以这不算方法误差）；两格有实质差异且**都
偏保守**——`device`@64 因 K=36 恰好吃满 HBM 预算、链内波次重排了最近使用顺序，
`device×36 → device×33 + host×2 + mixed×1`（命中少 3 行，⚠ 已标出）；
`storage`@64 反而是链式更正确（逐格那次有 1 行离群 miss，链式 64/64 与
`host`@64 一致）。

| 网格 | 冷重置 | 冷 prefill 行 | 预计 | 提速 |
|---|---|---|---|---|
| `--scenario coding`（K=10/31/∞） | 21 → 5 | 381 → 208 | 1:22 → 51min | 1.6× |
| `--scenario 16385+1` | 21 → 1 | 381 → 64 | 32:22 → 6:11 | 5.2× |
| `--scenario all`（6 负载） | 126 → 19 | 2286 → 880 | 5:33 → 2:23 | 2.3× |

（`--dry-plan` 每次都会打印这两栏对比与构成；表中"逐格"预估值 32:22 与实测
32:28 相差 0.3%，模型是标定的。）旧运行 JSON 没有 `chains`/`cost` 字段时，
§5 会照实写「逐格冷重置」并声明无复用账，不会冒领链式的功劳。

### 两种形态：默认直跑，`--tiers` 才做分层

**默认就是直跑**（没有任何开关）：不折算 K，报表不谈层级，只报引擎自己说
的是什么——这正是"手动改引擎配置、多轮跑不同配置、再 `--compare` 合并"这种
用法要的口径。`--turns 1` 时每格 = 一次冷重置 + 一波并发请求；`--turns ≥2`
时每负载只冷重置一次，之后整条并发梯子连着跑（replay 续写，见下），这正是
"不清缓存、让上一轮给下一轮铺路"的正确做法。

`--tiers` 才进入分层形态：按上表的部署各跑一条曲线，共用同一批波次（链式
复用），所以多几条线几乎不多花时间。容量类参数（`--capacity`、`--warm-cap`）
只在 `--tiers` 下有意义，直跑时给了直接报错；`--safety` / `--warm-chunk` 给了
只提示不生效。原 `--profiles` 已并入 `--tiers`。

```bash
# 一个三层全开的引擎，一次跑出三条线（约 30 分钟）
./e2e/capacity_sweep.py --config experiments/ttft-benefit-ai4090.toml \
    --tiers device,device+host,device+host+storage \
    --scenario 16385+1 --concurrency 1,2,4,8,16,32,64,128

# 只看 L2 的收益有多值钱（两条线）
./e2e/capacity_sweep.py --config ... --tiers device,device+host \
    --scenario 16385+1
```


**两条线什么时候"必然重合"**：并发没有超过较小那档的预热上限时，几档部署需要的
`(K, C)` 完全相同，引擎**只跑一波**，报表按各自口径记账 ⇒ TTFT 一模一样（差别只在
命中/越界那一列）。这是分层设计的算术，不是漏测；§0 会直接写出哪些并发档共用实测、
从哪一档开始分波。想让 TTFT 分开，并发必须越过那档的上限。

**K（预热上限）不等于"能同时跑多少并发"**：K 回答的是这一档部署**存得住多少条前缀**；
而一次并发 C 的波要把 **C 份正在跑的对话工作集同时放在 HBM 里**（记录轮前缀 + 正在
生成的 N），多轮形态下上一轮那条分支也还在树里占位。host 命中也必须先搬回 HBM 才能
参与 attention，所以 **L2 开多大都抬不了这条线**。实例（2026-12-09 a100，
`hicache_ratio=2.0`、device 798,848 / host 1,597,728、8193+128×2 轮）：

| | 算术 | |
|---|---|---|
| L2 存得住 | (798,848+1,597,728)×0.9 ÷ 8,449 | **255 行前缀** |
| HBM 同时跑得动 | 798,848 ÷ (8,449×2) | **≈47 路** |
| 实测 | 全服务到 c32 → c64 命中 53/64 → c128 命中 **17/128** | 拐点就在 47 附近 |

所以"c128 时 L2 只命中 17/128"不是预热没做（那一格确实把 128 行都发过第一轮，
§4 的 `warm_runs` 记着每一波），而是这一波**装不进 HBM**：`128×8,449 = 1.08M`
已经是 HBM 的 135%，还没算上一轮分支。`§0` 现在把这两个数分开写，并注明"K 是存得
住，不是跑得动"。

**`--tiers` 在单台引擎上给不出「有无 L2」的性能差**——这点很容易被两条重合的曲线
误导，务必先读：

- `--tiers` 的每一档只是**记账口径**：引擎还是那一台，L2 还挂着。`device` 线缺 host，
  但它缺的那层照样在给数据，只是那些行被记成「越界」（§6 的 ⟵ 标记）。
- 所以 `device` 线的 **TTFT 是乐观值**：它测的是一台挂着 L2 的引擎。§0 会写明「最多
  有 N tok 由它不该有的层供给」，给受影响的 TTFT 打 ⚠。
- 更直接的一层：并发没超过两档共同上限时，两档需要的 `(K,C)` 相同 ⇒ 引擎**只跑一波**
  （`shared_by=2`），TTFT 必然一字不差。这是算术，不是漏测。
- **低并发下两条曲线本来就该几乎重合**：工作集放得进 HBM，两种配置都从内存取回 KV，
  host→HBM 的搬运对 8K 前缀只有几十微秒；L2 的收益只在「避免重算」时才兑现。
- 差值出现在**工作集超过 HBM** 之后（双轮 8193+128 时约在 C≈47）。只有**两种引擎配置
  各跑一场 + `--compare`** 能测出它；单台 `--tiers` 做不到，因为 sglang 没有「只清
  host」的路由（`/flush_cache` 连 host 一起清，`evict_host()` 未暴露）。

### 每格是一场多轮对话（`--turns`，默认 2）

并发 C = **C 个用户**，每人一格内进行 K 轮对话：

| 轮 t | 前缀 | 解码 | 是否记录 |
|---|---|---|---|
| 1 | M | N | 否（只把 KV 写进缓存） |
| 2 | M+N | N | 否（K>2 时仍属预热） |
| … | … | N | … |
| K | M+(K-1)·N | N | **是：TTFT 与端到端时延取这一轮** |

第 K 轮到达时，它的前缀比第一轮长了 (K-1)·N 个 token —— **这正是"上一轮的输出
被并进了这一轮的输入"**，也是唯一能让层级缓存参与起来的形态。若只发一波冷请求
（`--turns 1` 的直跑就是），任何层级都没有东西可给，测到的只是"prefill 算力 ÷
并发"：2026-12-09 那次"挂了 L2 和不挂 L2 曲线重合"就是这个原因，两场的
`cached_tokens_total` 全是 0。

口径要点（报表 §5 也写着）：

- **可命中的只有上一轮的整个前缀 `M+(K-2)·N`**；本轮新增的那 N 个一定重算。
  退化判定（前缀 ≤ 一个 prefill chunk 就命中不了）也按这个数算，不按整条 prompt。
- **续写口径（两种，由形态决定，没有开关）**。**replay——直跑多轮就是这个**：每轮新增
  的 N 个 token 是**引擎上一轮实际回吐的那 N 个**——tokpress 用 sglang 的
  `return_token_ids` 把流式 ids 收进结果文件，下一轮把「数据集前缀 + 这段回吐」
  原样发回去（`kvpress run --prefix-ids <上一轮结果.json>`，逐行按绝对行号配对；
  引擎必须恰好回吐 N 个，`ignore_eos` 保证）。于是记录轮请求的前缀**正是它的预热
  轮刚写进树的内容**，命中深度 = 整个请求前缀（减去最后一个不完整 chunk），与
  真实多轮对话一致；也正因此直跑整条梯子**只需要一次冷重置**：记录轮对每个请求
  都是它自己那份内容的首次触碰，更早格子的残留只是同会话的等深/更深副本，改不
  变命中深度，而旧行的预热变成 ~20k tok/s 的恢复而不是重算（`--dry-plan` 里
  "预计"一行就是这笔账，实测 9 格梯子省 ~40%）。**`dataset`（分层模式的口径，
  也是旧直跑的口径）**：每轮新增的 N 个取数据集同一行的后续 token——比真对话保守
  一个 N，只低估不高估；这一口径下第 2 轮请求会命中"自己上一轮的完整前缀"
  （比理论命中更深一层），所以**每格必须冷重置**，`--resume`/salvage 也绝不把两
  种口径的格子混进同一条曲线（bundle 里带 `continuation` 字段，跨口径直接拒）。
  **口径不是开关**：直跑多轮就是 replay，分层模式就是 dataset（K 边界折算建立
  在 dataset 几何上），`--resume` 按各自记录自动沿用自己的口径。非 sglang 引擎
  没有可回放的 ids，直跑多轮会明确报错而不是偷偷换口径。
- **容量按记录轮的实际占用折算**：一行 = `M + K·N`（前缀 + 正在生成的 N），所以
  对话越长、装得下的行数越少，`--tiers` 的 K 也随之变小。
- **两种形态**：直跑（replay）每个负载一条链——冷重置一次，然后按并发升序逐格
  跑「第 1..K-1 轮预热 → 第 K 轮记录」，格间不清缓存（只有链首第 1 轮带 warm=0
  门禁证明重置彻底，任何命中都判脏、整链重做）；记录波按行号**降序**入场——
  预热留下的驻留是最后触碰的尾部行，升序入场会让前排重算在尾部行被准入前
  把它们挤出（g1 c30 实测 0/30，理论保底本有 ~4 行）；分层模式按 `M+K·N` 折算出 K，
  预热 K 行 + 用从未执行过的新请求补齐 C-K 行，格间复用只在 `K ≥ M` 的链内进行。
- **轮数属于身份**：workload id 与格名带 `-t2` 后缀（报表标签写成"×2 轮（记录第
  2 轮，前缀 8321）"）。`--turns 1` 的老格与 `--turns 2` 的新格**永不互相冒充**：
  `--resume` 只认同轮数的格子，`--compare` 也不会把它们并到同一张分面。
- **`--resume` 沿用原运行的轮数**（老 payload 没有该字段 = 1），显式给 `--turns`
  才换；换了就等于换实验。
- **成本**约按轮数线性增长，`--dry-plan` 按**每一轮自己的长度**算 token 给预估
  （不再按单一平均行长，那会低估预热轮）。

`--turns 1` 保留老语义，用来复现旧数：分层=预热什么就测什么（前缀不变），
直跑=完全不预热、纯冷一波。

### 补跑缺的格（`--resume`）

某次运行的并发档漏了几个（或者后来想多加一档部署 / 一个负载），不必重跑整条：

```bash
# 先看要补什么（零引擎流量）
./e2e/capacity_sweep.py --config ... --dry-plan --resume 20261208-144541 \
    --tiers device+host,device+host+storage --scenario 16385+1 --concurrency 1,2,4,8,16,32,64,128
# 实跑
./e2e/capacity_sweep.py --config ... --resume 20261208-144541 \
    --tiers device+host,device+host+storage --scenario 16385+1 --concurrency 1,2,4,8,16,32,64,128
```

`--resume` 接 JSON 路径或裸 stamp。已经测过的格**原样沿用**（不进规划：没有
purge、没有预热、没有波），只跑缺的格，报表**写回同一个 stamp**，所以系列里仍
是一次实验一条记录。

**引擎崩了也不怕（salvage）。** 运行的 JSON 现在**每完成一条链就落一次盘**
（带 `partial` 标记、不出报表），崩溃后直接 `--resume <stamp>` 补跑；bundle 与
救回的格子都带 `continuation` 口径，续跑绝不把 replay 和 dataset 的格混在一起。
更早的、
或者连 JSON 都没来得及写的崩溃运行也一样救：`--resume <stamp>` 找不到 bundle
时，自动降级为**从波分析文件重建**——每个完成的测量波、每个预热块在跑完的
那一刻就有自己的 `kvpress-cap-<stamp>-*.analysis.json`，波名里写着负载/链/并发
/K，逐行证据与正式运行完全同源。重建只认「波文件里记录的 endpoint 与本次一
致、前缀长度与本次负载一致」，不一致照样拒收（不会把两台机器的数拼成一条
曲线）。**负载口径必须和崩溃那次相同**（`--scenario`/`--turns`/`--dataset`/续写口径
——t2 的波救不进 t1 的网格，跳过理由会逐格打出来）：

```bash
# 崩溃运行只留下了 kvpress-cap-20261209-224132-*.analysis.json：
./e2e/capacity_sweep.py --endpoint ... --dataset ... --scenario 16385-128 \
    --turns 2 --concurrency 1,7,14,15,28,42,43,53,106 \
    --resume 20261209-224132 --dry-plan    # 先看救回几格、还跑几格
```

沿用格在 §9 的「波来源」列带着原 stamp；容量口径（K 折算用到的 token 数）以
**本次** detect 为准，salvage 会明确打 NOTE——崩溃前后的引擎若换过配置，请开
新运行而不是救。实际效果（上面那条干跑）：沿用 7 格 + 新测 9 格，链式复用把
9 次冷重置压到 1 次（预热+冷尾 128 行 vs 逐格 383），预计 12:50（逐格 26:00），
其中 8 次是波前清 L3。

**`--resume` 同时给 `--tiers` 时：只扩你点名的那几条线。** 例：某次跑了
`device` 与 `device+host`，再

```bash
./e2e/capacity_sweep.py --config ... --resume <stamp> --tiers device+host \
    --concurrency 128
```

就只测 `device+host` 缺的那一格；`device` **不扩测**，只把它已有的格子带进报表
（不然一次"补一个点"会变成悄悄重测两条线）。报表与图里三条线都在：
`device`、`device+host`，加上本次新测的。干跑会写清楚：

```
NOTE: 未指定但将沿用的部署：device —— 只带入已有格子，不扩测
# 本次只扩测 device+host；device 沿用已有格子
# 补跑 <stamp>：沿用已有 N 格（不重跑），本次待跑 M 格
```

并发网格同理：规划用的是**你这次敲的** `--concurrency`，沿用格里更大的并发只
加宽报表坐标轴，不会让新线把 1..64 整段补跑一遍。不给 `--tiers` 就是直跑补洞，
规则一致。

**口径不一致就直接拒**，因为两条不同阈值下的曲线拼不成任何一次引擎配置真正跑出来
过的阶梯：端点、`--safety`、`--capacity` 覆盖、引擎上报的 device/host/storage 容
量、以及直跑/分层形态，任何一项与初跑不同都会报错并说明是哪一项变了，让你开新运
行再用 `--compare` 对比。负载长度对不上同样拒。引擎版本变了但容量口径一致只提示
（K 不受影响）。沿用的格只有 1 次重复而本次 `--repeats 3`？提示一句，不补测重复波。
链式复用只在**本次新测的格之间**成立：沿用格背后的引擎状态早就不在了，不提供任何
可继承的 KV。§6 的「波次来源」列把沿用格标成 `沿用 <stamp>`，§0 开头写明本运行由
哪几次合并而来（多次接力会累积记录）。


### 多次运行合并成一张报表（`--compare`）

```bash
# 1) 现状下跑一条直跑曲线
./e2e/capacity_sweep.py --endpoint http://ai4090:30000 \
    --scenario coding --run-label before
# 2) 改引擎参数（开/关 hicache、换 hicache-size、关 L3…），再跑同一条网格
./e2e/capacity_sweep.py --endpoint http://ai4090:30000 \
    --scenario coding --run-label after
# 3) 合并成一张对比报表（只读 JSON，不发引擎请求，可与实跑并行）
./e2e/capacity_sweep.py --compare runs/e2e-capacity-<T1>-before.json \
    runs/e2e-capacity-<T2>-after.json --baseline before --run-label "hicache-size 对照"
```

**产出文件名带 `--run-label`**（`runs/e2e-capacity-<stamp>-<label>.{json,md,html}`）：
label 里的非法字符转成 `-` 并截到 48 字符。`--resume` 与 `--render-only` **写回原
文件、不改名**——文件就是这场运行的身份（`--compare`/报表服务器都指着它），resume
时换了 `--run-label` 只改报表标题与 JSON 里的 `label` 字段，并会打一行 NOTE 说明。
`--turns ≥ 2` 的运行标签本身也带轮数（`×2 轮（记录第 2 轮，前缀 8321）`）。

产出 `runs/e2e-capacity-cmp-<stamp>.{md,html,json}`，登记在容量系列中心页（历史
行标「对比 N 次运行 · 基准 X」）。内容：§0 运行清单（端点/引擎版本/形态/并发档/
格数/假命中/越界）、§1–§4 四个指标各一张分面表 + 一张曲线图（**一条曲线一次运
行**）、§5 命中数、§6 口径。Δ 按方向给：TTFT/端到端这类越低越好给 `+7%`，
decode/吞吐这类越高越好给 `1.23×`；基准系列名列首并标（基准）。

合并前自动检查可比性并写在报表开头：端点不同、引擎版本不同、并发档不同（缺的格
标 `—`，不当 0）、同一负载在不同运行里前缀长度不一致、混了直跑与分层、有运行留有
假命中记录。某负载只有部分运行测过时**整列略去**并注明谁没测，不铺一屏 `—`。
输入是 0 格运行、已是对比报表、少于 2 份、或 `--baseline` 不在输入里，都直接拒。

分层运行同样可以合并（比如同一网格下"逐格协议 vs 链式复用"的 A/B）。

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
   同理 `--tiers device,device+host` 在这种引擎上会被直接拒（附探测到的
   `cache_layers=device`），因为"HBM+L2"这条线只会是 device 线的复制。
3. **drop_cache 不能与进行中的请求并发**：引擎在忙时对 `/flush_cache`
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
6. **重启过引擎就别信 `--dry-plan` 的默认容量**：`--dry-plan` 按设计不发请求，
   容量取自 `runs/` 里**最近一份**该端点的 detect——刚挂上/刚拆掉 L2 的话，那份
   缓存还是重启前的硬件，计划会按不存在的层来算（2026-12-09 实测：端点重启后
   挂了 L2，`--tiers device,device+host` 仍被"缺 host"拒掉，因为缓存来自 40 分钟
   前的无 L2 状态）。加 `--refresh-detect` 就是**只读地现问一次**（GET
   `/server_info` + `/metrics`，照样不发推理请求），`# capacity : live detect`
   那行会告诉你它用的是现探的还是一份缓存（缓存名带时间戳，一眼能看出多旧）。
