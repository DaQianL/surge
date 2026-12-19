# exp5 预注册（PREREGISTRATION）—— 边级多尺度巩固/遗忘

- 冻结时间：2026-12-18（在运行任何 exp5 新机制实验之前）。
- 目的：在 exp4 真实 128-token 场（474 条共现边）上，检验「边级多尺度稳定性 + 快→慢巩固 + 短时 tag 时间窗 + swap 优先打低层边」能否让遗忘更平滑/先快后慢、跨 seed 更稳，且不破坏优先级/唤醒。
- 约束：不拿 Ebbinghaus 七点做损失/调参；不梯度/反传；不改软概率闸门口径；不硬写衰减曲线；所有失败/负结果保留。Ebbinghaus 七点（savings）只在全部机制配置冻结与主结果产出之后做**事后描述性**对照（并注明 savings ≠ free recall）。

## 0. 先验诊断（冻结前已完成，写在 results/diag_*.json）

这些诊断只用于理解 exp4 基线与选择操作化参数，不涉及任何 exp5 新机制结果：

1. **exp4 `edges` 字段是 `int(C)` 截断，不是边存在性**：exp4 JSON 中 `[1,0,0]` 实为「一条权重 1.0 + 两条权重 (0,1) 的边仍存在」。按 `C>0` 重算，exp4 baseline 4 seeds 的 top-3 原伙伴边在探测时保留率 **0.988**（84 条中仅 1 条被换走），到 4860 tick 全部原始 474 条边平均仍保留 420.8/474。**exp4 软回忆的非单调不是由原伙伴边被换走主导的**。
2. **cue 身份效应很大**：fresh field、只探测单个 cue 时，7 个 cue 的平均 soft recall 从 0.031（焦虑）到 0.694（尝试）不等；exp4 随机把 cue 分配给 7 个 lag 且仅 4 seeds → lag 均值混入了 cue 组成差异。8-seed fresh-single 的 cue 中心化 lag 效应为：+0.07(75), +0.144(150), +0.003(300), -0.058(600), -0.104(1200), -0.008(2400), -0.047(4800)，即早期略高、中段回落、后段平台/小幅波动，而非 exp4 原始均值显示的「平台后塌到 4800 反弹」。
3. **同时探测全部 7 cue（fresh-all）**时 soft recall ≈ 0.77–0.86，几乎平坦；单 cue 探测时 ≈ 0.31–0.52。差异来自同时激活其他 cue 对共享伙伴的额外招募，不是时间遗忘。
4. **共激活诊断**（用于事件阈值，非 Ebbinghaus）：`co_ij = σ((a_i-0.9)/0.06)·σ((a_j-0.9)/0.06)` 下，初始编码（ext=10×12）时 21 条伙伴边中位 co=0.909、66% 的 tick-edge >0.5；idle 900 tick 内无任何边连续 >0.5 达 15 tick（全图最大连续 10 tick；伙伴边最大 0）；review ext=8×12 时 18/21 条伙伴边 max co >0.98；单 cue 探测（ext=4×12）只有少数伙伴边 >0.5（中位 0），所以 **review 驱动强度取 8.0×12** 以保证它是「强事件」，探测仍保持 exp4 的 4.0×12。
5. **节点级 dur_gate 的影响**：保留 exp4 默认 dur_eta=1.5 时 swaps/run≈32.8；把 dur_eta 设 0 反而只有 11.5 swaps/run（`dur_mult` 可高达 50，弱节点对的换手概率被放大）。故主对比中**所有条件都保留 exp4 的 pair 级项（含节点 dur_gate、assoc_swap_factor）**，新机制只改变「一次 swap 事件中具体断哪条边」；否则 swap 事件率/Pair 分布会与基线不可比。移除节点级项的替代方案列为限制/下一步。

## 1. 冻结机制（F：edge_multiscale）

快场方程、软闸门、冥想、slow L3、swap 事件概率（pair 级）与 exp4 `field_real.py` **完全相同**（PRIMARY 参数）；新机制只作用于边的稳定性与「断边选择」。

### 1.1 边级状态

- 每条现存无向边 `(i,j)` 有：`L_ij ∈ {0,1,2,3}`（K=4 档）、`tag_ij ∈ {0..W}`（tick）、事件状态（in_event/quiet）。
- **初始档位来自真实数据**（不来自 Ebbinghaus）：
  - `z_ij = 0.6·z(log C_ij) + 0.4·0.5·[z(log count_i)+z(log count_j)]`，z 分数在 474 条初始边上计算；`C_ij` 为共现权重，`count` 为语料词频。
  - 阈值 `[-0.9, 0, +0.9]` 把 log 强度分成 4 个等宽（log 单位）档：L0 (<-0.9)、L1 [-0.9,0)、L2 [0,0.9)、L3 (≥0.9)。相邻档强度比 e^0.9≈2.46（log-spaced stability）。初始 474 条边分布约 L0 11% / L1 42% / L2 40% / L3 7%；21 条 top-3 伙伴边为 L1×1、L2×8、L3×12（这些是 cue 的强共现边，天然偏向高档，是数据的性质而非调参）。
- **swap 断边选择**（唯一影响动力学的通道）：
  - 当 exp4 的 pair 过程抽中 `(i,j)` 并执行 bond swap 时，从 i 的现存邻居中选 `p`、从 j 的现存邻居中选 `q` 的概率 ∝ `exp(-γ_sel · L)`；`γ_sel = 1.0` → L0:L1:L2:L3 的相对断裂 hazard = 1 : 0.368 : 0.135 : 0.050（L0 约 20× L3）。选定后按 exp4 规则交换两条边的权重；`p==q / p==j / q==i / 新边已存在` 仍拒绝重试（最多 8 次）。
  - 新重连出的边 `(i,q)`、`(j,p)` **从 L0 开始**（未经共激活/巩固），tag=0、事件状态清零。被断开的旧边其状态消失。
  - pair 级 `logp`（`p_close`、`-β_a·mean(a)`、`-β_s·mean(s)`、`-γ_deg·mean(deg)`、`assoc_swap_factor=0.05`、节点 `dur_gate`）与 exp4 完全一致。
- **强事件 / tag / 快→慢巩固**：
  - 每 tick 用 `a_new` 计算现存边共激活 `co_ij = σ((a_i-0.9)/0.06)·σ((a_j-0.9)/0.06)`。
  - 事件由迟滞阈值检测：未在事件中且 `co > 0.5` 且安静计数 `quiet ≥ 15` → **事件 onset**；事件中若 `co < 0.15` 连续 15 tick → 事件结束（之后 quiet 复位，可再次 onset）。连续 36 tick 的 review 视为 **1 个事件**；分隔 600 tick 的 3 次 review 为 3 个事件。
  - **tag 模式**（F）：onset 时若该边 `tag>0`（即上一次强事件在 W=900 tick 内）→ `L ← min(3, L+1)`（一次巩固），并刷新 `tag=W`；否则只设 `tag=W`。即：第一次强事件只打 tag，W 内的下一次强事件才捕获 tag 并升级。`tag` 每 tick 减 1。
  - 初始编码（ext=10×12）在 t≈0–2 触发 onset，只打 tag（不升级）；`W=900`：t=600 的 review 能捕获初始 tag（+1），t=1200 的单次 review 已超出时间窗（不捕获，只打新 tag）；600/1200/1800 三次间隔 review 可依次捕获（每次 +1）。
  - 评估探测（ext=4×12）**不算复习**：探测窗口及结束后 40 tick 内 `allow_consolidation=False`（不 onset/不捕获，in-flight 事件状态清零，tag 继续衰减），确保 no-review 条件真的是 no-review。初始编码与 review 脉冲 `allow_consolidation=True`。
  - 无自发去巩固（L 不因时间下降）；高 L 边仍可被换走，只是概率低，不是永久免疫。

## 2. 冻结条件（7 个）

| 条件 | 说明 |
|---|---|
| `B0_node_static` | exp4 基线原样：节点级静态 `dur_mult` + 均匀断边选择；无 edge state（仅记录断边/保留率用于分析）。 |
| `F_edge_multiscale` | 全机制：数据初始档 + tag/capture（W=900）+ 低层优先断边（γ=1.0）+ 新边 L0。 |
| `A_no_consol` | 去掉巩固：无 tag/无升级（L 静态为数据初始档；新边仍 L0；低层优先断边保留）。 |
| `A_no_tag_direct` | 去掉 tag/时间窗：每个强事件 onset 直接 `L+1`（不需要已有 tag；初始编码也升级）；事件停顿分段仍保留（连续 36 tick 为 1 个事件）。 |
| `A_tag_inf` | tag 永不过期（W=1e12）；仍需两次事件才升级。用于区分「tag 必需」与「时间窗」。 |
| `A_uniform_init` | 初始档均匀：所有初始边 L=2（无数据异质性）；tag/capture、低层优先断边保留。 |
| `A_swap_uniform` | 断边选择均匀（γ_sel=0，等同 exp4 的随机邻居选择）；级别/tag/巩固仍记录但无动力学作用。用于检验「优先打低层」是否唯一有效成分；预期与 B0 数值等价（除 RNG 采样方式相同外）。 |

## 3. 协议与主要终点

### P1（主）no-review 平衡 exp4 式软回忆
- 14 seeds（0–13），2 个 7×7 循环拉丁方：lag 索引 = `(cue_idx + seed) mod 7`，使每个 cue 在每个 lag 恰好出现 2 次 → **消除 exp4 的 cue 组成混杂**。cue/伙伴/软门/探测窗口（ext=4×12，取窗口内 max p_recall，3 伙伴平均）与 exp4 相同；t=0–11 同时驱动 7 cue ext=10。
- 主要终点：
  1. 每个 lag 的 top-3 伙伴 `soft_recall` 均值、跨 seed SD、95% bootstrap CI。
  2. 单调性：Spearman rho（lag vs recall）、下降步数/6、最大反弹；cue 中心化后的 lag 效应。
  3. 直接边指标：原始伙伴边在探测时保留率（`C>0`）、权重均值、按初始档的保留率；全图 474 条原始边的首次断裂生存曲线 `S(t)`（t=75..4800）及按数据档分层；早期损失占比 `(loss@600)/(loss@4800)`。
  4. 跨 seed 稳定性：lag 均值跨 seed SD、每 seed 的 cue 平衡均值离散度；F vs B0 配对差与 95% CI（按 seed/cue 配对，bootstrap）。
- 另跑 exp4 原始随机分配 seeds 0–3 的 B0 以核对数值复现（仅 baseline 校验）。

### P2（次）clean 全 cue 探测
- 每个 (seed, lag) 独立新场：编码后静置到 lag，再同时探测 7 cue（ext=4×12），无 prior probe；8 seeds (0–7) × 7 lags × 7 mechs。报告 top-3 soft recall、全原始邻居 recall、伙伴边保留率、全图生存率。用于区分「时间遗忘」与「单 cue 探测招募/探测历史」。

### P3 review 小实验
- 新场：编码 7 cue（t=0–11）；review = 同时驱动 7 cue ext=8.0×12 tick；测试 lag=2400，同时探测 7 cue（ext=4×12，不计巩固）。
- 条件：`none`；`single_600`；`single_1200`；`massed_1200`（1200–1235 连续 36 tick，=1 个事件）；`spaced_2`（600、1200）；`spaced_3`（600、1200、1800）。8 seeds × 7 mechs。
- 终点：机制检查（事件 onset 数、tag 捕获/升级次数与按初始档分布）；测试时 top-3 soft recall、全原始邻居 recall、伙伴/邻居边保留率与权重；按条件比较；预测（F）：升级数 spaced_3≈spaced_2(+2) > single_600(+1) > single_1200≈massed_1200≈none(0)；间隔多次在保持/回忆上优于 massed 与单次；`A_no_tag_direct` 中 single_1200 也会升级；`A_no_consol` 无升级；`A_tag_inf` 中 single_1200/massed 可捕获初始 tag；`A_swap_uniform` 无保持收益。

### P4 优先级/唤醒
- 每机制 8 seeds：idle（900 tick，meditation on）；seeded（情绪+5 邻居相位对齐，350 tick）；message（情绪 ext=10×12 @t=100，300 tick）；empty ping（seeded + t=150 注入「在吗」匹配的 在/吗 两 token ext=3×20，350 tick）。
- 终点：idle mean/max `p_speak`、frac>0.9；seeded max a / max p_speak / frac>0.9；message max a / max p_speak，且 message 峰值 > seeded 峰值；empty ping 后 top-1 是否被 ping token 抢走、ping 期间 max p_speak 是否超过 seeded 峰值。要求 F 不劣于 B0。

## 4. 事后 Ebbinghaus 对照（仅描述，不参与选择）
- 目标：Ebbinghaus savings 七点 `[.582,.442,.358,.337,.278,.254,.211]`（1885/1913；Murre & Dros 2015；Heliyon 2024；n=1、无意义音节、savings≠free recall），映射到 lags `[75,150,300,600,1200,2400,4800]` 仅作形状类比。
- 报告：直接 RMSE、Pearson r、Spearman rho、affine 校准 RMSE（仅诊断）、早期损失占比；对 P1 recall、P2 recall、全图原始边生存曲线分别报告。**若不像就如实报告**。

## 5. 判定规则
- 支持 H1（结构遗忘更分级/先快后慢）：F 的原始边按档保留率单调（L0<L1<L2<L3），且 L0 vs L3 差距显著大于 B0；F 的全图生存早期损失占比高于 B0 且 95% CI 不含 0。
- 支持 H2（exp4 式软回忆更平滑/更稳）：F 在平衡 P1 上比 B0 更单调（rho 更接近 -1 或下降步数更多）、早期降幅更大且跨 seed SD 更小，且差异 CI 不含 0；否则「未支持」。
- 支持 H3（复习/间隔）：F 中 spaced 的升级数与测试保持/回忆优于 none 与 massed；single_1200 因 tag 过期失效；消融按预测退化。
- 支持 H4（优先级不被破坏）：F 的 message > seeded、idle 不高于 B0、empty ping 不抢 top-1。
- 任何一项未达预期都按「未支持/负结果」写入报告，并保留失败/负结果；不以 Ebbinghaus 残差回改冻结配置。

## 6. 预注册修订 1（P4 empty ping，主实验运行前）

- 初始冒烟（手工检查，非主实验）发现：在 seeded 冥想（情绪+5 邻居）上注入「在吗」匹配的 在/吗 两 token、ext=3.0×20（与 exp4 prompt 激活同强度）时，**B0 基线本身**就出现 在/吗 抢到 top-1、`ping_max_speak_p=.99` > seeded 峰值 `.896`。原因是 在/吗 是真实图 token（并非零激起），而 exp4 的 seeded 冥想本来就弱（峰值 p_speak≈.90）。
- 因此 P4 同时报告两个强度，避免把「刺激强度」当成机制差异：
  - `ping_weak`：ext=0.5×20；
  - `ping_prompt`：ext=3.0×20（exp4 prompt 激活强度）。
- 判据改为：**ping token 本身是否成为 top-1**（`ping_token_took_top1`，以及最佳名次/幅度），并比较 `ping_max_speak_p` 与 seeded 峰值。两个强度都对 B0 与所有机制报告；若 B0 已失败，则如实记为「基线限制，exp5 未改变」而不是宣称 F 通过。
