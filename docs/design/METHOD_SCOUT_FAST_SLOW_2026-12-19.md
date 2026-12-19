# SurgeMind 方法侦察：fast 召回 / slow 黑盒 / integrator（2026-12-19）
> 侦察窗：13:33 起，≤15 分钟；只读文档/代码片段 + web_search（未占 GPU、未训练、未改代码/数据/product；唯一写入为本文件）。  
> 证据标记：`【实测】` 项目结果；`【代码只读】` 源码审阅；`【文献 B】` 仅摘要/检索片段，未读全文；`【类比 C】` 图像/领域迁移，只借思路；`【推断】` 本文综合，未验证；`【待验】` judge/人评等未回。  
> 文献不能证明本架构有效；所有“应该会改善”的判断都是【推断】。项目主证据见文末链接。

## 0. 一页结论

### 0.1 最推荐的三条路（按先做顺序）
1. **fast：先补“cue→node 交互 + own-positive anchor”，紧接着做 span/occurrence 节点；继续以显式召回文本为主。**
   - 审阅 `src/p2_head.py` 发现：head 的 logit 只由“节点自身特征 + 节点 token embedding”决定，**没有把当前 cue 的向量/上下文带进节点打分**；`p2_features.py` 已保存 `cue` token IDs，但 `collate_p2` 没把它交给 head（【代码只读】【推断】）。这是与“场 a 不够大”并列的根因：P3 把 a/assoc 修好后，头的打分仍是 cue-agnostic 的标量，只能学全局显著度，解释不了“同 cue、不同历史”与“同历史、不同 cue”。
   - 因此第一条最小改动：**cue 向量 → 低秩 bilinear/key-value 交互**（q 对每个节点 e_i 打分）+ **own-positive listwise/覆盖 anchor** + 相对 pair margin + 同数字/同主题 hard negatives；不要绝对正例 hinge。
   - 同时/随后做 P4 已列的 **occurrence/span 节点**：数字 run（`33` 一个 span 或两个 occurrence）、重复 token、多 token 姓名/事实短语；直接文本按 canonical span 输出，bundle 加 count/position。它直接治 age 12/35 与软前缀表达不了重复的问题。
   - 先不换场、不堆 MLP、不训 Qwen；2.1M head 的小改动 + CPU/单卡小训练即可验。
2. **slow：先做 0 训练诊断，再决定是否训练；目前最该修的是“slow→soft prefix 的条件信号”，不是 integrator。**
   - `direct_stats.json`（13:33 落盘）显示：own/shuf/zero/反事实 A/B 的 **prefix token cos 分别 .973/.9745/.9711**，soft prefix 在不同历史条件下几乎一样【实测】。这意味着即使底座愿意读前缀，也读不到多少条件差异；训练 integrator 只会把近乎相同的输入再翻译一遍。
   - 先读出 judge 结果（`【待验】`），并做零训练对照：`explicit_warm` 是否明显改变语气（证明 2B 底座可被显式语气提示影响）；own vs zero/shuf 输出是否可区分；guard 上 own 的 `stop_eos` 是否真从 .875 掉到 .6875。若 `explicit_warm` 有效而 own 无效，瓶颈在 slow 表征/soft 头；若 `explicit_warm` 也无效，先不要怪 integrator，底座语气可控性本身有限。
   - 修条件信号的最小方向：给 soft-token 头加“从 soft tokens 读回 style 目标”的辅助损失与条件分离项；若不够，再用 teacher 生成**同内容不同语气**反事实对，构造风格子空间/对比风格目标，替代当前不可学的“残差 z_style”。
   - content gate 已证明 h 学不到（5 个内容目标探针 ≤chance+.10、接近随机）；**不要继续在 h 上硬训 gate**。改为输出侧 external content guard（对比 base 与 own 的事实/实体覆盖、长度、eos、语义相似度），并诚实报 G4 content 仍不可判/未过。
3. **integrator：暂缓 8.5M 两层的 Transformer 方案；显式文本已是当前最强内容路径。**
   - 实测：synth 上 `F_text alias .844 ≈ A .875`，而 `F_soft` 仅 `.125`（probes 0）；`O_soft synth .844` 说明 oracle 前缀可被底座使用，当前是**翻译/信息密度/条件化**问题；[P2_DIRECT.md](../../experiments/exp30_fast_field_recall/P2_DIRECT.md) 与 [INTEGRATOR_PLAN.md](../../experiments/exp30_fast_field_recall/INTEGRATOR_PLAN.md)。
   - 先修 fast 覆盖并重测显式文本；只有当需要连续前缀（不是显式文本能解决）且 prefix 确实随条件变化时，才试 **1–2M 的 gated cross-attn / FiLM 小适配器**，而不是先上 8.5M；训练前先做 1 步显存探针（8GB 上冻结 2B 模型对前缀反传的激活内存未必如计划所估，属【推断】）。

**如果今天只能做一件事**：先做 fast 的 **cue→node 双线性 + own-anchor**（改动最小、直接治“D_shuf/own/覆盖互相拉扯”和 head 无 cue 的根因）；同时只读 judge 与 prefix 诊断，不启动 slow/integrator 训练。若多做一件：加 **数字/实体 span 节点**（F1）。

### 0.2 三个关键新观察
1. **head 无 cue 向量**：`p2_head.py` 的 `forward` 输入只有 `x`（每节点场特征）、`tok`、`mask`；`emb(tok)` 是节点 token embedding，`logit=out(h)`；`slot_logits` 也只含 `z` 和 `logit`，不含 query。`cue` 在 `p2_features.py` 中已保存为 token IDs（第 46 行），但 `collate_p2` 未返回它（【代码只读】）。→ 任何“cue×memory 交互”目前只能通过标量 `match/assoc/attn` 间接发生；这解释了 P3 的 a/assoc 为什么只学到 cue-independent 显著度。
2. **P3d 的 pair margin 在“两头都压低”**：P3d1 probes raw D_shuf 恢复显著 `+.044 [+.008,+.082]`，但 `own eff_pos` 仅 `.027`（P2 `.099`）、`shuf eff_pos .017`、`p_fact .323→.130`、`top8 fact .333→.210`；eff D_shuf 仍 NS。绝对正例 hinge 的 P3d2 则 `p_pos .54/p_neg .165`、ECE `.112`（【实测】[P3D_REPORT.md](../../experiments/exp30_fast_field_recall/P3D_REPORT.md)）。→ 仅“相对 margin”会奖励压低 own；仅“绝对正例 hinge”会过自信；需要**相对 margin + own-positive 排名/覆盖 anchor + 独立校准**。
3. **soft prefix 条件差异极小（近乎塌缩）**：direct 的 prefix token cos：own-shuf `.973`、own-zero `.9745`、反事实 A/B `.9711`；且 guard 上 own 的 eos 率 `.6875` vs base `.875`、长度 `66.1` vs `52.6`，可能是条件前缀带来的退化信号，需在 judge/人评中单独报（【实测】`direct_stats.json`；原因【推断】）。judge 与人评仍 PENDING，不能把“生成完成”当“语气生效”。

### 0.3 不建议走的路（先写死）
- 继续用**绝对正例 hinge / 把正例 logit 硬推高**换 raw high_conf；P3d2 已给出 ECE `.112` 的反例。不要 clip、不要用 `T>1` 后的概率冒充 raw。
- 只加 pair margin 不保 own-positive；只加覆盖损失不修 cue-specific 特征；只堆更大的 MLP 或更多随机合成数据。
- 在 **prefix own/shuf/zero cos ≈.97** 时训练 8.5M integrator 来“救 slow”；integrator 不能放大不存在的条件差异。
- 用无效的 content 标签做 GRL/正交“无泄漏证明”；G1-N 只是 noise-floor 下的“无泄漏证据”，不是零泄漏证明。
- 只用单个 LLM judge/单次评分、不看长度/位置/模板就宣布 direct 语气成功；人评与 `explicit_warm` 正对照不可省。
- 把 slow 的 6 个软 token 当作“已对齐所以底座会用”；对齐 ≠ 被使用，direct 结果和 prefix 诊断都显示中间还有条件化与效力问题。

## 1. fast：cue-specific 召回 vs 覆盖 / raw gate

### 1.1 项目证据（已有，勿重复踩坑）

| 事实 | 数字（【实测】） | 对我们的含义 |
|---|---|---|
| P2 ep4 是当前最优 | synth D_shuf eff `+.476`、fact_long `+.495`、probes/natural `+.064`，全显著；raw high_conf `.45–.79`、mid `.074–.141`；probes fact_cov `.0345`、top8 fact `.333`、complete_pos `.029` | D_shuf 与 raw 校准曾同时成立，但覆盖与 raw 两极化不够；这是 P2 应保住的下限 |
| P3 场修好、头未转化 | `a_std .049→.366`，Spearman(a,y) probes `.008→.257`；但 probes D_shuf NS（`+.039–.077`）、shuf eff_pos `.125–.172`、eff high_conf `.68–.78`、eff D_shuf NS | 全局 a/assoc 对错历史也响应；不是“a 方差”一项能解决 |
| P3d 证明 pair 有效但代价大 | probes raw D_shuf `+.044` 显著；raw high_conf `.620`、mid `.038`、ECE `.049`；但 own eff_pos `.027`、p_fact `.130`、top8 fact `.210`、dev score `.9578>.9548`；P3d2 ECE `.112` | pair margin 是“正确方向、错误实现”；需 own-anchor + hard negatives + 校准分轨 |
| 节点仍是 token type | `33→'3'` 节点一次、count=2；bundle 不能表达两个 `3` 的位置/序列；age 10/12 的 p_fact 被压低；topic 词只见一次、无直接关联 | span/occurrence 是表示层根因，不是渲染小修 |
| head 无 cue 向量 | `p2_head.py` 仅消费每节点 `x` 与 `tok`；`cue` IDs 未进 `collate_p2` | 需把 query 带进节点打分/包权重；否则只能靠标量 match/assoc |

### 1.2 文献依据（【文献 B】，只作机制/设计类比）
- **Encoding specificity**：Tulving & Thomson (1973) 强调提取成功取决于 cue 与记忆痕迹的编码匹配，而不只是记忆“强度”。→【推断】fast 的读出门应评分 `cue × memory key`，`a/s` 只作写入/显著度先验，不应是唯一召回证据。[链接](https://doi.org/10.1037/h0020071)
- **Pattern separation / conjunctive coding**：Yassa & Stark (2011) 综述海马 pattern separation；O'Reilly & McClelland (1994) 讨论 conjunctive encoding 的分离—补全权衡。→【推断】重叠事件（同数字/同主题）需要更正交、更 conjunctive 的节点（occurrence/span/position），否则错历史与 own 在节点层面不可分；不是“把场耦合调低”能替代的。[Yassa & Stark](https://doi.org/10.1016/j.tins.2011.06.006)；[O'Reilly & McClelland](https://doi.org/10.1002/hipo.450040605)
- **Associative retrieval / modern Hopfield**：Ramsauer et al. (2020) 把现代 Hopfield 更新写成对存储模式的 softmax 注意力，检索权重由 query-key 相似度决定。→【推断】可以把 `α_i = softmax(β s(q,k_i))` 当读出头设计语言；低温度/软 gate 是软锐化。注意：本文不主张把整个场改写成 dense Hopfield；只是说明读出门应有显式 query-key 项。[链接](https://arxiv.org/abs/2008.02217)
- **Hard negatives**：Robinson et al. (2021) 表明 contrastive learning 受益于难负例。→【推断】错历史负例应从“随机换一条”升级为“同数字/同主题/同实体结构”的 hard negatives，train-only 挖掘；否则模型仍可靠全局显著度区分。[链接](https://arxiv.org/abs/2010.04592)
- **Chunk/span-level retrieval**：RETRO（Borgeaud et al. 2022）用 chunk 级键检索，FiD（Izacard & Grave 2021）融合 passage；它们说明检索单元不必是单 token，且 chunk 化能承载局部上下文。→【推断】fast 的“召回头包”可让 span/occurrence 成为一等单元；具体 2–4 token 还是更大 chunk 必须实验，不能照搬 64-token/段落结论。[RETRO](https://arxiv.org/abs/2112.04426)；[FiD](https://arxiv.org/abs/2007.01282)

### 1.3 可落地路径

#### F1（首选，表示层）：混合 occurrence/span 节点，保留 token-type 回退
- **做什么**：
  1. 数字 run 建 span 节点：`33` → 一个 `digit_run` 节点（文本 `"33"`；或 occurrence 节点 `3@pos1,3@pos2` 绑定同一 run）；`33岁` 可再有一个 fact span。保留原 token-type 节点仅作回退/兼容，不要求全部重复建节点。
  2. 重复 token/实体用 occurrence 或 `(token, count, positions)` 复合节点；姓名/偏好/计划等多 token 事实用连续 span 节点（边界可由训练数据的 gold/aliases 与分词 run 共同给出，不读 eval）。
  3. bundle 的 slot 输入加入 `count_embedding / relative_position / is_span / span_len`；显式文本按 canonical span/run 渲染（已有 runs+digit-multiplicity v2 的正确方向）；数字 span 用 canonical 数字串，不只靠 count 重复。
  4. 软前缀也要能表达重复/顺序：每个 span slot 用 span embedding（mean/attention pool）+ count/position，不只把 token embedding 相加；K=8 可能不够，先测 K=12–16，但不要把“加槽数”当唯一手段。
- **预期（【推断】）**：age 12/35、top8 fact、fact_cov、complete 上升；`F_text`/`O_text` probes 上升；soft prefix 对数字/多 token 事实更可读。synth/fact_long 可能因节点更稀疏而波动，要单独报。
- **风险**：节点数/稀疏度上升；span 边界错误；OOV/长尾 span 嵌入弱；labels 与 span 对齐成本；soft prefix K 变大后 slot 塌缩；直接文本可能出现 span 重复/顺序伪影。**先只加“数字 run + 多 token 姓名/事实 span”，不要一次性全量替换。**
- **最小实验（不训 Qwen）**：在现有 P2/P3d 数据上构建 hybrid span 特征（train-only 生成；eval 不改），只跑 2–3 个变体：`token-type`（对照）→`+digit/name span`→`+occurrence`；同 dev 选型、同 eval 报 `top8 fact / fact_cov / complete / D_shuf / raw ECE / calibration`。验收不要看单一总分：probes `top8 fact ≥.40、fact_cov ≥.05、complete_pos ≥.05`，synth `fact_cov ≥.20、top8 fact ≥.97`，同时 D_shuf 不低于 P2 且 raw ECE 不明显变差（数值目标来自 [P4_PLAN.md](../../experiments/exp30_fast_field_recall/P4_PLAN.md)，是门槛建议，不是文献保证）。

#### F2（首选，头/损失）：cue-conditioned bilinear/key-value + own-positive anchor + 相对 pair margin + hard negatives
- **头和输入**：
  - 把 `cue` token IDs 的冻结嵌入做 mean（可加最后 cue token、cue 位置加权），得 `q`；用低秩投影 `u=W_q q`（r=32/64）、`v_i=W_k e_i`，节点分 `s_i += (u·v_i)/sqrt(r)`；或把 `q` 与 `u⊙v_i` 拼入 MLP。q 的参数量约 `2048×r×2`（r=64 约 0.26M），总头仍在 ~2.4M。
  - 进一步：slot 权重也由 query-conditioned 分数加 logit 产生；`α_b = softmax(slot(q,x,e)+λ s_i)`，bundle 才会随 cue 变。
  - 若 bilinear 仍学不到“多大→岁/数字”或“烦恼→主题词”，再加一个 **train-only 的 query→答案类型/关键词多标签辅助头**（小 MLP，不是手写规则、不生成回复）帮助打分；这是从 query expansion 文献借的思路（[Query2doc](https://arxiv.org/abs/2303.07678)、[HyDE](https://arxiv.org/abs/2212.10496)），但本项目的版本应是可学习小头，不是让底座生成假设答案。
- **损失（建议组合，按 dev 调权，不看 eval）**：
  - 基础：加权 BCE + Brier + `λ_cov`（fact/rel coverage）+ 小权重 `mid mass`（中段质量惩罚；注意方向：`4p(1-p)` 正系数压中段，`0.5p(1-p)` 会把概率推向 .5；slow P2 已踩过后者的坑）。
  - **own-positive anchor（关键）**：对每项的 own fact/正例集合 `P_i`，用 listwise/softmax 质量或 per-item top-k 覆盖：
    `L_anchor = -log( Σ_{j∈P_i} softmax_j(s_j/τ) )`（或 `1 - top-k 正例质量`）。
    这是排名/包级 anchor，**不是** `relu(m - s_pos)` 这种固定绝对 logit hinge；前者不会逼迫概率过自信。
  - **pair margin**：`L_pair = relu(m − (s_own_pos − s_shuf_pos))`，用同数字/同主题/同结构错历史；只作相对项；权重 0.5–1.0，避免盖过 anchor。
  - **hard negatives**：从训练池按数字/主题/实体/词面重叠挖掘；另加 **wrong-cue 对照**（同 history、错 cue），与 own cue/own history、own cue/wrong history 构成 2×2，分别报 `D_history`、`D_cue`。当前只测 D_shuf，缺 wrong-cue 这一格（P2_REPORT §4 也承认）。
- **为什么 D_shuf 与 own/coverage 会拉扯（【推断】，有 P3d 数字支持）**：
  `pair margin` 只要求 `s_own − s_shuf ≥ m`。当 own/shuf 共享一个 cue 驱动的全局项（P3 的 a/assoc 在错历史也高），模型把两项一起压低即可满足 margin，损失没有项要求 `s_own` 绝对更高；正例稀少（~8–13%）且 early 覆盖权重小，pair 梯度容易主导，于是出现 P3d 的 `own eff .027 / shuf .017`。`wrong` 权重与 `pair` 权重越大，这种“压低 own”越明显；反过来，用固定绝对正例 hinge 硬推高 `s_own`，又会让 raw p 过自信（P3d2 ECE `.112`）。**解耦办法：训练期用相对/排名项做 separation，用 own anchor 保召回质量，把“概率校准/高置信”移出该阶段。**
- **预期（【推断】）**：own eff/raw 与 D_shuf 同升；probes top8/cov 改善；raw 校准不崩；wrong-cue 应显著低于 own-cue。风险：bilinear 过拟合（2.1M/3.6k items）、hard negative 标签噪声、pair 权重仍需小网格；**头容量不用先加**。
- **最小实验**：P2 head 加 cue 输入 + bilinear（r=32/64），损失只加 `own anchor` 与 hard-negative pair；对照 P2 ep4 与 P3d1；CPU/单卡 30–130s 量级；dev 选型；再对现有 own 特征做 wrong-cue 评估（需重跑小场，CPU 单线程；不训练）。验收：probes eff D_shuf 显著且 own eff_pos > P2 `.10`、top8 fact ≥.40、fact_cov ≥.05；synth D_shuf ≥.45；raw ECE ≤ P2 同量级；否则不替换。

#### F3（校准/选择性预测）：两阶段 + 分轨，不再用单一 p 同时背两个目标
- **为什么**：P2 是“raw 校准好、raw 不两极化”；P3d 是“raw 两极化略好、覆盖差、own 被压低”；slow 是“raw 两极化好、ECE 差；Platt 校准好、两极化毁”。这说明 **校准（reliability）与锐度/两极化（sharpness）不是同一目标**；在正例本身不确定/覆盖不足时，二者存在 Pareto 张力。相关文献：Guo et al. (2017) 温度缩放；Kull et al. (2017) beta calibration；Geifman & El-Yaniv (2017) selective classification；Mukhoti et al. (2020) focal loss 可改善校准（在其设定下，不保证这里）。[Guo](https://arxiv.org/abs/1706.04599)；[Kull](https://doi.org/10.1214/17-EJS1338SI)；[Geifman & El-Yaniv](https://arxiv.org/abs/1705.08500)；[Mukhoti](https://arxiv.org/abs/2002.09437)
- **建议**：
  1. **Stage A（表示/排序）**：F1+F2，用 BCE+Brier+own anchor+pair+coverage；不用绝对 pos hinge；保留 raw logits。
  2. **Stage B（校准）**：在独立 calibration split（从 train/dev 按 dialogue/item 切，不碰 eval）上拟合 temperature+bias / Platt / **beta calibration**；数据够再试 isotonic；报告 `pre-cal / post-cal` 的 ECE、Brier、可靠性曲线（含每 bin 样本数与 CI）。P2 的 dev 只有 192，拟合校准易过拟合，建议用 train+dev 的 cross-validation 或扩大 dev；eval 只最终报一次。
  3. **Stage C（选择性/高置信）**：如果校准后的 raw 仍达不到 high_conf≥85%/mid<10%，不要用 gain 冒充；改报 **risk–coverage**：按置信度/ margin/集成不确定性选出高置信子集，报覆盖率、该子集准确率、错误率、ECE；内部仍可软路由（不设硬阈值）。高置信是“选择后的子集”，不是全量 raw 概率天然两极。
- **raw gate 更可信的组合（【推断】）**：Brier/log loss 为主（proper scoring），ECE+可靠性曲线为校准报告，high_conf/mid 为分布报告；`mid` 用 **middle-band mass** 而不是仅 `4p(1-p)` 样本项；beta calibration 优先于只做 Platt（Platt 会把两极拉回中间）；focal loss 只作小网格对照，不作默认（它可能改变类别平衡/校准，且当前问题更像正例覆盖与标签不确定，不是单纯 easy/hard 不均衡）。P2 的 T=2 在 dev 可到 high_conf `.879`/mid `.035`，但 ECE 从 `.020` 升到 `.058`，gain2 在 eval probes/synth 的 eff high_conf 也只有 `.788/.821`——**任何 T>1 的结果都只能叫 post-hoc 校准/软锐化，不能冒充 raw**。
- **验收**：若 F1/F2 后 raw 仍 <85%，如实记为“P4 缺口”并给 selective 指标；不要为了 85% 牺牲 own 覆盖或改阈值。目标顺序应是：先保 own/coverage/D_shuf/校准，再谈 raw 两极化；若三者不可兼得，优先保内容覆盖与校准，因为底座生成依赖召回内容。

### 1.4 fast 明确不建议
- 只把 `mid_reg`/`pair_weight` 继续加大：P3d 已显示会压 own/覆盖；`pair` 必须配 own anchor + hard negatives。
- 把 `a/assoc` 直接喂进 bilinear 而不做 cue-specific 交互：P3 的 a/assoc 在错历史也高，仍是 cue-agnostic。
- 用 eval probes 做 hard-negative 挖掘、阈值/温度选型或 early stop；train-only 合成，test 封存。
- 改 Qwen/LoRA/在线 BP；fast 的失败不是底座容量问题，先修召回与表示。

## 2. slow：风格/内容纠缠、soft tokens 是否真的生效

### 2.1 项目证据（截至 13:33）

| 维度 | 事实（【实测】） | 解释/边界（【推断】） |
|---|---|---|
| 风格可学 | raw low-rank r16：style R² `.386/.290/.355`、cos `.636/.557/.619`；残差 z_style 从 context 不可预测（val R² `−.039/−.312`） | 可学的是 **reply hidden 的低秩可预测部分**；它仍含内容。残差化目标不可学，不能靠它“去内容” |
| 泄漏 | G1-N（noise-floor）仅 bow_svd8 有效标签；full R² `−.050/−.097` vs shuf `−.106/−.126`；PC1 工具有效性弱；严格 ΔCI 旧判据未过 | 不能宣称零泄漏、也不能宣称泄漏已修；内容标签单族/弱；需真实 fact/实体标签再验 |
| content gate | 5 个候选（Δbow_svd8、bow 残差范数、bow norm、Δbow mean、Δhash）h 探针 ≤chance+.10、接近随机；Δbow_svd8 探针 `.486≈chance` | 当前**目标不可学/工具无效**；调 loss/GRL/orth 不能把不可学变可学 |
| tone gate | raw_pre 两极 `86.75%/5.75%`，但 ECE `.203–.223`；Platt `7.08%/51.5%`、ECE `.042`；约束温度 `73.75/10.42/ECE .167`；无配置同时满足 raw≥85 & mid<10 & ECE≤.12 | 同一 1D score 上校准与两极的 Pareto；目标噪声/过自信是根因之一；G4 仍 FAIL |
| slot/readout | per-sample Gram whitening mean `.0001`/max `.0002`；readout refit R² `.391`；soft-token head 未带 whitening 重训 | 槽几何可修，但“soft tokens 是否携带条件”未验证（见下） |
| direct 探索 | 24 tone + 8 CF + 16 guard；greedy 64；prefix 6×2048；history 不进 prompt；prefix token cos：own-shuf `.973`、own-zero `.9745`、A/B `.9711`；reply len base/own/shuf/zero/explicit_warm `107.7/107.6/109.5/107.6/110.4`；guard（base/own/shuf）fact_hit 全 `.0625`；own `stop_eos .6875` vs base `.875`；own guard len `66.1` vs base `52.6` | 生成已完成但 judge/人评 PENDING；**prefix 条件差异极小**是最硬的预警；guard 的 eos/长度退化需单独审查；不能把 exploratory 当 G4 pass |

### 2.2 文献依据（【文献 B/C】；注意多为图像/领域类比）
- **风格–内容分离**：Fader Networks 用属性分类器对抗地移除属性；β-VAE 用约束隐空间促进解耦；GRL 做领域不变特征。它们说明“对抗/正交/瓶颈”是可行工具，但都是在图像属性或领域适应设定下；**不证明文本回复隐状态里 style/content 可干净分离**。[Fader](https://arxiv.org/abs/1706.00409)；[β-VAE](https://openreview.net/forum?id=Sy2fzU9gl)；[GRL](https://arxiv.org/abs/1505.07818)
- **文本风格迁移**：Fu et al. (2018) 将“迁移强度”和“内容保持”分开评；2025 IEEE Access 论文与 “Mind the Style Gap” 指出风格迁移中内容/风格纠缠与内容保持指标本身存在测量问题。→【推断】不能只看一个 style R² 或一个 judge 总分；必须 output-level 内容 guard + 人评小样；指标/自动评分有偏。[Fu et al.](https://doi.org/10.1609/aaai.v32i1.11330)；[IEEE Access 2025 综述](https://doi.org/10.1109/ACCESS.2025.3548967)；[Mind the Style Gap](https://aclanthology.org/2025.findings-emnlp.1175/)
- **Soft prompt / hard prompt 的尺度效应**：Prefix-Tuning 优化连续前缀；Prompt Tuning 的论文明确说其相对全参数微调的竞争力随模型尺度增大而提升（“超过十亿参数才缩小差距”）；Memory Transformer 也报告 memory tokens 在 GLUE 上 mixed。→【推断】2B 冻结底座 + 6 个软 token 并不是软提示最有利的区间；“对齐”不等于高效条件化；显式控制提示/硬 token 值得作上界对照。[Prefix-Tuning](https://arxiv.org/abs/2101.00190)；[Prompt Tuning](https://aclanthology.org/2021.emnlp-main.243/)；[Memory Transformer](https://arxiv.org/abs/2006.11527)
- **Activation steering**：ActAdd 与 CAA 用对比样本在残差流上构造 steering vector，推理时即可改变风格/行为，无需训练底座。→【推断】对 slow 是很好的“上界/归因诊断”：若 steering 有效而 soft prefix 无效，则瓶颈在 prefix/表征接口；若 steering 也无效，2B 底座本身的可控性有限。仅作诊断，不直接当产品方案（改层间激活、偏离当前接口）。[ActAdd](https://arxiv.org/abs/2308.10248)；[CAA](https://aclanthology.org/2024.acl-long.828/)

### 2.3 可落地路径

#### S1（先做，0 训练）：prefix 条件性诊断 + judge 规范读取
- **先算 4 个数**（直接读已落盘的 direct 输出/前缀；不占 GPU）：
  1. 各条件（base/own/shuf/zero/random/explicit_warm）的 prefix pairwise cos / L2 / 每槽方差；与 h 的 history 差异（G5 的 L2 `.183` vs zero）对照。当前已知 token cos `.973–.975`，说明条件信息在 soft head 大量丢失或未随 h 变；需定位是 h 近常数、soft_head bias 主导、还是槽间平均造成。**先不要训 integrator。**
  2. 输出级相同率/语义相似度：own vs zero/shuf 的回复是否近重复；若前缀近同 + 输出近同，judge 很难看到差异，先修信号。
  3. 检查 `explicit_warm` vs base 的 judge/相似度：这是“底座可被自然语言语气提示改变”的**正对照**；若它有效而 own 无效，瓶颈在 slow→prefix；若它也无效，先别把希望寄托在 integrator。
  4. guard 的 own eos/长度/事实：`stop_eos .6875` 需与 base `.875` 做配对检验；若 own 条件降低 eos，说明前缀可能损害格式/终止，应作为内容保持的负信号单独报（即使 judge 语气更好）。
- **judge 读取（【待验】）**：使用现有 judge packets，盲评、条件隐藏、顺序随机/正反各一次；用 `explicit_warm` 作正对照、`random`/`zero`/`shuf` 作负对照；报 pairwise 胜率/差值的配对 bootstrap CI、judge 间一致性、与长度/模板/重复的相关；再与 12–16 人评盲评对照。**不要先看哪个条件“应该赢”再挑 judge。**
- **决策树（【推断】）**：
  - `explicit_warm > base` 明显、`own ≈ zero/shuf`、prefix cos ≈ `.97` → 先做 S2（soft 条件化 + 反事实目标），不是 integrator。
  - `explicit_warm ≈ base`、judge 分不出任何条件 → 底座对本题语气可控性弱/题面难；先检查 prompts/judge 灵敏度，不要训练 integrator；考虑换更明确的控制提示或更大底座（后者超出当前 8GB/不训 Qwen 约束）。
  - `own` 与 zero/shuf 有可测差异、内容保持 OK、但幅度小 → direct 路线部分成立；优先调 soft-token 强度/注入位置/层与 gate，而不是换任务头。
- **“只改长度/模板”防伪**：输出侧报长度、模板率、重复率、首句相似度；judge 用成对同题比较并交换顺序；报告长度分层的胜率/把长度作协变量的残差化胜率（参考 [Dubois et al. 2024](https://arxiv.org/abs/2404.04475) 的长度控制）；要求 tone 差异出现在**内容保持对照**下，而不是更长/更套话。

#### S2（条件化修复，分两步；先 CPU，后按需 Qwen 窗口）

**S2a（无需新数据/新 Qwen 特征，最小）**：给 soft-token 头加直接的条件化目标；当前 soft tokens 在训练中主要靠弱辅助，容易变成“近常数前缀”。
- 加 `prefix_style_readout`：从 mean/拼接 soft tokens 预测 raw low-rank style target（r16）或 style readout；`L_soft_style` 权重从 .2 提到能驱动 prefix 变化的水平；同时保留 `style_head` 的 G2 指标，不拿 G2 当 soft token 的条件化证明。
- 条件分离项：对同一条样本，比较 `h_own` vs `h_zero`（及不同历史）的 soft tokens；用 soft token 的 pairwise cos 做“不要塌缩”的 hinge/对比项（只拉条件间距离，不编造内容目标）。可加槽间 max-pair 去相关（目前 mean 已低、max 用 whitening 已压到 .0002；先保几何，不要牺牲 G2）。
- 训练后验收：`prefix own-zero cos` 从 .97 明显下降（例如 ≤.85 作为工程诊断，不是文献阈值），prefix 能线性读出 style 目标，同时 G2 不降；再进 direct judge。若 soft head 仍学不动，检查是否应绕过深层 soft_head，改为 `h → 线性/低秩 projection → K×2048`，或把 h 的某一低维 style 分量直接调制 prefix（FiLM）；这是【推断】的简化方案。

**S2b（需要反事实数据；若 S2a 不够再做）**：用 teacher 构造风格反事实对，学“配对风格子空间/对比风格目标”，替代不可学的残差化。
- **数据**：在 train split 的回复上，用独立 teacher/judge（可用另一 prompt 的 Qwen 或外部模型；遵守单 Qwen 窗口）生成“同内容、不同语气”的改写（2–4 种语气变体）；用实体/关键事实覆盖、char bigram、长度过滤保留内容，人工/自动抽检；**train-only，不读 eval**。不要把手写 10 维 tone/策略标签作为 slow 主目标；teacher 的语气提示只用于产生反事实对/风格方向，是黑盒辅助数据（若 root 认为越界，可退化为同内容不同采样的自动配对，但信号更弱）。
- **目标**：用配对差 `Δz = z_reply(tone B) − z_reply(tone A)` 的 top PC / 对比编码器，构造对内容变化不敏感的 **style subspace/target**；训练 h_slow 预测该 style 投影，并加 **paired contrastive loss**（同内容不同语气在 style 空间分离；同语气不同内容靠近）+ content-invariance（只在有效内容标签/探针上，先别上 GRL）。这比当前“content ridge 残差 top-PC”更稳：内容预测器 train `.541`/val `.159` 过拟合，残差目标本就不稳定（【实测】[P2_REPORT.md](../../experiments/exp31_slow_blackbox/P2_REPORT.md)）。
- **层/池化**：若拿到 Qwen 窗口，额外抽 `last token / mean / 中间层`，比较“style R² 高且 content 探针低”的层；不要默认 mean 的 z_reply 最好；这对 activation steering 的层选择也必要。若没有窗口，先只做 S2a + 现有特征，不要空等。
- **验收**：G2 不降；G1 用真实 fact/实体（需补缓存/标注）+ 现有 bow_svd8 复验；prefix 条件 cos 明显下降；direct judge（blind）own vs zero/shuf 出现可测语气差且内容 guard 不掉；否则如实报负结果。
- **风险**：teacher 改写改变内容/事实；配对少（先 200–400 对 pilot）；风格方向混入内容/长度；文本风格“可分离”可能本来就不干净；这些都是【推断】需要实测否证。

#### S3（soft 仍弱时的上界/备选；不是第一选择）：显式控制提示、学习型硬控制 token、activation steering
- **显式控制提示上界**：direct 已有 `explicit_warm`；再补 1–2 个明确语气提示（如“更冷静/更亲昵/更强势”的教师改写或系统提示），与 soft prefix 同题盲评。若显式提示明显改变语气，说明“底座可控、接口/信息不足”，这时才值得做更强调制。
- **学习型硬控制 token**：slow 状态 → 小型 codebook（4–8 个从 Qwen 词表/embedding 学出的控制 token，或受限 LM head 的 4–8 个 slot）；不是手写 tone 词典，也不是整句生成。优点：离散 token 可读、可拼文本、与底座对齐；缺点：离散优化不稳定、可能泄漏内容/塌缩、可能只重复高频词。先与 `explicit_warm`、soft prefix 三方比较；只在内容 guard+judge 都过时才考虑作为 fallback。
- **Activation steering（归因上界，不直接产品化）**：用反事实对的残差差构造 mid-layer style 方向，推理时 `h ← h + α v`，扫 1–2 层与 α；若可显著改语气且保内容，则慢状态的信息应注入**层间/FiLM/小调制器**，而不是只压到输入前缀。若 steering 失败，强烈提示“2B base 可控性/数据问题”，不要再花时间训 prefix integrator。需要 root 同意改接口，且不能宣称已按当前 K×2048 方案落地。

#### S4（content gate 改为外置 guard；G1 先补真标签）
- **结论**：当前 h 对内容风险不可学（探针 ≤chance+.10、接近随机）；5 个候选都失败；G1 仅单族标签。**不要继续在 h 上训 content gate / 加 GRL 权重来“假过”。** 把 G4 content 如实记为 FAIL/不可判。
- **外置 content guard（安全/审计锚，不是 slow 的 gate）**：生成后比较 `base` 与 `own`（同 prompt/seed）：
  1. 事实/实体保持：guard 集应扩充真实 fact/实体（当前 16 条在 base/own/shuf 的 fact_hit 全 .0625，区分度太低）；检查 own 是否**丢掉 base 已有的事实/实体**（用 Δ，而非只看 gold hit，因为 slow 本就不负责加事实）。
  2. 表征保持：char bigram/embedding 余弦、长度、eos、重复率；当前 own guard 的 eos/长度退化要计入。
  3. 若 Δ 超软阈值，降权/回退到 base 或 neutral prefix（软 fallback，不是硬阈值）；这是输出侧外部 guard，架构上可作为安全/审计锚，需在报告中明确“不是 slow 学到的 content gate”。
- **G1 补强**：用真实 fact/实体标签（train/val；test 封存）重抽缓存或从已有数据构造，先验正对照（z_reply 能预测、shuffle 近 chance）再判；在此之前只维持 G1-N 的限定结论，不宣称零泄漏。

#### S5：tone gate 的 Pareto：分轨，不要硬凑一个分数
- **现状**：raw_pre 两极好/ECE 差；Platt ECE 好/两极毁；约束温度折中仍 fail。**这是同一概率的两目标冲突，不是 clip 能修。**
- **可落地顺序**：
  1. **去噪/增强目标**：当前自监督 `model_delta_tone` 是相对 Δstyle 的中位分裂；检查标签稳定性，用多 teacher/多 judge、连续 Δstyle 回归、或多次采样平均降低噪声；扩大 cal/val；目标更干净后 raw ECE 才可能自然下降。
  2. **校准方法对照**：beta calibration（可拟合非对称/偏斜）优先于只做 Platt；试温度+偏置、分段窄温度、isotonic（数据够时）；均在独立 cal split，报 reliability 与 CI；不要只报单一 ECE。
  3. **分轨**：`raw_pre`（两极但未校准）与 `raw_cal`（校准但收缩）都保留；**不要拿 Platt 后的低 high_conf 去否定语气信号，也不要拿 raw_pre 去冒充校准**。下游用哪个作软 gate，按实际语气效果/风险分层决定（`raw_pre` 更“敢开”，`raw_cal` 更保守）；二者都需报 G4 未达标的实话。
  4. **选择性干预**：仅在 gate 高置信时加大语气，模糊样本回退到接近 base/neutral 的软权重；报“干预覆盖率—语气收益—内容风险”曲线。若严格全量 raw≥85/mid<10/ECE≤.12 仍不能同时满足，写清 Pareto 边界，不靠 gain/clip 假过。
- **文献参考**：同时校准/锐度的讨论见 Guo、Kull、Mukhoti；选择性预测见 Geifman & El-Yaniv（上）。focal loss 可作小网格对照，但不要默认它能解决目标噪声与覆盖不足。

### 2.4 slow 明确不建议
- 在 prefix cos `.97` 时直接训练 8.5M prefix integrator；先修 S2a/S1。
- 继续用 content ridge 残差 top-PC 当 style target（已证不可预测）；继续用无效内容标签做 GRL/orth 并宣称无泄漏。
- 把 `0.5·p(1-p)` 当“中段惩罚”——方向反了，会把概率推向 .5；应改成正系数 `4p(1-p)` 或 middle-band mass penalty（slow P2 的失败已表明）。
- 手写 10 维 tone/5 策略/11 act 当 slow 主损失（违背黑盒口径）；把 judge 分当人评真值；只报长度/模板效应。
- 为“让语气变强”而牺牲 eos/长度/内容保持；G4 尚未通过，不要把 exploratory direct 写成成功。

## 3. integrator：显式文本已能整合，最小结构该选什么

### 3.1 项目证据
- **显式文本 vs 软前缀**：synth `F_text alias .844 / complete .406 / D_shuf +.844` ≈ A `.875`；`F_soft synth .125`、probes 0；`O_soft synth .844`（oracle 前缀可行），说明问题不是“2B 完全不会读 embedding”，而是**学到的 bundle/前缀信息密度与对齐不足**；同时 `O_text probes .40 < A .743` 说明底座对显式笔记的采用也有边界。[P2_DIRECT.md](../../experiments/exp30_fast_field_recall/P2_DIRECT.md)
- **当前 integrator 方案**：`INTEGRATOR_PLAN.md` 是 ~8.5M：slot LayerNorm→MLP 2.1M + 2 层 TransformerEncoder (d512, 6.3M) + out 1.05M；输出 8–16×2048 前缀，冻结 Qwen 反传前缀；尚未训练、未做显存实测。
- **slow 的特殊限制**：若 soft prefix 条件差异只有 cos `.97`，integrator 的输入对 own/shuf/zero 几乎相同，不能凭空生成语气差；**integrator 不能替代 S2**（【推断】）。

### 3.2 文献依据（【文献 B】；多为大模型/多模态，不是本项目证据）
- **Flamingo / Perceiver / BLIP-2 Q-Former**：冻结大底座 + 轻量 resampler/cross-attn 适配器，在大规模多模态数据上有效；Perceiver 用少量 latent queries 迭代注意；Q-Former 用 learned queries 桥接冻结编码器与冻结 LLM。→【推断】“cross-attn/resampler”方向合理，但它们面向大得多的输入/模型/数据；本项目的输入只有 8 个 bundle 槽 + 低维 slow 状态，2 层 Transformer + 8.5M 很可能过参数化。[Flamingo](https://arxiv.org/abs/2204.14198)；[Perceiver](https://arxiv.org/abs/2103.03206)；[BLIP-2](https://arxiv.org/abs/2301.12597)
- **Prompt tuning / prefix 的尺度效应、memory tokens 的 mixed 结果**：见 §2.2。→【推断】8–16 个软 token 在 2B 冻结模型上未必有足够容量；显式文本仍应是强基线，任何 integrator 必须证明**超过 F_text**，而不只是超过 F_soft。[Prompt Tuning](https://aclanthology.org/2021.emnlp-main.243/)
- **轻量适配器/调制**：Houlsby adapters 证明小瓶颈层可参数高效；FiLM 用特征级仿射调制做条件化；Memory Transformer 显示 memory tokens 并非总稳赢。→【推断】若必须做，优先 1 层、小瓶颈、门控残差/FiLM，而不是深 Transformer。[Houlsby](https://arxiv.org/abs/1902.00751)；[FiLM](https://arxiv.org/abs/1709.07871)；[Memory Transformer](https://arxiv.org/abs/2006.11527)

### 3.3 可落地路径

#### I1（首选）：显式文本为主，不训 integrator；先修 fast 覆盖
- 先把 F1/F2 做完，重跑单 Qwen direct（probes35/synth32；F_text/F_shuf_text/O_text/A/C）；目标 `probes F_text ≥.30–.40` 且 `F_text` 相对 `F_shuf` 显著、complete/cov 明显上升；synth 保持 ≈.84–.87。
- 若显式文本在 probes 上也到 .3–.4，则“内容整合”问题基本由底座+文本解决；integrator 只在需要**连续前缀/嵌入输入**（如省 token、批量/低延迟、slow 语气与 fast 在同一前缀中耦合）时才有净收益论证。
- 显式文本路径还能规避 8GB 下 Qwen 反传的显存与工程风险，是最省时间的选择。

#### I2（条件触发）：1–2M gated cross-attn / FiLM 小适配器，不是 8.5M 两层 Transformer
- **结构建议（【推断】）**：`fast bundle (K×2048) + slow state/h` → 1 层 **cross-attn 或 Perceiver-resampler**（4–8 个 learned queries，d=256–512，head=4–8）→ 输出 8–16×2048；加门控残差与每槽 FiLM（scale/shift 由 slow state 生成）；总 1–2M。先不加 2 层 FFN Transformer；先不把 current message 加进去（底座已有 current，避免重复/记忆化；若加，先做消融）。
- **训练**：冻结 Qwen/fast/slow；只训适配器；用 train split 的 gold 回答做 teacher-forced token CE + 内容覆盖（fact/entity）+ 小权重 style aux；**先测 1 步显存**：8GB 上 Qwen 5GB + 2B 参数反向激活可能超预期；若超，改用 gradient checkpointing / 只对前缀层反传 / 缓存中间层特征（实现难度上升）；否则回到 I1 或 I3。不要用 integrator 的 NLL 回传 fast/slow。
- **最小评估**：同 P2_DIRECT 协议，加 `F_int / F_int_shuf / O_int`；与 **F_text**（主基线）、F_soft、A、C、explicit_warm 比；报 content（alias/strict/complete/cov）、D_shuf、模板/长度/eos、judge/human。成功门槛建议：`F_int synth ≥ F_text−.10`、`probes > F_soft+.15` 且 D_shuf 显著、内容 guard 不掉；否则结论“软前缀路径不值得，显式文本为主”，不硬推。
- **风险**：Qwen 反传显存/时间；2400–3600 条上过拟合；8 槽输入的信息量不足以支撑 8.5M；翻译器可能只学模板/长度；slow 条件信号仍塌缩时 F_int≈F_int_shuf。先做小适配器+早停/小网格，别按 8.5M 方案直接开跑。

#### I3（若 steering 诊断成功）：层间小调制器，而非仅输入前缀
- 如果 S3 的 activation steering 能在 mid-layer 显著改语气且保内容，说明应把 slow 状态注入层间（FiLM/门控 residual/低秩 delta-W 只作用于小适配器，不训 Qwen 本体）。这可作为 integrator 的第二形态（接口需 root 同意，且不改变“不训 Qwen”的边界）。
- 先只做推理上界验证；若上界都不成立，不训层间适配器。若成立，再与 I1 显式文本/ I2 前缀比较，按增量决定。

### 3.4 integrator 评估的“增量”怎么算
- **内容增量**：F_int vs F_text（不是 vs F_soft）；同时报 F_int vs O_text/A 作为上界差。不能只看 NLL；alias/strict/complete/cov/fact 命中、D_shuf、输出相同率。
- **语气增量**：own vs base/zero/shuf 的 blind judge + 人评；`explicit_warm` 作正对照；长度/模板/重复协变量；内容 guard 同步报。fast 与 slow 指标分开，不许用 integrator 的生成质量冒充 fast 召回或 slow 成功。
- **是否只学风格/丢内容**：若 F_int 的 content 低于 F_text 但 judge 语气更好，不算整合成功；若只改长度/模板，不算语气成功。
- **何时停**：若显式文本 probes 已达标，或 I2 在内容/D_shuf 上无增量、只改风格/长度，则停止 integrator；把时间还给 fast 覆盖与 slow 条件化。test 封存，最终只跑一次。

## 4. 给 root 的最短执行顺序（建议）

| 顺序 | 动作 | 资源/成本 | 决策/验收 |
|---:|---|---|---|
| 0 | 读 direct judge（两个 judge pass）与人评状态；算 prefix 条件 cos/L2、own/zero/shuf 输出相同率、guard Δeos/长度；确认 `explicit_warm` 是否为正对照 | 0 GPU / 0 训练 | 若 prefix cos 仍 ≈.97→先 S2a；若 explicit_warm 也无效→先查底座可控性/judge，不训 integrator |
| 1 | fast **F2**：P2 head 加 cue 向量 + bilinear/attention 打分 + own-positive listwise anchor + hard-negative pair margin；wrong-cue 2×2 评估 | CPU/小 GPU，2.1–2.4M；~30–130s/次量级；不加载 Qwen | probes eff D_shuf 显著、own eff/raw 与 top8/cov 超 P2、raw ECE 不崩；否则保留 P2 ep4 |
| 2 | fast **F1**：数字 run/多 token 实体 span + occurrence 混合节点；bundle count/position；canonical span 渲染；与 F2 合并/消融 | 数据/特征重建 CPU 单线程；小头训练 | probes age/topic 覆盖、top8 fact、complete 上升；synth 不退化；D_shuf 保持 |
| 3 | 过 dev/门槛后，单 Qwen direct 重测（probes/synth，F_text/F_shuf/O_text/A/C；显式 eos） | 单 Qwen 窗口 ~3–4min | `probes F_text ≥.30–.40`、D_shuf 显著；否则先不训 integrator |
| 4 | slow **S1** 已做；若信号在，做 **S2a** soft-token 条件化（辅助 readout/分离项）；仍弱且数据可行→S2b 反事实对/风格子空间；同时外置 content guard | S2a 小模型 GPU/CPU；S2b 需 Qwen 特征/改写窗口 | G2 不降、prefix 条件 cos 明显下降、G1 有效标签/真标签复验、judge 有增量；否则如实报 |
| 5 | 仅在上述需要连续前缀且 F_text 达标后，试 **I2** 1–2M gated adapter；先 1 步显存探针；否则走 I1 显式文本 | Qwen 单窗口；显存需实测 | F_int 内容 ≥ F_text−.10、D_shuf、judge 增量；否则停止 |
| 6 | slow tone gate：beta/iso 校准对照 + 目标去噪 + selective 分轨；G4 仍按 Pareto 如实报；或 S3 steering/hard control 上界 | 0–小 GPU | 若仍不能同时过 raw 85/10 + ECE≤.12，明确未达目标/Pareto，不 clip/gain 假过 |

**不要并行做的**：F1/F2 未过就训 integrator；slow prefix 未修就训 integrator；在 test 上调阈值/选 ckpt；为 raw gate 改 eval 口径。

## 5. 风险与诚实边界
- **时间/资源**：本侦察未占 GPU、未跑训练、未改代码/数据/product；仅写本文件。fast/slow/integrator 的所有预期改善均为【推断】，不是实验结果。
- **证据层级**：文献均为检索摘要/片段（B），没有时间精读全文；图像/领域文献（Fader、β-VAE、GRL、steering、Flamingo 等）只作机制类比，不能证明“文本回复隐状态可干净解耦”或“该架构必然有效”。项目实测/代码只读是本文最高证据。
- **待验项**：slow direct 的 judge、人评、内容 guard 统计仍 PENDING；当前只有生成统计；不能据此宣称 direct 语气成功，G4 仍 FAIL。prefix cos 的成因（h vs soft_head bias vs 槽平均）未定位，只是预警。
- **fast 的两难**：D_shuf、own-positive、coverage、raw 校准/两极化之间可能存在真实取舍；F1/F2/F3 是缓解方案，不保证全过。若 raw high_conf 85% 必须作为硬门槛，需要先接受“校准/选择性预测分轨”，否则容易再次用 hinge/gain 造出过自信的假通过。
- **slow 的内容/风格纠缠**：文本风格与内容可能无法完全分离；teacher 反事实会引入内容漂移；G1 目前只有单一有效标签，真实 fact/实体复验前不能宣称无泄漏。外置 guard 是工程兜底，不等于 slow 学会了内容 gate。
- **integrator**：8GB 下冻结 2B 模型对前缀反传的显存/时间未实测；8.5M 方案未启动；即使 1–2M 也未必有净增益。显式文本当前是更强基线，且不占训练风险。
- **judge 偏置**：位置、长度、模板均可影响 LLM judge；必须盲评、顺序交换、长度协变量、多 judge + 人评小样；当前没有人评。参考 [Zheng et al. 2023](https://arxiv.org/abs/2306.05685)、[Wang et al. 2024](https://aclanthology.org/2024.acl-long.511/)、[Dubois et al. 2024](https://arxiv.org/abs/2404.04475)；风格迁移内容指标问题见 [Mind the Style Gap](https://aclanthology.org/2025.findings-emnlp.1175/)。
- **不做人类能力宣称**：本侦察不涉及“类人遗忘/连续自主意识/零泄漏/已解决”；只讨论可测的召回、覆盖、语气、内容保持与资源约束。

## 6. 参考链接（按主题；除特别注明外仅摘要/检索级）
- **fast / 记忆与检索**：Tulving & Thomson 1973, *Encoding specificity and retrieval processes in episodic memory* https://doi.org/10.1037/h0020071；Yassa & Stark 2011, *Pattern separation in the hippocampus* https://doi.org/10.1016/j.tins.2011.06.006；O'Reilly & McClelland 1994, *Hippocampal conjunctive encoding, storage, and recall* https://doi.org/10.1002/hipo.450040605；Ramsauer et al. 2020, *Hopfield Networks is All You Need* https://arxiv.org/abs/2008.02217；Robinson et al. 2021, *Contrastive Learning with Hard Negative Samples* https://arxiv.org/abs/2010.04592；Borgeaud et al. 2022, *RETRO* https://arxiv.org/abs/2112.04426；Izacard & Grave 2021, *FiD* https://arxiv.org/abs/2007.01282；Query2doc https://arxiv.org/abs/2303.07678；HyDE https://arxiv.org/abs/2212.10496。
- **校准 / 选择性预测**：Guo et al. 2017, *On Calibration of Modern Neural Networks* https://arxiv.org/abs/1706.04599；Kull et al. 2017, *Beyond sigmoids: ... beta calibration* https://doi.org/10.1214/17-EJS1338SI；Geifman & El-Yaniv 2017, *Selective Classification for Deep Neural Networks* https://arxiv.org/abs/1705.08500；Mukhoti et al. 2020, *Calibrating Deep Neural Networks using Focal Loss* https://arxiv.org/abs/2002.09437。
- **style / 控制 / prompt / judge**：Lample et al. 2017, *Fader Networks* https://arxiv.org/abs/1706.00409；Higgins et al. 2017, *β-VAE* https://openreview.net/forum?id=Sy2fzU9gl；Ganin et al. 2016, *Domain-Adversarial Training of Neural Networks* https://arxiv.org/abs/1505.07818；Fu et al. 2018, *Style Transfer in Text* https://doi.org/10.1609/aaai.v32i1.11330；*LLM-Based Text Style Transfer: Have We Taken a Step Forward?* https://doi.org/10.1109/ACCESS.2025.3548967；*Mind the Style Gap* https://aclanthology.org/2025.findings-emnlp.1175/。
- **steering / prompt / judge 续**：Turner et al. 2023, *Activation Addition* https://arxiv.org/abs/2308.10248；Rimsky et al. 2024, *CAA* https://aclanthology.org/2024.acl-long.828/；Li & Liang 2021, *Prefix-Tuning* https://arxiv.org/abs/2101.00190；Lester et al. 2021, *The Power of Scale for Parameter-Efficient Prompt Tuning* https://aclanthology.org/2021.emnlp-main.243/；Zheng et al. 2023, *Judging LLM-as-a-Judge* https://arxiv.org/abs/2306.05685；Wang et al. 2024, *Large Language Models are not Fair Evaluators* https://aclanthology.org/2024.acl-long.511/；Dubois et al. 2024, *Length-Controlled AlpacaEval* https://arxiv.org/abs/2404.04475。
- **integrator / adapter**：Alayrac et al. 2022, *Flamingo* https://arxiv.org/abs/2204.14198；Jaegle et al. 2021, *Perceiver* https://arxiv.org/abs/2103.03206；Li et al. 2023, *BLIP-2* https://arxiv.org/abs/2301.12597；Houlsby et al. 2019, *Parameter-Efficient Transfer Learning for NLP* https://arxiv.org/abs/1902.00751；Burtsev & Sapunov 2021, *Memory Transformer* https://arxiv.org/abs/2006.11527；Perez et al. 2018, *FiLM* https://arxiv.org/abs/1709.07871。
- **项目证据（只读）**：[目标 YAML](TRAINING_OBJECTIVES_FAST_SLOW.yaml)、[角色](ARCHITECTURE_ROLES.md)、[P1 耦合](P1_COUPLING_AND_TRIGGER_SPEC.md)、[slow 黑盒](SLOW_BLACKBOX_AND_ALIGNMENT.md)、[遗忘文献](LITERATURE_FORGETTING_ALIGNMENT.md)；fast：[P2_REPORT](../../experiments/exp30_fast_field_recall/P2_REPORT.md)、[P2_DIRECT](../../experiments/exp30_fast_field_recall/P2_DIRECT.md)、[P3_REPORT](../../experiments/exp30_fast_field_recall/P3_REPORT.md)、[P3D_REPORT](../../experiments/exp30_fast_field_recall/P3D_REPORT.md)、[P4_PLAN](../../experiments/exp30_fast_field_recall/P4_PLAN.md)、[INTEGRATOR_PLAN](../../experiments/exp30_fast_field_recall/INTEGRATOR_PLAN.md)、[p2_head.py](../../experiments/exp30_fast_field_recall/src/p2_head.py)、[p2_features.py](../../experiments/exp30_fast_field_recall/src/p2_features.py)；slow：[P2_REPORT](../../experiments/exp31_slow_blackbox/P2_REPORT.md)、[P3_REPORT](../../experiments/exp31_slow_blackbox/P3_REPORT.md)、[direct_stats.json](../../experiments/exp31_slow_blackbox/results/p2/run2_slotorth/direct/direct_stats.json)。
