# exp22 v2 · 把“复习/干扰/长尾”做成机制：边级再绑 + 旧新竞争 + 耐久分层 + 再学节省

- 日期：2026-12-18（v2）；基于 v1 `REPORT.md` 的负结果与 literature-audit 的 5 条硬修正。**不覆盖 v1**；新增 `v2/`、`REPORT_V2.md`、`docs/design/EMERGENT_FORGETTING_FINDINGS_V2.md`；**未改 product / v1 结果 / 旧实验**。
- 口径不变：**没有 FSRS/幂律/曲线公式层**；没有把 Ebbinghaus 当因/损失/七点拟合；v2 新增的是**实验性场机制**（边级 Hebbian 再绑、旧新竞争/侧抑制/RIF、数据驱动耐久分层），只在 v2 subclass 中实现，**不是产品代码**；产品是否需要改场在 §8 说明。
- 运行：CPU-only 单进程、`OMP/OPENBLAS/MKL_NUM_THREADS=1`、`CUDA_VISIBLE_DEVICES=""`；GPU 仅给 slow-l3 v2 训练。**内存闸门**：v2 首次启动时因 slow-v2 训练 private 12.4GB 使 free virtual 跌到 5.98GB（<6GB）→ 按 lead 指示立即 kill；等其释放（free virtual 稳定 ≥8GB）后恢复全量。v2 进程本身仅 ~36MB WS/26MB private；未占 GPU。
- **样本边界（先写死）**：v2 机制测试用 **dev seed0、3 对（每层 1 对，不同 cue：自己→我觉得 strong、情绪→和 medium、焦虑→不知道 weak）**；filler 6 对（自己/焦虑×强中弱）；compete 3 对（自己/情绪/焦虑，old=top-1、new=top-2）。**单 seed、n=3–6、非平衡，全部为探索性机制验证，不能当效应量定论；held-out/多 seed 未跑；天数级未跑（最长 4800 tick，n=3）**。v1 的 21 对 balanced 曲线/对照仍为主证据；v2 是对 v1 缺口的机制补丁验证。

## 1. 一句话结论（先给最终判定，数字见 §5）

- **复习/再绑：强支持（机制层）**。3 对均值（none vs co-drive-only vs re-bind；早 ISI .25/晚 .75）：T480 edge .67→1.00、peak .75→1.07、soft .34→.84、延迟 68→5.3（晚 re-bind）；T960 edge .67→1.00、peak .85→1.05、soft .39→.80、top5 .33→1.00；T1920 none edge .33/peak .79/soft .32，**晚 re-bind edge 1.00/peak .99/soft .76**（早 re-bind 的重建边 480→1920 又被 swap 掉：edge .67/peak .79/soft .35）。**co-drive-only 几乎不恢复**（T960 Δpeak −.04/Δsoft −.05；弱对边仍 0、soft .01–.05、延迟 99）。逐对：强边 C=1.0 时 re-bind 无增量（co-drive 也小幅提 peak/latency）；中边 C .715→1.0（gain .285）后 soft T480 晚 .54、T960 晚 .41、T1920 晚 .30（co-drive 仅 .02–.23、rank 11–42、延迟 99）；弱对 C .39→1.0（gain 1.0）后 edge 1.0、soft .99、延迟 3–4。**晚 ISI−早 ISI（re-bind）**：T480 Δpeak +.04/Δsoft +.06/Δlat −30.7；T960 +.06/+.04/0；**T1920 +.21/+.41/−32.7、edge .67→1.0** → 间隔效应方向成立；co-drive-only 的晚−早不一致（+.02/+.01、+.01/0、−.05/−.04）。
- **干扰/竞争：支持“C 覆盖/anti-Hebbian 与侧抑制是有效机制”；RIF 触发但行为效应弱/混合**。冻结两条任务边后（3 对，L480/960/1920 均值）：additive：C_old 1.00、old peak .97/.97/.97、old rank 4/6/3、old top3 .33/.33/.67、new rank 5/8/7、new top3 0、margin_rank −1.0/+0.3/−1.3；**overwrite**：C_old **.20**、old peak **.73/.75/.67**、old rank **12/22/40**、old top3 0、new rank 4/5/6、margin_rank **−5.7/−18.7/−30.7**；**inhibit**：C_old 1.00、old peak **.57/.52/.51**、old rank **114/124/125**、margin_rank **−84/−112.7/−97.7**（probe 每对 12 次侧抑制）；additive+retrieval 与 additive 基本同（无 RIF；old 边 1.00，old peak .97→1.01/.93，旧值不被压）；**overwrite+retrieval**：RIF 触发（`rif_events` 10.7/run、`rif_delta` .06、C_old .20→**.14**），行为 RIF **弱/混合**：old peak .75→.71、old rank 22→31（2/3 对变差、1/3 对反而更好），new rank 5→4（略占优）→ 机制级 RIF 存在，行为级 RIF 仅弱方向（n=3、单 seed）。
- **异质耐久/长尾：未达成“早降+长尾”；数据驱动 `dur_eta` 调大反而更快崩**。3 对 × 480/960/1920/4800：`mid_A`（dur_eta=1.5）edge 1.00→.67→.67→.33→.67（非单调：中边在 1920 被换走、4800 又被某次 bond swap 随机重建；强对 1/1/1/1、弱对 0/0/0/0），soft .44→.34→.39→.32→.31；`dur_eta=3.0`：edge 1.00→.33@480→0@960 后保持 0，soft .70→.35→.02→.02→.03、swaps 6114（vs 3293）→ 更快崩溃；`dur_eta=0.5`：edge 1.00→1.00→.67→.33→0，soft .37→.64→.34→.08→.01、swaps 2374 → 较慢但最终也归 0。**单通道 dur_eta 不能给“早降+长尾”；需异质多时间尺度/边级耐久（两档慢迹 subclass 未实现）**。
- **再学节省（savings proxy）：弱/负结果**。T_init=3 tick（a≥1.0）/4 tick（a≥1.2）；review 后 T_relearn/area 无稳定优势（T960 none sav_t1.0 .556 vs re-bind .333；area4_ratio none 1.16–1.27 vs re-bind 1.23–1.32，略高但小且噪声大）；overwrite 组 old_sav 也无清晰差异。→ 再激活/自由回忆/延迟/边/soft 恢复明显，但**到阈 tick 的 savings 代理不敏感**（初始习得仅 3–4 tick，天花板+噪声）；需要真正“再学至标准/多试次”的 savings 范式。Ebbinghaus 仅事后定性。
- **核心因果对照（mid_A / no_swap / partner_edge_frozen / random_swap）**：v2 在 3 对 × lags 0/480/960 上复跑并保留 hazard_by_a 追踪；与 v1 9/21 对结论一致（§5.5）：目标边冻结把 edge 1.00/peak .97/top5 .67/soft .67/延迟 35.7 基本恢复到无遗忘水平；random_swap edge 0@480/960、soft .01、延迟 99；no_swap edge 1.00、peak .83；hazard_by_a 仍随幅度递减（.4–.6 .0037 > .6–.8 .0028 > .8–1 .0013；受保护边 11/8449=.0013 vs 全体 ~.003）。
- **未解决**：单 seed/3 对；RIF 的 retrieval 参数是否足够强；两档慢迹/边级耐久 subclass 未实现（只做了数据驱动 dur_eta + 分层）；产品接入未做；天级未跑；旧→新竞争与自然 bond swap 的交互（v2 冻结任务边是为了分离竞争；不冻结时新边也可能被随机 swap 掉，见 smoke）。

## 2. 机制设计（实验性 subclass，仅 v2；不改 product）

### 2.1 `RebindField`（复习=共激活 + 边级 Hebbian 再绑）

- 在 v1 同一 `mid_A` 场（`swap_p0=.05, swap_gamma_deg=.35, swap_beta_s=1.5`，其余 product 默认）之上，仅在**复习窗口**（重驱 cue+partner、`ext=3.0×12`）做：
  - 当 cue 与 partner 同时被外驱（`ext>0.5`）且两者活动共激活 `co=σ((a_i−0.9)/.06)·σ((a_j−0.9)/.06)>0.02` 时：`C[cue,partner] ← min(1.0, C[cue,partner] + η_rebind·co)`，`η_rebind=0.12/tick`、cap=1.0（12 tick 共激活最多 +1.0，足以把 0 或 .39 拉到 1.0；对已为 1.0 的强边无增量）。
  - **只在 review 窗口启用**（`rebind_active` 由 runner 在 review tick 打开、其余/初始编码/探测关闭）；初始编码不触发，因此三臂初始状态相同（除臂间随机轨迹由同一 seed 决定；同 seed 下 co-drive 与 rebind 在初始编码完全一致，差异只来自 review 回写）。
  - 这是纯共激活 Hebbian 边回写（“再学习/再绑”），不是曲线公式、不是衰减/门控；不改 swap 规则、不改 a/s 方程。**产品 `field_real` 没有该回写；接产品需要新增“边级共激活可塑性/再绑”机制（或外挂实验层），见 §8。**
- 对照三臂：`none`（无复习）；`codrive`（同样在 t_review 重驱 cue+partner 12 tick，但不写 C，仅靠 a/s 提升/保护）；`rebind`（同 co-drive + 上述 C 回写）。早 ISI=25%·T、晚 ISI=75%·T；T∈{480,960,1920}；**同龄匹配**：同一 T 下 early/late 总复习 drive 相同（12 tick×ext3）、测试 lag 相同（T）；none 无 review。
- 读出：cue-only 探测（`ext=4.0×12`，只驱 cue）：partner edge、pre_a/pre_s、peak_a、Δa、best_rank、top5_any、soft_peak、再激活延迟 `recall_latency`（首次 a≥.85 的 tick，99=未达）、probe_area；并记录 `c_before_review`（review 前 C[cue,partner]）、`c_after_review`、`rebind_events/gain`、`edge_lost_before_review`。

### 2.2 `CompeteField`（旧→新：加性 vs 覆盖 vs 侧抑制 vs RIF）

- 流程：初始编码 `cue+old`（`ext=3.0×20` + settle 20）；idle 到 `t_new=240`；新消息 `cue+new`（`ext=3.0×20`，之后 settle 20）；之后 idle 到 test lags {0,240,480,960,1920}；可选 **cue-only retrieval** 在 `t_r=600`（`ext=4.0×12`，只驱 cue），测 960/1920 的 RIF。
- **共同项**：所有臂在 `cue+new` 共驱动时都做同样的新边共激活写入（`new_rebind_eta=.10/tick`，cap=1.0；new 初值 medium .62–.72 → 1.0），因此臂间差异只来自“旧边如何处理”。
- **实验性冻结任务边**（`freeze_edges=True`，所有臂相同）：若随机 bond swap 把 `(cue,old)` 或 `(cue,new)` 边换走，step 后恢复其 pre-step 权重并计 `frozen_restores`；目的：**把“旧→新竞争”与随机 swap 遗忘解耦**（否则新边自己也会被随机换掉——smoke 中 additive 的 new 边在 960 被换走后 new 消失，见 §3.2）。这是对照干预（类似 v1 partner_edge_frozen），不是产品规则；自然 bond swap 的核心对照见 §5.5。
- 五臂：
  1. `additive`：新消息只增加新关联（新边 strengthening），旧边不动（加性共存）；
  2. `overwrite`：旧→新覆盖/anti-Hebbian：`cue+new` 共驱动时旧边 `C[cue,old] ← max(.02, C[cue,old]·(1−.08·co))` 每 tick（20 tick 约 ×0.92²⁰→.02–.20）；新边照常加强；
  3. `inhibit`：侧抑制（读出竞争）：旧边不动；当 **cue-only 驱动**且新关联活跃（`a_new > .75` gate `σ((a_new−.75)/.08)`）时，旧 partner 幅度 `a_old ← a_old·(1−.75·gate)`；边保留，但旧值读出被新值压低；
  4. `additive_retrieval`：同 additive + t=600 cue-only retrieval（`ext=4.0×12`），`rif_eta=0`（仅回取练习，不产生 RIF）→ 对照“回取本身”效应；
  5. `overwrite_retrieval`：同 overwrite + t=600 cue-only retrieval，`rif_eta=.06·gate`（回取时新值活跃→进一步削弱旧边）→ 检验 cue-only 后 RIF。
- 读出 `probe_dual`（cue-only，`ext=4.0×12`）：old/new 的 peak_a、best_rank、end_rank、top1/3/5、intrusion（new 在 cue 查询时进 top-3/5）、`rank_margin_best = new_best_rank − old_best_rank`（正=旧在前）、`peak_margin=old_peak−new_peak`、old/new 边与 s、old latency、old 再学节省 proxy。

### 2.3 Filler / quiet / 强新消息（clean timing）

- 6 对（自己/焦虑 × 强中弱）；`mid_A`；lags [0,240,480,760,960]；四臂：
  - `idle_med`（冥想 idle，med=True，无外驱）；
  - `idle_quiet`（med=False，quiet idle）；
  - `filler_unrelated`：不相似实词脉冲（最近/担心/朋友/想法/感觉/事情 6 词，各 `ext=3.0`，持续 10 tick）在 t=60,160,260,360,460,560,660；**探测前最后一脉冲结束于 670**，相对 lag 760/960 的间隔 ≥90/290 tick，相对 lag 480 的最后脉冲结束 370（≥110 tick），相对 lag 240 的最后脉冲结束 170（≥70 tick）→ **避免 v1 的 8 tick 近因/唤醒污染**；
  - `filler_strong`：单次强新消息 `ext=3.0×20`（6 个不相似实词）在 t=240–259，之后无外驱；测 lag 480/760/960（距末脉冲 ≥220 tick）。
- 主指标：edge 保留、peak_a、top5、soft、recall_latency、swap/删边 hazard by a。

### 2.4 长尾/耐久分层（`dur_eta` 异质 + 分层；两档慢迹未实现）

- 3 对（强/中/弱各 1）× lags [0,480,960,1920,4800] × 配置 `mid_A`（dur_eta=1.5 默认）、`mid_A_dur3.0`（强异质：强词更耐久、弱词更脆弱）、`mid_A_dur0.5`（弱异质）；记录每对初始边权、cue/partner 度数与 `dur_mult`，按层报曲线；看是否“早期 drop + 长尾、非平台后塌”。
- 两档慢迹/per-edge durability subclass 未在本轮实现（时间/内存闸门）；v1 已有单 λs (.008 vs .0002) 结果；v2 只做数据驱动 `dur_eta` 异质 + 分层 + 4800 tick 尾测，**明确标注为未完成项**。

### 2.5 再学节省（savings proxy）与初始习得基线

- `measure_initial_learning`：新场从 rest（a≈.34）驱动 cue+partner `ext=3.0`，记录 partner a 首次 ≥1.0/1.2 的 tick（本 seed 下 **T_init 1.0=3 tick、1.2=4 tick**，area4=4.12）与 12 tick 曲线。
- 延迟后从 probe 快照 clone，再驱动 cue+partner `ext=3.0` 至多 8 tick，记录 `T_relearn_1.0/1.2`、area4/area8；`savings_1.0=(T_init−T_relearn)/T_init`（若未达则 None）；`area4_ratio=area4_relearn/area4_init`（>1 表示延迟状态预激活使再学快于初始习得，注意延迟后 pre_a 高于 rest，故 ratio 通常 >1，只作相对比较）。
- 这是 **cue+partner 再驱动速度代理**，不是 Ebbinghaus savings 范式；Ebbinghaus 仅作事后定性对照，不做七点拟合。

### 2.6 核心对照与统计

- `controls`：3 对 × lags [0,480,960]：`mid_A`、`no_swap`、`partner_edge_frozen`、`random_swap`（均匀随机配对、匹配率、去保护），用 v1 `run_trajectory` 的追踪（swaps、part_cue/partner、`edge_hazard_by_a`、受保护边）；检验 v2 的竞争/再绑效果是否架在 v1 已建立的“swap 因果/目标边中介”之上。
- 统计：n=3–6、单 seed、无 CI/显著性检验；报告逐对数值与均值，方向性/机制性结论，不作效应量宣称。

## 3. 先验 smoke（正式全量前，已落盘/记录）

### 3.1 复习 + 再绑（`焦虑→不知道` 弱对，`mid_A`，960 tick，seed0）

| arm | isi | edge@probe | peak_a | top5 | soft_peak | recall_latency | c_before→c_after review | rebind events/gain |
|---|---|---:|---:|---|---:|---:|---|---|
| none | — | **0.0** | .78 | False | .16 | 99 | — | — |
| codrive | .25 | **0.0** | .64 | False | .01 | 99 | .39→0.0 | 0 / 0 |
| codrive | .75 | **0.0** | .70 | False | .03 | 99 | .39→0.0 | 0 / 0 |
| **rebind** | **.25** | **1.0** | **1.09** | **True** | **.99** | **4** | .39→1.0 | 12 / +1.0 |
| **rebind** | **.75** | **1.0** | **1.21** | **True** | **.99** | **4** | .39→1.0 | 12 / +1.0 |

- weak 对在 review 时 C 仅 .39（尚未完全丢，但已弱到无复习时 960 边归 0）；co-drive-only 期间边仍被 swap 掉（cA 0.0）→ 无法恢复；rebind 12 tick 把 .39→1.0 并维持到 960；晚 ISI .75 peak 1.21 ≥ 早 .25 1.09。
- 强对 `自己→我觉得`（边初始 1.0，480–1920 一直保留）：rebind 无增量（gain 0），与 codrive 数值相同；codrive 相对 none 在 T480/960/1920 都有 peak/latency 提升（例如 T480 peak 1.03→1.13/1.15，latency 6→5/1），晚 ISI 略优于早 ISI（T480 late 1.15 vs early 1.13；T960 1.10 vs 1.08；T1920 1.06 vs 1.02）→ **强边上的复习增益来自 a/s 提升，不需要再绑；再绑的价值在弱/丢边**。
- 中边 `情绪→和`：无复习时 480/960 C=.715（保留但弱）、peak .69–.70、rank 20–22、soft .03、latency 99；co-drive-only 480/960 peak .66–.71、rank 11–42、soft .02–.04（无改善）→ **仅有边权 .715 不够，需要再绑到 1.0 才能恢复功能性再激活**（rebind 全量结果见 §5.1）。

### 3.2 旧→新竞争（`自己 旧=我觉得 / 新=不要`，`mid_A`，seed0，任务边冻结；smoke 含未冻结轨迹观察）

| arm（冻结任务边） | C_old@480/960/1920 | C_new@480/960/1920 | old peak @480/960/1920 | old rank @480/960/1920 | new rank @480/960/1920 | new top3 | margin @480/960/1920 |
|---|---|---|---|---|---|---|---|
| additive | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.15 / 1.00 / 1.08 | 2 / 6 / 3 | 5 / 8 / 7 | 全 False | +3 / +2 / +4 |
| overwrite | **.20 / .20 / .20** | 1.00 / 1.00 / 1.00 | **.76 / .79 / .67** | **12 / 22 / 26** | 4 / 5 / 7 | 全 False（top5 True） | **−8 / −17 / −19** |
| inhibit | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | **.80 / .74 / .83** | 4 / 27 / 5 | 4 / 8 / 6 | 全 False | 0 / −19 / +1 |
| additive_retrieval | 1.00 / 1.00 / 1.00 | 1.00 / 1.00 / 1.00 | 1.15 / 1.00 / 1.08 | 2 / 6 / 3 | 5 / 8 / 7 | 全 False | +3 / +2 / +4 |
| overwrite_retrieval | .20 / .20 / .20 | 1.00 / 1.00 / 1.00 | .76 / .79 / .67 | 12 / 22 / 26 | 4 / 5 / 7 | 全 False | −8 / −17 / −19 |

- 冻结任务边后 additive 旧值保留、new 不抢 top-3（rank 5–8）；overwrite 显式压旧边到 .20 → old peak/rank 明显下滑、new 领先；inhibit 保留边但 old peak 降 ~.25–.35、old rank 从 2–6 掉到 4–27；additive_retrieval 完全等于 additive（cue-only 回取本身不产生 RIF）；overwrite_retrieval 首版 RIF gate 在 .90 时 `rif_events=0`（回取时 a_new 没到 .90），已改为 gate(.75)+retrieval ext=4.0，全量验证。
- **未冻结任务边时（第一版 smoke，供诊断）**：additive 的 new 边在 480→960 被随机 bond swap 换走（C_new 1.0→0.0），new peak .61/rank 77；说明**自然 bond swap 也会“干扰/遗忘”新学关联**，若不冻结任务边，旧/新比较会被随机 swap 混杂；因此 v2 主竞争实验冻结任务边，把自然 swap 留给 §5.5 核心对照。

## 4. 正式全量运行记录（内存闸门）

- 21:16 创建 v2 目录、smoke（~18s）。21:17:59 启动全量；21:18:29 发现 free virtual=5,985MB（<6GB，slow-v2 PID 24456 private 12.4GB）→ 立即 kill；21:19:14 曾短暂 16.3GB 恢复一次；21:20:01 又跌回 6.27GB，按 lead“保持暂停/恢复前勿跑新进程”再次立即 kill（仅保留 `review_partial.json` 15KB，无结果丢失以外影响）。之后等待 slow-v2 硬停/eval 释放，**在 free virtual 稳定 ≥8GB 后恢复全量**（见 `v2/logs/run_v2.log` 时间戳与 `MANIFEST_V2.json`）。
- 结果文件：`v2/results/review.json`、`compete.json`、`filler.json`、`longtail.json`、`controls.json`、`REPORT_TABLES_V2.md`；`REPORT_V2.md` 下文 §5 的表格由这些 JSON 生成。

## 5. 正式结果（`v2/results/*.json`；完整表见 `v2/results/REPORT_TABLES_V2.md`、`summary_v2.json`）

### 5.1 复习/再绑：`review.json`（3 对、dev seed0、`mid_A`；均值；n=3）

**三臂 × 三 retention × 早/晚 ISI（review=重驱 cue+partner ext=3.0×12；早 .25T / 晚 .75T）**

| arm | T | isi | edge_kept | peak | top5 | soft | 再激活延迟 | sav_t1.0 | c_before→c_after | re-bind gain |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---:|
| none | 480 | — | .67 | .75 | .33 | .34 | 68.0 | .333 | — | — |
| codrive | 480 | .25 | .67 | .83 | .33 | .35 | 67.7 | .333 | .702→.572 | 0 |
| codrive | 480 | .75 | .67 | .85 | .33 | .35 | 66.3 | .556 | .702→.572 | 0 |
| **rebind** | 480 | .25 | **1.00** | **1.04** | **.67** | **.78** | **36.0** | .333 | .702→1.0 | .428 |
| **rebind** | 480 | .75 | **1.00** | **1.07** | **.67** | **.84** | **5.3** | .444 | .702→1.0 | .428 |
| none | 960 | — | .67 | .85 | .33 | .39 | 67.0 | .556 | — | — |
| codrive | 960 | .25 | .67 | .81 | .33 | .35 | 67.7 | .333 | .702→.572 | 0 |
| codrive | 960 | .75 | .67 | .82 | .33 | .35 | 67.7 | .222 | .702→.572 | 0 |
| **rebind** | 960 | .25 | **1.00** | **.99** | **.67** | **.75** | **36.0** | .333 | .702→1.0 | .428 |
| **rebind** | 960 | .75 | **1.00** | **1.05** | **1.00** | **.80** | **36.0** | .333 | .702→1.0 | .428 |
| none | 1920 | — | .33 | .79 | .67 | .32 | 68.7 | .444 | — | — |
| codrive | 1920 | .25 | .67 | .82 | .33 | .41 | 68.3 | .333 | .702→.572 | 0 |
| codrive | 1920 | .75 | .67 | .77 | .33 | .37 | 67.7 | .222 | .702→.572 | 0 |
| **rebind** | 1920 | .25 | .67 | .79 | .33 | .35 | 68.3 | .222 | .702→1.0 | .428 |
| **rebind** | 1920 | .75 | **1.00** | **.99** | **.67** | **.76** | **35.7** | .444 | .702→1.0 | .428 |

**相对 none 的增益（同 T，3 对均值）与晚−早 ISI**

| T | arm | isi | Δpeak | Δsoft | Δtop5 | Δlatency | Δsav_t1.0 | 晚−早（Δpeak/Δsoft/Δlat/Δsav） |
|---:|---|---:|---:|---:|---:|---:|---:|---|
| 480 | codrive | .25 | +.08 | +.01 | 0 | −0.3 | 0 | |
| 480 | codrive | .75 | +.10 | +.02 | 0 | −1.7 | +.22 | +.02/+.01/−1.3/+.22 |
| 480 | rebind | .25 | +.29 | +.44 | +.33 | −32.0 | 0 | |
| 480 | rebind | .75 | **+.33** | **+.50** | **+.33** | **−62.7** | +.11 | **+.04/+.06/−30.7/+.11** |
| 960 | codrive | .25/.75 | −.05/−.04 | −.05/−.05 | 0 | +.7/+.7 | −.22/−.33 | +.01/0/0/−.11 |
| 960 | rebind | .25 | +.14 | +.36 | +.33 | −31.0 | −.22 | |
| 960 | rebind | .75 | **+.19** | **+.40** | **+.67** | **−31.0** | −.22 | +.06/+.04/0/0 |
| 1920 | codrive | .25/.75 | +.04/−.01 | +.09/+.05 | −.33/−.33 | −.3/−1.0 | −.11/−.22 | −.05/−.04/−.7/−.11 |
| 1920 | rebind | .25 | 0 | +.03 | −.33 | −0.3 | −.22 | |
| 1920 | rebind | .75 | **+.21** | **+.44** | 0 | **−33.0** | 0 | **+.21/+.41/−32.7/+.22** |

**逐对（`REPORT_TABLES_V2.md` 全表；节选 T960 与 T1920 晚）**

| pair | C 初值 | none T960 edge/peak/soft/lat | codrive@.75 T960 | **rebind@.75 T960** | none T1920 | **rebind@.75 T1920** |
|---|---:|---|---|---|---|---|
| 自己→我觉得（strong） | 1.00 | 1.0 / 1.08 / .99 / 3 | 1.0 / 1.10 / .99 / 5 | 1.0 / 1.10 / .99 / 5（gain 0） | 1.0 / .93 / .88 / 8 | 1.0 / 1.06 / .98 / 5 |
| 情绪→和（medium） | .715 | 1.0(.715边缘) / .70 / .03 / 99 | 1.0 / .64 / .02 / 99 | **1.0（.715→1.0，gain .285）/ .84 / .41 / 99** | 边 0 / .71 / .04 / 99 | **边 1.0 / .82 / .30 / 99** |
| 焦虑→不知道（weak） | .391 | 边 0 / .78 / .16 / 99 | 边 0 / .70 / .03 / 99 | **边 1.0（.39→1.0，gain 1.0）/ 1.21 / .99 / 4** | 边 0 / .71 / .04 / 99 | **边 1.0 / 1.10 / .99 / 3** |

- **结论 1（re-bind 必要）**：co-drive-only 不改变 C（c_after 仍 .39–.715，且弱对边在其间被 swap 掉 c_after=0），无法恢复弱/丢边；re-bind 在 review 12 tick 内把共激活写入 C：弱对 .39→1.0（+1.0）、中边 .715→1.0（+.285），强边封顶 1.0 无增量。边恢复后 cue-only 再激活显著恢复：weak 对 soft .01–.05→.99、延迟 99→3–4、peak .48–.73→1.10–1.21；medium 对 soft .02–.23→.07–.54、rank 11–42→5–10（仍难进 top-3，因 partner 和 deg=15.9/强竞争；但 rank/soft/延迟较 co-drive 改善）。**“仅重驱不复写 C”完全不够；边级共激活可塑性是 v1 复习负结果的直接解药。**
- **结论 2（间隔效应方向）**：re-bind 下晚 ISI(.75) ≥ 早(.25) 在所有 T：T480 +.04 peak/+.06 soft/延迟 −30.7；T960 +.06/+.04；**T1920 +.21/+.41/延迟 −32.7，且早复习组弱对边在 480→1920 又被随机 swap 掉（edge 0），晚复习组保留（edge 1.0）**。即“复习越晚（越接近遗忘/测试），重建/维持收益越大”；但这是**重建边也会再次被换散**的机制：re-bind 不是永久保护，越早复习→越久暴露于后续 swap→到 1920 早复习收益衰减。co-drive-only 没有这种一致的晚−早优势（T1920 −.05/−.04）→ 间隔效应主要来自 re-bind + 维持。
- **结论 3（强边/中边/弱边分工）**：强边 C=1.0 一直保留，re-bind 无增量，但 co-drive/单纯复习也能通过 a/s 提升峰值/降低延迟（T480 peak 1.03→1.13–1.15、延迟 6→1–5）；中边/弱边 C 低或已被换走，**只有 re-bind 能恢复**。→ 复习包含两个通道：a/s 的暂时激活提升（co-drive 即可）+ 边级再绑（C 回写，弱/丢边必需）；前者是短时“热身”，后者才是结构恢复。
- **结论 4（savings 代理弱）**：re-bind 未稳定提升“再驱动到 a≥1.0/1.2 的 tick 数/area”代理（T960 none sav_t1.0 .556 vs rebind .333；area4_ratio none 1.16–1.27 vs rebind 1.23–1.32，略高但 n=3、噪声大）；初始习得仅 3–4 tick 即有天花板，proxy 不够敏感。→ 报告**自由回忆/soft/边/再激活延迟/rank 的恢复**，savings 仅作弱代理，不等同 Ebbinghaus savings。

### 5.2 旧→新竞争 / RIF：`compete.json`（3 对、seed0、`mid_A`、任务边冻结；t_new=240；retrieval t=600；均值）

**臂 × 关键 lag（L480/960/1920；完整 L0/L240 见 tables）**

| arm | lag | C_old | C_new | old_peak | new_peak | old_rank_med | new_rank_med | old_top3 | new_top3/intrusion | margin_peak | margin_rank | old_sav_t1.0 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| additive | 480 | 1.00 | 1.00 | .97 | 1.00 | 4 | 5 | .33 | .00 | −.02 | −1.0 | .333 |
| additive | 960 | 1.00 | 1.00 | .97 | .97 | 6 | 8 | .33 | .00 | −.01 | +0.3 | .444 |
| additive | 1920 | 1.00 | 1.00 | .97 | .90 | 3 | 7 | .67 | .00 | +.06 | −1.3 | .333 |
| **overwrite** | 480 | **.20** | 1.00 | **.73** | .93 | **12** | 4 | **.00** | .00 | **−.20** | **−5.7** | .333 |
| **overwrite** | 960 | **.20** | 1.00 | **.75** | .99 | **22** | 5 | **.00** | .33 | **−.24** | **−18.7** | .333 |
| **overwrite** | 1920 | **.20** | 1.00 | **.67** | .89 | **40** | 6 | **.00** | .00 | **−.22** | **−30.7** | .333 |
| **inhibit** | 480 | 1.00 | 1.00 | **.57** | .98 | **114** | 5 | **.00** | .00 | **−.42** | **−84.0** | .333 |
| **inhibit** | 960 | 1.00 | 1.00 | **.52** | .96 | **124** | 7 | **.00** | .00 | **−.44** | **−112.7** | .444 |
| **inhibit** | 1920 | 1.00 | 1.00 | **.51** | .90 | **125** | 6 | **.00** | .00 | **−.39** | **−97.7** | .333 |
| additive_retrieval | 960 | 1.00 | 1.00 | 1.01 | 1.03 | 3 | 4 | .67 | .33 | −.02 | −2.0 | .444 |
| additive_retrieval | 1920 | 1.00 | 1.00 | .93 | .83 | 5 | 11 | .33 | .33 | +.11 | +3.3 | .333 |
| **overwrite_retrieval** | 480 | .20 | 1.00 | .73 | .93 | 12 | 4 | .00 | .00 | −.20 | −5.7 | .333 |
| **overwrite_retrieval** | 960 | **.14** | 1.00 | **.71** | .94 | **31** | 4 | **.00** | .33 | **−.23** | **−26.7** | .444 |
| **overwrite_retrieval** | 1920 | **.14** | 1.00 | **.65** | .94 | **43** | 4 | **.00** | .00 | **−.29** | **−34.7** | .333 |

**机制计数（每 run 均值，3 对）**：`frozen_restores` 2.3–7（随机 swap 删任务边被冻结控制恢复）；`new_rebind_gain` 全部 .352（新边 .65→1.0，各臂一致）；`old_c_loss`：additive/additive_retrieval/inhibit 0，overwrite/overwrite_retrieval .801；`inhibit_events(field)` 0（侧抑制仅在探测/回取的 cue-only 克隆上发生；probe-side L960 每对 12 次）；`rif_events`：overwrite_retrieval 10.67/run、`rif_delta` .06；additive_retrieval 0；`retrieval_events`：retrieval 臂 12/run（另 4 臂 0，因为 `stage_compete` 首跑漏传 `retrieval_t`，已修复并重跑；**首跑的 RIF=0 是调用 bug，不是机制负结果**）。

- **additive（加性共存）**：旧边 1.0、新边加强到 1.0；cue-only 探测时旧值保留（old rank 3–6、old top3 多数命中），新值 rank 5–8、不进 top-3；margin_rank 在 480–1920 为 −1.0/+0.3/−1.3（基本持平）→ **旧值仍是优先读出，干扰代价小**。
- **overwrite（anti-Hebbian 压旧边）**：cue+new 共驱 20 tick 把旧边 1.0→.20；旧值 peak .97→.67–.75、rank 6→22–40、top3 归零；新值 rank 4–6、top5 占优；margin_rank −5.7→−30.7（越往后旧越被压）→ **强旧→新覆盖/干扰代价，旧值持续下降**。
- **inhibit（侧抑制，边保留）**：旧边/新边均 1.0，但 cue-only 时新值活跃→旧幅乘 (1−.75·gate)：old peak .97→.51–.57、rank 6→114–125、top3 0；新值 rank 5–7；margin_rank −84…−113 → **读出层干扰，不损边但旧值几乎不可读出**；机制上对应“新近强关联在检索时抢占/抑制旧关联”，与 overwrite 的“结构性覆盖”互补。
- **RIF（cue-only retrieval 后）**：additive_retrieval ≡ additive（旧边 1.0；old peak .97→1.01/.93，未被压；新值仅因回取被略激活）→ 回取练习本身不产生 RIF。overwrite_retrieval：回取时新值活跃→旧边 C_old .20→**.14**（10.67 次 RIF、ΔC .06），行为上 old peak .75→**.71**、old rank 22→**31**、new rank 5→**4**；**逐对 2/3 对变差**（自己→我觉得 old peak .79→.69/rank 22→31；焦虑→和/感到 .70→.59/rank 31→79），1/3 对反而改善（情绪→这种/和 .75→.85/rank 16→9）→ **机制级 RIF 已触发（边被进一步削弱），行为级 RIF 仅弱/混合方向证据（n=3，不能宣称稳定 RIF）**。
- **intrusion**：new_top3 在 additive 全 0；overwrite 在 960 出现 .33（1/3 对）；inhibit 0；但 new rank 中位 4–8 且 top5 更常见，margin 负 → 用 **rank margin / top5 / old top3 丢失** 比单看 new_top3 更敏感（与 v1 的 top-3 阈值教训一致）。
- **对照诊断（未冻结任务边的首版 smoke）**：additive 的 new 边在 480→960 会被随机 bond swap 换走（C_new 1→0、new peak .61/rank 77），所以不强冻结任务边时，旧/新差异会被“随机 swap 遗忘新边”污染；v2 主竞争实验冻结两条任务边（3–7 次 restore/run），把竞争效应与随机换手解耦。**产品若要“旧→新竞争/RIF”必须新增竞争机制（anti-Hebbian/侧抑制/回取诱发抑制）；现有 product 场只有随机 swap，没有竞争。**

### 5.3 Filler / quiet / 强新消息：`filler.json`（6 对、seed0、`mid_A`；均值）

> **时点说明（重要）**：`filler_unrelated` 脉冲在 t=60,160,260,360,460,560,660（每次 10 tick，末结束 70,170,270,370,470,570,670）。因此 **L240 距末脉冲 70 tick、L760 距 90 tick、L960 距 290 tick 为 clean**；**L480 距末脉冲仅 10 tick（污染，不可用于 filler 结论）**，故下表 L480 filler 行加 `*` 仅作参考。`filler_strong` 为单次 240–259（20 tick），L480/760/960 距末脉冲 220/500/700 tick，clean；L240 为消息前（=idle）。`idle_med`/`idle_quiet` 无外驱，L240–960 均可用。

| arm | lag | edge_kept | peak | top5 | soft | 再激活延迟 | swaps_mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| idle_med | 240 | .67 | .88 | .50 | .49 | 51.3 | 687 |
| idle_med | 480 | .67 | .78 | .33 | .42 | 53.2 | 687 |
| idle_med | 760 | .50 | .76 | .17 | .32 | 68.3 | 687 |
| idle_med | 960 | .50 | .79 | .17 | .36 | 67.8 | 687 |
| **idle_quiet**（med=0） | 240 | .50 | .64 | .17 | .13 | 84.3 | 2290 |
| | 480 | .33 | .56 | .00 | .02 | 99.0 | 2290 |
| | 760 | .17 | .54 | .00 | .01 | 99.0 | 2290 |
| | 960 | **.17** | **.56** | .00 | **.02** | **99.0** | 2290 |
| **filler_unrelated**（clean: 240/760/960） | 240 | .83 | .92 | .50 | .58 | 51.3 | 524 |
| | 480*（gap 10t） | .67 | .89 | .33 | .53 | 51.5 | 524 |
| | 760 | .50 | .74 | .17 | **.19** | **83.2** | 524 |
| | 960 | .50 | **.73** | .33 | **.19** | **83.2** | 524 |
| **filler_strong**（240–259 单次强消息） | 240（msg前） | .67 | .88 | .50 | .49 | 51.3 | 599 |
| | 480 | .67 | .81 | .17 | .35 | **83.3** | 599 |
| | 760 | .50 | .77 | .17 | **.23** | **83.3** | 599 |
| | 960 | **.33** | **.73** | .17 | **.20** | **83.5** | 599 |

- **meditative idle vs quiet idle**：quiet（med=0）swaps 2290（3.3×），960 时 edge .17 vs .50、soft .02 vs .36、延迟 99 vs 67.8、peak .56 vs .79 → **静置不是惰性遗忘**：去掉冥想→a/s 塌→βa/βs 保护减弱+接近几何更近→swap 级联+低基线；与 v1 一致。**不能把 quiet idle 的下降当“被动衰退”**。
- **不相似 filler（clean 760/960）**：edge 与 idle 同为 .50@960，但 peak .73 vs .79、soft .19 vs .36、延迟 83.2 vs 67.8 → **行为层干扰代价存在（无额外边丢失）**；在 760 同样（soft .19 vs .32、延迟 83.2 vs 68.3）。L240 反而 edge .83/soft .58（略高于 idle）→ 早期脉冲可能短暂提升 a/s，干扰代价在中后期显现；L480 因 10 tick 近因污染（peak .89/soft .53）不可用。
- **强新消息（filler_strong，单次 20 tick 6 词不相关）**：960 edge **.33 vs .50**（多丢 1 个目标边）、peak .73 vs .79、soft .20 vs .36、延迟 83.5 vs 67.8；480/760 也见延迟变差（83.3 vs 53.2/68.3）与 soft 下降 → **强新消息造成结构（边）+行为双重干扰代价**，与 v1 的 8-tick 近因伪影不同（这里 ≥220 tick 间隔）。
- **v1 的“相似干扰无特异代价”缺口**：v2 用“旧→新关联竞争”直接建模竞争（§5.2）而非仅靠 filler 相似性；纯“相似 vs 不相似 filler”未在 clean timing 下重跑（v1 的相似性特异代价仍未证；v2 不宣称）。旧→新覆盖/RIF 的机制级证据在 §5.2（overwrite/inhibit/RIF 触发）。

### 5.4 长尾/耐久异质：`longtail.json`（3 对：强/中/弱各 1；seed0；lags 0/480/960/1920/4800；n=3）

**均值曲线**

| cfg | lag | edge_kept | peak | top5 | soft | 再激活延迟 | pre_s | swaps_mean |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| mid_A_dur1.5（默认） | 0 | 1.00 | .91 | .33 | .44 | 66.3 | .81 | 3293 |
| | 480 | .67 | .75 | .33 | .34 | 68.0 | .17 | 3293 |
| | 960 | .67 | .85 | .33 | .39 | 67.0 | .29 | 3293 |
| | 1920 | .33 | .79 | .67 | .32 | 68.7 | .25 | 3293 |
| | 4800 | .67 | .76 | .33 | .31 | 68.7 | .41 | 3293 |
| mid_A_dur3.0（强异质） | 0 | 1.00 | .97 | .33 | .70 | 36.0 | .81 | 6114 |
| | 480 | .33 | .83 | .33 | .35 | 67.7 | .41 | 6114 |
| | 960 | .00 | .65 | .00 | .02 | 99.0 | .55 | 6114 |
| | 1920 | .00 | .63 | .00 | .02 | 99.0 | .17 | 6114 |
| | 4800 | .00 | .66 | .00 | .03 | 99.0 | .33 | 6114 |
| mid_A_dur0.5（弱异质） | 0 | 1.00 | .89 | .33 | .37 | 66.3 | .80 | 2374 |
| | 480 | 1.00 | .90 | .67 | .64 | 35.3 | .66 | 2374 |
| | 960 | .67 | .77 | .33 | .34 | 67.7 | .49 | 2374 |
| | 1920 | .33 | .69 | .00 | .08 | 99.0 | .16 | 2374 |
| | 4800 | .00 | .60 | .00 | .01 | 99.0 | .50 | 2374 |

**按层（dur_eta=1.5，per-pair）**：自己→我觉得（strong，weight 1.0，partner_deg 4.0，dur_mult cue/partner .092/.886）：edge @480/960/1920/4800 = **1/1/1/1**，peak @960/1920/4800 = 1.08/.93/.93；情绪→和（medium，weight .715，partner_deg 15.91，dur_mult .319/.02）：edge = **1/1/0/1**（1920 丢失、4800 又出现 → 随机 bond swap 重建了原边），peak .70/.71/.69；焦虑→不知道（weak，weight .391，partner_deg 2.16，dur_mult 2.568/4.144）：edge = **0/0/0/0**（480 前即丢），peak .78/.71/.66（丢边后 partner 仍能被语义/间接路径抬到 ~.7；peak 不是弱边好指标，top5/edge 更可靠）。

- **没有出现“早期 drop + 长尾、非平台后塌”**：默认 dur1.5 在 960–4800 基本平台（edge .67→.33→.67 非单调，soft .39→.32→.31）；加大异质 dur3.0 让弱/中边更早崩（480 已 .33、960 归 0、soft .02），总 swaps 6114（1.9×）→ 更快“崩”而非长尾；减弱异质 dur0.5 早期较慢（480 仍 1.00、soft .64）但 1920/4800 仍丢光（edge .33→0、soft .01）。→ **数据驱动 `dur_eta` 单旋钮不能产生类人长尾；它把“异质”做成单阈值/单时间尺度，整体要么早崩要么晚崩，缺少多时间尺度叠加。**
- **强对（weight 1.0/partner deg 低）**在 4800 tick 保留 1.0、peak ~.93；中/弱对在 480–1920 内丢边。本 seed 下时长只到 4800 tick（@.2s/tick=16 min），仍非小时–天级；**未跑天级**。
- **未实现**：两档慢迹（s_fast/s_slow）或 per-edge durability subclass 未做（因内存闸门与时间）；建议下一步在 `RebindField` 的 subclass 框架里加第二慢迹/边级耐久（仅实验），再测 4800+/多 seed；产品接法见 §8。

### 5.5 核心因果对照：`controls.json`（3 对，`mid_A` 同 3 对，lags 0/480/960）

| arm | lag | edge_kept | peak | top5 | soft | 再激活延迟 | swaps_mean | part_cue/partner | broken | 备注 |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|---|
| mid_A | 0 | 1.00 | .91 | .33 | .44 | 66.3 | 711 | 7/22 | 1/3 | 基线（3 对均值，注意 strong 对主导） |
| | 480 | .67 | .75 | .33 | .34 | 68.0 | 711 | | | |
| | 960 | .67 | .85 | .33 | .39 | 67.0 | 711 | | | |
| no_swap | 960 | **1.00** | .83 | .33 | .35 | 67.3 | 0 | 0/0 | 0/3 | 边不丢，但 weak 对本来就读不出；soft/peak 仍受 a/s/背景影响 |
| **partner_edge_frozen** | 960 | **1.00** | **.97** | **.67** | **.67** | **35.7** | 783 | 5/20 | 0/3 | restore 3 次；冻结目标边基本恢复到无遗忘/近 none 水平 |
| **random_swap** | 480 | **.00** | .62 | .00 | .01 | 99.0 | 940 | 49/42 | 3/3 | 3 对目标边 480 即全丢；960 仍 0/soft .01 |
| | 960 | **.00** | .61 | .00 | .01 | 99.0 | 940 | | | |

- 与 v1 9/21 对结论一致：`mid_A` 目标边丢失是主要行为下降来源；`partner_edge_frozen` 消除大部分下降；`random_swap` 同总率但无选择性 → 3 对全部目标边 480 前丢、行为崩塌；`no_swap` 边 100% 保留（weak 对仍弱读出，peak 仍受 a/s/背景影响）。
- 删边 hazard by 端点 a（3 对汇总；bins [0,.2,.4,.6,.8,1.0,1.2,1.5,2.5,100)）：`mid_A` [0, **.0073**, .0037, .0028, .0013, 0,0,0,0]；`partner_edge_frozen` [0,.0048,.0041,.0029,.0012,0…]；`random_swap` [0,.0084,.0042,.0040,.0043,0…]（近似平）→ 仍见高幅保护/低幅更易换（.2–.4 暴露小，样本小；no_swap 全 0）；受保护边 `mid_A` 11/8449=.0013 vs 全体 ~.003；与 v1 的 hazard 梯度（v1 21 对：a .4–.6=.0038 > .6–.8=.0028 > .8–1=.0012）一致。
- `filler` 中 idle_quiet 也给出 swap 级联/quiet 更差（swaps 2290），与这里的 causal 链一致：低幅/低 s → 高 swap → 目标边丢 → 再激活降。

### 5.6 再学节省（savings proxy）汇总与负结果

- 初始习得：`T_init(a≥1.0)=3 tick`、`T_init(a≥1.2)=4 tick`、area4=4.12（rest→cue+partner ext=3.0）；延迟后重驱同样两 token：多数条件 `T_relearn` 1–3 tick，`area4_ratio` 1.0–1.38（延迟状态预激活使再学快于从 rest 初学，属阳性 savings 方向但不分辨条件）。
- review 中 re-bind 的 `sav_t1.0` 与 `area4_ratio` 相对 none 无稳定增益（T480 none .333 vs rebind .333/.444；T960 none .556 vs rebind .333；T1920 none .444 vs rebind .222/.444；area4_ratio rebind 1.23–1.32 vs none 1.16–1.27，仅 ~.05–.1 差、n=3 噪声大）；compete 的 `old_sav_t1.0` 各臂 .333–.556 波动、与 old_peak/rank 不同步（overwrite old 差但 old_sav 不降）。
- 解释：初始习得 3–4 tick 即达阈（a 驱动强 ext=3 占主导），阈值/area 天花板 + 单 seed 噪声；**这版 savings proxy 不足以验证“再学节省”**。相对可靠的节省/再激活代理是 cue-only 的 `recall_latency`（weak 对 re-bind 99→4；med 对 99→12；frozen 68→36）与 `probe_area`，但它们是再激活速度，不是 Ebbinghaus 重学 savings。→ 建议下一步做真正的 savings 范式（强/弱对比、多试次到标准、或固定试次下再学节省），Ebbinghaus 仅事后定性。

## 6. 综合：哪些是机制证据，哪些是负结果/未解决

### 6.1 机制证据（v2 新增，探索性）

1. **边级共激活 Hebbian 再绑（`RebindField`）**：复现并补上 v1 的复习/间隔缺口。co-drive-only 不能恢复弱/丢边；re-bind 把 C 从 .39/.715→1.0（弱/中）并恢复 edge/peak/top5/soft/再激活延迟；**晚复习 ≥ 早复习**（T1920 +.21 peak/+.41 soft/延迟 −32.7，且早复习重建的边会被再次换散）→ 支持“越接近遗忘时复习增益更大”的机制解释（不是公式）。强边原 C=1.0 时 re-bind 无增量，复习增益来自 a/s 提升 → 两通道解释清晰。
2. **旧→新竞争**：`overwrite`（anti-Hebbian 压旧边）使 C_old 1.0→.20，old peak↓、rank 22–40、top3 归零、新值占优；`inhibit`（侧抑制旧幅）边保持 1.0 但 old peak↓~.45、rank 114–125；`additive` 旧值保留、new 不进 top3 → **C 覆盖与侧抑制都是有效竞争机制，且分别对应结构 vs 读出层干扰**。`RIF`（回取诱发旧边进一步 .20→.14）机制触发，但行为效应弱/混合（2/3 对变差）。
3. **干扰代价（clean timing）**：强新消息（不相似 20 tick 6 词）使 960 edge .33 vs idle .50、soft .20 vs .36、延迟 83.5 vs 67.8；不相似 filler（脉冲，clean lag 760/960）在不增加边丢失下使 soft .19 vs .32/.36、延迟 83 vs 68 → **行为干扰 + 强消息结构干扰**；quiet idle（med=0）显著快于冥想 idle（edge .17 vs .50、soft .02 vs .36）→ 静置非惰性、冥想通过 a/s 维持保护。
4. **核心因果链未被 v2 机制破坏**：`partner_edge_frozen` 仍大幅恢复（edge 1.0/peak .97/soft .67/延迟 35.7）；`random_swap` 仍毁（edge 0）；hazard_by_a 仍随幅度递减；与 v1 一致。

### 6.2 负结果 / 未解决

1. **长尾/异质耐久未达成**：单 `dur_eta` 调大（3.0）→ 更快崩（960 边 0/soft .02）；调小（0.5）→ 较慢但 4800 仍 0/soft .01；默认 1.5 → 960–4800 平台 + 随机重建导致的非单调（medium edge 1/0/1）；没有“早降+长尾”。两档慢迹/per-edge durability subclass **未实现**（时间/内存闸门）；需下一步实现多时间尺度慢迹或边级耐久，并做多 seed/held-out/天级外推。
2. **RIF 行为效应弱/混合**：机制事件 10.7/run、C_old .20→.14，但 old peak .75→.71、old rank 22→31（2/3 对差、1/3 好）→ 只能说“RIF 方向存在但弱”；需更强/多时点回取 + 多 seed 验证，不能宣称稳定 RIF。
3. **savings proxy 不敏感/无稳定优势**：T_init=3–4 tick 天花板；area4_ratio 仅弱增；需真正 savings 范式。
4. **相似性特异干扰未证**：v2 用旧→新关联竞争建模竞争；纯“相似 vs 不相似 filler”在 clean timing 下未重跑；v1 的相似性特异代价仍缺。
5. **样本/外推**：n=3–6、单 seed（dev seed0）、无 held-out、无 CI/显著性；filler L480 有 10 tick 近因污染（已标*，不作结论）；review 重绑/C 操作是实验性 subclass，**不是产品代码**；任务边冻结（compete）是干预对照；未跑 512/sparse、未接 Qwen、未跑天级。

## 7. 限制（必须随结论一起读）

1. **样本小**：review/compete/longtail 3 对、单 seed0；filler 6 对、单 seed0；无 CI/p 值/held-out；所有“支持/负结果”是方向性机制验证。v1 的 21 对 balanced 曲线 + 9 对因果对照仍是主证据；v2 是在 v1 机制区域 `mid_A` 上的补丁式验证。
2. **机制是实验性 subclass**：`RebindField`/`CompeteField` 在 v2 命名空间，仅通过 `super().step` 后处理修改 C/a、并做任务边冻结/回取干预；不是产品 `field_real` 行为；参数（η_rebind=.12、cap=1、comp_eta=.08、inhibit=.75、rif=.06、gate .75、freeze_edges）均为手选、未拟合；固定任务边/冻结是消融控制（restores 2–7/run 说明自然 swap 会碰任务边）。
3. **review 的 co-drive 组**：co-drive 在 C 上不变化，但在强边/全保留时仍能通过 a/s 提升呈现部分复习增益（尤其强对），因此“复习收益”要分“a/s 热身”和“边再绑”两通道；v2 只测了 re-study（同时重驱 cue+partner），未测 cue-only retrieval practice 版复习（除 compete RIF 的 cue-only 回取）；后者可能不同。
4. **时间尺度**：longtail 最长 4800 tick（@.2s=16 min，@2s=160min，映射任意）；没有小时–天级实测；v1 已报单 λs 长时程问题；v2 的 dur_eta 不是多时间尺度。报告中的“长尾/间隔”仅是 480–4800 tick 内。
5. **savings 代理简化**：不是 Ebbinghaus/Murre & Dros 的 savings（不是重学至标准/节省试次）；初始习得 3–4 tick 天花板；只作定性/弱代理。
6. **filler 时点**：L480 的 filler_unrelated 距末脉冲仅 10 tick，已标*不用于结论；L240 有近期脉冲残留（edge .83 略高），需谨慎；clean 结论来自 L760/960。`filler_strong` L480/760/960 clean。
7. **产品/工程**：v2 未改 product、未接产品状态持久化/优先级/自燃测试；`RebindField`/`CompeteField` 若接产品需新增边级状态/规则与配置（见 §8），并重测 512/sparse、idle 自燃、`p_speak`、主动搭话、持久化/重启、内存/CPU 预算。
8. **术语**：swap 是绑定重排，不叫“主动遗忘”；soft 只作阈值化读出代理；`peak_a` 在弱边丢边后仍可被语义/间接路径抬到 ~.7，不能单独当遗忘；Ebbinghaus 仅事后定性，未拟合。

## 8. 推荐 / 是否需要改产品机制

### 8.1 现有 product 旋钮能做什么（无需改代码，仅 config）

- v1 已证：仅用现有 `RealFieldConfig` 旋钮（`swap_p0≈.05, swap_gamma_deg≈.35, swap_beta_s≈1–1.5`，即 `mid_A`）可得“早期 fast drop + 后段变缓 + 弱边先掉 + 高幅/慢迹/伙伴保护”；v2 的 `mid_A` controls 与 longtail 再次复现了该机制区的边/行为/因果（partner_edge_frozen 恢复、random 崩、hazard_by_a 梯度）。
- 但仅靠现有旋钮：**不能得到复习恢复/间隔效应**（无边再绑）、**不能得到旧→新选择性竞争/RIF**（无竞争规则）、**不能得到小时–天级长尾**（单慢迹 + 单耐久尺度；dur_eta 调大只会更快崩）。→ 若产品只接“早期/中期遗忘曲线 + 选择性保护”，现有 config 候选仍为 `mid_A`；若要 v2 的复习/干扰/长尾，**需要改产品场机制（或外挂实验层）**，不是加曲线公式。

### 8.2 若接产品：需要新增的机制（实验性，非曲线）

1. **边级共激活可塑性/再绑**：在 `RealField` 的 bond-swap 之外，允许共激活（消息/复习同时驱动 cue+partner）按 Hebbian 规则增强/重建 `C[cue,partner]`（如 `C ← min(cap, C + η·co)`，η≈.1/tick、cap=1 量级；只在共驱动窗口/eligibility 内）；需设计“何时可写（复习/强事件/tag）”，避免任意共现污染；这是复习/间隔效应的机制前提。产品当前无 C 写回，故需要代码/机制扩展；不是 FSRS/幂律。
2. **旧→新竞争**：至少一种竞争规则（anti-Hebbian 压旧边 / cue-only 侧抑制 / attention 归一 / 回取诱发抑制），用于“新记忆干扰旧记忆/RIF”；可选“新记忆覆盖旧记忆”与“并存”模式；需防止全局性遗忘/灾难（建议受控于新消息/回取窗口与强度，而非持续抑制）。
3. **多时间尺度/异质耐久**：单 λs 与单 `dur_eta` 不够；需要每 token/边多档 τ（快/中/慢慢迹或边级耐久）或数据驱动耐久 + 保护 gate，才能同时给分钟–小时–天级；并需把 `tick_seconds` 与有效换手率对齐（v1 §9 分析）。
4. **产品回归**：优先级（正文>冥想>t_talk）、空 ping、自燃、主动搭话、`p_speak`、状态持久化/重启一致性、内存/CPU 预算；512/sparse 场上的换手成本与保护项重标定；真实交互共现/频率定耐久先验（exp9/exp4）；多 seed + held-out + 长时程。

### 8.3 推荐配置（仅候选，不改 product；dev seed0，n=3–6）

- 沿用 v1 `mid_A`：`swap_p0=.05, swap_gamma_deg=.35, swap_beta_s=1.5`（其余默认）作为“有早期遗忘 + 选择性”的 base；`mid_B`（βs=1.0）更强。
- 若要复习/间隔：在 `mid_A` 上叠加**边级 re-bind**（实验性；η≈.12、cap=1.0、review 共驱动 12 tick）；**晚复习（约 75% 保留间隔处）优先**；早期复习的再绑边会被后续 swap 再换散（T1920 早复习弱对边又丢），提示“复习不是一次性永久保护”。
- 若要干扰/RIF：叠加 `overwrite`（comp_eta≈.08，旧边压到 .20 左右）或 `inhibit`（inhibit_eta≈.75）；`RIF` 仅弱行为效应，需进一步调参/验证；不建议直接接产品。
- 长尾：**不要**靠把 `dur_eta` 调大（3.0 更快崩）；需多时间尺度/边级耐久新机制；在此之前产品若用 `mid_A`，预期是分钟–十分钟级（tick 映射）而非天级。

## 9. 复现与文件

- v2 代码：`v2/src/v2_lib.py`（`RebindField`/`CompeteField`/probes/runners）；`v2/tools/run_v2.py`（stages review/compete/filler/longtail/controls；`review` 支持从 `review_partial.json` 断点续跑；`compete` 的 retrieval_t=600 修复后重跑）；`v2/tools/analyze_v2.py`（聚合→`summary_v2.json` + `REPORT_TABLES_V2.md`）。
- v2 结果：`v2/results/review.json`、`compete.json`、`filler.json`、`longtail.json`、`controls.json`、`summary_v2.json`、`REPORT_TABLES_V2.md`；`*_partial.json` 为中间断点（review_partial 为 strong+medium 对，最终 review.json 为完整 3 对）。
- 日志：`v2/logs/run_v2.log`（含内存闸门两次暂停/恢复、longtail KeyError 修复、compete RIF 修复重跑）、`v2/logs/compete_rif_fix.log`；v1 原日志/结果保持未动。
- 关键运行命令（CPU-only、单进程）：`PYTHONUTF8=1 OMP_NUM_THREADS=1 .venv_cpu/Scripts/python.exe -X utf8 experiments/exp22_emergent_forgetting/v2/tools/run_v2.py all`（或 `review|compete|filler|longtail|controls`）；`analyze_v2.py`。
- 时间/内存：all 首跑 review 32s（断点续）+ compete 51.5s + filler 50.7s + longtail ~90s + controls 20.2s；单进程 <50MB；两次因 slow-v2 训练 private 12.4GB 触发 free virtual<7GB 暂停（21:18:29、21:24:09），修复后恢复完成。未占 GPU；`product/`、v1 结果/旧实验未改。

---

*v2 是“边级巩固/再绑 + 旧新竞争”的机制补丁验证，不是产品实现；n=3–6、单 seed、天数未跑、savings/RIF/长尾为弱/负结果；所有结论按 §7 限制解读。*

*本报告为 v2 机制补丁的探索性验证；n=3–6、单 seed，所有“支持”均为机制方向证据，不宣称产品已达成类人遗忘。负结果/限制见 §7–8。*
