# exp21 · M6 REPORT：遗忘 / 弦上上下文召回 / 冥想与持续独立思考触发概率（CPU 基线 + 可直接续跑套件）

> 2026-12-18 · 撰写：eval-m6（M6 专项）· 单进程 CPU-only（未加载 Qwen、未占 GPU）  
> 数据/协议依据：`docs/design/EVAL_FORGETTING_RECALL_MEDITATION_PLAN.md`；用户口径：实验阶段 unfiltered（`exp_full`）、开源不做、打包暂缓、运行时不反传、黑盒优先、<3B、8GB。  
> **本报告是 CPU 手写场状态信号基线 + 协议/打分器/数据交付，不是完整机制结果；完整 Qwen / StringCore（D、D_shuf、D-fast、D-slow、D-fast+slow、B128/B512）结果待 GPU 窗口与 exp15/17/19 产物就绪后按 §7 补跑。**

## 0. 核心结论（先看这里）

### 0.1 一页结论

1. **数据/协议/打分器/GPU 续跑接口已备齐**：合成集 160（dev 80/test 80，事实值不相交，test 封存）；自然探针 40（exp15 冻结 35 + 规则补抽 5，val only）；v0 锚点同伴探针 20；打分器自测 13/13；exp17 `eval_protocol` 可直接吃本数据集跑 A/C/D/D_shuf/D-fast/D-slow/D-fast+slow；B128/B512 前缀与 A/C prompt 可 CPU 生成；未见 Qwen、未占 GPU。
2. **词表覆盖是手写场召回的结构性上限（重要）**：主合成集 120 条 seen 里，v0 128 仅 **5 条**（4.2%）有事实锚点在词表内，512 sparse 为 **67 条**（55.8%）；自然探针 40 条 v0 仅 4 条、v1 仅 16 条（且全是 topic 类）。→ **手写场召回基线受词表覆盖限制，不能解读为"弦本身记不住"**；v0 另建 20 条 v0 锚点同伴探针（20/20 覆盖，dev-only 诊断）作对照。
3. **手写场状态信号（sparse_512，S1，67 项×3 seeds）**：慢迹归一化保留 `ret_s` 随 age 1→8 单调下降 **0.943→0.870→0.810→0.763→0.663**（8 轮保留约 2/3）；**快层 `ret_a` 0.93–1.05 无梯度**（快层不负责遗忘）；top-k 事实命中 intro **73.1%**，filler 后 27.8%→14.6%，通用 cue 后 **20.4% [15.4,26.5]**；top-k 事实槽占比 intro 0.087–0.105 → cue 后 0.027。v0 同伴探针 `ret_s` 0.913→0.873→0.665→0.769→0.526（每点 n=4，仅描述）；intro top-k plan 33%/entity 20%/pref·name 0%；cue 后约 10%。
4. **复习/干扰/冲突（sparse）**：复习正增益（`ret_s` 同 age 差：age2 +0.149 [0.101,0.201]、age4 +0.323 [0.098,0.685]、age6 +0.191 [0.055,0.352]、age8 +0.592 [0.209,0.987]；v0 同伴 16 项：`ret_s` 复习差 +0.110~+0.175，CI 均 >0，top-k 无增益）；**相似干扰无负效应**（`ret_s` 差 −0.017~+0.018，CI 含 0 或近 0）；**旧→新冲突旧值仍活跃**（旧 a 0.728、旧 top-k 26.5%），目标未被伤害（a 差 +0.043 [0.011,0.074]；top-k 差 −0.021 [−0.104,0.063]）→ **未观察到竞争性覆盖/干扰**，与 Wixted(2004) 的"新输入干扰"预期不符，说明干扰协议尚未真正施加竞争（见 §4.6）。
5. **涌现遗忘协议（20:43 纠偏后新增，8 dev probes×9 条件，sparse 手写场）**：**没有 FSRS/ForgettingL3 公式模拟**。20 轮（840 tick）后：C 几乎不变（`C_edge_J≈0.994`；锚点 top-3 邻居保留 1.0；仅 3.75 次 swap），**重组/失序几乎没有发生**；慢迹保留曲线 **非单调**（R1 0.869 → R3 0.871 → R8 0.800 → R20 0.914，1 次上跳），对 Ebbinghaus held-out 锚点（仅 20min/1h 可匹配，1 round=20min 假设）log-RMSE 0.561（早期掉 0.131 vs 锚点 0.42；慢迹早期掉得太慢）；**没有"涌现遗忘"证据**，这是当前手写场的如实负结果/待机制。复习有正增益（final lag20：none 0.914 / early 0.939 / late 1.076）；**间隔效应方向一致但小**（复习后 4 轮：early 1.011 vs late 1.063，差 +0.052，n=8；晚复习时 R 0.753 < 早复习 0.869）；massed repeat3 短期高（R1 1.257）但 lag20 0.782 < none 0.914；情绪措辞 lag20 0.763 < 中性 0.914（手写场无情绪增强，方向相反）；相似干扰与中性几乎相同（R20 0.913 vs 0.914）；**新消息 filler 反而比纯 idle 冥想保留高**（lag20 0.914 vs 0.607）→ 手写场未显示新输入竞争干扰，反而 idle 冥想耗慢迹；swap_off（swap_p0=0）R20 0.382 [0.11,0.66] vs neutral 0.914 [0.70,1.14]（n=8、CI 宽，方向提示但不作因果宣称）；flat_swap（dur_eta=0）本样本 0 次 swap（去掉弱项耐久偏置后 swap 变少）。跨重启 16/16 精确一致。
6. **触发（协议/基线；不是已实现自言自语）**：v0 idle_med `p_speak` 均值 0.202、实际越阈（p≥0.5，等价 a≥1.1）tick 率 **18.1%**、trials any 8/10；seeded 0.246 / 22.2% / 9/10；sparse idle 0.113 / 10.1% / 6/10；seeded 0.139 / 12.3% / 6/10；**no-med 实际越阈 0%**（p_speak 恒 0.01 地板）；p_speak≥0.99 全 0%。候选（独立 RNG Bernoulli(p_speak)，含 0.01 地板）：v0 idle 202.5/1000 ticks、seeded 247.9；sparse idle 110.6、seeded 140.3；冷却 20 后 accepted：v0 24.4 / sparse 16.3 每 1000 ticks；trials chain≥2：v0 idle 80%/seeded 90%，sparse 70%/70%；链 max 5（上限）；repeat top1 35–38%。**v0 idle p_speak 0.202、p≥0.5 18.1%、accepted 24/1000 偏高**，有"待命太活跃/易自燃"风险，**待机制完整后调**（先降 med 强度/阈值/冷却，并保持 `idle_self_talk=false` 默认）。
7. **边界**：这是手写场 CPU 基线/协议，不是完整弦（D/slow L3/Qwen）结果；Ebbinghaus 数字是 savings/无意义音节/n=1 的经典参考（Murre & Dros 2015），**不是自由回忆目标**；所有 Ebbinghaus 对比仅事后定性形状参考、不拟合、不当损失、不硬编码；真实 20min/1h/1d/6d/31d 与再学节省（savings）需墙钟/慢状态/完整 Qwen 后补。

## 1. 定义与协议（摘要；完整版见 `README.md` §3）

### 1.1 遗忘 / 状态信号

- **测什么**：事实锚点 token 被用户消息 drive 后，经过 filler 轮 / 复习 / 相似干扰 / 旧新冲突 / 冥想 idle tick 后，场状态里该 token 的 `a`（快层幅度）、`s`（慢层）、`u=a+λ_attn·max(0,s-s_rest)`、`recall_p=recall_prob(a)`、相位 `phi/psi`、top-8 是否命中与 rank、top-k 事实槽占比；以及通用 cue「你还记得吗？」之后的 top-k 命中。
- **不是什么**：不是 Qwen 生成召回；不是文本历史截断（fixture 不裁剪任何历史）；不是 D/B 条件；不是自然对话能力。
- **保留归一化**：`ret_x=(x-rest)/(x_post_intro-rest)`（同 run 内；`a_rest=0.05, s_rest=0.12` 产品默认）；`topk_slots/topk_frac` 为 top-8 中目标锚点槽数/占比。
- **驱动**：只读 import 产品 `field_backends`，按产品默认 `drive=20 / settle=20 / strength=3.0 / max_matched=8 / meditation=True`；**未加载 Qwen tokenizer**，因此驱动走 `_match_field_tokens` 的 `raw_text` 子串回退（`pieces=[]`）；每轮只 ingest 用户文本（assistant 不 drive）。这是手写场近似，与真实 tokenizer pieces 不完全一致。
- **任务**：S1 保留曲线（ages 1/2/4/6/8；3 seeds × 2 backends）；S2S3 复习/相似干扰反事实（none / review@age//2 / similar_other@age//2；2 seeds × 2 backends；配对比较 + effective_lag 匹配）；S3c 旧→新冲突（scheduled vs clean；2 seeds）；S4 冥想 idle 衰减（horizons 0/100/300/600；meditation on/off；1 seed × 2 backends）；S5 export_state→load_state 跨重启一致性（seed 0）。
- **换数据/换模型即可重跑**：`field_state_eval.py` 与数据集字段解耦；机制完整后换成 StringCore/真实 Qwen 侧条件（§7）。

### 1.2 弦上召回准确度

- **条件接口**（`trials_recall.json` / `conditions.py` / exp17 `eval_protocol.py`）：**A** 完整历史（上限）；**C** 无历史无读出（下限）；**B128/B512** 手写场 top-8 前缀；**D** StringCore 完整读出（fast+slow[+behaviour]，无历史原文）；**D_shuf** 错位状态；**D-fast / D-slow / D-fast+slow** 对应 exp17 `D_fast_only` / `D_slow_only` / `D_no_behavior`（或完整 D）。
- **打分器**（`recall_scorer.py`，自测 13/13 全过）：strict（fact 归一化出现）、alias（任一别名）、**极性**（别名前 8 字符窗口内否定线索；期望 positive 需无否定、negative 需有否定；`semantic_ok=alias∧polarity_ok`）、unseen 拒答/幻觉、干扰/旧值错答 `wrong_fact`、`halluc_heur` 关键词启发式；可选 `reply_nll` / `fact_span_nll`（外部 Qwen 写入）；Wilson 95% + bootstrap 95% + 配对 bootstrap。
- **本阶段实际做的**：打分器自测 + **MOCK** 打分演示（仅验证管线，**不是模型结果**）；A/C/B prompt 构造冒烟；自然探针词表覆盖。**Qwen 生成召回 / D / B / NLL 均未跑**。

### 1.3 冥想 / 持续独立思考 / 自发思考触发概率

- **操作定义（功能性；不宣称意识）**：
  - 冥想 = 无用户消息时场自行 tick（`meditation=True` 产品冥想项；`False` 对照）；
  - 每 tick `p_speak=speak_prob(max a)`、`p_recall=recall_prob(max a)`；
  - 越阈 = `a_max≥speak_theta(1.1)`（⇔ p_speak≥0.5）或 `p_speak≥τ`（τ=0.5/0.8/0.9/0.99）、`p_recall≥τ`（0.5/0.8/0.9）、`a_max≥recall_theta(0.85)`；
  - **候选事件** = 独立 trial RNG 的 Bernoulli(p_speak)（不扰动场 RNG）；同时报告**原始候选**与**冷却门控后接受事件**；`p_recall` 独立流另记；
  - **持续独立思考链**（**未来 auto-thought 接口模拟，不是产品已实现**）：接受事件后冷却 20 tick；相邻接受事件间隔 ≤40 tick 且链长<5 并入同一链；报告链长/链≥2/≥3 trial 比例/链内触发占比/链重复与发散状态代理；
  - **重复/发散代理**：相邻接受事件 top-1 相同=repeat；top-5 Jaccard<0.25=diverge（仅状态代理，非内容级）；
  - **空转**：`p_speak<0.1 且 a_max<0.8` 连续 tick（最长/占比）；
  - **消息优先**：本基线不发真实消息、不调用 Qwen；产品 `idle_self_talk=false` 默认、用户消息始终直答；未来自动思考必须验证 100% 消息优先、可关、冷却、护栏。
- **Trials**：2 backends ×（`idle_med` 10 seeds×800 ticks；`seeded_med` 10 seeds×800；`idle_nomed` 8 seeds×600；`post_msg_med` 8 seeds×600；`restart` 8 seeds×600，300 tick 处保存/恢复）。逐 tick 日志 `.jsonl.gz` 全保留；CI = pooled Wilson + trial 均值 bootstrap。
- **不是**：不是已实现自言自语/自由意志/意识；无生成内容，因此**不含内容质量/安全评测**；`auto_thought_experiment=false`。

## 2. 数据与覆盖（关键事实）

- **合成集** 160 条（dev 80 / test 80；事实值不相交；不训练）：name/pref/plan/entity 各 40；age=1/2/4/6/8 各 32；seen 120 / unseen 40；review once 40；interference none 88 / similar_other 40 / new_conflict 32；same_turn_multi 17；问法 direct 48 / paraphrase 56 / indirect 56；含否定极性（不吃香菜/不喝咖啡/不喜欢熬夜等）与旧→新冲突（value_change + polarity_flip）。
- **词表覆盖是硬限制**：主合成集 120 条 seen 中，v0 128 仅 **5 条**（4.2%）有任一事实锚点在词表内（`压力/放松/朋友`）；512 sparse 有 **67 条**（55.8%；pref 20 / plan 24 / entity 23；name 0）。entity 多为角色锚点，只测"角色/类别词"而非名字值；name 全 OOV。
- **v0 锚点同伴探针**：20 条（4 类×5 ages，dev-only 诊断）20/20 锚点在 v0/v1 词表内；用于 v0-128 状态基线；**不属于 160 主集**。
- **自然探针** 40 条（val only）：exp15 冻结 35（17 显式披露 + 18 topic 复述）+ 规则补抽 5（显式披露；未 A 验证；`risk_flags=[]`、无危机关键词、排除 exp15/legacy8 对话）；**v0 仅 4/40、v1 仅 16/40 的事实串里能找到 ≥2 字词表锚点（且全是 topic 类）**。手写场读不到自然事实的值，自然召回必须等 Qwen/StringCore。
- 敏感/安全：合成集无自伤/危机内容；自然探针排除 risk_flags 与危机/自伤关键词；不在报告贴原始自然对话；`exp_full/test` 未读、未训练；`exp_full/val` 只读。
- 规则校验：生成器断言 160 条计数/唯一 id/dev-test 事实不相交/别名不入 query/seen 历史含别名/unseen 历史不含别名/无危机词；自然探针检查 fact 在 history 用户轮、risk-free、无危机词、query 不含别名。

## 3. 打分器与条件接口自测

- `tools/recall_scorer.py --selftest`：**13/13 通过**（否定正确/极性反转/拒答/干扰错答/肯定/别名/严格/unseen 拒答/幻觉/空回答等）。
- MOCK 演示（**仅管线，不是模型结果**；`samples/scoring_demo_predictions.jsonl`）：A_mock_oracle（gold）、C_mock_empty（空）、D_mock_plumbing（混合）→ 结果见 `results/recall_scorer_demo.json` 与 `results/tables.md`；用于证明打分器能在全 160 条（含否定极性、unseen、旧值冲突、干扰项）上正确分流。
- `conditions.py` 冒烟：A/C/B128/B512 prompt 与 B 前缀重放可运行（结果在 `results/_smoke/prompts/`，不入结论）；B 前缀对 `syn_dev_name_05_a1_seen` 的 top-8 为无关词（如 这样/同学/没关系…），再次说明手写场不能召回姓名。
- `qwen_followup.py --mode plan` 输出 GPU 后续命令；未执行、未加载 Qwen。

## 4. 遗忘 / 状态信号结果

### 4.1 锚点覆盖率（主合成集 160；按 backend 词表）

| backend | seen 有任一锚点 | /120 | pref | plan | entity | name | 全 160 中有锚点项 |
|---|---|---|---|---|---|---|---|
| v0_128（`field_real`） | **5**（4.2%） | 120 | 2 | 0 | 3 | 0 | 7 |
| sparse_512（`field_real_v1_512_sparse`） | **67**（55.8%） | 120 | 20 | 24 | 23 | 0 | 78 |

- 锚点定义：承载事实内容/角色、且在该 backend 词表内的 token；name 全 OOV；entity 多为角色锚点（室友/导师/朋友/妈妈等），只测角色/类别词状态，不测名字值。
- v0 锚点同伴探针（20 条 dev-only）：20/20 在 v0/v1 词表内（pref 放松/压力/焦虑/沟通/鼓励；plan 尝试改变/面对问题/寻求帮助/接受现在/改变自己；entity 朋友/支持/鼓励/心理/理解；name 用"朋友都叫我 X"锚 `朋友`）。
- 自然探针 40：v0 有锚点 4/40（10%，全部 topic 类）；v1 16/40（40%，全部 topic 类）→ 人名/城市/年龄/职业/食物等显式事实在手写场里几乎无锚点。

### 4.2 S1 状态保留曲线（sparse_512，67 项×3 seeds；原始快照 `results/forgetting_state/s1_snapshots.jsonl`）

**按 age（每 item 在自己 age 的末轮）：慢迹单调下降，快层没有梯度**

| age | n_items | intro a / s | end a | end s | `ret_a`（快层） | `ret_s`（慢迹） | end top-k 命中 | end top-k 槽占比 | cue 后 top-k 命中 |
|---|---|---|---|---|---|---|---|---|---|
| 1 | 12 | 0.697 / 0.725 | 0.640 | 0.692 | 0.946 [0.849,1.047] | **0.943 [0.915,0.964]** | 27.8% | 0.035 | 22.2% |
| 2 | 12 | 0.785 / 0.799 | 0.758 | 0.709 | 0.993 [0.917,1.091] | **0.870 [0.832,0.904]** | 25.0% | 0.031 | 30.6% |
| 4 | 12 | 0.740 / 0.768 | 0.675 | 0.654 | 0.932 [0.839,1.040] | **0.810 [0.746,0.866]** | 16.7% | 0.021 | 22.2% |
| 6 | 15 | 0.807 / 0.784 | 0.745 | 0.636 | 0.950 [0.840,1.070] | **0.763 [0.696,0.841]** | 22.2% | 0.028 | 20.0% |
| 8 | 16 | 0.734 / 0.768 | 0.731 | 0.554 | 1.049 [0.928,1.151] | **0.663 [0.562,0.748]** | 14.6% | 0.018 | 10.4% |

- CI：按 item 聚类 bootstrap 95%。`ret_x=(x-rest)/(x_post_intro-rest)`；`ret_a≈1` 表示快层 a 基本回到/维持在初始水平，不是"记忆保留 100%"。
- 通用 cue「你还记得吗？」（无任何事实锚点）后：全体 `ret_s` 0.771 [0.729,0.812]、`ret_a` 0.949 [0.904,0.994]；top-k 命中 **20.4% [15.4,26.5]**（按类型：plan 31.9% [22.3,43.4]、entity 15.9% [9.1,26.3]、pref 11.7% [5.8,22.2]）；top-k 事实槽占比 0.027 [0.017,0.037]；top1 为事实 16.4%。
- **top-k 事实命中（intro）**：全体 **73.1%**（49/67 项；按类型 pref 70.0%、plan 72.2%、entity 76.8%）；top-k 事实槽占比 0.087–0.105（即 top-8 平均约 0.7–0.85 个槽是事实锚点）；top1 为事实 53.6–70.0%。
- v0_128 同伴探针（20 项×3 seeds，每 age n=4；仅描述）：`ret_s` 0.913→0.873→0.665→0.769→0.526；`ret_a` 1.031→1.069→1.030→1.056→1.028；intro top-k：plan 33.3%、entity 20.0%、pref 0%、name 0%；cue 后整体约 10%（entity 20%、plan 13.3%、name 6.7%、pref 0%）。v0 主集仅 5 项，不作曲线解释。
- 结论：手写场里**能承担"遗忘"的是慢迹 s 与 top-k 排序，不是快层 a**；但慢迹 8 轮只掉到 2/3、而 top-k 命中掉得更快且 cue 后仅 20%，说明"状态衰减"与"可检索"不是同一件事。

### 4.3 S2S3 复习 / 相似干扰（反事实；sparse_512，15 项×3 条件×2 seeds；`s2s3_runs.jsonl`）

**复习增益（同 item 同 age 配对，review − none）**

| age | n_pairs | `ret_a` 差 | `ret_s` 差 | `ret_u` 差 | end top-k 差 |
|---|---|---|---|---|---|
| 2 | 12 | +0.166 [0.109,0.223] | **+0.149 [0.101,0.201]** | +0.167 [0.117,0.216] | +0.333 [0.083,0.583] |
| 4 | 6 | +0.089 [0.034,0.154] | **+0.323 [0.098,0.685]** | +0.133 [0.071,0.205] | +0.167 [0.000,0.500] |
| 6 | 6 | +0.085 [0.042,0.147] | **+0.191 [0.055,0.352]** | +0.116 [0.057,0.184] | 0.000 [0,0] |
| 8 | 6 | +0.110 [0.044,0.166] | **+0.592 [0.209,0.987]** | +0.227 [0.108,0.351] | 0.000 [0,0] |

- v0 同伴探针（16 项×2 seeds；每 age 8 对）：`ret_s` 复习差 age2 **+0.129 [0.069,0.189]**、age4 **+0.175 [0.054,0.305]**、age6 **+0.169 [0.035,0.337]**、age8 **+0.110 [0.018,0.229]**；`ret_a` 差约 0（−0.017~+0.029）；top-k 无增益（0）。方向与 sparse 一致：复习保慢迹、不保 top-k。
- 注：v0 主集（仅 5 项）另在 `summary.json["s2s3"]["v0_128_review_gain"]`，age4/6 方向同（+0.346/+0.031），n 很小，不作主结论。
- 注：review 在 `max(1, age//2)` 重复；复习后的 `effective_lag` 小于 age（age4 为 2、age8 为 4），所以同 age 差含"末次提及更新"成分；与有效滞后匹配对比较（`results/tables/s2s3_sparse_512_by_age.csv`）：review age4（eff2）`ret_s` 1.096 vs none age2（eff2）0.869；review age8（eff4）1.083 vs none age4（eff4）0.774 → 在"距末次提及同样 2/4 轮"下复习组仍更高，说明复习增益不只是"末次提及更近"。

**相似干扰（disjoint-anchor distractor − none，配对）**

| age | n_pairs | `ret_a` 差 | `ret_s` 差 | `ret_u` 差 | end top-k 差 |
|---|---|---|---|---|---|
| 2 | 12 | +0.001 [−0.010,0.013] | +0.005 [−0.000,0.013] | +0.003 [−0.007,0.013] | +0.167 [0.000,0.417] |
| 4 | 6 | +0.013 [−0.004,0.030] | +0.001 [−0.005,0.006] | +0.010 [−0.004,0.024] | 0.000 |
| 6 | 6 | +0.034 [−0.001,0.086] | **−0.017 [−0.045,−0.000]** | +0.027 [−0.002,0.069] | 0.000 |
| 8 | 6 | +0.041 [−0.021,0.141] | +0.018 [−0.019,0.076] | +0.035 [−0.020,0.125] | 0.000 |

- 干扰项与目标锚点/别名完全不相交（生成器断言；修复前曾因共享锚点造成"干扰反而 boost"的伪影，已重跑）。**未见稳定负效应**；age6 慢迹 −0.017 边界显著但极小。
- v0 同伴探针（16 项×2 seeds；每 age 8 对）：`ret_s` 差 age2 +0.022 [−0.003,0.064]、age4 +0.041 [0.006,0.088]、age6 +0.011 [−0.036,0.052]、age8 −0.004 [−0.009,0.001]；top-k age4 +0.125 [0.000,0.375]；同样**无负效应**（个别微正，n 小）。
- 解读：这不是"弦抗干扰"的证据，而是**当前协议里干扰没有形成竞争**：filler/distractor 只占少量轮次、无注意力竞争/新方向；Wixted(2004) 预测的"新输入干扰未巩固记忆"未被真正施加（见 §4.6）。

### 4.4 S3c 旧→新冲突（sparse，24 项×2 seeds=48 对；`s3_conflict_snapshots.jsonl`）

| 冲突模式 | n 对 | scheduled 目标 a | clean 目标 a | 配对差 | scheduled 目标 top-k | clean top-k | scheduled 旧值 a | scheduled 旧值 top-k |
|---|---|---|---|---|---|---|---|---|
| value_change | 42（21 项） | 0.759 [0.687,0.816] | 0.716 [0.657,0.767] | **+0.043 [0.011,0.074]** | 21.4% [11.7,35.9] | 23.8% [13.5,38.5] | 0.728 [0.662,0.795] | 26.5% [14.6,43.1] |
| polarity_flip | 6（3 项） | 0.816 [0.686,1.014] | 0.775 [0.666,0.857] | —（旧=目标锚点） | 33.3% [9.7,70.0] | 33.3% | 同目标（同锚点） | 同目标 |

- 配对差（scheduled − clean，目标 a）：+0.043 [+0.011,+0.074]；top-k：−0.021 [−0.104,+0.063]。
- **旧值未被覆盖**：value_change 下旧值 a 0.728、top-k 26.5% ≈ 目标；更正句同时提及旧/新，额外一次新值提及使目标 a 略升。手写场无"旧值被抑制/覆盖"的机制；未来 StringCore 需测抑制/更新。

### 4.5 S4 idle 冥想衰减 / S5 重启（描述性）

S4（sparse 主集 6 项、1 seed；v0 用 6 项同伴探针）：

| 条件 | horizon 100 | horizon 300 | horizon 600 | 600 tick `ret_a` | 600 tick `ret_s` | 600 tick top-k |
|---|---|---|---|---|---|---|
| sparse med=True | `ret_s` 0.867 | 0.754 | | **0.907** | **0.619** | 0% |
| sparse med=False | 0.862 | 0.835 | | 0.785 | 0.985 | 0% |
| v0comp med=True | 0.788 | 0.613 | **0.397** | **0.680** | 0.397 | 0% |
| v0comp med=False | 0.786 | 0.691 | **0.550** | 0.408 | 0.550 | 0% |

- 冥想项抬快层活跃（sparse 600 tick `ret_a` 0.907 vs 0.785；v0 0.680 vs 0.408），但**不保 top-k**（100 tick 后已 0%），且 sparse 下慢迹反而更低（0.619 vs 0.985；v0 0.397 vs 0.550）；与 S4/S1 的"冥想耗慢迹"一致，待机制完整后诊断（是否 med 项把 s 读入快层后耗散/相位耦合改变）。
- S5 跨重启：6/6 exact（v0 2 项 + sparse 4 项；`max|Δa|=max|Δs|=0`，end top-k 相同）；meditation restart 16/16 exact（v0/sparse 各 8 seeds，300+300 tick）。序列化/恢复一致，无重置伪影。

### 4.6 涌现遗忘协议（20:43 纠偏新增；sparse 手写场 8 dev probes × 9 条件；`results/emergent_forgetting/`）

**设计**：不模拟 FSRS/ForgettingL3 公式；编码旧事实 → 20 轮（每轮 40 tick）filler / idle 冥想 / 复习 / 干扰 / 重复 / 情绪 / swap 控制 → 测慢迹/快层/top-k/原伙伴 token/C 邻居/swap/相位；Ebbinghaus 锚点仅事后形状参考（1 round=20min 假设下仅 lag1↔20min、lag3↔1h 两个锚点可匹配；1d/6d/31d 未测，不模拟）。完整表见 `results/tables/emergent_*.csv` 与 `results/tables.md`。

**曲线（`ret_s` 慢迹；均值 [item 聚类 bootstrap 95%]；每点 n=8）**

| 条件 | lag1 | lag3 | lag8 | lag20 | 早期掉(0→1) | 形状 log-RMSE* | 单调违例(>0.02) |
|---|---|---|---|---|---|---|---|
| neutral（filler 新消息） | 0.869 [0.80,0.94] | 0.871 [0.73,0.99] | 0.800 [0.61,0.96] | 0.914 [0.70,1.14] | 0.131 | 0.561 | 1（R20 上跳） |
| idle_med（无消息，冥想） | 0.865 [0.79,0.93] | 0.854 [0.71,0.97] | 0.753 [0.58,0.88] | **0.607 [0.32,0.86]** | 0.135 | 0.548 | 0 |
| review_early（lag1 复习） | 1.257 [1.10,1.52] | 1.116 [0.99,1.30] | 1.019 [0.75,1.30] | 0.939 [0.63,1.33] | −0.257 | 0.856 | 1 |
| review_late（lag10 复习） | 0.869 | 0.871 | 0.800 | **1.076 [0.86,1.41]** | 0.131 | 0.561 | 1 |
| similar_distractor（lag10） | 0.869 | 0.871 | 0.800 | 0.913 [0.70,1.14] | 0.131 | 0.561 | 1 |
| repeat3（lag0/1/2 连说 3 次） | 1.257 | 1.162 | 1.029 | **0.782 [0.61,0.94]** | −0.257 | 0.878 | 1 |
| emotional（高唤醒措辞） | 0.870 | 0.853 | 0.721 | **0.763 [0.46,1.07]** | 0.130 | 0.549 | 1 |
| swap_off（swap_p0=0） | 0.931 | 0.738 | 0.693 | **0.382 [0.11,0.66]** | 0.069 | 0.496 | 0 |
| flat_swap（dur_eta=0） | 0.869 | 0.871 | 0.777 | 0.791 [0.34,1.26] | 0.131 | 0.561 | 0 |

\* log-RMSE 仅对可匹配的 Ebbinghaus 锚点（20min 目标 0.58 ↔ lag1；1h 目标 0.44 ↔ lag3）计算，**事后描述、不拟合、不当损失**；1d/6d/31d 未测。人类锚点早期（20min）期望掉 42%，手写场慢迹只掉 13%，且 20 轮上跳 → 形状明显偏离"开头掉得快、后面拖得长"。

**关键对照（ret_s，lag20 除非注明）**

| 对照 | 结果 | 解读 |
|---|---|---|
| 无复习 vs 复习 | neutral 0.914；early 0.939；late 1.076 | 复习正增益；晚复习最强（但含末次提及更近的成分） |
| 间隔效应（Cepeda 2006） | 复习时 R：early 0.869（lag1） vs late 0.753（lag10）；**复习后 4 轮**：early@lag5 1.011 vs late@lag14 1.063（差 +0.052，n=8，未给 CI） | 晚复习时 R 更低、4 轮后保留略高 → 方向与间隔效应一致，但效应小、样本小，仅描述 |
| 重复（massed repeat3） | lag1 1.257、lag8 1.029、lag20 **0.782**（vs neutral 0.914） | 集中重复只利短期；长延迟反而低于单次；n=8 |
| 情绪 vs 中性 | lag8 0.721 vs 0.800；lag20 0.763 vs 0.914 | 手写场**无情绪增强**，方向相反；可能高唤醒附加 token 竞争/耦合改变；待 StringCore/Qwen |
| 相似干扰 | lag20 0.913 vs neutral 0.914 | 无竞争干扰效应（同 §4.3） |
| idle vs filler 新消息 | idle_med lag20 0.607 vs neutral 0.914 | **新消息 filler 反而保留更高**：不是 Wixted 式干扰，而是 filler 驱动维持了 s、idle 冥想耗慢迹；干扰协议尚未真正施加竞争（需高注意/新方向/多轮竞争消息） |
| swap 控制 | neutral swaps@20=3.75、`C_edge_J`=0.994、邻居保留 1.0；swap_off swaps=0、R20 0.382 [0.11,0.66]；flat_swap swaps=0、R20 0.791 | **20 轮里 C 几乎没变、几乎无重组**；swap_off 的 R20 方向提示 swap 可能参与保留，但 n=8、CI 宽、且与 flat_swap/neutral 无法形成干净剂量关系 → 仅作假设，不能宣称"swap 导致遗忘" |
| 再激活探测 | neutral：通用 cue top-k 命中 25%（2/8），question cue 12.5%；Δa +0.018 / Δrecall_p −0.070；partner Δs −0.029 | 旧事实在 cue 后**没有强再激活**；top-k/Δ 混合，手写场读不出稳定"回忆概率" |
| 选择性 | 高初始 s 组（4 项）ret_s@20 0.853 vs 低初始 s 组 0.975；按类型 pref 0.681 / plan 0.998 / entity 1.138 | **无"弱项先掉"选择性**；甚至低初始 s 更高（小样本、噪声大）；待更大样本/StringCore |
| 幅度-频率/重组 | a_max_all、p_speak、swaps 随 lag 变化见 `emergent_sparse_512_curve.csv`；C 边保留 0.997@20、邻居保留 1.0 | 当前手写场**重组/失序事件过少**（20 轮 3.75 次/512 token），无法支撑"由涨落→swap→重组涌现遗忘"的验收；需机制/参数就绪后重跑 |

**涌现协议结论**：按 20:43 新口径，本轮手写场**没有给出"涌现遗忘"的正面证据**：慢迹衰减不单调、早期掉得太慢、C 几乎静态、swap 太少、无可测选择性、无再激活增益；复习/间隔方向有弱正信号；这恰好说明需要机制完整（更高 swap 参与/更宽时间尺度/慢 L3/受控干扰）后再测，**不能拿手写场或公式模拟当结果**。所有 8 probes 为 dev-only 描述性，未做显著性宣称。

## 5. 触发概率 / 候选链结果

> **口径提醒**：`idle_self_talk` 未实现（`auto_thought_experiment=false`）。下表分三层：① **实际越阈** = 状态读出确定的 `p_speak≥0.5`（等价 `a_max≥speak_theta=1.1`）tick 比例 / 有越阈的 trial 比例；② **候选** = 独立 RNG Bernoulli(p_speak)，**含 0.01 地板**，故 no-med 也有 ~8.3/1000 的"候选"，**不能当触发**；③ **接受/链** = 冷却 20 tick 后的候选及链模拟（协议，不是已实现自言自语）。

### 5.1 实际越阈与软读出（2 backends；10 seeds×800 / 8 seeds×600）

| backend / cond | trials | p_speak 均值 [bootstrap 95%] | a_max 均值 | p_recall 均值 | p_speak≥0.5 tick 率（Wilson）/ trials any | p_speak≥0.8 tick 率 | p_speak≥0.9 tick 率 | p_recall≥0.5 tick 率 |
|---|---|---|---|---|---|---|---|---|
| v0 idle_med | 10 | 0.202 [0.107,0.302] | 0.951 | 0.697 | **18.1% [17.3,19.0] / 8/10** | 8.2% | 4.1% | 69.1% |
| v0 seeded_med | 10 | 0.246 [0.165,0.325] | 0.996 | 0.810 | **22.2% [21.3,23.1] / 9/10** | 9.6% | 4.8% | 82.3% |
| v0 idle_nomed | 8 | 0.010 [floor] | 0.509 | 0.010 | **0.0% / 0/8** | 0% | 0% | 0% |
| v0 post_msg_med | 8 | 0.229 [0.116,0.339] | 0.977 | 0.767 | 20.9% [19.8,22.1] / 6/8 | 8.0% | 3.3% | 77.5% |
| sparse idle_med | 10 | 0.113 [0.039,0.222] | 0.856 | 0.471 | **10.1% [9.4,10.7] / 6/10** | 4.6% | 2.6% | 44.7% |
| sparse seeded_med | 10 | 0.139 [0.047,0.264] | 0.898 | 0.551 | **12.3% [11.6,13.1] / 6/10** | 6.0% | 3.3% | 51.6% |
| sparse idle_nomed | 8 | 0.010 [floor] | 0.691 | 0.096 | **0.0% / 0/8** | 0% | 0% | 4.8% |
| sparse post_msg_med | 8 | 0.155 [0.024,0.322] | 0.873 | 0.465 | 15.2% [14.2,16.2] / 4/8 | 9.0% | 5.4% | 42.3% |

- `p_speak≥0.99` 在两 backend 的所有条件均为 **0%**；`a_max≥recall_theta(0.85)` = `p_recall≥0.5`（v0 idle 69.1%、sparse idle 44.7%）；no-med 时 `a_max` 很快落到 0.5–0.7，故 p_speak 恒 0.01 地板。
- **阈值/诊断**：v0 idle `p_speak` 均值 0.202、18.1% tick 达 ≥0.5、8/10 trial 至少一次越阈 → **待命偏活跃/自燃风险偏高**；sparse 好一些（0.113 / 10.1% / 6/10）但仍不低；seeded/post_msg 更高。**待机制完整后调**：med_I/med_theta/speak_theta/冷却；实验档先降触发；产品默认 `idle_self_talk=false` 保持 0 次自发。
- **v0 vs sparse**：v0 的 med 项（med_I=0.5）比 sparse（med_I=0.10）强很多，导致 v0 待命更活跃；这也解释了 v0 idle 越阈率约为 sparse 1.8 倍。

### 5.2 候选触发 / 冷却 / 链（协议模拟；`results/meditation/summary.json`）

| backend / cond | raw 候选/1000 tick | 候选 trials any（含地板） | accepted/1000 tick（cooldown=20） | trials 至少一次 accepted | trials 链≥2 | trials 链≥3 | 链总数 / 最大链长 | 首次点火中位 tick | 最长空转 tick 均值 |
|---|---|---|---|---|---|---|---|---|---|
| v0 idle_med | 202.5 | 10/10 | **24.4** | 10/10 | **80% [49,94]** | 40% | 67 / 5 | 38.0 | 98.2 |
| v0 seeded_med | 247.9 | 10/10 | **28.6** | 10/10 | **90% [60,98]** | 50% | 69 / 5 | 8.5 | 61.0 |
| v0 idle_nomed | 8.3（地板 ≈1%×8000） | 8/8 | 6.9 | 8/8 | 25% [7,59] | 0% | 31 / 2 | 67.5 | 600.0 |
| v0 post_msg_med | 223.1 | 8/8 | 25.8 | 8/8 | 100% [68,100] | 50% | 41 / 5 | 14.5 | 57.5 |
| sparse idle_med | 110.6 | 10/10 | **16.3** | 10/10 | **70% [40,89]** | 30% | 61 / 5 | 43.5 | 207.4 |
| sparse seeded_med | 140.3 | 10/10 | **17.9** | 10/10 | **70% [40,89]** | 40% | 65 / 5 | 33.5 | 116.1 |
| sparse idle_nomed | 8.3（地板） | 8/8 | 6.9 | 8/8 | 25% [7,59] | 0% | 31 / 2 | 67.5 | 325.4 |
| sparse post_msg_med | 156.7 | 8/8 | 17.3 | 8/8 | 75% [41,93] | 25% | 37 / 5 | 28.0 | 152.9 |

- **候选含地板**：no-med 的 `p_speak=0.01` 恒定 → Bernoulli 仍有 ~1% 候选（实测 40 次/4800 tick），`trials any raw=100%` 是地板所致；其"实际越阈"为 0%、无稳定链（链 max 2；重复 top1 0/25，发散 24/25），**不能把 no-med 的 raw=100% 当触发**。
- 链内统计（accepted 相邻事件，top1 相同=repeat；top5 Jaccard<0.25=divergence）：v0 idle 67 条链、repeat 65/185 对（35%）、diverge 17/185（9%）；sparse idle 61 条、repeat 46/120（38%）、diverge 29/120（24%）；seeded v0 77/219（35%）/19/219（9%）；sparse seeded 41/133（31%）/29/133（22%）。链长受 `max_chain=5` 截断，**链≥2 比例高是"候选密集 + 冷却 20 + 窗口 40"的协议产物，不是"持续独立思考"已实现**。
- 受消息后（post_msg_med）vs idle：首次点火更快（v0 14.5 vs 38；sparse 28 vs 43.5），p_speak 略高；seeded 最快（v0 8.5、sparse 33.5）→ 消息/seed "充电"确实提高待命活跃与点火速度；是否"过高"需机制完整后结合真实内容与用户打扰评估。
- 触发结论：**协议可测、可复现、可关**（no-med 实际越阈 0%、p_speak 地板）；当前手写场默认冥想 idle 下 v0 待命太活跃、accepted 24/1000 tick 偏高、链模拟常见；**不建议据此开 `idle_self_talk`**，先降参/换机制后重测，且必须保持默认关闭与用户消息 100% 优先。

## 6. 局限、负结果与诊断

### 6.1 结构性限制

1. **词表 OOV（最重要）**：手写场词表只有 128/512 个心理咨询域 token，人名/食物/日期/地名基本不存在；name 全无锚点、entity 多为角色锚点。主合成集 v0 仅 5/120、sparse 67/120 有锚点；自然探针 v0 4/40、v1 16/40。**手写场召回数字受覆盖限制，不是"弦本身记不住"**；K 条未覆盖项未纳入状态曲线（如实报 n）。完整结论必须等 StringCore/Qwen。
2. **不是 Qwen 生成召回**：没有加载 Qwen tokenizer；驱动用 `raw_text` 子串回退（与真实 pieces 顺序可能不同）；没有 A/C/B/D 生成结果与 NLL；打分器仅自测 + MOCK 演示。真实生成召回/NLL 待 GPU 窗口（§7）。
3. **手写场非完整机制**：没有慢 L3、行为头、StringCore 快慢弦；swap 在 20 轮内仅 3.75 次/512 token、C 几乎静态；重组的动力学没有真正展开。**涌现遗忘的负结果主要是当前手写场机制/参数不足的如实反映，不能外推到完整弦。**
4. **样本小**：S2S3 每 age 6–12 对；S4 6 项 1 seed；涌现协议 8 个 dev probes、1 seed、无显著性检验；v0 同伴每 age n=4。所有小样本结果只作描述/方向，不作强结论。filler 池小（long 仅 4 条）会重复；未做 filler 长度系统对照。
5. **干扰协议未真正施加竞争**：相似干扰只替换 1 轮且与目标锚点/别名不相交；filler 内容清淡；idle vs filler 对照显示 filler 反而维持慢迹。**Wixted(2004) 式的"新输入/心理活动干扰未巩固记忆"在本轮没有被有效操纵**：后续需加高注意/新方向/多轮竞争消息、并在 StringCore/Qwen 上测生成准确率与再激活；不能据本轮"无负效应"宣称抗干扰。
6. **Ebbinghaus 只作事后定性形状参照**：经典锚点来自 savings（重学节省）范式、n=1、无意义音节，且 24h 有上跳（Murre & Dros 2015），**不是自由回忆目标**；有意义事实应更慢。本轮仅映射到 20min（lag1）与 1h（lag3）两个点（1 round=20min 假设），log-RMSE 0.56 仅说明手写场慢迹早期掉得太慢且 20 轮非单调；**不拟合、不当损失、不硬编码**；1d/6d/31d 未测、不模拟。
7. **"再学节省/savings"指标已写入协议但本轮未跑**：定义（待 StringCore/Qwen/慢状态）：延迟后重新暴露目标事实，记录恢复到初始 a/s/recall_p 所需 tick/轮数，或一次再暴露的恢复率 `(x_after_relearn - x_pre)/(x_intro - x_pre)`，与新鲜编码对照；手写场仅做状态代理会有"再次 drive 即回弹"的平凡性，故本轮只列协议，不当作结果（避免用公式模拟或平凡回弹冒充节省）。
8. **触发基线偏高**：v0 idle p_speak .202、p≥.5 tick 18.1%、accepted 24/1000、链≥2 80%；sparse 10.1%、16/1000、70%。这是产品默认 med 项 + cooldown/window 协议下的实测，**不能据此开自言自语**；需在机制完整后按"低触发率、可关、不抢消息、不自燃、内容质量/安全"重新标定，并保持默认关闭。
9. **公式口径**：HUMAN_FORGETTING_CURVE.md 的幂律仅作慢状态设计；正 decay 自洽式为 `R(t,S)=(1+F·t/S)^(-decay)`、`F=0.9^(-1/decay)-1`（20:43 修正）；slow-l3 侧拟合参考（decay≈0.143、S≈36.4s、log-RMSE≈0.073；指数 RMSE≈0.826；固定 decay=0.5 尾部掉太快；decay 可学 0.1–0.7）**仅外部参照**，exp21 未拟合/未模拟/未硬编码 decay/S。
10. **文献提示（已写入协议，待机制完整后测）**：Cepeda(2006) 最佳复习间隔随保留间隔增长 → 需 early/late × 2–3 个保留间隔（本轮仅 lag20 + 4 轮后两个点）；Fusi(2005)/Benna(2016) 异质耐久/宽时间尺度、Anderson & Schooler(1991) 真实频率先验 → 完整弦应有多时间尺度/异质稳定度与频率先验，手写场只有单一 dur_mult 且 C 几乎静态，暂不可测；Wixted(2004) 见上；Ebbinghaus/Murre & Dros 见上。

### 6.2 本轮负结果清单（保留）

- 快层 `ret_a` 无衰减梯度；慢迹有梯度但非"可检索召回"；top-k 命中在 cue 后仅 20%（sparse）/约 10%（v0 同伴）。
- 相似干扰无负效应；旧值在冲突后仍活跃；未测到竞争性遗忘。
- 涌现协议：慢迹非单调、早期掉得太慢、C 近静态/swap 太少、无可测选择性、cue 后无强再激活；swap_off 方向提示但 n=8/CI 宽；情绪无增强；massed repeat 长延迟反而更低。
- 冥想 idle 抬快层但不保 top-k/慢迹；sparse 下 med 的 `ret_s` 低于 no-med。
- 触发：v0 待命活跃度偏高；链≥2 常见是候选密度/协议产物；无内容级质量/安全评估。
- 自然探针仅数据卡/覆盖率，未产出自然召回分数；5 条规则补抽未 A 验证；35 条冻结探针也非全部 A 验证。

### 6.3 下一步（机制完整后）

1. 用 exp17 `eval_protocol` 跑 A/C/D/D_shuf/D_fast_only/D_slow_only/D_no_behavior + NLL（见 §7），用 `qwen_followup.py` 转换 + `recall_scorer.py` 打分；按 fact_type/age/极性/unseen/冲突/复习分层；dev 与 test 分开；test 只最终一次。
2. exp19 慢 L3 训练版落盘后跑 Fast/Slow/FastSlow/Shuffled/Zero 消融；把慢通道 τ/S 与人类先验范围、异质耐久、真实频率先验对照（Fusi/Benna/Anderson & Schooler）。
3. 涌现遗忘在 StringCore/slow-L3/Qwen 上重跑：加真实 20min/1h/1d/6d/31d 延迟点（tick_seconds/墙钟）、高注意/新方向干扰、多间隔复习（Cepeda）、再学节省、生成召回准确率；同时报 swap/重组、幅度-频率、慢迹与选择性。
4. 触发：机制完整后重新标定阈值/冥想强度/冷却，测真实 auto-thought 内容质量/安全/相关性/用户打断；默认关闭保持；`idle_self_talk=false` 时必须 0 次自发。
5. 词表/读出：手写场仅作状态对照；完整召回依赖 StringCore/Qwen；不要把覆盖限制误读为记忆失败。

## 7. 机制完整后如何接 exp17 / exp19 / exp15 / exp18 与 Qwen（GPU 窗口）

> 本 CPU 任务**未执行**以下任何一步；先 `nvidia-smi` 确认 GPU 空闲，同一时刻只跑一个 Qwen；遵守 exp15/17/19/18 优先级。完整命令见 `README.md` §6 与 `python tools/qwen_followup.py --mode plan`。

1. **StringCore 条件 A/C/D/D_shuf/D-fast/D-slow/D-fast+slow**：exp17 `surge_string.eval_protocol` 已直接吃本数据 schema（`history/current/fact/aliases/gold/fact_type/pool`）：
   - 合成 seen-only（120 条）与自然探针（40 条）各跑 `--conditions A,C,D,D_shuf,D_fast_only,D_slow_only,D_no_behavior --nll`。
   - 用 `qwen_followup.py --mode convert-exp17` 转成本打分器 predictions（`reply_nll` 从 `nll_reply` 带入），再用 `recall_scorer.py` 打分（极性/拒答/干扰项/配对 bootstrap）。
   - 注意：exp17 自带 `recall_any` 对 unseen 会把别名当召回；unseen 控制请用 exp21 打分器。完整 160 条可另跑一遍。
   - 待 exp15 best fast / exp19 训练版 slow / exp17 行为头落盘后，用 `--fast-ckpt/--slow-ckpt/--behavior-ckpt` 重跑同一协议（不换数据、不换打分器）。
2. **B128/B512**：`conditions.py --conditions A,C,B128,B512` 产出 CPU 场前缀缓存与文本代理 prompt；严格 soft-prefix B 需用 exp13/exp15 的 prefix runner（exp17 暂无 B）；不要用文本代理 B 冒充真实 B。
3. **D_fast/D_slow/D_fast+slow 消融**：exp17 `--conditions D_fast_only,D_slow_only,D_no_behavior` 或 exp19 `eval_slow_l3.py` 的 Fast/Slow/FastSlow/Shuffled/Zero 对照；本数据集可直接复用。
4. **冥想/自发思考完整闭环**：待产品 `idle_self_talk` 实验开关实现后，沿用 `trials_meditation.json` 的 trial 参数（seeds/ticks/阈值/冷却/链窗口）驱动真实生成；补内容级重复/发散、相关性、安全护栏、消息抢占（100% 优先）与关闭态 0 次自发验证；本套件当前只提供协议与手写场候选基线。
5. **M6 验收口径**：D 稳定优于 C 与 D_shuf 并向 A 靠近；遗忘必须有梯度/复习增益/干扰代价/快慢分离/重启一致（不要求特定曲线、不拟合 Ebbinghaus）；触发率要低、可关、可复现、不抢消息、不自燃；负结果如实保留。**本 CPU 基线不替代这些验收。**

## 8. 交付文件与复现

- 协议/数据卡/命令：`README.md`、`PLAN.md`、`data/*_manifest.json`、`data/trials_*.json`。
- 代码：`tools/`（数据构建、状态 harness、触发协议、打分器、条件接口、GPU 后续 helper、汇总）。
- 原始结果：`results/forgetting_state/*`、`results/meditation/*`、`results/tables/*`、`results/summary.json`、`results/tables.md`、`results/scoring_selftest.json`、`results/recall_scorer_demo.json`。
- 样例：`samples/synthetic_examples.md`、`samples/natural_probes_redacted.md`、`samples/scoring_demo_predictions.jsonl`（MOCK）。
- 一键复跑：`powershell -ExecutionPolicy Bypass -File tools\run_all_cpu.ps1`（单进程，约 10 分钟；写入仅 `experiments/exp21_m6_eval/`）。
- 证据边界：CPU 基线 ≠ 完整机制结果；手写场状态 ≠ Qwen 生成召回；软阈值/模拟触发 ≠ 自由意志或已实现自发思考；词表 OOV 是当前手写场的结构性限制，不是"记忆机制失败"的结论。
