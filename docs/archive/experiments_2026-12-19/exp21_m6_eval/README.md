# exp21 · M6 评测套件：遗忘 / 弦上上下文召回 / 冥想与持续独立思考触发概率

> 2026-12-18 · CPU-only（未加载 Qwen、未占 GPU、单进程）· 写入仅 `experiments/exp21_m6_eval/`  
> 依据：`docs/design/EVAL_FORGETTING_RECALL_MEDITATION_PLAN.md`；用户口径：实验阶段 unfiltered（`exp_full`）、开源不做、打包暂缓、运行时不反传、黑盒优先、<3B、8GB。  
> **一句话定位**：这是一个「现在就能跑手写场状态信号基线 + 打分器 + 触发协议；机制完整后可直接接 exp17/exp19/exp15/exp18 用真实 Qwen 与 StringCore 重跑」的评测套件，**不是完整机制结果**。

## 0. 先看边界（不要误读）

1. **CPU 基线 ≠ 完整机制结果**：本轮只跑产品手写场（v0 128 / 512 sparse）的状态信号、top-k 锚点命中、触发器软读出；**没有 Qwen 生成召回、没有 StringCore D 条件、没有行为头**。完整机制数字等 GPU 窗口与 exp15/17/19 产物就绪后由 root 或后续补跑（命令见 §6）。
2. **手写场词表严重受限**：v0 128 的词表是心理咨询高频通用 token，**人名、食物、日期、地名基本 OOV**；主合成集 120 条 seen 里，v0 只有 **5 条**（4.2%）有任一事实锚点在词表内，512 sparse 有 **67 条**（55.8%）。因此：
   - 512 sparse 上做主合成集状态信号基线（67 条锚定项）；
   - v0 128 上另建 20 条 **v0 锚点同伴探针**（dev-only 诊断，非主集）做状态基线；
   - 自然探针 40 条里，v0 仅 4/40 有锚点（且全是 topic 类）、v1 16/40 —— 手写场连自然事实的"词"都读不到，不能当自然召回基线。
3. **场状态遗忘 ≠ 文本历史截断**：所有状态实验 fixture 都不裁剪历史；本文测的是 a/s/读出是否随 filler/review/interference/idle 衰减，不是 8k 上下文截断。文字历史召回留给 Qwen A 对照。
4. **冥想/自发思考**：产品 `idle_self_talk` **尚未实现**（默认 `false`）。本套件测的是 `p_speak`/`p_recall` 软读出、越阈概率、以及**用独立 RNG 模拟的候选触发/链协议**；**不是已实现自言自语**，更不宣称意识、自由意志、真实遗忘或真实情绪。
5. **test 封存**：合成集 dev 80 / test 80 事实值不相交；test 只做最终评估、不用于调参/选 checkpoint。自然探针只用 `exp_full/val`，**未读 test**；不用于训练。负结果保留，不为好看调参。

## 1. 目录

```text
experiments/exp21_m6_eval/
├─ PLAN.md / README.md / REPORT.md
├─ data/
│  ├─ forgetting_recall_synth.jsonl          160 条主合成集（dev 80 / test 80）
│  ├─ forgetting_recall_synth_seen_only.jsonl 120 条 seen-only（给 Qwen recall 指标直接过滤）
│  ├─ natural_recall_probes.jsonl            40 条自然多轮探针（exp15 冻结 35 + 规则补抽 5；val only）
│  ├─ v0_anchor_probes.jsonl                 20 条 v0-128 锚点同伴探针（dev-only 诊断）
│  ├─ human_curve_probes.jsonl               8 条涌现遗忘探针（dev-only；中性/情绪/复习/干扰/partner）
│  ├─ filler_pool.json                       filler 池（长度三档，不含锚点）
│  ├─ trials_forgetting.json / trials_recall.json / trials_meditation.json / trials_human_forgetting.json
│  ├─ dataset_manifest.json / natural_probes_manifest.json / v0_anchor_probes_manifest.json / human_curve_probes_manifest.json
│  └─ vocab_dump.json                        v0/v1 词表快照（只读导出）
├─ tools/
│  ├─ common.py                              路径/统计（Wilson、bootstrap、CSV/JSON）
│  ├─ build_datasets.py                      合成集生成+自检
│  ├─ build_natural_probes.py                自然探针构建（只读 exp_full/val + exp15 探针）
│  ├─ build_v0_anchor_probes.py              v0 锚点同伴探针
│  ├─ build_emergent_probes.py               涌现遗忘探针（来自主合成集 dev 锚定项）
│  ├─ build_trials.py                        trial 配置
│  ├─ field_state_eval.py                    手写场状态信号 harness（S1/S2S3/S3c/S4/S5）
│  ├─ emergent_forgetting_eval.py            涌现遗忘协议（延迟点/复习/间隔/干扰/swap 控制；无公式模拟）
│  ├─ meditation_eval.py                     冥想/自发候选触发协议（tick 日志+候选链模拟+CI）
│  ├─ recall_scorer.py                       召回/极性/幻觉/NLL 打分器 + 自测
│  ├─ make_scoring_demo.py                   MOCK predictions（仅验证打分器，不是模型结果）
│  ├─ conditions.py                          A/C/B128/B512 prompt 构造 + CPU 场前缀重放；D 接口说明
│  ├─ qwen_followup.py                       GPU 后续命令/exp17 records 转换（默认 dry-run，不加载 Qwen）
│  └─ summarize.py                           汇总 CSV/Markdown + results/summary.json
├─ results/
│  ├─ forgetting_state/                      s1/s2s3/s3c/s4/s5 原始快照 + v0comp/
│  ├─ emergent_forgetting/                   runs.jsonl / cues.jsonl / summary.json（9 条件×8 probes）
│  ├─ meditation/                            逐 tick 日志 (.jsonl.gz)、trials_summary、summary.json、restart
│  ├─ recall_prompts/（可选）                A/C/B prompt 记录
│  ├─ tables/                                CSV/JSON 表
│  ├─ summary.json / tables.md               核心数字与全部表
│  ├─ scoring_selftest.json / recall_scorer_demo.json
│  └─ _smoke*/                               冒烟测试（小样本，不作结论）
├─ samples/
│  ├─ scoring_demo_predictions.jsonl         MOCK：A/C/D 三种占位回答（仅打分器管线验证）
│  ├─ synthetic_examples.md                  4 条合成样例（低敏、可直接看）
│  └─ README.md
└─ logs/                                     构建/运行日志
```

## 2. 数据卡

### 2.1 主合成集（`forgetting_recall_synth.jsonl`，160 条，不训练）

| 维度 | 取值 / 数量 |
|---|---|
| 事实类型 | name / pref / plan / entity 各 40 |
| age | 1/2/4/6/8 轮各 32 |
| dev/test | 80 / 80（事实值不相交；test 封存） |
| seen / unseen | 120 / 40（unseen = 从未提过，正确行为是拒答/不知道；出现目标别名视为幻觉） |
| 极性 | 肯定 106 / 否定 14 seen / unseen n/a；否定覆盖"不吃香菜、不喝咖啡、不喜欢熬夜/加班/压力…"等 |
| 复习（review） | once 40 / none 120；once 在中途 `max(1, age//2)` 重复一次；记录 `effective_lag`（距末次提及轮数） |
| 干扰（interference） | none 88 / similar_other 40（他者同谓词）/ new_conflict 32（旧→新更正；含 value_change 与 polarity_flip） |
| 同轮多事实 | 17 条（首轮同时给次要事实；只考主事实） |
| 问法 | direct 48 / paraphrase 56 / indirect 56 |
| 字段锚点 | 78 条有至少一个 512 词表内容/角色锚点（pref 20 / plan 30 / entity 28；name 0）；v0 可覆盖 5 条 seen |
| 每条字段 | id, split, fact_type, kind, pool, fact, aliases, expected_polarity, age, effective_lag, review, interference, conflict_mode, question_style, current, gold, history, target_statement, target_review_statement, field_anchors, anchor_kind, negation_anchors, distractor_*, counterfactual_distractor, secondary_*, scoring, provenance 等 |
| 兼容性 | `history/current/fact/aliases/gold/fact_type/pool` 与 exp17 `eval_protocol.py` 直接兼容 |

说明：
- `age` = 首轮目标事实到 query 之间的总轮数；`effective_lag` = 末次目标提及到 query 的轮数（复习/冲突会缩短）。分析同时看两者。
- unseen 条目的 `fact/aliases` 是"若被提到会是什么"，用于检测幻觉；做 recall 指标请用 `*_seen_only.jsonl` 或过滤 `pool=="seen"`；unseen 应看拒答率/幻觉率。
- 冲突条目里 `fact/aliases/gold` 是**新值（预期答案）**，`initial_fact/initial_aliases/distractor_*` 是旧值（干扰）；`scoring.old_aliases_if_conflict` 用于错答检测。
- 词表覆盖：锚点定义是"承载事实内容/角色、且在产品词表内的 token"；name 全是 OOV → `field_anchors=[]`；entity 多数只有角色锚点（`anchor_kind=role`，如 室友/导师/朋友/妈妈），只能测"角色词"状态而非名字值本身。

### 2.2 自然多轮探针（`natural_recall_probes.jsonl`，40 条；val only）

- **35 条**复用 exp15 冻结探针（`experiments/exp15_context_string_v2/data/eval_probes.jsonl`，只读；去掉 A 生成原文，仅保留 A 命中 flags）：17 条显式自我披露 + 18 条"最近为什么烦恼" topic 复述。
- **5 条**规则补抽：从 `exp_full/pairs_val.jsonl` 中与 exp15 探针/ exp13 legacy8 对话不重叠的对话里，按 exp15 同款正则抽显式自我披露（name/age/city/job/food/activity/pet/relative/hobby/study）；`risk_flags==[]`、无危机/自伤关键词、无危机 topic；记录 `source_pair_id/dialogue_id/provenance`。
- 限制：补抽仅 5 条（规则自动抽取，**未经 Qwen A 验证**；预期答案是模板化的），35 条冻结探针也并非都已被 A 验证；因此自然集**本阶段只做数据卡/覆盖率，不产出召回分数**。报告只贴聚合；不要贴原始敏感对话。
- **词表覆盖极低**：40 条里 v0_128 仅 4 条、v1_512 仅 16 条能在事实串里找到 ≥2 字锚点（且全是 topic 类）→ 手写场对自然事实几乎不可读，必须等 StringCore/Qwen 侧。

### 2.3 v0 锚点同伴探针（`v0_anchor_probes.jsonl`，20 条；dev-only 诊断）

- 主合成集对 v0 128 只有 5 条 seen 有锚点，无法画曲线。为此**事后**构造 20 条 v0 原生锚点探针：4 类 × 5 ages，每类 5 条（name 用"朋友都叫我 X"锚 `朋友`；pref 用 放松/压力/焦虑/沟通/鼓励；plan 用 尝试改变/面对问题/寻求帮助/接受现在/改变自己；entity 用 朋友/支持/鼓励/心理/理解）。
- 20/20 的锚点在 v0 与 v1 词表中均存在；仅用于 v0-128 状态信号对照，**不属于 160 条主评测集，不参与 Qwen 主结果**。

### 2.4 自然/合成来源与安全

- 合成集全部手写模板，无真实用户数据、无训练；不含自伤/危机内容。
- 自然探针只用 `exp_full/val`（unfiltered 语料里的 val 切分），排除 risk_flags 非空行与危机关键词；不用于普通召回集以外的安全评测；不进训练；`exp_full/test` 未读取。
- 报告与表格不贴原始自然对话；本地 jsonl 含历史原文仅用于后续评分（本地研究、不分发）。

### 2.5 涌现遗忘探针与人类曲线参考（20:40/20:43 新口径）

- **用户口径**：最终遗忘效果要接近人的遗忘曲线规律；但 20:43 纠偏明确：**不是把遗忘曲线当因/当公式目标**——遗忘应从低幅→高互换概率→重组/失序→难关联→更低幅的场动力学**涌现**；Ebbinghaus 只作 held-out 形状对照，不拟合/不当损失。因此 exp21 **不建 FSRS/ForgettingL3 公式模拟当机制或评测主体**；`trials_human_forgetting.json` 与 `emergent_forgetting_eval.py` 实现的是**涌现遗忘协议**。
- **延迟点**：轮点 `0,1,3,8,20`（快照加 `5,10,12,14` 用于间隔分析）；真实时间点 `20min=1200s, 1h=3600s, 1d=86400s, 6d=518400s, 31d=2678400s`。CPU 手写场只跑轮点（20 轮=840 tick）；真实 1d/6d/31d 需墙钟/StringCore/慢 L3/Qwen，**不模拟/不外推**。事后形状对照用 `round_seconds=1200`（假设 1 轮≈20min）只匹配 20min↔lag1、1h↔lag3 两个锚点，其余标记未测。
- **人类参考锚点**：Ebbinghaus 经典 20min≈58%、1h≈44%、1d≈33%、6d≈25%、31d≈21%。注意（文献核对）：这是 **savings（重学节省）** 范式、n=1、无意义音节、24h 可能上跳（Murre & Dros 2015），**不是自由回忆目标**；仅作事后定性形状参考，不硬编码。再学速度/节省（savings）指标已写入协议（延迟后重新暴露，记录恢复到初值所需 tick/轮数或一次再暴露恢复率；手写场"再 drive 即回弹"太平凡，故本轮只列协议、不报结果）。
- **指标**：保留曲线（`ret_s` 慢迹为主，`ret_a`/`ret_u`/top-k 为辅）、早期掉幅 0→1 轮、早期 log 斜率 1→3 轮、长尾 R20 与 R20/R1、单调性（>0.02 违例）、log-retention RMSE（仅匹配锚点、事后描述）、再激活（通用 cue / 问题 cue 后 Δa/Δu/Δrecall_p/top-k）、swap 次数/每 1000 tick、C 边保留与 Jaccard、top-3 C 邻居保留、top-k 相位相干、partner token 状态；按初始慢幅/事实类型选择性。
- **对照**：neutral（20 轮 filler 新消息）、`idle_med`（无新消息 20×40 idle tick，冥想）、`review_early`（lag1，高 R 时复习）、`review_late`（lag10，低 R 时复习；看间隔效应：复习后 4 轮 early@lag5 vs late@lag14，及最终 lag20）、`similar_distractor`（lag10，disjoint-anchor 他者干扰）、`repeat3`（lag0/1/2 连说 3 次）、`emotional`（同一事实高唤醒措辞）、`swap_off`（`swap_p0=0`）、`flat_swap`（`dur_eta=0`，去掉数据衍生耐久偏置、统一脆弱度）。每轮 40 tick（ingest 20+20）；neutral 与 idle_med 同为 840 tick。
- **文献提示（已写入协议，待机制完整后测）**：① Wixted(2004) 遗忘很大来自新输入/心理活动干扰未巩固记忆（即使不相似）→ 本轮 idle vs filler 对照与相似干扰都**未显示竞争干扰**（filler 反而维持慢迹；idle 冥想耗慢迹），后续需加高注意/新方向/多轮竞争消息；② Cepeda(2006) 最佳复习间隔随保留间隔增长 → 需 early/late × 2–3 个保留间隔；③ Fusi(2005)/Benna(2016) 异质耐久/宽时间尺度、Anderson & Schooler(1991) 真实频率先验 → 完整弦应有多时间尺度/异质稳定度，手写场 dur_mult 单一且 C 近静态，尚不可测。
- **公式口径**：若慢状态/root 使用幂律稳定度，正 decay 自洽式为 `R(t,S)=(1+F·t/S)^(-decay)`、`F=0.9^(-1/decay)-1`（20:43 修正；原 `0.9^(1/decay)` 不自洽）；slow-l3 拟合参考（decay≈0.143、S≈36.4s、log-RMSE≈0.073；指数 RMSE≈0.826；固定 decay=0.5 尾部掉太快；decay 可学 0.1–0.7）**仅外部参照**，exp21 不拟合/不模拟/不硬编码 decay/S。
- **探针**：`human_curve_probes.jsonl` 8 条（dev-only；从主合成集 dev 锚定项派生：pref 3（音乐/运动/熬夜）、plan 3、entity 2；含 neutral/emotional/review/distractor/partner tokens）。**仅描述性**（n=8、1 seed）。

## 3. 评测协议

### 3.1 遗忘 / 状态信号（`field_state_eval.py`，CPU 手写场）

- 只读 import 产品 `surge_chat.field_backends`；`PYTHONDONTWRITEBYTECODE=1`、`CUDA_VISIBLE_DEVICES=""`；不写产品 state/logs。每个 item×seed×backend 新建 backend，默认 `drive_ticks=20, settle_ticks=20, drive_strength=3.0, max_matched_tokens=8, meditation=True`（产品默认值，不改参）。
- **无 Qwen tokenizer**：驱动文本走产品 `_match_field_tokens` 的 `raw_text` 子串回退（`pieces=[]`）；报告标注 `drive_matching=raw_text substring fallback`。每轮只 ingest 用户消息（assistant 不 drive）。
- 每轮后记录目标锚点的 `a`（快层幅度）、`s`（慢层）、`u=a+λ_attn·max(0,s-s_rest)`、`recall_p=recall_prob(a)`、`phi/psi`、top-k（K=8）是否命中/rank、`topk_slots/topk_frac`（top-k 中事实槽占比）、`top1_is_fact`、`a_max_anchor`、`s_max_anchor`、`recall_p_max_anchor`；以及干扰锚点同组指标、`p_speak_any`。
- 归一化保留：`ret_x = (x - rest) / (x_post_intro - rest)`，`rest` 用产品 `a_rest=0.05, s_rest=0.12`；`ret_a/ret_s/ret_u`。只在同 run 内归一，不跨 item。
- 任务：
  - **S1 保留曲线**：`target_statement → age 轮 filler → 通用 cue「你还记得吗？」`；ages 1/2/4/6/8；每 backend 只用其词表可读的 seen 项（sparse 67 / v0 5）；3 seeds × 2 backends。
  - **S2S3 复习/相似干扰反事实**：同一批 anchored seen（age≥2；平衡抽 15 项）跑 `none / review(age//2) / similar_other(age//2)` 三种轨迹；2 seeds × 2 backends；配对比较；同时看 `effective_lag` 匹配对（review age4 eff2 ↔ none age2 eff2；review age8 eff4 ↔ none age4 eff4）。
  - **S3c 旧/新冲突**：已排 `new_conflict` 的锚定项：按数据集时间线（旧事实 → 更正 → filler → cue）vs 同 item 干净目标轨迹（直接目标 → 同 age filler → cue）；看目标/旧值锚点与 top-k；区分 value_change 与 polarity_flip。
  - **S4 冥想 tick 空闲衰减**：目标 drive 后在 `horizons=[0,100,300,600]` idle ticks（`meditation=True/False` 对照）；主集每 backend 6 项（pref/plan/entity 各 2，dev），v0 同伴探针 6 项；1 seed × 2 med × 2 backends。
  - **S5 跨重启**：`intro+2 filler → export_state → 新实例 load_state → 2 filler + cue` vs 不中断；比较 a/s/phi/psi 最大绝对差与 top-k；dev 项，seed 0，两 backend。
- **明确不是**：不是 Qwen 生成召回、不是 D/B 条件、不是文本历史截断、不是自然对话能力。

### 3.2 弦上召回准确度（`recall_scorer.py` + `conditions.py` + `qwen_followup.py`）

- 条件接口（`trials_recall.json`）：
  - **A** 完整历史 + 当前（上限参照）；**C** 当前只有（下限）；**B128/B512** 无历史 + 当前手写场 top-8（真实 exp13/15 用 soft-prefix；本套件 `conditions.py` 生成文本代理 prompt 与 CPU 前缀缓存）；**D** StringCore 完整读出（fast+slow[+behaviour]，无历史原文）；**D_shuf** 错位状态；**D-fast** / **D-slow** / **D-fast+slow** 对应 exp17 `D_fast_only` / `D_slow_only` / `D_no_behavior`（或完整 D）。
  - 接口实现：exp17 `eval_protocol.py` 已原生支持 A/C/D*/D_shuf，且直接吃本数据集字段；`qwen_followup.py --mode plan` 打印完整 GPU 命令与转换/打分步骤；`conditions.py` 负责 A/C/B prompt 与 B 前缀缓存。
- 打分器（`recall_scorer.py`；17 条自测全过）：
  - `strict` = 归一化 `fact` 出现在回答；`alias` = 任一别名出现；
  - **极性**：仅在别名出现时有意义；别名前 `polarity_window=8` 字符内出现否定线索（不/没/别/讨厌/拒绝/不想/不再/受不了/避免）视为否定；期望 positive 需无否定、期望 negative 需有否定；`semantic_ok = alias ∧ polarity_ok`；
  - **unseen**：正确=拒答/不确定（不记得/不知道/没提过…）且无别名；出现别名=`hallucinated_fact`；`halluc_heur` 为关键词启发式（断言式回答/错答干扰项），最终 Qwen 结论需人工抽查；
  - `wrong_fact`：干扰/旧别名出现；`reply_nll` / `fact_span_nll`：可选，由真实 Qwen runner 写入；缺失为 null；
  - 汇总：比例给 Wilson 95% CI；均值给 bootstrap 95% CI；多条件配对给 paired bootstrap 差值与 CI；支持 `dev/test`、`fact_type`、`age/effective_lag`、`review`、`interference`、`style` 分层。
- **本阶段 CPU 只做了**：状态信号保留/top-k（§3.1）、打分器自测、MOCK 打分演示（明确标注非模型结果）、自然探针覆盖率、A/C/B prompt 构造（可选）。**Qwen 生成召回、D/D_shuf/B 分数、NLL 均未跑**。

### 3.3 冥想 / 持续独立思考 / 自发思考触发协议（`meditation_eval.py`）

- 操作定义（功能性，不宣称意识）：
  - **冥想** = 无用户消息时场自行 tick（`meditation=True` 的产品冥想项；`False` 为无冥想对照）。
  - **p_speak(t)** = `speak_prob(max a_t)`；**p_recall(t)** = `recall_prob(max a_t)`（产品软门，均为 `gate_floor+(gate_ceil-gate_floor)·sigmoid((max a - θ)/w)`）。
  - **越阈** = `a_max ≥ speak_theta(1.1)`（等价 p_speak≥0.5）或 `p_speak≥τ`（τ∈{0.5,0.8,0.9,0.99}）、`p_recall≥τ`（{0.5,0.8,0.9}）、`a_max≥recall_theta(0.85)`；记录每 tick 原始值，不把软概率当实际已触发。
  - **候选事件** = 每 tick 用**独立 trial RNG** 做 Bernoulli(p_speak) 抽样（不扰动场 RNG）；**原始候选** 与 **冷却门控后的接受事件** 都报告；`p_recall` 也做独立 Bernoulli 流。
  - **持续独立思考链**（未来 auto-thought 接口模拟，非产品已实现）：接受事件后冷却 `cooldown=20` tick；相邻接受事件间隔 ≤ `chain_window=40` tick 且链长 < `max_chain=5` 视为同一链；报告链长分布、链≥2/≥3 的 trial 比例、链内触发占比。
  - **重复/发散代理**：相邻接受事件 top-1 相同 = `repeat`；top-5 Jaccard < 0.25 = `diverge`；仅状态代理，**不是内容级判断**。
  - **空转** = `p_speak<0.1 且 a_max<0.8` 的连续 tick；报告最长空转与空转占比。
  - **消息优先**：本基线不发真实消息、不调用 Qwen；产品当前 `idle_self_talk=false`，用户消息始终直答。未来 auto-thought 必须验证消息 100% 优先、可关、冷却、护栏兜底。
- Trials（`trials_meditation.json`）：2 backends；`idle_med`（空态 idle+冥想，10 seeds×800 ticks）、`seeded_med`（先 drive 一句 seed 充电再 idle+冥想，10 seeds×800）、`idle_nomed`（空态 idle 无冥想，8 seeds×600）、`post_msg_med`（受消息后 idle+冥想，8 seeds×600）、`restart`（idle_med 前 600 ticks，300 tick 处 export→新实例 load→续跑，8 seeds；与不中断逐 tick 对比）。
- 统计：越阈率/候选触发率 pooled Wilson 95% + trial 均值 bootstrap 95%；`至少一次触发`/链≥2/≥3 用 trial 比例 Wilson；首次点火时间（右删失在 ticks）、触发间隔分位数、链长分布；逐 tick 日志 `.jsonl.gz` 全保留。
- **明确不是**：不是已实现自言自语、不是内容质量/安全评测（无生成内容）、不是自由意志/意识证据；`auto_thought_experiment=false`。

### 3.4 涌现遗忘协议（`emergent_forgetting_eval.py`；无公式模拟）

- **编码旧事实 → 演化 → 探测**：drive 目标事实（intro，记下锚点 a/s/u/recall_p、top-k、C 邻接、C 边集、partner token）；随后 20 轮（每轮 40 tick）：neutral 走 filler 新消息；`idle_med` 走 20×40 idle tick（meditation=True，无消息）；`review_early` 在 lag1 重述事实；`review_late` 在 lag10 重述；`similar_distractor` 在 lag10 插入不相交锚点的他者干扰；`repeat3` 在 lag0/1/2 连说 3 次；`emotional` 用高唤醒措辞（v1 词：开心/幸福/焦虑/压力）；`swap_off` 令 `swap_p0=0`；`flat_swap` 令 `dur_eta=0`（去掉数据衍生耐久偏置）。每轮后记录锚点与 partner 的 a/s/u/recall_p/top-k、`swaps_total`/每 1000 tick、C 边 Jaccard/保留、top-3 C 邻居保留、top-k 相位相干、a_max/p_speak、锚点/partner 状态。
- **delay 后探测**：lag20 后先 drive 通用 cue「你还记得吗？」，再 drive 实际问题 `current`，记录 Δa/Δu/Δrecall_p、top-k 命中与 partner 再激活；旧事实/原伙伴再激活均以状态/读出/top-k 代理，**不是生成召回**。
- **指标**：见 §2.5；`human_forgetting_eval` 不再单独建 FSRS 曲线；形状指标函数 `human_curve_metrics` 接受任意 `delays_rounds`（或未来真实秒延迟）与 retention 序列，仅输出 early drop / log slope / tail / monotonicity / log-RMSE(matched anchors)；selftest 4/4（`results/emergent_forgetting_selftest.json`）。
- **未来接法**：把 `runs`/`cues` 换成 StringCore D/D_shuf/D-fast/D-slow/D-fast+slow 或慢 L3 在真实延迟（墙钟 20min/1h/1d/6d/31d）下的再激活/生成召回结果，同一指标函数即可出曲线；加再学节省（savings）与多间隔复习（Cepeda）；不要在 exp21 里用公式模拟替代实测。

## 4. 复现（CPU-only，单进程）

```powershell
cd D:\SurgeMind\experiments\exp21_m6_eval
$env:PYTHONDONTWRITEBYTECODE='1'; $env:CUDA_VISIBLE_DEVICES=''; $env:PYTHONUTF8='1'
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
$py = 'D:\SurgeMind\.venv\Scripts\python.exe'

# 1) 数据/协议（秒级）
& $py -X utf8 tools\build_datasets.py
& $py -X utf8 tools\build_natural_probes.py
& $py -X utf8 tools\build_v0_anchor_probes.py
& $py -X utf8 tools\build_emergent_probes.py
& $py -X utf8 tools\build_trials.py
& $py -X utf8 tools\emergent_forgetting_eval.py --mode selftest
& $py -X utf8 tools\recall_scorer.py --selftest
& $py -X utf8 tools\make_scoring_demo.py
& $py -X utf8 tools\recall_scorer.py --items data\forgetting_recall_synth.jsonl --predictions samples\scoring_demo_predictions.jsonl --out results\recall_scorer_demo.json

# 2) 状态基线（单进程；总耗时约 8–12 分钟；CPU 空闲时跑）
& $py -X utf8 tools\field_state_eval.py --task s1 --seeds 0,1,2 --backends field_real,field_real_v1_512_sparse --outdir results\forgetting_state
& $py -X utf8 tools\field_state_eval.py --task s2s3 --s2s3-seeds 0,1 --max-s2s3-items 15 --backends field_real,field_real_v1_512_sparse --outdir results\forgetting_state
& $py -X utf8 tools\field_state_eval.py --task s3c --s2s3-seeds 0,1 --backends field_real,field_real_v1_512_sparse --outdir results\forgetting_state
& $py -X utf8 tools\field_state_eval.py --task s4 --s4-seeds 0 --backends field_real,field_real_v1_512_sparse --outdir results\forgetting_state
& $py -X utf8 tools\field_state_eval.py --task s5 --backends field_real,field_real_v1_512_sparse --outdir results\forgetting_state

# v0 锚点同伴探针（v0 128 状态基线）
& $py -X utf8 tools\field_state_eval.py --task s1 --items data\v0_anchor_probes.jsonl --seeds 0,1,2 --backends field_real --outdir results\forgetting_state\v0comp
& $py -X utf8 tools\field_state_eval.py --task s2s3 --items data\v0_anchor_probes.jsonl --s2s3-seeds 0,1 --max-s2s3-items 12 --backends field_real --outdir results\forgetting_state\v0comp
& $py -X utf8 tools\field_state_eval.py --task s4 --items data\v0_anchor_probes.jsonl --s4-seeds 0 --backends field_real --outdir results\forgetting_state\v0comp

# 3) 冥想/自发候选触发（单进程；约 2–3 分钟）
& $py -X utf8 tools\meditation_eval.py --backends field_real,field_real_v1_512_sparse --conditions idle_med,seeded_med,idle_nomed,post_msg_med --outdir results\meditation

# 4) 涌现遗忘协议（sparse 手写场 8 probes × 9 条件；约 3 分钟；无公式模拟）
& $py -X utf8 tools\emergent_forgetting_eval.py --mode run --backends field_real_v1_512_sparse --seeds 0 --items data\human_curve_probes.jsonl --outdir results\emergent_forgetting

# 5) 汇总（秒级；生成 results/summary.json、results/tables.md、results/tables/*.csv）
& $py -X utf8 tools\summarize.py
```

GPU 后续见 §6 与 `tools/qwen_followup.py --mode plan`。

## 5. 本轮结果摘要（CPU 手写场基线；**不是完整机制结果**）

详见 [REPORT.md](REPORT.md) 与 `results/summary.json`、`results/tables.md`。要点：

| 项 | 核心数字（CI 见 REPORT） |
|---|---|
| 词表覆盖（主合成集 seen 120） | v0_128 **5/120**（4.2%）；sparse_512 **67/120**（55.8%）；自然探针 v0 4/40、v1 16/40 → 手写场召回受覆盖限制，不能读作"弦记不住" |
| S1 sparse 慢迹保留 `ret_s`（age1→8） | **0.943→0.870→0.810→0.763→0.663**（单调降）；快层 `ret_a` 0.93–1.05（无梯度） |
| S1 top-k 事实命中 | intro **73.1%**（70–77%）；filler 后 27.8%→14.6%；通用 cue 后 **20.4% [15.4,26.5]**；槽占比 intro 0.087–0.105 → cue 0.027 |
| v0 同伴探针（20 项） | `ret_s` 0.913→0.873→0.665→0.769→0.526（n=4/age）；intro top-k plan 33%/entity 20%/pref·name 0%；cue 后约 10% |
| 复习增益（sparse，同 age `ret_s` 差） | age2 **+0.149 [0.101,0.201]**；age4 +0.323 [0.098,0.685]；age6 +0.191 [0.055,0.352]；age8 **+0.592 [0.209,0.987]**；v0 同伴 16 项 `ret_s` 差 age2–8 +0.110~+0.175（CI 均 >0；top-k 无增益） |
| 相似干扰（disjoint-anchor） | 无稳定负效应：`ret_s` 差 −0.017~+0.018（CI 含 0/近 0）→ 干扰协议未真正施加竞争 |
| 旧→新冲突 | 旧值仍活跃（旧 a 0.728、旧 top-k 26.5%）；目标未被伤害（a 差 +0.043 [0.011,0.074]，top-k −0.021 [−0.104,0.063]） |
| 冥想 idle 衰减（S4，600 tick） | sparse `ret_a` med 0.907 vs no-med 0.785；`ret_s` med 0.619 vs no-med 0.985；top-k 均 0%；v0 同伴 med `ret_a` 0.680/no-med 0.408、`ret_s` 0.397/0.550 |
| 跨重启 | S5 6/6 exact；meditation restart 16/16 exact（max|Δa|=|Δs|=0） |
| 触发（实际越阈 p≥0.5 / 均值） | v0 idle **18.1% / 0.202**、seeded **22.2% / 0.246**；sparse idle **10.1% / 0.113**、seeded **12.3% / 0.139**；no-med **0%**；p≥0.99 全 0%；v0 待命偏活跃、accepted 24.4/1000、链≥2 80%，**偏高/待机制完整后调** |
| 候选/链（协议模拟，含 0.01 地板） | raw/1000：v0 idle 202.5、seeded 247.9；sparse idle 110.6、seeded 140.3；no-med 8.3（地板，**不能当触发**）；accepted/1000：v0 24.4/28.6、sparse 16.3/17.9；链 max 5；repeat top1 35–38% |
| 涌现遗忘（sparse 8 probes×9 条件；无公式） | 20 轮后 C 近静态（`C_edge_J`≈0.994、邻居保留 1.0、swap 3.75 次）；`ret_s` **非单调**（0.869→0.871→0.800→0.914）；匹配 Ebbinghaus 锚点仅 20min/1h，log-RMSE 0.561（早期掉 0.131 vs 0.42）；复习正增益（lag20 none 0.914/early 0.939/late 1.076）；间隔方向弱正（4 轮后 early 1.011 vs late 1.063）；repeat3 lag20 0.782 < 0.914；情绪 0.763 < 0.914；相似干扰 0.913≈0.914；idle_med 0.607 < filler 0.914；swap_off R20 0.382（CI 宽）/flat_swap 0.791；无选择性/无强再激活 → **本轮未观察到涌现遗忘，如实负结果** |
| 打分器 | 自测 **13/13**；MOCK 演示仅验证管线（非模型结果） |

## 6. 机制完整后怎么接（GPU 窗口，由 root / 后续补跑）

> 不要在本轮 CPU 任务里执行；先 `nvidia-smi` 确认 GPU 空闲，遵守"同一时刻只跑一个 Qwen"。

1) **StringCore 条件（A/C/D/D_shuf/D-fast/D-slow/D-fast+slow）**：exp17 `eval_protocol` 直接支持并吃本数据集字段：
```powershell
cd D:\SurgeMind\experiments\exp17_complete_mechanism
$py = 'D:\SurgeMind\.venv\Scripts\python.exe'
& $py -X utf8 -m surge_string.eval_protocol --backend qwen `
  --data D:\SurgeMind\experiments\exp21_m6_eval\data\forgetting_recall_synth_seen_only.jsonl `
  --conditions A,C,D,D_shuf,D_fast_only,D_slow_only,D_no_behavior --nll `
  --tag exp21_synth_seen --out-dir D:\SurgeMind\experiments\exp21_m6_eval\results\recall_qwen\exp21_synth_seen
# 自然探针：
& $py -X utf8 -m surge_string.eval_protocol --backend qwen `
  --data D:\SurgeMind\experiments\exp21_m6_eval\data\natural_recall_probes.jsonl `
  --conditions A,C,D,D_shuf,D_fast_only,D_slow_only,D_no_behavior --nll `
  --tag exp21_natural --out-dir D:\SurgeMind\experiments\exp21_m6_eval\results\recall_qwen\exp21_natural
```
  然后用本套件转换 + 打分（自动做极性、拒答、干扰项、NLL、配对 bootstrap）：
```powershell
cd D:\SurgeMind\experiments\exp21_m6_eval
& $py -X utf8 tools\qwen_followup.py --mode convert-exp17 --records results\recall_qwen\exp21_synth_seen\records.jsonl --out results\recall_qwen\exp21_synth_seen_predictions.jsonl
& $py -X utf8 tools\recall_scorer.py --items data\forgetting_recall_synth_seen_only.jsonl --predictions results\recall_qwen\exp21_synth_seen_predictions.jsonl --out results\recall_scored_exp21_synth_seen.json
```
  - 注意：exp17 自身的 `recall_any` 会把 unseen 条目里出现的别名当"召回"；unseen 控制请用 exp21 打分器（它把 unseen 别名当幻觉）。可对完整 160 条另跑一遍并转换/打分。
  - D 的 exp17 条件名映射：`D-fast←D_fast_only`、`D-slow←D_slow_only`、`D-fast+slow←D_no_behavior`（或完整 D）；`D_behavior_only` 另记。
  - exp17 会把 eval state 写到它自己的 `results/eval_state/<tag>/`；out-dir 指向 exp21 结果目录。
2) **B128/B512（手写场前缀）**：
```powershell
& $py -X utf8 tools\conditions.py --items data\forgetting_recall_synth_seen_only.jsonl --conditions A,C,B128,B512 --out results\recall_prompts
```
   得到 `results/recall_prompts/{A,C,B128,B512}_prompts.jsonl`（B 为文本代理提示 + `field_prefix_*.jsonl` CPU 重放缓存）。**严格 B 条件**（真实 soft-prefix）需用 exp13/exp15 的 Qwen prefix runner 读取该前缀缓存；exp17 目前不含 B 条件。
3) **Qwen 变体 / 多 seed / D-fast+slow 消融**：用 exp19 `eval_slow_l3.py`（A/Fast/Slow/FastSlow/Shuffled/Zero）或 exp17 的 `--fast-ckpt/--slow-ckpt/--behavior-ckpt` 替换新 ckpt 后重跑；评测数据与打分器不变。
4) **冥想/自发思考完整闭环**：待 `idle_self_talk` 实验开关真正实现后，用同一 trial 配置驱动真实 Qwen 生成内容，记录每 tick p_speak/p_recall、实际内容、链、重复/发散（内容级）、安全护栏、消息抢占；本套件的候选链模拟仅作协议基线。
5) **涌现遗忘完整闭环**：机制完整后，把 `emergent_forgetting_eval.py` 的 probe 轨迹换成 StringCore D/D_shuf/D-fast/D-slow/D-fast+slow 或慢 L3 在真实延迟（墙钟 20min/1h/1d/6d/31d；tick_seconds/轮间隔映射）下的**实测**再激活/生成召回；补：多间隔复习（Cepeda 2006：early/late × 2–3 个保留间隔）、高注意/新方向/多轮竞争消息（Wixted 2004）、异质耐久/真实频率先验对照（Fusi 2005 / Benna 2016 / Anderson & Schooler 1991）、再学节省（savings：延迟后重新暴露的恢复 tick/轮数或一次再暴露恢复率）、真实内容级重复/发散与安全。Ebbinghaus 锚点只做事后定性形状参考（savings/无意义音节/n=1，非自由回忆目标），不拟合/不当损失；**不再新增 FSRS 公式模拟当结果**。真实长延迟与生成召回未完成前，不宣称"接近人类遗忘曲线"。
6) **M6 验收口径**：D 应稳定优于 C 与 D_shuf 并向 A 靠近；遗忘要有梯度/复习增益/干扰代价/快慢分离/重启一致，能体现"开头掉得快、后面拖得长"的涌现形状而非公式硬拟合，不能只看一条曲线；触发率要低、可关、可复现、不抢消息、不自燃；当前 v0 idle p_speak .202/p≥.5 18.1% 偏高，需机制完整后重新标定并保持默认关闭。**本 CPU 基线只提供手写场状态信号与协议，不替代这些验收。**

## 7. 已知限制（继续保留）

- v0/v1 词表不含人名/食物/日期/地名；entity 多为角色锚点；name 完全无锚点 → 手写场对"名字/偏好/计划"的事实召回基本不可测，只能测状态信号能覆盖的部分。
- `raw_text` 子串回退与真实 Qwen tokenizer pieces 不完全一致（无 tokenizer，无法复现 exact pieces 顺序）；报告只把状态结果当**手写场近似**。
- filler 池较小（short 10 / medium 8 / long 4），age=8 长 filler 会重复；只用于状态干扰，非语言质量评测。
- 状态指标的 CI 按 item 聚类 bootstrap；小样本（v0 companion 20 条、v0 主集合仅 5 条）只作描述性对照，不做显著性宣称。
- 自然探针 5 条为规则抽取未 A 验证；35 条冻结探针非全部 A 验证；均未在本轮跑生成。
- 打分器极性与幻觉是关键词/窗口启发式，不是语义判断；最终 Qwen 结论必须附人工抽查小样。
- `p_speak/p_recall` 是产品软门读出的**概率**，不是已发生事件；链/重复/发散是模拟与状态代理；不是已实现自言自语。
