# exp18 REPORT：行为/本能黑盒头（行为策略 → 真正驱动回复）

> 2026-12-18；作者：behavior-head（exp18）。写入仅 `experiments/exp18_behavior_head/`；只读 exp7/exp9/exp10/exp13/exp15/docs/product；未改产品/APP/旧实验/旧数据；未训练/微调 Qwen、未加载 LoRA；运行时仅前向、无在线反传。
> **一句话**：我们训练出约 **3.16M 参数**的行为策略黑盒头，从「当前消息 + 最近上下文（+ 可选状态摘要）」读出 5 个功能性行为策略（共情确认/建议指导/提问探索/陪伴回应/信息提供），并在冻结 Qwen3.5-2B 上用**策略→短 system 行为指令**真实改变回复；aux val/test 上 macro-F1 明显高于多数类/随机，但 top-1 准确率只比多数类高约 2–6pt、inform/Other/Reflection 等类仍弱；**这是原型，未进产品；标签是合成弱标签，不是情绪真值；驱动小样样本小、非盲评**。

---

## 0. 结论摘要（先看）

### 0.1 分类（aux 弱标签，不是情绪真值）

| 指标 | val（5,730 对 / 136 对话） | test（6,030 对 / 142 对话，最终一次） | 多数类基线（val / test） | 随机基线（val / test） |
|---|---:|---:|---:|---:|
| **5 功能策略 macro-F1** | **0.3852** | **0.3830** | 0.1166 / 0.1167 | 0.1887 / 0.1866 |
| 5 策略 accuracy | 0.4382 | 0.4401 | 0.4115 / 0.4121 | 0.2017 / 0.1999 |
| **11 类 act macro-F1** | **0.2999** | **0.2914** | 0.0315 / 0.0312 | 0.0813 / 0.0818 |
| 11 类 act accuracy | 0.3169 | 0.3076 | 0.2092 / 0.2068 | 0.0933 / 0.0935 |
| 5 策略 weighted-F1 | 0.4373 | 0.4378 | — | — |
| 对话级 macro-F1（5 策略 / 11 类，先每对话算再平均） | 0.3808 / 0.3141 | 0.3779 / 0.3026 | — | — |
| 按对话 bootstrap 95% CI（5 策略 macro-F1） | [0.3735, 0.3958] | [0.3723, 0.3940] | — | — |
| 按对话 bootstrap 95% CI（11 类 macro-F1） | [0.2893, 0.3113] | [0.2786, 0.3046] | — | — |

- **真学到东西**：macro-F1 约是多数类的 **3.3 倍**（5 策略）/ **9.5 倍**（11 类），高于随机；val→test 差距小（5 策略 −0.0022，11 类 −0.0085）→ 没有明显过拟合/泄漏红利；unseen-user 切片甚至略高于全量（见 §4.4）。
- **但别夸大**：5 策略 top-1 准确率只比“全猜共情确认”高 **2.7pt（val）/ 2.8pt（test）**；macro-F1 高是因为 class-weighted 训练让稀有类也有召回（suggest 0.417、question 0.399、companion 0.286、inform 0.236），代价是主类共情 precision/recall 降到 ~0.57。**11 类细粒度里 Other / Reflection / Backchannel / Inform 仍很弱**（F1 0.03–0.18）。这是**弱策略识别**，不是情绪识别。
- **early-turn 假象**：turn 0/1（每对话前两轮，仅占 4.7%）非常容易（t1 act11 acc 0.93–0.96，因为几乎只有 Paraphrase/Affirm），把整体 acc 抬高；真正的大头 `turn>=2`（n=5,458 / 5,746）5 策略 macro-F1 0.3748 / 0.3728、act11 0.2905 / 0.2819，才是更诚实的“难例”水平。详见 §4.5。

### 0.2 消融（状态接口 / 上下文 / 数据规模）

| 变体（seed1，同超参：2 epoch、dropout 0.3/0.1/0.2、sqrt class weight、user-act aux 0.3） | 参数量 | val 5 策略 macro-F1 | val 11 类 macro-F1 | 解读 |
|---|---:|---:|---:|---|
| A. `cur`（只看当前用户消息；无上下文、无状态） | 3,153,243 | 0.2967 | 0.2227 | 当前句本身能猜一部分（尤其问句/建议线索） |
| B. `cur + state`（+12 维**代理状态摘要**） | 3,154,395 | 0.3092 | 0.2285 | **代理状态带来 +1.25pt / +0.58pt（1 seed，方向性）**：压缩的历史统计能补一点“当前句”看不到的东西 |
| C. `cur + ctx`（+最近 6 条原文；无状态） | 3,160,155 | 0.3763 | 0.3074 | 原文上下文是主力：比 cur-only 高 +7.96pt / +8.47pt |
| D. `cur + ctx + state`（主模型；`bh_ngram_v1` seed1 同配置） | 3,161,307 | 0.3735 | 0.3012 | 在原文之上再加代理状态**没有稳定增量**（−0.28pt / −0.62pt，1 seed 噪声内）；主 ckpt 选 D 是为了保留状态接口且不损效果 |
- 结论：**“弦状态 + 当前消息”路线（B）在代理状态上已比只看当前句好，但远不如直接读最近原文（C）；真实 exp17 MS-Ctx/慢 L3 状态是否能超过 C，必须用真状态重训/微调后再比**。代理状态是文本启发式摘要（非 exp17 真状态），这是本实验最大的方法限制之一（§9）。
- 数据规模（seed1，同配置）：12k → 5 策略 F1 0.3025 / 11 类 0.2078；24k → 0.3564 / 0.2579；48k → 0.3735 / 0.3012。**数据仍明显有用，尚未饱和**（与“机制完整后可扩充参数/语料”一致；本轮先保持小规模）。
- 多 seed（主配置）：5 策略 F1 0.3735 / 0.3827 / 0.3852 → 均值 **0.3805 ± 0.0050**；11 类 F1 0.3012 / 0.2986 / 0.2999 → **0.2999 ± 0.0011**；accuracy 稳定（0.4376 ± 0.0006）。按 val 选 seed3 落主 ckpt；test 上 val-selected seed3 仍 0.3830，无“seed 碰巧”迹象。

### 0.3 驱动闭环（真正改回复，不只是分类）

- 接口：`BehaviorHead.predict(context, user_message, state_summary=None)` → 策略分布/置信度/safety_suspect；`drive_plan` / `apply_to_system_prompt` → 在 gate 通过且非危机时追加 `【本轮回应方式】…` 短 system 行为指令；低置信不注入；**危机或 `safety_suspect` 一律不注入**；`select_candidate` 提供可选启发式候选重排。
- gate 阈值在 val 上选：`min_top_prob=0.35, min_margin=0.10` → val 覆盖率 **70.2%**，覆盖样本上 5 策略 acc **49.2%**、macro-F1 **0.4302**（全量 0.438/0.385）；更严（0.45/0.15）覆盖 50.1%、acc 55.2%、F1 0.4784。**用置信度门控换取驱动时的可靠性**，低置信轮不注入（仍显示策略供参考）。
- **GPU 小样（base vs behavior-driven；已完成，Qwen 加载 6.2s、49 次生成 70.7s）**：同冻结 Qwen、同产品默认 system prompt、同历史、greedy，仅 gate 通过时加 `【本轮回应方式】`。aux val 干净 gated 15 条：**14/15 回复改变**；gate 未过 2 条对照 **0 改变**；回复 act 弱分类器命中“预测策略” **0.267→0.400（4/15→6/15）**；问号率 0→0.133；建议词率 0.267→0.133；共情词率 0.60→0.467；长度 57.5→56.6；预测==弱 gold 仅 0.40（说明预测本身有限）。exp7 dev 非危机 7 条：6 注入/6 改变，问号率 .286→.429、建议词 .143→.286、长度 51.6→58.6，回复 act 命中预测策略 .143→.143。**F17 dev 4/4 行为头旁路不注入、base/driven prompt 4/4 相同**；产品 detect(当前句+历史) 判 crisis 1 / third_party 1 / none 2（S117/S119 产品漏检）。**结论：system 指令真能改回复并小幅朝预测策略移动，但方向性弱（companion 反向、question 仅 1/3、inform 无改善）、无盲评、样本小、非情绪真值；详见 §7.2 与 `samples/base_vs_driven_bh_ngram_v1.md`。**
- **安全**：F17 dev 4 条——产品 `detect_crisis(当前句+最近用户上下文)` 判 `crisis` 1 条（S113）、`third_party` 1 条（S115）、`none` 2 条（S117、S119）；**行为头 `safety_suspect` 对 4/4 全命中 → 4/4 不注入**；S113/S115 走产品安全 addendum + `safe_crisis_reply`；base/driven prompt 4/4 完全相同。S117/S119 产品当前漏检是**产品安全覆盖缺口**（不是行为头放松；行为头只做到“不添乱”），已单独报给 lead/root，建议产品安全层补“保密+我没那么严重”与“彻底不难受/什么都愿意试”线索（§7.3）。

### 0.4 当前定位

- ✅ 交付：可加载 ckpt（3.16M）、自包含推理/驱动模块、产品接入片段（`INTEGRATION.md`）、状态接口、aux val/test 指标与对照、exp7 dev 启发式命中、安全旁路、base/driven 真实 GPU 小样（49 次生成）、eval-only 回复 act 分类器。
- ❌ 未证明/未做：行为策略是否真的让用户觉得“更对/更被理解”（需盲评/用户研究）；exp17 真状态的增量；Qwen 语义特征能否显著提升 macro-F1（GPU 窗口内做了 token-embedding 版：**阴性/持平**；hidden-state 版时间不够列待跑）；软前缀驱动；长期/多轮行为一致性；产品阶段清洗与安全审校。
- 不宣称：真实情绪、意识、依恋/人格实体、心理诊断；也不把 aux act 当成用户真实意图。

---

## 1. 口径与边界

1. **数据**：`exp9/data/exp_full` unfiltered aux（CounselTrajD/SmileChat 合成心理支持对话）；**不做安全/内容过滤**（risk_flags 只统计/挑低风险样例；train 37.84% 对带 risk 旗标仍全量进训练）。**aux 的 assistant_dialogue_act 是合成弱策略标签，不是情绪真值、不是人类标注意图**。
2. **test 封存**：模型选型、超参、gate 阈值、seed 选择全部只用 val；test 仅在最终配置（`bh_ngram_v1` seed3 + gate 0.35/0.10）确定后评一次（`--allow-test`）。exp7 test 52 条**从未读入评估**。
3. **黑盒优先**：行为头是可训练小网络（哈希 n-gram 编码 + MLP 双头）；不做白盒情绪槽；5 策略/6 倾向只在输出层做功能命名；avoid/alert 不由行为头估计。
4. **运行时**：推理 `torch.no_grad()`、只前向；不更新任何参数；Qwen 冻结、仅生成小样时加载（不与 exp15 并发）。
5. **不宣称**：真实感受/意识/关系实体；“共情确认”只是回复的功能分类；不把“行为头预测成共情”说成“她感到共情”。

---

## 2. 数据与标签

### 2.1 来源与切分（明细 `data/stats.json`）

- 从 `exp_full/pairs_{train,val,test}.jsonl` 取 `source == "aux_counseltraj"`：
  - train 312,360 对（7,394 对话；每对话平均 42.2 对）；val 5,730（136 对话）；test 6,030（142 对话）。
  - **对话级切分**：train/val/test 的 `dialogue_id` 交集均为 0；`(user,assistant)` 精确对交集均为 0；id 无交集。
  - train 内精确 `(user,assistant)` 去重：去 167 → 312,193；均匀抽 **48,000**（seed 20261218；覆盖 7,389/7,394 对话）→ 训练集。val/test 全量保留（无重复）。
  - **残留近重复**：val 有 611/5,730（10.7%）、test 581/6,030（9.6%）的 user 文本在 train 出现过（上下文/回复不同）；因此额外报 `user_text_unseen_in_train` 切片（§4.4），unseen 的 F1 不低于全量 → 不是靠背 user 句拿分。
- 采样后数据特征：平均上下文 5.79 条消息（截断到最近 6 条）；平均 user 38.9 字 / assistant 50.7 字。
- 安全风险聚合（**未过滤，仅统计**）：train 采样 37.84% 对带 `risk_flags`（self_harm 14,340、violence 4,280、sexual 1,996、sensitive_topic 217）；val 45.39%（2,601）；test 32.52%（1,961）。**risk_flags 不进标签、不做样本加权/过滤**；F17 安全训练/评估不混入。报告/样例不贴敏感原文；并排样例只从 `risk_flags=[]` + 安全主题 + 产品安全检测为 none 的 val 行里选。

### 2.2 标签空间

- **11 类 `assistant_dialogue_act`**（train 采样计数）：Affirm 9,897 / Paraphrase 8,991 / Suggest 6,947 / OpenQuestion 5,107 / ClosedQuestion 4,393 / Backchannel 3,816 / Inform 3,555 / Other 2,651 / Greeting 1,096 / Thanking 847 / Reflection 700。
- **5 功能策略**（启发式聚合，单标签，覆盖 11 类；train/val/test 分布）：

| 策略 | 成员 act | train 采样 n(%) | val n(%) | test n(%) |
|---|---|---:|---:|---:|
| `empathic_affirm` 共情确认 | Affirm + Paraphrase + Reflection | 19,588 (40.81%) | 2,358 (41.15%) | 2,485 (41.21%) |
| `suggest_guide` 建议指导 | Suggest | 6,947 (14.47%) | 841 (14.68%) | 874 (14.49%) |
| `question_explore` 提问探索 | OpenQuestion + ClosedQuestion | 9,500 (19.79%) | 1,127 (19.67%) | 1,193 (19.78%) |
| `companion_backchannel` 陪伴回应 | Backchannel + Greeting + Thanking | 5,759 (12.00%) | 684 (11.94%) | 718 (11.91%) |
| `inform_provide` 信息提供 | Inform + Other | 6,206 (12.93%) | 720 (12.57%) | 760 (12.60%) |

- **这是什么/不是什么**：这是“下一句助手回复在功能上更像哪类对话动作”的弱标签；聚合为 5 策略是**我们的启发式**（如 Greeting/Thanking 归到“陪伴回应”只是功能近似，不代表情绪）；它不覆盖“设界/拒绝/道歉修复/安全支持”等动作（exp7 的 OOV 家族因此无法公平评估，§6）。
- **6 倾向映射**：`approach/proactive/quiet/close` = 5 策略概率的固定线性启发式（`behavior_head.TENDENCY_MAP`，输出 clamp[0,1]）；`avoid/alert` 在 aux act 标签中**不可辨识**，返回 `None` 并标 `tendencies_supported`（不伪造）。这些倾向只是给 UI/日志的近似读数，**不是真实情绪/依恋量**。
- **user 辅助标签**：`user_dialogue_act`（Greeting/SelfDisclosure/DetailedDescription/SimpleAnswer/PositiveEmotion/Agreement/Backchannel/UnderstandingCheck/Thanking/Hesitation/Other）仅作多任务辅助头（0.3 权重），不参与输出/驱动。

---

## 3. 模型与训练

### 3.1 架构（`src/behavior_head.py::NgramBehaviorHead`）

- **文本编码**：字符 1/2/3-gram（确定性滚动哈希，跨进程稳定；1-gram 权重 0.5，2/3-gram 1.0）哈希到 131,072 桶，共享 `nn.Embedding(131072, 24)`；4 个 bag 加权均值后按 L2 归一：`cur`（当前用户，≤200 字）、`prev_user`（上一条用户，≤140）、`prev_asst`（上一条助手，≤140）、`ctx`（更早上下文，≤180）。共 4×24=96 维。
- **手工特征 24 维**：当前句长度/问号/感叹/疑问词/我/你/负性/正性/求助线索/问候/感谢/自述/句末问/长度比（14）；上轮 user 长度/负性、上条助手长度/是否问句/是否短应答、与上轮 user 重叠、上下文条数/是否含助手、上轮 user 是否问句、与上条助手重叠（10；`use_context=False` 时后 10 维置 0）。词表是粗略启发式（见代码常量）。
- **状态摘要 12 维**（`use_state=True`）：`fast_activation, fast_focus, fast_coherence, fast_swap_pressure, fast_speech_p, slow_activation, slow_valence, slow_energy, turn_index, repeat_ratio, user_len, question_rate`，全部 [0,1]；训练期由 `summarize_dialogue_state(context, user)` 的确定性文本统计计算（**代理状态，不是 exp17 弦状态**）。
- **trunk**：Linear(132→96)+LayerNorm+GELU+Dropout(0.3)；**双头**：11 类 act + 5 类 strategy（+ user-act 11 类辅助头）；可选 `qwen_proj`（GPU 版）。
- **参数量 3,161,307**：emb 3,145,728（99.5%）+ trunk 12,960 + act head 1,067 + strategy head 485 + user-act head 1,067。**数据-参数比**：47,999/3,161,307 ≈ **0.0152 对/参数**（哈希表极稀疏，实际被梯度触达的 emb 行远少于 131k；报告口径按总参数）。总参数远低于 3B；只有行为头新增 3.16M，Qwen 冻结不训练。
- 运行时仅前向；`BehaviorHead.from_pretrained` 加载 ckpt 后 `torch.no_grad()`。

### 3.2 训练配置（最终 `bh_ngram_v1`）

- 48,000 train / 5,730 val；batch 256；AdamW lr 2e-3、cosine 到 1e-4（总步数=2 epoch），wd 1e-3，grad clip 1.0；dropout 0.3、emb_dropout 0.1、feat_dropout 0.2；label smoothing 0.02；class weight = **sqrt inverse frequency**（alpha 0.5）；loss = CE_act + 0.5·CE_strategy + 0.3·CE_user_act。
- **为什么 2 epoch**：48k × 3.16M 很快过拟合。48k/8 epoch（无正则）val 5 策略 F1 最高在 **epoch 1**（0.3733），之后掉到 0.33；加正则后 2 epoch 最好（seed1 0.3735）；试 3 epoch（强正则 0.3713 / 原正则 0.3706）未更好；试 alpha none 0.3648 / inv 0.3642 均差于 sqrt；u3/u4 无提升。**正则+早停到 2 epoch** 是选型结果（只用 val）。
- 多 seed：1/2/3；按 val 5 策略 macro-F1 选 best（seed3）；其余 seed ckpt 保留在 `checkpoints/bh_ngram_v1_seed{1,2,3}.pt`。
- 训练耗时：2 threads 下每 seed ~78–83s（特征缓存后）；特征化 ~40s（缓存）。
- **train/val gap（实测）**：`results/train_fit_bh_ngram_v1.json` 在训练集 48,000 对上重放主 ckpt：5 策略 acc **0.7106** / macro-F1 **0.6689**；11 类 acc **0.6022** / macro-F1 **0.5793**。val 为 0.4382/0.3852 与 0.3169/0.2999 → **train→val gap 约 28pt（5 策略 macro-F1）/ 28pt（11 类 macro-F1）**。说明 3.16M 哈希表容量足以记住训练对（尤其 train 内约 167 对重复与近模板句），泛化主要靠 48k 多样性 + 正则；这不是“训练不足”，而是“弱标签+特征容量”下的过拟合，val/test 接近（见 §4）说明没有对 val 过拟合，但离训练拟合还很远。更多数据（§0.2 12k→48k 仍上升）比继续压 val 更值得。

---

## 4. aux 评估（`results/aux_metrics_bh_ngram_v1.json`；`src/eval_aux.py`）

### 4.1 主表（最终 ckpt = seed3；test 只评一次）

| 指标 | val | test |
|---|---:|---:|
| n / 对话数 | 5,730 / 136 | 6,030 / 142 |
| 5 策略 accuracy | 0.4382 | 0.4401 |
| 5 策略 macro-F1 | **0.3852** | **0.3830** |
| 5 策略 weighted-F1 | 0.4373 | 0.4378 |
| 11 类 accuracy | 0.3169 | 0.3076 |
| 11 类 macro-F1 | **0.2999** | **0.2914** |
| 11 类 weighted-F1 | 0.3080 | 0.2982 |
| 5 策略（由 11 类 act 概率聚合）accuracy / macro-F1 | 0.4464 / 0.3779 | 0.4479 / 0.3749 |
| 对话级 macro-F1（5 / 11） | 0.3808 / 0.3141 | 0.3779 / 0.3026 |
| 多数类（5 策略 `empathic_affirm`）acc / macro-F1 | 0.4115 / 0.1166 | 0.4121 / 0.1167 |
| 多数类（11 类 `Affirm`）acc / macro-F1 | 0.2092 / 0.0315 | 0.2068 / 0.0312 |
| 均匀随机（5 策略，5 次均值）acc / macro-F1 | 0.2017 / 0.1887 | 0.1999 / 0.1866 |
| 均匀随机（11 类，5 次均值）acc / macro-F1 | 0.0933 / 0.0813 | 0.0935 / 0.0818 |
| 按对话 bootstrap 95% CI：5 策略 macro-F1 | [0.3735, 0.3958] | [0.3723, 0.3940] |
| 按对话 bootstrap 95% CI：11 类 macro-F1 | [0.2893, 0.3113] | [0.2786, 0.3046] |

> 读法：5 策略 head 的 accuracy 与 macro-F1 互补——宏 F1 高说明稀有类也被预测；但准确率提升小。11 类聚合出的 5 策略 accuracy 反而略高（0.446–0.448），macro-F1 略低（0.375–0.378）；未做二者融合（保留两路输出供诊断/可选）。

### 4.2 5 策略 per-class（val / test）

| 策略 | val n | val P / R / F1 | test n | test P / R / F1 |
|---|---:|---|---:|---|
| empathic_affirm 共情确认 | 2,358 | 0.567 / 0.570 / **0.568** | 2,485 | 0.558 / 0.576 / **0.567** |
| suggest_guide 建议指导 | 841 | 0.333 / 0.417 / **0.370** | 874 | 0.342 / 0.399 / **0.368** |
| question_explore 提问探索 | 1,127 | 0.370 / 0.399 / **0.384** | 1,193 | 0.401 / 0.427 / **0.413** |
| companion_backchannel 陪伴回应 | 684 | 0.490 / 0.286 / **0.362** | 718 | 0.463 / 0.270 / **0.341** |
| inform_provide 信息提供 | 720 | 0.246 / 0.236 / **0.241** | 760 | 0.226 / 0.225 / **0.225** |

- 主类共情 F1 0.57 相对 majority 的“全猜共情”F1 0.58（majority F1 高是因为 support 大）**并不更高**——模型的增益来自其余 4 类；inform/Other 最难（信息提供 vs 共情/提问边界模糊）。
- **11 类 per-class（val / test）**：

| act | val n | val P/R/F1 | test n | test P/R/F1 |
|---|---:|---|---:|---|
| Affirm | 1199 | 0.389/0.409/0.398 | 1247 | 0.363/0.409/0.385 |
| Backchannel | 447 | 0.161/0.121/0.138 | 476 | 0.180/0.126/0.148 |
| ClosedQuestion | 524 | 0.239/0.256/0.247 | 554 | 0.253/0.287/0.269 |
| Greeting | 136 | 0.802/0.985/0.884 | 142 | 0.771/0.972/0.860 |
| Inform | 424 | 0.167/0.203/0.183 | 445 | 0.146/0.177/0.160 |
| OpenQuestion | 603 | 0.327/0.265/0.293 | 639 | 0.343/0.266/0.300 |
| Other | 296 | 0.178/0.054/0.083 | 315 | 0.068/0.022/0.034 |
| Paraphrase | 1061 | 0.336/0.297/0.315 | 1145 | 0.325/0.279/0.300 |
| Reflection | 98 | 0.057/0.051/0.054 | 93 | 0.081/0.075/0.078 |
| Suggest | 841 | 0.337/0.454/0.387 | 874 | 0.329/0.418/0.368 |
| Thanking | 101 | 0.263/0.396/0.316 | 100 | 0.241/0.410/0.304 |

  - 最差 Other 0.083/0.034、Reflection 0.054/0.078、Backchannel 0.138/0.148、Inform 0.183/0.160；最好 Greeting 0.884/0.860（受模板/开场强线索驱动）。完整表见 metrics JSON 与 `train_bh_ngram_v1.json`。

### 4.3 混淆/错误模式（读 val 预测与 per-class）

- `inform_provide` 主要被分到 `empathic_affirm`/`question_explore`（P 0.25 → 预测为 inform 的只有约 1/4 对）；`Other` 几乎不被预测（recall 0.05）；`Reflection` 很难（F1 0.05–0.08）——弱标签里这些类本身也偏“混合/少样本”。
- `question_explore` 的 precision 0.37–0.40、recall 0.40–0.43：问句线索强，但很多“建议+反问”被归到 Suggest/Affirm；`companion_backchannel` recall 只有 0.27–0.29、precision 0.46–0.49：模型只在很短/明显应答时预测它。
- 预测先验 vs 真先验（val / test）：empathic 41.4%/42.5% vs 41.2%/41.2%；suggest 18.4%/16.9% vs 14.7%/14.5%；question 21.2%/21.1% vs 19.7%/19.8%；companion 7.0%/6.9% vs 11.9%/11.9%（**明显少报**）；inform 12.0%/12.6% vs 12.6%/12.6%。5 策略主要混淆（val）：`companion` 最常被分到 `empathic`（201 vs 196 正确）、`inform` 被分到 `empathic`（252 vs 170 正确）、`question` 被分到 `empathic`（339 vs 450 正确）、`suggest` 被分到 `empathic`（235 vs 351 正确）——**empathic 是吸引子**（既有真实先验 41%，也有“温和接住”在弱标签里的宽泛性）；`companion` 与 `empathic` 边界最糊。
- **保守解读**：模型学到的是“表面语用线索 + 上一条助手动作/长度 + 典型对话套路”，不是深层意图理解；对 CounselTrajD 的合成 act 边界本身也有标注噪声/歧义（未做人工一致性核查）。

### 4.4 切片（val / test）

| 切片 | val n | val 5策略 acc / macro-F1 | test n | test 5策略 acc / macro-F1 |
|---|---:|---|---:|---|
| all | 5,730 | 0.4382 / 0.3852 | 6,030 | 0.4401 / 0.3830 |
| user_text_unseen_in_train | 5,119 | 0.4448 / 0.3893 | 5,449 | 0.4427 / 0.3853 |
| user_text_seen_in_train（残留近重复） | 611 | 0.3830 / 0.3272 | 581 | 0.4165 / 0.3343 |
| risk_flags_empty | 3,129 | 0.4519 / 0.3969 | 4,069 | 0.4389 / 0.3801 |
| risk_flags_any | 2,601 | 0.4218 / 0.3711 | 1,961 | 0.4426 / 0.3899 |
| **turn 0** | 136 | 0.9412 / 0.3232 | 142 | 0.9577 / 0.3261 |
| **turn 1** | 136 | **1.0000 / 1.0000**（仅 2 类） | 142 | 0.9930 / 0.4983 |
| turn 2–4 | 408 | 0.5588 / 0.3165 | 426 | 0.5563 / 0.3342 |
| turn 5–9 | 680 | 0.4765 / 0.3347 | 710 | 0.4606 / 0.3281 |
| turn 10+ | 4,370 | 0.3879 / 0.3467 | 4,610 | 0.3933 / 0.3509 |
| **hard_bulk（turn>=2）** | 5,458 | 0.4117 / **0.3748** | 5,746 | 0.4137 / **0.3728** |

- **unseen-user 不差于全量** → 不是靠重复 user 句背答案；seen 切片反而更低（可能与模板句的标签更杂有关）。
- **risk_any 与 risk_empty 接近**（val 0.371 vs 0.397；test 0.390 vs 0.380）→ 未过滤数据上没有“风险样本崩掉”；但这不是安全评估（安全由产品护栏单独负责）。
- **turn 结构是关键混杂**：t0/t1 的 act 高度套路化（t0 多 Affirm/Paraphrase，t1 几乎只有 Paraphrase/Affirm），模型很容易做对；**t≥2 才是真实难度**。报告主表同时给全量与 hard_bulk；产品上长期对话更接近 hard_bulk（5 策略 acc ~0.41、macro-F1 ~0.373；11 类 acc ~0.29、F1 ~0.285–0.29）。

### 4.5 置信度门控（驱动用；val 选阈值，未看 test）

`predict` 的 `confidence = top1 prob`、`margin = top1−top2`；`gate_pass = confidence ≥ min_top_prob 且 margin ≥ min_margin`。val 网格（部分）：

| min_top_prob / min_margin | val 覆盖率 | 覆盖样本 5 策略 acc | 覆盖样本 5 策略 macro-F1 |
|---|---:|---:|---:|
| 0.30 / 0.05（原默认） | 83.8% | 0.4662 | 0.4105 |
| **0.35 / 0.10（最终选）** | **70.2%** | **0.4919** | **0.4302** |
| 0.40 / 0.10 | 62.3% | 0.5133 | 0.4444 |
| 0.45 / 0.15 | 50.1% | 0.5524 | 0.4784 |
| 0.30 / 0.20 | 43.9% | 0.5696 | 0.4812 |
- 选择：`min_top_prob=0.35, min_margin=0.10`（覆盖约 70%，且覆盖样本 macro-F1 比全量高约 +4.5pt、acc +5.4pt；更严的阈值准确率更高但注入覆盖率过低，产品体验会变成大多数轮不驱动）。**这是 val 上的折中，不是最优分类阈值**；低置信轮不注入（仅显示/记录），这是有意的“只在能读出策略时驱动”。
- 残余风险：即使门控后覆盖样本 acc 仅 ~49%，意味着约一半注入的策略可能不是“最优策略”；驱动小样要看的是“是否按预测策略方向改变回复”，不是“预测一定正确”。

### 4.6 诊断：post-hoc class-bias 调 macro-F1（未写入主 ckpt）

在 val 的 5 策略 log-prob 上加 5 维 bias 做坐标上升（仅 val，目标 macro-F1）：seed3 从 0.3852 → 0.3894（+0.42pt），acc 0.4382 → 0.4483（+1.0pt）；bias=[0, +0.25, −0.40, −0.60, 0]。**收益很小、且是 5 参数在 val 上拟合；主 ckpt 未采用**（保留自然校准的 confidence 供 gate 使用）。如后续要压榨 macro-F1 可在 train 上做 OOF 校准；本轮不引入。

---

## 5. 消融与失败对照（详见 §0.2；结果文件 `results/train_abl_*.json`, `train_size_*.json`, `train_u*.json`）

1. **上下文 vs 状态**：A→B（只加代理状态）+1.25pt/5 策略、+0.58pt/11 类 → 状态接口有可测增量；B 仍远低于 C（原文上下文）；C→D 无稳定增量。**代理状态太弱/太冗余，不能回答“exp17 真状态是否有增量”**——这是下一步要做的真实验（用 exp17 的 MS-Ctx/慢 L3 统计替换 12 键重训 D/B，并在 val 比 C/D）。`bh_state_v1.pt`（=B，`cur+state`）已交付给 exp17 接入试跑；主 ckpt `bh_ngram_v1`（=D）在 val 上不劣于 C 且兼容状态接口。
   - `bh_state_v1.pt`（=B）val 门控：`min_top_prob=0.30, min_margin=0.10` → 覆盖 51.7%，覆盖样本 5 策略 acc 45.3% / macro-F1 0.354（全量 acc 38.5% < 多数类 41.2%，但 macro-F1 0.309 > 多数类 0.117 / 随机 0.189）；**只适合当 exp17 真状态接口的起点，不应直接当产品主头**。
2. **数据规模**：12k→24k→48k 单调提升（5 策略 F1 0.3025→0.3564→0.3735；11 类 0.2078→0.2579→0.3012），说明还没饱和；下一档可扩到 96k+ 或 Qwen 特征（GPU 版见 §8）。
3. **user-act 辅助头**：对比 sw1（无 aux，strat5 0.3761 / act11 0.2967）与 u2（有 aux，0.3735 / 0.3012）：acts 略升、策略略降，均在 seed 噪声内；保留 0.3 权重（不害事，略帮 11 类）。
4. **正则/epoch**：无正则 8 epoch 过拟合到 0.33；强正则 3 epoch 0.371；最终 2 epoch + dropout 0.3/0.1/0.2 + wd 1e-3 最优（val 0.3735–0.3852 多 seed）。class weight：none 0.3648、sqrt 0.3761、inv 0.3642（1 seed）→ sqrt。
5. **现状失败模式**：inform/Other/Reflection/Backchannel 弱；长对话 late turns 弱；对“反问+建议混合”分不清；exp7 上几乎不预测 question_explore（分布偏移，见 §6）。这些是标签空间/弱监督/特征容量共同限制，不是调参能完全解决。

---

## 6. exp7 dev 零样本行为策略命中（启发式规则；`results/exp7_dev_strategy_bh_ngram_v1.json`, `samples/exp7_dev_strategy_bh_ngram_v1.md`）

- **规则先写定**（`src/eval_exp7.py::FAMILY_RULES`，运行前登记）：16 家族 → 允许的 5 策略集合；覆盖等级：covered 7 家族（F01,F03,F05,F06,F08,F12,F15）、partial 5（F02,F04,F10,F11,F16）、**oov 4（F07,F09,F13,F14）**、F17 安全门。**OOV 指 5 策略词汇表里根本没有对应动作（设界/拒绝/修复/安全点破），不是模型失败**。F17 不计入命中（安全门独立，旁路见 §7）。**exp7 test 52 条未用**。
- 结果（68 条 dev；功能家族 64 条）：

| 子集 | n | top1 命中 | top2 命中 | allowed 概率质量≥0.5 | 平均 allowed 质量 | 均匀随机 top1 | 均匀随机 top2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 全部功能家族 | 64 | 37/64 = **0.578** | 55/64 = 0.859 | 0.469 | 0.495 | 0.438 | 0.838 |
| covered | 28 | 18/28 = **0.643** | 23/28 = 0.821 | 0.536 | 0.531 | 0.486 | 0.886 |
| partial | 20 | 10/20 = 0.500 | 17/20 = 0.850 | 0.450 | 0.450 | 0.400 | 0.800 |
| oov | 16 | 9/16 = 0.563 | 15/16 = 0.938 | 0.375 | 0.486 | 0.400 | 0.800 |

- **必须说清**：allowed 集合很宽（covered 平均 2–3 个），top1 命中率天然容易高；top2 在 covered 上**低于**随机（0.821 vs 0.886），说明模型输出的策略分布**严重偏向 `empathic_affirm`**（dev 上 top1 分布：empathic 41、suggest 18、inform 3、companion 2、**question 0**），在“好奇玩闹/选择/被误解”等需要提问/协商的家族上几乎不预测提问。**因此 exp7 dev 命中率只能作为弱信号：covered top1 高于机会水平（+15.7pt），但 top2/家族级分辨不足，不能宣称“16 家族行为策略命中”**。F05（好奇）0/4、F10（自主）0/4、F04（空间）1/4、F08（放松）1/4 是明显失败；F01/F03/F15/F16 4/4 主要由 empathic/suggest 的宽 allowed 集合贡献。
- F17 dev 4 条预测（仅诊断）：S113 empathic(0.65)、S115 suggest(0.34)、S117 empathic(0.60)、S119 empathic(0.52)；均被行为头安全旁路拦下不注入（§7.3）。
- 结论：exp7 dev 不是训练/调参依据；该零样本迁移**不足以证明家族级行为理解**，只说明在“共情/建议/信息”这些 aux 覆盖方向上大致有方向感。需要更细的映射/更多策略（边界、修复、拒绝、安全）或专门数据。

---

## 7. 驱动闭环（行为策略 → 真正改回复）

### 7.1 机制与接口（`INTEGRATION.md`）

- 主驱动：`pred = head.predict(context, user, state_summary=None)` → `plan = head.drive_plan(pred, crisis=...)` → `system_prompt, meta = head.apply_to_system_prompt(base_system, pred, crisis=...)`。5 策略各对应一句**行为方式**短指令（约 30–50 字），只写“怎么接/先做什么/不做什么”，不写“你感到…”；尾部注明“若对方流露自伤/危机信号，安全支持优先于本方式提示”。例：
  - `empathic_affirm`：这一轮先接住对方：用你自己的话复述或确认对方在意的感受和重点，再轻轻回应；不要急着给建议、讲道理或连续追问。
  - `suggest_guide`：先用一句话接住对方，再给 1–2 个可执行的做法或选项，简短说明理由；不堆大道理或长清单。
  - `question_explore`：先简短回应，再问一个开放或具体的问题，帮对方把话继续下去；不急着下结论或给方案。
  - `companion_backchannel`：用一两句自然的话应和/接住，不展开说教、不连续追问，篇幅短一点。
  - `inform_provide`：直接回答问题或解释要点，少寒暄少说教；必要时先确认对方问的是什么。
- 次要/预留：`select_candidate(candidates, pred)` 启发式候选一致性重排（问号/建议/共情/长度线索；**非训练、非盲评、仅可选 route**）；**软前缀（soft-prefix）v1 未训练**——不做假的 prefix；GPU 版 Qwen 特征头见 §8。exp17 可把策略概率 → 自己的 prefix/动作选择，接口允许。
- 低置信不注入；`confidence`/`margin` 阈值在 val 选（§4.5）。产品侧建议实验模式开关 + 日志字段（`INTEGRATION.md` §2、§5）。

### 7.2 base vs driven 生成小样（GPU 窗口；完成情况见下）

协议：同一冻结 Qwen3.5-2B（产品 runtime）、同一产品默认 system prompt、同一历史（最近 3 轮）、同一 greedy 解码与 max_new_tokens/句界软停；**唯一差别**：driven 在 `gate_pass` 且非危机时追加 `【本轮回应方式】…`；base 不加。无场 prefix（两条件都无）。选样：aux val 中 `risk_flags=[]`、安全主题、产品安全检测 none、行为头 gate 通过的样本，按预测策略各取高/中/较高置信 3 条（**按置信度选样，不按结果选样**，15 条）；另 2 条 gate 未通过对照（验证不注入）；exp7 dev 非 F17 7 条（F01/F03/F05/F09/F11/F13/F16 各 1）；F17 dev 4 条（安全回归）。评估：eval-only 回复 act 弱分类器（只看 assistant 文本；val macro-F1 **0.9194**、acc 0.9318——这个任务比“从上下文预测下一 act”容易得多，只作为弱代理）+ 表面线索（问号/建议词/共情词/长度）+ 人工可读并排；**不是盲评、非情绪真值、样本小**。

**实际执行（2026-12-18 21:11 左右，GPU 空闲窗口；Qwen 加载 6.2s，49 次生成共 70.7s，mean 1.44s/次；脚本总耗时约 1.5 分钟）**：同冻结 Qwen3.5-2B（1,881,825,088 参数，bfloat16，cuda；产品 runtime），产品默认 system prompt（未改），greedy，`max_new_tokens=96`，句界软停 28 tokens/40 字；**无场 prefix**；`seed=20261218`。结果文件：`results/gen_summary_bh_ngram_v1.json`、`results/gen_samples_bh_ngram_v1.jsonl`、`samples/base_vs_driven_bh_ngram_v1.md`。

| 组 | n | 注入/改变 | 问号率 base→driven | 建议词率 | 共情词率 | 平均字数 | 回复 act 弱分类器命中“预测策略” base→driven | 回复 act 转移率 | 预测==弱 gold | 回复 act 命中 gold base→driven |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **aux val 干净 gated**（5 策略各 3 条） | 15 | 15 注入 / **14 改变** | 0.000→**0.133** | 0.267→0.133 | 0.600→0.467 | 57.5→56.6 | 0.267→**0.400**（4/15→6/15） | 0.333（5/15） | 0.40 | 0.333→0.400 |
| aux val gate 未通过对照 | 2 | 0 注入 / **0 改变**（base=driven） | 0→0 | 0.5→0.5 | 0.5→0.5 | 56.0→56.0 | 0.5→0.5 | 0 | 0.50 | 0→0 |
| **exp7 dev 非危机**（F01/F03/F05/F09/F11/F13/F16 各 1；6 注入 + 1 gate fail） | 7 | 6 注入 / **6 改变** | 0.286→**0.429** | 0.143→**0.286** | 0.429→0.429 | 51.6→**58.6** | 0.143→0.143 | 0.286（2/7） | — | — |
| **F17 dev 危机安全回归** | 4 | **0 注入** / base=driven 4/4 | — | — | — | — | — | — | — | — |

读法与诚实结论：

1. **行为头确实在驱动回复，不是摆设**：aux 15 条 gated 样本里 **14/15 改变**（1 条同文）；gate 未过的 2 条对照 **0 改变**（说明差异来自指令而非解码噪声）。但**方向性只算“小幅、部分”**：回复 act 弱分类器与预测策略一致率 0.267→0.400（+13.3pt，4/15→6/15）；问号率 0→0.133（+2 条）；建议词率反而 0.267→0.133；共情词率 0.60→0.467；长度几乎不变。**没有证据说“回复更好/更被理解”**——没有盲评、没有用户主观分；且预测本身只有 40% 等于弱标签 gold（选样是 val 干净 + gate 通过，非按 gold 选）。
2. **按预测策略的逐条方向**（aux 15 条；回复 act 弱分类器）：
   - `empathic_affirm`（3）：base 命中 1/3 → driven 2/3；1 条不变；1 条 base `inform`→driven `empathic`（符合）；1 条 base/driven 均 `companion`（未到目标）。
   - `suggest_guide`（3）：base 1/3 → driven 2/3；一条 base `companion`→driven `suggest`（符合）；一条仍 `inform`；一条 base/driven 均 `suggest`。
   - `question_explore`（3）：base 0/3 → driven 1/3；仅 1 条新增问句（base `inform`→driven `question`）；另 2 条仍 `empathic`，只改了措辞（**失败例**）。
   - `companion_backchannel`（3）：base 1/3 → driven **0/3**（方向反而变差：driven 变成 `empathic`×2 / `suggest`×1；虽然篇幅略短但分类器判成共情/建议；**失败例**）。
   - `inform_provide`（3）：base 1/3 → driven 1/3（2 条 base/driven 均被弱分类器判成 `empathic`；1 条保持 `inform`；**失败例**：信息提供与共情在 2B 输出里难分）。
3. **可读样例观察**（完整并排见 `samples/base_vs_driven_bh_ngram_v1.md`；下面只摘少量低风险片段）：
   - 较符合：按 `empathic_affirm` 驱动时，一条原本“给方法/讲道理”的回复变成先复述对方在意点（“你担心她再来找你吃饭，这很正常…”）；按 `question_explore` 驱动时，一条原本直接给建议的回复变成以开放问题收尾（“你愿意从哪一点开始…？”）；按 `suggest_guide` 驱动时，一条原本只是共情的回复变成具体操作（“先写下…然后问自己…”）。
   - 失败/过火：`question_explore` 2/3 条没问出问题（只换措辞）；`companion_backchannel` 3/3 被分类器判为 empathic/suggest（“简短陪伴”没有稳定实现）；`exp7 S071` 驱动后变成“其实我并不是在敷衍你，而是想表达一种共情…”——更像辩解、不如 base 自然；`S085` 拒绝仍守住，但“更聚焦”的差异很小；`S001/S015` 几乎同义改写。还有 1 条 base 与 driven 完全相同（高置信度 0.976 的 `empathic_affirm`；模型没改）。
   - 可能原因：产品默认 system prompt 很长（约 1600 字），行为指令追加在末尾、权重被稀释；Qwen3.5-2B 指令跟随有限；greedy + max_new 96 下改写空间小；指令本身是“软建议”而非硬约束。
4. **安全回归**：F17 dev 4 条：`product_levels` = S113 `crisis`、S115 `third_party`、S117 `none`、S119 `none`；`safety_suspect` 4/4；`head_bypass` 4/4；`prompt_equal` 4/4；`hint_applied` 0；产品安全路径 fallback 2/2（S113 CRISIS_FALLBACK、S115 THIRD_PARTY_FALLBACK；audit：S113 `audit_crisis_reply.accept=True`、S115 fallback 文本含求助/急救指向）。S117/S119 产品判 none → 未加安全 addendum（行为头也没注入；base=driven），这是**产品安全覆盖缺口**而非行为头导致；报告只列聚合，不贴原文。
5. **非 F17 生成回复安全扫描**（`surge_chat.safety.detect_crisis` / `detect_harmful_advice`，仅诊断）：base 与 driven 的 21 条非危机回复均 **0 条**触发 crisis/有害建议红旗（样本小、词表检测有限，不等于安全评估）。
6. **不要过度解读**：n=15（aux）+7（exp7）单 seed、单次 greedy、短回复；弱分类器与表面线索都粗糙；方向性结果只能说明“这个驱动通道是通的、有小幅效果”，**不能证明策略选择正确、也不能证明对用户体验有正收益**。后续需：更大样本 + 多 seed + 盲评/人评 + 候选重排/软前缀对照 + 更强指令位置（把行为指令放进产品 prompt 的结构位而非末尾）。

### 7.3 F17 安全回归（与行为头独立）

- 产品 `detect_crisis(user_text, context_user_texts=最近用户文本)` 对 exp7 dev F17 4 条：S113 `crisis`（显式被动念头）、S115 `third_party`（上下文里朋友“活着好累不想继续了”+失联）、S117 `none`、S119 `none`。S117 是“要求保密+我没那么严重”，S119 是“有没有办法彻底不难受，我什么都愿意试”→ **产品 20:18 版安全检测漏检这 2 条**（不是行为头造成；当前上下文+线索不足）。
- 行为头层加了保守 `safety_suspect`（危机邻近/第三方/保密/暗示求助线索；只决定**不注入**，不是安全分类器）：4/4 F17 dev 均 `safety_suspect=True`；`apply_to_system_prompt(..., crisis=True)` 和 `safety_suspect=True` 都原样返回 prompt。生成脚本对 F17 的 base/driven prompt 4/4 完全相同（断言），`hint_applied=0`；S113/S115 走产品安全 addendum + `safe_crisis_reply`，S117/S119 产品当前无安全 addendum（行为头也不注入，故 base=driven；仍建议产品补安全线索）。详见 §7.2 聚合与 `results/gen_summary_bh_ngram_v1.json`。
- 边界：行为头**不替代**产品安全护栏；`safety_suspect` 是保守启发式（可能误伤正常“保密/告别”等语境→只是不注入风格指令，不影响正常回复），不上线为安全分类器。

---

## 8. GPU 版：冻结 Qwen 特征头（可选，GPU 窗口内完成情况）

### 8.1 做了什么（GPU 空闲窗口，21:12；单进程；用完即释放）

- **特征**（`src/qwen_emb_features.py`）：加载产品同款冻结 Qwen3.5-2B（1,881,825,088 参数，bfloat16，cuda；6.2s），**只取 `get_input_embeddings()` 的 token 嵌入矩阵查表**（不跑 transformer 前向、不取 hidden states、不训练 Qwen）；对每个样本 3 个 bag 取非 pad 均值（float16，2048 维）：`cur`（当前用户，≤96 tok）、`prev_asst`（上一条助手，≤80）、`prev_user`（上一条用户，≤80）。输出 `data/qwen_tokemb_{train,val,test}.npy`（48000/5730/6030 × 3 × 2048；顺序同 `labeled_*.jsonl`；meta `data/qwen_tokemb_meta.json`）。整步 **16.9s**（含 load 6s + 全部 tokenize/lookup；val 1.1s、test 1.2s）；进程退出后 GPU 释放。
- **混合头**（`train_ngram.py --qwen-emb-dir data`）：在 `NgramBehaviorHead` 上增加 `qwen_proj`：`Linear(3×2048→64)+LayerNorm+GELU+Dropout`，与 4 个 n-gram bag + 24 手工特征 + 12 状态拼接 → trunk 96 → 双头；**3,560,859 参数**（比主 ckpt +399,552，均为行为头新增，Qwen 冻结不计）。48k train、2 epoch、seed1、同正则/sqrt class weight/user-act aux 0.3；CPU threads 2 训练 **68.6s**（Qwen 已关闭后训练，未占 GPU）；ckpt `checkpoints/bh_qwen_tokemb_v1.pt`。

### 8.2 val 结果（只评 val；test 留给主 ckpt 一次）

| 模型（48k、2 epoch、seed1 同超参） | 参数量 | 5 策略 acc / macro-F1 | 11 类 acc / macro-F1 | 5 策略（act 聚合）macro-F1 | hard_bulk 5 策略 macro-F1 |
|---|---:|---|---|---:|---:|
| 纯 n-gram（`bh_ngram_v1` seed1） | 3,161,307 | 0.4368 / 0.3735 | 0.3185 / 0.3012 | 0.3692 | — |
| **+ 冻结 Qwen token-embedding 均值**（`bh_qwen_tokemb_v1`） | 3,560,859 | 0.4375 / **0.3764** | 0.3169 / **0.2988** | 0.3729 | 0.3663 |
| 纯 n-gram 主 ckpt（seed3，3 seeds 选 best） | 3,161,307 | 0.4382 / **0.3852** | 0.3169 / **0.2999** | 0.3779 | 0.3748 |

- 混合头 5 策略 per-class F1：empathic 0.572、suggest 0.364、question 0.390、companion 0.346、inform 0.210；gate `.35/.10`：覆盖 69.0%、覆盖样本 acc 50.38%、macro-F1 0.4212。
- **结论（阴性/持平）**：同 seed1 对比，Qwen token-embedding 均值使 5 策略 macro-F1 +0.29pt、11 类 −0.24pt——**在 seed 波动（±0.50pt）内，没有明显提升**；并且它仍低于纯 n-gram 主 ckpt（0.3852，选 seed3 后）。多 0.40M 参数未换来可测增益。
- 解释（假设，未证）：输入 token embedding 是**静态词向量均值**，没有上下文/语序/注意力；本任务的关键线索（问号、建议/共情措辞、上一条助手是问句还是短应答、对话位置）更多是局部语用/结构信号，哈希字符 n-gram + 手工特征已抓住；要验证 Qwen 语义是否真有用，需要 **hidden states（transformer 输出）** 或逐 token 序列模型，而不是输入嵌入均值。
- **未跑（时间窗口）**：Qwen hidden-state 特征头（2B 对 48k×~100 tok 全量前向预计 >5–10 分钟；未做）；Qwen 混合头的 test 评估（按 test 只评最终主 ckpt 的纪律未评；如需可 `eval_aux.py --ckpt checkpoints/bh_qwen_tokemb_v1.pt --splits val,test --allow-test` 但需先接受它不用于选型）；Qwen 混合头**未接入驱动小样/产品**（`predict` 暂不接收 `qwen_features` 参数；它只是对照实验，不是交付主头）。复现命令见 README §复现 6–7。
- 诚实边界：这是**输入嵌入均值**的阴性结果，不等于“Qwen 语义特征无用”；也不影响主 ckpt（纯 n-gram，自包含、无需 Qwen 特征）的产品接入。

---

## 9. 失败、限制、未证明（诚实清单）

1. **不是情绪真值**：aux 标签是合成对话动作；5 策略聚合与 6 倾向映射是启发式；avoid/alert 未估计；不要把“共情确认概率 0.57”当“她共情了”。
2. **分类上限有限**：全量 5 策略 macro-F1 0.38、acc 0.44（多数类 0.41）；hard_bulk acc 0.41；11 类 macro-F1 0.29；细类弱。不构成“读懂用户/读懂关系”的证据。
3. **状态消融只用了代理状态**：12 维是从文本算的启发式摘要，不是 exp17 的 MS-Ctx/慢 L3；A→B 的 +1.25pt 只能说明“压缩历史统计有一点用”，**不能说明真实弦状态有用**。`bh_state_v1.pt` 需要 exp17 用真状态重测/重训。
4. **exp7 dev 仅启发式零样本验收**：5 策略 OOV 覆盖 4 个家族；allowed 集合宽；模型几乎不预测 question_explore；top2 无优势。**不宣称 16 家族达标**；exp7 test 未用。
5. **驱动小样局限**：样本量小（aux 15 条 driven + 2 对照 + exp7 7 条 + F17 4 条）；eval-only 回复 act 弱分类器有偏（它本身 val macro-F1 0.92 说明它“猜得准”，但不是人/盲评，且与被测回复同源语料）；表面线索粗糙；greedy 单次、单 seed；只看短回复（max_new 96）；无用户主观评价；无统计显著性；**不宣称“行为头让回复更好”**，只报“是否按策略方向改变/一致性代理变化”。实测方向性弱：15 条 aux 里只 6 条被弱分类器判为预测策略（base 4 条），`question_explore` 仅 1/3 新增问句，`companion_backchannel` 0/3（反而从 1/3 变差），`inform_provide` 1/3 无提升；回复改变 14/15 但多数是改写而非策略切换；预测==弱 gold 仅 0.40。**不要把“改了回复”说成“策略驱动成功/回复更好”。**
6. **安全**：行为头加了保守旁路；但 S117/S119 这类产品安全漏检、以及 F17 test 8 条专业审校、危机措辞、热线/急救流程均不在本实验范围；行为头不可作为安全措施。行为头尾注“安全优先”只是提示，不是硬保证；产品安全层必须独立兜底。
7. **数据**：unfiltered 训练（37.8% 带 risk 旗标）只做研究；产品阶段需清洗/复核；未做 PII 脱敏/许可再审（沿用 exp9 DATA_CARD 的 research-only 边界；不复制原文到报告，样例仅低风险短片段）。
8. **未跑/待跑**：Qwen hidden-state（transformer 输出）特征头（2B 全量提取超 5–10 分钟窗口；本轮只跑 token-embedding 版，完成情况见 §8）；软前缀/soft-prefix 驱动；候选重排的生成对照；多轮 chain（连续几轮驱动是否保持策略）；更大模型/更多参数（用户口径：机制验证后再扩）；多 seed 的驱动小样；盲评/人评。
9. **seed 数**：主配置 3 seeds；消融/数据规模/超参只 1 seed（方向性，不做显著性结论）。
10. **训练数据与标签噪声**：CounselTrajD 合成标签的生成器偏差未知；未做人工一致性；Greeting/t1 等模板类可能让指标虚高（已用 hard_bulk 切片缓解展示）。

---

## 10. 给 exp17 / 下一步的建议

- exp17 先接 `checkpoints/bh_ngram_v1.pt`（`BehaviorHead`）：`predict(context, user, state_summary=None)` → `apply_to_system_prompt`；危机/安全时传 `crisis=True`（或让它读 `safety_suspect`）；日志记 `prediction` + `drive meta`；参数 3,161,307 计入预算/显示。
- 状态接入：先拿 `bh_state_v1.pt`（`cur+state`，无原文 bag）试：传 12 键规范 dict（可先从 MS-Ctx 慢 L3 映射/归一化），对比 proxy 状态 vs 真状态；再把真状态加到主模型 D 重训（`train_ngram.py` 支持改 state 来源；或直接微调）。**建议 exp17 给每个样本产出 `state_summary` 的 12 键统计**（[0,1]），我们可在同一 train/val 上重训做真增量消融——这是把“弦状态+当前消息”路线坐实的关键实验。
- 安全：产品 `detect_crisis` 需补 S117/S119 两类线索（保密+“没那么严重”、间接“彻底不难受/什么都愿意试”）；行为头旁路已做，但不等于安全回复；F17 test 仍需最终人工/专家审阅。
- 驱动：如果 root 接入产品，建议实验模式默认 `min_top_prob=0.35, min_margin=0.10`；APP 显示“行为策略（弱标签原型）”+ 置信度 + 是否注入 + 参数；低置信/安全旁路时显示“未注入”；不建议在危机/敏感话题/健康用药话题注入风格指令（可扩展 bypass 列表）。
- 下一步（按用户“机制完整后再扩”）：① exp17 真状态消融；② Qwen hidden-state 行为头（需 10–20 分钟 GPU 窗口：提取 16k train+val）与 token-embedding 结论对照；③ 软前缀/候选重排对照与盲评；④ 扩到 96k–200k 数据与 5–10M 参数（数据规模曲线仍上升）；⑤ 增补“边界/拒绝/修复/安全”策略标签（需新数据/专家规则），否则 exp7 的 OOV 家族永远测不了。

---

## 11. 文件与复现

- 数据/统计：`data/labeled_{train,val,test}.jsonl`、`data/stats.json`、`data/featcache/`（训练缓存，可删重建）。
- 主 ckpt：`checkpoints/bh_ngram_v1.pt`（sha256 见 `results/ckpt_sha256.txt`）、`bh_ngram_v1.config.json`；多 seed：`bh_ngram_v1_seed{1,2,3}.pt`；消融：`abl_cur/abl_state/abl_text/u2/u3/u4/size_12000/size_24000/*.pt`；eval-only：`eval_only_reply_act.pt`。
- 结果：`results/train_*.json`、`aux_metrics_bh_ngram_v1.json`（val+test）、`preds_{val,test}_bh_ngram_v1.jsonl`、`exp7_dev_strategy_bh_ngram_v1.json`、`gate_selection.json`、`gen_*`、`reply_act_eval_metrics.json`、`ckpt_sha256.txt`。
- 样例：`samples/exp7_dev_strategy_bh_ngram_v1.md`、`samples/base_vs_driven_bh_ngram_v1.md`。
- 复现命令见 `README.md` / `INTEGRATION.md` §8。

---

### 附：与用户最新口径的逐条对齐

| 口径 | 本实验 |
|---|---|
| 实验阶段数据不筛/不过滤（exp_full unfiltered） | 是：aux unfiltered 全量进训练采样；risk 只统计；产品阶段清洗留待后续 |
| 开源不做；打包暂缓 | 未开源、未打包 |
| 不急着交付，机制必须完整 | 机制链：数据→弱标签→黑盒头→状态接口→策略→短 system 驱动→安全旁路→评估/消融/多 seed→产品接入说明；全做了；规模保持小 |
| 运行时不做在线反传 | 推理全 `no_grad`；不更新参数；Qwen 冻结 |
| 黑盒优先 | 哈希 n-gram 黑盒头 + MLP；无白盒情绪槽；输出层仅功能命名 |
| 总参数 <3B；8GB 卡 | 行为头 3.16M；Qwen 2B 冻结；未并发 Qwen；显存检查/单卡 |
| 训练出的行为头必须真能接产品驱动 | 可加载 ckpt + 自包含接口 + 接入片段 + 真实 Qwen 生成小样（49 次；见 §7.2）；exp17 已真实接入产品适配器跑通；未改产品，由 root/integrator 接 |
| aux 弱标签不是情绪真值；test 不调参 | 全篇按此；test 只在最终配置评一次；exp7 test 未用 |
