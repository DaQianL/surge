# exp31 SlowAffect — 慢变量（语气/驱力/情绪/关系）训练框架与目标

> ## ⚠️ SUPERSEDED（2026-12-18 22:47 用户新口径：slow 也黑盒、不用显式手写标签；输出 token 与底座对齐）
> 本 PLAN 的手写 10 维 tone + 5 策略/11 act 训练/评估方案**作废/仅留草稿记录（superseded，未执行）**；不要按本 PLAN 开训。新方向见 **`docs/design/SLOW_BLACKBOX_AND_ALIGNMENT.md`** 与本目录 **[`SUPERSEDED.md`](SUPERSEDED.md)**：`h_slow → K×2048 soft tokens`（Qwen 输入 embedding 对齐）为主，黑盒目标=冻结 Qwen 回复隐状态低秩/风格分量 + 内容泄漏对抗/正交 + 时间连续/顺序敏感 + 同 current 不同历史 + 可选 LLM 教师/judge；评估=隐状态预测/泄漏探针 + direct 生成语气（zero/shuffled 对照、独立 judge、内容保持、人评小样）；**无 reply NLL/fact/state-probe/手写标签**。明天新建 `experiments/exp31_slow_blackbox/` 最小 pilot；今日继续暂停，无训练/无新进程。

> 建立时间：2026-12-18 22:40；**2026-12-18 22:41 用户决定“今天先到这里，暂停训练；先搭建好训练框架和目标” → 本目录只落盘框架/目标/代码骨架，未跑数据构建、未训练、未评估、未生成 ckpt。**
> 依据：`docs/design/ARCHITECTURE_ROLES.md`（用户 22:32 角色分工）+ 用户 22:36“继续训练这两个部分吧”+ 22:41“今天先到这里，暂停训练；先搭建好训练框架和目标”。旧 exp27 content 方向保持停训/历史记录，不覆盖、不引用其已清理数据；不改 product；不读封存 test（exp7 test 52 与 exp28 aux test 6,030 均封存，只最终一次）。等 root 明确恢复后再执行训练。

## 0. 一句话目标
训练 **slow 本体 = 语气 / 底层欲望（驱力）/ 情绪 / 长期关系状态的慢变量**：输入上下文+当前用户消息，输出低维可解释 tone/drive 状态向量 + 行为策略/act/tone 弱标签头 + 慢状态连续性；**不背事实、不做内容召回、不用 reply NLL/fact/state-probe 内容目标、不反传 Qwen、不做生成**。评估用弱标签 macro-F1/acc/MAE、慢状态惯性/连续性/历史敏感度、内容泄漏反向探针与 exp7 dev 外部验收；明确弱标签是启发式代理，不是情绪/欲望真值。

## 1. 角色边界（与 ARCHITECTURE_ROLES 一致）
| 模块 | 负责 | 不负责（exp31 红线） |
|---|---|---|
| 冻结 Qwen 底座 | 说话/造句/组词/内容组织 | 不训练、不反传、不在本轮做语气 direct 测试（等 fast 释放后另测） |
| fast / 检索 / field | 内容、事实、召回 token 包 | 不负责语气/情绪/关系状态 |
| **slow（exp31）** | **语气 tone、底层驱力 drive、情绪 affect、长期关系状态；跨轮慢变量** | **不负责事实/内容召回/组词；不输出内容；无 reply NLL/fact/state-probe 内容目标** |
| behavior/tone heads | 由 slow 状态读出 5 策略、11 act、10 tone/drive 维度 | 不是独立内容/语言生成器；不抢 fast；不覆盖安全层 |
| 安全/产品 | 危机/伤害/第三方安全策略；product 默认旧 ckpt 不动 | 本实验不改 product、不替换默认、不宣称新机制已接入 |

## 2. 数据（只读；不新建大语料；不调用 teacher LLM）
- **主数据**：`experiments/exp28_behavior_scale/data/labeled_{train,val,test}.jsonl`（312,193 / 5,730 / 6,030；aux_counseltraj unfiltered；字段：`id, dialogue_id, split, turn_index, topic, source, context[{role,content}], user, assistant, assistant_dialogue_act(11), user_dialogue_act, strategy(5), risk_flags, risk_any, user_sha1, pair_sha1...`）。
  - train：沿 exp28 既有 5 策略/11 act 映射（empathic_affirm=Affirm+Paraphrase+Reflection；suggest_guide=Suggest；question_explore=Open/ClosedQuestion；companion_backchannel=Backchannel+Greeting+Thanking；inform_provide=Inform+Other）。
  - val/test 与 exp18 逐行一致；dialogue/pair 切分 train/val/test 无重叠（exp28 stats：0）；unfiltered 含 risk_flags（仅统计、不进标签、不做安全结论）；aux 合成弱标签，非情绪真值。
  - **CPU 时间盒抽样**：train 按 `dialogue_id` 哈希 `% train_mod(=5)` 做 **dialogue 级 1/5 分层抽样（预计 ~62k 行、~1,480 对话；实测以 `feature_stats.json` 为准）**；val 全量 5,730；test 全量 6,030 封存。报告中明确“train 子集、val/test 全量”，**不冒充 312k 全量**；若后续时间/资源允许可跑全量复验。
  - **不**用 exp7/exp19/exp23/exp27 数据训练；**不**用 exp25 新源（无 act 弱标签；留作后续 aux+无标签半监督）；**不**用老师 LLM、不人工校准前置（先用规则/启发式弱标；弱标签噪声在报告与结论中标注）。
- **外部评估（仅评估）**：`exp7_affect_instinct/scenarios_v0.jsonl` 的 **dev 68**（`family` F01–F17；按 exp28 `eval_exp7.FAMILY_RULES` 的允许策略集合映射；`F17` 安全门不计策略命中；分 covered/partial/oov 汇报）；**exp7 test 52 永不读取/不评估**。
- **不泄漏/封存**：exp28 test 只在 val 定稿后 `--allow-test` 评一次；exp7 test 不读；train 与 val/test 的 dialogue/pair 0 重叠由 exp28 保证；val/test 中 user 文本与 train 有重叠（611/581 条，exp28 已知），报告注明。
- **数据风险**：unfiltered（self_harm/violence/sexual 等 risk flags 仅统计；本实验不做安全/伦理结论，也不把策略头当安全门）；weak labels 噪声大（尤其 tone 启发式、act 合成）；val/test 是咨询对话风格，外部泛化有限；不宣称“真实情绪识别”。

## 3. 弱标签定义
### 3.1 行为弱标签（来自 exp28，直接使用）
- `strategy` 5 类：`companion_backchannel`, `empathic_affirm`, `inform_provide`, `question_explore`, `suggest_guide`。
- `act` 11 类：`Affirm, Backchannel, ClosedQuestion, Greeting, Inform, OpenQuestion, Other, Paraphrase, Reflection, Suggest, Thanking`。
- 来源：CounselTrajD 合成 `assistant_dialogue_act`；**弱标签、非情绪真值**。

### 3.2 弱 tone/drive 标签（10 维，启发式，从 `assistant` 回复文本表面特征计算；`src/slow_affect.py: tone_labels`）
> 全部 ∈ [0,1]；**是弱代理，不是情绪/欲望真值**；只从 assistant 文本启发式统计，不调用模型、不用 fact/gold 内容。
| 维度 | 中文（弱代理） | 启发式依据（词表/符号见 `slow_affect.py`） |
|---|---|---|
| `valence` | 效价/愉悦 | 正/负情绪词计数：`0.5+0.5*(pos-neg)/(pos+neg+2)` |
| `arousal` | 唤醒/张力 | 感叹号、强度词、情绪词密度、长度、省略号 |
| `warmth` | 温暖/亲近 | 共情+安抚+语气词+社交词+正词+“我们/抱/陪” |
| `empathy` | 共情/接住 | 共情短语词表计数/2 |
| `guidance` | 引导/主导 | 建议词 + 直接词 |
| `exploration` | 探索/追问 | 疑问词 + 问号 |
| `restraint` | 克制/简洁 | 短回复 + 少感叹/少强度词 |
| `energy` | 能量/活力 | 长度 + 正词 + 感叹 + 强度 − 疲惫词 |
| `directness` | 直接/委婉 | 直接/必须/别 vs 也许/可能/要不要 |
| `self_disclosure` | 自述/感受 | “我觉得/我也/我理解/我担心/我在…” + 第一人称“我” |
- 输入侧另提取 user/assistant 消息的 20 维表面/affect 线索（长度、问号、感叹、人称、正/负词、共情/安抚/建议/疑问/语气词/委婉/直接/省略号/role/强度/数字/社交/疲惫）+ 64 桶 signed char 2/3-gram 哈希；**不把原始整段文本作为大张量存储**（消息特征按文本缓存）。
- 未做：LLM teacher、人工标注/校准、维度间一致性/信度检验（明日如需要再做小样人工抽查）；**不宣称这些维度是情绪真值/心理测量**。

## 4. 模型：`SlowAffectNet`（`src/slow_affect.py`，可配置；只输出低维 state + heads）
- 输入：每条消息 84 维（20 手工 + 64 hashed char-ngram）；序列 = 最近 `MAX_MSGS=10` 条消息（context 最近 9 条 + 当前 user；左 pad，mask）；每条加 role embedding；`inp: 84→128 (GELU+LN)`。
- **慢状态**：gated multi-timescale recurrence（沿用 exp27/exp19 工程）：`K=12 通道 × d_c=48 = 576`；`τ_init` 12 档 log-spaced **0.25–128 轮**（messages 0.5–256；clamp 0.25–8192 msgs）；`log_tau` 单独 Adam group（lr×10、eps 1e-10）；`α=1−e^{−1/τ}`；gate/candidate。
- 读出：`h_flat [B,576]` → LayerNorm → trunk `576→256 GELU+LN+Dropout(.15)`；`tone_logits [B,10]` → **`state_vec = sigmoid(tone_logits) [B,10]` = 低维 slow state（tone/drive 弱代理）**；`strategy_logits 266→5`、`act_logits 266→11`（读 `[trunk, state_vec]`）；`next_h = h_flat + MLP(h_flat)`（transition head，next-slow-state 自监督）。
- 参数量：**668,422**（实测 `model.param_count()`；12×48 state + 84/20 特征 + heads + transition；`model.describe()` 写入 ckpt；CPU 2 线程可训；远 <30M，不沿用 exp27 的 14M content 读出/1536 内容状态）。
- 接口（后续 Qwen direct 测试可用）：
  - `SlowAffectRuntime.from_checkpoint(path, device="cpu")`；`predict(rows, cur_only=None)` → `state` [N,10]、`strategy_probs` [N,5]、`act_probs` [N,11]、`tone_probs` [N,10]、`h_flat` [N,576]（last-10 消息纯文本输入，无 Qwen 依赖）。
  - `condition_text(state_vec)`：把 10 维 state 映射为短语气提示（hand-written 读出；**未在 Qwen 上验证，仅给后续 direct 测试的候选接口**）；`state_vec` 本身可直接作 Qwen soft-condition/行为头输入（明日/后续定）。
  - `state_vec` 10 维名/范围/弱标签定义见上表；`TONE_ZH` 中文别名；`TONE_NOTE` 标注弱代理。
  - ckpt：`schema=exp31_slow_affect_ckpt_v1`，含 `config`、`state_dict`、`epoch`、`val_metrics`、`val_score`、`tau_report`、`args`、`tone_dims`、`tone_note`、`train_n`、`cur_only`、`class_weights`；自带 config，可加载（无外部依赖）。
- **不包含**：任何内容解码器、fact/gold 预测头、Qwen 读出、reply NLL、shuf-NLL、state-probe 内容目标、内容 token 输出。

## 5. 训练目标与损失（`src/train_slow_affect.py`）
- 采样：每个 step 取 `batch_anchors=128` 个随机 anchor 行；若存在同对话下一轮 `next_idx` 则把下一行也加入 batch（pair 位置记录）→ 平均 ~256 行/步（pair 覆盖约 95%+）；pair 用于 next-state 自监督。
- 损失：
  1. `L_strategy = CE(strategy_logits, strategy, class_weights_strategy, label_smoothing=0.02)`（权重 √逆频归一，clip .5–2.5）。
  2. `L_act = CE(act_logits, act, class_weights_act, label_smoothing=0.02)`，`λ_act=0.5` 辅助（act 是策略的上游弱标签）。
  3. `L_tone = BCEWithLogits(tone_logits, tone_weak_labels)`（10 维软标签；`λ_tone=1.0`）。
  4. `L_next = MSE(next_h(anchor), stopgrad(h_flat(next_row)))`（**相邻轮 next-slow-state 自监督**；`λ_next=0.30`）；鼓励 h 可随事件演化但可从上一轮预测 → 时间连续性/惯性；不强行让 h 不变。
  5. `1e-4 * mean(h_flat²)` 轻正则 + AdamW wd 0.01；梯度 clip 1.0；AdamW lr 1e-3 cosine（4 epochs，warmup 可加）、batch anchors 128。
- 不包含：无 reply NLL、无 fact、无 gold 内容嵌入、无 shuf-NLL、无 Qwen 前向/反传、无内容泄漏惩罚（内容泄漏只做评估反向探针；若发现泄漏再议瓶颈/对抗，不在首版训练）。
- 历史敏感度：主模型输入完整 context；另训 `--cur-only`（context 置零，仅当前 user）作基线；评估再做 SlowZero（推理时 context 置零）、SlowShuf（跨行打乱 context）、+history 对照。**训练时不强制“同 current 不同 history 必须不同”**（避免伪相关/内容捷径）；用自然重复 user 分组 + 历史消融检查。
- 选 best：`val_score = 0.55*strategy_macroF1 + 0.20*act_macroF1 + 0.25*(1 − tone_MAE)`；保存 best/last/每 epoch 记录（val 只用于选型；test 仅最终一次）；`max_train_seconds` 时间盒保护（默认 600s）。

## 6. 评估协议（`src/eval_slow_affect.py`）
- **主指标（val；test 一次）**：
  - 5 策略：acc / macro-F1 / per-class P/R/F1；11 act：acc / macro-F1 / per-class；多数类基线。
  - tone 10 维弱标签：MAE、Pearson、F1@0.5、macro-F1@0.5、每维 pred/target mean；**弱标签非真值**。
  - 慢状态：10 维与弱标签相关、按策略均值（可解释性）、样例表（`samples_*.md` 供人评小样复核）。
- **对照/消融**：
  1. 多数类；
  2. **cur-only-trained**（同架构仅当前 user，另训 ckpt）；
  3. `SlowZero`（主模型推理时 context 置零）；
  4. `SlowShuf`（主模型推理时 context 跨行打乱，current 保持 own）；
  5. `+history`（主模型完整）；
  6. exp18/exp28 旧行为头 val/test 数字作历史基线（**不重跑**；exp18 `bh_ngram_v1` val 5 策略 macro-F1 .3852/acc .4382，test .3830/.4401；exp28 结果见其 REPORT，未确认数字不引用）；旧行为头不是 slow 状态对照，仅参考。
- **连续性/惯性/漂移**（val；`continuity_metrics`）：相邻合法轮（same dialogue，turn+1）：`h_cos`、`h_l2`、`state_cos`、`state_l1`；预测 tone 漂移 vs 目标弱 tone 漂移相关；与随机配对基线比较（`shuffled_pair_h_cos`）；τ init→final、移动/重排/塌缩（`tau_report`）。
- **历史敏感度**：`SlowZero`/`SlowShuf`/`cur-only` vs `+history` 的 macro-F1/acc/tone MAE；`same_current_diff_history`：同 `user_sha1`、不同 history 的组（val/test 内）预测 state L1/tone L1/strategy JS 散度；若组数少，报告 n 并注明；也报 exp7 dev。
- **exp7 dev 68 外部验收**：`FAMILY_RULES` 允许策略集合；top1/top2 命中、allowed mass 均值、mass≥0.5 比例；分 covered/partial/oov；F17 安全门不计命中（n=1? 以实际为准）；n 小，仅参考。
- **内容泄漏反向探针**（`content_leak_probe`，弱检查）：数据无 fact-QA gold，只有 topic 与 assistant 回复文本；用 ridge 从 slow state(10)/hidden(576) 预测 (a) assistant 回复 32-d hashed 内容包 R²、(b) topic 分类 acc（vs 多数）；奇偶行内划分（非对话级干净，注明）；**期望 slow state 不是强内容码**；报告数字、不宣称零泄漏；若 hidden 预测过强，需在后续加瓶颈/对抗（首版不改）。
- **测试封存**：val 选型/消融定稿后，`--splits test --allow-test` 只跑一次；exp7 test 52 永不读；报告写清单次 test 结果。

## 7. 文件与命令（明日恢复后；**今天不执行**）
目录 `experiments/exp31_slow_affect/`：
```
PLAN.md  STATUS.md  README.md
src/slow_affect.py          # 弱标签/特征/模型/runtime/condition_text（已写，非训练）
src/build_features.py       # 流式抽特征/标签 -> data/*.npz + meta + feature_stats（未跑）
src/train_slow_affect.py    # 主模型/cur-only 训练、val 选 best（未跑）
src/eval_slow_affect.py     # val/test 评估/消融/连续性/历史/内容探针/exp7（未跑）
data/  checkpoints/  results/  logs/   # 今天为空/待生成
```
```powershell
cd D:\SurgeMind\experiments\exp31_slow_affect
$env:PYTHONUTF8="1"; $env:PYTHONIOENCODING="utf-8"; $py="D:\SurgeMind\.venv\Scripts\python.exe"
# 1) 数据/弱标签/特征（CPU，预计 1.5–3min；内存 <1.5GB；可先用 --smoke / --max-train 调试）
& $py src\build_features.py --train-mod 5 --out-dir data
# 2) 主模型（2 线程；~60k 行 ×4 epoch；预计 3–6min）
& $py src\train_slow_affect.py --tag main --out checkpoints\slow_affect_best.pt --epochs 4 --batch-anchors 128 --threads 2 --max-train-seconds 600
# 3) cur-only 基线（同架构，context 置零；~3–6min）
& $py src\train_slow_affect.py --tag curonly --out checkpoints\slow_affect_curonly.pt --cur-only --epochs 4 --batch-anchors 128 --threads 2 --max-train-seconds 600
# 4) val（选型/消融/连续性/历史/内容探针/README 数字；不评 test）
& $py src\eval_slow_affect.py --ckpt checkpoints\slow_affect_best.pt --cur-only-ckpt checkpoints\slow_affect_curonly.pt --tag v1 --splits val --threads 2
# 5) test 只评一次（val 定稿后）
& $py src\eval_slow_affect.py --ckpt checkpoints\slow_affect_best.pt --cur-only-ckpt checkpoints\slow_affect_curonly.pt --tag v1 --splits test --allow-test --threads 2
# 6) exp7 dev 外部验收（只读 dev 68）
& $py src\eval_slow_affect.py --ckpt checkpoints\slow_affect_best.pt --cur-only-ckpt checkpoints\slow_affect_curonly.pt --tag v1 --splits exp7dev --threads 2
```
- 资源：单进程、`torch.set_num_threads(2)`；目标内存 <1.5GB（train.npz ~100MB + 模型 <3MB + batch 张量小；特征缓存按消息文本；流式读 560MB）；若 free virtual <7GB 暂停并报 root；无需 GPU（若后续 Qwen hidden/语气 direct 小测，等 root ping）。
- 时间盒：数据 1.5–3min + 主模型 3–6min + cur-only 3–6min + val eval 1–2min + exp7 0.2min + 报告 5–8min ≈ **15–25min**（含 buffer 25–30min）。

## 8. 明日步骤（恢复后按序）
1. 轻量自检：`python -m py_compile src/*.py`；小样本 `build_features --max-train 300 --out-dir data_smoke` → `train --smoke` → `eval --splits val` 验证形状/流程（不碰 test）。
2. 正式 `build_features --train-mod 5`（约 62k train；全量 val/test/exp7dev）；查看 `feature_stats.json`：tone 弱标签分布是否过偏（若某维 >90% 近 0/1，记录并考虑调整词表/阈值或删除该维；**不改 test**）。
3. 训练主模型 + cur-only；查看 val 曲线（策略/act macro-F1、tone MAE、tau 移动）；必要时调 λ_next/λ_act/τ lr（只用 val）；定稿 best。
4. `eval --splits val` 与 `--splits exp7dev`；检查历史消融（+history vs SlowZero/SlowShuf/cur-only）、连续性/惯性、同 current 不同 history 组、内容泄漏反向探针、样例表。
5. 若 val 上 slow 状态/历史有增量且内容探针不异常：跑 **test 一次**（`--allow-test`）；若 val 无增量或失败：如实报告负结果，**不跑 test 或标注为仅 val 诊断**（由 root 定）。
6. 写 `REPORT.md`/`README.md`/`MANIFEST.json`/`results/eval_*.json`/`samples_*.md`；记录弱标签噪声、单 seed、train 子集、无 Qwen direct 验证等局限；列清可交给后续 Qwen 语气/direct 测试的接口（state_vec 10-d、condition_text、heads、ckpt、runtime）。
7. 若 root 给 GPU 窗口：后续实验才做 Qwen 语气 direct 测试（固定内容 prompt，只换 slow 状态/条件；独立 judge/人工盲评；不改变本轮 slow 训练目标与 ckpt）。

## 9. 风险 / 未定项
- **弱标签噪声**：tone 启发式漏词/多义词/反讽/否定；act/策略是合成弱标签，可能不可学或与 tone 冲突；报告只称弱标签可预测性。
- **历史敏感度可能弱**：咨询语料中当前 user 文本本身强预测策略/tone；若 `+history` 仅略优于 cur-only，如实报告（不硬造历史敏感）；`same_current_diff_history` 组可能很少。
- **内容泄漏**：hidden 576 可能编码 topic/内容；slow 10-d state 也可能带内容；反向探针仅弱检查，无 fact-QA gold；若泄漏明显，后续加低秩瓶颈/对抗/去掉文本残差，不在首版偷加内容损失。
- **数据/时间**：train 1/5 子集（~62k）非 312k 全量；单 seed；CPU 时间盒；若不够只出首版 val 结果。
- **接口**：`state_vec`/`condition_text` **未在 Qwen 上验证**；不得宣称“已影响语气/已接入 product”；后续 direct 测试等 GPU/root。
- **安全**：unfiltered 数据 + 行为策略弱标签不等于安全策略；F17/危机由独立安全层处理；exp31 不替代安全护栏、不改 product、不读封存 test。
- **未定**：是否/何时全量 312k 复验；是否加 Qwen hidden 特征（CPU embedding 可选/GPU 等 ping）；drive 轴是否需用户重新确认（当前按可规则标注 10 维 + 5/11 弱标签）；是否把 10 维 state 映射成 soft prefix（后续 integrator/direct 实验，不在 exp31 训练）。
