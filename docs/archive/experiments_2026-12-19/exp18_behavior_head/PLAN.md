# exp18 PLAN：行为/本能黑盒头（行为策略 → 真正驱动回复）

> 2026-12-18；写入仅 `experiments/exp18_behavior_head/`；只读 exp7/exp9/exp10/exp13/exp15/docs/product。
> 用户口径（20:05）：实验阶段不筛数据（exp9 exp_full unfiltered；产品阶段才清洗）；不训练/微调 Qwen、无 LoRA；运行时无在线反传；黑盒优先；总参数 <3B、8GB 卡；规模先小（行为头 1–5M），机制完整优先；**训练出的行为头必须真能接入产品驱动回复，不能只交分类指标**；GPU 由 exp15 优先，不并发 Qwen。

## 1. 要回答的问题
1. 从「当前消息 + 最近上下文（+ 弦状态摘要接口）」能否读出可用的**功能性行为策略**（不是情绪真值、不是白盒情绪槽）？
2. 这个行为头能否**真正改变回复**（策略 → 短 system 行为指令 / 可替换接口），且不放松 F17 安全？
3. 状态摘要能否带来文本之外的增量？为 exp17 的 MS-Ctx / 慢 L3 状态预留什么接口？

## 2. 标签空间（aux 弱标签，聚合是启发式）
- 数据：`exp9/data/exp_full/pairs_{train,val,test}.jsonl` 中 `source == "aux_counseltraj"` 的 unfiltered aux 对（train 312,360 / val 5,730 / test 6,030；按对话切分，无 dialogue 交叉；train 精确 (user,assistant) 去重后 312,193）。**不做安全/topic 过滤**；`risk_flags` 只做统计与低风险样例挑选，不进标签。**CounselTrajD 合成弱策略标签，不是情绪真值**。
- 11 类 `assistant_dialogue_act` 原样保留；聚合为 5 个**功能策略**（单标签，覆盖 11 类）：
  - `empathic_affirm` 共情确认 = Affirm + Paraphrase + Reflection
  - `suggest_guide` 建议指导 = Suggest
  - `question_explore` 提问探索 = OpenQuestion + ClosedQuestion
  - `companion_backchannel` 陪伴回应 = Backchannel + Greeting + Thanking
  - `inform_provide` 信息提供 = Inform + Other
- 6 倾向启发式映射（只作诊断/便于产品显示）：`approach/proactive/quiet/close` 由 5 策略概率固定映射；`avoid/alert` 在 aux dialogue-act 标签里**不可辨识**，不伪造，标 `supported=false`，交由 exp17 状态通道。
- exp7 场景：只用 **dev 68 条** 做零样本行为策略验收（family→allowed strategy 的启发式规则，区分覆盖/部分覆盖/OOV）；**test 52 条封存**，不调参、不训练。F17 安全门单独评估，不计入策略命中，安全规则独立。

## 3. 模型与基线（CPU 优先；先小后大）
- **主模型 `NgramBehaviorHead`**（纯 torch+numpy，推理不依赖 sklearn/Qwen/产品代码）：字符 1–3 gram 哈希 EmbeddingBag（当前消息 / 上一条用户 / 上一条助手 / 更早上下文 4 个 bag 共享词表）+ 轻量手工特征 + 可选状态摘要 MLP → 共享 trunk(96) → 11 类 act 头 + 5 类 strategy 辅助头。~3.2M 参数（1–5M 预算内）。
- **状态接口**：`state_summary` 扁平 dict（12 个规范键，见 `src/behavior_head.py`）；训练期用「仅从历史轮 + 当前消息算出的确定性代理状态摘要」做消融（`cur-only` / `cur+state` / `cur+ctx` / `cur+ctx+state`）；**代理状态不是 exp17 真状态**，只用于验证接口与增量方向；exp17 可传同名统计直接替换。
- 消融/多 seed：4 变体 × 至少 1 seed 选型（按 val 5-way macro-F1，不看 test）；主配置 3 seeds；数据规模 12k/24k/48k（1 seed）；类别加权/损失权重在 val 上选。
- 训练：48k train（均匀抽样，覆盖几乎全部 7,394 个 train 对话；不按 test 调参），全量 val 5,730 做模型选择；**test 6,030 只在最终配置确定后评一次**（并报 dialogue-level bootstrap CI、unseen-user 切片、clean-risk 切片、train-val gap）。
- 对照：多数类、随机、字符 n-gram 线性/MLP；报告 11 类与 5 策略的 accuracy / macro-F1 / per-class / 混淆矩阵；数据-参数比。
- 可选（GPU 释放后，不与 exp15 并发）：冻结 Qwen3.5-2B 隐状态 + MLP 行为头（`bh_qwen_v1.pt`）作为强基线/上限；若 GPU 窗口不足则交脚本与待跑说明，不伪造。

## 4. 驱动闭环（必须真能接产品）
- 推理模块 `src/behavior_head.py`：`BehaviorHead.from_pretrained(ckpt)`；`predict(context, user_message, state_summary=None)` → 策略分布/倾向/置信度；`drive_plan(prediction, mode="system_hint", crisis=False)` → 短 system 行为指令；`apply_to_system_prompt(base, prediction, crisis=False)`；`select_candidate(candidates, prediction)`（候选一致性重排，启发式，可选）；`param_count`/`describe()`。
- 驱动规则：5 策略各一句**行为方式**指令（不说“你感到…”，不宣称情绪）；低置信/高歧义不注入；**危机（crisis=True 或产品安全检测触发）一律不注入、不覆盖安全护栏**；日志记录 top strategy/probs/confidence/hint/crisis_guard。
- GPU 小样：held-out aux val 干净样例上 base（同 Qwen/同 system prompt/同 seed，无指令）vs driven（+策略指令）；用 eval-only 的回复 act 弱分类器 + 表面代理指标（问号/建议线索/共情线索/长度）+ 人工可读并排样例，报告策略一致性、长度、安全回归（exp7 dev F17 4 条走产品安全护栏）；不吹盲评。若 GPU 不可用：明确写待跑命令与未证明项。
- 产品集成说明 `INTEGRATION.md`：ckpt 路径/字段/加载/调用/参数量/预算口径/实验模式开关建议；不改产品代码（由 root 接入）。

## 5. 交付物
`README.md`、`PLAN.md`、`REPORT.md`、`INTEGRATION.md`、`src/`、`data/`（标签样本+统计，不复制敏感原文到报告）、`checkpoints/`（主 ckpt + config + SHA256；eval-only 分类器单独标）、`results/`（JSON/表/预测）、`samples/`（base vs driven 并排样例）、`logs/`。
诚实边界：行为策略黑盒头原型，未进产品；不是情绪真值；aux 弱标签；exp7 规则映射是启发式；GPU 受限项逐条列明。

## 6. 时间线
1. 20:05–20:25 数据/标签/去重/统计 + 特征 + 训练/推理模块骨架。
2. 20:25–21:00 CPU 消融/多 seed/ckpt + exp7 dev 评估 + 驱动接口自测 + 给 exp17 接口。
3. 21:00–21:40 视 exp15 释放 GPU：Qwen 特征头 + base/driven 小样 + F17 回归；否则完成脚本/待跑说明。
4. 21:40–22:00 报告/集成说明/最终核对；回报核心数字与路径。
