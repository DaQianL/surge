# exp28 PLAN：行为/本能头「扩充语料 + 参数」扩容（2026-12-18 21:38 用户新口径）

> 用户口径（21:38）：**“效果不好就扩充语料数据和参数，大力出奇迹，离 3B 上限还远着呢”**。
> 写入仅 `experiments/exp28_behavior_scale/`；**不覆盖 exp18、不改 product、不训练/微调 Qwen/LoRA、无在线 BP、test 封存只最终评一次、实验数据 unfiltered**。
> 行为策略弱标签（CounselTrajD 合成）不是情绪真值；所有结论只到“功能性行为策略/风格驱动”层面。

## 1. 上轮（exp18）与要回答的问题
- exp18 `bh_ngram_v1` 3.16M（纯哈希 n-gram + 手工特征 + 代理状态）：val 5 策略 macro-F1 .3852 / acc .4382；test .3830 / .4401；train fit .669（gap≈28pt 过拟合）。
- 驱动小样 14/15 改变回复，但回复 act 弱分类器命中预测策略 .267→.400、预测==弱 gold 仅 .40；不是强行为理解。
- Qwen 输入 token-embedding 均值混合头 .3764（阴性/持平）；**Qwen hidden-state 版未跑；行为 4 槽投影未训；真状态增量未做**。
- 本轮问：**数据 48k→~312k（+新源）、参数 3.16M→10–25M、更大上下文编码器**，能否降低过拟合、提升 val/test？是否值得替换产品 behavior ckpt（当前 `bh_ngram_v1`）？4 槽投影/真状态/驱动生成是否有可测增量？

## 2. 数据扩容
- 主数据：`exp9 exp_full/pairs_{train,val,test}.jsonl` 中 `source=="aux_counseltraj"` **全量 unfiltered**（train 312,360 → 精确 pair 去重 312,193；val 5,730；test 6,030；按对话切分无交叉；与 exp18 val/test 逐行一致）。
- **48,000 → 312,193**（覆盖 7,394 个 train 对话）；不按 risk/topic 过滤（train 37.7% 带 risk flags，仅统计不进标签）。
- 标签：`assistant_dialogue_act` 11 类 → 5 功能策略（与 exp18 完全相同的启发式映射）；**合成弱标签，不是情绪真值**。
- 新源：`exp25_corpus_plus` 的 `exp_full_plus`（PsyDT/CPsyCounD/roleplay/muice/mindecho/treehole 等）**没有 act 弱标签**（corpus-scale 明确不伪造）；若 22:15 前就绪，另建 `plus` 视图做**表面启发式弱标签**（建议/共情/追问/短陪伴/信息）并标 `label_type=surface_heuristic_rule_v1`，与 aux-only 对照；不替代主结果。`exp25 synth_plus` 是事实合成，不用于行为主训练。
- exp7 dev 68 条仅零样本启发式策略验收；exp7 test 52 封存。
- 不读 exp18 test 做调参；test 只在最终配置选定后评一次。

## 3. 参数/模型扩容（10–25M）
`ScaleBehaviorHead`（`src/behavior_head.py`，自包含推理/驱动）：
- **哈希字符 1–4gram `EmbeddingBag`**：4 bag（cur / prev_user / prev_asst / ctx）共享 262,144 桶 × 64 维 = **16.78M**；bag 内按 gram 阶数加权归一。
- **可学习 token embedding + 位置/角色 embedding + 字符 CNN（k=3,5）+ 掩码注意力池化**（cur + prev_asst，长度 328）：字符表 3,595（train 覆盖 100%）；字符 emb 64 维。
- 24 维手工特征（exp18 同款）+ 12 维状态摘要（代理；可替换 exp17/exp23 真状态/行为摘要）。
- **段级注意力融合**：4 个 ngram 段 + 序列段 + 手工/状态段 → 4 头 MHA CLS + FFN 残差 → 拼接 → MLP trunk 384→256 → 11 act / 5 strategy / 11 user-act 辅助头。
- 预计参数 ~18.2M（目标 10–25M）；**纯 CPU 可训**；可选 `qwen_dim>0` 分支接冻结 Qwen **末层 hidden 均值**（fp16 2048 维；非输入 token embedding）。
- 正则/抗过拟合：dropout 0.25 / emb-dropout 0.05 / feat-dropout 0.15 / weight-decay 0.002 / label smoothing 0.02 / cosine+warmup / 多 seed / 早停按 val。
- 消融：`bh_scale_ngram_v2`（仅 ngram+hand+state+段注意力，无字符 CNN 序列编码器，~17.7M）vs `bh_scale_hybrid_v2`（完整 ~18.2M）；数据规模 48k→312k 同架构对照；多 seed 报均值±std；可选 Qwen-hidden 混合头（48k 子集对照）。

## 4. 训练与评估
- CPU：`train_scale.py`，2 threads，batch 384，AdamW lr 1.5e-3，2 epochs（视时间/内存调整），按 val strategy5 macro-F1 选 epoch/seed；train-fit 8k 报过拟合 gap。
- 评估（val；test 仅最终一次）：5 策略 & 11 act 的 acc / macro-F1 / per-class / 混淆矩阵、多数/随机基线、对话级 macro-F1、按对话 bootstrap 95% CI、unseen-user / risk / 轮次 / ctx 长度切片、选择性门控网格；与 exp18 `bh_ngram_v1`（val .3852/.4382）及 exp18 消融对照。
- 新源 plus 对照：若就绪，aux 312k vs aux+plus（启发式弱标签）在 val 上比；如变差如实报负结果。

## 5. 驱动/接口（不只是分类指标）
- 保持/升级 `predict(context, user, state_summary) → 策略/置信度/gate/倾向/safety_suspect`、`drive_plan`、`apply_to_system_prompt`（短指令、低置信不注入、crisis / `safety_suspect` 旁路、安全尾部）。
- **4 槽行为投影**：`BehaviorSlotProjector`（16-d 行为特征 → 4×2048 soft-prefix，262,176 参数，与 exp17 同结构/同特征布局）；冻结 Qwen 训练（teacher-forced NLL，exp23 train_natural；exp15 dev_select 128 验证）；报告 base / slots_zero / slots_trained / hint_only / hint+slots 的 NLL 差（配对 bootstrap）、slot norm、接入 exp17 `FusedReadout` 的管线验证；不接产品。
- **生成小样（GPU）**：冻结 Qwen3.5-2B、同 system prompt/历史、greedy max_new 96/句停；base vs driven：aux val 干净 gated 15（每策略 3）+ 2 gate-fail 对照 + exp7 dev 非危机 7；指标：回复 act 弱分类器一致率、预测==弱 gold、问号/建议/共情/字数、策略转移；**小样本非盲评**。
- **F17 4/4 旁路不注入回归**：exp7 dev F17 危机样本 base/driven prompt 完全一致、hint 不注入、产品安全兜底。
- 可选真状态增量（CPU 轻）：用 exp23/exp15 慢状态或行为摘要替代 12 键代理状态，比较 cur-only / cur+ctx / cur+state / cur+ctx+state；时间不够则如实写“代理状态 + 待跑”。

## 6. 资源与时间线
- CPU：内存 <2GB、线程 2；构建大数组/训练避开系统内存紧张时段；**free virtual <6GB 暂停**。
- GPU：单任务，**等 root ping（fast-scale → slow-scale 后）**；上卡前查 `nvidia-smi` 空闲显存（≥5.5GB）；不与任何任务并发。
- GPU 窗口优先级：① Qwen hidden-state 特征（先 bench 吞吐，自适应 24k/48k 子集 + val/test）→ hidden 混合头；② 4 槽 projector 训练（~2–4min）；③ 生成小样 + F17 回归（~2–3min）。
- CPU 侧：数据/特征/代码/训练/val 评测约 25–35min；GPU 约 10–15min。

## 7. 交付物与诚实边界
- `REPORT.md` / `README.md` / `INTEGRATION.md` / `PLAN.md` / `MANIFEST.json`。
- `checkpoints/`：主 ckpt（多 seed）、消融、Qwen-hidden（若跑）、行为 4 槽 projector；`results/`：train/aux metrics/exp7 dev/reply act/projector/gen；`samples/`：base vs driven 并排、exp7 策略表；`logs/`。
- 如实报：过拟合 gap、数据瓶颈、标签噪声、弱标签非情绪真值、生成小样非盲评；扩容若不涨/更差保留负结果；test 只评一次；不宣称“强行为理解/情绪识别/意识”。
