# exp19 PLAN — 黑盒慢弦 L3（独立慢状态；2026-12-18）

> 写入仅 `experiments/exp19_slow_l3/`；只读 exp9/exp13/exp15/exp17/product/docs；不改产品/APP/旧实验/旧数据；不训练/微调 Qwen 或 LoRA；运行时无在线反传。
> 用户口径：exp_full **unfiltered**（不做安全过滤/清洗，仅结构清理/去重/防泄漏；test 只最终评估不训练不调参）；参数**不扩规模**（2–5M 级），机制完整优先；交付必须含**可加载 ckpt + 自包含状态更新/持久化/读出接口 + 集成说明**（root 接产品/APP，我不改产品）。

## 0. 与 exp13/exp15 的区别（一句话）
- exp13 D 的 6 档可学 τ 是**读出端对 token 记忆的衰减核**（每次由最近 ≤192 token 现算，无跨轮持久状态）。
- exp19 的 Slow L3 是**独立递归慢状态**：逐消息（user/assistant）把冻结 Qwen token embeddings 注意力池化后，写入 8 档 log-spaced 可学连续 τ 的泄漏递归状态 `h∈R^{8×48}`；跨轮持久化（save/load/reset），运行时不反传；读出为 6×2048 soft-prefix，可与快弦（MS-Ctx 式最近 token 读出）相加融合。
- 不是外挂预测器、不是展示；状态内容直接影响冻结 Qwen 的 assistant NLL（训练时经冻结 Qwen 反传，运行时只前向）。

## 1. 模型（`src/slow_l3.py`，自包含只依赖 torch）
- 输入编码：每条消息 token embeddings `E∈R^{L×2048}`（product `rt._embed(ids)`）；小型注意力池化（`W_pool 2048→64`, `w_pool 64→1`，初始=均匀池化）→ 与 role embedding 拼接 → `W_in→128`。
- 慢状态：K=8 通道 × d_c=48 = **384 维**；每通道可学连续 τ（初值 log-spaced 0.75,1.5,3,6,12,24,48,96 条消息；clamp [0.25,512]）；更新
  `α_c = 1-exp(-1/τ_c)`，`g_c = σ(W_z x + U_z h + b_z)`，`cand_c = tanh(W_x x + U_h h + b_c)`，`h_c ← (1-α_c g_c) h_c + α_c g_c cand_c`。
  每消息前向一步；每轮 user→assistant 两步；`update_turn` 便捷封装。**独立于快弦**：不读注意力/不存 token 副本，只通过 384 维递归状态携带跨轮信息。
- 读出：`q=meanpool(当前用户 token emb)`；`z=GELU(W_up[flatten(h); W_q q])`（128 维）；`prefix = W_slots z` → **6×2048** soft-prefix（软前缀残差；可与快弦 prefix 直接相加）。
- 参数量：目标 ~2.3–2.6M（远 <3B；Qwen 冻结 2.274B 不计入可训练参数；不训练/LoRA Qwen）。
- 运行时：`SlowL3Runtime`（`from_checkpoint/new_state/reset/update_message/update_turn/readout/state_vec/save_state/load_state`，全部 `torch.no_grad()`）；`SlowL3State` 可持久化（`h,n_messages,n_turns,dialogue_id,version,meta`）。

## 2. 数据（`src/build_data.py`；exp_full unfiltered）
- **train_natural**：`exp_full/dialogues_train.jsonl`，结构条件 `n_pairs>=4`、消息非空、角色交替；固定 seed 蓄水池抽 9,000 段对话，每段取最后一轮为 target（history=之前全部轮，≤16 轮；target 不泄漏）；**不做安全/topic/文本过滤**（仅结构清理、截断到 ≤16 轮 / 每消息 ≤128 tokens 供慢编码）。
- **train_synth**：exp13 `train_synthetic.jsonl` 抽 1,600 条（优先 fact_age≥2，受控事实记忆；约 15% 混入，记录比例）。
- **dev**（选 ckpt/早停）：`exp_full/dialogues_val.jsonl` 64 段（n_pairs>=4）+ exp13 `val_synthetic.jsonl` 抽 64 条。
- **eval_natural_val**：val 中另抽 160 段（与 dev 对话不重叠；按 n_pairs 分层 4/5/6/7+）；**只评估不训练不选 ckpt**。
- **eval_natural_long**：eval_natural_val 中自动子集：n_pairs>=6 且 gold 与“≥3 轮前/最近 2 轮之外”的旧轮存在 ≥2 字内容重叠（旧信息依赖代理；不用于训练/选 ckpt）。
- **eval_synth32**：只读复制 exp13 `eval_context_needs.jsonl`（32 条；受控事实 recall；不训练/不调参）。
- **eval_fact_long**：exp13 `val_synthetic.jsonl` 中 fact_age≥2 的 64 条（事实在 ≥2 轮前；跨轮事实记忆对照；不训练/不调参）。
- **test**：`pairs_test/dialogues_test` 封存；仅在全部配置冻结后做一次最终评估（时间允许；否则明确未跑）。
- 数据卡/manifest 记录：行数、tokens、n_pairs/topic/risk_flags 聚合（不贴敏感原文）；数据-参数比、epoch、步数、显存、耗时。

## 3. 训练（`src/train_slow_l3.py`；同一冻结 Qwen，只训小读出+慢状态）
- 目标：teacher-forced assistant token NLL（gold + `<|im_end|>\n`），经冻结 Qwen 反传；Qwen 全冻结；batch 4（8GB 适配，exp13 同卡 batch4 peak 5.4GB），lr 1.5e-3 AdamW cosine+50 warmup，grad clip 1.0，步数 ~900–1400（按 dev NLL 早停/选 best；记录数据-参数/epoch）。
- 条件（同一数据、同一模板、同一冻结 Qwen、同一 prompt）：
  - **C**：无历史无状态（无 prefix）。
  - **Fast-only**：exp13 MS-Ctx（6 档 τ 注意力+EMA 读出，≤256 token 最近记忆，659k 参数）在**同一自然多轮数据**上从零训练（不用 exp13 合成-only ckpt，避免 OOD 混淆；另报 exp13 旧 ckpt 对照）。
  - **Slow-only**：只给慢 L3 读出（`prefix = slow_readout(h,q)`）；无快弦 token 记忆。
  - **Fast+Slow**：`prefix = fast_prefix + slow_prefix`，联合训练；同一 checkpoint 同时产出快/慢状态与接口。
  - **A**：完整原文历史（≤16 轮/≤1400 tokens；上限参照，不训练）。
  - **Slow-shuffled / Fast-shuffled / Slow-zero**：评估期错误状态对照（另一条样本的慢状态；零状态但保留 query 读出），隔离“状态内容”与“query 条件/静态偏置”。
- 多 seed：主 seed 20261218；GPU 窗口允许则补 seed 20261219 的 Slow-only / Fast+Slow（如实报告跑了哪些）。

## 4. 评估（`src/eval_slow_l3.py`）
- 指标：自然 held-out reply-token NLL/PPL（主）、all-token NLL；长程子集（eval_natural_long / n_pairs>=6）分别；合成事实 recall（greedy max_new=32，alias/strict）+ fact-span NLL；自然生成小样（低风险子集，C/Fast/Slow/Fast+Slow/Shuffled/A，人工可读：自然度/关系一致性/是否只复读当前消息/是否引用旧信息）；配对 bootstrap 95% CI（Slow−Fast、Slow−C、Fast−C、Fast+Slow−Fast、Shuffled−Slow 等，2000 次，按行重采样，token 加权）。
- 诊断：学到的 τ（消息/轮）、状态范数、shuffle/zero 差值、长对话续跑一致性、save/load 往返、CPU/GPU 延迟、参数量/显存。
- 测试脚本：`src/test_slow_l3_state.py`（update/save/load/reset/续跑/延迟/参数计数/无梯度断言）。

## 5. 交付（exp19 内）
- `README.md`（中文人话：慢 L3 是什么/不是什么、架构/参数/数据、接口、集成方式、数字、失败/限制、下一步）
- `REPORT.md`（完整实验报告 + 表 + CI + 样例 + 负结果诊断）
- `src/`（slow_l3.py、fast_msctx.py、build_data.py、train_slow_l3.py、eval_slow_l3.py、test_slow_l3_state.py、bootstrap 等）
- `checkpoints/`（Slow-only、Fast+Slow、Fast-only 的 .pt + `slow_l3_meta.json`；供 exp17/产品加载）
- `data/`、`results/`（JSON/CSV/MD 表、样例）、`logs/`
- `INTERFACE.md`（给 exp17/root 的 ckpt 字段、加载、update/readout/save/load/reset、产品弦循环集成步骤/伪代码）

## 6. 时间与 GPU 纪律
- 先 CPU：模型/数据/接口/冒烟/测试（不占 GPU）；GPU 先让 exp15；仅在确认无 Qwen 进程或 lead 通知释放后训练（预计 10–20 分钟窗口）；不与 exp15 并发 Qwen；每阶段落盘。
