# exp15 PLAN（真实多轮对话上的 MS-Ctx v2；2026-12-18 20:15）

> 写入仅 `experiments/exp15_context_string_v2/`；只读 exp9/exp13/product；GPU 单 Qwen 串行；CPU ≤3；预算约 60–75 分钟。
> 数据口径（lead 20:05 更新）：自然多轮**改用 `exp9/data/exp_full/` unfiltered 全量**（train 训练、val 开发/留出、test 只最终评估不调参）；**不做任何安全/内容过滤**（只做结构清理 + 去重 + 防泄漏）；报告只写聚合风险，不贴敏感原文；合成事实数据混入并记录比例。

## 1. 数据（src/build_data.py）
- **train_natural**: 从 `exp_full/pairs_train.jsonl` 流式读取，结构条件 `n_context_msgs>=2` 且 context/user/assistant 非空；固定 seed 抽样 24,000 行；**不按 risk_flags/topic/文本过滤**。
  - history = context 配对为 turns（user/assistant 交替）；current = user；gold = assistant。
  - 记忆截断：保留最近 ≤256 tokens（主配置；消融可 192）；保留最近 turns；**当前 user 与 target assistant 不进记忆**；无 target 泄漏。
  - 混入 4,000 条 exp13 `train_synthetic.jsonl`（16.7% of natural; 14.3% of total）→ 28,000 行；记录数据/参数比（28,000 / 659,512 = 0.0425 条/参数）。
  - 记录风险旗标/topic/source/token 聚合统计（不贴原文）。
- **dev_select**: 从 `exp_full/pairs_val.jsonl` 选 64 行（`n_context_msgs>=4`，按 topic 分层，固定 seed；对话级排除 eval/probe 所用 dialogue）；只用于选 checkpoint/早停。
- **eval_natural_val**: 96 行（`n_context_msgs>=4`，topic 分层，固定 seed；与 dev/probe 对话不重叠；不用于训练/选 ckpt）。
- **eval_natural_test**: 128 行（`exp_full/pairs_test.jsonl`，`n_context_msgs>=4`，topic 分层，固定 seed）；**只做最终评估，不调参**。
- **eval_probes**: 32 条自然上文承接复述题，来自 `exp_full/pairs_val.jsonl` 中剩余 dialogue 的真实 self-disclosure（姓名/年龄/城市/喜好/职业等明确事实，位于最近 1–2 轮、记忆窗口内）；真实历史 + 构造追问 + 短 gold；固定后不再改；不用于训练/选 ckpt；A 复测确认题目可答。
- **eval_synth32**: 只读复制 exp13 `eval_context_needs.jsonl`（32 条；不训练、不调参）。
- **eval_legacy8**: 只读复制 exp13 `eval_exp9_val.jsonl`（8 条；用于与 exp13 数字对照）。
- exp9 test：仅最终评估一次，不训练/不选 ckpt。

## 2. 模型与训练（src/ms_context.py, msctx_data.py, train_ms_context.py，从 exp13 复制并适配）
- 保留 MS-Ctx：冻结 Qwen token embedding 记忆 + 6 档**可学连续 τ**（初值 0.5/1/2/4/8/16 轮）+ 连续 EMA 摘要 delta + 注意力软读出 → 6×2048 soft-prefix；可训练 659,512；Qwen 冻结（不训练/不 LoRA）。
- 改动：`max_mem_tokens` 256；自然行 `mem_fact=None` → aux 只在合成行的 fact token 上生效（λ=0.15）；`age`/role 与 exp13 一致；按 gold+`<|im_end|>\n` 的 assistant token NLL。
- 主配置：batch 4（8GB 适配）、lr 1.5e-3、cosine+50 warmup、wd 0.01、grad clip 1.0、steps ~2,500–3,500（看速度与 dev 曲线）、eval every 250 on dev 64、按 dev NLL 选 best/早停 patience 2–3；记录 train/val gap、显存、时间、τ。
- 运行时不反传：推理 `torch.no_grad()`、仅前向、无参数更新。

## 3. 评估（src/eval_qwen.py + src/summarize_eval.py）
- 条件（同一冻结 Qwen、同一短中性 system prompt、同一模板、greedy max_new=64）：
  - **C**：无历史无前缀；
  - **D**：无历史原文 + exp15 MS-Ctx 多时间尺度连续读出 6 槽 prefix；
  - **D_shuf**：同 D 模型/同 query，状态来自另一条样本（固定错位）；
  - **B128 / B512**：无历史 + 当前手写场 top-8 soft-prefix（只读复用产品 field backend 重放；在 eval_natural_val / eval_probes / synth32 上算；synth32 可直接对照 exp13 缓存）；
  - **A**：完整原文历史（上限参照）。
- 指标：
  - 自然 held-out：assistant NLL/PPL（全量；按 `n_context_msgs` 长度分层；按“上下文依赖度”分层：gold 内容与历史的重叠/是否提及历史专有内容）；配对 bootstrap 95% CI（D−C, D−D_shuf, D−A, D−B, A−C）。
  - 生成：自然对话 greedy 续写，报告 (i) 生成内容复用“历史独有内容词”的比例（C/D/D_shuf/A 对照）；(ii) 人工可读样例（脱敏，不贴敏感原文）；(iii) 自然 probes 的事实复述 recall（自动别名匹配 + 人工语义核对）。
  - synth32 复测：recall/strict、NLL(reply)、fact-span NLL；D vs C/A/D_shuf。
  - legacy8 / exp9 val：NLL(reply) 与 exp13 数字对照。
  - 记录训练/数据-参数/token/显存/时间/τ/注意力诊断。
- 多 seed / 消融（时间允许）：seed 2 主配置；自然-only vs +synth；`--no-aux` / max_mem 192。时间不足则明确列出未跑项。

## 4. 交付与诚实边界
- `README.md` / `REPORT.md`（中文：问题、数据来源与去留/风险聚合、架构、训练/评估数字、CI、多 seed/消融、失败/限制、能否推广/下一步）；`src/`、`data/`、`results/`、`checkpoints/`、`logs/`。
- 不宣称“弦即上下文已实现”；若 D 不能优于 C/D_shuf 或不如 A，如实报告并诊断（容量/步数/分布/读出/截断）。
- 不贴敏感原文；只贴低风险样例或脱敏片段；数据仅本地研究。
