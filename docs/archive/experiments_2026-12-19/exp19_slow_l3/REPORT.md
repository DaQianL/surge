# exp19 REPORT — 黑盒慢弦 L3：独立多时间尺度慢状态（2026-12-18）

> 写入仅 `experiments/exp19_slow_l3/`；只读 product/exp9/exp13/exp15/exp17/docs；不改产品/APP/旧实验/旧数据；不训练/微调 Qwen 或 LoRA；运行时无在线反传。
> 数据：exp9 `exp_full` **unfiltered**（不做安全/内容过滤，仅结构清理/去重/防泄漏；test 只最终评估）。实验阶段数据口径遵循用户 2026-12-18 20:05 前后要求。
> 本文只写聚合统计与低风险样例；不贴敏感原文。

## 0. 一句话结论

**本轮一句话**：独立 8 档递归慢状态 + `SlowL3Runtime` 接口/持久化已完整落地并可加载（2,445,352 参数；150 步短训 dev 3.659→2.834）；但**慢状态内容尚未成为有效的样本特异上下文**——Slow 明显优于 C，可 Slow ≈ SlowShuf（错状态）、SlowZero 只差 0.04–0.11，Fast+Slow（fusion-only）不叠加反而比 exp15 Fast 差；**“人类遗忘曲线”本轮未达成/未验证**（未加任何 R 门控；CPU 探针显示原生慢状态 8 轮内基本不忘、保留过强）。这是如实的机制负结果 + 可复用接口/ckpt/数据/对照基线。

**训练/ckpt**：Slow-only 150 步（batch 4，lr 1.5e-3，cosine+50 warmup；因 CPU 争用 2.98s/step，总 522.5s；peak VRAM 8.04–8.29GB）。dev：3.6589 → **2.8341**（nat 2.8646 / synth 2.6628 / fact-span 5.1642）。ckpt：`checkpoints/slow_l3_seed20261218.pt`（step 150，trained=true）。学到的 τ_turns=[0.384,0.778,1.522,3.085,6.103,12.172,24.445,48.720]（max/min=127×，未塌缩；150 步下 τ 几乎没动）。Fast 基线 = exp15 `msctx_natural_best.pt`（step 2400，659,512 参数）。Fast+Slow = **fusion-only**（`fast_slow_l3_seed20261218.pt` = `slow_l3_both_seed20261218.pt`：exp15 fast + 本次 slow 直接相加，**未联合训练**）。

**核心数字（reply-token NLL ↓；n=160 自然 val / 88 long_dep 子集 / 32 synth32 / 64 fact_long）**

| 条件 | 自然 val | long_dep | synth32 | fact_long |
|---|---|---|---|---|
| C | 3.8516 | — | 3.4857 | 3.5568 |
| Fast（exp15, 2400 步） | **2.9617** | **3.0453** | **2.1319** | **0.6188** |
| Slow（exp19, 150 步） | 2.9839 | 3.0644 | 2.7065 | 2.4227 |
| SlowShuf（错慢状态） | 2.9836 | 3.0646 | 2.7104 | 2.4195 |
| SlowZero（零状态+own query） | 3.0224 | 3.1088 | 2.7786 | 2.5340 |
| FastSlow（fusion-only） | 3.0315 | 3.1145 | 2.8291 | 2.5057 |
| BothSlowShuf | 3.0319 | 3.1150 | 2.8294 | 2.5079 |
| A（完整原文历史） | 3.4787 | 3.5389 | 1.2534 | 1.1836 |

**配对 bootstrap（ΔNLL=a−b，2000 次按行重采样，token 加权）**
- Slow−Fast：自然 **+0.0222 [+0.0033,+0.0418]**（差 0.75%，显著但小）；synth32 +0.5746 [+0.343,+0.815]；fact_long +1.8039 [+1.649,+1.975]；long_dep +0.0192 [−0.010,+0.050] NS。
- Slow−C：自然 3.8516→2.9839（−0.868）；synth −0.779；fact_long −1.134（均大幅优于 C，但见下条）。
- **Slow−SlowShuf：自然 +0.0003 [−0.0012,+0.0015] NS；synth32 −0.0038 [−0.0102,+0.0026] NS；fact_long +0.0032 [−0.0019,+0.0085] NS；long_dep −0.0002 NS → 慢状态内容（own vs 乱序）对 NLL 无可测影响。**
- Slow−SlowZero：自然 −0.0385 [−0.0469,−0.0307]；synth32 −0.0720 [−0.1541,−0.0027]；fact_long −0.1113 [−0.1689,−0.0547]；long_dep −0.0444 → 非零状态比零状态好（泛化偏置/正则），但 own 与 shuffled 无差。
- FastSlow−Fast：自然 +0.0698 [+0.0490,+0.0919]；synth +0.6972 [+0.493,+0.913]；fact_long +1.8869 [+1.726,+2.067]；long_dep +0.0693 [+0.035,+0.106] → **fusion 不叠加、反而损害 Fast**。
- FastSlow−BothSlowShuf：自然 −0.0004 [−0.0022,+0.0013] NS；synth −0.0002 NS；fact_long −0.0022 NS → 联合/融合模型里慢状态内容同样无影响。
- A 对照：自然 A 3.4787 比 C 3.8516 好（−0.373），但比 Slow/Fast 差（A−Slow +0.4948 [+0.434,+0.557]）；synth32 A 1.2534 最好（A−Slow −1.4531）；fact_long A 1.1836 好于 Slow（−1.2391）但差于 Fast（0.6188）。→ **A 在本协议下不是干净上限**：短中性 harness prompt + 直接拼接 ≤16 轮历史，在自然对话上反而让冻结 Qwen 更难；合成事实模板上原文历史最好。需在后续统一协议/换系统提示复测。

**诊断（为什么 Slow≈SlowShuf）**：150 步里读出的 query 条件分支/通用非零状态很快学到（dev 降 0.825），但慢状态 h 携带的样本特异信息还没被读出利用：(a) 训练步数太少（150 vs Fast 2400）、τ 几乎没学；(b) 慢状态输入仅最近 16 消息 × 64 token（压缩版，为 8GB/CPU 争用让路），旧信息覆盖有限；(c) 读出容量/初始化使 query 条件主导；(d) 训练目标 NLL 下“通用非零 prefix”已能改善格式/长度偏置，状态内容梯度信号弱。**下一步**（机制验证后扩规模）：更长训练/多 seed、慢状态容量与 τ 先验、慢读出与快读出真正联合训练（非 fusion）、对慢状态加样本特异辅助目标（如 fact/主题重构或对比 shuffled 状态）、并让状态成为唯一跨轮载体（去掉 query 条件泄漏/加 state-only 消融）。

**遗忘/涌现保留**：`forgetting.py`/`ForgettingL3`（FSRS 幂律+R gate）**仅事后诊断/对照，未接入**（用户 20:43 纠偏：遗忘不能当因/不能写死公式；Ebbinghaus 只作形状参考、不作训练目标）。原生慢状态 CPU 探针（无 Qwen；hash 嵌入单独训练的代理模型，age 0→8 轮填充）：保留率 0.958/0.963/0.963/0.965/0.958/0.960，基本不忘；last_turn 在 age≥1 掉到 chance（0.018–0.028）→ 跨轮状态确实保留旧事实（不是 last-turn），但**不明显遗忘、形状不像人类**；真实 Qwen 侧 SlowShuf≈Slow 说明 fact 保留也不是样本特异慢状态带来的。**结论：本轮未训练/验证出人类式遗忘曲线；下一轮按 ROUTE §3.5–3.7 从低幅→高互换/失序/干扰/复习（再编码）机制做涌现保留，而不是外挂 R(t,S) 门控。**

**局限/未跑**：单 seed；Slow 仅 150 步且慢历史截 16 消息×64 token；Fast 为 exp15 2400 步（不同训练预算）；Fast+Slow 是 fusion-only 未联合训练；生成小样（自然/合成 recall）与封存 `eval_natural_test` 因 GPU 窗口/CPU 争用**未跑**（test 保持封存）；自然 val 全条件一次 eval 耗时 384s（CPU 争用），未做多 seed/消融；未测 GPU 训练实时显存曲线（仅 log peak 8.04–8.29GB）。

## 1. 慢 L3 是什么 / 不是什么

- **是**：独立于快 token 记忆/注意力读出的**跨轮递归慢状态**。每条消息（user/assistant）的冻结 Qwen token embeddings 经小型注意力池化 → 128 维消息码 → 写入 K=8 档 log-spaced、每档**可学连续 τ** 的泄漏门控递归状态 `h∈R^{8×48}=R^{384}`；按消息顺序逐轮前向更新；跨轮持久化（save/load/reset）。读出为 query 条件的 `6×2048` soft-prefix（残差），可与快弦 prefix 相加。训练时只训该小模块（经冻结 Qwen 反传）；**运行时只前向、torch.no_grad、无在线 BP、无参数更新**。
- **不是**：不是 exp13 D 那种“对最近 ≤256 token 记忆的读出端衰减核”（exp13 D 每次从 token 记忆现算，没有独立跨轮状态）；不是外挂下一句预测器（不预测文本，只产生可微 continuous state/prefix，直接改变冻结 Qwen 的 NLL）；不是展示指标；状态不存原文/token 副本（384 维瓶颈，跨轮只经状态）。
- **为什么叫黑盒慢弦**：8 档 τ 不是手写快/慢两档，而是 8 个可学连续时间常数（初值 log-spaced 0.75…96 条消息，clamp [0.25,512]）；状态更新是门控非线性递归（类似 GRU，但每通道有独立时间常数）；读出是低秩 MLP + query 条件（不是固定映射展示）。
- **参数**：慢 L3 **2,445,352**（2.45M）；Fast-only 基线 659,512；Fast+Slow ≈ 3,104,864（3.10M）。Qwen3.5-2B 官方 2,274,069,824 冻结；总参数约 2.275B + 外挂 2.45–3.10M ≪ 3B；不训练/不微调 Qwen、无 LoRA。

- 模型/运行时文件：`src/slow_l3.py`（自包含仅依赖 torch）；接口契约：`INTERFACE.md`；ckpt 元数据：`checkpoints/slow_l3_meta.json`。

### 1.1 更新方程（慢状态）

```text
每条消息 m（role r∈{user,assistant}, token embeddings E∈R^{L×2048}）:
  a_l = softmax(w_pool · tanh(W_pool e_l))            # token 注意力池化（初始≈均匀均值池化）
  pooled = Σ_l a_l e_l ∈ R^2048
  x = tanh(W_in [pooled ; role_emb_r]) ∈ R^128
对通道 c=1..8:
  α_c = 1 − exp(−1/τ_c)      τ_c = exp(log_tau_c) ∈ [0.25, 512] 条消息（可学连续）
  g_c = σ(W_z,c x + U_z,c h_c + b_z,c)         # 写门
  cand_c = tanh(W_x,c x + U_h,c h_c + b_c)      # 候选
  h_c ← (1 − α_c g_c) h_c + α_c g_c cand_c
读出（当前用户 query E_q，取 mean pool q∈R^2048）:
  z = GELU(W_up [flatten(h) ; W_q q]) ∈ R^128
  prefix = W_slots z ∈ R^{6×2048}           # soft-prefix 残差，可加到快弦 prefix
```
初始 τ_messages = [0.75, 1.5, 3.0, 6.0, 12.0, 24.0, 48.0, 96.0]（τ_turns = 除以 2）；训练后学到的 τ 见 §4。

## 2. 数据（`data/`，详见 `data/DATA_CARD.md` 与 `data/manifest.json`）

- 自然数据：`exp9/data/exp_full/dialogues_{train,val,test}.jsonl`（**unfiltered**）。**仅结构清理**：非空消息、user/assistant 成对、历史 ≤16 轮、每消息 ≤192 tokens（数据保留；本次训练/评估慢编码再截为最近 16 条消息 × 每消息 ≤64 tokens，为 8GB/CPU 让路；Fast 记忆仍 ≤256 tokens）、fast 记忆 ≤256 tokens、query ≤256 tokens；**未按 risk_flags/topic/文本做任何安全或内容过滤**。
- 目标不泄漏：history 只含 target 之前轮；current=target user；gold=target assistant；target assistant 不进 memory/state。
- 训练自然行：`dialogues_train` 结构合格（n_pairs≥4、≥3 个非空历史轮）对话蓄水池抽样 9,000 段，取最后一轮为 target（历史中位 5 轮 / 333 tokens）。
- 受控合成事实：exp13 `train_synthetic.jsonl` 抽 1,600 行（优先 fact_age≥2：838 条 age2 + 202 age3；约 15.1% 混入）；不参与自然 NLL 的评估。
- dev（仅选 ckpt/早停）：`dev_natural` 64 段 + `dev_synth` 64 条，与 eval 对话/样本不重叠。
- 评估集：`eval_natural_val` 160 段（按 n_pairs 4/5/6/7+ 分层）；`eval_natural_long` 88 段（`long_dep`：n_pairs≥6 且 gold 与 ≥3 轮前旧轮共享非停用内容 2-gram，且不在 current/最近 2 轮；旧信息依赖代理）；`eval_synth32`（exp13 `eval_context_needs` 32 条只读复制）；`eval_fact_long` 64 条（exp13 `val_synthetic` 中 fact_age≥2，与 dev_synth 不重叠）。
- 封存 test：`eval_natural_test` 128 段（exp_full `dialogues_test`），**仅最终评估一次**，不用于训练/调参/选 ckpt。

| 数据集 | 行数 | 历史轮数中位 | 历史 tokens(慢)中位 | fast 截断@256 比例 | gold tokens 中位 | risk_flags 任一比例 |
|---|---|---|---|---|---|---|
| train_natural | 9000 | 5 | 333 | 0.766 | 27 | 0.1233 |
| train_synth | 1600 | 3 | 40 | 0.0 | 7 | 0.0 |
| dev_natural | 64 | 5 | 343 | 0.812 | 30 | 0.125 |
| eval_natural_val | 160 | 5 | 351 | 0.844 | 29 | 0.1375 |
| eval_natural_long | 88 | 6 | 386 | 0.932 | 29 | 0.2159 |
| dev_synth | 64 | 3 | 37 | 0.0 | 6 | 0.0 |
| eval_fact_long | 64 | 3 | 40 | 0.0 | 7 | 0.0 |
| eval_synth32 | 32 | 2 | 34 | 0.0 | 7 | 0.0 |
| eval_natural_test | 128 | 5 | 336 | 0.773 | 28 | 0.1094 |

数据-参数比：训练行 10600（natural 9000 + synth 1600，synth 15.1%）；相对 Slow-only 2.45M 参数 ≈ 0.0043 行/参数（每步 batch 4 的样本数见 §4）。

## 3. 训练协议（**实际执行：GPU 窗口被 CPU 争用严重压缩后的短训版；如实标注**）

- 冻结 Qwen3.5-2B（官方权重 `D:\models\qwen3.5-2b-official`，`create_runtime` 加载；全部 requires_grad=False，无 LoRA/无微调）；batch 4（8GB 适配）、lr 1.5e-3 AdamW(β=(0.9,0.95), wd 0.01)、cosine + 50 warmup、grad clip 1.0；损失=teacher-forced assistant token NLL（gold + `<|im_end|>\n`），经冻结 Qwen 反传，只更新慢模块。
- **Slow-only：150 步**（计划 600 步 → 因实测 ~3s/step/8GB 峰值/CPU 争用，经 lead 批准两次压缩到 150 步），eval-every 25、每 25 步落 `_last.pt`、每次 eval 存 best（best 出现在 step 150）；dev（64 自然 + 64 合成）score=reply NLL token 加权；peak VRAM 8.04–8.29GB（pytorch allocated）。慢状态为 8GB/CPU 让路：训练/评估时慢编码只看**最近 16 条消息（8 轮）× 每消息 ≤64 token**（数据里保留 16 轮/192 token；Fast 记忆仍 ≤256 token 不受影响）。
- **Fast 基线 = exp15 `checkpoints/msctx_natural_best.pt`（step 2400，659,512 参数；同 exp13 MS-Ctx 架构、同自然多轮数据、同短 harness 协议；不是 exp19 重训）**。exp15 ckpt 的 config/state_dict 与 exp13 `MSContextModel` 完全同构，exp19 `load_fast` 直接可加载（step 2400，τ_turns=[0.666,1.287,2.423,4.698,9.284,17.587]）。
- **Fast+Slow = fusion-only（未联合训练）**：`checkpoints/fast_slow_l3_seed20261218.pt`（=`slow_l3_both_seed20261218.pt`）= exp15 Fast ckpt + 本次 Slow ckpt；`prefix = fast_prefix(exp15) + slow_prefix(exp19)`；`BothSlowShuf` = fast own + slow 状态换成别的样本。因时间/CPU 争用**未训 Both**（原计划 700→100 步也未能执行），报告全部标注 fusion-only，不能读作“联合训练结果”。
- 条件：**C**（无历史无状态）；**Fast**（exp15 MS-Ctx；最近 ≤256 token 记忆的 6 档衰减注意力+EMA 读出）；**Slow**（只给慢 L3 读出）；**SlowShuf**（错慢状态，循环错位 offset 7）；**SlowZero**（零状态 + own query）；**FastSlow**（fusion-only 相加）；**BothSlowShuf**（fusion 里换慢状态）；**A**（完整原文历史 ≤16 轮/8k 预算）。**未跑**：FastShuf、生成小样、封存 test。
- 运行时：`SlowL3Runtime` 全部 `torch.no_grad()`；评估/生成均只前向，无在线 BP、无参数更新。

| 模型 | 可训练参数 | 训练步数 | 样本数 | epochs(数据-参数) | best dev NLL | 训练耗时 | 峰值显存(alloc) | best step |
|---|---|---|---|---|---|---|---|---|
| Slow-only | 2,445,352 | 150 | 600 | 0.057 | 2.8341 | 522.5s | 8.29GB | 150 |

- 训练后 Slow（Slow-only ckpt）学到的 τ_messages：[0.768, 1.555, 3.0449, 6.1699, 12.2062, 24.3434, 48.8902, 97.4409]（τ_turns：[0.384, 0.7775, 1.5224, 3.085, 6.1031, 12.1717, 24.4451, 48.7204]；α/message：[0.72805, 0.47432, 0.27994, 0.14962, 0.07866, 0.04025, 0.02025, 0.01021]）。
- Fast+Slow 联合版里慢 L3 学到的 τ_messages：[0.768, 1.555, 3.0449, 6.1699, 12.2062, 24.3434, 48.8902, 97.4409]（τ_turns：[0.384, 0.7775, 1.5224, 3.085, 6.1031, 12.1717, 24.4451, 48.7204]）；快弦 τ_turns：[0.666, 1.287, 2.423, 4.698, 9.284, 17.587]。

## 4. 评估协议

- 同一冻结 Qwen、同一短中性 system prompt、同一产品 chat template（`build_prompt`）与 gold+`<|im_end|>\n` target；C/A/前缀条件仅区别在：原文历史（A）、无历史（C/前缀条件）、soft-prefix 6 槽（Fast/Slow/FastSlow/Shuffled/Zero）。
- 主指标：teacher-forced **reply-token NLL**（越低越好）与 PPL；附 all-token NLL、fact-span NLL（合成）。配对 bootstrap：按行重采样 2,000 次、token 加权；ΔNLL=a−b（负=a 更好）、95% CI、P(a 更好)（含 0 计 0.5）。
- 长程切片：`eval_natural_long`（long_dep）、`eval_natural_val` 中 n_pairs≥6 / ≥7 子集；合成 recall：greedy `max_new_tokens=32`，alias/strict 命中率；自然生成：低风险子集（risk_flags 空 + topic∈{成长,职场,行为,自我,社会,人际}，仅用于展示与自动重叠统计，不参与训练过滤），生成条件是 C/Fast/Slow/FastSlow/SlowShuf/A。

## 5. 结果（Qwen 冻结，真实链路；由 `results/eval_main_seed20261218.json` 自动生成）

> **读法提醒**：Fast = exp15 `msctx_natural_best.pt`（2400 步）；Slow = exp19 150 步短训；**FastSlow = fusion-only（exp15 Fast + exp19 Slow 相加，未联合训练）**；SlowShuf = 另一条样本的慢状态；SlowZero = 零状态+own query；BothSlowShuf = fusion 里换慢状态。C/A 无 prefix；A 给完整原文历史。

### 5.1 自然 held-out `eval_natural_val` (n=160)

| 条件 | n | reply tok | NLL(reply) ↓ | PPL(reply) | ΔNLL vs C | NLL(all) | NLL(fact) |
|---|---|---|---|---|---|---|---|
| C | 160 | 5341 | 3.8516 | 47.07 | 0 | 3.6492 | — |
| Fast | 160 | 5341 | 2.9617 | 19.33 | -0.8899 | 2.8061 | — |
| Slow | 160 | 5341 | 2.9839 | 19.76 | -0.8677 | 2.8269 | — |
| SlowShuf | 160 | 5341 | 2.9836 | 19.76 | -0.8680 | 2.8266 | — |
| SlowZero | 160 | 5341 | 3.0224 | 20.54 | -0.8292 | 2.8630 | — |
| FastSlow | 160 | 5341 | 3.0315 | 20.73 | -0.8201 | 2.8706 | — |
| BothSlowShuf | 160 | 5341 | 3.0319 | 20.74 | -0.8197 | 2.8709 | — |
| A | 160 | 5341 | 3.4787 | 32.42 | -0.3729 | 3.3056 | — |

（Shuffled/Zero 对照：SlowShuf/SlowZero/FastShuf 均只改状态/记忆或 query 条件；FastSlow vs BothSlowShuf 隔离联合模型中慢状态的贡献。）

### 5.3 合成事实 `eval_synth32` (n=32)

| 条件 | n | reply tok | NLL(reply) ↓ | PPL(reply) | ΔNLL vs C | NLL(all) | NLL(fact) |
|---|---|---|---|---|---|---|---|
| C | 32 | 237 | 3.4857 | 32.65 | 0 | 2.8338 | 5.3040 |
| Fast | 32 | 237 | 2.1319 | 8.43 | -1.3538 | 1.6798 | 2.7679 |
| Slow | 32 | 237 | 2.7065 | 14.98 | -0.7792 | 2.1465 | 4.3019 |
| SlowShuf | 32 | 237 | 2.7104 | 15.04 | -0.7754 | 2.1496 | 4.3100 |
| SlowZero | 32 | 237 | 2.7786 | 16.10 | -0.7072 | 2.2008 | 4.3094 |
| FastSlow | 32 | 237 | 2.8291 | 16.93 | -0.6566 | 2.2518 | 4.4418 |
| BothSlowShuf | 32 | 237 | 2.8294 | 16.93 | -0.6564 | 2.2518 | 4.4396 |
| A | 32 | 237 | 1.2534 | 3.50 | -2.2323 | 1.0657 | 0.3169 |

（Shuffled/Zero 对照：SlowShuf/SlowZero/FastShuf 均只改状态/记忆或 query 条件；FastSlow vs BothSlowShuf 隔离联合模型中慢状态的贡献。）

### 5.4 合成旧事实 `eval_fact_long` (fact_age>=2, n=64)

| 条件 | n | reply tok | NLL(reply) ↓ | PPL(reply) | ΔNLL vs C | NLL(all) | NLL(fact) |
|---|---|---|---|---|---|---|---|
| C | 64 | 428 | 3.5568 | 35.05 | 0 | 2.7787 | 6.7362 |
| Fast | 64 | 428 | 0.6188 | 1.86 | -2.9380 | 0.4765 | 0.7356 |
| Slow | 64 | 428 | 2.4227 | 11.28 | -1.1341 | 1.8722 | 4.8281 |
| SlowShuf | 64 | 428 | 2.4195 | 11.24 | -1.1373 | 1.8698 | 4.8255 |
| SlowZero | 64 | 428 | 2.5340 | 12.60 | -1.0228 | 1.9540 | 4.8830 |
| FastSlow | 64 | 428 | 2.5057 | 12.25 | -1.0511 | 1.9378 | 4.8953 |
| BothSlowShuf | 64 | 428 | 2.5079 | 12.28 | -1.0489 | 1.9396 | 4.8946 |
| A | 64 | 428 | 1.1836 | 3.27 | -2.3732 | 0.9673 | 0.1791 |

### 5.6 自然 val 子集（reply NLL）

| 子集 | n | C | Fast | FastShuf | Slow | SlowShuf | SlowZero | FastSlow | BothSlowShuf | BothFastShuf | A |
|---|---|---|---|---|---|---|---|---|---|---|---|
| long_dep | 88 | — | 3.0453 | — | 3.0644 | 3.0646 | 3.1088 | 3.1145 | 3.1150 | — | 3.5389 |
| n_pairs>=6 | 96 | — | 3.0229 | — | 3.0401 | 3.0402 | 3.0828 | 3.0923 | 3.0926 | — | 3.5267 |
| n_pairs>=7 | 48 | — | 3.1148 | — | 3.1686 | 3.1710 | 3.2136 | 3.2292 | 3.2305 | — | 3.5271 |
| all | 160 | — | 2.9617 | — | 2.9839 | 2.9836 | 3.0224 | 3.0315 | 3.0319 | — | 3.4787 |

### 5.7 配对 bootstrap（reply NLL 差，a−b；负=a 更好）

| 数据集 | 比较 | n | ΔNLL | 95% CI | P(a 更好) | 相对 b | 95% 显著 |
|---|---|---|---|---|---|---|---|
| eval_natural_val | Slow-Fast | 160 | +0.0222 | [+0.0033, +0.0418] | 0.009 | +0.75% | 是 |
| eval_natural_val | FastSlow-Fast | 160 | +0.0698 | [+0.0490, +0.0919] | 0.000 | +2.36% | 是 |
| eval_natural_val | FastSlow-Slow | 160 | +0.0476 | [+0.0376, +0.0579] | 0.000 | +1.60% | 是 |
| eval_natural_val | Slow-SlowShuf | 160 | +0.0003 | [-0.0012, +0.0015] | 0.363 | +0.01% | 否 |
| eval_natural_val | Slow-SlowZero | 160 | -0.0385 | [-0.0469, -0.0307] | 1.000 | -1.27% | 是 |
| eval_natural_val | FastSlow-BothSlowShuf | 160 | -0.0004 | [-0.0022, +0.0013] | 0.693 | -0.01% | 否 |
| eval_natural_val | A-Slow | 160 | +0.4948 | [+0.4337, +0.5572] | 0.000 | +16.58% | 是 |
| eval_natural_val | A-FastSlow | 160 | +0.4472 | [+0.3833, +0.5107] | 0.000 | +14.75% | 是 |
| eval_synth32 | Slow-Fast | 32 | +0.5746 | [+0.3431, +0.8146] | 0.000 | +26.95% | 是 |
| eval_synth32 | FastSlow-Fast | 32 | +0.6972 | [+0.4930, +0.9127] | 0.000 | +32.70% | 是 |
| eval_synth32 | FastSlow-Slow | 32 | +0.1226 | [+0.0551, +0.1880] | 0.001 | +4.53% | 是 |
| eval_synth32 | Slow-SlowShuf | 32 | -0.0038 | [-0.0102, +0.0026] | 0.864 | -0.14% | 否 |
| eval_synth32 | Slow-SlowZero | 32 | -0.0720 | [-0.1541, -0.0027] | 0.979 | -2.59% | 是 |
| eval_synth32 | FastSlow-BothSlowShuf | 32 | -0.0002 | [-0.0070, +0.0066] | 0.518 | -0.01% | 否 |
| eval_synth32 | A-Slow | 32 | -1.4531 | [-1.6857, -1.2466] | 1.000 | -53.69% | 是 |
| eval_synth32 | A-FastSlow | 32 | -1.5757 | [-1.7989, -1.3782] | 1.000 | -55.70% | 是 |
| eval_fact_long | Slow-Fast | 64 | +1.8039 | [+1.6491, +1.9754] | 0.000 | +291.53% | 是 |
| eval_fact_long | FastSlow-Fast | 64 | +1.8869 | [+1.7263, +2.0673] | 0.000 | +304.94% | 是 |
| eval_fact_long | FastSlow-Slow | 64 | +0.0830 | [+0.0449, +0.1234] | 0.000 | +3.42% | 是 |
| eval_fact_long | Slow-SlowShuf | 64 | +0.0032 | [-0.0019, +0.0085] | 0.103 | +0.13% | 否 |
| eval_fact_long | Slow-SlowZero | 64 | -0.1113 | [-0.1689, -0.0547] | 1.000 | -4.39% | 是 |
| eval_fact_long | FastSlow-BothSlowShuf | 64 | -0.0022 | [-0.0077, +0.0028] | 0.809 | -0.09% | 否 |
| eval_fact_long | A-Slow | 64 | -1.2391 | [-1.4033, -1.0947] | 1.000 | -51.15% | 是 |
| eval_fact_long | A-FastSlow | 64 | -1.3221 | [-1.4824, -1.1778] | 1.000 | -52.76% | 是 |
| eval_natural_val::long_dep | Slow-Fast | 88 | +0.0192 | [-0.0101, +0.0504] | 0.103 | +0.63% | 否 |
| eval_natural_val::long_dep | FastSlow-Fast | 88 | +0.0693 | [+0.0349, +0.1058] | 0.000 | +2.27% | 是 |
| eval_natural_val::long_dep | FastSlow-Slow | 88 | +0.0501 | [+0.0350, +0.0671] | 0.000 | +1.63% | 是 |
| eval_natural_val::long_dep | Slow-SlowShuf | 88 | -0.0002 | [-0.0021, +0.0017] | 0.585 | -0.01% | 否 |
| eval_natural_val::long_dep | Slow-SlowZero | 88 | -0.0444 | [-0.0568, -0.0328] | 1.000 | -1.43% | 是 |
| eval_natural_val::long_dep | FastSlow-BothSlowShuf | 88 | -0.0005 | [-0.0026, +0.0018] | 0.641 | -0.01% | 否 |
| eval_natural_val::long_dep | A-Slow | 88 | +0.4745 | [+0.3883, +0.5592] | 0.000 | +15.48% | 是 |
| eval_natural_val::long_dep | A-FastSlow | 88 | +0.4244 | [+0.3342, +0.5148] | 0.000 | +13.63% | 是 |


#### 人工可读小样（本轮未跑生成；见 §8 未跑项）


## 6. CPU 涌现保留探针：原生慢状态能否保留旧事实（无 Qwen 权重；hash token embedding；独立代理模型，不是本次 Qwen 训练 ckpt）

协议：exp13 合成事实对话；训练 12,000 条（fact turn + 随机 0/1/2/3/4/6/8 轮 filler）；验证 600 条 × age {0,1,2,4,6,8} 轮；模型=SlowL3Model（hidden=128, K=8×48=384 状态）+ 128 维分类头，预测 fact 标签（4 类头，name 38 / pref 40 / plan 40 / entity 52；chance≈0.024）；token 嵌入为固定 hash 表（**不加载 Qwen 权重**）。这是保留探针，不是生成测试。

| 条件 | age0 | age1 | age2 | age4 | age6 | age8 |
|---|---|---|---|---|---|---|
| slow_l3 | 0.958 | 0.963 | 0.963 | 0.965 | 0.958 | 0.960 |
| multi_fixed | 0.962 | 0.958 | 0.958 | 0.960 | 0.962 | 0.962 |
| single_tau | 0.963 | 0.953 | 0.955 | 0.957 | 0.957 | 0.952 |
| last_turn（slow_l3 只喂最后一轮） | 0.958 | 0.018 | 0.013 | 0.028 | 0.023 | 0.027 |
| shuffled（换另一条的 slow_l3 状态） | 0.027 | 0.025 | 0.027 | 0.028 | 0.027 | 0.028 |
| chance | 0.024 | 0.024 | 0.024 | 0.024 | 0.024 | 0.024 |

学到的 τ（消息 / 轮）：

- slow_l3: τ_messages=[0.823, 0.425, 0.895, 1.676, 9.436, 25.322, 48.374, 94.222]（τ_turns=[0.411, 0.212, 0.448, 0.838, 4.718, 12.661, 24.187, 47.111]）；train loss last50=0.1355
- multi_fixed: τ_messages=[0.75, 1.5, 3.0, 6.0, 12.0, 24.0, 48.0, 96.0]（τ_turns=[0.375, 0.75, 1.5, 3.0, 6.0, 12.0, 24.0, 48.0]）；train loss last50=0.1766
- single_tau: τ_messages=[8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0, 8.0]（τ_turns=[4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0, 4.0]）；train loss last50=0.1881

**解读**：① 慢状态把事实保留到 8 轮之后（slow_l3 0.958–0.965）——不是只靠最后一轮；② last_turn 在 age≥1 即掉到 chance（0.018–0.028），说明需要跨轮状态；③ shuffled 接近 chance，说明**代理模型**的信息在状态内容里；④ 这个 ≤8 轮探针里 multi_fixed/single_tau 也 95–96%，说明**该探针不足以证明多档 τ 的必要性**（单 τ=8 消息在 16 消息后仍有 ~e^-2 残留，分类头可解码）；多档 τ 的价值要看真实 Qwen 长程 NLL/事实召回（§5）；⑤ **注意与真实 Qwen 短训 ckpt 的差别**：代理模型状态被读出有效利用（shuffled 掉到 chance），而真实 Qwen 150 步 ckpt 的 Slow≈SlowShuf（§5）→ 状态内容是否被读出利用是训练出来的，不是架构自动保证；⑥ 该探针到 8 轮基本不忘（保留过强），形状不像人类；人类式涌现遗忘需下一轮按 ROUTE §3.5–3.7 从低幅→高互换/失序/干扰机制做。

## 7. 接口 / 持久化 / 闭环（`src/slow_l3.py`、`INTERFACE.md`、`src/test_slow_l3_state.py`）

- 自测：**29/29 PASS**（ckpt `slow_l3_seed20261218.pt`，trained ckpt 已跑 29/29；详见 `results/state_interface_test.json`）。
- 模型参数：2,445,352；状态 384 维（8×48）；prefix 形状 [6, 2048]；τ_turns=[0.384, 0.7775, 1.5224, 3.085, 6.1031, 12.1717, 24.4451, 48.7204]（trained step=150 学到的值，与初值几乎相同）。
- CPU 延迟：update_message **0.267 ms/条**（20-token 消息）、update_turn 0.541 ms、readout 0.168 ms、save_state 0.989 ms、load_state 0.741 ms（单进程 CPU；GPU 延迟在卡空后补测，见 `results/gpu_latency.json` 若存在）。
- 已验证：`update_turn==user+assistant`、确定性、原状态不被 mutate、pad mask 不变性、bf16 输入容差（maxdiff 1.5e-4）、save/load 精确一致、load 后继续 4 轮 maxdiff 0、**24 轮长对话中途 save→load→续跑**与不间断一致（maxdiff 0，n_messages=48）、reset 归零、新进程重新加载 OK、运行时 state_dict 逐项不变、输出无 grad、错误 schema 拒绝。

- 接口/集成：见 `INTERFACE.md`（ckpt 字段、`SlowL3Runtime` 用法、产品 `generate(prefix_ids+prefix_delta)` dummy 6 slot 接法、Fast+Slow 相加、`state_vec` 384 维供 exp17 StringCore、save/load/reset、重放历史）。exp17 已 vendor `surge_string/vendor/slow_l3_exp19.py` 并接入（untrained 时 prefix gate=0）；**训练版 ckpt 已落盘 `slow_l3_seed20261218.pt`（trained=true, step=150），exp17 适配器会自动加载**；`fast_slow_l3_seed20261218.pt` 为 fusion-only（慢部分可被 `SlowL3Runtime` 加载，但联合训练未做，不能据此宣称融合增益）。`ForgettingL3`/`forgetting.py` **不在** exp17/产品接口内（仅事后诊断，未接入）。
- 闭环保留：慢状态不影响产品文件；root/exp17 只读加载 ckpt；`SlowL3State` 为 384 float + 计数（~2KB），可按对话落盘/续跑；shuffle 对照=换另一对话 state。

## 8. 失败 / 限制 / 诚实边界

- **本轮短训 + fusion-only，结论边界严格**：Slow-only 仅 150 步（Fast 为 2400 步），Slow 历史截为最近 16 消息 × 64 token；Fast+Slow 是 fusion-only 未联合训练；Fast-only/Both 未另训。**核心负结果**：Slow≈SlowShuf（所有数据集 NS）、SlowZero 仅差 0.04–0.11、FastSlow 比 Fast 差 → 慢状态内容尚未学到样本特异信息，Slow 相对 C 的增益主要来自 query 条件读出+非零状态泛化偏置。不得把 Slow 的 C 增益读作“慢状态记住了上下文”。
- **A 不是本协议的干净上限**：自然 val 上 A 3.479 比 Slow 2.984/Fast 2.962 差（但好于 C 3.852）；synth32 上 A 1.253 明显最好；fact_long 上 Fast 0.619 < A 1.184 < Slow 2.423。短中性 harness prompt + 直接拼 ≤16 轮历史在自然对话上反而干扰冻结 Qwen；后续需统一 A 的 prompt 协议（或产品真实 system prompt）再复测。
- **生成小样 / synth recall / 封存 test 未跑**：GPU 窗口（~12 分钟）被训练 150 步（522s）与自然 NLL eval（384s；CPU 争用）吃掉；`eval_natural_test` 保持封存未读；无 recall/人工可读生成样例，不能对生成质量下结论。
- **遗忘曲线未达成/未验证**：未加任何 R 门控/固定衰减；CPU 探针 age0–8 保留 0.958–0.960（基本不忘，非人类形状）；真实 Qwen 下 Slow≈SlowShuf → fact 保留也不是样本特异慢状态带来的；`forgetting.py`/`FORGETTING.md` 仅为事后诊断对照，不是机制层、未接入。
- **数据不干净**：exp_full unfiltered 含敏感/危机内容（评估集 risk_flags 任一比例见 §2 表）；本报告只报聚合统计；不做安全结论。
- **慢状态容量小**：384 维 × 2.45M 参数，不可能记住长对话所有细节；它只能保留“对下一句有用的压缩倾向/少量事实”；合成事实 recall 与自然长程 NLL 的增益（若有）都是小规模 pilot，不等于“长记忆已解决”。
- **A 是上限参照**：A 拿原文历史；Slow/Fast 不给原文历史。目标不是必赢 A；Slow 若不如 Fast/C 或只对长程子集有用，按实数报告并诊断（容量/训练步数/数据分布/读出/τ 初始化/失败模式）。
- **统计**：自然评估 n=160、long_dep n=88、synth32 n=32、fact_long n=64；CI 有宽度；单 seed 主结果（若补 seed 2 会标注）；dev 只有 128 条；ckpt 选择/早停有一定噪声。
- **评估协议差异**：prefix 条件不给原文历史但给 current 文本；Fast 记忆来自 token embeddings（不经过 Qwen 上下文编码），与 exp13/exp15 协议一致；A 的历史用同一 `build_prompt`（≤16 轮）；快/慢 prefix 数量 6 槽对齐，A 无 prefix。
- **慢状态输入**：本次训练/评估慢编码只看最近 16 条消息（8 轮），每消息只取前 ≤64 token（数据里保留 16 轮/192 token）；旧轮/长消息尾部信息可能丢；注意力池化为单头（`W_pool 2048→64`），容量有限。
- **测试封存**：`eval_natural_test` 仅最终一次；若时间不足未跑会明确写“未跑”，不用 test 调参。
- **多 seed / 消融**：主 seed 20261218；若 GPU 窗口不足，seed 2、A 长历史上限、慢状态容量/τ 初始化消融未跑会在 §10 明确列出。

## 9. 与 exp13 / exp15 / exp17 的关系

- exp13 D（MS-Ctx）：受控合成 recall 0.719、exp9 自然 OOD NLL 3.774 vs C 3.212（训练于纯合成，OOD 失败）；其 6 档 τ 是**读出端衰减核**。exp19 的 Slow 是**独立递归状态**；本报告 Fast 基线直接用 **exp15 `msctx_natural_best.pt`**（exp13 同架构、同自然多轮数据、2400 步；与 exp15 主结果同源，不另训、不混用 exp13 合成-only ckpt）。
- exp15（MS-Ctx v2 / 自然多轮快上下文）：其读出是快弦方向；本报告 Fast 基线与 fusion 的快弦部分**直接使用 exp15 `checkpoints/msctx_natural_best.pt`（step 2400）**；`prefix=fast(exp15)+slow(exp19)` 同为 6×2048 soft-prefix（fusion-only，未联合训练）。
- exp17：统一 StringCore 已 vendor exp19 慢 L3 接口；训练版 ckpt 已就绪：`slow_l3_seed20261218.pt`（slow-only, trained=true, step=150）；`fast_slow_l3_seed20261218.pt`（fusion-only；SlowL3Runtime 加载顶层慢部分 + `fast` 子 dict 加载 exp15 快弦）。**如实标注**：本轮 Slow≈SlowShuf（状态内容无样本特异增量）、Slow 略差于 exp15 Fast、fusion 不叠加；exp17 接入后应先验证 `trained=true`/6→12 槽生效，再报告实际贡献。

## 10. 下一步（按本轮负结果 + 用户 20:43 涌现遗忘口径）

1. **先解决 Slow≈SlowShuf**（状态内容没被读出利用）：(a) 更长训练（≥1000–2000 步、多 seed）与更大 batch；(b) 让慢状态成为唯一跨轮载体——加 state-only 读出（query 不进读出或仅作门控）、对比 shuffled 状态的辅助损失/状态重构辅助目标（fact/主题/旧轮内容）、读出容量与初始化调整；(c) 恢复完整慢历史（≥16 轮、128–192 token/消息）与 τ 先验/log-spaced 正则（不按 Ebbinghaus 拟合）；(d) 慢/快**真正联合训练**（本轮 fusion-only 不叠加）；(e) 慢状态输入改用 Qwen 末层隐状态/摘要或保留 token 多槽池化，提升事实保真。
2. **涌现遗忘/保留（不是外挂公式）**：按 `ROUTE_2026-12-18_FLUCTUATION_FIELD.md` §3.5–3.7，从低幅→高互换概率→失序→更难关联→更低幅的机制出发；训练数据里加入干扰轮、重复激活（复习=再编码）、时间间隔/轮距课程；用真实 Qwen 在延迟后测旧事实/伙伴保留率与生成准确率，Ebbinghaus 仅事后形状参考；本轮 CPU 探针显示 ≤8 轮基本不忘（保留过强），真实 Qwen 下 SlowShuf≈Slow → 需先让状态可读，再谈遗忘曲线形状。
3. **A 协议复测**：统一/更贴近产品的 system prompt 与 A 的历史格式（本轮短中性 harness 下 A 在自然对话反而比 prefix 差）。
4. **生成/封存 test/多 seed/延迟**：补合成事实 greedy recall、自然低风险生成样例、封存 `eval_natural_test`（仅一次）、seed 2/3、GPU 延迟与显存、长对话（100+ 轮）稳定性。
5. **产品闭环（root）**：慢状态 update 挂到每轮 user/assistant、按对话 save/load、重启续跑；先用原生慢状态（**无 R 门控**）做 A/B；`forgetting.py` 仅事后诊断，不接入。

## 11. 文件与复现

- 代码：`src/slow_l3.py`、`src/fast_msctx.py`、`src/common.py`、`src/build_data.py`、`src/train_slow_l3.py`、`src/eval_slow_l3.py`、`src/cpu_proxy_slow.py`、`src/test_slow_l3_state.py`、`src/summarize.py`、`src/make_report.py`、`src/fake_runtime.py`。
- 数据：`data/`（`train_natural.jsonl`, `train_synth.jsonl`, `dev_*`, `eval_*`, `manifest.json`, `DATA_CARD.md`）。
- ckpt：`checkpoints/slow_l3_seed20261218.pt`（Slow-only, trained, step 150）、`checkpoints/fast_slow_l3_seed20261218.pt`（= `slow_l3_both_seed20261218.pt`，**fusion-only**）、`checkpoints/slow_l3_untrained.pt`（占位）、`checkpoints/slow_l3_meta.json`；Fast-only 未在 exp19 训练（Fast 基线 = exp15 `msctx_natural_best.pt`）。
- 结果：`results/eval_main_seed20261218.json`、`results/summary_main_seed20261218.md/.csv`、`results/interpretation_main_seed20261218.md`、`results/train_slow_l3_seed20261218_summary.json`、`results/cpu_proxy_slow_long.json/.md`、`results/state_interface_test.json`；诊断：`FORGETTING.md`、`results/forgetting_analysis.json`、`results/forgetting_curves_for_m6.json`；`results/eval__fake_*.json` 为 fake 管线冒烟（无意义）。**未生成**：`results/eval_gen_*.md/.json`（生成未跑）、sealed test 结果。
- 复现：`python src/build_data.py` → Slow 训练 `python src/train_slow_l3.py --mode slow --out checkpoints\slow_l3_seed20261218.pt --max-steps 150 --eval-every 25 --patience 10 --batch 4 --device cuda` → `python src/make_fusion_ckpt.py`（fusion-only）→ `python src/eval_slow_l3.py --tag main_seed20261218 --datasets eval_natural_val,eval_synth32,eval_fact_long --conditions C,Fast,Slow,SlowShuf,SlowZero,FastSlow,BothSlowShuf,A --no-gen --ckpt-fast <exp15 msctx_natural_best.pt> --ckpt-both checkpoints\fast_slow_l3_seed20261218.pt --batch 8 --device cuda` → `python src/summarize.py` → `python src/make_report.py`；CPU 代理 `python src/cpu_proxy_slow.py --steps 1500 --batch 48 --n-train 12000 --lr 2.5e-3 --threads 3 --tag cpu_proxy_slow_long`；接口自测 `python src/test_slow_l3_state.py --ckpt checkpoints\slow_l3_seed20261218.pt`；遗忘诊断 `python src/run_forgetting_analysis.py`。

---
_生成时间：2026-12-18 21:09:42；tag=main_seed20261218。_
