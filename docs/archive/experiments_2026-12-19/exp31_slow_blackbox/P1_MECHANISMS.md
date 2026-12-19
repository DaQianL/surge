# exp31_slow_blackbox — P1 机制报告（黑盒慢状态 + 慢涨落 + soft gates + soft-token 对齐接口）

> 2026-12-19 12:06–12:20；**CPU-only，单进程 2 线程；未训练任何 MLP/参数（无优化器步）；未加载 Qwen（无前向/反传）；未使用手写 tone/策略/11act 标签；未改 product、未删数据、未读任何封存 test。**
> 依据：`docs/design/TRAINING_OBJECTIVES_FAST_SLOW.yaml`（P1 + `soft_gate_polarization`）、`SLOW_BLACKBOX_AND_ALIGNMENT.md`、`ARCHITECTURE_ROLES.md`。旧 `exp31_slow_affect` 已 SUPERSEDED，未用于开训。
> 代码：`src/slow_blackbox.py`（机制+接口+slow_mod）、`src/diagnose_p1.py`（诊断）、`src/diagnose_gaps.py`（事件强度/多 τ 惯性）、`src/diagnose_slow_mod.py`（slow_mod 六量）、`src/content_leak_scaffold.py`（内容泄漏反向探针脚手架）、`src/test_slow_blackbox.py`（31 项单测）、`src/extract_qwen_features.py`（P2 前向/cache 脚本，dry-run；未加载 Qwen）。结果：`results/p1_diagnostics.json`、`trajectories.jsonl`、`h_units.npz`、`p1_gaps_extra.json`、`p1_slow_mod.json`、`p1_slow_mod_trajectories.jsonl`、`content_leak_probe.json`、`p1_unit_test.json`。日志：`logs/`。P2 计划：`P2_PLAN.md`。

## 0. 一句话
P1 黑盒慢机制跑通并可复现：**12 通道×64=768-d 慢状态、12 档 τ 0.25–128 轮不塌缩且梯度连通（仅 dummy backward 检查、未更新）；消息事件/惯性/慢涨落；无消息自主 tick（安静 idle 衰减、冥想自驱动/更大步动与相位、auto 软混合）；同 current 不同历史/打乱顺序/置零 h_slow 均有非零差（L2 0.159–0.755；重复=0）；状态+torch.Generator 持久化重启同进程/新进程最大差 0.0；h_slow→6×2048 soft tokens（float32、范数 1、slot 不塌缩），注入协议 [6+L,2048] 自检通过；soft gates raw/effective 两套，effective gain=3 时 tone/content 的 high-conf 均 100%、middle-band 0%（raw 分别为 72.09%/16.28%、middle 1.16%），无 clip/硬切；**slow_mod 六量接口已暴露**（gain_a/noise_amp/med_I/attention_temp/swap_rate ∈[0.5,2.0]，trigger_bias∈[−1.5,1.5]），quiet/med 六量方向全符合、随模式/状态变化（med−quiet：gain +0.757、noise −0.727、med_I +0.810、attn +0.629、swap −0.660、trigger +1.633）。**负结果/边界**：① P1 输入特征与 gate/slow_mod 权重是**未训练的占位实现**（非 Qwen 特征、非学习头）；② 内容泄漏反向探针显示固定随机状态**严重携带历史内容**（full-history topic probe **ridge 1.0 / kNN .875** vs zero .125/.054、shuffled .196/.143）；**正交化后 ridge top4 .625/top6 .25 看似下降，但 cosine kNN 在 orth top4/top6 状态上仍 .875/.911 → 正交只去掉线性类均值方向，内容仍非线性可恢复；ridge-only 会假通过，orth 不是足够修复**；P2/P3 必须多探针族（ridge+kNN+RBF/MLP）+ 内容对抗/正交/低秩瓶颈/残差目标；③ 无 Qwen direct 语气测试（P1 不做，等 GPU 窗口）；④ 冥想与安静从同一起点的终点漂移距离相近（1.436 vs 1.376），主要差异在范数/步动/相位/噪声/门控/slow_mod，不是终点方向；⑤ slow_mod 对 fast 场的实际影响/整弦 tick/触发标定/消息-自思竞争归 fast P1 实现 + P2 联合验证（PENDING）。

## 1. 机制与配置（`src/slow_blackbox.py`）
### 1.1 状态与参数账
- 状态 `h ∈ R^{12×64}` = **768-d**；每通道独立时间常数 `τ_k`（轮）；`α_k = 1−exp(−dt/τ_k)`。
- `τ_init`（12 档 log-spaced，0.25–128 轮）：`[0.25, 0.441, 0.777, 1.3705, 2.416, 4.26, 7.5115, 13.244, 23.3515, 41.1735, 72.596, 128.0]`；对应单轮 `α=[0.98168, 0.89644, 0.7239, 0.51793, 0.33894, 0.20922, 0.12465, 0.07273, 0.04192, 0.02399, 0.01368, 0.00778]`；clamp 配置边界 [0.125, 512] 轮；**max/min=512、12 个全不同、非塌缩**。
- 参数账（`param_account`）：**可训练仅 `log_tau` 12 个**（P1 未训练，无 optimizer step）；其余全为**固定随机 buffer**（未学习占位）：`qwen_proj` 2048→64（131,072）、`drive_proj` 64→768（49,152）、`omega` 12、soft-token 占位头 `sw1` 768→128（98,304）+ `sw2` 128→6×2048（1,572,864）+ bias 12,416、slow_mod 固定投影 `mod_proj` 768×6（4,608）→ **buffers 1,868,428 floats ≈ 7.47MB**；无 content head / 无 LM head（硬 token 路径 `hard_token_head_reserved=None` 仅预留）。
- 输入：P1 占位 **64-d 确定性轻特征** `light_features(text, role)`：signed char 2/3-gram crc32 哈希 60 桶 + 4 维通用表面线索（role、log 长度、问号、感叹号）；**不是手写 tone/策略/情绪标签**，不含词典/语义标签；`step_message(features=...)` 同时接受 **2048-d 冻结 Qwen 特征**（经固定 `qwen_proj` 投影到 64-d；P1 用随机 2048-d 占位向量验证路径，不加载 Qwen）。
- 动力学（每 tick；`dt=1` 默认；全部软权重，无硬阈值分支）：
  - 事件 drive：`drive = tanh(W_drive x_unit)`；`event_strength = 1 − exp(−||x_raw||)` ∈ (0,1)；
  - 模式软权重：`w_msg = σ(−4.0 + 6.0·msg_control + 1.5·(event_strength−0.5)·msg_control)`；`p_med = σ(−3.0 + 6.0·med_control)`；`w_m = w_msg·0.92`，`w_q=(1−w_msg)(1−p_med)·0.70`，`w_md=(1−w_msg)p_med·0.55`；`w_sum=w_m+w_q+w_md`；`α_eff = α·w_sum`；
  - 目标：`drive`（消息）/ `0`（安静 baseline）/ `self_drive = 0.55·sin(phase) + 0.25·tanh(h)`（冥想/auto 自驱动）；`target = (w_m·drive + w_md·self_drive)/w_sum`；
  - 惯性/衰减：`h ← (1−α_eff) h + α_eff target`；慢通道 α 小 → 高惯性/慢积累；
  - 慢涨落（OU 型）：`noise_std = [noise_quiet(1−p_med)+noise_meditation·p_med+noise_event·event·w_msg]·sqrt(1−(1−α_eff)²)`；`noise_quiet=0.035, noise_meditation=0.085, noise_event=0.010`；`h += noise_std·ε`（`ε~N(0,1)`，`torch.Generator` 固定）；
  - 相位：`phase ← phase + ω·dt·(0.15+0.85·p_med)`；`ω_k=2π/(8·sqrt(τ_k/median τ))`（慢通道周期更长）；安静时相位缓慢、冥想时快速；
  - **软 L2 约束**：`h ← h·R/sqrt(R²+||h||²)`，`R=3.0`（光滑饱和，`||h||<R`；**不是 clip/硬阈**）；暴露 `h_slow = h/||h||`（768-d 单位向量）。
  - **无消息自主 tick**：`tick(kind="quiet_idle"|"meditation"|"auto")`；`auto` 的 `med_control = σ(1.6·(energy−0.35)+1.0·(phase_act−0.45))` 由状态自生成；`n_messages` 不增；全部通过软权重混合（quiet 仍有 4.7% med 成分、med 仍有 4.7% quiet 成分、message 仍有 ~9% 非消息成分）。
- 持久化：`save_state/load_state` 保存 `h/phase/prev_h/counters/last_event/last_mode_probs/last_gate/RNG state/tau`；`torch.Generator` 状态随 state 保存；新进程继续一致。

### 1.2 输出与对齐接口
- `state_vector(state)` → L2 单位 `h_slow` [768]（numpy float32）；`state_summary(state)`（范数/energy/Δ/phase/gate/模式软权重）。
- `soft_tokens(state)` → **`[K=6, 2048]` float32**，Qwen 输入 embedding 空间；固定随机占位头（未训练、非语义前缀）：`z=GELU(h_flat·W1+b1)`，`raw=z·W2+b2`，按 slot L2 归一 × `soft_token_norm=1.0`。**P1 只验证 shape/dtype/范数/可注入，不宣称语义/被 Qwen 用上。**
- `build_inputs_embeds(soft_tokens, text_embeds)`：`[K,2048] + [L,2048] → inputs_embeds [K+L,2048]`、`attention_mask` 全 1（支持 batch `[B,K,2048]+[B,L,2048]→[B,K+L,2048]`）；**不加载 Qwen**，仅协议自检；Qwen hidden 常量 2048。
- 硬 token：LM head over Qwen vocab **P1 不实现，仅预留**（`hard_token_head_reserved=None`；无 tokenizer/Qwen 词表加载）。
- 行为读出：`h_slow` 与 `state_summary` 可直接给后续 behavior readout/诊断；P1 无 trained behavior head。

### 1.3 Soft gates（`soft_gate_polarization`；占位、未训练、无标签）
- `tone_logit = −2.8 + 8.0·event_strength + 2.0·energy + 2.0·change + 5.0·p_med` → **慢条件 gate**（该影响语气→高；安静/不影响→低）。
- `content_logit = −2.0 + 5.0·event_strength + 1.5·energy + 1.5·change − 2.0·p_med` → **内容保持 gate**（消息含内容→高，优先内容保持；冥想/安静→低）。
- `raw = σ(logit)`；`effective = σ(gate_gain·logit)`（默认 `gate_gain=3.0`，可配 2/3/4；软锐化，**无 clip、无硬切、无阈值切割**）；`inject_scale = eff_tone·(1−0.5·eff_content)`（候选软注入权重：tone 高则开，content 高最多压低 50%；语义/校准留 P2/P3）。`energy=1−exp(−||h||/R)`，`change=1−exp(−||Δh||/(0.35R))`。
- 注意：这些 gate 权重/输入是**未训练的启发式占位**（不是手写 tone 标签，也不是校准概率）；P1 只验证 soft gate 公式、两套数、两极化诊断与无硬切；P2/P3 用 MLP/校准再定。

### 1.4 slow_mod（fast 整弦耦合接口；P1 固定/可配映射，未训练，无内容注入）
- 接口：`slow_mod(state) -> dict`、`slow_mod_vector(state) -> np.float32[6]`；`state_summary(state)["slow_mod"]` 也带六量；供 fast `exp30.../string_coupled_p1.py` 直接 `import slow_blackbox` 调用（不改 slow 原接口/持久化/soft tokens）。
- 六量（`SLOW_MOD_NAMES`）：`gain_a`（场幅度增益/唤醒能量）、`noise_amp`（涨落噪声/探索）、`med_I`（冥想自抬升强度）、`attention_temp`（注意力锐度）、`swap_rate`（换手/重组倾向）∈ **[0.5, 2.0]**；`trigger_bias`（自发开口/候选偏置）∈ **[−1.5, 1.5]**。全部 sigmoid 软映射（无硬阈值/无 clip/无 0/1 硬开关）；不含 fact/gold/内容。
- 映射（P1 未训练占位，可配）：`r = 1.5 · (h_unit @ mod_proj)`（固定随机 `mod_proj`，seed 20261221）；`z_* = w_p·(p_med−0.35) + w_e·(energy−0.35) [+ w_ev·event] + r_i`；`scale = 0.5+1.5·σ(z)`；`trigger_bias = −1.5+3.0·σ(1.4·z_trig)`；权重见 `cfg.mod_weights`（P2 可改为学习小头；P3 可反调）。
- 语义方向（预注册软假设，P2 联合 fast 验证，不宣称已成事实）：meditation → `gain_a/med_I/attention_temp/trigger_bias` 高、`swap_rate/noise_amp` 低；quiet → `noise_amp/swap_rate` 高（探索/换手）、`gain_a/med_I/trigger_bias` 低；message → 近 quiet 但 event 抬高 trigger/attn。注意：slow 自身 OU 噪声是 meditation 高，而 `slow_mod.noise_amp`（发给 fast 的探索噪声）是 quiet 高、meditation 低——两者是不同对象，不矛盾；P2 用 fast 场统计验证该映射是否合理。

## 2. 诊断实测（`src/diagnose_p1.py`，2 线程 CPU，2.1s；`results/p1_diagnostics.json`）
### 2.1 消息事件（8 条 user/assistant 文本；无标签）
- `event_strength` 0.628–0.778；`w_msg` 0.899–0.918；`p_med` 0.0474；`α_eff` 随 τ 不同。
- `||h||` 1.398→1.620（软界 3.0 内）；单步 `Δh` 1.347–1.530（均值 **1.4436**）；`tone_eff`≈1.0，`content_eff`≈1.0（消息含内容→内容保持 gate 高）；`inject_scale`≈0.5（content gate 最高压 50%）；`raw_norm` 稳定无爆炸。

### 2.2 无消息 tick：安静 vs 冥想 vs 自主软混合（从同一消息后状态起，24 ticks；`n_messages` 均保持 8）
| 指标 | quiet_idle | meditation | auto（软混合） |
|---|---:|---:|---:|
| `||h||` 均值 / 结束 | 0.843 / 0.867 | **2.067 / 1.911** | 1.764 / 1.861 |
| 单步 `Δh` 均值 | 0.697 | **3.106** | 2.024 |
| 相位推进 mean(abs) rad | 4.83 | **24.36** | 17.38 |
| `p_med` 均值（范围） | 0.0474 | 0.9526 | 0.629（0.575–0.666） |
| `tone_eff` 均值 | **0.036** | **1.000** | 0.9998 |
| `content_eff` 均值 | 0.048 | 0.0054 | 0.0192 |
| `inject_scale` 均值 | 0.035 | 0.997 | 0.990 |
| 起点总漂移 L2 | 1.376 | 1.436 | 1.392 |
- 方向一致：**安静**从 1.544 衰减到 ~0.84（范数均值），步动小、相位慢、tone gate 低；**冥想**自驱动 sin 相位+状态回馈，范数均值 2.07、步动 3.1、相位快、tone gate 高、content gate 低；**auto** 介于两者、`p_med` 由状态自生成（0.575–0.666），无消息也演化且 `n_messages` 不变。`phase_act` 安静/冥想接近（0.679 vs 0.676）→ 只用 `|sin|` 区分不了；已改用 `p_med`/energy/change 进 gate（见 §2.6）。**负/边界**：三者终点距起点 L2 相近（1.38–1.44），冥想与安静主要差在能量/步动/相位/噪声/门控而非终点方向；quiet 首步 Δ 较大（从 1.54 衰减到 0.8），`mean_step_delta` 含初始衰减。

### 2.3 历史/顺序/置零敏感（同一 current、同一 seed；`current="今天有点累，但还是想把事情做完。"`）
| 对比 | cos | L2 |
|---|---:|---:|
| A 支持性历史 vs B 冲突历史 | 0.9520 | **0.3098** |
| A 支持性 vs C 日常话题历史 | 0.9545 | **0.3018** |
| A 原始顺序 vs A 打乱顺序（perm `[2,0,3,1,5,4]`） | 0.9873 | **0.1592** |
| A 完整历史 vs 零历史（仅 current） | 0.7150 | **0.7550** |
| B 冲突历史 vs 零历史 | 0.7263 | 0.7399 |
| A vs A 重复（确定性） | 1.0000 | **0.0000** |
| A 打乱 vs 零历史 | 0.7474 | 0.7108 |
- 不同历史/顺序/置零 → h_slow 均有**非零**差（最小 L2 0.1592）；同输入重复=0；同 current 不同历史可区分。**边界**：仅 3 组人工构造的占位历史文本 + 合成顺序打乱；真实长对话/语义差异幅度未测；未做 Qwen 语气 direct。

### 2.4 重启一致性
- 状态在 2 消息 + 2 quiet + 2 meditation + 1 auto + 1 message 后保存；续跑 12 步混合（quiet/auto/message/meditation）；**同进程 reload 最大绝对差 0.0**；**新进程（subprocess）reload 最大绝对差 0.0**；`allclose(1e-6)=True`；RNG state 随 state 保存/恢复。
- 说明：完全确定性（CPU float32 + 固定 seed + Generator state）；跨机器/不同 torch 版本未测。

### 2.5 τ 可学性/不塌缩（未训练）
- 12 档全不同、log-spaced、ratio=512；`log_tau` 为唯一可训练参数。
- 梯度检查（仅一次 dummy 前向+backward；**无 optimizer、无参数更新**；`param_unchanged=True`）：`log_tau_grad = [0.002716, −0.005518, −0.023779, 0.009569, −0.020943, −0.006013, 0.005450, −0.011510, 0.007257, −0.003792, −0.002439, −0.004269]`，`sum|g|=0.103255`，**12/12 非零** → τ 与损失梯度连通，P2/P3 可学；P1 未调任何 τ。`alpha` 见 §1.1。
- 负/边界：P1 没有训练，所以“训练后不塌缩”未验证；只证明初始不塌缩 + 梯度连通 + 配置可调。

### 2.6 Soft-token 与注入自检（不加载 Qwen）
- `soft_tokens(h_slow)`：**shape [6, 2048]，float32，finite=True**；slot 范数 `[1,1,1,1,1,1]`（`soft_token_norm=1.0`）；slot 两两 cos 均值 0.0051（min −0.0453 / max 0.0515）→ 不塌缩；两次调用 max diff 0.0。
- 注入：`[6,2048] + [5,2048] → inputs_embeds [11,2048]`、`attention_mask.sum()=11`、`prefix_len=6`、`text_len=5`、dtype float32、finite；batch `[2,6,2048]+[2,5,2048]→[2,11,2048]`，mask `[2,11]`。
- 未来 2048-d 冻结 Qwen 特征路径：随机 2048-d 向量输入被接受（固定 `qwen_proj` 2048→64；state norm 1.43）；**未加载 Qwen、未调用 tokenizer/embedding**。硬 token `hard_token_head_reserved=None`（未实现）。
- 负/边界：soft tokens 是**固定随机占位头**输出，**无语义/未经 Qwen 验证**；P1 只证明对齐接口形状/协议；"对齐 ≠ 底座用上"，direct 测试在 P2（GPU）。

### 2.7 Soft gate 两极化诊断（86 个诊断状态样本：8 消息 + 24 quiet + 24 med + 24 auto + 6 历史变体；无标签）
| 设置 | tone high-conf% (≤.1 or ≥.9) | tone middle-band% [.3,.7] | tone 熵（归一） | content high-conf% | content middle-band% | content 熵 |
|---|---:|---:|---:|---:|---:|---:|
| raw (gain=1) | 72.09 | 1.16 | 0.3316 | 16.28 | 1.16 | 0.6474 |
| effective gain=2 | 91.86 | 0.00 | 0.1389 | 72.09 | 0.00 | 0.3026 |
| **effective gain=3（默认）** | **100.00** | **0.00** | 0.0627 | **100.00** | **0.00** | 0.1288 |
| effective gain=4 | 100.00 | 0.00 | 0.0270 | 100.00 | 0.00 | 0.0531 |
- raw 统计：tone mean 0.7733（min 0.2349 / max 0.9974）；content mean 0.3325（min 0.1384 / max 0.9711）；raw 分布较宽、未锐化；effective=σ(gain·logit) 仅软锐化（**无 clip/硬切/阈值删除**），gain=3 时两类 gate 均 **high-conf 100%、middle 0%**（达到 pilot 参考 ≥85%/<10%；gain=2 时 content 仍 72.09%，gain=4 更极端）。**raw 的 high-conf 只有 72.09%/16.28%**——raw 未达 85%，这是预期/诚实记录：raw 是未训练启发式占位；effective 锐化把它拉开，**不是靠裁剪制造**；P2/P3 需用校准/MLP 让 raw 也可信（当前 raw 无标签校准，不能报 ECE/Brier 真值）。
- 分场景 gate 均值：message tone_raw .995/eff 1.0，content_raw .959/eff 1.0，inject .500；quiet .249/.036，content .269/.048，inject .035；meditation .992/1.0，content .149/.005，inject .997；auto .948/1.0，content .211/.019，inject .990；history .997/1.0，content .970/1.0，inject .500。
- `inject_scale = eff_tone·(1−0.5·eff_content)`：mean 0.6459、std 0.4185、min 0.0276、max 0.9979、q50 0.9886（消息/历史=0.5，安静=0.035，冥想/auto≈0.99）→ 软、非硬切、保留非零；语义（content gate 高是否应该把 tone 注入减半而不是清零）待 P2 direct 校准。
- 负/边界：gate 是**未训练启发式**，无标签所以无 "正确 gate"；raw/effective 两极化是机制诊断，不等于“Qwen 语气真的被控制”；`inject_scale` 目前不是已验证的注入协议。

### 2.8 内容泄漏反向探针脚手架（`src/content_leak_scaffold.py`，1.7s）
- 合成占位内容语料：8 个内容话题（苹果/火车/海边/钢琴/雪山/咖啡/猫/数学），22 对话/话题=176 对话；每对话 3 轮历史只提该话题词 + 同一中性 current「今天过得怎么样？」；占位内容标签=topic id（**合成内容 token 标签，不是手写 tone/策略/情绪标签**）；按对话 120 train / 56 test；ridge 探针从 `h_slow`（768-d 单位）→ topic one-hot；**不训练 slow 模型、不加载 Qwen**。
| 探针输入 | 测试 acc | 说明 |
|---|---:|---|
| full history 的 h_slow | **1.0000** | 固定随机状态几乎完美保留历史话题 → **内容泄漏严重（P1 占位输入/动力学未做内容抑制，预期）** |
| zero history（仅同一中性 current） | 0.1250 | = 多数类/8 类机会；zero-history 状态两两 cos=1.0（仅 current 相同） |
| shuffled history（换别话题历史） | 0.1964 | 目标话题不可恢复（接近机会） |
| 正交化（去掉 top-2 内容方向，重拟合） | 0.8750 | 方向有效但仍高 |
| 正交化 top-4（ridge） | **0.6250** | ridge 降 0.375；但同状态 kNN 仍 .875（见下）→ 不能判解决 |
| 正交化 top-6（ridge） | **0.2500** | ridge 接近机会；但同状态 kNN 仍 .911 → **ridge-only 假通过** |
| **cosine kNN（full history）** | **0.8750** | 非线性探针族；full 内容也非线性可恢复（ridge 1.0 → kNN .875） |
| **cosine kNN（zero / shuffled）** | 0.0536 / 0.1429 | 对照仍接近机会 |
| **cosine kNN（orth top-2 / top-4 / top-6）** | **0.8214 / 0.8750 / 0.9107** | **关键负结果：top6 线性 ridge 降到 .25，但同一状态上 kNN 仍 .911 → orth 只移除线性类均值方向，内容并未消失；不能只看 ridge，orth 不够** |
- `leak_delta = full − shuffled = 0.8036`；`orth_reduction_r4 = 0.375`；**但 12:25 补测 kNN 修正了结论**：`orth top6` 的 ridge .25 只是线性探针下降；同一 orth 状态上 cosine kNN **.9107**（比 full kNN .875 还高）→ **内容仍强可恢复；正交化单独不足以修复泄漏，orth 不是“接近解决”**；脚手架能检出泄漏，但**必须 ridge+kNN+（可选 RBF/MLP）+ full/zero/shuffled 消融一起看**。P1 固定随机状态本身不是内容无泄漏的（light features 直接进 drive；无对抗/正交/瓶颈约束），P2/P3 必须把多探针+内容对抗/正交/低秩瓶颈/残差目标+direct 内容保持一起做；P2 预审见 `P2_PLAN.md` §3.3。本探针标签是合成占位 topic，不代表真实事实/语义；当前只证明管线与基线，不证明真实数据零泄漏。
- 反思：full history 1.0 也部分因为词表/特征在历史中简单重复；真实对话内容泄漏程度需在 P2 真实数据/冻结 Qwen 隐状态上复测。
- 特征空间基线（`feature_baselines`，非 h_slow）：current-only 轻特征→topic acc **0.125**（=多数；current 全同）；history-mean 轻特征→topic acc **1.000**（内容在输入里，固定状态把它带过去）。即：探针不是靠 current 蒙对，是 h_slow 真带了历史内容；P2 的 current-only/zero 对照应同样使用真实 current 文本特征而不是只看 neutral。

### 2.9 补测：事件强度对比 & 多 τ 惯性/衰减（`src/diagnose_gaps.py` → `results/p1_gaps_extra.json`，CPU，<1s）
- **事件强度对比**（同一起点，仅换消息文本；无标签）：neutral「嗯，今天还好，就那样吧。」vs intense「我真的快撑不住了，所有人都讨厌我，我好难过，好想消失！」：`event_strength` 0.7578→**0.8498**（+0.092）；`raw_norm_after` 1.5197→**1.5497**（+0.030）；`tone_raw` 0.9967→0.9984；`content_raw` 0.9663→0.9783；`Δh` 1.2976 vs **1.2663**（intense 反而略小 −0.031，因 drive 方向不同/占位轻特征无情感语义）；`w_msg` 0.9158 vs 0.9259（均软）。→ **事件响应存在但只在 event_strength/energy/gate 的软变化上；P1 轻特征不保证强语义事件带来更大状态跳变；P2 换真实冻结 Qwen 特征后需重测**（记为 PENDING；不硬造）。
- **多 τ 惯性/衰减**（8 条消息后 12 quiet ticks）：逐通道消息后范数 `[0.801,0.624,0.699,0.546,0.511,0.370,0.261,0.232,0.145,0.116,0.096,0.061]`（τ 从 0.25→128 递增）；quiet 12 后保留率 `[0.324,0.467,0.380,0.491,0.586,0.772,0.834,1.004,1.179,1.284,1.211,1.578]`；**corr(log τ, retention)=0.9761**；**corr(α, norm after messages)=0.954** → 快通道响应大/衰减快，慢通道响应小/保留多（慢端 retention>1 由 OU 噪声+自驱动维持；不是硬阈值）；quiet 总范数 1.5439→首 tick 0.9814→tick12 0.8008；步间 cos 均值 0.6749（安静仍有 OU/慢漂移，不是冻结）。
- 说明：P1 快慢通道时间尺度分离**实测成立**（τ 与 retention 0.976）；但这是**固定随机 drive/噪声下**的机制验证，未经训练；P2/P3 训练后 τ 是否仍不塌缩/保留分层需复测（PENDING）。

### 2.10 slow_mod 六量诊断（`src/diagnose_slow_mod.py` → `results/p1_slow_mod.json`、`p1_slow_mod_trajectories.jsonl`；CPU，0.05s）
六量在 message / quiet_idle / meditation / auto 下**随状态与模式真实变化**（非固定常量）；下表为 8 消息轨迹 / 24 ticks 的均值（std/min/max/轨迹见 JSON）：
| 场景 | gain_a | noise_amp | med_I | attention_temp | swap_rate | trigger_bias |
|---|---:|---:|---:|---:|---:|---:|
| message（8 条） | 1.022 | 1.465 | 0.986 | 1.057 | 1.463 | −0.179 |
| quiet_idle（24 ticks） | 0.967 | 1.511 | 0.960 | 1.026 | 1.488 | −0.600 |
| meditation（24 ticks） | **1.725** | **0.784** | **1.770** | **1.655** | **0.828** | **+1.033** |
| auto（24 ticks） | 1.508 | 0.999 | 1.545 | 1.463 | 1.034 | +0.586 |
| **med − quiet** | **+0.757** | **−0.727** | **+0.810** | **+0.629** | **−0.660** | **+1.633** |
- 方向检查：`gain_a↑, noise_amp↓, med_I↑, attention_temp↑, swap_rate↓, trigger_bias↑`（med 相对 quiet）**6/6 符合预注册软方向**；auto 介于 quiet/med 之间（`p_med` 0.575–0.666）；message 的 trigger −0.179 高于 quiet（event 抬高）。
- 变化性/边界：overall std（全部轨迹）`gain_a .323 / noise .312 / med_I .351 / attn .269 / swap .283 / trigger .668`；quiet/med 内 tick 间 std 0.01–0.06（随状态缓慢变化，非冻结）；确定性 max diff 0.0；全部在范围内、finite；无硬切。**quiet/med 终点漂移相近（1.436 vs 1.376）的真实数字保留**；slow_mod 的 quiet/med 差异是软映射方向，**不是 fast 场效果**（P2 联合验证）。
- 同 current 不同历史（A 支持 vs B 冲突）：slow_mod L2 差 **0.0218**（med_I −0.013、attention +0.009、trigger −0.015；h_slow cos .952）——**可测但幅度小于模式差（0.63–1.63）**；如实报：P1 固定映射对历史差异较不敏感；P2 学习头/更大 r_scale/耦合验证。
- 负结果/边界：slow_mod 映射是固定随机投影+启发式权重（无训练、无标签），方向是预注册假设；未与 fast 场联合运行；同 current 不同历史的 slow_mod 差偏小；P2 需学习头 + fast 场统计 + `p_speak` 联合验证；P3 反调；整弦 tick/触发/消息-自思竞争归 fast P1。

## 3. 单测（`src/test_slow_blackbox.py`，**31/31 PASS**，`results/p1_unit_test.json`）
覆盖：768/12×64、τ 12 档 0.25–128/ratio 512、仅 τ 可训练、buffer 非参数、消息状态形状/软界、软模式权重 (0,1)、event (0,1)、无消息 tick 不改 message count、冥想能量 > 安静 1.15×、安静衰减、冥想相位 > 3× 安静、auto 软混合、历史差/顺序差/重复=0、保存-加载继续完全一致、soft tokens 6×2048/float32/finite/范数/不塌缩/确定性、注入 2D/3D、2048 特征路径、硬 token 预留、gate∈[0,1] 且 eff=σ(gain·logit)、无硬切；**slow_mod 6 键/范围内/quiet vs med 六方向/历史敏感非零/确定性/非常量**（31 项）。  
**未覆盖**：真实 Qwen 注入前向/生成、跨机重启、长轨迹（数百 tick）数值稳定性、训练后 τ 是否塌缩/漂移、真实数据内容泄漏、gate 语义/校准。

## 4. 资源与边界
- 单进程、CPU、`torch.set_num_threads(2)`；无 GPU 调用；无 Qwen 加载；诊断 2.1s、内容探针 1.7s、slow_mod 诊断 0.05s、单测 <1s；状态 768 + buffers **1,868,428** floats (~7.47MB)；无大数组；估计 RSS 远 <1GB（未插桩峰值 RSS：Start-Process 退出后 PeakWorkingSet 返回 0，不谎报具体 MB）；运行前后 free virtual 22.59GB→20.36GB（其他进程波动），无 OOM/内存 guard 触发。
- 未做：不训任何 MLP/soft-token head/gate；不改 product；不删数据/检查点；不读封存 test；无手写 tone/策略/11act 标签；未做 Qwen direct 生成/语气测试（P2，等 GPU 窗口/root 排期）。
- 未定/待 P2/P3：gate 权重/raw 校准、content 对抗/正交（GRL/投影/瓶颈）、真实对话+冻结 Qwen 特征（2048-d）输入、soft-token 头训练（6–10M）、LM head 硬 token 对照、direct 注入生成 + 独立 judge + 内容保持 + 人评小样、τ/惯性/噪声/事件响应反调、长 tick 稳定性、多 seed。

## 5. 复现
```powershell
cd D:\SurgeMind\experiments\exp31_slow_blackbox
$env:PYTHONUTF8="1"; $env:PYTHONIOENCODING="utf-8"; $py="D:\SurgeMind\.venv\Scripts\python.exe"
& $py -m py_compile src\slow_blackbox.py src\diagnose_p1.py src\content_leak_scaffold.py src\test_slow_blackbox.py
& $py src\test_slow_blackbox.py --threads 2            # 31/31 checks -> results/p1_unit_test.json
& $py src\diagnose_p1.py --threads 2                   # -> results/p1_diagnostics.json, trajectories.jsonl, h_units.npz, _restart_*
& $py src\content_leak_scaffold.py                     # -> results/content_leak_probe.json
& $py src\diagnose_gaps.py --threads 2                # -> results/p1_gaps_extra.json
& $py src\diagnose_slow_mod.py --threads 2            # -> results/p1_slow_mod.json + trajectories
& $py src\leak_mitigation_sim.py                       # CPU toy pre-review -> results/leak_mitigation_sim.json
```

## 6. P1 欠账 / 缺口清单（用户 2026-12-19 12:20 提醒 + YAML `P1.known_gaps_from_prior_rounds`；不许静默跳过）
> 口径：**P1 能补的已补并给数字/负结果；补不完的明确 PENDING 到 P2–P4，不宣称已完成。**

| # | 欠账项（用户 12:20 / YAML） | P1 状态 | 证据 / 数字 | 缺口 / PENDING（P2–P4） |
|---|---|---|---|---|
| ① | 无消息自主慢涨落；quiet vs meditation 不同驱动/噪声/相位；无硬阈值 | **已覆盖** | `P1_MECHANISMS.md` §2.2：24 ticks 无消息、`n_messages` 不变；quiet 范数 .843/步动 .697/相位 4.83 rad/p_med .047；meditation 2.067/3.106/24.36/0.953；auto 1.764/2.024/17.38/0.629（.575–.666）；三者全软混合 | P2 真实 Qwen 特征/训练后复测；冥想/安静终点漂移相近（1.436 vs 1.376）——差异在范数/步动/相位/噪声/门控，不硬造；长轨迹（数百–数千 tick）稳定性与长程漂移 PENDING |
| ② | 多 τ 慢通道不塌缩；旧 exp23 τ 几乎没动；报告 τ 学动/重排/是否需 P3 调 | **部分覆盖（P1 未训练）** | τ 12 档 0.25–128 轮、全不同、ratio 512；`corr(log τ, retention)=0.976`、`corr(α, norm_msg)=0.954`；梯度检查 12/12 非零（dummy backward，**无 optimizer/无更新**）；旧 exp23 8 τ 几乎未动；旧 exp27（content 错角色）用 lr×10 后 1350 步从 0.25–128 → 0.34–52 并重排 | **PENDING**：P1 无训练，**不能报“τ 已学动/重排”**；P2/P3 需报告训练后 τ init→final、移动>5%/20%、重排/顺序、是否塌缩；若不动→P3 调 tau_lr_mult/初值/噪声/惯性；P1 只保证可学（梯度连通）+可配+初始不塌缩 |
| ③ | 历史/顺序/反事实敏感；h_slow→K×2048 soft-token 对齐协议（占位头只验 shape/注入，不训） | **已覆盖** | §2.3：A/B/C 历史 L2 0.310/0.302；A 打乱 0.159；A 零历史 0.755；重复 0；§2.6：`[6,2048]` float32 范数 1/slot cos .005，注入 `[11,2048]`/batch `[2,11,2048]`，2048-d 特征路径；硬 token reserved | **PENDING**：真实长对话/冻结 Qwen 特征上的历史/反事实差异幅度；soft-token 头训练（6–10M）与语义/被底座用上；硬 token LM head/最近邻对照；direct 生成语气（P2，等 GPU） |
| ④ | 内容泄漏探针：slow 不应预测 fact/gold；shuffled/zero/current-only 对照 | **脚手架已覆盖；P1 结果=严重泄漏（负结果；orth ridge 下降但 kNN 仍 .91）** | §2.8：合成占位 topic 176 对话；full h_slow **ridge 1.000 / kNN .875** vs zero .125/.054、shuffled .196/.143、current-only 特征 .125、history-mean 特征 1.000；orth top2/4/6 ridge .875/.625/.25，**但 kNN .821/.875/.911 → orth 只骗线性探针，内容未消失**；leak_delta .804；CPU 预审 `results/leak_mitigation_sim.json` + P2 预注册门禁见 `P2_PLAN.md` §3.3 | **PENDING/P2 必做**：真实 fact/gold/实体内容（非合成占位 topic）泄漏探针，换真实冻结 Qwen 特征；**多探针族（ridge+kNN+RBF/MLP）+ full/zero/current-only/shuffled 消融**，门禁 G1（full−shuffled Δacc≤.05 且 95%CI 上界≤.05，ridge 与 kNN 同过；R²/fact 同）与 G2（style 残差仍可预测）同时满足；训练内 GRL+正交+低秩瓶颈+内容残差 target；**GRL/orth 可能只混淆或伤风格，必须独立探针+消融+direct guard 验证**；不把事实当 slow 目标；不达→报负结果/换 rank/λ/瓶颈 |
| ⑤ | 软 gate 两极：语气条件→高/内容保持→低；raw/effective、high-conf%/middle-band%/熵；不硬切/clip | **已覆盖（占位启发式；raw 未达 85%）** | §2.7：raw tone 72.09%/middle 1.16%/熵 .332；raw content 16.28%/1.16%/.647；**effective gain=3 均 100%/0%**（tone 熵 .063、content .129）；gain2 91.86%/72.09%；gain4 100%/100%；`inject_scale` mean .646/std .419/min .028/max .998；无 clip/硬切 | **PENDING/P2**：raw gate 只有 72.09%/16.28%，**不能靠 gain=3 锐化冒充校准**；P2 需训练/校准 gate（黑盒自监督目标：tone gate←full vs zero/shuffled 的 Δstyle；content gate←content-risk/泄漏探针；BCE+Brier/ECE+middle-band 正则）；无标签所以 P1 不报真 ECE；`inject_scale` 语义（content 高是否减半/清零）待 direct 调 |
| ⑥ | 消息事件 + 惯性 + 衰减 + 事件响应；状态重启一致 | **已覆盖** | §2.1：8 消息 event .628–.778、w_msg .899–.918、Δh 均值 1.444、范数 1.40–1.62；§2.9：intense vs neutral event_strength .850 vs .758、raw_norm +.030，但 Δh 1.266 vs 1.298（方向依赖）；逐通道 corr(α,norm)=.954、corr(logτ,retention)=.976；§2.4 重启同/新进程 **0.0** | **PENDING**：语义强事件（冲突/安慰/危机）在真实 Qwen 特征下是否产生更大/方向一致的状态响应（P2 重测）；长轨迹稳定性；跨机/跨 torch 版本重启；P2 训练后惯性/τ 复测 |
| ⑦ | 自由/黑盒、不手写 tone/策略标签、不用 reply NLL/fact、不加载 Qwen；无硬阈值 | **已覆盖** | 全目录无手写 tone/策略/11act 标签参与训练或评估（仅合成占位 topic 作内容泄漏探针，明确非 tone 标签）；无 reply NLL/fact/state-probe/内容目标；无 Qwen 加载/前向/反传；无 optimizer/训练；全部 sigmoid/软饱和/软权重；单测 25/25 | **PENDING**：P2 真实 Qwen 特征（只前向缓存、不反传）；P2 训练 6–10M soft-token head/状态编码（允许但 P1 不做）；是否/如何加 LLM 教师/judge（可选，带内容锚）；P2 训练后仍须无手写标签/无 reply NLL/fact |
| ⑧ | 与 fast 耦合/消息 vs 自思竞争/direct/integrator/产品留 P2–P4；**slow_mod 六量给 fast 整弦耦合** | **slow 侧接口已覆盖；整弦/触发/竞争归 fast P1；P2–P4 PENDING** | §1.4 + §2.10：`slow_mod` 六量（gain_a/noise_amp/med_I/attention_temp/swap_rate/trigger_bias）已实现并暴露 `slow_mod/slow_mod_vector/state_summary`；quiet/med 六方向 6/6 符合、随模式/状态变化（med−quiet +0.757/−0.727/+0.810/+0.629/−0.660/+1.633）；同 current 不同历史 L2 0.0218；无内容注入 | **fast P1（fast-scale-v2/exp30 `string_coupled_p1.py`）**：整弦自主 tick、slow_mod→fast 场调制、p_speak 触发标定/候选/链长/冷却、消息 vs 自思软竞争；**P2 联合验证**：同 fast 输入/历史不同 slow 状态→场幅度/冥想/换手/p_speak 分布差（报差/CI/分布）、内容不恶化、slow_mod 学习头；direct 生成语气+独立 judge+内容保持+人评；integrator 仅在 direct 不足时另案；产品 P4。P1 不冒领整弦/触发/耦合效果 |

### 6.1 来自 exp22 v2 / exp24 / exp23 / exp19 / 文献核查的其它 prior-round 缺口（与 slow P1 的关系）
- **fast/field 侧**（幅度–频率/swap/再绑/覆盖/侧抑制/RIF/干扰/异质耐久/长尾/savings/复习间隔等）：属 fast P1（fast-scale-v2 / exp30/exp24 线），**slow P1 未做、也不宣称覆盖**；见 YAML `known_gaps_from_prior_rounds.fast` 与 fast 报告。
- **exp24 未跑/产品 field 无竞争可塑性/回归**：fast/产品线 P3–P4，PENDING；slow P1 不改 product。
- **exp22 v2**：RIF 行为弱、savings 弱、无长尾、单 seed/天数未跑 → fast/field 线 PENDING；slow 的“冥想/安静/惯性”只做机制级无标签诊断，**不借用 exp22 的遗忘/曲线结论**。
- **天级/类人遗忘/连续自主思考**：P1 明确不宣称；无墙钟时间标定、无曲线公式、无 R 门控/FSRS；tick 仅轮/事件；P2/P3 如需真实间隔需另标定。
- **旧 exp23（slow v2）**：τ 几乎未动、Slow−SlowShuf 边际、内容角色错 → 只作历史/负结果；不用其内容 ckpt；P2 以黑盒目标重启。
- **旧 exp27（slow scale content）**：已停训/清理；错误方向文物；不复活 content 目标。
- **旧 exp31_slow_affect（手写 10 维 tone/5 策略/11act）**：SUPERSEDED；未开训；不作 P2 目标。

### 6.2 结论（P1 验收口径）
- P1 机制/接口/重启/soft tokens/注入/τ 可学性/自主 tick/历史顺序敏感/slow_mod 六量接口/单测 31/31 **成立**；欠账 ①③⑤⑥⑦ 有实测覆盖；② 只到“可学+初始不塌缩+时间尺度分层”，训练后 τ 行为 **PENDING**；④ 仅脚手架+合成占位（且暴露严重泄漏，负结果）；⑧ slow_mod 接口已交，整弦 tick/触发/消息-自思竞争/场效果按分工 **PENDING（fast P1 + P2 联合验证）**。
- 明确缺口交 P2：**raw gate 校准**（72.09%/16.28% 未达 85%）、**内容泄漏**（full ridge 1.000/kNN .875；orth top2 ridge .875、top6 ridge .25 **但 kNN .911 → orth 不够、ridge-only 假通过**；详见 `P2_PLAN.md` §3.3 预注册门禁 G1–G5）、**真实冻结 Qwen 特征**（换占位轻特征）、**soft-token 头/状态编码训练**、**direct 语气测试/内容保持/独立 judge/人评**、**训练后 τ/惯性/事件响应复测**；quiet/med 终点漂移相近如实报，不硬造。

### 6.3 YAML `user_reminder_12_20_string_gaps`（整弦耦合/触发）slow P1 分工对照
| 缺口（Spec/YAML） | slow P1 已做 | 归属 / PENDING |
|---|---|---|
| 整弦自主 tick（fast+slow 一起无消息演化，不 no-op；200–1000 tick；重启一致；无 Qwen） | slow 侧 `tick/autonomous_tick` 已实现并可单测/诊断（安静/冥想/auto；重启 0.0）；`slow_mod` 已暴露 | **fast P1 主实现** `string_coupled_p1.py`（耦合 slow_mod→fast.tick/触发）；P2 联合验收；slow 不冒领整弦效果 |
| slow→fast 耦合：6 软量调 fast 幅度/噪声/冥想/注意力/换手/触发；同 fast 输入不同 slow 状态→field 统计不同；内容不恶化 | 六量接口+固定映射+quiet/med/auto/message/同 current 不同历史诊断（§2.10）；无内容注入；P1 未跑 fast 场 | **fast P1 实现耦合**；**P2 联合验证**：same fast input different slow state→场统计/`p_speak` 差（报差值/CI/分布）、内容泄漏不恶化；P2 学 slow_mod 小头；P1 只是固定映射方向假设 |
| 触发概率/p_speak 标定：quiet 低/med 高/seeded/after-message 拉开；候选率/链长/冷却/间隔；消息 vs 自思软竞争（P(msg wins) 0.85–0.99 非 100%）；raw/effective 两极 | slow 侧提供 `trigger_bias` 与 `p_med` 软权重（quiet −0.600 vs med +1.033）、无硬阈值；P1 未实现 fast 触发/竞争 | **fast P1 主实现**（场 amplitude/attention/弥散/replay/候选/竞争/链长/冷却/预算）；P2/P3 联合调 slow_mod/trigger；slow P1 不报触发标定结论 |
| slow 自身 OU 噪声 vs 发给 fast 的 `noise_amp` | 明确区分：slow 内部 `noise_meditation .085 > noise_quiet .035`（冥想自身涨落大）；`slow_mod.noise_amp` quiet 1.511 > med 0.784（发给 fast 的探索噪声 quiet 高）；两者对象不同，文档/诊断已写明 | P2 用 fast 场统计验证 `noise_amp` 方向；不成立则 P3 反调映射 |
| 内容泄漏不因 slow_mod/耦合恶化 | P1 内容探针 full 1.000 已暴露（负结果）；slow_mod 不含 fact/gold/内容；无内容注入 | **P2 真实数据+Qwen 特征泄漏探针 + GRL/正交/瓶颈**；耦合后复测 fast 召回内容/泄漏不恶化；见 P2_PLAN §3–§6 |
| 与 direct/integrator/产品 | 未做（P1 红线） | P2 direct 小样（§6 P2_PLAN）；direct 不足才 integrator；产品 P4 |
