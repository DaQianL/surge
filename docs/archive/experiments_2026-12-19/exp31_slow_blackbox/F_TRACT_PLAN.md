# F_TRACT_PLAN — FiLM / gated residual 连续调制（经冻结 Qwen 下游反馈训练；exploratory；不更新 Qwen/LoRA；不做 85M；不读 test；不改 product；人评 PENDING；G4 仍 FAIL/Pareto）

## 0. 目标与口径
- **用户 15:42 批准**：1–2M FiLM/gated residual 连续调制，**经冻结 Qwen 下游反馈训练**（允许反传经过冻结 Qwen 到 adapter）；**不是硬指令/不是 8.5M/不更新/LoRA Qwen 权重**。
- 必须**控制信号来自慢状态/teacher 连续方向**，不是固定 tone code；如实区分 **FiLM-slow（h_slow 驱动）** 与 **FiLM-oracle（teacher 方向 c=±1/0 驱动）**；若 slow 对 warmth 弱，则只做 oracle 上界并如实报“slow-driven 未成立”。
- 约束：单 Qwen（fast 纯 CPU 不占卡）、GPU 时间盒 ~15–20min、CPU 单线程低优；不读 test/eval、不用 val direct prompts；teacher 89 对（train 73/heldout 16）可用；不改 product；人评 16 条 PENDING；G4 仍 FAIL/Pareto、content guard 外置；不硬 OOM（峰值<7.2GB、free virtual≥7GB；否则缩 seq/层/改缓存 hidden 近似并标注非完整 through-Qwen）。

## 1. 先做两个前置探针（不做则不做训练）
1. **slow→warmth probe（CPU/缓存；~3min）**：teacher v2 的 L16 last-orth 方向 `v`（warm−cold；delta 5.582）；在 cached **train 4000 / val 1200** 行上：`s_actual = z_reply @ v`；用 run6 P2SlowNet 的 `h_slow`/`style_pred → T_style` 投影到 v；train 拟合线性/ridge probe → val 1200 评估 **R² / corr / sign acc**；另报 teacher 对自身 warm/cold 投影 vs source 的分离（s_warm/s_cold/s_src）。**若 slow h/style_pred 对 warmth 轴 R²≈0/负 → 如实报“慢状态未携带 warmth 方向”→ 只做 oracle FiLM（Plan B 上界），不称 slow-driven。**（teacher 对所在行不在缓存 features，tone prompts 也不在缓存；不自欺“slow 驱动”；若 probe 有信号，再评估是否值得补特征，不硬凑。）
2. **显存/可训性 1 步探针（~2min）**：Qwen 2B 冻结（`requires_grad=False`）；**lower layers 0–15 no_grad**，L16 输出后接 FiLM（输入 c∈R¹ [+可选 h_slow]，bottleneck 32–64，输出 γ/β∈R²⁰⁴⁸，init 0=identity），**只反传 L17–L23 + norm + lm_head 到 adapter**；batch1、seq≤96/128；测 1 步前向+CE/backward 的 torch peak、nvidia、RAM free、步时；阈值 <7.2GB / free virtual≥7GB；不硬 OOM；不行则缩 seq/只 1 层/改缓存 hidden 近似（标注）。

## 2. FiLM 结构/参数（≤1–2M）
- 1 层（L16；可选加 L12）FiLM：`h' = h·(1+γ)+β`，`γ,β = MLP(c, [h_slow])`；bottleneck 32–64；零初始化（初始=base）；参数 ~0.3M（c-only 1 层）/ ≤1.2M（含 h_slow + 2 层）；Qwen 冻结、只优化 adapter。
- 控制 c：**oracle**：warm=+1 / neutral=0 / cold=−1（teacher 方向）；**slow**：若 probe 有信号，用 slow 投影/样式头预测 c_slow（需新特征则时间盒内只报计划/限制）；不把固定 tone 冒充 slow。

## 3. 训练（train 73 对；heldout 16 对只评估；GPU ~15–20min）
- 数据：每对 3 例：`(user prompt, source reply, c=0)`、`(user prompt, warm reply, c=+1)`、`(user prompt, cold reply, c=−1)`（teacher-forced；prompt mask；train-only）；可选只用 warm/cold 训练 + source 验证。
- loss：`CE(reply) + λ_kl·KL(base||film on reply tokens) + λ_style·MSE(h_film_last·v, s_target) + 小 gate/正则`；s_target=teacher reply 自身 base hidden 投影（warm/cold 不同）或 c·delta_norm（先者更贴 teacher 实际）；监控 loss/内容/风格/显存。
- 小网格：lr {1e-3, 3e-4}、steps {60–120}、bottleneck {32,64}、λ_kl {0.5,1}、λ_style {0.1,0.3}；先跑 1 个主配置（时间盒），验证集 16 对看提前停；不训 Qwen、不更新 Qwen 权重。

## 4. 评估（16 held-out tone prompts + 4 short guard；不碰 eval/test）
- 条件：**base / explicit_warm / explicit_cold**（复用 v2 已生成，同 prompts/同 greedy/eos/96+句停，可作参考）+ **FiLM-warm (c=+1)** / **FiLM-cold (c=−1)** / **FiLM-neutral (c=0)**（若 slow c 可用加 **FiLM-slow**）+ low-α steering 参考。
- auto：长度/eos/截断/template/事实/数字/char-F1 vs base；guard 4 条 fact/eos/len/F1/digits；**FiLM-warm 是重点**；额外验证 c 的连续性（c=+1 vs 0 vs −1 单调性）与不模板化。
- 盲评：**GLM-5.3 4 prompts/包全评 + doubao-seed-2.1 第二 judge**（盲序带 history；非人评）；候选含 base/explicit_warm/explicit_cold/FiLM-warm/FiLM-cold/FiLM-neutral（doubao 子集 base/explicit/FiLM-warm/FiLM-cold）；报 5 维均值、best_warmth、pairwise 差/胜率、长度分层；**重点 naturalness/内容/模板化**，不只看 warmth；人评 16 条 PENDING 不伪造。
- 判定：FiLM（slow 或 oracle）明显 > base 且 ≥/接近 explicit_warm、naturalness/content 不降（两 judge 至少不反向）、guard/长度/截断可控 → “FiLM 有稳定信号（experimental；人评 PENDING）”；否则如实收口：“FiLM pilot 无净增益/只学成固定暖模板/慢状态信号不足”；不产品、不读 test、不宣称 G4/人评；报告显存/推理开销（参数/每轮增量）。
- 交付：`F_TRACT_PLAN.md`、`F_TRACT_REPORT.md`、`results/f_tract/*`、P4_PLAN/STATUS/MANIFEST；先回计划/ETA/探针结果。
