# exp31_slow_blackbox — P3 PLAN（CPU 设计；不立即跑大训练；用 slow 头/探针指标反调机制 + 修 P2 四缺口）

> 状态：2026-12-19 12:55，**P2 尝试 1 结束（负结果：G1 FAIL / G4 FAIL / G2 仅 raw-lowrank run1 PASS / G5 PASS；direct/test 未跑）**。本文件为 **P3 计划（CPU 设计 + 下一轮小网格/验收）**，现在不跑 Qwen、不训大模型、不读 test；等 root 安排后续窗口。依据：`P2_REPORT.md`、`P2_PLAN.md` §3.3、`P1_MECHANISMS.md`、`TRAINING_OBJECTIVES_FAST_SLOW.yaml`（P3：用 MLP/direct 指标反调机制）、`P1_COUPLING_AND_TRIGGER_SPEC.md`。
> P2→P3 顺序：**P2 头/指标（style、泄漏探针、gate raw、slot、slow_mod、direct/judge）→ P3 反调慢机制参数与输入/正则 → P4 扩数据/参数/产品**。P3 不能用 test 调参；test 仅最终一次。

## 0. P2 交接：必须记住的 6 条事实（来自实测，不洗地）
1. **残差 style target 不可学**：`z_style`=z_reply 减去 content predictor（ridge on z_ctx/z_cur）后 top-64 PCs；ceiling 从 context 预测 val R² **−0.04~−0.12**（λ=10/100/1000 均负）；content predictor train R² .541 / val .159（过拟合）。→ P2_PLAN 原“残差化 z_style”primary **废弃/降为诊断**；run0 G2 FAIL（R² −.029/−.079/−.093，cos≈0；h pairwise cos mean .9915 近塌缩）。
2. **raw low-rank style 可学**：raw z_reply top-16 PCA；ceiling val R² .400（r8 .376 / r16 .400 / r32 .353）；run1（r16, orth 0, λ_adv .2, bn64, 12ep, lr 3e-3, h LayerNorm）：**G2 PASS**：full R² **.384/.289/.354**（ridge/kNN/RFF），cos **.636/.557/.620**；shuffled/current-only/zero 均负；full−max baseline **+.607/+.537/+.873**，显著。
3. **但 raw style 与内容纠缠 → G1 未过**：run1 content probes **full≈shuffled≈chance**（acc .494/.507/.503；hash R² −.127/−.141/−.172），**没有“full 比打乱历史更会泄漏内容”的证据**；但 full−current-only hash R² **+.1605（ridge）/+.4843（RFF）**，kNN full−shuffled Δacc +.0167 CI upper **.064>.05** → 严格门禁 FAIL。且 current-only baseline 的 RFF R² 极负（−.657/−1.56）使 Δ 被放大；**需要更公平 baseline + 更大 val dialogues + 信息量更足的内容标签 + 正对照**，才能区分“无泄漏”与“无信号/退化”。
4. **G4 raw gate 未校准**：run1 val raw tone high-conf 3.08%/mid 76.33%/Brier .268/ECE .103；raw content 0.5%/75.08%/.269/.122；eff(gain3) 仅 29.8%/34.7% high-conf、mid 35%/25%；train raw high-conf 2.88%/0.83%。根因：gate 仅 h→2 logits；y_tone/y_content 为 own-vs-donor Δstyle/Δhash 中位分裂（自监督 proxy，非人评真值）且与 h 相关弱/噪声大；**middle-band 惩罚用了 0.5·p(1−p)，把 raw 往中间推，方向反了**；BCE 退化为先验（raw mean≈.50/.38）。→ **P3/P2b 必修**：改用 middle-band **mass** 惩罚/对比/标签权重/先 pretrain + 校准，不能靠 gain/clip 冒充。
5. **slot 部分塌缩**：run1 soft tokens [6,2048] 范数 1、finite；slot 两两 cos mean .117、min −.817、**max .991**（run0 .998）→ 有槽近重复；需槽间去相关/正交损失、slot bias 初始化、温度/多样性监控。
6. **短历史窗口 + 小样本**：train 4000/94 dialogues、val 1200/29 dialogues；cap 256 下 kept history mean 2.42/2.35 轮（丢最旧 0.44/0.50）；单 seed；raw gate proxy；next-state loss 仅作辅助（未独立评）；slow_mod 学习头 25% 混合（med−quiet 6/6 方向主要由 75% P1 base 保证）；τ 11/12 移动 >5%、0 >20%（幅度小）。**direct/test 未跑**；人评 PENDING（不伪造）。旧 nohistory_BUG 归档不用。

## 1. P3 目标与原则
- **P3 = 反调机制**：用 P2 头/探针/门禁指标（不是手写标签）来调慢机制参数与输入/正则：τ/惯性/噪声/相位/自驱动/事件响应/慢界、slow_mod 映射（→fast 场）、输入特征（Qwen z_ctx/z_cur / light / 内容残差化方式）、bottleneck/orth/GRL、soft-token 槽、gate 校准。
- 原则：黑盒/自监督 + 探针；不手写 tone/策略/11act 标签；无 reply NLL/fact 主目标；无 Qwen 反传/训练；不硬切/clip 冒充；不拿 NLL/风格当内容/情绪成功；负结果如实；test 封存。
- 资源：P3 参数搜索用 **CPU/缓存特征 + 小模型**（每 run ~1–3min；特征不再重抽，除非换特征定义才需单 Qwen 窗口）；direct 用同 Qwen 串行（只在 G1/G2/G4 过 + root 排窗口）；不抢 fast 的 Qwen 窗口。

## 2. 必修 A：raw gate 校准（P3 首要；CPU 可做，不需要 Qwen）
### 2.1 目标与指标
- 目标（自监督、非人评真值）：`y_tone`、`y_content`；P2 run1 用 own-vs-donor 中位分裂（pos .50/.434），**噪声大/不可从 h 学**。
- **P3 候选目标**：
  1. **模型相对 Δstyle**：`Δstyle_t = ||\hat z_style(h_full) − \hat z_style(h_zero/shuf)||`（慢状态预测的 own vs 消融风格差；全由 slow 头生成，无 gold 泄漏；需在 train 上算并 z-score/分位）；高 = 历史真的改变风格，gate 应开；低 = 应关。对比“gold own-vs-donor Δ”（当前 proxy）。
  2. **content-risk（held-out）**：用**不同于训练对抗 probe 的 probe 家族**在 held-out split 上估计内容可预测性/Δcontent（full vs zero/shuffled）；或 direct guard/事实回召率；**标为自监督代理**；gate 与泄漏探针分开评估。
  3. 组合：`y_tone = z(Δstyle_model)`、`y_content = z(content_risk)`；软/硬 target 都试（soft sigmoid vs top/bottom 分位二值；pos rate 0.35–0.5，避免全 0/1）。
### 2.2 损失/校准（去 middle）
- `L_gate = BCEWithLogits(raw, y) + λ_mid · mean( [p∈[0.3,0.7]] mass ) + λ_ent · H(p)`：**middle-band 用 mass 惩罚（落在中段的样本比例/软指示），不要用 0.5·p(1−p) 推中间**；可加 **pairwise margin/对比**（高 target vs 低 target 的 logit 间隔）；class weight/pos_weight；label smoothing 小。
- 训练：**先 pretrain gate**（冻结 h 特征，仅 gate_head 训 5–20 epoch，快）→ 再联合微调；gate head 加宽/LayerNorm；logit 初始化/温度；lr 单独（gate lr 高 3–10×）；定期看 raw 分布。
- 校准：独立 calibration split（或 train 内 dialogue 切分）拟合 Platt/温度（只对 raw；不 clip）；报 raw/effective 的 high-conf%、middle-band%、熵、Brier、ECE（10-bin），**对 y_tone/y_content（自监督目标）**；另报与**人类可读**的 proxy 相关（如 Δstyle 分位）。
- **验收（P3b）**：raw tone & content 均 **high-conf ≥85%、middle-band <10%**（val；同时 train/cal）；effective 同报（gain 2/3/4，仅软锐化，不能代替 raw）；Brier/ECE 明显改善（如 raw Brier ≤0.15、ECE ≤0.08；对 proxy target）；不靠 clip/gain；若仍达不到 → 报“gate 目标不可学/需 direct 反馈/另设标签”，不伪装。
- 消融：BCE only / +mid-mass / +margin / +pretrain / +重定义目标 / gate 宽度；每种报告分布与校准。

## 3. 必修 B：slot 去相关/多样性（CPU；小改）
- 在 soft-token 损失加：
  - `L_slot_orth = mean_{i<j} cos(tok_i, tok_j)^2`（或 Gram 非对角 Frobenius）；`L_slot_orth` 权重 0.1–0.5；
  - slot bias/初始化去相关（每个 slot 固定随机偏置/正交初始化）；
  - 监控：slot 两两 cos mean/max/min、有效秩（奇异值熵）、slot 范数、最近邻 Qwen 词（读出仅诊断）；
- 验收：**max pair cos ≤0.5（目标 ≤0.3）、mean ≤0.1**（6 slots），不塌缩且范数 1；风格/泄漏指标不因去相关变差（G2 仍过；G1 不恶化）；消融 λ_slot_orth {0,.1,.3,.5}。

## 4. 必修 C：G1 严格口径（区分“空泄漏退化”与“真泄漏”；CPU 探针/统计可先做）
### 4.1 问题
- run0：h 近塌缩 → 内容探针≈随机但 style 也≈0 → **空泄漏/退化解**（不能算通过）。
- run1：full≈shuffled≈chance（acc .494–.507；hash R² 负）→ **无内容可恢复证据**；但 full−current-only hash R² 显著（+.16/.48，baseline 极负导致）、kNN full−shuffled Δacc CI upper .064 → 严格门禁未过。**需要更可解释的判定，不是简单放宽阈值。**
### 4.2 P3 G1 判据（预注册；val；test 只在全过后一次）
- **前置：探针灵敏度正对照（必需）**：用明显含内容的状态/输入（如 z_ctx/z_cur 本身、或故意保留内容的 h）训练同族 probe，要求：
  - binary content ∈ {topic/粗类/事实} acc ≥0.80（或显著高于 chance）；hash/连续 R² ≥0.30；RFF/kNN 同样；
  - **负对照**：随机标签/打乱状态 acc≈chance（或 R²≤0）。
  - 若正对照不达标 → 探针/标签太弱，G1 结论不可解释（先修探针/内容标签，再判泄漏）。
- **内容标签多类化**：① 真实 fact/实体（exp25 dev fact guard 16 条 + 可从 train hash/关键词抽实体；不用于 slow 训练）→ alias recall/AUC；② 粗主题/话题（exp28 topic 字段仅作诊断标签，不作 slow 训练；或 hash 聚类 8 类）；③ hash 连续 R²；④ binary 粗内容轴。至少 2 类标签；报告每类/最差类。
- **baseline 公平**：current-only 用与 full **同容量/同 encoder** 的 current-only 状态（只 current 文本/或 z_cur-only）；避免用“严重负 R²”的退化 baseline 放大 Δ；同时报 zero/shuffled/current-only/majority；**full−shuffled 与 full−current-only 都报 Δ + 95% CI（cluster bootstrap by dialogue）**；val dialogues ≥100（目前 29，CI 太宽）；可先扩 val 抽取（单 Qwen 窗口）。
- **判定（二阶段）**：
  - **G1-L（真泄漏）**：任一所选内容标签/探针族上 full 显著优于 shuffled/current-only（Δ>0.05 且 95%CI 下界>0）且 full 绝对 ≥ chance+0.10（acc）或 R²≥0.10 → **LEAK，FAIL**。
  - **G1-N（无泄漏证据）**：full 绝对接近 chance（binary acc ≤ chance+0.05；hash R²≤0.05；fact/AUC≤chance+0.05）+ full−shuffled & full−current-only 的 Δ 95%CI 上界≤0.05（或等价非劣）→ **no leak**；**且需 G2 过**（否则是退化解空洞）。
  - **G1-C（不通过/不可判）**：full≈chance 但 Δ CI 超（如 run1）或正对照/标签不足 → 标 **“无内容可恢复证据，但未满足严格非劣/不可判”**，不算 pass；需按上述修 baseline/扩 val/多标签重测。
- 报告口径：**run1 = “full≈shuffled≈chance；无内容可恢复证据；但严格非劣 CI 未过（kNN upper .064；full−current hash R² 因 baseline 负 R² 放大）；G1 判 FAIL/不可判，不宣称泄漏已修”**；run0 = “退化解空洞，不可作为无泄漏证据”。**禁止**用“full 探针≈随机”单独宣布 G1 pass。
- **泄漏修复手段（P3b 试验）**：内容对抗（独立 GRL probe；更强/更大；λ 网格）、h-orth（用 content target 拟合内容方向，按 epoch 重估；避免把 style 一起删）、低秩瓶颈、**输入侧内容不变投影**；**在 G2 保持的前提下**看 full absolute/Δ；若只能靠 raw lowrank style 才能过 G2 而内容必泄 → 报 tradeoff/需新目标，不硬吹。
- 验收：G1-N 或 G1-L 判定清晰；终极 pass = 正对照过 + full 绝对近 chance + Δ CI 上界≤.05（两 baseline、两 probe 族、至少两类标签）+ G2 pass；否则负结果。

## 5. 必修 D：style 保留/目标（G2）与历史/顺序
- Primary：**raw z_reply low-rank r16（G2 pass）**；residual target 只作诊断/负结果（不可学）；探索 **联合内容/风格低秩分解**（reply hidden = content subspace + style subspace，style 方向用 train 拟合、val 检验可预测性；避免残差 top-PC 过拟合）；比较 r8/16/32、是否中心化/标准化。
- G2 判据：style_resid/full R²（ridge/kNN/RFF）≥ max(shuffled,current-only,zero)+.05 且 vs shuffled/zero 的 95%CI 下界>0；cos 同报；至少 2 族探针；G2 过且 G1-N 过才算 style/泄漏双过；若 G1-L 则报 tradeoff。
- 历史/顺序/反事实：P2 run1 已有 history L2 .183/order .986/restart 0；P3 加：同一 current 不同历史（A/B）的 style 预测差/状态差（需 prompt-level 特征；direct 时做）、长度/顺序对照；τ 报告（当前 11/12>5%，0>20%；P3 可试 tau_lr×3/×10、init 展宽、噪声/惯性网格，看 τ 移动与 G2/G1 关系）。
- **P3 用 head 指标反调机制（核心）**：
  - 参数网格（小）：τ_init 缩放 {0.5×,1×,2×} × τ_lr_mult {1,3,10} × noise {0.5×,1×,2×} × phase_period {4,8,16} × 惯性/衰减 {0.7/0.92 等} × slow_mod 映射（P1 固定 vs 学习头/权重） × 输入特征（z_ctx/z_cur 投影、是否加 light、内容残差化 r {0,4,8}） × bottleneck {32,64} × λ_adv {.1,.2,.5,1} × epochs {12,20}。
  - 指标：G2 style R²/cos；G1 判定/Δ；gate raw high-conf/mid/Brier/ECE；slot max cos；history/order L2；τ 移动；slow_mod med−quiet 六方向；训练时间。
  - 目标：找到 **G1-N + G2 + G4 + G5 同时满足**的最小配置；每步仅 val 选；test 封存；不达报负结果。
  - 与 fast 耦合（若 fast P2 提供接口/统计）：slow_mod 学头→fast 场统计/p_speak/换手；同 fast 输入不同 slow 状态→场指标差（差值/CI/分布）；内容不恶化；由 fast 侧主跑，slow 提供 h/slow_mod 与联合评测。

## 6. 下一轮（P2b/P3）小网格与里程碑（CPU 优先，约 1–2h 预算；不含 Qwen direct）
- **Step 0（CPU，10–20min）**：重建/扩展 val（更多 dialogues；若需新特征则单 Qwen 窗口 ~2–3min 抽 val 2k/≥100 dialogues；train 不变或 6k）；构建 gate 目标候选（模型相对 Δstyle、held-out content risk）；probe 正/负对照；slot 损失实现；G1 判定脚本（G1-L/N/C）。
- **Step 1（CPU，20–30min）**：**gate pretrain/校准网格**（冻结 h；targets/损失组合；BCE+mid-mass+margin；校准 split）；目标 raw tone/content ≥85%/<10%，Brier/ECE 改善；先在 run1 缓存 h 上跑（不需要重训 backbone），若 gate 仍不可学→查目标/特征/容量，报负结果。
- **Step 2（CPU/GPU 小模型，20–30min）**：run1 基础上加 slot orth、fine-tune gate、内容约束/标签/val；小网格（λ_adv {.2,.5,1} × orth {0,4} × slot_orth {0,.1,.3} × epochs {12,20} × style r {8,16}）；每 run ~1–2min；按 G1-N + G2 + G4 + G5 选；val dialogues 扩大后重判 G1；**不达不宣称修好**。
- **Step 3（仅当 G1/G2/G4/G5 全过 + root 窗口）**：direct（24 tone + 8 反事实 + 16 fact guard；greedy+显式 eos；同 Qwen 串行；`direct_tone_eval.py`/`p2_packets.py`）；独立盲评 judge（mmr_chat 外部）+ 内容保持 + **16 条人评包（未征集则标 PENDING，不伪造）**；test 仅最终一次；报告。
- **Step 4（P4 后）**：扩数据/参数/产品；fast 耦合/整弦触发/消息-自思竞争由 fast 侧主评 + slow 联合；P4 产品 gate 后。

## 7. 验收清单（P3 退出条件；全过才算 P3 成功）
- [ ] **G1-N / G1-L 判定清晰**：正对照过；full absolute 近 chance + full−shuffled/current-only Δ≤.05 且 95%CI upper≤.05（≥2 标签、≥2 探针族）；**非退化解**（G2 过）；run0 型“空洞”不算。
- [ ] **G2 保留**：raw lowrank style R²/cos ≥ baseline+.05 且显著（≥2 族）；cos 报；无“用内容换风格”的未披露 tradeoff。
- [ ] **G4 raw 校准**：raw tone & content high-conf ≥85%、middle <10%、Brier/ECE 改善（对自监督 proxy）；effective 单列；无 clip/gain 冒充；校准集独立。
- [ ] **slot**：max pair cos ≤0.5（目标 ≤0.3）、mean ≤0.1；范数 1/finite；风格/泄漏不恶化。
- [ ] **G5**：τ 移动报告（>5%/>20%/distinct/不塌缩）；history/order 非零；restart 0；反事实（direct 时）。
- [ ] **direct/G3（仅当上面全过 + 窗口）**：Base/Own/Shuf/Zero/RandomPrefix(+explicit warm)；独立盲评 judge + 内容保持 + 16 人评（未征集标 PENDING）；test 仅一次；负结果如实。
- [ ] **fast 耦合（与 fast P2 联合）**：slow_mod 学头→场统计/p_speak/换手差异（差值/分位）；内容不恶化；整弦/触发/竞争归 fast 侧主评；slow 只提供 h/slow_mod/联合验证。
- [ ] **报告**：`P3_REPORT.md` + `MANIFEST` + 负结果/边界/未做；不宣称情绪真值/泄漏已修/direct 成功除非有证据。

## 8. 风险 / 未定
- **style 与内容可分离性**：raw lowrank 可学但内容/风格纠缠；residual 不可学；可能需联合低秩分解/双头（content-head + style-head 显式正交）或 LLM judge/教师（可选，内容锚）；若分离不了→如实报“当前黑盒残差目标不可行，需新目标/行为头/LLM 偏好”。
- **gate 目标非真值**：自监督 Δstyle/content-risk 可能不可学/有偏；若 raw 校准仍失败→需 direct 人评/judge 反馈或改任务（只做软 gate 分布诊断，不宣称校准）；不伪造 ECE 真值。
- **G1 严格非劣 CI**：val dialogues 29 太宽；扩到 ≥100–200 才判；严格口径可能需更大样本；不能为过门禁放宽阈值（预注册为准）。
- **direct prefix 被忽略**：raw style 学会≠底座语气被控制；direct 才知；若 prefix 被忽略→报边界/另案 integrator（不回头 NLL 训 slow）。
- **资源/时间**：Qwen 与 fast 共用单卡串行；direct 需窗口；P3 CPU 优先；不抢卡；不读 test；不删数据；旧 nohistory_BUG 保留不用。
