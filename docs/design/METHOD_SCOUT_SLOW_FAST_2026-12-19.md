# SurgeMind 方法侦察：slow 状态→fast 调制 / slow_mod 塌缩 / slow→语气 FiLM / 近等价采用（2026-12-19）

> 范围：≤15 分钟；只读 `CURRENT.md`、`SLOW_FAST_COUPLING_REPORT.md`、`F_TRACT_REPORT.md`、`B_TRACT_REPORT.md`、`SLOW_MOD_INTERFACE.md`、`p4f_run6_slow.json` 摘要 + web_search 摘要/DOI 记录；**未占 GPU、未训练、未改代码/数据/product、未读 test**；唯一写入为本 memo。
> 证据标记：`【文献】` 仅据摘要/检索页/DOI 记录核对，**未读全文**；`【项目实测】` 来自上述项目报告/JSON；`【推断】` 本文综合，未验证。文献只作机制与设计依据，不能证明本架构有效。

## 0. 先看：最推荐先试的 3 条 / 最不建议的

1. **先测 fast 侧 headroom，再决定要不要学 slow→fast 映射**：在 dev 扫常数 mod 与逐 item oracle mod（只换调制、不改头、不训 Qwen），看是否存在能提升 F1d 的调制；若常数无益、逐 item oracle 也很小，学 readout 无意义。【推断】
2. **把 slow 从“6 个全局标量”升级为“直连 h 的低秩条件化”**：h→query/key 低秩位移（状态相关检索）+ head hidden FiLM + per-slot gate；6 标量只作诊断/粗控，不作唯一通道；同时修 readout 塌缩（去 0.75×P1 锚、白化/去共同方向、残差参数化、方差/对比辅助）。【文献+项目实测+推断】
3. **语气侧冻结当前 FiLM 配方；优先把 slow 接到已有效的 L16 低 α steering 通道**（slow→α(h)/方向/幅度），并补 α=0.5 guard、剂量曲线、多 seed、人评；FiLM 若要重试，须换原版 slow 特征、slow-c 单目标、反事实对 + 内容/长度约束 + ≥48 prompts。【项目实测+推断】

**最不建议（先写死）**
- 在 `slow_mod` 仍近常数时继续堆 slow→fast 训练或加 8.5M integrator；还没测 h 是否带 fast 控制变量就断言“只是读出瓶颈”。
- 用“6 个 scalar + 全局 noise×1.5”当慢状态调制（与 ABC/自适应增益相反）；或把 med 级联偏移当机制信号。
- 把 `p>0.05`/CI 重叠当“非劣效/等价”；或凭 A2 slow18 的 probes 单点 .1505 采纳（无有效对照、dev 更差、fact_long −.0236）。
- 继续用近似/OOD h 的 oracle-c FiLM 配方；用单个 LLM judge、16 prompts、无 α0.5 guard 宣布“像人/成功”。

## 1. 慢状态/情绪/驱力如何合理地调制快记忆/注意/检索？

**文献依据（摘要级）**
- 【文献】**Arousal-biased competition**（Mather & Sutherland 2011）：唤醒不把所有记忆一起增强，而是放大竞争——高优先级项 winner-take-more、低优先级 loser-take-less（后续 NE 局部热点工作支持选择性增强）。→ 慢状态应调**选择性/增益/竞争温度**，不是加均匀噪声。
- 【文献】**LC-NE adaptive gain**（Aston-Jones & Cohen 2005）：tonic LC 活动高→探索/随机化，phasic→聚焦/利用；Doya 2002：去甲肾上腺素控制动作选择随机性，乙酰胆碱控制记忆更新速度。→ gain、探索（换手/触发）、记忆更新率应是**不同通道**，不能都折成一个方差。Yu & Dayan 2005：NE 信号 unexpected uncertainty、ACh 信号 expected uncertainty → 慢状态可用于“何时该重置/提高探索/学习率”。
- 【文献】**情绪与记忆**：McGaugh 2004 表明情绪唤醒经杏仁核调**巩固**（编码后），不是给提取加噪；mood-congruent memory（Bower 1981；Matt 等 1992 元分析，效应依赖条件）与 state-dependent memory（Godden & Baddeley 1975）说明情绪/状态可作为**提取线索/先验**；Eldar 等 2016 把 mood 看作近期结果的 momentum，偏置结果感知与学习。→ 慢状态适合调“哪些记忆被优先采样/如何被 cue 到”。层级多时间尺度（Kiebel 等 2008）支持慢层自上而下调快层参数。

**项目证据对照**
- 【项目实测】P1 固定映射把 `gain_a→kappa`、`noise_amp→sigma_a`、`med_I→med_I`、`attention_temp→beta_C/beta_sem/beta_a`、`swap_rate→swap_p0`、`trigger_bias` 仅入 X18；均值 gain .960 / **noise 1.504** / med .946 / attn 1.021 / swap 1.484 / trigger −.603，跨 item std 仅 .014–.018（trigger .037）；A1（冻结 F1d）D−D_shuf：probes .0893→.0751、synth .5294→.5114、fact_long .7053→.6772、natural .1909→.1565；real≈zero≈shuf，med（gain 1.735/noise .761/med 1.758/attn 1.648）全崩（probes −.0128、synth .2774、fact_long .3858）。→ 当前实际起作用的是“全局 noise×1.5”（拖低 D）或 med 级联偏移，不是 item 级慢调制。
- 【项目实测】run6 的 slow_mod = **0.75×P1 固定式 + 0.25×learned 头**（`SLOW_MOD_INTERFACE.md`）；P4f 抽出的 dev real_std：gain .0135/noise .0173/med .0129/attn .0108/swap .0148/trigger .0484；real−zero 仅 −.011/+.020/+.018/−.003/−.006/+.027；同时 h cos(real,zero)=.286、cos(real,shuf)=.592（probes .513/.724；synth .270/.642；fact_long .278/.681）。→ h 有差异，但 (a) 75% 锚在低方差固定式；(b) 差异是共同方向/长度还是可解释慢维度未验证。
- 【推断】ABC 预测“唤醒放大高优先级项”，需要 **item/slot 级竞争权重**；全局 6 标量（且只有噪声大）做不到 winner-take-more，只能整体降质或整体退化。这也解释了 A1 的“noise×1.5 拖低 D、med 崩”。
- 【推断】**为什么 6-scalar 瓶颈会丢信息**：确定性映射 `h→m∈R^6` 的互信息上界只有 6 维，且 P1/learned 读出带软饱和与 75% 固定锚，会把 h 的 item 差异压成共同偏移；但**先要证明 h 中存在与 fast 控制相关的方向**（§2 E1/探针），否则加通道只会放大内容/噪声，而不是信号。

**可落地建议（按优先级）**
1. **通道解耦**：把 `noise_amp` 降为探索通道（仅 tonic/高不确定时小幅升，0 初始化 Δ∈[−.1,+.1]，不要 1.5×）；主通道改为 `gain_a`（召回幅度/温度）、`attention_temp`（softmax 锐度）、`med_I`（竞争阈值/中段）、`swap_rate/trigger_bias`（真接采样：base swap_p0>0、trigger 入 p_speak）。乘性量用 `1+Δ`、加性量用 `0+Δ`，neutral=identity。
2. **直连 h 的多通道条件化**：不要“h→6 scalar→全局乘子”单瓶颈；至少三路：(a) 12–32 维 per-feature/per-slot gain（h→MLP→缩放）；(b) 低秩 query/key 位移 `s_i = ((q + W_q h)·(k_i + W_k h))/√d`（r=4–8；状态相关检索 ≈ mood-congruent cue）；(c) fast 读出头 hidden 的 FiLM（γ=0、β=0 初始化）或 per-slot gate `α_i=sigmoid(a_i + b_i·h)`。6 标量只留作可解释读出 + 粗粒度软门。当前“slow6+摘要 13 维”是合理折中，但建议加 **direct-h（top-k PC / 低秩）上限对照**：13 维若明显不如 direct-h，说明摘要仍丢信息；direct-h 也不行，则是数据/目标问题。【文献：FiLM/AdaIN/hypernetwork/fast weights；项目：h→warmth 已证有连续信号，h→fast 控制信号待证】
3. **让 h 当“检索先验”而非“内容通道”**：给 slot/节点检索分加低秩 bias `b_i(h)=u_i·(V h)`（V: 768×8–16，小秩 + 强 weight decay）；同时做内容正交/内容探针（h 预测 fact 的 R² 不高于 baseline，或减掉 top-k 内容 PC）；保住 D_shuf/覆盖，别让 slow 把“错历史”也救活。
4. **先把长时标跑起来再判**：持久 slow 状态跨轮（不 per-item 重置）、≥8–16 轮历史 + 长 quiet/冥想段；记录 slow_mod/特征方差随轮数变化。当前 1–3 短历史 + 3 quiet tick 只测到瞬态，不能代表 τ 到 128 的慢状态。

**风险 / 最小实验**
- 风险：h 直接进 fast 可能带入内容/话题，导致 D_shuf 反弹或“靠 slow 记答案”（内容 guard 外置仍要保留）；小数据 FiLM/hypernet 过拟合→低秩 + 零初始化 + weight decay + 2 seed；全局加性 bias 可能破坏 raw gate/校准。
- 最小实验（CPU，不占 Qwen）：E1 先做 §2 的方差分解 + oracle headroom；E2 在 F1d 上只加“h→query/key 低秩位移”与“per-slot gate”两版，对照 6-scalar/13-dim 摘要，报 D_shuf、fact_cov、raw high_conf/mid；E3 做“去掉 top-1 PC / 白化 top-8”对照，看增益是否只来自共同方向。

## 2. slow 状态很丰富、但 slow_mod 读出方差很小（collapse）怎么办？

**文献依据（摘要级）**
- 【文献】**条件被忽略/塌缩**：posterior collapse（Bowman 2016 KL annealing；Kingma 2016 free bits；Chen 2017；Lucas 2019 线性 VAE 视角）——若下游 loss 不奖励 latent 变化，解码器会退化成先验/常数。→ 类比：slow readout 若没有“用了就有奖”的目标，会学成常数。
- 【文献】**防塌缩表示学习**：VICReg（Bardes 2022：variance/covariance 正则显式防塌缩）、Barlow Twins（Zbontar 2021）；InfoNCE/CPC（van den Oord 2018）；condition dropout（Classifier-Free Guidance，Ho & Salimans 2022）随机丢条件，逼模型不能把条件当常数；free bits 保证每维至少带信息。
- 【文献】**各向异性/白化**：All-but-the-Top（Mu & Viswanath 2018：去均值与 top PC 后表示更可用）、Decorrelated BN（Huang 2018，ZCA 白化）、Whitening-and-Coloring（Siarohin 2019）。→ cos .5–.7 可能主要来自共同锥/能量方向；先中心化 + 去 top PC 再谈差异。
- 【文献】**MoE/top-k**（Shazeer 2017；Fedus 2022；Zoph 2022 的 router z-loss）能用条件选通路，但小数据/小 batch 易 routing collapse、负载不均；对当前 ~600 train item、2.3M 头是**高成本高方差**方案，不应先上。

**项目证据对照**
- 【项目实测】P1 固定映射、1–3 短历史、3×quiet：slow_mod std .006–.05；real vs zero 差 −.015…+.027；A1 real≈zero≈shuf、med 崩；A2 slow12 real≈zero≈shuf（probes .0907/.0909/.0903）；A2 slow18 的 zero/shuf/med 因 X18 覆盖**对照未生效**，故 .1505 不采纳。
- 【项目实测】run6 `slow_mod=0.75*P1+0.25*learned`；dev real_std 最大 trigger .048，gain/med/attn ~.010–.014；h cos(real,zero)=.286、cos(real,shuf)=.592（h 比 mod 分散，但 cos 仍不低，有共同方向）。【推断】塌缩至少三种来源，不能只怪“读出”：**源**（h 中控制相关方差）+ **读出**（0.75 锚/饱和/随机映射）+ **目标**（无下游梯度奖励变化）。
- 【推断】A1/A2 证明的是“当前接入形态无效”，不能外推“slow 永远不能调 fast”；但**当前形态**（P1 公式主导 + 无 item 对照）在机制上不成立。

**可落地建议（按“最易在 8GB/小数据上试”排序）**
1. **0 训练方差诊断（先做，30 分钟内）**：按 split 报 std/分位/IQR（real/zero/shuf/med；6 维分开）；h 的 PCA 谱、去均值/去 top-1 PC 后 cos；线性 probe `h→每维 mod` 的 R²、`h→warmth` 的 R²（已有 .41）、`h→oracle 最优 mod / fast 特征` 的 R²；检查 0.75×P1 与 0.25×learned 各贡献的方差、tanh/sigmoid 是否饱和。若 h→mod 的 R² 低而 h 自身分散→读出问题；若 h→任何 fast 控制量都不可预测→可能“h 只带内容/语气、不带 fast 控制”，不该硬逼 slow 调 fast。【推断】
2. **oracle headroom（决定是否继续）**：① 常数 mod 网格（gain/attn/med/swap 单维 ±，noise 从 1.0 起）；② 逐 item oracle（dev 上小随机搜索/离散候选，只作 dev 选型，不上 eval）；③ 报“oracle 上界 − F1d”。若逐 item oracle 也无稳定 >0 的 headroom，学 readout 无意义；若有，再训“h→oracle 最优方向/mod”的 readout（用下游 fast 指标做选择，而非只蒸馏 P1）。【推断】
3. **readout 修复（低成本）**：去掉 0.75×P1 锚，改 neutral 残差（乘性 1+Δ、加性 Δ；零初始化 + weight decay）；h 做 train-only 中心化/白化（top-k PC，k=8–32，shrinkage；不用 eval 统计）；对 6 维 mod 或 FiLM 输出做标准化 + 可学 scale；加 VICReg 式 variance floor（每通道 std ≥ 目标，如 log 空间 .05）或对比项（real vs shuf/zero 的 InfoNCE）；condition dropout 10–30% + 2 seed。先在 6 维/13 维上验证“方差真上来且不是噪声”，再上 FiLM。【文献：VICReg/CFG/All-but-the-top/白化】
4. **直连 h 的条件化（中等成本，优先于 MoE）**：h（768）→低秩投影（rank 8–32 或 top-k PC）→ FiLM（head hidden 128 的 γ/β；或 fast 特征层 12–32 维 gain）；零初始化 identity、condition dropout、weight decay；对照 6-scalar 和 13-dim 摘要。若 FiLM 输出仍跨 item 低方差，先查 loss 是否不奖励变化（辅助：mod 应能预测 warmth，或 real-vs-shuf 可区分）。【项目：FiLM L16 每层 315k 可训、peak 4.37GB；2.3M head 上加 FiLM/低秩更便宜；推断】
5. **辅助/对比损失（谨慎）**：real 与 shuf/zero 在 mod/FiLM 空间的对比（同 current）；`h→mod` 与 `h→warmth` 多任务（防内容泄漏用正交/对抗）；“mod 预测该 item 的 own−shuf 差”仅作探索（n=600 易过拟合→强正则 + 只用 dev 选）。不要用强制方差把随机噪声当信号（会复现 A1 noise×1.5 的伤害）。
6. **MoE/top-k（最后）**：若分析显示慢状态确有多峰（calm/焦虑/亲密/疏离）且数据足够，可试 2–4 专家 + soft routing（负载均衡 + entropy 正则 + router z-loss）；否则优先单路低秩 FiLM。8GB 显存不是瓶颈，**小数据过拟合/路由坍塌才是**。【文献】

**风险**：方差 floor 可能制造“假方差”并与内容/噪声纠缠；对比 real-shuf 可能把内容差异当慢信号奖励；白化会放大噪声（用 shrinkage/top-k、train-only，别用 eval 调 k）；逐 item oracle 在 192 dev 上会过拟合，需留一半 dev 确认；不能因 mod 方差变大就宣称机制成立，最终看“real−shuf/zero 的 D 差 + 内容非劣”。

## 3. slow→语气 FiLM（经冻结底座下游反馈）的文献与评测

**文献依据**
- 【文献】FiLM（Perez 2018）特征级仿射条件化；AdaIN（Dumoulin 2017）/条件 BN（de Vries 2017）；hypernetwork（Ha 2016）；LoRA（Hu 2021）/adapters（Houlsby 2019）；LLaMA-Adapter（Zhang 2023）零初始化门控。→ 条件注入可行，但**零初始化/瓶颈/低秩**决定是“稳的改写”还是“稳定地不改变”。
- 【文献】激活 steering：ActAdd（Turner 2023）、CAA（Rimsky 2023）、RepE（Zou 2023）说明推理时加风格方向可连续控强度；项目已证 L16 last-token 内容正交风格方向 heldout AUC .944、α0.5 有边界正信号、α2–3 崩坏。→ 当前更“已校准”的控制通道，适合让 slow 预测 α/方向。
- 【文献】评测：LLM-as-judge 有位置/冗长/自我偏好偏差（Zheng 2023；Panickssery 2024）；长度控制（Dubois 2024）；多指标 + 人评。

**项目证据对照**
- 【项目实测】slow→warmth 探针正：teacher warm−cold 轴分离 .931；cached val `style_pred` r=.630/R²=.387（train r=.726/.526）；ridge h_slow→warmth val r=.648/R²=.413；三分位符号 acc .790。→ 慢状态**确实带暖度信号**。
- 【项目实测】FiLM pilot（L16，315,520 参数；73 对×3=219 训练，16 heldout×3；160 步；peak 4.37GB）：FiLM-slow warmth GLM 3.188 / Doubao 3.375 vs base 3.312 / 3.875、explicit_warm 3.938 / 4.750；c warm−cold 仅 +.125 [−.042,.292]（GLM）/+.250 [−.170,.670]（Doubao）；输出变短 27–36 字、更建议/金句化；Doubao content 2.562 vs base 3.375；best_warmth 0/1；film_slow guard 未跑。→ **不是固定暖模板，而是“更短、更克制/建议化”的改写**；暖度/自然度/内容均无净增益；训练用 oracle-c 混合 + 近似 OOD h，不能归因“slow 无用/FiLM 路线死”。
- 【项目实测】steering α=0.5（16 prompts，GLM 盲评）：warmth 3.812 / emo 3.375 / history_fit 3.625 / naturalness 3.188 / content 3.312；explicit_warm 3.938 / 3.875 / 3.562 / 2.625 / 3.375；base 3.312 / 2.812 / 3.125 / 2.875 / 3.062；α2–3 怪化/重复。→ **边界正信号：接近 explicit_warm 的暖度、自然度更高，但未超 explicit_warm；α=0.5 guard 未跑；仅 16 prompts/单 seed/LLM judge。**

**可落地建议**
1. **冻结当前 FiLM 配方为负结果；优先“slow 调 α/方向”**：已有内容正交方向 v 与 α=0.5 边界信号；让 slow 输出 `α(h)=α_max·sigmoid(w·h+b)`（或方向×幅度），在 α∈[0, 0.5/0.75] 受控；用反事实历史（warm/cold/neutral）训练/验证 α 的方向与幅度；先补 α=0.5 guard（fact/eos/数字）与剂量 {0.25,0.5,0.75}×多 seed。比从零训 FiLM 更省、更可解释。
2. **FiLM 若要重试，改四件事**：① 用 `SLOW_MOD_INTERFACE` 原版 `build_prompt_and_ids` 抽 z_ctx/z_cur + 原版 slow 状态（别用简化近似/OOD h）；② 只训 slow-c（不再 oracle-c 混合），c 用 val 校准；③ 数据 ≥48–64 组反事实对 + 源回复（同内容 warm/cold/neutral），加内容保持（实体/数字/要点覆盖，或对 base 的内容 token KL）与长度/自然度约束（长度、重复 n-gram、模板率）；④ L16 起、可试 L12+L16；≥2–3 seed、早停只用 val、judge 只用于评不在线调。不满足这些不要再开 FiLM 训练。
3. **防“固定暖模板”/过拟合 judge 的验收**：反事实历史检验（同 current，warm vs cold/中性历史 → 输出暖度差显著 >0，不是一律变暖；与常数暖模板/explicit_warm 比 history_fit）；报预热率、模板 n-gram 率、distinct-n、长度、char-F1 vs base、是否总以“听起来/抱抱/亲爱的”开头；两异族 judge（GLM/Doubao）+ 人评 ≥16–24 条（盲、随机顺序、同 history）；judge 不见条件标签、A/B 位置平衡、报 judge 间一致性；不拿单 judge 均值当结论；加长度控制指标（Dubois 2024）与长度分层。
4. **“像人”不只看 warmth**：naturalness、content/key points、history_fit/appropriateness、coherence、emo/张力、长度/多样性；**warmth 高但 content/nat 降 = 失败**（当前 FiLM 正是如此）。统计：`warmth/history_fit` 对 base **优效**（配对差 95% CI 下界 >0），`content/naturalness` 对 base **非劣**（配对差 95% CI 下界 ≥ −δ；5 分制 δ 预注册 .5）；不要求超过 explicit_warm 才算成功（它是 prompt 级强对照，不是同机制上界），但要诚实报“未超 explicit_warm”。α 边界信号解释为“底座低剂量可控”，不是“slow→tone 已成功”。n=16 的配对 CI 很宽（±.5–1），先 power：δ=.5、SD~.7、80% power 约 20–30 对；16 只能算 pilot。

**风险**：α 是全局强度，可能变“always warm”而不跟历史走（必须反事实/剂量）；judge 过拟合与长度偏差；人评成本；teacher 的“暖”偏“共情套话”；α 过大崩坏；慢状态 OOD。

## 4. “机制完整优先、差距不大可采用”：近等价采用规则

**文献依据**
- 【文献】非劣效/等效：TOST（Schuirmann 1987；Lakens 2017；TOSTER）需**预先**定界 δ 并直接检验差值；Piaggio 2006（CONSORT 非劣效扩展）要求预设 margin 并完整报告。**不能**把“未检出显著差异”（p>.05）或“两组 CI 重叠”当等价/非劣证据（Altman & Bland 1995；Schenker & Gentleman 2001；Gelman & Stern 2006：显著 vs 不显著本身未必显著）。【推断】项目当前的“不显著退化或点估计 ≥F1d−.015/.02”是宽松工程容差，不是非劣效检验；应写成“工程容差/近等价”，别让读者误读为统计等价。
- 【文献】防漂移：预注册先于结果（Nosek 2018）；researcher degrees of freedom（Simmons 2011）；多终点/多次看结果会抬 α。→ δ、终点、方向、split、seed、停止规则在看 eval 前写死；只用 dev 选型；eval 一次报告；多次看要报告看次数或用 always-valid 方法。

**对当前草案的核对（只读）**
- 草案：dev 内容优先 ≤ F1d .9532+.015；D_shuf probes/synth/fact_long 不显著退化或点估计 ≥F1d−.015/.02；覆盖/raw gate 不明显差；机制完整核对通过。【项目实测/CURRENT】
- 现有 A2：slow12 dev .95327（≈F1d .9532），eval D−D_shuf probes .0907（+.0014）、synth .5227（−.0067）、fact_long .6917（−.0136）；但 real≈zero≈shuf（.0907/.0909/.0903），dev D_shuf .4162<.4224，覆盖无改善。slow18 dev .96062（差 .0074，未超 .015 但更差）、fact_long .6817（−.0236，超 −.02 容差）、coverage/raw_hi 更差、对照未生效。→ **按下面规则两者都不通过**（slow12 机制对照≈0；slow18 fact_long 超界 + 对照无效）；不能因“机制优先”采纳机制未成立且内容更差的版本。

**建议写进报告的规则（“F1d-slow 近等价采用 v1”）**
- **预注册（看 eval 前）**：主终点 = dev 内容优先分 + 各 split 的 D−D_shuf 配对差；δ_dev=.015、δ_Dshuf=.02/split、δ_cov=.005、raw 护栏 δ_hi=.03/δ_mid=.03/δ_ECE=.02；副终点 = 机制对照、校准、覆盖；只 dev 选型、eval 一次；≥2 seed。
- **M（机制硬门，binary）**：持久跨轮 slow（非 per-item 重置，≥8 轮）；readout 非塌缩（train-only 方差 / real−zero 的 mod 差超过预设 floor）；swap base>0 且 trigger 真接 p_speak；所有特征版本都跑 real/zero/shuf/med 对照；内容 guard 外置；test 未读；F1d fallback 可一键切回；产物可复核。**任一项缺 = 机制不完整（不是“部分通过”）。**
- **C（内容非劣）**：对每个主 split 算 `Δ=cand−F1d` 的**配对 bootstrap 95% CI**（同 item 配对）；非劣要求 `CI 下界 ≥ −δ`（不是看 p 值、不是 CI 重叠）；dev 内容优先 `Δ ≤ +.015` 且 `CI 下界 ≥ −.02`；raw 护栏 high_conf ≥ F1d−.03、mid ≤ F1d+.03、ECE ≤ F1d+.02；覆盖 fact_cov ≥ F1d−.005、top8_fact ≥ F1d−.01。若 CI 跨过或低于 −δ → 非劣未成立（inconclusive/fail），不能称“差距不大”。
- **S（机制优效，必须）**：real−shuf 与 real−zero 在匹配 item 上的 D−D_shuf（或 own recall）配对差：主 split 或至少 2 个 split 同向，**95% CI 下界 >0**，且点估计 ≥ 预设最小机制效应（如 .01）；probes/synth/fact_long/natural 分别报，不只报合并。若 S 不成立（real≈zero≈shuf），slow 只是装饰/通用噪声 → **不采纳**，哪怕 C 全过。
- **A（下一阶段 direct/A-B，若宣称端到端）**：同 prompt 配对、盲评、≥2 异族 judge + 人评；目标维度优效 CI>0 + 内容/自然度非劣 CI 下界 ≥ −δ（5 分制 δ=.5）；长度/模板/多样性护栏；无单 judge 结论。
- **决策**：`M∧C∧S`（端到端再加 A）→ 以 **“机制完整 + 内容非劣（近等价，非等价/非更优）”** 标签采用 F1d-slow 作实验主候选，F1d 保留为性能 fallback；只过 C 不过 S → 保 F1d 并记“接线未生效”；S 过而 C 不过 → 保 F1d 并查瓶颈；M 不过 → 不采纳。报告同时写：δ 是工程/价值选择、未做正式 NI 检验的局限、所有负结果。

**风险**：① 容差漂移（看完 eval 再改 δ）——把 δ 写死在预注册段；② “机制完整”被当免死金牌——S 与 C 必须同时成立，机制完整 ≠ 机制有效；③ 多 split/多终点挑好的报——全报 + 预注册主终点 + 多重性说明；④ n=35 probes/16 prompts 下 CI 很宽，非劣很可能 inconclusive，此时诚实结论是“未证明非劣”，默认保 F1d，而不是“差异不大”；⑤ 方差造假：为过 S 注入噪声/对比项可能降内容，需 C 把关；⑥ 采纳后回滚成本：保留 F1d 开关、记录模型指纹与阈值。

## 5. fast / slow 各 ≤3 条行动建议

**fast（F1d）**
1. 先做 E1 方差审计 + oracle headroom（仅 CPU；不改头不训 Qwen）；用结果决定是否继续 slow→fast 学习——最省时的止损/放行门。
2. 若继续：主攻“h→低秩 query/key 位移 + per-slot gate + head FiLM”（neutral 初始化、train-only 白化/去 top PC、condition dropout）；6-scalar/13-dim 摘要作对照而非唯一；所有版本跑齐 real/zero/shuf/med，别再出现 X18 对照被覆盖。
3. 按 §4 的 M/C/S 验收：先过内容非劣 + 机制对照 CI>0；不过就保 F1d；不要把 slow18 probes 单点或“机制优先”当采纳依据。

**slow**
1. 冻结当前 FiLM 配方；若限时只做一件事：把 slow 接到**已有效的 L16 α-steering**（slow→α/方向），补 α=0.5 guard + 剂量 {.25,.5,.75} + 2–3 seed。
2. 若重试 FiLM：原版接口/原版 h、slow-c 单目标、≥48–64 反事实对、内容保持 + 长度/自然度约束、≥48 heldout prompt、多 seed；否则不开训。
3. 评测：反事实历史（warm/cold/neutral）+ 双异族 judge + 人评 ≥16–24 盲评 + 预注册 δ/TOST/NI + 长度/模板/多样性报告；不拿 16 prompts/单 judge/一次均值宣称“像人”。

## 6. 参考链接（可核对；均仅摘要/检索页级核对，未读全文）

**神经科学/认知**
- Mather & Sutherland 2011, Arousal-biased competition — https://doi.org/10.1177/1745691611400234 ；Aston-Jones & Cohen 2005, LC-NE adaptive gain — https://doi.org/10.1146/annurev.neuro.28.061604.135709 ；Doya 2002, Metalearning and neuromodulation — https://doi.org/10.1016/S0893-6080(02)00044-8
- Yu & Dayan 2005, Uncertainty, neuromodulation, and attention — https://doi.org/10.1016/j.neuron.2005.04.026 ；McGaugh 2004, Amygdala modulates consolidation — https://doi.org/10.1146/annurev.neuro.27.070203.144157 ；Bower 1981, Mood and memory — https://doi.org/10.1037/0003-066X.36.2.129
- Matt, Vázquez & Campbell 1992, Mood-congruent recall (meta-analysis) — https://doi.org/10.1016/0272-7358(92)90116-P ；Godden & Baddeley 1975, Context-dependent memory — https://doi.org/10.1111/j.2044-8295.1975.tb01468.x ；Eldar et al. 2016, Mood as representation of momentum — https://doi.org/10.1016/j.tics.2015.07.010
- Kiebel, Daunizeau & Friston 2008, A hierarchy of time-scales and the brain — https://doi.org/10.1371/journal.pcbi.1000209 ；McClelland, McNaughton & O'Reilly 1995, Complementary learning systems — https://doi.org/10.1037/0033-295X.102.3.419

**条件化/调制/塌缩/白化/MoE**
- Perez et al. 2018, FiLM — https://arxiv.org/abs/1709.07871 ；Dumoulin & Belongie 2017, AdaIN — https://arxiv.org/abs/1703.06868 ；de Vries et al. 2017, Modulating early visual processing by language — https://arxiv.org/abs/1707.00683
- Ha, Dai & Le 2016, HyperNetworks — https://arxiv.org/abs/1609.09106 ；Ba et al. 2016, Fast Weights — https://arxiv.org/abs/1610.06258 ；Munkhdalai & Yu 2017, Meta Networks — https://arxiv.org/abs/1703.00056 ；Schlag, Irie & Schmidhuber 2021, Linear Transformers Are Secretly Fast Weight Programmers — https://arxiv.org/abs/2102.11174
- Houlsby et al. 2019, Adapters — https://arxiv.org/abs/1902.00751 ；Hu et al. 2021, LoRA — https://arxiv.org/abs/2106.09685 ；Zhang et al. 2023, LLaMA-Adapter — https://arxiv.org/abs/2303.16199 ；Ho & Salimans 2022, Classifier-Free Guidance — https://arxiv.org/abs/2207.12598
- Bowman et al. 2016, Generating Sentences from a Continuous Space — https://arxiv.org/abs/1511.06349 ；Kingma et al. 2016, IAF/free bits — https://arxiv.org/abs/1602.04914 ；Chen et al. 2017, VLAE — https://arxiv.org/abs/1611.02731 ；Lucas et al. 2019, Don't Blame the ELBO! — https://arxiv.org/abs/1911.02469
- Alemi et al. 2018, Fixing a Broken ELBO — https://arxiv.org/abs/1711.00464 ；van den Oord et al. 2018, CPC/InfoNCE — https://arxiv.org/abs/1807.03748 ；Bardes, Ponce & LeCun 2022, VICReg — https://arxiv.org/abs/2105.04906 ；Zbontar et al. 2021, Barlow Twins — https://arxiv.org/abs/2103.03230
- Mu & Viswanath 2018, All-but-the-Top — https://arxiv.org/abs/1702.01417 ；Huang et al. 2018, Decorrelated Batch Normalization — https://openaccess.thecvf.com/content_cvpr_2018/html/Huang_Decorrelated_Batch_Normalization_CVPR_2018_paper.html ；Siarohin et al. 2019, Whitening and Coloring Batch Transform — https://arxiv.org/abs/1806.00420
- Shazeer et al. 2017, Sparsely-Gated MoE — https://arxiv.org/abs/1701.06538 ；Fedus, Zoph & Shazeer 2022, Switch Transformers — https://arxiv.org/abs/2101.03961 ；Zoph et al. 2022, ST-MoE — https://arxiv.org/abs/2202.08906

**Steering / 评测 / 统计**
- Turner et al. 2023, ActAdd — https://arxiv.org/abs/2308.10248 ；Rimsky et al. 2023, CAA — https://arxiv.org/abs/2312.06681 ；Zou et al. 2023, Representation Engineering — https://arxiv.org/abs/2310.01405 ；Zheng et al. 2023, LLM-as-a-Judge — https://arxiv.org/abs/2306.05685
- Panickssery et al. 2024, LLM Evaluators Recognize and Favor Their Own Generations — https://dl.acm.org/doi/abs/10.5555/3737916.3740113 ；Dubois et al. 2024, Length-Controlled AlpacaEval — https://arxiv.org/abs/2404.04475
- Lakens 2017, Equivalence Tests — https://doi.org/10.1177/1948550617697177 ；TOSTER (R) — https://cran.r-project.org/web/packages/TOSTER/ ；Schuirmann 1987, TOST — https://doi.org/10.1007/BF01068419 ；Piaggio et al. 2006, CONSORT noninferiority — https://pubmed.ncbi.nlm.nih.gov/16522836/
- Schenker & Gentleman 2001, CI overlap — https://doi.org/10.1198/000313001317097960 ；Altman & Bland 1995, Absence of evidence — https://pubmed.ncbi.nlm.nih.gov/7647644/ ；Gelman & Stern 2006 — https://doi.org/10.1198/000313006X152649
- Nosek et al. 2018, Preregistration — https://doi.org/10.1073/pnas.1708274114 ；Simmons, Nelson & Simonsohn 2011, False-Positive Psychology — https://doi.org/10.1177/0956797611417632

**项目内部（【项目实测】，本次只读）**
- [CURRENT.md](./CURRENT.md) ；[MECHANISM_COMPLETE_V0.md](./MECHANISM_COMPLETE_V0.md) ；[SLOW_FAST_COUPLING_REPORT.md](../../experiments/exp30_fast_field_recall/SLOW_FAST_COUPLING_REPORT.md) ；[p4f_run6_slow.json](../../experiments/exp30_fast_field_recall/results/p4f_run6_slow.json)
- [F_TRACT_REPORT.md](../../experiments/exp31_slow_blackbox/F_TRACT_REPORT.md) ；[B_TRACT_REPORT.md](../../experiments/exp31_slow_blackbox/B_TRACT_REPORT.md) ；[SLOW_MOD_INTERFACE.md](../../experiments/exp31_slow_blackbox/SLOW_MOD_INTERFACE.md)
