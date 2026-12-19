# OPEN_SOURCE_HANDOFF — fast 部分（exp30 / F1d + slow→fast；2026-12-19 17:05；供 root 汇总）

> 用途：开源时如实说明 fast 侧做了什么、为什么 slow→fast 当前不启用、哪些已验证/未验证、坑与给更强 AI/其他高手的下一步。**不夸大、不宣称 slow 有效/产品/G4/人评；不读 test；不扩参；不训 Qwen**。
> 状态：**slow→fast 接入路径保留但 DORMANT / NOT ENABLED（研究接口；不接产品、不默认开启）**。**F1d = 默认性能最优/fallback；plain F1d = 单模型 direct 基线；hybrid-canonical-v4 = 实验档 direct protocol candidate（非产品/非全过/人评 PENDING）**；**无满足 M+C+S 的机制完整主候选**。

## 1. 尝试了什么
- **背景**：exp31 慢状态（SlowBlackbox / run6 学出 slow_mod）能否调制 exp30 快场召回（F1d：cue32+anchor+pair+cov，2.31M；2.32M 未欠拟合，不扩参）？
- **P4e（第一版接入，负）**：P1 SlowBlackbox 固定映射 + per-item 重置 + 1–3 条短历史 + 3×quiet → slow_mod 跨 item std .014–.018、real≈zero≈shuf → 实际只做通用噪声 ×1.5；A1 冻结 F1d 被拖低（D−Dshuf probes .0893→.0751、synth .5294→.5114、fact_long .7053→.6772）；A2 重训 slow12 无增益、slow18 仅 probes 单点且对照失效 → 不采纳。
- **P4f（第二轮完整接入，负；已交付完整 wiring）**：
  - 单 Qwen **forward-only** 抽 exp30 z_ctx/z_cur（600 train 分层 + 192 dev + 419/227 eval = 1019 rows，162.4s；无 target/gold；未训 Qwen；抽完释放）；run6 `P2SlowNet` strict；natural 多轮 `run_states` 持久、synth `run_cur_only`；`slow_mod`（75% P1 + 25% learned）。
  - **六量真接**：gain/noise/med/attn 乘入场；**swap_rate→swap_p0=0.02×swap_rate（slow-on；off=0，与 slow 分离）**；**trigger_bias→cue/history drive ×3.0×(1+0.20·trigger_bias)**；slow-off 精确=原 p2 X（dev/eval maxdiff 0.0）；F1d on off 复现 A0。
  - **F1d-slow 头**：F1d 配方 + 可训练 FiLM（19→2×12 场特征 γ/β 零初始化）+ slow_gate（19→64→1 加 logit 零初始化）；训练 600×{real,zero,shuf,med,off}=3000 recs；F1d-600 公平基线（同 600 real、slow_dim=0）；GPU 小头 .86GB，不训 Qwen。
  - **headroom 审计**：dev-192 常数 mod 网格 + oracle 逐 item gate bias + oracle 逐 item mod；eval 仅一次复核 trig−1/real_mean/gain0.9 等常数；slow19→逐 item D 增益的 5-fold CV 预测力探针。
  - **bounded step 2**：h→gate/mod selector 探针显示 h 有 D 增益预测力（CV R² .54–.58）但与 score/校准 headroom 不对齐、常数 eval 在 natural 超 δ → **未训 selector；停止 slow→fast 训练线**。

## 2. 关键结果（正确数字；注意符号）
- **F1d dev**：score **.9532（F1d 内容优先 score，越低越好；不是 F1 指标）**、D−Dshuf .42238、fact_cov .21054、raw_hi .63562、raw_mid .10531、ECE .03301。
- **F1d-slow dev**：score **1.0514（Δ +.0982，远超容差 .015）**、D_shuf **−.0287**；F1d-600 基线 1.0395（Δ +.0863，D .1128）→ **F1d-slow 比同 600 基线还差；FiLM 条件化无益且破坏 D_shuf**。
- **eval（D−Dshuf）**：F1d off probes .0893 / synth .5294 / fact_long .7053 / natural .1909；**F1d+slow-on 场冻结** .0840 / .5304 / .6977 / .1780 → **C 通过**（paired D diff CI 下界 −.0100/−.0049/−.0180/−.0181，均 ≥−.02；cov/ECE 容差内），但 **S 失败**：real−zero probes −.0049 [−.0078,−.0024]、synth −.0034、fact_long −.0059、natural −.0044（real 显著更差）；real−shuf≈0。**F1d-slow** probes −.1892 / synth −.1355 / fact_long −.0913（C 崩；zero/shuf/med/off 对照有效）→ **M fail（条件近塌缩、slow-off head≠F1d）+ C fail + S fail → 不采纳**；F1d+slow-on 场 **M partial + C pass + S fail → 不作机制主候选**。
- **headroom 更正后真实结论**：dev score/校准确有空间（**oracle 逐 item mod score −.0497**、最佳常数 **trig−1 −.0155**、**real_mean −.0094**；**trig+1 是 +.0119 = 更差，不是最佳**）；但伴随 **D_shuf tradeoff**：oracle D −.0335（超 δ）、gain0.9 D −.086（远超 δ）、trig−1/real_mean D −.0107/−.0088（δ 内但 fact_cov 略降）。**eval 复核不复现**：trig−1 scoreΔ probes −.0001 / synth +.0008 / fact_long +.0024 / natural −.0012；**natural D −.0402 [−.0452,−.0352] 超 δ**；real_mean natural −.0228 [−.0264,−.0192] 超 δ；gain0.9 四 split D 全超 δ → **常数/校准启发式不采纳**。
- **run6 slow_mod 低方差**：real_std probes .0122/.0132/.0055/.0059/.0086/.0291；slow_gate std .0053（range .977–1.009）；hcos(real,zero) dev .286/probes .513；hsum13 多数维近 0。**failure = 源（h 差异）→ 读出（75% P1 压扁/6 标量+摘要）→ 目标（无下游梯度奖励变化）三重塌缩 + 协议失配**；不是“slow 永远不能调 fast”。
- **headroom 在 score/校准 ≠ slow 有效**：headroom 主要靠全局 gain/trigger 校准偏移；slow real 未对准（real<zero，S fail）；h→D-gain 虽有预测力（R² .54–.58）但不与 score/校准对齐，且 D 变化方向不与 headroom 双赢。
- **评测口径提醒**：P4f 的“score”是 F1d 训练/选型的 content-first 分数（越低越好，含惩罚项，>1 正常），**不是 F1/F2 指标**；D_shuf = 配对 own−shuf eff_pos 差；C 用预注册 δ=.02 的 paired CI 下界（不用 p>0.05/CI 重叠冒充等价）；S = real−shuf/zero 的 D 差 CI 下界 >0。

## 3. 已验证 vs 未验证
- **已验证**：slow→fast 完整 wiring 可运行、slow-off 等价（0.0）、五对照有效、F1d-slow/F1d-600/F1d A/B、dev headroom（oracle/常数/预测力）、eval 常数复核（一次）、M/C/S 判定；F1d 默认/fallback/v4 实验档；hybrid 实验档数字（alias .743/complete .343/refusal .086/own wrong_fact 0/age 11-12；synth .9375；F_shuf probes 0/35、synth 1/32；guard 词表 caveat 见 P4C/P4D）。
- **未验证/还缺**：**直接 h（768-d）低秩 query/key 位移 + per-slot gate + FiLM**（本轮只 slow6+hsum13 标量 FiLM/gate）；**长时标持久 slow**（τ→128、跨多轮/长 quiet/冥想；natural 用了持久但 synthetic 单轮、时标有限）；**h→fast 控制残差的可预测性**（应先证 headroom 与 h 预测对齐再训）；**多 seed/更大 eval**；**direct 端到端**（未跑：无正向 eval 信号；Qwen 留给 slow FiLM/steering；不宣称 G4/人评）；**eval-gold guard 去 gold 化**（P4d 已披露：guard 冲突词表来自其它题 gold；gold-free 词表 coverage 48.7%/误杀高；v4 的 .743 不可当无 gold 成绩）；**hybrid 9 miss / complete .343 / age probe_05 / synth ev_name_05 与 ev_pref_02 / F_shuf synth 1/32**；**per-item reset/短历史、swap base=0 失效、trigger 只当特征**等 P4e 坑已在 P4f 修（但长时标未测）。

## 4. 给更强 AI/其他高手的下一步（不启动；按优先级）
1. **先证 headroom 与 h 预测对齐**：在 train 学、dev 验，构造 oracle 目标 = **score/校准改进**（非仅 D），检验 h（768-d 低秩/白化/去内容 PC）能否预测 per-item 校准收益；同时约束 D_shuf 不超 δ；若不能对齐 → 不要训 readout；可先做全局校准策略（但要 eval 多 split 稳定、natural 不超 δ；本轮 trig−1/real_mean 在 natural 超 δ、eval 不复现）。
2. **h 直连低秩条件化**：`s_i = ((q + W_q h)·(k_i + W_k h))/√d`（r=4–8）+ per-slot gate `α_i=sigmoid(a_i+b_i·h)` + head hidden FiLM；零初始化/低秩/weight decay；对照 6 标量/摘要；2 seed；先 dev 后 eval 一次。
3. **持久 slow 长时标**：跨多轮/长 quiet/冥想（τ→128），记录 slow_mod/特征方差随轮数；不要 per-item 重置+3 quiet。
4. **常数/校准策略另列**（非 slow 机制）：trig−1/real_mean/gain 等全局偏移在 dev 有 score 空间，但 eval natural D 超 δ、score 增益不复现；若要保留，需预注册 δ、多 split、paired CI、D_shuf 优先不伤；不要把校准策略包装成 slow 机制。
5. **guard 去 gold 化**：外部实体/主题词表替换“其它题 eval gold”冲突词表；重算 precision/recall/误杀/拦截（v4 DS 候选未单独重算）；F_shuf synth 1/32。
6. **hybrid 修复**：age probe_05（只留年龄句/去 context/二次生成）、complete 对齐 attrs（目标 ≥14/35）、synth ev_name_05/ev_pref_02、剩 9 miss；人评；不读 test/不改 product/不扩参。
7. **F1d 自身**：2.32M 未欠拟合，先不扩参；若继续，同协议对照 F1d 并过 M/C/S/内容门槛。

## 5. 坑（踩过）
- **符号/指标误读**：`score_from` 越低越好、非 F1；曾误写“headroom≈0/trig+1 最佳”（已更正，见 `P4F_HEADROOM_CORRECTION.md`）。**dev score 选参易过拟合**：dev trig−1 −.0155 / real_mean −.0094 在 eval 仅 −.001~+.002，natural D 超 δ。
- **slow_mod 低方差 = 源+读出+目标**：run6 0.75×P1+0.25×learned；6 标量+13 摘要不够；h 有差异（cos .29–.51）被压扁；要 h 直连/低秩 + 下游梯度奖励。
- **协议失配**：per-item reset/1–3 短历史/3 quiet（P4e）→ 只能测瞬时；swap base=0 → swap_rate 失效；trigger 只作 X18 列不生效（P4f 修：base .02、trigger 进 drive；但仍未接“是否说话”scheduler）；同管线/同 seed 公平基线（F1d-600 vs F1d-slow）必做；F1d 是触发后召回头，slow 应影响触发/冥想/注意力/换手/探索。
- **eval-gold guard caveat**（P4d）：guard other-fact 词表来自数据集其它题 gold；本题 gold 不用于检索/渲染/选择/评分；所有旧 guard precision/recall/误杀数字为该词表下；v4 DS 候选未单独重算；gold-free 词表覆盖 48.7%、G_free v4 .543；**不得把 .743 当无 gold 部署成绩**。
- **slow18 类对照失效**（只存 real、controls 被覆盖 → 四条件同）；本轮 P4f 五对照齐全有效；**必须检查对照是否真生效**。
- **F1d-slow 崩**：FiLM/gate + 19 维（含近常数 hsum）在 600×5 混合训练下 dev 1.0514/D_shuf −.0287；不是“再加 readout 就行”，是协议失配/无对齐信号；先修数据目标/对齐。
- **Qwen 窗口**：单实例串行；本轮 1019 rows/162.4s forward-only；未训 Qwen；抽完释放；不与 slow 并发第二 Qwen。
- **不读 test / 不改 product / 不扩参 / 不宣称产品/G4/人评**；所有 P4f 结论为实验档；**DORMANT / NOT ENABLED**。

## 6. P4c-v5 template-first 协议候选（2026-12-19 17:50；fast 自身修复）
- **v5_blend_K1**：在 v4（Qwen hybrid）上仅用确定性 own-bundle 模板修复：age 12/12（own digit_value→“你今年N岁。”）、self-name/city、ev_name_05（“你叫许清和，你让我叫你许清和。”）、ev_pref_02（“你喜欢手冲耶加雪菲。”）、topic refusal/plain_fallback→K1 双模板；其余 keep v4。
- **结果**：probes alias **.7714（27/35）**、strict .7429、first .5714、complete **.40（14/35=age12+name10+city14）**、rel .0913、refusal 0、own_wrong_fact **.0286（1/35 probe_30）**、age **12/12**；synth alias **1.0**、strict 1.0、first .9375、complete .50、own_wrong_fact 0。目标全达（complete 刚好 .40），但 **template-first 非 Qwen 生成、complete 无余量、guard-free 规则 flag 0 漏 1 例 own-history 干扰**；仍 miss 8（17/18/21/23/24/25/29/30 topic，均在 own 节点但 gold-free 排序选不出）；topic complete 0。
- **状态**：v4 仍 Qwen-hybrid 对照（原数字不变）；**F1d 仍最优召回/不换头/不扩参**；v5 = 实验档 template-first 协议候选（非产品/非全过/人评 PENDING）；**未跑 Qwen direct（模板修复无需生成；Qwen 留给 slow；未起 Qwen）**；未读 test/未改 product/未训 Qwen；slow→fast DORMANT/NOT ENABLED 不变；src/p4c_v5.py、esults/p4c_v5_offline.json、P4C_V5_REPORT.md 保留可复现。

## 7. v5 + gold-free 语义选择器（2026-12-19 17:50；外部 doubao；未起 Qwen）
- 8 topic miss → doubao-seed-2.1 via mmr_chat（prompt=问题+own 历史片段+own 候选词；无 eval gold；2 批×4；8/8 解析；47/87s）：21 离婚/23 失眠/24 丈夫/25 工作✓；17 网络/18 嫉妒/29 工作/30 感情✗（4/8）。
- **v5_selector**：probes **alias .8857（31/35）/strict .8286/first .6857/complete .5143（18/35）/rel .0645/refusal 0/own_wrong .0286（probe_29）/age 12/12**；synth 1.0/.50/0；miss 4（17/18/29/30）。**gold-free 规则 guard：误杀 3/31（19/22/28）、漏 29、precision/recall 0 → 不可用**；未用 eval-gold 词表，但需更强 gold-free guard；template-first 非 Qwen；v4 不变；F1d 最优；未起 Qwen/未读 test/未改 product/未扩参；slow→fast DORMANT。仍缺：4 miss、guard、生成式对照另约、人评。
