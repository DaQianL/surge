# 开源交接说明：SurgeMind 快慢弦接入路径（保留但不启用）

> 用户 2026-12-19 17:02 口径：**保留 slow→fast / slow→语气 等接入路径，但不启用；后续开源/交给其他高手或更强 AI 时，把失败原因、证据、边界和下一步写清楚。**
> 当前**没有实际开源、没有打包、没有发布**；本文是给未来开源/交接用的说明与失败记录。封存 test 未读；产品未动；人评 PENDING。

## 1. 当前默认（启用） vs 休眠（保留不启用）

### 启用（实验档）
- **Qwen3.5-2B 底座**：冻结、不训练、不 LoRA；负责最终措辞/推理。
- **fast 召回（F1d，2.32M）**：按 cue 关联 + 涨落幅度 + 注意力从历史召回事实/词包；**不接 slow**（`p2_recall_head_current_best.pt` = F1d；P2 ep4 为 fallback）。
- **显式文本/两段式协议（实验档）**：F1d/hybrid-canonical-v4（无 gold 版：规则 + 豆包 NLI 只门控 DS 候选；probes alias 25/35=.714、complete .343、refusal .114、own wrong_fact 0、误杀 0/26；synth .9375；剩余 9 miss、age 11/12、complete 未达 .40；**非产品/非全过/人评 PENDING/未读 test**）。
- **slow**：黑盒慢状态（8.35M，h 768 + slow_mod 6 标量）保留；当前在默认输出链路中不启用 slow 语气/调 fast（见下）。
- **产品**：未接入上述实验机制；旧默认未动；封存 test 未读；人评 PENDING。
- **整合器**：未训练任何 integrator（按需不是必须；见 `INTEGRATOR_ON_DEMAND_2026-12-19.md`）。

### 保留但不启用（DORMANT / RESEARCH ONLY）
1. **slow→fast 耦合**：`exp30_fast_field_recall/src/slow_fast_features.py`、`p4f_*.py`、`p4f_*` 数据/checkpoints/results、`SLOW_FAST_COUPLING_REPORT.md`、`F1D_SLOW_INTEGRATION_REPORT.md`、`P4F_HEADROOM_CORRECTION.md`（待 fast 完成）——研究接口，不接产品默认、不默认开启。
2. **slow→语气（四条路线）**（`exp31_slow_blackbox`）：
   - 软前缀 6×2048 soft tokens（run2/run4b/run5/run6）；
   - teacher 反事实对 → L16 风格方向 → 激活 steering（B 路）；
   - 数据驱动 hard tokens（B4，失败）；
   - FiLM L16（v1 失败；v2 仅一次预注册，结果见 `F_V2_REPORT`/`TONE_BAKEOFF_REPORT`）；
   - slow→低 α steering（F v2；边界候选）；
   全部保留代码/ckpt/数据/结果，**不启用、不产品化**。
3. **整合器 1–2M FiLM/gated cross-attn 探针**：仅方案，未训练；按需条件见 `INTEGRATOR_ON_DEMAND_2026-12-19.md`。
4. **fast 常数/校准启发式（`trig−1`、`real_mean`）**：P4f headroom 更正后待 eval 复核；若通过，仅作为 **fast 校准启发式**保留，**不能记为 slow 机制**。

> 给未来研究者：这些脚本/ckpt 是研究复现资产，不是产品开关。要启用某条路径，必须在独立实验分支验证 **H（headroom）+ M（机制硬门）+ C（内容非劣）+ S（slow 特异性）+ U（同预算净效用）**，再做盲化人评，最后才可考虑产品；**不得默认打开，不得用 test 调参**。

## 2. 失败记录（为什么没启用）

### 2.1 slow→fast（P1 固定映射 → F1d；P4f run6 slow_mod + h 摘要）
**试了什么**：
- P1：`SlowBlackbox` + slow_mod 6 量（gain_a/noise_amp/med_I/attention_temp/swap_rate/trigger_bias）调制 fast 场；机制诊断显示 quiet vs meditation 能大幅改 fast 幅度/触发/换手（a≈.255 vs 1.59；raw p_speak .06 vs .997；swap quiet [7,3,0] vs med 0；slow_mod 六向 6/6）。
- 接入 F1d 的尝试：
  - P1 固定映射 + per-item 短历史 → slow_mod 跨 item 近常数（std .014–.018；real≈zero≈shuf，实际只剩通用噪声×1.5）；冻结 F1d+slow 特征 A1 全降（D_shuf probes .089→.075、synth .529→.511、fact_long .705→.677、natural .191→.157）；重训 slow12 持平略差；slow18 只有 probes 单点 .1505 但 dev 更差/覆盖低/对照无效 → 不采纳。
  - P4f：单 Qwen forward 抽 600 train+192 dev+419 eval 的 z_ctx/z_cur（1019 rows/162.4s，forward-only）；run6 学出 slow_mod（=0.75×P1 固定 + 0.25×learned）；完整接线：swap base .02×swap_rate、trigger_bias 进 cue/history 驱动（×3.0×(1+.20·trigger)）、slow6+h 摘要 13 维→FiLM/gate 条件化 F1d、五态混合训练（real/zero/shuf/med/off）、**F1d-600 同预算公平基线**、slow-off 与原 p2 特征 maxdiff 0.0。
**关键结果**：
- 学出 slow_mod 仍低方差（real_std .006–.05；real−zero 均值差小），但 **h 本身有差异**（real-zero cos .286–.513；real-shuf .592–.724）。
- 条件近塌缩：slow_gate std .0053（range .977–1.009）；slow-off 头≠F1d；head 退化（F1d-600 dev 1.0395、F1d-slow 1.0514 vs F1d .9532；D_shuf −.0287；real/zero/shuf/med/off 同崩 → 训练/协议失配，不是 slow 信号）。
- eval：F1d+slow-on 冻结场 C 过（D 差 CI 下界 ≥−.02），但 **S fail**：real−zero probes −.0049 [−.0078,−.0024]、synth −.0034、fact_long −.0059、natural −.0044（real 显著更差）；real≈shuf。
- **Headroom 更正（重要）**：`p4f_headroom` 原报告把“越低越好”的 score 读反。真实：base .9532；real_mean .94378（−.0094 更好，D .41355 变差 .0088）；**trig−1 .93766（−.0155 更好，D .41164 变差 .0107，hi .681/mid .078/ECE .025）**；trig+1 .96512（更差）；oracle_mod_fact .90347（−.0497 更好，但 D .38892 变差 .0335）；oracle_bias_pos .95562（略差）。→ **不是 headroom≈0；而是 score/校准有空间，但伴随 D_shuf/分离 tradeoff，且 slow real 没对准（real<zero、慢调制均值反而拖低 D）**；必须等 fast 的更正/eval 复核确定常数策略（仅 fast 启发式，非 slow 机制）。
**为什么失败/不启用（根因）**：
1. slow_mod 读出低方差是“源（per-item 短历史/单轮）、读出（6 标量/75% 固定式）、目标（未直接优化 fast 召回/校准）”三重结果，不只是头不够大。
2. 当前 slow 状态与“该选哪些记忆/该怎么校准”没有已被证明的因果关系；h 有差异 ≠ 有控制价值；`real<zero`、`real≈shuf` 是最直接否定证据。
3. 接线早期有缺陷（swap 基率 0 使 swap_rate 失效；trigger 只当特征；per-item 重置；慢的长时标/持久/冥想没跑到），P4f 修正后仍无正效应，且训练头失配。
4. 评估/采用规则：M/C/S 有必要；若看 score/校准 headroom，必须加 **H（先验 oracle headroom）** 与 **U（同预算净效用）**；D_shuf 退化 >δ=.02 或 real−zero 负向即一票否决，不能被 C 抵消。
**仍未验证/留给后来者**：
- 新错误切片（长时程、情绪/驱力确实影响取数的场景）先证明 oracle headroom 与 h→残差/oracle 动作可预测；再做冻结 F1d + 白化/内容正交 h 的低秩 q/k 残差 + per-slot gate、持久 session slow、真接触发/换手；多 seed/大 eval；常数/校准策略与 slow 机制分开记账；防“常数策略伪装成学习”。

### 2.2 slow→语气（四条主路线 + slow→α）
**共同事实**：slow h 对暖度有可解码信号（cached train/val：style_pred 投影 val r .630/R² .387；ridge h→warmth val r .648/R² .413；三分位 acc .79；teacher 暖冷轴 AUC .926/acc 1.0、内容正交后 bow R² −.107、长度相关 −.003）。**“能解码”≠“能因果控制生成”**，这是所有路线失败的总根因之一。
1. **软前缀**：修好条件化（own−zero cos .04；own−shuf cached .28 / direct .686），但生成 own≈shuf、未稳超 base、从未超 explicit_warm；六个软 token 对 2B 冻结底座的语气控制弱。
2. **teacher 反事实对 → L16 steering**：α.5/.75 边界正（GLM 16 题 base 3.312/2.812/2.875/3.062 → α.5 3.812/3.375/3.188/3.312；explicit 3.938/3.875/2.625/3.375；Doubao 反转/混合），但 **steer−base warmth CI 含 0、best_warmth 0、跨 judge 不一致、且 slow 通常 ≈ 换错/zero、没证明 slow 特有增益**；α≥1 过驱、α3 崩；explicit 稳定最强。保留低风险边界候选；**方向可学不等于 slow 驱动成功**。
3. **数据驱动 hard tokens**：embedding 投影无有效中文候选；bigram 暖词 4 个/cold 空；hard_warm 100% 截断/eos 0 → 失败；离散 token 不适合当前 2B 底座/数据。
4. **FiLM L16（v1）**：0.32M；[c,h_slow]→γβ；oracle-c 混训 73 对×3；CE+KL.5+style.5；160 步。film_slow 暖度 3.188/3.375 < base 3.312/3.875；content 豆包 2.562 vs 3.375（−.81）；长度 −27…−36 字/更建议化；film_slow≈film_warm（slow≈oracle）；film_warm−cold +.125/+.25 不显著（s .882 vs target 1.604）；c_tone 多数 > 训练 warm（2.13 vs .427）严重 OOD。**不是固定暖模板，而是更短、更克制/建议化的改写；内容/emo 负面明显且无暖度收益 → 不采用**。
5. **FiLM v2**：只完成数据/校准（600 原回复、slow-c 单目标+clamp、强 KL/长度正则、bottleneck128、β 网格）；时间盒内未训练/未评 → **不下“修掉/没修掉”结论**；留给后来者按一次预注册验收（warmth≥explicit−.1、内容 CI≥−.1、长度±10%、guard 补跑；不过即永久停）。
6. **slow→低 α steering（F v2）**：c_slow（f_hslow 近似 OOD）→α=clip(.30+.25z,.10,.60) 均值 .425；16 题双 judge：slow_alpha−base warmth GLM +.375 [−.158,.908]/Doubao +.188 [−.438,.813]、nat/content 无负向、长度−4.7%、guard fact/eos/digits 1.0；但 CI 含 0、**high−low 两 judge 不同向**（GLM +.375/Doubao 0）、best_warmth 2–3/16 vs explicit 9–12/16、远低 explicit（−1.0/−.69 warmth）→ **低风险边界候选，不是稳定净增益/机制完整；不采用为产品机制**。
7. **行为型硬指令**：尚未试（专家建议作强基线/兜底；可能比 explicit 更自然）；FiLM v2/行为码本/原版 slow 特征重算 c 是下一步留给后来者的明确实验。
**评测/采纳教训**：
- 16 题双 LLM judge 只能下大效应排序，不能下小效应/“可用/像人”；人评需分层 100–150 题×3 人盲评、Krippendorff α≥.6、预注册偏好≥60%/明显负面≤10%/事实不降；LLM judge 只筛选，盲化人评后 test 只解封一次。
- explicit_warm 是暖度上界但不是默认（自然度有代价）；任何学习路线必须**超 explicit 或与之非劣且自然度/内容更好**，不能只超 base；不能把固定 α/常数/指令的收益记给 slow。
- near-equivalence 用配对 bootstrap 95% CI 下界 ≥−δ（δ 预注册；.02 仅非劣界非收益；CI 重叠/p>.05 不算）；real−zero 负一票否决；证据不足→inconclusive，不采纳。

### 2.3 整合器（未训练）
- 按需条件：内容/状态已给对但底座用不起来（adoption gap），且不是 recall 覆盖/错误；先 1–2M gated cross-attn/FiLM/resampler 探针；8GB 显存先探；不默认 8.5M；不训 Qwen；不回灌 fast/slow。当前显式文本在 synth 已有效、slow 语气无净增益，未触发。

## 3. 评测/证据 caveat（开源时必须写明）
- **guard 去 eval-gold 化**：hybrid-v4 原 .743 alias 依赖“其它题 gold/别名”冲突词表；无 gold 诚实版：规则+豆包 NLI 只门控 DS → .714 alias/complete .343/refusal .114/own wrong_fact 0/误杀 0/26；纯规则 .743/ownWF .057；70k 泛词表 .543；**不得把 .743 当无 gold 部署成绩**；v4 全量 NLI 过严（误杀 4/26）。外部实体/主题表、NLI 成本/延迟、语义幻觉（probe_34“试过表达”）都记在 `P4D_GUARD_REPORT`。
- **hybrid/DS 数学口径**：`F1d` 是内容优先 score（**越低越好**），不是 F1；P4f headroom 已发生符号误读并更正；以后先确认指标方向/参照系。
- **数据泄漏/多轮/去重**：exp30 重建已清 train→eval pair/current 重叠；exp31 训练/验证/test 策略；test 封存；任何新实验不得用 test 调参。
- **G1/G4**：slow G1-N 仅 bow_svd8 单族“无泄漏证据”，不能称零泄漏；G4 tone 校准-两极化 Pareto fail、content gate h 不可学 → content guard 必须外置；G2 风格 R²≈.37–.39 中等；G5/slot/slow_mod 6/6 等见报告。
- **F1d/hybrid 剩余缺口**：probes 剩 9 miss、complete .343<.40、age 11/12、synth F_shuf 1/32；未产品/未读 test/人评 PENDING；F1d 不扩参（2.32M 未欠拟合）。

## 4. 给后来者/更强 AI 的优先清单
1. **Tone**：先做 E1 tone 淘汰赛（base / explicit_warm / 3 条行为型硬指令 / 固定 α.5 / slow_alpha 用**原版 slow 特征**重算 c / slow_high-low；双 judge + guard + 预注册 C/S）；FiLM v2 仅一次预注册验收；若行为指令/explicit 胜出且 slow 无增量，明确“slow 不驱动语气”，固定指令可用；若 slow→α 有真实 S（real>zero/shuf、剂量反应、两 judge 同向）且 C 过，再谈慢驱动强度。扩题/多 seed/人评后再定，不要用 16 题宣称“像人”。
2. **slow→fast**：除非出现新切片（长时程/情绪/驱力真影响取数）的 **H>0** 且 h 能预测残差/oracle 动作，否则不训练；有 H 才做 h 白化/内容正交的低秩 q/k 残差+per-slot gate+持久 slow+真接 swap/trigger，多 seed/大 eval；常数/校准策略（如 `trig−1`/`real_mean` 若 eval 复现）单列为 fast 启发式，不记 slow。
3. **fast 质量**：补 hybrid 的 9 miss/complete/age/refusal；guard 去 eval-gold 化（外部实体/主题词表、NLI 成本/精度、误杀）；synth F_shuf 残余；评测集分层/人评；扩参触发条件（真实 span+数据后仍欠拟合才 5–10M；不盲扩）。
4. **整合器**：仅当 H/adoption gap 明确且显式文本/FiLM 上限已到；先 1–2M 探针、先显存步骤、独立于 fast/slow、不回灌；不默认 8.5M。
5. **产品/算力**：接上后先跑“正常一轮+后台 tick 1h”实测（CPU/GPU/显存/延迟）；当前估算 fast 小场/tick 轻、Qwen 才是大头；真实场规模/后台 tick 频率要实测；产品默认仍旧，开源/打包未做，待用户明确指令。

## 5. 关键文档/资产索引
- 总状态：`CURRENT.md`；`EXPERT_CONSULT_2026-12-19.md`（Kimi/Qwen/GLM 会诊）；`METHOD_SCOUT_SLOW_FAST_2026-12-19.md`、`METHOD_SCOUT_FAST_SLOW_2026-12-19.md`；`INTEGRATOR_ON_DEMAND_2026-12-19.md`。
- slow：`exp31_slow_blackbox/{S2B2_FINAL,F_TRACT_REPORT,B_TRACT_REPORT,P3_REPORT,P4_PLAN,SLOW_MOD_INTERFACE,STATUS,MANIFEST}`；`F_V2_REPORT`/`TONE_BAKEOFF_REPORT`（待收尾）；`results/p2/run6_flatcos`、`results/f_tract*`、`results/b_tract`、`data/b_tract`。
- fast：`exp30_fast_field_recall/{P2_REPORT,P2_DIRECT,P3_REPORT,P3D_REPORT,F1_REPORT,F2_REPORT,F3_REPORT,P4A_REPORT,P4B_REPORT,P4C_REPORT,P4D_GUARD_REPORT,P4_PLAN,F1D_SLOW_INTEGRATION_REPORT,SLOW_FAST_COUPLING_REPORT,STATUS,MANIFEST}`；`P4F_HEADROOM_CORRECTION.md`（待 fast）；`results/p4*`、`checkpoints/p2_recall_head_*`、`data/p4f_*`、`src/p4f_*.py`、`src/slow_fast_features.py`。
- 开源时再做：脱敏（本机路径/数据/密钥）、许可证/依赖、test 封存与数据卡、失败记录随 README 一起发布；**当前未执行开源/打包**。


## 6. 2026-12-19 18:05 最终状态补记（以本节为准，覆盖前文未定项）
- **slow+FiLM v3a = 唯一实验档 slow 接入候选（默认 off）**：`SLOW_FILM_MODULE.md`、`film_v3a.pt`（942,464 参数，L12+L16，β=.25）；无显著负面（相对 base：长度 +2.7%、tieba .25≤.375、warmth/emo/nat/content 全 0 或小幅正；major 1–2/16；guard film_slow fact/digits 1.0、eos 3/4 caveat）；slow 边界参与（film_slow−zero GLM +.188 [−.010,.385] 3/13/0、Doubao +.062；slow−low +.375/+.188；high−low GLM +.375 [.072,.678]；slow≈high > zero/low）；不满足严格 CI>0/稳定净增益；不是产品、未读 test、未训 Qwen、人评 PENDING；需多 seed/32+ 题/人评 100–150×3 才能谈启用。模块接口：`MODULE_DEFAULT_ENABLED=False`；关=base、开逐字复现 film_slow；fallback base/explicit_warm/behavior3；未接产品。
- **FiLM v3b = 负结果/不采纳**：c-dropout15%+CFG w=1.0；B 成立（guard film_slow fact/eos/digits 全 1.0，修掉 v3a eos .75；长度 −2.1%、tieba .25），但 A 更弱（slow−zero 两 judge 均 +.062；high−low CI 含 0；film_slow−high 负向；仅 film_high（z=+1.5）偏暖/自然，slow≈zero/low<high → slow 未参与）；保留为负证据。
- **E1 tone 淘汰赛结论**：slow 不驱动语气（原版 slow 特征 slow_alpha 暖度 +.125 CI 含 0，OOD 近似高估）；explicit_warm 暖度上界但自然度代价（GLM −.69）；**behavior3（克制复述/不评判/不主动建议）自然度 +.75/+.69、内容 +1.13/+1.00、历史贴合 best，但暖度不增、emo 更低** → 最佳非 slow 自然/内容 fallback；B1 过短/B2 套话淘汰；固定 α.5 小幅暖度但非 slow 驱动。
- **fast 最终实验档**：F1d 最优召回头；plain F1d 基线；v4 Qwen-hybrid 对照（无 gold 版 alias .714/complete .343/own wrong 0/误杀 0）；**v5_blend_K1 template-first**（probes alias .7714/complete .400/refusal 0/own wrong .0286/age 12/12；synth 1.0；非 Qwen 生成）；**v5_selector template-first**（+外部豆包 gold-free 语义选择器，只看 own 历史/own 候选，无 eval gold；alias .8857 31/35/complete .5143 18/35/refusal 0/own wrong .0286/age 12/12；synth 1.0；**gold-free 规则 guard 误杀 3/31、漏 1/1 → 不可用**；无 eval-gold 词表；不入产品/未 Qwen direct）。所有 fast 结果均为实验档/非全过/人评 PENDING/未读 test。
- **slow→fast**：P4f 不采纳；headroom 更正见 `P4F_HEADROOM_CORRECTION.md`（dev score/校准有空间但 D_shuf tradeoff、slow real<zero/real≈shuf；eval 常数不复现）；`slow_fast_features.py`/`p4f_*`/ckpt/results/报告保留，**DORMANT/NOT ENABLED**；不再开优化。
- **其他旧 slow→语气路径**（软前缀、teacher steering、hard token、slow→α、FiLM v1/v2）全部 DORMANT/封存，保留证据；**整合器未训练**；按需条件见 `INTEGRATOR_ON_DEMAND_2026-12-19.md`。
- **产品/开源**：产品默认未动；未打包、未实际开源；test 封存未读；人评 PENDING；Qwen 权重未训练；本文件 + `OPEN_SOURCE_HANDOFF_SLOW.md` + `OPEN_SOURCE_HANDOFF_FAST.md` + `EXPERT_CONSULT_2026-12-19.md` + 两轮 `METHOD_SCOUT_*` 是开源交接底稿，正式开源前再做脱敏/许可证/数据卡/失败记录合稿。
