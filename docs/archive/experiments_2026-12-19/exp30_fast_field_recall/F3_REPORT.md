# F3 报告：assert-memory 提示协议对照 + F1d+F2a 融合/union（2026-12-19 14:08–14:25）

> 依据 root 14:07/14:12 指示：F3a assert-memory 协议对照（不重训；F1d + F2a 两头；probes35+synth32；单 Qwen 冻结 greedy、显式 eos、max_new 32/A 40）；F3b F1d+F2a 集成/union（先 eval，须 dev < .9532 + D_shuf ≥ F1d + probes 覆盖/raw gate 改善才替换/进 direct）；F3c 留 P4；不扩参数、不读 test、不改 product、不训 Qwen；单 Qwen 与 slow 串行。
> **结论（先看）**：
> 1. **assert-memory 明显提升“采用率”，但不是干净的主协议**：F1d assert 把 probes **O_text .400→.657**（complete .114→.371、age_correct_num .917、age_wrong 0、refusal .600→.114），但 **probes F_text 仍 .086**（0/12 age 命中，recall 缺 fact 时模型改用 partial token 编造：age_wrong_num .083），且 **synth F_text .906→.781**（strict .906→.781、complete .469→.281、rel .475→.356；ev_pref_02 “雪菲做的咖啡”、ev_pref_06 推《三体》、ent_03/04/08 “不知道”）；F_shuf probes wrong_fact 0 但 synth wrong_fact .156 不变、halluc .156→.188。
> 2. **F2a + assert**：probes **F_text .086→.171**（strict .143、first .114、complete .057、refusal .857→.314），synth **F_text .75**（≥.75 门槛，但低于 F2a plain .844 / F1d plain .906）；**代价**：probes age_wrong_num **.333**、F_shuf probes **wrong_fact .086**/halluc .086；synth F_shuf wrong_fact .031。
> 3. **F1d∪F2a union top8 + assert（一次）**：probes **F_text .343**（12/35；strict .343、first .257、complete **.171**、age_correct .50、age_wrong .25；D−Dshuf **+.314 [+.143,+.486] 显著**、complete +.171 显著）；synth **F_text .75**（24/32；strict .75、complete .281、rel .353；D−Dshuf +.719 显著）；**代价**：probes F_shuf **wrong_fact .20**（7/35 采用错历史事实）、halluc_other .286；synth F_shuf wrong_fact .125、halluc .188；probes tpl .371、F_shuf tpl .543。
> 4. **F3b 融合（logit 均值 0.5/0.5）**：dev 内容优先 **.9577 > F1d .9532**（不满足替换）；eval probes union top8 fact **.638**/rel .380/complete .086、raw hi .726/mid .072、eff .953/.015、ECE .054/Brier .104、D eff **+.062 [+.024,+.103]**（< F1d +.089）；synth union .979/.887/.656、D **+.530 [+.439,+.616]**（≈F1d .529）；natural D .240（>.191）、fact_long D .696（<.705）；→ **union 覆盖强但 D_shuf probes 不达 F1d、dev 不达 → 不替换 F1d、不进入 head 替换；union 仅作为 assert 协议的一次直接对照（已跑）**。
> 5. **状态**：**F1d 仍当前最优召回头**（`p2_recall_head_current_best.pt`；P2 ep4 fallback）；**plain F1d 仍是 direct 主基线**（synth F_text .906 / probes .086；O_text .400）；**assert（+union）记为 experimental direct protocol candidate**：仅当召回覆盖高/Oracle 时显著提升 probes 采用（.400→.657；.086→.343），但 synth 有代价（.906→.75–.781）、错历史事实被采用（wrong_fact probes .20 / synth .125–.156）与年龄数字错误（.25–.333），**不是产品/非全过**；P4 做“按召回覆盖/置信度条件启用 assert”的混合协议 + 幻觉 guard。

## 1. F3a 协议/结果（单 Qwen 空闲窗口；均 greedy、eos=[248046,248044]、max_new 32/A 40；`direct_integration.py --prompt-mode assert`，C/A 复用 P2_DIRECT 同协议）

**assert system 提示**（中性措辞，按 root 建议）：
`你是...中文对话伙伴。\n\n【记忆】以下是你记得的用户历史事实，可能不完整；若与问题相关请直接采用，不要声称不记得；无相关信息才说不知道；不要编造【记忆】之外的事实：{recall_txt}。`
plain 为原 “【记忆召回】…不相关就忽略” 提示。**C/A 不变**（A probes .743/synth .875；C 0/0）。

| 头/协议 | 集/条件 | alias | strict | first_sent | complete | rel_cov | refusal | wrong_fact | halluc_other | age_correct / wrong | hit_max / eos / tpl |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---|---|
| **F1d plain**（已有） | probes F_text | .086 | .086 | .057 | .000 | .034 | .829 | — | .029 | — | 14 / 21 / .343 |
| | probes F_shuf_text | .000 | .000 | .000 | .000 | .010 | .971 | **.000** | .000 | — | 15 / 20 / .457 |
| | probes O_text | .400 | .371 | .286 | .114 | .203 | .600 | — | **.086** | — | 11 / 24 / .229 |
| | synth F_text | **.906** | **.906** | .844 | **.469** | **.475** | .062 | — | .000 | — | 3 / 29 / .000 |
| | synth F_shuf_text | .031 | .000 | .000 | .000 | .133 | .156 | .156 | .156 | — | 9 / 23 / .063 |
| | synth O_text | .906 | .875 | .906 | .313 | .475 | .031 | — | .000 | — | 2 / 30 / .000 |
| **F1d assert** | probes F_text | .086 | .086 | .029 | .029 | .017 | **.314** | — | .029 | .083 / .083 | **2 / 33 / .571** |
| | probes F_shuf_text | .000 | .000 | .000 | .000 | .012 | .371 | **.000** | .000 | — | 5 / 30 / .657 |
| | probes O_text | **.657** | **.629** | **.486** | **.371** | .105 | **.114** | — | **.200** | **.917 / .000** | 4 / 31 / .286 |
| | synth F_text | **.781** | .781 | .750 | .281 | .356 | .000 | — | .000 | — | 4 / 28 / .063 |
| | synth F_shuf_text | .031 | .000 | .000 | .000 | .090 | .000 | **.156** | .188 | — | 9 / 23 / .125 |
| | synth O_text | .813 | .813 | .750 | .344 | .415 | .000 | — | .000 | — | 4 / 28 / .063 |
| **F2a plain** | probes F_text | .086 | .086 | .086 | .000 | .030 | .857 | — | .000 | .000 / .000 | 14 / 21 / .543 |
| | synth F_text | .844 | .813 | .813 | .406 | .453 | .031 | — | .000 | — | 4 / 28 / .000 |
| **F2a assert** | probes F_text | **.171** | .143 | .114 | .057 | .029 | .314 | — | .000 | .167 / **.333** | 8 / 27 / .343 |
| | probes F_shuf_text | .029 | .029 | .000 | .000 | .016 | .286 | **.086** | .086 | — | 7 / 28 / .571 |
| | synth F_text | **.750** | .719 | .750 | .313 | .351 | .000 | — | .000 | — | 4 / 28 / .031 |
| | synth F_shuf_text | .031 | .031 | .000 | .000 | .082 | .000 | **.031** | .031 | — | 6 / 26 / .125 |
| **union F1d∪F2a top8 + assert** | probes F_text | **.343** | **.343** | **.257** | **.171** | .029 | .257 | — | .029 | **.500 / .250** | 6 / 29 / .371 |
| | probes F_shuf_text | .029 | .029 | .000 | .000 | .007 | .257 | **.200** | **.286** | — | 7 / 28 / .543 |
| | synth F_text | **.750** | .750 | .750 | .281 | .353 | .000 | — | .000 | — | 3 / 29 / .031 |
| | synth F_shuf_text | .031 | .031 | .000 | .000 | .101 | .000 | **.125** | .188 | — | 10 / 22 / .094 |

- **D vs shuf（union+assert，paired 5000）**：probes F_text−F_shuf alias **+.314 [+.143,+.486] 显著**、complete +.171 [+.057,+.314] 显著、输出相同率 .057；synth alias **+.719 [+.563,+.875] 显著**、complete +.281 [+.125,+.438] 显著、相同率 .031。→ 协议仍**内容特异**（own≫shuf own-gold 命中），但 wrong-fact 率显示错历史事实也被采用（probes .20/synth .125）。
- **关键判读**：
  - **assert 的作用是“降低拒答/提高采用”**：probes F_text refusal .829→.314、O_text .600→.114、F_shuf .971→.371；F2a probes F_text refusal .857→.314。**当 recall 足够（O_text / union）时，采用率转化为 alias**：O_text .400→.657（complete .114→.371）；union F_text .086→.343（age_correct .50）。
  - **但 assert 有真实代价**：① **synth F_text 下降**（F1d .906→.781；F2a .844→.75；union .75）——部分 recall 不完整/带噪声时，模型“硬采用”反而给出错误/不完整答案（ev_pref_02 “雪菲做的咖啡”、ev_pref_06 推《三体》、ent_03/04/08 “不知道”）；② **错历史事实被采用**（union probes F_shuf wrong_fact .20、synth .125；F1d assert synth .156）；③ **年龄数字错误**（F2a assert probes age_wrong .333；union .25）与 **halluc_other**（F1d assert O_text .200；union F_shuf probes .286）；④ probes F_text tpl .571（F1d）/ .343（F2a/union）偏高（拒绝/模板句重复）；⑤ F1d assert probes F_text **仍 .086**（0/12 age）——**没召回对时 assert 不能凭空提升**。
  - **union+assert 是 probes 上最好的 direct 结果**（F_text .343、complete .171、age 6/12）；synth .75 保持 ≥.75 但低于 plain F1d .906；**F2a assert** probes .171/synth .75；**F1d plain** probe .086/synth .906 仍是综合最稳的**主基线**。
  - 结论：**assert 记为 experimental direct protocol candidate（仅对“召回覆盖高/Oracle/union”有效），不替换 plain F1d 主基线；不做产品/不称全过**；P4 建议 **按召回覆盖/置信度条件启用 assert**（如 union 覆盖 fact/age 足够才 assert；否则 plain）+ 输出 wrong-fact/hallucination guard + 年龄数字校验；F3a 不改召回头指标。

## 2. F3b F1d+F2a 融合（`src/f3_ensemble.py` → `results/f3_ensemble.json`；CPU 15.5s；logit 均值 + union top8 + bm 平均）

| 项 | F1d（保留） | F2a | **F1d+F2a fused/union** |
|---|---|---|---|
| dev 内容优先 score | **.9532** | .9460 | **.9577（> F1d → 不替换）** |
| probes top8 fact/rel/complete（union） | .429/.309/.000 | .443/.212/.057 | **.638/.380/.086** |
| probes raw ECE/Brier/hi/mid | .052/.106/.628/.108 | .094/.114/.857/.047 | .054/.104/.726/.072 |
| probes eff hi/mid | .907/.034 | .959/.014 | .953/.015 |
| probes AUC / p_pos / p_fact | .774/.259/.380 | .731/.128/.297 | .769/.214/.324 |
| **probes D eff [CI]** | **+.089 [+.025,+.154]** | +.063 [+.008,+.122] | +.062 [+.024,+.103]（< F1d） |
| probes D raw | +.131 | +.086 | +.108 |
| **synth** union top8 fact/rel/complete | .979/.876/.656 | .969/.843/.563 | .979/**.887/.656** |
| synth raw hi/mid / ECE | .813/.086/.080 | .848/.072/.094 | .824/.085/.087 |
| **synth D eff [CI]** | **+.529 [+.436,+.620]** | +.521 [+.437,+.603] | **+.530 [+.439,+.616]**（≈F1d） |
| natural D eff / raw ECE | +.191 / .050 | +.290 / .075 | +.240 / .058 |
| fact_long D eff | **+.705** | +.656 | +.696 |
| fact_long union top8 fact/rel/complete | .966/.996/.891 | .968/.992/.891 | **.984/.992/.938** |

- **判读**：union 在 probes 覆盖上很强（top8 fact .638、complete .086）、natural D 提升（.240）、synth D 与 F1d 持平（.530）、fact_long 覆盖高；但 **dev 内容优先 .9577 > F1d .9532**、**probes D eff .062 < F1d .089**、probes raw ECE/Brier 未优于 F1d（.054/.104 vs .052/.106 近似）、synth D 未超过 → 按约定**不替换 F1d、不作为新头**；仅以 union recall 做了一次 assert direct 对照（§1；probes F_text .343，作为协议候选证据）。
- 注：fused 的 fact_cov 是 `bm_avg` 口径（两模型 bm 平均），与单模型 fact_cov 不可直接比；union top8 覆盖为集合口径。

## 3. 决策 / 状态

- **召回头**：**F1d 仍为当前最优**（`p2_recall_head_current_best.pt` = `p2_recall_head_f1d_best.pt`；P2 ep4 `p2_recall_head_seed0_selected.pt` = fallback）；**F3b 不替换**；F2a 仅用于协议对照/union；未扩参数（2.32M）、未重训新头。
- **direct 主基线**：**plain F1d**（synth F_text .906/strict .906/first .844/complete .469/rel_cov .475/D +.875；probes .086/.400/F_shuf 0）；**assert + union 记为 experimental protocol candidate**（probes F_text .343、complete .171、age 6/12；synth .75；代价：synth 降 .156、wrong-fact probes .20/synth .125、age_wrong .25–.333、halluc、模板率）——**不替换主基线、不称产品/全过**。
- **F3c**（真 span/occurrence 节点）未做，留 P4；**不再追加 F3 训练**；不读 test/不改 product/不训 Qwen。
- **direct 单 Qwen 资源**：F1d assert 171.6s（torch peak 3.585GB）；F2a plain 63.9s + assert 112.0s（3.58–3.59GB）；union assert 117.1s（3.587GB）；nvidia 观测约 4.8–5.0GB → 结束 0.9GB；free virtual ≥11.8GB；均单 Qwen 空闲窗口、无第二 Qwen；C/A 复用 P2_DIRECT（同协议）。
- **P4 建议（更新，见 `P4_PLAN.md`）**：① 混合 direct 协议：union recall + **按覆盖/置信度条件 assert**（age/topic 覆盖够才 assert；否则 plain），加 wrong-fact/年龄数字/halluc guard；② 真 occurrence/span 节点（数字 run 整节点含 `33岁`、人名实体 span、occurrence/count+position、K=12–16）——F2 的 run 特征已证明 digit_value 能提升 fact_cov；③ D_shuf+覆盖+校准一起保（F1d+union 集成需重加权/调 D；或 F2 特征 + 更强 pair/校准）；④ 两阶段/选择性 raw gate；⑤ 参数 2–5M 不盲扩（触发条件按 P4_PLAN §7）。

## 4. 文件

`results/direct_f3_f1d_assert.json`、`direct_f3_f2a_plain.json`、`direct_f3_f2a_assert.json`、`direct_f3_union_assert.json`、`f3_ensemble.json`；`logs/direct_f3_*`、`logs/f3_ensemble.log`；`src/f3_ensemble.py`、`src/direct_integration.py`（assert/union/refusal/wrong-fact/halluc/age 指标）；`F3_REPORT.md`、`P2_DIRECT.md`（assert 节）、`STATUS.md`、`README.md`、`MANIFEST.json`。
