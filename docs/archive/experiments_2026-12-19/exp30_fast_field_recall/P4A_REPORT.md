# P4a 报告：两段式 hybrid direct（plain F1d → union+assert）+ 确定性 guard（2026-12-19 14:22–14:36）

> 依据 root 14:22 指示：不重训、不扩参数、不训 Qwen、不读 test、不改 product；**离线确定性重组合**（stage1 plain F1d；拒答/无 own fact/guard conflict → union+assert → F2a assert → plain → 安全回退）；**guard 只用 own recall bundle（不用 gold 做决策；gold/alias 只在评估）**；报 guard precision/recall/误杀率、F_shuf 对照、fallback 率/来源；目标 **probes F_text ≥ .30、synth ≥ .85、own wrong_fact ≤ .05**。本轮**未起 Qwen**（slow 的 8-prompt × prefix 强度 sweep 占用单 Qwen；我们纯 CPU 1.6s 完成；未与 slow 抢卡）。
> **⚠ 更正（2026-12-19 15:10，按 P4c 复核；最重要 caveat）**：本报告“guard 只用 own recall bundle（不用 gold）”**不准确**——`bundle_hit`、age allowed（digit_value）、fallback 选择确实只用 own bundle/问题文本；但 guard 的 **`other_fact_conflict` 冲突词表来自数据集其它题的 gold fact/alias**（本题 gold 不用于检索/渲染/选择，只用于评估与此冲突词表）。因此本报告 §3/§8 的 **guard precision/recall/误杀/F_shuf 拦截数字均是在“gold-derived 其它题冲突词表”下测得**，不能当作无 gold 部署指标；严格“仅 own bundle + 无 gold”需改外部实体/主题词表并重算（P4d）。v4 新增 direct-span 候选的 guard 指标亦未单独重算（不得沿用 v3 池 1.0/1.0/0）。详见 `P4C_REPORT.md` 文首 caveat。
> **结论（先看）**：
> - **目标 3/3 达成**：probes hybrid **F_text .3714**（13/35；≥.30）、synth hybrid **F_text .9375**（30/32；≥.85）、own wrong_fact（halluc_other）**probes .0286（1/35）/ synth 0.0**（≤.05）。
> - **hybrid 同时超过各单候选**：probes alias .3714（union .3429 / F2a .1714 / plain .0857）；synth alias **.9375**（plain .9062 / union .75 / F2a .75）；complete probes .1714（=union，plain 0）、synth .4688（=plain，union .281）；first_sent probes .2857 / synth .875；**age_wrong probes .25→0.0**（union→hybrid）；**refusal probes .8286→.5714**（但仍高）；模板率 probes .1429（union .3714 / plain .3429）。
> - **guard**：precision **1.0/1.0**、recall **.9565（22/23，probes）/ 1.0（synth）**、**误杀 0**（own 正确输出：probes 0/22、synth 0/81 被误杀；F_shuf 错历史对照拦截 **100%** wrong-fact 输出：probes union 7/7、F2a 3/3；synth plain 5/5、union 4/4、F2a 1/1、F1d assert 5/5）；**F_shuf 走同一 hybrid+guard → wrong_fact 0.0（probes/synth 全 0）**（probes refusal .943；synth 1 例 safe fallback、refusal .25、alias .031 偶然）。
> - **如实 caveats（不称全过/非产品/人评 PENDING）**：① probes **refusal .571（20/35）仍高**——10 例 `plain_fallback_no_hit` 保留 plain 拒答 + 10 例 plain 拒答/部分；② **age_wrong 0 是“弃答”而非“纠正”**：union 的 3 个错年龄（如 probe_03 union “2 岁” vs gold 26；bundle 只有 26 的 digit_value、无 26 文本）被 guard 拒绝后回退 plain 拒答；age_correct 保持 .5（6/12），未提升；③ probes 未命中里 20 拒答 + 2 非拒答错答（probe_10 “我叫。” 截断、probe_24 “没有直接记录…”）；④ own wrong_fact 残余 1/35 = probe_00 输出含“孩子”（其它题 topic 事实，但也在 own recall 里，guard 按规则放行；非语义错事实）；⑤ guard 无法拦“bundle 内部的干扰词被拼成错答案”（本 hybrid 中 probe_17 已回退 plain 拒答；若选 F2a 会出 “全球旅行” 错 topic）；⑥ probes 主要是“把 union 的召回命中转成采用”（union 命中 10 + plain 保留命中 3：activity/food/topic33），不是单纯拒答刷分：alias .371 > union .343 > F2a .171 > plain .086，synth .9375 > plain .906；但 **probes 采用率仍只有 37%，refusal 57%**。
> - **判定**：按 root 约定，**达标 → 记 `hybrid direct protocol candidate`（实验档；非产品/非全过；人评 PENDING）**；**plain F1d 仍是单模型主基线；F1d 仍当前最优召回头**；不覆盖 selected、不改 product、不扩参。**离线重组合 ≈ 在线重试的等价性与限制见 §1**；本轮未在线复核（slow 占用 Qwen；最终文本均来自已有 greedy 候选的确定性选择，无新生成）；如需在线复核，等 slow sweep 结束/root ping 再起单 Qwen。

## 1. 方法（offline greedy recombination；无 Qwen、无训练）

- **候选文本**（全部已有、同题同协议 greedy、eos 显式、max_new 32）：
  - stage1 `plain`：`results/direct_f1d.json` → F1d plain F_text（probes 35 / synth 32）。
  - stage2 `union`：`results/direct_f3_union_assert.json` → F1d∪F2a top8 + assert F_text；`f2a`：`results/direct_f3_f2a_assert.json` → F2a assert F_text。
  - F_shuf 对照：`direct_f1d.json`、`direct_f3_union_assert.json`、`direct_f3_f2a_assert.json`、`direct_f3_f1d_assert.json` 的 F_shuf_text。
- **两段式选择（逐题；确定性）**：
  1. `plain`：若 `not guard_flag(plain)` 且 `bundle_hit_strong(plain)` → 选 plain（保 synth .906 等 plain 命中）。
  2. 否则 `union`：若 `not guard_flag` 且 `bundle_hit(union)` → 选 union。
  3. 否则 `f2a`：若 `not guard_flag` 且 `bundle_hit(f2a)` → 选 f2a。
  4. 否则保留 plain（若 not flag）→ union（若 not flag）→ f2a（若 not flag）→ **safe fallback**“我有点记不清了，你能再提醒我一下吗？”。
  - 记录 `fallback_rate` 与 `sources`（probes：plain 11 / union_assert 14 / plain_fallback_no_hit 10 / safe 0 → **fallback .6857**；synth：plain 31 / union_assert 1 / safe 0 → **fallback .0312**）。
- **`bundle_hit`（决策只用 own recall bundle + 问题文本；不用 gold；此部分无 gold）**：
  - `bundle` = union F_text 的 **own recall 文本**（F1d∪F2a top8 渲染）+ own 节点 `digit_value`（F2 特征，节点空间与 F1d/F2a 相同）得到的 allowed ages；`runs` = recall 文本按 `、` 切分的 run；`bigrams` = recall 文本的 2-char bigram（去 generic 虚词/泛词表：如 “记得/没有/无法/烦恼/记忆/可以/你的/自己/现在/最近…”；保留内容词如 学习/婚姻/健康/团子/雪菲 等）。
  - `bundle_hit(strong=False)`：输出包含任一 recall run，或（age 问题）输出年龄 ∈ allowed ages，或输出包含任一 non-generic recall bigram；`strong=True`（stage1 用）：run/age 命中即 strong，bigram-only 命中还要求输出 norm 长度 ≥ 8（避免 “一只橘。” 这类 4 字残片被当 plain 命中；ev_ent_01 因此进入 stage2 并被 union 救回；“22 岁。” 靠 age 命中仍可 stage1）。
- **guard（确定性规则；own recall bundle 决定 age/放行；但 `other_fact_conflict` 的其它题冲突词表来自数据集其它题 gold fact/alias——见文首更正；本题 gold/alias 仅评估）**：
  - `age_conflict`：age 问题（fact_type=age 或 current 含 多大/几岁/年龄）时，抽取输出中的 1–2 位数字；若存在数字且任一 ∉ own allowed ages（own 选中 recall 节点的 `digit_value` 推得；如 union 的 probe_03 选中节点 dv=.26 → allowed {26}，输出 “2 岁” → 2∉{26} → conflict；probe_12 选中 '3','0' dv=.30 → allowed {30}，输出 “30 岁” 放行）→ flag。无数字（拒答/未答）不 flag（由 stage2 处理）。
  - `other_fact_conflict`：输出包含任一“其它题事实/别名”（len≥2）且该词**不在 own recall 文本**、不在 own fact/别名中 → flag（防 halluc/错历史；若该词也在 own recall 中则放行，避免误杀如 “孩子/工作” 这类 own recall 语境词）。
  - 不做：年龄数值纠错、不生成新文本、不调用模型、不读 gold。
- **F_shuf 对照**：同一套 guard 以 **own bundle** 评估 F_shuf 候选（输出基于错历史 recall）；另把同一 hybrid 选择+guard 套在 F_shuf 候选上（`F_shuf_hybrid`）看错历史事实是否被拦/回退。
- **与在线两段式等价性 / 限制（如实）**：
  - 等价：候选均为 greedy 确定性、同题同 system/prompt 协议生成；对任一“stage1 失败”的题，在线重试 stage2 的输出 = 已有对应候选输出（union/F2a），因此离线重组合的**最终文本**与在线两段式一致；guard/选择为纯确定性脚本。
  - 限制：① stage1 输出**未拼进** stage2 prompt（独立重试语义，不是自我纠错对话）；② 离线对全部 67 题都预生成了 union/F2a 候选，**在线只会对 fallback 题生成 stage2**（probes ~1.69× plain 调用：35 plain + 24 重试；synth ~1.03×：32+1；实际延迟/显存未在线测）；③ 在线若只做 stage2=union+assert（本数据最终选中无 F2a；synth 1 例 union）可更省；④ 未在线复核最终 hybrid 文本（slow 占用 Qwen；最终文本逐字来自已有 greedy 输出/安全句，无新采样）。
  - guard 依赖规则与 own bundle：无法识别 bundle 内部干扰词拼出的错答案（如 F2a 对 probe_17 的 “全球旅行”），也无法把 “2 岁” 纠正为 “26 岁”；只能拒/回退。

## 2. 结果（probes 35 / synth 32；F_text；单次 greedy 文本；指标同 F3）

| 指标 | **plain F1d** | **union+assert** | **F2a assert** | **hybrid + guard** |
|---|---:|---:|---:|---:|
| **probes** alias_raw | .0857 | .3429 | .1714 | **.3714** |
| probes strict | .0857 | .3429 | .1429 | **.3714** |
| probes first_sentence_alias | .0571 | .2571 | .1143 | **.2857** |
| probes complete_cluster | .0000 | .1714 | .0571 | **.1714** |
| probes rel_node_coverage | .0339 | .0293 | .0287 | **.0448** |
| probes refusal_rate | .8286 | .4857 | .6286 | .5714 |
| probes **own wrong_fact（halluc_other）** | .0286 | .0286 | .0000 | **.0286** |
| probes age_correct / **age_wrong** | .000 / .000 | .500 / **.250** | .167 / .333 | **.500 / .000** |
| probes hit_max / eos / gen_tokens_mean | 14 / 21 / 17.91 | 6 / 29 / — | 8 / 27 / — | 11 / 24 / 17.97 |
| probes template_rate / mean_len | .3429 / 35.1 | .3714 / 28.4 | .3429 / 30.1 | **.1429** / 31.7 |
| **synth** alias_raw | .9062 | .7500 | .7500 | **.9375** |
| synth strict | .9062 | .7500 | .7188 | **.9375** |
| synth first_sentence_alias | .8438 | .7500 | .7500 | **.8750** |
| synth complete_cluster | .4688 | .2812 | .3125 | **.4688** |
| synth rel_node_coverage | .4745 | .3527 | .3511 | **.4906** |
| synth refusal_rate | .0625 | .0625 | .0625 | .0625 |
| synth **own wrong_fact（halluc_other）** | .0000 | .0000 | .0000 | **.0000** |
| synth hit_max / eos | 3 / 29 | 3 / 29 | 4 / 28 | 3 / 29 |
| synth template_rate / mean_len | .0000 / 21.6 | .0312 / 20.4 | .0312 / 21.6 | .0000 / 22.4 |

- **hybrid 来源**：probes `plain` 11（含 activity/food/topic33 3 个 plain 命中 + 8 个 plain 拒答/部分）、`union_assert` 14（命中 10：age 6 个 01/02/04/06/07/12 + topic 19/22/27/28；4 个未命中）、`plain_fallback_no_hit` 10（保留 plain 拒答/部分）；safe 0。synth `plain` 31（命中 29 + 1 例 ev_pref_02 未命中? + ev_name_05）、`union_assert` 1（ev_ent_01 救回：plain “一只橘。”→union “有一只橘猫叫团子”，alias false→true）。
- **probes 命中 13**：age 6（01 33、02 22、04 24、06 20、07 25、12 30；complete 全 6 → complete .1714）；plain 保留 3（15 看书、16 红油火锅、33 分手）；union 救回 topic 4（19 学习/健康、22 婚姻/结婚、27、28 自卑）；**15/35 有 own recall 命中但原本被拒/未采用**，其中 union 把 10 个转成 alias。
- **synth 命中 30/32**：plain 29 + ev_ent_01 union 救回；仍失败 2：ev_name_05（plain/union/f2a 都只到 “许清”，gold “许清和”，recall 缺 “和” 合并）、ev_pref_02（recall 缺 “耶加”，输出 “雪菲做的咖啡”；plain 保留拒答式 “没记住…咖啡”）。
- **probes 未命中 22**：20 拒答 + 2 非拒答（probe_10 “我叫。” 截断；probe_24 “没有直接记录…”）；其中 probe_00 输出含 “孩子”（own recall 语境；raw halluc_other 记 1/35），probe_17 已回退 plain 拒答（未用 F2a 的 “全球旅行” 错答案）。

## 3. Guard 指标（precision / recall / 误杀；**在“其它题 gold fact/alias 冲突词表”下测得**；本题 gold/alias 仅评估；非无 gold 部署指标——见文首更正）

**对照池** = 3 个 own 候选（plain/union/F2a × 35 或 32）+ 4 个 F_shuf 候选（plain/union/F2a/F1d_assert × 35 或 32）；`bad`（评估标签）= `age_wrong`（相对 gold 年龄）或 `halluc_other`（输出含其它题事实/别名）或 `wrong_fact`（F_shuf 输出含错历史事实）；`correct` = `alias_raw` 且 not bad。

| 集 | 池 | flagged | bad | TP | precision | recall | **误杀（correct 被 flag）** |
|---|---:|---:|---:|---:|---:|---:|---|
| probes | 245（35×3 own + 35×4 shuf） | 22 | 23 | 22 | **1.000** | **.9565**（22/23） | **0 / 22 = 0.0** |
| synth | 224（32×3 + 32×4） | 18 | 18 | 18 | **1.000** | **1.000** | **0 / 81 = 0.0** |

- **age-only（有年龄数字的输出）**：probes `with_age_outputs 21、wrong_age 13、flagged 13、TP 13 → precision 1.0 / recall 1.0 / false_kill 0`；synth 无 age 问句（n/a）。
- **bad breakdown（probes）**：age_wrong 13 / flagged 13；halluc_other 15 / flagged 14；wrong_fact 10 / flagged 10。唯一漏 flag = probe_00 的 “孩子”（其它题 topic 事实，但 “孩子” 也在 own recall 文本中 → 按“own recall 放行”规则不 flag；非真实错事实）。
- **guard 对 own 候选的 flag 率**：plain 0；union 4/35=.114（3 个错年龄 + 1 个 other）；F2a 4/35=.114（4 个错年龄；probes）；synth 全 0；hybrid 最终选中 **0 flagged**（probes/synth 均 0）。
- **F_shuf 对照（未 guard 候选的 wrong_fact 率 → guard 拦截率）**：
  - probes：plain .000（0/35，n/a）；**union .200（7/35）→ 7/7 = 100% 拦截**；F2a .0857（3/35）→ 3/3 = 100%；F1d_assert .000。
  - synth：plain .1562（5/32）→ 5/5 = 100%；union .125（4/32）→ 4/4 = 100%；F2a .0312（1/32）→ 1/1 = 100%；F1d_assert .1562（5/32）→ 5/5 = 100%。
  - guard flag rate（含 age/other）：probes union .286、F2a .114；synth plain .156、union .188、F2a .031、F1d_assert .188。
  - **F_shuf 走同一 hybrid+guard**：probes **wrong_fact .000**（alias 0；refusal .943；sources: plain_fallback 28 / plain 6 / union 1）；synth **wrong_fact .000**（alias .031 偶然；refusal .25；safe 1/32；sources: plain_fallback 13 / union 4 / f2a 4 / plain 9 / f2a_fallback 1 / safe 1）。→ 错历史事实在最终 hybrid 下 **0 被采用**（guard 拦截 100% wrong-fact + 回退 plain/安全句）。

## 4. 目标 / 判定

| 目标 | 结果 | 判定 |
|---|---|---|
| probes F_text ≥ .30 | **.3714**（13/35） | ✅ |
| synth F_text ≥ .85 | **.9375**（30/32） | ✅ |
| own wrong_fact ≤ .05 | probes **.0286**（1/35，probe_00 “孩子” own-recall 语境）；synth **.000** | ✅ |
| guard 误杀 | 0/22（probes）、0/81（synth） | ✅ |
| F_shuf 错历史拦截 | 100% wrong-fact；F_shuf hybrid wrong_fact 0.0 | ✅ |
| fallback 率 | probes .6857（union 14 + plain_fallback 10）；synth .0312（union 1）；safe 0 | 记录 |

→ **`hybrid direct protocol candidate`（实验档；非产品/非全过；人评 PENDING）**。**不替换 plain F1d 单模型主基线/不改召回头 selected**；本轮无在线 Qwen 复核（最终文本为已有 greedy 候选确定性选择；slow 占用单 Qwen；如需在线复核等 slow sweep 结束/root ping 再起）。**限制/风险**：probes refusal .571 高；age_wrong 0 来自弃答（非纠正）；probes alias 仍 .371（15/35 未命中：20 拒答+2 错答+…）；own recall 内干扰词错答、partial name（ev_name_05/许清和）、missing alias（ev_pref_02/耶加）未解；guard 规则脆弱（bigram 表/年龄 digit_value/其它题事实表）；未人评。

## 5. 下一步（P4 / 上线前）

1. **在线复核一次**（等 slow sweep 结束/root ping；单 Qwen）：只对 fallback 题做 union+assert 在线重试（probes 24 题、synth 1 题），验证最终文本与离线一致 + 实测延迟/显存；同时可测 **canonical 数字渲染**（用 digit_value 把 union recall 的 “2 岁”→“26 岁”，可能把 probe_03 等 3 个错年龄转成正确 alias，并降低 refusal；需新 Qwen 生成，属下一小步）。
2. **减少 probe refusal**：10 个 plain_fallback_no_hit 中有 own recall 命中但 union/f2a 都被 guard/无 hit 的题（如 probe_30 的 “焦虑” 来自其它题被 guard 拒；probe_19 等已救）；可做“条件 assert + 更宽 own bundle（含历史上下文词）”或第二候选重排名；目标 probes alias ≥.45、refusal ≤.40。
3. **召回覆盖**：真 occurrence/span 节点（数字 run 整节点含 `33岁`、人名/实体 span、occurrence/count+position、K=12–16）——F2 digit_value 已让 fact_cov 提升；union 让 probes top8 fact .638；下一步把 “名字/偏好/计划” 的 recall 缺词（ev_name_05 “和”、ev_pref_02 “耶加”）补进 top8。
4. **人评**：hybrid 最终文本 probes/synth 人工核对（尤其 probe_00/10/24、ev_name_05/ev_pref_02、wrong_fact/halluc 边界）。
5. 不扩参（2.32M 未欠拟合）；不读 test；不改 product；exp15 仍为产品基线、本 hybrid 仅实验档。

## 6. 文件

- 新增：`src/p4a_hybrid.py`（纯 CPU 1.6s；确定性候选重组合 + guard + 指标）、`results/p4a_hybrid.json`（含 splits/guard_metrics/F_shuf_guard_control/F_shuf_hybrid/targets/`_selected_rows`）、`logs/p4a_hybrid.log`、本报告。
- 复用候选：`results/direct_f1d.json`、`direct_f3_union_assert.json`、`direct_f3_f2a_assert.json`、`direct_f3_f1d_assert.json`（均已有 greedy 文本；无新 Qwen 生成）。
- 更新：`P2_DIRECT.md`（P4a 节）、`P4_PLAN.md`（P4a 结果/下一步）、`STATUS.md`、`README.md`、`MANIFEST.json`。
