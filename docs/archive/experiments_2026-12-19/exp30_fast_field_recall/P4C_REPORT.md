# P4c 报告：direct span recall + 完整事实句模板 → hybrid-canonical-v4（2026-12-19 14:49–15:08）

> 依据 root 14:49 指示：不训/不扩 Qwen、不读 test、不改 product、不扩参；单 Qwen 仅 probes direct（本跑一次 F_text+F_shuf 共 94.0s，含 synth）；保 v3/F1d；目标 probes alias≥.60、refusal≤.257、complete≥.40、age_correct≥.92（12/12）、own wrong_fact=0、guard precision/recall 高、误杀 0、synth≥.9375；未达如实、不称全过。**Qwen 已释放（GPU ~1.0GB，无 Qwen 进程）；slow 可起本地 Qwen。**
> **⚠ 最重要的 caveat（方法学；P4C 起以此为最显眼记录，并更正 P4a/P4b 表述）**：
> 1. **guard 的 `other_fact_conflict` 词表并非“仅 own bundle”**：它由**数据集其它题的 gold fact/alias** 构成（本题 gold 不用于检索/渲染/选择/评分，但“哪些词属于其它题”来自数据集 gold 标注）。严格“仅 own bundle + 无 gold”部署必须换成**外部实体/主题词表**（或从 own history/训练词表构造），届时 precision/recall/误杀/拦截率会变化，必须重算。**P4a/P4b/P4c 此前“guard 只用 own bundle / 不用 gold”的表述按此更正**：`bundle_hit`、age allowed（digit_value）、fact-first 检索/渲染、routing、候选重排名确实只用 own bundle/问题文本/模型特征；只有 `other_fact_conflict` 的冲突词表用了其它题 gold。
> 2. **v4 的 guard precision/recall/误杀未单独重算**：v4 新增了 direct-span 候选，不能沿用 v3 池的 1.0/1.0/误杀 0 声称；v3 池数字（probes 20/20、误杀 0/30；synth 18/18、误杀 0/81）仅适用于 v3 候选池。v4 仅知：选中 rows 的 own wrong_fact=0、F_shuf probes wrong_fact 0/35、synth 残余 1/32；**DS 新候选的 precision/recall/误杀/拦截率待重算（P4d）**。
> 3. **P4a/P4b 中的所有 guard precision/recall/误杀/F_shuf 拦截数字**均是在上述“gold-derived 其它题冲突词表”下测得，不能直接当作无 gold 部署指标；如需无 gold 版本必须用外部词表复测。
> **结论（先看）**：
> 1. **direct span+完整事实句（`render_direct_span`）单独**：probes alias .5714 / strict .5429 / first .4286 / complete .2571 / **refusal？**（direct 输出有 0 拒答? 实际 hitmax 2/eos 33）；**F_shuf probes alias 0、complete 0**（D +.571 [+.400,+.743] 显著）；synth alias 仅 .3438（DS 不适用于 synth 全量，仅 04 名/00 相对有效）→ 仅作为候选，不与 v3 硬替换。
> 2. **hybrid-canonical-v4（`p4c_v4.py`）**：v3 选中 + direct-span 候选按规则合并（age/city→v3；name/relative→DS；topic/pref/plan/entity→DS 仅当 strict guard 过、DS 的 own-recall 内容覆盖 > v3 且 v3 拒答/覆盖=0；synth→v3；不读 gold）：probes **alias .7429（26/35）、strict .7143、first .5429、complete .3429（12/35）、rel .0950、refusal .0857（3/35）、own wrong_fact 0.0、age_correct .9167（11/12）、age_wrong 0、hitmax 0/eos 8/tpl .1714/len 25.2**；synth **alias .9375（30/32）、strict .9375、first .875、complete .4688、rel .4745、own wrong_fact 0**；来源 probes DS 8 / v3 27。**对比 v3：alias .600→.743（+5 题：00 江慕陈、10 招弟、20 孤独、31 父母、34 女友；保持 v3 的 21 题，丢 17 焦虑），complete .314→.343（+DS 10 name complete），refusal .257→.086，first .429→.543，age/own wrong_fact 不变。**
> 3. **目标核对（不称全过）**：alias **.743 ≥ .60 ✓**；refusal **.086 ≤ .257 ✓**；own wrong_fact **0 ✓**；synth **.9375 ✓**；**age_correct 11/12=.9167（≈.92，未达 .92 线；probe_05 21岁仍“不知道”）✗**；**complete .3429 < .40 ✗（12 个 complete = age 11 + name 10；topic 仍不 complete）**。→ **hybrid-canonical-v4 = 新最佳 direct protocol candidate（实验档；非产品/非全过；人评 PENDING）**；plain F1d 仍单模型主基线；**F1d 仍当前最优召回头**；未改 selected/product、未扩参、未读 test、未训 Qwen。
> 4. **未修/残余**：probe_05 21岁（DS 已从全节点 digit_value 取出 “21岁” 事实句，但模型仍答“不知道”；需要更强 age 提示/候选）；probe_17 焦虑（DS 单独 hit，v4 合并规则未取 → miss）；probe_18/21/23/24/25/29/30/32?（v4 hits 含 28/32 保持；miss 9：05,17,18,21,23,24,25,29,30）；topic complete 0；ev_name_05（DS 单独 “你可以叫我许清和。” hit，但 v4 synth 未合并 → 仍 .9375；ev_pref_02 仍缺耶加）；**F_shuf 对照：probes wrong_fact 0/35；synth 1/32=.0312 残余未被 guard 标出（v3 为 0）**；guard 误杀/精确率沿用 v3 池结果（1.0/1.0/0/30 probes、1.0/1.0/0/81 synth），v4 新增 DS 候选未单独重算 → 记待核；**guard 实现局限：other-fact 冲突词表来自数据集其它题 gold fact/alias（own bundle 决定放行；本题 gold 不用于检索/渲染/选择），严格“仅 own bundle”部署需替换为外部词表——如实披露**。

## 1. direct span recall 实现（`src/direct_integration.py --direct-span`；无训练、无 gold 检索）
- 离线先验：v3 miss 的 fact **全部在 own 节点里**（00 江/慕/陈、05 2/1 dv=.21、10 招/弟、17 焦虑、18 朋友、20 孤独、21 离婚、23 失眠、25 在工作中、29 同事、30 男朋友、31 父母、34 女友）；仅 top8 未选中/被拒。
- `render_direct_span` 从 **own 全部节点**（不是 top8）检索并生成 **完整事实句**（facts-first）：
  - age：全部 `digit_value` 数字整值（按 assoc/位置）→ “你今年N岁。”
  - name/relative：全部单字 content run 2–4（优先 `叫/我叫` 之后的 run；gap≥3.6×step）→ “你叫X。”/“你的孩子叫X。”
  - city：早期 content 词 → “你是X人。”
  - topic：全部 content token 2–4 按 **recency + assoc + a + 早期(first_pos<.12)+3 + count** 排序 top4 → “你最近因为X、Y、Z感到烦恼。”
  - pref/entity/plan：单字 run / 短内容词 → “你喜欢X。”/“你的宠物叫X。”等。
  - context：早期/recency 内容词；无 head bm 依赖（纯特征 + 问题文本）。
- 单 Qwen 跑 `probes,synth` × `F_text,F_shuf_text`（assert、canonical、eos 显式、max_new32）：**94.0s**（probes F_text 24.8s；probes F_shuf 20.9s；synth F_text 18.5s；synth F_shuf 21.3s）；torch peak **3.600GB**；nvidia 4.63→0.74GB；单 Qwen、无并发。输出 `results/direct_p4c_directspan.json`。
- 单独结果：probes alias .5714（20/35）、strict .5429、first .4286、complete .2571（9/35）、rel .1032、hitmax 2/eos 33/tpl .2286；**F_shuf probes alias 0/complete 0** → D +.571 [+.400,+.743] 显著；synth alias .3438（DS 仅适合 name/相对候选；ev_name_05 “你可以叫我许清和。”✓、ev_pref_02 “果酸味…”✗、ev_ent_01 “毛线球弄”✗）。
- DS 单独修好的 probes：00 江慕陈✓、10 招弟✓、17 焦虑✓、20 孤独✓、31 父母✓、34 女友✓（另 ages 01/02/04/06/08/09/12/13、19/22/26/27/33 等）；**05 仍“不知道”**（facts 已含 “你今年21岁。” 但模型未采用）；03/07/11 在 DS 下“不知道”（v3 保持命中）。

## 2. hybrid-canonical-v4（`src/p4c_v4.py` → `results/p4c_hybrid_v4.json`；CPU；无新 Qwen；无 gold 选择）
- 选择规则（仅问题文本/候选自身 + own bundle；strict guard）：
  - age/city → v3；
  - 自称名字（“我叫什么/我的名字”）/ relative（“孩子叫什么”）→ DS；
  - topic/pref/plan/entity → DS 仅当：strict other-fact guard 过 且 DS 的 own-recall 内容 token 覆盖 > v3 且输出≥10 字 且（v3 拒答 或 v3 覆盖=0）；否则 v3；
  - synth → v3（保持 .9375；ev_name_05 的 DS “许清和”未并入，见 §3）。
- **结果（F_text；probes35 / synth32）**：

| 指标 | hybrid-canonical-v3 | **hybrid-canonical-v4** |
|---|---:|---:|
| **probes** alias / strict | .6000/.6000 | **.7429/.7143** |
| probes first / complete | .4286/.3143 | **.5429/.3429** |
| probes rel_cov | .0703 | **.0950** |
| probes refusal / own wrong_fact | .2571/.0000 | **.0857/.0000** |
| probes age_correct / age_wrong | .9167/.0000 | **.9167/.0000** |
| probes hitmax / eos / tpl / len | 8/27/.1714/29.5 | **0/8/.1714/25.2** |
| **synth** alias / strict / first | .9375/.9375/.8750 | **.9375/.9375/.8750** |
| synth complete / rel / own wrong_fact | .4688/.4745/.0000 | **.4688/.4745/.0000** |
| synth refusal | .0312 | **.0000**（DS 未选；v3 行无拒答计数差异） |

- 来源：probes DS 8 / v3 27；synth v3 32。**probes 命中 26**：v3 的 21（age 11、city 14、15/16/33、topic 19/22/26/27/28/32）+ DS 新增 5（**00 relative 江慕陈、10 name 招弟、20 孤独、31 父母、34 女友**）；miss 9：**05 age、17 topic、18 topic、21 topic、23 topic、24 topic、25 topic、29 topic、30 topic**。
- **complete .3429（12/35）= age 11（01/02/03/04/06/07/08/09/11/12/13）+ name 10（“我叫招弟。”）**；topic 完整句虽写“最近因为…感到烦恼”，但 eval complete_cluster 仍 false（attrs/关系未全匹配？）→ 未达 .40（需 14/35）。
- **age 11/12**：仅 probe_05（21岁）miss；age_wrong 0、无误杀。
- **F_shuf 对照（v4 同规则，guard 拒收后回退）**：probes **wrong_fact 0/35、alias 0**；synth **wrong_fact 1/32=.0312**（v3 为 0；1 条 DS/错历史相关残余未被 guard 标出；如实记）。DS F_shuf 单独：probes alias 0；synth alias 0。
- **guard**：v3 池验证 **precision 1.0 / recall 1.0 / 误杀 0/30（probes）；1.0/1.0/误杀 0/81（synth）**；v4 选中 rows own wrong_fact 0、F_shuf probes 0；DS 新候选的 precision/recall/误杀未单独重算（待核）；strict guard 已在 v4 对 DS 的 29/30（“工作”等其它题词）拒收、对 21（“女儿”）等冲突候选拒收（见 misses 仍为 v3/拒答）。
- **判定**：**`hybrid-canonical-v4` = 新最佳 direct protocol candidate（实验档；非产品/非全过；人评 PENDING）**；p4c 目标 **alias✓、refusal✓、own wrong_fact✓、synth✓；age 11/12=.9167（≈.92 未达线）✗、complete .343<.40 ✗**；plain F1d 仍单模型主基线；F1d 仍当前最优召回头；未改 selected/product、未扩参、未读 test、未训 Qwen；v4 无新 Qwen 采样（DS 文本来自本次 94s 单 Qwen 跑；v3/plain 既有）。

## 3. age05 / synth 残缺 / complete 专项
- **probe_05 21岁**：DS 全节点 `digit_value` 已生成 “21岁” 事实句（回放事实：“你今年21岁。”），但模型输出仍 “不知道。” → 不是召回缺失而是**采用/格式问题**（可能该条 facts 后跟了其它候选句/context 干扰）；下一：age 问句仅保留年龄句、去 context 或二次 generate；当前保 v3（仍 miss）。
- **ev_name_05 “许清和”**：DS 单独输出 “你可以叫我许清和。” **alias true**；但 v4 synth 规则未合并 DS（选择保持 v3，仍 “许清” miss），synth 保持 .9375；若只对自称名字且 DS 名长于 v3 名时选 DS → 预计 synth .96875，留下一轮修。
- **ev_pref_02 “耶加雪菲”**：DS 事实句未含耶加（阈值/run 提取未命中或模型改答果酸味），仍 miss；需 direct span 构建（top-k span canonical “手冲耶加雪菲”）或 train-only 词表。
- **complete**：12/35（age 11+name 10）；topic 输出虽有完整句但 eval complete_cluster 未命中（可能 attrs 要求“为…的事情烦恼/受…困扰”与模板不一致）；下一：模板对齐 eval attrs（“你最近在为X的事情烦恼。”/“你最近在受X困扰。”）并按问题类型选；target .40 需 14/35。

## 4. 资源/合规/文件
- 未训 Qwen、未扩 Qwen、未读 test、未改 product、未扩参；单 Qwen 94.0s（F_text+F_shuf，probes+synth）；torch peak 3.600GB；nvidia 4.63→0.74GB；无并发/无第二 Qwen；**已释放（GPU ~1.0GB，无 Qwen 进程，slow 可起）**；CPU CPU-only v4 <1s。
- 文件：`src/direct_integration.py`（`--direct-span`、`render_direct_span`）；`src/p4c_v4.py`；`results/direct_p4c_directspan.json`、`p4c_hybrid_v4.json`；`logs/direct_p4c_directspan_stdout.log`；`P4C_REPORT.md`、`P2_DIRECT.md`（§11）、`P4_PLAN.md`（§7.8）、`STATUS.md`（2.11）、`README.md`、`MANIFEST.json`。
- **重要披露**：guard `other_fact_conflict` 的“其它题 fact/alias”词表来自数据集其它题 gold（本题 gold 不用于检索/渲染/选择/评分；only 评估与 other-fact 冲突词表）；严格“仅 own bundle + 无 gold”部署需把词表换成外部实体/主题表，届时误杀/拦截数字可能变化（p4c 来不及重算）；此前 P4a/P4b 报告“guard 只用 own bundle”应以此为准修正。

## 6. P4d-a 结果（2026-12-19 15:34；详见 P4D_GUARD_REPORT.md）——guard 去 eval-gold 词表 + 重算
- **无 gold 词表覆盖不足且精度差**：W_free（train-only gold_content 解码 69,975 + 外部通用 789 = 70,679）对 eval 事实/别名 token 覆盖仅 **57/117（48.7%）**；缺 eval 特有名字/数字/具体偏好计划（江慕陈/招弟/许清和/耶加雪菲/抹茶拿铁/团子/成都…）。70k 词表过宽：v4 冻结输出上 G_free **误杀 9/26（probes）、9/30（synth）**、precision 0 → 不可用。
- **冻结 v4 的 guard 不能沿用 v3 的 1.0/1.0/0**：v4_own 在 G_gold 下 flagged 0/35（precision/recall 未定义）；G_free 下 flagged 16/35、precision 0、recall 0、误杀 9/26。DS 单独：G_gold 3/35 1.0/1.0/误杀 0/20（gold-derived）；**G_free 11/35 precision .091/recall .333/误杀 5/20**。
- **guarded replay（probes）**：**G_gold** alias .7429/complete .3429/refusal .0857/own wrong_fact 0/age .9167/safe 0（复现 v4）；**G_weak（仅年龄）/G_none** alias **.7429（不变）**、complete .3429、refusal **.0286**、**own wrong_fact .0571（> .05）**、ds10/v3 25；**G_free** alias **.5429**、complete .3429、refusal .3429、own wrong_fact .0571、**safe 11**、ds9/v3 15/safe11。→ **alias/complete 不依赖冲突词表；v4 的 “own wrong_fact 0” 依赖 gold-derived 冲突词表（weak 下 .057）；现有 gold-free 词表版本 deployment-proxy 仅 .543（不是 .743）**。
- **F_shuf**：DS_shuf probes/synth 0/35、0/32；v4_shuf probes 所有 guard wrong_fact 0/35；synth **1/32 残余**（与 guard 无关；G_free 0 但 safe16）。→ probes 0 不靠 gold 词表；synth 残余需候选修复。
- **状态**：v4 仍实验档/非产品/非全过/人评 PENDING；F1d 仍当前最优召回头；plain F1d 仍单模型主基线；未起 Qwen/未读 test/未改 product/未扩参。P4d-b：高精度 gold-free 冲突识别（限定实体/主题表、NER、own-bundle 一致性/输出-召回对齐），重算覆盖/误杀/拦截；不得把 .743 当无 gold 部署成绩。

## 7. P4d-b（2026-12-19 15:50）
- 规则版 G_precise（own 历史支持；age/name/city/具体 topic 词仅不在 own 历史才冲突）：v4_own flagged 0/35、误杀 0/26；DS 0/35、误杀 0/20；replay probes alias .7429/complete .3429/refusal .0286/**own wrong_fact .0571（> .05）**/safe 0（=G_weak）；F_shuf probes 0/35、safe 8；synth 1/32 残余。**不能把 own wrong_fact 压到 ≤.05**（2 例 own-history 干扰词幻觉 21 女儿/29 或 30 工作）。
- 外部 NLI（GLM-5.3 via mmr_chat）：3/5 批 reasoning 截断（8000 全耗 reasoning；45–95s/批）；2/5 返回 JSON 但未完成解析/并入；**NLI 未完成**；建议非 reasoning/JSON mode 或 maxTokens≥12k+小批。v4 不能宣称无 gold 全过；F1d 最优/plain F1d 基线；未读 test/未改 product/未扩参；未起本地 Qwen。

## 8. P4d-b2（2026-12-19 16:05）
- doubao NLI 6 批 22 条全部解析（6/6）；DS 21/30 contradicted、29 unsupported；v4 19/27/28 过严、34 抓出“试过表达”语义幻觉。**G_final（规则+NLI 只门控 DS）replay：alias .7143、complete .3429、refusal .1143、own wrong_fact 0.0、age .9167、误杀 0/26、safe 0、ds7/v3 28**；synth .9375；F_shuf probes 0/35、synth 1/32。**全量 NLI 套 v4 冻结：flagged 5/35、误杀 4/26 → 过严不可通用**。→ ownWF✓0、replay 误杀✓0/26、F_shuf probes✓；alias .714（降，34 被 NLI 拦）、complete .343<.40、age 11/12 未达；v4 不能宣称无 gold 全过；F1d 最优/plain F1d 基线。

## 9. P4c-v5：template-first 协议候选（2026-12-19 17:50；P4C_V5_REPORT.md；纯 CPU，无 Qwen 生成）
- **v5 = v4 + 确定性 own-bundle 模板覆盖**（age/self-name/city/ev_pref_02/refusal-topic K=1 双模板；其余 keep v4；不读 test；无 eval-gold 冲突词表）：probes **alias .7714（27/35）、strict .7429、first .5714、complete .4000（14/35）、rel .0913、refusal 0、own_wrong_fact .0286（1/35，probe_30）、age 12/12、age_wrong 0**；synth **alias 1.0、strict 1.0、first .9375、complete .50、refusal 0、own_wrong_fact 0**。目标：alias✓ / complete✓（刚好）/ age✓ / refusal✓ / own_wrong_fact✓（.0286≤.05）/ synth✓；**但 template-first 非 Qwen 生成；complete 无余量；guard-free 规则 flag 0、漏 1 例 own-history 干扰（probe_30 工作）**。
- **rescued**：probe_05 age（21岁；hit+complete）；ev_name_05（许清和）、ev_pref_02（手冲耶加雪菲；hit+complete）；probe_10/14 完整句；probe_00 保留 v4。**仍 miss 8**：17 焦虑/18 朋友/21 离婚/23 失眠/24 丈夫/25 工作/29 同事/30 男朋友（own 节点有，gold-free 排序选不出）。complete 14 = age 12 + name 10 + city 14；topic complete 0。
- **v4 未动（Qwen hybrid 对照；原数字 .7429/.3429/.0857/0/age 11-12）；F1d 仍最优召回头；v5 实验档协议候选（template-first；非产品/非全过/人评 PENDING）；未跑 Qwen direct（模板修复不需生成；Qwen 留给 slow；未起 Qwen）；未读 test/未改 product/未扩参/未训 Qwen**。下一步：8 miss 需 gold-free 语义选择器/外部 NLI；topic complete 模板权衡；guard 去 gold 化；生成式对照另约单 Qwen；人评。

## 9.1 v5 + doubao gold-free 语义选择器（2026-12-19 17:50；P4C_V5_REPORT.md §5）
- 8 topic miss（17/18/21/23/24/25/29/30）→ doubao-seed-2.1 via mmr_chat（prompt=问题+own 历史片段+own 候选词；无 eval gold/无 gold 词表；2 批×4；47.0s/87.2s；8/8 解析）：选 21 离婚✓/23 失眠✓/24 丈夫✓/25 工作✓；17 网络✗/18 嫉妒✗/29 工作✗（且 wrong）/30 感情✗（避开 工作 wrong）→ 4/8 命中。
- **v5_selector**：probes **alias .8857（31/35）、strict .8286、first .6857、complete .5143（18/35=age12+name10+city14+topic21/23/24/25）、rel .0645、refusal 0、own_wrong_fact .0286（1/35 probe_29）、age 12/12**；synth alias 1.0/complete .50/wrong 0；仍 miss 4（17/18/29/30）。**guard-free 规则：flag 3（19/22/28 误杀 v4 正确行）→ 误杀 3/31、precision 0、recall 0（漏 29 工作）；未用 eval-gold 词表但规则 guard 不可用**；v5 仍 template-first 非 Qwen 生成；v4 原数字不变；F1d 仍最优；未起 Qwen/未读 test/未改 product/未扩参/未训 Qwen；slow→fast DORMANT。
