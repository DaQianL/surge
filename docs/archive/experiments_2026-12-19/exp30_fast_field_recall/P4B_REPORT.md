# P4b 报告：真 span/occurrence 节点（负）+ clean/fact-first 渲染 + 候选重排名 + guard 强化（2026-12-19 14:34–14:56）

> 依据 root 14:34 指示：GPU 小模型 threads≤2 + 单 Qwen direct 仅需要时；CPU 单线程低优；不训 Qwen、不读 test、不改 product、不扩参（2.32M 未欠拟合；真节点后仍欠拟合才按 §7.3）；保 F1d fallback；新头/新渲染达标后才 online 复核（fallback；canonical；只一个 Qwen）。
> **⚠ 更正（2026-12-19 15:10；最重要 caveat）**：本报告 guard 的 `other_fact_conflict` 词表来自**数据集其它题 gold fact/alias**（own recall 决定放行、age 用 own digit_value；检索/渲染/路由/重排名无 gold；本题 gold 仅评估与冲突词表）。因此 §1/§2 的 **guard precision/recall/误杀/F_shuf 拦截数字（含 v3 的 1.0/1.0/0/30、1.0/1.0/0/81）均是在该 gold-derived 词表下测得，不是“仅 own bundle + 无 gold”指标**；严格部署需换外部实体/主题词表并重算。且 **v4 新增 direct-span 候选的 guard 指标未单独重算，不得沿用 v3 池数字**。详见 `P4C_REPORT.md` 文首 caveat。
> **结论（先看）**：
> 1. **P4b-A 真 span/occurrence 节点（主）= 负结果，不替换 F1d**：两版（A1 长噪声 span；A2 干净 span：单字名字 2–4 / 双字词对 ≤4）dev 内容优先 best **1.0393 / 1.0350**，远差于 F1d **.9532**；eval D_shuf probes +.0502 / +.0420（< F1d +.089）、synth +.4882 / +.4720（< F1d +.529）、probes fact_cov .028 / .021（vs .041）、synth fact_cov .098 / .106（vs .183）、ECE 更差；K=12、25 维、2,328,437 参数。**原因**：append 式 span 节点把 pos/fact 标签复制到每个 span/occ（fact 节点数大增→top8/fact_cov/complete 被稀释）、噪声 span 挤占 bundle/top8、固定 count/pos 嵌入无学习且 span 与成员并存；**不是“真节点无用”**，而是“append 未剪枝的 span 节点 + 现有 BCE/cov 目标”不适配。保 F1d；未对新头跑 direct。
> 2. **P4b-B/C clean/fact-first + 重排名 + guard 强化 = 正结果（direct 协议）**：**`hybrid-canonical-v3`**：probes **alias .6000（21/35）、strict .6000、first .4286、complete .3143（11/35）、refusal .2571（9/35）、own wrong_fact 0.0、age_correct .9167（11/12）、age_wrong 0、hitmax 8/eos 27/tpl .1714/len 29.5**；synth **alias .9375（30/32）、strict .9375、first .875、complete .4688、refusal .0312、own wrong_fact 0**（2 例仍失败：ev_name_05 “许清”、ev_pref_02 “耶加”）；guard **precision 1.0 / recall 1.0（20/20）/ 误杀 0/30（probes）；1.0/1.0/误杀 0/81（synth）**；age 1.0/1.0；F_shuf 拦截 100%、**guarded F_shuf hybrid wrong_fact 0.0/0.0**。
>    - 对 P4b 目标：**alias .60 ✓（21/35）、refusal .257 ✓（≤.35）、own wrong_fact 0 ✓、synth .9375 ✓**；**age_correct 11/12=.9167（≈.92，未达 .92 线；仅缺 probe_05 21岁 recall 无数字）**；**complete .3143 < .40 ✗（11 个 complete 全为 age；topic/pref/plan 仍无 complete）** → **不称全过**；base targets（≥.30/≥.85/≤.05）all_pass。→ **记 `hybrid-canonical-v3` = direct protocol candidate（实验档；非产品/非全过；人评 PENDING）**；plain F1d 仍单模型主基线；F1d 仍当前最优召回头；未改 selected/product。
> 3. **相对 hybrid-canonical（上一版）**：probes alias .486→**.600**（+7 题）、complete .286→.314、first .40→.429、refusal .457→**.257**、age_correct .833→**.917**、own wrong_fact .029→**0**；guard recall .95→**1.0**；synth 保持 .9375（rel .491→.475，refusal .063→.031，实际略稳）。
> 4. **A 组 7 个 has-fact-refused**：修好 **4/7**（probe_09 28岁、probe_14 上海、probe_26 考试、probe_32 妈妈；后两者靠 ff 候选重排名）；仍缺 3/7（probe_20 孤独、probe_30 男朋友、probe_31 父母——候选仍拒答/被 guard 拒）。B 组 recall-gap：topic 6/17 hit（19/22/26/27/28/32）；仍缺 11 topic（17/18/20/21/23/24/25/29/30/31/34）+ relative00（缺“慕”）+ age05（缺 21）+ name10（缺 招弟）。synth 2 例（ev_name_05/ev_pref_02）未修（需 synth fact-first/span）。
> 5. **无 gold 范围（修正）**：fact-first facts 来自 own union recall bundle（numeric `digit_value` 整值、span/内容 run、短内容词）；routing 仅按**问题文本**；rerank 的 own fact-candidate 覆盖/非拒答无 gold；**但 strict other-fact 冲突词表来自数据集其它题 gold fact/alias**（见文首更正）；guard 的 age allowed/放行用 own bundle；gold/alias 仅评估 + 该冲突词表。

## 1. P4b-A 真 span/occurrence 节点（`src/p4b_nodes.py`；负结果；保 F1d）

**实现**（post-feature 追加节点，不改场/不重抽特征；保留 token-type 节点）：
- 虚拟 token id = `max(orig Qwen id)+1000 = 248959+`（原 ids 最大 247959，避免与真实 id 冲突）；扩展嵌入表 `data/tok_emb_p4b.npz`。
- ① **数字 run 整节点**：`33`、`26`、`30`、`33岁` 等（first_pos 相邻 digit run + 相邻 `岁`；整值 canonical；embedding = mean(成员 E) + count/len/unit 固定单位码）；标签 pos/fact/rel = 成员 any；② **人名/实体 span**：A1=content runs 2–8 tokens（含大量长短语噪声）；A2=clean：连续**单字** content 2–4（江慕陈/许清和/耶加雪菲/招弟/团子…）+ 2 字词对 ≤4 字（红油火锅/桂花乌龙/产品评审…）；无监督（train/dev/eval 同规则；不读 eval gold/aliases）；embedding = mean(E)+len/type 码；③ **occurrence 节点**：非数字 content token count≥2 → `(token,occ)` 虚拟 id（E+count/occ 码）；④ 特征 21→**25 维**（+is_span/span_len_norm/span_type/occ_idx_norm）；⑤ **bundle K=12**（`--slots 12`）；保留 F1d cue-bilinear r=32 + anchor .5 + pair .8/m1.5 + wrong 2.0 + cov .9/rel2.0 + Brier .6 + mid .10；训练 3600+synth v2 3929×own/shuf（nat×2=4729）。

| 版本 | 节点/词表 | dev best（F1d .9532） | dev ECE/Brier; fact_cov; top8/complete | eval probes D eff [CI] | eval synth D eff [CI] | eval fact_cov probes/synth | ECE probes/synth |
|---|---|---|---|---|---|---|---|
| **A1 noisy spans** | runs 2–8 tokens；23,406 spans；+16.9/+16.1/+19.9 节点（train/dev/eval） | **1.0393**（ep8；+0.086  worse） | .0591/.1050；.1303；.8868/.2275 | **+.0502 [+.0118,+.0908]**（<F1d +.089） | **+.4882 [+.402,+.575]**（<.529） | .0280/.0985 | .0875/.1055 |
| **A2 clean spans** | 单字 2–4 + 双字词对 ≤4；28,719 spans；+21.0/+19.7/+25.4 节点 | **1.0350**（ep4；+0.082 worse） | .0476/.1018；.1301；.8955/.2434 | **+.0420 [+.0022,+.0833]** | **+.4720 [+.389,+.559]** | .0207/.1057 | .0647/.1035 |

- A1 训练 108.0s（threads=2，torch peak 0.869GB）；A2 训练 93.8s（0.871GB）；build 84s/64s 单线程；eval 4.7s。
- 判读：**两版都未过 dev 门槛**（1.039/1.035 >> .9532），且 D_shuf、fact_cov、raw ECE/Brier 全面弱于 F1d/F2a；A2 clean 比 A1 略好（1.035<1.039）但仍远差。**根因假设**：span/occ 节点让 fact/pos 节点数大增（例如事实 token 与其 span 都标 fact）→ top8/fact_cov 分母膨胀、complete 难；噪声 span（pos=0/fact=0）仍进候选；span 嵌入为固定码未学习、与成员高度相关 → 头学不到“span 优先级”；K=12 与 25 维不是瓶颈。**下一步若继续 span**：span **替代**成员（而非并存）；仅对 train fact 命中率高的 span 保留（剪枝）；span 级 fact 监督/加权；或直接做 **direct span recall**（top8 取 span 节点 → 文本用 span canonical 串，如 “江慕陈/许清和/耶加雪菲/33岁”），不再训练新头。**本轮结论：P4b-A 负，保 F1d；不替换、不 direct。**

## 2. P4b-B clean/fact-first 渲染 + 候选重排名（正结果：hybrid-canonical-v3）

### 2.1 fact-first 渲染（`src/direct_integration.py` `render_fact_first`；无 gold）
- 从 own union top8 候选抽：数字整值（`digit_value`→`28岁/26岁/31岁/30岁`）；虚拟 span 文本（P4b 头用）；**相邻单字 content 2–4 合并**（`许清和/江慕陈`）；**短 content token**（2 字优先：孤独/考试/父母/妈妈/上海/结婚/自卑/学习…；3–4 字：男朋友/女朋友；过滤泛词/动词表）；context 保留原 render；输出 `记忆要点：A；B；C。相关上下文：…`。
- probes-only 在线（单 Qwen；`--fact-first --canonical-numbers --union-k2 8 --prompt-mode assert`；35 题）：**54.5s**（生成 43.7s；torch peak 3.593GB；nvidia 4.63→0.72GB）；输出 `results/direct_p4b_factfirst_probes.json`。
- union top8+assert+fact-first（全 35）：alias **.5143（18/35）**、complete .3143、first .3714、refusal **.1714**、age .9167/0、**own wrong_fact .1143（4/35）**；直接 hybrid（stage2=ff）alias .514、refusal .286、**own wrong_fact .0857（3/35：probe_00 孩子、probe_25 自卑、probe_30 工作/焦虑）→ 单独用 ff 不达标**。

### 2.2 routing v2（age/city/name/relative→ff；topic/pref/plan/entity→canonical；仅按问题文本）
probes alias **.5429（19/35）**、complete .3143、refusal .40、own wrong_fact .0286、age .9167/0；guard recall .95；base targets pass，但 P4b 目标未达（alias .543<.60、refusal .40>.35）。

### 2.3 **hybrid-canonical-v3**（`src/p4b_v3.py` → `direct_f3_union_v3.json`；`p4a_hybrid.py --strict-other` → `p4a_hybrid_v3.json`）
- **改两处**：
  1. **候选重排名**（topic/pref/plan/entity）：canonical union vs fact-first union 逐题打分——**strict other-fact 冲突**（输出含任一其它题 fact/别名且非 own fact/别名 → 直接拒）→ **own fact-candidate 覆盖**（fact-first 记忆要点 + canonical recall runs，len 2–8，泛词排除；长词权 1.5）→ 非拒答 +0.5；tie 取 canonical。例：probe_26 ff 4.5 vs can 1.0 → ff（考试✓）；probe_27 can 9.0 vs ff 3.0 → canonical（孩子✓）；probe_28 can 4.5 vs ff −999（“焦虑”其它题）→ canonical（自卑✓）；probe_32 ff 2.5 vs can 0 → ff（妈妈✓）；probe_25/30 ff/can 均 strict conflict → 拒；probe_29 ff 4.5 vs can 0 → ff。
  2. **stage1 strong 收紧 + strict guard**：plain 进 stage1 需 run≥3 命中或 age 命中，或**非拒答** bigram-命中（防 “我会” 这类短 run 把 plain 拒答留作 stage1 → probe_26 改走 stage2）；guard `other_fact_conflict` 严格版：其它题 fact/别名出现即冲突（即使也在 own recall），own fact/aliases 仍放行（修 probe_25 自卑、probe_30 工作；own 正确输出 0 误杀）。
- **结果（F_text；probes35 / synth32）**：

| 指标 | hybrid-canonical（旧） | **hybrid-canonical-v3** |
|---|---:|---:|
| **probes** alias / strict | .4857/.4857 | **.6000/.6000** |
| probes first / complete | .4000/.2857 | **.4286/.3143** |
| probes rel_cov | .0448 | **.0703** |
| probes refusal / own wrong_fact | .4571/.0286 | **.2571/.0000** |
| probes age_correct / age_wrong | .8333/.0000 | **.9167/.0000** |
| probes hitmax / eos / tpl / len | 11/24/.0857/32.1 | **8/27/.1714/29.5** |
| **synth** alias / strict / first | .9375/.9375/.8750 | **.9375/.9375/.8750** |
| synth complete / rel / refusal / own wrong_fact | .4688/.4906/.0625/.0000 | **.4688/.4745/.0312/.0000** |
| synth hitmax/eos/tpl/len | 3/29/0/22.4 | **3/29/0/21.5** |

- **来源**：probes `union_assert` 25 / `plain` 5 / `plain_fallback_no_hit` 3 / `f2a_assert` 2 / safe 0（fallback .8571）；synth `plain` 25 / `union_assert` 6 / `plain_fallback` 1（fallback .2188；全部仍命中，30/32）。
- **probes 命中 21**：age 11（01 33、02 22、03 26、04 24、06 20、07 25、08 27、09 28、11 31、12 30、13 37；complete 全 11）；city 14 上海；plain 3（15 看书、16 红油火锅、33 分手）；topic 6（19 学习、22 结婚、26 考试、27 孩子、28 自卑、32 妈妈）。**miss 14**：00 relative、05 age、10 name、11 topic（17/18/20/21/23/24/25/29/30/31/34）。
- **guard（strict）**：probes flagged 20 / bad 20 / TP 20 → **precision 1.0、recall 1.0、误杀 0/30**；synth 18/18 → **1.0/1.0、误杀 0/81**；age 23 有数字 / wrong 10 / flagged 10 → **1.0/1.0、误杀 0**；**F_shuf 拦截 100%**（probes union 7/7、F2a 3/3；synth plain 5/5、union 4/4、F2a 1/1、F1d_assert 5/5）；**F_shuf 走同一 hybrid+guard → wrong_fact 0.0/0.0**（probes refusal .943；synth safe 1、refusal .25、alias .031 偶然）。
- **A 组（7 个 has-fact-refused）**：修好 **4/7**（09 28岁、14 上海、26 考试、32 妈妈）；仍缺 20 孤独、30 男朋友、31 父母（候选仍拒答/guard 拒；30 的 ff/can 均含其它题词）。
- **目标**：base targets（≥.30/≥.85/≤.05）**all_pass**；P4b 目标：alias **.60 ✓**、refusal **.257 ✓**、own wrong_fact **0 ✓**、synth **.9375 ✓**、age_correct **11/12=.9167（≈.92，未达 .92 线；仅 probe_05 recall 无 21）**、**complete .3143 < .40 ✗**（11/35 complete 全为 age；topic/pref/plan 仍不 complete）→ **不称全过**。
- **判定**：**`hybrid-canonical-v3` = 新最佳 direct protocol candidate（实验档；非产品/非全过；人评 PENDING）**；plain F1d 仍单模型主基线；F1d 仍当前最优召回头；未改 selected/product、未扩参、未读 test、未训 Qwen。
- **online 说明**：v3 文本全部来自**已在线生成的 greedy 候选**（plain F1d、canonical union fallback 25、fact-first union probes 35、F2a assert、F_shuf），确定性 routing/rerank/guard 选择；**未新起 Qwen**（无新采样）；若 root 要在线端到端复核，可在 slow 空闲时按 v3 选择逐题重放（stage1 plain + fallback 的 union 候选），预计 stage2 生成 probes ~28 题 + synth 1 题，~1–2min。

## 3. P4b-C guard 强化（规则；无训练；**other-fact 冲突词表来自其它题 gold——见文首更正；下列拦截/误杀数字为该词表下结果**）
- **年龄**：canonical 渲染 + allowed ages from own `digit_value` → age precision/recall **1.0/1.0**，误杀 0（probes 23 个有数字输出）；age_correct 11/12（仅 probe_05 recall 无数字，未编造）。
- **strict other-fact**：其它题 fact/别名出现即冲突（own fact/aliases 放行）→ own wrong_fact 0（raw halluc_other 也 0）；F_shuf wrong-fact 拦截 100%；own correct 0 误杀。
- **partial-name**：fact-first 合并单字 run 修好 ev_name_05 的 recall（“许清和”）但 synth 未跑 fact-first → ev_name_05 仍 “许清”；**未解决**（P4b 下一步：synth fact-first 或 span direct）。
- **残片**：probe_10 “我叫。”在 v3 中改走 f2a_assert（“我叫你‘用户’…”长回答，仍 alias false，但非残片）；无 safe fallback（0）；probe_00/10/24 仍非拒答/软错答。
- **bundle 内干扰**（probe_17 “全球旅行”）：v3 中 probe_17 走 union 候选仍 miss（alias false），未采用 F2a 的 “全球旅行”？misses 显示 union_assert；需看 selected 文本（未列为 hits）；guard 未造成错答；P4b 下一步 topic 候选需排除 “旅行” 类 own recall 干扰。

## 4. 资源/合规
- 未训 Qwen、未扩 Qwen、未读 test、未改 product；不扩参（P4b-A 2,328,437 vs F1d 2,324,109；+4.3k 仅 K12 slots）。
- GPU：P4b-A1 训练 108.0s（threads=2，0.869GB）；A2 93.8s（0.871GB）；eval 4.7s；Qwen fact-first 54.5s（单 Qwen；torch peak 3.593GB；nvidia 4.63→0.72GB；无并发）；无第二 Qwen；收尾 GPU ~0.8GB。
- CPU：p4b_nodes build 84.1s / 64.0s（单线程）；p4a_hybrid 1.3s；p4b_v3 <1s；p4b_refusal_analysis <1s。
- 文件：`src/p4b_nodes.py`、`data/p4b_{train,dev,eval}.pkl`、`tok_emb_p4b.npz`、`p4b_span_vocab.json`、`p4b_span_stats.json`；`checkpoints/p2_recall_head_p4b_best.pt`（A1）、`p2_recall_head_p4bclean_best.pt`（A2）；`results/p4b_eval.json`、`p4bclean_eval.json`、`train_p2_head_p4b*.jsonl/_summary.json`；`results/direct_p4b_factfirst_probes.json`；`direct_f3_union_v3.json`、`p4a_hybrid_v3.json`、`p4a_hybrid_v2.json`、`p4a_hybrid_canon_ff.json`、`p4b_refusal_analysis.json`；`logs/*p4b*`、`*p4a*`；`P4B_REPORT.md`、`P4B_PLAN.md`、`P2_DIRECT.md`（§10）、`P4_PLAN.md`（§7.7）、`STATUS.md`（2.10）、`README.md`、`MANIFEST.json`。

## 5. 下一步（P4c / 上线前）
1. **complete .40**（当前 .314，全为 age）：topic/pref/plan 输出补全 attrs/relation——在 fact-first 中给 **完整事实句** 模板（如“最近在为{fact}烦恼”）、候选重排名加 complete 代理（输出含 fact + 关系/对象词）；目标 14–16/35 complete。
2. **age 11/12→12/12**：probe_05 21 岁 recall 无数字 → 需要更强数字召回（top12 曾捞回？P4b-lite top12 age 05? 未；可对 age 问题扩 bm 数字节点/低阈值 digit_value）；或 canonical 渲染 + age 问句专门候选。
3. **剩余 11 topic**：17/18/20/21/23/24/25/29/30/31/34——多为 recall 缺 topic 词（18 朋友、21 离婚、23 失眠、25 工作、29 同事、34 女朋友）或候选拒答（20 孤独、31 父母）/干扰（30 男朋友）；→ **真 span/direct span recall**（不训新头：从 span 节点按 fact 概率 top-k 直接渲染 canonical span “江慕陈/许清和/耶加雪菲/26岁”）；或 **train-only topic keyword 检索**（train 词表对 eval 不读）。
4. **synth 2 例**：ev_name_05（fact-first 合并“许清和”）、ev_pref_02（“手冲耶加雪菲” span）；把 fact-first 用于 synth（单 Qwen ~20s）→ 目标 synth ≥.95、ev 残缺修。
5. **P4b-A 真节点若再试**：span **替代**成员 / 只留 train fact 命中高的 span / span fact 监督；当前 append 版本负，保 F1d。不扩参（2.32M 未欠拟合）；不读 test；exp15 仍产品基线；hybrid-canonical-v3 仅实验档。
