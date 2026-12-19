# P4a 在线复核 + canonical 数字渲染 + hybrid-canonical + refusal 拆因 + P4b-lite 小试（2026-12-19 14:26–14:36）

> 依据 root 14:26/14:28 指示：等 slow 释放单 Qwen 后，**只 fallback 题（probes 24 + synth 1）** 在线跑 stage2 union+assert + canonical 数字渲染；记录 online vs offline 差异、fallback 率/调用数、耗时/显存；guard 用 own bundle；报全指标；canonical 更优则记 hybrid-canonical；P4b CPU 先准备 + 小试；不扩参、不训 Qwen、不读 test、不改 product。slow 的 direct_scale 14:25:48 已释放（GPU 0.84GB、无 Qwen 进程）；我们单 Qwen 在线 33.8s + P4b-lite 两小试 45.8s/42.5s，**均单 Qwen、无并发、已释放（GPU 0.81GB）**。
> **⚠ 更正（2026-12-19 15:10）**：本报告 guard 的 `other_fact_conflict` 冲突词表来自**数据集其它题 gold fact/alias**（own recall 决定放行与 age allowed；本题 gold 不用于检索/渲染/选择）；因此文中 guard precision/recall/误杀/F_shuf 拦截数字是在该词表下测得，**不是“仅 own bundle + 无 gold”指标**；严格部署需换外部实体/主题词表并重算。P4a/P4b 原“guard 只用 own bundle”表述以此更正。详见 `P4C_REPORT.md` 文首 caveat。
> **结论（先看）**：
> 1. **canonical 数字渲染有效**：从 F2 `digit_value`/数字 run 整值渲染（`'3'`×2→`33`；`'2'`+隐藏 `'6'`→`26`；`'3','0'`→`30`；不读 gold），**修好 4 个错年龄并新增正确**：probe_03 2→**26**、probe_08 7→**27**、probe_11 3→**31**、probe_13 3→**37**（probe_12 `3、0、岁`→`30岁` 保持正确；probe_09 recall 8→28 但模型仍答“不知道”）。
> 2. **在线 stage2（fallback 25 题：probes24 + synth1）**：耗时 **33.8s**（Qwen load 8.2s + probes 23.1s + synth 1.1s）；torch peak **3.586GB**，nvidia **4.63→0.72GB**；25 次 stage2 生成；**online vs 离线同题候选：25 题中 6 题变化（全 age：03/08/09/11/12/13；5 题文本变、probe_09 仅 recall 变），其余 19–20 题逐字相同**；alias false→true 4 题（03/08/11/13）。
> 3. **hybrid-canonical（重新离线重组合）**：probes **alias .4857 / strict .4857 / first .40 / complete .2857（10/35）/ age_correct .8333（10/12）/ age_wrong 0 / refusal .4571 / own wrong_fact .0286**；synth **.9375/.9375/.875/complete .4688/.4906/refusal .0625/own wrong_fact 0**；**targets all_pass**（≥.30 / ≥.85 / ≤.05）。guard precision **1.0**、recall **.95（19/20；probe_00 孩子）**、**误杀 0/26**；age precision/recall 1.0/1.0；F_shuf 拦截 100%、F_shuf hybrid wrong_fact **0.0/0.0**。→ **记 `hybrid-canonical` 为 direct protocol candidate（实验档；非产品/非全过；人评 PENDING）**；plain F1d 仍单模型主基线；F1d 仍当前最优召回头。
> 4. **refusal 拆因（18 misses）**：**7 个 bundle 已有 gold fact 但被拒/未采用**（probe_09 28岁、14 上海、20 孤独、26 考试、30 男朋友、31 父母、32 妈妈）；**11 个 recall 缺 fact**（8 topic：17/18/21/23/24/25/29/34 + relative00 + age05 + name10）；2 非拒答软错答（probe_10 “我叫。”、probe_24 “没有直接记录…”）。→ P4b 两条线：**clean/fact-first 渲染+候选重排名**（修 7 个 has-fact-refused）与 **真 span/occurrence 节点**（修 11 个 recall-gap，尤其 8 topics）。
> 5. **P4b-lite 小试（probes-only）negative**：union top12（原 top8）+canonical：fallback24 alias **10/24**（vs top8 **14/24**）、complete 8/24（vs 10/24）；hybrid top12 probes alias **.4286**/complete .257/age_correct .75（vs canonical .4857/.2857/.833）；**age-first 无增益**（top12 与 age-first 31/35 文本相同、指标完全一致）；仅 probe_31 “父母” 被 top12 救回但丢 4+ → **拒绝 top12/age-first；保留 top8 canonical（hybrid-canonical）**；更宽 top-k 是噪声不是覆盖，P4b 需真节点/cleaner bundle。

## 1. 在线复核运行与 online vs offline 差异

- **命令**（单 Qwen；`--canonical-numbers --union-k2 8`；只 fallback IDs `data/p4a_fallback_ids.json` = 25 条；`--prompt-mode assert`；eos 显式、greedy、max_new 32；`--ckpt f1d --union-ckpt f2a --eval-file p2_eval.pkl --union-eval-file f2_eval.pkl --f2-eval-file f2_eval.pkl`）；输出 `results/direct_p4a_union_canon_fallback.json`；日志 `logs/direct_p4a_union_canon_fallback_stdout.log`。
- **fallback 集**：probes 24（01,02,03,04,05,06,07,08,09,11,12,13,14,19,21,22,24,25,27,28,29,30,31,32）；synth 1（ev_ent_01）。**fallback 率**：probes .6857（24/35）、synth .0312（1/32）；**online stage2 调用数**：probes 24 + synth 1 = **25 次**；加上 stage1 plain（probes 35 + synth 32），在线完整 hybrid 共 **59 / 33 次生成**（probes 1.69× plain；synth 1.03×）。
- **耗时/显存**：在线复核 `elapsed=33.8s`（Qwen 加载 8.2s + probes 23.1s + synth 1.1s + head/初始化）；torch `vram_peak=3.586GB`；nvidia 观测加载后 4.63GB → 结束 0.72GB；free virtual 收尾 ~12GB+；**单 Qwen，无并发**。
- **online vs 离线（25 题；同题离线旧 union 候选）**：**6 题改变**——probe_03（recall `2岁`→`26岁`；输出 “今年 2 岁”→“今年 26 岁”；alias F→T）、probe_08（`7岁`→`27岁`；“7 岁”→“27 岁”；F→T）、probe_09（`8岁`→`28岁`；输出仍“不知道”；F→F）、probe_11（`3岁`→`31岁`；“不知道”→“今年 31 岁”；F→T）、probe_12（`3、0、岁`→`30岁`；输出变体 “今年你 30 岁”→“今年 30 岁”；T→T）、probe_13（`3岁`→`37岁`；“3 岁”→“37 岁”；F→T）；**其余 19 题（+probe_09 仅 recall 变）输出逐字相同**；ev_ent_01 与离线 union 候选逐字相同（无数字）。→ canonical 修 **4 个新增正确年龄**，无副作用；probe_09 仍拒答（见 §3）。
- **canonical 实现**（`src/direct_integration.py` `render_recall_text(..., digit_values=..., age_first=...)`）：数字节点若 `digit_value∈(0,1.5]` → `round(dv*100)` 整值（`'3'`×2→33；`'2'` 隐藏 `'6'`→26；`'3','0'`→30）；跨 run 去重（`30、30`→`30`）、`岁` 并入前数字（`30`+`岁`→`30岁`）；仅用 F2 特征/own 节点，不读 gold。`--age-first` 可把数字 run 置前（P4b-lite 证明无增益）。
- **hybrid-canonical 重组合**：`src/p4a_hybrid.py --union-file direct_f3_union_assert_canon.json --out p4a_hybrid_canon.json`（把 fallback 25 题 union 候选替换为在线 canonical 输出；其他题保留旧候选；F_shuf 对照仍用旧 union/F2a/plain shuf；纯 CPU 1.5s）。

## 2. 结果对比（probes35 / synth32；F_text；单次 greedy）

| 指标 | plain F1d | union+assert（旧） | F2a assert | hybrid+guard（旧） | **hybrid-canonical（新）** |
|---|---:|---:|---:|---:|---:|
| **probes** alias_raw / strict | .0857/.0857 | .3429/.3429 | .1714/.1429 | .3714/.3714 | **.4857/.4857** |
| probes first_sentence_alias | .0571 | .2571 | .1143 | .2857 | **.4000** |
| probes complete_cluster | .0000 | .1714 | .0571 | .1714 | **.2857** |
| probes rel_node_coverage | .0339 | .0293 | .0287 | .0448 | .0448 |
| probes refusal_rate | .8286 | .4857 | .6286 | .5714 | **.4571** |
| probes own wrong_fact（halluc_other） | .0286 | .0286 | .0000 | .0286 | **.0286** |
| probes age_correct / age_wrong | .000/.000 | .500/.000* | .167/.333 | .500/.000 | **.833/.000** |
| probes hit_max / eos / tpl / len | 14/21/.343/35.1 | 6/29/.371/28.4 | 8/27/.343/30.1 | 11/24/.143/31.7 | **11/24/.086/32.1** |
| **synth** alias_raw / strict | .9062/.9062 | .7500/.7500 | .7500/.7188 | .9375/.9375 | **.9375/.9375** |
| synth first / complete / rel | .8438/.4688/.4745 | .7500/.2812/.3527 | .7500/.3125/.3511 | .8750/.4688/.4906 | **.8750/.4688/.4906** |
| synth refusal / own wrong_fact | .0625/.000 | .0625/.000 | .0625/.000 | .0625/.000 | **.0625/.000** |
| synth hit_max / eos / tpl / len | 3/29/0/21.6 | 3/29/.031/20.4 | 4/28/.031/21.6 | 3/29/0/22.4 | **3/29/0/22.4** |

\* 表中 union 旧为 .25 age_wrong；canonical union 自身 age_wrong **0**、age_correct 10/12=.833（与 hybrid-canonical 相同；guard 不再需要拒绝错年龄）。
- **来源**：probes `plain` 11 / `union_assert` **18** / `plain_fallback_no_hit` 6 / safe 0；synth plain 31 / union_assert 1（ev_ent_01）/ safe 0；fallback 率 .6857/.0312 不变。
- **probes 命中 17**：age **10**（01 33、02 22、03 26、04 24、06 20、07 25、08 27、11 31、12 30、13 37；complete 全 10 → complete .2857）；plain 3（15 看书、16 红油火锅、33 分手）；topic union 4（19 学习/健康、22 婚姻/结婚、27、28 自卑）。**仍缺 2 个 age（05、09）+ 8 topic + relative00/city14/name10**。
- **guard（canonical 重算）**：池=3 own 候选（plain/union-canon/F2a）+4 F_shuf 候选（旧）；probes flagged 19 / bad 20 / TP 19 → **precision 1.0、recall .95（19/20）**；synth 18/18 → **1.0/1.0**；**误杀 0**（own correct：probes 0/26、synth 0/81）；age-only：22 个有年龄数字输出、wrong 10、flagged 10 → **precision/recall 1.0/1.0、误杀 0**；漏 1 = probe_00 “孩子”（own recall 语境，非真错）。F_shuf 拦截 **100%**（probes union 7/7、F2a 3/3；synth plain 5/5、union 4/4、F2a 1/1、F1d_assert 5/5）；**F_shuf 走同一 hybrid+guard → wrong_fact 0.0/0.0**。
- **判定**：**`hybrid-canonical` = direct protocol candidate（实验档；非产品/非全过；人评 PENDING）**；相对旧 hybrid：probes alias +.114（.371→.486）、complete +.114（.171→.286）、age_correct +.333（.50→.83）、refusal −.114（.571→.457）、tpl −.057；synth 保持 .9375。**plain F1d 仍单模型主基线**；**F1d 仍当前最优召回头**（未改 selected/product、未扩参、未读 test、未训 Qwen）。

## 3. refusal / miss 拆因（`src/p4b_refusal_analysis.py` → `results/p4b_refusal_analysis.json`；gold 仅分析）

probes 17 hits / 18 misses：
- **A. bundle 已有 gold fact 但被拒/未采用（7）**：probe_09_age（recall 含 `28岁了` → 输出“我不记得了，因为我是人工智能…”）、probe_14_city（`上海是一名大学生…` → 拒答）、probe_20_topic（`孤独` → 拒答）、probe_26_topic（`考试只有不到…` → “没有收到过…”）、probe_30_topic（`男朋友不确定工作家里` → 输出拒答；union 候选含“焦虑”其它题事实被 guard 拒）、probe_31_topic（`面对父母逼迫` → union 输出“不知道。”）、probe_32_topic（`妈妈你能给我…` → 拒答）。→ **采用率/格式/guard 过严**问题；P4b 的 clean/fact-first 渲染 + 候选重排名 + 条件 assert 目标。
- **B. recall 缺 fact（11）**：**8 topic**（17 焦虑、18 朋友、21 离婚、23 失眠、24 老公、25 工作、29 同事、34 女朋友）；relative00（recall `孩子江陈` 缺“慕”）；age05（21 岁无数字）；name10（招弟完全缺失，输出残片“我叫。”）。→ **覆盖/召回**问题；P4b 真 span/occurrence 节点 + topic 关键词召回（union top8/12 已证不够）+ 人名/实体 span。
- **C. 非拒答软错答（2）**：probe_10_name “我叫。”；probe_24_topic “我好像没有直接记录…”（未匹配拒答词但实质未答）。→ 输出长度/残片 guard + 名字 span。
- 按类型：age 12（10 hit、2 miss）；topic 18（4 hit、14 miss：8 recall-gap + 5 bundle-refused + 1 soft miss）；relative 1 miss；city 1 bundle-refused；name 1 recall-gap；activity/food 各 1 hit；topic 是下一步主攻（18 中仅 4 hit）。

## 4. P4b-lite 小试（probes-only；单 Qwen；negative，保留 top8 canonical）

| 变体（probes 35，F_text，assert，canonical） | alias / strict | first / complete | fallback24 alias | hitmax/eos/tpl | 说明 |
|---|---|---:|---:|---|---|
| **hybrid-canonical（top8）** | **.4857 / .4857** | **.400 / .2857** | **14/24** | 11/24/.086 | 保留 |
| union top12（全 35 直接 union 输出） | .3714 / .3714 | .343 / .2286 | 10/24 | 7/28/.343 | 加噪；age01/11、topic19/22/27 掉；仅 probe_31 父母救回 |
| union top12 + **age-first** | .3714 / .3714 | .343 / .2286 | 10/24 | 7/28/.343 | **与 top12 同指标**；31/35 文本相同、4 题措辞变 → 无增益 |
| hybrid（union=top12）重组合 | .4286 / .4000 | .3714 / .2571 | — | age_correct .75 | < hybrid-canonical（.4857/.2857/.833）→ **拒绝** |

→ **更宽 top-k 是噪声不是覆盖；age-first 无效；保留 top8 canonical（hybrid-canonical）**。P4b 需要 **clean/fact-first 渲染**（降噪、把 canonical fact 放前面）+ **真 span/occurrence 节点/人名实体 span**（补 topic/relative/name/age 覆盖）+ 候选重排名（见 `P4B_PLAN.md`）。

## 5. 文件

- 在线复核：`results/direct_p4a_union_canon_fallback.json`、`logs/direct_p4a_union_canon_fallback_stdout.log`、`data/p4a_fallback_ids.json`。
- canonical 重组合：`results/direct_f3_union_assert_canon.json`（fallback 25 题替换）、`results/p4a_hybrid_canon.json`、`logs/p4a_hybrid_canon.log`；拒绝候选：`results/direct_p4b_probes_top12.json`、`direct_p4b_probes_top12_agefirst.json`、`direct_f3_union_assert_p4b_top12.json`、`p4a_hybrid_p4b_top12.json`、`logs/direct_p4b_*`。
- 分析：`src/p4b_refusal_analysis.py`、`results/p4b_refusal_analysis.json`；脚本改动：`src/direct_integration.py`（`--canonical-numbers/--f2-eval-file/--ids-file/--union-k2/--age-first` + renderer 整值/去重/岁合并）、`src/p4a_hybrid.py`（`--union-file/--out`）。
- 计划/文档：`P4B_PLAN.md`、`P2_DIRECT.md`（§9）、`P4_PLAN.md`（§7.6）、`STATUS.md`（2.9）、`README.md`、`MANIFEST.json`。
- 资源：单 Qwen 在线 33.8s + P4b-lite 45.8s/42.5s；torch peak **3.586–3.589GB**；nvidia 4.63→0.72–0.81GB；无并发/无第二 Qwen；未训练/未扩参/未读 test/未改 product；slow 未被干扰。
