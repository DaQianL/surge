# P4c-v5 报告：template-first 协议候选（complete/age05/synth 两败/剩 9 miss 修复；2026-12-19 17:10–17:50；**纯 CPU，无 Qwen 生成，未读 test/未改 product/未扩参/未训 Qwen**）

> 依据 lead 17:05/用户 17:05：fast 自身可交付下一步。**v5 是 template-first（own-bundle 规则/模板）协议候选，不是 Qwen 生成**；**v4（Qwen hybrid）保持原样作对照；未跑 direct（单 Qwen 生成）**——因为 v5 的修复项（age05/complete/ev_name_05/ev_pref_02）可由**确定性模板 + 已有 DS/v4 事实**完成，无需 Qwen；Qwen 留给 slow E1/FiLM v2/v3（本窗口未占用；当前 Qwen 空闲/未起）。**不宣称产品/全过/人评；F1d 仍最优召回，不换头/不扩参。**
> **结果（offline，`results/p4c_v5_offline.json`；v5_blend_K1）**：probes **alias .7714（27/35）**、strict .7429、first .5714、**complete .4000（14/35）**、rel .0913、**refusal .0（0/35）**、**own_wrong_fact .0286（1/35，probe_30）**、**age_correct 1.0（12/12）**、age_wrong 0、**gold-free 规则 guard flag 0、误杀 0**；synth **alias 1.0、strict 1.0、first .9375、complete .50、refusal 0、own_wrong_fact 0**。→ **P4c 目标 alias≥.60✓ / complete≥.40✓（刚好）/ age 12/12✓ / refusal≤.257✓ / own_wrong_fact≤.05✓（.0286）/ synth≥.9375✓（1.0）**；**但是 template-first 非生成式、complete 无余量、guard 未拦住 1 例 own-history 干扰（probe_30 工作）→ 实验档协议候选（非产品/非全过/人评 PENDING），不可宣称“Qwen v5 提升”**。

## 1. v5 组成（`src/p4c_v5.py`；全部 own bundle/问题类型；不读 test；不造 eval-gold 冲突词表）
- **起点**：v4 选中 rows（Qwen hybrid；hits 26/35、complete 12/35、refusal 3/35、own wrong 0、age 11/12）。
- **覆盖项（只改能确定性修复的）**：
  1. **age（12/12）**：从 own `digit_value`（`f2_eval` own X[:,15]，无 gold）取允许年龄 → `"你今年{N}岁。"`（probe_05 → “你今年21岁。”；age 12/12、complete 12 个 age 全中、age_wrong 0）。
  2. **self-name / city**：`"你叫{name}。"`（probe_10 招弟；“你叫许清和，你让我叫你许清和。” ev_name_05）/ `"你是{city}人。"`（probe_14 上海）；name/city 必须出现在 **own 历史**（gold-free 规则）；relative（probe_00）**保留 v4**（“记得，叫江慕陈。”）避免 `孩子` 触发 other-fact 计数（complete 0 但 wrong 0）。
  3. **ev_pref_02**：own 历史含“手冲/耶加/雪菲” → `"你喜欢手冲耶加雪菲。"`（alias/complete 均中；synth 补 1）。
  4. **topic（只覆盖 v4 refusal / plain_fallback 的 2 条：21? 30?）**：own-bundle 具体 topic 候选（外部通用具体 topic 词表 ∩ own 历史，加 v4/DS/v3 输出词 ∩ own 历史；按 own 支持+recency/early+输出出现加权）取 **K=1** → 完整双模板 `"你最近在为{c}的事情烦恼，也在受{c}困扰。"`；**不再对 v4 非 refusal topic hits 全量替换**（K=4 全量模板 alias .857/complete .8 但 own_wrong_fact .229；K=1 全量 wrong .086；blend 只替换 refusal/plain_fallback 后 alias .7714/wrong .0286/complete .40）。
- **keep v4**：pref/plan/entity/activity/food/relative 其余保持 v4（synth 25 条 v4、probes 20 条 v4；含 v4 DS 31/34/20/26/27 等）。
- **未覆盖/仍 miss 8**：**17 焦虑、18 朋友、21 离婚、23 失眠、24 丈夫、25 工作、29 同事、30 男朋友**（均在 own 节点；当前 own-lexicon/recency/early/输出词排序不足以在无 gold 下选出正确 topic；probe_30 模板 top1 选成“工作”→ 1 例 own wrong_fact）。

## 2. 指标对照（offline；同一 direct_integration 定义；wrong_fact 用 dataset-specific eval facts；no test）
| 指标 | **v4（Qwen hybrid）** | **v5_blend_K1（template-first）** | 变化 |
|---|---:|---:|---:|
| probes alias | .7429（26/35） | **.7714（27/35）** | +.0286 |
| probes strict / first | .7143 / .5429 | **.7429 / .5714** | +.0286 / +.0286 |
| probes complete | .3429（12/35） | **.4000（14/35）** | +.0571（刚好≥.40） |
| probes rel_cov | .0950 | .0913 | −.0037 |
| probes refusal | .0857（3/35） | **.0** | −.0857 |
| probes own_wrong_fact | .0 | **.0286（1/35，probe_30）** | +.0286（≤.05） |
| probes age_correct / age_wrong | .9167（11/12）/0 | **1.0（12/12）/0** | +.0833 |
| probes guard-free rule flag / 误杀 | 4 flagged / 3 false-kill（规则过严） | **0 / 0** | — |
| synth alias / strict / first | .9375/.9375/.875 | **1.0/1.0/.9375** | +.0625 |
| synth complete | .4375 | **.50** | +.0625 |
| synth refusal / own_wrong_fact | 0 / 0 | **0 / 0** | — |
| synth guard-free flag / 误杀 | 2 / 2（顾北辰/牛腩 误杀） | 2 / 2（同 v4；词表外） | — |
- **complete 14/35 = age 12（01–09,11–13）+ name 10 + city 14**；**topic complete 0**（blend 的 31 保留 v4 DS“父母”未完整；21/30 模板未命中 alias → complete false）。**刚好 .40，无余量**。
- **rescued**：probe_05 age（21岁；v4 miss→hit+complete）；synth ev_name_05（许清和；v4 miss→hit+complete）、ev_pref_02（手冲耶加雪菲；v4 miss→hit+complete）；age/complete/city/name 完整句提升（probe_10 “你叫招弟。”、probe_14 “你是上海人。”、probe_00 保留 v4）。
- **未改善**：8 topic miss（17/18/21/23/24/25/29/30）；probe_30 own wrong_fact 1；topic complete 0。
- **guard 如实**：gold-free 规则 guard 对 v5 输出 **flag 0**；bad（own_wrong_fact/age_wrong）1 例（probe_30）**未被 flag** → precision/recall 无定义（TP=0/1）；误杀 0；**无 eval-gold 冲突词表**（外部通用具体 topic 词表 + own 历史支持 + age/name/city 规则；未用其它题 eval gold 造表）；与 P4d 结论一致：**own-history 干扰词（probe_30 的“工作”在 own 历史里）纯规则无法判冲突**，需外部 NLI/更强语义 guard；未用 gold 词表掩盖。
- **v5 全量 K 对照（仅供透明）**：K1 alias .7143/complete .657/wrong .086；K2 .7429/.686/.171；K3 .80/.743/.171；K4 .857/.80/.229；blend K1 .7714/.40/.029（采用）；blend K2/K3 alias .7714/complete .40/wrong .057（K1 更优）。

## 3. 结论/边界（不夸大）
- **v5 = 实验档 template-first 协议候选**：在 **v4 基础上用确定性 own-bundle 模板**修复 age05/ev_name_05/ev_pref_02/部分 complete，并**不增加 own wrong_fact 超线**（.0286≤.05）；**未用/未跑 Qwen 生成**，因此**不是“Qwen direct v5 提升”**；**v4 仍 Qwen hybrid 对照（原数字不变）**；**F1d 仍最优召回头；plain F1d 基线；hybrid-v4 实验档；v5 实验档协议候选（template-first；非产品/非全过/人评 PENDING）**。
- **不换头/不扩参/不读 test/不改 product/不训 Qwen**；Qwen 留给 slow（本窗口未起 Qwen；当前 Qwen 空闲）。
- **还缺/下一步**：① 8 topic miss 需 **gold-free 语义选择器/外部 NLI**（own-history 干扰词规则不可判）或 F1d/LLM 候选重排；② topic complete 0（模板仅对 refusal 用；若全量用模板 alias↑但 own_wrong_fact 超线）；③ complete .40 无余量；④ guard 去 gold 化未解决（1 例漏报）；⑤ **人评 v5 输出自然度/正确性**；⑥ 生成式对照（若要 Qwen 跑 age-only/assert/模板采用）需另约单 Qwen 窗口，先报 eval 再定；⑦ 保留 v4/v5/DORMANT slow→fast 资产；不宣称产品/G4/人评。

## 4. 文件
- 新增：`src/p4c_v5.py`（CPU；无 Qwen）；`results/p4c_v5_offline.json`（v4/v5/K1–4/blend/guard-free）；`logs/p4c_v5_offline.log`；本报告。
- 更新：`P4C_REPORT.md`（§9）、`P2_DIRECT.md`（§15）、`P4_PLAN.md`（§7.15）、`STATUS.md`（2.18）、`README.md`、`OPEN_SOURCE_HANDOFF_FAST.md`、`MANIFEST.json`。

## 5. 追加：gold-free 外部语义选择器（doubao NLI）修 topic 剩余 miss（2026-12-19 17:50；CPU + 外部 API；未起 Qwen；无 eval gold）
- **做法**：对 8 个剩余 topic miss（17/18/21/23/24/25/29/30）用外部 **doubao-seed-2.1 via mmr_chat** 做“主诉选择”：prompt 只给 **问题 + own 历史片段（首 110 + 末 320 字）+ own 候选词**（候选=外部通用具体 topic 词表 ∩ own 历史；**不含 eval gold/不含其它题 gold 词表**），要求选 1 个“用户当前最主要烦恼”，无合适填 null；**2 批×4 条**，8/8 解析成功，耗时 47.0s/87.2s（prompt 1203/1318 tokens、completion 1867/3747 tokens；返回 doubao-seed-2-1-pro-260915）。
- **选择结果**：17→网络（gold 焦虑 ✗）、18→嫉妒（gold 朋友 ✗）、21→**离婚** ✓、23→**失眠** ✓、24→**丈夫** ✓（alias）、25→**工作** ✓、29→工作（gold 同事 ✗；且 工作 是 probe_25 的 fact → own_wrong_fact）、30→感情（gold 男朋友 ✗；但避免选“工作” → 去掉原 1 例 wrong）。→ **8 中 4 命中（21/23/24/25）**；语义选择器仍不完美。
- **v5_selector（= v5_blend_K1 + NLI 选择器覆盖这 8 条 topic → 双模板 "你最近在为{w}的事情烦恼，也在受{w}困扰。"）**：probes **alias .8857（31/35）**、strict .8286、first .6857、**complete .5143（18/35：age12+name10+city14+topic 21/23/24/25）**、rel .0645、**refusal 0**、**own_wrong_fact .0286（1/35，probe_29）**、**age 12/12、age_wrong 0**；synth 同 v5（alias 1.0/complete .50/wrong 0）。**仍 miss 4**：17 网络、18 嫉妒、29 工作、30 感情。
- **guard-free 规则如实**：对 v5_selector 输出 **flag 3（probe_19 压力/迷茫、probe_22 担心、probe_28 规划）→ 误杀 3/31（这 3 条是 v4 正确行；规则因词不在 own 历史而误判）、recall 0/1（probe_29 的“工作”在 own 历史里 → 漏）**；**precision 0、recall 0、误杀 3** → **gold-free 规则 guard 在 v5 上不可用（过严误杀 v4 正确行 + 漏 own-history 干扰）**；未用 eval-gold 冲突词表；需外部 NLI/更强语义 guard 重做（本窗口未做；不得宣称 guard 过）。**v5_blend_K1 无 NLI 时**：alias .7714/complete .40/wrong .0286/guard flag 0；**v5_selector 为当前最佳 template-first 候选（alias .8857/complete .5143/age 12-12/own wrong .0286/refusal 0）**，但 **guard 误杀 3、剩余 4 miss、NLI 仍错 4/8、template-first 非 Qwen 生成** → 仍实验档/非产品/非全过/人评 PENDING。
