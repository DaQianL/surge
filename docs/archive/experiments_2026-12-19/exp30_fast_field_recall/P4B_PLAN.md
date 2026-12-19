# P4b 计划：真 span/occurrence 节点 + clean/fact-first 渲染 + guard 强化（2026-12-19 14:36）

> 依据 root 14:28 指示与 `P4A_ONLINE_REPORT.md` 的 refusal 拆因。不扩 Qwen/不训 Qwen、不读 test、不改 product；**新头须超过 F1d 才替换**（dev 内容优先 < .9532 且 D_shuf probes ≥ +.089 / synth ≥ +.529 不退化 + probes 覆盖/raw gate 改善）；否则保 F1d + 记 P4b 负/计划。当前最优召回头 = **F1d**（`p2_recall_head_current_best.pt`）；direct 主基线 = plain F1d；**hybrid-canonical = experimental protocol candidate**（probes alias .486/complete .286/refusal .457/age_correct .833；synth .9375；own wrong_fact .029/0；guard precision 1.0、recall .95/1.0、误杀 0；人评 PENDING）。

## 0. 已知（P4a 在线复核 + 拆因）
- canonical 数字渲染（F2 `digit_value` 整值，`--canonical-numbers`）修好 4 个年龄（03 26、08 27、11 31、13 37）；probes hybrid-canonical **alias .486（17/35）**、complete .286（10/35）、age_correct .833（10/12）、age_wrong 0、refusal .457（16/35）、own wrong_fact .029（probe_00 “孩子” 语境）；synth .9375/.469。
- **18 misses**：**A. 7 个 bundle 已有 gold fact 却拒答/未采用**（09/14/20/26/30/31/32）；**B. 11 个 recall 缺 fact**：8 topic（17/18/21/23/24/25/29/34）+ relative00（缺“慕”）+ age05（缺 21）+ name10（缺 招弟）；**C. 2 软错答**（probe_10 “我叫。”、probe_24 “没有直接记录…”）。
- P4b-lite：union top12 加噪（fallback 14→10/24；hybrid .486→.429）、age-first 无效（31/35 文本同）→ **拒绝 top-k 硬扩**；需要 cleaner bundle + 真节点。

## 1. P4b-A：真 span/occurrence 节点（GPU 小头；主实验；目标修 B：8 topics/relative/name/age05）
**节点 schema（每 item 在现有 token-type 节点上追加；保留原节点兼容）**：
1. **数字 run 整节点**：对 `first_pos` 相邻的 digit 节点（run 内可含 `岁`）建 span：canonical `"33"`/`"26"`/`"30"`/`"44"`/`"55"`/`"66"`/`"33岁"`；embedding = mean(成员 Qwen embed) + **count/position 低秩嵌入**（`E_pos = W_p(pos_bucket)` 或 2–4×2048 学的 count/pos embedding；或低秩 32→2048）→ 与单 `'3'` 可区分；特征：`is_span=1, span_type=digit, span_len, digit_len, span_value_norm, count=1, first_pos=min, run_len, turn_mask=union, pos/fact/rel=any(member)`；标签 `fact/pos` 由成员聚合（**TRAIN 用 labels；EVAL 用节点特征/无 gold**）。`33岁` merge：`岁` 作为 unit 纳入 span（或单独 unit 节点但 bundle 表达 “33岁”）。
2. **人名/实体 span**：训练期用 **train gold/aliases 边界**训练极简 char-level 边界器（BIO/logistic 特征：char、位置、前字“叫/是/叫…”，出现次数、与 train alias 词典匹配；词典仅 train；eval 不读 eval gold；训练集外 alias OOV 用规则：`叫/是/名为` 后连续 2–4 content chars；或 content-run 2–4 + 人名用字表/姓表）。eval 时输出候选 span → 新节点 `is_span=1, span_type=name/entity, span_len, span_charN`；embedding = mean(成员) + span-type/position 嵌入。目标：ev_name_05 “许清和”（补 “和”）、ev_pref_02 “耶加雪菲”（补 “耶加”）、probe_00 “江慕陈”（补 “慕”）、probe_10 “招弟”。
3. **occurrence 节点**：对 `count≥2` 的 token 建 `(token,occ_idx,first_pos)` 节点（或 `(token,count)` 复合节点），embedding = token E + occurrence/position 嵌入；让 bundle 表达重复/顺序；slot K=8→**12–16**，slot 输入加 `span/count/position` 投影；保留原 token-type 节点（hybrid）。
4. **topic 关键词**：topic 单 token 节点已存在（probe_18 朋友、25 工作等），问题在 top8 未选中/被噪声压；**节点方案 + occurrence/position + span 特征 + 训练 synth v2（topic 单次出现、同结构不交词）**；推理时 **union top8 不变**，但头 score/节点特征让 topic 词进 top8；必要时 P4b-B 的 fact-first 渲染用 `F2a`/`F1d` 的 **fact 概率**（见 §2）。
5. **场/训练**：新节点列表 + 扩展 embedding（mean+pos 嵌入）；P2 旧场（hist 10×3.0、cue 8×3.0）或 P3 场（22 维）对照；保留 F1d **cue-bilinear r=32 + anchor + pair/wrong + cov/rel**；训练：p2_train 3600 + synth v2 329（可再扩 age/topic 至 ~600，硬负例 23→29/同后缀异 topic；不重复 eval）；GPU threads=2，~2–3min/版（目标 ≤3.5M 参数；**不盲扩 5–10M**）。
6. **验收（替换门槛）**：dev 内容优先 < F1d **.9532**；eval D_shuf probes eff **≥ +.089**、synth **≥ +.529**、fact_long 不退化（≥.70）；probes top8 fact >.45、fact_cov >.066、complete >.09、raw hi >.80/mid ≤.10；synth top8 ≥.975、complete ≥.65；raw ECE/Brier 不劣于 F1d 量级（probes ≤.07/.11；synth ≤.09/.10）。过 → 新头候选 + 单 Qwen direct（assert/canonical，probes+synth，~3–4min）；不过 → 保 F1d + 记录负结果（P4B_REPORT）。

## 2. P4b-B：clean/fact-first 渲染 + 候选重排名（CPU/单 Qwen 小步；目标修 A 的 7 个 has-fact-refused + C）
- **问题**：A 组 7 题 recall 已有 fact，但 (i) fact 埋在长碎片中（`结婚可是我28岁了`、`上海是一名大学生面临`、`男朋友不确定工作家里`）；(ii) assert 下模型仍拒答（09/14/20/26/31/32）；(iii) guard 拒 union（30 “焦虑” 其它题）。
- **方案**：
  1. **fact-first bundle**：从 own union bundle 抽 **canonical fact 候选**（不读 gold）：数字 span（digit_value → `26岁`/`31岁`…）；人名/实体 span（连续 content run 2–4，去停用词；或 train 边界器）；topic 候选（单 token content 词中高 bm / F2a 与 F1d 都高 / 与 current 问题最相关的 1–2 个；可加 current 与 recall token 的字符/词重叠）；渲染 `【记忆要点】26岁；…【上下文】…`（fact-first ≤3 条 + 其余 6–8 条），去掉 `岁父母离婚` 这类拼接碎片/过长 run（截断到 8–10 字）。
  2. **候选重排名**：对 plain / union-canonical / F2a / union-top12 / F2a-canonical 等候选按 (a) guard pass、(b) bundle fact 命中（canonical fact 出现在输出）、(c) 输出长度/非残片（≥8 字或 age 命中）、(d) 非其它题事实、(e) 与正例格式相似度（“记得，今年 X 岁。”优先于 “不知道。”）打分；避免 top12 噪声候选。
  3. **条件 assert + guard 调整**：当 bundle 有 canonical fact（尤其 age/name）→ assert 强格式（“直接回答，不要说我记不住”）；topic 类 → plain 或轻 assert；guard `other_fact_conflict` 若输出**含 own fact**则放宽其它题词（修 probe_30 “焦虑” 误拒）；`partial_name` 若输出是 recall run 的前缀且更短 → 标记/选更长候选（ev_name_05 “许清” vs “许清和”）。
  4. **验收**：A 组 7 题至少 4 题 adopted（09/14/20/26/30/31/32）；probes alias ≥ **.60**、complete ≥ **.40**、refusal ≤ **.35**、age_correct ≥ **.92**（05/09）；synth 保持 ≥.9375；own wrong_fact ≤.05；guard 误杀 0；F_shuf wrong_fact 0；每步单 Qwen（只 probes 35，~35s/条件）+ CPU 重组合，不抢 slow。

## 3. P4b-C：guard 强化（规则；不训练）
- `age`：canonical 数字渲染已把 4 个错年龄改正（03/08/11/13）；guard 校验输出年龄 ∈ own `digit_value` ages；新增 **年龄纠错**：若输出年龄 ∉ allowed 但 allowed 唯一且候选中有含 allowed 年龄的 → 选该候选（非仅弃答）。
- `name/entity`：partial-name guard（输出含 own recall 名字 run 的前缀且存在含完整 run 的候选 → 选完整）；name 问句无 own 名字时接受 safe 拒答，不接受残片（probe_10 “我叫。”→ safe）。
- `bundle-internal distractor`：topic 问句若输出主题词 ∉ own recall 主题候选（如 probe_17 “全球旅行”）→ 拒；优先候选含 own recall 的 topic 关键词（若可确定）。
- `F_shuf`：保持 own bundle guard；F_shuf hybrid wrong_fact 目标 0；报告拦截率/误杀。
- 评估：guard precision/recall/误杀（own correct 0 误杀）、F_shuf 拦截、fallback 率/来源。

## 4. 选型/交付/时间
- **召回头**：先做 P4b-A（真 span/occurrence）；dev 选型 + eval 对照 F1d；过门槛才替换/进 direct；不过保 F1d + 负结果。**direct**：P4b-B/C 的 hybrid-canonical-v2（probes-only 小步快验；成功后 synth 复核）；记 `hybrid-canonical-v2`（或如未过保 hybrid-canonical）；仍实验档、非产品、非全过、人评 PENDING。
- **产出**：`P4B_REPORT.md`、`P4B_PLAN.md`（本文件）、`results/p4b_*.json`、`checkpoints/p2_recall_head_p4b_*`（若训练）、`P2_DIRECT.md`/`P4_PLAN.md`/`STATUS.md`/`README.md`/`MANIFEST.json`。
- **ETA（下一窗口 ~25–35min）**：P4b-A 数据/特征 10–15min CPU（单线程）→ GPU 2 版 ×~2–3min → eval 20s；P4b-B/C 2–4 个 probes-only Qwen 条件（各 ~35s，单 Qwen，slow 空窗时）+ 离线重组合；若 P4b-A 不过 → 交 `P4B_REPORT` 负结果 + P4b-B/C 结果 + 计划。不扩 Qwen/不训 Qwen/不读 test/不改 product；不扩参数（2.32M 未欠拟合；真节点若致欠拟合才按 P4_PLAN §7.3 升 5–10M）。
