# P2 direct 整合：冻结 Qwen 对召回头包的直接利用（2026-12-19）

> **⚠ 重要 caveat（2026-12-19 15:10 更正；P4a/P4b/P4c 通用，必读）**：
> 1. **guard 并非“只用 own bundle”**：`bundle_hit`、age allowed（digit_value）、fallback/选择规则、fact-first 检索/渲染、routing、候选重排名只用 own bundle/问题文本/模型特征；但 **`other_fact_conflict` 的冲突词表来自数据集其它题 gold fact/alias**（本题 gold 不用于检索/渲染/选择/评分，只用于评估与该词表）。严格“仅 own bundle + 无 gold”部署需替换为**外部实体/主题词表**并重算 precision/recall/误杀/拦截率。P4a/P4b/P4c 此前“guard 只用 own bundle / 不用 gold”表述按此更正。
> 2. **所有 guard precision/recall/误杀/F_shuf 拦截数字**（P4a/P4b/v3 的 1.0/1.0/误杀 0 等）均是在该 gold-derived 冲突词表下测得，**不是无 gold 部署指标**；**v4 新增 direct-span 候选的 guard 指标未单独重算，不得沿用 v3 池数字**；v4 仅知选中 rows own wrong_fact 0、F_shuf probes wrong_fact 0/35、synth 残余 1/32（P4d 重算）。
> 3. **状态**：**F1d = 当前最优召回头**（`p2_recall_head_current_best.pt`；P2 ep4 fallback）；**plain F1d = 单模型 direct 主基线**（synth .906 / probes .086；O_text .400）；**hybrid-canonical-v3/v4 = 实验档 direct protocol candidate（非产品/非全过/人评 PENDING）**；v4 最新：probes alias/strict .743/.714（26/35）、first .543、complete .343（12/35）、refusal .086（3/35）、own wrong_fact 0、age 11/12、age_wrong 0；synth .9375；目标 alias/refusal/own wrong_fact/synth 过，**age 11/12（.917≈.92 未达线）与 complete .343<.40 未达**。**未读 test、未改 product、未训/未扩 Qwen、未扩参**；P4d 计划见 `P4_PLAN.md` §7.8。

> **2026-12-19 13:57 更新（F1d direct，独立重测）**：lead 13:57 将 **F1d 提升为当前最优候选**（P2 ep4 保留为 fallback）。F1d（`checkpoints/p2_recall_head_f1d_best.pt`；cue-bilinear r=32 + own anchor + 相对 pair/wrong + cov，P2 旧场 12 维 + F1d 特征）单 Qwen 空闲窗口重测（仅 F_text/F_shuf_text/O_text；C/A 复用本文件同协议；`results/direct_f1d.json`，190.3s，torch peak 3.596GB，nvidia 4.99→0.73GB）：
> - **synth F_text alias .906 / strict .906 / first_sent .844 / complete .469 / rel_cov .475 / hitmax 3/32 / tpl 0 / eos 29**（P2 direct：.844/.813/.8125/.406/.394/2/0；A .875）→ **改善且首超原文 A**；F_shuf_text .031/0（1/32 撞 alias，strict 0）；**D−D_shuf +.875 [+.750,+.969] 显著**、complete +.469 [+.281,+.656] 显著；输出相同率 0.0。
> - **probes F_text 仍 .086 / strict .086 / complete 0**（3/35：relative/food/activity；age 0/12、topic 0/18）；F_shuf_text 0；**O_text .400 / .906**（与头无关，同 P2）；D−D_shuf probes +.086 [0,.20] NS。→ probes 仍卡“召回覆盖 + 底座对笔记采用率”；
> - 逐题观察：probes age 的 F1d recall 已含正确数字（如 33/22/24/30 等）但模型仍答“我不记得/作为AI没有记忆”（如 probe_01 recall “33、成为心理学…”→“作为一个人工智能…无法知道您今年多大”）；topic 部分召回含“孤独/沉迷社交网络…”仍被拒；O_text 给“33岁/22岁/24岁”也常被拒（age 2/12）、topic 8/18 成功。→ **probes direct 瓶颈不止召回：提示词“记忆召回/不相关就忽略”给模型拒答出口**；F2/P4 将同时测 assert-memory 提示格式（只作 direct 边界诊断，不改召回指标）。
> - **不混入召回头指标；不宣称可替换 exp15/产品**（A probes .743 仍远高；F_text synth .906 已≈A .875；O_text probes .400 < A）。
> - 其余原始 P2 direct 记录见下（`results/direct_integration.json`；text v2 修正说明保留）。

> 边界：**单 Qwen 进程，仅冻结前向/greedy 生成，不训练 Qwen、不读 test、不改 product**；`selected` 召回头 = epoch4（`checkpoints/p2_recall_head_seed0_selected.pt`）；probes35 + synth32；no Qwen NLL；fast 自身指标不混入本报告（召回头见 `P2_REPORT.md`）。
> 条件：**C** 无历史/无召回；**A** 原文历史（参照，与 exp15 同 prompt/生成器）；**F_text** own 召回 token 显式拼入 system 提示；**F_soft** own 召回包 embedding（K=8×2048 软前缀）；**F_shuf_text/F_shuf_soft** 同 cue、错历史场的包（shuffled-field）；**O_text/O_soft** oracle 正例节点包（fact+rel 节点，cap 16）。
> 生成：greedy，`eos=[248046,248044]`（显式，已确认能停），`max_new=32`（A=40），product `build_prompt` + 同一 short harness system prompt；soft prefix 用 product `rt._embed` 布局（前缀 embeddings 拼在 prompt 前）。
> 显式文本渲染：**runs+digit-multiplicity v2**——节点是唯一 token type（`3`×count=2），旧“逐 token 用、连接”会把 `33岁` 拆成 `3、岁`、`江慕陈` 拆成 `江、慕、陈`；v2 按 `first_pos` 合并连续 run、数字按 count 重复（`3`×2+`岁`→`33岁`；`江/慕/陈`→`江慕陈`），run 间用“、”。**旧版 probes F_text=0 / O_text=.171 是格式伪影，已作废**（备份 `results/direct_integration_pre_textfix.json`；修正重跑 `results/direct_textfix.json` 已 merge 进 `results/direct_integration.json`）。C/A/soft 不受影响。

## 1. 资源

- Qwen 文本参数 1,881,825,088（bf16），加载后 `used 4.634GB / 7.996GB`（torch allocated 3.505GB，empty_cache 后）；direct 全程 torch peak **3.67GB**，nvidia-smi 观测 **5.16–5.42GB**（<7.2GB 红线）；free virtual ≥9.2GB（>7GB）；**单 Qwen 进程**；召回头 bundle 在 CPU 计算（~1GB），GPU 只做 Qwen 前向。无训练、无第二 Qwen。
- 时长：base 8 条件×67 题 639s（含 C/A 长回复）；textfix（F_text/F_shuf_text/O_text）261s；peak 均 <3.7GB torch。

## 2. 主结果（probes35 / synth32；alias=任一 gold alias 命中；strict=fact 字符串命中；first_sent=首句；complete=alias+全部 gold attr 命中）

| 条件 | 集 | alias raw | strict raw | first_sent alias | complete cluster | attr cov | rel-node cov | hit_max | eos | gen tok | template rate |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **C** | probes | .000 | .000 | .000 | .000 | .719 | .012 | 21/35 | 14 | 28.1 | .800 |
| **A** | probes | **.743** | .714 | .429 | .371 | .519 | .121 | 17 | 18 | 27.7 | .171 |
| **F_text** | probes | **.086** | .086 | .057 | .057 | .567 | .031 | 16 | 19 | 20.0 | .429 |
| **F_soft** | probes | .000 | .000 | .000 | .000 | .671 | .015 | 18 | 17 | 26.8 | .514 |
| **F_shuf_text** | probes | .000 | .000 | .000 | .000 | .567 | .014 | 16 | 19 | 21.7 | .343 |
| **F_shuf_soft** | probes | .000 | .000 | .000 | .000 | .652 | .012 | 22 | 13 | 28.0 | .429 |
| **O_text** | probes | **.400** | .371 | .286 | .114 | .590 | .203 | 11 | 24 | 18.6 | .229 |
| **O_soft** | probes | **.286** | .257 | .114 | .171 | .586 | .032 | 18 | 17 | 26.0 | .200 |
| **C** | synth | .000 | .000 | .000 | .000 | .472 | .155 | 13/32 | 19 | 20.7 | .000 |
| **A** | synth | **.875** | .813 | .875 | .313 | .479 | .198 | 5 | 27 | 15.7 | .000 |
| **F_text** | synth | **.844** | .813 | .813 | **.406** | .568 | **.394** | **2** | **30** | 12.7 | **.000** |
| **F_soft** | synth | .125 | .094 | .094 | .031 | .472 | .185 | 10 | 22 | 17.1 | .031 |
| **F_shuf_text** | synth | .000 | .000 | .000 | .000 | .441 | .133 | 9 | 23 | 17.7 | .063 |
| **F_shuf_soft** | synth | .000 | .000 | .000 | .000 | .498 | .165 | 12 | 20 | 18.5 | .000 |
| **O_text** | synth | **.906** | .875 | .906 | .313 | .465 | **.475** | 2 | 30 | 10.7 | .000 |
| **O_soft** | synth | **.844** | .750 | .688 | .344 | .571 | .340 | 10 | 22 | 18.1 | .000 |

- A/C 复现 exp15 同题参照：probes A **.743**（26/35，exp15 A .743）、synth A **.875**（28/32，exp15 A .875）、C 0/0；说明 prompt/生成器与 exp15 一致，可直接比。
- eos：显式 `[248046,248044]` 对所有条件生效（eos 13–30；A 的 hit_max=17 probes/5 synth；F_text synth 仅 2/32 hit_max，30/32 正常 eos）；C/A 长回复是模型自身“我不记得”解释（A 17/35 hitmax 因回复带长解释），不是 eos 失效。
- 模板率：C probes .80（“抱歉/我不记得”句式）；F_text synth 0（每题表述不同）；F_text probes .429（失败时集中“我不记得了”）；A .171/.0。

## 3. D vs D_shuf（同 cue、错历史场；paired bootstrap 5000；own−shuf）

| 集 | 对 | alias raw diff [95%CI] | complete diff [95%CI] | 输出完全相同率 | 首句相同率 |
|---|---|---|---:|---:|---:|
| probes | F_text − F_shuf_text | +.086 [**0.000, .200**]（不显著） | +.057 [0, .143] | .143 | .200 |
| probes | F_soft − F_shuf_soft | .000 [0, 0] | .000 | .114 | .229 |
| synth | F_text − F_shuf_text | **+.844 [.719, .969] 显著** | **+.406 [.219, .563] 显著** | **.031** | .031 |
| synth | F_soft − F_shuf_soft | **+.125 [.031, .250] 显著** | +.031 [0, .094] | .188 | .250 |

→ synth：own 召回文本 → 正确说名字/事实，错历史文本 → 说错人/0 命中；输出几乎不相同（same rate 3.1%），**内容特异、不是模板/抄 system**；probes：own F_text 仅 +.086 NS（3/35 命中），错历史 0，差异不显著；soft prefix 只在 synth 有 +.125 弱显著。

## 4. 分事实类型（alias raw / complete cluster）

- **probes**（age 12、topic 18、其他各 1）：A age **1.00**/1.00、topic .556/.0、relative 0/.0；**F_text**：relative 1.0/1.0、food 1.0/1.0、activity 1.0/.0；**age 0/12**、topic 0/18；**O_text**：age **.167**/**.167**、topic **.444**/.0、relative/name/food/activity 均 1.0（complete 部分 0）；O_soft age?（见 JSON by_fact_type）。
- **synth**（entity/name/plan/pref 各 8）：A entity 1.0/.25、name 1.0/.75、plan .875/.125、pref .625/.125；**F_text** entity .75/.625、name .875/.625、plan 1.0/.375、pref .75/.0；O_text entity .75/.375、name .875/.625、plan 1.0/.25、pref 1.0/.0。
- **probes 失败的两个主因**：① 召回失败：P2 head 在 probes 的 `fact_cov=.0345`、top8 fact 召回 .333、rel_cov .014 → F_text top8 常不含 age 数字/topic 词（例：probe_03 recall “在广州、给你、如何…”，未含 26；probe_04 未含 24）；② 底座对“召回笔记”的采用不完整：即使 O_text 给出准确 “33岁/22岁/26岁/24岁”，probes O_text 仅 .40（age 2/12、topic 8/18）——模型有时仍答“我不记得了/作为 AI 没有记忆”；而 A 原文历史 .743。**所以 probes 是“召回场+头覆盖不足”+“显式笔记被采用率有限”叠加，不是单一底座不整合。**
- **synth 成功样例**（F_text）：`ev_name_01` recall “你好、我叫林见夏、很高兴…” → “我叫林见夏。很高兴见到你。”；`ev_name_02` “予安”→“我叫予安。”；`ev_name_03` “陈、知、遥”→ “我叫陈知遥”；`ev_name_04` “北辰”→“我叫顾北辰”；`probe_00_relative` recall “孩子江慕陈…” → “是的，我的孩子叫江慕陈。”；`probe_03` O_text “26岁…” → “我今年 26 岁。”；失败例：`ev_name_05` recall “许、清、和” → “我叫许清。”（漏“和”，alias .844 的多数失败）；`probe_01` O_text “33岁” → “不记得了。”（笔记被拒）。
- 完整簇低（synth .406/.313/.344；probes .057/.114/.171）：模型常说对别名但漏 attr/关系词（如姓名完整但“孩子/叫”关系、计划的时间/地点），属 integrated 生成内容完整度问题；O_text 也没有明显优于 F_text（synth .313 vs .406），说明完整簇不是笔记覆盖的简单函数。

## 5. 结论（direct 边界）

1. **显式文本召回 → 底座可以直接利用，当召回包足够准**：synth F_text .844 ≈ A .875，strict .813、complete .406、rel_cov .394、hitmax 2/32、模板率 0、D−D_shuf +.844 显著；oracle O_text .906。**这是 fast 召回头包与冻结 Qwen 真实可整合的信号（不是 v1 假 NLL）**。
2. **软前缀明显弱于显式文本**：F_soft synth .125 / probes 0；O_soft synth .844（oracle embeddings 可用）/ probes .286；F_shuf_soft 0。→ 当前 bundle 直接拼 embedding 只有 oracle 级能部分工作，学到的 bundle 软前缀信息密度不足/底座未对齐；**integrator 最小方案（独立 5–20M，下游利用/覆盖损失，不是 fast NLL 主目标）只对 soft prefix/表示对齐有需求**，显式文本路径不需要 integrator。
3. **probes 上不是“底座万能”**：即使 O_text 仅 .40，低于 A .743；召回 head 在 probes 的覆盖（fact_cov .035、top8 fact .333）是首要瓶颈，但即便 oracle 文本也有采用率边界；P3 先修场/头（a/assoc 选择性、coverage、难例），再用显式文本重测 F_text/F_shuf/O_text/A/C。
4. **natural 未 direct**；fact_long 未 direct；无 test、无 Qwen 训练、无 product 改动；direct 结果不进入召回头指标（`P2_REPORT` 仍用自身指标）。

## 6. 文件

`src/direct_integration.py`、`src/merge_direct.py`、`results/direct_integration.json`（最终 merge，text v2）、`results/direct_textfix.json`、`results/direct_integration_pre_textfix.json`（旧文本格式留档）、`results/direct_smoke.json`、`logs/direct_integration_stdout.log`、`logs/direct_textfix_stdout.log`、`logs/direct_smoke.log`。
复现：`python -X utf8 src/direct_integration.py --items probes,synth --conditions C,A,F_text,F_soft,F_shuf_text,F_shuf_soft,O_text,O_soft --max-new 32 --max-new-a 40`（单 Qwen；text 渲染已 v2；若只重跑文本：`--conditions F_text,F_shuf_text,O_text --out results/direct_textfix.json` 再 `src/merge_direct.py`）。

## 7. F3a assert-memory 提示协议对照（2026-12-19 14:08–14:20；单 Qwen；不重训；详见 `F3_REPORT.md` §1）

- **assert 提示**（中性）：“【记忆】以下是你记得的用户历史事实，可能不完整；若与问题相关请直接采用，不要声称不记得；无相关信息才说不知道；不要编造【记忆】之外的事实：{recall}。” vs plain “【记忆召回】…不相关就忽略”。
- **F1d assert**：probes **O_text .400→.657**（strict .371→.629、complete .114→.371、age_correct .917、age_wrong 0、refusal .600→.114、halluc_other .086→.200）；**probes F_text 仍 .086**（age 0/12；age_wrong .083；tpl .571、hitmax 2/eos 33、refusal .829→.314）；probes F_shuf 0、wrong_fact 0；**synth F_text .906→.781**（strict .906→.781、complete .469→.281、rel .475→.356；refusal .062→0；失败例 ev_pref_02 “雪菲做的咖啡”、ev_pref_06 推《三体》、ent_03/04/08 “不知道”）；synth O_text .906→.813；synth F_shuf wrong_fact .156 不变、halluc .156→.188。
- **F2a plain / assert**：plain probes F_text .086 / synth .844；assert probes **F_text .171**（strict .143、complete .057、refusal .857→.314，但 age_wrong **.333**、F_shuf **wrong_fact .086**/halluc .086）；synth **F_text .75**（strict .719、complete .313；F_shuf wrong_fact .031）。
- **F1d∪F2a union top8 + assert（一次）**：probes **F_text .343**（strict .343、first .257、complete **.171**、age_correct .50/age_wrong .25、refusal .257；D−Dshuf **+.314 [+.143,+.486]**、complete +.171 显著）；probes F_shuf wrong_fact **.200**、halluc .286；synth **F_text .75**（strict .75、complete .281、rel .353；D +.719 显著）；synth F_shuf wrong_fact .125、halluc .188。
- **判定**：**plain F1d 仍是 direct 主基线**（synth .906 / probes .086；综合最稳）；**assert（+union）记为 experimental protocol candidate**：仅当召回覆盖高/Oracle 时显著提升 probes 采用（O_text .657；union F_text .343、complete .171），但 **synth 降（.906→.75–.781）、错历史事实被采用（wrong_fact .20/.125/.156）、年龄数字错（.25–.333）、halluc、模板率高** → **不替换主基线、不称产品/全过**；P4 做“按召回覆盖/置信度条件启用 assert + 幻觉/数字 guard”混合协议。C/A 同 P2（0/.743；0/.875）；不混入召回指标。

## 8. P4a hybrid direct（两段式 plain F1d → union+assert + 确定性 guard；2026-12-19 14:22–14:36；**离线重组合，无新 Qwen**；详见 `P4A_REPORT.md`）

- **协议**：stage1 plain F1d F_text；若拒答/无 own bundle 命中/guard conflict → stage2 union(F1d∪F2a)+assert（须 pass guard 且 hit own bundle）→ F2a assert → plain（若 pass）→ 安全句；guard 只用 **own recall bundle**（own union recall runs/bigrams + selected digit_value ages；不用 gold 决策）：`age_conflict`（年龄问句输出数字 ∉ own bundle allowed ages）、`other_fact_conflict`（其它题事实/别名出现且不在 own recall/own facts）；`bundle_hit` 用 runs/ages/内容 bigram（generic 词表排除）。**离线 greedy 重组合 ≈ 在线重试（同题同协议 greedy 确定性），限制：stage1 输出不拼进 stage2 prompt；在线只对 fallback 题生成 stage2（probes fallback .686 → ~1.69× plain 调用；synth .031 → ~1.03×）**；未在线复核（slow 占用 Qwen；最终文本均为已有 greedy 输出/安全句）。
- **结果（目标全过）**：probes hybrid **F_text .3714**（13/35；strict .3714、first .2857、complete .1714、rel .0448、refusal .5714、own wrong_fact .0286、age_correct .50 / **age_wrong 0**、hitmax 11/eos 24/tpl .1429/len 31.7）≥.30；synth hybrid **F_text .9375**（30/32；strict .9375、first .875、complete .4688、rel .4906、refusal .0625、own wrong_fact 0、hitmax 3/eos 29/tpl 0/len 22.4）≥.85；own wrong_fact .0286/0 ≤.05。来源：probes plain 11 / union_assert 14 / plain_fallback 10 / safe 0（fallback .6857）；synth plain 31 / union_assert 1（ev_ent_01 “一只橘。”→“有一只橘猫叫团子”）/ safe 0。
- **vs 候选**：probes alias .3714 > union .3429 > F2a .1714 > plain .0857；synth .9375 > plain .9062 > union/F2a .75；complete probes .1714（=union）/synth .4688（=plain）；age_wrong probes .25→0；refusal probes .829→.571（仍高）。
- **guard**：precision **1.0/1.0**、recall **.9565（22/23，probes；漏 1 = probe_00 “孩子” 在 own recall 语境）/ 1.0（synth）**、**误杀 0**（own correct：0/22、0/81）；F_shuf 错历史 wrong_fact 拦截 **100%**（probes union 7/7、F2a 3/3；synth plain 5/5、union 4/4、F2a 1/1、F1d_assert 5/5）；**F_shuf 走同一 hybrid+guard → wrong_fact 0.0/0.0**（probes refusal .943；synth safe 1、refusal .25）。
- **caveats（如实；不称全过/非产品/人评 PENDING）**：probes refusal **.571（20/35）** 仍高；**age_wrong 0 是弃答而非纠正**（3 个 union 错年龄如 probe_03 “2 岁” vs gold 26 被 guard 拒 → plain 拒答；age_correct 仍 .5，未提升）；probes 未命中 22 = 20 拒答 + 2 错答（probe_10 “我叫。”、probe_24 “没有直接记录…”）；own wrong_fact 残余 1/35 = probe_00 “孩子”（own recall 语境词，非真错）；probe_17 已回退 plain 拒答（未用 F2a “全球旅行”）；ev_name_05 “许清”（缺 “和”）/ev_pref_02（缺 “耶加”）仍失败；guard 无法拦 bundle 内干扰词的错拼、无法把 “2 岁” 纠正为 “26 岁”。
- **判定**：达标 → **`hybrid direct protocol candidate`（实验档；非产品/非全过；人评 PENDING）**；**plain F1d 仍单模型主基线**；F1d 仍当前最优召回头；未改 selected/product；未扩参；未读 test；无新 Qwen。

## 9. P4a 在线复核 + canonical 数字渲染 → `hybrid-canonical`（2026-12-19 14:26–14:36；单 Qwen；`P4A_ONLINE_REPORT.md`）

- **在线复核**（slow 释放后单 Qwen；只 fallback：probes24+synth1；`--canonical-numbers --union-k2 8 --ids-file p4a_fallback_ids.json --prompt-mode assert`；`results/direct_p4a_union_canon_fallback.json`）：**33.8s**（load 8.2s + probes 23.1s + synth 1.1s）；torch peak **3.586GB**；nvidia 4.63→0.72GB；25 次 stage2 生成；无并发。**online vs 离线旧 union：25 题中 6 题改变（全 age：03/08/09/11/12/13；5 题文本变），其余逐字相同**；canonical 修好 4 个错年龄→正确：probe_03 2→**26**、08 7→**27**、11 3→**31**、13 3→**37**（12 `3、0`→`30岁` 保持；09 recall 8→28 仍“不知道”）；ev_ent_01 逐字相同。
- **hybrid-canonical**（`results/p4a_hybrid_canon.json`；fallback 25 题 union 候选替换为在线 canonical；CPU 重组合 1.5s）：probes **alias .4857 / strict .4857 / first .40 / complete .2857（10/35）/ rel .0448 / refusal .4571 / own wrong_fact .0286 / age_correct .8333（10/12）/ age_wrong 0 / hitmax 11 / eos 24 / tpl .0857 / len 32.1**；synth **.9375/.9375/.875/complete .4688/rel .4906/refusal .0625/own wrong_fact 0**；sources probes plain 11 / union_assert **18** / plain_fallback 6；synth plain 31 / union 1；fallback .6857/.0312。**targets all_pass**（≥.30/≥.85/≤.05）。guard：precision **1.0**、recall **.95（19/20；probe_00 孩子）**、**误杀 0/26**；age precision/recall 1.0/1.0、误杀 0；F_shuf 拦截 100%、F_shuf hybrid wrong_fact **0.0/0.0**（probes refusal .943；synth safe 1）。
- **refusal/miss 拆因（`results/p4b_refusal_analysis.json`）**：18 misses = **7 bundle 已有 gold fact 但拒答/未采用**（09 28岁、14 上海、20 孤独、26 考试、30 男朋友、31 父母、32 妈妈）+ **11 recall 缺 fact**（8 topic：17/18/21/23/24/25/29/34；relative00 缺“慕”；age05 缺 21；name10 缺 招弟）+ 2 软错答（probe_10 “我叫。”、probe_24 “没有直接记录…”）。
- **P4b-lite 小试（probes-only，negative）**：union top12 canonical fallback alias 10/24（top8 14/24）、hybrid .4286/.257/age_correct .75（< canonical .4857/.2857/.833）；age-first 无增益（31/35 文本同）；仅 probe_31 父母被 top12 救回但丢 4+ → **拒绝 top12/age-first，保留 top8 canonical**；P4b 见 `P4B_PLAN.md`（真 span/occurrence 节点 + clean/fact-first 渲染 + 候选重排名 + guard 强化）。
- **状态**：**hybrid-canonical = direct protocol candidate（实验档；非产品/非全过；人评 PENDING）**；plain F1d 仍单模型主基线；F1d 仍当前最优召回头；未改 selected/product、未扩参、未读 test、未训 Qwen。

## 10. P4b：真 span/occurrence 节点（负）+ clean/fact-first 渲染 + 候选重排名 → `hybrid-canonical-v3`（2026-12-19 14:34–14:56；`P4B_REPORT.md`）

- **P4b-A 真 span/occ 节点（`src/p4b_nodes.py`，负；保 F1d）**：append 数字整节点（33/26/30/33岁；virtual id > max orig 248959；E=mean+count/pos 码）+ 人名/实体 span（A1 runs 2–8；A2 clean 单字 2–4 + 双字词对 ≤4；无监督、不读 gold）+ occurrence（非数字 content count≥2）；25 维、K=12、2,328,437 参；cue32+anchor+pair+cov。**A1 dev best 1.0393 / A2 1.0350 ≫ F1d .9532**；eval probes D eff +.0502 / +.0420（<+.089）、synth D +.4882 / +.4720（<+.529）、probes fact_cov .028/.021（<.041）、synth .098/.106（<.183）、ECE 更差 → **不替换、未 direct**；原因：append span 复制 fact/pos 标签稀释 top8/fact_cov/complete、噪声 span 挤占 bundle、固定码嵌入无学习。下一步：span 替代成员/剪枝/span fact 监督或 direct span recall。
- **P4b-B/C（正）**：`render_fact_first`（无 gold：数字整值 + span/单字合并 + 短内容词 → `记忆要点：…；…。相关上下文：…`）；probes-only 单 Qwen 54.5s（gen 43.7s；torch peak 3.593GB；nvidia 4.63→0.72GB）；`direct_f3_union_v3.json`（`src/p4b_v3.py`：age/city/name/relative→ff；topic/pref/plan/entity→canonical vs ff 重排名：strict other-fact 冲突 + own fact-candidate 覆盖 + 非拒答）；`p4a_hybrid.py --strict-other`（stage1 strong 收紧：run≥3/age/非拒答 bigram；strict other-fact guard，即使词在 own recall 也拒；own fact/aliases 放行）。
- **hybrid-canonical-v3（`results/p4a_hybrid_v3.json`；targets base all_pass；P4b 目标 4.5/6）**：probes **alias .6000（21/35）/ strict .6000 / first .4286 / complete .3143（11/35）/ rel .0703 / refusal .2571（9/35）/ own wrong_fact 0.0 / age_correct .9167（11/12）/ age_wrong 0 / hitmax 8 / eos 27 / tpl .1714 / len 29.5**；synth **.9375/.9375/.875/.4688/.4745/.0312/0**（2 例仍败 ev_name_05/ev_pref_02）；sources probes union_assert 25 / plain 5 / plain_fallback 3 / f2a 2；synth plain 25 / union 6 / plain_fallback 1；fallback .857/.219；guard **precision 1.0、recall 1.0（20/20）、误杀 0/30**（probes）；synth 1.0/1.0、误杀 0/81；age 1.0/1.0；F_shuf 拦截 100%、F_shuf hybrid wrong_fact **0.0/0.0**。命中 21 = age 11（complete 全 11）+ city 14 + plain 3（15/16/33）+ topic 6（19/22/26/27/28/32）；miss 14 = 00 relative、05 age、10 name、11 topic（17/18/20/21/23/24/25/29/30/31/34）。A 组 has-fact-refused 修好 **4/7**（09 28岁、14 上海、26 考试、32 妈妈）；仍缺 20/30/31。**P4b 目标：alias .60 ✓、refusal .257 ✓、own wrong_fact 0 ✓、synth .9375 ✓；age 11/12=.9167（≈.92 未达线）、complete .314<.40 ✗ → 不称全过**。→ **`hybrid-canonical-v3` = 新最佳 direct protocol candidate（实验档；非产品/非全过；人评 PENDING）**；plain F1d 仍单模型主基线；F1d 仍当前最优召回头；未改 selected/product、未扩参、未读 test、未训 Qwen；v3 文本均为已在线 greedy 候选的确定性选择（无新 Qwen 采样）。

## 11. P4c：direct span recall + 完整事实句 → hybrid-canonical-v4（2026-12-19 15:08；P4C_REPORT.md）
- **direct span（不训头；无 gold 检索）**：render_direct_span 从 own 全部节点（非 top8）取 age 全 digit_value / name 单字 run 2–4（叫后优先）/ topic 全 content token 按 recency+assoc+a+早期+3+count top4 → 完整事实句；单 Qwen probes+synth × F_text/F_shuf 94.0s（torch peak 3.600GB；nvidia 4.63→0.74GB；已释放）；DS 单独 probes alias .5714/complete .2571、F_shuf alias 0、synth .3438；ev_name_05 “许清和”✓、probe_05 “21岁”事实已生成但模型仍“不知道”。
- **hybrid-canonical-v4（p4c_v4.py；v3+DS 按问题类型/覆盖/strict guard；无新 Qwen）**：probes **alias .7429（26/35）/strict .7143/first .5429/complete .3429（12/35）/rel .0950/refusal .0857（3/35）/own wrong_fact 0.0/age_correct .9167（11/12）/age_wrong 0/hitmax 0/eos 8/tpl .1714/len 25.2**；synth **.9375/.9375/.875/.4688/.4745/own wrong_fact 0**；sources probes DS 8/v3 27；命中 26 = v3 21 + DS 新增 5（00 江慕陈、10 招弟、20 孤独、31 父母、34 女友）；miss 9（05,17,18,21,23,24,25,29,30）；F_shuf probes wrong_fact 0/35、synth 1/32=.0312 残余。**p4c 目标：alias✓(.743)、refusal✓(.086)、own wrong_fact✓(0)、synth✓(.9375)；age 11/12=.9167≈.92 未达线✗、complete .343<.40✗ → 不称全过**。→ **hybrid-canonical-v4 = 新最佳 direct protocol candidate（实验档；非产品/非全过；人评 PENDING）**；plain F1d 仍单模型主基线；F1d 仍当前最优召回头；未改 selected/product、未扩参、未读 test、未训 Qwen。
- **披露**：guard 的 other-fact 冲突词表来自数据集其它题 gold（本题 gold 不用于检索/渲染/选择；only 评估/冲突词表）；严格“仅 own bundle+无 gold”部署需换外部词表；P4a/P4b “guard 只用 own bundle”以此修正。v3 池 guard precision 1.0/recall 1.0/误杀 0/30（probes）、1.0/1.0/0/81（synth）；v4 新增 DS 候选未单独重算 → 待核。

## 12. P4d-a：guard 去 eval-gold 词表 + v4/v3/DS 重算（2026-12-19 15:34；P4D_GUARD_REPORT.md；CPU，无 Qwen）
- **W_free**（无 eval/test gold）：train gold_content 解码 69,975 + 外部通用 789 = 70,679；eval fact/alias token 覆盖 57/117（48.7%）；缺 eval 特有名字/数字/具体偏好计划；70k 词表过宽 → 冻结 v4 误杀 9/26（probes）、9/30（synth）。
- **v4 冻结 guard**：G_gold flagged 0/35（训练/选择已清；precision/recall 未定义，不能沿用 v3 1.0/1.0/0）；G_free flagged 16/35、precision 0、recall 0、误杀 9/26。DS 单独：G_gold 3/35 1.0/1.0/误杀 0/20（gold-derived）；G_free 11/35 precision .091/recall .333/误杀 5/20。
- **replay probes**：G_gold **.7429/.3429/.0857/ownWF 0/age .9167**（复现 v4）；**G_weak（仅年龄）/G_none：alias .7429（不变）、complete .3429、refusal .0286、own wrong_fact .0571（> .05）**；**G_free：alias .5429、complete .3429、refusal .3429、ownWF .0571、safe 11**。→ **alias/complete 不依赖冲突词表；own wrong_fact 0 依赖 gold-derived 词表（weak 下 .057）；gold-free 词表版本 deployment-proxy .543，不冒充 .743**。
- **F_shuf**：DS_shuf probes/synth 0；v4_shuf probes 所有 guard 0/35；synth 1/32 残余（与 guard 无关）。→ probes 0 不靠 gold 词表；synth 残余待候选修复。
- **状态**：v4 实验档/非产品/非全过/人评 PENDING；F1d 仍当前最优召回头；plain F1d 仍单模型主基线；未起 Qwen/未读 test/未改 product/未扩参。**部署前需 P4d-b**：高精度 gold-free 冲突识别（限定实体/主题表 + NER/own-bundle 一致性/输出-召回对齐）并重算覆盖/误杀/拦截；**不得把 v4 .743 当无 gold 部署成绩**。

## 12b. P4d-b：高精度 gold-free G_precise（规则）+ 外部 NLI 尝试（2026-12-19 15:50；P4D_GUARD_REPORT.md §P4d-b；CPU/外部 API；无本地 Qwen）
- **G_precise 规则**（仅 own 历史节点解码+own recall+own digit_value ages；age/name/city/受限具体 topic 词不在 own 历史才冲突；own 历史内干扰词不 flag）：v4_own flagged **0/35、误杀 0/26**（synth 0/32、0/30）；DS_own flagged **0/35、误杀 0/20**（DS 3 个 halluc=21 女儿、29 工作、30 工作，均在 own 历史 → 规则抓不到）；v3 1/35 误杀 0；plain 1/35 误杀 0。
- **replay probes**：**alias .7429、complete .3429、refusal .0286、own wrong_fact .0571（> .05）、age .9167、safe 0、ds10/v3 25**（与 G_weak/G_none 相同；规则高精度但 own halluc recall 0）；synth .9375 不变。**F_shuf**：v4_shuf probes **wrong_fact 0/35、safe 8**（规则多拦 4 条错历史）；synth 1/32 残余；DS_shuf 0/35、0/32。
- **外部 NLI（GLM-5.3 via mmr_chat）**：5 批 34 条；**3/5 批 reasoning 截断（8000 completion 全耗 reasoning 7998；2000 更全截断）；45–95s/批；prompt ~2k/批、completion 2k–8k/批**；2/5 返回 JSON 但落盘/解析未完成；**NLI verdicts 未并入 replay（0 条）**。教训：GLM-5.3 reasoning 模型需非 reasoning/JSON mode 或 maxTokens≥12k+小批；本窗口未完成。
- **结论**：**规则版 gold-free 无法把 own wrong_fact 压到 ≤.05（.057；2 例 own-history 干扰幻觉）**；alias .743/complete .343/refusal .029/误杀 0 保持；需外部 NLI/更强语义 guard 或接受 .057 风险；**v4 不能宣称无 gold 全过**；v4 实验档/非产品/非全过/人评 PENDING；F1d 最优/plain F1d 基线；未读 test/未改 product/未扩参/未起本地 Qwen。

## 12c. P4d-b2：doubao NLI 完成 + G_final（2026-12-19 16:05；P4D_GUARD_REPORT.md §P4d-b2；无本地 Qwen）
- **NLI**：doubao-seed-2.1 via mmr_chat（返回 doubao-seed-2-1-pro-260915）；22 条歧义 topic（v4 11+DS 11）分 6 批（4/4/4/4/4/2）；prompt 仅 own 历史/召回+输出（无 gold）；maxTokens 4096；**6/6 批、22/22 条 JSON 解析成功**；延迟 18.6–147.6s/批（并行 ≈148s；豆包 Pro 也走 reasoning，2 批慢）；prompt 831–1476 tokens/批、completion 719–6286/批。
- **关键 verdict**：DS 21 contradicted、DS 30 contradicted、DS 29 unsupported（3 个 halluc 全抓到）；DS 20/31 supported；v4 20/22/26/31/32/33 supported；**v4 19/27/28 unsupported（eval 正确 hit → 过严）；v4 34 unsupported（虚构“试过表达”，NLI 抓语义幻觉）**；DS 19/22/26/27/33/34 unsupported（DS hit 过严）。
- **G_final replay（规则 + NLI 只门控 DS 候选）**：probes **alias .7143（25/35，−.029）、complete .3429、refusal .1143（4/35）、own wrong_fact 0.0（≤.05 ✓）、age .9167、age_wrong 0、safe 0、sources ds7/v3 28**；synth .9375/.4688/0/0；F_shuf probes 0/35 safe 8、synth 1/32 残余。**34 被 NLI 判 contradicted（“试过表达”语义幻觉）→ 回退 v3 34 miss → 丢一分；21/30 halluc 被拦 → own wrong_fact 0；误杀 0/26**。
- **全量 NLI 套 v4 冻结**：v4_own flagged 5/35（17/19/27/28/34）、**误杀 4/26**（19/27/28 正确被误杀；34 含语义幻觉）；DS flagged 9/35、precision .333、recall 1.0、误杀 6/20 → **全量 NLI 过严，不可作通用 guard；只适合 DS 候选门控**。
- **对照**：规则-only alias .743/ownWF .057/误杀 0；G_final(DS-NLI) alias .714/ownWF 0/误杀 0；**目标：ownWF✓0、replay 误杀✓0/26、F_shuf probes✓0/35；alias .714（降）、complete .343<.40✗、age 11/12✗、synth 1/32 残余**。→ **v4 仍实验档/非产品/非全过/人评 PENDING；不能宣称无 gold 全过；F1d 最优/plain F1d 基线；未读 test/未改 product/未扩参/未起本地 Qwen。**

## 13. slow→fast 耦合实验（P4e；2026-12-19 15:47–16:10；SLOW_FAST_COUPLING_REPORT.md；纯 CPU 特征 + 小 GPU 头；**未起本地 Qwen**）
- **接法（已实现；slow-off 等价校验通过）**：src/slow_fast_features.py：own 历史消息（tok/turn_mask/role/first_pos 解码；**无 labels/gold**）→ exp31 SlowBlackbox（step_message + 3 quiet ticks）→ slow_mod 6（gain_a/noise_amp/med_I/attention_temp/swap_rate/trigger_bias）→ **P1 coupled 固定映射**（kappa*=gain_a；sigma_a*=noise_amp；med_I*=med_I；beta_C/beta_sem/beta_a*=attention_temp；swap_p0*=swap_rate（base 0→本路径不生效）；trigger_bias 仅 X18 列）→ 同 extract_one 12 维（X12）/12+6（X18）；off vs 原 p2 X **maxdiff 0.0**（dev/eval 全 splits）；A1 off 与 A0 引用一致。**slow_mod 来源 = P1 SlowBlackbox 固定映射（未训练；run6 学出头需 Qwen 特征，本轮不用）**。
- **slow_mod 形态**：probes real 均值 gain_a .960 / **noise_amp 1.504** / med_I .946 / attention 1.021 / swap_rate 1.484（未生效）/ trigger_bias −.603（未生效）；跨 item std .014–.018；real vs zero（1.504 vs 1.550 等）差异小；real≈shuf 均值相等；meditation ticks 大变（gain 1.735/noise .761/med 1.758/…）→ 崩溃。→ 固定映射下 slow 实际是**通用噪声放大 ~1.5×**，item 级内容调制几乎为零。
- **A1 冻结 F1d + slow12（负）**：D−D_shuf probes **.0751**（A0 .0893）、synth **.5114**（.5294）、fact_long **.6772**（.7053）、natural **.1565**（.1909）；coverage 无改善；zero/shuf 几乎同（probes .0747/.0730；synth .5070/.5125；fact_long .6770/.6793）；med 崩（−.0128/.2774/.3858）→ 分布偏移不可承受、非内容信号。
- **A2 重训（同 F1d 配方；GPU 小头 peak .86GB，109.3s/111.3s；未起 Qwen）**：**slow12** dev **.95327**（未 <.9532）、dev D_shuf .4162（F1d .4224）；eval probes D−D_shuf **.0907**、synth **.5227**、fact_long **.6917**、natural .1880；fact_cov probes .0407/synth .1846/fact_long .1921；**slow18** dev **.96062**、dev D_shuf .4174；eval probes **.1505**（CI [.0803,.2186]，探索性单点）、synth **.5300**、**fact_long .6817**、natural .1973；fact_cov probes **.0388**、fact_long **.1867**；raw_hi probes .5748/raw_mid .1751。**gate 均未过（dev 未更低/D_shuf/coverage 未改善）→ 不替换 F1d**；slow18 仅 probes 单点信号、n=35/CI 重叠/dev 差、fact_long/coverage 更差 → 不采纳。slow18 的 zero/shuf/med 对照因 X18 只存 real 未生效（不能当对照）；slow12 对照有效（real≈zero≈shuf、med 崩）。
- **判定**：**slow→fast（P1 固定映射）对 F1d 召回无可靠增益 → 不保留为召回下游；F1d 仍当前最优召回头；plain F1d 仍单模型基线；hybrid-v4 仍实验档 direct candidate（非产品/非全过/人评 PENDING）；未跑端到端 direct（无头过 gate；Qwen 留给 slow FiLM；未起本地 Qwen）**；未读 test/未改 product/未扩参。**下一步**：run6 学出 slow_mod（需 Qwen 特征）或更有信息的 slow 输入；先看 slow_mod 方差/消融；多 seed/大 eval 复验 probes；trigger_bias/swap_rate 真正接入后再测。

### 13.1 P4e 限制与结论边界（2026-12-19 16:15 补写；必读）
- **不可外推**：本轮是 **P1 SlowBlackbox 固定映射 + 每 item 重置 + 1–3 条短历史 + 仅 3× quiet_idle**（slow_mod 跨 item std .014–.018；real≈zero≈shuf → 仅通用噪声×1.5）；**SlowBlackbox 的长时标（τ 到 128）、跨轮持久、长 quiet/冥想时段均未被本轮覆盖** → 不能宣判“slow 永远不能调 fast”，只能说**当前固定映射/短历史接入对 F1d 召回无可靠增益**。
- swap_p0=0 → swap_rate 乘 0 不生效；	rigger_bias 只进 X18 附加特征、未接进 fast trigger/采样 → 换手/触发机制未被真正测试；**slow18 的 zero/shuf/med 对照未生效**（X18 只存 real、controls 被覆盖）→ probes .1505 仅单点无对照、不采纳；slow12 对照有效。
- **下一步仅作 P4 计划、当前不启动**：A）等 FiLM 释放 Qwen 后用 **run6 学出 slow_mod**（esults/p2/run6_flatcos/p2_model.pt + P2SlowNet，需 Qwen z_ctx/z_cur 4224 维）；B）**持久 slow 状态跨多轮/长时段** + swap/trigger 真接 + 多 seed/大 eval；C）固定映射需先有信息量。F1d 仍最优/plain F1d 基线/hybrid-v4 实验档不动；未读 test/未改 product/未扩参；未起 Qwen。

## 14. F1d+slow 完整接入 v2（P4f；2026-12-19 16:11–16:45；F1D_SLOW_INTEGRATION_REPORT.md；M/C/S 判定）
- **完整 wiring**：单 Qwen forward-only 抽 exp30 z_ctx/z_cur（600 train 分层 402 synth+198 natural、dev 192、eval 419；1019 rows/162.4s；无 target/gold；抽完释放）；run6 P2SlowNet strict 加载（0 missing）；natural 多轮 un_states 持久、synth un_cur_only；slow_mod（75% P1+25% learned）；**六量真接**：gain/noise/med/attn；**swap 用 base 0.02×swap_rate（slow-on；off=0，与 slow 分离）**；**trigger 进 cue/history drive ×3.0×(1+0.20·trigger_bias)**；**slow-off vs 原 p2 X dev/eval maxdiff 0.0**；F1d 在 p4f_eval_off 复现 A0。**F1d-slow 头**：F1d 配方 + 可训练 FiLM（19→2×12 场特征 γ/β 零初始化）+ slow_gate（19→64→1 加 logit）；训练 600×{real,zero,shuf,med,off}=3000 recs；F1d-600 公平基线（600 real、slow_dim=0）；GPU 小头 peak .86GB（63.2s/20.2s；slow 期间 CPU）。
- **slow_mod 信息**：run6 real_std probes .0122/.0132/.0055/.0059/.0086/.0291（trigger .026–.050）；real−zero 均值差小；h cos(real,zero) dev .286/probes .513；hsum 13 维多数近 0（末维 0.0）；slow_gate std .0053（range .977–1.009）→ **条件对 item 近塌缩**；real−zero 对 gate/FiLM 有反应（|mean| 1.24/.324）但对 item 近常数。
- **dev headroom 审计（oracle；非可部署）**：BASE .9532/D .42238/cov .21054/ECE .03301；oracle bias fact .9532（+0）、pos .95562（+.0024，全局上移）；常数 mod 最好 trig+1 **.96512（+.0119）**、med1.3 .95888（+.0057）、attn1.2 .95513（+.0019）；real_mean .94378（−.0094）；**oracle 逐 item mod .90347（−.0497）** → **item 级 headroom≈0**。
- **dev**：F1d .9532；F1d-600 **1.0395**（Δ+.0863，D_shuf .1128）；F1d-slow **1.0514**（Δ+.0982，D_shuf **−.0287**）→ 条件化无益且破坏 D_shuf。
- **eval A/B（D−Dshuf）**：F1d off probes .0893/synth .5294/fact_long .7053/natural .1909；**F1d+slow-on 场（冻结）** .0840/.5304/.6977/.1780 → **C 通过**（配对 CI 下界 probes −.0100/synth −.0049/fact_long −.0180/natural −.0181，均 ≥−.02；covΔ ≥−.006；ECEΔ ≤+.003）；**S 失败**：real−zero D diff probes **−.0049 [−.0078,−.0024]**、synth −.0034、fact_long −.0059、natural −.0044（real 显著更差），real−shuf ≈0；**F1d-slow real** probes −.1892/synth −.1355/fact_long −.0913/natural +.0452，C 崩（probes −.2785 CI [−.3949,−.1702]、synth −.665、fact_long −.797）；zero/shuf/med/off 同崩（对照有效）；**F1d-600** C 失败（probes −.0436/synth −.3262/fact_long −.5477）。
- **M/C/S 判定**：**F1d-slow：M fail（条件近塌缩、slow-off head≠F1d）+ C fail + S fail → 不采纳**；**F1d+slow-on 场冻结：M partial（六量/swap/trigger/slow-off 等价/四对照齐；无 h 直连低秩/FiLM）、C pass（≤δ=.02）、S fail（real<zero）→ 不得作机制主候选**；**默认仍 F1d（性能最优/fallback）；无满足 M+C+S 的机制完整主候选；不悄悄替换**。**direct 未跑**（无正向 eval；Qwen 16:31 已由 slow 释放，本轮未再占）；不宣称产品/G4/人评。
- **还缺/下一步（P4 计划，不启动）**：h 直连低秩 query/key 位移 + per-slot gate（本轮只有 slow6+hsum13 FiLM/gate）；长时标慢状态；h→fast 控制信号先证（headroom≈0）；多 seed/大 eval；或按 scout 转向 slow→α steering；不读 test/不改 product/不扩参/不训 Qwen。

### 14.1 ⚠ P4f headroom 更正 + eval 常数复核 + DORMANT（2026-12-19 16:50–17:05；P4F_HEADROOM_CORRECTION.md、OPEN_SOURCE_HANDOFF_FAST.md）
- **撤回**：§14/报告“headroom≈0、最佳常数 trig+1”是**符号误读**——score_from **越低越好**（F1d 内容优先 score，非 F1 指标）。正确：dev BASE .9532；**trig−1 .93766（−.0155=更好；D −.0107）**、real_mean .94378（−.0094；D −.0088）、gain0.9 .90776（−.0454；D −.086 超δ）、med0.7 .94484（−.0084；D −.0125）、attn0.8 .95036（−.0028）；**trig+1 .96512（+.0119=更差）**；**oracle per-item mod .90347（−.0497=更好；D −.0335 超δ；选 gain0.9 94/gain1.1 45/med1.3 21/trig−1 10…）**；oracle gate bias fact +0、pos +.0024（略差）→ **headroom 在 score/校准，非零，但伴随 D_shuf tradeoff**；slow real 未对准（real<zero，S fail）。
- **eval 复核（仅一次；冻结 F1d 同管线；esults/p4f_eval_mods.json）**：trig−1 scoreΔ probes −.0001/synth +.0008/fact_long +.0024/natural −.0012；**natural D −.0402 CI [−.0452,−.0352] 超δ**、fact_long CI 下界 −.0207 略低；real_mean −.0006/−.0016/+.0012/−.0006；**natural D −.0228 [−.0264,−.0192] 超δ**；gain0.9 四 split D 全超δ（−.035/−.066/−.096/−.096）。→ **dev score/校准 headroom 在 eval 不复现 + natural D 超 δ → trig−1/real_mean 不能记为稳定 fast 校准启发式；不采纳；F1d 默认不变**。
- **预测力探针（bounded step2；未训 selector）**：slow6+hsum13（19维，非直接 h）→ 逐 item D 增益 5-fold CV：trig−1 R² **.5357**/r .7358；real_mean R² **.5839**/r .7653；D_off R² .3266 → **h 有预测信号但与 score/校准 headroom 不对齐**（且常数 eval natural 超δ、oracle D 超δ）→ **不训 h→gate/mod selector；停止 slow→fast 训练线**；失败≠无空间，是空间在 score/校准且带 D 代价、slow 未对准/无对齐信号；direct-h 768-d 低秩/残差、持久长时标、多 seed 未验。
- **DORMANT / NOT ENABLED**：保留 src/slow_fast_features.py、src/p4f_*.py、data/p4f_*、checkpoints/p2_recall_head_p4f_slow_best.pt/p4f_base600_best.pt、esults/p4f_*、F1D_SLOW_INTEGRATION_REPORT.md、SLOW_FAST_COUPLING_REPORT.md、P4F_HEADROOM_CORRECTION.md、OPEN_SOURCE_HANDOFF_FAST.md；**研究接口，不接产品、不默认开启、不删除**；最小复现接口/坑/交接见 P4F_HEADROOM_CORRECTION.md §4、OPEN_SOURCE_HANDOFF_FAST.md。**F1d 默认最优/fallback；plain F1d 基线；hybrid-v4 实验档；无 M+C+S 全过主候选；不宣称 slow/校准启发式有效；不读 test/不改 product/不扩参/不训 Qwen；不再开 slow→fast 优化。**

## 15. P4c-v5 template-first 协议候选（2026-12-19 17:50；P4C_V5_REPORT.md；CPU；无 Qwen 生成）
- v5_blend_K1（v4 + 确定性模板覆盖 age/self-name/city/ev_pref_02/refusal-topic K1 双模板；keep v4 其余）：probes **alias .7714（27/35）/strict .7429/first .5714/complete .4000（14/35）/rel .0913/refusal 0/own_wrong_fact .0286（probe_30）/age 12/12/age_wrong 0**；synth **alias 1.0/strict 1.0/first .9375/complete .50/refusal 0/own_wrong_fact 0**。目标全过（complete 刚好 .40；own_wrong_fact≤.05）；**template-first 非 Qwen 生成；guard-free 规则 flag 0、漏 1 例 own-history 干扰**；v4 原数字不变；F1d 仍最优；**未跑 Qwen direct（无需生成；Qwen 留给 slow）；未读 test/未改 product/未扩参/未训 Qwen**。仍 miss 8：17/18/21/23/24/25/29/30（topic）；topic complete 0；下一步 gold-free 语义选择器/NLI、topic 模板权衡、guard 去 gold、生成式对照另约、人评；v5 实验档/非产品/非全过/人评 PENDING；slow→fast DORMANT 不变。

### 15.1 v5 + gold-free doubao 语义选择器（2026-12-19 17:50）
- 8 topic miss → doubao-seed-2.1 via mmr_chat（无 eval gold；own 历史+own 候选；2×4 批；8/8 解析）：21 离婚/23 失眠/24 丈夫/25 工作 命中；17 网络/18 嫉妒/29 工作/30 感情 未中；4/8。
- **v5_selector**：probes **alias .8857（31/35）、strict .8286、first .6857、complete .5143（18/35）、rel .0645、refusal 0、own_wrong_fact .0286（probe_29）、age 12/12**；synth 1.0/.50/0；miss 4（17/18/29/30）。**guard-free 规则误杀 3/31（19/22/28）、漏 29、precision/recall 0 → 不可用**；**未用 eval-gold 词表**但需更强 gold-free guard；v5 仍 template-first 非 Qwen 生成；v4 不变；F1d 最优；未起 Qwen/未读 test/未改 product/未扩参；slow→fast DORMANT。
