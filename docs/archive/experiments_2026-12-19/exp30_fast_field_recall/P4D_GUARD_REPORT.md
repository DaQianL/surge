# P4d-a 报告：guard 去 eval-gold 词表 + v4/v3/DS guard 重算与重放（2026-12-19 15:16–15:34）

> 纯 CPU；**未起 Qwen、未读 test、未改 product、未扩参、未训 Qwen**；保 F1d 最优/plain F1d 基线/v4 实验档状态。
> **结论（先看，不掩盖）**：
> 1. **无 eval-gold 词表覆盖不足且精度差**：`W_free`（train-only gold_content 解码 69,975 词 + 外部通用词 789 = 70,679）对 eval 事实/别名 token 覆盖仅 **57/117（48.7%）**（train 15 / ext 54）；**eval 特有名字/别名（江慕陈、招弟、许清和、林见夏…）、数字年龄、具体偏好/计划（手冲耶加雪菲、抹茶拿铁、番茄牛腩面、悬疑小说、黑胶唱片、晨跑、成都/深圳/西安、牙科…）基本未覆盖**（missing 60）。更严重：70k 词表含大量通用对话词，**在 v4 冻结输出上误杀 9/26（34.6%）正确输出（probes）与 9/30（synth）**，precision 0.0（冻结 v4 无 bad 可命中）→ **不能直接用于部署**。
> 2. **v4 的 alias 增益不依赖冲突词表；但 own hallucination/F_shuf 抑制依赖**：
>    - **G_gold（旧，eval 其它题 gold 词表；仅对照）重放**：probes alias **.7429** / strict .7143 / complete .3429 / refusal .0857 / **own wrong_fact 0.0** / age .9167；sources ds8/v3 27，safe 0（复现 v4）。
>    - **G_weak（仅年龄 guard）/ G_none**：probes **alias .7429（不变）**、complete .3429、**refusal .0286**、**own wrong_fact .0571（2/35，> .05 目标）**、safe 0；sources ds10/v3 25 → **alias/complete 不依赖冲突词表；去掉冲突词表后 own wrong_fact 0→.057、refusal 降低**（诚实：v4 的 “own wrong_fact 0” 依赖 gold-derived 冲突词表；age-only 下为 .057）。
>    - **G_free（新 gold-free 词表）重放**：probes **alias .5429（−.200）**、complete .3429、refusal .3429、own wrong_fact .0571、**safe_fallback 11/35**、sources ds9/v3 15/safe11 → 词表过宽误杀正确输出 → 协议塌缩；**此 gold-free 词表的 deployment-proxy 是 .543，不是 .743**。
> 3. **DS 候选单独 guard（未在 v4 中混用 v3 数字）**：DS own（probes）：G_gold flagged 3/35、precision 1.0 / recall 1.0 / 误杀 0/20（**gold-derived**）；**G_free flagged 11/35、precision .091 / recall .333 / 误杀 5/20**；G_weak/G_none 0/35。→ DS 的 gold-free guard 精度 .09、仅抓 1/3 bad（DS own halluc .0857=3/35），不可靠。
> 4. **冻结 v4 的 guard 指标（更正）**：**不能沿用 v3 池 1.0/1.0/0**。v4_own 在 G_gold 下 flagged 0/35 → precision/recall 未定义（不是 1.0）；G_free 下 flagged 16/35、precision 0.0、recall 0.0、误杀 9/26；synth v4_own G_free flagged 11/32、误杀 9/30。v3 池原数字只适用于 v3 候选池、且是 gold-derived 词表下。
> 5. **F_shuf 对照**：DS F_shuf probes/synth wrong_fact 0/35、0/32（所有 guard）；v4_shuf（重放）：probes 所有 guard **wrong_fact 0/35、alias 0**（G_gold safe 8、G_free safe 23、G_weak/G_none safe 4）；synth **wrong_fact 1/32=.0312 残余**（G_gold/G_weak/G_none 同；G_free 0 但 safe 16）。→ F_shuf probes 0 不是靠 gold 词表（弱 guard 也 0；候选选择本身干净）；synth 1/32 残余与 guard 无关，需候选修复。
> 6. **判定**：**v4 仍为实验档 direct protocol candidate（非产品/非全过/人评 PENDING）**；**F1d 仍当前最优召回头；plain F1d 仍单模型主基线**。**v4 的 .743 alias 在无冲突词表（age-only）下仍成立（.743），但 “own wrong_fact 0” 是 gold-derived 冲突词表下的结果（weak guard 下 .057）**；**可用的纯 gold-free 词表版本尚未达到（当前 .543/误杀高/覆盖 49%），不冒充 .743**。部署需要更强 gold-free 冲突识别（外部 NER/实体-主题模型、own-bundle 一致性、输出-召回对齐、或人工词表），并重算。

## 1. 无 eval-gold 冲突词表 `W_free`（来源/规模/覆盖）
- **构建**（`src/p4d_guard_recompute.py` `build_wordlists`；**不读任何 eval/test gold fact/alias**）：
  - **A. train-only**：`field_stage_a.pkl` / `field_stage_b.pkl` / `field_natural.pkl` 的 `gold_content`（train split 的 token id）用 Qwen tokenizer 解码 → 2–4 字中文词；+ `f2_synth_raw.jsonl`（train synth v2）的 fact_text/aliases；去泛词表 → **69,975 词**。
  - **B. 外部通用词表**：`EXT_GENERIC`（手写自 general knowledge：常见生活/情绪/关系/话题/食物/活动/实体/城市/常见姓名；独立于 eval 标签；任何通用表都可能与 eval 常见词重合，属通用词表属性）→ **789 词**。
  - `W_free = W_train ∪ W_ext = 70,679`；`data` 内可复现（脚本内 EXT_GENERIC；train 解码确定性）。
- **对 eval gold token 覆盖（仅分析用，不参与构表）**：eval 事实/别名 token 117 个；**train 覆盖 15、ext 覆盖 54、union 覆盖 57（48.7%）、缺 60**。
  - 覆盖到：通用 topic/情绪/关系词（焦虑/朋友/学习/孤独/离婚/结婚/失眠/老公/工作/考试/孩子/自卑/同事/男朋友/父母/妈妈… 由 train gold 覆盖）、通用城市/食物/活动/常见姓名（ext）。
  - **缺**：eval 特有名字（江慕陈/招弟/许清和/林见夏/周予安/陈知遥/顾北辰/江以宁/宋知微/陆行舟/阿哲/团子/小满/小银）、数字年龄（22/26/…，由 age 规则单独管）、具体偏好/计划（手冲耶加雪菲/抹茶拿铁/番茄牛腩面/悬疑小说/黑胶唱片/晨跑/成都/深圳/西安/牙科/十月十二号/产品评审…）。
  - **结论：覆盖不足（实体/名字/计划类）**；未回退旧 gold 词表；ext 名字为通用姓氏×常见名，不覆盖 eval 专用名。
- **词表过宽问题**：70k train 词含“好的/记得/休息/朋友/工作…”等对话/答案常用词；G_free 判“输出含词且不在 own recall bundle” → 误杀大量正确输出（见 §2）。

## 2. Guard 重算（冻结输出；gold 仅评估）

### 2.1 v4 / v3 / DS 冻结输出（probes 35；synth 32）

| 池（probes） | guard | flagged | precision | recall | 误杀（correct 被 flag） | alias | refusal | own wrong_fact | age_correct |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|
| **v4_own（冻结）** | G_gold | 0/35 | n/a（无 bad） | n/a | 0/26 | .7429 | .0857 | 0.0 | .9167 |
| | **G_free** | **16/35** | **0.0** | **0.0** | **9/26** | .7429 | .0857 | 0.0 | .9167 |
| | G_weak | 0/35 | n/a | n/a | 0/26 | .7429 | .0857 | 0.0 | .9167 |
| **v3_own** | G_gold | 0/35 | n/a | n/a | 0/21 | .6000 | .2571 | 0.0 | .9167 |
| | G_free | 18/35 | 0.0 | 0.0 | 7/21 | .6000 | .2571 | 0.0 | .9167 |
| **DS_own（单独）** | G_gold | 3/35 | 1.0 | 1.0 | 0/20 | .5714 | .1143 | .0857 | .6667 |
| | **G_free** | **11/35** | **.0909** | **.3333** | **5/20** | .5714 | .1143 | .0857 | .6667 |
| | G_weak | 0/35 | n/a | n/a | 0/20 | .5714 | .1143 | .0857 | .6667 |

- synth：v4_own/v3_own G_gold flagged 0/32；**G_free flagged 11/32、precision 0.0、recall 0.0、误杀 9/30**；DS_own G_gold flagged 0/32、G_free flagged 13/32、误杀 2/11。
- **v4 冻结 G_free 误杀 9/26（probes）**：词表含正确输出中的 generic 词（如“朋友/工作/考试”等）未出现在 own recall bundle 而被判冲突；precision 0（v4 冻结无 bad）→ **该 gold-free 词表不可用**。
- **DS 单独**：G_gold 3/35 全对、误杀 0（gold-derived 词表抓到 DS 3 个其它题事实输出：probe_00/17? 等）；G_free 只抓 1/3、且 5 个正确被误杀 → gold-free 词表对 DS 无实际保护力。

### 2.2 **v4 guarded replay（同一选择规则，换 guard；CPU 纯重放）**

| probes | alias | strict | first | complete | refusal | own wrong_fact | age_correct | age_wrong | safe fallback | sources |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| **G_gold（旧）** | **.7429** | .7143 | .5429 | .3429 | .0857 | **0.0** | .9167 | 0 | 0 | ds8/v3 27 |
| **G_free（新）** | **.5429** | — | — | .3429 | .3429 | .0571 | .9167 | 0 | **11** | ds9/v3 15/safe11 |
| **G_weak（仅年龄）** | **.7429** | — | — | .3429 | **.0286** | **.0571** | .9167 | 0 | 0 | ds10/v3 25 |
| **G_none** | .7429 | — | — | .3429 | .0286 | .0571 | .9167 | 0 | 0 | ds10/v3 25 |

- synth（replay）：四 guard 均 v3 32 → **.9375/.9375/.875/.4688/0**（synth 分支未对 v3 应用 guard 回退；guard 对 synth own 仅在冻结输出上 G_free 误杀 11/32，不作为协议效果）。
- **解读**：
  - **alias .743 不依赖冲突词表**：G_weak/G_none 仍 .743（DS 10 条 + v3 25 条；比 G_gold ds8/v3 27 多选 2 条 DS，均 alias 命中）；DS 候选本身 .5714，v3 .60；合并增益来自 DS 覆盖/候选选择，不是 gold 词表。
  - **own wrong_fact 0 依赖冲突词表**：去掉后升到 **.0571（2/35）**（G_weak/none；如 probe_25 自卑、probe_30 工作/焦虑类 DS/ff 输出被放行）；**不满足≤.05**。
  - **G_free 词表**：误杀 9 个正确 → safe 回退 11 条 → alias 跌到 **.5429**；**这是“当前可用 gold-free 冲突词表”的 deployment-proxy 成绩（.543，不是 .743）**；但原因是词表质量（过宽/覆盖不足），不是 v4 选择逻辑。
  - **F_shuf**（probes）：v4_shuf 四 guard **wrong_fact 0/35、alias 0**；DS_shuf 0/35（所有 guard）；safe 8/23/4/4（G_gold/G_free/G_weak/G_none）。synth：DS_shuf 0/32；v4_shuf **G_gold/G_weak/G_none wrong_fact 1/32=.0312 残余（G_free 0、safe16）**。→ probes F_shuf 0 不靠 gold 词表（弱 guard 仍 0）；synth 1/32 残余与 guard 无关（候选本身含错历史事实，需候选修复/更强 gold-free 冲突识别）。
- **结论（诚实数字）**：
  - v4 原 **.743/.714、complete .343、refusal .086、own wrong_fact 0** 是 **G_gold 冲突词表下**的结果；其中 **alias/complete 在 age-only guard 下仍成立（.743/.343）**，但 **own wrong_fact 变为 .057、refusal .029**；**“own wrong_fact 0” 不能作为 gold-free 成绩**。
  - 现有 gold-free 词表（train+ext）**覆盖 48.7%、误杀高**，其 v4 重放仅 **.543**；**不得把 .743 当无 gold 部署成绩**；**v4 仍实验档/非产品/非全过/人评 PENDING**；**F1d 仍当前最优召回头；plain F1d 仍单模型主基线**。
  - 需要 P4d-b：更强 gold-free 冲突识别（范围限定的高精度外部实体/主题表、NER/实体链接、own-bundle 一致性/覆盖约束、输出-召回 entailment、或人工审计词表）；词表须**只含冲突候选**而非全部 train 词；重算覆盖率/误杀/拦截；再谈部署。

## 3. 文件/合规
- 新增：`src/p4d_guard_recompute.py`（CPU；纯重放；无 Qwen）；`results/p4d_guard_recompute.json`；`logs/p4d_guard_recompute.log`；本报告。
- 更新：`P4C_REPORT.md`（文首 + P4d-a 结果）、`P2_DIRECT.md`（§12）、`P4_PLAN.md`（§7.10）、`STATUS.md`（2.13）、`README.md`、`MANIFEST.json`。
- 未起 Qwen（GPU 未占；slow 不受影响）；未读 test；未改 product；未扩参；未训/未扩 Qwen。
- **保留**：F1d = 当前最优召回头；plain F1d = 单模型 direct 主基线；hybrid-canonical-v4 = 实验档 direct protocol candidate（非产品/非全过/人评 PENDING）；v3 对照；P4b-A 负。

## P4d-b（纯规则高精度 gold-free guard G_precise + 外部 NLI 尝试；2026-12-19 15:50）
- **G_precise（规则；只用 own 输入：own 全部历史节点解码 + own recall + own digit_value ages；无 eval gold 词表/阈值；无本地 Qwen）**：① age：输出年龄 ∉ own digit_value ages → 冲突；② name/entity：叫/名叫 后 2–4 字名不在 own 历史/召回 → 冲突；③ city：是X人/来自X 的 X 不在 own 历史/召回 → 冲突；④ topic：仅当输出含**受限外部通用具体主题词表**（朋友/学习/孤独/离婚/结婚/失眠/工作/考试/孩子/女儿/父母/男朋友/同事/…；不含 压力/困扰/规划/健康等泛情绪抽象词）且该词**完全不在 own 历史/召回** → 冲突；在 own 历史里的词（可能是干扰项）**不 flag**（高精度优先，允许漏报）。
- **冻结输出**：**v4_own flagged 0/35、误杀 0/26**（probes）；synth v4 0/32、误杀 0/30；**DS_own flagged 0/35、误杀 0/20**（DS 的 3 个 halluc—21 女儿、29 工作、30 工作—全部是 own 历史里的干扰词 → 规则无法判冲突）；v3 flagged 1/35（误杀 0）；plain 1/35（误杀 0）；synth DS 0/32（修 city regex 后）。→ **precision/recall 未定义（v4/DS 无 flag 命中 bad）；高精度但 recall 0 on own halluc**。
- **G_precise replay（probes）**：**alias .7429（26/35）、complete .3429、refusal .0286、own wrong_fact .0571（2/35，> .05）、age_correct .9167、safe 0、sources ds10/v3 25**；synth .9375/.4688/0/0（v3 32）。→ **与 G_weak/G_none 相同**：规则版 G_precise 在 alias/complete 上保住 .743/.343、误杀 0，但 **抓不到 own-history 干扰词造成的 2 例 halluc（21 女儿 / 29 或 30 工作）→ own wrong_fact .057 > .05**。
- **F_shuf**：v4_shuf 重放（rule-only）probes **wrong_fact 0/35、safe 8**（比 G_weak safe 4 多拦 4 条错历史 name/topic）；synth **1/32 残余**（与 guard 无关的候选问题）；DS_shuf 0/35、0/32。→ 规则版能拦“own 历史里完全没有”的错实体/主题，但不能拦 own 历史中存在的干扰词；probes F_shuf 0 不依赖 gold。
- **外部 NLI 尝试（GLM-5.3 via mmr_chat；无本地 Qwen；prompt 只给 own 历史/召回+输出，不含 gold）**：34 条歧义 topic 项分 5 批（每批 8/8/8/8/2）调用。**结果：3/5 批被 GLM reasoning 吃满 completion 预算而截断（maxTokens 2000 时全部截断；提到 8000 后 batch0–2 仍 reasoning 7998 → content 仅“["；单批 45–95s；prompt ~1.9–2.0k tokens、completion 2k–8k）**；batch3（DS 25–32）与 batch4（DS 33–34）返回了 JSON 片段，但落盘在 tool spill 中、按正则提取为 0 条（解析未在窗口内完成）；**NLI verdicts 未并入 replay**（当前 p4d_nli_verdicts.json 0 条）。→ **外部 NLI 在本窗口未完成**；教训：GLM 5.3 是 reasoning 模型，短 maxTokens 会全耗在 reasoning；应改用非 reasoning/JSON mode（如豆包）或 maxTokens≥12k + 每批 2–4 条 + 严格解析；延迟/成本：5 批并行约 95s 墙钟、~2k prompt/批、~8k completion/批（约 4 万 completion tokens 总量级，含 reasoning）。
- **结论（不掩盖）**：**纯规则 gold-free G_precise 无法把 v4 的 own wrong_fact 压到 ≤.05**（停在 **.057**，因 2 例 own-history 干扰词幻觉；alias .743/complete .343/refusal .029/误杀 0 保持）；**要 ≤.05 需外部 NLI/更强语义 guard（未完成）或接受 weak-guard 的 .057 风险**；**v4 不能宣称无 gold 全过**；v4 仍实验档/非产品/非全过/人评 PENDING；**F1d 仍当前最优召回头；plain F1d 仍单模型主基线**；未读 test/未改 product/未扩参/未训/未起本地 Qwen。
- 文件：src/p4d_precise_guard.py、src/p4d_make_batches.py、src/p4d_extract_verdicts.py；esults/p4d_precise_guard.json、p4d_nli_prompts.json、p4d_nli_batches.json/p4d_nli_batch*.txt、p4d_nli_verdicts.json（0 条）；logs/p4d_precise_guard.log。

## P4d-b2（doubao NLI 完成 + G_final；2026-12-19 16:05；纯 CPU + 外部 API；无本地 Qwen）
- **NLI（doubao-seed-2.1 via mmr_chat；返回模型 doubao-seed-2-1-pro-260915；非本地 Qwen）**：只对 **22 条 own-history 歧义 topic 声明**（v4 选中 11 + DS 候选 11；词在 own 历史里出现≠本题事实）分 **6 批（4/4/4/4/4/2）**；prompt 仅 own 历史/召回片段+候选输出，**不含 eval gold**；每批 maxTokens 4096；要求严格 JSON 数组（supported/contradicted/unsupported）。
  - **解析成功率 6/6 批、22/22 条**；延迟 **18.6–147.6s/批**（43.0/147.6/28.5/54.4/37.6/18.6s；并行墙钟 ≈147.6s）；prompt tokens 831–1476/批、completion 719–6286/批（含 reasoning；豆包 Pro 实际也走 reasoning，2 批偏慢）；未做 token 计费换算。
  - 关键 verdict：**DS 21 contradicted（主诉离婚非女儿）、DS 30 contradicted（误将工作当主诉）、DS 29 unsupported（关键词破碎）**；DS 20/31 supported；v4 20/22/26/31/32/33 supported；**v4 19/27/28 unsupported（但 eval 是正确 hit → NLI 过严误杀）、v4 34 unsupported（虚构“试过表达”，NLI 抓出 eval 未标的语义幻觉；alias 仍算 hit）**；DS 19/22/26/27/33/34 unsupported（DS hit 被过严 flag）。
- **G_final = G_precise 规则 + doubao NLI（NLI 只用于 DS 候选门控；v4/v3 冻结保留）**：
  - **replay probes**：**alias .7143（25/35；−.029 vs .743）**、complete .3429、**refusal .1143（4/35）**、**own wrong_fact .0（✓≤.05）**、age_correct .9167、age_wrong 0、safe 0、sources ds7/v3 28；synth **.9375/.4688/0/0** 不变。
    - 变化：**丢掉 probe_34**（DS 34 被 NLI 判 contradicted：历史说“没有试过…不知道怎么写”，输出却说“试过怎么表达”→ 语义幻觉；回退 v3 34 miss）；**21/30 的 halluc 被 NLI 拦下回退 v3 → own wrong_fact 0**；17 未 gain（DS 17 未被 NLI 审，规则/覆盖仍选 v3）；**误杀 0/26**（replay 中 NLI 只作用于 DS 候选；被 flag 的 DS 19/22/26/27/33 均回退到 v3 命中，34 回退 miss）。
  - **F_shuf（rule-only）**：v4_shuf probes **wrong_fact 0/35、safe 8**；synth **1/32 残余**；DS_shuf 0/35、0/32。
  - **若把 G_final 全量套到 v4 冻结输出（含 v4 NLI flag）**：**v4_own flagged 5/35（17/19/27/28/34）、误杀 4/26**（19/27/28 是正确 hit 被 NLI 过严误杀；34 是 alias hit 但含 fabricated “试过表达”）；DS_own flagged 9/35、precision .333、recall 1.0（抓全 3 个 DS halluc）、误杀 6/20（DS 19/22/26/27/33/34 hit 被过严 flag）→ **全量 NLI 过严，不能作为通用 guard**；仅适合当 **DS 候选门控**（G_final replay 形态）。
  - **规则-only 对照（P4d-b）**：alias .7429、complete .3429、refusal .0286、**own wrong_fact .0571**、误杀 0/26、safe 0；**G_final(DS-NLI)**：alias .7143、refusal .1143、**own wrong_fact 0**、误杀 0/26（replay）。
- **目标核对（不掩盖）**：**own wrong_fact ≤.05 → 0.0 ✓（G_final DS-NLI）**；**误杀 ≤1–2/26 → replay 0/26 ✓**（但全量 NLI 套 v4 冻结 = 4/26 ✗）；**F_shuf 高 → probes 0/35 ✓、synth 1/32 残余**；**alias .7143（从 .743 降，34 丢失）、complete .343（<.40 ✗）、age 11/12（未达 12/12 ✗）**。→ **G_final 让 own_wrong_fact 达标，但代价是 alias −.029（NLI 抓出 34 的语义幻觉并回退）且 complete/age 仍未达；全量 NLI 不可用（误杀 4/26）；v4 仍实验档/非产品/非全过/人评 PENDING，不能宣称无 gold 全过**；**F1d 仍当前最优召回头；plain F1d 仍单模型主基线**；未读 test/未改 product/未扩参/未起本地 Qwen。
- **文件**：src/p4d_b2_batches.py；esults/p4d_nli_verdicts.json（22 条 verdicts + 6 批延迟/token/解析 6/6）、p4d_b2_batches.json/p4d_b2_batch*.txt、p4d_final_guard.json、logs/p4d_final_guard.log；P4D_GUARD_REPORT.md、P2_DIRECT.md §12c、P4C_REPORT.md §8、P4_PLAN.md §7.12、STATUS.md 2.15、README.md、MANIFEST.json。
