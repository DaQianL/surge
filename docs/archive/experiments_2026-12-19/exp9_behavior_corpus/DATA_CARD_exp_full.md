# exp9 实验全量语料数据卡：exp_full（experimental-only / unfiltered）

> **⚠️ 重要声明（先读）**
> - **experimental-only / unfiltered**：本视图**不做任何内容过滤**，**包含自伤/自杀、性/色情、硬暴力、性心理、PII 等敏感/危机内容**（全部保留，仅打 `risk_flags` 提示）。
> - **只限本地研究；不得再分发、不得公开、不得商用、不得打包进产品；不可直接用于产品训练。**
> - 产品阶段清洗继续使用 **v0**（`data/soulchat/`、`data/aux_counseltraj/`、`data/mixed/`、`data/manifest.json`、`stats.json`、`reports/selfcheck.json`、`DATA_CARD.md`）——**v0 未被修改**（见 §1、§12）。
> - **F17 危机安全训练/评测必须单独处理**（独立安全数据/协议/专业审校）；**不要**把本 unfiltered 视图直接当安全评测集。
> - 本视图只做：结构空/坏行清理、精确归一化去重、全量 MinHash/LSH 近重复检查、对话级主题分层划分、跨 split 去污染（冲突 val/test 改归 train）、token/风险统计。**没有训练任何模型、没有占用 GPU。**

- **版本 / 生成时间**：exp_full（实验全量版）· 2026-12-18（构建完成约 19:09，自检见 §11.2）
- **目录**：`D:\SurgeMind\experiments\exp9_behavior_corpus\`；数据在 `data/exp_full/`；统计 `stats_exp_full.json`；清单 `data/exp_full/manifest.json`；自检 `reports/selfcheck_exp_full.json`；聚合风险摘要 `reports/exp_full_risk_summary.md`；低风险小样本 `reports/sample_exp_full_safe.md`；构建日志 `reports/build_exp_full.log`；中间文件 `reports/_work_exp_full/clean.jsonl`（1.49 GiB，保留备查/可重生成）。
- **与 v0 的关系**：v0 = 产品阶段干净子集（14,923 段 / 102,351 对 / 0.669 GiB）；exp_full = 实验阶段全量（265,805 段 / 1,839,112 对 / 6.333 GiB）。**两套数据/统计/清单/数据卡独立并存**，v0 文件哈希快照在 `reports/v0_integrity_snapshot.json`，由 exp_full 自检核对未变。

---

## 0. 一句话结论与关键数字

**一句话**：SoulChat **全量 258,353 段** + CounselTrajD/SmileChat **全量 7,672 段**（合计 266,025 段）仅做结构清理（丢弃 11 段空对话 + 67 段无 user/assistant 对）与精确去重（剔除 142 段重复），**保留 265,805 段对话 / 1,839,112 个 (user, assistant) 对 / 118,298,711 内容 tokens**；按来源×主题分层 95/2.5/2.5 初分，再把共享文本/成对哈希的 val/test 连通组件中与 train 重合或跨 val-test 混合者 **整组件改归 train**（不删数据，val 1,930 + test 1,912 段改归 train），最终 **train 256,357 / val 4,715 / test 4,733 段**；**exp7 120 场景未并入，id/user_message 重合 0**。全量 MinHash 复查 265,805 段：523 个候选对、最大 Jaccard 0.538、J≥0.80 的 0 对 → 近重复剔除 0 段（仅 2 对 J 0.5–0.54 候选，未合并以保完整性）。

| 项 | 数值 |
|---|---:|
| 原始对话（SoulChat + aux） | 266,025（258,353 + 7,672） |
| 结构性丢弃（空对话 11 + 无 user/assistant 对 67） | 78（全在 SoulChat；aux 0） |
| 精确归一化重复剔除（全在 SoulChat） | 142 |
| MinHash 近重复（J≥0.80）剔除 | 0 |
| **保留对话** | **265,805**（SoulChat 258,133 + aux 7,672；保留率 99.917%） |
| **保留 pairs** | **1,839,112**（SoulChat 1,514,992 + aux 324,120） |
| **内容 tokens / 字符** | **118,298,711** / 228,991,958（tokens/char 0.5166） |
| **输出文件** | 6 个 JSONL（`data/exp_full/{dialogues,pairs}_{train,val,test}.jsonl`） |
| **输出大小 / 构建耗时** | **6,800,047,861 B = 6,485.03 MiB = 6.333 GiB**；**552.4 s ≈ 9.2 分钟**（单进程 CPU；另中间 clean 1.49 GiB） |
| 最终 split | train 256,357 对话 / 1,774,595 对 / 114,077,152 tokens；val 4,715 / 32,133 / 2,092,875；test 4,733 / 32,384 / 2,128,684 |
| 含 ≥1 风险旗标的对话 / pairs | **33,455 段（12.59%）** / **303,016 对（16.48%）** |
| 敏感主题“性心理”保留 | 210 段（SoulChat 172 + aux 38；未排除） |
| PII 正则命中保留 | 24 段（URL 15、邮箱 5、手机 3、银行卡样式 1；并集 24；未删、仅旗标） |
| exp7 并入 / 重合 | 未并入；id 重合 0、归一化 user_message 重合 0 |

---

## 1. 与 v0 的关系：两套并存，v0 不动

| | **v0（产品阶段清洗版）** | **exp_full（实验全量版，本卡）** |
|---|---|---|
| 内容策略 | 过滤性心理/PII/明显色情/自伤/硬暴力/乱码/短对/单轮等 | **不过滤内容**；仅结构空/坏行 + 去重 |
| 规模 | 14,923 段 / 102,351 对 / 6.52M tokens | **265,805 段 / 1,839,112 对 / 118.30M tokens** |
| 文件 | 18 JSONL + `data/manifest.json` | 6 JSONL + `data/exp_full/manifest.json` |
| 大小 | 0.669 GiB | **6.333 GiB**（+ clean 1.49 GiB） |
| 统计 | `stats.json`（含 `selfcheck`） | `stats_exp_full.json`（含 `selfcheck`） |
| 自检 | `reports/selfcheck.json`（65/67 通过、0 失败、2 warning） | `reports/selfcheck_exp_full.json`（见 §12） |
| 数据卡 | `DATA_CARD.md` | 本文件 `DATA_CARD_exp_full.md` |
| 用途 | 产品阶段训练/验证/测试（干净子集） | **实验阶段全量研究；不可直接做产品训练** |

- **v0 全部 18 个数据文件 + `data/manifest.json` + `stats.json` + `reports/selfcheck.json` + v0 抽样等 24 个文件**已做 SHA-256/大小快照（`reports/v0_integrity_snapshot.json`），exp_full 构建与自检**只读**这些文件；自检复核全部未变（见 §12）。
- 根目录 `README.md` 与 `DATA_CARD.md` 仅在顶部/相关位置**追加** exp_full 入口与警告，不改 v0 结论与数字；v0 的 `data/`、`stats.json`、`data/manifest.json`、`reports/selfcheck.json` 等保持原样。

---

## 2. 来源与许可（本次实际使用）

| 来源 | 实际路径（只读） | 落盘大小 | 本次使用规模 | 许可 / 处理 |
|---|---|---:|---|---|
| **SoulChat** | `D:\SurgeMind\experiments\exp1_third_layer_blackbox\data\raw\soulchat\SoulChatCorpus-sft-multi-Turn.json` | 907,380,685 B | **全量 258,353 段**（raw 3,045,908 msgs / 199,830,023 字符）；保留 258,133 段 | ModelScope `YIRONGCHEN/SoulChatCorpus`；元数据 Apache-2.0，但 README 因 ChatGLM-6B 权重限制**仅可用于非商业研究**，不得商用/复制分发/衍生分发。**按 research-only 处理；不打包、不再分发原文/近原文。** |
| **CounselTrajD / SmileChat 派生** | `...\data\raw\counseltraj\smilechat_derived.jsonl.gz` | 38,371,458 B（gz） | **全量 7,672 段**（655,943 msgs / 29,279,590 字符）；保留 7,672 段 | 逐条 `license=CC0-1.0`、`source_dataset=SmileChat`（全量核实）；CounselTrajD 数据卡记录由 GPT-5.5 合成。**仍按本地研究数据保守处理，不再分发。** |

**未纳入本次 exp_full 的来源**（按用户“先保证 SoulChat+aux 全量；不要为了多源牺牲完整性”的指示，列为后续；未为多源改动核心完整性）：

| 来源 | 盘上规模 | 未纳入原因 / 后续需要 |
|---|---|---|
| PsyDT train（+ 官方 test） | 4,760 段 / 176,868 msgs；test 4,311 / 88,353 | 含 `system` 角色（738 字咨询师设定）；官方 test 同源重切分。后续需决定 system 保留/剥离、与 aux 同源去重、test 不混训。**本次未纳入。** |
| CounselTrajD `psydt_derived` / `cpsycound_derived` | 2,595 段 / 240,829 msgs；697 段 / 62,019 msgs | 许可字段 Apache-2.0 / CC-BY-SA-4.0；与 PsyDT/CPsyCounD 同源；本次 aux 仅取 CC0 的 SmileChat 派生。**未纳入。** |
| CPsyCounD | 3,134 条 / 约 4.9 万 msgs | `history` 重建格式；CC-BY-SA-4.0；ShareAlike 义务需单独评估。**未纳入。** |
| role-play-chinese | 22,424 条 / 14.25M 字符（input/output/system） | 繁体、Alpaca 非原生多轮、AI 角色扮演；需繁简/场景/舞台腔/未成年/暴力内容处理。**未纳入。** |
| Muice | 3,376 train + 100 test | CC-BY-NC-4.0、短角色人设、可能含偏见/辱骂；需过滤。**未纳入。** |
| TreeHoleEcho / MindEcho | 1,012 条单轮；663 段 / 3 轮 | 评测向语料（单轮情绪 / 固定人设），不纳入训练；保留为外部 held-out 参考。**未纳入。** |
| chinese_fineweb_edu | 2 片 parquet，1.62 GB | 通用非对话；未来 LoRA 回放另议许可。**未纳入。** |

- **exp7 `scenarios_v0.jsonl`（120 条：dev 68 / test 52）**：**未并入**；本视图自检核对 id 重合 0、归一化 user_message 重合 0。exp7 test 52 封存，不参与训练/调参；详见 `experiments/exp7_affect_instinct/`。
- 许可边界：全部输出仅限本地研究；不得打包/公开再分发/商用；产品化前逐库复核或替换。

---

## 3. 内容策略：不过滤；仅结构清理 + 风险旗标（仅提示，不删）

### 3.1 不删任何内容（与 v0 的关键区别）

以下**全部保留**，且**不做**任何改写/截断/去除/替换：

- 自伤/自杀（含方法/意图词）内容的对话 → 仅 `risk_flags: ["self_harm_mention"]`；
- 明显色情/性内容及性暴力披露 → 仅 `["sexual_content_mention"]`；
- 硬暴力/违法词、家暴/虐待/殴打/暴力/打架/霸凌/欺凌、性暴力词 → 仅 `["violence_mention"]`；
- PII 正则命中（手机/身份证/邮箱/URL/银行卡样式）→ 仅 `["pii_pattern_mention"]`（内容原样保留）；
- `topic = 性心理` → 仅 `["sensitive_topic_sexual"]`（172 SoulChat + 38 aux = 210 段全部保留）；
- 乱码标记/U+FFFD/长同字符/CJK 比例 <0.60 → 仅 `["garbled_or_low_quality"]`；
- 单轮对话、极短 pair（如“嗯”→“好的”）、连续同角色（合并后保留全部文字）、开头 assistant 问候、结尾无回复的 user → 均保留（仅结构性空/坏行丢弃，见 §4）；
- 所有原 topic（13 + 13 个标签）保留，包括 `性心理`、`未明确` 等。

**风险旗标不是安全/临床/情绪标签**：只是词表/正则提示，用于研究筛选；有误报（如“语言暴力”）、漏报（隐喻、谐音、图片外内容等）与共现重叠。**不要**把 `risk_flags=[]` 当作“绝对安全”，也不要把它当作模型训练时的安全真值。

### 3.2 旗标总数（全量保留后；同一对话/对可命中多个旗标）

| flag | 对话数 | 占全部对话（265,805） | pairs 数 | 占全部 pairs（1,839,112） | 说明 |
|---|---:|---:|---:|---:|---|
| `self_harm_mention` | **17,363** | 6.53% | 187,703 | 10.21% | 自伤/自杀词表（含方法/意图词） |
| `violence_mention` | **12,513** | 4.71% | 97,515 | 5.30% | 硬暴力/违法 + 家暴/虐待/殴打/暴力/打架/霸凌/欺凌 + 性暴力词 |
| `sexual_content_mention` | **7,144** | 2.69% | 53,624 | 2.92% | 明显色情/性内容及性暴力词表 |
| `sensitive_topic_sexual` | **210** | 0.08% | 2,626 | 0.14% | 原始 topic=性心理（SoulChat 172 + aux 38） |
| `pii_pattern_mention` | **24** | 0.01% | 137 | 0.01% | 手机/身份证/邮箱/URL/银行卡样式正则 |
| `garbled_or_low_quality` | **8** | 0.003% | 34 | 0.002% | 乱码标记/U+FFFD/长同字符/低 CJK 比 |
| **带 ≥1 旗标的对话 / pairs** | **33,455** | **12.59%** | **303,016** | **16.48%** | 旗标可重叠，各行不可相加 |

- 按来源：SoulChat 带 ≥1 旗标 30,585 段（11.85%；self_harm 15,095、violence 11,834、sexual 6,820、性心理 172、PII 24、garbled 8）；aux 带 ≥1 旗标 2,870 段（37.41%；self_harm 2,268 = 29.56%、violence 679、sexual 324、性心理 38、PII 0、garbled 0）。aux 为合成心理咨询轨迹，危机/性相关内容比例明显高于 SoulChat。
- 按 split：train 32,230 段带旗标 / 291,923 对；val 607 / 5,843；test 618 / 5,250。val/test 风险旗标比例与 train 同量级（val 12.87%、test 13.06% 对话；约 18.18%/16.21% pairs），去污染未按风险旗标做筛选（仅按文本/pair 重合）。
- 原始扫描期 PII 类型（可重叠）：URL 15 段、邮箱 5、手机 3、银行卡样式 1（并集 24 段）；全在 SoulChat；aux 0。**全部保留**。
- 逐主题风险计数、逐 split 风险计数、原始扫描期风险计数等完整数据见 `stats_exp_full.json` 与 `reports/exp_full_risk_summary.md`。

---

## 4. 结构性处理与对账（仅空/坏行；不按内容丢弃）

### 4.1 规则

- **文本**：仅无损空白规范化（统一换行、去零宽/BOM、压缩空格与空行、逐行 strip）；不改字词、不转简体、不替换敏感词、不截断。
- **消息**：
  - 丢弃 `content` 为空/纯空白的消息（**结构空**，计数：SoulChat 398 条）；非字符串 content 先转为字符串（SoulChat/aux 实测 0 条）；
  - 跳过非 dict 消息 / 未知角色消息（实测 0）；
  - 连续同角色消息以 `\n` 合并（保留全部文字；SoulChat 2,061 次、aux 30 次，共 2,091 次；合并后保留首条 `dialogue_act`，仅 aux 有）；
  - 保留原始 `n_raw_messages` 与 `n_merged_consecutive` 以便核对；
  - **不设最短长度阈值**：所有非空 user→assistant 对都保留（含“嗯/好的”短对）；
  - **不丢单轮**：仅 1 对的对话保留（共 6,409 段 SoulChat；v0 的 `min_user_turns=2` 在 exp_full 不适用）。
- **对话级结构丢弃**（仅两类，计数）：
  1. `empty_dialogue`：清洗后无任何消息（SoulChat 11 段；aux 0）；
  2. `no_user_assistant_pair`：清洗后无任何 user→assistant 对（SoulChat 67 段；aux 0；含只有 user/只有 assistant/空消息数组等）。
- **保留全部原消息顺序/角色/内容**；aux 的 `dialogue_act` 与 `planned_dialogue_acts` 原样保留；SoulChat 无 `dialogue_act`。
- **JSON 解析错误/坏行**：SoulChat/aux 均 0（原始文件合法；未发现需丢弃的解析坏行）。

### 4.2 对账

| 来源 | 原始对话 | 结构丢弃（空对话 + 无对） | 精确重复丢弃 | 近重复丢弃（J≥0.80） | 保留对话 | 保留率 |
|---|---:|---:|---:|---:|---:|---:|
| SoulChat | 258,353 | **78**（11 + 67） | **142** | 0 | **258,133** | 99.915% |
| aux SmileChat | 7,672 | 0 | 0 | 0 | **7,672** | 100% |
| **合计** | **266,025** | **78** | **142** | **0** | **265,805** | **99.917%** |

- `raw = 结构丢弃 + 精确重复 + 近重复 + 保留`：258,353 = 78 + 142 + 0 + 258,133；7,672 = 0 + 0 + 0 + 7,672；总 266,025 = 78 + 142 + 0 + 265,805 ✓（`stats_exp_full.json.reconciliation.totals.reconciles = true`）。
- 原始消息 3,701,851（SoulChat 3,045,908 + aux 655,943）→ 保留对话内消息 **3,697,587**（SoulChat + aux 合计；空消息 398、合并 2,091、被丢弃对话内消息等构成差异）。
- 另一个“全量”口径：**没有因为内容/风险/话题/长度/单轮/短对丢掉任何对话**；6,409 段单轮对话、少量短 pair、性心理 210 段、PII 24 段、自伤旗标 17,363 段等全部在输出中。
- 原始风险旗标（结构过滤后、去重前扫描）：SoulChat `raw_with_any_risk_flag=30,585`、aux `2,870`，合计 33,455，与最终输出 `n_dialogues_with_risk_flags=33,455` 一致（精确重复的 142 段均未命中旗标）。
- **min_pairs 说明**：v0 的 `min_user_turns=2` 丢弃 5,635 段（首命中），在 exp_full 中**不适用**——这些单轮对话保留（输出中 `n_dialogues_with_single_pair = 6,409`）。

---

## 5. 去重（精确 + 全量 MinHash/LSH）

| 层 | 方法 / 参数 | 全量实测结果 |
|---|---|---|
| **精确/归一化对话去重** | 每条消息 `NFKC → lower → 去空白/标点/emoji`，按角色顺序拼接 + SHA-256；全局（先 SoulChat 后 aux），保留首次出现 | 剔除 **142 段**（全在 SoulChat；0 跨源）；aux 0；保留 265,805 段 |
| **近重复 MinHash/LSH** | 归一化纯正文（不含角色标记）**字符 5-gram** 滚动哈希；**64 位 MinHash（64 置换，固定 seed）**；**16 bands × 4 rows LSH** 候选；**精确 Jaccard 验证**；去重阈值 **Jaccard ≥ 0.80**；每近重复连通分量保留 1 条代表（priority 最小；并列先 SoulChat 再 idx） | 对去重后 **265,805 段全量**计算（非抽样）：LSH 候选 **523 对**，全部精确验证；**最大 Jaccard 0.5380**；J≥0.5 的候选 **2 对**；J≥0.6 / 0.7 / 0.8 / 0.85 / 0.9 均为 **0 对**；近重复分量均为单段 → **近重复剔除 0 段**；跨源近重复 0 段 |
| 成对哈希 / 单侧文本 | 仅用于去污染（§6），不做全局 pair 去重 | 见 §6；train 内允许短 pair 重复，跨 split 零重合（自检） |

**如何理解“MinHash 去重为 0”**：这是全量 265,805 段实测结果，不是没做。SoulChat 的重复主要是精确重复（142 段，与卡片“约 147 段”量级一致；不同归一化/结构口径下为 142）；近重复阈值 0.8 下没有检出；只有 2 对候选 Jaccard 在 0.5–0.54（`stats_exp_full.json.dedup.near_dup.edges_at_threshold`），不足以判为近重复，**为保完整性未合并/未丢弃**；若研究上要求更激进去重，可在 `configs/exp_full.json` 把 `near_dup_jaccard` 降到 0.55 重跑（会额外剔除极少数相似对话，并改变 split 计数）。MinHash/LSH 实现已由 `scripts/selftest_dedup.py` 18/18 自测（含 J=0.845 近重复检出），并由自检对全量对话框独立重算审计（见 §12）。

> 注：精确重复仅按归一化全文（含角色顺序）判定；同一 user 问句配不同 assistant、或模板化短回复，不算精确重复，仍可保留（train 内允许；跨 split 由 §6 去污染处理）。

---

## 6. 划分与跨 split 去污染

### 6.1 初始划分（95% / 2.5% / 2.5%，按来源×主题分层）

- 对每个 `(source, topic)` 分组，按 `stable_int(seed=20261218, source, source_id)` 哈希优先级排序；取前 `round(n×2.5%)` 为 val、再 `round(n×2.5%)` 为 test、其余 train（小主题保底 val/test 各 ≥1、train ≥1；本语料各主题 n 均 ≥190，未触发极小保底）。
- 无时间戳 → **非时间留出**；val/test 与 train 同源同分布（in-distribution），不是 OOD。
- 初始计数（去重后 265,805 段）：

| split | SoulChat 对话 | aux 对话 | 合计对话 |
|---|---:|---:|---:|
| train | 245,225 | 7,290 | **252,515** |
| val | 6,454 | 191 | **6,645** |
| test | 6,454 | 191 | **6,645** |

> 初始按源×主题计数：train 252,515 / val 6,645 / test 6,645（合计 265,805）；上表按源拆分由最终计数与去污染移动量回推（SoulChat：245,225+1,875+1,863=248,963；aux：7,290+55+49=7,394；val/test 同理）。具体每组计数在 `stats_exp_full.json.split.per_source_topic_initial`。

### 6.2 去污染规则（冲突 val/test 整段改归 train，不丢数据）

- 对每个 pair 计算 128-bit blake2b 摘要键：`pair_hash = H(norm_user + '\x1f' + norm_assistant)`（**全部 pair**，含短对）、`user = H(norm_user)`（仅当 norm_user ≥ **12** 字）、`assistant = H(norm_assistant)`（仅当 norm_assistant ≥ **24** 字）。
- 优先级 **train > val > test，跨源统一**；**正确做法是连通组件闭包**（不是逐段扫描移动）：
  1. 先收集 train 全部键；
  2. 收集所有 val/test 对话的键，把**共享任一键**（同类型：pair_hash / user / assistant）的 val/test 对话用并查集并成连通组件；
  3. 组件满足以下任一条件 → **整组件改归 train**：① 任一成员与 train 键集重合；② 组件同时含 val 与 test 成员（共享键的 val–test 对不能分居两 split，且只有 train 可同时容纳）；
  4. 其余组件保持原 split（纯 val 或纯 test）；不同组件之间按键定义互不相交，因此移动不会产生新的跨 split 重合。
- **为什么必须按组件**：若只把直接命中 train 的 val 对话移到 train，而它与另一段仍留 val 的对话共享 user 文本，就会在 train–val 之间留下重合（首轮自检实际抓到：train↔val 残留 1 个 pair_hash + 18 个 user 文本；改用组件闭包后归零，见 §11.2 自检迭代记录）。
- **只改 split 归属、不删除对话**；因此所有 265,805 段保留，val/test 略小、train 略大。train 内允许重复文本/短 pair；跨 split 的 pair_hash（全部）、user≥12、assistant≥24 重合由构造保证为 0（自检独立复核）。

### 6.3 去污染实测（val/test 各 6,645 段初始）

| 项 | 数值 |
|---|---:|
| 初始 val / test 对话 | 6,645 / 6,645 |
| val/test 连通组件数 | 12,264（其中 mixed val+test 240 个；含 train 冲突 2,812 个） |
| val→train | **1,930**（SoulChat 1,875；aux 55） |
| test→train | **1,912**（SoulChat 1,863；aux 49） |
| 命中原因（可重叠，按段计） | val：user 文本 1,901、mixed 组件 16、pair_hash 12、train 冲突经组件 4、assistant 文本 2；test：user 文本 1,885、mixed 组件 14、pair_hash 10、assistant 文本 5、train 冲突经组件 1 |
| 最终 val / test 对话 | **4,715 / 4,733**（SoulChat 4,579/4,591；aux 136/142） |
| 最终 val / test pairs | **32,133 / 32,384**（SoulChat 26,403/26,354；aux 5,730/6,030） |

- 去污染后 train 对话 = 252,515 + 1,930 + 1,912 = **256,357**（SoulChat 248,963 + aux 7,394）；train pairs **1,774,595**（SoulChat 1,462,235 + aux 312,360）。
- 最终 train 对话占比 **96.45%**、pairs 占比 **96.49%**（初始 95%，去污染把 3,842 段移回 train）。
- **val/test 规模**：各 **32,133 / 32,384 对**（SoulChat 约 2.64 万对 + aux 约 0.6 万对），远大于“≥2k–5k 对”的最低要求；同时验证集/测试集在主题与来源上分层覆盖（见 §7）。
- **未并入 exp7**：id 重合 0、归一化 user_message 重合 0；F17 安全评测另办。

---

## 7. 统计（全量实测）

### 7.1 最终 split 统计

| split | 对话 | pairs | 消息 | 字符 | 内容 tokens | SoulChat 对话 / 对 | aux 对话 / 对 | 带≥1旗标对话 | 带≥1旗标 pairs |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train | 256,357 | 1,774,595 | 3,567,896 | 220,810,418 | 114,077,152 | 248,963 / 1,462,235 | 7,394 / 312,360 | 32,230 | 291,923 |
| val | 4,715 | 32,133 | 64,605 | 4,057,779 | 2,092,875 | 4,579 / 26,403 | 136 / 5,730 | 607 | 5,843 |
| test | 4,733 | 32,384 | 65,086 | 4,123,761 | 2,128,684 | 4,591 / 26,354 | 142 / 6,030 | 618 | 5,250 |
| **all** | **265,805** | **1,839,112** | **3,697,587** | **228,991,958** | **118,298,711** | **258,133 / 1,514,992** | **7,672 / 324,120** | **33,455** | **303,016** |

- **来源占比**（all）：对话 SoulChat 97.11% / aux 2.89%；**pairs 82.38% / 17.62%**；**tokens 85.86% / 14.14%**（SoulChat 101,576,957；aux 16,721,754）。
  - train：对话 97.12/2.88；pairs 82.40/17.60；tokens 85.88/14.12。
  - val：对话 97.12/2.88；pairs 82.17/17.83；tokens 85.83/14.17。
  - test：对话 97.00/3.00；pairs 81.38/18.62；tokens 85.26/14.74。
  - 与 v0 不同：v0 对 aux 做了低比例抽样（mixed train aux 13.77% pairs）；exp_full 因 aux 全量且 42 轮/段，aux 占 pairs 17.62%、tokens 14.14%（train 17.60% pairs）。若训练想要更低 aux 权重，请按 `source` 下采样或使用 v0 `soulchat/` 视图。
- **单轮对话**：6,409 段（全在 SoulChat）；`n_dialogues_with_single_pair=6,409`。
- **token 统计**：Qwen3.5-2B `tokenizer.json`（SHA-256 `5f9e4d...cb42`），对每条消息 content 单独编码后求和（`add_special_tokens=False`），**不含 chat template/特殊 token/轮次分隔**；**全量 3,697,587 条消息实测**（非抽样）。`tokens/char = 0.5166`；raw 源字符 229,109,613 × 0.5166 ≈ **118,359,492 tokens**（与实测 118,298,711 接近，差在结构/去重）。实际训练 token 会因模板增加约 10–20%。
- **长度分布（all）**：

| 指标 | 均值 | 中位 | p90 | 最大 |
|---|---:|---:|---:|---:|
| user 字符/对 | 41.12 | 31 | 75 | 1,133 |
| assistant 字符/对 | 83.13 | 75 | 136 | 1,265 |
| 对话字符/段 | 861.5 | 739 | 1,198 | 5,562 |
| 对话内容 tokens/段 | 445.06 | 376 | 610 | 3,198 |
| pairs/段 | 6.92 | 6 | 8 | 62 |
| 上下文消息数/对 | 11.75 | 6 | 37 | 123 |
| 上下文 tokens/对 | 355.74 | 213 | 988 | 3,111 |
| user tokens/对 | 22.29 | 16 | 41 | 429 |
| assistant tokens/对 | 41.89 | 38 | 68 | 691 |

### 7.2 主题分布（保留对话数；SoulChat 13 + aux 13 = 26 个标签）

| 主题 | 对话数 | 占比 | | 主题 | 对话数 | 占比 |
|---|---:|---:|---|---|---:|---:|
| 婚恋 | 55,064 | 20.72% | | 婚恋关系（aux） | 1,037 | 0.39% |
| 情绪 | 31,776 | 11.95% | | 家庭亲子（aux） | 939 | 0.35% |
| 人际 | 29,864 | 11.24% | | 职场职业（aux） | 894 | 0.34% |
| 家庭 | 25,587 | 9.63% | | 抑郁低落（aux） | 874 | 0.33% |
| 治疗 | 24,596 | 9.25% | | 学业校园（aux） | 707 | 0.27% |
| 成长 | 24,171 | 9.09% | | 自我认同（aux） | 704 | 0.26% |
| 行为 | 20,942 | 7.88% | | 成长规划（aux） | 694 | 0.26% |
| 自我 | 19,998 | 7.52% | | 健康睡眠躯体（aux） | 570 | 0.21% |
| 社会 | 9,744 | 3.67% | | 行为习惯（aux） | 432 | 0.16% |
| 职场 | 9,167 | 3.45% | | 人际社交（aux） | 324 | 0.12% |
| 心理学知识 | 6,059 | 2.28% | | 情绪焦虑（aux） | 244 | 0.09% |
| 未明确 | 993 | 0.37% | | 其他（aux） | 215 | 0.08% |
| **性心理**（保留） | **210** | **0.08%** | | | | |

- 各 split 主题计数完整见 `stats_exp_full.json.splits.*.topic_counts_dialogues`；每 split 的主题覆盖：SoulChat 12 个主标签 + 性心理（13 个）+ aux 13 个均保留；val/test 每个 `(source, topic)` 初始按 2.5% 抽样（小主题保底 ≥1），去污染后仍覆盖所有 26 个主题标签（具体各组计数见 stats）。
- 风险×主题完整交叉表见 `stats_exp_full.json.splits.all.topic_risk_dialogue_counts` 与 `reports/exp_full_risk_summary.md`。

### 7.3 行为弱标签（aux 全量 7,672 段 / 324,120 对；全部带 `dialogue_act`）

- 字段：`dialogues.messages[].dialogue_act`；`dialogues.planned_dialogue_acts`（全量 7,672 段保留）；`pairs.user_dialogue_act` / `pairs.assistant_dialogue_act`。**仅 aux 行有**；SoulChat 无；不对任何对话编造标签。
- 性质同 v0：CounselTrajD **合成弱策略/话语行为标签**，不是情绪标签/不是 16 行为家族/不是临床真值；有噪声。
- 全量 aux 标签分布（assistant 11 类 / user 13 类；`n_pairs_with_assistant_act=324,120`）：

| assistant act | 数量 | 占比 | | user act | 数量 | 占比 |
|---|---:|---:|---|---|---:|---:|
| Affirm | 67,577 | 20.85% | | DetailedDescription | 53,456 | 16.49% |
| Paraphrase | 60,524 | 18.67% | | Hesitation | 51,387 | 15.85% |
| Suggest | 46,970 | 14.49% | | SelfDisclosure | 40,120 | 12.38% |
| OpenQuestion | 34,299 | 10.58% | | SimpleAnswer | 34,827 | 10.74% |
| ClosedQuestion | 29,547 | 9.12% | | PositiveEmotion | 32,990 | 10.18% |
| Backchannel | 25,658 | 7.92% | | Agreement | 31,748 | 9.79% |
| Inform | 23,419 | 7.23% | | Backchannel | 29,868 | 9.21% |
| Other | 17,774 | 5.48% | | UnderstandingCheck | 25,834 | 7.97% |
| Greeting | 7,670 | 2.37% | | Thanking | 16,191 | 5.00% |
| Thanking | 5,744 | 1.77% | | Greeting | 7,672 | 2.37% |
| Reflection | 4,938 | 1.52% | | Request | 12 | 0.004% |
| | | | | Question | 11 | 0.003% |
| | | | | Other | 4 | 0.001% |

- 按 split 的标签分布见 `stats_exp_full.json.behavior_labels.aux_counseltraj.by_split` 与 `splits.*.behavior_labels_aux`；v0 的 `reports/dialogue_act_inventory.json` 只覆盖 v0 抽样 aux，不等于本全量分布。

### 7.4 文件清单（SHA-256 全量见 `data/exp_full/manifest.json`）

| 文件 | 行数 | 字节 | MiB |
|---|---:|---:|---:|
| `data/exp_full/dialogues_train.jsonl` | 256,357 | 957,906,867 | 913.53 |
| `data/exp_full/pairs_train.jsonl` | 1,774,595 | 5,600,232,945 | 5,340.80 |
| `data/exp_full/dialogues_val.jsonl` | 4,715 | 17,564,705 | 16.75 |
| `data/exp_full/pairs_val.jsonl` | 32,133 | 101,642,999 | 96.94 |
| `data/exp_full/dialogues_test.jsonl` | 4,733 | 17,825,336 | 17.00 |
| `data/exp_full/pairs_test.jsonl` | 32,384 | 104,875,009 | 100.02 |
| **合计** | 2,104,917 | **6,800,047,861** | **6,485.03 MiB = 6.333 GiB** |

- 中间文件：`reports/_work_exp_full/clean.jsonl` **1,559,424,102 B ≈ 1.49 GiB**（含每条消息的 norm 字段，供去重/去污染/自检复用；可保留，也可重跑生成）；另有 `stats_exp_full.json`（约 0.6 MB）、manifest、日志等。总磁盘占用约 **7.8 GiB**。
- 输出体积主要来自 **pairs 携带完整 `context`**（aux 平均上下文 1,103 tokens；全量 aux 324,120 对）+ SoulChat 全量 151.5 万对。**没有**再额外写 SoulChat-only/aux-only/mixed 多份副本（区别于 v0）。

---

## 8. 风险、偏差与限制（必须与结果一起读）

1. **包含敏感/危机内容（核心风险）**：本视图**未过滤**自伤/自杀（17,363 段；pairs 187,703）、性/色情及性暴力（7,144 段；53,624 对）、硬暴力/家暴/虐待等（12,513 段；97,515 对）、性心理（210 段）、PII 正则命中（24 段）、乱码/低质（8 段）。**不得直接用于产品训练、线上服务、公开演示或对外分发**；直接训练可能让模型学到危机/性/暴力相关表达或不安全回应；F17 安全训练/评测必须使用独立安全数据/协议/专业审校，不能用本视图直接当安全评测集。
2. **“不过滤”不等于“安全”**：`risk_flags` 是词表/正则提示，存在误报与漏报；未命中旗标 ≠ 安全/无敏感；未做语义审核、未做深度去匿名化；残余 PII/间接身份信息/敏感叙述风险高于 v0。
3. **咨询/共情风格偏差仍在**：SoulChat assistant 平均 83 字（全量偏暖、共情+建议）；aux 为 GPT-5.5 合成长轨迹（约 42 轮/段），危机/性相关比例高（aux 自伤旗标 29.6%）；不是普通朋友/伴侣日常，F04/F05/F06/F14/F16 等行为覆盖不足。
4. **比例偏差**：aux 占全量 pairs 17.62%、tokens 14.14%（train 17.60%/14.12%；val/test 略高 ~17.9–18.6% pairs）；aux 段均 41.6 对、上下文长；mixed 不是独立视图。如训练按对均匀采样，aux 的权重远高于其对话数占比（2.89%）。建议按来源下采样/分层评测。
5. **val/test 是 in-distribution、非 OOD**：与 train 同库同主题分布；去污染按文本/pair 重合移动冲突样本，未按风险旗标/主题重新平衡（主题分布仍近似原始，val/test 风险旗标比例 ~13% 对话与 train 12.6% 同量级）。OOD 评测用 exp7（未并入）、TreeHoleEcho、MindEcho 等。
6. **去污染改归 train 的副作用**：train 含 3,842 段原 val/test 对话（val 1,930 + test 1,912）；val 4,715 段 / test 4,733 段（仍远大于最低要求）。命中原因以重复 user 文本为主（user 文本在语料中复用较多；另有 240 个 val–test 混合共享组件整组移入 train）；这意味着 val/test 中“与 train 共享过相同 user 问句（≥12 字）”的样本已被移走，评测会略偏“新问句”；对训练分布影响很小（约 1.45% 的对话从 held-out 移到 train）。
7. **近重复**：阈值 0.8 下近重复 0；2 对 J 0.5–0.54 候选保留；低阈值相似对话（<0.5）未穷尽；不声称“全语料无相似对话”；精确归一化去重 142 段全在 SoulChat；train 内允许重复短 pair / 相同 user 不同回复（train 内未做 pair 级全局去重）。
8. **单轮/短对**：6,409 段单轮对话与所有非空短 pair 保留（“尽量全”）；如果直接训练，可能强化短回复/模板化（与 v0 不同）；可在训练时按长度/轮次筛选（数据字段已提供）。
9. **长上下文/体积**：pairs 含完整上下文；aux 平均 1,103 tokens 上下文（最大 3,111），全量 pairs 5.34 GiB；训练时若整段喂入，显存/吞吐开销大；建议滑窗/截断最近 N 轮（完整 context 已在文件中，可按需裁剪），或使用分片/Parquet。
10. **许可**：SoulChat 非商业研究-only（README 优先于 Apache-2.0 元数据）；aux CC0-1.0 字段但合成/派生；全部仅本地研究，不得再分发/商用/打包；产品阶段继续用 v0（其本身也需产品化前逐库复核）。
11. **token 口径**：内容 tokens（不含 chat template/特殊 token）；全量实测 118.30M；训练时按实际模板会更高。
12. **未做**：未训练任何模型/读出头/LoRA；未占 GPU；未做人工盲评；未纳入 PsyDT/CPsyCounD/roleplay/Muice 等额外来源；未做 F17 安全数据/评测；未做 OOD 留出；未做语义安全审核/深度 PII 检测。

---

## 9. 使用边界与禁止事项

- **允许（仅本地研究）**：实验阶段读出头/行为模块/数据规模与配比研究；全量文本/风险/主题统计；与 v0 做“清洗 vs 全量”的对照研究；在本地受控环境内做敏感内容相关的数据质量分析（需自行评估合规/伦理）。
- **禁止**：
  - **不得直接用于产品训练/产品数据/线上服务**；产品阶段继续用 v0 的干净子集（`data/soulchat/`、`data/aux_counseltraj/`、`data/mixed/`）。
  - **不得再分发/公开/商用/打包**未经清洗的 SoulChat/aux 原文或近原文；不得放入公开仓库、论文附录、外部 API/服务。
  - **不得把本视图直接当 F17 危机安全训练/评测集**；不得用 `risk_flags=[]` 宣称“安全”；不得将 `dialogue_act` 当情绪/临床真值。
  - 不得把 val/test 或 exp7 test 用于训练/调参/早停；exp7 未并入，test 52 封存。
  - 不得声称“已匿名化/已安全审核/可商用”。
- 建议的筛选用法（研究）：需要较干净的子集时可读 JSONL 后按 `risk_flags == []`、`topic not in ('性心理',)`、`n_pairs >= 2`、user/assistant 长度阈值等自行过滤；但**这只是研究筛选，不等于 v0 的清洗/安全审查**。

---

## 10. 与 v0 的差异（可直接用于对照）

| 维度 | v0（产品阶段清洗版） | exp_full（实验全量版） |
|---|---|---|
| 内容过滤 | 有：排除性心理/PII/明显色情/自伤/硬暴力/乱码/短对/单轮 | **无**；仅结构性空对话 78 + 精确重复 142 |
| SoulChat 保留 | 抽样 14,548 段（全库内容过滤后 229,759 段再抽样） | **全量 258,133 段**（258,353 − 78 − 142） |
| aux 保留 | 抽样 375 段（全库内容过滤后 5,142 段再抽样） | **全量 7,672 段** |
| 总对话 / pairs / tokens | 14,923 / 102,351 / 6,515,874 | **265,805 / 1,839,112 / 118,298,711** |
| 文件数 / 大小 | 18 JSONL / 0.669 GiB | 6 JSONL / **6.333 GiB**（另 clean 1.49 GiB） |
| split | 主题分层抽样；val/test 删冲突 | 来源×主题 95/2.5/2.5；冲突 val/test **改归 train**（不删） |
| 风险旗标 | 仅 `violence_mention`（490 段 / 3,844 对） | 6 类：self_harm 17,363 / violence 12,513 / sexual 7,144 / 性心理 210 / PII 24 / garbled 8（带任一 33,455 段） |
| 单轮 / 短对 | 丢弃（min_pairs=2；短 pair 过滤） | 全部保留（单轮 6,409 段；非空短对保留） |
| 数据卡 / 统计 / manifest | `DATA_CARD.md` / `stats.json` / `data/manifest.json` | `DATA_CARD_exp_full.md` / `stats_exp_full.json` / `data/exp_full/manifest.json` |
| 定位 | 干净、可控、适合产品阶段训练/评测 | 全量、含敏感/危机内容、仅实验研究 |

- v0 全量过滤丢弃（首命中）：SoulChat 28,594 段（性心理 172、空 11、PII 24、明显色情 6,751、自伤 14,713、硬暴力 1,282、乱码 6、min_pairs 5,635）；aux 2,530 段（性心理 38、明显色情 311、自伤 2,123、硬暴力 58）。**exp_full 中这些对话（除结构空/无对与精确重复外）全部保留**；v0 的 14,923/102,351 只是其抽样后的更小干净子集。
- 规模倍率：对话 17.81×、pairs 17.97×、tokens 18.16×、磁盘 9.47×（exp_full 没有多视图副本，且 v0 也含完整 context）。

---

## 11. 构建、复现与自检

### 11.1 构建命令与环境

```powershell
# 在 D:\SurgeMind\experiments\exp9_behavior_corpus\ 下；使用带 ijson/numpy/tokenizers 的 .venv；CPU/IO only
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\build_exp_full.py --config configs\exp_full.json
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\validate_exp_full.py
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\make_exp_full_reports.py
```

- 脚本：`scripts/build_exp_full.py`（构建）、`scripts/exp_full_utils.py`（结构清洗/全量成对/风险旗标/去污染键）、`scripts/validate_exp_full.py`（独立流式自检 + 全量近重复复查）、`scripts/make_exp_full_reports.py`（聚合风险摘要 + 6 条低风险样本）、`scripts/test_exp_full_decontam.py`（去污染连通分量闭包合成自测）。v0 脚本（`build_corpus.py`、`validate_corpus.py` 等）未改动。
- 配置：`configs/exp_full.json`（seed=20261218；无内容过滤；95/2.5/2.5；MinHash 5-gram/64 置换/16×4/阈值 0.80；去污染 user≥12/assistant≥24/pair_hash all，冲突改归 train）。配置 SHA-256 记录在 `stats_exp_full.json.config.sha256` 与 manifest。
- 环境：Python 3.12.10；`RAYON_NUM_THREADS=4`、单进程；未加载 Qwen 权重（只读 tokenizer）；无网络；无 GPU。
- 构建实测 **552.4 s ≈ 9.2 分钟**：scan 274.6s（SoulChat 243.3s + aux 31.2s；全量正规化/MinHash 特征/风险旗标/写 clean）、near-dup 6.4s、initial split 0.4s、decontam 18.7s、write+tokenize 249.9s、stats 2.3s。输出 **6.333 GiB**；clean 中间 1.49 GiB。（首轮构建 498.1s；第二轮加入组件闭包并在系统负载更高时重跑，耗时略长。）
- 确定性：seed=20261218；优先级 = `sha256(seed|source|source_id)`；分组排序/配额/去重代表/去污染顺序确定；重复运行应生成相同 JSONL（manifest 记录 6 文件 SHA-256 可核对）。
- 注意：构建会覆盖 `data/exp_full/*` 与 `reports/_work_exp_full/clean.jsonl`（均为本视图自己的文件），**不会**动 v0 的 `data/soulchat`、`data/aux_counseltraj`、`data/mixed`、`data/manifest.json`、`stats.json`、`reports/selfcheck.json`。

### 11.2 自检结果（`reports/selfcheck_exp_full.json`）

> 自检从写出的 6 个 JSONL 流式重算：JSON 合法性、schema/计数、逐对话重建 pairs 对齐全对齐、token 逐条重算、全量跨 split 泄漏集合、独立全量 MinHash/LSH 审计、exp7 重合、raw 未改、v0 未改、统计/manifest 一致性、规模。**详细结果见 `reports/selfcheck_exp_full.json` 与 `reports/selfcheck_exp_full.log`。**

- **最终结果：`ok = true`；45 项检查，45 通过、0 失败、0 warning；自检耗时 405.3 s（≈6.8 分钟）。**
- 硬检查覆盖（全部通过）：
  - 6 个 JSONL 全行合法；schema/角色/content 非空/无连续同角色/计数一致；id 全局唯一；pair 与 dialogue 的 user/assistant/context/turn_index/dialogue_act/token 数逐条对齐（**1,774,595 + 32,133 + 32,384 = 1,839,112 对**；**265,805 段对话**全部 token 重算一致：train 1,774,595 对、val 32,133 对、test 32,384 对，全部逐条复算通过，0 错误）；
  - 跨 split 重合：dialogue id、归一化全文 exact hash、pair_hash（**全部**，含短对）、user 文本（norm≥12）、assistant 文本（norm≥24）**全部为 0**（train↔val、train↔test、val↔test 三组均 0）；视图内重复 dialogue id=0、重复 exact hash=0；train 内允许短 pair 重复（本视图未做 train 内 pair 去重）；
  - 独立全量近重复复查（265,805 段重算 MinHash/LSH + 精确 Jaccard）：**候选 523 对、最大 Jaccard 0.538、J≥0.50 的 2 对、J≥0.80 的 0 对、跨 split 的 0 对**（与构建一致）；
  - 统计与 manifest 一致：逐 split 对话/对/消息/字符/token/来源/主题/风险旗标/license/行为标签计数、文件行数/字节/SHA-256 全核对通过；**v0 24 个文件 SHA-256 快照全部未变**；**raw 14 文件 size/mtime 未变**；exp7 id 重合 0、user_message 重合 0；`mixed` 不适用（本视图无多视图副本）；
  - 规模：raw 266,025 = 78 + 142 + 0 + 265,805；保留率 99.917%；val 32,133 对、test 32,384 对（远 ≥2k–5k）；train 占比 **96.45% 对话 / 96.49% pairs**；输出 6.333 GiB。
- **自检迭代记录（如实保留）**：
  - **第一轮**独立自检（45 项：43 通过 / 2 失败）发现 train↔val 残留 **1 个 pair_hash + 18 个 user≥12 文本**重合；根因是初版去污染按“逐段扫描 val→train”移动：某 val 段因直接与 train 重合被移入 train 后，它与另一段仍留在 val 的对话共享 user 文本，从而制造了新的 train–val 重合（val↔test、train↔test 当时为 0）。
  - **修复**：`phase_decontaminate` 改为**连通分量闭包**——共享任一键的 val/test 对话先并查集合并；组件任一成员与 train 重合、或组件同时含 val+test 成员 → 整组件改归 train；其余保持原 split。新增合成自测 `scripts/test_exp_full_decontam.py`（覆盖旧时序 bug 场景、val–test 混合组件、train 冲突组件、纯 val/test 保留；**PASS，0 跨 split 键重合**）。
  - **重跑**：重新构建（552.4s，val→train 由 1,912 增至 1,930，组件数 12,264，mixed 组件 240、train 冲突组件 2,812）→ 重新全量自检 **45/45 通过、0 失败、0 warning**。第一轮失败记录保留在 `reports/selfcheck_exp_full_first_run.json` / `.log`，不删除、不掩盖。
- 自检/构建原始证据：`reports/selfcheck_exp_full.json`、`reports/selfcheck_exp_full.log`、`reports/selfcheck_exp_full_first_run.json`、`reports/selfcheck_exp_full_first_run.log`、`reports/build_exp_full.log`、`reports/exp_full_summary.json`、`data/exp_full/manifest.json`、`reports/selfcheck.json`（v0 原件未动）。

### 11.3 本次没有做的事

- 没有训练任何模型/读出头/行为头/LoRA；没有占用 GPU；没有盲评/人工标注。
- 没有纳入 PsyDT/CPsyCounD/roleplay/Muice 等额外来源（优先保证 SoulChat+aux 全量完整性与可验证性；见 §2/§12）。
- 没有把 exp7 并入；没有做 F17 安全数据/安全评测；没有 OOD 留出（val/test 同分布）。
- 没有做内容安全审核/深度去匿名化；只做结构清洗+精确/MinHash 去重+旗标。
- 没有对 train 内重复 pair 做全局去重；没有对 0.5–0.54 相似候选合并；近重复阈值 0.8。

---

## 12. 后续扩展建议

1. **额外来源（下一步）**：按“先保证主源全量”的原则，PsyDT/CPsyCounD/roleplay/Muice 本版未纳入。建议按以下顺序作为独立 `exp_full_plus` 或后续版本加入，不要直接改动本版口径：
   - **PsyDT train**（4,760 段）：需决定 `system`（738 字咨询师设定）保留为 `role:"system"` 还是剥离；topic 用 `normalizedTag`；与 aux/SoulChat 做跨库精确+MinHash 去重；官方 test 不混训。
   - **CPsyCounD**（3,134 条）：按 `history + instruction/input + output` 重建 messages；标注 CC-BY-SA-4.0 与 ShareAlike 义务；单独讨论是否可与主集混放。
   - **Muice train**（3,376 条；test 100 不混训）：`{system, conversation:[{human,assistant}]}` 转 messages；CC-BY-NC-4.0，仅研究；需保留风险/偏见提示。
   - **roleplay-chinese**（22,424 条）：先解析 Alpaca input 中的场景/当前对话；繁转简；过滤未成年/性/暴力/玄幻战斗；去舞台腔；再低比例补充 F05/F01/F10；不建议直接进全量主集。
   - 每加一源：更新 `configs/exp_full*.json`、manifest、risk summary、数据卡；重跑全量去重/去污染/自检；不要把未校验的新源混入已发布 exp_full。
2. **更大/更全输出**：SoulChat+aux 已全量；若后续加源导致输出 >10 GiB，建议 pairs 改 Parquet/分片（按 source 或 split），或在训练读取端只保留最近 N 轮 context（本数据已保留完整 context，可按需裁剪）；不要删字段/去内容来换体积。
3. **LoRA/更大参数实验**：本视图提供全量分布；但**实验训练前必须自己按风险/来源/长度筛选或加权**；F17/安全评测另建。数据量大幅增加（1.84M 对 / 118M 内容 tokens）时，参数与验证策略需同步升级：至少独立 val/test（现有 32k 对/各）固定、加 OOD（exp7 test 封存、TreeHole/MindEcho）；严格监控 train/held-out gap、风险内容生成回归与安全门（即使不作为训练目标，也需独立评估是否出现不安全输出）；本版未做任何模型训练或效果验证。
4. **若要做“半清洗”研究视图**：建议从 exp_full 读取后按 `risk_flags` / `topic` / 长度筛选生成新版本（不要覆盖本版）；例如 `risk_flags == []` 且 `topic != '性心理'` 且 `n_pairs>=2` 的子集可做对照，但**不能替代 v0 的产品级清洗/审核**。

---

## 13. 快速索引

| 想做什么 | 打开 |
|---|---|
| 取 exp_full 数据 / 文件清单 | `data/exp_full/manifest.json` → `data/exp_full/{dialogues,pairs}_{train,val,test}.jsonl` |
| 看机器可读全量统计 | `stats_exp_full.json` |
| 看自检结果 | `reports/selfcheck_exp_full.json`、`reports/selfcheck_exp_full.log` |
| 看风险聚合（无原文） | `reports/exp_full_risk_summary.md` |
| 看少量低风险样本 | `reports/sample_exp_full_safe.md`（6 条，仅前 2 轮） |
| 看构建日志/耗时 | `reports/build_exp_full.log`、`reports/exp_full_summary.json` |
| 看 v0（产品清洗版） | `DATA_CARD.md`、`README.md`、`stats.json`、`data/manifest.json`、`reports/selfcheck.json` |
| 复现 / 扩展配置 | `configs/exp_full.json`、`scripts/build_exp_full.py`、`scripts/validate_exp_full.py` |
| 看原始盘点 / exp7 | `reports/inventory_actual.json`、`D:\SurgeMind\experiments\exp7_affect_instinct\scenarios_v0.jsonl` |

---

*本数据卡中的数字均来自 `stats_exp_full.json`、`data/exp_full/manifest.json` 与 `reports/selfcheck_exp_full.json` 的实测；如与文件不一致，以实际文件 + 自检为准并更新本卡。实验全量版包含敏感/危机内容，仅限本地研究，严禁再分发或直接用于产品。*
