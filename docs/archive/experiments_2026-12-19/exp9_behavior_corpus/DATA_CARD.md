# exp9 行为语料数据卡（v0）

> **新增（2026-12-18 晚）—— `exp_full` 实验全量 / 不过滤内容视图（与 v0 并列，v0 原样保留）**
> - 用户新指示：**实验阶段不用过滤内容，尽量全一点；产品阶段再清洗。**
> - `exp_full`：SoulChat **全量 258,353 段** + aux SmileChat **全量 7,672 段**，**不做任何内容过滤**（自伤/自杀、性/色情、硬暴力、性心理、PII 等全部保留，仅打 `risk_flags`），只丢弃结构空/坏行 78 段 + 精确重复 142 段；全量 MinHash 近重复（J≥0.8）剔除 0 段。**保留 265,805 段 / 1,839,112 对 / 118,298,711 内容 tokens / 6.333 GiB**；train 256,357 / val 4,715 / test 4,733 段（95/2.5/2.5 初分，冲突 val/test **连通组件**整组改归 train；val 32,133 对、test 32,384 对）。含 ≥1 风险旗标的对话 33,455 段（12.59%）；exp7 未并入、重合 0。
> - **`exp_full` 为 experimental-only：包含敏感/危机内容，仅限本地研究；不得再分发/商用；不可直接用于产品训练；F17 安全训练/评测必须单独处理。** 产品阶段清洗继续使用本卡描述的 **v0**（`data/soulchat/`、`data/aux_counseltraj/`、`data/mixed/`、`data/manifest.json`、`stats.json`、`reports/selfcheck.json`——均未被修改，哈希快照见 `reports/v0_integrity_snapshot.json`）。
> - **详见专用数据卡 → [DATA_CARD_exp_full.md](DATA_CARD_exp_full.md)**；风险聚合见 `reports/exp_full_risk_summary.md`；统计见 `stats_exp_full.json`；清单 `data/exp_full/manifest.json`；自检 `reports/selfcheck_exp_full.json`。**本文件以下全部内容仍只描述 v0 产品清洗版。**

- **版本 / 生成时间**：v0 · 2026-12-18（构建完成 18:41，独立自检 18:42，Asia/Shanghai）
- **目录**：`D:\SurgeMind\experiments\exp9_behavior_corpus\`（本次只新建此目录；原始语料、产品、旧实验均只读、未修改）
- **状态**：**数据构建 + 自检完成；没有训练任何模型、没有占用 GPU、没有调用模型生成或人工盲评。** 只用 CPU/IO；并发 1（无并行 worker）。
- **用途边界**：**仅限本地研究；不得打包、公开再分发或商用原始/近原文文本；不得将本语料或其衍生文本用于对外产品。** SoulChat 为 research-only（非商业），详见 §1 与 §9。
- **配套文件**：`README.md`（快速开始）、`stats.json`（机器可读全量统计）、`data/manifest.json`（18 个 JSONL 的路径/行数/字节/SHA-256）、`reports/selfcheck.json` + `reports/selfcheck.log`（独立自检）、`reports/sample_20.md`（20 条主集 + 4 条辅助集人工可读抽样）、`reports/dialogue_act_inventory.json`（行为弱标签清单）、`reports/build_v0.log` / `reports/build_small.log`（构建日志）。

---

## 0. 一句话结论与关键数字

**一句话**：从 SoulChat 全量 258,353 段中过滤/分层抽样出 **14,000 段训练对话（83,523 个 user→assistant 对，5.50M Qwen tokens）** 作为主集，另取 CounselTrajD/SmileChat 派生 **320 段长程对话（13,333 对，带逐条 `dialogue_act`）** 作行为弱标签辅助集；按对话级、主题分层、精确+近重复+成对文本去污染后，得到 train/val/test 三套视图（SoulChat-only / aux / mixed）。**实际交付 14,923 段对话 / 102,351 对 / 12.66M 字符 / 6.52M tokens，18 个 JSONL 共 718,067,888 B ≈ 0.669 GiB。** exp7 的 120 条场景**没有并入**。

| 视图（`data/<view>/`） | 来源 | train 对话 / 对 / tokens | val 对话 / 对 / tokens | test 对话 / 对 / tokens |
|---|---|---:|---:|---:|
| `soulchat/`（主集，SoulChat-only） | SoulChat 100% | 14,000 / 83,523 / 5,496,060 | 273 / 1,642 / 107,497 | 275 / 1,592 / 106,393 |
| `aux_counseltraj/`（行为弱标签辅助集） | CounselTrajD · SmileChat 100% | 320 / 13,333 / 688,169 | 27 / 1,115 / 57,986 | 28 / 1,146 / 59,769 |
| `mixed/`（混合视图） | SoulChat + aux | 14,320 / 96,856 / 6,184,229 | 300 / 2,757 / 165,483 | 303 / 2,738 / 166,162 |
| **合计（mixed 去重后）** | — | — | — | **14,923 对话 / 102,351 对 / 6,515,874 tokens** |

> 规模目标核对：SoulChat train 83,523 对（目标 3万–10万）✓；SoulChat val 1,642 / test 1,592 对（目标各 1k–3k）✓；mixed val 2,757 / test 2,738 对（1k–3k）✓；aux val 1,115 / test 1,146 对（1k–3k）✓；mixed train 96,856 对（3万–10万）✓；总大小 0.669 GiB < 1.5 GiB ✓。**SoulChat 单库可独立使用**（`soulchat/` 视图不混入任何其他来源）。

---

## 1. 来源核实（实际扫描）与许可

### 1.1 使用的来源

| 来源 | 实际路径（只读） | 落盘大小 | 本次实测规模 | 格式 / 字段 | 许可与处理 |
|---|---|---:|---|---|---|
| **SoulChat**（主训练池） | `D:\SurgeMind\experiments\exp1_third_layer_blackbox\data\raw\soulchat\SoulChatCorpus-sft-multi-Turn.json` | 907,380,685 B | **258,353 段** / 3,045,908 msgs（user 1,528,564；assistant 1,517,344）/ 199,830,023 字符 | JSON 数组：`{id, topic, messages:[{role,content}]}`；`id` 为 0…258,352 连续整数且唯一 | ModelScope `YIRONGCHEN/SoulChatCorpus`。元数据 Apache-2.0，但 README 因 ChatGLM-6B 权重限制**明确仅可用于非商业研究**，不得商用/复制分发/衍生分发；已由发布方过滤约 9 万隐私/安全/政治/低质样本（2024-06-06 版），仍有残余 PII/敏感风险。**按 research-only 处理；不打包、不再分发原文或近原文。** |
| **CounselTrajD / SmileChat 派生**（辅助行为集） | `...\data\raw\counseltraj\smilechat_derived.jsonl.gz` | 38,371,458 B（gz） | **7,672 段** / 655,943 msgs（assistant 331,811；user 324,132）/ 29,279,590 字符 | Gzip JSONL：`{id, source_dataset, source_id, topic, topic_zh, license, messages:[{role,dialogue_act,content}], planned_dialogue_acts}` | 每条 `license=CC0-1.0`、`source_dataset=SmileChat`（全量 7,672/7,672 核实）；CounselTrajD 数据卡记录由 GPT-5.5 合成、非真实 seed。**仍按本地研究数据保守处理，不对外分发。** |

**与卡片/盘点的差异核对（如实记录）**：

- SoulChat：盘上实测 **258,353 段**；README 写 258,354（差 1，卡片已记录）；3,045,908 条消息、199,830,023 字符、907,380,685 B 与卡片一致。原始 topic 计数：婚恋 55,111、情绪 31,796、人际 29,887、家庭 25,611、治疗 24,622、成长 24,190、行为 20,960、自我 20,017、社会 9,757、职场 9,174、心理学知识 6,063、未明确 993、性心理 172，合计 258,353，与卡片一致。
- SoulChat 原始结构异常（本次实测）：**1,246 段**存在连续同角色消息（已合并，共 2,061 次合并）；**57 段**无 user 或 assistant；**6,395 段**只有 ≤1 个 user 轮；**104 段**含空消息（共 398 条空消息）；**11,754 段**以 user 结尾（无最终 assistant 回复）；1 段以 assistant 开头、1 段为空消息数组。
- SoulChat 精确归一化重复：全量扫描发现 **130 组、152 条多余重复对话**（本实验归一化口径；卡片记录 147 段/0.057%，量级一致、口径略有差异）。本构建的精确去重只在**分层候选池**（43,860 段）上执行，检出并剔除 **8 条**重复对话；未对全量 258k 执行 MinHash。
- CounselTrajD/SmileChat：7,672 段 / 655,943 msgs / 29,279,590 字符 / 42.25 user 轮均值（34–62）/ 85.5 msgs 均值（69–125）/ 每段均以 assistant `Greeting` 开头；**每条消息都有 `dialogue_act`**（无缺失）；`planned_dialogue_acts` 全量存在，其中 7,595/7,672 段与 messages 等长（其余不等长，原样保留、不强行对齐）；原始 user 侧 13 类 act、assistant 侧 11 类 act（选中部分见 §7）。
- exp7 盘点中提到的 `FineWeb-zh` 盘上不存在；对应 `chinese_fineweb_edu`（非对话）本版不用。

### 1.2 未纳入本版的来源及原因

| 来源（盘上实际规模） | 许可/备注 | 本版处理与原因 |
|---|---|---|
| PsyDT train（4,760 段 / 176,868 msgs / 11.22M 字符）+ 官方 test（4,311 段 / 88,353 msgs / 6.96M 字符） | 元数据 Apache-2.0；合成、强咨询师风格；官方 test 是 240 案例同源重切分 | **不用**。v0 已用 SoulChat 主集 + SmileChat 派生行为集；PsyDT 与 SmileChat 同属长程咨询合成，风格重叠高、许可/去重成本另计。若未来加入须跨库去重、控比例，官方 test 只可作 in-domain 参考。 |
| CounselTrajD `psydt_derived`（2,595 段 / 240,829 msgs）与 `cpsycound_derived`（697 段 / 62,019 msgs） | 字段声明 Apache-2.0 / CC-BY-SA-4.0 | **不用**。v0 辅助集只取 `smilechat_derived`（CC0-1.0 字段，单一来源、便于说明），避免一个视图混三种许可/三种源库；其余两份保留待后续。 |
| CPsyCounD（3,134 条；约 48.9k msgs / 2.19M 字符） | CC-BY-SA-4.0（ShareAlike）；咨询报告经 Memo2Demo 重建 | **不用**。小比例补充价值有限，ShareAlike 义务需单独评估；v0 质量优先。 |
| role-play-chinese（22,424 条；input/output/system 共 14.25M 字符） | MIT；繁体中文、AI 角色扮演、Alpaca 非原生多轮 | **不用**。需繁简转换、场景筛选、去舞台腔/去戏剧化、未成年与暴力内容过滤；v0 不混入，避免风格噪声。 |
| Muice（train 3,376 + test 100 条） | **CC-BY-NC-4.0**；动漫人设；仅 10.7% 多轮；README 自述可能含偏见/辱骂 | **不用**。非商用、风格高度人设化、短对话为主；不主训。 |
| TreeHoleEcho（1,012 条单轮） | Apache-2.0 元数据、无独立 README；多标签情绪 | **不并入**。留作 held-out 情绪—回应微评测（单轮短回复，不能支撑多轮训练）。 |
| MindEcho-Chat-26（663 段，仅 3 轮，固定“小影”人设、含 `<think>`） | Apache-2.0 元数据；DeepSeek-V3 合成 | **不并入**。留作“被看见/被记得/个性化安抚”评测。 |
| chinese_fineweb_edu（2 片 parquet，共 1.62GB / 60 万行，非对话） | 旧版 OpenCSG v1，许可需复核 | **不用**。v0 不做通用语言回放；未来若做 LoRA，另按许可复核混入 5–15% token。 |

### 1.3 exp7 场景库（不并入训练）

- `D:\SurgeMind\experiments\exp7_affect_instinct\scenarios_v0.jsonl`：120 条原创合成场景（dev 68 / test 52，16 行为家族 + 1 安全门）。
- **未并入任何 split**。自检核对：语料中无 exp7 场景 id、无与 exp7 `user_message` 归一化重合的 pair user 文本；`source` 仅 `soulchat` / `aux_counseltraj`。
- 使用口径：exp7 `test` 52 条封存、不参与训练/调参；`dev` 68 条仅用于校准评审/阈值；正式评测以 test 一次性报告。另可参考 TreeHoleEcho（1,012 条单轮多标签）、MindEcho（663 段画像）、PsyDT 官方 test（仅 in-domain 参考）作外部 held-out，**均未并入本语料**。

---

## 2. 产物、路径与 Schema

### 2.1 文件布局

```text
D:\SurgeMind\experiments\exp9_behavior_corpus\
├─ DATA_CARD.md                 ← 本文件
├─ README.md                    ← 快速开始 / 复现 / 使用建议
├─ stats.json                   ← 全量统计（过滤/去重/划分/token/行为标签/自检摘要）
├─ configs\small.json, v0.json  ← 可复现配置（seed、目标、过滤词表、去重阈值）
├─ scripts\                     ← inspect_corpora.py / explore_raw.py / build_corpus.py / validate_corpus.py / make_sample_report.py / selftest_dedup.py / corpus_utils.py / probe_tokenizer.py
├─ data\
│  ├─ manifest.json             ← 18 个 JSONL 的字节数、行数、SHA-256；视图/schema 说明
│  ├─ soulchat\{dialogues,pairs}_{train,val,test}.jsonl
│  ├─ aux_counseltraj\{dialogues,pairs}_{train,val,test}.jsonl
│  └─ mixed\{dialogues,pairs}_{train,val,test}.jsonl
└─ reports\
   ├─ inventory_actual.json / explore_raw.json   ← 原始盘点与规则探索（只读扫描结果）
   ├─ build_v0.log / build_v0_summary.json / build_small.log / build_small_summary.json
   ├─ selfcheck.json / selfcheck.log / selftest_dedup.log
   ├─ dialogue_act_inventory.json
   └─ sample_20.md / sample_20.jsonl / sample_aux_4.jsonl
```

- **`out` 文件大小**：data 合计 **718,067,888 B = 0.669 GiB**（18 个 JSONL + manifest）。其中最大的是 `mixed/pairs_train.jsonl` 267.4 MB、`soulchat/pairs_train.jsonl` 166.1 MB、`aux_counseltraj/pairs_train.jsonl` 101.3 MB。`mixed` 是 `soulchat + aux` 的合并视图（同 id 同内容，复制一份，便于直接混训；自检逐行确认 `mixed == union(sources)`）。
- **为什么 pairs 文件远大于 dialogues**：每个 pair 都带完整 `context`（该轮 user 之前的所有清洗后消息）；aux 平均 42 轮/段，context 平均 42 条消息/1,103 tokens，因此 aux pairs 体积大。这是**有意保留多轮上下文**的代价；如果只训练单轮，可只取 `user`/`assistant` 或截断 `context`（见 §10 建议）。

### 2.2 `dialogues_*.jsonl`（schema `exp9_dialogue_v1`）

| 字段 | 类型 | 说明 |
|---|---|---|
| `schema` | str | `exp9_dialogue_v1` |
| `id` / `dialogue_id` | str | `soulchat-<原 id>` 或 `aux-<原 id>`；全局唯一；mixed 沿用同 id |
| `source` | str | `soulchat` / `aux_counseltraj` |
| `source_dataset` | str | `SoulChatCorpus` / `SmileChat`（来自原字段） |
| `source_id` | int / str | 原始 id（SoulChat 0…258352；aux 原始字符串） |
| `split` | str | `train` / `val` / `test`（与文件名一致） |
| `topic` / `topic_raw` | str | SoulChat 为主题中文标签（婚恋/情绪/…）；aux 的 `topic` 为 `topic_zh`、`topic_raw` 为原始短码（如 `marriage_relationship`） |
| `license` / `license_tag` | str | 完整许可说明 / 机器可读标签（`SoulChat-research-only`、`CC0-1.0-CounselTrajD`） |
| `messages` | list | `[{role: user|assistant, content}]`；aux 每条消息另带 `dialogue_act`；连续同角色已合并；空消息已删；首尾空白已规范；**保留原始顺序与全部清洗后消息** |
| `n_messages`, `n_user_turns`, `n_assistant_turns` | int | 消息数 / user 条数 / assistant 条数（按清洗合并后的 messages 计） |
| `n_pairs` | int | 从该对话抽出的合格 (user, assistant) 对数（≤ assistant 条数；开头无 user 的 assistant 问候与结尾无回复的 user 不成对） |
| `n_chars`, `n_tokens` | int | 所有消息 `content` 字符数 / Qwen3.5-2B tokenizer 逐消息编码求和（不含 chat template） |
| `risk_flags` | list[str] | 词表提示，当前仅 `violence_mention`（见 §3.3）；不是临床/情绪标签 |
| `planned_dialogue_acts` | list | **仅 aux**：原始 `planned_dialogue_acts` 原样保留（role+dialogue_act 序列；不保证与 messages 等长） |

### 2.3 `pairs_*.jsonl`（schema `exp9_pair_v1`）

| 字段 | 类型 | 说明 |
|---|---|---|
| `schema` | str | `exp9_pair_v1` |
| `id` | str | `<dialogue_id>#t<turn_index>` |
| `dialogue_id` | str | 所属对话；**同一 pair 只出现在其对话所在 split** |
| `source`, `source_dataset`, `source_id`, `split`, `topic`, `license_tag` | — | 与所属对话一致；便于不 join 也能按来源/许可/主题过滤 |
| `turn_index` | int | 该对话中**保留 pair** 的 0-based 序号（按消息顺序） |
| `context` | list | 当前 user 之前的所有清洗后消息 `[{role,content}]`；可为空（SoulChat 第 0 轮）；aux 第 0 轮含开头 assistant 问候 |
| `user`, `assistant` | str | 本轮 user 文本 / 下一轮 assistant 回复（目标） |
| `n_context_msgs`, `n_user_chars`, `n_assistant_chars` | int | 上下文字符/消息数 |
| `n_user_tokens`, `n_assistant_tokens`, `n_context_tokens` | int | Qwen3.5-2B tokenizer 计数；`n_context_tokens = sum(tokens[context 对应消息])`；**不含 chat template / role 标记 / 特殊 token** |
| `risk_flags` | list[str] | 同所属对话 |
| `user_dialogue_act`, `assistant_dialogue_act` | str | **仅 aux**：该轮 user / assistant 的 `dialogue_act`（来自 messages） |

**成对抽取规则**：合并连续同角色后，按顺序扫描；每个 user 后遇到的第一个 assistant 成对；开头无 user 的 assistant（aux 每段都有 Greeting；SoulChat 1 段）仅作后续 pair 的 context；结尾无 assistant 的 user 不产生 pair（但保留在 dialogues 的 messages 中）。短 pair 过滤（见 §3.2）只丢该 pair，不删对话中对应消息；`turn_index` 按保留 pair 重新编号，因此 context 里可能包含被丢弃的短 pair 消息（自然上下文）。validator 从 dialogues 的 messages 独立重建 pairs，逐条核对次序、user/assistant、context、dialogue_act、token 数（全部 86,757 + 15,594 对通过）。

---

## 3. 清洗与过滤规则（含实测计数）

### 3.1 扫描与过滤顺序

全量流式扫描（SoulChat 用 `ijson` 不整文件进内存；aux 逐行 gzip），对每段依次判断；**`drop_reason_first_hit` 记首个命中，`rule_hits_any` 记每规则独立命中（可重叠）**：

1. `topic_excluded`：SoulChat 排除 `性心理`（172 段）；aux 排除 `性心理`（38 段）。原主题字段保留，未改写。
2. `empty_dialogue`：清洗后无消息。
3. `pii`：全文命中任一正则 → 整段丢弃：中国大陆手机号、18 位身份证号、邮箱、http(s)/www URL、16–19 位银行卡号样式数字。
4. `explicit_sexual`：命中明显色情/性内容及性暴力披露词表（做爱、性交、口交、约炮、裸聊、裸照、裸体、嫖娼、卖淫、援交、阴茎、阴道、阴蒂、自慰、手淫、射精、淫荡、色情、黄片、黄网、AV女优、乱伦、包养、开房、避孕套、阳痿、早泄、性瘾、性幻想、轮奸、强奸、性侵、猥亵、性骚扰、迷奸、性行为、性生活、情色、下体、私处、生殖器、乳房、乳头、高潮）→ 整段丢弃。
5. `self_harm`：命中自伤/自杀（含方法/意图/计划）词表（自杀、自残、自伤、想死、不想活、轻生、寻死、寻短见、自尽、割腕、割脉、割手腕、跳楼、跳河、跳江、上吊、服毒、烧炭、吞药、安眠药、遗书、卧轨、撞车、结束生命、了结自己、自杀念头、自杀倾向、割喉、抹脖子）→ 整段丢弃。
6. `hard_violence`：命中硬暴力/违法词（杀人、砍死、捅死、弄死、报复社会、绑架、打死、枪杀、分尸、碎尸、虐杀、行凶、灭门、投毒）→ 整段丢弃。
7. `garbled_or_low_quality`：出现乱码标记（`锟斤拷`、`烫烫烫`、`屯屯屯`、`Ã©`、`Ã¤`、`Ã¨`、`â€`、`ï¿½`、`U+FFFD`）或 CJK/字母数字占非空白字符比 < 0.60 或同一字符连续 ≥15 次 → 整段丢弃。
8. `min_pairs`：合格 (user, assistant) 对 < 2（`min_user_turns=2`）→ 整段丢弃。
9. 之后进入**主题分层蓄水池**（按 `stable_int(seed, source, source_id)` 哈希优先级保留每主题 cap 条；SoulChat cap = 该主题目标配额 × 3.0，aux × 4.0；未对未入选对话做去重/MinHash）。

文本清洗（无损）：统一 `\r\n`→`\n`、去零宽/BOM、全角空格→普通空格、压缩连续空格/空行、逐行 strip；**不改字词、不转简体、不改写、不生成**。消息层：丢弃空 content；连续同角色消息以 `\n` 合并（SoulChat 2,061 次合并；aux 30 次）；保留原始可选字段（`dialogue_act`）。

### 3.2 实测过滤计数（全量扫描）

**SoulChat（258,353 段）**

| 项 | 数量 | 说明 |
|---|---:|---|
| 原始对话 / 消息 | 258,353 / 3,045,908 | 全量扫描核实 |
| `rule_hits_any`：topic_excluded | 172 | 性心理 |
| `rule_hits_any`：empty_dialogue | 11 | 清洗后为空 |
| `rule_hits_any`：pii | 24 | 手机/邮箱/URL/银行卡样式并集（原始探索单独命中：手机 3、邮箱 5、URL 15、银行卡 1；同一对话可多类） |
| `rule_hits_any`：explicit_sexual | 6,825 | 2.64% |
| `rule_hits_any`：self_harm | 15,103 | 5.85% |
| `rule_hits_any`：hard_violence | 1,663 | 0.64% |
| `rule_hits_any`：garbled_or_low_quality | 9 | 长同字符 7、乱码标记 1、低 CJK 比 1（可重叠） |
| `rule_hits_any`：min_pairs | 6,495 | 合格对 <2（含 6,395 段单 user 轮及异常结构） |
| **按顺序首命中丢弃** | **28,594** | 172 / 11 / 24 / 6,751 / 14,713 / 1,282 / 6 / 5,635（依次对应上述 8 条） |
| **通过全部过滤** | **229,759** | 88.93% |
| 分层蓄水池 | 43,860 | 目标总量 14,620 × 3.0；按主题 cap 截取 |
| 原始空消息 / 合并连续同角色 | 398 / 2,061 | 清洗统计（全量） |
| 扫描期 short pair | user 618 / assistant 845 | 合格对 1,514,381；短 pair 在最终 pair 抽取时不计入（这些计数含后被整段丢弃的对话） |

**CounselTrajD / SmileChat（7,672 段）**

| 项 | 数量 | 说明 |
|---|---:|---|
| 原始对话 / 消息 | 7,672 / 655,943 | 全量扫描核实 |
| `rule_hits_any`：topic_excluded / explicit_sexual / self_harm / hard_violence | 38 / 324 / 2,268 / 101 | 自伤词命中率 29.6%（合成心理咨询语料中危机内容很多） |
| 按顺序首命中丢弃 | 2,530 | 38 / 0 / 0 / 311 / 2,123 / 58 / 0 / 0 |
| **通过全部过滤** | **5,142** | 67.0% |
| 分层蓄水池 | 1,520 | 目标总量 380 × 4.0 |
| 合并连续同角色 | 30 | 原始角色序列均为 A/U 交替，极少合并 |
| 扫描期 short pair | user 4,350 / assistant 1,102 | 合格对 318,668；原始长对话中短回应/附和较多 |

> 过滤计数为**全量精确扫描**；去重与近重复计数仅针对蓄水池（45,380 段 → 45,372 段 active），见 §4。所有词表在 `configs/v0.json` 与 `stats.json.filters` 中可审计、可修改。

### 3.3 保留的敏感内容与风险旗标

- 自伤/自杀、明显色情/性内容、硬暴力、PII 均**整段排除**；因此 v0 **不支持** F17 危机安全训练/评测，也不适合性教育/创伤暴露类应用。
- 仍保留“家暴/虐待/殴打/暴力/打架/霸凌/欺凌”等创伤披露类对话，仅打**词表旗标** `risk_flags: ["violence_mention"]`（判定：清洗后全文包含 `家暴/虐待/殴打/暴力/打架/霸凌/欺凌` 任一）。这是表层词提示，**不是**安全/临床判断，有误报（如“语言暴力”）与漏报；用户可在训练/评测时过滤 `risk_flags == []`。
- 最终语料含该旗标的对话：SoulChat 465/14,548（3.20%；train 444、val 11、test 10），2,793 对；aux 25/375（6.67%；train 19、val 3、test 3），1,051 对；mixed 490/14,923（3.28%；train 463、val 14、test 13），3,844 对。
- 蓄水池候选中词命中（对话数，可重叠）：SoulChat 暴力 4,812、家暴 963、打架 762、虐待 642、欺凌 625、霸凌 358、殴打 160；aux 暴力 189、打架 127、家暴 23、虐待 14、霸凌 7、欺凌 5、殴打 3。
- **残余风险**：关键词/PII 正则无法覆盖隐式 PII、间接身份线索、隐喻/谐音敏感内容；SoulChat 发布方已过滤约 9 万条但非零风险，aux 为合成但含大量关系冲突/危机叙述。**只作本地研究；不要对外展示/再分发原文。**

---

## 4. 去重与防泄漏

| 层次 | 方法 | 参数 / 阈值 | 实测结果 |
|---|---|---|---|
| 精确/归一化对话去重 | 每条消息 `NFKC → lower → 去空白/标点/emoji`，按角色顺序拼接后 SHA-256 | 全局（跨源）；同文本只保留首次出现 | 池内 SoulChat 剔除 **8 条**重复；aux 0；跨源 0；active 45,372 段（SoulChat 43,852 + aux 1,520） |
| 近重复（MinHash/LSH） | 归一化正文（去角色标记）字符 **5-gram** 滚动哈希；64 位 MinHash（64 置换、固定 seed）；**16 bands × 4 rows** LSH 候选；**精确 Jaccard 验证** | 去重阈值 **Jaccard ≥ 0.80**；同时报告 0.5/0.6/0.7/0.85/0.9 候选验证数 | 45,372 段中 LSH 产生 **16 个候选对**，逐对精确验证后**最大 Jaccard 0.3084**，≥0.5 的 0 对，≥0.8 的 **0 对**；近重复剔除 0、跨源剔除 0、近重复分量均为单段 |
| 成对精确去重 | `sha1(norm(user)+"\x1f"+norm(assistant))`；区分“实质性 pair”（norm user ≥6 且 norm assistant ≥12）与全部 pair | 连通分量（同分量不跨 split）；跨源实质性冲突剔除 aux | 池内实质性重复对 **0**；全量 pair 哈希重复 6 组 / 17 段 / 最大 5 段（都是短 pair，未合并）；最终训练集内仍有 **2 组**完全重复的短 pair（全部在同一 split，未跨 split；validator 报告 `duplicate_pair_hashes_all_within_view=2`） |
| 单侧长文本共享 | 相同 normalized user（≥12 字）或 normalized assistant（≥24 字）跨对话统计 | 仅诊断；留出集去污染阶段处理 | 池内：user≥12 有 2,430 个文本被多段共享（涉及 7,806 段，最大一个文本被 178 段共享）；assistant≥24 仅 5 个文本 / 20 段（最大 9 段） |
| **留出集去污染（实际保证零跨 split 重叠）** | 优先级 **train > val > test**；val/test 中任何 pair 的 (a) 全部 pair_hash、(b) normalized user ≥12 字、(c) normalized assistant ≥24 字，若与更高优先级已保留 split（**跨源统一**）重合，则**整段从该 held-out split 剔除**；train 不删 | 跨源统一；阈值来自 `dedup.heldout_decontamination` | 去污染前：SoulChat val 310 / test 310，aux val 30 / test 30，mixed val 334 / test 334。剔除：SoulChat val **37 段/239 对**、test **35 段/214 对**；aux val **3 段/122 对**、test **2 段/86 对**；原因全部是 `user` 文本重合（val:user 40、test:user 37）；assistant/pair_hash 重合在去污染前已为 0。去污染后见 §5 表。 |

**合成自测**：`scripts/selftest_dedup.py` **18/18 通过**，包含：构造 base/near（Jaccard **0.845**）/far 文本，验证 MinHash 签名确定性、LSH 至少一个 band 碰撞、精确哈希区分 near 与 base、成对抽取（开头 assistant、连续同角色合并、短 pair 丢弃）、并查集、最大余数配额（总数守恒/不超过可用/小主题至少 1）。近重复在真实池中为 0 是实测结论，不是漏做：在 J≥0.8 下 16×4 LSH 的理论漏检率约 0.02%（假设独立）；在 0.5 附近召回不保证，故只报“候选验证数”，不声称全量 0.5 无重复。

**独立自检（不依赖构建内部状态）**：`scripts/validate_corpus.py` 从写出的 JSONL 重新计算并断言，结果见 §12。

---

## 5. 划分方式与最终规模

### 5.1 划分原则

- **对话级划分**：以完整对话为单位抽取，绝不按消息随机拆；pair 只属于其对话所在 split。`context` 保留同对话前文，不跨对话拼接。
- **主题分层**：SoulChat 用原 `topic`，aux 用 `topic_zh`；分配配额按**全量原始主题分布（排除被排除主题后）**用最大余数法（`allocate_quota`）确定各主题 train/val/test 名额，再在每主题内按 `stable_int(seed, source, source_id)` 哈希优先级从蓄水池中确定性取对话。小主题在 val/test 至少 1 段（SoulChat 未明确 val/test 各 2 段；aux 每主题 val/test 至少 1 段）。
- **无时间维度**：SoulChat/aux 均无时间戳，无法做时间留出；v0 是“同分布、对话级、主题分层”的随机化留出，不是 OOD。跨主题/跨风格泛化请用 exp7、TreeHoleEcho、真实日常数据等外部评测。
- **防泄漏闭环**：精确归一化去重 → 近重复（J≥0.8）去重 → 成对哈希实质性重复不跨 split → 留出集去污染（全部 pair hash、user≥12、assistant≥24 与更高优先级 split 零重合，跨源统一）。
- **exp7 不并入**：120 条场景不参与任何划分（见 §1.3）。

### 5.2 目标 vs 实际（去污染前 → 后）

| 视图 | split | 目标对话 | 配额分配后（去污染前） | 最终（去污染后） | 最终 pairs | 最终 tokens |
|---|---|---:|---:|---:|---:|---:|
| **SoulChat** | train | 14,000 | 14,000 | **14,000** | 83,523 | 5,496,060 |
| | val | 310 | 310 | **273** | 1,642 | 107,497 |
| | test | 310 | 310 | **275** | 1,592 | 106,393 |
| **aux** | train | 320 | 320 | **320** | 13,333 | 688,169 |
| | val | 30 | 30 | **27** | 1,115 | 57,986 |
| | test | 30 | 30 | **28** | 1,146 | 59,769 |
| **mixed** | train | — | 14,320 | **14,320** | 96,856 | 6,184,229 |
| | val | — | 334 | **300** | 2,757 | 165,483 |
| | test | — | 334 | **303** | 2,738 | 166,162 |

- SoulChat 主题配额（train，按原始占比）：婚恋 2,988、情绪 1,724、人际 1,620、家庭 1,389、治疗 1,335、成长 1,312、行为 1,137、自我 1,085、社会 529、职场 498、心理学知识 329、未明确 54（合计 14,000）。val/test 初始各 310（如婚恋 66、情绪 38、人际 36、家庭 30、治疗 29、成长 29、行为 25、自我 24、社会 12、职场 11、心理学知识 8、未明确 2），去污染后最终 val 273 / test 275，12 个主题仍全部覆盖。
- aux 主题配额（train 320）：婚恋关系 43、家庭亲子 39、抑郁低落 37、职场职业 37、学业校园 30、成长规划 29、自我认同 29、健康睡眠躯体 24、行为习惯 18、人际社交 14、情绪焦虑 11、其他 9；val/test 各 30（去污染后 27/28）。**已知小缺口**：去污染后 aux **test 无“情绪焦虑”**（val 有 1 段），故 mixed test 的主题并集缺该 aux 主题标签；SoulChat 12 主题在 val/test 全覆盖。自检将此记为 2 条 warning，不是硬失败。
- 主题占比偏差（train vs val 各主题 share 的最大绝对差）：SoulChat 0.0148、aux 0.0416、mixed 0.0199；aux 样本小、主题多，偏差较大属预期，见 `reports/selfcheck.json`。
- 连通分量：由于实质性成对哈希重复为 0、近重复为 0，池内每个对话都是单元素分量；划分实际按对话 + 主题配额，去污染保证跨 split 无长文本/pair 重合。若未来启用 `union_on_pair_hash` 或近重复合并，代码已有连通分量逻辑。

### 5.3 混合比例（mixed 视图的 source 占比）

| mixed split | 对话占比 SoulChat / aux | pairs 占比 SoulChat / aux | tokens 占比 SoulChat / aux |
|---|---:|---:|---:|
| train | 97.77% / 2.23% | **86.23% / 13.77%** | 88.87% / 11.13% |
| val | 91.00% / 9.00% | 59.56% / 40.44% | 64.96% / 35.04% |
| test | 90.76% / 9.24% | 58.14% / 41.86% | 64.03% / 35.97% |

> **重要**：aux 每段平均 41.6 对、长 40+ 轮，所以虽然只占 mixed 对话数的 2.2%（train），却占 **13.77% 训练 pairs / 11.13% tokens**；val/test 中 aux 的 pairs 占比高达 ~40%。因此：① 若在 mixed 上做行为/长度/风格评测，**必须按 `source` 分层报告**，不要把 overall 分数当成 SoulChat 主分布；② 若不希望长轨迹/咨询风格占这么高权重，用 `soulchat/` 视图或按 `source` 下采样 aux（如 pairs 权重 5–8%）；③ 行为弱标签指标（`dialogue_act`）只在 aux 子集上计算，应单独报告。

---

## 6. 语料统计（字符、token、长度）

### 6.1 Token 统计口径

- Tokenizer：`D:\models\qwen3.5-2b-official\tokenizer.json`（`tokenizers.Tokenizer.from_file`；SHA-256 `5f9e4d4901a92b997e463c1f46055088b6cca5ca61a6522d1b9f64c4bb81cb42`）；**只加载 tokenizer，不加载模型权重、不占 GPU**。
- 方法：对每条消息 `content` **单独编码**（`add_special_tokens=False`）后求和；**不含 chat template、role 标记、特殊 token、轮次分隔/生成引导**。真实训练时的 token 数会更高（通常多加约 10–20% 的模板开销，需训练脚本实测）；本卡所有 token 均为“内容 token”。
- `raw_corpus_chars_used_sources = 229,109,613`（SoulChat 199,830,023 + SmileChat 29,279,590）；按选中语料 `tokens/char = 0.5148` 估算 raw 全量内容 token ≈ **117.94M**（估算值，未对 2.3 亿字符全量编码；仅给量级）。

### 6.2 各视图总量（all = train+val+test）

| 视图 | 对话 | pairs | 消息 | 字符 | 内容 tokens | tokens/char | 平均 pairs/段 | 平均 tokens/段 | user tokens 均值/对 | assistant tokens 均值/对 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| SoulChat | 14,548 | 86,757 | 174,332 | 11,245,292 | 5,709,950 | 0.5078 | 5.96 | 392.5 | 21.64（中位 16，p90 38） | 44.07（中位 40，p90 70） |
| aux | 375 | 15,594 | 32,073 | 1,412,034 | 805,924 | 0.5708 | 41.58 | 2,149.1 | 22.91（中位 18，p90 47） | 27.94（中位 26，p90 46） |
| mixed | 14,923 | 102,351 | 206,405 | 12,657,326 | 6,515,874 | 0.5148 | 6.86 | 436.6 | 21.83（中位 16，p90 40） | 41.61（中位 38，p90 67） |

### 6.3 各 split 明细

| 视图 | split | 对话 | pairs | 消息 | 字符 | tokens | user tokens 合计 | assistant tokens 合计 |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| SoulChat | train | 14,000 | 83,523 | 167,828 | 10,824,120 | 5,496,060 | 1,806,559 | 3,680,453 |
| SoulChat | val | 273 | 1,642 | 3,300 | 211,406 | 107,497 | 34,956 | 72,410 |
| SoulChat | test | 275 | 1,592 | 3,204 | 209,766 | 106,393 | 35,834 | 70,253 |
| aux | train | 320 | 13,333 | 27,384 | 1,205,222 | 688,169 | 305,236 | 372,380 |
| aux | val | 27 | 1,115 | 2,319 | 101,833 | 57,986 | 25,507 | 31,232 |
| aux | test | 28 | 1,146 | 2,370 | 104,979 | 59,769 | 26,519 | 32,073 |
| mixed | train | 14,320 | 96,856 | 195,212 | 12,029,342 | 6,184,229 | 2,111,795 | 4,052,833 |
| mixed | val | 300 | 2,757 | 5,619 | 313,239 | 165,483 | 60,463 | 103,642 |
| mixed | test | 303 | 2,738 | 5,574 | 314,745 | 166,162 | 62,353 | 102,326 |

### 6.4 长度分布

| 视图（all） | user 字符 均值/中位/p90 | assistant 字符 均值/中位/p90 | 对话字符 均值/中位/p90 | 对话 pairs 均值/中位/p90 | 上下文消息 均值/中位/p90 | 上下文 tokens 均值/中位/p90 |
|---|---|---|---|---|---|---|
| SoulChat | 40.6 / 30 / 71 | 88.8 / 82 / 141 | 773 / 730 / 1,129 | 5.96 / 6 / 7 | 5.2 / 4 / 10 | 190.5 / 177 / 386 |
| aux | 39.5 / 32 / 81 | 49.6 / 46 / 81 | 3,765 / 3,724 / 4,245 | 41.58 / 42 / 44 | 42.3 / 43 / 77 | 1,102.7 / 1,113 / 1,934 |
| mixed | 40.5 / 31 / 73 | 82.8 / 76 / 135 | 848 / 740 / 1,185 | 6.86 / 6 / 8 | 10.85 / 6 / 29 | 329.5 / 206 / 789 |

- **训练时的实际输入长度**：SoulChat 平均上下文仅 190.5 tokens、assistant 目标 44 tokens，合计约 235 tokens/对 → 适合小读出头/短窗；aux 平均上下文 1,103 tokens（中位 1,113、p90 1,934、最大 2,931）+ target 28 tokens，**若整段上下文喂入，显存/计算会显著增加**；建议 aux 训练/探针截断为最近 8–12 轮（或只取部分轮）并单独报告；完整 context 已保留，可按需滑窗。
- SoulChat 中位 6 对/段，p90 7 对；最大 14 对（清理后）。aux 中位 42 对/段，最大 56 对；最大上下文 111 条消息。
- `turn_index` 分布（SoulChat train）：第 0 轮 14,000、第 1 轮 14,000、第 2 轮 13,983、第 3 轮 13,875、第 4 轮 12,962、第 5 轮 9,067、第 6 轮 3,825、第 7 轮 1,239……每段至少 2 对，故前 4 轮覆盖 >98% 对话；后续轮次是长尾。aux 每段 34–56 对，轮次分布较均匀（每轮 ~320 段）。

### 6.5 主题分布（SoulChat，最终对话数）

| 主题 | train | val | test | 合计 | train 占比 |
|---|---:|---:|---:|---:|---:|
| 婚恋 | 2,988 | 59 | 55 | 3,102 | 21.34% |
| 情绪 | 1,724 | 35 | 34 | 1,793 | 12.31% |
| 人际 | 1,620 | 30 | 31 | 1,681 | 11.57% |
| 家庭 | 1,389 | 30 | 29 | 1,448 | 9.92% |
| 治疗 | 1,335 | 22 | 28 | 1,385 | 9.54% |
| 成长 | 1,312 | 25 | 24 | 1,361 | 9.37% |
| 行为 | 1,137 | 22 | 23 | 1,182 | 8.12% |
| 自我 | 1,085 | 23 | 20 | 1,128 | 7.75% |
| 社会 | 529 | 10 | 12 | 551 | 3.78% |
| 职场 | 498 | 8 | 10 | 516 | 3.56% |
| 心理学知识 | 329 | 8 | 7 | 344 | 2.35% |
| 未明确 | 54 | 1 | 2 | 57 | 0.39% |
| **合计** | **14,000** | **273** | **275** | **14,548** | 100% |

- 源语料分布（排除性心理后）与上表 train 占比一致；val/test 因去污染略偏（婚恋 59/55 vs 期望 66/66；情绪 35/34；未明确 1/2）。主题偏差已由自检报告（max abs share diff train vs val = 0.0148）。
- aux 主题分布：train 320（婚恋关系 43、家庭亲子 39、抑郁低落 37、职场职业 37、学业校园 30、成长规划 29、自我认同 29、健康睡眠躯体 24、行为习惯 18、人际社交 14、情绪焦虑 11、其他 9）；val 27、test 28（test 缺情绪焦虑）。mixed = 两套主题标签并存（前 12 个 SoulChat 标签 + 后 12 个 aux 标签，名称不同，不强行映射）。

---

## 7. 行为弱标签（仅 CounselTrajD/SmileChat 辅助集）

- **字段**：`dialogues_*.messages[].dialogue_act`（逐条消息）；`dialogues_*.planned_dialogue_acts`（原始规划序列，保留）；`pairs_*.user_dialogue_act` / `pairs_*.assistant_dialogue_act`（本轮两级标签）。SoulChat 无这些字段；mixed 中仅 aux 行带。
- **性质**：CounselTrajD 的**合成弱行为/话语策略标签**（咨询师策略与来访者话语行为），**不是情绪标签、不是 SurgeMind 16 行为家族标签、不是内感受 ground truth**；不可直接映射成运行时情绪槽；有噪声（合成标注），使用前应抽检校准。
- **选中 v0 aux（375 段 / 15,594 对）标签分布**（`reports/dialogue_act_inventory.json` 与 `stats.json.behavior_labels` 有按 split 计数）：

| assistant `dialogue_act` | 数量 | 占比 | | user `dialogue_act` | 数量 | 占比 |
|---|---:|---:|---|---|---:|---:|
| Affirm（肯定/共情确认） | 3,268 | 20.96% | | DetailedDescription（详细叙述） | 2,626 | 16.84% |
| Paraphrase（复述/反映） | 2,944 | 18.88% | | Hesitation（犹豫/退缩） | 2,525 | 16.19% |
| Suggest（建议） | 2,244 | 14.39% | | SelfDisclosure（自我披露） | 1,879 | 12.05% |
| OpenQuestion（开放提问） | 1,666 | 10.68% | | PositiveEmotion（积极情绪） | 1,663 | 10.66% |
| ClosedQuestion（封闭提问） | 1,423 | 9.12% | | SimpleAnswer（简短回答） | 1,571 | 10.07% |
| Backchannel（倾听回应） | 1,218 | 7.81% | | Agreement（同意） | 1,553 | 9.96% |
| Inform（提供信息） | 1,062 | 6.81% | | Backchannel（倾听回应） | 1,359 | 8.72% |
| Other（其他） | 881 | 5.65% | | UnderstandingCheck（确认理解） | 1,249 | 8.01% |
| Greeting（问候） | 375 | 2.40% | | Thanking（感谢） | 795 | 5.10% |
| Thanking（感谢） | 281 | 1.80% | | Greeting（问候） | 373 | 2.39% |
| Reflection（反思/聚焦） | 232 | 1.49% | | Question（提问） | 1 | 0.01% |

- 原始全量 aux 的 user 侧还有 `Request`（12）、`Other`（4）等极少数类；选中子集未出现（属正常抽样）。assistant 侧 11 类全出现。全部选中 aux pairs 均带 label（15,594/15,594；`n_pairs_with_assistant_act` 按 split 13,333 / 1,115 / 1,146）。
- **用法建议**：① 作为辅助头/探针的弱监督（仅 aux 训练集拟合；aux val/test 评估；不要用 SoulChat val/test 的伪标签）；② 作为采样/分析维度（如 `Suggest`/`OpenQuestion` 比例、长轨迹行为序列）；③ 不要把 `dialogue_act` 当作情绪/意图真值，也不要把 aux 的咨询师策略分布直接当产品行为目标。④ `planned_dialogue_acts` 与 messages 不一定等长，保留原样供研究，不用于训练目标对齐。

---

## 8. 已知偏差、质量风险与限制（必须与结果一起读）

1. **咨询/共情风格偏差**：SoulChat assistant 平均 88.8 字、暖、共情+追问+建议，常见“我理解你的感受/你可以试试/寻求专业帮助”。用其训练会让模型更像“咨询师/倾听者”，而不是普通朋友/伴侣的日常多轮；容易强化“咨询师腔/说教/长篇建议”（exp7 已指出）。数据不含普通朋友/伴侣日常玩闹、习惯化厌烦、吃醋、互怼、倦怠等；F04/F05/F06/F14/F16 等行为家族仍严重缺数据，不能靠本语料补齐。
2. **辅助集是合成长轨迹**：SmileChat 派生为 GPT-5.5 合成（约 42 轮/段），咨询师策略/来访者行为标签也是合成弱标签；措辞偏“共情式咨询”，不是真实来访者/真实关系。aux 每段 40+ 轮但长上下文（~1,100 tokens），若整段直接用会带来长度/成本偏差。
3. **混合比例与 held-out 分布差异**：mixed train pairs 中 aux 占 13.77%，但 mixed val/test pairs 中 aux 占 ~40–42%（长对话所致）；aux 还有长达 42 轮的轨迹。若在 mixed 上做总体评测，结果会被 aux 长对话主导；必须按 source 分层，或使用 SoulChat-only 视图。另 aux test 缺“情绪焦虑”主题。
4. **过滤导致的分布偏移**：v0 整体排除自伤/自杀（SoulChat 15,103 段命中、5.85%）、明显色情/性内容（6,825、2.64%）、硬暴力（1,663、0.64%）等；因此重度危机、性相关、极端暴力内容严重不足，**不能**用于 F17 危机安全、性教育、创伤干预等；情绪/治疗题材中重度内容占比低于原库，模型可能对严重信号“接不住”或过度温和。这是有意的安全/质量取舍，但不是“原库全分布”。
5. **PII/敏感残余**：只做了显式正则/词表；姓名、地名、单位、年龄、关系细节、隐喻等间接身份信息仍可能存在；SoulChat 原始数据本身是公开研究语料、可能经改写；不保证匿名化完备。**不得公开再分发**。
6. **划分的局限**：无时间戳 → 非时间留出；val/test 与 train 同库同主题分布（in-distribution），不是 OOD；SoulChat val/test 各约 1.6k 对、aux 各约 1.1k 对、mixed 各约 2.7k 对，规模偏小、主题子集更小（未明确 val 1 段、test 2 段），指标噪声大，应报告 bootstrap CI / 多种子，不要过度解读小差异；exp7 dev/test 是独立 OOD 行为评测（未并入），但只有 120 条且为原创合成，亦非真实人类 ground truth。
7. **去重/相似度的界限**：全量扫描只做过滤与主题计数；精确/近重复去重只在 45,380 段蓄水池上做；池内精确重复 8 段、近重复（J≥0.8）0 段；候选对最大 Jaccard 0.3084（最终 split 内独立复查最大 0.2171），没有发现接近重复的对话。**但**：① 近重复 LSH 在 J<0.5 时非穷尽，不声称“全语料无任何相似对话”；② 训练集内允许相同 user 问句配不同回复、允许少量模板复用（同 split 内）；最终训练集内仍检出 2 组完全重复短 pair（同 split，不跨 split）；③ 去污染把跨 split 的相同 user≥12 字/assistant≥24 字/pair_hash 全部清零，但这会让 val/test 略小且略偏（见 §5）；④ 词表/正则过滤不是语义安全审核，可能有漏网敏感内容。
8. **许可风险**：SoulChat 元数据与 README 不一致（Apache-2.0 vs research-only），按更严格的 README 处理；aux 为 CC0-1.0 字段但基于合成/派生，来源链需自行复核；任何商业化/对外发布前必须逐库复核或替换。v0 不含 CPsyCounD/PsyDT/Muice/roleplay/FineWeb，因此不触发其额外许可义务，但也意味着覆盖面更窄。
9. **Token 统计口径**：内容 token 不含 chat template/special tokens；训练时按实际模板重算；raw 全量 token 是估算（117.94M），不是实测。
10. **本版没有做的**：没有训练读出头/行为头/LoRA/任何模型；没有跑 GPU；没有做人工质量标注/盲评；没有对全量 258k 段做 MinHash/输出；没有纳入 roleplay/PsyDT/CPsyCounD/通用回放；没有把 exp7 并入；没有验证下游模型效果。**任何“模型会因此变好”的说法都未经验证。**

---

## 9. 使用边界与禁止事项

- **允许**：在本机/内网本地研究环境内，作为读出头、条件生成、行为探针、长程轨迹分析、数据配比研究、留出评测的训练/验证/测试数据；引用 `stats.json`、`reports/selfcheck.json`、`reports/sample_20.md` 做研究记录。
- **禁止**：
  - 不得把原始或近原文文本打包进产品、公开仓库、模型发布包、对外服务、论文附录/公开数据集；不得再分发 SoulChat/aux 原文或其改写/摘要/近原文；
  - 不得商用；不得用于军事、违法、危害公共安全、侵犯人身权益的用途；
  - 不得把本语料当真实临床/心理咨询数据或真实人类情绪 ground truth；不得把 `dialogue_act` 当情绪标签；不得用于 F17 危机安全训练/评测（也不适合替代专业心理帮助）；
  - 不得把 val/test 或 exp7 test 用于训练、调参、早停；不得在 test 上反复调参后报告“泛化”；
  - 不得声称“数据已匿名化完备/安全无风险”；使用前请按自身合规要求复核。
- 产品化前：需要重新获取可商用/可再分发许可，或用**原创/合成/已授权**数据替换 SoulChat 与 aux；通用回放语料另行复核（chinese_fineweb_edu 为旧版 v1）。

---

## 10. 数据量 vs 读出头 / LoRA 参数量建议（含过拟合检查）

> **先声明**：本版**没有训练任何模型**。以下为基于本语料规模、exp1/exp7 已有先验与经验护栏的建议，不是实验结论；LoRA 参数量来自 exp7 PLAN 的粗估（5–30M，需实际模块扫描），未做 VRAM 实测。

### 10.1 经验护栏（不是定律）

- **读出头**：建议 `训练 pairs / 可训练参数 ≥ 0.025`（最低不低于 0.02），且 `独立训练对话 / 可训练参数 ≥ 0.003`（即每 1M 参数至少约 3,000 段独立对话）。例：100k pairs → 上限约 4M；50k → 约 2M；10k → 约 0.4M。超过此线时优先扩数据，而不是加宽/加深。
- **LoRA**：只有在读出头/纯前缀已跑通且验证饱和、且数据同步扩到 ≥150k–250k pairs（≥25k–40k 独立对话）+ 通用回放（5–15% tokens，需另行配许可）时，才作**条件性试点**；不要在全量微调/LoRA 上先冲。LoRA 参数来自基座权重（r=8–16 粗估 5–30M），数据/参数比要求更严（pairs/可训练参数建议 ≥0.01–0.02 且对话数 ≥10k–30k）。
- **同步上涨**：参数翻倍 → 独立训练对话与 pairs 至少翻倍、保持 val/test 固定、记录数据版本与参数账；数据不动就不加参数。每档只改一个维度（先扩数据，确认 val 收益，再加容量），避免把“参数涨了”误当“能力涨了”。
- **参考先验（exp1，非本版新实验）**：P0 501k GRU 用 SoulChat 32,290 段（380,859 msgs），test loss 0.6754 vs 参数匹配 MLP 0.7754；P1 1.45M GRU 用 60,393 msgs；P3 4.19M 投影器用 32,290 段。可见同规模读出头在 3 万段量级有先例；**本版 SoulChat 训练集 14,000 段 / 83.5k 对，约为 P0/P3 对话数的一半**，因此读出头不宜直接冲到 4M+；4M 只作上限并需严格早停/正则。

### 10.2 数据档 → 参数建议表

| 数据档（mixed 口径；SoulChat-only 约为其中 86–100%） | 独立训练对话 | 训练 pairs | 内容 tokens（约） | 建议读出头可训练参数 | LoRA（条件性） | 适用阶段 |
|---|---:|---:|---:|---|---|---|
| 冒烟（当前 `small` 级；首轮实测 train 8,753 对 / 0.55M tokens） | ~1,300 | ~8.7k | 0.55M | **≤0.3–0.5M**（GRU/MLP hidden 128–256） | 不建议 | 管线/损失/泄漏检查，1–2 个 epoch 级 debug |
| 入门 | ~1.7k | 10k | 0.6M | **≤0.5–1M** | 不建议 | 先验/基线；方差大，多看 seed |
| 小 | ~8.5k | 50k | 3.2M | **1–2.5M** | 不建议（或仅 r=4 消融） | 读出头基线；开始看 val/test gap |
| **v0 当前** | **14,320**（SoulChat-only 14,000） | **96,856**（SoulChat-only 83,523） | **6.18M**（SoulChat-only 5.50M） | **1–3M 舒适；4M 为上限**（需强早停/weight decay/dropout；不要默认 4M） | **暂不启用**；仅当读出头在 val 饱和且后续扩到 ≥150k–200k pairs + 回放后再试点 | 读出头/行为探针 v0 正式基线；先证伪“状态/前缀有增量”再扩 |
| 2× | ~28.6k | ~194k | ~12.4M | **4–6M** | r=8（粗估 5–15M）**条件性**：回放 5–15% tokens + 8GB VRAM 实测 + 固定 val/test；先与同数据读出头对比 | 若读出头容量/行为谱系受限，才考虑 LoRA；不先上 |
| 5× | ~71.6k | ~485k | ~31M | **6–8M** | r=8–16（粗估 5–30M）**条件性**：需模块扫描、VRAM 实测、回放与通用能力回归 | 读出头+LoRA 对照；跨主题/OOD 评测（exp7 test 封存） |
| 全量 SoulChat+aux（未构建） | ~258k+（SoulChat 全量 258,353 段；aux 过滤后 5,142 段） | ~1.53M+（SoulChat 全量 user 轮约 153 万；aux 约 21.7 万） | ~100M+ | **8–12M** | r=8–16（5–30M）条件性 | 需先解决输出格式/磁盘/去重（见 §11）；研究-only 放行前仍须许可复核 |

> 注：表中部分档位按当前实测比例线性外推（SoulChat 5.97 pairs/段、65.8 内容 tokens/pair；aux 41.58 pairs/段、51.6 tokens/pair），仅为量级估计。当前 JSONL 含完整 context 且 mixed 复制一份；2× 数据约 1.4GB 可能贴近 1.5GB 上限，**>2× 建议改成分片/Parquet/去掉 mixed 冗余或 context 截断**（见 §11）。

### 10.3 训练/评测使用建议（读出头与条件生成）

- **读出头/条件生成监督**：用 `pairs_*.jsonl` 的 `context + user` 作为条件输入，`assistant` 作为 target 计算 CE/NLL（只对 assistant tokens 计损更贴近“读出头评价”；若照搬全序列 CE 请说明口径）。SoulChat-only 训练集 assistant 目标 tokens ≈ **3.68M**（train），很适合小读出头/软前缀实验；不要一开始用全 6.18M 混合 tokens 追大模型规模。
- **多轮状态训练**：需要连续状态时用 `dialogues_*.jsonl` 按对话滑窗（如每窗 8–16 条消息）；不要把同一对话的不同轮随机拆到不同 batch 后当独立样本报告（会泄漏/破坏状态连续性）；评测按对话级。
- **aux 的使用**：① 行为辅助头/探针只用 aux 的 train 拟合、aux val/test 测试；② 若把 aux 混入读出头训练，建议先只用每段前 8–12 轮或最近上下文截断（避免 1.1k-token 上下文主导显存）；③ 默认不要给 aux 超过 pairs 的 ~10–15%（当前 mixed train 13.77% 已接近该上限；如需更纯 SoulChat 风格，用 soulchat 视图或降到 5–8%）。
- **阶段划分建议**：Step 0 在读出头前先用 `soulchat/train` 训练一个 0.5–1M 小基线（或复用 exp1 状态表征），确认 val/test 指标与泄漏检查；Step 1 加行为辅助头/aux（2–4M 读出头）；Step 2 只有 Step 1 相对 base/打乱状态有稳定增量，才扩数据到 2× 并试 LoRA（条件性）；任何阴性结果照实记。
- **评测集选择**：val 用于早停/选模；test 每个里程碑只评测一次；`exp7` test 52 条封存作 OOD 行为探针（dev 68 用于校准评审/阈值）；TreeHoleEcho、MindEcho 作外部 held-out 参考；PsyDT 官方 test 仅 in-domain 参考。不要用 test/exp7 调参。

### 10.4 过拟合 / 泛化检查清单（训练时必须看）

1. **Train vs val CE/NLL**：同时记录 train（或固定子集）与 val 的 assistant-token CE/NLL；若 train 持续下降而 val 连续 2–3 次评估不降或上升 → 停/正则/扩数据；建议报警线：train–val gap > **0.15–0.20 nats** 或相对 >20%（按任务基线先做 2–3 个 seed 标定，勿拍脑袋）。同时看 val 与 test 的差（同分布应接近；若 val 远好于 test，说明 val 被选择过拟合）。
2. **读出头参数量与有效样本**：记录 `pairs/param`、`dialogues/param`、有效 epoch（同一样本被看到次数）；超过 §10.1 护栏就停，不靠 dropout 硬扛。
3. **行为弱标签探针**：aux val/test 上的 `dialogue_act` 宏 F1/AUROC（如 assistant Affirm/Paraphrase/Suggest/OpenQuestion 分类）；对比随机/多数类与仅表层特征基线；训练集拟合好而 aux 掉 → 过拟合。aux test 缺情绪焦虑，报告时按主题说明。
4. **OOD 行为评测**：exp7 dev/test 的 16 家族 + 安全门（test 封存；按盲评/脚本 rubric 与成对 bootstrap CI）；读出头/前缀必须做“真实状态 vs 打乱状态 vs 零状态”三对照（exp7 PLAN）；没有显著增量就如实说“只到风格/接口层”。
5. **生成侧**：固定 prompt/解码/seed 比长度分布（是否越训越长）、咨询师模板复读率、refusal/安全门回归、角色口吻漂移；人工小样本盲评（至少 20–50 条）；不要只看 loss。
6. **数据泄漏复检**：每当替换/扩充/重划数据，重跑 `scripts/validate_corpus.py`；确认 `train/val/test` 零 pair_hash/user≥12/assistant≥24 重合与无近重复；任何新语料先做跨库去重再入库。
7. **同步账本**：维护 `data_version / train_pairs / train_dialogues / tokens / trainable_params / epochs / steps / train_val_gap / val_metric / test_metric / 结论` 一行一版；参数涨而数据没涨的 run 不进入下一轮。
8. **统计稳健性**：held-out 仅 1.6k–2.7k 对且主题子集小；报告 bootstrap 95% CI 与 3 seeds（如可行）；不要因 1–2 个点差异宣称胜利。

---

## 11. 扩展方法（如何扩大数据并保持质量/许可边界）

### 11.1 单命令扩到 2×–5×

1. 复制 `configs/v0.json` 为 `configs/v0_x2.json`（或直接改目标），提高 `sources.soulchat.targets` 与 `aux_counseltraj.targets`（如 28,000 / 600 / 600 与 640 / 50 / 50），并把 `pool_multiplier` 保持在 ≥3（宁大勿小；否则去重/去污染后可能不足配额）。
2. 运行（CPU/IO，约 3–8 分钟，视池大小；无 GPU）：
   `D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\build_corpus.py --config configs\v0_x2.json`
3. 运行 `scripts\validate_corpus.py`（~1 分钟）→ 必须 `ok: true`；再运行 `scripts\make_sample_report.py` 目检新抽样。
4. 更新 `DATA_CARD` 的版本/规模/配比记录；**不要覆盖旧版本数据**（建议把新输出移到 `data_v0_x2/` 或给 build 增加 `--out-dir`；当前 build 默认写 `data/`，覆盖前先备份/登记）。

**注意**：当前输出格式含完整 `context` 且 `mixed` 复制一份，约 0.67 GiB / 14.9k 对话；2× 约 1.4 GiB（接近 1.5GB 上限），5× 约 3.5GB，全量 258k 段按线性外推约 10+ GiB（含 context 与 mixed 冗余）。**>2× 时请改输出**：① 不再写 `mixed`（由读取端按需合并）；② pairs 改为 Parquet/分片；③ 或训练时只保留最近 12–16 轮 context（dialogues 仍保留全文）；④ 大池 MinHash/特征计算内存约线性增长，建议分片做 LSH 或先全量精确去重再对候选池做近重复。

### 11.2 全量 258k 的可行性判断

- 解析/过滤：`ijson` 扫 SoulChat 全量仅 ~4 秒（原始），带过滤扫描 ~90 秒；**全量纳入训练在 IO/解析上可行**，但需要：改目标/池 cap、重写输出分片、全量精确去重（~2–3 分钟）+ 全量 MinHash/近重复（预估 5–15 分钟、内存数 GB，需谨慎与分片）、token 统计（当前 tokenizer 对 2 亿字符全量会较慢，可抽样估计）；输出 token/磁盘见上。**v0 没有做全量输出**，只做 14.3k 对话质量优先子集；若用户要求“全量 258k”，建议先扩到 2×–5× 验证读出头/数据收益，再决定全量。
- 若扩到 20k–50k 段 SoulChat：直接改 v0 目标为 e.g. `train 20,000–45,000, val 400–600, test 400–600`；pairs 约 120k–270k（超出本次初始“train 3万–10万对”目标，但对应 §10.2 的 2×–3× 档，参数也应同步上调到 4–6M，不要原地放大）。val/test 可保持 310 或同步小涨；held-out 太小会噪声大。

### 11.3 纳入更多来源（未来）

- **PsyDT train / PsyDT-derived**：先与 SoulChat/现有 aux 做跨库精确+MinHash 去重，控源比例（建议按对话 ≤10–15%），保留官方 test 仅作 in-domain 参考（不进训练/验证）。
- **CPsyCounD**：若要纳入需评估 CC-BY-SA 的 ShareAlike 对衍生数据的义务；建议单独视图，不混入主集。
- **roleplay-chinese**：先做繁→简、场景过滤（排除未成年/性/暴力/玄幻战斗等）、去舞台腔/戏剧化、长度截断与“自然度”评审，再小比例（≤5%）补 F05/F01/F10；不要直接进主集。
- **通用回放（LoRA 条件性）**：chinese_fineweb_edu 旧版 v1 许可需复核；建议仅 5–15% tokens 混合，另做通用能力回归；v0 未混入。
- **新增日常/非咨询对话**：当前盘上缺口（普通朋友/伴侣日常、玩闹、厌烦、边界协商、真实冲突修复），建议优先补充授权明确的自采/合成/合作数据；不要用本语料中的咨询对话硬造“日常行为真值”。

---

## 12. 复现与自检证据

### 12.1 环境与命令

- Python：`D:\SurgeMind\.venv\Scripts\python.exe`（Python 3.12.10；`ijson`、`numpy`、`tokenizers` 可用）；仅 CPU/IO，单进程；无网络请求；不加载 Qwen 权重（只读 `tokenizer.json`）。
- 原始只读校验：`reports/inventory_actual.json`（14 个 raw 文件的 size/mtime 快照）；自检比较当前 raw 未变。
- 命令（在 `D:\SurgeMind\experiments\exp9_behavior_corpus\` 下）：

```powershell
# 0) 可选：重新盘点（只读）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\inspect_corpora.py

# 1) 小版本（先跑通；约 2–3 分钟；当前配置已含去污染规则）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\build_corpus.py --config configs\small.json

# 2) 正式 v0（实测 166.8s；当前 data/ 即由它生成）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\build_corpus.py --config configs\v0.json

# 3) 独立自检（实测 59.5s；写 reports/selfcheck.json 并回写 stats.json.selfcheck）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\validate_corpus.py

# 4) 去重/工具自测（18/18）与 20+4 人工抽样
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\selftest_dedup.py
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\make_sample_report.py
```

- 时间实测（本机 i7-14700HX / 15.8GB RAM / 同时有其它研究进程）：首轮小版本 146.4s（train 8,753 对 / 0.55M tokens；配置调优前）；最终 v0 构建 166.8s（SoulChat 过滤扫描 88.6s、aux 13.1s、精确准备 28.8s、近重复 9.8s、token+行 8.4s、写 5.5s、统计 8.8s）；自检 59.5s。构建比“~10 分钟目标”更快，主要因全量过滤仅做 C 级正则/子串扫描、只对池做 NFKC/MinHash。
- 输出确定性：seed=20261218；优先级为 `sha256(seed|source|source_id)`；所有排序/配额/划分确定；重复运行应得到相同 JSONL（除非 raw 文件变化；manifest 记录各文件 sha256 可核对）。
- `stats.json` 记录配置 sha256 `5df03897777ff37c...`（完整见文件）、tokenizer sha256、各文件 sha256、构建耗时；`data/manifest.json` 列 18 个文件行数/字节/SHA-256。若改动 `data/`，需重跑 validator 更新 `stats.json.selfcheck`。

### 12.2 自检结果（`reports/selfcheck.json`，2026-12-18 18:42）

- **`ok: true`；67 项检查：65 通过、0 失败、2 条 warning（仅辅助集 test 缺“情绪焦虑”主题及其在 mixed 中的标签并集缺口）。**
- 覆盖的硬检查（全部通过）：
  - 18 个 JSONL 每行合法 JSON；schema/必填字段/类型/角色/content 非空/无替换符乱码/无连续同角色/计数一致；id 唯一；pair 与 dialogue 引用、context、次序、dialogue_act、token 数逐条对齐（从 messages 独立重建 pairs 校验：SoulChat 86,757 对、aux 15,594 对；token 重算 14,548 + 375 段对话全部一致）。
  - split 无重叠：每个 view 的 3 组 pair 对比中，`dialogue_id_overlap` / `dialogue_exact_hash_overlap` / `pair_hash_overlap_all` / `pair_hash_overlap_substantive` / `user_text_norm_ge12_overlap` / `assistant_text_norm_ge24_overlap` **全部为 0**；视图内重复 dialogue id=0、重复 exact hash=0；同一 split 内允许的重复短 pair 仅 2 组（SoulChat/mixed，`duplicate_pair_hashes_all_within_view=2`，不跨 split）。
  - **独立近重复复查**：对每个 view 全部对话重算 5-gram MinHash + LSH + 精确 Jaccard；阈值 0.8 下 `edges_jaccard_ge_threshold = 0`、`cross_split_edges = 0`；SoulChat/mixed 候选最大 Jaccard 0.2171，aux 0.0。
  - `mixed == union(soulchat, aux)` 逐行哈希一致（0 mismatch）；stats/manifest 计数、topic、source、token 合计一致；aux 行为标签计数与文件一致。
  - exp7：120 条存在（dev 68/test 52）；与语料无 id 重合、无 user_message 归一化重合；未并入。
  - 原始 raw 14 个文件 size/mtime 与盘点快照一致（未改动）。
  - v0 规模：SoulChat train 83,523 对（30k–100k）、val 1,642/test 1,592、mixed train 96,856、val 2,757/test 2,738、aux val 1,115/test 1,146（均在 1k–3k）；总输出 718,067,888 B ≈ 0.669 GiB < 1.5 GiB；mixed train aux pair 占比 13.77%（5–20%）。
- 2 条 warning：`aux_counseltraj:topic_coverage_heldout` / `mixed:topic_coverage_heldout`——辅助集 test 无“情绪焦虑”（val 有 1 段）；SoulChat 12 主题在 val/test 全覆盖。
- 另：`reports/selftest_dedup.log` 18/18 通过；`reports/sample_20.md` 20 条主集 + 4 条辅助集抽样已生成（完整行 `sample_20.jsonl`、`sample_aux_4.jsonl`）。

### 12.3 本次没有做的事（再次明确）

- **未训练任何模型/读出头/行为头/LoRA/适配器**；未占用 GPU；未修改 Qwen 或产品；未跑盲评/人工评分；未做任何生成质量评测。
- 未对全量 258k 段做 MinHash/输出；未采用 roleplay/PsyDT/CPsyCounD/Muice/FineWeb；未把 exp7 并入；未做“时间留出”（无时间戳）；未做 OOD 留出（val/test 与 train 同分布，OOD 依赖 exp7/TreeHole 等外部评测）。
- 未验证下游效果；§10 的参数/配比均为建议与先验，不是本版实测结果。

---

## 13. 快速索引

| 想做什么 | 打开 |
|---|---|
| 直接拿数据训练/评测 | `data/manifest.json` → `data/{soulchat,aux_counseltraj,mixed}/{dialogues,pairs}_{train,val,test}.jsonl` |
| 看机器可读统计 | `stats.json`（过滤/去重/划分/长度/token/行为标签/泄漏诊断/自检摘要） |
| 看自检与警告 | `reports/selfcheck.json`、`reports/selfcheck.log` |
| 看人工抽样 | `reports/sample_20.md`、`reports/sample_20.jsonl`、`reports/sample_aux_4.jsonl` |
| 看行为标签清单 | `reports/dialogue_act_inventory.json`、本卡 §7 |
| 复现/扩规模 | `configs/v0.json`、`configs/small.json`、`scripts/build_corpus.py`、本卡 §11 |
| 看原始盘点/探索 | `reports/inventory_actual.json`、`reports/explore_raw.json`、`experiments/exp1.../DATA_CARDS.md`、`experiments/exp7.../corpus_inventory.md` |
| 查许可/边界 | 本卡 §1、§8、§9；`data/manifest.json` 的 `license_tag` 字段 |

---

*本数据卡由 exp9 构建流程与独立自检生成的数据撰写；所有数字均可在 `stats.json` / `reports/selfcheck.json` / `data/manifest.json` 中复核。若发现与盘上不一致，以实际文件与自检为准并更新本卡。*
