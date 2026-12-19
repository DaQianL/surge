# exp25 `corpus_plus` 数据卡（experimental-only / unfiltered）
> 生成时间：2026-12-18（21:38 口径起）；seed=20261218；CPU-only，不训练模型。
> 状态（22:18）：**`synth_plus` + `exp_full_plus`（轻量落盘）+ `train_mix` 均已落盘可用**；old 集全量扫描/去污染按 root 内存要求标 **PENDING**（全量脚本 `scripts/build_exp_full_plus.py` 已就绪，待内存允许补跑）。
> 最终文件/行数/SHA 以 `MANIFEST.json` 与各 `stats.json` 为准。

## 0. 一句话

为“效果不好就扩充语料数据和参数”的数据侧扩容：新增 6 个本地对话源（PsyDT / CPsyCounD / roleplay-chinese / MindEcho / Muice / TreeHoleEcho）并入 `exp_full_plus`（旧 exp_full 265,805 段/118.30M tokens 原样保留、旧 test 封存），新增 **29,189 段 / 162,309 对 / 13,092,594 tokens（+11.07%）**；新造 **48,000 条多轮事实携带合成对话**（7,096,607 tokens；age 1..16；别名/改写问法/相似干扰/旧→新/极性翻转）；提供 `train_mix` **120,000 行 / 41,106,963 tokens**（natural 60% + synth 40% 按行）。**实验 unfiltered、不可直接作为产品/公开语料、test 封存。**
**Token 目标缺口**：对话源上限仅 **+11.07%**，未达 +50–150%；未纳入 `chinese_fineweb_edu`（1.5GB 通用文本）；报告实际数，不虚报。

## 1. 数据边界与状态

- 只写 `experiments/exp25_corpus_plus/`（+ `docs/design/exp25_corpus_plus_brief.md`）；旧 `exp9/exp_full`、`exp13/exp15/exp19/exp21/exp23` 等未改；不删旧文件；不改 product；不训练模型；不占 GPU。
- 实验阶段**不做内容安全过滤**：不按自伤/性/暴力/PII/低质删内容；仅结构清理（空消息、无 user/assistant 对、损坏/解析失败）、去重、防泄漏、排除各源官方 test；`risk_flags` 仅提示。
- 内存事件：21:49 系统 free virtual 一度 0.4GB，root 停止全量 builder（当时未写任何 exp_full_plus 文件）；22:16 root 放行轻量版，`scripts/land_minimal.py` 实测 **48.7s**、1 核、free virt 16.6→最低约 11.4GB（峰值 <700MB），22:18 全部落盘。

## 2. `synth_plus`（已落盘 21:44）

### 2.1 文件

| 文件 | 行数 | bytes | tokens | SHA-256 |
|---|---|---|---|---|
| `data/synth_plus/train.jsonl` | 48,000 | 83,942,630 | 7,096,607 | `f274837d63202449c5181fe23331489cee0988fb1e1fb09395d374f3a4b218e6` |
| `data/synth_plus/dev.jsonl` | 1,200 | 2,103,150 | 178,814 | `de58744217acb11120712f353439270504677f18d350604bede3f10d54df9289` |
| `data/synth_plus/stats.json` | — | — | 全部统计 + SHA + exclusion | — |

`dev` 仅监控/选 checkpoint，不混训。token：Qwen3.5-2B `tokenizer.json`，每条消息 content 单独编码（`add_special_tokens=False`）求和；train context 6,401,794 + user 358,703 + gold 336,110 = 7,096,607；dev 178,814。tokenizer SHA 同 exp9（`5f9e4d…cb42`）。

### 2.2 组成（train 48,000）

| 维度 | 分布 |
|---|---|
| fact_type | multi_fact 7,949；pref 7,132；entity 6,992；negation 6,761；plan 6,685；relation 6,293；name 6,188 |
| fact_kind（主要） | person_name 6,188；family_city 3,494；person 2,799；polarity_neg_to_pos 2,559；identity_bundle 2,359；plan_event 2,319；pref_taboo 2,167；pet 2,111；plan_trip 1,892；polarity_pos_to_neg 1,889；plan_companion 1,794；rel_pref 1,629；taboo_changed 1,469；birthday 1,398；…（全量见 stats） |
| conflict_type | none 33,020（68.8%）；new_value 10,532（21.9%）；polarity_flip 4,448（9.3%） |
| fact_polarity | neutral 30,090；positive 9,274；negative 8,636 |
| question_style | paraphrase 22,408；direct 14,365；indirect 11,227 |
| distractor | 11,067 行（23.1%） |
| fact_age | 1..16 全覆盖：1:6140, 2:5150, 3:4317, 4:3557, 5:3066, 6:2666, 7:2715, 8:2513, 9:2638, 10:2176, 11:2146, 12:2135, 13:2171, 14:2208, 15:2164, 16:2238；1–4=19,164（39.9%），5–8=10,960（22.8%），9–16=17,876（37.2%） |
| history 长度 | min 2 / mean 9.16 / max 19 轮 |
| 每行 tokens | `n_context_tokens/n_user_tokens/n_assistant_tokens/n_total_tokens` 实测给出 |

### 2.3 生成规则（摘要）

- 7 类事实：name / pref（饮品、食物、爱好、忌口、讨厌活动）/ plan（出差、见客户、旅行、事件、活动）/ entity（宠物、物品、咖啡馆、项目、生日）/ relation（家人城市、室友/闺蜜/同事等）/ negation（忌口、过敏、不喝、不做）/ multi_fact（身份三连、口味+忌口、行程+同伴、关系+偏好干扰）。
- 多轮自然呈现：2–19 轮日常闲聊/连贯小对话；事实在 `fact_turn` 由 user 陈述、assistant 确认；history 可含干扰/旧值；`current` 改写问法；`gold` 必含 `fact`（断言）；`current` 不在 history user 句；`gold` 不在 history assistant 句。
- 冲突：`new_value` 先旧后新（改名、改口味、行程改、换室友、转学、项目代号、宠物新添、生日更正、忌口变化、换工作、换饮品等）；`polarity_flip` 仅 pref/negation（爱喝→戒了/不喝；以前不吃→现在喜欢）；旧值 `old_fact`，当前有效值 `fact`/`fact_polarity`。
- 干扰：他人（同事/室友/朋友/邻居）相似名字/口味/计划/忌口/宠物名；问句问“我”，gold 为本人事实。
- 别名：`fact_aliases`（如 番茄鸡蛋面↔番茄面、青提茉莉↔青提茉莉茶、生椰拿铁↔生椰）；问句可用简称，gold 用全称。
- 填充语 60 组 + 7 组两轮连贯小对话；fact 的 assistant ack 含事实确认，强化“历史→当前回复”。

### 2.4 与既有评测的隔离（实测，`reports/synth_overlap_check.json`）

- 生成器只读取 28 个既有 eval/dev/probes/synth32 文件（exp13/15/19/21/23，共 2,522 行）的 `current`/`fact` 用于**排除**；不读任何训练行；排除 754 问句、1,151 (current,gold) 对、467 fact 值。
- 核验：exact normalized `current` 重合 **0**；exact `(current,gold)` 重合 **0**；exact 全对话归一化文本重合 **0**；共享 fact 值候选 73,871 对，5-gram Jaccard **max 0.2841**，≥0.5 对 **0**，≥0.8 对 **0**。
- 结论：未混入 exp15 synth32/probes、exp21、exp13/19/23 eval/dev 行；最近邻远低于 0.5。

### 2.5 训练接入与已知限制

- 兼容 exp15 字段（history/current/gold/fact/fact_type/fact_age）；额外 `fact_aliases/fact_polarity/expected_polarity/fact_kind/question_style/conflict_type/old_fact/distractor/target_statement/multi_facts/n_*_tokens`。
- 模板化合成，句式多样性低于真实对话；填充语重复；事实池有限（人名组合、食物/城市/事件各 18–40 个）；主要学读历史/长程/冲突/否定/多事实，不替代自然语料。
- 极性翻转只覆盖 pref/negation；其他类型冲突为 new_value。
- 内容安全（`risk_flags=[]`）；仍属实验合成数据，不当作公开语料。

## 3. `exp_full_plus`（轻量落盘 22:18，可用；PENDING 项见 3.4）

### 3.1 来源与规模（实测）

| 源 | raw 原始 | 最终纳入 | 去重/说明 |
|---|---|---|---|
| SoulChat | 258,353 段（865MB） | 旧 exp_full 中 258,133 段（含去重后） | 复用 exp_full，不重解析 |
| CounselTrajD / SmileChat | 7,672 段（36.6MB） | 旧 exp_full `aux_counseltraj` 7,672 段 | 复用 exp_full |
| PsyDT train | 4,760 段 / 86,054 对 / 47.77MB | **4,760 段 / 86,054 对 / 5,824,527 tokens** | messages（system 保留）；topic=normalizedTag；官方 test 4,311 段→official_test |
| CPsyCounD | 3,134 段 / 7.98MB | **3,105 段 / 24,165 对 / 1,112,335 tokens** | history+instruction+output；精确 -4、near-dup -25；topic=心理咨询 |
| roleplay-chinese | 22,424 段 / 41.36MB | **16,310 段 / 45,304 对 / 5,650,839 tokens** | 場景→system、過去的對話→history、當前對話→user、output→assistant；near-dup -6,114；繁体保留；无官方 test → 分层留出 |
| MindEcho | 663 段 / 1.74MB | **663 段 / 1,985 对 / 323,093 tokens** | system+conversations；topic=心理陪伴 |
| Muice train | 3,376 段 / 0.83MB | **3,339 段 / 3,789 对 / 118,891 tokens** | 精确 -3、near-dup -34；官方 test 100 段→official_test；CC-BY-NC-4.0 |
| TreeHoleEcho | 1,012 段 / 0.41MB | **1,012 段 / 1,012 对 / 62,909 tokens** | instruction→system、input→user、output→assistant；topic=情绪树洞 |
| **新源合计** | 35,369 段 | **29,189 段 / 162,309 对 / 13,092,594 tokens** | 精确 -7、近重复 -6,173；422,509 消息/15,955,520 tokens（去重前） |
| CounselTrajD psydt_derived / cpsycound_derived | 2,595 / 697 | ❌ 不加 | 与 raw psydt / cpsycound 同源，防重复计数 |
| chinese_fineweb_edu | 1.5GB parquet | ❌ 本 pass 未纳入 | 非对话；通用文本流，需另起任务；要达 +50–150% 需它或更多外部源 |

### 3.2 去重与切分（实测）

- 结构转换：35,369 段全部保留（0 结构丢弃；roleplay 合并连续同角色 3 次、mindecho 1 次）。
- 精确去重（新源内部）：35,369→35,362（剔 7：cpsycound 4、muice 3；无跨源精确重复）。
- 近重复（新源内部，char 5-gram，64-perm MinHash，16×4 LSH，精确 Jaccard≥0.80）：候选 33,642 对，J≥0.5 27,122 对，J≥0.8 6,966 对；组件 3,524 个；剔 **6,173**（roleplay 6,114、cpsycound 25、muice 34）→ **29,189 段**。roleplay 22,424→16,310（同场景/同上下文多轮样本高度重叠，每组件留 1 代表）。
- 切分（新源，按 source hash priority 95/2.5/2.5；在去重后切分）：

| source | train 段/对/tokens | new_heldout val 段/对/tokens | new_heldout test 段/对/tokens | 合计 |
|---|---|---|---|---|
| psydt | 4,522 / 81,849 / 5,537,710 | 119 / 2,078 / 141,774 | 119 / 2,127 / 145,043 | 4,760 / 86,054 / 5,824,527 |
| cpsycound | 2,949 / 22,945 / 1,055,699 | 78 / 624 / 28,256 | 78 / 596 / 28,380 | 3,105 / 24,165 / 1,112,335 |
| roleplay_chinese | 15,494 / 42,604 / 5,347,343 | 408 / 1,416 / 153,974 | 408 / 1,284 / 149,522 | 16,310 / 45,304 / 5,650,839 |
| mindecho | 629 / 1,884 / 306,397 | 17 / 51 / 8,413 | 17 / 50 / 8,283 | 663 / 1,985 / 323,093 |
| muice | 3,173 / 3,590 / 112,593 | 83 / 102 / 3,307 | 83 / 97 / 2,991 | 3,339 / 3,789 / 118,891 |
| treeholeecho | 962 / 962 / 59,792 | 25 / 25 / 1,588 | 25 / 25 / 1,529 | 1,012 / 1,012 / 62,909 |
| **合计** | **27,729 / 153,834 / 12,419,534** | **730 / 4,296 / 337,312** | **730 / 4,179 / 335,748** | **29,189 / 162,309 / 13,092,594** |

- 旧 exp_full：train 256,357 段/1,774,595 对/114,077,152 tokens；val 4,715/32,133/2,092,875；test 4,733/32,384/2,128,684；合计 265,805/1,839,112/118,298,711。

### 3.3 最终文件与规模

| 文件 | 行数 | bytes | SHA-256（完整见 MANIFEST） | 说明 |
|---|---|---|---|---|
| `data/exp_full_plus/dialogues_train.jsonl` | 284,086 | 1,048,286,563 | `466d27c2…e3d4d` | 旧 train 字节前缀（prefix SHA 已核验=d11cc328…）+ 新 train 追加 |
| `data/exp_full_plus/pairs_train.jsonl` | 1,928,429 | 6,207,783,333 | `2be37952…64e29` | 旧 train 前缀 SHA 已核验=142b2d5e… + 新 train 追加 |
| `data/exp_full_plus/dialogues_val.jsonl` | 4,715 | 17,564,705 | `ce86d714…c538c` | 旧 val，字节不变（同 exp9 SHA） |
| `data/exp_full_plus/pairs_val.jsonl` | 32,133 | 101,642,999 | `19216fac…7830c5` | 旧 val，字节不变 |
| `data/exp_full_plus/dialogues_test.jsonl` | 4,733 | 17,825,336 | `b7680a67…762121` | 旧 test，字节不变，封存 |
| `data/exp_full_plus/pairs_test.jsonl` | 32,384 | 104,875,009 | `563ed339…d4a97d` | 旧 test，字节不变，封存 |
| `data/exp_full_plus/new_heldout/dialogues_val.jsonl` | 730 | 2,432,857 | `9c1e0430…ff3f8` | 新源独立 val（不混旧 val） |
| `data/exp_full_plus/new_heldout/pairs_val.jsonl` | 4,296 | 16,128,438 | `ad6f979c…125ce` | 新源独立 val |
| `data/exp_full_plus/new_heldout/dialogues_test.jsonl` | 730 | 2,423,673 | `097232f7…49469` | 新源独立 test（不混旧 test） |
| `data/exp_full_plus/new_heldout/pairs_test.jsonl` | 4,179 | 16,209,541 | `b77af6e6…2ce26` | 新源独立 test |
| `data/exp_full_plus/official_test/dialogues_psydt_official_test.jsonl` | 4,311 | 25,789,779 | `6e2ddd6e…b31b7` | 官方 test，排除训练；3,624,541 tokens |
| `data/exp_full_plus/official_test/dialogues_muice_official_test.jsonl` | 100 | 79,536 | `179a0a82…d50c` | 官方 test，排除训练；2,740 tokens |

- **总规模**：old 265,805 段/1,839,112 对/118,298,711 tokens + 新 29,189 段/162,309 对/13,092,594 tokens = **294,994 段 / 2,001,421 对 / 131,391,305 tokens**（**+11.07%**；train-only +10.50%）。
- **exp_full_plus train/val/test**：train **284,086 段 / 1,928,429 对 / 126,496,686 tokens**；val 4,715 / 32,133 / 2,092,875（旧）；test 4,733 / 32,384 / 2,128,684（旧、封存）。
- 验证：old val/test 四文件 SHA 与 exp9 manifest 完全一致；old train 前缀（dialogues 957,906,867 bytes、pairs 5,600,232,945 bytes）SHA 分别等于 `d11cc328…`、`142b2d5e…` → 旧集字节级未改。
- 风险旗标（新源全量 29,189 段，advisory，未删内容）：带任一旗标 843 段；self_harm_mention 308、violence_mention 286、sexual_content_mention 213、sensitive_topic_sexual 56、garbled_or_low_quality 38、pii_pattern_mention 1。带 system 26,084 段（psydt 4,760 + roleplay 16,310 + mindecho 663 + muice 3,339 + treehole 1,012；cpsycound 无 system）。

### 3.4 去重/防泄漏检查：已完成 vs PENDING

**已完成（轻量版实测）**
- 新源内部精确去重（7 条）、新源内部 MinHash/LSH 近重复（J≥0.80，剔 6,173 条）；新源切分在去重后 → 新源内部精确/近重复跨 split 无残留（按构造；组件只留 1 代表）。
- 旧 exp_full train/val/test 字节级原样（旧集内部沿用 exp9 已证：跨 split pair/user/assistant key 重合 0；本轮因内存未重扫）。
- 新源与旧 val/test 文件不混合：new_heldout 独立；official_test 独立。
- synth_plus 与既有 eval/dev/probes 全量重叠核验通过（§2.4）。
- 文件级 SHA/行数/pairs 数量一致（上述）。

**PENDING（未做；已在 README/DATA_CARD/MANIFEST/stats 明示；全量脚本 `scripts/build_exp_full_plus.py` 已实现）**
1. 新源 × 旧 exp_full（train/val/test）精确去重（旧对话 265,805 段 exact-hash 扫描；约 73s、~120MB）。
2. 新源 × 旧 exp_full 近重复 J≥0.80（old 对话 bottom-8 char-5gram sketch 候选 + 精确 Jaccard 验证；约 60–90s、~200MB）。
3. pair/user/assistant key 跨 split 去污染（old pairs_train 1,774,595 对 / 5.6GB 扫描，~2 分钟、~500MB）：old train vs old val/test 复验；新 heldout×old train → 改归 train；新 train×old val/test → 删新段；新 val/test×新 train/跨 val-test → 改归 train；复核 key 重合 0。
- **限制**：补检前，`exp_full_plus` 新源部分与 `train_mix` 新源 natural 行不得声称已与旧 exp_full 完全去重/无泄漏；严格用旧 val/test 做泛化评测时，请先只用 `source in ['soulchat','aux_counseltraj']` 或等补检。

### 3.5 schema 与 system 口径

- dialogue：`exp_full_dialogue_v1` + `has_system/n_system_messages/raw_index`；`messages[{role,content}]`，role∈{system,user,assistant}；system 保留在顶部。
- pair：`exp_full_pair_v1` + `has_system_context`；`context` 可含开头 system；`n_context_msgs/n_context_tokens` 含 system；**system 保留但不作为 user 检索/query；`user` 字段只含用户话**。
- `topic`：psydt=normalizedTag；cpsycound=心理咨询；roleplay=角色扮演；mindecho=心理陪伴；muice=角色扮演；treehole=情绪树洞；`topic_raw` 保留原始 type/emotion（psydt 为 normalizedTag）。
- `license/license_tag`：PsyDT research-only；CPsyCounD CC-BY-SA-4.0；Muice CC-BY-NC-4.0；roleplay/mindecho/treehole 标 upstream-to-verify；exp_full 原 license 保留。
- `risk_flags`：沿用 exp9 六类；仅提示不删。
- `source`：旧行 `soulchat`/`aux_counseltraj` 不变；新源 `psydt`/`cpsycound`/`roleplay_chinese`/`mindecho`/`muice`/`treeholeecho`。

## 4. `train_mix`（已落盘 22:18）

- `data/train_mix.jsonl`：**120,000 行 / 324,663,155 bytes / 41,106,963 tokens**；SHA `0bac2a7fea665f8d27624d870fb306ea56c9b2e804e85f05afa9d85dac5a243d`。
  - natural **72,000 行 / 34,010,356 tokens**：旧 exp_full train 48,000（soulchat 39,576 + aux 8,424）+ 新源 train 24,000（psydt 12,714；cpsycound 3,574；roleplay 6,699；mindecho 275；muice 587；treehole 151）。
  - synthetic **48,000 行 / 7,096,607 tokens**（synth_plus train 全部）。
  - **按行 natural 60% / synth 40%；按 tokens natural 82.74% / synth 17.26%**（自然保留完整 context，平均 472 tok/行；合成 148 tok/行）。若按 token 均衡，请提高 synth 采样概率（~0.45–0.5）或只用 synth 文件续训。
- `data/train_natural.jsonl`：72,000 行 / 240,768,525 bytes / 34,010,356 tokens（natural 单独）；`data/synth_plus/train.jsonl` 48,000 行 / 83.94MB / 7,096,607 tokens（synth 单独）。
- 采样权重：old 48,000/1,774,595 = 2.705%；new 24,000/153,834 = 15.60%；synth 48,000/48,000 = 100%。明细/SHA/来源/risk 见 `data/train_mix_stats.json`。
- 仅采 train：old val/test、new_heldout、official_test、synth dev、exp13/15/19/21/23 eval/dev/probes 未采。
- 行字段：`row_kind=natural|synthetic`；natural `schema=exp25_natural_v1`（`history/current/gold/system/...`）；synthetic `schema=exp25_synth_plus_v1`（`fact*/conflict_type/...`）；均含 `n_*_tokens`、`source`、`risk_flags`。natural risk_any 9,395 行（unfiltered，未删）。
- 核验：120,000 行全部可解析且含 history/current/gold/n_total_tokens；row_kind synthetic 48,000 / natural 72,000；source 分布与统计一致（见 `reports/` 验证日志/`train_mix_stats.json`）。
- **PENDING 限制**：新源 natural 24,000 行来自轻量落盘 new train pairs，尚未与旧 val/test 做 pair-key/近重复去污染；严格评测前等补检或按 `source` 过滤新源。

## 5. 给各训练的接口

- **fast-scale**：`data/train_mix.jsonl`（120k 行 / 41.1M tokens；natural 60%/synth 40% 按行；natural 82.7%/synth 17.3% 按 tokens）；或 `data/synth_plus/train.jsonl`（48k / 7.10M tokens）单独加；`dev.jsonl` 仅监控。字段兼容 exp15；`fact/fact_age/fact_type/fact_aliases/fact_polarity/conflict_type/question_style/distractor` 可用于加权/分桶。
- **slow-scale**：`exp_full_plus/pairs_train.jsonl`（1,928,429 对/6.21GB）或 `data/train_natural.jsonl` + `synth_plus/train.jsonl` 自配；`new_heldout` 做新源泛化；`fact_age` 1..16 支持长程/复习课程；natural 行 history 未截断，按需 cap；system 存在 `system` 字段、不进 history（`n_context_tokens` 含 system，新源行注意）。
- **behavior-scale**：`exp_full_plus/pairs_train.jsonl` = old 1,774,595（soulchat 1,462,235 + aux_counseltraj **312,360**，带 `assistant_dialogue_act`/`user_dialogue_act`）+ 新源 153,834（psydt 81,849；cpsycound 22,945；roleplay 42,604；mindecho 1,884；muice 3,590；treehole 962；**无人工 act 弱标签，不伪造**）。`pairs_val` 32,133（旧；aux 5,730 带 act）；`pairs_test` 32,384（旧；aux 6,030；封存）；new_heldout val/test 4,296/4,179（新源，无 act）。每行带 `source/source_dataset/topic/license_tag/risk_flags`；新源 `has_system_context`。
- **test 封存**：`exp_full_plus/*_test.jsonl` = 旧 exp_full test 字节不变；`new_heldout_test`、`official_test` 仅评估，不训练/调参/选 checkpoint。

## 6. 使用边界与禁止事项

1. **experimental-only / unfiltered**：含自伤/自杀、性/色情、硬暴力、性心理、PII、未成年角色扮演、玄幻暴力等敏感/危机内容；仅本地研究；**不得再分发、商用、公开或直接用于产品训练**。
2. 不把 `exp_full_plus` 新源/`train_mix` 当作已完成安全过滤或严格去污染的数据；PENDING 项未补前禁止声称“跨 split 完全无泄漏”。
3. 不用 `test` / `new_heldout_test` / `official_test` 训练/调参/选 checkpoint；安全/危机评测另建独立集（F17 不混）。
4. license：roleplay/mindecho/treehole/muice/psydt/cpsycound 需上游核实；CPsyCounD CC-BY-SA 有 ShareAlike 义务；Muice CC-BY-NC 仅非商用；PsyDT/SoulChat research-only；roleplay 繁体保留。
5. 不把 `synth_plus/dev`、`train_mix` 外的既有 eval/dev/probes 混入训练。

## 7. 复现

```powershell
cd D:\SurgeMind\experiments\exp25_corpus_plus
..\..\.venv\Scripts\python.exe scripts\build_synth_plus.py --train-n 48000 --dev-n 1200   # ~13s
..\..\.venv\Scripts\python.exe scripts\verify_synth_overlap.py                          # ~6s
..\..\.venv\Scripts\python.exe scripts\land_minimal.py                                  # ~49s（轻量落盘，本轮实际跑）
# 内存允许时补全量 old 集检查并升级 stats/MANIFEST（约 5-6 分钟；1 核 <1GB）
..\..\.venv\Scripts\python.exe scripts\build_exp_full_plus.py
```

脚本：`build_synth_plus.py`、`verify_synth_overlap.py`、`land_minimal.py`、`build_exp_full_plus.py`、`build_train_mix.py`。
报告/日志：`reports/synth_overlap_check.json`、`reports/land_minimal.log`、`reports/exp_full_plus_build.log`（被停前全量日志）。
