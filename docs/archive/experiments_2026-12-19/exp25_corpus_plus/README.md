# exp25 `corpus_plus` — 大语料扩容（实验数据，unfiltered，仅本地研究）

> 用户口径（2026-12-18 21:38）：“效果不好就扩充语料数据和参数，大力出奇迹，离 3B 上限还远着呢”。
> 本目录负责**数据侧扩容**：自然对话新增源 + 大规模多轮合成事实语料 + 给 fast/slow/behavior 的 train_mix/接口。
> 不改 product、不改旧 exp9/exp_full/旧数据；只写 `experiments/exp25_corpus_plus/`（+ docs/design 简报）。
> CPU-only，不占 GPU，不训练模型；实验数据**不做安全过滤**（仅结构清理/去重/防泄漏/排除官方 test；保留风险旗标）。

## 0. 当前状态（2026-12-18 22:18 更新）

| 交付物 | 状态 | 路径 | 规模 |
|---|---|---|---|
| `synth_plus` 合成多轮事实语料 | ✅ **已落盘可用** | `data/synth_plus/{train,dev}.jsonl` | **48,000 train / 1,200 dev**；7,096,607 / 178,814 tokens；83.94MB / 2.10MB |
| `synth_plus` 重叠核验 | ✅ 完成 | `reports/synth_overlap_check.json` | 对 28 个既有 eval/dev/probes（2,522 行）：exact current=0、exact (current,gold)=0、full=0；共享 fact 候选 73,871 对 max Jaccard=0.2841，≥0.5 对=0 |
| `exp_full_plus` 自然对话集 | ✅ **轻量落盘完成（22:18）**；old 集全量扫描/去污染标 PENDING | `data/exp_full_plus/` | old 265,805 段/1,839,112 对/118.30M tokens 原样；新源 **29,189 段/162,309 对/13,092,594 tokens**（train 27,729/153,834/12,419,534；new_heldout val 730/4,296/337,312；test 730/4,179/335,748）；合计 294,994 段/2,001,421 对/**131,391,305 tokens（+11.07%）**；train 文件 284,086 段/1,928,429 对/**126,496,686 tokens** |
| `train_mix` 便捷训练视图 | ✅ **已落盘（22:18）** | `data/train_mix.jsonl` | **120,000 行 / 324.66MB / 41,106,963 tokens** = natural 72,000（旧 48,000 + 新 24,000；34,010,356 tokens）+ synth 48,000（7,096,607 tokens）；按行 natural 60% / synth 40%，按 tokens natural 82.74% / synth 17.26% |
| `DATA_CARD.md` / `MANIFEST.json` | ✅ 已更新（含 PENDING 声明） | 根目录 / `data/exp_full_plus/` / `data/synth_plus/` | — |

> ⚠️ 2026-12-18 21:49 系统内存告急，root 停止 `build_exp_full_plus.py`（全量版在 old pairs_train 扫描阶段，未写任何 exp_full_plus 文件，旧 exp_full 未动）。22:16 root 放行后执行轻量版 `scripts/land_minimal.py`（实测 **48.7 秒**，1 核，free virt 16.6→最低约 11.4GB，内存<700MB）：新源转换/结构清理/新源内部精确+MinHash 近重复/分层切分/复制旧 exp_full/追加新 train/new_heldout/official_test + train_mix 全部完成。**未做（PENDING）**：新源×旧 exp_full 的精确/近重复去重、old pairs_train 5.6GB 的 pair/user/assistant key 扫描与跨 split 去污染；全量脚本 `scripts/build_exp_full_plus.py` 已就绪，待内存允许时补跑并更新本文件。补跑前不得声称新源部分与旧 exp_full 已完全去重/去污染。

**旧 val/test 字节不变验证**：`dialogues_val` SHA `ce86d714…`、`pairs_val` SHA `19216fac…`、`dialogues_test` SHA `b7680a67…`、`pairs_test` SHA `563ed339…` 与 exp9 exp_full manifest 完全一致；`dialogues_train` 前缀为旧 train 字节（新 train 追加于尾部）。

## 1. `synth_plus`（已可用，fast/slow 可直接读）

- 文件：`data/synth_plus/train.jsonl`（48,000 行 / 83.94MB / **7,096,607 tokens** / SHA `f274837d…`）；`dev.jsonl`（1,200 行 / 178,814 tokens，仅监控，不混训）；`stats.json`；`README.md`。
- schema：`exp25_synth_plus_v1`，与 exp15 兼容：`history:[{user,assistant}]`、`current`、`gold`、`fact`、`fact_type`、`fact_age`；新增 `fact_aliases`、`fact_polarity`、`expected_polarity`、`fact_kind`、`question_style`、`conflict_type`、`old_fact`、`distractor`、`multi_facts`、`n_*_tokens` 等。
- 7 类事实：name 6,188 / pref 7,132 / plan 6,685 / entity 6,992 / relation 6,293 / negation 6,761 / multi_fact 7,949。
- age 1..16（均值 9.16 轮 history，最长 19 轮；1–4 占 40%、5–8 占 23%、9–16 占 37%）。
- 冲突：`new_value` 10,532（21.9%）+ `polarity_flip` 4,448（9.3%）；干扰项 11,067（23.1%）；问法 paraphrase 22,408 / direct 14,365 / indirect 11,227。
- 每轮均为多轮 user/assistant 对话（非单轮 QA）；填充语 60 组 + 7 组两轮连贯小对话。
- 与既有 eval/dev/probes 零重叠（exact current / (current,gold) / full-dialogue 均 0；共享 fact 候选 max Jaccard 0.2841、≥0.5 对 0）。
- 详细字段/设计/限制见 `data/synth_plus/README.md`。

## 2. `exp_full_plus`（自然对话扩容；构建脚本就绪）

### 2.1 来源与纳入决策

| 源 | raw 文件 | 原始段 | 处理 | 纳入 |
|---|---|---|---|---|
| SoulChat | `soulchat/SoulChatCorpus-sft-multi-Turn.json` (865MB) | 258,353 | 已全量在 exp_full（265,805 段含 SoulChat 258,133） | 复用 exp_full，不重解析 |
| CounselTrajD / SmileChat | `counseltraj/smilechat_derived.jsonl.gz` (36.6MB) | 7,672 | 已在 exp_full 作 `aux_counseltraj` | 复用 exp_full |
| PsyDT | `psydt/PsyDTCorpus_train_mulit_turn_packing.json` (47.8MB) | 4,760 段 / 86,054 对 / system 4,760 | 统一转 messages（system 保留）；topic=`normalizedTag`；**官方 test 4,311 段移入 `official_test/` 不混训** | ✅ 新增 train |
| CPsyCounD | `cpsycound/CPsyCounD.json` (8.0MB) | 3,134 段（history+instruction+output） | 重建 messages；CC-BY-SA-4.0；topic=心理咨询 | ✅ 新增 train |
| roleplay-chinese | `roleplay_chinese/alpaca_format.json` (41.4MB) | 22,424 段 | 解析 `場景`→system、`過去的對話` Human/Assistant→history、`當前對話`→user、output→assistant；繁体保留；topic=角色扮演；上游许可待核 | ✅ 新增 train |
| MindEcho | `mindecho/mindecho_chat.json` (1.7MB) | 663 段 | system + conversations(from human/gpt)→messages；topic=心理陪伴 | ✅ 新增 train |
| Muice | `muice/train.jsonl` (0.83MB) | 3,376 段；**官方 test 100 段移入 `official_test/`** | system + conversation→messages；CC-BY-NC-4.0；topic=角色扮演 | ✅ 新增 train |
| TreeHoleEcho | `treeholeecho/data.jsonl` (0.41MB) | 1,012 段 | instruction→system, input→user, output→assistant；topic=情绪树洞 | ✅ 新增 train |
| CounselTrajD psydt/cpsycound derived | `counseltraj/psydt_derived.jsonl.gz` (2,595 段), `cpsycound_derived.jsonl.gz` (697 段) | — | 与 raw psydt / cpsycound 同源；避免重复计数 | ❌ 不加（raw 优先） |
| chinese_fineweb_edu | 1.5GB parquet（2 文件） | 通用预训练文本 | 非对话；本 pass 未转（可选世界知识流，需 pyarrow+独立内存/时间） | ❌ 本 pass 不纳入 |

### 2.2 转换与结构清洗（22:18 实测落盘）

- 原始新源：psydt 4,760、cpsycound 3,134、roleplay 22,424（解析失败 0）、mindecho 663、muice 3,376、treehole 1,012，合计 35,369 段；结构转换后 `retained_structural=35,369`（0 结构丢弃；roleplay 合并连续同角色 3 次、mindecho 1 次）。
- 新源 token：去重前 422,509 条消息 = **15,955,520 tokens**；最终纳入 29,189 段 = **13,092,594 tokens**（train 12,419,534 + new_heldout val 337,312 + test 335,748）。
- 官方 test（排除）：PsyDT 4,311 段 / 3,624,541 tokens / 25.79MB；Muice 100 段 / 2,740 tokens / 79.5KB → `official_test/dialogues_{psydt,muice}_official_test.jsonl`；不混 train/val/test。
- 新源内部精确去重：35,369→35,362（剔 7 条：cpsycound 4、muice 3；无跨源精确重复）；新源内部 MinHash/LSH 近重复（char 5-gram，64-perm，16×4，精确 Jaccard≥0.80）：再剔 **6,173** 条（cpsycound 25、roleplay **6,114**、muice 34）→ **29,189 段**。roleplay 22,424→16,310（同场景/同上下文多轮样本高度重叠，保留每近重复组件 1 个代表）。
- 新源最终按 source（train / new_heldout val / test）：
  - psydt：4,522 / 119 / 119（总 4,760 段/86,054 对/5,824,527 tokens）
  - cpsycound：2,949 / 78 / 78（3,105 / 24,165 / 1,112,335）
  - roleplay_chinese：15,494 / 408 / 408（16,310 / 45,304 / 5,650,839）
  - mindecho：629 / 17 / 17（663 / 1,985 / 323,093）
  - muice：3,173 / 83 / 83（3,339 / 3,789 / 118,891）
  - treeholeecho：962 / 25 / 25（1,012 / 1,012 / 62,909）
  - 合计：27,729 / 730 / 730 段（29,189 段）；153,834 / 4,296 / 4,179 对（162,309 对）；12,419,534 / 337,312 / 335,748 tokens（13,092,594）。
- 风险旗标（新源全量 29,189 段，advisory only，未删内容）：带任一旗标 843 段；self_harm_mention 308、violence_mention 286、sexual_content_mention 213、sensitive_topic_sexual 56、garbled_or_low_quality 38、pii_pattern_mention 1。26,084 段带 system（psydt 4,760 + roleplay 16,310 + mindecho 663 + muice 3,339 + treehole 1,012；cpsycound 无 system）。

### 2.3 文件与 schema（落盘后以 MANIFEST 为准）

- `data/exp_full_plus/dialogues_{train,val,test}.jsonl`、`pairs_{train,val,test}.jsonl`
  - **旧 exp_full 六文件字节级原样**复制为前缀（train 追加新源 train；val/test 保持旧 exp_full，旧 test 封存不变）。
  - 新增源只进入 train；新源独立留出放 `data/exp_full_plus/new_heldout/{dialogues,pairs}_{val,test}.jsonl`（不污染旧 val/test）。
  - `official_test/` 仅存放官方 test（eval 用）。
- 与 exp_full 同 schema：
  - dialogue：`exp_full_dialogue_v1` + `has_system`、`n_system_messages`、`raw_index`；`messages:[{role,content}]`，`role∈{system,user,assistant}`；**system 保留在 messages 顶部，不并入 user**（source 原 system；roleplay 场景拼入 system）。
  - pair：`exp_full_pair_v1` + `has_system_context`；`context` 可含 `system` 消息（位于开头）；`n_context_msgs`/`n_context_tokens` 含 system；**user 检索/训练查询只用 `user` 字段，不把 system 当 user**。
  - `topic`：psydt=normalizedTag；cpsycound=心理咨询；roleplay=角色扮演；mindecho=心理陪伴；muice=角色扮演；treehole=情绪树洞；`topic_raw` 保留原始 type/emotion。
  - `license`/`license_tag`：PsyDT research-only；CPsyCounD CC-BY-SA-4.0；Muice CC-BY-NC-4.0；roleplay/mindecho/treehole 标注 upstream license to verify；exp_full 原 license 保留。
  - `risk_flags`：沿用 exp9 旗标（self_harm_mention / sexual_content_mention / violence_mention / pii_pattern_mention / garbled_or_low_quality / sensitive_topic_sexual）；仅提示不删内容。

### 2.4 待补检查（全量 builder；stats/MANIFEST 已标 PENDING）

- 新源 × 旧 exp_full（train/val/test）精确去重：旧对话 265,805 段 exact-hash 扫描（约 73s，1 核，~120MB）。
- 新源 × 旧 exp_full 近重复（J≥0.80）：old 对话 bottom-8 char-5gram sketch 候选 + 精确 Jaccard 验证（约 60–90s，1 核，~200MB）。
- 跨 split pair 级去污染：old pairs_train（5.6GB）扫描，与 old val/test 互验 + 新源 train×old val/test + 新源 heldout×old train 冲突改归 train / 删新 train 冲突（约 2 分钟，~500MB）。
- 这些都在 `scripts/build_exp_full_plus.py` 实现；`scripts/land_minimal.py` 仅做轻量最小落盘（新源转换/去重/切分/复制旧集/出 train_mix），跳过的项会在 stats/MANIFEST 明确写 `PENDING`。
- **Token 目标**：旧 exp_full 118.30M；新源对话实际 +13,092,594（**+11.07%**；train-only +10.50%），**对话源上限达不到 +50–150%**；若要达标需另加 `chinese_fineweb_edu` 通用文本流或更多外部源（本 pass 未纳入，需 root 决策）。

## 3. `train_mix`（已落盘 22:18；fast/slow 直接读）

- `data/train_mix.jsonl`：**120,000 行 / 324,663,155 bytes（324.7MB）/ 41,106,963 tokens**；SHA `0bac2a7f…`。
  - natural 72,000 行 / 34,010,356 tokens：旧 exp_full train 48,000（soulchat 39,576 + aux 8,424）+ 新源 train 24,000（psydt 12,714 + cpsycound 3,574 + roleplay 6,699 + mindecho 275 + muice 587 + treehole 151）。
  - synthetic 48,000 行 / 7,096,607 tokens（synth_plus train 全部）。
  - **按行 natural 60% / synth 40%；按 tokens natural 82.74% / synth 17.26%**（自然行保留完整 context，平均 472 tokens/行；合成平均 148 tokens/行）。若训练按 token 均衡，请相应提高 synth 采样概率或只用 synth 文件续训。
- `data/train_natural.jsonl`：72,000 行 / 240,768,525 bytes / 34,010,356 tokens（natural 单独，便于 slow/synth 自配比）；synth 单独在 `data/synth_plus/train.jsonl`（48,000 行 / 83.94MB / 7,096,607 tokens）。
- 采样权重：old 48,000/1,774,595=2.705%；new 24,000/153,834=15.60%；synth 48,000/48,000=100%。明细/SHA/按 source 分布/risk 统计见 `data/train_mix_stats.json`。
- 仅采样 train：old val/test、new_heldout、official_test、synth dev、exp13/15/19/21/23 eval/dev/probes 一律不采。
- 行字段：`row_kind`=`natural|synthetic`；natural `schema=exp25_natural_v1`（`history/current/gold/system/...`）；synthetic `schema=exp25_synth_plus_v1`（`fact*/conflict_type/...`）；每行含 `n_*_tokens`、`source`、`risk_flags`；natural risk_any 9,395 行（unfiltered，未删）。
- **PENDING 限制**：新源 natural 24,000 行来自轻量落盘的 new train pairs，尚未与旧 val/test 做 pair-key/近重复去污染；严格评测前请等全量补检，或按 `source` 过滤掉 6 个新源，只用 soulchat/aux。

## 4. 给 fast-scale / slow-scale / behavior-scale 的接口

- **fast-scale**：`data/train_mix.jsonl`（120k 行 / 41.1M tokens；natural 60%/synth 40% 按行；自然 82.7%/合成 17.3% 按 tokens）；或 `data/synth_plus/train.jsonl`（48k/7.10M tokens）单独加。字段与 exp15 兼容：`history/current/gold/fact/fact_type/fact_age/source/risk_flags`；`row_kind` 区分自然/合成；`fact_aliases/fact_polarity/conflict_type/question_style/distractor` 可用于分桶评估。`dev.jsonl` 仅监控。
- **slow-scale**：`exp_full_plus/pairs_train.jsonl`（1,928,429 对/6.21GB）或 `train_natural` + `synth_plus/train` 自定义配比；`fact_age` 1..16 支持长程/复习课程；新源 system 在 `context` 开头或 natural 行 `system` 字段，不要并入 user；`new_heldout/` 做新源泛化；`dev.jsonl` 仅监控。
- **behavior-scale**：`exp_full_plus/pairs_{train,val,test}.jsonl` 每行带 `source/source_dataset/dialogue_id/turn_index/topic/risk_flags/license_tag`；`pairs_train` 1,928,429 = 旧 1,774,595（soulchat 1,462,235 + aux_counseltraj **312,360** 带 `assistant_dialogue_act`/`user_dialogue_act`）+ 新源 153,834（psydt 81,849 / cpsycound 22,945 / roleplay 42,604 / mindecho 1,884 / muice 3,590 / treehole 962）；新增源**无人工 act 弱标签**（不伪造），可按 source 拆分做行为头预训练或规则弱标注；`pairs_val` 32,133（aux 5,730 带 act）、`pairs_test` 32,384（aux 6,030；封存）；新源 heldout 在 `new_heldout/`（4,296/4,179，无 act）。
- **test 封存**：`exp_full_plus/{dialogues,pairs}_test.jsonl` = 旧 exp_full test，字节不变；不得用于训练/调参；`new_heldout_test` 与 `official_test` 同样仅评估。

## 5. 风险与已知限制

- **unfiltered 实验数据**：自伤/自杀、性/色情、硬暴力、性心理、PII、角色扮演暴力/未成年设定等可能保留；仅本地研究，不可直接用于产品训练/公开分发；`risk_flags` 只是提示。
- roleplay 繁体未转简体（保留原文，避免改写）；其场景在 system 中，pair context 含 system；训练端若不使用 system，则场景信息丢失（需在 loader 里显式处理）。
- 新源很多是单轮/少轮（Muice 1.16 轮/段、TreeHole 1 轮/段、MindEcho ~3 轮）；Nature 长上下文仍以 SoulChat/PsyDT/CPsyCounD 为主。
- 近重复阈值 0.80 + 字符 5-gram；roleplay 同场景多轮样本互相高度重叠，按 J≥0.80 合并到代表，会损失约 6k 段（保留最长/优先代表）；如需“全部保留”可调阈值重跑。
- `chinese_fineweb_edu` 未纳入 → 新增 tokens 仅约 +11–13%，未达 +50–150% 目标；报告实际数，不虚报。
- 最小落盘版跳过的 old 集检查已在 `README/DATA_CARD/MANIFEST/stats` 明确标 PENDING；在补全前不要用 exp_full_plus 新源部分做严格跨 split 泛化结论；严格用旧 val/test 评测时先只用 `source in ['soulchat','aux_counseltraj']` 或等 `scripts/build_exp_full_plus.py` 补跑。

## 6. 脚本与复现

```powershell
cd D:\SurgeMind\experiments\exp25_corpus_plus
..\..\.venv\Scripts\python.exe scripts\build_synth_plus.py --train-n 48000 --dev-n 1200   # 已跑，~13s
..\..\.venv\Scripts\python.exe scripts\verify_synth_overlap.py                          # 已跑，~6s
# 轻量最小落盘（root 放行后；1 核、<700MB、~60-90s）
..\..\.venv\Scripts\python.exe scripts\land_minimal.py
# 全量版（内存允许时补 old 集 exact/near-dup + pair-key 去污染；约 5-6 分钟）
..\..\.venv\Scripts\python.exe scripts\build_exp_full_plus.py
```

实验数据，unfiltered；仅本地研究；不对外分发；不直接作为产品/公开语料；test 封存。
