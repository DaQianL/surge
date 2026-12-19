# exp_full_plus — 自然对话扩容（exp_full 原样 + 6 个新源）

> 实验数据，**unfiltered**；仅本地研究；不可直接用于产品/公开语料；旧 test 封存。详细口径/限制见 `../../README.md`、`../../DATA_CARD.md`、`MANIFEST.json`、`stats.json`。
> 状态：**轻量落盘完成（2026-12-18 22:18）**；old 集全量扫描/去污染标 **PENDING**（`scripts/build_exp_full_plus.py` 待内存允许补跑）。

## 文件
| 文件 | 行数 | bytes | 说明 |
|---|---|---|---|
| `dialogues_train.jsonl` | 284,086 | 1,048,286,563 | 旧 exp_full train 字节前缀 + 新源 train 27,729 段追加；126,496,686 tokens |
| `pairs_train.jsonl` | 1,928,429 | 6,207,783,333 | 旧 train 1,774,595 对 + 新源 train 153,834 对；126,496,686 tokens |
| `dialogues_val.jsonl` | 4,715 | 17,564,705 | 旧 exp_full val 字节不变（SHA `ce86d714…`） |
| `pairs_val.jsonl` | 32,133 | 101,642,999 | 旧 val 字节不变（SHA `19216fac…`） |
| `dialogues_test.jsonl` | 4,733 | 17,825,336 | 旧 exp_full test 字节不变、封存（SHA `b7680a67…`） |
| `pairs_test.jsonl` | 32,384 | 104,875,009 | 旧 test 字节不变、封存（SHA `563ed339…`） |
| `new_heldout/dialogues_val.jsonl` / `pairs_val.jsonl` | 730 / 4,296 | 2,432,857 / 16,128,438 | 新源独立 val（2.5%）；337,312 tokens |
| `new_heldout/dialogues_test.jsonl` / `pairs_test.jsonl` | 730 / 4,179 | 2,423,673 / 16,209,541 | 新源独立 test（2.5%）；335,748 tokens；仅评估 |
| `official_test/dialogues_psydt_official_test.jsonl` | 4,311 | 25,789,779 | PsyDT 官方 test；3,624,541 tokens；不混训 |
| `official_test/dialogues_muice_official_test.jsonl` | 100 | 79,536 | Muice 官方 test；2,740 tokens；不混训 |
| `stats.json` / `MANIFEST.json` | — | — | 计数、来源×split、SHA、PENDING 声明 |

**总计**：old 265,805 段 / 1,839,112 对 / 118,298,711 tokens + 新 29,189 段 / 162,309 对 / 13,092,594 tokens = **294,994 段 / 2,001,421 对 / 131,391,305 tokens**（**+11.07%**）。
**exp_full_plus train/val/test**：train 284,086 / 1,928,429 / 126,496,686；val 4,715 / 32,133 / 2,092,875（旧）；test 4,733 / 32,384 / 2,128,684（旧、封存）。
**旧集未改验证**：old val/test 四文件 SHA 与 exp9 manifest 一致；old train 前缀（dialogues 957,906,867 bytes、pairs 5,600,232,945 bytes）SHA 分别等于 exp9 `d11cc328…`、`142b2d5e…`。

## 新源来源（按 source）
| source | 全部 段/对/tokens | train 段/对/tokens | new_heldout val | new_heldout test | 备注 |
|---|---|---|---|---|---|
| psydt | 4,760 / 86,054 / 5,824,527 | 4,522 / 81,849 / 5,537,710 | 119 / 2,078 / 141,774 | 119 / 2,127 / 145,043 | system 保留；topic=normalizedTag；官方 test 另存 |
| cpsycound | 3,105 / 24,165 / 1,112,335 | 2,949 / 22,945 / 1,055,699 | 78 / 624 / 28,256 | 78 / 596 / 28,380 | 无 system；精确 -4、near-dup -25 |
| roleplay_chinese | 16,310 / 45,304 / 5,650,839 | 15,494 / 42,604 / 5,347,343 | 408 / 1,416 / 153,974 | 408 / 1,284 / 149,522 | 场景→system；繁体保留；near-dup -6,114（22,424→16,310） |
| mindecho | 663 / 1,985 / 323,093 | 629 / 1,884 / 306,397 | 17 / 51 / 8,413 | 17 / 50 / 8,283 | system 保留 |
| muice | 3,339 / 3,789 / 118,891 | 3,173 / 3,590 / 112,593 | 83 / 102 / 3,307 | 83 / 97 / 2,991 | 精确 -3、near-dup -34；官方 test 另存 |
| treeholeecho | 1,012 / 1,012 / 62,909 | 962 / 962 / 59,792 | 25 / 25 / 1,588 | 25 / 25 / 1,529 | system=instruction |
| **新源合计** | **29,189 / 162,309 / 13,092,594** | **27,729 / 153,834 / 12,419,534** | **730 / 4,296 / 337,312** | **730 / 4,179 / 335,748** | 精确 -7、near-dup -6,173 |

未纳入：SoulChat/SmileChat（已在旧 exp_full，复用）；counseltraj 的 psydt_derived/cpsycound_derived（与 raw 同源，防重复计数）；chinese_fineweb_edu（非对话、本 pass 未转）。

## 字段（与 exp_full 同 schema）
- **dialogue**：`exp_full_dialogue_v1` + `has_system`、`n_system_messages`、`raw_index`；`messages:[{role,content}]`，role∈{system,user,assistant}。
- **pair**：`exp_full_pair_v1` + `has_system_context`；`context` 可含开头 system；`n_context_msgs/n_context_tokens` 含 system；**system 保留但不并入 user；user 字段只含用户话**。
- 新源 pair 行都有：`source`、`source_dataset`、`source_id`、`dialogue_id`、`split`、`topic`、`license_tag`、`turn_index`、`context`、`user`、`assistant`、`n_*_chars`、`n_*_tokens`、`risk_flags`、`has_system_context`。
- 旧 exp_full 行完全保持原字段（soulchat/aux_counseltraj；aux 带 `assistant_dialogue_act`/`user_dialogue_act`）。
- `license_tag`：`PsyDT-research-only`、`CC-BY-SA-4.0`、`CC-BY-NC-4.0`、`roleplay-research-verify`、`MindEcho-research-verify`、`TreeHoleEcho-research-verify`；旧行 `SoulChat-research-only`、`CC0-1.0-CounselTrajD`。
- 风险旗标（advisory，未删内容）：新源 843 段带任一旗标（self_harm 308 / violence 286 / sexual 213 / sensitive_topic_sexual 56 / garbled 38 / PII 1）；26,084 段带 system。

## 去重/泄漏检查状态
- ✅ 新源内部精确去重（7 条）与 MinHash/LSH 近重复（J≥0.80，剔 6,173：roleplay 6,114、cpsycound 25、muice 34）；切分在去重后，每组件留 1 代表。
- ✅ 旧 exp_full train 前缀 & val/test 字节级未改（SHA 验证）；旧集内部沿用 exp9 证明。
- ✅ 新源留出独立（`new_heldout/`），官方 test 独立（`official_test/`）。
- ⏳ **PENDING**：新源 × 旧 exp_full 精确/近重复；old pairs_train 5.6GB 的 pair/user/assistant key 扫描与跨 split 去污染。**补检前**：严格用旧 val/test 做泛化评测时，请只用 `source in ['soulchat','aux_counseltraj']` 的行，或等 `scripts/build_exp_full_plus.py` 补跑；不要声称新源部分已与旧集完全去重/无泄漏。

## 给 fast / slow / behavior
- **fast**：一般用 `../../data/train_mix.jsonl`（120k，natural 60%/synth 40% 按行；按 tokens natural 82.74%/synth 17.26%）或 `../../data/synth_plus/train.jsonl`；若直接读本目录自然 pairs，需自行抽 history/current/gold（`history` 可从 `context` 配对 user/assistant，system 放独立字段）。
- **slow**：`pairs_train.jsonl` 1,928,429 对/6.21GB；`new_heldout/` 做新源泛化；`fact_age` 在 synth_plus；新源 system 在 `context` 开头，建议显式处理或忽略（勿当 user）。
- **behavior**：`pairs_train.jsonl` = old 1,774,595（soulchat 1,462,235 + aux_counseltraj **312,360** 带 `assistant_dialogue_act`/`user_dialogue_act`）+ 新源 153,834（无人工 act 弱标签，不伪造）；`pairs_val` 32,133（aux 5,730 带 act）；`pairs_test` 32,384（aux 6,030；封存）；new_heldout 4,296/4,179（新源，无 act）。
- **test 封存**：`*_test.jsonl`（旧 test）、`new_heldout/*_test.jsonl`、`official_test/*` 均不得训练/调参/选 checkpoint。

## 缺口
- 对话源全部上限仅 **+11.07% tokens**（13,092,594），未达 +50–150%；`chinese_fineweb_edu` 未纳入。需 root 决策是否加 fineweb 通用流或更多外部源。
- roleplay 同场景多轮样本近重复率很高（22,424→16,310），按 J≥0.80 合并到代表；如需全保留可调阈值重跑。
- `scripts/land_minimal.py` 为轻量落盘；`scripts/build_exp_full_plus.py` 为全量补检版（含 old 集 exact/near-dup + pair-key 去污染），待内存允许运行。
