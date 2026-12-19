# exp25 大语料扩容简报（数据侧，2026-12-18）

> 对应 `experiments/exp25_corpus_plus/`。用户 21:38 口径：“效果不好就扩充语料数据和参数，大力出奇迹，离 3B 上限还远着呢”。本文只记数据侧结论与状态，参数扩容见 fast-scale / slow-scale / behavior-scale。

## 1. 已交付（21:44 落盘，可用）

- `data/synth_plus/train.jsonl`：48,000 条多轮事实对话 / 83.94MB / **7,096,607 tokens**（Qwen3.5-2B tokenizer）；`dev.jsonl` 1,200 条 / 178,814 tokens（仅监控）。
- 7 类事实：name 6,188 / pref 7,132 / plan 6,685 / entity 6,992 / relation 6,293 / negation 6,761 / multi_fact 7,949；age 1..16（均值 9.16 轮 history，最长 19）；`new_value` 10,532 + `polarity_flip` 4,448；干扰 11,067；问法 paraphrase/direct/indirect 三种。
- 与 28 个既有 eval/dev/probes（exp13/15/19/21/23，2,522 行）重叠核验：exact current=0、(current,gold)=0、全对话=0；共享 fact 候选 73,871 对 max Jaccard=0.2841，≥0.5 对=0、≥0.8 对=0。
- 字段与 exp15 兼容（history/current/gold/fact/fact_type/fact_age），新增 fact_aliases/fact_polarity/fact_kind/conflict_type/old_fact/distractor/question_style/multi_facts/n_*_tokens。详见 `data/synth_plus/README.md`、`stats.json`。

## 2. 已落盘（22:18，轻量版；old 集全量扫描标 PENDING）

- `exp_full_plus`：旧 exp_full（265,805 段/1,839,112 对/118.30M tokens）字节原样保留、旧 test 封存（old val/test SHA 与 exp9 一致；old train 前缀 SHA 已核验一致）。新增 6 源 psydt / cpsycound / roleplay_chinese / mindecho / muice / treeholeecho：**29,189 段 / 162,309 对 / 13,092,594 tokens**；其中 train 27,729 段/153,834 对/12,419,534 tokens 追加旧 train；新源 2.5%/2.5% 独立留出 `new_heldout/`（730/4,296/337,312；730/4,179/335,748）；官方 test（PsyDT 4,311 段/3.62M tokens、Muice 100 段/2,740 tokens）排除到 `official_test/`。新源去重：精确 -7、MinHash/LSH J≥0.80 -6,173（roleplay 6,114、cpsycound 25、muice 34；roleplay 22,424→16,310）。
- 总计 **294,994 段 / 2,001,421 对 / 131,391,305 tokens（+11.07%）**；exp_full_plus train/val/test = 284,086/1,928,429/**126,496,686 tokens**；val 4,715/32,133/2,092,875（旧）；test 4,733/32,384/2,128,684（旧、封存）。
- `train_mix`：**120,000 行 / 324.7MB / 41,106,963 tokens** = natural 72,000（旧 48k + 新 24k；34,010,356 tokens）+ synth_plus 48,000（7,096,607 tokens）；按行 natural 60% / synth 40%，按 tokens natural 82.74% / synth 17.26%。`train_natural.jsonl` 72k 单独落盘。
- 轻量落盘 `scripts/land_minimal.py` 实测 48.7s、1 核、free virt 16.6→最低约 11.4GB、峰值 <700MB。
- PENDING（未跑）：新源×旧 exp_full 精确/近重复；old pairs_train 5.6GB 的 pair-key 去污染。`scripts/build_exp_full_plus.py` 已就绪，待内存允许补跑；补检前严格旧 val/test 评测只用 soulchat/aux 行。

## 3. 关键缺口

- 本地剩余对话 raw 源合计仅约 98MB / 16M tokens；对话侧新增约 +13M tokens（+11%），**达不到 +50–150% tokens 目标**。要达标需纳入 `chinese_fineweb_edu`（1.5GB 通用文本，本 pass 未转）或新的外部对话源；不虚报。
- 21:49 内存告急：全量 builder 被 root 停止；22:16 放行后轻量落盘完成；old 集去重/跨 split 审计标 PENDING；补检前不得声称完全无泄漏。
- 实验数据 unfiltered（含自伤/性/暴力/PII/未成年角色扮演等）；仅本地研究；不可直接产品/公开；test 封存。
