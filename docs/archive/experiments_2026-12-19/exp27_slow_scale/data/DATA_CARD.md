# exp27 数据卡（`src/prepare_data.py` 22:16 重建 + `src/filter_train_pairs.py` 22:18 去泄漏，seed=20261218）

> 实验阶段沿用 2026-12-18 口径：exp_full / synth 不做事后内容/安全过滤（合成行均为良性模板事实；natural 行保留原始 `risk_flags`，本报告不做安全结论）。**`eval_natural_test` 未读/未复制**。

| 数据集 | 行数 | 历史轮数中位 | 慢历史 tokens 中位 | gold 字符中位 | 说明 |
|---|---|---|---|---|---|
| train_mix | **36,013** | 5（max 19） | 245 | 44 | natural 24,899 + synth 11,114（**synth 30.86%**），按完整内容去重 + exact-pair 去泄漏 |
| ├ train natural | 24,899 | 5 | 325 | 60 | exp23 `train_natural` 9,000 + exp15 `train_natural` 过滤 history≥3 轮 15,899（去重后） |
| └ train synth | 11,114 | 7 | 97 | 9 | exp23 `train_synth` 1,281（去泄漏后）+ exp25 `synth_plus` age≤7 抽样后 9,833（源 48,000→27,611 可用；含冲突/多事实/多轮；30.86%） |
| dev_natural | 64 | 5 | 341 | 62 | 同 exp23（可比） |
| dev_synth | 64 | 3 | 37 | 9 | 同 exp23（可比） |
| dev_fact | 64 | 9 | 104 | 9 | exp25 `synth_plus/dev.jsonl`（held-out，按 fact_type 分层；未训练） |
| eval_natural_val | 160 | — | — | — | 同 exp23 原样复制（sha256 见 `data_stats.json`） |
| eval_natural_long | 88 | — | — | — | long_dep（同 exp23） |
| eval_synth32 | 32 | — | — | — | 同 exp23 |
| eval_fact_long | 64 | — | — | — | 同 exp23 |

## 训练/评估协议（与 exp23 相同）
- target cap **64** tokens；prompt budget **192**（reserve 48）；慢历史最近 **16 消息 × 64 token**（exp15 natural 历史更长，训练只取最近 16 条消息）。
- 历史 tokens 统计：`hist_msgs` 每条 ≤128 tokens；`fast_mem` ≤256 tokens（仅 Fast/FastSlow 用）；`q_ids` ≤256。
- 统计口径：`history_turns` 来自原始 history；`slow_hist_tokens_median` 为最近 16 条 `hist_msgs` 的 token 数（训练实际看到的上限结构）。

## 来源与 sha256
- natural: `exp23_slow_l3_v2/data/train_natural.jsonl` (4462d6…5daa, 9000) + `exp15_context_string_v2/data/train_natural.jsonl` (ede12a…de54, 24000 → 过滤后 15,899)
- synth: `exp23_slow_l3_v2/data/train_synth.jsonl` (1704a8…e76, 1600 → 去重叠后 1,281) + `exp25_corpus_plus/data/synth_plus/train.jsonl` (f27483…18e6, 48,000 → age≤7 27,611 → 抽 10,117 → 去 dev 重叠后 9,833)
- dev_fact: `exp25_corpus_plus/data/synth_plus/dev.jsonl`（exp25 构建时已排除 eval/dev 冲突）
- eval: 见 `data_stats.json` → `eval_files`（sha256 已记录）
- `train_mix.jsonl` sha256 见 `data_stats.json` → `hash_train_mix`（过滤后重新计算）；`data_stats.json` 同时保留 `train_pre_filter` 与 `pair_filter` 明细。
- **age 窗口筛选**：慢历史=最近 16 消息=8 轮；exp25 `synth_plus` fact_age 1–16 中 age≥8 的 fact 在慢窗口之外（37%）；训练与 dev_fact 只保留 fact_age≤7（fact 位于最近 8 轮内）。exp23 synth age 0–3、eval_fact_long age 2–3 均在窗口内。

## 泄漏/封存检查（`results/data_overlap_check.json`，22:18）
- 过滤前：exp23 `train_synth` 168 行 exact pair 命中 `eval_fact_long`、151 行命中 `dev_synth`；exp25 `synth_plus` 抽中 284 行命中 `dev_fact`；`eval_natural_val/long`、`eval_synth32`、`dev_natural` 对重叠 0。
- `filter_train_pairs.py` 流式剔除 603 行（仅训练集；按 exact (current,gold)）；过滤后 train 与 4 eval + 3 dev 的 **pair_overlap 全 0**（`all_eval_pair_overlap_zero=true`, `all_dev_pair_overlap_zero=true`, `dev_fact_in_train=0`）。
- 仅 current 字符串弱重合（natural 61/26 条、synth 0；多为通用短问句），保留。
- **Fast=exp15 的 fact_long 污染**：exp15 `train_synth4k` 有 415 行 exact pair 命中 `eval_fact_long`（52/64 eval 行）；exp15 在 natural_val/long/synth32 上 pair 重合 0。故 exp27 评估：natural_val/long/synth32 为干净主判定；fact_long 的 Slow 家族（train 已过滤，0 重合）干净，Fast/FastSlow 受污染不作主结论；exp23 的 fact_long 数字（exp23 train_synth 168 行重合）也不可与 exp27 直接比。
- `eval_natural_test` 未读/未复制；exp25 synth_plus dev 仅用于 dev_fact（未训练，且 dev_fact 对已从训练剔除）。

## exp25 状态说明
- 准备数据时（21:45–22:16）exp25 仅有 `synth_plus`（48,000 train / 1,200 dev）落盘；`exp_full_plus` 21:46:59 因 `KeyError: 'content'` 失败后重建；`train_mix`（120k）与 `exp_full_plus` 于 22:18 才落盘（晚于本实验重建）→ natural 使用 exp15/exp23 回退；未重跑。exp25 `synth_plus` 已实际用于 synth（抽 10,117，过滤后 9,833）。
