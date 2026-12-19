# exp19 数据卡（自动生成）

生成时间：2026-12-18 20:06:40；seed=20261218；**未做安全/内容过滤**（遵守 2026-12-18 口径：实验阶段用 exp_full unfiltered；仅结构清理）。

| 数据集 | 行数 | 历史轮数中位 | 历史 tokens(慢)中位 | fast 截断@256比例 | gold tokens 中位 | risk_flags 任一比例 |
|---|---|---|---|---|---|---|
| train_natural | 9000 | 5 | 333 | 0.766 | 27 | 0.1233 |
| train_synth | 1600 | 3 | 40 | 0.0 | 7 | 0.0 |
| dev_natural | 64 | 5 | 343 | 0.812 | 30 | 0.125 |
| eval_natural_val | 160 | 5 | 351 | 0.844 | 29 | 0.1375 |
| eval_natural_long | 88 | 6 | 386 | 0.932 | 29 | 0.2159 |
| dev_synth | 64 | 3 | 37 | 0.0 | 6 | 0.0 |
| eval_fact_long | 64 | 3 | 40 | 0.0 | 7 | 0.0 |
| eval_synth32 | 32 | 2 | 34 | 0.0 | 7 | 0.0 |
| eval_natural_test | 128 | 5 | 336 | 0.773 | 28 | 0.1094 |

- 训练混合：natural 9000 + synthetic 1600（synthetic 占 15.1%）；合成行优先 fact_age>=2。
- 长程子集 `eval_natural_long`：88 条（`long_dep`：n_pairs>=6 且 gold 与 ≥3 轮前旧轮共享非停用 2-gram，且不在当前/最近 2 轮）。
- `eval_natural_test` 封存，仅最终评估一次；不作为调参/选 ckpt 依据。
