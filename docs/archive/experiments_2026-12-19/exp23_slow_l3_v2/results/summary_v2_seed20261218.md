# exp19 结果汇总（自动生成）

## v2_seed20261218

- 条件：C, Fast, Slow, SlowShuf, SlowZero, FastSlow
- 慢 L3 描述：`{"params": 2445352, "state_dim": 384, "n_channels": 8, "channel_dim": 48, "tau_messages": [0.7533, 1.5049, 2.9764, 5.9607, 11.9815, 23.6441, 47.9865, 95.7264], "tau_turns": [0.3766, 0.7524, 1.4882, 2.9803, 5.9907, 11.8221, 23.9932, 47.8632], "alpha_per_message": [0.73487, 0.48547, 0.28536, 0.15445, 0.08007, 0.04141, 0.02062, 0.01039], "prefix_shape": [6, 2048], "note": "tau in messages (2 messages per turn); learnable continuous, init log-spaced"}`
- both 快弦 τ(turns)：[0.666, 1.287, 2.423, 4.698, 9.284, 17.587]
- perm offset：7；Qwen：D:\models\qwen3.5-2b-official（冻结）

### 自然 held-out (eval_natural_val, n=160)

| 条件 | n | reply tokens | NLL(reply) ↓ | PPL(reply) | ΔNLL vs C | NLL(all) | NLL(fact) |
|---|---|---|---|---|---|---|---|
| C | 160 | 5222 | 3.8717 | 48.02 | 0 | 3.6762 | — |
| Fast | 160 | 5222 | 2.9694 | 19.48 | -0.9023 | 2.8199 | — |
| Slow | 160 | 5222 | 3.0160 | 20.41 | -0.8557 | 2.8642 | — |
| SlowShuf | 160 | 5222 | 3.0179 | 20.45 | -0.8538 | 2.8659 | — |
| SlowZero | 160 | 5222 | 3.4121 | 30.33 | -0.4596 | 3.2361 | — |
| FastSlow | 160 | 5222 | 3.0196 | 20.48 | -0.8521 | 2.8687 | — |

### 合成事实 recall/ NLL (eval_synth32, n=32)

| 条件 | n | reply tokens | NLL(reply) ↓ | PPL(reply) | ΔNLL vs C | NLL(all) | NLL(fact) |
|---|---|---|---|---|---|---|---|
| C | 32 | 237 | 3.4837 | 32.58 | 0 | 2.8314 | 5.2923 |
| Fast | 32 | 237 | 2.1313 | 8.43 | -1.3523 | 1.6793 | 2.7693 |
| Slow | 32 | 237 | 2.5645 | 12.99 | -0.9192 | 2.0272 | 4.0790 |
| SlowShuf | 32 | 237 | 2.5644 | 12.99 | -0.9192 | 2.0273 | 4.0702 |
| SlowZero | 32 | 237 | 2.9910 | 19.91 | -0.4927 | 2.3902 | 4.6444 |
| FastSlow | 32 | 237 | 2.6640 | 14.35 | -0.8196 | 2.1119 | 4.1825 |

### 合成旧事实 (eval_fact_long, fact_age>=2, n=64)

| 条件 | n | reply tokens | NLL(reply) ↓ | PPL(reply) | ΔNLL vs C | NLL(all) | NLL(fact) |
|---|---|---|---|---|---|---|---|
| C | 64 | 428 | 3.5623 | 35.24 | 0 | 2.7828 | 6.7417 |
| Fast | 64 | 428 | 0.6158 | 1.85 | -2.9465 | 0.4743 | 0.7334 |
| Slow | 64 | 428 | 2.2990 | 9.96 | -1.2633 | 1.7723 | 4.7611 |
| SlowShuf | 64 | 428 | 2.2974 | 9.95 | -1.2649 | 1.7709 | 4.7234 |
| SlowZero | 64 | 428 | 2.9288 | 18.71 | -0.6335 | 2.2683 | 5.7859 |
| FastSlow | 64 | 428 | 2.4091 | 11.12 | -1.1532 | 1.8619 | 4.8517 |

### eval_natural_val 子集（reply NLL）

| 子集 | n | C | Fast | FastShuf | Slow | SlowShuf | SlowZero | FastSlow | BothSlowShuf | BothFastShuf | A |
|---|---|---|---|---|---|---|---|---|---|---|---|
| long_dep | 88 | — | 3.0600 | — | 3.1306 | 3.1317 | 3.5213 | 3.1351 | — | — | — |
| n_pairs>=6 | 96 | — | 3.0365 | — | 3.1015 | 3.1027 | 3.5008 | 3.1059 | — | — | — |
| n_pairs>=7 | 48 | — | 3.1265 | — | 3.2748 | 3.2754 | 3.6048 | 3.2791 | — | — | — |
| all | 160 | — | 2.9694 | — | 3.0160 | 3.0179 | 3.4121 | 3.0196 | — | — | — |

### 配对 bootstrap（reply NLL diff = a − b；负= a 更好；2000 次按行重采样，token 加权）

| 数据集 | 比较 | n | ΔNLL | 95% CI | P(a 更好) | 相对 b | 显著(95%) |
|---|---|---|---|---|---|---|---|
| eval_natural_val | Slow-Fast | 160 | +0.0466 | [+0.0158, +0.0798] | 0.000 | +1.57% | 是 |
| eval_natural_val | FastSlow-Fast | 160 | +0.0502 | [+0.0184, +0.0833] | 0.000 | +1.69% | 是 |
| eval_natural_val | FastSlow-Slow | 160 | +0.0036 | [+0.0006, +0.0067] | 0.016 | +0.12% | 是 |
| eval_natural_val | Slow-SlowShuf | 160 | -0.0019 | [-0.0036, -0.0001] | 0.976 | -0.06% | 是 |
| eval_natural_val | Slow-SlowZero | 160 | -0.3961 | [-0.4275, -0.3641] | 1.000 | -11.61% | 是 |
| eval_synth32 | Slow-Fast | 32 | +0.4332 | [+0.1970, +0.6854] | 0.000 | +20.32% | 是 |
| eval_synth32 | FastSlow-Fast | 32 | +0.5326 | [+0.2949, +0.7851] | 0.000 | +24.99% | 是 |
| eval_synth32 | FastSlow-Slow | 32 | +0.0995 | [+0.0711, +0.1283] | 0.000 | +3.88% | 是 |
| eval_synth32 | Slow-SlowShuf | 32 | +0.0001 | [-0.0085, +0.0088] | 0.470 | +0.00% | 否 |
| eval_synth32 | Slow-SlowZero | 32 | -0.4264 | [-0.5893, -0.2957] | 1.000 | -14.26% | 是 |
| eval_fact_long | Slow-Fast | 64 | +1.6832 | [+1.5413, +1.8428] | 0.000 | +273.34% | 是 |
| eval_fact_long | FastSlow-Fast | 64 | +1.7933 | [+1.6336, +1.9656] | 0.000 | +291.21% | 是 |
| eval_fact_long | FastSlow-Slow | 64 | +0.1100 | [+0.0718, +0.1479] | 0.000 | +4.79% | 是 |
| eval_fact_long | Slow-SlowShuf | 64 | +0.0016 | [-0.0251, +0.0296] | 0.422 | +0.07% | 否 |
| eval_fact_long | Slow-SlowZero | 64 | -0.6298 | [-0.7255, -0.5340] | 1.000 | -21.50% | 是 |
| eval_natural_val::long_dep | Slow-Fast | 88 | +0.0705 | [+0.0208, +0.1315] | 0.002 | +2.30% | 是 |
| eval_natural_val::long_dep | FastSlow-Fast | 88 | +0.0751 | [+0.0271, +0.1369] | 0.002 | +2.45% | 是 |
| eval_natural_val::long_dep | FastSlow-Slow | 88 | +0.0046 | [+0.0008, +0.0091] | 0.008 | +0.15% | 是 |
| eval_natural_val::long_dep | Slow-SlowShuf | 88 | -0.0011 | [-0.0029, +0.0008] | 0.864 | -0.03% | 否 |
| eval_natural_val::long_dep | Slow-SlowZero | 88 | -0.3907 | [-0.4392, -0.3488] | 1.000 | -11.10% | 是 |


注：NLL 为 teacher-forced assistant gold token 平均负对数似然（越低越好）；PPL=exp(NLL)。C=无历史无状态；A=完整原文历史（≤16 轮/8k 预算）；Fast=exp13 式最近 ≤256 token 注意力读出；Slow=独立 384 维递归慢状态读出；FastSlow=二者相加；Shuffled=错误状态对照；SlowZero=零状态+own query。
