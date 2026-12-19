# exp19 结果汇总（自动生成）

## main_seed20261218

- 条件：C, Fast, Slow, SlowShuf, SlowZero, FastSlow, BothSlowShuf, A
- 慢 L3 描述：`{"params": 2445352, "state_dim": 384, "n_channels": 8, "channel_dim": 48, "tau_messages": [0.768, 1.555, 3.0449, 6.1699, 12.2062, 24.3434, 48.8902, 97.4409], "tau_turns": [0.384, 0.7775, 1.5224, 3.085, 6.1031, 12.1717, 24.4451, 48.7204], "alpha_per_message": [0.72805, 0.47432, 0.27994, 0.14962, 0.07866, 0.04025, 0.02025, 0.01021], "prefix_shape": [6, 2048], "note": "tau in messages (2 messages per turn); learnable continuous, init log-spaced"}`
- both 快弦 τ(turns)：[0.666, 1.287, 2.423, 4.698, 9.284, 17.587]
- perm offset：7；Qwen：D:\models\qwen3.5-2b-official（冻结）

### 自然 held-out (eval_natural_val, n=160)

| 条件 | n | reply tokens | NLL(reply) ↓ | PPL(reply) | ΔNLL vs C | NLL(all) | NLL(fact) |
|---|---|---|---|---|---|---|---|
| C | 160 | 5341 | 3.8516 | 47.07 | 0 | 3.6492 | — |
| Fast | 160 | 5341 | 2.9617 | 19.33 | -0.8899 | 2.8061 | — |
| Slow | 160 | 5341 | 2.9839 | 19.76 | -0.8677 | 2.8269 | — |
| SlowShuf | 160 | 5341 | 2.9836 | 19.76 | -0.8680 | 2.8266 | — |
| SlowZero | 160 | 5341 | 3.0224 | 20.54 | -0.8292 | 2.8630 | — |
| FastSlow | 160 | 5341 | 3.0315 | 20.73 | -0.8201 | 2.8706 | — |
| BothSlowShuf | 160 | 5341 | 3.0319 | 20.74 | -0.8197 | 2.8709 | — |
| A | 160 | 5341 | 3.4787 | 32.42 | -0.3729 | 3.3056 | — |

### 合成事实 recall/ NLL (eval_synth32, n=32)

| 条件 | n | reply tokens | NLL(reply) ↓ | PPL(reply) | ΔNLL vs C | NLL(all) | NLL(fact) |
|---|---|---|---|---|---|---|---|
| C | 32 | 237 | 3.4857 | 32.65 | 0 | 2.8338 | 5.3040 |
| Fast | 32 | 237 | 2.1319 | 8.43 | -1.3538 | 1.6798 | 2.7679 |
| Slow | 32 | 237 | 2.7065 | 14.98 | -0.7792 | 2.1465 | 4.3019 |
| SlowShuf | 32 | 237 | 2.7104 | 15.04 | -0.7754 | 2.1496 | 4.3100 |
| SlowZero | 32 | 237 | 2.7786 | 16.10 | -0.7072 | 2.2008 | 4.3094 |
| FastSlow | 32 | 237 | 2.8291 | 16.93 | -0.6566 | 2.2518 | 4.4418 |
| BothSlowShuf | 32 | 237 | 2.8294 | 16.93 | -0.6564 | 2.2518 | 4.4396 |
| A | 32 | 237 | 1.2534 | 3.50 | -2.2323 | 1.0657 | 0.3169 |

### 合成旧事实 (eval_fact_long, fact_age>=2, n=64)

| 条件 | n | reply tokens | NLL(reply) ↓ | PPL(reply) | ΔNLL vs C | NLL(all) | NLL(fact) |
|---|---|---|---|---|---|---|---|
| C | 64 | 428 | 3.5568 | 35.05 | 0 | 2.7787 | 6.7362 |
| Fast | 64 | 428 | 0.6188 | 1.86 | -2.9380 | 0.4765 | 0.7356 |
| Slow | 64 | 428 | 2.4227 | 11.28 | -1.1341 | 1.8722 | 4.8281 |
| SlowShuf | 64 | 428 | 2.4195 | 11.24 | -1.1373 | 1.8698 | 4.8255 |
| SlowZero | 64 | 428 | 2.5340 | 12.60 | -1.0228 | 1.9540 | 4.8830 |
| FastSlow | 64 | 428 | 2.5057 | 12.25 | -1.0511 | 1.9378 | 4.8953 |
| BothSlowShuf | 64 | 428 | 2.5079 | 12.28 | -1.0489 | 1.9396 | 4.8946 |
| A | 64 | 428 | 1.1836 | 3.27 | -2.3732 | 0.9673 | 0.1791 |

### eval_natural_val 子集（reply NLL）

| 子集 | n | C | Fast | FastShuf | Slow | SlowShuf | SlowZero | FastSlow | BothSlowShuf | BothFastShuf | A |
|---|---|---|---|---|---|---|---|---|---|---|---|
| long_dep | 88 | — | 3.0453 | — | 3.0644 | 3.0646 | 3.1088 | 3.1145 | 3.1150 | — | 3.5389 |
| n_pairs>=6 | 96 | — | 3.0229 | — | 3.0401 | 3.0402 | 3.0828 | 3.0923 | 3.0926 | — | 3.5267 |
| n_pairs>=7 | 48 | — | 3.1148 | — | 3.1686 | 3.1710 | 3.2136 | 3.2292 | 3.2305 | — | 3.5271 |
| all | 160 | — | 2.9617 | — | 2.9839 | 2.9836 | 3.0224 | 3.0315 | 3.0319 | — | 3.4787 |

### 配对 bootstrap（reply NLL diff = a − b；负= a 更好；2000 次按行重采样，token 加权）

| 数据集 | 比较 | n | ΔNLL | 95% CI | P(a 更好) | 相对 b | 显著(95%) |
|---|---|---|---|---|---|---|---|
| eval_natural_val | Slow-Fast | 160 | +0.0222 | [+0.0033, +0.0418] | 0.009 | +0.75% | 是 |
| eval_natural_val | FastSlow-Fast | 160 | +0.0698 | [+0.0490, +0.0919] | 0.000 | +2.36% | 是 |
| eval_natural_val | FastSlow-Slow | 160 | +0.0476 | [+0.0376, +0.0579] | 0.000 | +1.60% | 是 |
| eval_natural_val | Slow-SlowShuf | 160 | +0.0003 | [-0.0012, +0.0015] | 0.363 | +0.01% | 否 |
| eval_natural_val | Slow-SlowZero | 160 | -0.0385 | [-0.0469, -0.0307] | 1.000 | -1.27% | 是 |
| eval_natural_val | FastSlow-BothSlowShuf | 160 | -0.0004 | [-0.0022, +0.0013] | 0.693 | -0.01% | 否 |
| eval_natural_val | A-Slow | 160 | +0.4948 | [+0.4337, +0.5572] | 0.000 | +16.58% | 是 |
| eval_natural_val | A-FastSlow | 160 | +0.4472 | [+0.3833, +0.5107] | 0.000 | +14.75% | 是 |
| eval_synth32 | Slow-Fast | 32 | +0.5746 | [+0.3431, +0.8146] | 0.000 | +26.95% | 是 |
| eval_synth32 | FastSlow-Fast | 32 | +0.6972 | [+0.4930, +0.9127] | 0.000 | +32.70% | 是 |
| eval_synth32 | FastSlow-Slow | 32 | +0.1226 | [+0.0551, +0.1880] | 0.001 | +4.53% | 是 |
| eval_synth32 | Slow-SlowShuf | 32 | -0.0038 | [-0.0102, +0.0026] | 0.864 | -0.14% | 否 |
| eval_synth32 | Slow-SlowZero | 32 | -0.0720 | [-0.1541, -0.0027] | 0.979 | -2.59% | 是 |
| eval_synth32 | FastSlow-BothSlowShuf | 32 | -0.0002 | [-0.0070, +0.0066] | 0.518 | -0.01% | 否 |
| eval_synth32 | A-Slow | 32 | -1.4531 | [-1.6857, -1.2466] | 1.000 | -53.69% | 是 |
| eval_synth32 | A-FastSlow | 32 | -1.5757 | [-1.7989, -1.3782] | 1.000 | -55.70% | 是 |
| eval_fact_long | Slow-Fast | 64 | +1.8039 | [+1.6491, +1.9754] | 0.000 | +291.53% | 是 |
| eval_fact_long | FastSlow-Fast | 64 | +1.8869 | [+1.7263, +2.0673] | 0.000 | +304.94% | 是 |
| eval_fact_long | FastSlow-Slow | 64 | +0.0830 | [+0.0449, +0.1234] | 0.000 | +3.42% | 是 |
| eval_fact_long | Slow-SlowShuf | 64 | +0.0032 | [-0.0019, +0.0085] | 0.103 | +0.13% | 否 |
| eval_fact_long | Slow-SlowZero | 64 | -0.1113 | [-0.1689, -0.0547] | 1.000 | -4.39% | 是 |
| eval_fact_long | FastSlow-BothSlowShuf | 64 | -0.0022 | [-0.0077, +0.0028] | 0.809 | -0.09% | 否 |
| eval_fact_long | A-Slow | 64 | -1.2391 | [-1.4033, -1.0947] | 1.000 | -51.15% | 是 |
| eval_fact_long | A-FastSlow | 64 | -1.3221 | [-1.4824, -1.1778] | 1.000 | -52.76% | 是 |
| eval_natural_val::long_dep | Slow-Fast | 88 | +0.0192 | [-0.0101, +0.0504] | 0.103 | +0.63% | 否 |
| eval_natural_val::long_dep | FastSlow-Fast | 88 | +0.0693 | [+0.0349, +0.1058] | 0.000 | +2.27% | 是 |
| eval_natural_val::long_dep | FastSlow-Slow | 88 | +0.0501 | [+0.0350, +0.0671] | 0.000 | +1.63% | 是 |
| eval_natural_val::long_dep | Slow-SlowShuf | 88 | -0.0002 | [-0.0021, +0.0017] | 0.585 | -0.01% | 否 |
| eval_natural_val::long_dep | Slow-SlowZero | 88 | -0.0444 | [-0.0568, -0.0328] | 1.000 | -1.43% | 是 |
| eval_natural_val::long_dep | FastSlow-BothSlowShuf | 88 | -0.0005 | [-0.0026, +0.0018] | 0.641 | -0.01% | 否 |
| eval_natural_val::long_dep | A-Slow | 88 | +0.4745 | [+0.3883, +0.5592] | 0.000 | +15.48% | 是 |
| eval_natural_val::long_dep | A-FastSlow | 88 | +0.4244 | [+0.3342, +0.5148] | 0.000 | +13.63% | 是 |


注：NLL 为 teacher-forced assistant gold token 平均负对数似然（越低越好）；PPL=exp(NLL)。C=无历史无状态；A=完整原文历史（≤16 轮/8k 预算）；Fast=exp13 式最近 ≤256 token 注意力读出；Slow=独立 384 维递归慢状态读出；FastSlow=二者相加；Shuffled=错误状态对照；SlowZero=零状态+own query。
