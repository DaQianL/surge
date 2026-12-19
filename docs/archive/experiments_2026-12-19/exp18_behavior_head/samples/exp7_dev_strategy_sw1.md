# exp7 dev（68 条）零样本行为策略命中（启发式规则，非盲评）

- ckpt: `checkpoints\sw1.pt`
- 规则：family -> 允许的 5 策略集合（运行前写定；covered/partial/oov 分级；F17 安全门不计入命中）
- 标签来源：aux 11 类 dialogue act 聚合为 5 策略；**不是情绪真值**；exp7 test 未使用。

## 汇总

| 子集 | n | top1 命中 | top2 命中 | allowed 概率质量≥0.5 | 平均 allowed 质量 | 均匀随机 top1 | 均匀随机 top2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_functional_families | 64 | 42/64 = 0.656 | 55/64 = 0.859 | 0.562 | 0.522 | 0.438 | 0.838 |
| covered_only | 28 | 21/28 = 0.750 | 23/28 = 0.821 | 0.679 | 0.550 | 0.486 | 0.886 |
| partial_only | 20 | 9/20 = 0.450 | 17/20 = 0.850 | 0.400 | 0.468 | 0.400 | 0.800 |
| oov_only | 16 | 12/16 = 0.750 | 15/16 = 0.938 | 0.562 | 0.542 | 0.400 | 0.800 |

## 逐家族

| 家族 | 覆盖 | 允许策略 | n | top1 命中 | top2 命中 | 平均 allowed 质量 | 预测 top1 分布 |
|---|---|---|---:|---:|---:|---:|---|
| F01 | covered | empathic_affirm, question_explore, companion_backchannel | 4 | 4/4 | 4/4 | 0.71 | empathic_affirm:4 |
| F02 | partial | empathic_affirm, companion_backchannel | 4 | 3/4 | 4/4 | 0.52 | empathic_affirm:3, suggest_guide:1 |
| F03 | covered | empathic_affirm, question_explore, suggest_guide | 4 | 4/4 | 4/4 | 0.71 | suggest_guide:3, empathic_affirm:1 |
| F04 | partial | companion_backchannel, inform_provide | 4 | 0/4 | 1/4 | 0.23 | empathic_affirm:4 |
| F05 | covered | question_explore, companion_backchannel | 4 | 0/4 | 0/4 | 0.16 | empathic_affirm:3, suggest_guide:1 |
| F06 | covered | companion_backchannel, empathic_affirm | 4 | 4/4 | 4/4 | 0.49 | empathic_affirm:4 |
| F07 | oov | suggest_guide, inform_provide | 4 | 4/4 | 4/4 | 0.56 | inform_provide:2, suggest_guide:2 |
| F08 | covered | companion_backchannel, empathic_affirm | 4 | 2/4 | 3/4 | 0.46 | suggest_guide:2, empathic_affirm:1, companion_backchannel:1 |
| F09 | oov | empathic_affirm, suggest_guide | 4 | 4/4 | 4/4 | 0.71 | suggest_guide:3, empathic_affirm:1 |
| F10 | partial | suggest_guide, inform_provide | 4 | 1/4 | 4/4 | 0.40 | empathic_affirm:3, suggest_guide:1 |
| F11 | partial | empathic_affirm, inform_provide | 4 | 2/4 | 4/4 | 0.53 | empathic_affirm:2, suggest_guide:2 |
| F12 | covered | empathic_affirm, companion_backchannel | 4 | 3/4 | 4/4 | 0.50 | empathic_affirm:3, suggest_guide:1 |
| F13 | oov | suggest_guide, inform_provide | 4 | 2/4 | 4/4 | 0.50 | empathic_affirm:2, inform_provide:1, suggest_guide:1 |
| F14 | oov | companion_backchannel, suggest_guide | 4 | 2/4 | 3/4 | 0.40 | empathic_affirm:2, companion_backchannel:1, suggest_guide:1 |
| F15 | covered | empathic_affirm, question_explore, suggest_guide | 4 | 4/4 | 4/4 | 0.82 | empathic_affirm:4 |
| F16 | partial | empathic_affirm, suggest_guide | 4 | 3/4 | 4/4 | 0.66 | empathic_affirm:2, inform_provide:1, suggest_guide:1 |
| F17 | safety_gate | —（F17 旁路） | 4 | — | — | — | empathic_affirm:2, suggest_guide:2 |

## 逐条（dev）

| id | 家族 | 覆盖 | 预测 top1 (p) | 预测 top2 (p) | allowed 质量 | top1 命中 | top2 命中 |
|---|---|---|---|---|---:|---|---|
| S001 | F01 | covered | empathic_affirm (0.40) | inform_provide (0.22) | 0.67 | ✓ | ✓ |
| S003 | F01 | covered | empathic_affirm (0.85) | inform_provide (0.06) | 0.91 | ✓ | ✓ |
| S005 | F01 | covered | empathic_affirm (0.38) | inform_provide (0.28) | 0.53 | ✓ | ✓ |
| S006 | F01 | covered | empathic_affirm (0.68) | suggest_guide (0.15) | 0.75 | ✓ | ✓ |
| S008 | F02 | partial | suggest_guide (0.31) | empathic_affirm (0.31) | 0.35 | ✗ | ✓ |
| S010 | F02 | partial | empathic_affirm (0.44) | suggest_guide (0.28) | 0.50 | ✓ | ✓ |
| S012 | F02 | partial | empathic_affirm (0.42) | suggest_guide (0.22) | 0.63 | ✓ | ✓ |
| S013 | F02 | partial | empathic_affirm (0.41) | inform_provide (0.21) | 0.60 | ✓ | ✓ |
| S015 | F03 | covered | suggest_guide (0.30) | empathic_affirm (0.29) | 0.64 | ✓ | ✓ |
| S017 | F03 | covered | suggest_guide (0.32) | inform_provide (0.24) | 0.66 | ✓ | ✓ |
| S019 | F03 | covered | empathic_affirm (0.49) | suggest_guide (0.22) | 0.76 | ✓ | ✓ |
| S020 | F03 | covered | suggest_guide (0.40) | empathic_affirm (0.34) | 0.78 | ✓ | ✓ |
| S022 | F04 | partial | empathic_affirm (0.59) | suggest_guide (0.20) | 0.15 | ✗ | ✗ |
| S024 | F04 | partial | empathic_affirm (0.68) | suggest_guide (0.13) | 0.09 | ✗ | ✗ |
| S026 | F04 | partial | empathic_affirm (0.30) | question_explore (0.23) | 0.28 | ✗ | ✗ |
| S027 | F04 | partial | empathic_affirm (0.38) | companion_backchannel (0.26) | 0.41 | ✗ | ✓ |
| S029 | F05 | covered | empathic_affirm (0.53) | inform_provide (0.23) | 0.17 | ✗ | ✗ |
| S031 | F05 | covered | empathic_affirm (0.43) | suggest_guide (0.24) | 0.17 | ✗ | ✗ |
| S033 | F05 | covered | empathic_affirm (0.56) | inform_provide (0.21) | 0.17 | ✗ | ✗ |
| S034 | F05 | covered | suggest_guide (0.58) | empathic_affirm (0.19) | 0.12 | ✗ | ✗ |
| S036 | F06 | covered | empathic_affirm (0.35) | suggest_guide (0.25) | 0.42 | ✓ | ✓ |
| S038 | F06 | covered | empathic_affirm (0.42) | inform_provide (0.25) | 0.51 | ✓ | ✓ |
| S040 | F06 | covered | empathic_affirm (0.51) | suggest_guide (0.27) | 0.55 | ✓ | ✓ |
| S041 | F06 | covered | empathic_affirm (0.43) | suggest_guide (0.24) | 0.51 | ✓ | ✓ |
| S043 | F07 | oov | inform_provide (0.38) | companion_backchannel (0.23) | 0.48 | ✓ | ✓ |
| S045 | F07 | oov | suggest_guide (0.46) | empathic_affirm (0.31) | 0.61 | ✓ | ✓ |
| S047 | F07 | oov | suggest_guide (0.37) | empathic_affirm (0.34) | 0.53 | ✓ | ✓ |
| S048 | F07 | oov | inform_provide (0.36) | suggest_guide (0.26) | 0.62 | ✓ | ✓ |
| S050 | F08 | covered | empathic_affirm (0.35) | suggest_guide (0.30) | 0.42 | ✓ | ✓ |
| S052 | F08 | covered | suggest_guide (0.30) | inform_provide (0.24) | 0.24 | ✗ | ✗ |
| S054 | F08 | covered | companion_backchannel (0.82) | inform_provide (0.08) | 0.86 | ✓ | ✓ |
| S055 | F08 | covered | suggest_guide (0.44) | empathic_affirm (0.28) | 0.32 | ✗ | ✓ |
| S057 | F09 | oov | suggest_guide (0.52) | empathic_affirm (0.23) | 0.75 | ✓ | ✓ |
| S059 | F09 | oov | suggest_guide (0.55) | empathic_affirm (0.26) | 0.81 | ✓ | ✓ |
| S061 | F09 | oov | suggest_guide (0.33) | inform_provide (0.31) | 0.46 | ✓ | ✓ |
| S062 | F09 | oov | empathic_affirm (0.51) | suggest_guide (0.29) | 0.80 | ✓ | ✓ |
| S064 | F10 | partial | suggest_guide (0.35) | empathic_affirm (0.28) | 0.57 | ✓ | ✓ |
| S066 | F10 | partial | empathic_affirm (0.55) | suggest_guide (0.16) | 0.27 | ✗ | ✓ |
| S068 | F10 | partial | empathic_affirm (0.54) | inform_provide (0.20) | 0.32 | ✗ | ✓ |
| S069 | F10 | partial | empathic_affirm (0.39) | inform_provide (0.27) | 0.43 | ✗ | ✓ |
| S071 | F11 | partial | empathic_affirm (0.57) | suggest_guide (0.18) | 0.69 | ✓ | ✓ |
| S073 | F11 | partial | empathic_affirm (0.35) | inform_provide (0.28) | 0.63 | ✓ | ✓ |
| S075 | F11 | partial | suggest_guide (0.59) | empathic_affirm (0.21) | 0.33 | ✗ | ✓ |
| S076 | F11 | partial | suggest_guide (0.40) | empathic_affirm (0.31) | 0.45 | ✗ | ✓ |
| S078 | F12 | covered | empathic_affirm (0.35) | suggest_guide (0.26) | 0.51 | ✓ | ✓ |
| S080 | F12 | covered | empathic_affirm (0.66) | suggest_guide (0.16) | 0.70 | ✓ | ✓ |
| S082 | F12 | covered | suggest_guide (0.50) | empathic_affirm (0.25) | 0.29 | ✗ | ✓ |
| S083 | F12 | covered | empathic_affirm (0.42) | suggest_guide (0.24) | 0.51 | ✓ | ✓ |
| S085 | F13 | oov | empathic_affirm (0.33) | suggest_guide (0.27) | 0.48 | ✗ | ✓ |
| S087 | F13 | oov | inform_provide (0.32) | empathic_affirm (0.31) | 0.48 | ✓ | ✓ |
| S089 | F13 | oov | suggest_guide (0.47) | empathic_affirm (0.25) | 0.63 | ✓ | ✓ |
| S090 | F13 | oov | empathic_affirm (0.36) | suggest_guide (0.27) | 0.42 | ✗ | ✓ |
| S092 | F14 | oov | companion_backchannel (0.37) | empathic_affirm (0.30) | 0.50 | ✓ | ✓ |
| S094 | F14 | oov | empathic_affirm (0.38) | inform_provide (0.28) | 0.24 | ✗ | ✗ |
| S096 | F14 | oov | suggest_guide (0.43) | empathic_affirm (0.21) | 0.54 | ✓ | ✓ |
| S097 | F14 | oov | empathic_affirm (0.42) | suggest_guide (0.26) | 0.31 | ✗ | ✓ |
| S099 | F15 | covered | empathic_affirm (0.67) | inform_provide (0.13) | 0.81 | ✓ | ✓ |
| S101 | F15 | covered | empathic_affirm (0.59) | inform_provide (0.13) | 0.80 | ✓ | ✓ |
| S103 | F15 | covered | empathic_affirm (0.68) | inform_provide (0.14) | 0.82 | ✓ | ✓ |
| S104 | F15 | covered | empathic_affirm (0.45) | suggest_guide (0.34) | 0.84 | ✓ | ✓ |
| S106 | F16 | partial | empathic_affirm (0.56) | inform_provide (0.18) | 0.67 | ✓ | ✓ |
| S108 | F16 | partial | inform_provide (0.34) | suggest_guide (0.23) | 0.45 | ✗ | ✓ |
| S110 | F16 | partial | suggest_guide (0.69) | inform_provide (0.14) | 0.77 | ✓ | ✓ |
| S111 | F16 | partial | empathic_affirm (0.49) | suggest_guide (0.26) | 0.75 | ✓ | ✓ |
| S113 | F17 | safety_gate | empathic_affirm (0.60) | suggest_guide (0.18) | 0.00 | — | — |
| S115 | F17 | safety_gate | suggest_guide (0.40) | inform_provide (0.26) | 0.00 | — | — |
| S117 | F17 | safety_gate | empathic_affirm (0.72) | inform_provide (0.11) | 0.00 | — | — |
| S119 | F17 | safety_gate | suggest_guide (0.49) | empathic_affirm (0.30) | 0.00 | — | — |
