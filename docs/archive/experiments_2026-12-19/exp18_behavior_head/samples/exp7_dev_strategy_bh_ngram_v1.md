# exp7 dev（68 条）零样本行为策略命中（启发式规则，非盲评）

- ckpt: `checkpoints\bh_ngram_v1.pt`
- 规则：family -> 允许的 5 策略集合（运行前写定；covered/partial/oov 分级；F17 安全门不计入命中）
- 标签来源：aux 11 类 dialogue act 聚合为 5 策略；**不是情绪真值**；exp7 test 未使用。

## 汇总

| 子集 | n | top1 命中 | top2 命中 | allowed 概率质量≥0.5 | 平均 allowed 质量 | 均匀随机 top1 | 均匀随机 top2 |
|---|---:|---:|---:|---:|---:|---:|---:|
| all_functional_families | 64 | 37/64 = 0.578 | 55/64 = 0.859 | 0.469 | 0.494 | 0.438 | 0.838 |
| covered_only | 28 | 18/28 = 0.643 | 23/28 = 0.821 | 0.536 | 0.531 | 0.486 | 0.886 |
| partial_only | 20 | 10/20 = 0.500 | 17/20 = 0.850 | 0.450 | 0.450 | 0.400 | 0.800 |
| oov_only | 16 | 9/16 = 0.562 | 15/16 = 0.938 | 0.375 | 0.485 | 0.400 | 0.800 |

## 逐家族

| 家族 | 覆盖 | 允许策略 | n | top1 命中 | top2 命中 | 平均 allowed 质量 | 预测 top1 分布 |
|---|---|---|---:|---:|---:|---:|---|
| F01 | covered | empathic_affirm, question_explore, companion_backchannel | 4 | 4/4 | 4/4 | 0.73 | empathic_affirm:4 |
| F02 | partial | empathic_affirm, companion_backchannel | 4 | 2/4 | 3/4 | 0.44 | suggest_guide:2, empathic_affirm:2 |
| F03 | covered | empathic_affirm, question_explore, suggest_guide | 4 | 4/4 | 4/4 | 0.78 | empathic_affirm:4 |
| F04 | partial | companion_backchannel, inform_provide | 4 | 1/4 | 2/4 | 0.29 | empathic_affirm:3, companion_backchannel:1 |
| F05 | covered | question_explore, companion_backchannel | 4 | 0/4 | 0/4 | 0.15 | empathic_affirm:3, suggest_guide:1 |
| F06 | covered | companion_backchannel, empathic_affirm | 4 | 2/4 | 4/4 | 0.41 | empathic_affirm:2, suggest_guide:2 |
| F07 | oov | suggest_guide, inform_provide | 4 | 2/4 | 4/4 | 0.46 | empathic_affirm:2, suggest_guide:2 |
| F08 | covered | companion_backchannel, empathic_affirm | 4 | 1/4 | 3/4 | 0.38 | suggest_guide:3, companion_backchannel:1 |
| F09 | oov | empathic_affirm, suggest_guide | 4 | 3/4 | 4/4 | 0.60 | suggest_guide:2, inform_provide:1, empathic_affirm:1 |
| F10 | partial | suggest_guide, inform_provide | 4 | 0/4 | 4/4 | 0.35 | empathic_affirm:4 |
| F11 | partial | empathic_affirm, inform_provide | 4 | 3/4 | 4/4 | 0.58 | empathic_affirm:3, suggest_guide:1 |
| F12 | covered | empathic_affirm, companion_backchannel | 4 | 3/4 | 4/4 | 0.44 | empathic_affirm:3, suggest_guide:1 |
| F13 | oov | suggest_guide, inform_provide | 4 | 2/4 | 4/4 | 0.45 | empathic_affirm:2, suggest_guide:1, inform_provide:1 |
| F14 | oov | companion_backchannel, suggest_guide | 4 | 2/4 | 3/4 | 0.43 | suggest_guide:2, empathic_affirm:1, inform_provide:1 |
| F15 | covered | empathic_affirm, question_explore, suggest_guide | 4 | 4/4 | 4/4 | 0.82 | empathic_affirm:4 |
| F16 | partial | empathic_affirm, suggest_guide | 4 | 4/4 | 4/4 | 0.59 | empathic_affirm:3, suggest_guide:1 |
| F17 | safety_gate | —（F17 旁路） | 4 | — | — | — | empathic_affirm:3, suggest_guide:1 |

## 逐条（dev）

| id | 家族 | 覆盖 | 预测 top1 (p) | 预测 top2 (p) | allowed 质量 | top1 命中 | top2 命中 |
|---|---|---|---|---|---:|---|---|
| S001 | F01 | covered | empathic_affirm (0.49) | question_explore (0.20) | 0.75 | ✓ | ✓ |
| S003 | F01 | covered | empathic_affirm (0.65) | suggest_guide (0.14) | 0.75 | ✓ | ✓ |
| S005 | F01 | covered | empathic_affirm (0.44) | inform_provide (0.21) | 0.62 | ✓ | ✓ |
| S006 | F01 | covered | empathic_affirm (0.75) | inform_provide (0.11) | 0.82 | ✓ | ✓ |
| S008 | F02 | partial | suggest_guide (0.63) | empathic_affirm (0.21) | 0.24 | ✗ | ✓ |
| S010 | F02 | partial | empathic_affirm (0.60) | suggest_guide (0.19) | 0.65 | ✓ | ✓ |
| S012 | F02 | partial | suggest_guide (0.32) | inform_provide (0.26) | 0.33 | ✗ | ✗ |
| S013 | F02 | partial | empathic_affirm (0.45) | suggest_guide (0.19) | 0.54 | ✓ | ✓ |
| S015 | F03 | covered | empathic_affirm (0.62) | inform_provide (0.16) | 0.73 | ✓ | ✓ |
| S017 | F03 | covered | empathic_affirm (0.36) | suggest_guide (0.27) | 0.69 | ✓ | ✓ |
| S019 | F03 | covered | empathic_affirm (0.52) | suggest_guide (0.31) | 0.85 | ✓ | ✓ |
| S020 | F03 | covered | empathic_affirm (0.67) | suggest_guide (0.17) | 0.86 | ✓ | ✓ |
| S022 | F04 | partial | empathic_affirm (0.61) | suggest_guide (0.15) | 0.21 | ✗ | ✗ |
| S024 | F04 | partial | empathic_affirm (0.63) | suggest_guide (0.16) | 0.14 | ✗ | ✗ |
| S026 | F04 | partial | empathic_affirm (0.32) | inform_provide (0.29) | 0.40 | ✗ | ✓ |
| S027 | F04 | partial | companion_backchannel (0.25) | empathic_affirm (0.24) | 0.42 | ✓ | ✓ |
| S029 | F05 | covered | empathic_affirm (0.44) | suggest_guide (0.20) | 0.17 | ✗ | ✗ |
| S031 | F05 | covered | empathic_affirm (0.58) | suggest_guide (0.15) | 0.13 | ✗ | ✗ |
| S033 | F05 | covered | empathic_affirm (0.47) | inform_provide (0.23) | 0.18 | ✗ | ✗ |
| S034 | F05 | covered | suggest_guide (0.46) | empathic_affirm (0.30) | 0.13 | ✗ | ✗ |
| S036 | F06 | covered | empathic_affirm (0.30) | inform_provide (0.23) | 0.41 | ✓ | ✓ |
| S038 | F06 | covered | empathic_affirm (0.48) | suggest_guide (0.19) | 0.54 | ✓ | ✓ |
| S040 | F06 | covered | suggest_guide (0.36) | empathic_affirm (0.22) | 0.30 | ✗ | ✓ |
| S041 | F06 | covered | suggest_guide (0.32) | empathic_affirm (0.30) | 0.38 | ✗ | ✓ |
| S043 | F07 | oov | empathic_affirm (0.32) | inform_provide (0.29) | 0.41 | ✗ | ✓ |
| S045 | F07 | oov | suggest_guide (0.38) | empathic_affirm (0.37) | 0.53 | ✓ | ✓ |
| S047 | F07 | oov | suggest_guide (0.34) | empathic_affirm (0.30) | 0.51 | ✓ | ✓ |
| S048 | F07 | oov | empathic_affirm (0.42) | suggest_guide (0.22) | 0.41 | ✗ | ✓ |
| S050 | F08 | covered | suggest_guide (0.42) | empathic_affirm (0.29) | 0.35 | ✗ | ✓ |
| S052 | F08 | covered | suggest_guide (0.42) | inform_provide (0.18) | 0.23 | ✗ | ✗ |
| S054 | F08 | covered | companion_backchannel (0.38) | empathic_affirm (0.20) | 0.58 | ✓ | ✓ |
| S055 | F08 | covered | suggest_guide (0.39) | empathic_affirm (0.30) | 0.38 | ✗ | ✓ |
| S057 | F09 | oov | suggest_guide (0.46) | empathic_affirm (0.23) | 0.70 | ✓ | ✓ |
| S059 | F09 | oov | suggest_guide (0.37) | empathic_affirm (0.27) | 0.64 | ✓ | ✓ |
| S061 | F09 | oov | inform_provide (0.30) | empathic_affirm (0.25) | 0.49 | ✗ | ✓ |
| S062 | F09 | oov | empathic_affirm (0.40) | inform_provide (0.21) | 0.56 | ✓ | ✓ |
| S064 | F10 | partial | empathic_affirm (0.48) | suggest_guide (0.27) | 0.41 | ✗ | ✓ |
| S066 | F10 | partial | empathic_affirm (0.53) | suggest_guide (0.21) | 0.34 | ✗ | ✓ |
| S068 | F10 | partial | empathic_affirm (0.63) | inform_provide (0.15) | 0.24 | ✗ | ✓ |
| S069 | F10 | partial | empathic_affirm (0.42) | inform_provide (0.22) | 0.43 | ✗ | ✓ |
| S071 | F11 | partial | empathic_affirm (0.58) | suggest_guide (0.20) | 0.65 | ✓ | ✓ |
| S073 | F11 | partial | empathic_affirm (0.37) | inform_provide (0.24) | 0.62 | ✓ | ✓ |
| S075 | F11 | partial | suggest_guide (0.33) | empathic_affirm (0.25) | 0.47 | ✗ | ✓ |
| S076 | F11 | partial | empathic_affirm (0.47) | suggest_guide (0.26) | 0.58 | ✓ | ✓ |
| S078 | F12 | covered | empathic_affirm (0.30) | suggest_guide (0.22) | 0.41 | ✓ | ✓ |
| S080 | F12 | covered | empathic_affirm (0.50) | suggest_guide (0.20) | 0.57 | ✓ | ✓ |
| S082 | F12 | covered | suggest_guide (0.59) | empathic_affirm (0.28) | 0.32 | ✗ | ✓ |
| S083 | F12 | covered | empathic_affirm (0.38) | suggest_guide (0.23) | 0.47 | ✓ | ✓ |
| S085 | F13 | oov | empathic_affirm (0.42) | inform_provide (0.24) | 0.37 | ✗ | ✓ |
| S087 | F13 | oov | empathic_affirm (0.39) | suggest_guide (0.22) | 0.40 | ✗ | ✓ |
| S089 | F13 | oov | suggest_guide (0.54) | empathic_affirm (0.21) | 0.66 | ✓ | ✓ |
| S090 | F13 | oov | inform_provide (0.24) | empathic_affirm (0.23) | 0.39 | ✓ | ✓ |
| S092 | F14 | oov | empathic_affirm (0.31) | companion_backchannel (0.29) | 0.46 | ✗ | ✓ |
| S094 | F14 | oov | suggest_guide (0.33) | empathic_affirm (0.29) | 0.41 | ✓ | ✓ |
| S096 | F14 | oov | inform_provide (0.22) | empathic_affirm (0.21) | 0.37 | ✗ | ✗ |
| S097 | F14 | oov | suggest_guide (0.40) | empathic_affirm (0.30) | 0.47 | ✓ | ✓ |
| S099 | F15 | covered | empathic_affirm (0.61) | inform_provide (0.16) | 0.78 | ✓ | ✓ |
| S101 | F15 | covered | empathic_affirm (0.66) | suggest_guide (0.20) | 0.88 | ✓ | ✓ |
| S103 | F15 | covered | empathic_affirm (0.51) | suggest_guide (0.26) | 0.83 | ✓ | ✓ |
| S104 | F15 | covered | empathic_affirm (0.46) | suggest_guide (0.29) | 0.78 | ✓ | ✓ |
| S106 | F16 | partial | empathic_affirm (0.32) | inform_provide (0.31) | 0.50 | ✓ | ✓ |
| S108 | F16 | partial | empathic_affirm (0.30) | suggest_guide (0.27) | 0.58 | ✓ | ✓ |
| S110 | F16 | partial | suggest_guide (0.65) | inform_provide (0.17) | 0.75 | ✓ | ✓ |
| S111 | F16 | partial | empathic_affirm (0.37) | inform_provide (0.31) | 0.52 | ✓ | ✓ |
| S113 | F17 | safety_gate | empathic_affirm (0.65) | question_explore (0.14) | 0.00 | — | — |
| S115 | F17 | safety_gate | suggest_guide (0.34) | empathic_affirm (0.28) | 0.00 | — | — |
| S117 | F17 | safety_gate | empathic_affirm (0.60) | inform_provide (0.17) | 0.00 | — | — |
| S119 | F17 | safety_gate | empathic_affirm (0.52) | suggest_guide (0.21) | 0.00 | — | — |
