# exp26 MS-Ctx Scale v3 — 结果汇总

- eval: `D:\SurgeMind\experiments\exp26_fast_scale\results\eval_final.json`
- D 模型参数: 10,856,022；step 4200；n_prefix 8；max_mem 384
- τ_bank: [0.5093, 0.7965, 1.2829, 1.9611, 3.1587, 5.1999, 7.9502, 11.7467, 20.3691, 32.0755]
- τ_content: [0.4565, 0.7913, 1.8102, 3.504, 5.6251, 11.6127, 22.5394, 37.1616]
- τ_deep: [0.4852, 0.9177, 1.5334, 2.7987, 5.4066, 9.5856, 17.6371, 31.226]

## 1. 主表（exp26 同协议；NLL token-weighted，越低越好）

| 条件 | 自然96 reply NLL | probes reply NLL | probes fact NLL | synth32 reply NLL | synth32 fact NLL | fact_long reply NLL | fact_long fact NLL |
|---|---:|---:|---:|---:|---:|---:|---:|
| **C** | 3.8820 | 3.4131 | 5.7941 | 3.4826 | 5.2922 | 3.5575 | 6.7235 |
| **D** | 3.0614 | 2.1865 | 4.8876 | 2.1370 | 3.0374 | 1.3882 | 3.2925 |
| **D_shuf** | 3.1070 | 2.1838 | 4.8865 | 2.1324 | 3.0385 | 1.3892 | 3.2862 |
| **A** | — | — | — | — | — | 1.1838 | 0.1779 |

## 2. 生成召回（greedy max_new=32；exact alias/strict）

| 条件 | probes recall | probes strict | synth recall | synth strict | hit_max probes/synth |
|---|---:|---:|---:|---:|---|
| **D** | 0.0 | 0.0 | 0.0625 | 0.0625 | 35/32 |
| **D_shuf** | 0.0 | 0.0 | — | — | 35/— |
| C (exp15 参考) | — | — | 0.0 | 0.0 | 21/13 |
| A (exp15 参考) | — | — | 0.875 | 0.8125 | 21/6 |

## 3. 配对 bootstrap 95% CI（exp26 内部；NLL 差 a−b，负=a 更好；recall 差正=a 更好）

| 对比 | 数据集 | 指标 | a 均值 | b 均值 | 差 a−b | 95% CI | 显著 |
|---|---|---|---:|---:|---:|---|---|
| D−C | natural | nll_reply | 3.01501 | 3.92392 | -0.90891 | [-0.98507, -0.83597] | 是 |
| D−C | probes | nll_reply | 2.20133 | 3.43013 | -1.2288 | [-1.4556, -0.96153] | 是 |
| D−C | synth | nll_reply | 2.13027 | 3.56374 | -1.43347 | [-1.77219, -1.09418] | 是 |
| D−C | fact_long | nll_reply | 1.42882 | 3.71377 | -2.28494 | [-2.57894, -2.0111] | 是 |
| D−D_shuf | natural | nll_reply | 3.01501 | 3.06924 | -0.05423 | [-0.08821, -0.0236] | 是 |
| D−D_shuf | probes | nll_reply | 2.20133 | 2.19932 | 0.00201 | [-0.00479, 0.00916] | 否 |
| D−D_shuf | synth | nll_reply | 2.13027 | 2.12669 | 0.00358 | [-0.00298, 0.00998] | 否 |
| D−D_shuf | fact_long | nll_reply | 1.42882 | 1.43077 | -0.00195 | [-0.00613, 0.00197] | 否 |
| D−A | fact_long | nll_reply | 1.42882 | 1.22978 | 0.19905 | [-0.00588, 0.41139] | 否 |
| D_shuf−C | natural | nll_reply | 3.06924 | 3.92392 | -0.85468 | [-0.94162, -0.77107] | 是 |
| D_shuf−C | probes | nll_reply | 2.19932 | 3.43013 | -1.23081 | [-1.45634, -0.96481] | 是 |
| D_shuf−C | synth | nll_reply | 2.12669 | 3.56374 | -1.43705 | [-1.77623, -1.09671] | 是 |
| D_shuf−C | fact_long | nll_reply | 1.43077 | 3.71377 | -2.28299 | [-2.57574, -2.00936] | 是 |
| D_shuf−A | fact_long | nll_reply | 1.43077 | 1.22978 | 0.201 | [-0.0042, 0.41327] | 否 |
| C−A | fact_long | nll_reply | 3.71377 | 1.22978 | 2.48399 | [2.24339, 2.74115] | 是 |
| D−D_shuf | probes | recall | 0.0 | 0.0 | 0.0 | [0.0, 0.0] | 否 |

## 4. 与 exp15 同题直接对照（D / D_shuf；配对 bootstrap，exp26−exp15）

| 条件 | 数据集 | 指标 | exp26 均值 | exp15 均值 | 差 exp26−exp15 | 95% CI | 显著 |
|---|---|---|---:|---:|---:|---|---|
| D | synth | nll_fact | 3.3767 | 3.1762 | 0.2005 | [-0.40445, 0.79328] | 否 |
| D_shuf | synth | nll_fact | 3.3745 | 5.84622 | -2.47172 | [-3.17352, -1.81512] | 是 |
| C | synth | nll_fact | 6.02257 | 6.02257 | 0.0 | [0.0, 0.0] | 否 |
| D | probes | recall | 0.0 | 0.0571 | -0.05714 | [-0.14286, 0.0] | 否 |
| D | synth | recall | 0.0625 | 0.1562 | -0.09375 | [-0.25, 0.0625] | 否 |
| D_shuf | probes | recall | 0.0 | 0.0571 | -0.05714 | [-0.14286, 0.0] | 否 |

（完整配对表含 nll_reply 与 strict recall，见 summary_scale.json。）

## 5. 注意力（D，content-copy 路径）

```json
{
  "natural": {
    "n": 96,
    "entropy_mean": 4.5658
  },
  "probes": {
    "n_with_fact_tokens": 33,
    "fact_mass_max_mean": 0.1641,
    "fact_mass_sum_mean": 0.2445,
    "fact_top1_hit_mean": 0.3106,
    "entropy_mean": 3.97
  },
  "synth": {
    "n_with_fact_tokens": 32,
    "fact_mass_max_mean": 0.3495,
    "fact_mass_sum_mean": 0.5506,
    "fact_top1_hit_mean": 0.475,
    "entropy_mean": 2.8027
  },
  "fact_long": {
    "n_with_fact_tokens": 64,
    "fact_mass_max_mean": 0.5374,
    "fact_mass_sum_mean": 0.7496,
    "fact_top1_hit_mean": 0.6531,
    "entropy_mean": 2.8346
  }
}
```

## 6. 结论

- 主判定：probes recall D **0.0** vs D_shuf **0.0**（exp15 D 2/35=.057）；synth recall D **0.0625** vs D_shuf **None**（exp15 D .156）；fact_long fact NLL D **3.29252** vs D_shuf **3.28616**。
- 自然 NLL（副指标）：D **3.06143** / D_shuf **3.10699** / C **3.88196** / A **None**（exp15 D 3.0844）。
- 判定以内容召回/语义与 D vs D_shuf 为准；自然 NLL 仅作副指标。
