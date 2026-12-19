# exp15 summary (auto-generated)
eval: `results\eval_main.json` · conditions: D, C, D_shuf, A, B128, B512 · datasets: natural, probes, synth, legacy8
MS-Ctx: params=659512, step=2400, tau=[0.6659, 1.2869, 2.4233, 4.6976, 9.2838, 17.5871], max_mem=256; Qwen loaded=1,881,825,088

## 1. NLL / PPL tables (teacher-forced gold reply; lower is better)

### natural

| cond | n | NLL(reply) | PPL(reply) | NLL(all) | NLL(fact) | reply_tokens | prompt_tok_mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| D | 96 | 3.0844 | 21.85 | 2.9447 | — | 3837 | 70.3 |
| C | 96 | 3.8820 | 48.52 | 3.7248 | — | 3837 | 70.3 |
| D_shuf | 96 | 3.1731 | 23.88 | 3.0326 | — | 3837 | 70.3 |
| A | 96 | 3.5604 | 35.18 | 3.4295 | — | 3837 | 420.1 |
| B128 | 96 | 3.8547 | 47.21 | 3.6997 | — | 3837 | 70.3 |
| B512 | 96 | 3.8536 | 47.16 | 3.6996 | — | 3837 | 70.3 |

### probes

| cond | n | NLL(reply) | PPL(reply) | NLL(all) | NLL(fact) | reply_tokens | prompt_tok_mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| D | 35 | 2.6011 | 13.48 | 2.0654 | 4.1833 | 218 | 59.1 |
| C | 35 | 3.4131 | 30.36 | 2.6310 | 5.7941 | 218 | 59.1 |
| D_shuf | 35 | 2.6176 | 13.70 | 2.0769 | 4.2292 | 218 | 59.1 |
| A | 35 | 2.4674 | 11.79 | 1.9464 | 2.3100 | 218 | 198.8 |
| B128 | 35 | 3.4744 | 32.28 | 2.6729 | 5.8559 | 218 | 59.1 |
| B512 | 35 | 3.4426 | 31.27 | 2.6501 | 5.4962 | 218 | 59.1 |

### synth

| cond | n | NLL(reply) | PPL(reply) | NLL(all) | NLL(fact) | reply_tokens | prompt_tok_mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| D | 32 | 2.1306 | 8.42 | 1.6788 | 2.7620 | 237 | 58.1 |
| C | 32 | 3.4826 | 32.54 | 2.8287 | 5.2922 | 237 | 58.1 |
| D_shuf | 32 | 2.8306 | 16.95 | 2.2301 | 5.0233 | 237 | 58.1 |
| A | 32 | 1.2550 | 3.51 | 1.0670 | 0.3161 | 237 | 111.4 |
| B128 | 32 | 3.5069 | 33.34 | 2.8419 | 5.3078 | 237 | 58.1 |
| B512 | 32 | 3.5144 | 33.60 | 2.8528 | 5.4576 | 237 | 58.1 |

### legacy8

| cond | n | NLL(reply) | PPL(reply) | NLL(all) | NLL(fact) | reply_tokens | prompt_tok_mean |
|---|---:|---:|---:|---:|---:|---:|---:|
| D | 8 | 2.4462 | 11.54 | 2.3211 | — | 261 | 64.6 |
| C | 8 | 3.2123 | 24.84 | 3.0480 | — | 261 | 64.6 |
| D_shuf | 8 | 2.4558 | 11.66 | 2.3305 | — | 261 | 64.6 |
| A | 8 | 2.8010 | 16.46 | 2.6679 | — | 261 | 256.9 |
| B128 | 8 | 3.2536 | 25.88 | 3.0857 | — | 261 | 64.6 |
| B512 | 8 | 3.2208 | 25.05 | 3.0554 | — | 261 | 64.6 |

## 2. Natural held-out (96): paired bootstrap 95% CI (item-level NLL(reply); a−b; negative = a better)

| contrast | n | mean diff | 95% CI | a-better / b-better / tie |
|---|---:|---:|---|---|
| D − C | 96 | -0.8811 [-0.9541, -0.8101] | [-0.9541, -0.8101] | 96/0/0 |
| D − D_shuf | 96 | -0.1021 [-0.1548, -0.0559] | [-0.1548, -0.0559] | 62/34/0 |
| D − A | 96 | -0.5318 [-0.6165, -0.4483] | [-0.6165, -0.4483] | 86/10/0 |
| D − B128 | 96 | -0.8454 [-0.9172, -0.7790] | [-0.9172, -0.7790] | 96/0/0 |
| D − B512 | 96 | -0.8434 [-0.9153, -0.7763] | [-0.9153, -0.7763] | 96/0/0 |
| A − C | 96 | -0.3493 [-0.4088, -0.2908] | [-0.4088, -0.2908] | 89/7/0 |
| C − D_shuf | 96 | 0.7790 [0.6899, 0.8717] | [0.6899, 0.8717] | 6/90/0 |
| A − D_shuf | 96 | 0.4297 [0.3256, 0.5274] | [0.3256, 0.5274] | 19/77/0 |
| C − B128 | 96 | 0.0357 [0.0176, 0.0540] | [0.0176, 0.0540] | 33/63/0 |
| C − B512 | 96 | 0.0376 [0.0109, 0.0678] | [0.0109, 0.0678] | 36/60/0 |
| A − B128 | 96 | -0.3136 [-0.3744, -0.2577] | [-0.3744, -0.2577] | 87/9/0 |
| A − B512 | 96 | -0.3116 [-0.3687, -0.2524] | [-0.3687, -0.2524] | 87/9/0 |

### Natural NLL(reply) by n_context_msgs

| stratum | n | D | C | D_shuf | A | B128 | B512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 10-19 | 15 | 2.8134 | 3.8828 | 2.9743 | 3.5186 | 3.8401 | 3.8272 |
| 20+ | 10 | 3.5573 | 4.3376 | 3.8611 | 3.7286 | 4.2960 | 4.2936 |
| 4-5 | 25 | 3.0588 | 3.8823 | 3.1094 | 3.6068 | 3.8445 | 3.8590 |
| 6-9 | 46 | 2.9972 | 3.8700 | 3.0642 | 3.5420 | 3.8390 | 3.8318 |

### Natural NLL(reply) by history_tokens_est (D memory capacity=256)

| stratum | n | D | C | D_shuf | A | B128 | B512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 257-512 | 40 | 2.9519 | 3.8914 | 3.0194 | 3.5357 | 3.8574 | 3.8400 |
| <=256 | 45 | 3.0036 | 3.8651 | 3.0785 | 3.5827 | 3.8297 | 3.8398 |
| >512 | 11 | 3.5343 | 4.2826 | 3.8730 | 3.6831 | 4.2396 | 4.2448 |

### Natural NLL(reply) by source

| stratum | n | D | C | D_shuf | A | B128 | B512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| aux_counseltraj | 16 | 3.4858 | 4.2361 | 3.8043 | 3.5932 | 4.1903 | 4.1868 |
| soulchat | 80 | 2.9543 | 3.8615 | 3.0130 | 3.5709 | 3.8278 | 3.8262 |

### Natural NLL(reply) by gold_hist_only_tokens (>= median 6)

| stratum | n | D | C | D_shuf | A | B128 | B512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| high(>=6) | 48 | 3.1717 | 3.9194 | 3.2859 | 3.5480 | 3.8954 | 3.8889 |
| low(<6) | 48 | 2.9140 | 3.9284 | 3.0039 | 3.6013 | 3.8810 | 3.8836 |

### Natural NLL(reply) by current_dep_flag

| stratum | n | D | C | D_shuf | A | B128 | B512 |
|---|---:|---:|---:|---:|---:|---:|---:|
| dep | 36 | 3.0993 | 3.8861 | 3.2047 | 3.4794 | 3.8488 | 3.8621 |
| not_dep | 60 | 3.0090 | 3.9466 | 3.1090 | 3.6318 | 3.9119 | 3.9008 |

## 3. Natural generation (greedy max_new=64): automatic context-carry proxies (heuristic token overlap; not a quality score)

| cond | n | gen content tokens | own-history-only hits (mean) | other-history-only hits (mean) | own-hit frac | other-hit frac | items with own hit | hit max_new |
|---|---:|---:|---:|---:|---:|---:|---:|---:|

## 4. Natural context-carry probes (n=35; frozen before D; from exp_full val dialogues disjoint from dev/eval)

| cond | NLL(reply) | recall (any alias) | strict | hit max_new |
|---|---:|---:|---:|---:|
| D | 2.6011 | 0.057 (2/35) | 0.057 | 31 |
| C | 3.4131 | 0.000 (0/35) | 0.000 | 21 |
| D_shuf | 2.6176 | 0.057 (2/35) | 0.057 | 32 |
| A | 2.4674 | 0.743 (26/35) | 0.714 | 21 |
| B128 | 3.4744 | — | — | — |
| B512 | 3.4426 | — | — | — |

Probe recall paired bootstrap (a−b):

| contrast | recall diff | 95% CI | a-only / b-only / both / neither |
|---|---:|---|---|
| D − C | 0.057 [0.000, 0.143] | [0.000, 0.143] | 2/0/0/33 |
| D − D_shuf | 0.000 [-0.086, 0.086] | [-0.086, 0.086] | 1/1/1/32 |
| D − A | -0.686 [-0.829, -0.514] | [-0.829, -0.514] | 0/24/2/9 |
| A − C | 0.743 [0.600, 0.886] | [0.600, 0.886] | 26/0/0/9 |
| C − D_shuf | -0.057 [-0.143, 0.000] | [-0.143, 0.000] | 0/2/0/33 |

Probe recall by fact type:

| cond | activity | age | city | food | name | relative | topic |
|---|---:|---:|---:|---:|---:|---:|---:|
| D | 0/1 | 1/12 | 0/1 | 0/1 | 0/1 | 0/1 | 1/18 |
| C | 0/1 | 0/12 | 0/1 | 0/1 | 0/1 | 0/1 | 0/18 |
| D_shuf | 0/1 | 1/12 | 0/1 | 0/1 | 0/1 | 0/1 | 1/18 |
| A | 1/1 | 12/12 | 1/1 | 1/1 | 1/1 | 0/1 | 10/18 |

## 5. Synthetic fact re-test (exp13 eval_context_needs, 32; not in exp15 training)

| cond | NLL(reply) | PPL | NLL(fact) | recall | strict |
|---|---:|---:|---:|---:|---:|
| D | 2.1306 | 8.42 | 2.7620 | 0.1562 | 0.0938 |
| C | 3.4826 | 32.54 | 5.2922 | 0.0 | 0.0 |
| D_shuf | 2.8306 | 16.95 | 5.0233 | 0.0 | 0.0 |
| A | 1.2550 | 3.51 | 0.3161 | 0.875 | 0.8125 |
| B128 | 3.5069 | 33.34 | 5.3078 | — | — |
| B512 | 3.5144 | 33.60 | 5.4576 | — | — |

Synth recall paired bootstrap (a−b):

| contrast | recall diff | 95% CI | a-only / b-only / both / neither |
|---|---:|---|---|
| D − C | 0.156 [0.031, 0.281] | [0.031, 0.281] | 5/0/0/27 |
| D − D_shuf | 0.156 [0.031, 0.281] | [0.031, 0.281] | 5/0/0/27 |
| D − A | -0.719 [-0.875, -0.562] | [-0.875, -0.562] | 0/23/5/4 |
| A − C | 0.875 [0.750, 0.969] | [0.750, 0.969] | 28/0/0/4 |

Synth NLL(reply) paired bootstrap (a−b; negative = a better):

| contrast | mean diff | 95% CI |
|---|---:|---|
| D − C | -1.3673 [-1.6729, -1.0793] | [-1.6729, -1.0793] |
| D − D_shuf | -0.6927 [-0.9442, -0.4168] | [-0.9442, -0.4168] |
| D − A | 0.9696 [0.6435, 1.3880] | [0.6435, 1.3880] |
| A − C | -2.3369 [-2.7547, -2.0022] | [-2.7547, -2.0022] |
| D − B128 | -1.3887 [-1.6907, -1.1052] | [-1.6907, -1.1052] |
| D − B512 | -1.4021 [-1.6969, -1.1176] | [-1.6969, -1.1176] |

## 6. Legacy 8 exp9-val items (continuity with exp13; exp13 published: A 2.801, B128 3.254, B512 3.221, C 3.212, D 3.774, D_shuf 3.798)

| cond | NLL(reply) | PPL |
|---|---:|---:|
| D | 2.4462 | 11.54 |
| C | 3.2123 | 24.84 |
| D_shuf | 2.4558 | 11.66 |
| A | 2.8010 | 16.46 |
| B128 | 3.2536 | 25.88 |
| B512 | 3.2208 | 25.05 |

## 7. Training summary
- params: 659,512 (frozen Qwen 1,881,825,088 → total 1,882,484,600)
- train rows: 27994 (natural 23994, synth 4000); epochs_completed=0; best step=2400; best val natural NLL=2.961207641310452; val all NLL=2.5354136142426444; val synth NLL=0.48618327522819693; val fact NLL=0.9346528959068228; tau=[0.666, 1.287, 2.423, 4.698, 9.284, 17.587]; train_seconds=880.8
- args: `{"train": "data\\train_mix.jsonl", "val": "data\\dev_select.jsonl", "out": "checkpoints\\msctx_natural_best.pt", "n_scales": 6, "d_attn": 32, "summary_dim": 32, "no_summary": false, "tau_init": "0.5,1,2,4,8,16", "batch": 2, "grad_accum": 1, "max_steps": 2400, "lr": 0.0015, "wd": 0.01, "aux_attn_weight": 0.15, "eval_every": 200, "eval_batch": 2, "val_n": 128, "max_mem": 256, "max_target_tokens": 160, "max_prompt_tokens": 180, "seed": 20261218, "patience": 3, "resume": "", "tag": "", "no_cache": false}`
- log: last logged train NLL=2.7660 (token-weighted micro-batch running mean); best dev natural NLL=2.9612; gap=+0.1952 nats (train is a noisy running mean; val is full dev 128)

| step | train_nll(log) |
|---|---:|
| 10 | 3.4284 |
| 20 | 3.4753 |
| 30 | 3.4039 |
| 40 | 3.2575 |
| 50 | 3.2957 |
| 100 | 3.0748 |
| 150 | 3.0324 |
| 200 | 3.1249 |
| 250 | 3.0699 |
| 300 | 3.0183 |
| 350 | 3.0086 |
| 400 | 3.0246 |
| 450 | 2.9158 |
| 500 | 2.9027 |
| 550 | 2.9791 |
| 600 | 2.9186 |
| 650 | 2.8743 |
| 700 | 2.9704 |
| 750 | 2.8800 |
| 800 | 2.9625 |
| 850 | 2.9309 |
| 900 | 2.9099 |
| 950 | 2.8856 |
| 1000 | 2.9869 |
| 1050 | 2.8383 |
| 1100 | 2.9217 |
| 1150 | 3.0288 |
| 1200 | 2.7130 |
| 1250 | 2.8364 |
| 1300 | 2.8266 |
| 1350 | 2.9145 |
| 1400 | 2.8454 |
| 1450 | 2.8007 |
| 1500 | 2.9562 |
| 1550 | 2.8962 |
| 1600 | 2.8290 |
| 1650 | 2.8833 |
| 1700 | 2.8338 |
| 1750 | 2.9408 |
| 1800 | 2.9106 |
| 1850 | 2.9483 |
| 1900 | 2.8363 |
| 1950 | 2.8832 |
| 2000 | 2.8557 |
| 2050 | 2.7381 |
| 2100 | 2.7503 |
| 2150 | 2.8588 |
| 2200 | 2.9352 |
| 2250 | 2.9263 |
| 2300 | 2.8569 |
| 2350 | 2.8077 |
| 2400 | 2.7660 |

| step | val all | val natural | val synth |
|---|---:|---:|---:|
| 200 | 2.8812 | 3.0825 | 1.9121 |
| 400 | 2.7777 | 3.0115 | 1.6525 |
| 600 | 2.7494 | 3.0125 | 1.4834 |
| 800 | 2.7183 | 2.9951 | 1.3864 |
| 1000 | 2.6741 | 2.9856 | 1.1752 |
| 1200 | 2.6443 | 2.9786 | 1.0356 |
| 1400 | 2.6118 | 2.9834 | 0.8231 |
| 1600 | 2.5864 | 2.9716 | 0.7324 |
| 1800 | 2.5630 | 2.9659 | 0.6238 |
| 2000 | 2.5602 | 2.9636 | 0.6192 |
| 2200 | 2.5442 | 2.9628 | 0.5296 |
| 2400 | 2.5354 | 2.9612 | 0.4862 |

## 8. Data provenance (exp_full unfiltered; no content filtering; exp9 test sealed)
- train_natural: n=24000, unique dialogues=22108, source={'soulchat': 19219, 'aux_counseltraj': 4781}, risk_any=4088 (17.0%), flags={'violence_mention': 1283, 'self_harm_mention': 2581, 'sexual_content_mention': 692, 'sensitive_topic_sexual': 44, 'pii_pattern_mention': 2}
- train_mix: n=28000, synth=4000 (14.3%); rows/param=0.0425 (natural 0.0364)
- eval_natural_val: n=96, source={'soulchat': 80, 'aux_counseltraj': 16}, risk_any=14, ctx_dep_gold=92/96, n_context_msgs={'p0': 4, 'p50': 8, 'p90': 23, 'p95': 25, 'p99': 39, 'p100': 39}, history_tokens_est={'p0': 99, 'p50': 264, 'p90': 592, 'p95': 723, 'p99': 1061, 'p100': 1061}
- eval_probes: n=35, types={'relative': 1, 'age': 12, 'name': 1, 'city': 1, 'activity': 1, 'food': 1, 'topic': 18}, A_recall=0.7714 (upper ref; not filtered)
- checks: {'train_eval_id_overlap': 0, 'train_eval_dialogue_overlap': 0, 'target_in_history_rows': 4}

## 9. D attention diagnostics (post-hoc)
- probes: {"n_with_fact_tokens": 33, "fact_mass_max_mean": 0.0579, "fact_mass_sum_mean": 0.1131, "fact_top1_hit_mean": 0.1086, "entropy_mean": 2.7358}
- synth: {"n_with_fact_tokens": 32, "fact_mass_max_mean": 0.4386, "fact_mass_sum_mean": 0.7578, "fact_top1_hit_mean": 0.6141, "entropy_mean": 1.6341}
