# exp4 手工基线 vs exp6 神经场（同一协议）

- 基线：`exp4_hand_baseline`，单 seed CPU 1.973 ms/tick；神经场：6835 参数，cuda，batch=8 时 0.99 ms/tick/seed（7.88 ms/tick 整批）
- 运行时自查：params_unchanged=True, any_param_grad=False, optimizer_constructed=False

| 指标 | exp4 手工 | exp6 神经场 |
|---|---|---|
| idle 8 seeds: mean p_speak 均值 | 0.184 | 0.399 |
| idle: max p_speak 过 0.9 的 seed 数 /8 | 5 | 4 |
| idle: mean max_a | 1.115 | 1.148 |
| idle: mean_a（坍塌检查） | 0.605 | 0.918 |
| idle: 采样开口 tick 数 /900 | 167.6 | 359.2 |
| seeded: 点火成功 seed 数（max p>0.9）/8 | 1 | 0 |
| seeded: mean max p_speak | 0.572 | 0.756 |
| seeded: mean max_a | 1.097 | 1.125 |
| seeded: top1 在种子簇的 seed 数 /8 | 1 | 1 |
| message: mean max_a after | 2.126 | 2.104 |
| message: seeds max p>0.98 /8 | 8 | 8 |
| message: wake latency 均值 | 0.00 | 0.00 |
| message: top1 在消息簇 /8 | 8 | 8 |
| interrupt: max_a before → after | 1.065 → 2.069 | 1.096 → 2.101 |
| interrupt: max_p before | 0.413 | 0.563 |
| interrupt: wake latency after 均值 | 0.00 | 0.00 |
| interrupt: top1 在消息簇 /8 | 8 | 8 |
| ping(idle): ping 抢 top1 的 seed 数 /8 | 2 | 1 |
| ping(seed): ping 抢 top1 的 seed 数 /8 | 2 | 0 |
| ping(seed): 种子簇守住 top1 的 seed 数 /8 | 0 | 0 |
| forgetting: 单调违例数（7 点） | 5 | 1 |
| forgetting: 相邻 lag 平均绝对变化 | 0.115 | 0.302 |
| forgetting: r75 − r4800 | -0.148 | 0.856 |
| forgetting: Spearman(log lag, recall) | 0.051 | -0.832 |
| forgetting: 多 seed 平均 CV | 0.512 | 0.172 |
| forgetting: mean swaps / run | 32.7 | 21.3 |
| forgetting: 伙伴边保留率 | 0.992 | 0.984 |
| review: mean boost (600/1200/2400) | 0.232 | 0.177 |

- 遗忘曲线 exp4: `[0.4807, 0.59, 0.3185, 0.3542, 0.3789, 0.4249, 0.6284]`
- 遗忘曲线 exp6: `[0.8696, 0.6595, 0.5674, 0.1643, 0.6426, 0.0906, 0.0138]`
- review exp4: `{'600': {'reviewed_mean': 0.769, 'no_review_mean': 0.331, 'boost': 0.4379}, '1200': {'reviewed_mean': 0.6897, 'no_review_mean': 0.6426, 'boost': 0.0471}, '2400': {'reviewed_mean': 0.2682, 'no_review_mean': 0.0562, 'boost': 0.212}}`
- review exp6: `{'600': {'reviewed_mean': 0.7315, 'no_review_mean': 0.3298, 'boost': 0.4018}, '1200': {'reviewed_mean': 0.6935, 'no_review_mean': 0.6762, 'boost': 0.0174}, '2400': {'reviewed_mean': 0.1428, 'no_review_mean': 0.0313, 'boost': 0.1115}}`

验收参考（lead 口径）：idle ≤1/8 seed 过 0.9；seeded ≥6/8 过 0.9；message 8/8 p≈0.99。
- exp4: idle 5/8, seeded 1/8, message 8/8
- exp6: idle 4/8, seeded 0/8, message 8/8