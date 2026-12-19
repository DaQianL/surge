# samples

- `synthetic_examples.md`：5 条合成集样例（安全、无真实用户数据）。
- `natural_probes_redacted.md`：自然探针脱敏汇总（不贴原文）。
- `scoring_demo_predictions.jsonl`：**MOCK** 预测（A=gold、C=空、D=确定性混合），只用于验证打分器在全 160 条（含否定极性/unseen/旧值冲突/干扰项）上的行为；**不是任何模型结果**，不要引用其中的分数作为召回成绩。

MOCK 演示由 `tools/make_scoring_demo.py` 生成，分数见 `results/recall_scorer_demo.json` 与 `results/tables.md`。
