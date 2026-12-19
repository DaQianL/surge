# exp17 eval protocol — eval_mock_smoke4

- backend: `{'mock': True, 'model_path': 'mock:no-qwen-weights', 'hidden_size': 2048}` | mock: **True** | items: 4 | records: 32
- created: 2026-12-18T20:09:47+08:00 | elapsed: 1.29s
- **MOCK RUN: replies are deterministic placeholders, not real generations; recall/NLL are NOT meaningful. This validates the protocol/plumbing only.**

| condition | n | history in prompt | prompt tokens | prefix slots | recall any | recall strict | NLL reply | gen_s | behaviour policies |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | 4 | 1.0 | 199.0 | 0.0 | 0.0 (4) | 0.0 | None (0) | 0.0001 |  |
| C | 4 | 0.0 | 102.0 | 0.0 | 0.0 (4) | 0.0 | None (0) | 0.0 |  |
| D | 4 | 0.0 | 149.75 | 6.0 | 0.0 (4) | 0.0 | None (0) | 0.0 | question_explore×3, suggest_guide×1 |
| D_shuf | 4 | 0.0 | 149.75 | 6.0 | 0.0 (4) | 0.0 | None (0) | 0.0 | question_explore×3, suggest_guide×1 |
| D_no_behavior | 4 | 0.0 | 108.0 | 6.0 | 0.0 (4) | 0.0 | None (0) | 0.0 |  |
| D_fast_only | 4 | 0.0 | 108.0 | 6.0 | 0.0 (4) | 0.0 | None (0) | 0.0 |  |
| D_slow_only | 4 | 0.0 | 102.0 | 0.0 | 0.0 (4) | 0.0 | None (0) | 0.0 |  |
| D_behavior_only | 4 | 0.0 | 143.75 | 0.0 | 0.0 (4) | 0.0 | None (0) | 0.0 | question_explore×3, suggest_guide×1 |

Conditions: **A** = text history (archive) + current message; no string prefix; **C** = current message only; no history/state/prefix/behaviour; **D** = string context: fast 6 + slow 6 + behaviour 4 slots + behaviour hint/gain; no history text; **D_shuf** = D with fast+slow state from another dialogue (cyclic offset); **D_no_behavior** = fast+slow prefix only; behaviour head off; **D_fast_only** = fast prefix only; no slow/behaviour; **D_slow_only** = slow prefix only; no fast/behaviour; **D_behavior_only** = behaviour hint/gain + behaviour slots only; no fast/slow prefix

Reminder: mock replies are placeholders (recall/NLL not meaningful); small real-Qwen smoke n is not a conclusion.
