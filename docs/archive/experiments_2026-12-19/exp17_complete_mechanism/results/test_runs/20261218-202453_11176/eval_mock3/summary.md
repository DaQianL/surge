# exp17 eval protocol — eval_mock3

- backend: `{'mock': True, 'model_path': 'mock:no-qwen-weights', 'hidden_size': 2048}` | mock: **True** | items: 3 | records: 24
- created: 2026-12-18T20:24:55+08:00 | elapsed: 1.36s
- **MOCK RUN: replies are deterministic placeholders, not real generations; recall/NLL are NOT meaningful. This validates the protocol/plumbing only.**

| condition | n | history in prompt | prompt tokens | prefix slots | recall any | recall strict | NLL reply | gen_s | behaviour policies |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | 3 | 1.0 | 200.0 | 0.0 | 0.0 (3) | 0.0 | None (0) | 0.0001 |  |
| C | 3 | 0.0 | 103.0 | 0.0 | 0.0 (3) | 0.0 | None (0) | 0.0 |  |
| D | 3 | 0.0 | 151.3333 | 6.0 | 0.0 (3) | 0.0 | None (0) | 0.0 | question_explore×2, suggest_guide×1 |
| D_shuf | 3 | 0.0 | 151.3333 | 6.0 | 0.0 (3) | 0.0 | None (0) | 0.0 | question_explore×2, suggest_guide×1 |
| D_no_behavior | 3 | 0.0 | 109.0 | 6.0 | 0.0 (3) | 0.0 | None (0) | 0.0 |  |
| D_fast_only | 3 | 0.0 | 109.0 | 6.0 | 0.0 (3) | 0.0 | None (0) | 0.0 |  |
| D_slow_only | 3 | 0.0 | 103.0 | 0.0 | 0.0 (3) | 0.0 | None (0) | 0.0 |  |
| D_behavior_only | 3 | 0.0 | 145.3333 | 0.0 | 0.0 (3) | 0.0 | None (0) | 0.0 | question_explore×2, suggest_guide×1 |

Conditions: **A** = text history (archive) + current message; no string prefix; **C** = current message only; no history/state/prefix/behaviour; **D** = string context: fast 6 + slow 6 + behaviour 4 slots + behaviour hint/gain; no history text; **D_shuf** = D with fast+slow state from another dialogue (cyclic offset); **D_no_behavior** = fast+slow prefix only; behaviour head off; **D_fast_only** = fast prefix only; no slow/behaviour; **D_slow_only** = slow prefix only; no fast/behaviour; **D_behavior_only** = behaviour hint/gain + behaviour slots only; no fast/slow prefix

Reminder: mock replies are placeholders (recall/NLL not meaningful); small real-Qwen smoke n is not a conclusion.
