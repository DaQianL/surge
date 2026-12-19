# exp17 eval protocol — eval_mock32_full

- backend: `{'mock': True, 'model_path': 'mock:no-qwen-weights', 'hidden_size': 2048}` | mock: **True** | items: 32 | records: 256
- created: 2026-12-18T20:28:49+08:00 | elapsed: 12.88s
- **MOCK RUN: replies are deterministic placeholders, not real generations; recall/NLL are NOT meaningful. This validates the protocol/plumbing only.**

| condition | n | history in prompt | prompt tokens | prefix slots | recall any | recall strict | NLL reply | gen_s | behaviour policies |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | 32 | 1.0 | 195.8125 | 0.0 | 0.0 (32) | 0.0 | None (0) | 0.0 |  |
| C | 32 | 0.0 | 101.75 | 0.0 | 0.0 (32) | 0.0 | None (0) | 0.0 |  |
| D | 32 | 0.0 | 150.2812 | 6.0 | 0.0 (32) | 0.0 | None (0) | 0.0 | question_explore×17, suggest_guide×11, inform_provide×3, companion_backchannel×1 |
| D_shuf | 32 | 0.0 | 150.2812 | 6.0 | 0.0 (32) | 0.0 | None (0) | 0.0 | question_explore×17, suggest_guide×11, inform_provide×3, companion_backchannel×1 |
| D_no_behavior | 32 | 0.0 | 107.75 | 6.0 | 0.0 (32) | 0.0 | None (0) | 0.0 |  |
| D_fast_only | 32 | 0.0 | 107.75 | 6.0 | 0.0 (32) | 0.0 | None (0) | 0.0 |  |
| D_slow_only | 32 | 0.0 | 101.75 | 0.0 | 0.0 (32) | 0.0 | None (0) | 0.0 |  |
| D_behavior_only | 32 | 0.0 | 144.2812 | 0.0 | 0.0 (32) | 0.0 | None (0) | 0.0 | question_explore×17, suggest_guide×11, inform_provide×3, companion_backchannel×1 |

Conditions: **A** = text history (archive) + current message; no string prefix; **C** = current message only; no history/state/prefix/behaviour; **D** = string context: fast 6 + slow 6 + behaviour 4 slots + behaviour hint/gain; no history text; **D_shuf** = D with fast+slow state from another dialogue (cyclic offset); **D_no_behavior** = fast+slow prefix only; behaviour head off; **D_fast_only** = fast prefix only; no slow/behaviour; **D_slow_only** = slow prefix only; no fast/behaviour; **D_behavior_only** = behaviour hint/gain + behaviour slots only; no fast/slow prefix

Reminder: mock replies are placeholders (recall/NLL not meaningful); small real-Qwen smoke n is not a conclusion.
