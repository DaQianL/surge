# exp17 eval protocol — eval_real_smoke_eval

- backend: `{'mock': False, 'model_path': 'D:\\models\\qwen3.5-2b-official', 'hidden_size': 2048}` | mock: **False** | items: 2 | records: 8
- created: 2026-12-18T20:45:28+08:00 | elapsed: 7.41s
- **REAL Qwen run: greedy decoding, short neutral harness prompt; see per-condition n and metrics. Small smoke n is not a scientific conclusion.**

| condition | n | history in prompt | prompt tokens | prefix slots | recall any | recall strict | NLL reply | gen_s | behaviour policies |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A | 2 | 1.0 | 115.5 | 0.0 | 1.0 (2) | 1.0 | 0.381 (2) | 0.9058 |  |
| C | 2 | 0.0 | 58.0 | 0.0 | 0.0 (2) | 0.0 | 2.7699 (2) | 0.6292 |  |
| D | 2 | 0.0 | 90.0 | 6.0 | 0.0 (2) | 0.0 | 1.9343 (2) | 0.7576 | question_explore×2 |
| D_shuf | 2 | 0.0 | 90.0 | 6.0 | 0.0 (2) | 0.0 | 2.3963 (2) | 0.8511 | question_explore×2 |

Conditions: **A** = text history (archive) + current message; no string prefix; **C** = current message only; no history/state/prefix/behaviour; **D** = string context: fast 6 + slow 6 + behaviour 4 slots + behaviour hint/gain; no history text; **D_shuf** = D with fast+slow state from another dialogue (cyclic offset); **D_no_behavior** = fast+slow prefix only; behaviour head off; **D_fast_only** = fast prefix only; no slow/behaviour; **D_slow_only** = slow prefix only; no fast/behaviour; **D_behavior_only** = behaviour hint/gain + behaviour slots only; no fast/slow prefix

Reminder: mock replies are placeholders (recall/NLL not meaningful); small real-Qwen smoke n is not a conclusion.
