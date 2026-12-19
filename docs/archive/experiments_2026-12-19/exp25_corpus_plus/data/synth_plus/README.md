# exp25 `synth_plus` — 大规模多轮事实携带合成语料（训练用）

> 生成脚本：`scripts/build_synth_plus.py`（seed=20261218，纯 CPU/模板程序化生成，不读任何既有训练行）
> 状态：**已落盘可用**（2026-12-18 21:44 +08:00）；`exp_full_plus` / `train_mix` 见 exp25 根目录 README 的当前状态。

## 文件

| 文件 | 行数 | bytes | tokens（Qwen3.5-2B tokenizer 实测） | SHA-256 |
|---|---|---|---|---|
| `train.jsonl` | 48,000 | 83,942,630 | **7,096,607**（context 6,401,794 + user 358,703 + gold 336,110） | `f274837d63202449c5181fe23331489cee0988fb1e1fb09395d374f3a4b218e6` |
| `dev.jsonl` | 1,200 | 2,103,150 | **178,814** | `de58744217acb11120712f353439270504677f18d350604bede3f10d54df9289` |
| `stats.json` | — | — | 全部统计 + SHA + 排除说明 | — |

`dev.jsonl` **仅用于监控/选 checkpoint**，不得混入训练。`train.jsonl` 是训练集，行 id 为 `splus_train_000000..047999`，dev 为 `splus_dev_...`（不相交）。

## 行 schema（`exp25_synth_plus_v1`）

与 exp15 `train_mix` 兼容：核心字段 `history:[{user,assistant}]`、`current`、`gold`；`fact`/`fact_type`/`fact_age` 可用于 fact-span 加权。

| 字段 | 含义 |
|---|---|
| `id`, `schema`, `split`, `source="synthetic_fact_plus"`, `source_dataset="exp25_synth_plus"` | 标识 |
| `fact_type` | `name` (6,188) / `pref` (7,132) / `plan` (6,685) / `entity` (6,992) / `relation` (6,293) / `negation` (6,761) / `multi_fact` (7,949) |
| `fact_kind` | 子类，如 `person_name`, `like_drink`, `plan_trip`, `pet`, `family_city`, `allergy`, `identity_bundle`, `pref_taboo`, `plan_companion`, `rel_pref`, `polarity_neg_to_pos` 等（明细见 `stats.json.by_fact_kind`） |
| `fact` | 目标事实的规范值（gold 必含该串；已断言） |
| `fact_aliases` | 规范值 + 别名/简称（如 `番茄鸡蛋面`↔`番茄面`、`青提茉莉`↔`青提茉莉茶`） |
| `fact_polarity` / `expected_polarity` | 当前有效极性：`positive` / `negative` / `neutral`。否定类事实（忌口/过敏/不喝/不做）为 `negative`；极性翻转后按**当前**极性记 |
| `fact_age` | 1..16（当前有效事实陈述所在 turn 之后经过的 history 轮数）；分布见下 |
| `fact_turn` | 当前有效事实在 `history` 中的 turn 下标（0 起） |
| `n_history_turns` / `history` | history 长度 2..19，均值 9.16；每项 `{user, assistant}` 为自然多轮闲聊/确认（含少量 2 轮连贯小对话） |
| `current`, `gold` | 当前用户问法（直接/改写/间接）与目标回复（含事实） |
| `question_style` | `direct` 14,365 / `paraphrase` 22,408 / `indirect` 11,227 |
| `conflict_type` | `none` 33,020 / `new_value` 10,532 / `polarity_flip` 4,448 |
| `old_fact` | 冲突样本中旧事实的原始陈述（`old→new` 或极性翻转的旧值）；非冲突为 null |
| `distractor` / `distractor_statement` | 是否有相似干扰项（11,067 行，23.1%）及干扰陈述（他人名字/口味/计划/忌口等，问的是“我”） |
| `target_statement` | 当前有效事实的陈述句 |
| `multi_facts` | 仅 `multi_fact`：同一轮/同段内多个事实 `[{fact, aliases, polarity}]` |
| `risk_flags` | 全部 `[]`（合成内容为日常安全闲聊；本数据未做任何内容安全过滤，也无需过滤） |
| `n_context_tokens`, `n_user_tokens`, `n_assistant_tokens`, `n_total_tokens` | tokenizer 实测；`n_total_tokens = context+user+gold` |

## 生成设计

- **7 类事实**：name / pref（饮品、食物、爱好、忌口、讨厌活动）/ plan（出差、见客户、旅行、活动、事件）/ entity（宠物、物品、咖啡馆、项目、生日）/ relation（家人、室友、闺蜜、同事等）/ negation（忌口、过敏、不喝、不做）/ multi_fact（身份三连、口味+忌口、行程+同伴、关系+偏好干扰）。
- **长程**：`fact_age` 1..16 加权覆盖（1–4 占 40%，5–8 占 23%，9–16 占 37%；每岁都有样本，见 `stats.json.age_histogram`），history 最长 19 轮。
- **多轮自然呈现**：每行都是 user/assistant 多轮闲聊 + 事实陈述/确认 + 后续 current；不是单轮 QA。填充语 60 组 + 7 组两轮连贯小对话，内容轻、不含具体事实锚点。
- **别名/改写问法**：每类 4–8 种问法（direct/paraphrase/indirect），如“帮我点杯喝的，按我的口味来”“我{rel}叫什么来着？”；`fact_aliases` 提供简称（问句可能只用简称，gold 用全称）。
- **旧→新冲突**（10,532 行，21.9%）：先陈述旧值（改名/改口味/行程改了/换室友/转学/换项目代号/宠物新添/生日更正/忌口变化/换工作/换饮品），后陈述新值，问“现在”或“改成什么”；gold 必须是新值。
- **极性翻转**（4,448 行，9.3%）：`爱吃→戒了/现在不喝`（positive→negative），或`以前不吃→现在喜欢`（negative→positive）；gold 必须与当前极性一致。
- **相似干扰**（11,067 行，23.1%）：插入他人（同事/室友/朋友/邻居）的相似名字、口味、计划、忌口、宠物名等；问句明确问“我/我的”，考察绑定而非“最近出现的值”。
- **防泄漏**：生成器只读取现有 eval/dev/probes 的 `current`/`fact` 字符串用于**排除**，不读任何训练行；排除 754 个问句、1,151 个 (current,gold) 对、467 个 fact 值。生成后核验见 `reports/synth_overlap_check.json`：与 28 个已有 eval/dev/probes 文件（exp13/15/19/21/23，共 2,522 行）exact current=0、exact (current,gold)=0、exact full-dialogue=0；共享 fact 值的 73,871 个候选对中 max Jaccard=0.2841、≥0.5 为 0、≥0.8 为 0。

## 训练接入

- **fast-scale / exp26**：直接作为 `history/current/gold` 数据读；`row_kind="synthetic"`；`fact`/`fact_age`/`fact_type` 可用于 fact-span 加权；`current` 与 `gold` 不进入 history（生成时已强制 current∉history user、gold∉history assistant）。
- **slow-scale**：可与 natural 混合；`fact_age` 1..16 便于做长程衰减/复习课程；`conflict_type` 可用于分桶评估。
- **不混入**：`dev.jsonl` 仅监控；本目录任何行都不得当作 `eval_synth32`/`exp21` 等旧评测的替代；旧 test 封存。

## 已知限制

- 模板化合成，句式分布比真实对话窄；填充语重复度高（每个事实类型只占 1–2 轮，其余为闲聊），主要用于学“历史→当前”读取，不替代自然语料。
- 事实值来自有限池（人名约 30×60 组合，食物/饮品/城市/事件各 18–40 个），可能与真实语料中的同名实体无关。
- 多事实/关系类问句部分只考其中一两个事实，`multi_facts` 记录全部；`fact` 为被问的目标事实。
- 极性翻转当前只覆盖 pref/negation 两类（4,448 行）；name/plan/entity/relation/multi 的冲突是 `new_value`。
- 未做语义等价/蕴含标注；召回评估按“gold 是否含 fact/alias + 极性”判断。

## 复现

```powershell
cd D:\SurgeMind\experiments\exp25_corpus_plus
..\..\.venv\Scripts\python.exe scripts\build_synth_plus.py --train-n 48000 --dev-n 1200
..\..\.venv\Scripts\python.exe scripts\verify_synth_overlap.py
```

实验数据，unfiltered 口径（本合成集内容安全，但同目录自然语料 unfiltered）；仅本地研究，不对外分发，不直接作为产品/公开语料。
