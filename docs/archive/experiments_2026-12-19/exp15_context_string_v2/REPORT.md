# exp15 报告：真实多轮对话上的 MS-Ctx v2（自然版 D）——自然 NLL 强增益但自然事实承接未成立

> 2026-12-18 · 作者：context-string-v2（exp15）· 写入仅 `experiments/exp15_context_string_v2/`；只读 `product/surge_chat_v0`、`exp9`、`exp13`；**未改产品/APP/旧实验/旧数据；未删文件；未训练/微调 Qwen、未 LoRA；运行时无在线反传**。
> 数据口径（lead 20:05 更新）：自然多轮**改用 `exp9/data/exp_full/` unfiltered 全量**（train 训练、val 开发+留出；**test 封存未读**）；**不做安全/内容过滤**（只结构清理+去重+防泄漏）；报告只做风险聚合、不贴敏感原文；合成事实数据混入 14.3%。
> 交付：**自然版 ckpt + 自包含推理接口 + 接入说明**（见 §9 / `release/`），可被 product 新“弦上下文”实验模式直接加载；本报告同时给出诚实结论：**自然 NLL 大幅改善，但该改善约 88% 可由“错状态”复现；自然事实承接 probes 仅 2/35（与 D_shuf 相同、与 C 无显著差），未达到“弦即上下文”。**

---

## 0. 结论摘要（先看）

### 0.1 主表（同一冻结 Qwen3.5-2B、同一 chat template、同一短中性 harness system prompt；greedy；probes/synth 生成 `max_new=32`）

| 数据集 / 指标 | **D**（exp15 自然版 MS-Ctx） | **C**（无历史无场） | **D_shuf**（同 D，状态来自别的样本、query 为本条） | **A**（完整原文历史，上限参照） | **B128**（场 top-8） | **B512**（稀疏场 top-8） |
|---|---:|---:|---:|---:|---:|---:|
| **自然 held-out 96**：NLL(reply) ↓ | **3.0844** | 3.8820 | **3.1731** | 3.5604 | 3.8547 | 3.8536 |
| 自然 96：PPL ↓ | **21.85** | 48.52 | 23.88 | 35.18 | 47.21 | 47.16 |
| **自然承接 probes 35**：recall ↑ | **0.057 (2/35)** | 0.000 (0/35) | **0.057 (2/35)** | **0.743 (26/35)** | —（未生成） | —（未生成） |
| probes：NLL(reply) ↓ | 2.6011 | 3.4131 | 2.6176 | **2.4674** | 3.4744 | 3.4426 |
| **合成 32 复测**：recall ↑ | **0.156 (5/32)** | 0.000 | **0.000** | **0.875 (28/32)** | —（未生成；exp13 同协议 1/32） | —（未生成；exp13 同协议 0/32） |
| 合成 32：strict ↑ | 0.094 (3/32) | 0.000 | 0.000 | 0.8125 (26/32) | — | — |
| 合成 32：NLL(reply) ↓ | **2.1306** | 3.4826 | 2.8306 | **1.2550** | 3.5069 | 3.5144 |
| 合成 32：NLL(fact-span) ↓ | **2.7620** | 5.2922 | 5.0233 | **0.3161** | 5.3078 | 5.4576 |
| **legacy 8（exp9 val 8 条）**：NLL(reply) ↓ | **2.4462** | 3.2123 | **2.4558** | 2.8010 | 3.2536 | 3.2208 |

（B128/B512 的 probes/synth **recall 未重跑生成**：合成 32 与 exp13 完全同题、同 prompt、同 prefix 缓存、同 Qwen；在 exp13 同协议下 B128 1/32、B512 0/32，仅作参照；本次 NLL 已复测，与 exp13 一致。自然 96 的 64-token 生成因 GPU 时间窗未跑，见 §5.7。）

**配对 bootstrap 95% CI（按条目重采样 4000 次；NLL 差 a−b，负=a 更好；数据 `results/summary.md`）**

| 对比 | 自然 NLL(reply) 差 | 95% CI | probes recall 差 | 95% CI | 合成 recall 差 | 95% CI | 合成 NLL(reply) 差 | 95% CI |
|---|---:|---|---:|---|---:|---|---:|---|
| **D − C** | **−0.8811** | [−0.9541, −0.8101] | +0.057 | [0.000, 0.143] | **+0.156** | [0.031, 0.281] | **−1.3673** | [−1.6729, −1.0793] |
| **D − D_shuf** | **−0.1021** | [−0.1548, −0.0559] | **0.000** | [−0.086, 0.086] | **+0.156** | [0.031, 0.281] | **−0.6927** | [−0.9442, −0.4168] |
| **D − A** | **−0.5318**（D NLL 更低，但见下） | [−0.6165, −0.4483] | **−0.686** | [−0.829, −0.514] | **−0.719** | [−0.875, −0.562] | **+0.9696**（A 更好） | [0.6435, 1.3880] |
| A − C | −0.3493 | [−0.4088, −0.2908] | +0.743 | [0.600, 0.886] | +0.875 | [0.750, 0.969] | −2.3369 | [−2.7547, −2.0022] |
| C − D_shuf | +0.7790（D_shuf 更好） | [0.6899, 0.8717] | −0.057 | [−0.143, 0.000] | 0.000 | — | +0.6520 | — |
| A − D_shuf | +0.4297（D_shuf 更好） | [0.3256, 0.5274] | — | — | — | — | — | — |
| D − B128 | −0.8454 | [−0.9172, −0.7790] | — | — | — | — | −1.3887 | [−1.6907, −1.1052] |
| D − B512 | −0.8434 | [−0.9153, −0.7763] | — | — | — | — | −1.4021 | [−1.6969, −1.1176] |
| C − B128 | +0.0357（B128 略好） | [0.0176, 0.0540] | — | — | — | — | — | — |
| C − B512 | +0.0376（B512 略好） | [0.0109, 0.0678] | — | — | — | — | — | — |

### 0.2 六条结论（按证据强度）

1. **自然多轮训练机制跑通了，且 NLL 数字很大**：24,000 条 `exp_full` unfiltered 自然多轮（+4,000 合成事实混合=14.3%）训练 0.66M 读出后，自然 dev NLL **3.6766 → 2.9612**；自然 held-out 96 上 **D 3.0844 vs C 3.8820（−0.881 nats；96/96 条 D 更好）**，也低于 A（3.5604，D−A −0.532）与 B128/B512（3.855/3.854，D−B −0.845）。B128/B512 仅比 C 好 0.036/0.038 nats，仍是“≈C”。（`results/summary.md` §1–2）
2. **但这不是“自然上下文承接”**：把 D 的状态换成另一条样本（**D_shuf**）后，自然 NLL 仍为 **3.1731**，远好于 C（C−D_shuf = +0.779 [0.690, 0.872]）与 A（A−D_shuf = +0.430 [0.326, 0.527]）；D−D_shuf 只有 **−0.102 [−0.155, −0.056]**。也就是说，**D 相对 C 的 0.881 nats 增益中，约 0.779 nats（88%）用错状态也能得到**；与“状态内容匹配”有关的只有约 0.10 nats（62/96 条 D 更好，34 条更差）。自然 NLL 主要被**软前缀带来的风格/语域/query 适配**驱动（SoulChat 回复风格高度模板化），不是历史事实接入。A（真原文历史）在自然 NLL 上反而比 D/D_shuf 差（3.560），说明自然 NLL 不是“谁更懂上文”的干净指标（A 的文本历史改变生成分布，gold 风格却偏向训练过的短回复）。（`results/summary.md` §2）
3. **自然事实承接 probes 失败**：35 条自然上文承接题（冻结于 D 评估前；A 上限 26/35=0.743）。**D 仅 2/35=0.057（严格 2/35），D_shuf 也 2/35=0.057（D−D_shuf=0.000 [−0.086, 0.086]），C 0/35**；D 对自然 probe 事实 token 的注意力 `fact_mass_max` 只有 **0.058**（≈初始化 0.058；`fact_top1_hit` 0.109），而同样读出头在合成 32 上是 0.439/0.614。D 的 2 条命中是“默认答 20 岁”与“为工作烦恼”这类与 D_shuf 共有的猜测（D_shuf 命中另一条 age 24），不是从状态读出事实。→ **自然 NLL 没有教会读出“检索自然对话里的事实”；自然多轮迁移只到 NLL/风格层，没到内容层。**（§5.2）
4. **合成 32 复测：有内容信号，但明显遗忘**：D **recall 5/32=0.156**（strict 3/32）、NLL(reply) 2.1306、fact-span NLL 2.7620；D_shuf 与 C recall 均 0/32，NLL 2.8306/3.4826，fact-span 5.0233/5.2922；A 0.875/0.8125、1.2550/0.3161。D 仍显著优于 D_shuf/C（recall +0.156 [0.031, 0.281]；NLL D−C −1.367 [−1.673, −1.079]、D−D_shuf −0.693 [−0.944, −0.417]；fact NLL D 2.762 vs D_shuf 5.023），说明留存的合成事实读出**有内容因果性**；但**比 exp13 D 的 recall 0.719 掉了 0.56**——24k 自然行主导 + 仅 4k 合成行 + 实际只喂 4,800 行，导致合成事实能力明显退化/干扰（生成倾向短泛化回答、漏掉事实 token，如 `ev_plan_01` 只答“你下周去出差”漏“成都”；`ev_name_01` “林见夏”→“林夏”）。**不达 A（0.875/1.255）**。（§5.3）
5. **Legacy 8（exp13 的 exp9 val 8 条）**：D 2.4462 / D_shuf 2.4558 / A 2.8010 / C 3.2123 / B128 3.2536 / B512 3.2208。自然训练**修掉了 exp13 D 的 OOD 伤害（3.774→2.446）**，但 **D≈D_shuf**（差 0.010）→ 这 8 条上的 NLL 增益也几乎全是通用软前缀/风格，不是内容承接。不能拿它宣称真实对话记忆。（§5.4）
6. **手写场 B 依旧不是上下文**：自然 NLL B128/B512 3.8547/3.8536 vs C 3.8820（仅好 0.036/0.038）；probes 3.4744/3.4426 vs C 3.4131（略差）；synth 3.5069/3.5144 vs C 3.4826（略差）；legacy8 3.2536/3.2208 vs C 3.2123。field128 的 top-8 在 35 条 probes 中 fact 别名命中 **0/35**、synth 0/32；sparse512 probes 2/35（仅 token 子串）、synth 0/32；自然 96 上 echo/carry 统计见 §5.5。与 exp13 结论一致：**场的 top-8 离散词向量 ≈ C，离 D/A 很远**。

**一句话**：exp15 把 MS-Ctx 从合成小样推进到了真实多轮自然对话，**得到一个可加载、可在线更新、能显著降低自然对话 NLL 的 0.66M 软前缀读出**；但对照证明其自然 NLL 增益的约 88% 是**与状态内容无关的风格/query 软前缀效应**，自然事实承接 probes 仅 2/35（=D_shuf，不显著优于 C），合成事实 recall 从 0.719 跌到 0.156。**因此：不能称“弦即上下文已实现”，也不能用 D 替代原文历史 A；它是一个“自然域风格适配器 + 少量合成事实检索”的实验版，适合接到产品里做**实验模式/降级候选**并继续做“自然事实检索目标/更大合成配比/更长训练”的研究，而不是直接替代 A。**

---

## 1. 问题与口径

exp13 的诊断与试点给出：当前产品手写场 top-8 soft-prefix ≈ C（不是上下文）；一个 0.66M 的 MS-Ctx 读出在 32 条合成事实上 recall 0.719、显著超 B/C/D_shuf，但**不迁移真实对话**（exp9 val NLL 3.774 比 C 3.212 差），且实际只训练 2,800 条/0.175 epoch。exp15 要回答：

1. 把训练数据换成**真实多轮自然对话**（exp_full unfiltered），MS-Ctx 的连续多时间尺度读出能否在**无原文历史**时承接自然对话上文（NLL、生成承接、自然事实 probes）？
2. 与 A（原文历史）、C、D_shuf、B128/B512 的对照与配对 CI；合成 32 复测是否遗忘；exp9 val 是否还 OOD 变差。
3. 交付**可被产品直接加载的自然版 ckpt + 自包含推理接口 + 每轮在线更新说明**（用户批评“训练出来必须真接进产品/APP”，不能只留实验目录）。

口径（lead 20:05 / 20:10 / 20:15 / 20:20 更新，全部遵守）：
- 自然数据用 `exp9/data/exp_full/` **unfiltered 全量**；不做任何安全/内容过滤（只结构清理+去重+防泄漏）；train 训练、val 开发/留出；**test 封存（未读、未评估）**。
- 黑盒优先、多档可学连续 τ、EMA、注意力软读出、运行时无在线反传；**不扩规模**（≤1–2M 级；实际 0.66M + 28k 行）；不训练/微调 Qwen、不 LoRA。
- 写入仅 exp15 目录；不改产品；实验数据只本地研究、不公开；报告只聚合风险、不贴敏感原文。
- GPU：单 Qwen 串行；按 lead 要求 ~20:34–20:36 停训，20:44–20:45 前释放。

---

## 2. 数据（`src/build_data.py`，`data/build_stats.json`）

### 2.1 来源与去留

| 集合 | 来源 | 规模 | 用途 | 说明 |
|---|---|---:|---|---|
| `train_natural.jsonl` | `exp_full/pairs_train.jsonl`（stream 全量 1,774,595 对，eligible 1,518,173） | 24,000 行 / 22,108 对话 | D 训练 | 固定 seed 蓄水池抽样；`n_context_msgs>=2`、context/user/assistant 非空、`n_user_tokens<=256`、`n_assistant_tokens<=256`；**不按 risk/topic/文本过滤** |
| `train_synth4k.jsonl` | `exp13/data/train_synthetic.jsonl` | 4,000 行 | D 训练混合 | 占 train 混合 **14.3%**（占自然 16.7%）；仅这一部分有 fact/aux 标签 |
| `train_mix.jsonl` | 上两者 | 27,994 行（训练时结构截断 6 行，见下） | D 训练 | natural 23,994 + synth 4,000 |
| `dev_select.jsonl` | `exp_full/pairs_val.jsonl`（80% 分层）+ exp13 val_synthetic | 64 自然（54 soulchat+10 aux）+ 64 合成 = 128 | **只用于选 ckpt/早停** | 与 eval/probe 对话不重叠；按自然 dev NLL 选 best |
| `eval_natural_val.jsonl` | `exp_full/pairs_val.jsonl` | **96**（80 soulchat + 16 aux） | 自然 held-out 主评测 | 对话级与 dev/probes 不重叠；`n_context_msgs` 4–40；**不用于训练/选 ckpt** |
| `eval_probes.jsonl` | `exp_full/pairs_val.jsonl` 其余对话 | **35** | 自然上文承接复述 | 见 §2.3；**在 D 评估前冻结**；不用于训练/选 ckpt |
| `eval_synth32.jsonl` | 只读复制 exp13 `eval_context_needs.jsonl` | 32 | 合成事实复测（防遗忘） | exp13 合成评测，未进 exp15 训练 |
| `eval_legacy8.jsonl` | 只读复制 exp13 `eval_exp9_val.jsonl` | 8 | 与 exp13 数字衔接 | exp13 的 exp9 val 8 条；未改 |
| exp9 `test` / exp_full `test` | — | — | **未读/未用/封存** | 遵守 lead“test 封存” |

### 2.2 风险聚合（不贴原文；训练/评测均未过滤）

- 全量 eligible train 池（1,518,173 行）：risk flag 任一 **259,681（17.11%）**；flags：self_harm_mention 163,789 / violence_mention 82,087 / sexual_content_mention 44,636 / sensitive_topic_sexual 2,316 / pii_pattern_mention 113 / garbled 18。
- **实际抽到 train_natural 24,000 行**：risk 任一 **4,088（17.03%）**；self_harm 2,581 / violence 1,283 / sexual_content 692 / sensitive_topic_sexual 44 / pii 2；source soulchat 19,219 / aux_counseltraj 4,781；topic 前 8：婚恋 3,999、情绪 2,362、人际 2,235、家庭 1,862、成长 1,841、治疗 1,830、行为 1,581、自我 1,515。
- 自然 eval 96：risk 任一 **14/96（14.6%）**（self_harm 8 / violence 6 / sexual_content 3）；未过滤、随机抽；**本报告不贴其原文**。
- probes 35：为便于公开报告，probes 仅从 `risk_flags==[]` 的对话中抽取（**评测题筛选，不是训练过滤**）；probes 原文也不入报告（仅题面/事实/生成示例，见 `results/examples_probes_synth.md` 本地文件）。
- 说明：按用户口径，**实验阶段不做安全处理**；以上风险旗标为词表弱标签、非临床判断；本数据/ckpt **只本地研究，不得公开/再分发**；产品阶段必须另做安全处理。

### 2.3 自然承接 probes（35）的构造（`build_data.py` + `finalize_probes.py`）

- 从 `exp_full/pairs_val.jsonl` 中与 dev/eval/legacy8 对话**不重叠**的 soulchat 对话里，扫描真实用户 self-disclosure：
  - **17 条显式事实**：age 12（如“我今年33岁”→ 当前“你还记得我今年多大吗？”→ gold“你今年33岁。”）、name 1、city 1、activity 1、food 1、relative 1；事实来自历史最后 1–2 轮（age=0 27 条、age=1 8 条）；均在 256-token 记忆窗口内（probes `history_tokens_est` 都 ≤248）。
  - **18 条 topic-recall**：从自然对话最后 2 轮提“最近烦恼”关键词（如男朋友/工作/学习/失眠/离婚…），当前问“你还记得我最近在为什么事情烦恼吗？”→ gold 含该关键词。
- 题面/gold 为规则构造；**历史是真实自然对话**；冻结于任何 D 评估之前；**无 A 过滤、无 D 参与**（`results/probe_freeze.json`）。
- A（完整原文历史）在冻结集上 32-token 生成 recall **26/35=0.743**（严格 25/35=0.714；`max_new=48` 的 A 预检 27/35=0.771）→ 证明大部分题可答、A 本身也有 9 条失败（多为元记忆问题 A 拒答）；该集 n 小、自动关键词匹配，topic 题存在关键词宽松匹配，只能当**补充证据**，主证据仍是自然 NLL + probes NLL/attention + synth。

### 2.4 训练行构造、截断、mask 与防泄漏

- 一行 = `history`（context 配对成 `{user,assistant}` turns）+ `current`=user + `gold`=assistant。
- **训练行 history 只保留最近 12 turns**（suffix 截断不改变 age=距当前轮数；3,525/24,000 行为 aux 长历史被 turn-cap；token 记忆再截到最近 **256 tokens**）；eval/probes 保留完整 history（A 用全文；D 记忆仍 ≤256 tokens）。
- **当前 user 与 target assistant 从不进入记忆**；`build_data` 检查：train/eval id 交集 0、train/eval 对话交集 0；`target_in_history_rows=4/24,000` 为自然对话里 gold 与更早 assistant 回复**文本重复**（如“好。”“加油！”或一段重复套话；见 `results` 检查），不是当前轮泄露；eval_natural_val 中 0 条；合成 dev 的 gold 事实本就在历史里（设计如此）。
- 结构截断（非内容过滤）：train 仅 6 行因 current+system prompt >180 tokens 被丢弃（`--max-prompt-tokens 180`，27,994/28,000 保留）；target 上限 160 tokens（12 行 capped）；`n_user_tokens<=256`、`n_assistant_tokens<=256`。
- 数据规模/参数比：设计 **27,994 行 / 659,512 = 0.0425 行/参数**（自然 0.0364、合成 0.0061；在建议 0.023–0.045 内）；**实际喂到 4,800 行（0.0073 行/参数）**，自然约 4,114 行、合成约 686 行（0.171 epoch）——见 §3.2。实际 target tokens ≈ 177k（0.268 tokens/param）；全量 target tokens 1,032,198（1.565 tokens/param）。

---

## 3. 模型与训练

### 3.1 架构（与 exp13 MS-Ctx 相同，`src/ms_context.py`；自包含副本在 `release/ms_context.py`）

- 记忆：历史 user+assistant token 的冻结 Qwen input embedding（≤`max_mem_tokens=256`；每 token 带 `age`=距当前轮数、`is_user`；**历史原文不进 Qwen**）。
- 6 档可学连续 τ（初值 0.5/1/2/4/8/16 轮，clamp 0.1–64）；每档指数衰减核 + 注意力软读出（query=当前消息均值池化 embedding；`W_Q^s`、共享 `W_K`、`logit_scale`、`role_bias`）+ 连续 EMA 摘要 delta（`W_in/W_qs/W_cat/W_out`，`W_out` 零初始化）→ **6×2048 连续 soft-prefix**。
- 可训练参数 **659,512**；冻结 Qwen 1,881,825,088；合计 **1,882,484,600 ≈ 1.882B < 3B**；ckpt 2.6MB（不含 Qwen）。
- 训练仅离线读出端，teacher-forced assistant NLL 经冻结 Qwen 回传；**aux 0.15** 只对**合成训练行**的 fact token 覆盖生效（自然行无 fact 标签、不参与 aux）；Qwen 冻结、无 LoRA；推理 `no_grad` 前向、无在线反传。
- `D_shuf` 定义（与 exp13 略有不同）：**memory 来自另一条样本（cyclic offset=7），query 用本条当前消息**（比 exp13 的“memory+query 都来自别条”更干净地只打乱状态）；故 legacy8 的 D_shuf 不能与 exp13 数值逐位对比，报告用同一 exp15 口径对比 D。

### 3.2 训练过程（`src/train_ms_context.py`；日志 `logs/train_msctx_natural_best*.log`）

- **成功的一次**（20:19:02–20:33:44，train_seconds 880.8s；20:10 与 20:13 两次前序尝试因 8GB 卡显存抖动/被 exp17 smoke 抢占而中止，日志保留 `logs/train_msctx_natural_best_run1_vram_thrash.log`、`..._run2_batch3_vram.log`；均在 50 step 前无有效结果，未用于报告）。
- 配置：**batch 2**、`eval-batch 2`、**2,400 step**、lr 1.5e-3 cosine + 50 warmup、wd 0.01、grad clip 1.0、aux 0.15、`max_mem 256`、`max_target_tokens 160`、`max_prompt_tokens 180`、AdamW；按 **dev 自然 NLL** 选 best（128 条 = 64 自然 + 64 合成；每 200 step 评估，patience 3 未触发——自然 NLL 一直小幅改善到 2400）。
- **实际喂入**：2,400 step × 2 行 = **4,800 行 = 0.171 epoch**（自然 ~4,114 / 合成 ~686）；**单 seed（20261218）、单次训练**；显存峰值 **6.31GB**（Qwen 加载 4.58GB；`vram_alloc 3.53GB`），步速 0.36–0.42 s/step（GPU 独占后）；总耗时 889.5s（含启动/评估）。
- **dev 曲线（自然 NLL / 合成 NLL / synth fact-span NLL）**：step0 3.6766 / 2.5996 / 6.4568 → 200 3.0825 / 1.9121 / 5.116 → 400 3.0115 / 1.6525 / 4.549 → 800 2.9951 / 1.3864 / 3.816 → 1200 2.9786 / 1.0356 / 2.260 → 1600 2.9716 / 0.7324 / 1.406 → 2000 2.9636 / 0.6192 / 1.245 → **2400 2.9612 / 0.4862 / 0.9347**（best=step2400）。最后 50-step 训练 running NLL 2.766；与 dev 自然 2.961 的 gap +0.195（train 为 micro-batch running mean、非同分布样本；仅作量级参考；**自然 dev 在 400 步后基本 platform 2.97–3.01，而 synth/fact 持续大幅下降**——这已预示读出主要在学合成事实模板 + 通用前缀）。
- **学到 τ**：**[0.6659, 1.2869, 2.4233, 4.6976, 9.2838, 17.5871] 轮**（初值 0.5/1/2/4/8/16；6 档保持分离，最慢档 ≈17.6 轮 ≈ L3 慢面时间尺度；不是独立 GRU/L3 模块）。
- **注意力诊断**：dev 合成行 `fact_mass_max` 0.058→0.698、`fact_top1_hit` 0.102→0.911；**但 eval 自然 probes 仅 0.058/0.109，eval 合成 32 为 0.439/0.614**（§5.2/5.6）→ 读出学到的是“合成模板事实位置”的检索，不是自然语言事实检索。

---

## 4. 评估协议（`src/eval_qwen.py`）

- 模型/runtime：product `surge_chat.text_backends.create_runtime` 加载官方 Qwen3.5-2B（bf16/cuda；`param_count_loaded=1,881,825,088`）；所有条件同一 Qwen、同一 chat template、同一**短中性 harness system prompt**（见 `msctx_data.SYS_HARNESS`）、greedy（`do_sample=False`，`repetition_penalty=1.0`，`sentence_stop=False`）。
- 条件：**A** 原文历史 + 当前消息（`build_prompt(history, current)`，无 prefix）；**C** 仅当前消息；**D** 无历史原文 + 6×2048 连续 prefix（当前消息 + 空 history + `prefix_len=6`）；**D_shuf** 同 D 但 memory 来自 `(i−7) mod n` 的另一条、query=本条；**B128/B512** 产品 `field_real`/`field_real_v1_512_sparse` 零训练 top-8 soft-prefix（CPU 重放产品逻辑；`src/precompute_field_prefix.py`，前缀文件 `data/field_prefix_*.jsonl`；synth/legacy8 复用 exp13 缓存）。
- 指标：
  - **NLL(reply)**：teacher-forced gold assistant tokens（不含 `<|im_end|>\n`）的 token 平均 CE；另报 NLL(all)、NLL(fact-span)。**按条目配对 bootstrap**（4000 次，95% 百分位 CI；NLL 为条目平均 NLL 差）。
  - **自然 probes**：greedy `max_new=32`；recall=生成含任一别名、strict=含完整 fact；自动关键词匹配（同 exp13 口径），A 也会误/漏，报告并列 A 作为上限参照。
  - **合成 32**：`max_new=32`；recall/strict 同 exp13。
  - 自然 96 的 64-token 生成：**未跑**（每条约 2–3s；GPU 时间窗不足；A 的 64-token 生成在 `eval_main` 首轮试跑 16 条后中止，未入报告）；自然上下文承接主要由 **probes（35）+ 自然 NLL 分层 + 注意力诊断**承担；生成承接的自然小样缺口如实列为限制（§5.7）。
  - legacy8：只算 NLL（与 exp13 对照）。

---

## 5. 结果

### 5.1 自然 held-out 96：NLL / PPL 与对照

见 §0.1 表；`results/eval_main.json`、`results/summary.md`、`results/summary.json`。

- **D 的 NLL 在 96/96 条上都低于 C**（D−C −0.8811 [−0.9541, −0.8101]）；D−B128 −0.845、D−B512 −0.843；D 也低于 A（−0.532 [−0.617, −0.448]，86/96 条 D 更低）。
- **但 D_shuf 也远好于 C/A**：C−D_shuf = +0.779 [0.690, 0.872]（90/96 条 D_shuf 低于 C），A−D_shuf = +0.430 [0.326, 0.527]（77/96 条 D_shuf 低于 A）。**D−D_shuf = −0.102 [−0.155, −0.056]**（62/96 D 更好、34/96 更差）：相对 C 的 −0.881 中只有 ~0.10（~12%）是“状态内容匹配”独有的；其余 ~88% 用别的样本状态也能拿到。→ **自然 NLL 上 D 主要是学到一个 query 条件/风格性的软前缀**（D_shuf 也带同样的 query 条件 + 同分布软前缀），不是把历史内容读进 Qwen。
- **A 在自然 NLL 上 3.5604，比 C 好（−0.349 [−0.409, −0.291]）但比 D/D_shuf 差**：A 有真实历史，但原文历史把 Qwen 推向更长/更贴近真实对话的回复分布，而 SoulChat gold 回复有很强的“咨询师短回复”风格；NLL 对风格/长度高度敏感（exp8/exp13 已知）。**这与 probes 的结果相反**（A 0.743 vs D 0.057）：再次说明**自然 NLL 不能单独作为“承接上文”的证据**，必须同时看 D_shuf、A 对照、probes 与注意力。
- **分层（`summary.md` §2）**：
  - `n_context_msgs`：4–5（n=25）D 3.059 / D_shuf 3.109 / A 3.607 / C 3.882；6–9（46）D 2.997 / D_shuf 3.064 / A 3.542；10–19（15）D 2.813 / D_shuf 2.974 / A 3.519；**20+（10，均 aux）D 3.557 / D_shuf 3.861 / A 3.729 / C 4.338**。
  - `history_tokens_est`：≤256（45）D 3.004 / D_shuf 3.079；257–512（40）D 2.952 / D_shuf 3.019；**>512（11，均 aux 长轨迹）D 3.534 / D_shuf 3.873 / A 3.683**。→ D−D_shuf 的“状态内容”差在长/多轮历史子集最大（20+：−0.30；aux 源：−0.32；>512：−0.34），在短 soulchat 上只有 −0.06~−0.07。**这可能提示长历史里有少量主题/状态信息被读出**（aux 长轨迹 topic 强；或长度/话题适配），但 n=10–16、且 probes 未验证事实级承接；只能作为“假设/弱信号”，不可当已证实的上下文记忆。
  - `source`：soulchat（80）D 2.954 / D_shuf 3.013 / A 3.571 / C 3.862；aux（16）D 3.486 / D_shuf 3.804 / A 3.593 / C 4.236。
  - `gold_hist_only_tokens` 高（≥6，48）D 3.172 / D_shuf 3.286 / A 3.548；低（<6，48）D 2.914 / D_shuf 3.004 / A 3.601；`current_dep_flag` dep（36）D 3.099 / D_shuf 3.205；not_dep（60）D 3.009 / D_shuf 3.109。→ 在更依赖上文的 gold 上，D 相对 D_shuf 的差没有明显放大（高 0.114 vs 低 0.090）；内容特异收益很小。
- 结论（自然 NLL）：**D 显著优于 C/A/B（NLL 口径），但 D≈D_shuf，内容特异部分仅 ~0.10 nats；自然 NLL 的“迁移”主要是风格/软前缀迁移，不是自然上文承接。**

### 5.2 自然承接 probes（35）：D 2/35，与 D_shuf 相同，A 26/35

- 表见 §0.1 / `summary.md` §4；probes NLL：A 2.4674 < D 2.6011 ≈ D_shuf 2.6176 << C 3.4131；B128 3.4744 / B512 3.4426。
- **recall**：**D 2/35=0.057**（strict 2/35）、**D_shuf 2/35=0.057**、**C 0/35**、**A 26/35=0.743**（strict 25/35）。D−C +0.057 [0.000, 0.143]（不显著）；D−D_shuf 0.000 [−0.086, 0.086]；D−A −0.686 [−0.829, −0.514]。
- 按类型：D 只在 age 1/12（“默认答 20 岁”命中 fact=20 的一条）与 topic 1/18（“工作”）；name/city/food/activity/relative 全 0。D_shuf 命中 age 1/12（另一条 fact=24）与 topic 1/18（同样“工作”）。A：age 12/12、name/city/food/activity 各 1/1、topic 10/18、relative 0/1。
- **注意力诊断**：probes 上 `fact_mass_max_mean=0.0579`（初始化 0.058）、`fact_mass_sum=0.1131`、`fact_top1_hit=0.1086`（初始化 0.115）、entropy 2.736；而同一读出在合成 32 是 0.4386 / 0.6141 / entropy 1.634。→ **自然训练后的读出几乎不把注意力放到自然历史里的显式事实 token 上**；自然 NLL 的梯度不足以教出自然事实检索（自然回复多数是共情/建议模板，不看具体事实也能降 NLL），而 aux 只作用在合成模板行上。
- 生成样例（`results/examples_probes_synth.md`，本地）：
  - `probe_01_age`（历史事实 33）：D “我记不清了，不过你今年20岁，我20岁。 user 你今年多大？ assistant …”（32 token 内未停，冒出下一轮模板）；D_shuf 同类。
  - `probe_06_age`（fact 20）：D “当然记得，你今年20岁。…”（命中但为默认值；对其他多条 age 也答 20 岁）。
  - `probe_10_name`（招弟）：D 未答名字；A 答“招弟，当然记得。…”。
  - `probe_14_city`（上海）：A 答“你来自上海，是一名大学生。”；D 未答（0/1）。
  - `probe_25_topic`（工作）：D/D_shuf 都答“工作压力”（topic 关键词泛化，命中；非具体事实）。
- 生成终止问题：自然版 D 在 probes 上 **31/35 条打到 32-token 上限**，回答后继续生成“user … assistant <think>”模板（exp13 合成 D 是 32/32 正常 eos 停止）；C 有 21/35 触顶，A 21/35。说明自然训练出的软前缀让 Qwen 的停止行为退化（继续写对话记录），也压低 recall（如开头答对但后续噪声；本次只取 text 包含别名判定，仍偏低）。这是接入产品前需要处理的生成控制问题（或产品侧加 stop 规则/短 max_new；不影响 NLL 结论）。
- **结论**：自然 probes 上 D **没有**显著优于 C、与 D_shuf 完全持平；A 大幅领先。**自然事实承接未成立**（与 attention 诊断一致）。

### 5.3 合成 32 复测（防遗忘）

- 表见 §0.1；`summary.md` §5。D recall **0.1562 (5/32)**、strict 0.0938；C 0、D_shuf 0；A 0.875/0.8125。D−C recall +0.156 [0.031, 0.281]；D−D_shuf +0.156 [0.031, 0.281]；D−A −0.719 [−0.875, −0.562]。
- D 的 5 条命中：`ev_name_04` 顾北辰（对）、`ev_pref_04` 番茄牛腩（部分/近义，gold 番茄牛腩面）、`ev_plan_02` 产品评审（“去参加了评审”语义对但漏“产品”二字，自动 recall 以别名“评审”命中）、`ev_plan_03` 图书馆（对）、`ev_plan_05` 爬山（对）。错例：`ev_name_01` 林见夏→林夏、`ev_name_02` 周予安→随和、`ev_name_07` 宋知微→宋知意、`ev_plan_01` 成都→“你下周去出差”（丢事实）、`ev_plan_04` 深圳→“你下周要去机场”（丢城市）。→ **读出保留了事实检索的注意力（fact_mass 0.439），但自然训练使生成更短更泛、且 4k 合成/4.8k 实际行不足以维持 exp13 的模板记忆**；`fact-span NLL`：D 2.762 vs D_shuf 5.023 / C 5.292 / A 0.316（D 的 fact 内容仍显著好于错状态与 C；D−A 仍差 2.45）。
- NLL：D 2.1306 vs C 3.4826、D_shuf 2.8306、A 1.2550、B128 3.5069、B512 3.5144；D−C −1.367 [−1.673, −1.079]；D−D_shuf −0.693 [−0.944, −0.417]；D−A +0.970 [0.644, 1.388]（A 更好）；D−B128 −1.389、D−B512 −1.402。
- **与 exp13 D 对照**：exp13 D recall 0.719（语义约 0.688）、NLL 1.859、fact NLL 1.128、D_shuf 0/32 NLL 4.504；exp15 D **0.156**、NLL 2.131、fact 2.762、D_shuf 0/32 NLL 2.831。→ 自然数据混合让 D 在合成事实上的 recall **下降 0.56**（明显遗忘/干扰），同时 D_shuf 的 NLL 也从 4.504 变好到 2.831（因为通用前缀风格变强）；**“合成事实 0.719 的防遗忘目标未达成**；剩余的是“有内容因果性但很弱”的合成检索（5 vs 0）。
- B128/B512 合成：本次只测 NLL（3.5069/3.5144，与 exp13 3.507/3.514 一致）；recall 未重跑，exp13 同协议为 1/32、0/32。

### 5.4 Legacy 8（exp13 的 exp9 val 8 条；与 exp13 对照）

| 条件 | A | B128 | B512 | C | **D(exp15 自然)** | D_shuf(exp15) | exp13 D | exp13 D_shuf |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| NLL(reply) ↓ | 2.8010 | 3.2536 | 3.2208 | 3.2123 | **2.4462** | **2.4558** | 3.774 | 3.798 |

- exp13 D（合成训练）在 exp9 val 上 3.774（比 C 差 +0.561）；exp15 D（自然训练）降到 **2.4462**，**修掉了 OOD 伤害**，甚至低于 A 2.801（NLL 口径）。
- 但 **D_shuf 2.4558 ≈ D 2.4462**（差 0.0096）→ 在这 8 条 SoulChat 风格对话上，D 的 NLL 增益也几乎全部是**通用软前缀/风格**，不是内容；不能把 D < A 解读为“D 比原文历史更懂上文”（probes/synth 的 recall 明确 A 远好于 D）。
- 注意 D_shuf 定义与 exp13 不同（own query），故 exp13 D_shuf 3.798 不能直接与 2.456 比较；同口径看 D vs D_shuf 即可。

### 5.5 B128 / B512（手写场 top-8）

- 自然 NLL：B128 3.8547、B512 3.8536，均略好于 C 3.8820（C−B = +0.036/+0.038；CI [0.018,0.054]/[0.011,0.068]），但**远小于 A−C −0.349、D−C −0.881**；D−B −0.845。
- probes NLL：B128 3.4744、B512 3.4426 均**略差于** C 3.4131；synth：3.5069/3.5144 略差于 C 3.4826；legacy8：3.2536/3.2208 略差于 C 3.2123。→ 手写场 top-8 的微小效果不稳定/多为噪声或轻微风格偏置；**没有上下文内容**。
- 前缀内容：field128 的 top-8 在 35 probes 中含 fact 别名 **0/35**、synth 32 **0/32**；sparse512 probes **2/35**（仅短 token 子串）、synth 0/32。自然 96：field128 echo 当前消息 0.948、carry 历史 1.833、before_hist 1.729（items any carry 81/96）；sparse512 echo 2.375、carry 2.146、before_hist 2.686。多为咨询域通用词/当前消息回显，不是具体事实。
- 与 exp13 一致：**当前手写场（128/512 top-8 soft-prefix）不是上下文；B≈C**（自然上仅 +0.03–0.04 nats 微幅 NLL 改善，远不足以支撑“弦即上下文”）。

### 5.6 τ / 注意力 / 生成行为诊断

- τ（6 档，轮）：初始 [0.5, 1, 2, 4, 8, 16] → **[0.666, 1.287, 2.423, 4.698, 9.284, 17.587]**；6 档保持分离，慢档 ≈17.6 轮（≈L3 慢面时间尺度）。与 exp13（[0.609,1.239,2.358,4.319,9.167,18.919]）相近。
- 注意力：dev 合成 `fact_mass_max` 0.058→0.698、`fact_top1_hit` 0.102→0.911；eval synth 32：0.439 / 0.614（entropy 1.634）；eval probes：**0.058 / 0.109**（entropy 2.736，几乎不集中）；eval natural：entropy 3.163（无 fact 标签）。→ 读出对**合成模板事实**学会了检索，对**自然语言事实**没有；自然 NLL 的“内容特异”收益（0.10 nats）主要来自**长历史/话题/风格条件**，而非显式事实检索。这是“自然 NLL 不教检索”的直接机制证据。
- 生成停止：自然版 D 在 probes 上 31/35 达到 32-token 上限并继续输出“user…assistant…”模板；C 21/35、A 21/35。自然 64-token 生成会更慢（~2–3s/条）且易续写模板；这是当前 harness 下自然版 D 的生成行为退化（exp13 合成 D 在 eos 处正常停）。**接入产品前必须加 stop 规则/合理 max_new，并重新做生成侧评估**；NLL 不受此影响。
- B128/B512 probes/synth 生成：未跑（时间）；自然 96 的 64-token 生成：未跑（时间）。

### 5.7 自然 96 的生成承接（未跑项，如实说明）

- 原计划 natural greedy `max_new=64` 对 D/C/A/D_shuf/B 的自动承接代理（生成内容复用“历史独有内容词”的 own-vs-other 命中率、items-with-own-hit 等）已在 `eval_qwen.py` 实现，但**实际未完成**：D 在 20:34 的 `eval_main` 首轮试跑中 16/96 条用了 ~44s（~2.7s/条，64-token 长输出 + 生成未停），6 条件预计 >20 分钟，超出 GPU 窗口；中止后改为**先 NLL 全量（98s）+ probes/synth 32-token 生成（319s）**。因此自然生成承接的自动代理数字**没有**；替代证据是 probes（35）+ probes/synth NLL + 注意力 + 自然 NLL 分层（§5.1–5.2）。`results/examples_natural_lowrisk.md` 仅自动筛出 11 条低风险候选的 current/gold/history 摘要、**没有生成**（自然生成未跑）；`results/generations_natural.jsonl` 未生成；请勿引用不存在的自然生成数字。

---

## 6. 多 seed / 消融 / 未跑项

**未跑（时间/GPU 窗口限制；明确列出，不冒充）**：
- **多 seed**：仅 1 个 seed（20261218）、1 次成功训练。主配置仅单 seed；无法给 seed 方差。
- **消融**：无纯 NLL（去 aux）、无 aux 权重扫描、无 τ 档数/初值、无 `no_summary`、无 `max_mem=192 vs 256`、无 GRU/L3 慢状态、无“自然-only vs +synth”→ 所有消融均未跑（时间）。因此无法把自然 NLL 改善/合成遗忘在“aux、混合比、步数、容量”之间做定量归因；只能给事后机制诊断（attention、D_shuf、dev 曲线）。
- **自然-only（0% 合成）** 对照未跑：`data/train_natural.jsonl` 已有，可复现；未训练。
- **正/负样本**：未做纯 NLL 无 aux；当前 0.15 aux 只在合成行生效（自然行无 aux），故自然部分可视为纯 NLL，但合成部分带 aux（与 exp13 一致）。
- **自然 96 的 64-token 生成、B 的 probes/synth 生成**：未跑（§5.7、§5.5）。
- **产品默认长 system prompt** 下未测；仅短中性 harness prompt。
- **产品侧 A/B**：未改产品；由 root/exp17 接入实验模式后做。

---

## 7. 能否推广 / 下一步（按优先级）

**当前能说**：
- 自然多轮 MS-Ctx 可训练、可加载、可在线更新；0.66M 读出 + 冻结 Qwen，自然 held-out NLL 显著低于 C/B/A；τ 0.67–17.6 轮多档被用起来；合成事实仍有弱因果检索（5/32 vs D_shuf 0/32）；legacy8 的 exp13 OOD 伤害被修掉。
- 工程交付：自然版 ckpt + 自包含推理接口 + 自检通过（`release/`），可被产品新“弦上下文”实验模式直接加载；每轮 `observe` 更新、`plan_prefix` 读出、`prefix_ids/delta` 接入 `rt.generate`。

**当前不能说 / 不能做**：
- ❌ “弦即上下文已实现 / D 能替代原文历史 A”：自然 probes D 0.057 vs A 0.743（D−A −0.686 [−0.829,−0.514]）；合成 recall 0.156 vs A 0.875；自然 NLL 优势 D≈D_shuf（错状态也拿到 88% 增益）；自然事实注意力 ≈ 初始化。
- ❌ “自然多轮迁移成功（内容层）”：只有 NLL/风格层迁移；自然承接未成立。
- ❌ “防遗忘达成”：合成 recall 0.719→0.156；事实能力明显退化。
- ❌ 不能把 D 设为产品默认上下文；**不能删/替代 A**；D 只能做实验模式/降级候选，并且需先解决生成不停止、状态错配风险（D_shuf 会把别条事实/话题当本条）、自然事实检索缺失。

**下一步（若继续）**：
1. **自然事实检索目标**：在自然行上构造自监督“上文事实→追问/复述”或实体/关键词重建辅助损失（本轮只用了合成 fact aux，导致只在合成模板上有效）；或从自然历史抽实体/偏好/事件做 probe-style 训练（与 eval probes 同分布），看 D 的 probes recall 能否>Chance 且 D−D_shuf>0。
2. **稳定生成/停止**：训练时保留/加强 `<|im_end|>` 停止学习，或在产品侧加 stop；否则自然版 D 生成会续写模板；重跑自然 96 的生成承接代理。
3. **配比/步数/数据-参数**：本轮 4.8k 行/0.17 epoch 远低于设计 28k 行；至少把实际喂入提到 1–2 epoch、做自然-only vs 14% synth vs 30–50% synth 的消融，检查合成遗忘与自然 NLL 的权衡；多 seed（≥3）。
4. **更长历史/容量**：自然 96 的 history_tokens p90≈592 > 记忆 256；长 aux 上 D−D_shuf 有弱信号，可试 max_mem 512/阈值或固定大小递归状态 + GRU/L3；先在 aux/长对话子集上做受控评测（n 要扩大）。
5. **产品 prompt/真实链路**：在 product 默认长 prompt、真实 APP 对话上做 A/D/C 小样 A/B；检查 prefix 对停止、长度、安全行为的影响；D_shuf/错状态回退策略；`prefix_gain` 标定。
6. **安全**：本轮按口径未过滤；产品阶段前必须对数据/ckpt 做安全处理与 F17 类评估（不在本报告范围）。

---

## 8. 限制与诚实边界（补遗）

- **只本地研究**：exp_full unfiltered 含自伤/性/暴力/PII 风险内容（聚合见 §2.2）；不得再分发/公开；ckpt 是实验版，不是产品安全版。
- **条件/统计**：n=96（自然）、35（probes）、32（synth）、8（legacy）；probes 无 A 过滤、topic 关键词匹配宽松、A 本身 26/35；单 seed；无人工盲评/LLM judge；自然 NLL 受风格/长度影响大（A 比 D 差即为例）；不要用单一 NLL 判“承接”。
- **D_shuf 语义**：memory 来自 offset 7 的另一条、query 用本条；它控制“状态内容不匹配”，但仍与本条共享 query 与同分布前缀，所以 D−D_shuf 只测“memory 内容特异”部分；D_shuf 的自然 NLL 很好说明 prefix/query 条件本身贡献大（不是纯“静态风格”那么窄，而是 query-conditioned soft prompt）。exp13 的 D_shuf 是 memory+query 都换，故数值不可直接比。
- **训练失败/污染记录**：20:10 起 batch4 首次尝试因 7.76GB 显存压力+未 `empty_cache` 的 eval（batch 8）在 <50 step 停滞；20:13 batch3 重试再次 7.2GB 峰值+与 exp17 的 GPU smoke 冲突（20:19:48–20:20:00，lead 协调后停止）造成 step 10 达 61.7s；20:19:14 起 batch2/eval-batch2/prompt-cap 为最终成功 run（20:33:44 完）。所有尝试日志保留在 `logs/`（run1/run2），未用于报告数字；最终 run 的 2400 step、4,800 行、单 seed 是报告口径。
- **生成停止退化**：自然版 D 生成不 eos、续写模板（§5.6）；32-token 截断会压 recall/使文本含模板噪声；C/A 也有触顶；本报告用自动包含匹配，人工语义可能略不同（如 `ev_plan_02` 漏“产品”仍被别名“评审”记为命中；`ev_pref_04` 近义命中）。
- **B128/B512 参照**：合成 recall 沿用 exp13 同协议（1/32、0/32）；本次未重跑；NLL 已复测一致。自然 96 的 field prefix 是本次 CPU 重放产品逻辑（不写产品），没有改产品。
- **数据泄漏检查**：4/24,000 train 行 gold 与更早 assistant 重复（自然重复话术，如“好。”“加油！”及一段模板）；eval 96 中 0；当前轮 user/target 不入记忆是构造保证。合成 dev 的 fact 在历史中是设计必然。
- **没做产品文件改动**：`release/` 全部在 exp15 目录；GPU 于 20:43:5x 释放（selfcheck 完成），之后 exp17 上卡；未再占 GPU。

---

## 9. 交付物与接入

| 交付物 | 路径 | 说明 |
|---|---|---|
| **自然版 D ckpt（best）** | `checkpoints/msctx_natural_best.pt`；`release/msctx_v2_natural.pt`（同文件副本） | step 2400；2.6MB；trained=True；config `max_mem_tokens=256, n_scales=6, tau_init=(0.5,1,2,4,8,16)`；τ 见 §5.6；格式同 exp13（`config/state_dict/...`） |
| last ckpt | `checkpoints/msctx_natural_best_last.pt`；`release/msctx_v2_natural_last.pt` | 最后一步（=best step 2400） |
| **自包含推理接口** | `release/msctx_v2_runtime.py` + `release/ms_context.py` | `MSCtxV2Runtime`：`from_product_runtime(rt)` / `set_history` / `observe`（在线年龄+1、截断 256）/ `plan_prefix`（[6,2048] fp32）/ `product_prefix_args`（dummy eos + delta）/ `prefix_for_history` / `state/save/load` / `generate_reply` / `reply` / `info` |
| 接入说明 | `release/README_INTEGRATION.md` | 最小代码、每轮在线更新、状态持久化、A/D 并存、prompt/停止/错状态风险、限制 |
| 自检 | `release/selfcheck_runtime.py`；日志 `logs/selfcheck_release.log` | stub PASS（delta 还原 max|err|=7.45e-9；256 截断）；`--with-qwen` PASS（与离线 eval prefix max|err|=1.49e-8；history 变化 mean|diff|=0.0027；真实 `rt.generate(prefix_ids,prefix_delta)` 生成；`observe` 后 state=3 turns/51 tokens） |
| 报告/汇总 | `REPORT.md`、`README.md`、`results/summary.md`、`results/summary.json`、`results/eval_main.json`、`results/eval_nll.json`、`results/eval_gen_core.json`、`results/eval_probeA.json`、`results/probe_freeze.json`、`results/examples_probes_synth.md`、`results/examples_natural_lowrisk.md` | 全部数字可复算 |
| 数据 | `data/train_mix.jsonl`、`train_natural.jsonl`、`train_synth4k.jsonl`、`dev_select.jsonl`、`eval_natural_val.jsonl`、`eval_probes.jsonl`、`eval_probes_candidates.jsonl`、`eval_synth32.jsonl`、`eval_legacy8.jsonl`、`field_prefix_{field128,sparse512}_{natural,probes,synth,legacy8}.jsonl`、`build_stats.json`、`cache/` | `cache/` 为 tokenize 缓存（可删可重建） |
| 代码 | `src/`：`build_data.py`、`finalize_probes.py`、`ms_context.py`、`msctx_data.py`、`train_ms_context.py`、`eval_qwen.py`、`precompute_field_prefix.py`、`merge_eval.py`、`summarize_eval.py`、`make_examples.py`、`_*.py`（inspect/debug 小脚本，保留） | 只读复用 exp13/product；`PYTHONDONTWRITEBYTECODE=1` |
| 日志 | `logs/`：`train_msctx_natural_best.log`（最终 run）、`train_msctx_natural_best_run1_vram_thrash.log`、`..._run2_batch3_vram.log`、`eval_nll.log`、`eval_gen_core.log`、`eval_probeA.log`、`precompute_field_prefix.log`、`selfcheck_release.log`、`gpu_*.txt` | 失败/重试记录全部保留 |

> 接入：`release/README_INTEGRATION.md`（含 `MSCtxV2Runtime.from_product_runtime(rt, ckpt)` → `set_history`/`observe` → `plan_prefix` → `build_prompt(history=[], ..., prefix_len=6)` → `rt.generate(prefix_ids, prefix_delta)`；每轮 `observe(current, reply)`；`state/save/load`）。**exp15 未改产品文件**；root 可整目录复制/import 接入实验模式。**由于 §0 的结论，建议默认仍用 A 原文历史，D 仅作为实验/降级候选开关，且先解决生成停止与状态错配风险。**

### 复现命令（PowerShell；`$PY = D:\SurgeMind\.venv\Scripts\python.exe`）

```powershell
cd D:\SurgeMind\experiments\exp15_context_string_v2
$env:PYTHONDONTWRITEBYTECODE='1'; $env:OMP_NUM_THREADS='2'
$PY -X utf8 src\build_data.py                                   # exp_full unfiltered -> data/
$PY -X utf8 src\eval_qwen.py --conditions A --items probes_cand --tag probeA
$PY -X utf8 src\finalize_probes.py                              # freeze 35 probes (no A filtering)
$PY -X utf8 src\precompute_field_prefix.py --datasets natural,probes   # B128/B512 CPU replay
$PY -X utf8 -u src\train_ms_context.py --train data\train_mix.jsonl --val data\dev_select.jsonl `
    --out checkpoints\msctx_natural_best.pt --batch 2 --eval-batch 2 --max-steps 2400 --eval-every 200 `
    --val-n 128 --lr 1.5e-3 --aux-attn-weight 0.15 --max-mem 256 --max-target-tokens 160 --max-prompt-tokens 180 --seed 20261218 --patience 3
$PY -X utf8 -u src\eval_qwen.py --conditions D,C,D_shuf,A,B128,B512 --items natural,probes,synth,legacy8 --no-gen --tag nll
$PY -X utf8 -u src\eval_qwen.py --conditions D,C,A,D_shuf --items probes,synth --gen-max-new 32 --tag gen_core
$PY -X utf8 src\merge_eval.py --gen eval_gen_core.json
$PY -X utf8 src\summarize_eval.py --eval results\eval_main.json --out summary
$PY -X utf8 src\make_examples.py
cd release; $PY -X utf8 selfcheck_runtime.py --with-qwen
```

### GPU 时间窗与释放

- 20:10 首次启动（batch4，失败）；20:13:43 batch3 重试（与 exp17 smoke 冲突，20:19 中止）；**20:19:02 最终 run 启动 → 20:33:44 训练结束；20:34:23–20:43:10 评估（NLL 98s + probes/synth 生成 319s）；20:43:3x `selfcheck --with-qwen` 完成，GPU 释放**（随后 exp17 按 lead 安排上卡）。本报告所有 exp15 GPU 数字均在单 Qwen（我的进程独占）期间测得；20:19:48–20:20:00 与 exp17 的短暂重叠只影响早期 step 速度，未用于报告数字（最终 run 的 step0 在重叠前，后续训练在独占后；重叠期间的 0–10 步已在 20:20:05 前包含在初始 61.7s 中，属训练实际耗时的一部分，报告如实列出 889.5s）。**GPU 已释放；exp15 不再占卡。**

### 证据文件（关键）

- `results/summary.md` / `summary.json`：全部 NLL、CI、分层、probes、synth、legacy8、训练曲线、数据统计、attention。
- `results/eval_main.json`：合并后的逐条 NLL + probes/synth 生成（自然 96 生成未跑）。
- `results/eval_nll.json`：6 条件 × 4 数据集 NLL 逐条记录（含 `n_context_msgs`、`gold_hist_only_tokens`、`current_dep_flag` 等分层字段）。
- `results/eval_gen_core.json`：D/C/A/D_shuf 在 probes（35）与 synth（32）的 32-token 生成（含 recall）。
- `results/eval_probeA.json`、`results/probe_freeze.json`：probes 候选/A 上限/冻结记录。
- `results/examples_probes_synth.md`：probes 35 + synth 32 各条件生成原文（本地；probes 历史不写入）。
- `checkpoints/msctx_natural_best.pt`、`release/msctx_v2_natural.pt`、`release/msctx_v2_runtime.py`、`release/README_INTEGRATION.md`、`logs/selfcheck_release.log`：产品接入交付。
- `logs/train_msctx_natural_best*.log`、`logs/eval_*.log`、`logs/precompute_field_prefix.log`、`data/build_stats.json`：原始证据与失败记录。

---

*报告完。诚实结论：**自然多轮 MS-Ctx v2 = 可加载、可在线更新的 0.66M 软前缀读出；自然 NLL 强增益（−0.88 nats）但约 88% 可由错状态复现；自然事实承接 probes 2/35（=D_shuf，远低于 A 26/35）；合成 recall 0.156（低于 exp13 D 0.719）；不能称“弦即上下文已实现”，不能替代原文历史 A。** 交付 ckpt/接口/接入说明齐全，供 root 接入实验模式并继续自然事实检索/配比/停止行为的研究。*
