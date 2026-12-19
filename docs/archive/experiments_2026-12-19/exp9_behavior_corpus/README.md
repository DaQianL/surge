# exp9 行为语料 v0（SoulChat 主集 + CounselTrajD/SmileChat 行为弱标签辅助集）

> **状态（2026-12-18）**：数据构建、独立自检、人工可读抽样均已完成；**没有训练任何模型、没有占用 GPU、没有调用模型生成或人工盲评**。CPU/IO only，单进程；写入仅限本目录。
>
> **一句话**：给“读出头 / 条件生成 / 行为弱标签 / held-out 评测 / 未来 LoRA”准备一份**可复现、去重、对话级主题分层划分、明确许可边界**的本地语料。主集 SoulChat-only 可独立使用；辅助集只带行为弱标签，不冒充情绪真值；exp7 120 场景不并入。
>
> **只限本地研究；不得再分发 SoulChat/aux 的原始或近原文文本；不得商用/打包。** 完整来源、许可、清洗计数、偏差、禁止事项、参数量配比与扩展方法见 **[DATA_CARD.md](DATA_CARD.md)**。

---

## 0. 新增：`exp_full` 实验全量 / 不过滤内容视图（experimental-only）

> **用户新指示（2026-12-18 晚）：实验阶段不用过滤内容，尽量全一点；产品阶段再清洗。**
> 因此新增 `data/exp_full/`（与 v0 并列，**v0 全部文件原样保留、未修改**）。**`exp_full` 包含自伤/自杀、性/色情、硬暴力、性心理、PII 等敏感/危机内容；仅限本地研究，不得再分发/商用，不可直接用于产品训练；F17 危机安全训练/评测必须单独处理。产品阶段清洗继续用本 README 其余部分描述的 v0。**

| 项 | `exp_full`（实验全量版） |
|---|---|
| 来源 | SoulChat **全量 258,353 段** + CounselTrajD/SmileChat **全量 7,672 段**；不做任何内容过滤 |
| 丢弃 | 仅结构性空对话 11 + 无 user/assistant 对 67 = 78 段；精确归一化重复 142 段；全量 MinHash 近重复（J≥0.80）0 段 |
| 保留 | **265,805 段对话 / 1,839,112 对 / 118,298,711 内容 tokens**（SoulChat 258,133 段 / 1,514,992 对；aux 7,672 段 / 324,120 对） |
| split | 来源×主题分层 95/2.5/2.5 初分；共享文本/成对哈希的 val/test 连通组件中与 train 重合或跨 val-test 混合者**整组件改归 train**（不删数据）：**train 256,357 段 / 1,774,595 对；val 4,715 / 32,133；test 4,733 / 32,384** |
| 文件/大小/耗时 | 6 JSONL，**6.333 GiB**（+ 中间 clean 1.49 GiB）；构建 **552.4 s ≈ 9.2 分钟**（CPU 单进程，无 GPU，未训练模型） |
| 风险 | 含 ≥1 风险旗标对话 **33,455 段（12.59%）**：self_harm 17,363、violence 12,513、sexual 7,144、性心理 210、PII 24、garbled 8；全部保留、仅旗标 |
| exp7 | **未并入**；id 重合 0、user_message 重合 0 |
| 文档/统计/清单/自检 | **[DATA_CARD_exp_full.md](DATA_CARD_exp_full.md)** · `stats_exp_full.json` · `data/exp_full/manifest.json` · `reports/selfcheck_exp_full.json`（**45/45 通过、0 失败、0 warning**；首轮自检失败与修复记录保留在 `reports/selfcheck_exp_full_first_run.*`，详见数据卡 §11.2）· `reports/exp_full_risk_summary.md` · `reports/sample_exp_full_safe.md`（仅 6 条低风险短样本） |
| 复现 | `D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\build_exp_full.py --config configs\exp_full.json` → `scripts\validate_exp_full.py` → `scripts\make_exp_full_reports.py` |

**快速选择**：产品阶段/干净训练/评测 → 用 v0（`data/soulchat/` 等，见下文）；实验阶段全量分布/规模研究 → 用 `data/exp_full/`，并**自行按 `risk_flags`/主题/长度筛选或加权**。**不要把 exp_full 直接喂给产品模型，也不要把它当安全评测集。**

---

## 1. 先看结果：实际规模

**交付**：3 个视图 × 3 split，18 个 JSONL（+ `manifest.json`），共 **718,067,888 B ≈ 0.669 GiB**；**14,923 段对话 / 102,351 对 / 12.66M 字符 / 6.52M 内容 tokens**（mixed 去重后）。Qwen3.5-2B tokenizer 内容 token，不含 chat template。

| 视图（`data/<view>/`） | 来源 | train 对话 / 对 / tokens | val 对话 / 对 / tokens | test 对话 / 对 / tokens |
|---|---|---:|---:|---:|
| `soulchat/`（**主集，SoulChat-only**） | SoulChat 100% | 14,000 / **83,523** / 5,496,060 | 273 / **1,642** / 107,497 | 275 / **1,592** / 106,393 |
| `aux_counseltraj/`（**行为弱标签辅助集**） | CounselTrajD · SmileChat 100% | 320 / **13,333** / 688,169 | 27 / **1,115** / 57,986 | 28 / **1,146** / 59,769 |
| `mixed/`（混合视图 = 两者并集） | SoulChat + aux | 14,320 / **96,856** / 6,184,229 | 300 / **2,757** / 165,483 | 303 / **2,738** / 166,162 |

- 规模目标全部命中：SoulChat train 83.5k 对（30k–100k）；SoulChat val/test 1.64k/1.59k 对；mixed val/test 2.76k/2.74k 对；aux val/test 1.12k/1.15k 对；总大小 0.669 GiB < 1.5 GiB。
- 混合比例（mixed train）：对话 97.77% SoulChat / 2.23% aux；**pairs 86.23% / 13.77%**；tokens 88.87% / 11.13%。aux 段均 41.6 对、42 轮，**mixed 的 val/test 中 aux 占 pairs ~40%**（train 仅 13.77%）——做 mixed 评测请按 `source` 分层报告，或直接用 `soulchat/` 视图。
- 清洗/去重摘要：全量扫描 SoulChat 258,353 段 + aux 7,672 段；过滤后 229,759 + 5,142 段；池内精确重复剔除 8 段、近重复（MinHash/LSH，J≥0.80）0 段；**留出集去污染**剔除 val 40 段/361 对、test 37 段/300 对（均为 user 文本跨 split 重合）；最终所有视图跨 split 的 `dialogue_id` / 精确全文 / pair_hash（全部）/ user≥12 字 / assistant≥24 字重合 **全部为 0**。
- exp7 `scenarios_v0.jsonl`（120 条：dev 68 / test 52）**未并入**；自检确认无语料 id/user_message 重合。

---

## 2. 交付物

| 路径 | 内容 |
|---|---|
| **[DATA_CARD.md](DATA_CARD.md)** | **v0（产品阶段清洗版）**数据卡：来源/许可/实测差异、schema、清洗规则与计数、去重/防泄漏、划分、token/长度/主题分布、行为标签、偏差与禁令、**数据量 vs 参数量建议表 & 过拟合检查**、扩展方法、自检证据、未做清单 |
| **[DATA_CARD_exp_full.md](DATA_CARD_exp_full.md)** | **exp_full（实验全量/不过滤内容版，experimental-only）**数据卡：完整来源/许可、不过滤内容策略与 6 类风险旗标计数、结构丢弃对账、全量精确+MinHash 去重、95/2.5/2.5 划分与去污染（冲突改归 train）、全量长度/token/主题/行为标签、风险与偏差、禁止事项、与 v0 差异、自检与扩展 |
| `data/exp_full/{dialogues,pairs}_{train,val,test}.jsonl`、`data/exp_full/manifest.json`、`stats_exp_full.json` | **实验全量视图**：6 JSONL（6.333 GiB）+ 清单 + 统计；含敏感/危机内容，仅本地研究；**不可直接用于产品训练**；v0 未被修改 |
| `reports/selfcheck_exp_full.json`、`reports/selfcheck_exp_full.log`、`reports/exp_full_risk_summary.md`、`reports/sample_exp_full_safe.md`、`reports/exp_full_summary.json`、`reports/build_exp_full.log`、`reports/v0_integrity_snapshot.json` | exp_full 自检、聚合风险摘要（无原文）、6 条低风险短样本、构建日志与耗时、v0 完整性快照 |
| `data/manifest.json` | 18 个 JSONL 的路径/行数/字节/SHA-256；视图与 schema 说明 |
| `data/soulchat/` | 主集（SoulChat-only，可独立使用）：`dialogues_{train,val,test}.jsonl` + `pairs_{train,val,test}.jsonl` |
| `data/aux_counseltraj/` | 行为弱标签辅助集：同上 6 文件；pairs 带 `user_dialogue_act` / `assistant_dialogue_act`；dialogues 带 `planned_dialogue_acts` |
| `data/mixed/` | SoulChat + aux 合并视图（同 id 同内容，复制一份；自检确认等于两源并集） |
| `stats.json` | 机器可读全量统计：scan/过滤/去重/配额/token/长度/主题/行为标签/泄漏诊断/自检摘要 |
| `reports/selfcheck.json`、`reports/selfcheck.log` | 独立自检结果：67 项检查，**65 通过、0 失败、2 条 warning**（仅 aux test 缺“情绪焦虑”主题及其 mixed 标签缺口）；`ok: true` |
| `reports/sample_20.md`、`reports/sample_20.jsonl`、`reports/sample_aux_4.jsonl` | 20 条主集 + 4 条辅助集人工可读抽样（确定性、非随机代表；仅目检） |
| `reports/dialogue_act_inventory.json` | 行为弱标签清单与按 split 分布 |
| `reports/inventory_actual.json`、`reports/explore_raw.json` | 原始 14 个文件实测盘点；过滤规则探索/命中统计 |
| `reports/build_v0.log`、`build_v0_summary.json`、`build_small.log`、`build_small_summary.json`、`selftest_dedup.log` | 构建/自测日志（含耗时） |
| `configs/v0.json`、`configs/small.json` | 可复现配置（seed、目标、过滤词表、去重阈值、去污染规则） |
| `scripts/` | `inspect_corpora.py`、`explore_raw.py`、`build_corpus.py`、`validate_corpus.py`、`make_sample_report.py`、`selftest_dedup.py`、`corpus_utils.py`、`probe_tokenizer.py` |

---

## 3. 快速使用

### 3.1 选哪个视图

- **读出头 / 条件生成 / 行为探针基线（推荐先跑）**：用 `data/soulchat/`。单一来源、许可最简单、没有 aux 长轨迹干扰；train 83.5k 对、assistant 目标约 3.68M tokens。
- **需要 `dialogue_act` 弱标签**：用 `data/aux_counseltraj/`（只在 aux 的 train 拟合、aux val/test 评测），或在 `mixed/` 里按 `source == "aux_counseltraj"` 筛。
- **混合训练/对照**：用 `data/mixed/`，按 `source` 加权或分层评测。
- **实验阶段全量/不过滤内容**：用 `data/exp_full/`（SoulChat+aux 全量 265,805 段 / 1,839,112 对；含敏感/危机内容，**仅本地研究、不可直接做产品训练**；按 `risk_flags`/主题/长度自行筛选或加权）；详见 [DATA_CARD_exp_full.md](DATA_CARD_exp_full.md)。产品阶段仍用 v0。
- **OOD 行为评测**：`D:\SurgeMind\experiments\exp7_affect_instinct\scenarios_v0.jsonl`（test 52 封存，不进训练）；外部参考 TreeHoleEcho、MindEcho（均未并入）。
- **多轮状态训练**：用 `dialogues_*.jsonl` 按对话滑窗；不要按消息随机拆。

### 3.2 读取示例（Python）

```python
import json
from pathlib import Path

ROOT = Path(r"D:\SurgeMind\experiments\exp9_behavior_corpus\data")
def load_jsonl(p):
    with open(p, encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]

# (a) SoulChat-only 读出头/条件生成 baseline：context + user -> assistant
train_pairs = load_jsonl(ROOT / "soulchat" / "pairs_train.jsonl")
val_pairs   = load_jsonl(ROOT / "soulchat" / "pairs_val.jsonl")
test_pairs  = load_jsonl(ROOT / "soulchat" / "pairs_test.jsonl")
for p in train_pairs[:3]:
    print(p["id"], p["topic"], p["turn_index"], len(p["context"]), p["n_assistant_tokens"])
# 只对 assistant token 计 CE/NLL（读出头更常用）；整段 CE 请说明口径

# (b) 混合视图 + 行为弱标签（仅 aux 行有 act 字段）
for p in load_jsonl(ROOT / "mixed" / "pairs_train.jsonl"):
    if p["source"] == "aux_counseltraj":
        print(p["assistant_dialogue_act"], p["user_dialogue_act"], p["n_context_msgs"])
        break

# (c) 只要较低敏感暴露：过滤词表旗标（非临床判断，仍有漏报）
clean_pairs = [p for p in train_pairs if not p["risk_flags"]]

# (d) 多轮对话级：train/val/test 按 dialogue_id 划分；pairs 只属于同 split 对话
dialogues_train = load_jsonl(ROOT / "soulchat" / "dialogues_train.jsonl")

# (e) 许可/来源过滤：license_tag 在 pair 行；source 在 pair/dialogue 行
#     SoulChat: "SoulChat-research-only"；aux: "CC0-1.0-CounselTrajD"
```

### 3.3 Schema 速览

- **dialogues**（`exp9_dialogue_v1`）：`{id, dialogue_id, source, source_dataset, source_id, split, topic, topic_raw, license, license_tag, messages:[{role,content[,dialogue_act]}], n_messages, n_user_turns, n_assistant_turns, n_pairs, n_chars, n_tokens, risk_flags[, planned_dialogue_acts]}`。
- **pairs**（`exp9_pair_v1`）：`{id, dialogue_id, source, source_dataset, source_id, split, topic, license_tag, turn_index, context:[...], user, assistant, n_context_msgs, n_user_chars, n_assistant_chars, n_user_tokens, n_assistant_tokens, n_context_tokens, risk_flags[, user_dialogue_act, assistant_dialogue_act]}`。
- `id`：`soulchat-<原 id>` / `aux-<原 id>`；pair：`<dialogue_id>#t<turn_index>`。`turn_index` 为保留 pair 的 0-based 序号；aux 每段以 assistant 问候开头，该问候只作首轮 `context`，不成对。`context` = 本轮 user 之前的所有清洗后消息。
- 所有 `n_tokens` 为 Qwen3.5-2B `tokenizer.json` 逐消息内容 token 之和，**不含 chat template/特殊 token**；实际训练的 token 数会更多（约 +10–20% 模板开销，需按训练脚本实测）。

---

## 4. 复现与自检

在 `D:\SurgeMind\experiments\exp9_behavior_corpus\` 下执行（使用带 ijson/numpy/tokenizers 的 `.venv`；CPU/IO only；不加载模型权重）：

```powershell
# （可选）原始盘点（只读）：实测 14 个 raw 文件
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\inspect_corpora.py

# 1) 小版本（先跑通；首轮实测 146.4s，train 8,753 对 / 0.55M tokens）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\build_corpus.py --config configs\small.json

# 2) 正式 v0（实测 166.8s；当前 data/ 与 stats.json 由它生成）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\build_corpus.py --config configs\v0.json

# 3) 独立自检（实测 59.5s；断言 JSONL/对齐/无泄漏/近重复/计数/exp7/raw 不变/规模）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\validate_corpus.py

# 4) 去重/工具自测（18/18）与人工抽样
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\selftest_dedup.py
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\make_sample_report.py

# 5) exp_full 实验全量视图（约 9.2 分钟；最终实测 552.4s；写 data/exp_full/ 与 stats_exp_full.json，不动 v0）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\build_exp_full.py --config configs\exp_full.json
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\validate_exp_full.py
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\make_exp_full_reports.py
```

- 实测耗时（i7-14700HX / 15.8GB RAM，同时有其它研究进程）：首轮小版本 146.4s（train 1,240 段 / 8,753 对）；最终 v0 166.8s（SoulChat 过滤扫描 88.6s + aux 13.1s + 池内精确准备 28.8s + 近重复 9.8s + token/行 8.4s + 写 5.5s + 统计 8.8s）；自检 59.5s。**没有占用 GPU**。
- 配置 `seed=20261218`；优先级/配额/排序均确定；重复运行应得相同 JSONL（manifest 有每个文件的 sha256 可核对）。若改动数据，请重跑 `validate_corpus.py` 更新 `stats.json.selfcheck`。
- 自检摘要：`ok: true`，67 项中 65 通过 / 0 失败 / 2 条 warning（aux test 缺“情绪焦虑”主题；mixed 相应标签并集缺口）。硬检查逐条见 `reports/selfcheck.json`；包括：全行合法 JSON；从 messages 独立重建 pairs 并逐条核对 user/assistant/context/dialogue_act/token（SoulChat **86,757** 对、aux **15,594** 对，mixed 共 102,351 对由两源并集一致性覆盖）；跨 split 6 类重合全 0；独立 MinHash/LSH 近重复阈值 0.8 下 0 条（候选最大 Jaccard 0.2171）；raw 14 文件 size/mtime 未变；exp7 0 重合；输出 0.669 GiB。
- 小版本与 v0 的说明：`configs/small.json` 现也已包含留出集去污染规则与 aux val/test=12；首轮小版本日志（`reports/build_small_summary.json`）是配置调优前的实测（aux val/test 实得 12/12、未含去污染），仅作“先跑通”的过程证据；最终数据以 v0 为准。

---

## 5. 数据设计摘要（细节见 DATA_CARD）

1. **盘点**：实际读取并核实 14 个 raw 文件；SoulChat 258,353 段（README 258,354，差 1）、3,045,908 msgs、199.8M 字符；aux 7,672 段、655,943 msgs、29.3M 字符；与卡片/盘点一致；差异与原始结构异常（连续同角色、空消息、单轮、以 user 结尾等）如实记录在 DATA_CARD §1。
2. **清洗**：只做无损空白规范化 + 空消息移除 + 连续同角色合并 + 来源原样保留（不转简体/不改写）；排除 `性心理` 主题、PII 正则（手机/身份证/邮箱/URL/银行卡样式）、明显色情/性内容与性暴力、自伤/自杀（含方法/意图）、硬暴力、乱码/低质、合格对 <2 的对话。保留“家暴/虐待/暴力/打架/霸凌…”类创伤披露，仅打 `risk_flags: ["violence_mention"]` 词表旗标（SoulChat 3.2%、aux 6.7% 对话）。**不做自造情绪标签。**
3. **去重**：精确归一化全文（NFKC+lower+去空白标点，角色标记，SHA-256）→ 池内 SoulChat 剔 8 段；字符 5-gram 64 位 MinHash（64 置换）+ 16×4 LSH + 精确 Jaccard 验证（阈值 0.8）→ 池内 16 候选、最大 J 0.3084、≥0.5 0 对、近重复剔除 0；成对哈希（全部 pair）跨 split 0 重合；**留出集去污染**：val/test 中任一 pair 的 pair_hash（全部）/ user 归一化 ≥12 字 / assistant 归一化 ≥24 字与更高优先级 split（跨源）重合 → 整段从该 held-out 剔除（val 40 段/361 对、test 37 段/300 对；全为 user 文本重合），最终跨 split 全部 0。
4. **划分**：对话级、主题分层（按原始主题分布最大余数配额，12 主题全部覆盖 SoulChat val/test）；固定 seed 哈希优先级抽样；无时间戳 → 非时间留出；val/test 与 train 同分布（不是 OOD；OOD 用 exp7/TreeHole/MindEcho）。
5. **行为弱标签**：仅 aux（CounselTrajD/SmileChat）有 `dialogue_act`：assistant 11 类（Affirm 20.96%、Paraphrase 18.88%、Suggest 14.39%、OpenQuestion 10.68%、ClosedQuestion 9.12%…）、user 11 类（DetailedDescription 16.84%、Hesitation 16.19%、SelfDisclosure 12.05%…）；合成弱标签、噪声未知、非情绪/非 16 家族；字段与完整计数见 `reports/dialogue_act_inventory.json`、DATA_CARD §7。
6. **反泄漏验证**：`validate_corpus.py` 独立重算，不依赖构建中间状态；所有断言通过（2 条 warning 已如实记录）。

---

## 6. 读出头 / 后续 LoRA 使用建议（速览；完整表与过拟合检查见 DATA_CARD §10）

- **当前 v0（96,856 训练对 / 14,320 对话 / 6.18M 内容 tokens；SoulChat-only 83,523 对 / 5.50M tokens）**：建议读出头 **1–3M 参数**（舒适区），**4M 为上限**（需强早停/正则；exp1 4.19M 投影器是在 32,290 段上训的，本版 SoulChat 只有 14,000 段）；**暂不启用 LoRA**。经验护栏：`训练 pairs / 可训练参数 ≥ 0.025`（≥0.02 底线），`独立训练对话 / 可训练参数 ≥ 0.003`（每 1M 参数 ≥ ~3,000 段独立对话）。按此 100k 对 ≈ 4M 上限、50k ≈ 2M、10k ≈ 0.4M。
- **LoRA 仅条件性**：先用 `soulchat/` 训练读出头/软前缀基线（0.5–1.5M 起步，再看 2–4M）；只有读出头在 val 饱和且数据扩到 ≥150k–250k pairs（≥25k–40k 独立对话）+ 通用回放（5–15% tokens，另行配许可）+ 8GB VRAM 实测通过后，才试点 r=8（粗估 5–15M）；再大（5× 数据 / 485k 对）才谈 r=8–16（5–30M）。**参数翻倍必须同步至少翻倍独立对话与 pairs，val/test 固定并记账。**
- **数据配比**：mixed train 的 aux pair 占比 13.77%，已接近建议上限（≈10–15%）；要更纯 SoulChat 风格用 `soulchat/`；aux 建议用于行为辅助头/探针（aux val/test）或截断最近 8–12 轮后低权重混入（整段上下文平均 1,103 tokens，直接全喂成本高）。
- **过拟合检查要点**：train vs val assistant-token CE/NLL（val 连续 2–3 次不降或上升即停；gap 报警参考 >0.15–0.20 nats 或相对 >20%，先 2–3 seed 标定）；aux 行为标签宏 F1（train 拟合 vs aux val/test）；exp7 dev/test + TreeHole 等外部 OOD；真实 vs 打乱 vs 零状态三对照；生成长度/咨询师模板/安全门回归；每次数据变更重跑 validator。**test 不调参、exp7 test 封存。**

---

## 7. 重要边界 / 已知问题（详见 DATA_CARD §8–§9；exp_full 见 DATA_CARD_exp_full）

- **`exp_full`（实验全量版）额外边界**：**不过滤内容**，含自伤/自杀（17,363 段）、性/色情及性暴力（7,144 段）、硬暴力/家暴/虐待等（12,513 段）、性心理（210 段）、PII 命中（24 段）等敏感/危机内容；**仅限本地研究，不得再分发/商用，不可直接用于产品训练**；产品阶段继续用 v0；F17 危机安全训练/评测必须单独处理；不要用 exp_full 直接当安全评测集。详见 [DATA_CARD_exp_full.md](DATA_CARD_exp_full.md)。
- **许可**：SoulChat README 声明仅非商业研究、不得复制/衍生分发；aux 字段为 CC0-1.0（SmileChat 派生、合成），仍按本地研究保守处理。**只本地研究；不得再分发原文/近原文；不得商用/打包；产品化前逐库复核或替换。**
- **偏差**：语料以咨询/共情风格为主（SoulChat“我理解你/建议/专业帮助”），不是普通朋友/伴侣日常；缺少 F04/F05/F06/F14/F16 等行为分布；aux 是 GPT-5.5 合成长轨迹；v0 排除了危机/性/硬暴力内容 → 严重情绪与性相关分布缺失，**不支持 F17 危机安全训练/评测**。
- **残余风险**：PII 正则/关键词过滤不能保证匿名化或安全审核完备；仍有 3.2%（SoulChat）/6.7%（aux）对话带 `violence_mention` 词表旗标（可选过滤，但非临床判断）；可能残留敏感/不适内容。抽样 `sample_20.md` 已尽量选 risk_flags 为空的对话，仍含情绪困扰/家庭冲突叙述。
- **评测局限**：val/test 同分布、规模 1.6k–2.7k 对，主题子集小；aux test 缺“情绪焦虑”；mixed held-out 中 aux pairs 占 ~40%，必须按 source 分层报告；无时间/OOD 留出。
- **未做**：未训练任何模型/读出头/LoRA；未占 GPU；未跑盲评；未对全量 258k 做 MinHash/输出（只对 45,380 段池做去重/近重复；过滤/主题计数为全量精确）；未纳入 roleplay/PsyDT/CPsyCounD/Muice/FineWeb；exp7 未并入。**§6 与 DATA_CARD §10 均为建议/先验，不是本版实验结论。**

---

## 8. 扩展（简要）

- 当前 `data/` 约 0.669 GiB @ 14.9k 对话（含完整 context + mixed 复制）。**2× 数据约 1.4 GiB（接近 1.5GB 上限）；5× 约 3.5GB；全量 258k 段按线性外推 10+ GiB**，>2× 建议：不再写 `mixed`（读取端按需合并）、pairs 改 Parquet/分片、或训练时只保留最近 12–16 轮 context。
- 扩规模：复制 `configs/v0.json` 改 `targets`（并保持 `pool_multiplier ≥ 3`），运行 build → validate → sample；如 `train=20k–45k`，pairs 约 120k–270k（超本次初始 30k–100k 目标），参数建议同步升到 4–6M，不要原地放大。
- 全量 258k 在解析/过滤上可行（原始 ijson ~4s；带过滤 ~90s），但去重/MinHash/输出分片/token 全量统计需另做；建议先扩到 2×–5× 看读出头/数据收益，再决定全量。
- 未来纳入 PsyDT/CPsyCounD/roleplay/通用回放时：先跨库去重、按来源分视图、控比例、处理许可（ShareAlike/非商用/繁体/角色风格/通用许可复核），不要直接混入主集。

---

*快速阅读顺序：本 README → `reports/sample_20.md` 目检 → `DATA_CARD.md` §0/§1/§3/§5/§8/§10 → `reports/selfcheck.json`。*
