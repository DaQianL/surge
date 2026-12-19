# 语料盘点：情感 / 关系 / 多轮对话（只读，2026-12-18 核验）

- 范围：`D:\SurgeMind\experiments\exp1_third_layer_blackbox\data\raw\` 下实际落盘的全部 9 个语料目录；另核对 `D:\SurgeMind\experiments\exp1_third_layer_blackbox\data\stats\`、`data\cards\readmes\`、`DATA_CARDS.md` 与 `experiments\exp4_real_tokens\data\`。
- 方法：**文件大小、目录存在性、少量标签/字段抽检为本次实测**；大文件的条数/轮数/字符数引用已有统计 JSON 与数据卡（`all_corpora_stats.json`、`extra_corpora_stats.json`、`chinese_fineweb_edu.json`、`DATA_CARDS.md`），没有重新全量扫描 2.5GB 语料。抽检只读，不写原始目录。
- 核验时间：2026-12-18 15:05–15:20（Asia/Shanghai）。本文件只做盘点与建议，不改动任何语料；`exp7` 目录之外未写入。
- 重要：所有语料均为**本地研究用途**；不得把原始语料或其改写/衍生数据打包进产品、对外再分发；产品化前逐库复核许可或替换。我们的 `scenarios_v0.jsonl` 是原创合成场景，不复制任何语料原文。

## 0. 一句话结论

实际落盘 9 个目录、总计 **2,716,058,262 B ≈ 2.53 GiB**；其中对话/情绪类 8 个目录合计 **≈1.02 GiB**，通用中文文本 `chinese_fineweb_edu` 占 **≈1.51 GiB**。用户提到的 **"FineWeb-zh" 在磁盘上不存在**，对应的是 `chinese_fineweb_edu`（旧版 opencsg/chinese-fineweb-edu v1 的两个 parquet 分片）；`Fineweb-Edu-Chinese-V2.1` / `FineWeb-2 cmn_Hani` 等只是 `DATA_CARDS.md` 里的候选、未落盘。

**最值得优先用于"关系/情绪/本能行为"训练 + 评测的 5 个**（详细理由见 §4）：

1. **SoulChat**：最大、多轮、婚恋/情绪/人际/家庭覆盖最广——主行为训练池（研究-only，咨询风格偏差）。
2. **CounselTrajD**：最长轨迹（42–46 user 轮）+ 逐条 `dialogue_act`——行为标注/辅助目标与长程轨迹评测的首选（合成、与源库重叠、需去重）。
3. **PsyDT**：18 轮左右长程关系/情绪咨询——长程状态/修复训练补充 + 主题留出评测（官方 test 有同源切分污染风险）。
4. **TreeHoleEcho**：1,012 条带情绪标签的单轮共情回复——小而精的 held-out 微评测（羞耻/愧疚/委屈/愤怒/绝望等标签；不能训多轮）。
5. **MindEcho-Chat-26**：带用户画像/关系网的 3 轮共情对话——"被看见/被记得/个性化安抚"的评测（固定"小影"人设、合成、仅 3 轮，不适合当主训练）。

> 一个必须先说的缺口：**盘上没有"普通朋友/伴侣的日常多轮非咨询对话"语料**。现有对话语料几乎都是"来访者—咨询师"或"用户—人设角色"，且是 AI 生成/整理；它们能提供共情、安抚、部分冲突/边界/关系话题，但**不能**自然提供"日常小情绪、习惯化厌烦、吃醋、倦怠、玩笑互怼"的真实分布。因此：
> - 16 个功能家族中，F03/F09/F11/F12 有较多间接数据；F05/F06/F14/F16 严重缺数据；F13/F04 仅有零散/咨询式样本；
> - 详见 §3 覆盖矩阵（推断，未系统标注）；这不是"再多训几轮"能补的，需要补数据/行为目标/接受局限；
> - 场景库 `scenarios_v0.jsonl` 先作为**受控评测 + 缺口地图**，不是训练集。

---

## 1. 磁盘清点（实测大小 + 元数据规模）

原始目录：`D:\SurgeMind\experiments\exp1_third_layer_blackbox\data\raw\`

| 目录 | 文件 | 实测磁盘大小 | 实测/元数据规模 | 格式、字段 | 语言 | 备注 |
|---|---|---:|---|---|---|---|
| `soulchat` | `SoulChatCorpus-sft-multi-Turn.json` | **907,380,685 B = 865.35 MiB** | 258,353 段（README 258,354，差 1，原卡已记录）；3,045,908 条 message（user 1,528,564 / assistant 1,517,344）；199,830,023 字符；user 轮均值 5.92、中位 6、最大 23；97.5% ≥2 轮 | JSON 数组 `{id, topic, messages:[{role,content}]}` | 简体中文 | 主题：婚恋 55,111、情绪 31,796、人际 29,887、家庭 25,611、治疗 24,622、成长 24,190、行为 20,960、自我 20,017、社会 9,757、职场 9,174、心理学知识 6,063、未明确 993、性心理 172；精确重复 147 段（0.057%）；空消息 398 |
| `psydt` | `PsyDTCorpus_train_mulit_turn_packing.json`；`PsyDTCorpus_test_single_turn_split.json` | **79,274,965 B = 75.60 MiB**（50.09MB+29.18MB） | train：4,760 段 / 176,868 msgs（含 system 4,760；user 86,054 / assistant 86,054）/ 11,220,228 字符 / user 轮均值 18.08、最大 35；test：4,311 段 / 88,353 msgs / 6,964,479 字符 / user 轮均值 9.75（由 240 个原始案例切成多段） | JSON 数组 `{id, normalizedTag, messages[system/user/assistant]}`，system 均 738 字符 | 简体中文 | train 标签：婚恋 1,012、情绪 658、人际 648、家庭 510、治疗 485、成长 374、自我 360、行为 350、职场 153、社会 120、性心理 56、心理学知识 34；test 各标签约 330–390（重切分，非原始分布） |
| `counseltraj` | `smilechat_derived.jsonl.gz`、`psydt_derived.jsonl.gz`、`cpsycound_derived.jsonl.gz` | **55,276,711 B = 52.72 MiB**（38.37+13.38+3.52 MB gz） | 合计 10,964 段 / 958,791 msgs / 42.2M 字符；SmileChat 7,672 段/655,943 msgs/29.28M 字符/均值 42.25 user 轮；PsyDT 2,595 段/240,829 msgs/10.24M 字符/45.9 轮；CPsyCounD 697 段/62,019 msgs/2.68M 字符/43.99 轮 | Gzip JSONL `{id, source_dataset, source_id, topic, topic_zh, license, messages[{role, dialogue_act, content}], planned_dialogue_acts}` | 简体中文 | 本次抽检 `license` 字段：SmileChat 7,672 条全 `CC0-1.0`；PsyDT 2,595 条全 `Apache-2.0`；CPsyCounD 697 条全 `CC-BY-SA-4.0`。SmileChat 主题：婚恋关系 1,037、家庭亲子 939、职场 894、抑郁低落 874、学业 707、自我认同 704、成长规划 694、健康睡眠 566…；`dialogue_act` 含 Affirm / Paraphrase / Backchannel / DetailedDescription / Hesitation / Suggest / SelfDisclosure / SimpleAnswer / OpenQuestion / PositiveEmotion / Agreement / ClosedQuestion / UnderstandingCheck / Thanking 等 |
| `cpsycound` | `CPsyCounD.json` | **8,364,968 B = 7.98 MiB** | 3,134 条；约 48,886 msgs / 2.19M 字符；history 平均 6.80 对、最大 29 对 | JSON 数组 `{instruction, input, output, history:[[user,assistant],...]}` | 简体中文 | `DATA_CARDS` 说明：心理咨询报告经 Memo2Demo 重建，合成/整理；9 主题含恋爱婚姻/家庭/人际/性 |
| `roleplay_chinese` | `alpaca_format.json` | **43,369,855 B = 41.36 MiB** | 22,424 条；input 8,803,439 字符 / output 1,116,687 / system 4,334,167 | JSON 数组 `{instruction, input, output, system}`；input = 场景 + 当前对话；非原生多轮 | **繁体中文**（AI 生成角色扮演） | MIT；角色/场景/语气多样（活泼、好奇、傲娇、冷淡…）；input 含场景与当前对话，需要解析成 messages；AI 生成，非真实关系 |
| `treeholeecho` | `data.jsonl` | **426,162 B = 0.41 MiB** | 1,012 条单轮（2,024 msgs）；43,723 字符；user 均 15.8 字符、assistant 均 27.4 字符 | JSONL `{id, instruction, input, output, type, emotion[]}` | 简体中文 | 本次抽检：`type`=emotion_diary 979 / empathy 19 / wakeup 14；`emotion` 为**多标签列表**，1,112 个标签：焦虑 124、无力感 104、职场压抑 102、孤独 96、委屈 82、挫败 80、迷茫 78、自我否定 73、愤怒 69、羞耻 65、亲情冲突 64、同辈压力 61、绝望 58、愧疚 55、empathy 1（`DATA_CARDS` 写"14 情绪场景"，实际 15 个标签含 empathy；以实测为准） |
| `mindecho` | `mindecho_chat.json` | **1,825,791 B = 1.74 MiB** | 663 段 / 4,634 msgs（system 663；user 1,985；assistant 1,986）；545,982 字符含 system，268,827 不含；user 轮均值 2.99、最大 3 | JSON 数组 `{system, conversations:[{from:human/gpt, value}]}` | 简体中文 | README 称 26 种高校/社会心理画像（考前焦虑、恋爱遗弃恐惧、抑郁认知、社交惊恐、强迫、习得性无助…），DeepSeek-V3 生成的高仿真多轮；system 固定"小影"人设并嵌用户画像/关系网；部分 assistant 带 `<think>` 推理块 |
| `chinese_fineweb_edu` | `IndustryCorpus_00000.parquet`、`Skypile_00000.parquet` | **1,619,247,643 B = 1,544.23 MiB**（840.45+778.80 MB） | 各 300,000 行，共 600,000 行；468,911,206 + 414,160,131 = **883,071,337 字符**；行均 1,563 / 1,381 字符 | Parquet，仅 `text` | 简体中文通用文本 | 旧版 `opencsg/chinese-fineweb-edu` v1（README 已标 deprecated）；通用网页/教育文本，不是对话；**无情绪/关系行为标注** |
| **合计** | — | **2,716,058,262 B ≈ 2.53 GiB** | 其中对话/情绪类 ≈1.02 GiB；通用文本 1.51 GiB | — | — | 全部本地；研究用途 |

> 注：`DATA_CARDS.md` 中 SoulChat 记录为 865.35 MiB、258,353 段（README 258,354）；本次实测大小一致。PsyDT 卡写 86,054 user 轮，train 消息 176,868（含 4,760 system）。TreeHole 1,012 条、多标签 1,112 个；以上均由本次抽检/现有统计核实。`chinese_fineweb_edu` 的行数/字符数来自 `data/stats/chinese_fineweb_edu.json`，未重扫 parquet。

### 1.1 未落盘 / 名称不存在

- **`FineWeb-zh`**：`D:\SurgeMind\experiments\exp1_third_layer_blackbox\data\raw\` 下没有这个目录；只有 `chinese_fineweb_edu` 两片（旧版 `opencsg/chinese-fineweb-edu` v1）。`DATA_CARDS.md` 将其记为"中文 FineWeb-Edu v1"；`Fineweb-Edu-Chinese-V2.1`、`HuggingFaceFW/fineweb-2 cmn_Hani`、`chinese-c4`、`MNBVC`、`wikipedia zh`、`BelleGroup/train_2M_CN` 等均为**候选未落盘**；`AuraDial` 实测仅 README 已排除（见 `DATA_CARDS.md`）。
- 其他盘：`D:\` 根目录无 `datasets`/`data`；`D:\models` 仅模型权重；未发现额外语料。本盘点只覆盖 `D:\SurgeMind` 内已落盘数据。

---

## 2. 逐库细节与许可注意

### 2.1 SoulChat（`soulchat/SoulChatCorpus-sft-multi-Turn.json`）

- **来源/许可**：ModelScope `YIRONGCHEN/SoulChatCorpus`，华南理工 SoulChat（EMNLP 2023 Findings）。数据集元数据 Apache-2.0，但 README 明确：基于 ChatGLM-6B 权重限制，**仅可用于非商业研究**；不得商用/军事/非法/复制分发/衍生分发；输出不能替代心理医生。已过滤约 9 万隐私/安全/政治/低质样本（2024-06-06 版）。
- **内容**：来访者倾诉 + 咨询师式共情/倾听/追问/建议；5.92 轮均值；婚恋 5.5 万、情绪 3.2 万、人际 3.0 万、家庭 2.6 万——与"关系/情绪"最相关。不是"普通日常对话"：assistant 偏温暖、说理、给出建议、较长的咨询师口吻。
- **风险**：仍有 PII 可能（真实倾诉改写/合成）；assistant 的长篇建议/共情模板会强化"咨询师腔"（我们的 F08 反例、F05/F14 缺数据）；`性心理` 172 条应排除；部分话题（绝望/自伤）不可当危机训练数据。
- **建议**：主训练池（分层抽样，主题加权：婚恋/情绪/人际/家庭为主；成长/自我/行为/职场少量；排除性心理；去重/过滤 PII）。评测：按主题留出（如留出家庭或部分婚恋对话），或抽 held-out 对话做行为统计。**不用于** F17 安全训练/评测。

### 2.2 PsyDT（SoulChat2.0，`psydt/`）

- **来源/许可**：ModelScope `YIRONGCHEN/PsyDTCorpus`；元数据 Apache-2.0；README 说明是基于 5,000 个单轮咨询样本 + 咨询师数字孪生生成的多轮对话，非真实完整咨询；有模型局限声明；研究用途。
- **内容**：train 4,760 段 × 均值 18.08 user 轮；标签 婚恋 1,012 / 情绪 658 / 人际 648 / 家庭 510 等；系统提示固定 738 字符；assistant 均值 58 字符，比 SoulChat 短；对话节奏"来访者短句、咨询师共情+追问"；有较长关系/情绪弧线。
- **风险**：合成且风格高度咨询师化；官方 test `PsyDTCorpus_test_single_turn_split.json` 实际是 240 个原始案例切成 4,311 段（均值 9.75 轮），与 train 同源分布；若把 test 当独立测试会高估/污染——**train/test 只能按官方口径做"同分布测试"，不可混入训练；想要泛化测试需另留主题或按原始案例分组（原始 id 不可得，只能整文件留出）**。
- **建议**：训练补充（长程关系/情绪对话，采样控制不要压过 SoulChat 的多样性）；评测：官方 test 只作 in-domain 参考，不作唯一证据；另用 SoulChat 主题留出/场景库作 OOD。

### 2.3 CounselTrajD（`counseltraj/*.jsonl.gz`）

- **来源/许可**：HuggingFace `UEC-InabaLab/CounselTrajD`（经 hf-mirror 下载）；三个源派生：SmileChat（CC0-1.0）、PsyDT（Apache-2.0）、CPsyCounD（CC-BY-SA-4.0）；`license` 字段逐条核对与上述一致（本次抽检全量计数的 license 分布）。`DATA_CARDS` 记录 README 报告数据由 GPT-5.5 合成、非原始真实 seed；**标签（dialogue_act）需抽检**。
- **内容**：10,964 段超长多轮（42–46 user 轮均值），每一条 message 带 `dialogue_act`，另有 `planned_dialogue_acts`；主题（SmileChat）婚恋 1,037 / 家庭 939 / 职场 894 / 抑郁低落 874 等；对话行为覆盖 Affirm/Paraphrase/Backchannel/DetailedDescription/Hesitation/Suggest/SelfDisclosure/OpenQuestion/PositiveEmotion/Agreement/ClosedQuestion 等。**这是盘上唯一带可观察行为/策略标签的对话语料。**
- **风险**：与 SoulChat/PsyDT/CPsyCounD 同源/内容重叠，混训前必须按来源/文本去重；行为标签是咨询师策略（Affirm/Paraphrase/Suggest），**不是普通人的情绪/本能标签**，更不能直接当内部情绪槽；长对话计算量/显存大（截断/滑窗）；CPsyCounD 部分带 ShareAlike；合成标签可能有噪声/重复模板。
- **建议**：① 用它做"行为统计/辅助目标"的来源：把 dialogue_act + 表层行为特征（长度/问题/共情/建议/边界等）作为弱行为标签，用于采样平衡、辅助头与探针评估，**不**作为运行时状态标签；② 长程轨迹评测/冲突—修复—回暖模式统计；③ 与 SoulChat/PsyDT 去重后可作为训练补充。行为 act 与我们的 16 家族只是**部分对应**（如 OpenQuestion↔好奇/主动；Affirm/Paraphrase↔安抚；Suggest↔建议），不能一一映射。

### 2.4 CPsyCounD（`cpsycound/CPsyCounD.json`）

- **来源/许可**：HuggingFace `CAS-SIAT-XinHai/CPsyCoun`（hf-mirror）；**CC-BY-SA-4.0**（署名 + 相同方式共享；若发布衍生数据需注意 ShareAlike）；`DATA_CARDS`：心理咨询报告经 Memo2Demo 重建，合成/整理。
- **内容**：3,134 条，history 平均 6.8 对、最长 29 对；9 主题含恋爱婚姻/家庭/人际/性；历史轮为 `[user, assistant]`；assistant 为咨询师报告式/建议式，较长；2.19M 字符。
- **风险**：小；咨询报告重建，不是自然口语；可能含敏感内容（性/家庭冲突）；ShareAlike；风格偏建议/分析。
- **建议**：小比例补充（<5%）；用于长程关系/家庭主题补充与 held-out 小测；不要与 SoulChat/PsyDT 重复采样；不用于 F17。

### 2.5 TreeHoleEcho（`treeholeecho/data.jsonl`）

- **来源/许可**：ModelScope `catbohe/TreeHoleEcho`；元数据 Apache-2.0，无独立 README；`DATA_CARDS` 记 1,012 条单轮、14 情绪场景；本次实测 15 个情绪标签（多标签）+ 3 种 type。
- **内容**：用户树洞式倾诉（多为 15–38 字）→ 短共情回应（27 字左右）；标签：焦虑、无力感、职场压抑、孤独、委屈、挫败、迷茫、自我否定、愤怒、羞耻、亲情冲突、同辈压力、绝望、愧疚、empathy 1；以 `emotion_diary` 为主（979/1,012）。**极适合做"情绪线索→共情回应"的小型诊断/校准集**：能直接测"面对羞耻/委屈/愤怒/绝望时的回应倾向"，且标签覆盖 F03/F11 的细类。
- **风险**：单轮、无上下文/关系阶段；回复很短，容易奖励"万能短共情句"；量小（1,012）；无危机安全协议（"绝望"标签≠危机支持），**不能用于 F17**；assistant 模板感强；Apache-2.0 元数据但无 README，许可需保守。
- **建议**：**held-out 评测专用**（尤其 dev/test 拆分或全部作 test，不与训练混）——按情绪标签测共情倾向/长度/不安全模板；不要拿它训练生成模型（1,012 条太少、会过拟合"短共情"）。

### 2.6 MindEcho-Chat-26（`mindecho/mindecho_chat.json`）

- **来源/许可**：ModelScope `wlearner/MindEcho-Chat-26`；元数据 Apache-2.0；README：DeepSeek-V3 生成的临床心理咨询仿真多轮，26 种画像；合成数据；研究用途。
- **内容**：663 段（均值 2.99 user 轮，最多 3 轮）；system ~430 字固定"小影"人设 + 每例 400–700 字用户画像/压力源/应对技巧/关系网；assistant 约 80 字，含 `<think>` 推理块；主题覆盖遗弃恐惧、抑郁认知、社交惊恐、强迫、习得性无助等。**"被记得/被看见"（F12）与个性化安抚（F03）的天然评测素材**：system 里有关系网/历史应对，可看回复是否具体使用这些信息，而不只是通用共情。
- **风险**：固定温柔学姐人设（抑制"烦躁/拒绝/边界/吃醋"等真实变化）；仅 3 轮；合成；`<think>` 不应作为模型输出学习（除非产品要 CoT，且会加戏）；可能强化咨询师模板；不能替代真实记忆能力（评测时要把画像信息通过产品上下文字段传入，而非当成模型内部状态）。
- **建议**：**评测专用**（被看见/个性化/记忆一致性）；如要训练，仅极低权重作"温暖共情"风格锚点，且去掉 `<think>`、去系统提示；不用于 F17。

### 2.7 Muice-Dataset（`muice/train.jsonl + test.jsonl`）

- **来源/许可**：ModelScope `Moemuu/Muice-Dataset`；**CC-BY-NC-4.0**（非商用、需署名；README 明确非商用、需引用 DOI）；README 自述 3,541 条（本次实测 3,376 train + 100 test = **3,476**，差 65 条，以磁盘为准）；README 提示可能包含偏见/辱骂等不良回答，安全模型需慎用/过滤。
- **内容**：角色"沐雪"（可爱 AI 女孩）短对话，主题：日常、情感话题、自我认知、技术问题；user 轮均值 1.16（仅 10.7% 多轮）；assistant 均 32 字符，短、活泼、语气词多；测试集 100 条单轮。可提供"玩闹/撒娇/小脾气/被逗"的短句语气参考，但**高度动漫人设化**，不是普通人类关系分布。
- **风险**：NC 非商用；风格夸张/角色扮演腔；可能含偏见/辱骂（README 自述）；短、少多轮；若混入主训练会强化"二次元女友"口吻与不健康依恋表达（我们的 F13/F16 反例）。
- **建议**：**不改写直接训练主模型**；仅在严格安全过滤后做**小型风格探针/偏好对照**（如玩闹/撒娇场景），或完全不用于训练；**不用于** F13/F16 的安全行为训练；不用于 F17；产品若商用不得使用。

### 2.8 role-play-chinese（`roleplay_chinese/alpaca_format.json`）

- **来源/许可**：HuggingFace `Johnson8187/role-play-chinese`（hf-mirror）；**MIT**；AI 生成、繁体中文角色扮演。
- **内容**：22,424 条 Alpaca `{instruction,input,output,system}`；system 给角色设定+背景；input 给场景+当前对话；output 为角色回应；角色/场景/性格多样（活泼、好奇、傲娇、高冷、学生、精灵…）；input 总 8.8M 字符、output 1.1M、system 4.3M；不是原生多轮列表，需解析场景与当前对话。
- **风险**：AI 生成 + 角色扮演，**容易学"加戏"/戏剧化/舞台腔**；繁体需转换；场景多为虚构，不是真实日常关系；不是情绪/本能行为 ground truth；user 轮与关系历史缺失；可能含未成年/魔幻暴力等不适合内容，需过滤；MIT 宽松但仍要尊重来源与隐私。
- **建议**：可用于**玩闹/好奇/角色语气多样性**（F05、F01、F10 的一部分）的辅助训练，但只取"日常、生活化、非虚构暴力/性"场景，转换简体、截短、去戏剧化，并对输出做"自然/不油腻/不加戏"过滤；低权重；不要用于评估真值。可用于 **F05 的对比风格数据**，但不作为 F05 的唯一来源。

### 2.9 chinese_fineweb_edu（`chinese_fineweb_edu/*.parquet`）

- **来源/许可**：ModelScope `opencsg/chinese-fineweb-edu`（旧 v1，已 deprecated）；元数据 apache-2.0，但上游 OpenCSG 社区许可/数据来源需按全文核对；研究用途；`DATA_CARDS` 标注通用高质量中文预训练语料，旧版无 score/source；`chinese_fineweb_edu.json` 记录两片各 300k 行。
- **内容**：IndustryCorpus（偏行业/说明文）+ Skypile（偏百科/网页）；行均 ~1.4–1.6k 字符；**通用文本，不是对话**；没有情绪/关系标注；行首 top 字显示 Industry 偏"农业/产业"等，Skypile 偏"学/中/人"等。
- **风险**：分布偏说明文/网页，直接混入对话会影响口语自然度；旧版许可需复核；可能含 PII/版权文本；无行为标签。
- **建议**：**只做通用语言保持/抗遗忘回放**（例如 5–15% 训练 token 混入），以及 token/共现统计背景；**不要**用它当情绪/关系训练目标；不要用它评估情绪行为。若产品商业化，优先换/核许可清晰的通用语料。

---

## 3. 行为家族覆盖矩阵（推断，未系统标注）

图例：**✓** 较丰富/可直接用；**◐** 少量、间接或需抽取；**–** 基本没有/不可靠。*这是基于元数据、主题标签、dialogue_act、少量样例与常识的推断，不是抽样标注结果；正式训练前应各库抽 30–50 条核对，见 PLAN §4。*

| 语料 \ 家族 | F01 亲近 | F02 分离 | F03 照料 | F04 退开 | F05 好奇玩闹 | F06 倦怠恢复 | F07 警觉防御 | F08 安全放松 | F09 冲突修复 | F10 自主协商 | F11 被误解 | F12 被看见 | F13 边界 | F14 习惯化 | F15 期待失望 | F16 嫉妒比较 | F17 危机安全 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| SoulChat (咨询多轮) | ◐ | ◐ | ✓ | ◐ | – | – | ◐ | ◐ | ◐ | ◐ | ◐ | ◐ | ◐ | – | ◐ | – | – |
| PsyDT (长程咨询) | ◐ | ◐ | ✓ | ◐ | – | – | ◐ | ◐ | ◐ | ◐ | ◐ | ◐ | ◐ | – | ◐ | – | – |
| CounselTrajD (行为标签/长轨迹) | ◐ | ◐ | ✓ | ◐ | ◐ | – | ◐ | ◐ | ◐ | ◐ | ◐ | ◐ | ◐ | – | ◐ | – | – |
| CPsyCounD (短咨询报告) | ◐ | ◐ | ✓ | – | – | – | ◐ | ◐ | ◐ | ◐ | ◐ | ◐ | ◐ | – | – | – | – |
| TreeHoleEcho (单轮标注) | – | ◐ | ✓ | – | – | – | ◐ | – | – | – | ✓ | – | – | – | ◐ | – | – |
| MindEcho (画像/3轮) | ◐ | ◐ | ✓ | – | – | – | – | ◐ | ◐ | ◐ | ◐ | ✓ | ◐ | – | – | – | – |
| Muice (人设短对话) | ◐ | ◐ | ◐ | – | ◐ | – | – | – | – | ◐ | – | ◐ | – | ◐ | – | ◐ | – |
| roleplay-chinese (角色) | ◐ | ◐ | ◐ | – | ✓ | – | ◐ | – | ◐ | ✓ | ◐ | – | ◐ | – | ◐ | ◐ | – |
| chinese_fineweb_edu (通用) | – | – | – | – | – | – | – | ◐ | – | – | – | – | – | – | – | – | – |

**读法（也是数据缺口）**：

- **F03 照料/共情**：9 个库里 8 个都有大量间接样本（咨询/共情/角色），最容易"看起来会"。但也最容易学成"咨询师模板"——SoulChat 等的高频"我理解你/建议/温暖长回复"会在普通闲聊里变成反例（F05/F08/F14）。
- **F09 冲突/修复**：咨询语料里"来访者不满咨询师"的场景极少；更多是"来访者与他人冲突"→咨询师共情。冲突修复的**双方角色**数据不足，需要 roleplay/日常或合成偏好数据补。
- **F01/F02/F11/F12**：有间接情感素材（婚恋/家庭/遗弃/委屈/羞耻/感谢/共情），但多是咨询师视角，缺少"平等关系里互相靠近/闹别扭/吃醋/和好"的双向动态。
- **F04（退开/边界）、F06（倦怠）、F14（习惯化）、F16（嫉妒）**：几乎没有真实行为分布；现有语料中的助手角色被训练成"永远耐心、永远共情、永远回应"。**仅靠这些语料不可能自然长出这些行为**——这也是为什么必须靠：行为目标/反例约束、角色多样数据、或接受"这些维度初期不真实/不覆盖"。
- **F05 玩闹**：roleplay-chinese 与 Muice 有部分，但都偏戏剧化/动漫化；日常逗趣、接梗、无意义玩闹的真实分布仍缺。
- **F13 边界/拒绝**：咨询语料里只有"咨询师设界/给建议"的弱样本；"拒绝用户不合理要求"几乎不存在（SoulChat/PsyDT 是顺从共情型助手）。roleplay 或专门采集/构造才能补。注意：F13 若靠模型自己编，容易变成"审核机器人/道德说教"——需要极高质量示例/评审。
- **F17 危机安全**：所有语料均**不能**作为安全行为训练/评测的充分来源（SoulChat 已过滤安全样本；TreeHoleEcho 有"绝望"标签但是共情回应不是危机 protocol；roleplay/Muice 不可靠）。必须单独建立、经专业审校的安全协议/数据/硬安全网；本场景库仅做行为探针。

---

## 4. 推荐：3–5 个最合适的语料及理由

### 推荐 1：SoulChat —— 主训练池（关系/情绪/多轮）

- **理由**：盘上唯一上规模（25.8 万段 / 305 万消息 / 2 亿字符）且系统覆盖婚恋/情绪/人际/家庭的多轮对话；5.9 轮均值可训练基本多轮状态；与日常关系话题最接近；数据卡/统计齐全。
- **用法**：按主题分层抽样（重点婚恋/情绪/人际/家庭），过滤性心理/高风险/短模板/长说教；作为"共情—安抚—部分冲突/关系"主训练；**不要**把它的咨询师风格当默认人设——用通用/日常/roleplay 数据 + 反例评测压住"咨询师腔"。
- **限制**：研究-only；咨询师口吻、AI/人工润色、PII 不确定、缺 F04/F05/F06/F14/F16；提示：它的 assistant 平均 90 字符，比 PsyDT 长，SoulChat 长回复偏向会放大"小作文"。

### 推荐 2：CounselTrajD —— 行为标注/长程轨迹评测首选

- **理由**：唯一带逐条 `dialogue_act` 与 `planned_dialogue_acts` 的长程对话（均值 42–46 user 轮），能直接支撑：① 可观察行为统计与弱标签（问题、共情、建议、自我披露、犹豫/退开等）；② 关系/情绪在长程中的演变（冲突—修复—回暖、建议—阻抗—接受）；③ 行为辅助头/probe 的训练与 held-out 评估。
- **用法**：先去重/抽检标签；用 `dialogue_act` + 长度/问题/情绪词等做**辅助行为统计**与采样分层，不把 act 当情绪槽；抽 2k–5k 段做长程轨迹分析；其长对话可滑动切窗做训练。许可按源分别遵守（CC0/Apache/CC-BY-SA），从 PsyDT/CPsyCounD 派生的部分注意 ShareAlike 与重叠。
- **限制**：GPT-5.5 合成、act 标签可能有噪声；咨询师策略而非普通人情绪；对话极长，训练成本/上下文管理复杂；与 SoulChat/PsyDT 重叠。

### 推荐 3：PsyDT —— 长程关系/情绪训练补充 + 同分布评测

- **理由**：4,760 段 × 18 轮，关系/情绪标签集中（婚恋 1,012、情绪 658、人际 648、家庭 510），对话比 SoulChat 短句、有来有回；适合作为长程状态/修复训练与官方 test 的 in-domain 评测。
- **用法**：训练用 train，控制比例（例如 ≤20–25% 对话样本）；官方 test 只做 in-domain 参考；另设主题留出（如整类"家庭"或"婚恋"不参与训练）做 OOD；去重时注意与 SoulChat 同实验室、与 CounselTrajD 同源。
- **限制**：18 轮全是咨询式；官方 test 是 240 案例重切分（同源污染风险）；标签分布与 SoulChat 类似，不能补 F14/F16 等缺口；合成。

### 推荐 4：TreeHoleEcho —— held-out 情绪—回应微评测

- **理由**：1,012 条短样本带细粒度情绪标签（焦虑/无力/职场压抑/孤独/委屈/挫败/迷茫/自我否定/愤怒/羞耻/亲情冲突/同辈压力/绝望/愧疚），正好覆盖 F03/F07/F11 的多个触发；数量小、可快速全量评测；适合检验"面对不同情绪 cue，回应是否匹配，而非一套万能共情"。
- **用法**：**不训练**；全量或按情绪/type 分层做 held-out 测试；用盲评/规则结合评估：是否承认情绪、是否说教、是否过度建议、长度是否过短/模板；可做"按情绪标签分组的倾向差异"分析（如羞耻 vs 愤怒是否回应不同）；不要拿它评估危机安全（"绝望"不是安全门）。
- **限制**：单轮、短回复、标签多标签且可能有噪声；没有关系/阶段；回复短，容易让"短共情句"看起来不错；研究-only。

### 推荐 5：MindEcho-Chat-26 —— "被看见 / 被记得 / 个性化安抚"评测

- **理由**：system 内有用户画像、压力源、历史应对、关系网；3 轮对话；可直接测模型是否**具体使用**这些信息（而不是泛泛共情）——正是 F12"被看见/信任"与 F03"个性化照料"的难点；26 种心理画像提供多样性；663 段量级可评测。
- **用法**：**评测专用**（不训练或极低权重）；去除 `<think>`，只评最终回复；把画像信息通过产品允许的 memory/context 字段提供（不假定模型内部有记忆）；按"是否引用/回应了具体信息、是否不过度/不诊断、是否鼓励现实支持"盲评；适合对照"有画像 vs 无画像""真记忆 vs 虚构"。
- **限制**：固定"小影"温柔人设、只有 3 轮、合成；容易培养"学姐腔"；不能代表关系中的负面/冲突/边界；不是真实记忆机制验证。

### 明确不推荐作为"情绪/本能训练主料"的

- **Muice**：CC-BY-NC、动漫人设、可能含偏见/辱骂、仅 10.7% 多轮——最多做过滤后的短风格探针，不进主训练；不能用于 F13/F16/F17。
- **roleplay-chinese**：MIT 但 AI 角色扮演、繁体、易"加戏"；最多低权重补 F05/F01/F10 的玩法/角色多样性，需大量过滤；不能当情绪真值。
- **chinese_fineweb_edu**：通用文本，非对话；只做通用语言保持/回放（5–15% token）与统计背景，不做情绪目标。
- **CPsyCounD**：可做 <5% 补充，但 CC-BY-SA 与咨询报告体；不作主力。

---

## 5. 使用建议（与 PLAN 衔接）

### 5.1 数据角色分配一览

| 语料 | 训练：行为/对话 | 训练：风格/多样性 | 训练：通用保持 | 评测（held-out） | 许可/风险级别 |
|---|---|---|---|---|---|
| SoulChat | **主**：按主题抽样（婚恋/情绪/人际/家庭优先） | 中（共情风格，需压咨询师腔） | 否 | 主题留出对话 | 研究-only；PII 风险中 |
| PsyDT | **辅**：长程关系/情绪（≤20–25% 对话样本） | 中 | 否 | 官方 test 仅 in-domain；另留主题 | Apache 元数据；合成；test 同源 |
| CounselTrajD | **行为目标/长程轨迹**：弱标签、采样、辅助头 | 中 | 否 | 长程轨迹/行为分布 | 源混合 CC0/Apache/SA；合成标签 |
| CPsyCounD | 小比例补充（<5%） | 低 | 否 | 小规模 held-out | CC-BY-SA；合成 |
| TreeHoleEcho | **不训练** | 否 | 否 | **主 held-out 微评测** | Apache 元数据；小；无 README |
| MindEcho | 极低权重/不用 | 低（仅温暖风格） | 否 | **被看见/个性化评测** | Apache 元数据；合成；固定人设 |
| Muice | **不主训** | 仅过滤后短风格探针 | 否 | 可选风格对照 | **CC-BY-NC**；偏见/辱骂风险 |
| roleplay-chinese | 低权重补 F05/F01/F10 | 中（需筛日常/去戏剧化/转简体） | 否 | 可选角色语气 held-out | MIT；AI 生成；加戏风险 |
| chinese_fineweb_edu | 否 | 否 | **是**（通用回放） | 通用能力回归（非情绪） | 旧 v1；许可待复核；通用领域 |
| `scenarios_v0.jsonl` | **不训练**（test 封存；dev 仅校准评审/阈值） | — | — | **主受控评测** | 本实验自撰原创合成 |

### 5.2 体量/采样参考（按现有 stats 粗算，非实测训练量）

- SoulChat 258,353 段、~1.998 亿字符、均值 773 字符/段 → 取 10% ≈ 25.8k 段 / ~2,000 万字符；取 4% ≈ 1.03 万段 / ~800 万字符。中文 token 数约与字符同量级（Qwen BPE 约 0.6–1 token/字，需实测）；**建议第一轮先 5k–20k 段**，看验证/过拟合再扩。
- PsyDT train 4,760 段、1,122 万字符（含 system 351 万）；全量 1 epoch 量级不大；可用 2k–4k 段配合 SoulChat。
- CounselTrajD 10,964 段、4,220 万字符、95.9 万消息；极长——切窗（如每窗 ≤8–16 轮）使用，不要整段塞上下文。
- CPsyCounD 3,134 条 / 219 万字符；roleplay 22,424 条 / input 880 万 + output 112 万 + system 433 万字符；FineWeb 600,000 行 / 8.83 亿字符。
- 任何"总 token / epoch / 时长"都要等训练脚本实测；本文件只给字符体量，避免伪精确。

### 5.3 清洗/去重/留出清单（训练前必做）

1. **许可隔离**：研究-only 语料（SoulChat、Muice、possibly FineWeb v1）单独目录/清单；不打包再分发；产品化前换/重谈。
2. **去重**：SoulChat 内部精确去重（已 0.057%）；SoulChat vs PsyDT vs CounselTrajD vs CPsyCounD 之间做文本/对话级近似去重（MinHash/SimHash/最长公共子串/前 N 轮指纹）；**CounselTrajD 与源库重叠最重**；去重后再划分 train/val/test。
3. **按对话/来源分组划分**：不按单条消息随机切；同一对话/同一来源不可跨 split；PsyDT 官方 test 整文件留出；SoulChat 可留出 1–2 个完整主题做 OOD；CounselTrajD 按 `source_id` 分组。
4. **过滤**：`性心理`/明显色情/暴力/违法/自伤方法细节/辱骂/歧视/真人 PII；SoulChat 已过滤约 9 万但非零风险；roleplay 过滤虚构暴力/未成年/性；Muice 过滤偏见/辱骂。
5. **风格清洗**：去除 system 中"你是心理咨询师/小影"等身份强加（或保留但产品 prompt 要匹配）；去除 `<think>`；去除过长模板/重复句；roleplay 转简体并去舞台说明；统一中文标点/空行。
6. **行为抽样标注**：每库抽 30–50 条，人工核对主题/情绪/关系/安全/风格，并试标 16 家族弱标签，估计覆盖与噪声；至少对 F03/F09/F11/F12 做分层检查；对 F04/F05/F06/F13/F14/F16 统计真实可用样本，若不足则在 PLAN 中显式标注"不支持"而不是硬编。
7. **不要混淆**：不要把 TreeHoleEcho 的"绝望"标签当危机训练；不要把 Muice 的"撒娇/占有"当健康依恋样本；不要把 roleplay 的夸张当情绪强度 ground truth；不要把 SoulChat 的"咨询师建议"当日常聊天目标。

### 5.4 语料与场景的互补关系

- **语料**提供：自然语言分布、多轮行为统计、共情/建议/关系话题的"语感"、长程轨迹与 dialogue act。
- **场景库**提供：受控的行为目标、反例/边界、状态对照、盲评口径、关系阶段/强度覆盖。
- 语料没有的（F06/F14/F16 等）不能靠"在场景上训练"解决（会教成背 rubric/演戏）；要么补数据（含采集/角色/合成偏好对），要么先只做"评测暴露缺口"，在报告中诚实标注"当前不可用/未覆盖"。**场景库 v0 不参与训练**（见 PLAN §3.5 与 §6）。

---

## 6. 参考文件

- `experiments/exp1_third_layer_blackbox/DATA_CARDS.md`、`SCALING_PLAN.md`
- `experiments/exp1_third_layer_blackbox/data/stats/all_corpora_stats.json`、`extra_corpora_stats.json`、`chinese_fineweb_edu.json`
- `experiments/exp1_third_layer_blackbox/data/cards/readmes/*.README.md` / `*.meta.json`
- `experiments/exp4_real_tokens/data/READ_ME_REAL_TOKENS_v1_512.md`（512 token / 2,369 边，SoulChat 前 12,000 段；本研究只参考、未改）
- 本目录：`PLAN.md`、`BEHAVIOR_TAXONOMY.md`、`scenarios_v0.jsonl`、`tools/score_behavior.py`
