# exp21 M6 评测 PLAN（先定协议再跑；2026-12-18）

> 任务：把 M6（涨落机制遗忘 / 弦上上下文召回 / 冥想与持续独立思考触发概率）做成「现在就能跑基线、机制完整后可直接接 exp17/exp19/exp15/exp18 重跑」的评测套件。
> 依据：`docs/design/EVAL_FORGETTING_RECALL_MEDITATION_PLAN.md`（必读）；用户 20:10 口径：实验阶段 unfiltered（exp9 exp_full），开源不做，打包暂缓，运行时不反传，黑盒优先，<3B，8GB。
> **写入仅限 `experiments/exp21_m6_eval/`**；只读 product / exp7/9/11/12/13/15/17/19 / docs；不删文件；**CPU-only，不加载 Qwen、不占 GPU**；CPU ≤2–3 workers（本实验串行/最多 2 进程）。

## 0. 诚实边界（先写死）
- 当前手写场（v0 128 / 512 sparse）的 vocabulary 是 128/512 个心理咨询域 Qwen token：**人名、食物、日期、地名等基本 OOV**。所以本实验能测的是「**场状态信号保留 / 事实锚点 top-k 命中**」，**不是 Qwen 生成召回**，也不是「弦即上下文」已达成。
- 产品 `idle_self_talk` **尚未实现**（默认 false）。本实验测的是「越阈触发概率 / 候选触发过程」+ 未来 auto-thought 链的测量接口与模拟；**不是已实现自言自语**，更不宣称自由意志/意识/真实遗忘。
- test 封存：合成集 dev 80 / test 80，test 只最终评估、不用于调参/选 checkpoint；自然探针只用 `exp_full/val`，不用 test 训练/调参。负结果保留，不为好看调参。

## 1. 数据（CPU）
1. **遗忘/召回合成集**（`data/forgetting_recall_synth.jsonl`，160 条，dev/test 各 80，不训练）：
   - 4 类事实 name / pref / plan / entity 各 40；age=1/2/4/6/8 轮（每类每 age 8 条）；seen/unseen；否定/极性（“不吃香菜”“不喜欢熬夜”等）；同轮多事实；复习一次（中途重复）；相似干扰（other-person distractor）与旧/新冲突；改写问法（direct / paraphrase / indirect）。
   - 每条含：fact_type / fact / aliases / expected_polarity / age / effective_lag / review / interference / seen / question_style / gold / history / current / field_anchors / anchor_kind / provenance。
   - 字段与 exp17 `eval_protocol.py` 兼容（history/current/fact/aliases/gold/fact_type/pool），另出 `*_seen_only.jsonl` 供 recall 指标直接使用。
2. **自然多轮召回探针**（`data/natural_recall_probes.jsonl`，目标 ~50 条）：
   - 复用 exp15 冻结的 35 条 val 探针（只读；去 A 生成原文）+ 从 `exp_full/val` 中与 exp15 不重叠的对话按规则补抽显式自我披露事实（risk_flags=[]，排除自伤/危机关键词，记录 provenance/id）。
   - 只取所需字段；报告只贴聚合与脱敏样例；不做安全评测、不进训练。
3. **触发实验配置**（`data/trials_meditation.json`、`data/trials_forgetting.json`、`data/trials_recall.json`）：seed 列表、idle ticks、conditions、阈值、冷却/链参数、profile/旋钮快照、auto_thought_experiment=false 等。

## 2. 遗忘/状态信号基线（CPU，手写场 v0 128 + 512 sparse）
- 只读 import 产品 `surge_chat.field_backends`（`PYTHONDONTWRITEBYTECODE=1`、`CUDA_VISIBLE_DEVICES=""`），不写产品 state/logs；每 item 新建 backend，按 `field` 配置默认 drive=20 / settle=20 / strength=3.0 / meditation=True。
- 无 Qwen tokenizer：驱动用产品 `_match_field_tokens` 的 raw_text 子串回退匹配（`pieces=[]`），报告明确标注。
- 逐轮 ingest 用户消息（assistant 不 drive）；特殊轮：fact / review / distractor / correction。每轮后记录目标锚点（及干扰锚点）的 a / s / u / recall_p / phi / psi / top-k 是否命中 / rank；支持逐 tick 记录（只对子集）。
- 指标：锚点覆盖率（按类型/锚点种类）、a/s 保留（原始与相对 post 值）、recall_p、top-k 命中率、top-k 事实槽占比、后 cue top-k 命中、effective_lag 曲线、复习增益（同末次提及滞后配对 + 同 age）、干扰代价、冥想 tick idle 衰减（meditation on/off）、跨重启（export_state/load_state 续跑）一致性。
- 事实 token 定义：`field_anchors`（内容锚点；名字为 OOV→空；entity 可能只有角色锚点 `anchor_kind=role`，如实分层报告）。**明确不把“文本历史”当弦状态**：本实验 fixture 不裁剪历史，只测场状态；文本历史召回留给 Qwen/A 对照。

## 3. 弦上召回准确度（先 CPU 可做部分 + 打分器 + 条件接口）
- 实现 `recall_scorer.py`：strict/alias 召回、极性正确率（否定词窗口规则）、错答/幻觉（关键词启发式 + 不记得/不知道拒答分流）、干扰项误答；可选 reply NLL / fact-span NLL（外部 Qwen 传入）；配对 bootstrap 95% CI；含自测。
- 实现条件接口与 CPU 可做的 B128/B512 近似（手写场 top-k token 作为文本前缀提示的未来 prompt 构造），明确 B 基线不等同 D；A/C 条件构造；D / D_shuf / D-fast / D-slow / D-fast+slow 留适配层，接 exp17 `StringEngine`/`eval_protocol`（文档给出命令）。
- 本阶段实跑：锚点保留/检索命中/top-k 事实占比 + 打分器自测 + 自然探针词表覆盖率；**不跑 Qwen，不产出生成召回数字**。

## 4. 冥想 / 持续独立思考 / 自发思考触发概率（CPU 协议基线）
- 操作定义（功能，不宣称意识）：冥想=无用户消息时场自行 tick（meditation on/off 对照）；自发思考候选=每 tick 由状态读出的 `p_speak=speak_prob(max a)`、`p_recall=recall_prob(max a)` 达到阈值/伯努利候选触发（实验开关 `idle_self_talk` 未实现，模拟层独立标注）；持续独立思考链=候选触发后经冷却/链窗口形成的连续触发链（未来 auto-thought 接口模拟，非产品已实现）。
- Trials：2 backends × 12 seeds × 1000 idle ticks（idle/med on、seed 充电+med、idle/med off、受消息后+med；部分 8 seeds × 600 ticks 跨重启对照）；阈值 τ_speak ∈ {0.5, 0.8, 0.9, 0.99}、a_max≥speak_theta(1.1)、p_recall 阈值；受消息/seed 条件用固定 in-vocab 种子句。
- 记录每 tick：t、a_max、a_mean、p_speak、p_recall、越阈标志、top1/top-k；每 trial 汇总：越阈率、候选触发率（Bernoulli）、首次点火时间、间隔分布、链长/链概率（cooldown/window/max_chain 参数下）、重复/发散状态代理、空转时长；CI：二项 Wilson + seed 级 bootstrap。保存逐 tick 日志（.jsonl.gz）与汇总 CSV/JSON/MD。
- 敏感性：阈值、冥想 on/off、seed vs idle、受消息后；profile/旋钮记录默认值，不改产品参数、不做大网格。

## 4.1 执行后补记（2026-12-18 20:50；按 lead 20:40/20:43/20:46 新口径调整）

- **实际运行规模**：S1 3 seeds（v0 5 项 / sparse 67 项）；S2S3 15 项（v0 5 项）×3 条件×2 seeds；S3c 24 项（v0 3 项）×2 seeds；S4 6 项 sparse / 6 项 v0 同伴（1 seed）；S5 4/2 项；v0 同伴 S1 20 项×3 seeds、S2S3 16 项×3 条件×2 seeds；触发 `idle_med`/`seeded_med` 10 seeds×800 tick、`idle_nomed`/`post_msg_med` 8 seeds×600 tick、restart 8 seeds×600（300+300）；单进程 CPU，总耗时约 12 分钟（含一次修复后重跑）。
- **修正**：① 逐 seed 覆盖 tick 日志 → 改为按 backend×condition 累积写；② restart gz 提前关闭 → 修正；③ 相似干扰项与目标锚点重叠造成伪 boost → 改为同极性/不相交锚点与别名并加断言，重跑 S2S3 与 v0 同伴 S2S3；④ `select_balanced` 改为跨 age 均匀取样。
- **20:40/20:43 人类遗忘曲线口径**：不建 FSRS/ForgettingL3 公式模拟当机制/评测主体；新增**涌现遗忘协议** `tools/emergent_forgetting_eval.py` + `data/human_curve_probes.jsonl` + `data/trials_human_forgetting.json`（延迟点 0/1/3/8/20 轮 + 真实秒点列表；Ebbinghaus 仅事后形状；review/间隔/干扰/重复/情绪/idle/swap_p0=0/flat-swap；swap、C 边、邻居、相位、再激活、慢迹）。真实 20min/1h/1d/6d/31d 与 savings/再学节省、高注意干扰、多间隔复习留待 StringCore/Qwen/墙钟窗口。**未做公式模拟当结果。**
- **文献核对**（lead 20:46）：Ebbinghaus/Murre & Dros 是 savings/n=1/无意义音节，不作为自由回忆目标；Wixted 干扰、Cepeda 间隔、Fusi/Benna 异质时间尺度、Anderson & Schooler 频率先验已写入限制与后续协议；手写场未观察到竞争性干扰，需机制完整后加强操纵。
- **触发基线诊断**：v0 idle p_speak 0.202、p≥0.5 tick 18.1%、accepted 24.4/1000 偏高，待机制完整后调；`idle_self_talk=false` 默认保持；no-med 实际越阈 0%；候选含 0.01 地板不得当触发。

## 5. 交付与后续
- `README.md`（使用/复现/数据卡）、`REPORT.md`（中文人话：定义/协议/数字/表/局限/待接项）、`data/`、`tools/`、`results/`、`logs/`、`samples/`。
- 后续接 exp17/exp19/exp15/exp18：给出 `eval_protocol` 命令（A/C/D/D_shuf/D_fast_only/D_slow_only/D_no_behavior）、B128/B512 重放、Qwen 生成与 NLL 的驱动命令/接口；结果等 GPU 窗口与机制就绪后补跑，**不以本 CPU 基线替代完整机制结论**。
