# 角色纠偏后 slow 设计草案 — 慢变量学“语气 / 底层欲望 / 情绪 / 长期关系”，不学内容

> 状态：**设计草案，未实现、未训练、未动 product**。日期 2026-12-18 22:35（用户 22:32 角色纠偏后）。
> 触发：用户明确“**说话造词组句是底座该干的事；语气、底层欲望、情绪是 slow 该干的事**”。exp27 的 content 方向（reply NLL + gold reply embedding probe + shuf-NLL + 事实/内容）在 step 1425 被 root 终止；旧代码/ckpt/日志保留为工程与负结果存档（见 `README.md`/`REPORT.md` 顶部停训说明），不再继续 content 训练。
> 本文只回答：slow 应该学什么、怎么标签、怎么训、怎么评、哪些 exp27 工程经验可复用、先跑什么小实验。

## 0. 一句话
把 slow 从“**内容/回答适配器**”改成“**慢变量状态**”：h_t 只承载跨轮持续的语气倾向、情绪/关系状态与底层驱力，读出头只负责把 h_t 变成**语气/态度控制**（soft prefix 或行为头输入），内容、事实、措辞全部交还 fast 弦（检索/记忆）与冻结底座 Qwen；训练/评估目标改为 affect/tone/drive 弱标签、时间连续性与事件响应、生成语气的可测变化，**不再以 reply NLL、fact recall、gold reply embedding、Slow−SlowShuf 内容 NLL 为主指标**。同时强制做**内容泄漏反向检查**：slow 若还能预测事实/内容，说明又学歪了。

## 1. 角色边界（先定清楚，避免再次训错对象）
| 模块 | 负责 | 不负责 |
|---|---|---|
| 冻结底座 Qwen | 组词、句法、知识、把语气控制“说成人话” | 不承担长期情绪/关系状态记忆 |
| fast 弦（MS-Ctx / 检索/场） | 内容、事实、上下文、可复述信息 | 不负责“她现在是什么情绪/想靠近还是想退” |
| **slow（本轮重定义）** | **语气倾向 tone、情绪 affect、底层欲望/驱力 drive、长期关系状态 relationship；跨轮/跨时段的慢动力学** | **不负责事实召回、不负责选答案、不负责直接生成内容** |
| behavior head（exp18/规则） | 离散动作/策略选择（主动/克制/修复/撒娇/边界） | 不替代连续慢状态；slow 给 drive/affect 特征，behavior 做动作决策（后续可接） |
| 安全/护栏 | 危机、伤害、第三方的确定性策略 | 不被 slow 情绪/欲望覆盖；slow 不得降低安全策略 |

- “语气”是**表达方式**（温度、软硬、俏皮/挑逗、直接/含蓄、黏/克制、共情、长短、语气词/昵称/emoji 倾向），不是“说什么内容”。
- “底层欲望”不是“真实心理/意识”，而是**可观测的行为倾向弱标签**：想靠近/求安慰/想照顾/想逗/想保持自主/想修复/想被注意等；报告时必须称“drive 倾向/弱标签”，不宣称读心。
- “情绪/关系”是 slow 的**内部状态变量**，不是人设标签本身；人设/人格参数由产品配置/系统提示/行为规则提供，slow 只学其随对话的慢变化（例如亲密度/张力/安全感/想念）。
- 时间尺度：无墙钟时间戳时只以“轮/消息”计；不写秒/天/遗忘曲线；产品 idle tick 的时间标定另做，不在本实验偷换。

## 2. 旧 exp27 错在哪（一句话复盘，供避免重犯）
exp27 用 `NLL_own + state-probe(预测 gold reply 均值嵌入) + shuf-NLL margin + q-dropout` 训 slow 读出 → 本质上在训“**用慢状态补内容/回答**”。训练 1425 步时 dev 内容 NLL 从 3.15 降到 2.29，dev mean gap（shuf−own，正=own 更好）升到 +0.0136（自然 +0.0426），说明它确实在学“让回答更好/更贴合 gold”，但：
1. 这抢了 fast/底座的工作，Slow−SlowShuf 优化得越好，越说明 slow 在当内容适配器；
2. 事实/内容对错与“语气/欲望”无关，reward 信号不监督角色目标；
3. 14M 读出头主要容量在 W_slots 6×2048（把状态映射成内容前缀），学到的偏差易是样本特异性内容/风格模仿，而非可解释的慢变量。
→ **保留为工程基线与负结果，不把 content ckpt 当 slow 角色版，也不建议替换产品。**

## 3. 慢变量定义与弱标签体系（先小后大，可迭代）
### 3.1 分层变量（建议第一版 4 组，约 20 个维度；label ∈ [0,1] 或 [-1,1]）
| 组 | 变量（示例） | 观察来源（弱标签） | 时间尺度预期 |
|---|---|---|---|
| A. 情绪 affect | valence（愉悦−低落）、arousal（激活）、tenderness/soft（柔软）、tension/irritation（紧绷/恼）、sadness/loneliness（低落/失落）、playfulness（玩心）、security（安全感）、anxiety（不安） | 用户/助手文本情感词、语气词、标点/emoji、句长；LLM teacher 弱标注；少量人工校准 | 最短 0.25–4 轮 |
| B. 语气 tone（助手回应的表达倾向） | warmth（暖）、softness（软/哄）、playfulness/teasing（俏皮/逗）、directness/assertiveness（直/硬）、restraint/brevity（克制/短）、empathy（共情）、clinginess（黏/撒娇）、formality（客套） | 实际助手回复的表面特征（句长、问句、感叹、语气词、昵称/称呼、emoji、重复、祈使/建议比）+ teacher 弱标；**独立 judge 不复用同一规则** | 0.5–8 轮 |
| C. 底层欲望/驱力 drive | approach/closeness（想靠近）、reassurance（想被安抚/确认）、care/protect（想照顾）、play/tease（想逗）、autonomy/boundary（想保有自我/设界）、repair（想修复）、attention（想被看见）、withdraw（想退/冷处理） | 对话事件 + 下一轮用户/助手行为弱标（如“求确认/撒娇/道歉/转移/拒绝”）；LLM teacher 给弱标签 + 人工校准；**无 ground truth，只作倾向** | 1–16 轮 |
| D. 关系状态 relationship | trust、familiarity、closeness、safety、tension、longing/missing、dependence–autonomy 平衡 | 事件序列（赞美/批评/冲突/道歉/修复/逗/边界/自我暴露/长间隔）+ 对话历史平滑弱标；可有角色设定目标曲线但**不写公式** | 4–128 轮（长期） |
- 事件轴（作为 state 输入而非输出）：praise 夸赞、criticism 批评、conflict 争执/攻击、apology/repair 道歉/修复、tease/play 逗/玩、care_request 求照顾、boundary 拒绝/设界、self_disclosure 自我暴露、neglect_gap 冷落/长期无互动、crisis 危机（单独安全层，不进 slow 训练目标或只做负样本）。事件可由弱规则+小分类器从文本打标；允许噪声，后续校准。
- 每个 turn 至少标：user 的 A/C、assistant 的 A/B/C；D 作为慢状态级标签（可每轮弱标或每 N 轮/会话末标）。**不标 fact/gold 内容**。

### 3.2 标签怎么来（弱监督 + 少量人工校准；不硬说 ground truth）
1. **规则/词典特征**（便宜、可解释）：情绪词/语气词/emoji/标点/句长/问句比/称呼/道歉/感谢/拒绝词/夸赞词；输出特征与初步标签。
2. **冻结 Qwen 文本嵌入 + 线性/小 MLP 弱标注器**（0.1–0.5M，训练后可作为线上弱标签器；或直接用 LLM teacher 离线标，不部署）：给每轮文本打 A/B/C/D 弱标签；保留置信度；与规则一致性检查。
3. **LLM teacher 弱标**（离线，可选 Qwen 本地/外部；提示里只给对话历史与本轮文本，要求按 rubric 打连续分 + 证据短语；**禁止让它猜事实答案**）。不同 teacher 抽 100–200 轮做一致性；与人工标注比。
4. **人工校准集**（建议 128–200 轮，覆盖：日常/亲昵/冲突/修复/冷淡/长间隔；标注者盲于模型）：估计规则/teacher 的 MAE / 方向一致性 / Cohen κ；**评估 judge 用独立来源**（人工为主、另一 teacher 或规则为辅），至少不用同一规则既训又评。
5. 弱标签与“真实情绪”不同：报告用“弱标签可预测性/一致性”，不宣称真实读心；标签噪声上限要写清。
- 数据来源：现有自然对话（SoulChat/心理/roleplay 等）+ exp25 `synth_plus`（19 轮长历史）+ exp25 `train_mix` 中新源 roleplay/心理向对话（需先看去污/许可；本轮不直接开训）。按 **dialogue 分组切分**（不是按 turn），且与既有 eval/test 不重；先不碰产品/用户真实数据。
- 长程：现有对话 16–19 轮；先用 8/16 轮 horizon；32/64/128 轮可后续用多会话拼接/角色扮演长对话（必须单独标注为合成长程，不与真实混淆）。

## 4. 模型结构：保留接口，换掉“内容读出”的角色
### 4.1 两个子模块（可合在一个 ckpt）
1. **慢状态编码器/动力学** `h_t`（可复用 exp27 的 `SlowL3Model` 骨架，但**收窄、内容解耦**）：
   - 状态：建议先 **8–10 通道 × 48–64 维 = 384–640**（不必 12×128=1536；affect 变量低维，过大易记内容；容量由 pilot 定）；τ 8–12 档 log-spaced，覆盖 0.25–128 轮（保留 exp27 的 12 档/可学 τ 配置作为对照）；τ 可学、单独 param group（exp27 实测 10× lr 有效：step1350 从 0.25–128 移到 0.34–52 轮、出现重排）。
   - 输入 `x_t`：**不直接把原始内容 token 灌进 readout**。建议：
     - 冻结 Qwen 2048-d 池化嵌入 → 小型 affect/tone 编码器（2048→128→K 维，~0.3–0.6M；用 3.1 弱标签预训练/联合训练），得到“情绪/语气特征”；
     - 拼上显式事件特征（praise/criticism/conflict/repair/tease/care_request/boundary/self_disclosure/neglect_gap 的弱概率 + role + 轮内/间隔标记）；
     - 可选小文本残差（低秩 16–32 维，受内容对抗约束）；默认关，先验证纯 affect/event 输入。
   - 递推：复用 exp27/exp19 的 gated multi-timescale 更新（K 通道，α=1−e^{−1/τ}，gate/candidate）；τ 可学；不手写衰减曲线。
   - 输出：`h_t`（慢状态）；可选 `delta_t`/事件响应量。
2. **读出/控制头**（两路，分别评估）：
   - **语气软前缀**：`prefix = W_slots GELU(W_up([h_t; q_affect])) → 6×2048`，保持 exp17/product `SlowL3Runtime`/`readout` 接口不变（**输出 6×2048**）。`q_affect` 是当前用户消息的 affect/tone 特征（不是内容 query）；前缀只作为语气/态度控制，**不与内容 NLL 联合训练**。
   - **状态摘要/行为接口**：`state_summary(h_t)` → 低维情绪/驱力/关系读数，供 exp18 behavior head / 产品 persona 读（后续对接，不在本实验改 product）。
   - 读出容量：建议先 1–3M（q_dim 128–256、readout 256–384），不沿用 exp27 的 11M W_slots；如果语气控制需要更大容量，再由 pilot 放宽；部署参数目标 <10M（先 3–6M）。

### 4.2 关键：防止 slow 又学回内容
- 去掉所有 content 目标：**无 reply NLL、无 gold reply embedding probe、无 shuf-NLL、无 fact-span loss、无 NLL 选 best**。
- **内容泄漏反向测试**（每个 ckpt 必跑）：训练只读探针（不部署）从 `h_t` 预测 (a) gold reply 均值嵌入（cos/R²）、(b) fact token 是否/是什么（线性探针/分类）、(c) 下一轮内容主题；对照 shuffled h / zero h / 当前用户文本。**目标：slow 的内容探针不显著优于 shuffled/当前文本基线**；若显著，给 h 加低秩瓶颈或对抗惩罚（梯度反转），并报告。
- 输入侧尽量 event/affect 摘要化；readout 输入 `q_affect` 而非原始内容平均池；若保留文本残差，需消融证明不是内容通道。
- 输出前缀与内容 NLL 的关系：只做**内容保持 guard**（同一内容 prompt 下，Slow 前缀不得显著降低事实/内容正确率或提升内容 NLL 超过小阈值），不做优化目标；guard 失败→回退。

## 5. 训练目标（分阶段，不一步到位）
### Stage 1 — 状态动力学（不接 Qwen 读出；便宜，先验证“slow 真的在学情绪/欲望/关系”）
- 数据：turn 序列（按 dialogue）；输入 `x_t`（affect/tone 弱特征 + 事件 + role；不含 gold 内容）；目标：
  1. **下一轮预测** `L_next`：用 `h_t` 预测第 t+1 轮 user 的 affect/drive 弱标签、第 t+1 轮 assistant 的 tone/drive 弱标签、关系 D 的下一窗弱标签。MSE/BCE（mask 缺失；按标签可靠度加权）。要求 `h_t` 比“仅当前用户文本/上一轮标签 persistence”更强（否则慢状态无增量）。
  2. **当前轮读出** `L_cur`：h_t 对当前 turn 的 affect/tone/drive 弱标签的读出（仅训练 probe/辅助，不作为部署必需；防止 h 只学预测而忽略当前）。
  3. **时间连续性/惯性** `L_dyn`：`h_{t+1}` 应由 `h_t` + 事件预测（latent transition 小 MLP；一步预测误差）；`||h_{t+1}−h_t||` 在无事件/中性轮受惩罚、在有事件轮允许变化；**事件响应方向**用弱标签约束（praise→valence/tenderness↑；criticism/conflict→tension↑、valence↓；repair→tension↓；tease→playfulness↑；neglect_gap→longing/uncertainty↑——方向先作为可检验假设，不写死死公式；报告是否成立，不成立就改/删）。
  4. **正则**：`L_reg = λ_norm·||h||² + λ_rank·(有效维惩罚/低秩)`；dropout/q-dropout 不用于内容，而用 **label/turn dropout**（随机遮住某些弱标签/事件，逼 h 从上下文推断并保持连续）。
- 最优选择：按 next-turn 弱标签验证（MAE/AUC）+ 连续性 + 内容泄漏探针；单 seed 起步。
- 预算：状态模型 <2M；数据 100k–1M 轮；CPU 可先跑小规模；GPU 单卡 5–10min 可跑多 epoch（无需 Qwen 前向，若特征已缓存）。

### Stage 2 — 语气读出（让 h 影响生成语气，但不碰内容正确性）
- 目标不是“下一 token 内容”，而是“**回复的语气属性**”。两条路线，先并行小试：
  - **路线 A（teacher-forced tone probe，便宜，复用 exp27 工程）**：冻结 Qwen；对训练对话的 assistant gold 回复做 teacher-forced 前向（可用 exp27 cap：target 64 / prompt 192 / batch 2 / peak ~5.8GB / 0.37s/step 经验，见 §7）；在 Qwen 最后一层隐状态上挂**独立语气探针**（冻结或训练）预测该回复的 tone 弱标签（warmth/softness/playfulness/directness/empathy/restraint 等）；`L_tone = Σ BCE(probe(hidden(prefix_θ, prompt, gold)), tone_label)`；**不加 NLL、不加 fact loss**；梯度只经 tone 探针回 prefix/readout/slow。可选 `+ λ_consistency·L_state`（Stage 1 状态预测/连续性，保持 h 不漂）。
    - 风险：prefix 可能只“骗探针”而不改变真实生成；故必须用**独立 judge** 评生成结果（路线 B/评估），不能只看探针分数；探针与 judge 分离（不同模型/规则/人工）。
    - 内容 guard：同一批 prompt 下，Slow 前缀 vs 无前缀的内容 NLL/事实 recall 不得显著变差（只做 guard）。
  - **路线 B（生成式语气目标，贵但直接）**：对一批固定内容 prompt 生成 32–64 token；用独立语气分类器/judge 给分；用 best-of-N/REINFORCE/偏好对（同一 h，好语气 vs 坏语气）更新 prefix；只更 prefix/readout（冻结 slow 或小 lr）。GPU 成本高（生成 32–64 tokens × 多 prompt × 多条件），先小样本 24–32 prompt × 2–3 条件 pilot；是否值得由 A 的生成泛化决定。
  - 语气控制对照：`no prefix`、`Slow(h_own)`、`SlowShuf`、`SlowZero`、**显式语气 prompt**（“用更温柔/俏皮的语气说”等）——显式 prompt 是强基线；必须证明 slow prefix 有增量或更细腻（如随 h 连续变化、跨轮保持、不需用户显式要求），否则应老实说“显式语气提示更简单有效”。
- 生成评估：固定**内容中立/多类内容** prompts（held-out 自然对话 current，不含需要事实记忆的题；或统一内容请求）；每条件多条/固定 seed；judge：
  - 自动：独立 tone 分类器（与训练探针不同来源）+ 表面风格指标（温度词、句长、语气词、反对/顺从、称呼、emoji）+ 内容保持检查；
  - 人工盲评（建议 32–48 对，Slow vs 基线/Shuf）：哪句更符合当前情绪/关系、更自然、不油腻/不操控；不许只报自动分。
  - 一致性：同 h 下多次生成 tone 分布是否稳定；不同 h（事件后）是否可复现地朝预期方向移动。
- 选 best：按 **tone 目标命中 + 人工/独立 judge + 连续性 + 内容 guard**，**不按内容 NLL**。

### Stage 3 — 底层欲望/关系与行为（后续，先不抢跑）
- drive 读出 → 与 exp18 behavior head / 规则动作的接口：slow 输出 drive/affect 特征，behavior 决定动作；评估 drive 预测下一轮行为倾向的 AUC/校准、与动作一致性；不要用规则写死 drive。
- 关系 D 长程：8/16/32/64/128 轮 horizon；事件响应与恢复；不写曲线；不宣称人类遗忘。
- 安全/边界：危机/伤害/第三方策略不被 slow 覆盖；不奖励黏人/依赖/操控；对“底层欲望”输出做安全评估。

## 6. 评估协议（完全替换旧 NLL 主判定）
### 6.1 主指标
1. **慢状态预测力（next-turn）**：从 `h_t` 预测 t+1 的 user affect/drive、assistant tone/drive、关系变化；对比：
   - P0 上一轮 persistence；
   - P1 仅当前用户消息 + 本轮文本（无慢状态）；
   - P2 fast 内容状态（若可用）；
   - P3 slow h（own） vs SlowShuf vs SlowZero；
   - P4 显式事件/规则和；
   - 指标：MAE（回归）、AUC/AP（二分类）、校准误差；按 dialogue 分组 bootstrap 500；报告 Δ 与 CI；至少一项（affect 或 tone 或 drive）显著优于 P0/P1 才算“slow 有增量”。
2. **时间结构**：h 的自相关/有效时间常数；τ init/final（是否学动/重排/塌缩）；事件响应（praise/conflict/repair/tease 后 Δh、Δlabel 方向/幅度）；中性轮平滑度；长 horizon（8/16/32/64）预测衰减；有效维度（PCA）与塌缩；**不做曲线公式拟合**。
3. **语气影响（生成）**：Slow 前缀相对无前缀/Shuf/Zero/显式 prompt 的 tone 变化；独立 judge/人工偏好；内容 guard（事实/内容质量不降）；安全性（危机回复不变差、不操控/不依赖）。
4. **内容泄漏反向指标**（必报）：从 h 预测 gold reply 嵌入/fact/主题的探针分数 vs shuffled/current-text；目标接近基线；若显著高于基线 → 角色又偏了。
5. **消融**：单 τ vs 多 τ；事件输入 vs 纯文本；affect 特征 vs 原始文本残差；τ lr；L_dyn 有无；前缀 vs 显式 prompt；state-only vs query-only；大 readout vs 小 readout；seed≥2（若预算）。
### 6.2 与旧结论的关系
- 旧 exp27 的 `Slow−SlowShuf` 内容 NLL、`Slow−SlowZero`、`Slow−Fast`、`FastSlow` **不再作为 success 指标**；最多作为“内容未泄漏/内容保持”的反向 guard：**若 Slow−SlowShuf 内容 NLL 仍显著为负，反而要警告 slow 在当内容适配器**（与旧目标相反）。
- 旧 exp23/exp27 的 NLL 数字只作工程基线；不混入新结论。

## 7. 可复用的 exp27 工程经验（已实测）
- **清理后边界**：按用户指示，`data/train_mix.jsonl` 与多余 ckpt（step600/1200/last/best_gap/fake）已删；仅保留 `checkpoints/slow_scale_seed20261218.pt`（错误方向文物）+ 日志/结果/数据卡记录。新设计**不依赖这些已删数据/ckpt**：可复用代码/日志/bench/显存与 τ 经验；数据/标签需按 §3 重新构建；旧 ckpt 不作 affect 初始化或产品候选。
- 数据/训练封存：新目录、不改 product、不读封存 test、单 seed、ckpt 自带 config/state、aux probe 不部署；`src/test_slow_l3_state.py`/`test_compat.py` 可改 state_dim/新 ckpt 复用；`make_manifest.py`/`summarize.py` 框架可复用（换指标）。
- 显存/速度（实测）：cap target 64 / prompt 192 / 慢历史 16 msgs×64 tok、batch 2 → **0.37 s/step、peak_alloc 5.83GB、reserved ~5.9GB、nvidia 约 7.0GB（free ~1.0GB）**；batch 4 不可行（peak_alloc 7.43GB、used_total 8.0GB、free 0、步时 5–10s 抖动/超 7.2GB）；batch 3 贴满（peak 6.71、used_total 8.0、free 0）不优先；**优先 batch 2**。
- τ 可学：单独 Adam group（lr×10、eps 1e-10、warmup 60）在 1350 步内把 τ 从 0.25–128 轮移到 0.34–52 轮并重排 → 新设计可沿用；但仍需报告是否塌缩/重排。
- 训练循环：deadline/peak guard、best/last/中间 ckpt、content-first dev 选 best、每步 token 统计、日志格式、fake CPU smoke、pair-disjoint 过滤（603 行）与 age 窗口（慢历史 8 轮 → synth fact_age≤7）——其中 **pair 过滤/age 窗口** 对 affect 数据同样重要（防止内容/事实泄漏）；content-first 选择、fact/NLL 指标删除。
- 复用但改造：`prepare_data.py`（tokenize/去重/pair 过滤可复用；标签列换成 affect/tone/drive/event）、`slow_l3.py`（gated 多 τ recurrence + `SlowL3Runtime` 接口保留；宽度/读出按新设计缩）、`microbench_scale.py`（显存/步时/延迟 bench 可复用）、`test_*`。
- 不复用：exp27 content ckpt（`slow_scale_seed20261218*.pt`）不作 affect 初始化或产品候选；只作内容方向负结果与工程记录。

## 8. 先跑什么（建议的最小可行路线，等 root 批准/任务）
1. **D0（CPU，0 GPU）**：定 rubric（A/B/C/D ~20 维）+ 事件轴；写规则/特征弱标器与 teacher 提示；在现有对话（自然 + synth_plus）上抽 2–5k 轮打弱标；抽 128–200 轮人工校准；报告标签一致性（κ/MAE）与类别分布；同时测“内容探针基线”（从文本/当前消息能多好预测 fact）。
2. **D1（CPU/轻 GPU）**：纯状态动力学 pilot（无 Qwen 读出）：`h` 384–640、τ 0.25–128、事件/affect 输入；next-turn 预测 + 连续性 + 事件响应；对比 P0/P1；检查内容泄漏探针；1 seed；预计 <15min GPU 或不需 GPU（特征缓存后 CPU 可跑）。
3. **D2（GPU ~15–25min）**：路线 A tone prefix（teacher-forced tone probe，复用 exp27 cap/batch2 工程）；内容 guard；生成小样（24–32 prompts × 条件）用独立 judge/人工盲评；比较显式语气 prompt 基线。
4. **D3**：长程 32–128、drive/behavior 接口、安全评估、多 seed；通过后再谈产品/exp17 接口（仍需改 `slow_impl`/checkpoint config；product 当前仍 exp19，未动）。
- 通过门槛（建议，待 root 定）：① 至少 affect 或 drive 的 next-turn 预测显著优于 P0/P1；② 事件响应方向可复现且 τ 不塌缩；③ 生成语气在独立/人工评审上优于 Shuf/Zero 且不劣于显式 prompt，同时内容 guard 通过；④ 内容泄漏探针不显著高于基线。四项未过→不接产品、如实报告。

## 9. 需要 root/用户拍板的问题
1. **目标“底色”**：做通用自然对话的 affect/tone/drive，还是直接对齐“洄游/智心”角色（灵珠/魔丸/理智/傲娇/抑郁/忧郁 + 亲密度/精力/服从值等已有产品状态）？若对齐角色，弱标签/目标应来自角色设定还是真实语料？避免又用角色设定当内容模板。
2. **“底层欲望”清单**：是否认可 A/B/C/D 的表（尤其 drive 八类）；有没有用户/root 更想要的具体欲望轴（靠近/求安慰/想照顾/逗/自主/修复/被注意/退避…）与禁忌（不鼓励依赖/操控）？
3. **标签来源**：LLM teacher 可用哪个模型/是否允许外部 API；人工校准谁来做、能做多少（128–200 轮）；规则 vs teacher vs 人工的组合。
4. **语气读出接口**：继续 6×2048 soft prefix（兼容 exp17/product），还是允许更轻的 tone prompt/token 控制/直接行为头输入？是否可生成评估（需要 Qwen 生成，时间/预算）？人工盲评预算多少对？
5. **时间/数据边界**：是否只用现有公开/实验语料（不碰真实用户数据）；长程 32–128 是否允许合成拼接/角色扮演长对话（须单独标注）；是否需要新数据采集。
6. **窗口与优先级**：D0/D1 先做（CPU/轻 GPU），还是直接 D2？root 目前有 behavior-scale / corpus-scale 等任务，GPU 需排队；本草案不改任何现有代码/产品。

## 10. 不做什么（红线）
- 不再用 reply NLL / gold reply embedding probe / shuf-NLL / fact-span / PPL / Slow−SlowShuf 内容 NLL 作为训练或主评估目标。
- 不把 exp27 content ckpt 或旧 exp19/23 slow 当“情绪/欲望 slow”用；不替换产品 slow。
- 不做读心/“已实现人类情绪/遗忘”宣称；弱标签只说弱标签；不做曲线公式/R 门控/FSRS；不覆盖安全层；不鼓励依赖/操控。
- 不在本轮改 product/exp17/exp19/exp23；不读封存 test；不在未批准前上 GPU 训练。
