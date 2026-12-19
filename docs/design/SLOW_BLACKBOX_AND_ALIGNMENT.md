# slow 黑盒化 + 输出 token 与底座对齐（2026-12-18 22:47 用户口径）

> 用户：“slow 最好也用黑盒，别用显式手写标签了，而且产出的 token 能和底座对齐吗？”
> 结论：**能对齐；且 slow 改为黑盒学习，不再用 10 维手写 tone 词典/弱标签做训练目标（也不拿 5 策略/11 act 去训 slow 本体）。** 本文件覆盖 `TRAINING_FRAMEWORK_FAST_SLOW_2026-12-18.md` 的 §3 和 exp31 的旧手写标签方案；训练仍暂停，明天按此改。

## 1. slow 产出 token 怎么和 Qwen 底座对齐

Qwen 的输入是 `input_embeddings`（隐藏维 **2048**），不是只能吃字符串。slow 可以产出两种 token：

### 1.1 软 token（soft tokens）— 首选，天然对齐
- slow 黑盒状态 `h_slow`（如 384–768 维，多 τ 慢变量/GRU 状态）→ 一个小 MLP → **K×2048** 向量（K=4–8，如 6×2048），直接作为**前缀 soft tokens** 拼到 Qwen 输入 embedding 序列前（或替换首部特殊位置）。
- **对齐方式**：向量就是 Qwen 输入 embedding 空间里的点，和 Qwen 词 embedding 同一个空间、同一维度；不需要 tokenizer、不需要离散词表；Qwen 前向原样接收。旧 exp17/exp23/exp27 的 slow 就是 6×2048 前缀，说明接口可行（但旧 slow 被拿去训内容，这是错的；接口保留）。
- 训练时可以同时用 Qwen 的 `embed_tokens` 初始化/最近邻解码来读“它像什么 token”，但注入用连续向量；可读性靠最近邻 token 查看，不要求硬离散。
- **对齐 ≠ 被底座用上**：软 token 能送进去，但底座可能忽略它（旧 slow 边缘/NS 的教训）。必须做 direct 测试：same current，不同历史→不同 slow 前缀 vs zero/shuffled 前缀，看语气/驱动是否真的变化、内容是否保持；底座用不上再考虑 integrator/更强条件。

### 1.2 硬 token（hard tokens）— 可读、可拼文本，但更难
- 在 slow 输出上加一个 **LM head over Qwen 词表**（输出 logits→采样/贪心 token ID），或把软 token 量化到最近 Qwen token embedding（VQ/最近邻）；
- 产出的是真实 Qwen token ID，可直接拼进 prompt 文本（或 embed 后拼 embedding）；和底座共词表，天然对齐；
- 风险：离散化+自回归容易滑向“说话/内容”，且不可导、难训；**先用软 token，硬 token 仅作可解释读出/后续对照**；不要为了硬 token 又把 slow 训成语言模型。

### 1.3 整合位置
1. **direct**：soft tokens 直接当 Qwen 前缀（在 embedding 层）；底座能用就完事，不训 integrator。
2. **direct 不好 → integrator**：另训一个 cross-attn/gated projector，把 slow 状态/前缀映射成更适合底座的调制（或按层注入、或生成控制 token）；integrator 单独实验、独立损失，不混进 slow 训练；不得拿 integrator 的生成能力冒充 slow 本身。
3. 不另起 tokenizer；Qwen 词表/embedding 是共享对齐锚。

## 2. slow 黑盒化：不用手写标签，那用什么目标

旧的 exp31 草案用 10 维 tone 词典规则 + 5 策略/11 act 弱标签；用户要求“别用显式手写标签了”。改为**黑盒对象/教师/自监督**；手写词典最多作事后诊断/人评辅助，**不进训练损失、不作主评估标签**。

### 2.1 黑盒监督信号（loss 候选，按优先级试，不必全上）
A. **冻结 Qwen 的回复隐状态目标**（推荐起点）：对每轮 assistant 回复，取冻结 Qwen 末层/末 token 或 mean-pool 的隐藏状态 `z_reply`（2048-d）→ 低秩投影/标准化（不训练 Qwen）；slow 状态 `h_slow` 预测 `z_reply` 的低秩/风格部分（如 PCA/top-k 方向或可学投影），**只让它预测“怎么说”的方向，不预测“说什么”**。用 `z_reply` 相对“当前消息/历史内容”的残差或去掉内容预测方向后的分量，降低内容泄漏。
   - 为什么算黑盒：target 是 frozen base 的表示，不是人写标签；不训 Qwen、无在线 BP、不写规则。
   - 风险：Qwen hidden 仍含内容；必须配内容不变/对抗约束，否则又训成内容。
B. **内容不变/对抗瓶颈（必须）**：
   - 内容泄漏探针：用 `h_slow` 预测 fact/实体/gold 内容 token/回复内容嵌入；**梯度反转（GRL）/对抗**让 slow 状态尽量**不能**预测内容；或把 `h_slow` 投影到与内容探针方向正交的子空间（内容子空间由冻结内容探针估计）。
   - 反向指标：`h_slow` 对内容的预测应不显著好于 shuffled/current-only 基线；若泄漏→降维/瓶颈/惩罚。
   - 语气/风格信息 vs 内容信息不可完全可分；黑盒也不保证分离干净——如实报告，不宣称“纯情绪”。
C. **时间连续/惯性/事件响应（自监督）**：`h_slow(t+1)` 预测/平滑（相邻轮小变化、事件/强情绪/冲突时允许跳变）、跨轮慢 τ、恢复；无标签；用真实对话顺序 vs 打乱顺序对照（顺序敏感）。
D. **历史敏感性/反事实**：同一 current 配不同历史（真实/打乱/置零）→ `h_slow` 应不同，且对下一轮回复的 Qwen 隐状态/生成**语气**有可测影响；`SlowShuf/SlowZero/cur-only` 消融。
E. **LLM 教师/judge（黑盒，可选但推荐）**：用独立 teacher/judge（可先 Qwen 自身另一 prompt/更大外部模型）：
   - 生成“同内容、不同语气/驱力”的改写/对照回复（teacher 黑盒，不手写规则）；slow soft prefix 训练成让冻结 Qwen 走向对应语气方向（可做 best-of-N/偏好对/直接 NLL on teacher rewrite，但须保内容锚，防止变内容适配器）；
   - judge 盲评语气/情绪/共情/张力/亲密-疏离/主导-试探等**自由描述/多维评分**（评分维度由 judge 生成或粗 rubric；不是手写逐词词典）；人评小样校准 judge。
   - 注意：judge 有偏、可被“骗”；用盲评、同内容对照、多 judge/人评小样，不称真值。
F. **行为读出（若保留）**：5 策略/11 act 这类弱标签只用于**单独的行为头评估/参考**，不作 slow 本体训练主目标；用户要黑盒，行为头也可后置/用 LLM judge 标行为再训；不与 slow 泄漏混。
- **不用的**：reply NLL（整句/内容）、fact/state-probe 内容预测、手写 10 维 tone 词典、5 策略/11 act 作为 slow 主损失、shuf-NLL 内容 margin、生成句子/风格适配器。旧 exp19/23/27 内容方向不复活。

### 2.2 训练结构（黑盒 slow）
- **slow 状态**：黑盒循环/多 τ 慢变量（如 8–12 通道×64–96，或多层 GRU/SSM；τ 可学；输入=历史轮及当前轮的冻结 Qwen 特征/文本特征；不反传 Qwen）；输出 `h_slow`。
- **输出头**：`h_slow → MLP → K×2048 soft tokens`（直接注入 Qwen embedding 层）；可选 `h_slow → LM head → Qwen token IDs`（硬 token 读出/对照）；另设内容泄漏探针/对抗头（训练用、不部署）。
- **训练资源**：需要冻结 Qwen 抽取回复隐状态/生成 direct 测试→需要 GPU 窗口（Qwen 前向，不训练 Qwen、不反传；显存类似推理 ~4.7GB + 小模型/激活，可控制在 <7GB；batch 小、先小数据 pilot 4k–20k 轮）；也可先 CPU 用已缓存特征做状态/自监督小 pilot；明天先做最小 CPU/GPU pilot，不铺大。
- **数据**：exp28/exp25 的对话上下文（不用其手写标签作 slow 目标；仅文本/角色/轮次）；train/val/test 按 dialogue 切分；test 封存；不混 eval probes/fact_long 等用于 slow 主训练（避免泄漏）；不按安全过滤；弱标签如后用只作诊断。

## 3. 评估（黑盒、无手写主标签）
1. **黑盒预测**：`h_slow` 预测冻结 Qwen 回复隐状态（低秩/风格子空间）的 held-out 误差 vs 基线（零/当前文本/打乱历史/无 slow/cur-only）；顺序敏感（真序列 vs 打乱）。
2. **内容泄漏反向探针**：`h_slow` 预测 fact/实体/gold 内容 vs shuffled/current-only；必须不显著（若泄漏→扣分/改瓶颈）；报告具体数字，不藏。
3. **direct 生成语气测试（关键）**：同 current、固定 Qwen 采样/种子，对比 slow prefix vs zero/shuffled/不同历史慢状态：
   - 独立 LLM judge（盲评）评“语气/情绪色彩/共情/张力/主导/亲密/简洁”等（打分+简短理由；judge 看不到条件标签）；
   - **内容保持**：事实/实体/要点覆盖、语义相似（与无 slow 或 gold 对比），避免“变风格就改内容”或“只学套话”；
   - 人评小样（≥12–16 条，盲评，与 judge 对照）；模板率/长度/重复；
   - 若 direct 无法改变语气→报边界，另案 integrator（不要回头用 NLL 内容训 slow）。
4. **软 token 可解释性**：最近邻 Qwen 词（仅读出，不作训练目标）；soft tokens 范数/熵/是否坍缩；与 state 的关系；硬 token 方案若试，报其内容泄漏/生成退化。
5. **对照/消融**：慢 τ 通道（快/慢/only）、无 slow、置零、打乱历史、当前文本 only、随机 prefix、旧 exp27 内容慢前缀（错误方向对照，仅作说明）、手写弱标签（只作诊断相关性，不作主判）。
6. **判定**：黑盒 slow 要证明“历史依赖的慢状态→能影响底座语气且内容保持、不泄漏事实”；若 direct 无效或泄漏/退化→如实负结果；不拿 PPL/NLL/内容当 slow 成功。

## 4. 明天步骤（替代 exp31 手写标签方案）
- **暂停/废弃** `exp31_slow_affect` 的手写 10 维 tone + 5 策略/11 act 训练方案（`src/slow_affect.py`/`build_features.py` 只留作草稿，不拿它开训）；新目录 `exp31_slow_blackbox/`（或重写 exp31，记录旧草稿为 superseded）。
- 先 10–15min **CPU/小 GPU pilot**：
  1. 取对话数据（exp28/exp25 文本，train 4k–20k 轮 + val；test 封存；先不碰手写标签）；
  2. 用冻结 Qwen 抽回复/上下文的隐状态（或先 CPU 用小型 frozen 特征做 pipe 验证；Qwen 抽取放 GPU 窗口）；
  3. 训 slow 黑盒状态→低秩预测回复隐状态 + 内容对抗/正交 + 时间连续/打乱顺序对照；输出 soft tokens K×2048；
  4. direct 注入冻结 Qwen：zero/shuffled/不同历史 slow prefix，采样/贪心生成（显式 eos）；独立 judge + 内容保持 + 人评小样；先 12–24 条 pilot；
  5. 若 prefix 被忽略→记录边界，写 integrator 最小方案（独立、下游风格/内容保持损失）；
  6. 报告：黑盒预测指标、内容泄漏探针、soft/hard 对齐验证、direct 语气/内容结果、负结果/局限；不改 product。
- GPU 排队：与 fast-field 场训练/direct 共用单 GPU；先 fast-field（已接近就绪），slow blackbox 需 GPU 抽 Qwen 隐状态/生成，等 root 排窗口（或用轻量特征先 CPU）；内存/显存闸门照旧。

## 5. 接口（供后续整合/产品）
- slow 模块：输入对话历史（每轮文本或冻结特征）→ `h_slow`（d 维）+ `soft_prefix`（K×2048，直接拼 Qwen embedding 前）+ 可选 `hard_ids`（LM head/最近邻，仅读出/对照）；
- 与 fast 召回包、Qwen 消息 embedding 的拼接顺序/占位/位置编码在 integrator/direct 实验里明确；输出保存 ckpt/config（Qwen 词表/embedding 版本锚定）；不修改产品默认。
