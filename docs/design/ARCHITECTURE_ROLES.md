# SurgeMind 架构角色分工（2026-12-18 22:32 用户口径）

> 用户原话：“说话造词组句是底座该干的事，语气，底层欲望，情绪是 slow 该干的事，你这是走偏了肯定越跑越远，最后 token 整合的时候看情况如果底座能把 token 整合好就直接用，不行就再训练一个用于整合的。”
> 本文件是角色边界的最高优先记录；与旧报告/旧实验目标冲突处，以本文件为准。旧实验保留为历史/负结果，不冒充符合新分工。

## 1. 四块分工（硬角色边界，内部动力学仍全是概率/软约束，无硬阈值）

| 模块 | 只负责 | 明确不负责 | 输出/接口 |
|---|---|---|---|
| **底座（Qwen 3.5-2B，冻结）** | 说话、造词、组句、语言组织、推理；若它自己能把召回 token 整合好，就直接整合 | 不训练；不承担记忆召回/遗忘/情绪慢状态 | 接收：当前消息 + fast 召回 token/包 + slow 语气/驱力状态 + 行为读出（可选）；输出回复 |
| **fast（快场/召回器）** | 收到消息**或冥想**时：输入 token ↔ 场节点关联度/匹配驱动；幅度涨落 + 注意力/关联扩散；按校准的召回概率**召回相应 token 及相关 token 包**（别名/属性/同事实上下文）；喂给底座 | 不学生成/组句/语气/文风；不拿 NLL soft-prefix 当主目标；不靠历史编码器端到端 NLL 替代场 | 召回 token 集/embedding 包 + 每 token/事实的 recall 概率、幅度、关联度、注意力权重；可按概率软采样 |
| **slow（慢状态/驱力）** | **语气、底层欲望/驱力、情绪、长期关系/张力状态**；慢变量跨轮连续演化；给底座提供“怎么说/此刻什么状态”的条件；**黑盒学习（不用手写 tone/行为标签作训练目标）** | 不负责事实内容召回；不负责组句/措辞；不用 reply NLL/content-fact 当主训练目标；不做 fast 的召回包；不拿手写词典/5策略/11act 当 slow 主监督 | **黑盒 slow 状态 h→K×2048 软 token（直接拼 Qwen 输入 embedding 前，天然对齐；可 MLP/可选 LM head 到 Qwen 词表出硬 token 读出）**；低维状态仅作内部/读出；不含手写标签输出 |
| **behavior/本能读出（可选，归 slow/驱力侧）** | 由 slow 状态 + 当前情境读出行为策略/回应方式（如共情、建议、追问、沉默等） | 不是独立的内容/语言生成器；不抢 fast 的召回 | 行为策略/概率、门控（外部安全锚之外不设内部硬规则） |
| **token 整合（按需）** | 把 fast 的召回包（+slow 语气/驱力条件）整合成底座能用的形式：先 **direct**（token ID/embedding/soft prefix/显式上下文直接喂）；底座整合不好才训练独立 integrator（cross-attn/gated projector→prefix/modulation） | 整合器不是 fast（不负责“想起谁”）；不是 slow（不负责“语气/驱力”）；不是底座（不替代语言生成）；不把整合+风格塞进 fast 用 NLL 训 | direct 或 learned integrator；用下游利用/生成损失训练 integrator；评估是否真的被底座用上 |

## 2. 当前各组件的状态 vs 角色（如实）

- **exp15 / exp26 fast**：训的是“历史 token 编码器 → cross-attn → soft prefix → reply NLL”。这是 **整合器/适配器**，不是 fast 召回场；且 exp26 扩到 10.86M 后 D≈D_shuf、probes 0/35、首句就答错 → 不满足 fast 角色，**不替换 exp15，不作为 fast 成果**。
- **exp19 / exp23 / exp27 slow**：训的是 reply NLL + 内容 fact/state-probe/shuf margin → 让 slow 产出“回答内容”的前缀；这是把 **slow 当成内容/整合器**，违背 slow 只做语气/驱力/情绪。**22:31 已停 exp27**（ckpt 保留仅作历史；不用于产品、不放“slow 成功”）。
- **exp22 / exp24 场机制**：swap/再绑/覆盖/侧抑制/异质耐久，属于关联/遗忘基础机制；对 fast 场的“关联+再绑+竞争”有用；不等于 slow 情绪，也不是完整 fast 召回。
- **exp18 / exp28 behavior**：文本/上下文→回应策略分类；角色上应改为 **slow 状态/驱力 → 行为读出**（或部分归 slow），不是独立内容头；exp28 已暂停，重新对齐后再训。
- **手写场 field_real/sparse**：具备输入 drive、关联 C、注意力、幅度/相位/慢迹、冥想重合、swap；是 fast-field 原型的起点；但 vocab 覆盖小（v0 5/120、sparse 67/120），需扩词表/可学关联/召回头。
- **产品/APP**：仍用旧默认（history/A、手写场、exp15 fast、exp19 slow、exp18 behavior）；**这些旧 ckpt 不符合新角色分工**，只作工程占位/历史基线；新角色模块验证前不换默认、不称达标。

## 3. 训练与评估（按角色分开，不许串）

### fast（召回器）
- 训练对象：输入 token ↔ 场节点关联/匹配权重；关联矩阵/注意力耦合；幅度/慢迹/衰减/涨落动力学；召回概率头 `p(recall | 幅度 a, 输入关联度, 慢迹 s, 年龄/注意力, 当前 query/冥想重合)`；相关 token 包注意力/覆盖。
- 损失/标签：目标事实 token 及别名/属性/相关上下文 = 正；干扰/旧值/无关 = 负；BCE + 概率校准（ECE/Brier）；包覆盖/完整度；不做 reply NLL 主目标（底座 NLL 只在整合器/下游验证时用）。
- 评估：**幅度分箱→实际召回率**（高幅高召回、低幅低）、**输入关联度分箱→召回率**、召回概率校准、`p_recall` 与真实 golden fact/related 的 AUC/精度、完整事实簇/相关词覆盖/语义完整率、D vs shuffled/无关联对照、冥想无输入时相关 token 抬升；probes/synth 的“召回后再由底座生成”单独算下游，不混为 fast 自身指标；全部软概率，无硬阈值。

### slow（语气/驱力/情绪）
- **22:47 用户改口径：slow 黑盒、不用显式手写标签；输出 token 与底座对齐**（详见 `SLOW_BLACKBOX_AND_ALIGNMENT.md`）。10 维手写 tone + 5 策略/11 act 弱标签方案**作废/仅留草稿**，不进训练损失/主评估。
- 状态：黑盒多时间尺度慢变量（连续、带衰减/涨落/惯性；如 8–12 通道×64–96 或 GRU/SSM）；**输出 K×2048 soft tokens（Qwen 输入 embedding 空间，直接拼前缀，天然对齐；可选 LM head 到 Qwen 词表出硬 token 仅读出/对照）**；不背事实、不生成句子。
- 黑盒监督（不用手写标签）：① 预测冻结 Qwen 回复隐状态的低秩/风格分量（不训 Qwen）；② 内容不变/对抗瓶颈（内容泄漏探针+GRL/正交化，slow 不应能预测 fact/gold 内容）；③ 时间连续/惯性/顺序敏感（真序列 vs 打乱）；④ 历史敏感/反事实（同 current 不同历史→slow 不同）；⑤ LLM 教师/judge 黑盒风格改写/盲评（可选）；不用 reply NLL/fact/state-probe 内容目标；不训 Qwen。
- 评估：黑盒预测误差 vs 零/当前文本/打乱/cur-only；内容泄漏反向探针；**direct 生成语气测试**（同 current 不同历史 slow prefix vs zero/shuffled；独立 LLM judge 盲评语气/情绪/驱力 + 内容保持 fact/语义 + 人评小样）；soft token 范数/最近邻解读；direct 不行才另案 integrator；不拿事实召回/自然 NLL 当 slow 主指标。

### 底座与整合
- 底座冻结；先测 **direct integration**：fast 召回 token/包（token IDs/embedding/soft prefix/显式上下文）直接给 Qwen；slow 语气/驱力向量以软条件/小前缀/少量控制 token 给 Qwen；看 Qwen 是否能用上（事实使用率、内容完整、语气变化、D vs 打乱/空条件）。
- 若 direct 不够，才训 **integrator**：输入=召回包+slow 状态+当前消息，输出=底座可用前缀/调制；损失=下游利用/生成（NLL/事实覆盖/语气匹配）；单独仓库/实验，不和 fast/slow 混训；评估增益是否超过 direct、是否只学风格；若 direct 已好，就不加 integrator。
- 角色分离对照：A 原 history；B 只 fast 召回；C 只 slow 条件；D fast+slow；E +integrator；全部在同底座/同评估下。

## 4. 立即执行清单（22:32 起）
1. **停止** exp27 slow 内容训练（已 kill；保留 ckpt 作历史）；取消 exp29 旧 fast NLL/历史编码器方案；behavior-scale 暂停等角色重定义。
2. 写/改代码前先按本文件输出接口：fast → `recalled_tokens/bundle + p/amplitude/association`；slow → `tone/drive_state`；integrator 可选。
3. 先做 **fast-field 最小原型**（128/512/更大词表，输入 drive/关联扩散/幅度/冥想/召回头/包注意力；校准+完整覆盖；无 NLL 主目标）；同时做 **slow-tone 最小原型**（慢变量、弱标签/连续性/影响语气；无 content NLL）。
4. 底座 direct integration 先测，再决定是否训 integrator；三者分开报结果；负结果如实。
5. 旧实验（exp15/26/27 等）保留报告/负结果，不删不改数据；产品保持旧默认，不称新机制已接入。
