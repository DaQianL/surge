# 文献阅读路线（结合用户最新方向）

> 方向更新（2026-12-17）：**不要求纯共振场替代注意力；注意力可保留/借用/改造，可上神经网络模块，语料可扩充。** 基线原文保持不变，路线变化记录在 `experiments/exp0_field_lm/AMENDMENTS.md`。

## 第一批：先看清底座和‘混合’已经是主流（优先级最高）

1. **Qwen3.5 官方模型卡** `web/qwen35_official_model_card.md` §Model Overview：确认 2B 底座 24 层 = `6 × (3 × (Gated DeltaNet → FFN) → 1 × (Gated Attention → FFN))`，Hidden 2048，原生 262144。先认清我们不是在一块纯 Transformer 上外挂，而是在一个已经带线性递归状态 + 全注意力混合的模型上做加层。
2. **[2412.06464] Gated DeltaNet** `pdf/2412.06464_Gated_Delta_Networks.pdf`：看它如何用 delta rule 选择性写/擦记忆、门控如何处理遗忘；这是我们 2B 底座每隔几层的实际组件，也是‘状态记忆’最近的正统参照。
3. **[2603.22473] Component Ablation for Hybrid LMs** `pdf/2603.22473_Component_Ablation_Hybrid_Language_Models.pdf`：摘要已明确说删任一支路都会明显退化；精读看它如何做消融、层级干预和随机对照，这可以直接改造成我们后续的混合层增益测试。注意对象是0.8B/0.5B，预印本。

## 第二批：外挂长期思考状态怎么做，别只盯纯 RNN

4. **[2501.00663] Titans** `pdf/2501.00663_Titans_Learning_to_Memorize_at_Test_Time.pdf`：注意力管当前窗口精确依赖，神经长期记忆模块在测试时继续学；其 needle-in-haystack 评测与 Surge 实验1同题，后续实验设计先参考它已经验证/暴露的问题。
5. **[2407.04620] TTT** `pdf/2407.04620_TTT_Learning_to_Learn_at_Test_Time.pdf`：把隐状态做成可在线更新的小模型；与 §8 在线学习最接近，读时要看 TTT-Linear/TTT-MLP 的记忆更新公式与长上下文代价。
6. **[2207.06881] Recurrent Memory Transformer** `pdf/2207.06881_Recurrent_Memory_Transformer.pdf`：最直接的‘注意力 + 跨段持久状态’工程模板；如果要尽快做可运行原型，这是低风险改造路径之一。对照读 **[2203.08913] Memorizing Transformers**（外部 kNN 记忆）判断记忆应放状态、权重还是外部库。

## 第三批：纠偏——动力学/相位/共振别想当然

7. **[2408.00109] Back to the Continuous Attractor** `pdf/2408.00109_Back_to_the_Continuous_Attractor.pdf`：连续吸引子结构脆弱，训练 RNN 往往只是近似慢流形；读后重新审视基线 §4.2 的‘bump 任意角度同等稳定’假设和我们的环核实现。
8. **[2611.06932] Oscillatory Phase Coding Emerges in Adaptive RNNs** `pdf/2611.06932_Oscillatory_Phase_Coding_Adaptive_RNNs.pdf`（很新的预印本）：如果还想要相位/节律/共振承载工作记忆，这篇的‘适应+可变延迟任务+灵活读出’三要素比简单画一个固定环更值得借鉴；也要核对其方法细节和可复现资源。
9. **[1511.07139] Kuramoto review** 按需查 §§关于 order parameter/网络拓扑的部分（181页不必从头读）；**[2008.02217] Hopfield Networks is All You Need** 用于理解注意力=现代Hopfield检索，帮助我们理直气壮地把注意力作为思考层可借用的记忆部件。

## 第四批：在线更新与防遗忘

10. **[1612.00796] EWC**：在要做‘会成长但不漂移’慢权重时读；作为强基线，别忽略简单基线和 LoRA/适配器隔离。
11. **[2102.11174] Linear Transformers Are Secretly Fast Weight Programmers**：理解快权重视角。
12. **[2504.16084] TTRL**：仅作概念消歧（测试时强化学习，不是记忆层），低优先。

## 读论文时的统一记录模板（建议追加到对应 note 末尾）

- 研究问题/假设：
- 数据与规模：模型多大？语料多少？训练多少 token？
- 对照是否公平：参数/算力/上下文预算？
- 核心结果数字：表几、指标、种子/误差？
- 能借到 SurgeMind 的哪一条（对应基线 §几）？
- 不能借什么（是否不同任务/不同模型/预印本未复现）？
- 我们本地复现需要多少显存/时间？可先做的最小验证是什么？
