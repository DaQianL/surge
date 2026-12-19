# 13a · Panickssery et al. 2023 — Steering Llama 2 via Contrastive Activation Addition

- **主题**：E 读出控制（对比激活加法 CAA）
- **出处**：arXiv:2312.06681（v1 2023-12-09；v2 2024-07-05）
- **作者**：Nina Panickssery, Nick Gabrieli, Julian Schulz, Meg Tong, Evan Hubinger, Alexander Matt Turner
- **DOI / 链接**：https://arxiv.org/abs/2312.06681
- **补充链接**：arXiv PDF：https://arxiv.org/pdf/2312.06681
- **本地 PDF**：[13a_Panickssery_2023_Contrastive_Activation_Addition.pdf](../pdf/13a_Panickssery_2023_Contrastive_Activation_Addition.pdf)（已下载；仅校验 `%PDF-` 头、大小、`%%EOF` 与 SHA-256，**未精读全文**）
- **证据级别**：**摘要级**（摘要/元数据来源：arXiv API）。**未精读全文**；下文“论文结论”只依据摘要与元数据，“对 SurgeMind 的推断”是本项目内的推断，不是论文结论。
- **标签**：steering vectors, contrastive activation addition, Llama 2, behavior control, activation space, interpretability

## 一句话

用正/负行为样例的残差流激活差平均得到 steering vector，推理时在用户 prompt 后所有 token 位置按系数加入，从而调节 Llama 2 Chat 的行为。

## 论文结论（摘要级，非全文精读）

- CAA（Contrastive Activation Addition）通过在前向传播中修改激活来引导语言模型；它把正、负行为样例（如 factual vs hallucinatory）在残差流中的激活差取平均，得到 steering vectors。
- 推理时在用户 prompt 之后的所有 token 位置，以正或负系数加入这些向量，控制目标行为的程度。
- 在 Llama 2 Chat 的多选行为数据集与开放式生成任务上评估：显著改变模型行为，在传统微调/系统提示之上仍有效，且能力下降较小；作者用激活空间解释方法分析机制。

## 对 SurgeMind 能拿来做什么（推断）

- 作为“读出/行为控制可以很轻量”的证据：简单对比方向在推理时注入就可能改变语气/倾向；对 SurgeMind 的 E 主题，可考虑把场激活方向映射到 Qwen 激活/prefix 的 steering 实验。
- 若做受控实验：正/负样例对 + 系数扫描，检验行为指标是否随系数变化、能力是否保持；这比只看 loss 更接近“读出是否有效”。
- 提醒做安全/能力回归：steering 可能有副作用，需盲评、留出任务与安全检查。

## 不能说明什么 / 不能误用

- 论文行为是 Llama 2 Chat 的多选/开放式行为，不是“记忆内容回放”，也不是愤怒/情绪等内在状态；不能证明模型有情绪，或我们的场状态能被 CAA 读出。
- Steering vector 依赖模型/层/样例对选择；摘要“minimally reduces capabilities”不等于无代价、不是跨模型通用。
- 摘要级，未读全文；不提供 SurgeMind 的遗忘/巩固机制，也不能证明场→激活方向存在一一对应。
