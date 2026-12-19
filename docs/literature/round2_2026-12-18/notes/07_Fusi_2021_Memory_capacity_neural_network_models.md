# 07 · Fusi 2021 — Memory capacity of neural network models

- **主题**：D 稀疏活跃集（容量理论综述）
- **出处**：arXiv:2108.07839（v1 2021-08-17；v2 2021-12-21；书章预印本）
- **作者**：Stefano Fusi
- **DOI / 链接**：https://arxiv.org/abs/2108.07839
- **补充链接**：arXiv PDF：https://arxiv.org/pdf/2108.07839；arXiv 注：为 Human memory（Oxford University Press，Kahana & Wagner 编）书章，与 arXiv:1706.04946 有大量文本重叠。
- **本地 PDF**：[07_Fusi_2021_Memory_capacity_neural_network_models.pdf](../pdf/07_Fusi_2021_Memory_capacity_neural_network_models.pdf)（已下载；仅校验 `%PDF-` 头、大小、`%%EOF` 与 SHA-256，**未精读全文**）
- **证据级别**：**摘要级**（摘要/元数据来源：arXiv API）。**未精读全文**；下文“论文结论”只依据摘要与元数据，“对 SurgeMind 的推断”是本项目内的推断，不是论文结论。
- **标签**：memory capacity, synaptic complexity, sparsity, correlations, retrieval, review, book chapter

## 一句话

综述记忆容量的理论：可存记忆数如何随神经元/突触数 scaling，取决于突触复杂度、表征稀疏性、记忆间相关性以及具体检索方式；稀疏性可提高容量，尤其对结构化/相关记忆有益。

## 论文结论（摘要级，非全文精读）

- 综述记忆容量的理论框架与数学模型，关注存储、保持、提取大量记忆的机制；估计可存记忆数如何随神经回路中神经元和突触数 scaling。
- 容量取决于：突触复杂度、表征稀疏性、记忆间的空间与时间相关性、具体检索方式。
- 当突触只能有限精度修改时复杂度重要；稀疏性可大幅提高记忆容量，且对结构化（彼此相关）的记忆尤其有益。
- 理论工具可用于识别记忆存储、保持、提取的计算原则，并指导记忆实验设计与解释。

## 对 SurgeMind 能拿来做什么（推断）

- 为“稀疏活跃集”提供理论语言：不是所有方向都同等参与，稀疏编码可能提高容量与抗干扰；可把 active-set size、稀疏度、记忆相关性、检索方式当作实验因子。
- 对 SurgeMind：当前 top-k 稀疏读出、128-token 共现图、Qwen embedding 相关性都会影响有效容量；建议报告活跃集大小、稀疏度、相关性与检索方式，而非只报 top-1 或生成样例。
- 提醒“检索方式是容量的一部分”：同一场状态，用 top-k、softmax、阈值或 prefix 读出，可能对应不同有效容量；这属于读出实验，不能全算成记忆能力。

## 不能说明什么 / 不能误用

- 理论综述/书章预印本，不是对 SurgeMind 架构的评估；不能直接换算成我们 128 或更多 token 的容量数字。
- 摘要只给定性结论；本笔记未精读全文，不能引用具体 scaling 指数/公式，也不能把“稀疏更好”说成无条件结论——摘要明确强调 particularly beneficial when memories are structured/correlated。
- arXiv 说明其与 1706.04946 有大量文本重叠；引用时宜按书章/综述处理并核对版本。
