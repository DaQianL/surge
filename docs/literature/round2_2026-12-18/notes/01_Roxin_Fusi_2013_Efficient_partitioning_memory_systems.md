# 01 · Roxin & Fusi 2013 — Efficient partitioning of memory systems and its importance for memory consolidation

- **主题**：B 巩固/间隔/干扰（多区记忆系统与迁移）
- **出处**：PLoS Computational Biology 9(7): e1003146（2013-07-25）
- **作者**：Alex Roxin, Stefano Fusi
- **DOI / 链接**：https://doi.org/10.1371/journal.pcbi.1003146
- **补充链接**：PLOS 文章页：https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003146
- **本地 PDF**：[01_Roxin_Fusi_2013_Efficient_partitioning_memory_systems.pdf](../pdf/01_Roxin_Fusi_2013_Efficient_partitioning_memory_systems.pdf)（已下载；仅校验 `%PDF-` 头、大小、`%%EOF` 与 SHA-256，**未精读全文**）
- **证据级别**：**摘要级**（摘要/元数据来源：Europe PMC（PMID 23935470））。**未精读全文**；下文“论文结论”只依据摘要与元数据，“对 SurgeMind 的推断”是本项目内的推断，不是论文结论。
- **标签**：memory consolidation, partitioned memory systems, synaptic plasticity, memory lifetime, transfer

## 一句话

把记忆系统分成不同可塑性的多个区域，并把信息从高可塑性区迁移到低可塑性区，可突破“强度—寿命”权衡。

## 论文结论（摘要级，非全文精读）

- 长期记忆可能存于神经元网络的突触权重；网络存储容量取决于突触可塑性程度。
- 高可塑性突触允许强记忆但很快被覆盖；低可塑性突触带来持久但弱的记忆，因此存在强度—寿命权衡。
- 将记忆系统分区为不同可塑性水平的多个区域，并把记忆信息从更高可塑性区转移到更低可塑性区，可以克服该权衡。
- 摘要称记忆寿命的提升与记忆区数成正比；初始记忆强度可比未分区系统高若干数量级；作者把这视为系统级记忆巩固的计算原因。

## 对 SurgeMind 能拿来做什么（推断）

- 为“快层→慢层/多区”提供理论动机：关键不只是把衰减调慢，而是不同可塑性区域加上跨区迁移；可用于设计“单慢层 vs 2–3 级级联、迁移开/关”的对照。
- 可作为 exp3 诊断的参照：若所有记忆共享同一均匀慢保护，保持曲线容易呈平台后塌；分区/迁移意味着不同记忆可有不同有效寿命。
- 与 Benna & Fusi 2016 配对阅读：本文是系统/区域级快→慢迁移，后者是突触内快慢变量；二者共同支持多时间尺度 + 迁移的设计空间，但不能互相替代。

## 不能说明什么 / 不能误用

- 模型对象是神经元网络的突触权重与区域，不是 token 涨落场、Transformer 或 Qwen 前缀；不能证明 SurgeMind 的 L2→L3 或 bond 换手就是该系统级巩固。
- “寿命提升与区数成正比”“初始强度高若干数量级”都是其模型假设下的结果；不能直接推断我们在 128-token 场里加两个慢层就会获得线性增益。
- 本笔记为摘要级，未精读全文；具体模型结构、迁移规则与数值需回原文核对。

## 核验备注

- 元数据核对：任务简报写作 9(2):e1003146；Crossref、Europe PMC 与 PLOS 文章页 citation_issue 均为 7，故本库按 **9(7):e1003146** 记录，建议后续引用一并更正。
