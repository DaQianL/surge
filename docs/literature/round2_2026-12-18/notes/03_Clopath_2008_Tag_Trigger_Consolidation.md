# 03 · Clopath et al. 2008 — Tag-Trigger-Consolidation: A Model of Early and Late Long-Term-Potentiation and Depression

- **主题**：B 巩固/间隔/干扰（突触标签—触发—巩固模型）
- **出处**：PLoS Computational Biology 4(12): e1000248（2008-12-26）
- **作者**：Claudia Clopath, Lorric Ziegler, Eleni Vasilaki, Lars Büsing, Wulfram Gerstner
- **DOI / 链接**：https://doi.org/10.1371/journal.pcbi.1000248
- **补充链接**：PLOS 文章页：https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1000248
- **本地 PDF**：[03_Clopath_2008_Tag_Trigger_Consolidation.pdf](../pdf/03_Clopath_2008_Tag_Trigger_Consolidation.pdf)（已下载；仅校验 `%PDF-` 头、大小、`%%EOF` 与 SHA-256，**未精读全文**）
- **证据级别**：**摘要级**（摘要/元数据来源：Europe PMC（PMID 19112486））。**未精读全文**；下文“论文结论”只依据摘要与元数据，“对 SurgeMind 的推断”是本项目内的推断，不是论文结论。
- **标签**：synaptic tagging, capture, LTP, LTD, protein synthesis, consolidation, model

## 一句话

用一个数学模型串起 LTP/LTD 早期诱导、突触标签、蛋白合成触发与晚期缓慢巩固；共享的蛋白合成动力学可保护已稳定的突触模式。

## 论文结论（摘要级，非全文精读）

- 模型覆盖突触可塑性的多个阶段：早期 LTP/LTD 诱导、突触标签、蛋白合成的触发过程，以及通向晚期可塑性的缓慢巩固。
- 模型解释大量关于突触标记与捕获（synaptic tagging and capture）、cross-tagging、LTP/LTD 晚相以及电压/频率依赖诱导的实验数据。
- 早期向晚期 LTP 过渡时的稳定化依赖由一组突触共享的蛋白合成动力学；其功能后果是：同一突触后神经元上已经稳定的强/弱突触模式，能较好抵抗随后单个突触的 LTP/LTD 改写。

## 对 SurgeMind 能拿来做什么（推断）

- 把“巩固”从“整体衰减变慢”细化成“写入后的稳定化阶段 + 共享资源”：可操作化为 tag/eligibility 窗口、共享可塑性预算和保护性；比全局加 boost 更容易证伪。
- 对 SurgeMind 的复习/强事件实验：可设计“已稳定模式受保护 vs 新写入竞争同一资源”的对照；也要检查共享资源是否饱和，避免所有记忆被均匀保护（exp3 的“平台后塌”诊断之一）。
- 与 Frey & Morris 1997、Redondo & Morris 2011 配套：前者给实验现象/假说，本文给包含标签、触发和巩固动力学的计算模型。

## 不能说明什么 / 不能误用

- 这是生物突触可塑性的数学模型，不是认知记忆或语言模型；不能证明 SurgeMind 的 L3、慢迹或 bond 换手就是突触巩固。
- 摘要未给出可直接搬用的时间常数/参数；3 小时级标签衰减来自 Frey & Morris 1997 的实验，不应说成本文直接给。
- 本笔记为摘要级，未精读全文；模型方程、共享资源的具体形式与定量拟合需回原文核对。
