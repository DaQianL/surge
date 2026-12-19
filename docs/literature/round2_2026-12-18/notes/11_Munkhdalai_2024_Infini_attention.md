# 11 · Munkhdalai et al. 2024 — Leave No Context Behind: Efficient Infinite Context Transformers with Infini-attention

- **主题**：E 读出控制（压缩记忆 + 局部注意力）
- **出处**：arXiv:2404.07143（v1 2024-04-10；v2 2024-08-09）
- **作者**：Tsendsuren Munkhdalai, Manaal Faruqui, Siddharth Gopal
- **DOI / 链接**：https://arxiv.org/abs/2404.07143
- **补充链接**：arXiv PDF：https://arxiv.org/pdf/2404.07143
- **本地 PDF**：[11_Munkhdalai_2024_Infini_attention.pdf](../pdf/11_Munkhdalai_2024_Infini_attention.pdf)（已下载；仅校验 `%PDF-` 头、大小、`%%EOF` 与 SHA-256，**未精读全文**）
- **证据级别**：**摘要级**（摘要/元数据来源：arXiv API）。**未精读全文**；下文“论文结论”只依据摘要与元数据，“对 SurgeMind 的推断”是本项目内的推断，不是论文结论。
- **标签**：long context, infini-attention, compressive memory, linear attention, local attention, bounded memory

## 一句话

Infini-attention 在同一个 Transformer block 中把压缩记忆（长期线性注意力）与 masked local attention 结合，以有界内存/计算扩展到长输入；在 1M passkey、500K book summarization 上验证。

## 论文结论（摘要级，非全文精读）

- 目标：把 Transformer LLM 扩展到无限长输入，同时保持有界内存与计算。
- Infini-attention 把 compressive memory 引入 vanilla attention，在单个 Transformer block 内同时建立 masked local attention 与 long-term linear attention。
- 在长上下文语言建模、1M 序列长度的 passkey context block retrieval、500K 长度的 book summarization 上验证，使用 1B 与 8B LLM；引入最小有界内存参数，支持快速流式推理。

## 对 SurgeMind 能拿来做什么（推断）

- 作为“压缩记忆 + 局部注意力”的架构参照：长期状态不必无限增长；可与 SurgeMind 的预算约束（静默 <1B、总 ≤3B）及 L3 慢状态对照。
- 对读出：提醒局部（近端）与长期（压缩）注意力可以并存；SurgeMind 的“快层 L2 + 慢层 L3 + Qwen 局部 attention”概念上类似，但实现层次不同（本文是训练出来的线性注意力记忆）。
- 实验启发：若要做长程保持，需分别测“压缩状态容量”和“局部窗口依赖”，不要用长上下文总体验收替代遗忘/回忆机制。

## 不能说明什么 / 不能误用

- Infini-attention 是端到端训练的架构（摘要提到 1B/8B LLM），不是冻结 Qwen + 手工场；不能直接搬到 2B 冻结底座上就获得同样效果。
- 摘要只报告作者选定基准；1M passkey/500K summarization 是特定任务，不能证明通用“无限记忆”或生物记忆。
- 摘要级，未读全文；不解决自发/临界/遗忘曲线，也不能证明 SurgeMind 的慢层达到相同性质。
