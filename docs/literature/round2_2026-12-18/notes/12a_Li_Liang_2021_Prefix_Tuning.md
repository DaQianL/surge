# 12a · Li & Liang 2021 — Prefix-Tuning: Optimizing Continuous Prompts for Generation

- **主题**：E 读出控制（连续前缀/Prefix-Tuning）
- **出处**：arXiv:2101.00190（2021-01-01）
- **作者**：Xiang Lisa Li, Percy Liang
- **DOI / 链接**：https://arxiv.org/abs/2101.00190
- **补充链接**：arXiv PDF：https://arxiv.org/pdf/2101.00190
- **本地 PDF**：[12a_Li_Liang_2021_Prefix_Tuning.pdf](../pdf/12a_Li_Liang_2021_Prefix_Tuning.pdf)（已下载；仅校验 `%PDF-` 头、大小、`%%EOF` 与 SHA-256，**未精读全文**）
- **证据级别**：**摘要级**（摘要/元数据来源：arXiv API）。**未精读全文**；下文“论文结论”只依据摘要与元数据，“对 SurgeMind 的推断”是本项目内的推断，不是论文结论。
- **标签**：prefix-tuning, continuous prompt, frozen LM, parameter-efficient, GPT-2, BART

## 一句话

冻结语言模型，只优化一小段连续任务特定前缀（约 0.1% 参数），后续 token 把前缀当“虚拟 token”来 attention；在 GPT-2 表格到文本、BART 摘要上接近全量微调。

## 论文结论（摘要级，非全文精读）

- 全量微调会修改全部 LM 参数，需要为每个任务存一份完整模型；prefix-tuning 保持 LM 参数冻结，只优化小型、任务特定的连续向量（prefix），让后续 token 像对“virtual tokens”一样 attend 它。
- 应用于 GPT-2 的 table-to-text 生成与 BART 的摘要；只学习 0.1% 参数，在全数据设置下取得与全量微调相当的性能，在低数据设置下优于全量微调，并对训练未见主题外推更好。

## 对 SurgeMind 能拿来做什么（推断）

- 直接支持“冻结 Qwen + 连续前缀”接口路线在工程上可行（可行≠有效）：P2 静态 prefix、P3 动态投影、exp4 top-8 embedding prefix 都可放在这一谱系里。
- 关键借鉴：prefix 应由任务/生成目标训练或选择，而不是假设“把场 top token embedding 拼上去”就自然被模型读懂；需对照 no-prefix、shuffled、文本 prompt。
- 低数据优势与未见主题外推，可作为小样本离线拟合读出头的参考；但仍需多 seed、留出集和盲评。

## 不能说明什么 / 不能误用

- Prefix-tuning 优化的是任务特定连续向量，为生成任务服务；它不产生“记忆状态”，也不保证 prefix 可解释为内部思考/语义内容。
- 论文对象是 GPT-2/BART（2021），不是 Qwen3.5-2B；0.1% 参数/可比性能是特定任务结果，不能直接外推到我们的场→prefix 映射。
- 摘要级，未读全文；不证明 SurgeMind 场前缀有因果作用。

## 核验备注

- 常见引用为 ACL-IJCNLP 2021，但本次 arXiv 元数据未列 journal_ref；本库按 arXiv:2101.00190（2021）记录。
