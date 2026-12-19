# 10 · Bertsch et al. 2023 — Unlimiformer: Long-Range Transformers with Unlimited Length Input

- **主题**：E 读出控制（稀疏检索式长上下文）
- **出处**：arXiv:2305.01625（v1 2023-05-02；v2 2023-10-30；NeurIPS 2023）
- **作者**：Amanda Bertsch, Uri Alon, Graham Neubig, Matthew R. Gormley
- **DOI / 链接**：https://arxiv.org/abs/2305.01625
- **补充链接**：arXiv PDF：https://arxiv.org/pdf/2305.01625；代码：https://github.com/abertsch72/unlimiformer
- **本地 PDF**：[10_Bertsch_2023_Unlimiformer.pdf](../pdf/10_Bertsch_2023_Unlimiformer.pdf)（已下载；仅校验 `%PDF-` 头、大小、`%%EOF` 与 SHA-256，**未精读全文**）
- **证据级别**：**摘要级**（摘要/元数据来源：arXiv API）。**未精读全文**；下文“论文结论”只依据摘要与元数据，“对 SurgeMind 的推断”是本项目内的推断，不是论文结论。
- **标签**：long context, kNN attention, top-k retrieval, encoder-decoder, cross-attention, summarization

## 一句话

把 encoder-decoder 的 cross-attention 卸载到一个 kNN 索引，每个 decoder 层/头只检索 top-k keys；不改模型代码、不加可学权重，就能处理 500k token 输入并在长文档/书籍摘要上改进 BART、Longformer。

## 论文结论（摘要级，非全文精读）

- 提出 Unlimiformer：包装已有预训练 encoder-decoder Transformer，把 cross-attention 计算卸载到单个 k 近邻（kNN）索引，返回的 kNN 距离作为 attention 点积分数。
- kNN 索引可放在 GPU 或 CPU 内存并以亚线性时间查询；每个 decoder 层、每个 attention head 检索自己的 top-k keys，而不是对所有 key 做 attention。
- 在多个长文档与书籍摘要基准上评估：BookSum 上可处理 500k token 输入且测试时不截断；改进 BART、Longformer，不需额外可学权重、不需改代码。

## 对 SurgeMind 能拿来做什么（推断）

- 作为“稀疏检索式读出”的工程参照：若 SurgeMind 以后要从大量历史/场上活跃项中读出，top-k kNN 索引是一种有依据的稀疏化方案，而不是全量注意力。
- 提醒“读出长度”与“读出选择”可分开：不是把所有历史塞进上下文，而是让读出端按 query 检索 top-k；这与 128-token 场 + soft prefix 的读出问题有结构相似性，但对象和训练方式不同。
- 可作为实验对照思路：top-k 检索 vs 全量 softmax vs 场 top-k prefix，以区分瓶颈在检索选择还是状态→前缀映射。

## 不能说明什么 / 不能误用

- 针对 encoder-decoder 长输入/摘要，不是自回归 decoder-only Qwen3.5-2B 的通用替代；500k token 是 BookSum 实验设置，不是我们可复现的结论。
- 需要 kNN 索引/检索，不是零成本；不解决 Ebbinghaus/遗忘/自发，也不证明 SurgeMind 场读出有效。
- 摘要级，未读全文；不能把“无额外可学权重”理解为不用训练/适配（它仍依赖预训练模型和具体任务）。
