# 13c · Turner et al. 2023 — Steering Language Models With Activation Engineering

- **主题**：E 读出控制（激活工程 ActAdd）
- **出处**：arXiv:2308.10248（v1 2023-08-20；v2 2024-10-10）
- **作者**：Alexander Matt Turner, Lisa Thiergart, Gavin Leech, David Udell, Juan J. Vazquez, Ulisse Mini, Monte MacDiarmid
- **DOI / 链接**：https://arxiv.org/abs/2308.10248
- **补充链接**：arXiv PDF：https://arxiv.org/pdf/2308.10248
- **本地 PDF**：[13c_Turner_2023_Activation_Engineering_ActAdd.pdf](../pdf/13c_Turner_2023_Activation_Engineering_ActAdd.pdf)（已下载；仅校验 `%PDF-` 头、大小、`%%EOF` 与 SHA-256，**未精读全文**）
- **证据级别**：**摘要级**（摘要/元数据来源：arXiv API）。**未精读全文**；下文“论文结论”只依据摘要与元数据，“对 SurgeMind 的推断”是本项目内的推断，不是论文结论。
- **标签**：activation engineering, activation addition, steering vector, prompt pairs, sentiment, detoxification, inference-time control

## 一句话

ActAdd 通过 prompt 对（如 Love vs Hate）的中间激活差得到 steering vector，在 forward pass 中加入；无需优化、只需一对数据，即可做情感转换/去毒等推理时控制。

## 论文结论（摘要级，非全文精读）

- 提出 activation engineering：在推理时修改激活以控制/引导模型输出，目标是弥补 prompt engineering/finetuning 未完全激发模型能力的问题。
- ActAdd 对比 prompt 对（如“Love” vs “Hate”）的中间激活计算 steering vector（引 Subramani et al. 2022）；在 forward pass 中加入 “Love” − “Hate” 向量。
- 在 negative-to-positive sentiment shift 与 detoxification 上达到 SOTA（使用 LLaMA-3、OPT 等），同时保留 off-target 任务性能；轻量：不需要 machine optimization，一对数据点即可快速迭代。

## 对 SurgeMind 能拿来做什么（推断）

- 最轻量的 steering baseline：若想测试“某个方向/某种语气能否影响 Qwen 输出”，ActAdd 成本最低，可先做 pilot（小样本、对照、盲评）。
- 对 SurgeMind 的读出：可把“场活跃方向”与 ActAdd 的提示对方向做对照，区分“状态读出”与“提示/激活扰动”；但只能作为探索性实验。
- 提醒：单对数据就能出效果，说明结果可能易受提示对选择/表面特征影响；必须有随机/反向/无关向量对照。

## 不能说明什么 / 不能误用

- 控制的是 topic/sentiment 等高层输出属性，不是记忆内容/遗忘；摘要中的 SOTA 限于其基准，不是通用能力。
- “无需优化”不等于“无副作用/无模型依赖”；单对数据也意味着方差与伪影风险；不能当神经机制证据。
- 摘要级，未读全文；不能证明 SurgeMind 场状态可通过 ActAdd 被读出。
