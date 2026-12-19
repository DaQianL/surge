# 12b · Lester et al. 2021 — The Power of Scale for Parameter-Efficient Prompt Tuning

- **主题**：E 读出控制（Soft Prompt/规模效应）
- **出处**：arXiv:2104.08691（v1 2021-04-18；v2 2021-09-02；EMNLP 2021）
- **作者**：Brian Lester, Rami Al-Rfou, Noah Constant
- **DOI / 链接**：https://arxiv.org/abs/2104.08691
- **补充链接**：arXiv PDF：https://arxiv.org/pdf/2104.08691
- **本地 PDF**：[12b_Lester_2021_Prompt_Tuning.pdf](../pdf/12b_Lester_2021_Prompt_Tuning.pdf)（已下载；仅校验 `%PDF-` 头、大小、`%%EOF` 与 SHA-256，**未精读全文**）
- **证据级别**：**摘要级**（摘要/元数据来源：arXiv API）。**未精读全文**；下文“论文结论”只依据摘要与元数据，“对 SurgeMind 的推断”是本项目内的推断，不是论文结论。
- **标签**：prompt tuning, soft prompt, frozen LM, scale, T5, parameter-efficient, domain transfer

## 一句话

用反向传播学习 soft prompt 来条件化冻结 LM；在 T5 上模型超过数十亿参数后，prompt tuning 追平全量微调，且对域迁移更鲁棒；是 prefix-tuning 的简化。

## 论文结论（摘要级，非全文精读）

- 研究 prompt tuning：通过反向传播学习 soft prompts（不同于 GPT-3 的离散文本 prompt）来条件化冻结语言模型；端到端学习大幅优于 GPT-3 的 few-shot 学习。
- 在 T5 上做规模消融：随着模型超过数十亿参数，prompt tuning 缩小与全量微调的差距并匹配其强性能；作者指出这对共享/服务大模型有意义。
- 该方法是 prefix-tuning 的简化；冻结模型 + soft prompt 在域迁移鲁棒性方面优于全量微调。

## 对 SurgeMind 能拿来做什么（推断）

- 提示规模效应：soft prompt 的竞争力与模型规模有关；Qwen3.5-2B 只有 2B 级，不能假设 8-token 前缀像大模型那样有效；若读出弱，可能是前缀容量/规模问题，而非仅场状态无用。
- 作为最小 baseline 组合：zero-shot / 离散文本 prompt / 可训 soft prompt / 场状态→prefix；别把文本 prompt 的“加戏”误认为读出成功。
- “prefix 是简化版、可更简单”的思路：先试轻量 soft prompt，再上投影器/读出头；但必须留出验证集并做多 seed。

## 不能说明什么 / 不能误用

- 结论依赖 T5 规模与任务；不是任何模型/任何数据都“随规模追平”；摘要没有 2B 模型上的保证。
- Soft prompt 仍是任务特定、需训练；不是内存/遗忘机制，也不是零样本可解释控制。
- 摘要级，未读全文；不能把“prompt tuning 可匹配全量微调”移植到冻结 Qwen+场前缀而不做实验。
