# 02 · Murre & Dros 2015 — Replication and Analysis of Ebbinghaus' Forgetting Curve

- **主题**：A 遗忘/多时间尺度（经验基准）
- **出处**：PLOS ONE 10(7): e0120644（2015-07-06）
- **作者**：Jaap M. J. Murre, Joeri Dros
- **DOI / 链接**：https://doi.org/10.1371/journal.pone.0120644
- **补充链接**：PLOS 文章页：https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0120644
- **本地 PDF**：[02_Murre_Dros_2015_Replication_Ebbinghaus_forgetting_curve.pdf](../pdf/02_Murre_Dros_2015_Replication_Ebbinghaus_forgetting_curve.pdf)（已下载；仅校验 `%PDF-` 头、大小、`%%EOF` 与 SHA-256，**未精读全文**）
- **证据级别**：**摘要级**（摘要/元数据来源：Europe PMC（PMID 26148023））。**未精读全文**；下文“论文结论”只依据摘要与元数据，“对 SurgeMind 的推断”是本项目内的推断，不是论文结论。
- **标签**：Ebbinghaus, forgetting curve, replication, savings method, retention, n=1

## 一句话

用一名被试、约 70 小时、20 分钟到 31 天的节省法重学，复现了 Ebbinghaus 遗忘曲线；曲线不完全平滑，作者判断很可能从 24 小时数据点起上跳。

## 论文结论（摘要级，非全文精读）

- 以 Ebbinghaus 1880 的 savings（重学节省）方法做复现：一名被试花 70 小时学习词表，并在 20 分钟、1 小时、9 小时、1 天、2 天、31 天后重学。
- 结果与 Ebbinghaus 原始数据相似；分析了系列位置对遗忘的影响，并比较多种数学方程对曲线及复现数据的拟合。
- 结论：Ebbinghaus 遗忘曲线确实被复现，但它并不完全平滑，最可能从 24 小时数据点开始出现一次上跳（摘要措辞为 most probably）。

## 对 SurgeMind 能拿来做什么（推断）

- 作为“遗忘形状”的外部经验参照，而非普适定律：引用时必须同时说明 n=1、无意义音节、节省法（重学节省）而非自由回忆/再认。
- 用于提醒 SurgeMind：exp3 的 recall 平台后塌不能被硬贴成平滑指数/对数曲线；若做对照，应报告指标口径、样本/种子、误差和 24h 上跳这类不光滑特征。
- 若后续以真实交互数据评估回忆/再激活，建议预注册“再激活/回忆概率”与 savings 的映射；不要把重学节省直接等同于本场 toy 的 recall，也不要把此曲线当训练目标。

## 不能说明什么 / 不能误用

- n=1、约 70 小时、19 世纪方法；不能代表所有个体、所有材料、所有时间尺度。
- 摘要只给拟合比较的结论，未给完整参数/误差/模型比较；“24 小时可能上跳”是作者判断，不是定论。
- 本笔记为摘要级，未精读全文；不能把此文的具体拟合参数直接搬到 SurgeMind 的 toy lag 上。

## 核验备注

- 任务简报中的“70 小时、20min–31d、不完全平滑、24h 可能上跳”均可在摘要中找到对应表述。
