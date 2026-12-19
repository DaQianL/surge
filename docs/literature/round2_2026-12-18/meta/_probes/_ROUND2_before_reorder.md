# SurgeMind 第二轮文献综合备忘（2026-12-18）

> **主题**：A 遗忘/多时间尺度；B 巩固/间隔/干扰；C 临界/自发；D 稀疏活跃集；E 读出控制。  
> **文献范围**：25 篇——任务简报列出的开放/免费 16 篇、付费/仅元数据 9 篇。  
> **阅读级别**：全部为**摘要级**；已下载的 PDF 只做了文件头/大小/`%%EOF`/SHA-256 校验，**没有精读全文**。  
> **配套**：短笔记在 `notes/`（每篇一个 `.md`）；PDF 在 `pdf/`；元数据/下载记录/清单在 `meta/`；核验脚本在 `tools/`。  
> **约定**：本文把 **【论文结论】**（仅摘要/元数据明确陈述）与 **【对 SurgeMind 的推断】**（项目内推理）严格分开；不把论文结果当作本项目已实现或已证明。引用任何精确数字/公式前，请回原文核对；本次没有用外部模型生成结论。

---

## 0. 一页结论（先看）

1. **没有一篇论文直接验证“涨落场 + 低幅换手 + L3 慢层 + Qwen 前缀”这套架构**。它们提供的是机制约束、设计空间、对照方法和可证伪预测；任何“文献证明我们路线”的写法都过度。
2. **exp3 的 Ebbinghaus 失败，最一致的文献线索不是“再调曲线”，而是异质时间尺度/多状态 + 真实环境统计**：Fusi 2005 的多档级联、Benna & Fusi 2016 的快慢变量与近线性容量、Lahiri & Ganguli 2013 的复杂突触/首达时间、Amit & Fusi 1994 的有限状态与稀疏编码、Anderson & Schooler 1991 的环境频率/近因统计，都指向“有效寿命分布要宽”，而不是一条均匀慢迹。但“加几层慢变量就会类艾宾浩斯”仍是**推断**，必须前向、预注册、held-out 验证。
3. **遗忘至少有三类来源要分开**：未巩固记忆受干扰（Wixted 2004；Anderson & Schooler 1991）、主动/默认擦除（Davis & Zhong 2017）、有限状态覆盖/多时间尺度保护（Amit & Fusi 1994；Fusi 2005；Benna & Fusi 2016；Lahiri & Ganguli 2013；Roxin & Fusi 2013）。SurgeMind 目前实现的主要是“换手导致伙伴绑定丢失”，不能直接等同于生物遗忘。
4. **巩固/间隔/干扰**：Roxin & Fusi 2013 的多区快→慢迁移、Clopath et al. 2008 的共享蛋白合成模型、Frey & Morris 1997 / Redondo & Morris 2011 的 tag/capture、Cepeda et al. 2006 的 ISI×保留间隔交互，共同指向**时间窗 + 共享资源 + 间隔-保留交互**；比全局加 boost 更值得做，也更可证伪。
5. **临界/自发**：Beggs & Plenz 2003 的幂律指数约 -3/2、分支参数接近 1 是经典结果；Plenz et al. 2021 强调多种 motif、E/I 与神经调质、外部驱动，且领域对临界性有争议；Christoff et al. 2016 只给自发思维的概念框架。**不要把“自发言语/幂律样波动”直接当成临界性证据。**
6. **稀疏/容量**：Fusi 2021、Amit & Fusi 1994、Bricken & Pehlevan 2021 支持“稀疏编码/低编码水平可提高容量”和“attention 在特定条件下可近似 SDM”。对 SurgeMind 的直接要求是报告 active-set 稀疏度/相关性/检索方式，而不是只报 top-1；但“更稀疏一定更好”是误读。
7. **读出控制**：Unlimiformer / Infini-attention 是长上下文读出架构的参照；Prefix-Tuning / Prompt Tuning 证明冻结 LM + 连续前缀可行，但任务特定且依赖规模；CAA / RepE / ActAdd 证明激活层 steering 可以改变行为。**它们都不证明 exp4 的零训练 top-8 前缀有效**；当前最该做的是离线拟合一个小读出头，并配齐 no-prefix / shuffled / text-prompt 对照、多 seed 与盲评。

---

## 1. 证据边界与本次核验

### 1.1 两种陈述的区分

- **【论文结论】**：只取摘要/元数据明确写出的内容。摘要没有说的，不补成“论文已证明”。
- **【对 SurgeMind 的推断】**：把论文当作设计约束/类比/实验动机时，我们自己的推理。它需要实验验证，不能作为文献事实引用。
- **【不能说明什么】**：每篇都列出误用风险，尤其是“生物机制直接搬到 token 场”“把相关当因果”“把标题当结论”。

### 1.2 获取与校验状态

- **开放/免费 16 篇**：任务简报列出的 16 篇中，15 篇已取得 PDF 并通过校验（`%PDF-` 头、>100 KB、尾部 `%%EOF`、SHA-256）；**Davis & Zhong 2017 未取得 PDF**——Europe PMC/Cell 官方入口返回 403，PMC 直接 PDF 入口返回 proof-of-work 人机验证页；按任务要求“下载失败就记录失败、不硬来”，**未绕过验证**，其笔记为摘要级、未读全文。
- **付费/仅元数据 9 篇**：全部没有下载 PDF，只记录 DOI/链接/摘要级要点；按任务口径不找盗版。Cepeda et al. 2006 的 Europe PMC 元数据里出现一个 eScholarship 链接，但该篇按任务分类归入付费/仅元数据组，本次**未下载**；若以后要取作者稿，应先确认许可。
- **访问状态细节**：Beggs & Plenz 2003 与 Davis & Zhong 2017 在 Europe PMC 都标 `isOpenAccess=N`，但 `inEPMC=Y`（PMC 可读）。本库对 Beggs 按“免费可读”存档，并标明 Crossref 的 CC BY-NC-SA 4.0；对 Davis 不称 CC BY，且因下载失败仅有摘要笔记。Roxin & Fusi 2013、Murre & Dros 2015 为 PLOS CC BY；Clopath et al. 2008 为 PLOS 开放获取（Crossref license 字段为空，本库按 PLOS 开放获取处理）。
- **下载/校验证据**：`meta/download_log.json`、`meta/pdf_manifest.json`、`meta/round2_metadata.json`；逐篇笔记里也写明 PDF 状态。

### 1.3 与任务简报的核对差异（引用前请注意）

| 项目 | 任务简报 | 本次核对结果 / 处理 |
|---|---|---|
| Roxin & Fusi 2013 卷期 | PLoS Comput Biol **9(2)**:e1003146 | Crossref、Europe PMC、PLOS 文章页 `citation_issue=7` 三方一致：**9(7):e1003146**（2013-07-25）。本库按 9(7) 记录，建议后续引用同步更正。 |
| Plenz et al. 2021 临界性 | 综述；临界性有争议 | 摘要自称“compelling evidence for SOC”；“争议”不在摘要内，来自任务简报/领域背景。本库并列记录：**论文摘要立场 ≠ 领域共识**，按有争议处理。 |
| Fusi, Drew & Abbott 2005 | “幂律保留动机” | 摘要只讲多状态级联、宽时间尺度、兼顾存储与保持；**未出现“幂律”**。该说法需读全文核实；本库不把它当摘要级论文结论。 |
| Lahiri & Ganguli 2013 | “多状态突触/首达时间/容量-寿命” | 摘要明确：标量突触容量受限、复杂突触分子网络、首达时间框架；**“容量—寿命前沿”的具体公式/结论摘要未给**，笔记中已注明。 |
| Davis & Zhong 2017 访问 | 开放获取/可下载，PMC5657245 | PMC 可读，但 Europe PMC 标 `isOpenAccess=N`，PMC PDF 下载被人机验证拦截；本库记为“免费可读但本次未取得 PDF”，不称 CC BY。 |
| Cepeda et al. 2006 | 付费/仅元数据 | 按任务归类未下载；Europe PMC 元数据中虽有 eScholarship 链接，也未取用。 |
| 年份/卷期小差异 | Redondo & Morris 2011；Wixted 2004 等 | Redondo & Morris：卷 12(1):17–30，在线 2010-12-20，常用引用年份 2011；Wixted：Crossref 记 55(1):235–269。均按正式卷期/常用年份记。 |

---

## 2. 主题 A：遗忘/多时间尺度

**这一主题的问题**：遗忘到底是什么？为什么保持曲线常呈“先快后慢/长尾”？如何在不写死公式的情况下得到异质寿命？对 SurgeMind 而言，exp3 的“平台后塌”是当前最直接的未解问题，因此 A 主题优先。

### A1. Murre & Dros 2015 — 复现 Ebbinghaus 遗忘曲线

- **【论文结论｜摘要级】** 一名被试花 70 小时，用 savings（重学节省）方法在 20 分钟、1 小时、9 小时、1 天、2 天、31 天后重学；结果与 Ebbinghaus 1880 原始数据相似。作者分析系列位置与多种拟合方程，结论是曲线被复现，但**不完全平滑，最可能从 24 小时数据点开始上跳**。
- **【对 SurgeMind 能拿来做什么】** 作为外部经验参照/复现基准，而不是目标损失；提醒我们报告指标口径（savings vs 自由回忆 vs 场 recall）、不光滑/个体差异，以及“平台后塌”不能靠硬贴平滑曲线掩盖。
- **【不能说明什么】** n=1、约 70 小时、无意义音节、节省法；不能代表所有个体/材料/时间尺度，也不能把 24 小时上跳当定论。摘要没有完整拟合参数/误差。**不能把此曲线参数直接当作 toy lag 的拟合目标。**
- 笔记：[02_Murre_Dros_2015](notes/02_Murre_Dros_2015_Replication_Ebbinghaus_forgetting_curve.md) · PDF：`pdf/02_Murre_Dros_2015_Replication_Ebbinghaus_forgetting_curve.pdf`

### A2. Wixted 2004 — 日常遗忘主要是干扰未巩固记忆

- **【论文结论｜摘要级】** 传统理论依赖 cue-overload（A-B, A-C）干扰，但作者综合心理学、精神药理学与神经科学证据，认为这类程序主要解释实验室遗忘；日常遗忘更可能来自另一种干扰：**新形成、尚未巩固的记忆容易受到心理活动与记忆形成的干扰**，即使干扰活动与原学习材料不相似。该解释可说明睡眠、酒精、苯二氮䓬类为何改善近期词表记忆，并与海马 LTP 的诱导/维持一致。
- **【对 SurgeMind 能拿来做什么】** 为“遗忘不是单一指数衰减”提供依据；建议把“时间流逝”与“新输入干扰”分离成两个因子，测试刚写入后的干扰窗口，以及离线/静置期是否起保护作用。
- **【不能说明什么】** 2004 年综述/理论，不是新实验；付费未读全文，具体证据强度/争议未核。讨论人类/动物记忆与海马 LTP，不是 LLM；把“不是被动衰退”当作任务简报的概括可以，但不宜过度延伸成“衰退完全不存在”。
- 笔记：[16_Wixted_2004](notes/16_Wixted_2004_Psychology_neuroscience_forgetting.md)（付费，无 PDF）

### A3. Davis & Zhong 2017 — 主动遗忘：默认状态与巩固竞争

- **【论文结论｜摘要级】** 综述主动遗忘机制：神经发生、干扰、内在遗忘（intrinsic forgetting）。内在遗忘是大脑慢性信号系统，缓慢降解分子/细胞记忆痕迹；研究最清楚的通路是“forgetting cells”向 engram cells 释放多巴胺，激活 Rac1/Cofilin，改变肌动蛋白骨架与神经元/突触结构。作者提出：**内在遗忘可能是大脑默认状态，持续促进擦除，并与巩固等稳定化过程竞争。**
- **【对 SurgeMind 能拿来做什么】** 支撑“遗忘可以是主动/默认过程”的设计：把低幅→换手/解绑作为默认运行的竞争过程，而不是只加一个 decay；并据此区分“写入不足/未巩固”“干扰/竞争”“主动擦除”三类来源。
- **【不能说明什么】** 生物学 Perspective，主要基于果蝇/啮齿类等；不能证明 LLM/语义场需要或已经实现主动遗忘，也不把多巴胺/Rac1 直接映射成我们的变量。**本次未取得 PDF，未读全文**（下载失败详情见笔记）。
- 笔记：[06_Davis_Zhong_2017](notes/06_Davis_Zhong_2017_Biology_of_Forgetting.md)（PMC 可读；PDF 下载失败，无本地 PDF）

### A4. Fusi, Drew & Abbott 2005 — 多状态级联：兼顾存储与保持

- **【论文结论｜摘要级】** 存储日常经历需要高可塑性，保留记忆则需要抵抗后续活动改写；switch-like 突触在“转变概率高易覆盖 / 概率低难存储”之间两难。作者构建**每个突触具有不同可塑性水平的多状态级联**，由 metaplastic transitions 连接；该模型兼顾高存储与长保持，显著优于替代模型；并建议记忆存储需要多状态、宽时间尺度动力学的突触，提出实验检验。
- **【对 SurgeMind 能拿来做什么】** 为“多档级联/多时间尺度”提供经典动机：不要把所有慢变量做成同一档；可试快/中/慢多档状态，让状态间转移速率不同。对 exp3 的启发是：每条关联的耐久度/保护可以分档，而不是全体共享一个慢迹。
- **【不能说明什么】** 付费，仅元数据/摘要级，**未读全文**；具体模型参数、保留曲线形状/是否幂律、与替代模型比较的数值均未核。任务简报的“幂律保留动机”在摘要中没有直接依据。不能直接说“加三个慢档就会类艾宾浩斯”。
- 笔记：[14_Fusi_Drew_Abbott_2005](notes/14_Fusi_Drew_Abbott_2005_Cascade_models.md)（付费，无 PDF）

### A5. Benna & Fusi 2016 — 快→慢变量、双向交互、近线性容量

- **【论文结论｜摘要级】** 构建广泛一类多时间尺度耦合突触模型，保护大量记忆免于覆盖。机制是：先在快变量中存记忆，再逐步迁移到慢变量；**快慢变量交互是双向的**。记忆容量随突触数**几乎线性**增长（较先前模型的平方根 scaling 是实质改进）；模型对参数扰动鲁棒；可解释 delayed expression、metaplasticity 与 spacing effects。
- **【对 SurgeMind 能拿来做什么】** 与 Roxin & Fusi 2013 的系统级迁移互补（本文是突触级）；对 L2→L3 的启发是“先快后慢、双向作用”而非单向覆盖。可把容量随规模、复习间隔、延迟读出分别转成实验假设，不只看单条遗忘曲线。
- **【不能说明什么】** 付费，仅元数据/摘要级，**未读全文**；不能引用具体模型形式、参数或容量系数。“近线性”是其模型结果，不是 128/512-token 场的结果；spacing effects 是模型可解释性质，不等于全部人类间隔效应已被证明。
- 笔记：[15_Benna_Fusi_2016](notes/15_Benna_Fusi_2016_Computational_principles_synaptic_consolidation.md)（付费，无 PDF）

### A6. Lahiri & Ganguli 2013 — 复杂突触与首达时间框架

- **【论文结论｜摘要级】** 标量突触（有限个可区分强度）的网络记忆容量显著受限；要理解分子复杂性对学习记忆的贡献，需把突触视为具有许多内部状态的动力系统。作者发展数学定理，刻画复杂突触（本身是分子网络）的结构组织与记忆性质的关系；在证明中提出基于**首达时间（first passage time）**的框架，对内部状态排序，简化结构—功能关系。
- **【对 SurgeMind 能拿来做什么】** 比“多几个慢变量”更一般：关键不只是状态数，而是内部状态拓扑如何决定逃逸/首达时间分布，进而影响保持与容量。可比较单慢迹、级联、带逃逸的慢态等状态拓扑；这为“多时间尺度”提供了比调曲线更有机制约束的对照。
- **【不能说明什么】** NeurIPS 2013 理论论文，对象是突触/神经网络，不是语义场/Transformer；摘要没有实验/应用数字。“容量—寿命前沿”的具体公式/结论未在摘要中给出，需读全文；不能把 first-passage time 直接等同于我们的换手时间/回忆潜伏期。
- 笔记：[08_Lahiri_Ganguli_2013](notes/08_Lahiri_Ganguli_2013_Memory_frontier_complex_synapses.md) · PDF：`pdf/08_Lahiri_Ganguli_2013_Memory_frontier_complex_synapses.pdf`

### A7. Anderson & Schooler 1991 — 环境统计反映在记忆中

- **【论文结论｜摘要级】** 人类具体记忆的可用性与先前暴露的频率、近因、模式有可靠关系。考察 New York Times、父母言语、电子邮件等环境来源：某记忆被需要的概率也显示与频率、近因、暴露模式相似的关系，且环境关系与记忆关系相同。作者论证人类记忆之所以如此，是因为它适应这些环境关系，并讨论练习函数、保持函数、spacing effect、练习程度与保持的关系。
- **【对 SurgeMind 能拿来做什么】** 为“保持/遗忘形状可能反映环境统计，而非固定生物常数”提供强动机；也支持 exp3 下一步“用真实共现/频率数据定异质强度/寿命”，而不是从 Ebbinghaus 残差调参。可以把它读成“先定环境先验，再看场是否自然给出长尾”，而不是“把曲线写进动力学”。
- **【不能说明什么】** 付费，仅元数据/摘要级，**未读全文**；1991 年环境样本（NYT、父母言语、email）与现代聊天/语义场不同；相关性/适应性论证不是因果实验；不能把其具体分布直接当我们的数据。
- 笔记：[20_Anderson_Schooler_1991](notes/20_Anderson_Schooler_1991_Reflections_environment_memory.md)（付费，无 PDF）

### A 主题小结：对 SurgeMind 的可检验含义（推断）

- **不要只加“一个更慢的衰减”**。如果所有记忆共享近似均匀的慢保护，保持曲线天然容易呈“平台后塌”；exp3 的 no_slow 与探索性 durability 先验已经指向这个诊断。更有依据的方向是**宽分布的耐久度/多档状态**，而耐久度的先验最好来自真实共现/频率/近因（Anderson & Schooler 1991），或至少用 log-spaced 多档作为机制对照（Fusi 2005；Benna & Fusi 2016；Lahiri & Ganguli 2013）。
- **把“干扰”从“时间”里拆出来**：Wixted 2004 与 Davis & Zhong 2017 都提示，记忆命运受写入后的活动/竞争影响；SurgeMind 可以做“静置 vs 新消息干扰”的对照，而不是只按 lag 画曲线。
- **把“异质寿命”与“多区迁移”分开检验**：多档状态（Fusi 2005；Amit & Fusi 1994）是“每条记忆/每个突触的寿命分布”；Roxin & Fusi 2013 是“多区不同可塑性 + 跨区转移”。二者都可能产生更长的有效保持，但机制和实验预测不同；先做前者，再做迁移，避免一锅炖。
- **不能宣称**：这些论文没有一篇证明“SurgeMind 的涨落场就是突触级联/多区系统”，也没有证明“这样改就会得到 Ebbinghaus 曲线”。它们只提供设计依据与可证伪预测。

---

## 3. 主题 B：巩固/间隔/干扰

**这一主题的问题**：记忆写入后如何被稳定/保护/转移？复习为何有时有效、有时无效？对 SurgeMind 而言，exp3 只在部分 lag 看到复习正信号，而 Roxin、Clopath、Frey/Redondo、Cepeda 给出了一组更精细的假说：时间窗、共享资源、迁移、间隔-保留交互。

### B1. Roxin & Fusi 2013 — 多区不同可塑性 + 快→慢迁移

- **【论文结论｜摘要级】** 高可塑性突触带来强但易覆盖的记忆，低可塑性带来持久但弱的记忆；将记忆系统分为不同可塑性区域，并把信息从高可塑性区转移到低可塑性区，可克服强度—寿命权衡。摘要称记忆寿命提升与记忆区数成正比；初始记忆强度可比未分区系统高若干数量级；作者把这视为系统级记忆巩固的计算原因。**元数据更正：9(7):e1003146，不是 9(2)。**
- **【对 SurgeMind 能拿来做什么】** 为“快层→慢层/多区”提供理论动机：可设计“单慢层 vs 2–3 级级联、迁移开/关”的对照，看是否同时改善强度与寿命；也提示不同记忆可有不同有效寿命，而不是全体共享一个慢保护。
- **【不能说明什么】** 模型对象是神经元网络突触权重与区域，不是 token 场/Transformer；寿命与区数成正比、初始强度高若干数量级都是其模型结果，不能直接推定我们加两个慢层就获得线性增益。摘要级，未读全文。
- 笔记：[01_Roxin_Fusi_2013](notes/01_Roxin_Fusi_2013_Efficient_partitioning_memory_systems.md) · PDF：`pdf/01_Roxin_Fusi_2013_Efficient_partitioning_memory_systems.pdf`

### B2. Clopath et al. 2008 — Tag-Trigger-Consolidation 模型

- **【论文结论｜摘要级】** 模型覆盖 LTP/LTD 早期诱导、突触标签、蛋白合成触发与晚期缓慢巩固；解释 synaptic tagging and capture、cross-tagging、LTP/LTD 晚相及电压/频率依赖。早期→晚期 LTP 的稳定化依赖共享的蛋白合成动力学；其功能后果是：同一突触后神经元上已稳定的强/弱模式能较好抵抗随后单个突触的 LTP/LTD 改写。
- **【对 SurgeMind 能拿来做什么】** 把“巩固”细化成“稳定化阶段 + 共享资源 + 对已稳定模式的保护”；可操作化为 tag/eligibility 窗口、共享保护预算，而不是全局加 boost。也能帮助解释为什么“全局增强”会变成均匀保护、反而不像 Ebbinghaus。
- **【不能说明什么】** 生物突触可塑性数学模型，不是认知/语言模型；不能证明 L3/慢迹/换手就是突触巩固；摘要未给可直接搬用的时间常数/参数；3 小时级标签衰减来自 Frey & Morris 1997，不是本文直接给。摘要级，未读全文。
- 笔记：[03_Clopath_2008](notes/03_Clopath_2008_Tag_Trigger_Consolidation.md) · PDF：`pdf/03_Clopath_2008_Tag_Trigger_Consolidation.pdf`

### B3. Frey & Morris 1997 — 突触标签实验：弱刺激可被另一输入强刺激“拯救”

- **【论文结论｜摘要级】** early LTP（<3h）可用转录/翻译抑制剂与 late LTP 分离；作者提出突触在受刺激时产生短时、蛋白合成非依赖的 “synaptic tag” 来捕获相关蛋白。实验：弱 tetanic 刺激（通常仅 early LTP）或重复 tetanization + 蛋白合成抑制剂，若同一群神经元的另一输入先前接受重复 tetanization，则可产生蛋白合成依赖的 late LTP；**标签在 <3h 内衰减**。结论：LTP 持久性不只取决于诱导时的局部事件，也取决于神经元先前活动。
- **【对 SurgeMind 能拿来做什么】** 给“弱记忆可被邻近强事件拯救”提供机制原型：带时间窗的 tag/eligibility + 共享可塑性资源。可以设计“弱 cue + 强事件在窗口内/外”“强事件单独”“弱 cue 单独”的对照，并把“共享资源是否饱和”纳入测量。
- **【不能说明什么】** 付费，仅元数据/摘要级，**未读全文**；海马切片 LTP 实验，不是行为记忆/AI；3 小时是此实验的 tag 衰减，不能直接换算成我们的 tick/天；LTP 不等于完整记忆。无 PDF。
- 笔记：[17_Frey_Morris_1997](notes/17_Frey_Morris_1997_Synaptic_tagging_LTP.md)（付费，无 PDF）

### B4. Redondo & Morris 2011 — 标签与捕获假说的修订

- **【论文结论｜摘要级】** 蛋白合成依赖 LTP 的 tag/capture 假说：诱导只创造持久改变的可能性，而非承诺；诱导前后其他神经活动也可决定是否持久。新发现促使修订：局部、突触特异的 “tagged” 状态与 LTP 表达是可分离的；功能可塑性与结构可塑性机制有重大差异。作者呼吁修订理论以纳入分子/结构过程；新的行为研究把假说转译到学习与新记忆巩固。
- **【对 SurgeMind 能拿来做什么】** 提醒把“被标记/易被巩固”与“已稳定保持”建成两个变量分别测；支持“之前/之后的其他活动可决定命运”，对应强事件前/后配对、干扰事件设计；也提醒最终用行为/读出指标验收，而不是只看内部变量。
- **【不能说明什么】** 付费综述，仅元数据/摘要级，**未读全文**；不提供可直接用的模型/参数；主要是 LTP/海马/行为转译，不是 LLM；“behavioral studies translated” 不等于所有行为效应都稳健/普适。
- 笔记：[18_Redondo_Morris_2011](notes/18_Redondo_Morris_2011_Synaptic_tagging_capture.md)（付费，无 PDF）

### B5. Cepeda et al. 2006 — 间隔效应元分析：ISI × 保留间隔

- **【论文结论｜摘要级】** 元分析纳入 **317 个实验、184 篇文章、839 项评估**；考察 spacing（集中 vs 间隔）、lag（短 vs 长间隔）、expanding ISI 效应。结果表明 **ISI 与 retention interval 共同影响最终保持**；具体地，产生最大保持的 ISI 随 retention interval 增加而增加。
- **【对 SurgeMind 能拿来做什么】** 这是“复习间隔”最直接的外部依据：不应期待固定最佳间隔；应联合操纵 ISI × 保留间隔，寻找交互。exp3 只在部分 lag 有正信号，与“最佳间隔随保留间隔变长”并不矛盾；下一步应做 2–3 个复习 ISI × 2–3 个测试延迟的预注册实验，扩大 seeds 并报告 CI。
- **【不能说明什么】** 付费，仅元数据/摘要级，**未读全文**；元分析是言语回忆任务，不是语义场/生成；不能直接给 toy tick 的“最佳 lag”，也不能引用具体最佳间隔小时数（摘要未给）；行为层面证据，不能证明突触机制或 LLM 会从间隔受益。
- 笔记：[19_Cepeda_2006](notes/19_Cepeda_2006_Distributed_practice.md)（付费，无 PDF）

### B 主题小结：对 SurgeMind 的可检验含义（推断）

- **巩固不是“再多写几次”**，而更可能是“在时间窗内把弱痕迹标记/保护/转移到更慢存储”。对应到 SurgeMind：可以尝试 **tag/eligibility + 共享保护预算** 的 toy 机制，或 **多档/多区迁移**；二者都比全局增强更能解释“为何只有部分 lag 的复习有效”。
- **Roxin 与 Clopath/Benna 的层次不同**：Roxin 是系统级分区迁移；Clopath 是突触级共享蛋白合成；Benna 是突触内快慢变量。对 SurgeMind 的映射只能分层借用，不能把三者混成一个“巩固模块”。
- **实验建议**：先做“弱 cue + 强事件窗口”与“ISI×保留间隔”两个小实验；每个都带预注册窗口/因子/主指标，并保留 no-swap、no-slow、uniform 对照。不要用 Ebbinghaus 残差直接调这些参数。
- **不能宣称**：这些机制是生物事实的类比，不是我们场动力学的已验证机制；3 小时等生物时间不能直接换算为 tick。

---

## 4. 主题 C：临界/自发

**这一主题的问题**：SurgeMind 的“冥想/自发读出”要不要用临界性、雪崩、自组织临界来解释？文献给的答案是：可以借统计语言与控制参数，但**不能把临界性当既定解释**。

### C1. Beggs & Plenz 2003 — 神经元雪崩

- **【论文结论｜摘要级】** 60 通道多电极阵列记录成熟器官型皮层培养与急性大鼠皮层切片的自发 LFP；传播符合临界分支过程：事件大小幂律指数约 **-3/2**，分支参数接近临界值 **1**。仿真显示分支参数接近 1 时前馈网络信息传输优化、同时避免兴奋失控。作者认为雪崩可能是皮层网络一般属性，不同于振荡/同步/波状活动，并满足信息传输与稳定性的竞争需求。
- **【对 SurgeMind 能拿来做什么】** 若要做临界性研究，应预注册分支比/雪崩大小分布等可证伪统计，并与非临界对照（不同增益、no_attention、no_meditation 等）比较；“信息传输 vs 失控兴奋”的权衡可作为调参与评估动机（对应 exp4 的 idle 过活跃/冥想强弱不均）。
- **【不能说明什么】** 离体大鼠皮层切片/培养、LFP，不是完整大脑/认知/语言；不能直接外推到 128-token 语义场或 Qwen 读出；幂律可由多种机制产生，不能把 -3/2 当必须拟合的目标；领域对临界性有争议。摘要级，未读全文。
- 笔记：[04_Beggs_Plenz_2003](notes/04_Beggs_Plenz_2003_Neuronal_avalanches.md) · PDF：`pdf/04_Beggs_Plenz_2003_Neuronal_avalanches.pdf`

### C2. Plenz et al. 2021 — SOC 综述：多 motif、控制参数与争议

- **【论文结论｜摘要级】** 综述哺乳动物皮层可能表现 SOC 的实验证据；离体分层皮层可自组织出四种 motif：up-states、振荡、神经元雪崩、coherence potentials。up-state 中嵌套 theta/gamma 同步并嵌入雪崩（斜率 -3/2、分支参数 1）；这些在器官型培养/急性切片浅层自主出现、受稳态调节、显示时间尺度分离。雪崩在外部驱动下出现；控制参数是 E/I 平衡与多巴胺；解离皮层培养（缺分层结构）不见这套动力学，而更像一级相变。摘要认为这些为 SOC 提供有力证据。
- **【对 SurgeMind 能拿来做什么】** 提醒“临界性”不是单一指标，而是一组 motif + 多个控制参数（E/I、神经调质、外部驱动、时间尺度分离）；如果我们要借这个概念，先定义要解释的 motif（自发读出？幅度雪崩？振荡？慢波动？），不要混成一个“临界”说法。E/I、神经调质、外部驱动可作变量清单，但每一步只能做消融/对照。
- **【不能说明什么】** 40 页综述，证据主要来自离体/切片；不能直接推广到完整大脑/认知/语义场/LLM。摘要称 SOC 证据“compelling”，但领域是否普遍接受有争议（任务简报；本库未独立做系统综述）；**不能把摘要立场当共识**。本次仅摘要级，未读全文。
- 笔记：[05_Plenz_2021](notes/05_Plenz_2021_Self_Organized_Criticality_Brain.md) · PDF：`pdf/05_Plenz_2021_Self_Organized_Criticality_Brain.pdf`

### C3. Christoff et al. 2016 — 自发思维的动态框架

- **【论文结论｜摘要级】** 多数 mind-wandering 研究把它描述为任务无关/刺激独立内容的状态，却忽略其 dynamics（状态如何随时间变化）。作者提出动态框架，把 mind-wandering 视为 spontaneous-thought 家族的一员（还包括 creative thought、dreaming），并讨论大规模脑网络招募与抑郁/焦虑/ADHD 等。该框架可启发对自发思维改变相关精神障碍的理解。
- **【对 SurgeMind 能拿来做什么】** 仅作为概念框架：关注自发状态的时间动态、与任务无关/刺激独立、以及“自发性家族”的边界；有助于写作/术语区分，提醒用动态指标（持续性/切换/与外部任务耦合）而非只测“是否发声”。
- **【不能说明什么】** 付费，仅元数据/摘要级，**未读全文**；认知神经科学综述/框架，不是计算模型/AI 实现；不能证明 SurgeMind 的冥想机制或特定神经相关；无实验/参数。“mind-wandering 是 spontaneous thought 家族成员”不等于我们的自发言语已验证为 mind-wandering。**概念类比，不证明机制。**
- 笔记：[22_Christoff_2016](notes/22_Christoff_2016_Mind_wandering_spontaneous_thought.md)（付费，无 PDF）

### C 主题小结：对 SurgeMind 的建议（推断）

- **短期不要把“临界性”当主要验收或解释**。如果要做，先预注册统计与对照（分支比、雪崩大小/时长分布、null 模型/消融），且不要以 -3/2 或“自发言语多”为目标；否则很容易把调参伪影说成临界性。
- **Plenz 的“外部驱动”提醒很重要**：SurgeMind 中消息是外部驱动，冥想是内部重合；文献中的雪崩是在外部驱动条件下出现，不能把冥想自燃直接类比成自发雪崩。
- **Christoff 只借概念**：可以把“冥想/自发读出”放在 spontaneous thought 的讨论框架里，但不要声称实现了 mind-wandering、默认模式网络或意识。

---

## 5. 主题 D：稀疏活跃集

**这一主题的问题**：SurgeMind 只应让少量方向活跃/被读出吗？稀疏性带来什么容量收益，代价是什么？attention 作为联想记忆该如何理解？

### D1. Amit & Fusi 1994 — 有限状态突触、palimpsest 与低编码水平

- **【论文结论｜摘要级】** 有限稳定态突触在持续学习中记忆是 palimpsest（新写覆盖旧），容量一般低至 log N；除非学习参数（编码水平、增强/抑郁转移概率、稳定态数）随 N 调整。两稳定态突触网络若编码水平低、抑郁与增强平衡，可动态学习并达到最优存储效率、保持 palimpsest，且联想记忆维持无限久。作者建议生物可能采用这种易实现方案；另讨论可变稳定态数。
- **【对 SurgeMind 能拿来做什么】** 对“稀疏活跃集”直接相关：低编码水平（稀疏）是有限状态突触兼顾容量/保持的条件；active-set 稀疏度是容量关键参数，不只是工程省算。也提醒有限精度/持续学习会覆盖，若要 palimpsest 必须管理稀疏度与增强—抑郁平衡；两态在特定条件下也可最优，并非状态越多越好。
- **【不能说明什么】** 付费，仅元数据/摘要级，**未读全文**；1994 年联想记忆理论模型，不是语义场/Transformer；log N 界依赖 uncorrelated stimuli/模型假设，不能直接套到 128-token 场；“两态可最优”有严格条件（低编码、平衡、参数可随 N 调整），不能简化为“两态就是最优”；不能证明我们的 top-k 读出达到该最优。
- 笔记：[21_Amit_Fusi_1994](notes/21_Amit_Fusi_1994_Material_synapses.md)（付费，无 PDF）

### D2. Fusi 2021 — 记忆容量取决于复杂度、稀疏性、相关性与检索

- **【论文结论｜摘要级】** 综述记忆容量理论：容量取决于突触复杂度、表征稀疏性、记忆间时空相关性、具体检索方式；当突触只能有限精度修改时复杂度重要；稀疏性可大幅提高容量，尤其对结构化（相关）记忆有益。理论工具可指导记忆实验设计与解释。
- **【对 SurgeMind 能拿来做什么】** 为“稀疏活跃集”提供理论语言：可把 active-set 大小、稀疏度、记忆相关性、检索方式作为实验因子；当前 top-k 稀疏读出、128-token 共现图、Qwen embedding 相关性都会影响有效容量；建议报告这些量，而非只报 top-1/生成样例。也提醒“检索方式是容量的一部分”——top-k、softmax、阈值、prefix 读出可能对应不同有效容量。
- **【不能说明什么】** 理论综述/书章预印本（arXiv 注：与 1706.04946 有大量文本重叠），不是对 SurgeMind 架构的评估；不能直接把结论换算成我们的容量数字；摘要只给定性结论，未读全文，不能引用具体 scaling 指数；稀疏性并非无条件更好（摘要强调结构化/相关记忆）。
- 笔记：[07_Fusi_2021](notes/07_Fusi_2021_Memory_capacity_neural_network_models.md) · PDF：`pdf/07_Fusi_2021_Memory_capacity_neural_network_models.pdf`

### D3. Bricken & Pehlevan 2021 — Attention 近似稀疏分布式记忆（有条件）

- **【论文结论｜摘要级】** 展示 Transformer attention 在特定数据条件下与 Kanerva 的 Sparse Distributed Memory（SDM，一种生物合理的联想记忆模型）密切相关；在预训练 GPT-2 中确认这些条件满足；讨论 attention–SDM 映射的计算/生物学解释。措辞是“closely related under certain data conditions”，不是无条件等价。
- **【对 SurgeMind 能拿来做什么】** 为“注意力是耦合/联想检索”提供理论类比：attention 可被理解为稀疏联想记忆的近似读出，而不只是分类头；有助于解释为何保留注意力底座合理。若把场内关联图/注意力读成联想检索，可借 SDM 的稀疏地址、内容寻址视角设计 active set 与读出——但需先核对我们的数据/注意力是否满足条件。
- **【不能说明什么】** 结论有条件、验证主要在 GPT-2；不等于任何 attention 都是 SDM，也不证明 SurgeMind 的固定共现图注意力是 SDM；不是记忆增强方法，没有遗忘/巩固方案；SDM 是“生物合理”的模型，不等于生物真实。摘要级，未读全文。
- 笔记：[09_Bricken_Pehlevan_2021](notes/09_Bricken_Pehlevan_2021_Attention_approximates_SDM.md) · PDF：`pdf/09_Bricken_Pehlevan_2021_Attention_approximates_SDM.pdf`

### D 主题小结：对 SurgeMind 的可检验含义（推断）

- **先定义再测试“稀疏”**：建议报告 active set 大小/稀疏度、token 频率分布、共现度分布、embedding 相关性与检索方式；否则“稀疏活跃集”只是一个说法。
- **稀疏 ≠ 更少算力就一定更好**：Amit & Fusi 1994 的条件（低编码 + 平衡）与 Fusi 2021 的条件（结构化/相关记忆）都说明收益依赖其他参数；SurgeMind 当前 128-token 词表功能词偏多、实词覆盖不足（exp4 已见），应先扩内容词/共现图，再谈稀疏容量。
- **Attention-SDM 只作解释框架**：Bricken & Pehlevan 可作为“为什么注意力底座值得保留”的理论旁证，但不能替代本项目实验；也不能因此把我们的场直接称为 SDM。

---

## 6. 主题 E：读出控制

**这一主题的问题**：SurgeMind 的场状态怎样影响冻结 Qwen 的输出？是前缀/激活 steering，还是检索式读出？文献可分三层：读什么（Unlimiformer、Infini-attention）、怎样条件化冻结 LM（Prefix/Prompt Tuning）、怎样 steering 行为（CAA、RepE、ActAdd）。

### E1. Unlimiformer（Bertsch et al. 2023）— top-k kNN cross-attention

- **【论文结论｜摘要级】** 包装已有 encoder-decoder Transformer，把 cross-attention 卸载到单个 kNN 索引，kNN 距离作为 attention 点积分数；索引可放 GPU/CPU 并以亚线性时间查询；每个 decoder 层/头检索 top-k keys。在长文档/书籍摘要上验证，BookSum 可处理 500k token 输入且不截断；改进 BART、Longformer，无需额外可学权重、无需改代码。
- **【对 SurgeMind 能拿来做什么】** 作为“稀疏检索式读出”的工程参照：若以后要从大量历史/活跃项中读出，top-k kNN 索引是一种有依据的稀疏化方案；可设计 top-k 检索 vs 全量 softmax vs 场 top-k prefix 的对照，以区分检索选择 vs 状态→前缀映射的瓶颈。
- **【不能说明什么】** 针对 encoder-decoder 长输入/摘要，不是 decoder-only Qwen3.5-2B 的通用替代；500k token 是 BookSum 实验设置；“无额外可学权重”不等于无需训练/适配；不解决 Ebbinghaus/遗忘/自发，也不证明场读出有效。摘要级，未读全文。
- 笔记：[10_Bertsch_2023_Unlimiformer](notes/10_Bertsch_2023_Unlimiformer.md) · PDF：`pdf/10_Bertsch_2023_Unlimiformer.pdf`

### E2. Infini-attention（Munkhdalai et al. 2024）— 压缩记忆 + 局部注意力

- **【论文结论｜摘要级】** 目标是把 Transformer LLM 扩展到无限长输入，同时有界内存/计算；Infini-attention 在单个 block 中结合 compressive memory（长期线性注意力）与 masked local attention。在长上下文语言建模、1M passkey context block retrieval、500K book summarization 上验证（1B 与 8B LLM）；引入最小有界内存参数，支持流式推理。
- **【对 SurgeMind 能拿来做什么】** 作为“压缩记忆 + 局部注意力”的架构参照：长期状态不必无限增长；可与我们的预算（静默 <1B、总 ≤3B）及 L3 慢状态对照。实验上应分别测压缩状态容量与局部窗口依赖，不用长上下文总体验收替代遗忘/回忆机制。
- **【不能说明什么】** 端到端训练的架构（1B/8B），不是冻结 Qwen + 手工场；不能直接搬到 2B 冻结底座就获同样效果；1M passkey/500K summarization 是特定任务，不能证明通用“无限记忆”或生物记忆；摘要级，未读全文。
- 笔记：[11_Munkhdalai_2024_Infini_attention](notes/11_Munkhdalai_2024_Infini_attention.md) · PDF：`pdf/11_Munkhdalai_2024_Infini_attention.pdf`

### E3. Prefix-Tuning（Li & Liang 2021）— 冻结 LM + 连续前缀

- **【论文结论｜摘要级】** 冻结 LM 参数，只优化小型、任务特定的连续前缀（prefix）；后续 token 像对“virtual tokens”一样 attend 它。应用于 GPT-2 表格到文本与 BART 摘要；只学约 0.1% 参数，在全数据设置下与全量微调相当，低数据下更好，并对未见主题外推更好。
- **【对 SurgeMind 能拿来做什么】** 支持“冻结 Qwen + 连续前缀”接口工程可行（可行≠有效）：项目 P2 静态 prefix、P3 动态投影、exp4 top-8 embedding prefix 都在这一谱系。关键借鉴：prefix 应由任务/生成目标训练或选择，不能假设“把场 top token embedding 拼上去”就自然被模型读懂；需严控 no-prefix/shuffled/text prompt。
- **【不能说明什么】** Prefix-tuning 优化的是任务特定连续向量，用于生成任务；不产生“记忆状态”，不保证 prefix 可解释为思考/语义内容；论文对象是 GPT-2/BART（2021），不是 Qwen3.5-2B；0.1% 参数/可比性能不能直接外推到我们的场→prefix 映射。摘要级，未读全文。
- 笔记：[12a_Li_Liang_2021_Prefix_Tuning](notes/12a_Li_Liang_2021_Prefix_Tuning.md) · PDF：`pdf/12a_Li_Liang_2021_Prefix_Tuning.pdf`

### E4. Prompt Tuning（Lester et al. 2021）— 规模效应

- **【论文结论｜摘要级】** 通过反向传播学习 soft prompts 来条件化冻结 LM；端到端学习大幅优于 GPT-3 few-shot。T5 规模消融显示：当模型超过数十亿参数，prompt tuning 缩小与全量微调差距并匹配强性能；它是 prefix-tuning 的简化；冻结模型 + soft prompt 在域迁移鲁棒性上优于全量微调。
- **【对 SurgeMind 能拿来做什么】** 提示规模效应：soft prompt 的竞争力与模型规模有关；Qwen3.5-2B 只有 2B 级，不能假设 8-token 前缀像大模型那样有效；若读出弱，可能是前缀容量/规模问题，而非场状态纯无用。也提供最小 baseline：zero-shot / 文本 prompt / 可训 soft prompt / 场状态→prefix；别把文本 prompt 的“加戏”误认为读出成功。
- **【不能说明什么】** 结论依赖 T5 规模与任务，不是任何模型/数据都“随规模追平”；摘要没有 2B 模型上的保证；soft prompt 仍是任务特定、需训练；不是内存/遗忘机制，也不是零样本可解释控制。摘要级，未读全文。
- 笔记：[12b_Lester_2021_Prompt_Tuning](notes/12b_Lester_2021_Prompt_Tuning.md) · PDF：`pdf/12b_Lester_2021_Prompt_Tuning.pdf`

### E5. CAA（Panickssery et al. 2023）— 对比激活加法

- **【论文结论｜摘要级】** CAA 在 forward pass 中修改激活：对正/负行为样例的残差流激活差取平均得到 steering vectors（如 factual vs hallucinatory）；推理时在用户 prompt 后所有 token 位置按正/负系数加入，控制目标行为程度。在 Llama 2 Chat 的多选行为数据集与开放式生成上评估：显著改变行为，在传统微调/系统提示之上仍有效，能力下降较小；用激活空间解释方法分析机制。
- **【对 SurgeMind 能拿来做什么】** 作为“读出/行为控制可以很轻量”的证据：简单对比方向在推理时注入就可能改变语气/倾向；可考虑把场激活方向映射到 Qwen 激活/prefix 的 steering 实验。若做受控实验：正/负样例对 + 系数扫描，检验行为指标是否单调、能力是否保持、盲评是否有副作用。
- **【不能说明什么】** 行为是 Llama 2 Chat 的多选/开放式行为，不是记忆内容回放，也不是愤怒/情绪等内在状态；不能证明模型有情绪，或我们的场状态能被 CAA 读出；steering vector 依赖模型/层/样例对选择；“minimally reduces capabilities”不等于无代价、不是跨模型通用。摘要级，未读全文。
- 笔记：[13a_Panickssery_2023](notes/13a_Panickssery_2023_Contrastive_Activation_Addition.md) · PDF：`pdf/13a_Panickssery_2023_Contrastive_Activation_Addition.pdf`

### E6. RepE（Zou et al. 2023）— 表征工程

- **【论文结论｜摘要级】** 识别并刻画 representation engineering（RepE）：受认知神经科学启发，以 population-level representations 而非 neurons/circuits 为分析中心，提供监控与操纵 DNN 中高层认知现象的新方法；给出基线与初步分析，展示在理解/控制 LLM 上的方案，覆盖 honesty、harmlessness、power-seeking 等安全相关问题。
- **【对 SurgeMind 能拿来做什么】** 提供“自上而下读出/控制”的方法论：行为概念→表征方向→监控/干预→行为验证的闭环。若做“场状态→Qwen 读出”的受控实验，可借鉴其群体表征视角，而不是用单个 token/单个维度解释；也可作安全/一致性监控参考，但需大量工程与评估。
- **【不能说明什么】** 论文中的“cognitive phenomena”是功能/行为层面的类比，不证明 LLM 有意识、情绪或现象学体验；不能写成“RepE 证明了模型有认知”；摘要级，未读全文，不提供具体方法细节/效果量，不能引用具体数字；主要用于安全/透明性，不是记忆巩固/遗忘机制，不能替代 SurgeMind 动力学验证。
- 笔记：[13b_Zou_2023](notes/13b_Zou_2023_Representation_Engineering.md) · PDF：`pdf/13b_Zou_2023_Representation_Engineering.pdf`

### E7. ActAdd（Turner et al. 2023）— 激活工程

- **【论文结论｜摘要级】** 提出 activation engineering：推理时修改激活以控制/引导输出。ActAdd 对比 prompt 对（如 “Love” vs “Hate”）的中间激活计算 steering vector（引 Subramani et al. 2022），在 forward pass 中加入 “Love” − “Hate”；在 negative-to-positive sentiment shift 与 detoxification 上达到 SOTA（LLaMA-3、OPT 等），保留 off-target 任务性能；无需 machine optimization，一对数据点即可。
- **【对 SurgeMind 能拿来做什么】** 最轻量的 steering baseline：若想测试“某个方向/语气能否影响 Qwen 输出”，ActAdd 成本最低，可先做 pilot（小样本、对照、盲评）。可把“场活跃方向”与提示对方向对照，区分状态读出与提示/激活扰动——但只作探索性实验。
- **【不能说明什么】** 控制的是 topic/sentiment 等高层输出属性，不是记忆内容/遗忘；摘要 SOTA 限于其基准，不是通用能力；“无需优化”不等于无副作用/无模型依赖；单对数据意味着方差与伪影风险；不能当神经机制证据。摘要级，未读全文；不能证明场状态可通过 ActAdd 被读出。
- 笔记：[13c_Turner_2023](notes/13c_Turner_2023_Activation_Engineering_ActAdd.md) · PDF：`pdf/13c_Turner_2023_Activation_Engineering_ActAdd.pdf`

### E 主题小结：对 SurgeMind 读出实验的可检验含义（推断）

- **明确区分三个问题**：① 读什么（全量/稀疏 top-k/压缩状态；Unlimiformer、Infini-attention）；② 怎么条件化冻结底座（零训练 embedding prefix、可训 soft prompt、投影器/读出头；Prefix/Prompt Tuning）；③ 怎么 steering 行为（激活方向；CAA/RepE/ActAdd）。三者混在一起，容易把“语气变了”当成“记忆读出来了”。
- **exp4 的零训练 top-8 embedding 前缀只是一个 baseline，且目前没有稳定优势**；Prefix/Prompt Tuning 的经验是“任务特定训练/选择”很重要，而非随便拼 embedding。建议下一步做**离线小读出头**（冻结 Qwen，只训练投影/前缀；不在新消息到来时反传），并用 no-prefix、shuffled top-8、固定 top-8、文本 prompt 四类对照；盲评 + 多 seed + 能力回归。若仍无稳定效应，应考虑前缀容量/规模（Lester 2021 的 scale 提示）或换读出结构，而不是继续加场 boost。
- **CAA/RepE/ActAdd 可作激活 steering 的旁证，不是记忆读出证据**；它们提示我们可把“语气/主动性”作为受控行为指标，但不要用“情绪/意识”表述，也要检查能力/安全副作用。文本提示基线会“加戏”（exp4 已见），不能作为场读出的成功标准。
- **Unlimiformer/Infini-attention 是架构参照，不是当前冻结 Qwen 的直接方案**；它们的训练/任务条件与 SurgeMind 不同，不能拿来声称我们“有无限记忆”。

---

## 7. 对下一步实验/读出的建议

> 以下都是**对 SurgeMind 的推断/建议**，不是论文结论。建议先写预注册（假设、指标、对照、停止规则），失败结果也保留。

### 7.1 优先级总表

| 优先级 | 实验卡 | 建议 | 文献依据（摘要级/类比） | 最小可证伪预测 / 验收 |
|---|---|---|---|---|
| **P0** | 实验 0 | 先定“遗忘/读出”两套指标与预注册；Ebbinghaus 只作外部 held-out 形状对照 | Murre & Dros 2015；exp3 fit_search 教训 | 不把 Ebbinghaus 当损失；分别报告 recall/再激活/生成盲评；映射与 seeds 先写死 |
| **P1** | 实验 1 | 异质时间尺度：per-edge/分档耐久度 + 数据驱动；对照均匀慢保护 | Fusi 2005；Benna & Fusi 2016；Lahiri & Ganguli 2013；Amit & Fusi 1994；Anderson & Schooler 1991 | 宽寿命分布 → 早期更快下降 + 长尾；在 held-out lag 改善且不破坏 priority/wake；不能只靠调参 |
| **P1** | 实验 3 | tag/共享资源的巩固 toy：弱 cue + 强事件窗口内配对；封顶竞争 | Frey & Morris 1997；Redondo & Morris 2011；Clopath 2008 | 窗口内配对 > 弱 cue 单独/窗口外；共享资源饱和可测；可复现复习中段增益 |
| **P1** | 实验 8 | 离线读出头 + 盲评：冻结 Qwen，训练小投影/前缀；零训练 top-8 只作 baseline | Prefix-Tuning；Prompt Tuning；CAA/RepE/ActAdd（旁证） | 训练前缀相对 no-prefix/shuffled 有稳定行为差异（盲评/预注册指标），且能力不崩；否则报负结果 |
| **P2** | 实验 2 | 多区/级联迁移：单慢层 vs 2–3 级、迁移开/关，同预算对照 | Roxin & Fusi 2013；Benna & Fusi 2016 | 先验证异质寿命，再加迁移；只有迁移带来额外寿命/强度收益才支持“多区” |
| **P2** | 实验 4 | 间隔 × 保留间隔：2–3 ISI × 2–3 测试延迟 | Cepeda et al. 2006 | 最佳 ISI 随保留间隔变长；至少 2 个 lag 复现、CI 不含 0；只测一个 lag 不宣称效应 |
| **P2** | 实验 5 | 干扰 vs 静置：写入后插入新消息 vs idle；早/晚干扰 | Wixted 2004；Davis & Zhong 2017 | 新输入干扰在早期更伤；静置保护；与时间流逝/换手率分离 |
| **P3** | 实验 6 | 临界性只作诊断：预注册分支比/雪崩分布；不调向 -3/2 | Beggs & Plenz 2003；Plenz 2021 | 与 no_attention/不同增益/null 对照可区分；否则不写“临界” |
| **P3** | 实验 7 | 稀疏活跃集/词表：扩实词、变 active-set 大小/k、top-k vs 全量 | Fusi 2021；Amit & Fusi 1994；Bricken & Pehlevan 2021 | 报告稀疏度/相关性/检索方式；容量/回忆/干扰可区分；不以“稀疏=更好”预设结论 |

### 7.2 具体实验卡

#### 实验 0：口径与预注册（P0；所有实验之前）

- **Ebbinghaus 口径**：明确我们测的是“原伙伴 recall / 再激活概率”而非 savings；若要对照 Murre & Dros，应说明 lag 映射只是形状类比。预注册主指标、seeds、对照、held-out 点；禁止用目标曲线调参（exp3 `fit_search` 已证明会退化成阈值伪影并破坏 priority）。
- **读出指标**：分开“场内部可读出性（probe/recall）”与“Qwen 输出行为（盲评/预注册行为指标）”；报告生成是否只是通顺，还是有状态依赖的语气/内容/主动性变化。
- **停止规则**：如果某个改动只在拟合同一组 Ebbinghaus 点后有效，不能算支持；应在新 seeds/held-out lags 上复现。

#### 实验 1：异质时间尺度——把“均匀慢保护”换成更宽寿命分布（P1；A/D）

- **最小实验**：固定 128-token 真实场与现有 priority 协议，只改耐久度/保护：
  1. `uniform`（现有慢保护）；
  2. `tiered`：2–3 档 log-spaced 耐久度（快/中/慢），按初始共现/度/频率分配；
  3. `data-driven`：由真实共现权重/频率/近因计算 per-edge 耐久度（参考 Anderson & Schooler 1991 的思路，而不是拟合 Ebbinghaus）。
- **预测**：宽分布应让 recall 更早开始下降，但尾部保留更长；混合后更接近“先快后慢”形状，而不是平台后塌。若只在看到 Ebbinghaus 曲线后调档位才有效，则不可信。
- **对照/验收**：保留 no-swap、no-slow、uniform 与现有 primary；多 seeds；同时看 priority/wake、seeded 自发言语、swap 次数，防止“曲线变像”以破坏功能为代价。**所有 `tiered/data-driven` 参数先于 held-out 评估固定。**
- **注意**：Amit & Fusi 1994 提示两态在低编码/平衡条件下也可最优，不是档数越多越好；Fusi 2005 的级联也需参数约束。先做 2–3 档，不要一次堆很多参数。

#### 实验 2：多区/级联迁移——Roxin & Fusi 式的快→慢转移（P2；A/B）

- **最小实验**：在实验 1 的异质寿命基础上，比较 1 个慢层 vs 2 个慢层/级联；或显式加“快层→慢层转移”开关，保持总预算/更新次数可比。可参考 Benna & Fusi 2016 的“先快变量、再迁移到慢变量；双向交互”作为第二种变体。
- **预测**：迁移使初始强度/保持同时改善，或让长寿命尾部更稳；但若只在多参数/多计算下才有效，需要报告成本。
- **验收**：同预算、同 seeds、同读出；至少同时测强度（初始/短 lag recall）与寿命（长 lag/尾段），并检验迁移开/关的差异。不要直接把“区数∝寿命”当预期值，Roxin 是模型结果。

#### 实验 3：Tag/共享资源——弱 cue 被强事件拯救（P1；B）

- **最小实验**：给最近激活/低幅事件一个带时间窗的 `tag`（只标记、不立即增强）；在窗口内加入强事件（正文档消息或 seeded 冥想），由共享可塑性资源按 tag 分配保护。对照：弱 cue 单独、强事件单独、窗口内配对、窗口外配对、强事件先/后；并测共享资源饱和（连续强事件是否互相挤占）。
- **预测**：只有窗口内配对能提升弱 cue 的晚段保持；超出窗口无提升；共享资源饱和会降低后续配对收益。这与 exp3 只在部分 lag 看到复习增益相容。
- **验收**：预注册窗口长度（tick）并做敏感性扫描；至少 2 个保留 lag、多个 seeds；不要把 3 小时生物时间硬映射为某个 tick 数，应说明是类比选择。与 Clopath 的共享蛋白合成对应的是“共享资源/保护”，不是分子细节。

#### 实验 4：间隔 × 保留间隔（P2；B）

- **最小实验**：2–3 个复习 ISI × 2–3 个测试延迟（含 exp3 的 1200/2400 与更长/更短），seeds 扩大到可给稳定 CI；主指标预先固定，其他 lag 只作探索。预期：最佳 ISI 随保留间隔增加而变长；某些 ISI 在短保留间隔有效、在长保留间隔无效。
- **验收**：若只有单个 lag 或单个 seed 显著，不宣称“间隔效应成立”；重复实验与 held-out seeds 均需支持。Cepeda 的元分析是言语回忆，不是我们场 recall，需说明外部效度限制。

#### 实验 5：干扰 vs 静置（P2；A）

- **最小实验**：在写入后固定延迟，比较“继续输入无关新消息”“静置 idle”“加入相关但不同消息”等条件；同时保持总 tick 相同，分离时间与干扰。可再加 `no_swap` 或不同换手率，看干扰是否经由换手/竞争。
- **预测**：若 Wixted/Davis 的干扰/竞争类比成立，写入后早期的新输入应比同长度静置更伤；若只是被动衰减，则静置与干扰应差不多（取决于换手是否运行）。这能帮助判断我们当前的“换手遗忘”是否属于干扰类，而非简单衰减。
- **验收**：预注册干扰时间窗与消息类型；报告早期/晚期差异、换手率、幅度/频率轨迹；不要把结果直接称为“睡眠/巩固”。

#### 实验 6：临界性诊断（P3；C；低优先级，除非问题明确）

- **最小实验**：若要做，先预注册分支比、雪崩大小/持续时间分布、有限尺度检验等；在不同耦合/抑制/增益下比较；与 no_attention/no_meditation/null 对照。**不要以 -3/2 或“自发多”作为调参目标。**
- **验收**：若只有“看起来像幂律”而无对照/稳健性，只能报告为探索性，不写“临界/自组织临界”。Plenz 的 E/I、神经调质/外部驱动提醒：我们目前的冥想 boost/消息驱动映射只是类比，不能直接声称。

#### 实验 7：稀疏活跃集/词表与容量（P3；D）

- **最小实验**：先扩内容词表（情绪/认知/关系/动作/名词），重建共现图/embedding；再比较不同 active-set 大小 k、稀疏度、top-k vs 全量检索、不同相关性的记忆集；报告容量/回忆/干扰。**这是实验 8 读出实验的前提**：当前 128-token 词表功能词过多，实词覆盖不足，很多 prompt 驱不动场（exp4）。
- **验收**：用预注册的容量/回忆指标，而不是只看 top-1；区分“稀疏导致容量提升”与“单纯少算了/读出变差”。Amit & Fusi 1994 的“低编码 + 平衡”与 Fusi 2021 的“相关性/检索方式”应作为设计因子。

#### 实验 8：读出控制——离线小读出头 + 盲评（P1；E）

- **最小实验**：冻结 Qwen；离线训练小投影器/前缀（必要时 LoRA，但注意总量 ≤3B 与静默 <1B 约束：静默时不调底座）；输入为场状态（top-k 活跃 token embedding/幅度/慢层）→ 前缀或激活 steering。对照至少包括：no-prefix、shuffled top-8、固定 top-8、零训练 top-8、训练前缀、文本 prompt 基线。
- **评估**：多 seeds、留出对话/主题；输出盲评（预注册行为维度：语气、共情/主动性、是否复读/加戏、是否与提示一致）；同时检查通用能力/任务回归和安全性。不要只报 NLL/PPL 或“通顺”；也不要把文本 prompt 的加戏当成功。
- **预测/停止规则**：训练读出头应比零训练 top-8 有稳定、可盲评的差异，且不靠增加无关内容；若没有，报告阴性，并考虑前缀容量/规模（Lester 等 2021 的 scale 结论）或改读出结构，而不是继续堆场参数。CAA/RepE/ActAdd 可作为“激活 steering 可影响行为”的旁证，但不替代这一读出验证。

---

## 8. 局限/慎用

1. **全部摘要级，未精读全文**。已下载 PDF 只验证了文件与头/尾，不代表读过；付费 9 篇无 PDF。摘要可能省略条件、样本、效应量、失败对照；正式论文/汇报引用精确数字前必须回原文核对。
2. **没有一篇直接验证 SurgeMind 的机制**。突触/海马/行为/语言模型的研究对象与我们 128-token 场不同；用它们做设计依据是“类比 + 约束”，不是“因果已证”。不能写“文献证明涨落场正确/临界/类艾宾浩斯”。
3. **Ebbinghaus 的误用风险**：Murre & Dros 是 n=1、savings、无意义音节；曲线不完全平滑、24h 可能上跳；我们的 recall 与 savings 口径不同，toy lag 映射是任意的。不能用它做训练目标或单点调参；应作为 held-out 形状对照，并报告指标口径/不确定性。
4. **临界性的误用风险**：领域对 SOC 是否普遍成立有争议；幂律可由多种机制产生；Plenz 综述的摘要立场不等于共识；不能把自发言语、幂律样波动、冥想 boost 直接称为临界/自组织临界。Christoff 2016 只是概念框架，不证明机制。
5. **稀疏容量的误用风险**：Fusi 2021 是理论综述/书章，Amit & Fusi 1994 是 1994 年联想记忆模型；条件（低编码、平衡、相关结构、检索方式）很重要。“更稀疏一定更好”“两态最优”“attention=SDM”都是过度简化。Bricken & Pehlevan 的结论有条件且主要在 GPT-2，不是我们场的验证。
6. **读出/steering 的误用风险**：Prefix/Prompt Tuning 是任务特定、需训练，且效果依赖模型规模；CAA/RepE/ActAdd 控制的是行为/激活，不是记忆回放，也不证明情绪/意识。零训练 embedding 前缀不是“免费读出”；文本提示会加戏；Unlimiformer/Infini 是架构参照，不是冻结 Qwen 的现成方案。
7. **生物时间/机制的误用**：3 小时 tag 衰减是 Frey & Morris 实验条件，不能直接换算成 tick/天；Roxin 的“寿命∝区数”、Benna 的“近线性容量”、Clopath 的共享蛋白合成等都有自身模型假设；不能当 SurgeMind 的实现规格。
8. **核验差异**：Roxin & Fusi 2013 已按 DOI/PLOS 页面改为 **9(7)**；Fusi 2005 的“幂律”未在摘要中核实；Lahiri & Ganguli 的“容量—寿命前沿”具体公式未在摘要中核实；“Plenz 临界性有争议”来自任务简报/领域背景而非摘要。 
9. **没有做的**：没有精读全文；没有复现任何论文；没有系统综述/元分析；没有跑新实验；没有改动现有 notes/pdf/scripts/设计/实验/README；没有运行 `build_catalog.py`；只在 `round2_2026-12-18/` 新建文件，并在 `docs/literature/INDEX.md` 末尾追加一轮新章节。
10. **未用外部模型生成结论**：本备忘和笔记由本会话基于已给要点与抓取的摘要/元数据写成；未调用外部模型生成“结论”。摘要抓取来源见各笔记与 `meta/`。

---

## 9. 文献地图与阅读顺序

### 9.1 按主题快速找

| 主题 | 文献（笔记） |
|---|---|
| **A 遗忘/多时间尺度** | [Murre & Dros 2015](notes/02_Murre_Dros_2015_Replication_Ebbinghaus_forgetting_curve.md)；[Wixted 2004](notes/16_Wixted_2004_Psychology_neuroscience_forgetting.md)；[Davis & Zhong 2017](notes/06_Davis_Zhong_2017_Biology_of_Forgetting.md)；[Fusi, Drew & Abbott 2005](notes/14_Fusi_Drew_Abbott_2005_Cascade_models.md)；[Benna & Fusi 2016](notes/15_Benna_Fusi_2016_Computational_principles_synaptic_consolidation.md)；[Lahiri & Ganguli 2013](notes/08_Lahiri_Ganguli_2013_Memory_frontier_complex_synapses.md)；[Anderson & Schooler 1991](notes/20_Anderson_Schooler_1991_Reflections_environment_memory.md) |
| **B 巩固/间隔/干扰** | [Roxin & Fusi 2013](notes/01_Roxin_Fusi_2013_Efficient_partitioning_memory_systems.md)；[Clopath et al. 2008](notes/03_Clopath_2008_Tag_Trigger_Consolidation.md)；[Frey & Morris 1997](notes/17_Frey_Morris_1997_Synaptic_tagging_LTP.md)；[Redondo & Morris 2011](notes/18_Redondo_Morris_2011_Synaptic_tagging_capture.md)；[Cepeda et al. 2006](notes/19_Cepeda_2006_Distributed_practice.md) |
| **C 临界/自发** | [Beggs & Plenz 2003](notes/04_Beggs_Plenz_2003_Neuronal_avalanches.md)；[Plenz et al. 2021](notes/05_Plenz_2021_Self_Organized_Criticality_Brain.md)；[Christoff et al. 2016](notes/22_Christoff_2016_Mind_wandering_spontaneous_thought.md) |
| **D 稀疏活跃集** | [Amit & Fusi 1994](notes/21_Amit_Fusi_1994_Material_synapses.md)；[Fusi 2021](notes/07_Fusi_2021_Memory_capacity_neural_network_models.md)；[Bricken & Pehlevan 2021](notes/09_Bricken_Pehlevan_2021_Attention_approximates_SDM.md) |
| **E 读出控制** | [Unlimiformer](notes/10_Bertsch_2023_Unlimiformer.md)；[Infini-attention](notes/11_Munkhdalai_2024_Infini_attention.md)；[Prefix-Tuning](notes/12a_Li_Liang_2021_Prefix_Tuning.md)；[Prompt Tuning](notes/12b_Lester_2021_Prompt_Tuning.md)；[CAA](notes/13a_Panickssery_2023_Contrastive_Activation_Addition.md)；[RepE](notes/13b_Zou_2023_Representation_Engineering.md)；[ActAdd](notes/13c_Turner_2023_Activation_Engineering_ActAdd.md) |

### 9.2 建议阅读顺序

1. **先看与当前实验最直接的四篇**：Murre & Dros 2015（经验基准）→ Roxin & Fusi 2013（多区/迁移）→ Benna & Fusi 2016（快慢变量/容量）→ Fusi 2005（级联）。先建立“生命分布/多时间尺度”的设计语言。
2. **再看巩固/间隔**：Frey & Morris 1997 → Redondo & Morris 2011 → Clopath et al. 2008 → Cepeda et al. 2006；对应“tag 窗口 + 共享资源 + ISI×保留间隔”的实验建议。
3. **稀疏/容量**：Amit & Fusi 1994 → Fusi 2021 → Bricken & Pehlevan 2021；为 active-set / top-k / 检索方式提供依据。
4. **读出控制**：Prefix-Tuning → Prompt Tuning → CAA / RepE / ActAdd → Unlimiformer / Infini-attention；先做离线读出头与盲评，再考虑架构级长上下文读出。
5. **临界/自发按需**：Beggs & Plenz 2003 → Plenz et al. 2021 → Christoff et al. 2016；只作概念/诊断框架，不优先投入。

### 9.3 文件清单

- 入口：[README.md](README.md)；综合备忘：本文件（`ROUND2_2026-12-18.md`）
- 短笔记：`notes/`（25 篇，主题/证据级别/结论/用途/边界见各篇）
- PDF：`pdf/`（已下载的开放/免费 PDF；数量与逐文件哈希见 `meta/pdf_manifest.json`）
- 元数据：`meta/round2_metadata.json`、`meta/epmc_*.json`、`meta/crossref_*.json`、`meta/arxiv_raw.xml`、`meta/neurips_lahiri_ganguli_2013.json`
- 下载/校验：`meta/download_log.json`、`meta/pdf_manifest.json`
- 工具：`tools/fetch_metadata.py`、`tools/download_pdfs.py`、`tools/build_notes.py`、`tools/build_manifest.py`、`tools/verify_round2.py`
- 索引：`../INDEX.md` 末尾“第二轮（2026-12-18）新增”章节
