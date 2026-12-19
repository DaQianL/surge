# -*- coding: utf-8 -*-
"""Build the 25 short round-2 notes from curated, abstract-level content.

All Chinese summaries and 'use / do not misuse' bullets here were written in
this session from the fetched abstracts and the task brief. No external model
was used. PDF links are emitted only for files that exist and validate.
"""
from __future__ import annotations

import hashlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NOTES_DIR = ROOT / "notes"
PDF_DIR = ROOT / "pdf"
NOTES_DIR.mkdir(exist_ok=True)

NOTES = [
    {
        "num": "01",
        "stem": "01_Roxin_Fusi_2013_Efficient_partitioning_memory_systems",
        "short": "Roxin & Fusi 2013",
        "title": "Efficient partitioning of memory systems and its importance for memory consolidation",
        "authors": "Alex Roxin, Stefano Fusi",
        "source": "PLoS Computational Biology 9(7): e1003146（2013-07-25）",
        "url": "https://doi.org/10.1371/journal.pcbi.1003146",
        "extra": "PLOS 文章页：https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1003146",
        "abstract_source": "Europe PMC（PMID 23935470）",
        "access": "oa_plos",
        "theme": "B 巩固/间隔/干扰（多区记忆系统与迁移）",
        "tags": "memory consolidation, partitioned memory systems, synaptic plasticity, memory lifetime, transfer",
        "one": "把记忆系统分成不同可塑性的多个区域，并把信息从高可塑性区迁移到低可塑性区，可突破“强度—寿命”权衡。",
        "claims": [
            "长期记忆可能存于神经元网络的突触权重；网络存储容量取决于突触可塑性程度。",
            "高可塑性突触允许强记忆但很快被覆盖；低可塑性突触带来持久但弱的记忆，因此存在强度—寿命权衡。",
            "将记忆系统分区为不同可塑性水平的多个区域，并把记忆信息从更高可塑性区转移到更低可塑性区，可以克服该权衡。",
            "摘要称记忆寿命的提升与记忆区数成正比；初始记忆强度可比未分区系统高若干数量级；作者把这视为系统级记忆巩固的计算原因。",
        ],
        "uses": [
            "为“快层→慢层/多区”提供理论动机：关键不只是把衰减调慢，而是不同可塑性区域加上跨区迁移；可用于设计“单慢层 vs 2–3 级级联、迁移开/关”的对照。",
            "可作为 exp3 诊断的参照：若所有记忆共享同一均匀慢保护，保持曲线容易呈平台后塌；分区/迁移意味着不同记忆可有不同有效寿命。",
            "与 Benna & Fusi 2016 配对阅读：本文是系统/区域级快→慢迁移，后者是突触内快慢变量；二者共同支持多时间尺度 + 迁移的设计空间，但不能互相替代。",
        ],
        "limits": [
            "模型对象是神经元网络的突触权重与区域，不是 token 涨落场、Transformer 或 Qwen 前缀；不能证明 SurgeMind 的 L2→L3 或 bond 换手就是该系统级巩固。",
            "“寿命提升与区数成正比”“初始强度高若干数量级”都是其模型假设下的结果；不能直接推断我们在 128-token 场里加两个慢层就会获得线性增益。",
            "本笔记为摘要级，未精读全文；具体模型结构、迁移规则与数值需回原文核对。",
        ],
        "notes": [
            "元数据核对：任务简报写作 9(2):e1003146；Crossref、Europe PMC 与 PLOS 文章页 citation_issue 均为 7，故本库按 **9(7):e1003146** 记录，建议后续引用一并更正。",
        ],
    },
    {
        "num": "02",
        "stem": "02_Murre_Dros_2015_Replication_Ebbinghaus_forgetting_curve",
        "short": "Murre & Dros 2015",
        "title": "Replication and Analysis of Ebbinghaus' Forgetting Curve",
        "authors": "Jaap M. J. Murre, Joeri Dros",
        "source": "PLOS ONE 10(7): e0120644（2015-07-06）",
        "url": "https://doi.org/10.1371/journal.pone.0120644",
        "extra": "PLOS 文章页：https://journals.plos.org/plosone/article?id=10.1371/journal.pone.0120644",
        "abstract_source": "Europe PMC（PMID 26148023）",
        "access": "oa_plos",
        "theme": "A 遗忘/多时间尺度（经验基准）",
        "tags": "Ebbinghaus, forgetting curve, replication, savings method, retention, n=1",
        "one": "用一名被试、约 70 小时、20 分钟到 31 天的节省法重学，复现了 Ebbinghaus 遗忘曲线；曲线不完全平滑，作者判断很可能从 24 小时数据点起上跳。",
        "claims": [
            "以 Ebbinghaus 1880 的 savings（重学节省）方法做复现：一名被试花 70 小时学习词表，并在 20 分钟、1 小时、9 小时、1 天、2 天、31 天后重学。",
            "结果与 Ebbinghaus 原始数据相似；分析了系列位置对遗忘的影响，并比较多种数学方程对曲线及复现数据的拟合。",
            "结论：Ebbinghaus 遗忘曲线确实被复现，但它并不完全平滑，最可能从 24 小时数据点开始出现一次上跳（摘要措辞为 most probably）。",
        ],
        "uses": [
            "作为“遗忘形状”的外部经验参照，而非普适定律：引用时必须同时说明 n=1、无意义音节、节省法（重学节省）而非自由回忆/再认。",
            "用于提醒 SurgeMind：exp3 的 recall 平台后塌不能被硬贴成平滑指数/对数曲线；若做对照，应报告指标口径、样本/种子、误差和 24h 上跳这类不光滑特征。",
            "若后续以真实交互数据评估回忆/再激活，建议预注册“再激活/回忆概率”与 savings 的映射；不要把重学节省直接等同于本场 toy 的 recall，也不要把此曲线当训练目标。",
        ],
        "limits": [
            "n=1、约 70 小时、19 世纪方法；不能代表所有个体、所有材料、所有时间尺度。",
            "摘要只给拟合比较的结论，未给完整参数/误差/模型比较；“24 小时可能上跳”是作者判断，不是定论。",
            "本笔记为摘要级，未精读全文；不能把此文的具体拟合参数直接搬到 SurgeMind 的 toy lag 上。",
        ],
        "notes": [
            "任务简报中的“70 小时、20min–31d、不完全平滑、24h 可能上跳”均可在摘要中找到对应表述。",
        ],
    },
    {
        "num": "03",
        "stem": "03_Clopath_2008_Tag_Trigger_Consolidation",
        "short": "Clopath et al. 2008",
        "title": "Tag-Trigger-Consolidation: A Model of Early and Late Long-Term-Potentiation and Depression",
        "authors": "Claudia Clopath, Lorric Ziegler, Eleni Vasilaki, Lars Büsing, Wulfram Gerstner",
        "source": "PLoS Computational Biology 4(12): e1000248（2008-12-26）",
        "url": "https://doi.org/10.1371/journal.pcbi.1000248",
        "extra": "PLOS 文章页：https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1000248",
        "abstract_source": "Europe PMC（PMID 19112486）",
        "access": "oa_plos",
        "theme": "B 巩固/间隔/干扰（突触标签—触发—巩固模型）",
        "tags": "synaptic tagging, capture, LTP, LTD, protein synthesis, consolidation, model",
        "one": "用一个数学模型串起 LTP/LTD 早期诱导、突触标签、蛋白合成触发与晚期缓慢巩固；共享的蛋白合成动力学可保护已稳定的突触模式。",
        "claims": [
            "模型覆盖突触可塑性的多个阶段：早期 LTP/LTD 诱导、突触标签、蛋白合成的触发过程，以及通向晚期可塑性的缓慢巩固。",
            "模型解释大量关于突触标记与捕获（synaptic tagging and capture）、cross-tagging、LTP/LTD 晚相以及电压/频率依赖诱导的实验数据。",
            "早期向晚期 LTP 过渡时的稳定化依赖由一组突触共享的蛋白合成动力学；其功能后果是：同一突触后神经元上已经稳定的强/弱突触模式，能较好抵抗随后单个突触的 LTP/LTD 改写。",
        ],
        "uses": [
            "把“巩固”从“整体衰减变慢”细化成“写入后的稳定化阶段 + 共享资源”：可操作化为 tag/eligibility 窗口、共享可塑性预算和保护性；比全局加 boost 更容易证伪。",
            "对 SurgeMind 的复习/强事件实验：可设计“已稳定模式受保护 vs 新写入竞争同一资源”的对照；也要检查共享资源是否饱和，避免所有记忆被均匀保护（exp3 的“平台后塌”诊断之一）。",
            "与 Frey & Morris 1997、Redondo & Morris 2011 配套：前者给实验现象/假说，本文给包含标签、触发和巩固动力学的计算模型。",
        ],
        "limits": [
            "这是生物突触可塑性的数学模型，不是认知记忆或语言模型；不能证明 SurgeMind 的 L3、慢迹或 bond 换手就是突触巩固。",
            "摘要未给出可直接搬用的时间常数/参数；3 小时级标签衰减来自 Frey & Morris 1997 的实验，不应说成本文直接给。",
            "本笔记为摘要级，未精读全文；模型方程、共享资源的具体形式与定量拟合需回原文核对。",
        ],
        "notes": [],
    },
    {
        "num": "04",
        "stem": "04_Beggs_Plenz_2003_Neuronal_avalanches",
        "short": "Beggs & Plenz 2003",
        "title": "Neuronal avalanches in neocortical circuits",
        "authors": "John M. Beggs, Dietmar Plenz",
        "source": "Journal of Neuroscience 23(35): 11167–11177（2003-12-03）",
        "url": "https://doi.org/10.1523/JNEUROSCI.23-35-11167.2003",
        "extra": "PMC 存档：https://pmc.ncbi.nlm.nih.gov/articles/PMC6741045/",
        "abstract_source": "Europe PMC（PMID 14657176）",
        "access": "free_pmc",
        "theme": "C 临界/自发（神经元雪崩）",
        "tags": "neuronal avalanches, criticality, branching process, power law, cortex, multielectrode array",
        "one": "大鼠皮层切片/培养的自发活动呈现“神经元雪崩”：事件大小幂律指数约 -3/2、分支参数接近临界值 1；该状态可能兼得信息传输与网络稳定。",
        "claims": [
            "用 60 通道多电极阵列记录成熟器官型皮层培养和急性大鼠皮层切片的自发局部场电位。",
            "自发活动的传播符合临界分支过程：事件大小呈幂律分布，指数约 -3/2；分支参数接近临界值 1。",
            "仿真显示，分支参数处于该临界值时，前馈网络中的信息传输得到优化，同时避免网络兴奋失控。",
            "作者认为神经元雪崩可能是皮层网络的一般属性，代表一种不同于振荡、同步或波状活动的动力学模式，并满足信息传输与稳定性的竞争需求。",
        ],
        "uses": [
            "如果要在 SurgeMind 里谈“临界/雪崩”，应预先定义并报告可证伪统计（如分支比、雪崩大小/持续时间分布），并与非临界对照（不同增益、no_attention、no_meditation 等）比较；不能仅凭“看起来像临界”或自发话语频率下结论。",
            "“信息传输 vs 失控兴奋”的权衡可作为调参和评估动机：耦合过低可能传不开，过高可能 idle 自燃；对应 exp4 的 idle 过活跃与冥想强弱不均问题。",
            "提醒把外部驱动（消息）与内部自发动力学分开分析；本文记录的是离体皮层的自发活动，不能把它的统计直接当语义场的验收目标。",
        ],
        "limits": [
            "离体大鼠皮层切片/培养、60 通道 LFP，不是完整大脑，更不是认知/语言；不能直接外推到 128-token 语义场或 Qwen 读出。",
            "这是 2003 年的一个实验/模型结果；领域对临界性是否普遍成立仍有争议（见 Plenz et al. 2021 与任务简报），且幂律可由其他机制产生；不能把 -3/2 当作必须拟合出的目标值。",
            "摘要未给拟合范围、样本量、统计检验等细节；本笔记为摘要级，未精读全文。",
        ],
        "notes": [
            "获取状态：Europe PMC 标记 isOpenAccess=N、inEPMC=Y；PMC6741045 免费可读，Crossref 标 CC BY-NC-SA 4.0。本库按“免费可读”存档，不称 CC BY。",
        ],
    },
    {
        "num": "05",
        "stem": "05_Plenz_2021_Self_Organized_Criticality_Brain",
        "short": "Plenz et al. 2021",
        "title": "Self-Organized Criticality in the Brain",
        "authors": "Dietmar Plenz, Tiago L. Ribeiro, Stephanie R. Miller, Patrick A. Kells, Ali Vakili, Elliott L. Capek",
        "source": "arXiv:2102.09124（v1 2021-02-18；v2 2021-05-15；40 页综述，14 图）",
        "url": "https://arxiv.org/abs/2102.09124",
        "extra": "arXiv PDF：https://arxiv.org/pdf/2102.09124",
        "abstract_source": "arXiv API",
        "access": "oa_arxiv",
        "theme": "C 临界/自发（SOC 综述）",
        "tags": "self-organized criticality, up-states, oscillations, avalanches, coherence potentials, E/I balance, dopamine, review",
        "one": "SOC 综述：离体分层皮层可自组织出 up-states、振荡、神经元雪崩与 coherence potentials 四种 motif；E/I 平衡与多巴胺是控制参数，雪崩在外部驱动下出现；领域对临界性仍有争议。",
        "claims": [
            "综述过去二十年支持哺乳动物皮层可能表现自组织临界性（SOC）的实验证据；离体、分层皮层制备可自组织出在体皮层观察到的四种动力学 motif：up-states、振荡、神经元雪崩、coherence potentials。",
            "在 up-states 中，嵌套 theta/gamma 振荡的同步嵌入尺度不变的神经元雪崩：大小幂律斜率约 -3/2、临界分支参数约 1；这些在器官型皮层培养与急性切片浅层自主出现、受稳态调节并显示时间尺度分离。",
            "雪崩在外部驱动条件下出现；控制参数由兴奋/抑制（E/I）平衡与神经调质多巴胺设定；解离皮层培养（缺分层结构）不见这套动力学，而更像一级相变。摘要认为这些为脑内 SOC 提供了有力证据。",
        ],
        "uses": [
            "提醒“临界性”不是单一指标，而是一组 motif（up-states、振荡、雪崩、coherence potentials）与多个控制参数（E/I、神经调质、外部驱动、时间尺度分离）；若 SurgeMind 要借这个概念，应先说清要解释哪一种 motif，不要把自发言语、幅度波动、注意力耦合混成一个“临界”说法。",
            "变量清单可映射为工作假设：耦合/抑制、冥想 boost、消息驱动、慢层时间尺度分离；但每一步都只能做消融/对照，不能把映射当已证实的机制。",
            "任务简报提示领域对临界性有争议；本库按“有争议”处理，引用时不要把综述摘要的立场当作领域共识。",
        ],
        "limits": [
            "这是 40 页综述，实验证据主要来自离体/切片皮层制备；不能直接推广到完整大脑、认知记忆、语义场或 LLM。本次仅读摘要，未精读全文，不能引用其中具体争议/实验细节或页码。",
            "摘要本身称 SOC 证据“compelling”，但领域是否普遍接受仍有争议（任务简报；本库未独立做系统综述）；不能只引摘要就断言“大脑就是临界”。",
            "不能因为 SurgeMind 出现幂律样波动、自发言语或冥想 boost，就宣称实现临界性/自组织临界；需要预注册统计与对照。",
        ],
        "notes": [
            "任务简报中的“E/I、神经调质控制；up-states/oscillations/avalanches；临界性有争议”与摘要可对应；其中“争议”不在摘要内，本库将其标为任务简报/领域背景而非论文结论。",
        ],
    },
    {
        "num": "06",
        "stem": "06_Davis_Zhong_2017_Biology_of_Forgetting",
        "short": "Davis & Zhong 2017",
        "title": "The Biology of Forgetting—A Perspective",
        "authors": "Ronald L. Davis, Yi Zhong",
        "source": "Neuron 95(3): 490–503（2017-08）",
        "url": "https://doi.org/10.1016/j.neuron.2017.05.039",
        "extra": "PMC 存档：https://pmc.ncbi.nlm.nih.gov/articles/PMC5657245/",
        "abstract_source": "Europe PMC（PMID 28772119）",
        "access": "free_pmc",
        "theme": "A 遗忘/多时间尺度（主动遗忘）",
        "tags": "active forgetting, neurogenesis, interference, intrinsic forgetting, engram, dopamine, Rac1/Cofilin, perspective",
        "one": "主动遗忘的综述/观点：神经发生、干扰与内在遗忘（可能是默认状态）共同作用，并与巩固等稳定化过程竞争；遗忘不只是被动丢失。",
        "claims": [
            "从果蝇等研究归纳主动遗忘机制：neurogenesis-based forgetting、interference-based forgetting、intrinsic forgetting。",
            "Intrinsic forgetting 指大脑慢性信号系统缓慢降解分子/细胞记忆痕迹；研究最清楚的通路是“forgetting cells”向 engram cells 释放多巴胺，激活 Rac1/Cofilin，改变肌动蛋白骨架与神经元/突触结构。",
            "作者提出：intrinsic forgetting 可能是大脑的默认状态，持续促进记忆擦除，并与巩固等促进记忆稳定的过程竞争；理解主动遗忘有助于认识记忆管理系统及遗忘异常相关疾病。",
        ],
        "uses": [
            "支撑“遗忘可以是主动/默认过程，而不只是衰减参数”：SurgeMind 可把低幅→换手/解绑设计成默认运行的竞争过程，而不只是加一个固定 decay。",
            "帮助实验区分三类来源：写入不足/未巩固、干扰/竞争、主动擦除；例如分别操纵新消息干扰、冥想/巩固机会、换手/解绑率，观察是否解离。",
            "提醒不要把遗忘只当 bug：若系统要自适应，主动遗忘可能承担资源管理功能——但这是功能性推断，不是本文对 AI 的结论。",
        ],
        "limits": [
            "生物学 Perspective，主要依据果蝇/啮齿类等机制研究；不能证明 LLM/语义场需要或已经实现主动遗忘，也不能把多巴胺/Rac1 直接映射为 SurgeMind 变量。",
            "摘要未给人类日常遗忘曲线或 AI 实验；不能用来支持“SurgeMind 的遗忘就是生物主动遗忘”。",
            "本笔记为摘要级，未精读全文；PMC 作者稿可读（Europe PMC isOpenAccess=N），但本次未取得 PDF，不能称 CC BY；下载受阻详情见下方“核验备注”。",
        ],
        "notes": [
            "下载尝试：Europe PMC/Cell 官方入口返回 403，PMC 直接 PDF 入口返回 proof-of-work 人机验证页；按任务要求“下载失败就记录失败、不硬来”，未绕过验证，故本库未保存该文 PDF。仅摘要级，**未读全文**。",
        ],
    },
    {
        "num": "07",
        "stem": "07_Fusi_2021_Memory_capacity_neural_network_models",
        "short": "Fusi 2021",
        "title": "Memory capacity of neural network models",
        "authors": "Stefano Fusi",
        "source": "arXiv:2108.07839（v1 2021-08-17；v2 2021-12-21；书章预印本）",
        "url": "https://arxiv.org/abs/2108.07839",
        "extra": "arXiv PDF：https://arxiv.org/pdf/2108.07839；arXiv 注：为 Human memory（Oxford University Press，Kahana & Wagner 编）书章，与 arXiv:1706.04946 有大量文本重叠。",
        "abstract_source": "arXiv API",
        "access": "oa_arxiv",
        "theme": "D 稀疏活跃集（容量理论综述）",
        "tags": "memory capacity, synaptic complexity, sparsity, correlations, retrieval, review, book chapter",
        "one": "综述记忆容量的理论：可存记忆数如何随神经元/突触数 scaling，取决于突触复杂度、表征稀疏性、记忆间相关性以及具体检索方式；稀疏性可提高容量，尤其对结构化/相关记忆有益。",
        "claims": [
            "综述记忆容量的理论框架与数学模型，关注存储、保持、提取大量记忆的机制；估计可存记忆数如何随神经回路中神经元和突触数 scaling。",
            "容量取决于：突触复杂度、表征稀疏性、记忆间的空间与时间相关性、具体检索方式。",
            "当突触只能有限精度修改时复杂度重要；稀疏性可大幅提高记忆容量，且对结构化（彼此相关）的记忆尤其有益。",
            "理论工具可用于识别记忆存储、保持、提取的计算原则，并指导记忆实验设计与解释。",
        ],
        "uses": [
            "为“稀疏活跃集”提供理论语言：不是所有方向都同等参与，稀疏编码可能提高容量与抗干扰；可把 active-set size、稀疏度、记忆相关性、检索方式当作实验因子。",
            "对 SurgeMind：当前 top-k 稀疏读出、128-token 共现图、Qwen embedding 相关性都会影响有效容量；建议报告活跃集大小、稀疏度、相关性与检索方式，而非只报 top-1 或生成样例。",
            "提醒“检索方式是容量的一部分”：同一场状态，用 top-k、softmax、阈值或 prefix 读出，可能对应不同有效容量；这属于读出实验，不能全算成记忆能力。",
        ],
        "limits": [
            "理论综述/书章预印本，不是对 SurgeMind 架构的评估；不能直接换算成我们 128 或更多 token 的容量数字。",
            "摘要只给定性结论；本笔记未精读全文，不能引用具体 scaling 指数/公式，也不能把“稀疏更好”说成无条件结论——摘要明确强调 particularly beneficial when memories are structured/correlated。",
            "arXiv 说明其与 1706.04946 有大量文本重叠；引用时宜按书章/综述处理并核对版本。",
        ],
        "notes": [],
    },
    {
        "num": "08",
        "stem": "08_Lahiri_Ganguli_2013_Memory_frontier_complex_synapses",
        "short": "Lahiri & Ganguli 2013",
        "title": "A memory frontier for complex synapses",
        "authors": "Subhaneil Lahiri, Surya Ganguli",
        "source": "Advances in Neural Information Processing Systems 26 (NeurIPS 2013), pp. 1034–1042",
        "url": "https://proceedings.neurips.cc/paper/2013/hash/7f24d240521d99071c93af3917215ef7-Abstract.html",
        "extra": "官方 PDF：https://proceedings.neurips.cc/paper_files/paper/2013/file/7f24d240521d99071c93af3917215ef7-Paper.pdf",
        "abstract_source": "NeurIPS 官方摘要页与 Metadata.json",
        "access": "oa_neurips",
        "theme": "A 遗忘/多时间尺度（复杂突触与首达时间）",
        "tags": "complex synapses, multi-state synapses, first passage time, memory capacity, synaptic structure, theory",
        "one": "把突触从单一标量扩展为具有多内部状态的分子动力系统；用首达时间框架刻画复杂突触的结构—功能关系，回应标量有限状态突触的容量限制。",
        "claims": [
            "标量突触（仅有有限个可区分强度）的网络记忆容量显著受限；要理解分子复杂性对学习记忆的贡献，需要把突触视为具有许多内部状态的动力系统。",
            "发展数学定理，刻画复杂突触（本身是分子网络）的结构组织与记忆性质之间的关系。",
            "在证明这些定理时提出基于首达时间（first passage time）的框架，对复杂突触模型的内部状态排序，从而简化突触结构与功能的关系。",
            "任务简报将其概括为“多状态突触 / 首达时间 / 容量—寿命前沿”；摘要明确提到 multi-state、first passage time 与容量限制，但未给出前沿的显式公式/指数。",
        ],
        "uses": [
            "为“多状态突触”提供比‘多几个慢变量’更一般的视角：关键不只是状态数，而是内部状态拓扑如何决定逃逸/首达时间分布，进而影响保持与容量。",
            "对 SurgeMind：可把每条关联/每个慢变量建成多状态或连续状态，比较不同状态拓扑（单慢迹、级联、带逃逸的慢态）对保持/容量/首达时间的影响；这比直接对 Ebbinghaus 曲线调参更有机制约束。",
            "与 Fusi 2005、Benna & Fusi 2016、Amit & Fusi 1994 构成谱系：有限状态 → 级联/快慢变量 → 复杂分子网络；可用于定位我们的“慢层”属于哪一类近似。",
        ],
        "limits": [
            "NeurIPS 2013 理论论文，模型对象是突触/神经网络，不是语义场或 Transformer；摘要没有实验/应用数字，不能宣称用了它就会提升寿命。",
            "“容量—寿命前沿”的精确结论/公式需读全文；本笔记仅摘要级，不引用具体指数或前沿形状。",
            "首达时间与 SurgeMind 的换手时间/回忆潜伏期不是同一个量；除非明确建模映射，不能直接等同。",
        ],
        "notes": [
            "官方 Metadata.json 提供 page_first=1034、page_last=1042；摘要来自官方 Abstract 页。",
        ],
    },
    {
        "num": "09",
        "stem": "09_Bricken_Pehlevan_2021_Attention_approximates_SDM",
        "short": "Bricken & Pehlevan 2021",
        "title": "Attention Approximates Sparse Distributed Memory",
        "authors": "Trenton Bricken, Cengiz Pehlevan",
        "source": "arXiv:2111.05498（v1 2021-11-10；v2 2022-01-17；NeurIPS 2021）",
        "url": "https://arxiv.org/abs/2111.05498",
        "extra": "arXiv PDF：https://arxiv.org/pdf/2111.05498",
        "abstract_source": "arXiv API",
        "access": "oa_arxiv",
        "theme": "D 稀疏活跃集（注意力与联想记忆）",
        "tags": "attention, sparse distributed memory, associative memory, GPT-2, interpretability, theory",
        "one": "在某些数据条件下，Transformer attention 可与 Kanerva 的稀疏分布式记忆（SDM）紧密关联；作者在预训练 GPT-2 中确认这些条件得到满足，并讨论计算/生物学解释。",
        "claims": [
            "证明/展示 Transformer attention 在特定数据条件下与 Kanerva 的 Sparse Distributed Memory（SDM）——一种生物合理的联想记忆模型——密切相关。",
            "在预训练 GPT-2 模型中确认这些条件得到满足；讨论 attention–SDM 映射的含义，并给出 attention 的新计算与生物学解释。",
            "摘要措辞是“closely related under certain data conditions”，不是“attention 在所有条件下等于 SDM”。",
        ],
        "uses": [
            "为“注意力是耦合/联想检索”提供理论类比：attention 可被理解为稀疏联想记忆的近似读出，而不只是分类头；有助于解释为何保留注意力底座合理。",
            "对 SurgeMind：若把场内关联图/注意力读成联想检索，可借 SDM 的稀疏地址、内容寻址视角设计 active set 与读出；但必须先核对我们的数据/注意力是否满足论文条件，不能只引标题。",
            "可帮助区分两类工作：一类是“attention 作为联想记忆”的解释性理论（本文），另一类是“top-k/压缩记忆”的工程读出（Unlimiformer、Infini-attention）；不要混为同一证据。",
        ],
        "limits": [
            "结论有条件（certain data conditions），验证主要在 GPT-2；不等于任何 attention 都是 SDM，也不证明 SurgeMind 的固定共现图注意力是 SDM。",
            "不是记忆增强方法，也没有给出 SurgeMind 的遗忘/巩固方案；摘要级，未读全文，不能引用具体定理条件/误差界。",
            "SDM 是“生物合理”的联想记忆模型，不等于生物真实；不能当作神经科学证据。",
        ],
        "notes": [],
    },
    {
        "num": "10",
        "stem": "10_Bertsch_2023_Unlimiformer",
        "short": "Bertsch et al. 2023",
        "title": "Unlimiformer: Long-Range Transformers with Unlimited Length Input",
        "authors": "Amanda Bertsch, Uri Alon, Graham Neubig, Matthew R. Gormley",
        "source": "arXiv:2305.01625（v1 2023-05-02；v2 2023-10-30；NeurIPS 2023）",
        "url": "https://arxiv.org/abs/2305.01625",
        "extra": "arXiv PDF：https://arxiv.org/pdf/2305.01625；代码：https://github.com/abertsch72/unlimiformer",
        "abstract_source": "arXiv API",
        "access": "oa_arxiv",
        "theme": "E 读出控制（稀疏检索式长上下文）",
        "tags": "long context, kNN attention, top-k retrieval, encoder-decoder, cross-attention, summarization",
        "one": "把 encoder-decoder 的 cross-attention 卸载到一个 kNN 索引，每个 decoder 层/头只检索 top-k keys；不改模型代码、不加可学权重，就能处理 500k token 输入并在长文档/书籍摘要上改进 BART、Longformer。",
        "claims": [
            "提出 Unlimiformer：包装已有预训练 encoder-decoder Transformer，把 cross-attention 计算卸载到单个 k 近邻（kNN）索引，返回的 kNN 距离作为 attention 点积分数。",
            "kNN 索引可放在 GPU 或 CPU 内存并以亚线性时间查询；每个 decoder 层、每个 attention head 检索自己的 top-k keys，而不是对所有 key 做 attention。",
            "在多个长文档与书籍摘要基准上评估：BookSum 上可处理 500k token 输入且测试时不截断；改进 BART、Longformer，不需额外可学权重、不需改代码。",
        ],
        "uses": [
            "作为“稀疏检索式读出”的工程参照：若 SurgeMind 以后要从大量历史/场上活跃项中读出，top-k kNN 索引是一种有依据的稀疏化方案，而不是全量注意力。",
            "提醒“读出长度”与“读出选择”可分开：不是把所有历史塞进上下文，而是让读出端按 query 检索 top-k；这与 128-token 场 + soft prefix 的读出问题有结构相似性，但对象和训练方式不同。",
            "可作为实验对照思路：top-k 检索 vs 全量 softmax vs 场 top-k prefix，以区分瓶颈在检索选择还是状态→前缀映射。",
        ],
        "limits": [
            "针对 encoder-decoder 长输入/摘要，不是自回归 decoder-only Qwen3.5-2B 的通用替代；500k token 是 BookSum 实验设置，不是我们可复现的结论。",
            "需要 kNN 索引/检索，不是零成本；不解决 Ebbinghaus/遗忘/自发，也不证明 SurgeMind 场读出有效。",
            "摘要级，未读全文；不能把“无额外可学权重”理解为不用训练/适配（它仍依赖预训练模型和具体任务）。",
        ],
        "notes": [],
    },
    {
        "num": "11",
        "stem": "11_Munkhdalai_2024_Infini_attention",
        "short": "Munkhdalai et al. 2024",
        "title": "Leave No Context Behind: Efficient Infinite Context Transformers with Infini-attention",
        "authors": "Tsendsuren Munkhdalai, Manaal Faruqui, Siddharth Gopal",
        "source": "arXiv:2404.07143（v1 2024-04-10；v2 2024-08-09）",
        "url": "https://arxiv.org/abs/2404.07143",
        "extra": "arXiv PDF：https://arxiv.org/pdf/2404.07143",
        "abstract_source": "arXiv API",
        "access": "oa_arxiv",
        "theme": "E 读出控制（压缩记忆 + 局部注意力）",
        "tags": "long context, infini-attention, compressive memory, linear attention, local attention, bounded memory",
        "one": "Infini-attention 在同一个 Transformer block 中把压缩记忆（长期线性注意力）与 masked local attention 结合，以有界内存/计算扩展到长输入；在 1M passkey、500K book summarization 上验证。",
        "claims": [
            "目标：把 Transformer LLM 扩展到无限长输入，同时保持有界内存与计算。",
            "Infini-attention 把 compressive memory 引入 vanilla attention，在单个 Transformer block 内同时建立 masked local attention 与 long-term linear attention。",
            "在长上下文语言建模、1M 序列长度的 passkey context block retrieval、500K 长度的 book summarization 上验证，使用 1B 与 8B LLM；引入最小有界内存参数，支持快速流式推理。",
        ],
        "uses": [
            "作为“压缩记忆 + 局部注意力”的架构参照：长期状态不必无限增长；可与 SurgeMind 的预算约束（静默 <1B、总 ≤3B）及 L3 慢状态对照。",
            "对读出：提醒局部（近端）与长期（压缩）注意力可以并存；SurgeMind 的“快层 L2 + 慢层 L3 + Qwen 局部 attention”概念上类似，但实现层次不同（本文是训练出来的线性注意力记忆）。",
            "实验启发：若要做长程保持，需分别测“压缩状态容量”和“局部窗口依赖”，不要用长上下文总体验收替代遗忘/回忆机制。",
        ],
        "limits": [
            "Infini-attention 是端到端训练的架构（摘要提到 1B/8B LLM），不是冻结 Qwen + 手工场；不能直接搬到 2B 冻结底座上就获得同样效果。",
            "摘要只报告作者选定基准；1M passkey/500K summarization 是特定任务，不能证明通用“无限记忆”或生物记忆。",
            "摘要级，未读全文；不解决自发/临界/遗忘曲线，也不能证明 SurgeMind 的慢层达到相同性质。",
        ],
        "notes": [],
    },
    {
        "num": "12a",
        "stem": "12a_Li_Liang_2021_Prefix_Tuning",
        "short": "Li & Liang 2021",
        "title": "Prefix-Tuning: Optimizing Continuous Prompts for Generation",
        "authors": "Xiang Lisa Li, Percy Liang",
        "source": "arXiv:2101.00190（2021-01-01）",
        "url": "https://arxiv.org/abs/2101.00190",
        "extra": "arXiv PDF：https://arxiv.org/pdf/2101.00190",
        "abstract_source": "arXiv API",
        "access": "oa_arxiv",
        "theme": "E 读出控制（连续前缀/Prefix-Tuning）",
        "tags": "prefix-tuning, continuous prompt, frozen LM, parameter-efficient, GPT-2, BART",
        "one": "冻结语言模型，只优化一小段连续任务特定前缀（约 0.1% 参数），后续 token 把前缀当“虚拟 token”来 attention；在 GPT-2 表格到文本、BART 摘要上接近全量微调。",
        "claims": [
            "全量微调会修改全部 LM 参数，需要为每个任务存一份完整模型；prefix-tuning 保持 LM 参数冻结，只优化小型、任务特定的连续向量（prefix），让后续 token 像对“virtual tokens”一样 attend 它。",
            "应用于 GPT-2 的 table-to-text 生成与 BART 的摘要；只学习 0.1% 参数，在全数据设置下取得与全量微调相当的性能，在低数据设置下优于全量微调，并对训练未见主题外推更好。",
        ],
        "uses": [
            "直接支持“冻结 Qwen + 连续前缀”接口路线在工程上可行（可行≠有效）：P2 静态 prefix、P3 动态投影、exp4 top-8 embedding prefix 都可放在这一谱系里。",
            "关键借鉴：prefix 应由任务/生成目标训练或选择，而不是假设“把场 top token embedding 拼上去”就自然被模型读懂；需对照 no-prefix、shuffled、文本 prompt。",
            "低数据优势与未见主题外推，可作为小样本离线拟合读出头的参考；但仍需多 seed、留出集和盲评。",
        ],
        "limits": [
            "Prefix-tuning 优化的是任务特定连续向量，为生成任务服务；它不产生“记忆状态”，也不保证 prefix 可解释为内部思考/语义内容。",
            "论文对象是 GPT-2/BART（2021），不是 Qwen3.5-2B；0.1% 参数/可比性能是特定任务结果，不能直接外推到我们的场→prefix 映射。",
            "摘要级，未读全文；不证明 SurgeMind 场前缀有因果作用。",
        ],
        "notes": [
            "常见引用为 ACL-IJCNLP 2021，但本次 arXiv 元数据未列 journal_ref；本库按 arXiv:2101.00190（2021）记录。",
        ],
    },
    {
        "num": "12b",
        "stem": "12b_Lester_2021_Prompt_Tuning",
        "short": "Lester et al. 2021",
        "title": "The Power of Scale for Parameter-Efficient Prompt Tuning",
        "authors": "Brian Lester, Rami Al-Rfou, Noah Constant",
        "source": "arXiv:2104.08691（v1 2021-04-18；v2 2021-09-02；EMNLP 2021）",
        "url": "https://arxiv.org/abs/2104.08691",
        "extra": "arXiv PDF：https://arxiv.org/pdf/2104.08691",
        "abstract_source": "arXiv API",
        "access": "oa_arxiv",
        "theme": "E 读出控制（Soft Prompt/规模效应）",
        "tags": "prompt tuning, soft prompt, frozen LM, scale, T5, parameter-efficient, domain transfer",
        "one": "用反向传播学习 soft prompt 来条件化冻结 LM；在 T5 上模型超过数十亿参数后，prompt tuning 追平全量微调，且对域迁移更鲁棒；是 prefix-tuning 的简化。",
        "claims": [
            "研究 prompt tuning：通过反向传播学习 soft prompts（不同于 GPT-3 的离散文本 prompt）来条件化冻结语言模型；端到端学习大幅优于 GPT-3 的 few-shot 学习。",
            "在 T5 上做规模消融：随着模型超过数十亿参数，prompt tuning 缩小与全量微调的差距并匹配其强性能；作者指出这对共享/服务大模型有意义。",
            "该方法是 prefix-tuning 的简化；冻结模型 + soft prompt 在域迁移鲁棒性方面优于全量微调。",
        ],
        "uses": [
            "提示规模效应：soft prompt 的竞争力与模型规模有关；Qwen3.5-2B 只有 2B 级，不能假设 8-token 前缀像大模型那样有效；若读出弱，可能是前缀容量/规模问题，而非仅场状态无用。",
            "作为最小 baseline 组合：zero-shot / 离散文本 prompt / 可训 soft prompt / 场状态→prefix；别把文本 prompt 的“加戏”误认为读出成功。",
            "“prefix 是简化版、可更简单”的思路：先试轻量 soft prompt，再上投影器/读出头；但必须留出验证集并做多 seed。",
        ],
        "limits": [
            "结论依赖 T5 规模与任务；不是任何模型/任何数据都“随规模追平”；摘要没有 2B 模型上的保证。",
            "Soft prompt 仍是任务特定、需训练；不是内存/遗忘机制，也不是零样本可解释控制。",
            "摘要级，未读全文；不能把“prompt tuning 可匹配全量微调”移植到冻结 Qwen+场前缀而不做实验。",
        ],
        "notes": [],
    },
    {
        "num": "13a",
        "stem": "13a_Panickssery_2023_Contrastive_Activation_Addition",
        "short": "Panickssery et al. 2023",
        "title": "Steering Llama 2 via Contrastive Activation Addition",
        "authors": "Nina Panickssery, Nick Gabrieli, Julian Schulz, Meg Tong, Evan Hubinger, Alexander Matt Turner",
        "source": "arXiv:2312.06681（v1 2023-12-09；v2 2024-07-05）",
        "url": "https://arxiv.org/abs/2312.06681",
        "extra": "arXiv PDF：https://arxiv.org/pdf/2312.06681",
        "abstract_source": "arXiv API",
        "access": "oa_arxiv",
        "theme": "E 读出控制（对比激活加法 CAA）",
        "tags": "steering vectors, contrastive activation addition, Llama 2, behavior control, activation space, interpretability",
        "one": "用正/负行为样例的残差流激活差平均得到 steering vector，推理时在用户 prompt 后所有 token 位置按系数加入，从而调节 Llama 2 Chat 的行为。",
        "claims": [
            "CAA（Contrastive Activation Addition）通过在前向传播中修改激活来引导语言模型；它把正、负行为样例（如 factual vs hallucinatory）在残差流中的激活差取平均，得到 steering vectors。",
            "推理时在用户 prompt 之后的所有 token 位置，以正或负系数加入这些向量，控制目标行为的程度。",
            "在 Llama 2 Chat 的多选行为数据集与开放式生成任务上评估：显著改变模型行为，在传统微调/系统提示之上仍有效，且能力下降较小；作者用激活空间解释方法分析机制。",
        ],
        "uses": [
            "作为“读出/行为控制可以很轻量”的证据：简单对比方向在推理时注入就可能改变语气/倾向；对 SurgeMind 的 E 主题，可考虑把场激活方向映射到 Qwen 激活/prefix 的 steering 实验。",
            "若做受控实验：正/负样例对 + 系数扫描，检验行为指标是否随系数变化、能力是否保持；这比只看 loss 更接近“读出是否有效”。",
            "提醒做安全/能力回归：steering 可能有副作用，需盲评、留出任务与安全检查。",
        ],
        "limits": [
            "论文行为是 Llama 2 Chat 的多选/开放式行为，不是“记忆内容回放”，也不是愤怒/情绪等内在状态；不能证明模型有情绪，或我们的场状态能被 CAA 读出。",
            "Steering vector 依赖模型/层/样例对选择；摘要“minimally reduces capabilities”不等于无代价、不是跨模型通用。",
            "摘要级，未读全文；不提供 SurgeMind 的遗忘/巩固机制，也不能证明场→激活方向存在一一对应。",
        ],
        "notes": [],
    },
    {
        "num": "13b",
        "stem": "13b_Zou_2023_Representation_Engineering",
        "short": "Zou et al. 2023",
        "title": "Representation Engineering: A Top-Down Approach to AI Transparency",
        "authors": "Andy Zou 等 21 人（Long Phan, Sarah Chen, … Dan Hendrycks；完整名单见 meta）",
        "source": "arXiv:2310.01405（v1 2023-10-02；v2 2025-03-03）",
        "url": "https://arxiv.org/abs/2310.01405",
        "extra": "arXiv PDF：https://arxiv.org/pdf/2310.01405；代码：https://github.com/andyzoujm/representation-engineering",
        "abstract_source": "arXiv API",
        "access": "oa_arxiv",
        "theme": "E 读出控制（表征工程 RepE）",
        "tags": "representation engineering, population representations, transparency, monitoring, manipulation, honesty, harmlessness",
        "one": "提出 representation engineering（RepE）：以群体表征而非单神经元/电路为中心，提供监控与操控 DNN 中高层“认知”现象的方法；在诚实、无害、权力寻求等安全问题上展示初步效果。",
        "claims": [
            "识别并刻画 representation engineering（RepE）：受认知神经科学启发，以 population-level representations 而非 neurons/circuits 为分析中心，提供监控与操纵深层神经网络中高层认知现象的新方法。",
            "提供 RepE 技术的基线与初步分析，显示这些方法可用于理解与控制 LLM；覆盖 honesty、harmlessness、power-seeking 等安全相关问题；作者希望推动透明性与安全研究。",
        ],
        "uses": [
            "提供“自上而下读出/控制”的方法论：从行为层面定义概念，找群体表征方向，再监控/干预；与 Fusi 的容量/稀疏读出、CAA/ActAdd 形成读出控制谱系。",
            "对 SurgeMind：若要做“场状态→Qwen 读出”的受控实验，可借鉴其“行为概念→表征方向→干预→行为验证”的闭环，而不是用单个 token/单个维度解释。",
            "也可作为安全/一致性监控的参考，但需大量工程与评估。",
        ],
        "limits": [
            "论文中的“cognitive phenomena”是功能/行为层面的类比，不证明 LLM 有意识、情绪或现象学体验；不能写成“RepE 证明了模型有认知”。",
            "摘要级，未读全文；不提供具体方法细节/效果量，不能引用具体数字。",
            "主要用于安全/透明性，不是记忆巩固或遗忘机制；不能替代 SurgeMind 的动力学验证。",
        ],
        "notes": [],
    },
    {
        "num": "13c",
        "stem": "13c_Turner_2023_Activation_Engineering_ActAdd",
        "short": "Turner et al. 2023",
        "title": "Steering Language Models With Activation Engineering",
        "authors": "Alexander Matt Turner, Lisa Thiergart, Gavin Leech, David Udell, Juan J. Vazquez, Ulisse Mini, Monte MacDiarmid",
        "source": "arXiv:2308.10248（v1 2023-08-20；v2 2024-10-10）",
        "url": "https://arxiv.org/abs/2308.10248",
        "extra": "arXiv PDF：https://arxiv.org/pdf/2308.10248",
        "abstract_source": "arXiv API",
        "access": "oa_arxiv",
        "theme": "E 读出控制（激活工程 ActAdd）",
        "tags": "activation engineering, activation addition, steering vector, prompt pairs, sentiment, detoxification, inference-time control",
        "one": "ActAdd 通过 prompt 对（如 Love vs Hate）的中间激活差得到 steering vector，在 forward pass 中加入；无需优化、只需一对数据，即可做情感转换/去毒等推理时控制。",
        "claims": [
            "提出 activation engineering：在推理时修改激活以控制/引导模型输出，目标是弥补 prompt engineering/finetuning 未完全激发模型能力的问题。",
            "ActAdd 对比 prompt 对（如“Love” vs “Hate”）的中间激活计算 steering vector（引 Subramani et al. 2022）；在 forward pass 中加入 “Love” − “Hate” 向量。",
            "在 negative-to-positive sentiment shift 与 detoxification 上达到 SOTA（使用 LLaMA-3、OPT 等），同时保留 off-target 任务性能；轻量：不需要 machine optimization，一对数据点即可快速迭代。",
        ],
        "uses": [
            "最轻量的 steering baseline：若想测试“某个方向/某种语气能否影响 Qwen 输出”，ActAdd 成本最低，可先做 pilot（小样本、对照、盲评）。",
            "对 SurgeMind 的读出：可把“场活跃方向”与 ActAdd 的提示对方向做对照，区分“状态读出”与“提示/激活扰动”；但只能作为探索性实验。",
            "提醒：单对数据就能出效果，说明结果可能易受提示对选择/表面特征影响；必须有随机/反向/无关向量对照。",
        ],
        "limits": [
            "控制的是 topic/sentiment 等高层输出属性，不是记忆内容/遗忘；摘要中的 SOTA 限于其基准，不是通用能力。",
            "“无需优化”不等于“无副作用/无模型依赖”；单对数据也意味着方差与伪影风险；不能当神经机制证据。",
            "摘要级，未读全文；不能证明 SurgeMind 场状态可通过 ActAdd 被读出。",
        ],
        "notes": [],
    },
    {
        "num": "14",
        "stem": "14_Fusi_Drew_Abbott_2005_Cascade_models",
        "short": "Fusi, Drew & Abbott 2005",
        "title": "Cascade models of synaptically stored memories",
        "authors": "Stefano Fusi, Patrick J. Drew, L. F. Abbott",
        "source": "Neuron 45(4): 599–611（2005-02）",
        "url": "https://doi.org/10.1016/j.neuron.2005.02.001",
        "extra": "PubMed：https://pubmed.ncbi.nlm.nih.gov/15721245/",
        "abstract_source": "Europe PMC（PMID 15721245）",
        "access": "paid",
        "theme": "A 遗忘/多时间尺度（级联模型）",
        "tags": "cascade model, metaplasticity, multi-state synapse, storage vs retention, timescales, theory",
        "one": "每个突触具有不同可塑性水平的多状态级联，由 metaplastic transitions 连接；该级联模型兼顾高存储与长保持，显著优于替代模型。",
        "claims": [
            "存储日常经历需要高可塑性，保留记忆则需要抵抗后续活动与经验的改写；switch-like 突触在转变概率高时易覆盖、概率低时难存储。",
            "作者构建并研究级联模型：每个突触有一个不同可塑性水平的级联状态，由 metaplastic transitions 连接；该模型兼顾高存储与长保持，显著优于替代模型。",
            "作者据此提出：记忆存储需要具有多状态、动力学跨越宽时间尺度的突触，并建议实验检验。",
            "任务简报提到“幂律保留动机”；摘要本身未直接出现“幂律”或具体 retention 曲线形状，此点需读全文核实。",
        ],
        "uses": [
            "为“多档级联/多时间尺度”设计提供经典动机：不要把所有慢变量做成同一档；可尝试快/中/慢多档状态，让状态间转移速率不同。",
            "对 SurgeMind：可把每条关联的耐久度/保护做成分档（而非全体共享一个慢迹），测试保持曲线是否出现更宽的有效寿命分布；这正回应 exp3 的“均匀慢迹→平台后塌”诊断。",
            "与 Benna & Fusi 2016 一起：2005 是级联/多状态，2016 是快→慢双向变量与容量近线性；两者可作为多时间尺度设计的理论约束，但都需转译。",
        ],
        "limits": [
            "付费文献，仅元数据/摘要级，**未读全文**；没有 PDF。具体模型参数、保留曲线形状/是否幂律、与替代模型比较的数值均未核。",
            "突触模型，不是语义场/LLM；不能直接说“我们加三个慢档就会类艾宾浩斯”。",
            "摘要说“suggest experimental tests”，理论建议不是已证实的生物事实。",
        ],
        "notes": [
            "按任务口径：付费/仅元数据，不下载、不找盗版；未读全文。",
        ],
    },
    {
        "num": "15",
        "stem": "15_Benna_Fusi_2016_Computational_principles_synaptic_consolidation",
        "short": "Benna & Fusi 2016",
        "title": "Computational principles of synaptic memory consolidation",
        "authors": "Marcus K. Benna, Stefano Fusi",
        "source": "Nature Neuroscience 19(12): 1697–1706（2016-10-03 在线）",
        "url": "https://doi.org/10.1038/nn.4401",
        "extra": "PubMed：https://pubmed.ncbi.nlm.nih.gov/27694992/",
        "abstract_source": "Europe PMC（PMID 27694992）",
        "access": "paid",
        "theme": "A 遗忘/多时间尺度（快慢变量巩固）",
        "tags": "synaptic consolidation, fast and slow variables, memory capacity, metaplasticity, spacing effect, delayed expression",
        "one": "一类多时间尺度耦合的突触模型：先在快变量中存记忆，再逐步迁移到慢变量；快慢交互是双向的；容量随突触数近线性增长，并可解释延迟表达、metaplasticity 与 spacing effects。",
        "claims": [
            "记忆的存储与保持依赖多时间尺度的复杂耦合过程；作者构建广泛的一类突触模型，保护大量记忆免于覆盖。",
            "记忆容量随突触数几乎线性增长（almost linearly），相较先前模型的平方根 scaling 是实质改进；机制是多个动力学过程：先在快变量中存记忆，再逐步迁移到慢变量；快慢变量之间的交互是双向的。",
            "模型对参数扰动鲁棒；可解释若干生物记忆性质，包括突触修饰的延迟表达（delayed expression）、metaplasticity 与 spacing effects。",
        ],
        "uses": [
            "与 Roxin & Fusi 2013 的系统级快→慢迁移互补：本文是突触级快→慢迁移；两者共同支持“多时间尺度 + 迁移”而非单一衰减。",
            "对 SurgeMind：L2→L3 写入可考虑“先快后慢、双向作用”而非单向覆盖；测试慢→快反馈是否带来保持/复习增益，同时警惕双向耦合的不稳定。",
            "容量近线性、spacing、delayed expression 可转成实验假设：容量随规模、复习间隔、延迟读出分别测，不只看单条遗忘曲线。",
        ],
        "limits": [
            "付费，仅元数据/摘要级，**未读全文**；不能引用具体模型形式、参数或容量系数；“近线性”是其模型结果，不是 128/512-token 场的结果。",
            "生物学突触模型，不是 Transformer/语义记忆；spacing effects 是模型可解释的性质，不等于已证明人类全部间隔效应。",
            "不提供可直接实现的代码或 readout。",
        ],
        "notes": [
            "按任务口径：付费/仅元数据，不下载、不找盗版；未读全文。",
        ],
    },
    {
        "num": "16",
        "stem": "16_Wixted_2004_Psychology_neuroscience_forgetting",
        "short": "Wixted 2004",
        "title": "The psychology and neuroscience of forgetting",
        "authors": "John T. Wixted",
        "source": "Annual Review of Psychology 55: 235–269（2004-02；Crossref 记 55(1)）",
        "url": "https://doi.org/10.1146/annurev.psych.55.090902.141555",
        "extra": "PubMed：https://pubmed.ncbi.nlm.nih.gov/14744216/",
        "abstract_source": "Europe PMC（PMID 14744216）",
        "access": "paid",
        "theme": "A 遗忘/多时间尺度（日常遗忘与干扰）",
        "tags": "forgetting, interference, consolidation, cue-overload, everyday memory, review",
        "one": "综述/理论：日常遗忘主要来自尚未巩固的新记忆受到后续心理活动/新记忆形成的干扰；实验室的线索超载干扰（A-B, A-C）可能主要解释实验室遗忘，而非日常遗忘的全部。",
        "claims": [
            "传统遗忘理论依赖 cue-overload interference（常用 A-B, A-C 列表学习范式）；作者认为百年心理学、精神药理学与神经科学研究提示，这类程序主要对应实验室遗忘。",
            "日常遗忘可归因于另一种干扰：新形成、尚未巩固的记忆容易受到心理活动与记忆形成的干扰——即使干扰活动与原学习材料并不相似。",
            "这一解释可说明为何睡眠、酒精、苯二氮䓬类都改善近期词表记忆，并与海马 LTP 诱导/维持变量方面的工作一致。",
        ],
        "uses": [
            "支持“遗忘不是单一指数衰减”：在 SurgeMind 中应区分被动变弱/换手 vs 新输入干扰/竞争；可设计消息干扰 vs 静置的对照。",
            "对“巩固窗口”的实验设计有启发：刚写入后的时间窗可能更脆弱；离线/低活动期可能保护；在 toy 中可测试“写入后立即强干扰”vs“延迟干扰”。",
            "提醒：评价遗忘时控制“学习后到测试间的活动”，否则可能把干扰误读为时间衰减。",
        ],
        "limits": [
            "2004 年综述/理论，不是新实验；付费未读全文，仅摘要级；具体证据强度/争议未核。",
            "讲人类/动物记忆与海马 LTP，不是 LLM；不能直接说 SurgeMind 的场更新就是“干扰”。",
            "“不是被动衰退”是任务简报的概括；摘要明确对比的是 cue-overload vs 未巩固记忆的干扰，不能过度延伸成“衰退完全不存在”。",
        ],
        "notes": [
            "按任务口径：付费/仅元数据，不下载、不找盗版；未读全文。",
        ],
    },
    {
        "num": "17",
        "stem": "17_Frey_Morris_1997_Synaptic_tagging_LTP",
        "short": "Frey & Morris 1997",
        "title": "Synaptic tagging and long-term potentiation",
        "authors": "Uwe Frey, Richard G. M. Morris",
        "source": "Nature 385(6616): 533–536（1997-02）",
        "url": "https://doi.org/10.1038/385533a0",
        "extra": "PubMed：https://pubmed.ncbi.nlm.nih.gov/9020359/",
        "abstract_source": "Europe PMC（PMID 9020359）",
        "access": "paid",
        "theme": "B 巩固/间隔/干扰（突触标签实验）",
        "tags": "synaptic tagging, late LTP, early LTP, protein synthesis, hippocampus, tag decay",
        "one": "弱 tetanic 刺激通常只产生 early LTP；若同一神经元另一输入先前接受强 tetanus，弱刺激也能产生蛋白合成依赖的 late LTP；突触标签在 <3 小时内衰减。",
        "claims": [
            "重复刺激海马神经元可诱导 LTP；early LTP（持续 <3 小时）可用转录/翻译抑制剂与 late LTP 分离。蛋白合成主要在胞体，而 LTP 是输入特异的——晚相如何保持突触特异性是问题。",
            "作者提出：LTP 在受刺激突触产生短时、蛋白合成非依赖的“synaptic tag”，用于捕获相关蛋白以建立 late LTP。",
            "实验：弱 tetanic 刺激（通常只产生 early LTP）或重复 tetanization + 蛋白合成抑制剂，只要同一群神经元的另一输入先前接受重复 tetanization，就能产生蛋白合成依赖的 late LTP；标签在不到 3 小时内衰减。",
            "结论：LTP 持久性不仅取决于诱导时的局部事件，也取决于神经元先前的活动。",
        ],
        "uses": [
            "给“弱记忆可被邻近强事件拯救”提供机制原型：可操作化为带时间窗的 tag/eligibility + 共享可塑性资源，而不是每条记忆独立衰减。",
            "对 SurgeMind：可测试“弱 cue 与强事件在窗口内配对→保持提升；超出窗口→无提升”；并记录共享资源是否饱和；这比全局加 boost 更可证伪。",
            "与 Clopath 2008、Redondo & Morris 2011 配套：实验事实→计算模型→修订假说（tag 与表达可分离、行为转译）。",
        ],
        "limits": [
            "付费，仅元数据/摘要级，**未读全文**；海马切片 LTP 实验，不是行为记忆/AI；3 小时是此实验中的 tag 衰减，不能直接换算成我们的 tick/天。",
            "LTP 是记忆的细胞模型之一，不等于完整记忆；不能宣称 SurgeMind 的慢层就是 synaptic tag。",
            "摘要未给所有对照细节/统计；不能过度引用具体效应量。",
        ],
        "notes": [
            "按任务口径：付费/仅元数据，不下载、不找盗版；未读全文。",
        ],
    },
    {
        "num": "18",
        "stem": "18_Redondo_Morris_2011_Synaptic_tagging_capture",
        "short": "Redondo & Morris 2011",
        "title": "Making memories last: the synaptic tagging and capture hypothesis",
        "authors": "Roger L. Redondo, Richard G. M. Morris",
        "source": "Nature Reviews Neuroscience 12(1): 17–30（2011；在线 2010-12-20）",
        "url": "https://doi.org/10.1038/nrn2963",
        "extra": "PubMed：https://pubmed.ncbi.nlm.nih.gov/21170072/",
        "abstract_source": "Europe PMC（PMID 21170072）",
        "access": "paid",
        "theme": "B 巩固/间隔/干扰（标签与捕获假说修订）",
        "tags": "synaptic tagging and capture, late LTP, tag vs expression, structural plasticity, behavioral consolidation, review",
        "one": "修订突触标记与捕获假说：诱导只创造“持久改变的可能性”，而非承诺；局部 tag 与 LTP 表达可分离；行为研究开始把假说转译到学习与新记忆巩固。",
        "claims": [
            "蛋白合成依赖的 LTP 的 synaptic tagging and capture 假说认为：诱导突触增强只创造持久改变的可能性，而非对持久改变的承诺；诱导之前/之后的其他神经活动也可决定是否持久。",
            "新发现促使修订原假说：局部、突触特异的“tagged”状态与 LTP 表达是可分离的；功能可塑性与结构可塑性的机制存在重大差异。",
            "作者呼吁修订理论以纳入分子与结构过程；新的行为研究把此前体外发现转译到学习与新记忆巩固。",
        ],
        "uses": [
            "提醒不要把“tag”与“巩固结果”混为一谈：可以只有 tag 而无表达；在 SurgeMind 中可把“被标记/易被巩固”与“已稳定保持”建成两个变量，分别测。",
            "支持“之前/之后的其他活动可决定记忆命运”：设计强事件前/后配对、干扰事件等实验，而非只按时间衰减。",
            "行为转译提示：细胞层假说需经行为实验检验；我们也要以行为/读出指标（回忆/生成）验收，而不是只看内部变量。",
        ],
        "limits": [
            "付费综述，仅元数据/摘要级，**未读全文**；不提供可直接用的模型/参数；具体修订的分子机制细节未核。",
            "主要是 LTP/海马/行为转译，不是 LLM；不能把 tag/capture 当 SurgeMind 现成机制。",
            "摘要说“new behavioural studies ... translated”，不等于所有行为效应都稳健/普适。",
        ],
        "notes": [
            "常见引用年份为 2011（卷 12 第 1 期）；Crossref 在线日期为 2010-12-20。按任务口径：付费/仅元数据，不下载、不找盗版；未读全文。",
        ],
    },
    {
        "num": "19",
        "stem": "19_Cepeda_2006_Distributed_practice",
        "short": "Cepeda et al. 2006",
        "title": "Distributed practice in verbal recall tasks: A review and quantitative synthesis",
        "authors": "Nicholas J. Cepeda, Harold Pashler, Edward Vul, John T. Wixted, Doug Rohrer",
        "source": "Psychological Bulletin 132(3): 354–380（2006）",
        "url": "https://doi.org/10.1037/0033-2909.132.3.354",
        "extra": "PubMed：https://pubmed.ncbi.nlm.nih.gov/16719566/",
        "abstract_source": "Europe PMC（PMID 16719566）",
        "access": "paid",
        "theme": "B 巩固/间隔/干扰（间隔效应元分析）",
        "tags": "distributed practice, spacing effect, interstudy interval, retention interval, verbal recall, meta-analysis",
        "one": "间隔效应元分析：317 个实验、184 篇文章、839 项评估；ISI 与保留间隔共同决定最终保持，产生最大保持的 ISI 随保留间隔增加而增加。",
        "claims": [
            "元分析纳入 317 个实验、184 篇文章中的 839 项 distributed practice 评估；考察 spacing（集中 vs 间隔学习）、lag（短 vs 长间隔）及 expanding interstudy interval（ISI）效应。",
            "分析表明 ISI 与 retention interval 共同影响最终测试保持；具体而言，产生最大保持的 ISI 随 retention interval 增加而增加。",
            "作者讨论了未来研究需求与理论含义。",
        ],
        "uses": [
            "对“复习间隔”最直接的外部依据：不应期待固定最佳间隔；应联合操纵 ISI × 保留间隔，寻找交互。SurgeMind exp3 只在部分 lag 看到复习正信号，与“最佳间隔随保留间隔变长”并不矛盾。",
            "实验建议：选择 2–3 个复习 ISI × 2–3 个测试延迟，预注册主指标；不要只测一个 lag 就宣称“间隔效应成立/不成立”。",
            "也提醒 spacing effect 不是“间隔越久越好”，而是相对关系；需要同时报告每个 ISI 在各保留间隔下的结果。",
        ],
        "limits": [
            "付费，仅元数据/摘要级，**未读全文**；元分析包含言语回忆任务（verbal recall），不是语义场/生成；不能直接给 toy tick 的“最佳 lag”。",
            "摘要未给效应量/异质性/调节变量细节；不能引用具体数字（如最佳间隔小时数）除非全文核对。",
            "行为层面证据；不能证明突触机制，也不能证明 LLM 会从间隔受益。",
        ],
        "notes": [
            "按任务口径：付费/仅元数据，不下载、不找盗版；未读全文。",
        ],
    },
    {
        "num": "20",
        "stem": "20_Anderson_Schooler_1991_Reflections_environment_memory",
        "short": "Anderson & Schooler 1991",
        "title": "Reflections of the Environment in Memory",
        "authors": "John R. Anderson, Lael J. Schooler",
        "source": "Psychological Science 2(6): 396–408（1991-11）",
        "url": "https://doi.org/10.1111/j.1467-9280.1991.tb00174.x",
        "extra": "",
        "abstract_source": "Crossref（Europe PMC 无记录）",
        "access": "paid",
        "theme": "A 遗忘/多时间尺度（环境统计与记忆适应）",
        "tags": "environmental statistics, frequency, recency, spacing, retention, adaptation, memory",
        "one": "环境来源（New York Times、父母言语、电子邮件）中信息出现的频率/近因/模式，与人类记忆可提取性的关系相似；作者论证记忆的形状可能是对环境统计的适应。",
        "claims": [
            "人类具体记忆的可用性（availability）与先前接触该项目的频率、近因和模式有可靠关系；这些关系长期缺乏系统理论处理。",
            "考察 New York Times、parental speech、electronic mail 等环境来源：某记忆将被需要的概率，也显示与频率、近因、暴露模式相似的关系；环境关系与记忆关系相同。",
            "作者论证人类记忆之所以如此，是因为它适应了这些环境关系；给出环境与人类记忆的模型，并讨论练习函数、保持函数、spacing effect、练习程度与保持的关系。",
        ],
        "uses": [
            "为“遗忘/保持形状可能反映环境统计，而非固定生物常数”提供强动机；可支持用真实共现/频率数据设关联强度/寿命（与 exp3 的下一步一致）。",
            "对 SurgeMind：可从真实交互/语料的频率、近因、间隔分布估计“何时需要某记忆”的先验，而不是凭感觉设 decay/swap 参数；这是“果不是因”的文献依据之一。",
            "提醒：类艾宾浩斯曲线可能不需要显式写公式——若异质寿命分布来自真实环境统计，混合曲线或可自然出现；但需实测，不能直接假定。",
        ],
        "limits": [
            "付费，仅元数据/摘要级，**未读全文**；1991 年环境样本（NYT、父母言语、email）与现代聊天/语义场不同；不能把其具体分布直接当我们的数据。",
            "属于相关性/适应性论证，不是因果实验；不能证明“环境统计决定遗忘”或“我们的场应拟合该分布”。",
            "不是神经网络/LLM 研究；不能提供实现细节。",
        ],
        "notes": [
            "Europe PMC 无此记录；摘要与元数据取自 Crossref。按任务口径：付费/仅元数据，不下载、不找盗版；未读全文。",
        ],
    },
    {
        "num": "21",
        "stem": "21_Amit_Fusi_1994_Material_synapses",
        "short": "Amit & Fusi 1994",
        "title": "Learning in Neural Networks with Material Synapses",
        "authors": "Daniel J. Amit, Stefano Fusi",
        "source": "Neural Computation 6(5): 957–982（1994-09）",
        "url": "https://doi.org/10.1162/neco.1994.6.5.957",
        "extra": "",
        "abstract_source": "Crossref（Europe PMC 无记录）",
        "access": "paid",
        "theme": "D 稀疏活跃集（有限状态突触、容量—寿命权衡）",
        "tags": "material synapses, finite states, palimpsest, memory capacity, sparse coding, low coding level, associative memory",
        "one": "有限稳定态突触的联想记忆：持续学习下记忆是 palimpsest，容量一般低至 log N；但低编码水平 + 平衡抑郁/增强时，两态突触也可兼顾最优存储、持续学习与长期保持。",
        "claims": [
            "讨论永久学习器件中有限稳定态突触的长期记忆维持；无关联刺激的学习被表达为神经活动在突触上产生的随机过程，若干情形可解析。",
            "随机过程与突触值的渐近分布意味着记忆是 palimpsest（新写覆盖旧），但对 N 神经元网络，容量一般低至 log N；除非学习参数（刺激编码水平、增强/抑郁转移概率、稳定态数）随 N 调整。",
            "两稳定态突触网络若编码水平低、抑郁与增强平衡，可动态学习并达到最优存储效率、保持 palimpsest，且联想记忆维持无限久；作者建议生物可能采用这种易实现方案；最后讨论可变稳定态数。",
        ],
        "uses": [
            "对“稀疏活跃集”直接相关：低编码水平（稀疏）是有限状态突触兼顾容量/保持的条件；提示 active set 稀疏度是容量关键参数，不只是工程省算。",
            "对“容量—寿命”设计：提醒有限精度/有限状态与持续学习会造成覆盖；若要 palimpsest（持续写入新记忆），必须管理编码稀疏度/增强—抑郁平衡/状态数。",
            "与 Fusi 2021 的“稀疏性可提高容量，尤其相关记忆”呼应；与 Fusi 2005/Benna 2016 的多状态级联对照：两态在特定条件下也可最优，并非状态越多越好。",
        ],
        "limits": [
            "付费，仅元数据/摘要级，**未读全文**；1994 年联想记忆理论模型，不是语义场/Transformer；log N 界依赖其 uncorrelated stimuli/模型假设，不能直接套到 128-token 场。",
            "“两态可最优”有严格条件（低编码、抑郁/增强平衡、参数可随 N 调整）；不能简化为“两态突触就是最优”。",
            "不能证明 SurgeMind 的 top-k 稀疏读出达到了该最优。",
        ],
        "notes": [
            "Europe PMC 无此记录；摘要与元数据取自 Crossref。按任务口径：付费/仅元数据，不下载、不找盗版；未读全文。",
        ],
    },
    {
        "num": "22",
        "stem": "22_Christoff_2016_Mind_wandering_spontaneous_thought",
        "short": "Christoff et al. 2016",
        "title": "Mind-wandering as spontaneous thought: a dynamic framework",
        "authors": "Kalina Christoff, Zachary C. Irving, Kieran C. R. Fox, R. Nathan Spreng, Jessica R. Andrews-Hanna",
        "source": "Nature Reviews Neuroscience 17(11): 718–731（2016；在线 2016-09-22）",
        "url": "https://doi.org/10.1038/nrn.2016.113",
        "extra": "PubMed：https://pubmed.ncbi.nlm.nih.gov/27654862/",
        "abstract_source": "Europe PMC（PMID 27654862）",
        "access": "paid",
        "theme": "C 临界/自发（自发思维动态框架）",
        "tags": "mind-wandering, spontaneous thought, dynamics, large-scale brain networks, conceptual framework, review",
        "one": "提出 mind-wandering 的动态框架：把它视为 spontaneous-thought 家族（还包括 creative thought、dreaming）的一员，强调心理状态如何随时间变化及大规模脑网络的招募。",
        "claims": [
            "多数 mind-wandering 研究把它描述为任务无关或刺激独立内容的状态，但忽略了其 dynamics——心理状态如何随时间变化。",
            "作者提出理解 mind-wandering 及其与大规模脑网络招募关系的动态框架；认为它属于 spontaneous-thought 现象家族，该家族还包括 creative thought 与 dreaming。",
            "该框架可启发对以自发思维改变为特征的精神障碍（抑郁、焦虑、ADHD）的理解。",
        ],
        "uses": [
            "可作为 SurgeMind “冥想/自发读出”的概念框架参考：关注自发状态的时间动态、与任务无关/刺激独立、以及“自发性家族”的边界；但仅为概念类比。",
            "对写作/术语有帮助：用 spontaneous thought / mind-wandering 区分外部任务驱动 vs 自发；不要把自发读出直接叫“意识”或“默认模式网络”。",
            "可启发指标：自发内容的动态变化、持续性/切换、与外部任务耦合，而非只测是否发声。",
        ],
        "limits": [
            "付费，仅元数据/摘要级，**未读全文**；认知神经科学综述/框架，不是计算模型/AI 实现；不能证明 SurgeMind 的冥想机制或任何特定神经相关。",
            "没有给出可复现实验/参数；不能把“mind-wandering 是 spontaneous thought 家族成员”当作我们的自发言语已验证为 mind-wandering。",
            "任务简报明确：概念类比，不证明机制。",
        ],
        "notes": [
            "按任务口径：付费/仅元数据，不下载、不找盗版；未读全文。",
        ],
    },
]


def pdf_status(stem: str, access: str) -> tuple[str, bool]:
    """Return (markdown bullet text, exists_and_valid)."""
    p = PDF_DIR / f"{stem}.pdf"
    if access == "paid":
        return (
            "- **本地 PDF**：无（付费/仅元数据；按任务口径不下载、不找盗版）\n"
            "- **获取状态**：**付费/仅元数据；未读全文**。本笔记只记录 DOI/链接/摘要级要点。",
            False,
        )
    if p.exists():
        data = p.read_bytes()
        ok = data[:5] == b"%PDF-" and len(data) > 100_000 and b"%%EOF" in data[-4096:]
        if ok:
            return (
                f"- **本地 PDF**：[{p.name}](../pdf/{p.name})（已下载；仅校验 `%PDF-` 头、大小、`%%EOF` 与 SHA-256，**未精读全文**）",
                True,
            )
    # Open/free but absent or invalid
    if stem.startswith("06_"):
        return (
            "- **本地 PDF**：无（下载失败：Europe PMC/Cell 官方入口返回 403，PMC 直接 PDF 入口返回 proof-of-work 人机验证页；按任务要求不绕过、不硬来）\n"
            "- **获取状态**：开放/免费可读但本次未取得 PDF；**未读全文**，仅摘要级。",
            False,
        )
    return (
        "- **本地 PDF**：无（下载失败；详见 `../meta/download_log.json`；按任务要求不硬来）\n"
        "- **获取状态**：开放/免费但本次未取得 PDF；**未读全文**，仅摘要级。",
        False,
    )


def main() -> None:
    rows = []
    for n in NOTES:
        status, has_pdf = pdf_status(n["stem"], n["access"])
        lines = []
        lines.append(f"# {n['num']} · {n['short']} — {n['title']}")
        lines.append("")
        lines.append(f"- **主题**：{n['theme']}")
        lines.append(f"- **出处**：{n['source']}")
        lines.append(f"- **作者**：{n['authors']}")
        lines.append(f"- **DOI / 链接**：{n['url']}")
        if n.get("extra"):
            lines.append(f"- **补充链接**：{n['extra']}")
        lines.append(status)
        lines.append(
            f"- **证据级别**：**摘要级**（摘要/元数据来源：{n['abstract_source']}）。"
            "**未精读全文**；下文“论文结论”只依据摘要与元数据，"
            "“对 SurgeMind 的推断”是本项目内的推断，不是论文结论。"
        )
        lines.append(f"- **标签**：{n['tags']}")
        lines.append("")
        lines.append("## 一句话")
        lines.append("")
        lines.append(n["one"])
        lines.append("")
        lines.append("## 论文结论（摘要级，非全文精读）")
        lines.append("")
        for c in n["claims"]:
            lines.append(f"- {c}")
        lines.append("")
        lines.append("## 对 SurgeMind 能拿来做什么（推断）")
        lines.append("")
        for u in n["uses"]:
            lines.append(f"- {u}")
        lines.append("")
        lines.append("## 不能说明什么 / 不能误用")
        lines.append("")
        for l in n["limits"]:
            lines.append(f"- {l}")
        if n.get("notes"):
            lines.append("")
            lines.append("## 核验备注")
            lines.append("")
            for note in n["notes"]:
                lines.append(f"- {note}")
        lines.append("")
        out = NOTES_DIR / f"{n['stem']}.md"
        out.write_text("\n".join(lines), encoding="utf-8")
        rows.append(
            {
                "num": n["num"],
                "stem": n["stem"],
                "short": n["short"],
                "title": n["title"],
                "theme": n["theme"],
                "url": n["url"],
                "access": n["access"],
                "pdf": has_pdf,
                "note": f"notes/{n['stem']}.md",
            }
        )
        print(f"wrote {out.name} ({out.stat().st_size} bytes) pdf={has_pdf}")
    import json

    (ROOT / "meta" / "notes_registry.json").write_text(
        json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"total {len(rows)} notes; notes_registry.json updated")


if __name__ == "__main__":
    main()
