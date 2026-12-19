# SurgeMind 文献库索引（可检索）

> 建立日期：2026-12-17。基线是 `docs/baseline/SurgeMind-现阶段方案.md`（只读，SHA-256 `3929c492…48cd3`）；本库只服务于对照、检验和工程选型，不替代基线，也不把论文结论当成已实现。

## 怎么查

- 想找某主题 → 看下面按 T1–T4 的主题清单；机器可读全表：`meta/papers.json`、`meta/papers.csv`。
- 想读原文 → `pdf/<id>_<slug>.pdf`；PDF 完整性（字节数、SHA-256）见 `meta/pdf_manifest.json`。
- 想快速知道‘跟我什么关系’ → `notes/<id>_<slug>.md` 开头有优先级/标签，后面是中文一句话、原摘要、对Surge的用法和不能误用的边界。
- 想核对来源 → `meta/arxiv_verified.json` 是 arXiv API 返回的核验元数据；`meta/_arxiv_raw_query.xml` 是原始返回。网页来源在 `web/`。
- 新增论文：把 arXiv id 加进 `tools/fetch_pdfs.py` 与 `meta/arxiv_verified.json`，再运行 `python tools/fetch_pdfs.py` 与 `python tools/build_catalog.py`。

## 优先级说明（相对本项目，不是论文质量排名）

- **A / A-related / A-caution**：直接影响下一步架构选择或能纠偏，优先读。
- **B**：重要背景/对比基线/经典工具，第二阶段读。
- **C-disambiguation**：概念易混，先知道它不是什么。
- **A-primary-source**：官方一手规格。

## T1 底座与混合架构：注意力不是敌人，GDN/记忆模块可组合

- **[A-primary-source] Qwen-Qwen3.5-2B-model-card** · Qwen/Qwen3.5-2B official model card — 官方底座配置：Hidden 2048、24 层、6×(3×(Gated DeltaNet→FFN)→1×(Gated Attention→FFN))、原生上下文262144、视觉语言统一。  
  本地：`web/qwen35_official_model_card.md`；来源：https://huggingface.co/Qwen/Qwen3.5-2B
- **[B-context] Qwen3.5-blog-zh** · Qwen3.5：迈向原生多模态智能体（官方博客抓取存档） — 官方发布博客，说明 Gated DeltaNet + Gated Attention 混合、原生多模态与效率取向。  
  本地：`web/qwen35_blog_zh.html`；来源：https://qwen.ai/blog?id=qwen3.5

- **[A] 2412.06464** · Gated Delta Networks: Improving Mamba2 with Delta Rule（2024）— 把门控遗忘（Mamba2式）与 delta rule 的选择性键值替换结合，得到更好的线性注意力/递归层；与全注意力混合可提升检索。  
  标签：Gated DeltaNet, delta rule, Mamba2, linear attention, hybrid, Qwen3.5；[速读笔记](notes/2412.06464_Gated_Delta_Networks.md) · [arXiv](https://arxiv.org/abs/2412.06464) · [PDF](pdf/2412.06464_Gated_Delta_Networks.pdf)
- **[A] 2603.22473** · Component Ablation for Efficient Hybrid Language Model Architectures: Performance, Resilience, and Compression Implications（2026）— 对 Qwen3.5-0.8B、Falcon-H1-0.5B 做组件消融：去掉注意力或去掉线性/状态空间支路都会明显变差。  
  标签：hybrid, Qwen3.5-0.8B, Falcon-H1, ablation, softmax attention, linear attention；[速读笔记](notes/2603.22473_Component_Ablation_Hybrid_Language_Models.md) · [arXiv](https://arxiv.org/abs/2603.22473) · [PDF](pdf/2603.22473_Component_Ablation_Hybrid_Language_Models.pdf)
- **[B] 2207.06881** · Recurrent Memory Transformer（2022）— 给 Transformer 加可跨段传递的记忆 token（memory embeddings），把前段隐藏表示递归带给后段以处理长序列。  
  标签：memory tokens, segment recurrence, transformer, long context；[速读笔记](notes/2207.06881_Recurrent_Memory_Transformer.md) · [arXiv](https://arxiv.org/abs/2207.06881) · [PDF](pdf/2207.06881_Recurrent_Memory_Transformer.pdf)
- **[B] 2405.21060** · Transformers are SSMs: Generalized Models and Efficient Algorithms Through Structured State Space Duality（2024）— 建立结构化状态空间模型与注意力之间的算法对偶（SSD），并据此得到更快的 Mamba-2。  
  标签：SSM, state space duality, Mamba2, attention；[速读笔记](notes/2405.21060_Transformers_are_SSMs_Mamba2.md) · [arXiv](https://arxiv.org/abs/2405.21060) · [PDF](pdf/2405.21060_Transformers_are_SSMs_Mamba2.pdf)

## T2 测试时学习与持久记忆：Titans/TTT/快权重/外部记忆

- **[A] 2407.04620** · Learning to (Learn at Test Time): RNNs with Expressive Hidden States（2024）— 把 RNN 的隐状态本身做成一个在线自监督学习的小模型（TTT-Linear / TTT-MLP），推理时继续用梯度更新隐状态。  
  标签：TTT, test-time training, expressive hidden state, linear attention, long context；[速读笔记](notes/2407.04620_TTT_Learning_to_Learn_at_Test_Time.md) · [arXiv](https://arxiv.org/abs/2407.04620) · [PDF](pdf/2407.04620_TTT_Learning_to_Learn_at_Test_Time.pdf)
- **[A] 2501.00663** · Titans: Learning to Memorize at Test Time（2024）— 提出可在测试时学习记忆历史上下文的神经长期记忆模块，并与注意力分工：注意力近似短期精确依赖，神经记忆作长期持久记忆。  
  标签：Titans, test-time memory, attention long-term memory, needle-in-haystack；[速读笔记](notes/2501.00663_Titans_Learning_to_Memorize_at_Test_Time.md) · [arXiv](https://arxiv.org/abs/2501.00663) · [PDF](pdf/2501.00663_Titans_Learning_to_Memorize_at_Test_Time.pdf)
- **[B] 2102.11174** · Linear Transformers Are Secretly Fast Weight Programmers（2021）— 线性化自注意力与早期 fast weight programmer 形式等价，慢网络通过外积写入快权重。  
  标签：linear transformer, fast weights, outer product, memory；[速读笔记](notes/2102.11174_Linear_Transformers_Fast_Weight_Programmers.md) · [arXiv](https://arxiv.org/abs/2102.11174) · [PDF](pdf/2102.11174_Linear_Transformers_Fast_Weight_Programmers.pdf)
- **[B] 2203.08913** · Memorizing Transformers（2022）— 在推理时把历史 token 的 key/value 存入外部 kNN 数据存储，模型可‘读’新数据而无需微调权重。  
  标签：kNN memory, external memory, retrieval, test-time memorization；[速读笔记](notes/2203.08913_Memorizing_Transformers.md) · [arXiv](https://arxiv.org/abs/2203.08913) · [PDF](pdf/2203.08913_Memorizing_Transformers.pdf)
- **[C-disambiguation] 2504.16084** · TTRL: Test-Time Reinforcement Learning（2025）— TTRL 是在无标签测试题上用多数投票估计奖励做强化学习的推理自提升方法，不是长期记忆模块。  
  标签：TTRL, test-time RL, majority vote, reasoning, self-training；[速读笔记](notes/2504.16084_TTRL_Test_Time_Reinforcement_Learning.md) · [arXiv](https://arxiv.org/abs/2504.16084) · [PDF](pdf/2504.16084_TTRL_Test_Time_Reinforcement_Learning.pdf)

## T3 连续吸引子、同步与振荡：相位、序参量、结构脆弱性

- **[A-caution] 2408.00109** · Back to the Continuous Attractor（2024）— 连续吸引子对动力学法则的无穷小改变高度脆弱；作者用持续流形/快慢分解说明近似结构仍可功能稳健。  
  标签：continuous attractor, structural instability, persistent manifold, working memory, critical；[速读笔记](notes/2408.00109_Back_to_the_Continuous_Attractor.md) · [arXiv](https://arxiv.org/abs/2408.00109) · [PDF](pdf/2408.00109_Back_to_the_Continuous_Attractor.pdf)
- **[A-related] 2611.06932** · Oscillatory Phase Coding Emerges in Adaptive RNNs for Flexible Working Memory（2026）— 带适应机制的自适应 RNN 在可变延迟序列工作记忆训练后，自发出现振荡相位编码：振幅编码内容身份、相位编码序列顺序；需要适应、可变延迟、灵活读出三要素。  
  标签：oscillatory phase coding, working memory, adaptive RNN, time ring, sequence order, 2026 preprint；[速读笔记](notes/2611.06932_Oscillatory_Phase_Coding_Adaptive_RNNs.md) · [arXiv](https://arxiv.org/abs/2611.06932) · [PDF](pdf/2611.06932_Oscillatory_Phase_Coding_Adaptive_RNNs.pdf)
- **[B] 1511.07139** · The Kuramoto model in complex networks（2015）— 181 页综述：系统梳理 Kuramoto 耦合相位振子模型、同步序参量 r 与复杂网络拓扑对同步的影响。  
  标签：Kuramoto, synchronization, order parameter, networks；[速读笔记](notes/1511.07139_Kuramoto_Model_in_Complex_Networks.md) · [arXiv](https://arxiv.org/abs/1511.07139) · [PDF](pdf/1511.07139_Kuramoto_Model_in_Complex_Networks.pdf)
- **[B] 2008.02217** · Hopfield Networks is All You Need（2020）— 现代连续 Hopfield 网络可指数级存模式、一次更新取回，并证明其更新规则等价于 Transformer 注意力。  
  标签：modern Hopfield, associative memory, attention, exponential capacity；[速读笔记](notes/2008.02217_Hopfield_Networks_Are_All_You_Need.md) · [arXiv](https://arxiv.org/abs/2008.02217) · [PDF](pdf/2008.02217_Hopfield_Networks_Are_All_You_Need.pdf)

## T4 在线学习与防遗忘

- **[B] 1612.00796** · Overcoming catastrophic forgetting in neural networks（2016）— 顺序学多任务时，用 Fisher 重要性惩罚保护旧任务权重，是防灾难性遗忘的经典基线。  
  标签：catastrophic forgetting, EWC, regularization, continual learning；[速读笔记](notes/1612.00796_EWC_catastrophic_forgetting.md) · [arXiv](https://arxiv.org/abs/1612.00796) · [PDF](pdf/1612.00796_EWC_catastrophic_forgetting.pdf)

## 与本项目当前阶段的对照结论（读前提示）

- 纯共振/折叠场 vs 注意力基线的正式实验 0 已跑完（数据在 `experiments/exp0_field_lm`）。该实验**只检验简化纯非注意力骨架**，不是整个 Surge 的判决，更不意味着要抛弃注意力。
- 用户后续明确方向：**注意力可以保留/借用/改造；可上神经网络模块；语料可扩充**。因此下一阶段优先参考 T1（混合架构/GDN/RMT）与 T2（Titans/TTT 长期记忆）的路线，把 Surge 的持续状态/慢变量作为增量模块叠在强注意力底座或其上，而不是重复发明一个纯 RNN 去打败 Transformer。
- T3 提供两条重要约束：①理想连续吸引子结构脆弱（Back to the Continuous Attractor）；②相位/振荡工作记忆需要适应机制与合适任务（2026 OPC 预印本），不是随手画个环就跑出来。
- 本库笔记目前是摘要级；任何要写进论文/汇报的精确结论，必须精读原文并核对实验设置。

## 经典文献（无arXiv/付费，仅登记元数据，见 `classic_references.md`）

基线附录引用的 Amari 1977、Wilson–Cowan 1972、Kuramoto 1984、Gardiner 1985、Kubo 1957、Gammaitoni 1998 等放在 `classic_references.md`；未下载受版权保护的 PDF，只记录出处和用法。

---

## 第二轮（2026-12-18）新增：遗忘/巩固/临界/稀疏活跃集/读出控制

> 目录：[round2_2026-12-18/](round2_2026-12-18/)；综合备忘：[ROUND2_2026-12-18.md](round2_2026-12-18/ROUND2_2026-12-18.md)；PDF 清单/哈希：[meta/pdf_manifest.json](round2_2026-12-18/meta/pdf_manifest.json)。
>
> 本轮 25 篇均为**摘要级**笔记（未精读全文）。任务口径的开放/免费 16 篇中 **15 篇已存档 PDF**；Davis & Zhong 2017 因 Europe PMC/Cell 403、PMC PDF 人机验证未取得 PDF，仅摘要笔记；付费/仅元数据 9 篇全部未下载 PDF。每篇的“论文结论 vs 对 SurgeMind 的推断”及“不能说明什么”见备忘与各笔记；引用前请回原文核对。
>
> 引用更正：Roxin & Fusi 2013 经 Crossref、Europe PMC、PLOS 页面三方核对为 **PLoS Comput Biol 9(7):e1003146**（任务简报写 9(2)，已按 9(7) 记录）；Fusi, Drew & Abbott 2005 的“幂律保留”未在摘要中核实；Plenz et al. 2021 的临界性按领域有争议处理，不当作定论。

### A 遗忘/多时间尺度

- **Murre & Dros 2015** — 单被试 70 小时复现 Ebbinghaus 节省法曲线（20min–31d）：不完全平滑，可能从 24h 起上跳；n=1、savings 口径。 [笔记](round2_2026-12-18/notes/02_Murre_Dros_2015_Replication_Ebbinghaus_forgetting_curve.md) · [PDF](round2_2026-12-18/pdf/02_Murre_Dros_2015_Replication_Ebbinghaus_forgetting_curve.pdf)
- **Wixted 2004** — 日常遗忘主要来自尚未巩固的新记忆受后续活动/新记忆干扰；不能化约为单纯被动衰退。 [笔记](round2_2026-12-18/notes/16_Wixted_2004_Psychology_neuroscience_forgetting.md)
- **Davis & Zhong 2017** — 主动遗忘：神经发生、干扰、内在遗忘；内在遗忘可能是默认状态并与巩固竞争。 [笔记](round2_2026-12-18/notes/06_Davis_Zhong_2017_Biology_of_Forgetting.md)（PMC 可读；PDF 下载失败，无本地 PDF）
- **Fusi, Drew & Abbott 2005** — 多档级联/元可塑性状态，兼顾存储与长保持；摘要未直接说“幂律”，该点需全文核实。 [笔记](round2_2026-12-18/notes/14_Fusi_Drew_Abbott_2005_Cascade_models.md)
- **Benna & Fusi 2016** — 快变量→慢变量迁移、双向交互；容量随突触数近线性；可解释延迟表达/metaplasticity/spacing。 [笔记](round2_2026-12-18/notes/15_Benna_Fusi_2016_Computational_principles_synaptic_consolidation.md)
- **Lahiri & Ganguli 2013** — 复杂多状态突触、首达时间框架；“容量—寿命前沿”具体公式未在摘要中核实。 [笔记](round2_2026-12-18/notes/08_Lahiri_Ganguli_2013_Memory_frontier_complex_synapses.md) · [PDF](round2_2026-12-18/pdf/08_Lahiri_Ganguli_2013_Memory_frontier_complex_synapses.pdf)
- **Anderson & Schooler 1991** — 环境频率/近因/暴露模式与记忆可提取性关系相似；记忆形状或是对环境统计的适应。 [笔记](round2_2026-12-18/notes/20_Anderson_Schooler_1991_Reflections_environment_memory.md)

### B 巩固/间隔/干扰

- **Roxin & Fusi 2013** — 多区不同可塑性 + 快→慢迁移克服强度—寿命权衡；寿命提升与区数成正比（摘要级，9(7):e1003146）。 [笔记](round2_2026-12-18/notes/01_Roxin_Fusi_2013_Efficient_partitioning_memory_systems.md) · [PDF](round2_2026-12-18/pdf/01_Roxin_Fusi_2013_Efficient_partitioning_memory_systems.pdf)
- **Clopath et al. 2008** — Tag-Trigger-Consolidation 模型：早期 LTP/LTD、突触标签、共享蛋白合成、晚期巩固与保护。 [笔记](round2_2026-12-18/notes/03_Clopath_2008_Tag_Trigger_Consolidation.md) · [PDF](round2_2026-12-18/pdf/03_Clopath_2008_Tag_Trigger_Consolidation.pdf)
- **Frey & Morris 1997** — 突触标签 <3h；弱 tetanus 在另一输入先前强 tetanus 时可产生蛋白合成依赖的 late LTP。 [笔记](round2_2026-12-18/notes/17_Frey_Morris_1997_Synaptic_tagging_LTP.md)
- **Redondo & Morris 2011** — 修订 tag/capture 假说：tag 与 LTP 表达可分离；行为研究开始转译。 [笔记](round2_2026-12-18/notes/18_Redondo_Morris_2011_Synaptic_tagging_capture.md)
- **Cepeda et al. 2006** — 317 个实验/839 项评估；ISI 与保留间隔共同决定保持，最佳 ISI 随保留间隔增加。 [笔记](round2_2026-12-18/notes/19_Cepeda_2006_Distributed_practice.md)

### C 临界/自发

- **Beggs & Plenz 2003** — 大鼠皮层神经元雪崩：大小幂律指数约 -3/2、分支参数接近 1；信息传输 vs 稳定性的权衡。 [笔记](round2_2026-12-18/notes/04_Beggs_Plenz_2003_Neuronal_avalanches.md) · [PDF](round2_2026-12-18/pdf/04_Beggs_Plenz_2003_Neuronal_avalanches.pdf)
- **Plenz et al. 2021** — SOC 综述：up-states/振荡/雪崩/coherence potentials；E/I 与多巴胺控制、外部驱动；临界性领域有争议。 [笔记](round2_2026-12-18/notes/05_Plenz_2021_Self_Organized_Criticality_Brain.md) · [PDF](round2_2026-12-18/pdf/05_Plenz_2021_Self_Organized_Criticality_Brain.pdf)
- **Christoff et al. 2016** — mind-wandering 的动态框架，属 spontaneous-thought 家族；仅概念类比，不证明机制。 [笔记](round2_2026-12-18/notes/22_Christoff_2016_Mind_wandering_spontaneous_thought.md)

### D 稀疏活跃集

- **Amit & Fusi 1994** — 有限状态突触的 palimpsest 与容量 log N；低编码水平 + 平衡抑郁/增强时两态突触也可最优。 [笔记](round2_2026-12-18/notes/21_Amit_Fusi_1994_Material_synapses.md)
- **Fusi 2021** — 容量取决于突触复杂度、稀疏性、相关性与检索方式；稀疏性对结构化/相关记忆尤其有益。 [笔记](round2_2026-12-18/notes/07_Fusi_2021_Memory_capacity_neural_network_models.md) · [PDF](round2_2026-12-18/pdf/07_Fusi_2021_Memory_capacity_neural_network_models.pdf)
- **Bricken & Pehlevan 2021** — 特定数据条件下 attention 与稀疏分布式记忆（SDM）密切相关；GPT-2 验证；非无条件等价。 [笔记](round2_2026-12-18/notes/09_Bricken_Pehlevan_2021_Attention_approximates_SDM.md) · [PDF](round2_2026-12-18/pdf/09_Bricken_Pehlevan_2021_Attention_approximates_SDM.pdf)

### E 读出控制

- **Unlimiformer（Bertsch et al. 2023）** — 将 cross-attention 卸载到 kNN 索引，每头取 top-k keys；BookSum 500k token、无额外可学权重。 [笔记](round2_2026-12-18/notes/10_Bertsch_2023_Unlimiformer.md) · [PDF](round2_2026-12-18/pdf/10_Bertsch_2023_Unlimiformer.pdf)
- **Infini-attention（Munkhdalai et al. 2024）** — 压缩记忆 + 局部注意力；有界内存/计算；1M passkey、500K summarization（1B/8B）。 [笔记](round2_2026-12-18/notes/11_Munkhdalai_2024_Infini_attention.md) · [PDF](round2_2026-12-18/pdf/11_Munkhdalai_2024_Infini_attention.pdf)
- **Prefix-Tuning（Li & Liang 2021）** — 冻结 LM，只优化连续 prefix（约 0.1% 参数）；GPT-2/BART 上接近全量微调。 [笔记](round2_2026-12-18/notes/12a_Li_Liang_2021_Prefix_Tuning.md) · [PDF](round2_2026-12-18/pdf/12a_Li_Liang_2021_Prefix_Tuning.pdf)
- **Prompt Tuning（Lester et al. 2021）** — soft prompt 条件化冻结 LM；T5 上随规模增大追平全量微调；域迁移更鲁棒。 [笔记](round2_2026-12-18/notes/12b_Lester_2021_Prompt_Tuning.md) · [PDF](round2_2026-12-18/pdf/12b_Lester_2021_Prompt_Tuning.pdf)
- **CAA（Panickssery et al. 2023）** — 正/负样例残差流激活差得到 steering vector；Llama 2 Chat 行为控制。 [笔记](round2_2026-12-18/notes/13a_Panickssery_2023_Contrastive_Activation_Addition.md) · [PDF](round2_2026-12-18/pdf/13a_Panickssery_2023_Contrastive_Activation_Addition.pdf)
- **RepE（Zou et al. 2023）** — 以群体表征为中心的 representation engineering；安全/透明性监控与操控。 [笔记](round2_2026-12-18/notes/13b_Zou_2023_Representation_Engineering.md) · [PDF](round2_2026-12-18/pdf/13b_Zou_2023_Representation_Engineering.pdf)
- **ActAdd（Turner et al. 2023）** — 激活工程：prompt 对激活差做 steering；单对数据、无需优化；情感/去毒。 [笔记](round2_2026-12-18/notes/13c_Turner_2023_Activation_Engineering_ActAdd.md) · [PDF](round2_2026-12-18/pdf/13c_Turner_2023_Activation_Engineering_ActAdd.pdf)
