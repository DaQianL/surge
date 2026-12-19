# 基线附录经典文献登记（不附 PDF）

> 说明：这里对应 `docs/baseline/SurgeMind-现阶段方案.md` 末尾“主要数学依据”。多为付费期刊/书籍，本库只登记出处、DOI/链接和在 SurgeMind 中的用途；不绕过付费墙下载。除 Kubo、Gardiner、Kuramoto 条目外，其余期刊条目已用 Crossref API 核对过标题/期刊/年份/DOI（2026-12-17，核对结果见本文件）。

| 简称 | 完整出处 | DOI / 获取 | 在基线中的位置与用途 | 使用警示 |
|---|---|---|---|---|
| Amari 1977 | S. Amari, *Dynamics of pattern formation in lateral-inhibition type neural fields*, Biological Cybernetics 27, 77–87 (1977) | [10.1007/BF00337259](https://doi.org/10.1007/BF00337259) | §4.2 侧抑制神经场方程来源；Mexican-hat 局部兴奋+侧抑制、bump 模式形成 | 原始是神经场理论；我们的最小实验只借用了固定环核，不等于实现 Amari 场全部性质 |
| Wilson–Cowan 1972 | H. R. Wilson, J. D. Cowan, *Excitatory and Inhibitory Interactions in Localized Populations of Model Neurons*, Biophysical Journal 12, 1–24 (1972) | [10.1016/S0006-3495(72)86068-5](https://doi.org/10.1016/S0006-3495(72)86068-5) | §4.2 泄漏+饱和发放率动力学的理论背景 | 原始模型是神经元群体均值场，不是语言模型；不能把拟合上的参数直接解释成生物事实 |
| Zhang 1996 | K. Zhang, *Representation of spatial orientation by the intrinsic dynamics of the head-direction cell ensemble: a theory*, J. Neurosci. 16(6), 2112–2126 (1996) | [10.1523/JNEUROSCI.16-06-02112.1996](https://doi.org/10.1523/JNEUROSCI.16-06-02112.1996) | §4.2 连续吸引子环上 bump 驻留→头朝向/空间工作记忆示例 | 头朝向系统的生物结论不能直接移植为“语义想法在环上驻留”；语义空间如何定义是未解问题 |
| Samsonovich & McNaughton 1997 | A. A. Samsonovich, B. L. McNaughton, *Path Integration and Cognitive Mapping in a Continuous Attractor Neural Network Model*, J. Neurosci. 17(15), 5900–5920 (1997) | [10.1523/JNEUROSCI.17-15-05900.1997](https://doi.org/10.1523/JNEUROSCI.17-15-05900.1997) | §4.2 连续吸引子模型用于路径积分/认知地图；位置由网络状态承载 | 空间连续吸引子的成功不能直接保证抽象语言/情绪表征也有同样几何 |
| Kuramoto 1984 | Y. Kuramoto, *Chemical Oscillations, Waves, and Turbulence*, Springer (1984) | [10.1007/978-3-642-69689-3](https://doi.org/10.1007/978-3-642-69689-3)（书籍条目，未通过 API 核对） | §4.4 同步相变与序参量来源 | 耦合相位振子模型；Surge 把 r→1 当“想清楚”是类比假设，不蕴含语义正确 |
| Gardiner 1985 | C. W. Gardiner, *Handbook of Stochastic Methods for Physics, Chemistry and the Natural Sciences*, Springer (1985) | Springer 书，无 DOI 核实 | §4.5 随机微分方程轨迹层/分布层/矩层理论基础 | 矩展开在偏离平衡、双时标接近时会失效（基线 §8 已提醒），不能无条件截断 |
| Kubo 1957 | R. Kubo, *Statistical-Mechanical Theory of Irreversible Processes. I.*, J. Phys. Soc. Jpn. 12, 570–586 (1957) | [10.1143/JPSJ.12.570](https://doi.org/10.1143/JPSJ.12.570)（未通过本轮 API 核对） | §4.5 涨落–耗散关系来源；涨落统计与响应由同一关系锁定 | 近平衡线性响应；基线已写“远离平衡态的迁移是最大理论风险点”，不能硬套 |
| Gammaitoni et al. 1998 | L. Gammaitoni, P. Hänggi, P. Jung, F. Marchesoni, *Stochastic resonance*, Rev. Mod. Phys. 70, 223–287 (1998) | [10.1103/RevModPhys.70.223](https://doi.org/10.1103/RevModPhys.70.223) | §8 受控涨落、随机共振背景 | 随机共振是特定非线性系统的统计现象；不能仅凭加噪变好就宣称 Surge 有共振 |
| Van Essen 1997 | D. C. Van Essen, *A tension-based theory of morphogenesis and compact wiring in the central nervous system*, Nature 385, 313–318 (1997) | [10.1038/385313a0](https://doi.org/10.1038/385313a0) | 附录“折叠”几何的候选来源 | 基线明确写“候选扩展，未并入主方程”；不要当作已采用的 Surge 机制 |
| Friston 自由能原理综述 | K. Friston, *The free-energy principle: a unified brain theory?*, Nature Reviews Neuroscience 11, 127–138 (2010) | [10.1038/nrn2787](https://doi.org/10.1038/nrn2787) | 附录持续学习/自由能背景 | 是理论框架，不是 Surge 实验有效性的证据 |
| TTT / Titans / TTRL | Y. Sun et al. TTT；A. Behrouz et al. Titans；Y. Zuo et al. TTRL | arXiv:2407.04620 / 2501.00663 / 2504.16084 | 附录在线学习与现代持续记忆背景 | 本库已分别附 PDF/笔记；三者不是同一方法，详见各笔记 |

**检查待办**：上表有 3 条书籍/早期文献未通过 Crossref 自动核验 DOI（已标注），若将来论文引用请用出版社页面再核；经典原文只登记，未下载、未精读。
