# 遗忘/重组文献对照报告：Ebbinghaus 定位、遗忘来源、异质时间尺度与当前跑偏清单

- 日期：2026-12-18（20:50 前后完成；用户 20:44 纠偏后）
- 作者：literature-audit（文献核查子智能体）
- 任务：对照 `ROUTE_2026-12-18_FLUCTUATION_FIELD.md` §3.5–3.7 与当前实验（exp22/exp21/slow-l3/exp15/exp17/APP），查清“哪些做法有依据、哪些跑偏、机制上应怎么改”。**只读文献和现有结果，不改产品/实验代码。**
- 口径：不把遗忘曲线当因；不写公式、不七点拟合；Ebbinghaus 只作事后 held-out 形状对照。本报告把 **【论文结论】**、**【对 SurgeMind 的推断】**、**【本项目实测】**、**【我们的假设】** 分开；引用精确数字前请回原文核对。

### 证据等级（全文用 A/B/C/D 标注）

| 等级 | 含义 |
|---|---|
| **A** | 本报告读过原论文全文/原文关键表（本地 PDF 抽取或出版商网页原文） |
| **B** | 读过原论文摘要/PubMed/出版商摘要（未读全文或付费墙） |
| **C** | 仅本地笔记/二手摘要，未回原文 |
| **D** | 本项目实测数据、设计假设或操作化推断 |

本次实际读到的原文：**Murre & Dros 2015 全文（A；本地 PDF 23 页，逐表核对）**、Roxin & Fusi 2013 PLOS 页面摘要/开头（A/B，数字以摘要为准）、以及 Wixted 2004、Anderson et al. 1994、Roediger & Karpicke 2006、Karpicke & Roediger 2008、Nader et al. 2000、Cepeda et al. 2006、Benna & Fusi 2016、Fusi et al. 2005、Roxin & Fusi 2013、Elsey et al. 2018、Murayama et al. 2014 的 PubMed 摘要（**B**）。其余为库存笔记（**C**）。**没有读全文的**：Wixted 2004、Davis & Zhong 2017、Anderson & Schooler 1991、Fusi 2005、Benna & Fusi 2016、Lahiri & Ganguli 2013、Amit & Fusi 1994、Cepeda 2006 等；本报告对它们的引用限于摘要/笔记明确写出的内容，不补造细节。

---

## 0. 先给结论（给 root 的 10 行版）

1. **“20min 58% / 1h 44% / 1d 33%”不是自由回忆，是 Ebbinghaus 原始 savings（重学节省）数据**（Murre & Dros 2015 Table 3；通常称 1885 经典七点，表注引 [8] p.56；无论 1880/1885 都是 savings）；Murre & Dros 2015 复现的也是 **savings**（自己的数据是 .472/.373/.276/.317/.230/.168/.041，31 天异常低），不是 free recall。把它当自由回忆锚点、或拿它做七点拟合/选参/选 ckpt，是**量纲与构念的双重错误**。正确用法：机制冻结后，只做 held-out 描述性形状对照；若要数值对照，必须测 **savings/再学速度**；否则只做定性形状（早期下降、长尾、无平台后塌、无大反弹）。
2. **人类遗忘不只是 idle 被动衰退**：Wixted 2004 认为日常遗忘主要来自**尚未巩固的新记忆受后续心理活动/新记忆形成干扰，且干扰物不必与学习材料相似**；Davis & Zhong 2017 认为主动/内在遗忘可能是默认态并与巩固竞争；Anderson et al. 1994 / Murayama et al. 2014 的提取诱发遗忘（RIF）表明**提取本身会让竞争项遗忘**；Nader et al. 2000 / Elsey et al. 2018 的再巩固提示提取可短暂让记忆失稳（人类证据仍有争议、有边界条件）。**我们当前只测 idle 冥想 + 相似干扰，且相似干扰在 eval-m6 里没有负效应（反而升 s），旧→新冲突里旧值仍和新值一样活跃**——说明手写场是“加性 Hebbian”，缺少竞争/覆盖/RIF，不能代表人类遗忘。
3. **异质时间尺度/宽寿命分布在文献上有强支持，但“8 个 τ、0.2–47 轮”不是文献结论**。Fusi 2005 多状态级联、Roxin & Fusi 2013 分区快→慢迁移、Benna & Fusi 2016 快慢变量双向迁移、Lahiri & Ganguli 2013 复杂突触状态拓扑、Amit & Fusi 1994 有限状态与稀疏编码，支持“寿命分布要宽、要有保护与迁移”；Anderson & Schooler 1991 支持“保持/频率/近因反映环境统计，先验应从真实交互统计来”。但 **τ 的数量/宽度必须由真实回合间隔与返回时间分布、真实共现/频率来定**；slow-l3（CPU proxy）学到的 8 个 τ 里 3 个塌到 <0.5 轮（有效约 6 个，0.21–47 轮≈2.4 个数量级）；≤8 轮探针上 slow_l3/multi_fixed/single_tau 都 95–96%，**没有证据证明多 τ 必要**。
4. **复习/间隔/再巩固：文献支持“间隔×保留间隔”的交互和提取练习，不支持“任意时刻强重放一律加保护”**。Cepeda et al. 2006（317 实验/839 评估）表明最佳 ISI 随保留间隔变长；Roediger & Karpicke 2006 / Karpicke & Roediger 2008 表明延迟测验上“提取练习”优于重复学习；但提取也会造成 RIF/失稳。当前 exp21 的“review”是强 drive 的**再编码/重学**，不是 cue-only 提取，而且 review 组 `effective_lag` 更短、总 drive 更多；exp5 的 spaced_3 收益能被“无巩固对照”复现。因此“复习抬 s / 降 swap / 保护”目前**只在状态量 s 上有初步支持（exp21 ret_s +0.11~+0.59；ret_a 多数不显著；top-k 无稳定增益）**，不能写成“已证明间隔效应/巩固”。
5. **“低幅→高 swap→失联→更低幅”作为操作化可以保留，但只是类比，不是生物事实**。文献支持“保护弱/未巩固的痕迹更易被干扰或覆盖、默认遗忘与巩固竞争”，不支持“幅度低会导致伙伴绑定互换”这一具体机制。当前代码里低 a→高 swap 是显式写进 `p_swap` 的（`−βa·avg(a)`）加上接近几何，**不是涌现**；exp22 初步 pilot（seed 0、仅 3–4 对强伙伴）显示：**目标强伙伴边在测到的 0–960 tick 内 100% 保留、swaps 0–9、软回忆饱和在 .988–.99**；强制删边后 top-3 从 0.5–1.0 掉到 0/4、软回忆从 .988 掉到 .28→.01。**当前“遗忘”主要来自幅度回落/慢迹衰减 + 读出阈值，而不是 swap 级联**。必须补 no-swap / fixed-swap / random-swap / partner-edge-frozen / no-slow 对照与 swap 的因果中介分析；否则不能叫“涌现遗忘”。
6. **“遗忘是默认态”与“复习保护”不矛盾**（Davis & Zhong：默认擦除与巩固竞争），但**保护必须是可被干扰/新学习覆盖的、非永久的**。当前伙伴边保护（`assoc_swap_factor=0.05` + 度保护）让强边几乎不动，也导致旧值不被新值压制；这不是“遗忘默认态”，而是“强边近乎免疫”。要区分“强语义关联确实耐久”与“episodic 细节/弱关联/旧值应被更新”——不能靠全局削弱保护，而应**分层测强弱配对 + 加竞争/覆盖/干扰通道**。
7. **`FSRS/ForgettingL3` 已作废是对的**；exp19 `FORGETTING.md` 用 Ebbinghaus savings 拟合 FSRS 幂律、再用公式+gate 出曲线，只能留作反面教材/诊断。slow-l3 的“原生 τ 无 gate”在无墙钟时间时 R=1.0（不遗忘），在有墙钟/回合推进时其“保留”也还没有机制证据；不要把 `src/forgetting.py` 的公式结果当涌现。
8. **exp15 的 D 不是“上下文/记忆桥”**：自然 NLL D 3.0844、D_shuf 3.1731、C 3.8820、A 3.5604；D−C 的 0.881 nats 里约 0.779（88%）用错状态也能拿到；自然 probes D 2/35 = D_shuf 2/35（A 26/35）；合成事实 recall .156（exp13 是 .719）。它是**风格/query 软前缀适配器 + 少量合成事实检索**，不能作为遗忘或“弦即上下文”的证据。
9. **exp17 闭环/重启/安全/hash/预算通过，但机制还没“满配”**：slow 未训→gated 0，行为头是规则占位，behavior 4 槽零初始化，实际贡献仅 fast 6 槽；n=2 eval 0/2、turn3 仅部分“林夏”；不能称完整机制或内容承接成功。**eval-m6 手写场只是状态信号基线**：词表覆盖硬限制（v0 5/120、sparse 67/120、name 全 OOV；自然探针 4/40、16/40）、top-k 近零；`ret_a` 无梯度、`ret_s` 下降、restart 精确一致——适合当协议/对照，不当能力证据。
10. **APP 自主 tick / p_speak 基线**：`tick_seconds=0.2` + 自适应 0.05–1.0s 是工程步进，不是人类时间；逐 token 事件桶未做；idle 冥想下 `p_speak` 均值 v0 .202 / sparse .113，`p_speak≥.9` tick 占 4.1%/2.6%，seeded 仅 .246/.139（几乎没拉开）；`p_speak/p_recall` 是 `a_max` 的确定性阈值函数，不是“自发思考/自由意志”。**先做 quiet idle vs meditative idle 与触发率标定，再谈人类遗忘/自发率。**

---

## 1. Ebbinghaus 曲线到底是什么

### 1.1 复现测的是 savings，不是 free recall（A）

Murre & Dros 2015（PLOS ONE 10(7): e0120644）明确写：

- **方法**：一名被试（J. Dros）约 70 小时，学习荷兰语无意义音节表，在 20 min、1 h、9 h、1 d、2 d、6 d、31 d 后重学；用 **savings（重学节省）** 作为保持指标。
- **savings 定义**：第一次学到达标所花时间/重复数，与重学时再到达标所花时间相比，省下来的比例；savings=1 表示完全没忘，0 表示重学代价与初学一样。
- **不是**“自由回忆正确率”“再认正确率”或“生成 recall”。Murre & Dros 在讨论里专门指出：*“Savings experiments are very different from normal memory retention experiments”*；并报告 **proportion correct 曲线比 savings 曲线浅得多（much shallower）**；当材料容易学时，savings 会饱和，“true forgetting becomes impossible to measure with the savings method”。他们还指出历史上 savings 法曾因可靠性问题被更少使用，savings 与 recall/recognition 存在系统性差异。

**结论（A）**：Murre & Dros 2015 复现的是 **savings 曲线**，不是 free-recall 曲线。把“20min 58% / 1h 44% / 1d 33% / 6d 25% / 31d 21%”说成“人类自由回忆保持率”，是**把重学节省误当自由回忆**。

### 1.2 到底是谁的数据：20min 58% 等是 Ebbinghaus 原始 savings（Table 3）

> 年份小注：Murre & Dros 正文说 savings 是 Ebbinghaus 1885 引入的，但 Table 3 表注引的是 [8] p.56（其参考文献 [8] 是 1880 年 Urmanuskript），而二手资料/教科书常把这组数归为 Ebbinghaus 1885 的经典 savings 表。**无论 1880 还是 1885，它是 savings、不是 free recall；数值以 Table 3 为准。** 本报告不靠年份立论。

Murre & Dros Table 3 同时列了 Ebbinghaus（Table 3）、Mack & Seitz、Dros 2015 四组 savings（以下照录）：

| 间隔 | Ebbinghaus（Table 3） | Mack | Seitz | Dros 2015 |
|---|---:|---:|---:|---:|
| 20 min | **0.582** | 0.544 | 0.442 | 0.472 |
| 1 h | **0.442** | 0.432 | 0.325 | 0.373 |
| 9 h | **0.358** | 0.285 | 0.270 | 0.276 |
| 1 d | **0.337** | 0.316 | 0.270 | 0.317 |
| 2 d | **0.278** | 0.365 | 0.286 | 0.230 |
| 6 d | **0.254** | 0.309 | 0.205 | 0.168 |
| 31 d | **0.211** | 0.258 | 0.201 | **0.041** |

- 我们 exp5 §6 的目标向量 `[.582,.442,.358,.337,.278,.254,.211]` 逐项等于 **Ebbinghaus 原始 savings（Table 3；通常称 1885 经典七点）**，不是 Murre & Dros 2015 的复现值！Dros 2015 的 31 d 只有 0.041（作者认为可能是 31 d 那批材料学得早/集中学习/受干扰等；按学习时间漂移校正后是 0.137，仍明显低于其他三组），整体形状和“24 h 上跳”也不完全一致。
- 另注：论文摘要列的是 20 min、1 h、9 h、1 d、2 d、31 d（6 个），但正文 Table 1–3 实际含 **6 d**，共 7 个时间点；引用时别把摘要的省略当成“没有 6 d”。
- **n=1、无意义音节、savings、被试个体差异大**：Ebbinghaus 与 Dros 的 31 d 相差 4 倍以上；Mack/Seitz 曲线也不同。所谓“Ebbinghaus 曲线”是**平均/多条个体曲线的一条**，不是普适定律。

### 1.3 拟合结论：power 最简约，MCM/双指数略优，单指数明显差；不要迷信“唯一曲线”（A）

Murre & Dros 的拟合（Table 4–5）要点：

- Ebbinghaus 1880 的“幂函数” `x=[1−(2/t)^0.099]^0.51` 与 1885 的“对数型” `Q(t)=1.84/((log10 t)^1.25+1.84)` 都能拟合他自己的数据：**R²≈0.998**；电脑重拟合参数几乎重现（0.523/0.101；1.8/1.21）。
- 简单幂函数 `Q(t)=(1+μt)^−a`：对 Ebbinghaus R²≈0.997，四组平均 R²≈0.987，平均 AIC≈−22；**“good or at least adequate fit”**，作者认为它是**parsimonious description**。
- 双指数/和指数（summed exponential）与 Memory Chain Model（MCM，两个指数衰减的 store + 迁移）平均 AIC≈−23.5，比幂函数好约 1.5，但按作者采用的“AIC 差 >2 才算有意义”标准**不算决定性**；在 Dros/Mack 上更好，在 Ebbinghaus 自己数据上反而更差。**单指数**（只有 2 参数）在所有数据上差得多。
- 作者特别提醒：**幂律可能由平均异质项目/被试/初始强度产生（spurious power function）**（引 [35–38]）；Ebbinghaus 曲线又混合了不同 serial position、不同学习程度（首尾学得好、中间差）的项目。也就是说，“长尾/幂律样”与“异质寿命/多时间尺度”是相容的，而不是非写公式不可。
- **24 h 上跳**：Ebbinghaus/Mack 在 1 d、2 d 有相对拟合曲线的上跳；Dros 数据没有 boost 证据（拟合受 31 d 低值影响），加 boost 后平均 AIC 从 −22 → −23.6、SSD .00932→.00628，作者称“trend”而非定论；睡眠解释是合理但未经本实验证明的假说。**不要把 24 h 上跳当必须复现的特征。**

**结论（A）**：没有“幂律 vs 指数 vs 对数”的唯一赢家。对 Ebbinghaus，幂函数最简约且好；双指数/MCM 略优但未达有意义差异；单指数差。因此更不该把某个函数写进机制或做七点拟合。

### 1.4 我们拿它当 free-recall 锚点/七点拟合，错在哪

1. **构念错**：savings ≠ free recall/recognition/生成 recall。savings 是再学速度，可能在没有自由回忆时仍有 savings（Murre & Dros 明说这是 implicit memory 证据）。我们的 top-k 命中/`soft_recall`/Qwen 生成 recall 都不是 savings；拿它们去贴 savings 曲线，数值含义不成立。
2. **数据来源错**：exp5/exp19 的“七点/五点”是 Ebbinghaus 原始 savings（Table 3；通常称 1885 经典七点；甚至不是 Murre & Dros 2015 复现值）；Murre & Dros 复现的 31 d=0.041，且 n=1，个体差异大。把一条 19 世纪单被试曲线当“人的遗忘”普适目标，不成立。
3. **方法论错**：exp3 `fit_search` 已证明直接对七点调参会退化成**读出门槛伪影**并破坏自言自语；exp5 用 affine RMSE 也只能缩到 .045–.058，早期损失仍 .35–.38 vs 目标 .60；exp19 用 FSRS 幂律去拟合这 5–7 点再套 gate，是“把曲线当因”的典型。**任何用 Ebbinghaus 点做 loss/选参/选 ckpt/宣称成功的做法都应停掉。**
4. **指标错**：即便要形状对照，样本量/聚合层级（单 cue? 平均 over items? 是否分层强/弱？）必须先固定；Ebbinghaus 是“savings over 无意义音节、单被试、平均 over serial positions”的聚合曲线。我们的单 cue/强伙伴/不同初始强度混在一起，形状不可直接比。

### 1.5 正确用法：held-out 形状对照 + 可选 savings/再学指标

**建议（D，可直接执行）**：

- **主定位：只做定性/描述性 held-out 形状对照**。在机制参数冻结（且**不**以 Ebbinghaus 选参/选 checkpoint）后，才计算并报告：
  - 长延迟保持 < 短延迟保持（带 CI）；
  - 是否**平台后塌**/末期大反弹；
  - 早期损失占比 vs 后期（如 early@1/4、early@1/2 的描述量）——**只描述，不设“必须等于 .60”**；
  - 下降是否大致单调、有无 24 h 样上跳（**不要求有**）；
  - 复习组、低保护组是否按预期排序。
  - 把 Ebbinghaus 原始（Table 3）、Murre & Dros 2015 两条（及可选 Mack/Seitz）画成**参考带**，而不是一条 gold curve；报告我们曲线落在参考带内/外即可，不报“拟合成功”。
- **若要数值对照 Ebbinghaus，必须测 savings**：
  - 在一个 delay 后，先用 cue-only 探测（free recall 代理），再测“再学代价”：达到初始学习同一 criterion 所需的额外 drive 强度/ticks（或重学阶段 NLL 改善、top-k 恢复所需步数）。`savings = 1 − cost_relearn / cost_initial`。
  - 必须与初始学习**同 criterion**、同读出；并报告 free recall 与 savings 两条曲线。**savings 高、free recall 低**是可能且符合文献的（隐性痕迹），不应被当成 bug。
  - 不能拿我们现有 `soft_recall`（饱和在 .99）或 `top-k`（受词表覆盖限制）直接当 savings。
- **若要数值对照 free recall**：不要用 Ebbinghaus savings 点；应另找自由回忆/再认的人类数据（未在本地库）另立协议；本报告不提供未经核验的 free-recall 数字。当前阶段更谨慎的做法是**只做定性形状**。
- **冻结前**：在 `exp22/exp21` 的 PREREG 中写死：“Ebbinghaus 数据不参与 loss/模型选择/参数/ckpt；只用于最终 held-out 描述；不以七点 RMSE 判成功”。用 fresh seeds / test 报告；所有负结果保留。
- **不要做**：七点/五点 RMSE 拟合、affine RMSE 当成功、把 24 h boost 写进模型、把 `decay≈0.143`/`S≈36.4s` 这样的拟合参数当机制参数（exp19 已犯，作废）。

---

## 2. 遗忘来源：Wixted 干扰 vs 被动衰退 vs 主动遗忘

### 2.1 文献怎么说

**Wixted 2004（B，PubMed 摘要；付费未读全文）**

- 传统理论依赖 cue-overload 干扰（A-B, A-C 列表范式）；作者综合心理学、精神药理学与神经科学，认为这类程序可能**主要解释实验室遗忘**。
- 日常遗忘更可能来自另一类干扰：**最近形成、尚未巩固的记忆，容易受到心理活动与记忆形成过程的干扰——即使干扰活动与原学习材料并不相似**。
- 这解释了为什么睡眠、酒精、苯二氮䓬类都改善近期词表记忆，并与海马 LTP 诱导/维持变量一致。
- 边界：2004 年综述/理论，不是新实验；摘要没有说“衰退完全不存在”，而是对比 cue-overload 与未巩固记忆受活动干扰；不能直接说我们的场更新就是“干扰”。
- **Wixted 的具体限度（写报告时必须带上）**：① 这是**综述/理论论点**，不是“不相似新消息必然导致遗忘”的实验定律；摘要未给效应量、时间窗、活动类型边界。② “even if the interfering activity is not similar”说明**相似性不是必要条件**，但不等于“任何新消息/任何强度都会造成同等遗忘”；至少还需要“未巩固/刚形成”这个条件（以及活动强度/资源竞争等，摘要未展开）。③ 它并没有否定实验室 cue-overload 干扰，也没有否定被动衰退；只是说日常遗忘的主要来源可能不是 cue-overload。④ 睡眠/酒精/苯二氮䓬改善近期词表记忆是**间接/汇聚证据**，不能直接读成“睡眠就是巩固”“冥想 idle 就是休息”。⑤ 它讲人类/动物记忆与海马 LTP，不是 LLM/场；把“不相似 filler 干扰”落成我们的操纵是**可检验的推断**，不是论文已证。

**Davis & Zhong 2017（B/C，摘要级；PMC 可读但无 PDF，未读全文）**

- 主动遗忘机制包括 neurogenesis-based、interference-based、intrinsic forgetting；intrinsic forgetting 是慢性信号系统（多巴胺→Rac1/Cofilin→肌动蛋白骨架）缓慢降解痕迹。
- 作者提出：**intrinsic forgetting 可能是大脑默认状态，持续促进擦除，并与巩固等稳定化过程竞争**。
- 边界：Neuron Perspective，主要基于果蝇/啮齿类；不能证明 LLM/语义场需要或已实现主动遗忘；不能把多巴胺/Rac1 映射成我们变量。

**提取诱发遗忘 RIF（B）**

- Anderson, Bjork & Bjork 1994（JEP:LMC 20(5):1063–1087，PubMed 7931095）：先学 8 个类别、每类若干成员；反复提取练习其中一半类别的一半成员后，**未练习的同类别成员在延迟回忆中受损**； impairment 在控制 output interference 后仍存在（≥20 min），且**主要出现在高频成员**。作者认为提取过程本身导致遗忘（suppression 解释）。
- Murayama et al. 2014（Psych Bull 140(5):1383–1409，PubMed 25180807）首篇主要 RIF 元分析：结果**大体支持抑制解释**，但也有挑战性证据，且随 RIF 测量方式变化；非抑制解释（强度竞争/blocking）仍不能排除。→ “提取会造成遗忘”较稳健；“一定是抑制”仍有争议。
- **对 SurgeMind 的含义**：review/提取不只是“加保护”，还可能**让竞争项/旧值遗忘**；要测 RIF，而不只是测 target 是否更牢。

**再巩固（B）**

- Nader et al. 2000（Nature 406:722–726，PubMed 10963596）：已巩固的恐惧记忆在提取后回到 labile 状态，需蛋白合成再稳定；提取后即刻注入 anisomycin 造成遗忘，6 h 后注射无效；不提取时注射无效（条件性）。
- Elsey, Van Ast & Kindt 2018（Psych Bull 144(8):797–848，PubMed 29792441）：人类再巩固证据有大量一致观察，但**不一致结果与替代解释存在，不能从当前人类证据在神经生物学层面结论性推断再巩固**；“viable but hotly contested”；有边界条件（预测误差、记忆年龄/强度、提取方式等）。
- **对 SurgeMind 的含义**：review 可能不是单调“巩固”，而是一个**暂时失稳/可更新窗口** + 再稳定；人类证据不宜写成定论。可作为探索性假设（review 后短窗内干扰更强/更易被新值覆盖），不是既有机制。

**未巩固窗口 / 睡眠与离线（A/B）**

- Wixted 2004 的“未巩固”暗示编码后早期最脆弱；Murre & Dros 讨论睡眠对记忆的效应（24 h 上跳、睡眠记忆文献），但明确“不能仅据此说 24 h boost 一定是 sleep per se”。→ 可以测“编码后立即干扰 vs 延迟干扰”，但不要把“睡眠/冥想 idle = 巩固”直接写死。

### 2.2 我们当前实测说明了什么（D）

来自 `exp21_m6_eval/results/tables.md`（CPU 手写场状态信号；n 很小，仅诊断）：

- **相似干扰没有负效应，反而抬慢迹**：
  - v0-128 年龄 4：`similar_other` vs `none`，`ret_s` 0.787 vs 0.507（diff +0.279，95% CI [0.116, 0.438]）；`ret_a` 0.990 vs 0.990（0）；top-k 均 0。
  - v0 年龄 6：`ret_s` −0.039，CI 含 0。
  - sparse-512：age2 `ret_a` +0.001、`ret_s` +0.005；age6 `ret_s` −0.017 [−0.045, −0.000]（很小）；age2 `any_topk` 41.7% vs 25.0%（干扰组反而更高）。
  - 解释：当前场是**加性共激活**，相似项共享 token/slow trace，会互相抬 s；没有对抗性抑制/覆盖；所以“相似干扰”不是遗忘源，反而像复习。
- **旧→新冲突：旧值仍活跃**：
  - v0 `value_change`（n=6）：新 target `a=0.731`、`s=0.699`；旧 old `a=0.712`、`s=0.713`（旧 s 略高于新）；top-k 均 0；clean target `a=0.713`、`s=0.575`。即新值把 s 抬到 .70，但**没有压掉旧值**（旧仍 .71）。
  - sparse `value_change`（n=42）：target `a=0.751`、`s=0.712`、top-k 21.4%；old `a=0.728`、`s=0.711`、top-k **26.5%**（旧值 top-k 反而更高）；clean target `a=0.708`、`s=0.626`、top-k 23.8%。
  - 解释：新学习是“叠加”而不是“覆盖/更新”；旧值没有因为新值到来被抑制，也没有 RIF。**这与人类 old→new 冲突（旧值被压/干扰，旧值 intrusion 可测）不一致。**
- **idle 冥想不是纯被动衰退**：
  - S4 v0 600 tick：med=1 `ret_a` 0.485、`ret_s` −0.164；med=0 `ret_a` 0.276、`ret_s` 0.372（s 方向相反，说明 idle 注入/归一化有伪影）。
  - sparse 600 tick：med=1 `ret_a` 0.907、`ret_s` 0.619；med=0 0.785、0.985。
  - → “idle 静置 + 冥想”把被动衰退和主动重激活混在一起；必须拆成 quiet idle（无 med、无 ext）vs meditative idle（无 ext、med on）。
- **S1 保留曲线**：
  - sparse age1–8：`ret_a` 0.946、0.993、0.932、0.950、1.049（**无梯度**）；`ret_s` 0.943、0.870、0.810、0.763、0.663（下降）；`cue_any_topk` 22.2%、30.6%、22.2%、20.0%、10.4%（含噪声下降）。
  - v0 同伴探针 age1–8：`ret_a` 1.031→1.028（平）；`ret_s` 0.913→0.526（降）。
  - → 手写场的“遗忘”目前主要是 **slow trace s 的衰减**，不是 a 衰减，更不是 swap；top-k 在 v0 大多为 0（词表覆盖）。

### 2.3 要接近人类遗忘，必须补哪些干扰/竞争/提取诱发遗忘（D，可执行）

按 Wixted/Davis/Zhong/RIF，把“遗忘源”拆成至少四类，并分别操纵、分别测量：

| 来源 | 文献依据 | 当前场现状 | 应补的操纵/机制 |
|---|---|---|---|
| **未巩固记忆受后续活动干扰**（不要求相似） | Wixted 2004 | 只测相似干扰；相似反而 +s | 编码后插入**不相似 filler 消息/新主题/新事实**；比较 immediate（编码后立刻，0–1 轮）vs delayed（延迟后）干扰；不相似 filler 应竞争/削弱弱痕迹（低 s/低 a/低 deg），强/已巩固痕迹抗干扰 |
| **心理活动/自发活动干扰** | Wixted 2004；Davis & Zhong 默认态 | idle med 混淆；无 quiet 对照 | 拆 **quiet idle**（无 ext、med=0，仅泄漏/噪声/swap）vs **meditative idle**（med=1）；测两者对目标保留、swap、p_speak 的不同效应；不要把冥想叫“休息/巩固” |
| **注意/资源竞争**（抢注意力/新方向） | Wixted 2004；Clopath 2008/Frey & Morris 1997 共享资源；Benna & Fusi 2016 | 加性、无归一化竞争；新输入只抬新方向 | 新输入抬高后，测 attention 质量是否从旧 cue–partner 转移；将总 activity/归一化或共享“巩固预算”引入：新方向占资源时，旧弱绑定更难维持；高总活动后短窗内对低 s 边提高 swap hazard 或降低保护 |
| **覆盖/更新（A-B→A-C；同 cue 新值）** | 干扰理论（Wixted 2004 引 cue-overload；Anderson 1994 RIF） | 旧值仍和新值一样活跃；没有 delta/anti-Hebbian 覆盖 | 同 cue 强化新 partner 时，对旧 partner 施加竞争性抑制/异突触抑郁或 softmax 竞争；至少让 cue 条件下 new>old（若新值已学），并测 old intrusion 率；不要只靠 bond swap |
| **提取诱发遗忘 RIF** | Anderson et al. 1994；Murayama 2014 | review 只抬 target，不抑制 competitor | cue-only review target partner 后，测同 cue 的 competitor/旧值是否下降；若没有，说明缺抑制；可加侧抑制/anti-Hebbian 或竞争读出，不一定要生物抑制 |
| **默认主动擦除** | Davis & Zhong 2017（默认态与巩固竞争） | 有 baseline swap p0；但也受低 a 显式增强；保护过强 | 保留 baseline swap/erosion 作为“默认”；让复习/巩固只提供**暂时**保护；保护本身缓慢衰减；测 high-protection 条件下新干扰/旧新冲突能否打破保护 |
| **被动衰退/资源衰减** | 不能排除（Murre & Dros 睡眠；Wixted 未否认衰退） | a 泄漏、s 泄漏、swap；但 S1 ret_a 平 | 保留 quiet idle 对照；分别报告 a 衰减、s 衰减、swap 率；不要把三者混成“遗忘” |

**具体到 ROUTE swap/重组机制（推断）**：

- 把“新输入抢注意力/引入新方向/重排绑定”落成可操纵项：
  1. **新消息驱动**时，除抬新 token 外，计算并记录对旧 cue–partner 的 attention 质量/耦合变化；若新输入与旧内容不相似，旧绑定幅度/耦合应下降（竞争），而不只是“旧的不动、新的加上”。
  2. **共享巩固资源**：强新事件/高总活动可以消耗 tag/慢迹写入预算，或对低 s 边短暂提高 swap hazard；这对应 Frey & Morris / Clopath 的“共享蛋白合成/强事件 rescue 的另一面”——强事件既能 rescue 弱 tag，也能竞争资源；我们的实现只需一个可检验的“活动后干扰窗”。
  3. **同 cue 覆盖**：对 old→new 的 value_change/polarity_flip，先给新值强 drive，再测 cue 下 old/new 的竞争；如果旧值不降，就不要宣称“接近人类遗忘/更新”。必要的机制是**竞争性写入/抑制**（如 cue→new 权重上升伴随 cue→old 的异突触抑制，或读出端竞争归一化），而不只是 bond permutation。
- **不要**把“相似干扰无负效应”解释成“人类相似干扰也无负效应”。人类 cue-overload 干扰是稳健现象（Wixted 也承认其在实验室中的存在）；我们的场没有实现它，所以是机制缺口，不是反证。

**验收（建议）**：exp22 至少有一组条件显示“干扰代价”：不相似 filler 或 old→new 冲突 vs quiet idle，在控制初始强度/延迟后，旧/未巩固目标保持显著更低，或 old intrusion/旧值 top-k 显著高于新值；且低 s/弱关联组代价更大。若做不到，负结果 + 诊断（如“加性场无竞争/读出饱和”），不要硬把 idle 衰减叫“干扰遗忘”。

---

## 3. 异质时间尺度与环境统计：8 个 τ 够不够？先验从哪来？

### 3.1 文献支持什么、不支持什么

- **Fusi, Drew & Abbott 2005（B，PubMed 15721245）**：switch-like 突触在“高转变概率易覆盖/低概率难存储”之间两难；多状态级联（不同可塑性水平 + metaplastic transitions）兼顾高存储与长保持，显著优于替代模型；提出**动力学跨越宽时间尺度**的突触，并建议实验检验。**注意：摘要没有出现“幂律”**；不能把“Fusi 2005 证明幂律”写进报告（本地笔记已核）。
- **Roxin & Fusi 2013（A/B，PLOS Comput Biol 9(7):e1003146，PubMed 23935470）**：高可塑性→强但易覆盖，低可塑性→久但弱；把系统分区为不同可塑性区域并把信息从高可塑性区转到低可塑性区，可克服强度–寿命权衡；**寿命提升与区数成正比；初始强度可比未分区高若干数量级**。这是**模型结果**（突触网络），不是我们的 128-token 场；但支持“多区/多级 + 快→慢迁移”而非单一慢层。
- **Benna & Fusi 2016（B，Nat Neurosci 19(12):1697–1706，PubMed 27694992）**：多时间尺度耦合；先在快变量存，再逐步迁移到慢变量；**快慢交互双向**；容量随突触数近线性增长（对比先前平方根 scaling）；鲁棒；可解释 delayed expression、metaplasticity、spacing effects。支持“快→慢写入 + 多尺度 + 间隔效应”为合理设计方向；但不能推出“加几个 τ 就有线性增益”。
- **Lahiri & Ganguli 2013（C，NeurIPS 2013，摘要级）**：标量有限状态突触容量受限；复杂突触（许多内部状态的分子网络）需用**首达时间**框架刻画状态拓扑—记忆性质关系；抽象未给显式容量–寿命公式/指数（本地笔记已核）。启示：**不是 τ 越多越好，状态拓扑/转移结构决定逃逸时间分布**；可比较单 τ、级联、并行多 τ、带迁移等不同拓扑。
- **Amit & Fusi 1994（C，Neural Computation 6(5):957–982，摘要级）**：有限稳定态突触在持续学习中呈 palimpsest，容量一般低至 log N，除非参数随 N 调整；**低编码水平 + 抑郁/增强平衡**时两态也可达最优存储/保持。启示：稀疏活跃集/编码水平是容量–保持关键；**状态多不一定更好**；“两态可最优”有严格条件，不能简化为“多 τ 无用”或“更多 τ 更好”。
- **Anderson & Schooler 1991（C，Psychol Sci 2(6):396–408，摘要/笔记级；未读全文）**：人类具体记忆的可用性与**频率、近因、暴露模式**可靠相关；NYT、父母言语、电子邮件等环境来源中“某记忆将被需要”的概率也显示类似频率/近因/模式关系；作者论证记忆适应环境统计，并讨论练习函数、保持函数、spacing effect、练习程度与保持。**边界**：1991 年环境样本、相关性/适应性论证非因果、不是神经网络/LLM 实现；不能把其具体分布直接当我们的数据。
- **Wixted & Ebbesen 1991（B，摘要片段）**：在多种材料/任务（词回忆、面孔再认、鸽子延迟匹配）上，遗忘过程被**简单幂函数**最好描述（优于线性、指数、指数-幂、双曲、对数）；对 Ebbinghaus savings 的再分析也呈幂函数。→ 幂律是稳健的**描述性规律**，不是机制；可由异质速率混合/环境统计/平均产生（Murre & Dros 也这么说）。

**结论（推断）**：文献支持“**宽寿命分布 + 快→慢迁移 + 保护与竞争**”这一设计空间；不支持“必须 8 个 τ”“必须 0.2–47 轮”“多 τ 一定优于单 τ/两态”“加 τ 必然类 Ebbinghaus”。**是否需要多 τ 是经验问题**，必须在长程、真实间隔数据上对照回答。

### 3.2 对 slow-l3 的 τ 审计（D）

- exp19 `slow_l3` 初始 τ_messages = [0.75, 1.5, 3.0, 6.0, 12.0, 24.0, 48.0, 96.0]（τ_turns 除 2）；CPU proxy 训练后学到的 **τ_turns = [0.411, 0.212, 0.448, 0.838, 4.718, 12.661, 24.187, 47.111]**（`exp19_slow_l3/REPORT.md` §6）。即：
  - 8 个名义通道里 **3 个塌到 <0.5 轮**（0.411、0.212、0.448），真正有效的约 6 个；
  - 跨度 0.21–47 轮 ≈ **2.37 个数量级**；最快的三个分辨力有限；
  - “47 轮”对 0–8 轮探针几乎不衰减（e^{-8/47}=0.84），最慢通道在该探针上几乎无信息。
- exp19 CPU proxy（age 0–8）：slow_l3 0.958–0.965、multi_fixed 0.958–0.966、single_tau 0.952–0.963、last_turn 0.018–0.028、shuffled/chance ~0.024–0.028。**多 τ 与单 τ 几乎持平**，作者自己也写“该探针不足以证明多档 τ 的必要性”。
- exp19 的“原生保留”：**没有墙钟时间时，SlowL3 空闲 6 天/31 天 R=1.0（不遗忘）**；`FORGETTING.md` 的曲线是 `ForgettingL3` 公式+gate 的拟合，不能算涌现。`exp15` 的 τ [.666,1.287,2.423,4.698,9.284,17.587] 是读出端 6 档衰减核，不是 slow L3 的 8 通道状态；别混。
- **墙钟缺口**：exp21 的 tick/回合没有真实秒；`FIELD_FREQUENCY_RANGE.md` 已说明 1 tick 没有物理秒含义。没有真实时间映射，就无法说“我们覆盖 20min–31d”。exp9 对话没有时间戳；要用真实 APP 日志/带时间戳数据或明确“轮”的假设（并标注）。

### 3.3 8 τ 够不够/多宽？建议（D）

**结论**：不能仅凭文献回答“几个够”；按当前证据，**8 个名义/约 6 个有效、2.4 个数量级是“可接受的起点”，不足以宣称覆盖人类遗忘**。做法：

1. **先定义时间**：用真实数据估回合间隔/返回间隔。exp9 `exp_full/train` 有 265,805 段/118.3M tokens（`MECHANISM_COMPLETE_V0.md`），但对话无墙钟；可先按“轮”报，同时在真实 APP 日志或带时间戳语料上标定每轮中位秒数（含变异性）。**没有标定前，所有 τ 只写 turns，不写 minutes/days。**
2. **τ 先验来自真实返回时间/共现统计**：
   - 从 exp9 train 统计目标 token/事实的**重现间隔分布**（同一内容/同一事实两次出现间隔的生存函数/分位），以及 exp4/exp9 的共现权重、词频。τ 应覆盖这些分布的主要分位（例如 10%–99%），而不是凭直觉写 .75..96。
   - 现在 exp4 实测：128 token 在 1,204,937 tokens 中 counts 1,212–14,574（约 12×）；**474 条 top-5 共现边**的 cooc 权重 min=45.6、p10=88.7、中位=209.5、p90=611.0、max=3687.9（约 81×，重尾；全 128×128 共现矩阵 16,164 个非零值的 p10/中位/p90 是 6.08/28/132.8，说明 top-5 边取的是强尾；exp5 的 L0–L3 分层也印证）；degree 1.5–15.9；embedding 余弦 p10=.0036、中位 .066、p90 .146（彼此语义相似度低）。→ **初始耐久/保护应按 log 共现 + log 频率的标准化分数分层**（exp5 已经用 `z(log C)` + 频率做了四档，方向正确），并在 exp22 中覆盖弱/中/强配对；不要只选 top-3。
   - 低幅阈值：从 idle `a` 的实测分布定（当前 mean .58、range .20–1.16、a>1.0 约 1.1% tick、半衰 ~45 tick；`FIELD_FREQUENCY_RANGE.md`），例如取 idle 分布的 20–30 分位作为“低幅”参考，但保留软门；不要手拍一个 .5。swap hazard 应校准到：在目标 horizon 内弱边有可观测损失、强边不塌；用 train/dev 统计定，不看 Ebbinghaus。
3. **多 τ 对照**：在同一数据/读出/训练预算下比较 **single-τ、two-timescale、8-τ、8-τ+快→慢迁移（联合训练）**；在**足够长 horizon**（至少 32/64/128 轮，或按真实间隔换算到数天）上评估；若 8-τ 只在 ≤8 轮上测，等于没测。报告有效通道数、τ 分位、半衰期、容量–寿命；若多 τ 无增益，如实说“多 τ 在本数据/预算下不需要”，不要把 8 个 τ 当卖点。
4. **建议范围（待真实返回统计校准）**：6–8 个**不塌缩**的 log-spaced 通道，覆盖 ≥3 个数量级；最慢 τ 至少 ≥ 最长测试 horizon（如 128 轮或真实 2–4 周，视数据）；最快 τ 覆盖“编码后几轮”的短程。若 8 个里 3 个塌到 floor，等于 5–6 个，不如改成 6 个更宽或加正则避免塌缩。**不要为了“像 Ebbinghaus 长尾”把最慢 τ 硬拉到 31 天**；长尾应由真实返回统计/异质耐久产生。
5. **容量/稀疏**：active-set/词表要报告稀疏度、度分布、共现相关性；Fusi 2021（C）说容量取决于复杂度、稀疏性、相关性、检索方式；Amit & Fusi 1994 说低编码+平衡时两态可最优。我们的 128 token 词表高频功能词偏多（exp4 已见），top-k 读出本身也是容量的一部分；不要只报 top-1。

---

## 4. 复习/间隔/再巩固/提取：文献怎么说，我们怎么测

### 4.1 文献要点

- **间隔效应（B，Cepeda et al. 2006，Psych Bull 132(3):354–380，PubMed 16719566）**：839 项评估、317 实验、184 文章；spacing（集中 vs 间隔）、lag（短 vs 长）、expanding ISI；**ISI 与 retention interval 共同影响最终保持；产生最大保持的 ISI 随 retention interval 增加而增加**。→ 不能期望固定最佳间隔；不能只测一个 lag/一个 ISI 就宣称“间隔效应成立/不成立”；应联合操纵。
- **提取练习/测试效应（B）**：
  - Roediger & Karpicke 2006（Psychol Sci 17(3):249–255，PubMed 16507066）：学习散文后，5 min 终测时重复学习优于重复测试；**延迟（2 天/1 周）终测时，重复测试显著优于重复学习**，尽管重复学习提高了学生信心。
  - Karpicke & Roediger 2008（Science 319:966–968，PubMed 18276894）：学会后，重复学习对延迟回忆无影响；**重复测试有大幅正效应**；学生对自己成绩的预测与实际不相关。
  - → “提取”本身是强干预，不是中性探测；但测什么、什么时候测、是否给反馈、延迟多长决定结果。
- **间隔的机制候选（B/C）**：
  - Frey & Morris 1997（Nature 385:533–536，摘要级）：弱 tetanus 通常只 early LTP；若同一神经元另一输入先前强 tetanus，弱刺激可产生蛋白合成依赖的 late LTP；**tag 在 <3 h 内衰减**。→ 短窗 + 共享资源 + 弱事件可被强事件捕获。
  - Clopath et al. 2008（PLoS Comput Biol 4(12):e1000248，摘要级）：tag-trigger-consolidation 模型；共享蛋白合成动力学；已稳定模式抗后续单个突触 LTP/LTD。
  - Benna & Fusi 2016：spacing effects 是其模型可解释性质（B）。
  - 注意：**3 h 是海马切片 LTP 实验的 tag 衰减，不能直接换算成我们的 tick/轮**；exp5 的 W=900 tick 是手定操作化，不是生物时间。
- **再巩固/RIF**：见 §2.1；提取可能“增强 target / 抑制 competitor / 短暂失稳”三种效应并存。

### 4.2 我们当前 review 的做法与证据（D）

- **exp21 的 review 是强 drive 再编码**：`ext=8×12` 重放 cue+partner（编码 `ext=10×12`、探测 `ext=4×12` 的近似），不是 cue-only 检索；且 review 在 age/2 进行，表里 `eff_lag` 为 age/2（review 后仅剩 age/2），与 none 组的 age 不等；总 drive/能量也不同。→ 这不是“间隔提取练习”，是“中途再学一次 + 更短有效延迟”。
- **exp21 结果**：
  - v0 同伴探针：review 的 `ret_s` 增益 +0.129（age2）、+0.175（age4）、+0.169（age6）、+0.110（age8）；`ret_a` 仅 age2 +0.029 [0.003,0.057]，其余 CI 含 0；`any_topk` 全 0（覆盖限制）。
  - sparse：review `ret_s` +0.149、+0.323、+0.191、+0.592；`ret_a` +0.166、+0.089、+0.085、+0.110；`any_topk` age2 .583 vs .250、age4 .167 vs 0、age6 均 .167、age8 均 0（不稳定）。
  - → **状态量 s 上升是稳的；行为 top-k 增益弱/不稳定；a 在 v0 基本不增。**
- **exp5**：spaced_3 recall .811 vs none .774（+0.037），但 `A_no_consol`（无巩固对照）也是 .808 vs .774（+0.033）→ **收益几乎全部由额外 drive/排程解释，不能归因于巩固**；结构层（tier 升级、L0 先失稳、tag 窗口、spaced 升级）支持；review 的 `ext=8` 强于 probe `ext=4`，可能夸大；`W=900` 是按 lag 尺度手定。
- **exp6**：review boost 均值 .177 vs exp4 .232；lag 600: .402 vs .438；1200: .017 vs .047；2400: .112 vs .212；方向对但弱，且受遗忘曲线 1200 反弹污染。
- **exp19**：review/间隔效应来自 FSRS 公式+gate 的模拟（如 R 低时复习 S 增益更大），**不是涌现**；作废为因果证据。
- **结论**：“重复激活抬 s/降 swap/保护”在**状态层面**有初步支持（exp21 ret_s、exp5 结构层）；但“间隔效应/巩固/提取练习”**尚未在行为上成立**，当前协议有 effective-lag、总 drive、无 cue-only、无 RIF、无 massed 匹配等混淆。

### 4.3 应该怎么测（D，可直接写进 exp21/exp22）

**复习类型要分开（至少 3 种）**：

1. **cue-only 提取（retrieval practice）**：只给 cue 短 drive（例如 probe 级 4×? ticks），**不重放 partner**；可设“有反馈/无反馈”两个子条件（有反馈=随后短暂再曝光 partner）；测 testing effect 与 RIF。
2. **restudy / re-encoding**：cue+partner 一起重放（当前 exp21 的 review），但**总 drive 与 massed/spaced 匹配**；用来对照“再编码”本身。
3. **massed vs spaced**：总 review 次数/总 drive 相同，间隔分布不同（背靠背 vs 分布）；测间隔效应，而不是“多一次 drive”。
4. （探索）**reconsolidation 窗口**：review 后 1–2 轮内 vs 更晚施加干扰/新值覆盖，看是否更易被改写；仅探索，人类证据有争议。

**设计要点**：

- **ISI × retention interval**：至少 2 个 ISI（早：如总延迟 25%；晚：如 75%）× 2–3 个保留间隔（如 8/32/128 轮，或真实时间）；预注册；不要固定一个“age/2”。
- **总年龄匹配**：review 组与 no-review 组在**同一最终测试时间**（从编码算总 age 相同）比较；同时报告“距上次复习时间”。不要用 `eff_lag` 更短来解释 gain；若要单独看“距上次复习”，另做匹配。
- **总能量匹配**：restudy/massed/spaced 的累计 ext 强度/ticks 相等；no-review 组可给等量无关 drive 作为“额外能量/唤醒”对照；cue-only 组与 restudy 的差别即提取 vs 再编码。
- **主指标**：free recall/top-k（含 strict/alias/极性）、**savings/再学速度**、状态 a/s/edge、swap 率、RIF（competitor/旧值下降）、旧值 intrusion、置信/幻觉率（有 Qwen 后）。
- **RIF 专项**：每 cue 配 2 个 partner（target 与 competitor）；cue-only review target 后，给 cue 测 competitor 的 top-k/a/s 是否下降；若上升/不变→无 RIF，记录并诊断（可能需要侧抑制/竞争读出）。
- **早期 vs 晚期复习**：在相同 retention 下，review 在 25% vs 75% 处；Cepeda 预测最佳 ISI 随 retention 增；报告交互；不要预设“越晚越好”或“越早越好”。
- **样本量/统计**：≥8–12 seeds/条件、配对比较、bootstrap CI；预注册主指标；test 不调参；保留负结果。

**对“复习公式/增益”的判定**：FSRS 的幂律/稳定性公式已作废；当前 exp21 没有“公式”，只有 ext 强 drive 后 s 上升；这不足以证明“间隔效应”或“巩固”。若将来要设一个复习增益参数，应由 ISI×retention 的预注册实验估计，并做 massed/equal-energy/no-consol 对照；不要写死 +X% S。

---

## 5. swap/重组操作化：哪些有文献支持、哪些只是类比

### 5.1 逐条判定

| 假设/做法 | 文献支持程度 | 判定与说明 |
|---|---|---|
| 低保护/弱关联/未巩固痕迹更易失稳、丢失 | **高（一般原则）**：Fusi 2005 多状态保护；Roxin & Fusi 2013 强弱权衡；Wixted 2004 未巩固易受干扰；Davis & Zhong 默认遗忘与巩固竞争；Amit & Fusi 1994 有限状态覆盖 | 可保留为设计原则；但文献说的是“被覆盖/干扰/擦除”，不是“伙伴互换” |
| “低幅 → 高 swap 概率” | **中/弱（类比）**：没有文献直接说幅度低导致绑定互换；低幅可理解为低激活/低保护/低巩固 | 当前代码显式 `−βa·avg(a)` + 接近几何；**是设计规则，不是涌现**。需单独消融（去掉 βa/接近项）看还剩多少“低幅更易换” |
| 幅度–频率正相关 | **无直接文献支持（本项目路线公理）** | 不是遗忘文献的结论；保留为实现口径，但不要引论文背书；做 ωa=0 对照 |
| “swap/换绑定 = 遗忘” | **类比/操作化，不是生物事实** | bond swap 交换伙伴边、保度/边数守恒；人类遗忘是提取失败/干扰/覆盖/擦除，不是伙伴置换；swap 还会产生错误绑定/intrusion。必须同时测“忘”（原伙伴不出现）与“错”（错伙伴出现） |
| 换身份/换位置 | **不建议** | 破坏 token 语义，产生系统性伪影；若做，只能作为“错配”对照，不能叫遗忘 |
| 伙伴边保护（`assoc_swap_factor`、度保护、`s` 保护） | **方向有依据（强/常共现关联更耐久）**，但**过强会与遗忘/更新矛盾** | exp5 基线伙伴边保留 97.3–99.2%，top-3 边 12/21 L3、8/21 L2、1 L1、0 L0；exp21 旧值仍活跃；→ 强边几乎免疫，不能体现“默认遗忘”和 old→new 覆盖。建议分层（弱/中/强都测），并让干扰/新学习能暂时/竞争性打破保护，而不是全局削弱 |
| 无 swap 对照 | **必须** | exp2 no_swap 不降；exp5 baseline 伙伴边保留 .988；exp6 partner edge .984；exp22 pilot 目标边 100% 保留仍可看到 a 下降。→ 不控制 swap，无法把下降归因于 swap |
| “低幅→换散→更难关联→更低幅”反向正反馈 | **部分（玩具内）**：exp2 低幅更易换手、失去关联后尾段幅度/频率/换手变差；exp5 L0 先失稳；但行为 recall 增益未成立；exp6 训练退化解 | 保留为**假说**；需要因果中介：swap → 目标边丢失 → cue 激活下降 → 后续更低 a/s；测每一步，而不是只报相关 |

### 5.2 当前 exp22 pilot 已经暴露的四件事（D，20:45–20:46 日志）

`experiments/exp22_emergent_forgetting/logs/pilot_out.json`（n=30：2 med × 5 lag × 3 强配对；seed 0）与 `pilot2_out.json`（n=24：2 force_drop × 3 lag × 4 强配对）：

1. **目标强伙伴边几乎不掉**：pilot_out 所有 med/lag 组合 `partner_edge_kept=1.0`（100%）；swaps 从 lag0 的 0 到 lag960 的中位 8（med=False）/4（med=True），全表 0–9；`edge_before` 全部 1.0。pilot2 未 force 的 12 行 edge=1.0。
2. **软回忆饱和，a 在掉**：pilot_out `soft_recall` 中位 .988–.990（即使 partner_before_a 从 .889 掉到 .341/nomed、.591/med）；top-3 命中 0.67–1.0。→ 当前 `soft_recall` 对“遗忘”不敏感（probe 时 cue 把伙伴重新抬到阈值以上，饱和）；真正变化的是 `partner_before_a`/慢迹/边。
3. **读出极度依赖共现边 C**：pilot2 保留边时 top-3 命中 .5–1.0、soft .988；**强制删边**（`force_drop=True`）后 top-3 0/4、soft 从 .282（lag0）→ .017（lag180）→ .012（lag960）。embedding 余弦中位仅 .066，不能靠语义相似补回。→ “swap 掉边”在现实现里≈**几乎完全失去该伙伴**（更接近 link deletion，而非人类 graded forgetting）；且如果强边不换，就不会发生；如果换，可能是断崖式。
4. **强配对选择偏倚**：pilot 只用 `自己→我觉得`、`尝试→你可以`、`情绪→这种` 等 top 强边；exp5 已证明 top-3 伙伴边 12/21 是 L3（最强档），保留率 97–99%。**只测强边 = 测最不容易忘的尾端**，容易得出“swap 无效/不遗忘”或“遗忘只来自 a 衰减”的结论。

→ 对 exp22 的直接含义：先**改配对采样**（弱/中/强、多 cue 平衡、足够的种子），再**改读出指标**（不要用饱和的 `soft_recall` 当主指标；用 top-k 排名、margin、NLL/生成、边保留、再学 savings），并显式测 swap 的因果中介。否则 exp22 会重复 exp5/exp6 的教训：观测到的下降不是 swap 造成，或饱和指标看不到差异。

### 5.3 对 swap 机制的修正建议（D）

1. **保留 bond swap 作为主要操作化**，但加一个“覆盖/擦除”对照通道（如 cue→old 的异突触抑制/权重衰减 vs 纯置换）；比较哪个更像人类（旧值 intrusion 降低、再学 savings 存在、强边可被更新）。
2. **加“干扰后 swap 窗口”**：新消息/高总活动后短窗内，对低 s/低 a 旧边提高 hazard 或降低保护；这比“所有时候都靠低 a”更像 Wixted“未巩固窗口”。与“新输入抢注意力”一起做：记录新输入前后旧 cue–partner 的 attention 质量/耦合。
3. **让强边可被竞争性覆盖**：同 cue 新值强 drive 时，对旧边施加 anti-Hebbian 或读出竞争；检查 old top-k 是否下降、old intrusion 是否出现。若不出现，说明保护/加性过强；再调 `assoc_swap_factor`/保护项，而不是全局降保护。
4. **换伙伴≠删边**：swap 保度、保总边；若要产生“遗忘”，需要目标边的重排确实命中原 cue–partner；否则只改“关联归属”可能太弱。至少报告“target edge involved in swap”的比例；若 <1%，swap 不是主因。
5. **必须的对照**：no-swap、fixed-swap（p 与 a/s 无关）、random-swap（同总率随机选边）、partner-edge-frozen（冻结目标边但保留其他 swap）、no-slow、no-attention、swap-only-low-a vs swap-all。主结论应看“在 no-swap 下遗忘消失/显著减弱”且“swap 率与目标边丢失/recall 下降有中介”；否则只能称“相关”，不能称“swap 导致遗忘”。
6. **不要**把 `swap` 叫“主动遗忘”；它是随机重排/默认侵蚀（default stochastic reconfiguration）。若要做“主动”，需有目标导向的抑制/擦除机制（如 cue 竞争抑制），而不是盲换。

---

## 6. 对当前工作的跑偏清单（逐条）

> 说明：以下“支持/风险/必须补测”是对现有证据的判定；“实测”来自列出的本地文件。**不是要求现在改产品**；是给 root/各实验的对照。

### 6.0 六个核查点（先给结论）

| # | 核查点 | 结论 | 依据 |
|---|---|---|---|
| ① | 把 Ebbinghaus 当 free-recall / 七点拟合 | **错，必须停**。Ebbinghaus/Murre & Dros 都是 savings，不是 free recall；七点是 Ebbinghaus 原始 savings（Table 3），不是 Dros 2015；拟合/选参/affine RMSE 当成功不成立 | Murre & Dros 2015 全文 Table 3/5、Fig 7；exp3 fit_search；exp5 §6；exp19 FORGETTING |
| ② | 只做静置/相似干扰能否代表“人类遗忘” | **不能**。缺不相似活动干扰、注意/资源竞争、覆盖/更新、RIF、提取/再巩固；现手写场相似干扰无负效应、旧值仍活跃；idle 冥想非纯被动 | Wixted 2004；Davis & Zhong 2017；Anderson 1994；Murayama 2014；exp21 S2/S3/S3c/S4 |
| ③ | 多尺度 τ 到底需要多少/多宽 | **无文献定数**；当前 8 名义/约 6 有效、0.21–47 轮≈2.4 数量级；3 个塌到 <0.5 轮；≤8 轮探针无多 τ 优势；必须按真实返回间隔/共现统计定，做 single/multi/transfer 长程对照 | Fusi 2005；Roxin & Fusi 2013；Benna & Fusi 2016；Lahiri & Ganguli 2013；Amit & Fusi 1994；exp19 §6；exp4 统计 |
| ④ | rehearsal 公式/增益是否有依据 | **公式（FSRS）无依据、已废**；review 抬 s 有状态层初步支持（exp21），但行为增益/巩固/间隔效应未成立（effective-lag、总能量、无 cue-only/RIF 混淆；exp5 收益由 no-consol 复现）；文献支持 ISI×retention 与提取练习，不支持任意强重放一律保护 | Cepeda 2006；Roediger & Karpicke 2006；Karpicke & Roediger 2008；Nader 2000；Elsey 2018；exp5/exp6/exp21 |
| ⑤ | “遗忘是默认态”与“复习保护”矛盾吗 | **不矛盾**：默认擦除与巩固竞争（Davis & Zhong）；但保护须暂时、可被干扰/覆盖；当前伙伴边保护过强→强边近乎免疫、旧值不被压，与“默认态/更新”张力大 | Davis & Zhong 2017；exp21 S3c；exp5 伙伴边 .988；exp6 .984；exp22 pilot 100% |
| ⑥ | savings/再学速度是否更好指标 | **是，至少对 Ebbinghaus 对照与“残留痕迹”更合适**：savings 可在 free recall 失败时仍阳性（Murre & Dros）；但 savings 不等于回忆，可能饱和；应同时报 free recall + savings + 状态/边/干扰代价，不能只报一个 | Murre & Dros 2015 全文；savings 定义；本报告 §1.5 |

### 6.1 逐项清单

| 工作项 | 当前状态/证据 | 文献支持 | 过度宣称/伪影风险 | 必须补测/修正 |
|---|---|---|---|---|
| **FSRS / ForgettingL3（v1）** | `HUMAN_FORGETTING_CURVE.md` v2 已作废为因果方案；exp19 `FORGETTING.md` 仍用 Ebbinghaus savings 5 点拟合幂律（decay≈.143、S≈36.4s）+ gate 出保留曲线 | **不支持作为因果机制**；只可作事后诊断 | 把公式拟合当“人类曲线已实现”；拿它做训练/产品/exp21 评测 | 保持作废；`src/forgetting.py` 只读诊断；任何报告不得再引用其拟合结果为机制证据；若保留文件，顶部标注“反例/非因果” |
| **exp22 涌现遗忘（刚起）** | pilot：强边 100% 保留、swaps 0–9、soft recall .988–.99；force-drop 后 top3 0/4、soft .28→.01；a 从 .889 掉到 .34/.59；仅 seed0、3–4 强配对 | “低保护先失稳”仅一般原则；当前 pilot 未显示 swap 导致遗忘 | 把 a 衰减/读出饱和当“涌现遗忘”；只测强边→测不到；soft recall 饱和；无 swap 对照/中介 | 改配对分层（弱/中/强）；horizon 加长（64–256+ 轮或至弱边非平凡丢失）；主指标改 top-k/margin/边保留/再学 savings；加 no-swap/fixed/random/frozen/no-slow；加干扰/old→new；预注册 seeds/CI |
| **slow-l3 原生 τ 无 gate** | CPU proxy 训练后 τ_turns=[.411,.212,.448,.838,4.718,12.661,24.187,47.111]；3 个塌缩；CPU proxy ≤8 轮 slow/multi/single 均 95–96%；原生无墙钟 R=1；`FORGETTING.md` 是公式+gate；最终 slow 训练版尚未落盘（meta 标 untrained placeholder） | 多时间尺度/迁移有理论支持；**没有证据支持 8 个/此宽度/多 τ 必要** | 称“多尺度已实现/覆盖人类遗忘”；把 47 轮当 days；把 exp19 公式曲线当涌现 | 真实返回间隔/共现统计定 τ 先验；长 horizon（32/64/128+ 轮或真实时间）对比 single/multi/transfer；报告有效通道/半衰；无时间戳不写秒/天；slow 训练版落盘后再评 |
| **exp15 D（历史 token 记忆桥）** | 自然 NLL D 3.0844 vs C 3.8820（−.881），但 D_shuf 3.1731（D−D_shuf −.102；C−D_shuf +.779 → **88% 增益与状态内容无关**）；probes D 2/35=D_shuf 2/35（A 26/35）；synth recall .156（exp13 .719）；B128/B512≈C（ΔNLL .036/.038） | 冻结 LM+软前缀可行（Prefix/Prompt Tuning 类）；但**不支持“内容承接”** | 称“弦即上下文/记忆桥”；拿自然 NLL 当记忆证据 | 明确 D 是 query/风格软前缀适配器 + 少量合成检索；不作为遗忘/记忆证据；要内容需改训练目标/数据配比/读出（自然事实检索目标）；M6 中保留 D_shuf 对照 |
| **exp17 fast6+slow6+behavior4** | 闭环/重启/安全/hash/预算通过；slow 未训→gated 0；行为头规则占位；behavior 4 槽零；实际 fast 6 槽；turn3 仅部分“林夏”；n=2 eval 0/2 | 闭环工程可行；行为/慢弦未训，无效果证据 | 称“完整机制/满配 16 槽已生效/内容召回成功”；把 mock/规则当效果 | 等 exp19 训练 slow + exp18 正式行为头/投影；真实 Qwen A/C/D/D_shuf 多题 + CI + 长对话/重启；报告实际 used slots/trained flags；明确 fast 6 槽；修/确认 turn3 “林夏”部分召回原因 |
| **eval-m6 手写场基线** | 仅状态信号；v0 5/120、sparse 67/120、name 0；自然探针 4/40、16/40；top-k 近零；ret_a 平、ret_s 降；review 抬 s；similar 干扰无负效应；old 仍活跃；idle p_speak 高；restart 精确 | 作为协议/对照/负结果有价值；不能当机制/能力证据 | 把状态 s 衰减当“遗忘已实现”；把 top-k 低当机制失败（先看词表）；把相似干扰当 Wixted 干扰 | 保留为 baseline；补 quiet idle vs med；补不相似 filler / RIF / old-new 覆盖；作为 exp22/exp17 的对照；在报告中显式标“状态信号，非 Qwen 召回” |
| **APP 自主 tick / swap** | `tick_seconds=0.2` + adaptive 0.05–1.0s；无消息后台演化；逐 token 事件桶未做；无墙钟语义；string_core 模式 no-op | 持续状态/无消息演化是路线口径；事件驱动是工程方向；**不是人类时间** | 称“已事件驱动/已人类时间/已自然遗忘”；tick 当秒；后台 med 让场一直高活动 | 明确 tick 是内部步；真实时间映射（APP 日志/带时间戳）再报秒/分；区分 quiet vs med idle；benchmark 事件桶；验证后台 swap/amplitude 统计；别把 idle 当“睡眠巩固” |
| **trigger p_speak 基线** | idle_med p_speak 均值 v0 .202 / sparse .113；≥.9 占 4.1%/2.6%；trials any raw 100%；seeded .246/.139（仅约 1.2×）；idle_nomed .010；a_max .951/.856；p_recall 均值 .697/.471；p_speak/p_recall 是 a_max 确定性函数 | 自发/冥想候选率可测是好事；文献（Christoff 2016）只给概念框架，不证明机制 | 称“自发思考/低触发率/自由意志”；把 soft gate Bernoulli 当自发性；把 seeded vs idle 相近忽略 | idle 率目前偏高且 seeded 未拉开；先定目标（每 10 分钟/每小时候选率）与 quiet/med/seeded 对照；报告 CI；等真实生成后再评内容质量/安全/消息抢占/关闭；默认 off |

### 6.2 特别核查：exp21 的“复习/干扰/冲突”数字（D，供引用）

- **复习增益（exp21）**：
  - sparse：`ret_s` +0.149/+0.323/+0.191/+0.592（age2/4/6/8）；`ret_a` +0.166/+0.089/+0.085/+0.110；`any_topk` age2 .583 vs .250、age4 .167 vs 0、age6 均 .167、age8 均 0。
  - v0 同伴探针：`ret_s` +0.129/+0.175/+0.169/+0.110；`ret_a` 仅 age2 +0.029 [0.003,0.057]，其余 CI 含 0；`any_topk` 全 0。
  - review 组 `eff_lag` 比 none 短（age/2），且总 drive 更多 → **不是干净的间隔/提取效应**。
- **相似干扰（exp21）**：v0 age4 `ret_s` +0.279 [0.116,0.438]、`ret_a` 0；v0 age6 `ret_s` −0.039 ns；sparse age6 `ret_s` −0.017 [−0.045,−0.000]，其余多数 CI 含 0 或正值；age2 `any_topk` 41.7% vs 25.0%。→ **无稳健负效应，甚至正向**。
- **旧→新冲突（exp21 S3c）**：v0 value_change target a .731/old a .712、target s .699/old s .713（n=6）；sparse value_change target a .751/old a .728、target s .712/old s .711、target topk 21.4%/old topk 26.5%（n=42）；clean target s .575/.626。→ **旧值仍活跃，未被覆盖**。
- **idle（exp21 S4）**：v0 600 tick med=1 ret_a .485/ret_s −.164 vs med=0 .276/.372；sparse med=1 .907/.619 vs med=0 .785/.985；→ idle med 不是纯被动；s 方向不一致提示伪影。
- **p_speak（exp21 meditation_main）**：见 §6.1 表；`idle_nomed` p_speak=.010、a_max .509/.691；说明 med 注入把场抬高到接近/超过 seeded。

### 6.3 先改什么（按文献与当前负结果的优先级）

当前 exp21/exp22 的负结果不是单一“参数没调好”，而是**测量 + 机制缺口**叠加；按文献，顺序应是：

1. **先修测量/样本**（exp22）：现在只测 top-3 强边、horizon ≤960 tick、目标边 100% 保留、`soft_recall` 饱和 .988–.99；exp21 `ret_a` 平、top-k 近零（覆盖限制）。在这种条件下，“低幅选择未现/swap 太少/无类遗忘”不可解释为机制被证伪。先按初始共现/频率分层（弱/中/强）、拉长 horizon、换 top-k/rank margin/边保留/再学 savings 主指标、多 seed/CI；若弱边在足够长 horizon 下仍不掉，再谈机制。
2. **再补最大缺口：干扰/竞争/覆盖**（exp22 + exp21）：Wixted 的非相似活动干扰、old→new 覆盖、RIF、共享资源竞争；把 idle 拆 quiet vs med。文献上这是“日常遗忘为何发生”的核心，而当前场是加性、相似干扰反而升 s、旧值仍活跃；不补这一块，只调 swap/耐久/τ 不会得到人类式遗忘。
3. **再把“复习”从强重学改成可解释的间隔/提取协议**（exp21）：cue-only 提取 vs restudy、早 vs 晚、massed vs spaced、同龄/等能量、RIF/旧值；文献支持的 ISI×retention 交互和提取练习，不是“任意时刻强重放一律保护”；exp5 的 spaced 收益已被 no-consol 对照解释。
4. **然后才是异质耐久/tag/资格窗/τ 宽度**：exp5 的结构层（L0 先失稳、tier 升级、tag 窗）已有局部支持，不是完全无效；但它被 top-3 强边天花板与“无竞争/无覆盖”掩盖。异质耐久先验（exp4/exp9 共现/频率）应做，但不能替代第 2 步的干扰/竞争；tag/复习窗（Frey & Morris/Clopath/Redondo）值得作为“窗口 × 共享资源”的后续机制，不是当前首要；多 τ 的宽度/数量放到长 horizon 再谈（第 7 条建议）。
5. **最后才谈“类 Ebbinghaus 涌现”与 savings**：只有 no-swap 对照下曲线/行为消失、且 savings/再学指标也支持时，才说“涌现”；Ebbinghaus 原始 savings 只做 held-out 参考带。当前证据不足以宣布任何“类 Ebbinghaus 涌现”。

---

## 7. 具体建议（≤10 条，按优先级；可直接进任务单）

> 每条给：动作 / owner / 验收 / 证据等级。**不改产品代码**；实验改动由对应 owner 执行。

1. **【口径 · 必做】停用 Ebbinghaus 七点拟合作因果/选参；写进所有报告与 PREREG。**
   - owner：root + exp21 + exp22 + slow-l3。
   - 动作：把 `[.582,.442,.358,.337,.278,.254,.211]` 标注为“Ebbinghaus 原始 savings（Murre & Dros Table 3；通常称 1885 经典七点；非 Dros 2015、非 free recall）”；exp5/exp19 的拟合只留作历史/反例；exp22 PREREG 写“Ebbinghaus 不参与 loss/参数/ckpt；只做最终 held-out 描述”。
   - 验收：grep 不再有对七点做 loss/选参/affine RMSE 成功的表述；报告同时给 free recall 与 savings（若测）。
   - 证据：A（Murre & Dros 2015 全文）。

2. **【exp22 · 先修配对与指标】把“强边饱和”改成可观测的分层遗忘。**
   - 动作：配对按初始共现/频率分层（弱/中/强各 ≥1/3）；每层多 cue 平衡；horizon 至少覆盖到弱边出现非平凡丢失（如 64/128/256 轮，按算力定）；主指标从饱和 `soft_recall` 改为 top-k/rank margin、目标边保留、a/s、再学 savings；`soft_recall` 仅作辅助；≥10 seeds，预注册。
   - 验收：弱边/中边在 horizon 末有可测下降（或明确报告“本场无 swap 主导的遗忘 regime”）；不出现“全部 100% 保留仍宣称遗忘”。
   - 证据：D（exp22 pilot；exp5 top-3 强边分布）；C（Fusi 2005/Roxin 2013 异质保护）。
   - 提醒：pilot 已显示强边 100% 保留、soft recall 饱和；不修这两点，exp22 会测不到 swap 效应。

3. **【exp22 · 必做】加 swap 的因果对照与中介。**
   - 动作：no-swap、fixed-swap（与 a/s/deg 无关）、random-swap（同总率）、partner-edge-frozen、no-slow、no-attention；记录每次 swap 是否涉及目标边；估“swap 介导的 recall 下降比例”（或至少 swapped vs unswapped 目标边对比）；报告“低 a 更易 swap”在去掉显式 βa/接近项后是否仍成立。
   - 验收：若 no-swap 下遗忘显著减弱且目标边 swap 率与下降相关，才可写“swap 主导”；否则写“a/s 衰减/读出主导，swap 未达显著”，并给诊断。
   - 证据：D（exp2：no_swap 不降；exp5：伙伴边保留 .988；exp6：.984；exp22 pilot force-drop 效应）。

4. **【exp22 · 必做】加“干扰/竞争/覆盖”条件，不再只做 idle+similar。**
   - 条件：quiet idle（med=0, ext=0）vs meditative idle（med=1）vs 不相似 filler 消息（新主题/新事实）vs 相似 competitor vs old→new value_change/polarity_flip；干扰时点：编码后立即（0–1 轮）vs 延迟后；控制初始强度、总延迟、总能量。
   - 指标：目标 ret_a/ret_s/top-k、old 值 top-k/intrusion、competitor 激活、目标边保留、attention 质量转移、savings；预测：不相似 filler/old→new 应对低 s/弱边有代价，强边抗；若没有，诊断缺竞争/覆盖。
   - 验收：至少一个非相似/冲突条件出现显著干扰代价（或明确负结果+机制诊断）；不要把“similar 干扰无负效应”写成人类结论。
   - 证据：B（Wixted 2004；Anderson 1994；Murayama 2014）；D（exp21 S3/S3c/S4）。

5. **【exp21 · 重做复习协议】cue-only 提取 vs restudy；早 vs 晚；massed vs spaced；同龄/等能量。**
   - 动作：2 ISI（25%/75% 总延迟）× 2–3 retention（8/32/128 轮或真实时间）；条件：no-review、cue-only（probe 级，不 drive partner）、restudy（cue+partner）、massed、spaced；总年龄相同（测试在编码后同一点；另报距上次复习）；总 review drive 相等；no-review 可加等量无关 drive 对照；≥8–12 seeds；预注册。
   - 指标：top-k/生成 recall、savings/再学速度、a/s/edge、RIF（competitor/old 下降）、旧值 intrusion、swap 率；报告 ISI×retention 交互与 CI。
   - 验收：review 增益必须在同龄/等能量/匹配 controls 下仍存在才可称“间隔/复习效应”；否则报告为“额外 drive/再编码效应”；exp21 现有 review 表（eff_lag 更短）不单独作为证据。
   - 证据：B（Cepeda 2006；Roediger & Karpicke 2006；Karpicke & Roediger 2008；Nader 2000/Elsey 2018 边界）；D（exp5/exp6/exp21）。

6. **【exp21 · 验证 RIF/old→new】把“旧值仍活跃”当作机制缺口而非可接受结果。**
   - 动作：同 cue 两 partner（target/competitor）或 old/new；cue-only review target 后测 competitor/old；value_change 后测 old top-k/intrusion 与新值竞争；分强/弱 old、相似/不相似、单/多新竞争；若场仍加性，记录“无 RIF/无覆盖”，在报告中明确不能称人类式干扰。
   - 验收：至少测出 old/competitor 是否下降/被压；若未出现，写出所需机制（侧抑制/anti-Hebbian/竞争读出）与下一轮实验，不硬宣称。
   - 证据：B（Anderson 1994；Murayama 2014；Wixted 2004）；D（exp21 S3c：old a/s≈new）。

7. **【slow-l3 · 用真实统计定 τ/耐久，并做长程对照】**
   - 动作：从 exp9 train + exp4 统计（a）轮间/内容返回间隔分位（b）token 频率/共现权重分位；用它们设 6–8 个不塌缩的 log-spaced τ 先验、耐久分层与低幅参考分位；训练后报告有效 τ/半衰/塌缩通道；在 ≥32/64/128 轮（或真实间隔）上比较 single-τ、two-scale、8-τ、8-τ+快→慢迁移、no-slow；报告 native（无 gate）保留/再学 savings；不写秒/天除非有时间戳标定。
   - 验收：长程表 + 多 τ 是否优于单 τ 的明确结论；若否，如实写“多 τ 在本数据/预算下无增益”，仍可保留为机制候选但不当卖点；低幅/耐久先验来自 train 统计，不是 Ebbinghaus。
   - 证据：B/C（Fusi 2005；Roxin & Fusi 2013；Benna & Fusi 2016；Lahiri & Ganguli 2013；Amit & Fusi 1994；Anderson & Schooler 1991）；D（exp4 统计、exp19 τ、CPU proxy）。

8. **【exp15/exp17/exp21 · 证据分层与对外口径】**
   - 动作：exp15 明确写“D 是 query/风格软前缀适配器 + 少量合成检索，不是内容桥/记忆”；exp17 在 slow/behavior 训练版并跑 A/C/D/D_shuf + 多题/长对话/CI 前，不写“完整机制/满配/已实现”；eval-m6 只写“手写场状态信号基线 + 协议”，不写“遗忘已实现”；M6 正式验收需 Qwen 生成 + D/D_shuf 等条件。
   - 验收：文档中“D 88% 来自 D_shuf”“probes 2/35”“synth .156”“slow untrained/gated 0”“behavior 4 slots zero”“n=2 0/2”等数字与限定语齐备；不再用自然 NLL 当内容/记忆证据。
   - 证据：D（exp15/exp17/exp21 报告）。

9. **【root/APP · idle 与 p_speak 标定】**
   - 动作：把 `quiet idle`（med=0, ext=0）与 `meditative idle`（med=1）做成两个可配/可测条件；先测 idle p_speak 目标率（如每 10 分钟/每小时候选次数）与 seeded 分离度，再定阈值/冷却；当前 v0 idle .202（≥.9 4.1%）、sparse .113（2.6%）、seeded .246/.139 太近，先调 med 增益/阈值或报告“不可分”；把 `p_speak/p_recall` 标为“a_max 的软阈值候选率”，不是自发思考/自由意志；真实生成后补内容质量/重复/安全/消息抢占（100%）/关闭=0；`tick_seconds` 与人类秒脱钩，不用于声称人类遗忘时间。
   - 验收：表：quiet/med/seeded × p_speak 均值/分位/≥.9 比例（CI）；seeded 与 idle 有明确分离或明确负结果；产品 `idle_self_talk=false` 默认 0 次；消息优先测试；无“已实现自发思考”表述。
   - 证据：D（exp21 meditation 表；APP mock）；C（Christoff 2016 仅概念，不证明机制）。

10. **【root · 术语与报告口径】把“遗忘/主动遗忘/涌现/巩固/间隔效应”分级使用。**
    - 动作：建议术语表：`amplitude relaxation`（幅度回落）、`slow-trace decay`（慢迹衰减）、`bond reconfiguration/swap`（绑定重排）、`interference cost`（干扰代价）、`savings`（再学节省）、`spontaneous candidate rate`（候选触发率）；“主动遗忘”仅在实现目标导向擦除/抑制时用；“涌现”仅在 no-swap 对照下曲线/行为消失时用；“间隔效应”仅在 ISI×retention 匹配实验成立时用；“巩固”仅在 tag/迁移/保护有对照证据时用；“人类时间”仅在真实时间戳标定后使用。
    - 验收：新报告按此词表；避免再把类比写成生物事实。
    - 证据：A/B 文献区分 + 本报告 §2–§5。

---

## 8. 局限、未核事项与引用

### 8.1 局限（必须随报告一起读）

- **全文覆盖有限**：只有 Murre & Dros 2015 精读全文；Roxin & Fusi 2013 读了 PLOS 摘要/开头；其余为 PubMed/出版商摘要或库存笔记（C）。付费/未下载的 Wixted 2004、Davis & Zhong 2017、Anderson & Schooler 1991、Fusi 2005、Benna & Fusi 2016、Lahiri & Ganguli 2013、Amit & Fusi 1994、Cepeda 2006 等，不能引用摘要没写的公式/参数/数值。Fusi 2005 的“幂律”在摘要中**没有**（本地笔记已核，勿写）；Lahiri & Ganguli 2013 的“容量–寿命前沿公式”摘要未给（勿编）；Roxin & Fusi 2013 的“寿命∝区数、初始强度高若干数量级”是摘要明确写出的模型结果（B），但不是我们系统的结果。
- **Anderson & Schooler 1991** 仅摘要/笔记级；本报告没有核对其具体分布/公式；其论证是相关性/适应性，不是因果实验；1991 年环境样本与聊天不同。用它支持“先验从真实频率/近因/返回间隔来”是**设计推断**，不是论文说“应这样设 τ”。
- **Wixted 2004** 是综述/理论，不是新实验；“日常遗忘主要来自未巩固记忆受心理活动干扰”是作者论点；不能读成“衰退不存在”。其“干扰物可以不相似”是摘要原文，但不能推出“任何新输入都等价于人类干扰”。
- **Davis & Zhong 2017** 是 Perspective，主要基于果蝇/啮齿类；“intrinsic forgetting 可能是默认态”是假说；不能证明 LLM/场需要主动遗忘，也不能把多巴胺/Rac1 映射为 a/s/swap。
- **再巩固**：Nader 2000 是恐惧条件反射/大鼠；Elsey 2018 明确人类证据有争议、有边界条件；不能把 review 一律写成“再巩固”。
- **RIF**：Anderson 1994 是词表类别实验；Murayama 2014 元分析支持抑制但非抑制解释未排除；不能直接搬到语义场/生成，但“提取会改变竞争项”是可测试的类比。
- **Ebbinghaus 24 h 上跳**：作者措辞“most probably”，Dros 2015 数据不支持 boost；睡眠解释未被该实验证明；不要求复现。
- **exp22 pilot**：seed 0、仅强配对、n=3–4、horizon ≤960 tick；是诊断，不是结论；`pilot2` 的 force-drop 是人为操作，代表“边丢失”的极端，不是自然 swap 分布。
- **exp21**：CPU 手写场、无 Qwen 生成；n 小；词表覆盖限制；`ret_a` 归一化在部分值 >1（正常化/锚点波动）；不要把状态信号当生成召回。
- **没有一篇文献验证“涨落场 + 低幅换手 + L3 + Qwen 前缀”这套架构**；所有映射是设计类比/约束，不是已证机制。任何“文献证明我们路线”的写法都过度。

### 8.2 引用来源（含本地路径）

**A 级（本报告读全文/原文表）**

- Murre, J. M. J., & Dros, J. (2015). *Replication and Analysis of Ebbinghaus' Forgetting Curve.* PLOS ONE 10(7): e0120644. https://doi.org/10.1371/journal.pone.0120644 · 本地 PDF：`D:\SurgeMind\docs\literature\round2_2026-12-18\pdf\02_Murre_Dros_2015_Replication_Ebbinghaus_forgetting_curve.pdf`；笔记：`docs/literature/round2_2026-12-18/notes/02_Murre_Dros_2015_Replication_Ebbinghaus_forgetting_curve.md`。
- Roxin, A., & Fusi, S. (2013). *Efficient Partitioning of Memory Systems and Its Importance for Memory Consolidation.* PLoS Comput Biol 9(7): e1003146. https://doi.org/10.1371/journal.pcbi.1003146 · PubMed: https://pubmed.ncbi.nlm.nih.gov/23935470/ （PLOS 页面摘要/开头；数字以摘要为准）。

**B 级（PubMed/出版商摘要）**

- Wixted, J. T. (2004). *The psychology and neuroscience of forgetting.* Annu Rev Psychol 55:235–269. https://doi.org/10.1146/annurev.psych.55.090902.141555 · https://pubmed.ncbi.nlm.nih.gov/14744216/
- Anderson, M. C., Bjork, R. A., & Bjork, E. L. (1994). *Remembering can cause forgetting: retrieval dynamics in long-term memory.* J Exp Psychol Learn Mem Cogn 20(5):1063–1087. https://doi.org/10.1037/0278-7393.20.5.1063 · https://pubmed.ncbi.nlm.nih.gov/7931095/
- Murayama, K., Miyatsu, T., Buchli, D., & Storm, B. C. (2014). *Forgetting as a consequence of retrieval: a meta-analytic review of retrieval-induced forgetting.* Psychol Bull 140(5):1383–1409. https://doi.org/10.1037/a0037505 · https://pubmed.ncbi.nlm.nih.gov/25180807/
- Roediger, H. L., & Karpicke, J. D. (2006). *Test-enhanced learning: taking memory tests improves long-term retention.* Psychol Sci 17(3):249–255. https://doi.org/10.1111/j.1467-9280.2006.01693.x · https://pubmed.ncbi.nlm.nih.gov/16507066/
- Karpicke, J. D., & Roediger, H. L. (2008). *The critical importance of retrieval for learning.* Science 319(5865):966–968. https://doi.org/10.1126/science.1152408 · https://pubmed.ncbi.nlm.nih.gov/18276894/
- Nader, K., Schafe, G. E., & LeDoux, J. E. (2000). *Fear memories require protein synthesis in the amygdala for reconsolidation after retrieval.* Nature 406:722–726. https://doi.org/10.1038/35021052 · https://pubmed.ncbi.nlm.nih.gov/10963596/
- Elsey, J. W. B., Van Ast, V. A., & Kindt, M. (2018). *Human memory reconsolidation: A guiding framework and critical review of the evidence.* Psychol Bull 144(8):797–848. https://doi.org/10.1037/bul0000152 · https://pubmed.ncbi.nlm.nih.gov/29792441/
- Cepeda, N. J., Pashler, H., Vul, E., Wixted, J. T., & Rohrer, D. (2006). *Distributed practice in verbal recall tasks: A review and quantitative synthesis.* Psychol Bull 132(3):354–380. https://doi.org/10.1037/0033-2909.132.3.354 · https://pubmed.ncbi.nlm.nih.gov/16719566/
- Fusi, S., Drew, P. J., & Abbott, L. F. (2005). *Cascade models of synaptically stored memories.* Neuron 45(4):599–611. https://doi.org/10.1016/j.neuron.2005.02.001 · https://pubmed.ncbi.nlm.nih.gov/15721245/
- Benna, M. K., & Fusi, S. (2016). *Computational principles of synaptic memory consolidation.* Nat Neurosci 19(12):1697–1706. https://doi.org/10.1038/nn.4401 · https://pubmed.ncbi.nlm.nih.gov/27694992/
- Wixted, J. T., & Ebbesen, E. B. (1991). *On the form of forgetting.* Psychol Sci 2(6):409–415. https://doi.org/10.1111/j.1467-9280.1991.tb00175.x （摘要片段：power function 最优于 linear/exponential/exponential-power/hyperbolic/logarithmic；Ebbinghaus savings 再分析亦幂函数；本报告未读全文）

**C 级（本地笔记/摘要级；未回原文）**

- Davis, R. L., & Zhong, Y. (2017). *The Biology of Forgetting—A Perspective.* Neuron 95(3):490–503. https://doi.org/10.1016/j.neuron.2017.05.039 · PMC: https://pmc.ncbi.nlm.nih.gov/articles/PMC5657245/ · 本地笔记 `06_Davis_Zhong_2017_Biology_of_Forgetting.md`。
- Anderson, J. R., & Schooler, L. J. (1991). *Reflections of the Environment in Memory.* Psychol Sci 2(6):396–408. https://doi.org/10.1111/j.1467-9280.1991.tb00174.x · 本地笔记 `20_Anderson_Schooler_1991_Reflections_environment_memory.md`；公开 PDF 链接见笔记/检索（本报告未精读全文）。
- Lahiri, S., & Ganguli, S. (2013). *A memory frontier for complex synapses.* NeurIPS 26:1034–1042. https://proceedings.neurips.cc/paper/2013/hash/7f24d240521d99071c93af3917215ef7-Abstract.html · 本地笔记 `08_Lahiri_Ganguli_2013_Memory_frontier_complex_synapses.md`。
- Amit, D. J., & Fusi, S. (1994). *Learning in Neural Networks with Material Synapses.* Neural Computation 6(5):957–982. https://doi.org/10.1162/neco.1994.6.5.957 · 本地笔记 `21_Amit_Fusi_1994_Material_synapses.md`。
- Frey, U., & Morris, R. G. M. (1997). *Synaptic tagging and long-term potentiation.* Nature 385:533–536. https://doi.org/10.1038/385533a0 · https://pubmed.ncbi.nlm.nih.gov/9020359/ · 本地笔记 `17_Frey_Morris_1997_Synaptic_tagging_LTP.md`。
- Clopath, C., Ziegler, L., Vasilaki, E., Büsing, L., & Gerstner, W. (2008). *Tag-Trigger-Consolidation: A Model of Early and Late Long-Term-Potentiation and Depression.* PLoS Comput Biol 4(12):e1000248. https://doi.org/10.1371/journal.pcbi.1000248 · 本地笔记 `03_Clopath_2008_Tag_Trigger_Consolidation.md`。
- Fusi, S. (2021). *Memory capacity of neural network models.* arXiv:2108.07839. https://arxiv.org/abs/2108.07839 · 本地笔记 `07_Fusi_2021_Memory_capacity_neural_network_models.md`。
- Christoff, K., et al. (2016). *Mind-wandering as spontaneous thought: a dynamic framework.* Nat Rev Neurosci 17:718–731. 本地笔记 `22_Christoff_2016_Mind_wandering_spontaneous_thought.md`（仅概念，不证明机制）。

**本项目实测/设计文件（D）**

- `docs/design/ROUTE_2026-12-18_FLUCTUATION_FIELD.md`（§3.5–3.7、§8）
- `docs/design/HUMAN_FORGETTING_CURVE.md`（v2 纠偏版）
- `docs/design/EVAL_FORGETTING_RECALL_MEDITATION_PLAN.md`（M6 A）
- `docs/design/MECHANISM_COMPLETE_V0.md`
- `docs/design/FIELD_FREQUENCY_RANGE.md`、`docs/design/APP_IDLE_EVOLUTION.md`
- `docs/design/CURRENT.md`（20:42–20:44 口径）
- `experiments/exp22_emergent_forgetting/logs/pilot_out.json`、`pilot2_out.json`、`tools/pilot.py`、`tools/pilot2.py`（20:45–20:46）
- `experiments/exp21_m6_eval/REPORT.md`、`results/tables.md`、`results/forgetting_state/*`、`results/meditation/*`
- `experiments/exp5_consolidation_field/REPORT.md`（§1、§6、§8）
- `experiments/exp6_neural_field/REPORT.md`（§1、§4.2）
- `experiments/exp15_context_string_v2/REPORT.md`（§0）
- `experiments/exp17_complete_mechanism/REPORT.md`（§2、§8）
- `experiments/exp19_slow_l3/REPORT.md`、`FORGETTING.md`、`checkpoints/slow_l3_meta.json`
- `experiments/exp4_real_tokens/data/real_tokens_v0.json` / `.npz`（counts/cooc 统计为本报告现场算）

---

## 9. 一页“该修正的修正”清单（给 root 直接贴任务板）

- **修正 1（口径）**：Ebbinghaus = savings，不是 free recall；七点 = Ebbinghaus 原始 savings（Table 3；通常称 1885 经典七点；非 Dros 2015）；不再拟合/选参；只在冻结后做 held-out 形状；若要数值，加 savings/再学速度。
- **修正 2（exp22）**：先测弱/中/强配对，不要只测 top-3 强边；horizon 拉长；主指标换 top-k/margin/边保留/savings；`soft_recall` 饱和不作主指标；pilot 目标边 100% 保留、swaps 0–9、force-drop 才掉 recall。
- **修正 3（exp22）**：加 no-swap / fixed-swap / random-swap / frozen-edge / no-slow / no-attention；记录目标边 swap 参与；做因果中介；否则“低幅→swap→遗忘”无法归因。
- **修正 4（干扰）**：把 Wixted 干扰落成“不相似 filler / 新活动抢注意力 / 共享资源竞争 / old→new 覆盖 / RIF”；把 idle 拆 quiet vs med；当前 similar 干扰无负效应、old 值仍活跃是机制缺口，不是人类遗忘证据。
- **修正 5（复习）**：review 是强重学不是 cue-only 提取；重做 ISI×retention（早/晚）、massed/spaced、等总能量、同龄匹配；加 RIF/old intrusion；否则不叫间隔效应/巩固。
- **修正 6（slow-l3）**：τ 从真实返回间隔/共现/频率统计定先验；先解决 3/8 塌缩；长程对照 single vs multi vs transfer；无时间戳不写秒/天；多 τ 价值未证。
- **修正 7（证据口径）**：exp15 D 是风格/query 适配器（88% 增益 D_shuf 也能拿；probes 2/35；synth .156），不是记忆桥；exp17 待 slow/behavior 训练与真实评测，不写满配/完整；eval-m6 只是手写场状态基线；APP idle/p_speak 只是候选触发基线（idle .202/.113 偏高，seeded 未拉开），不是自发思考/人类时间。
- **修正 8（术语）**：幅度回落 / 慢迹衰减 / 绑定重排 / 干扰代价 / 再学节省 / 候选触发率分开写；“主动遗忘/涌现/巩固/间隔效应/人类时间”只在对应证据成立时用。
