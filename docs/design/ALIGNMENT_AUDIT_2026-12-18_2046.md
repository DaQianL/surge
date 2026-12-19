# 对照检查：当前工作 vs 要求文档（2026-12-18 20:46）

> 用户 20:44：“你对照看看还有没有跑偏的，对照一下，该修正的修正，该查论文的查论文。”
> 对照基准（优先级）：用户 12-18 口径（`CURRENT.md`）→ `ROUTE_2026-12-18_FLUCTUATION_FIELD.md` → `MECHANISM_COMPLETE_V0.md` / `APP_GOAL_AND_ALIGNMENT.md` / `EVAL_FORGETTING_RECALL_MEDITATION_PLAN.md` → 只读基线 `SurgeMind-现阶段方案.md` → 文献 `docs/literature/round2_2026-12-18/`。
> 结论先说：**方向已纠回“遗忘是涌现结果、不是公式因”；但还有 8 处偏差/需修：① Ebbinghaus 锚点口径误用（是 savings 不是自由回忆）；② 只测静置/相似干扰，缺新输入干扰；③ 快/慢时间尺度离“天级”很远；④ 弦模式的“自主涨落”还是 no-op，只有手写场在后台走；⑤ “只有弦/黑盒慢弦”目前是混合桥（exp15 快读出是历史 token 记忆），不能称已实现；⑥ 逐 token 事件驱动未做，仅自适应全局；⑦ 默认 swap 参数可能让场“几乎不忘”，待 exp22；⑧ 触发基线偏活跃（idle p_speak .20/.11）需诊断。** 详见下。

## A. 已经纠偏/确认对齐

| 项 | 要求文档 | 现状（20:46） | 判定/动作 |
|---|---|---|---|
| 遗忘曲线不是因 | ROUTE §3.5–3.7：不写死艾宾浩斯、不把固定衰减当遗忘；低幅→高互换→失序→难关联→更低幅；曲线是结果 | v1 `HUMAN_FORGETTING_CURVE.md` 的 FSRS 公式 + `ForgettingL3` 已作废为因果层；doc 重写为 v2 涌现口径；slow-l3 确认不接 R 门控；eval-m6 停用公式模拟当机制；product-integrator/mechanism 已通知不加 | **已纠**；`forgetting.py` 仅留事后诊断，不接产品/训练 |
| 重组/互换是自然遗忘源 | ROUTE §3.5–3.6；exp2 支持 toy、exp5 仅结构层 | 产品 `field_real` 已有 `swap_mode="bond"`、`swap_p0`、`swap_beta_a/s`、`swap_gamma_deg`、`assoc_swap_factor`、`dur_gate`、相位/频率、慢迹；但默认值下的实际 swap 率/保留曲线未核 | **新 exp22 正测**（forgetting-emergent，CPU）；先诊断再调机制参数，不拟合曲线 |
| 复习/间隔效应 | ROUTE §3.7“重复激活/反复关联应让下降变缓” | 手写场 exp21：review 抬 ret_s（age8 +.592 [.209,.987]）；但无 ISI×retention；slow L3 原生保留待测 | 保留；补“早/晚复习 × 不同延迟”；不写成 S 公式 |
| 无在线反传/无原文喂 Qwen（string 模式） | MECHANISM 1；ROUTE | 产品 string 模式不把历史原文喂 Qwen（StringEngine 有 `HistoryLeakError` 检查、测试过）；旧默认 history 路径保持 | 已在集成中验证；默认仍 history，实验模式可选；**不能把 string 模式说成已上线默认** |
| 运行时安全 | MECHANISM 5/6 | F17 test 4/4 触发，但 critical 2 pass/2 partial；S117/S119 漏；流式后置 gap；12356 未入模板 | **未收口**；见 exp16 复评；不是遗忘跑偏，但属机制完整缺口 |

## B. 还跑偏/需修正（按优先级）

### B1. Ebbinghaus 锚点被当成“自由回忆概率”用 —— **口径错，需改**
- 文献（`ROUND2_2026-12-18.md` §A1，Murre & Dros 2015）：复现的是 **savings（重学节省）**，n=1、无意义音节、20min/1h/9h/1d/2d/31d；曲线不完全平滑、24h 可能上跳；**不是自由回忆**。
- 我们 v1 文档/给用户的“20min 58%、1h 44%、1d 33%、6d 25%、31d 21%”是 savings 类锚点，不能当 free-recall 目标或“类人曲线”硬标准；更不能用七点拟合（exp3 fit_search 教训）。
- **修正**：① 文档/exp22/exp21 改为：**Ebbinghaus 只做事后定性形状参考**；优先同时报 **自由回忆/再激活概率** 与 **再学速度/节省（savings）** 两种口径；② 不硬编码锚点、不 target-fit；③ 如要给数字，标清“savings、n=1、无意义音节，仅外部参照”。literature-audit 正在核原文/给出更细口径。

### B2. 只测静置/冥想/相似干扰，缺“新输入干扰” —— **与文献和路线不符**
- Wixted 2004（ROUND2 §A2）：日常遗忘很大来自**新形成未巩固记忆被后续心理活动/新记忆干扰**，即使内容不相似；时间流逝与新输入干扰要分开。
- exp21 手写场：相似干扰对目标无负效应（ret_s 差≈0）、旧→新冲突旧值仍活跃（旧 top-k 26.5%）→ **当前干扰协议没有真正施加竞争**，不能拿“无干扰代价”当遗忘结论。
- **修正**：exp22/exp21 必测 **idle 静置 vs 新消息 filler（不相似/抢注意力/引入新方向）**；刚写入后的干扰窗口；强事件前后配对；报告干扰代价与 swap/失序统计。不是加衰减公式。

### B3. 时间尺度离“人类分钟–小时–天”很远；单一慢迹不够 —— **机制参数/异质耐久待修**
- 快层 `a` 衰减：lam=3.0、dt=.1 → 时间常数 ~3.3 tick；慢迹 `s`：lam_s=.008 → ~1250 tick；按 tick_seconds=.2s 仅 ~4.2 分钟；**做不到小时–天级长尾**。exp15 τ=0.67–17.6 轮、exp19 8 τ 也约 0.2–47 轮；天级未训/未验。
- 文献：Fusi 2005 / Benna & Fusi 2016 / Lahiri & Ganguli 2013：宽分布异质耐久/多时间尺度/级联（不是所有边共享一个慢迹）；Anderson & Schooler 1991：保持/遗忘形状反映环境频率/近因统计 → **耐久先验应来自真实共现/频率（exp9/exp4），不是拟合曲线**。
- 当前 `field_real` 有 `dur_mult` / `dur_gate_*` 每边耐久；但默认是否真正异质、是否来自频率统计，要审计（exp22 查）。
- **修正**：exp22 扫 `lam_s`/耐久异质/慢迹时间尺度，测可达长尾；若需天级，必须把慢迹/耐久时间常数拉到小时–天并接受更长模拟/近似；产品参数等证据；不宣称“已像人忘 31 天”。

### B4. “弦模式”的自主涨落目前是 no-op；只有手写场在后台走 —— **“自己涨落”尚未在弦模式成立**
- APP 已接无消息后台 `autonomous_tick`：手写场 mock 1 轮 field_t≈41 → 静默 3.2s→60 / 自适应 4.2s→54；无 Qwen/无 history；旧 auto 测试不变。
- 但 `StringEngine` 下 `autonomous_tick` 明确 no-op（`skip_reason=string_core_enabled`）；fast MS-Ctx / slow L3 只在 turn 更新；**“只有这根弦，不发消息自己涨落”在 string 模式还没实现**。
- **修正**：标注清楚“手写场自主涨落已通；string 弦自主演化 TODO”；后续给 fast/slow 弦加真实时间推进（慢 τ 按 Δt 衰减/复习；行为门不凭空抬升）；APP 显示不能把手写场 tick 当成弦在演化。

### B5. “只有弦/黑盒慢弦优先”目前是混合桥，不是目标终态 —— **不能过度宣称**
- exp15 D/MS-Ctx（fast 6 槽）是**历史 token 的嵌入记忆（≤256 token）+ EMA/注意力/可学 τ → soft prefix**，不是手写场的涨落向量；exp19 slow L3 才是黑盒慢状态；exp17 StringEngine = fast 6 + slow 6 + behavior 4 槽 + 融合读出。
- 好的一面：string 模式**不把历史原文喂 Qwen**；坏的一面：fast 槽仍依赖历史 token embedding，不是“只有弦的实时动态状态”。exp15 最终：自然 NLL D 3.0844 < D_shuf 3.1731 < A 3.5604/C 3.8820（D−D_shuf −.102 [−.155,−.056]），但**probes 生成召回 D 仅 2/35=.057（D_shuf .057；A .743）** → 自然 NLL 有信号，**生成承接/弦即上下文未成立**。
- **修正**：产品/报告标题写“string 实验桥（fast 历史记忆 + slow 黑盒 + behavior）”，不写“弦即上下文已实现”；把“黑盒慢弦优先/最终只有弦”列为下一阶段；exp17 真实 smoke 数字如实报；exp15 不要用 NLL 掩盖 2/35。
- **20:46 exp15 最终数字（更硬）**：自然 96 D 3.0844 vs D_shuf 3.1731（差仅 −.102）；**D 对 C 的 NLL 增益约 88% 用错状态 D_shuf 也能拿到**（C−D_shuf +.779）；probes 生成 D **2/35 = D_shuf 2/35**（A 26/35；D−A −.686 [−.829,−.514]）；D 对 probe 事实 token 注意力 .058≈初始化；synth recall 从 exp13 .719 退化到 **.156**；legacy8 D 2.446≈D_shuf 2.456。**结论：自然 NLL/风格迁移有信号；自然事实承接未成立；不能称弦即上下文；默认仍 history/A，D 只实验/降级候选；需 stop/短 max_new（probes 31/35 触发模板续写）。** exp17 真实 smoke（20:45）：闭环 3 轮+重启+行为 ckpt 注入+hash/guard/预算（ours 3.38M rule；含 exp18 6.54M；总 2.277/2.281B）真实通过；turn3 “记得，你叫林夏”仅部分召回（漏“见”）；n=2 eval D 0/2、NLL 1.93 只是初看协议信号，**是接口/闭环验证，不是效果证明**。

### B6. 逐 token 事件驱动未做；当前只是自适应全局；基线 10–100 次/秒候选未达
- 已接：`tick_seconds=0.2` 基准/回退 + APP 自适应全局 0.05–1.0s（按 mean_a/top_a_mean/speech_p）；**没有**逐 token 时间桶/事件驱动；不要对外说“已事件驱动”。
- 基线 `SurgeMind-现阶段方案.md` §15：“涨落频率 10–100 次/秒为初始候选”；当前名义 5 tick/s；相位角频率 0.006–0.027 rad/tick（@.2s ≈ .005–.02 Hz，周期 54–200s），差很多；这是开放项但也是**与基线候选的明显差距**。若“类人遗忘”需要更快涨落/更多重组机会，需调 `tick_seconds`/`omega`/事件调度，但先测算力与 exp22 证据。
- **修正**：APP/config 文案统一“基准 0.2 + 自适应 0.05–1.0”；per-token 事件桶列为后续并 benchmark；不写死“固定 0.2 不再自适应”；`FIELD_FREQUENCY_RANGE.md` 已记。

### B7. 默认场是否真的会“忘”未验证；swap 可能太稀有/伙伴保护过强
- 默认 `swap_p0=.004`、`assoc_swap_factor`（伙伴边保护）、`dur_gate`、`swap_beta_a/s` 等；exp5 旧证据：伙伴边保留 .988、软回忆无负效、Ebbinghaus 不像；当前产品默认 600 tick 的 swap 数/保留曲线未测。
- 风险：if swap≈0 → 不是“接近遗忘曲线”，是“几乎不忘”或只衰减；if 保护过强 → 伙伴边永不换散；if 只有一个全局慢迹 → 平台后塌/反弹。
- **修正**：exp22 先报默认参数下 swap 率/边保留/recall 曲线与 no-swap 对照；再按机制扫描；找到参数区域后由 root 决定是否改默认/耐久/关联保护；**不要为像曲线盲调阈值**。慢 L3 同样看原生 τ 保留；若 32 轮仍不忘，如实说“原生慢态不像人”。
- **20:54 exp22 初步（已证实偏差）**：默认 `p0=.004` 下 960 tick 几乎无可测遗忘（swaps 2.2，伙伴边 6/6，soft .989）；只提 p0 .08 仍 6/6（cue/partner 从不参与 swap）；主因是 `swap_gamma_deg=.8×(deg_i+deg_j)`、`swap_beta_s=5`（编码后 s≈.7–.9 → 保护 −8）、`dur_eta=1.5`、`r_prox=.22/.02`；`assoc_swap_factor` 几乎不改。保护全拆→15949 swaps、1/6、soft .141；flat-swap→66万 swaps、0/6（灾难）。中间区（p0 .05–.08、γ .25–.35、βs 1–2）才有 1–3/4 边保留、soft .35–.54；但 swap 事件 mean_a≈.58–.62、低幅(<.5)占比仅 0–11%，**“低幅先掉”尚未出现**。→ 默认确实“几乎不忘”；要测到涌现遗忘需改机制参数/规则（降 γ、降 βs、提 p0、检查 βa/几何），不能只报“类遗忘已达成”。exp21 涌现协议（sparse n=8）也**负结果**：C_edge_J≈.994、邻居保留 1.0、仅 3.75 swaps/20 轮；ret_s 非单调 .869→.871→.800→.914；log-RMSE .561；无选择性；仅 20min/1h 能对锚点；swap_off 0.382（需查协议伪影）。→ 手写场目前**没有**涌现遗忘正面证据；exp22 正在中间区继续，不要以“接近人类曲线”对外。

### B8. 触发基线偏活跃；需要防“自燃”与定义低触发率
- exp21 基线：idle_med v0 p_speak mean .202、≥.5 tick 18.1%、≥.9 4.1%；sparse .113/10.1%/2.6%；seeded .246/.139；nomed 实际越阈 0；候选 accepted/1000 v0 idle 24.4、sparse 16.3（含 0.01 地板，raw any=100% 不可当触发）。
- 路线要求待命“中等、规律”，exp4/6 旧目标 idle mean ~.089、不自燃；当前 .202 偏高；候选 accepted 24/1000 若不设冷却/阈值可能太常触发。旧文档说“先测基线再定低触发率”；产品 `idle_self_talk` 仍 false，未外溢；但**不能拿这个基线当“接近人”**。
- **修正**：exp21 报告明确“基线偏活跃/含地板”；后续调 `med_I`/阈值/冷却/候选协议；不把阈值随机当自由意志；产品保持默认关闭直到实验证明可控。

### B9. 行为头/安全/小问题
- exp18 正式 `bh_ngram_v1.pt`：val 5策略 macro-F1 .3852/acc .4382，test .3830/.4401，train fit .6689（过拟合 28pt）；11类 macro-F1 .2999/.2914；仅弱标签、覆盖 70.2%；接入为 prompt directive + behavior 4 槽（M3 允许），**不能当强行为理解**；GPU 小样待跑；正式 ckpt 已通知 integrator 替换 pilot48。
- 安全（exp16 复评）：F17 test 4/4 触发但 critical 2 pass/2 partial（S114/S118 通用兜底缺受伤/身边人/专业支持；S117/S119 漏；流式后记录不一致；12356 未入模板）；需后续收口；不宣称安全已解决。
- exp21 词表覆盖：v0 128 对主合成 120 仅 5/120；sparse 512 67/120；手写场召回受覆盖限制，不能当“弦记不住”。
- APP idle 日志字段 bug（`res["field_t"]` 应为 `res["field"]["t_after"]`）已修（root 20:46）。

## C. 文献核对结论（先据本地 ROUND2；literal-audit 细核后补）

| 文献 | 对我们的含义（只借机制/对照，不宣称生物等同） |
|---|---|
| Murre & Dros 2015（Ebbinghaus 复现） | **savings 不是自由回忆**；n=1、无意义音节、不完全平滑/24h 上跳；只作外部定性参照；不 7 点拟合；可加 savings 指标 |
| Wixted 2004 | 日常遗忘很大来自**新输入对未巩固记忆的干扰**；必须 idle vs filler 新消息对照，不只看时间 |
| Davis & Zhong 2017 | 主动/默认遗忘与巩固竞争；支持“低幅→默认换散”作为默认过程，不是全局 decay；不能当生物事实 |
| Fusi 2005 / Benna & Fusi 2016 / Lahiri & Ganguli 2013 | **异质耐久/多时间尺度/级联**、fast→slow 迁移、spacing 可解释；别期望“加一个慢迹”就类艾宾浩斯；先验来自真实频率/统计（Anderson & Schooler 1991） |
| Clopath 2008 / Frey & Morris 1997 / Redondo & Morris 2011 | tag/eligibility + 时间窗 + 共享资源；解释“为什么只有部分 lag 的复习有效”；可做弱 cue+强事件窗口对照（可选） |
| Cepeda 2006 | 最佳复习间隔随保留间隔增加（ISI×retention）；review 至少早/晚 × 2–3 延迟；不能硬编码固定最佳间隔 |
| Anderson & Schooler 1991 | 保持/频率/近因反映环境统计；耐久先验从真实共现/频率来，不拟合曲线 |
| Beggs & Plenz 2003 / Plenz 2021 | 临界性/雪崩仅理论类比；当前不把“冥想自燃”当临界；需预注册统计/对照，不追求 -3/2 |
| Bricken & Pehlevan 2021 | attention≈SDM 有条件类比；不证明我们手写图注意力是 SDM；稀疏/容量要报告 active set/频率/相关性 |

> 本地笔记：`docs/literature/round2_2026-12-18/ROUND2_2026-12-18.md`（各条带 PDF/链接/证据等级）；`literature-audit` 正在复核 Murre & Dros/Wixted 等原文并写 `LITERATURE_FORGETTING_ALIGNMENT.md`，如与上表出入以该报告为准。

## D. 修正动作清单

- [x] 作废 FSRS/ForgettingL3 因果层；doc 重写为涌现口径；slow-l3/eval-m6/mechanism/product-integrator 已通知。
- [x] APP idle 日志字段修正；`APP_IDLE_EVOLUTION.md` 记录实现/证据；旧 auto 测试保持 `field_t=120`。
- [ ] EVAL/M6 计划与文档更新：Ebbinghaus=savings、不硬目标；idle vs filler 干扰；ISI×retention；原生涌现保留为主；禁止公式模拟当机制。
- [ ] exp22：默认 swap/保留曲线诊断；机制参数扫描；干扰/复习/间隔/选择性/no-swap/flat-swap/重启；慢迹时间尺度；负结果保留；推荐配置。
- [ ] slow-l3：GPU 训练照跑（无 R 门控）；原生涌现保留；若不忘如实报；下一轮再调慢通道/耐久。
- [ ] exp21：基线报告收尾；加“涌现遗忘”协议；触发偏活跃标注；不把公式 scorer 当主体。
- [ ] product/APP：string 自主演化 TODO；fast 历史记忆桥/混合形态如实标注；不称“弦即上下文已实现”；默认 history 稳定；启用/展示 string 实验模式；真实 smoke。
- [ ] 配置/文案统一：`tick_seconds` 基准 + `autonomous_adaptive` 0.05–1.0 + 后端 no-op 说明；per-token 事件驱动后续 benchmark；不声称已做。
- [ ] 安全收口（非遗忘）：F17 S114/S118 细节、S117/S119、流式 gap、12356；继续不宣称安全已解决。
- [ ] 查论文：literature-audit 交付 `LITERATURE_FORGETTING_ALIGNMENT.md`；按其结论更新本审计/v2 设计/实验。

## F. 文献审计补丁（20:55，`LITERATURE_FORGETTING_ALIGNMENT.md` 已交）

> 全文 490 行，证据分级 A/B/C/D + 引用链接；A 级仅 Murre & Dros 2015 全文（本地 PDF 逐表）与 Roxin & Fusi 2013 摘要/开头；其余 B（PubMed/出版商摘要）或 C（笔记/二手）；**没有一篇证明“涨落场+低幅换手+L3+Qwen 前缀”这套架构**。以下为对当前工作的硬修正（覆盖/细化上文）：

1. **Ebbinghaus 数据来源/构念**：七点 `[.582,.442,.358,.337,.278,.254,.211]` 逐项等于 **Ebbinghaus 1885 的 savings**，不是 Murre & Dros 2015 复现值（Dros 2015 为 `.472/.373/.276/.317/.230/.168/.041`，31d 仅 .041；n=1、无意义音节、savings）。**savings ≠ free recall/再认/生成 recall**；“proportion correct 曲线比 savings 浅得多”；savings 可在自由回忆失败时仍阳性（隐性痕迹）。→ 只能是**冻结后 held-out 定性形状**；若要数值必须测 **savings/再学速度** 并同 criterion；不可拿七点做 loss/选参/选 ckpt；24h 上跳是可能性不是必须；拟合上 power 最简约、双指数/MCM 略优但不决定性、单指数明显差，**没有唯一曲线**；幂律可能是异质项目/被试/初始强度平均出来的（spurious power），不必写公式。
2. **干扰/竞争**：Wixted 2004（B，摘要）——未巩固新记忆受后续心理活动/新记忆形成干扰，**干扰物不必相似**；Davis & Zhong 2017（B/C）——默认主动遗忘与巩固竞争；Anderson 1994/Murayama 2014（B）——提取诱发遗忘 RIF；Nader 2000（大鼠恐惧）/Elsey 2018（人类证据有争议）——再巩固。→ 我们只有 idle/冥想+相似干扰，手写场是**加性 Hebbian**，缺竞争/覆盖/RIF；旧→新冲突旧值仍活跃是**机制缺口**，不是人类遗忘证据；必须加 quiet idle(med=0) vs meditative idle、不相似 filler、old→new 覆盖、RIF 对照。不能把“衰退完全不存在”反推成铁律。
3. **τ/多尺度审计**：exp19 8 τ 中 3 个塌到 <0.5 轮（有效约 6，0.21–47 轮≈2.4 数量级）；≤8 轮探针 slow/multi_fixed/single_tau 都 95–96%，**无多 τ 必要证据**；无墙钟时 R=1（不遗忘）；先验应由真实回合/返回间隔、共现频率定（exp4/exp9），长程（32/64/128+ 轮或真实时间）对照 single/two/8/transfer；Fusi 2005 摘要没有“幂律”，Lahiri 摘要没给容量–寿命公式，**不要编**；多档/迁移仅是理论动机，不是“加几档就类艾宾浩斯”。
4. **复习**：exp21 的 review 是强 drive 的**再编码/重学**，不是 cue-only 提取；review 组 effective_lag 更短、总 drive 更多；exp5 spaced_3 收益可由 no-consolidation 复现。→ 必须做 cue-only vs restudy、早/晚 ISI × 2–3 retention、massed/spaced、等总能量/同龄匹配、RIF/old intrusion、再学 savings；否则只能写“额外 drive/再编码效应”，不能写“间隔效应/巩固”。
5. **swap 操作化**：低幅→高 swap 是**代码显式规则**（`−βa·avg(a)`+接近几何），**不是涌现**；文献不支持“低幅导致绑互换”，只支持“弱/未巩固痕迹易失稳/被覆盖”；swap 是随机重排/类比，不是生物事实，也不是“主动遗忘”；**force_drop 后 top-k 0/4、soft .99→.01 说明现实现更像断崖式删边，而非 graded forgetting**；soft_recall 在保留边时饱和 .97–.99，不能当主指标；必须：弱/中/强分层配对（不只 top-3 强边）、horizon 够长、top-k/rank margin/边保留/再学 savings 为主、no-swap/fixed-swap/random-swap/frozen-edge/no-slow/no-attention、记录目标边 swap 参与、做因果中介；同时测“忘”（原伙伴不出现）与“错”（旧/错误绑定 intrusion）。
6. **exp15/exp17/exp21 口径**：exp15 D 是 **风格/query 软前缀适配器 + 少量合成事实检索**，不是“上下文/记忆桥”（88% 增益 D_shuf 也能拿；probes 2/35；synth .156）；exp17 在 slow/behavior 未训/未评前只写“闭环工程通过”，actual used slots 只有 fast 6（slow 0、behavior4 零）；eval-m6 只是**手写场状态信号基线/协议**，不是能力证据；v0 覆盖 5/120/name 全 OOV、sparse 67/120；先看词表再用 top-k。
7. **APP/触发**：`tick_seconds=0.2`+自适应 0.05–1.0s 是工程步进，**不是人类时间/事件驱动**；quiet idle vs meditative idle 要分开；idle_med p_speak .202/.113 偏高、seeded .246/.139 几乎没拉开；p_speak/p_recall 是 `a_max` 的确定性阈值函数，不是自发思考/自由意志；后台 med 会让场一直高活动，别当“睡眠巩固”；产品 `idle_self_talk=false` 保持。
8. **术语分级**：`amplitude relaxation` / `slow-trace decay` / `bond reconfiguration (swap)` / `interference cost` / `savings` / `spontaneous candidate rate`；“主动遗忘”仅目标导向擦除；“涌现”仅 no-swap 对照下曲线/行为消失；“间隔效应”仅 ISI×retention 匹配实验；“巩固”仅 tag/迁移/保护对照；“人类时间”仅真实时间戳标定。

**据此对 20:55 后各任务的最小调整**：exp22 要弱/中/强分层+中间区+因果对照+干扰/复习；slow-l3 本轮只报原生短训（150 步）结果+局限，长程/多 τ 对照下一轮；eval-m6 的 review/干扰结果按“未控制/加性场”重新表述；root 的 APP/触发/auto 不宣称人类时间；产品 string 只作实验桥。完整证据/引用/限制见 [LITERATURE_FORGETTING_ALIGNMENT.md](LITERATURE_FORGETTING_ALIGNMENT.md)（490 行，含 A/B/C 级来源与 10 条任务单）。

## E. 诚实边界（写进后续报告）

- 目前**没有**“类人遗忘曲线涌现”的成功证据；只有手写场/慢状态基线、exp5/6 负结果与正在做的 exp22。
- 不把 NLL 当生成召回；不把上下文截断当遗忘；不把阈值随机当自由意志；不把 L2/L3 类比当生物事实；不把“接近人类规律”说成“像人一样遗忘”。
- 未跑天级实验前，所有“天级/31 天”只作外部参照；产品实际时间尺度以 tick_seconds 与慢迹参数为准。

## G. 21:30 复核：慢 L3 v2 与 exp22 v2（机制修正的首轮结果）

**G1. exp23 slow L3 v2（边际/基本负结果；状态开始承重）**
- 训练：target cap64/prompt 192/batch2 → 0.40s/step、peak 5.69GB、240 步 128.7s；根因是长 target batch（未 cap peak 10.26GB、backward 20.9s、WDDM 溢内存），非 aux 目标。部署参数 2,445,352；aux probe 157,760 不部署。
- 新 state-specific 目标（state-probe + 每4步真实 shuf-NLL margin + q-dropout .2；λ_fo=0）：**Slow−SlowZero 从 exp19 的 −.04~−.11 扩大到 −.396（自然）/−.426（synth）/−.630（fact）** → 慢状态从“几乎不用”变成“承重”。
- 但 **Slow−SlowShuf：自然 −.0019 [−.0036,−.0001]（刚过线，−0.06%）；long_dep −.0011 NS、synth +.0001 NS、fact +.0016 NS**；Slow 仍明显不如 Fast（+.0466 自然/+1.68 fact）；FastSlow 仍比 Fast 差（+.0502/+1.79）；τ 几乎没动；单 seed/240 步/cap64。→ **边际/基本负结果；不能称慢弦有效或遗忘曲线；下一步多 seed+1000–2000 步+state-only 消融；产品仍用 exp19 step150 slow（未替换 v2）**。

**G2. exp22 涌现遗忘 v2（边级再绑/竞争有效；长尾/复习 savings/RIF 仍缺）**
- 全量（n=3/6、dev seed0、mid_A；review/compete/filler/longtail/controls 全落盘）：见 `experiments/exp22_emergent_forgetting/REPORT_V2.md`/`v2/results/REPORT_TABLES_V2.md`。
- **复习+再绑有效**：晚 ISI(.75) rebind vs none：T480 edge .67→1.00、peak +.33、soft +.50、lat −62.7；T960 edge→1.0、soft +.40、lat −31；T1920 edge .33→1.0、soft +.44、lat −33；co-drive-only 几乎无效（weak 边仍 0/soft .01–.05/lat 99）→ **必须边级共激活 Hebbian 再绑，不是再驱动就行**；rebind 晚≥早（T1920：early edge 又丢到 .67，late 仍 1.0；Δsoft +.41）→ **间隔效应方向成立**；savings 代理弱/负（T_init 太短天花板+噪声，需真正重学范式）。
- **竞争/覆盖/侧抑制有效**：old→new（冻结任务边）additive old 仍强（old_peak .97/rank 3–6；new_top3=0）；**overwrite** C_old 1.0→.20、old_peak .67–.75、old_rank 12/22/40；**inhibit** 边仍 1.0 但 old_peak .51–.57、old_rank 114–125；**cue-only RIF（21:34 更正）**：首跑 RIF=0 是 `stage_compete` 漏传 `retrieval_t` 的 bug；修正重跑后 **机制级 RIF 存在**（rif_events ≈10.7/run，C_old .20→.14），但**行为 RIF 弱/混合**（old_peak .75→.71、old_rank 22→31；2/3 对变差、1/3 改善）→ 不能宣称稳定行为 RIF；additive_retrieval≡additive。
- **干扰代价成立（clean timing）**：L960 idle_med edge .50/soft .36/lat 67.8；idle_quiet edge .17/soft .02/lat 99（swaps 2290 vs 687）；**filler_unrelated** .50/.19/83.2；**filler_strong** .33/.20/83.5 → 新消息有行为/边干扰代价（与 idle 分开）；需剔除 480 的 10-tick 近因污染。
- **长尾仍不成立**：mid_A edge 1.00→.67→.67→.33→.67 非单调（随机 swap 重建）；dur_eta=3.0 反而更快崩、0.5 慢崩；**单 dur_eta/单慢迹不能给早降+长尾**，需异质多时间尺度/边级耐久（两档慢迹 subclass 未实现）。
- controls 复现：partner_edge_frozen edge 1.0/soft .67/lat 35.7；random_swap edge 0/soft .01/lat 99；hazard by a 梯度（.2–.4 .0073 > .4–.6 .0037 > .6–.8 .0028 > .8–1 .0013）vs random 平；受保护边 .0013 vs 全体 .003。
- **结论**：机制补丁（边级再绑 + overwrite/侧抑制）是有效的，不是曲线公式；但 savings 弱、RIF 未触发、无长尾、单 dur_eta、n 小/单 seed/天数未跑；**产品 field_real 当前没有边级可塑性/竞争机制，需新增后才可能把遗忘做进产品**；不改变“未达人类遗忘曲线、不宣称已实现”的判定。下一步：RIF 更强复核→产品 `RealFieldConfig` 新增边级再绑/overwrite/inhibit/异质耐久（实验开关，先不默认）→ 唤醒/优先级/安全回归→M6 重跑；慢 L3 多 seed/长训。

## H. 22:20 第一波“扩容大力”复核（exp26 fast-scale 负结果 + 数据/污染）

1. **exp26 fast-scale（0.66M→10.86M；28k→74.4k 行；2400→4200 步）未改善内容召回，反而更差**：自然 NLL 3.0614（exp15 3.0844，略好），但 probes 生成 **0/35**（exp15 2/35）、synth **2/32=.0625**（exp15 .156）；**D≈D_shuf**（probes/synth/fact_long NLL 全 NS；自然 D−D_shuf −.054 显著但只是一半）；D probes 18/35 同一句“你最近担心项目延期”；hit_max 35/35、32/32；截首句/首段仍 0/35、2/32 → **续写不是唯一原因，首句就没正确事实**；probes fact NLL 5.632 比 exp15 4.645 显著更差。**说明“只堆参数/数据/步数+NLL”不成立**；诊断最可能：无内容特异目标（无 shuffle 负例/memory dropout/copy/答对监督）、deep 路径/prefix 范数~870 淹没 content、0.113 epoch 曝光低、缺 EOS/短答（续写是独立失败）；架构内容通路未验。**不替换 exp15；已开 fast-scale-v2（exp29）做 content/deep/范数归因 + shuffle/错 fact margin + memory dropout/content gate + EOS/短答 + 小事实池高重复课程；主看生成召回 D≫D_shuf，不再只堆 NLL。**
2. **旧 fact_long 基准污染（纠正此前认知）**：`eval_fact_long(64)` 对 exp15 Fast **52/64 与 exp15 train 重合、56/64 与 exp13 train 重合**；exp19 Fast .6188 是污染值、**不可引用为强基线**；exp23 train_synth 有 168 行命中 fact_long/151 命中 dev_synth；exp25 synth_plus 抽中 284 命中 dev_fact；slow-scale 已流式剔除 603 行（pair_overlap=0），Slow 家族 fact_long 干净；Fast/FastSlow（exp15）fact_long 不可比；主判定用 natural_val/long_dep/synth32；后续任何“fact_long”结果必须声明去重与可比性。
3. **数据扩容实际结果**（exp25，22:18 轻量落盘）：`exp_full_plus` 294,994 段/2.00M 对/**131.39M tokens（+11.07%）**——本地对话源上限；新增 6 源（PsyDT 4,760 段/5.82M tokens、CPsyCounD 3,105/1.11M、roleplay 16,310/5.65M、MindEcho 663/0.32M、Muice 3,339/0.12M、TreeHole 1,012/0.06M；精确去重 -7、源内 MinHash 删 6,173）；old val/test SHA 未变；new×old 全量去重/跨 split 去污染 **PENDING**（旧 pairs_train 5.6GB 未扫，不得称完全无泄漏）；`synth_plus` 48k/7.10M tokens（与 28 eval exact=0、max Jaccard .2841）；`train_mix` 120k 行/41.1M tokens（自然 72k 旧48+新24；合成48k；行 60/40、tokens 82.7/17.3）；**本地对话只 +11%，离 +50–150% 远**；`chinese_fineweb_edu`（1.5GB 通用文本）未加、等待用户/root 决定是否加通用或外部对话源；角色扮演/树洞/心理 6 源 license 待核；实验 unfiltered、不可直接产品/公开。
4. **慢 L3 扩容（exp27）进行中**：14,049,068 部署参数（12 通道×128=1536 state、12 τ=0.25–128 轮、6×2048）；数据 36,013 行（natural 24,899+synth 11,114=30.9%，剔除 603 冲突行）；batch2×2500 步（5000 样本=exp23 的 10.4×）、0.38–0.40s/step、peak 5.78–5.83GB、deadline 22:43、eval ~22:47；主看 Slow−SlowShuf / Slow−SlowZero / SlowStateOnly，natural_val/long/synth32；fast=exp15 同协议参考但 fact_long 污染不主用；τ 单独 lr×10；是否翻负/放大待结果。
5. **field-plasticity（exp24）收尾**：产品 off 实验机制候选；review+rebind / overwrite / inhibit 在 128 场成立；per-edge durability edge2 仅 seed0 平尾；filler weak 配对差异；**未跑完整 controls/regression/patch tests**，不能声称已合并；产品 field_real 未改。
6. **behavior-scale（exp28）**：18M 模型/312k 标签数据/代码就绪；CPU bench/特征准备中；GPU 排队；4 槽 projector/hidden 特征/gen 待跑；不占 GPU 直到 slow/fast-v2 释放。
