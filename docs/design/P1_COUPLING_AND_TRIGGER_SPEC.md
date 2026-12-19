# P1 补齐：整弦自主涨落耦合 + 触发概率标定 + slow→涨落影响 + 幅度→召回（2026-12-19 12:25）

> 用户 12:20 发回此前“涨落现在符合预期吗：一部分，整体还没到”的截图并说“就是这部分”。即：**P1 不能只做 fast/slow 各自独立场；要把下列缺口补进机制，否则不算 P1 完善**：
> 1. 「弦模式（fast+slow）的自主 tick 目前仍是 no-op」→ 必须让**整根弦**无消息也能自己转；
> 2. 触发频率没标定（idle_med p_speak≈.20、sparse≈.11；≥.5 tick 18%/10%；seeded 没拉开；不是自发思考/无思考链）→ 必须做**触发概率/候选/链长/冷却/消息-自思竞争**的机制与标定；
> 3. 「没有情绪/驱力慢状态影响涨落」→ slow 黑盒状态必须**真的调节 fast 场的涨落/冥想/注意力/触发**（不是只产 soft tokens 给语气）；
> 4. 「没有验证高幅→高召回概率」→ P2 召回头训练验证（P1 暴露接口与占位诊断，不冒充）；
> 5. 之前“符合的部分”也要在新机制里保持并可测：冥想抬幅度/相关性、安静 idle 比冥想换手快、低幅/弱边先掉/高幅强边后掉、复习拉回、干扰代价、旧→新竞争/侧抑制；目前 fast P1 诊断里干扰边全保留、longtail 早降+平尾未出、冥想仅略缓 → 仍需补调。
> 训练顺序不变：**P1 机制（含本耦合/触发）→ P2 训 2–3 个小 MLP → P3 用 MLP 反调机制 → P4 扩数据/参数/产品**。P1 不训 MLP、不加载 Qwen、不反传。

## 1. 整弦自主 tick（string coupled autonomous tick）

**目标**：无用户消息时，fast 场 + slow 黑盒状态**一起逐 tick 演化**，不调用 Qwen；状态可持久化/重启；不是两个孤立 demo。

**最小实现（P1，CPU 可行）**：
- 新建 `exp30_fast_field_recall/src/string_coupled_p1.py`（fast 侧主实现；可 import `exp31_slow_blackbox/src/slow_blackbox.py` 或按其接口复制最小状态闭环；不改 product）。
- 每 tick：
  1. `slow_state, slow_mod = slow.tick(no_message=True)`：慢状态按多 τ 惯性/衰减/涨落自行漂移（quiet/meditation 模式不同驱动/噪声）；输出 `h_slow` 与 **slow_mod**（软修饰向量）；
  2. `slow_mod → fast field`：调制 fast 的幅度增益/涨落噪声/冥想强度/注意力温度/换手率/触发偏置等（软乘子，范围如 0.5–2.0，可配置；**不注入事实/内容**；无硬阈值）；
  3. `fast.tick(med/no-input)`：幅度 a/慢迹 s/相位/注意力/关联重合/换手/再绑/覆盖/抑制照常演化；输出每节点 a/assoc/attention、场级候选量；
  4. 候选/触发：`p_speak = σ(f(场幅度/注意力/重合/冥想/slow_mod/…))`；**软采样**得到候选（不硬切 `p>T` 一刀切；冷却/不应期可用软概率衰减实现；链长是预算上限，不是硬动力阈值）；
  5. 可选极弱反馈 fast→slow：把场显著度/冥想成功等作为慢状态输入（P1 可只做 slow→fast，反馈列为 PENDING；但至少 slow 驱动 fast 必须做）。
- **自主 tick 验收**：无消息连续 200–1000 tick；fast/slow 状态都在变（非 no-op）；quiet vs meditation 模式可切换、统计不同；状态+RNG 保存/加载重启逐位一致；无 Qwen；GPU 不需要（CPU 可跑；小 GPU 亦可）；有轨迹 JSON/摘要。
- 不允许：用恒定外部噪声伪装全部涨落、用硬阈值/硬中断、把 slow 只当静态前缀、调用 Qwen 生成“假自思”。

## 2. slow→fast 耦合（情绪/驱力慢状态影响涨落）

**slow_mod 至少包含（低维、可解释/可诊断、连续软量）**：
- `gain_a`（场幅度增益/唤醒能量）、`noise_amp`（涨落噪声/探索）、`med_I`（冥想自抬升强度）、`attention_temp`（注意力锐度）、`swap_rate`（换手/重组倾向）、`trigger_bias`（自发开口偏置）等；由 `h_slow`/固定映射或 P2 小头产生；范围软乘子（如 0.5–2.0）或 tanh 偏置；**全软、无硬阈值**。
- 映射语义由 slow 状态维度/黑盒隐状态决定；P1 先用固定随机/可配置映射验证“slow 状态→场可测变化”，P2 随 slow soft-token 头一起学小映射/门控；不写死手写 tone 标签。
- **必须证明**：同一 fast 输入/历史、不同 slow 状态（如高/低 drive/arousal，来自不同历史或不同 slow 注入）→ fast 场幅度/冥想/换手/`p_speak` 分布显著不同（报差值/CI/分布）；同时**内容不受 slow 注入影响**（slow_mod 不含 fact/gold 内容；内容泄漏探针不得恶化）。
- 不许：slow 直接往 fast 召回包塞内容、slow 直接改 fact 标签、把情绪硬编码成硬开关/硬阈值。

## 3. 触发概率/自主思考链标定（无 Qwen 的机制级）

**定义**：
- `p_speak`：从场/慢状态/冥想/重合/记忆显著度算出的自发候选概率（连续 sigmoid，raw）；`effective = σ(gain·logit(raw))` 软锐化（gain 2–4 起），**不硬切、不 clip**；
- **候选事件**：按 `p_speak` 软采样（可带软冷却/不应期：`p_eff = p_speak * refractory(t)`，连续衰减，不是硬闸）；实际“说/想”才在 P2+ 调 Qwen；
- **思考链**：连续候选/内部步的链长、持续 tick、冷却、是否发散/重复/回到安静；P1 先做候选链的模拟与统计（不生成文本）；链长上限/冷却时间属**预算/调度**，不是硬动力阈值。
- **消息 vs 自思竞争**：用户消息到来时，消息 drive 与当前自思候选/冥想状态做**软竞争**（softmax/概率权重）；消息是高概率偏置（例如初始 P(msg wins) 目标 0.85–0.99 左右，按参数/状态可调；**不是 100% 必打断**）；报 `P(消息抢到焦点)`、`P(自思继续)`、`P(延迟响应)`、延迟 tick 分布；空短消息可更低；无消息时无“消息”。
- **标定目标（P1 报告基线，P2/P3 再调）**：
  - quiet idle：`p_speak` 低（mean 明显 < 旧 sparse≈.11 / med≈.20；目标先降到 mean ≤0.05–0.08 量级，具体看实测再定；候选率低、长间隔）；
  - meditation：比 quiet 明显高（mean/p95 更高、换手/幅度更高；候选率高于 quiet；但不能 100% 满屏/自燃）；
  - seeded/强状态/刚被消息扰动后：应高于安静 idle，且与 idle 拉开（旧 seeded .246/.139 没拉开 → 要检验分离）；
  - 候选事件率：报告每 1000 tick 候选数、间隔分布、链长分布；目标：quiet 很少自发、med 可成链但有限（如链长中位数 1–3，不无限），不能每 tick 都触发；
  - 分布：P2 训练后 high-conf（≤.1/≥.9）≥85%、mid[.3,.7]<10%；P1 未训练启发式先报现状/差距，不靠 gain 冒充；raw 校准与 effective 分报；
  - 消息竞争：P(msg wins) 高但 <1（如 0.85–0.99），P(self continues) 非零小概率；延迟/共存可测；**不得用硬 100%**。
- 指标/文件：`results/p1_coupled_trigger.json`、轨迹；报告 quiet/med/seeded/after-message 四类 `p_speak` 分布、high-conf/mid、候选率、链长/间隔/冷却、消息竞争概率、慢调制影响、重启一致。

## 4. 之前“符合的部分”要保持/修好（P1 诊断现存缺口）
- **冥想抬幅度/相关性**：目前 fast P1 med_on vs off 仅略缓（-.738 vs -.764），要调 med_I/phase/重合使冥想对相关 token 有可测抬升；slow 的 meditation 与 fast 的冥想要通过 slow_mod 联通；不靠外部硬驱动。
- **quiet vs med 换手**：安静 idle 换手 > 冥想 idle（旧手写场 2290 vs 687 /960t），新场与 slow 调制要保留/复现（quiet→swap_rate 高、med→swap_rate 低）。
- **低幅/弱边先掉、强边后掉**：hazard by a/s（a .2–.4≈.0073 > .6–.8≈.0028 > .8–1≈.0013 >1≈0）；长尾候选（低幅先掉+高幅留尾；两档慢迹/耐久先验来自真实共现/频率/间隔）；目前 longtail 不成立→P1/P2 调参/机制。
- **复习拉回**=边级共激活再绑（co-drive 无效）；早/晚 ISI；干扰代价（filler 干净 lag≥60–70，去掉近因污染）；旧→新竞争/覆盖/侧抑制/old→new intrusion；同时测“忘”与“错”；RIF 行为弱如实报。
- **触发/召回概率两面**：幅度→召回概率验证据 P2 召回头 MLP；P1 不训头，只暴露 a/assoc/s/age/attn 与占位诊断（明确占位不是 P2 性能）。
- **自主 tick 在整弦（fast+slow）上不再 no-op**；产品默认 `idle_self_talk` 仍关，接产品是 P4 之后。

## 5. P1 交付/验收（在现有 slow P1 完成 + fast P1 诊断基础上增补）
- fast P1 增补：`string_coupled_p1.py`（含 slow_mod 接口、自主 tick、候选 p_speak、消息-自思竞争、冷却/链）、`run_p1_coupled_diagnostics.py`、`results/p1_coupled_trigger.json`、`P1_COUPLING.md`；
- slow P1 增补：暴露 `slow_mod` 输出（gain_a/noise_amp/med_I/attention_temp/swap_rate/trigger_bias）与 quiet/med 自主 tick 接口，供 fast 耦合；补欠账矩阵；P1 不训头；
- 验收：① 无消息 200–1000 tick 整弦演化非 no-op、重启一致；② quiet/med/seeded/after-message p_speak 与候选率分开、seeded>idle、med>quiet（方向+数字）；③ 消息-自思竞争 P(msg wins) 高但 <1、非硬；④ slow_mod 改变 fast 幅度/冥想/换手/trigger 可测且不泄漏内容；⑤ 冥想抬升/quiet>med 换手/低幅先掉/复习拉回/干扰代价/新旧竞争在诊断中可测（当前弱项列明 PENDING）；⑥ 未训 MLP、未加载 Qwen、无硬阈值/clip、不改 product。
- P2 承接：fast 召回头 MLP 2–5M（幅度/关联→校准 p + 相关包）；slow soft-token 头 MLP 6–10M（真实 Qwen 特征、内容对抗/正交/瓶颈、raw gate 校准、soft tokens）；P3 用 MLP 反调机制；P4 扩数据/参数/产品。
