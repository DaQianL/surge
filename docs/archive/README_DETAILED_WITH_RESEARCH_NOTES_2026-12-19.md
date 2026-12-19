# SurgeMind · 涌澜之心

> **一个在本机持续思考、会随对话自己更新的中文对话小搭档。**（v0.4.0 · 2026-12-19 · 自用实验版）
> 底座是冻结的 Qwen3.5-2B；快弦负责“想起什么”，慢弦负责“语气与状态”，两根弦在后台一直涨落，互相影响，也把你说的话、它回的话、它自己冒出的念头都写回去。

---

## 0. 先说核心：为什么它不是普通聊天框

**持续思考 + 随对话自己更新，是这个项目最想证明的事，也是它和普通本地聊天壳最大的区别。**

- **持续思考**：即使你没有发消息，快弦（快涨落场）和慢弦（黑盒慢状态）也每 ~500ms 继续 tick——有静默、有冥想、有振幅/相位/注意/换手/触发；不是“你问一句它才算一次”。
- **随对话自己更新**：你说的每句话、它回的每句话，甚至它自己冒出来的一句独白，都会写回快慢弦；状态跨轮、跨重启保存。
- **闭环**：慢状态通过 6 个软调制量（增益/噪声/冥想/注意/换手/触发）影响快弦；快弦的显著度、触发、换手、能量又反馈回慢弦；快弦当前场状态再去门控“这次想起哪些记忆”；慢状态再通过 FiLM 和 β_eff 调语气；最后它自己的独白也回写弦里。
- **它真会自己开口**：新会话你说第一句话之前保持安静；说过第一句后，弦涨落采样命中就会自言自语/主动发一条；不是定时播报。
- **纯弦上下文**：Qwen 生成时只看到「静态人设 + 快弦门控后的 `【记忆】` 事实块 + 你当前这句话」；**不把最近原文塞进 Qwen**，也不恢复旧的软前缀弦；历史只用于弦状态、召回和语气状态抽取。

> **但请先读完第 7、8 节的实话**：这是一个**机制完整、效果未证明**的自用实验版；底座只有 2B，受 8GB 消费卡、算力、数据和评测条件限制，**没有做更大参数/更大规模实验**；生成质量不稳定；当前前端是旧的 Tkinter 壳（界面重做未完成）；**当前默认不做任何安全限制**；未做人评、未读封存 test；不宣称“像人/有真实情绪/意识/稳定记住”。

---

## 1. 现在能做什么

| 能力 | 当前状态 |
|---|---|
| 中文对话 | 冻结 **Qwen3.5-2B** 本地生成，流式输出；真实模式单 Qwen、不加载第二个 |
| 持续涨落 | 快弦 `FastFieldP1` + 慢弦 `SlowBlackbox` 持久状态，后台每 ~500ms tick；无消息也演化；跨轮/重启保存 |
| 随对话更新 | 用户消息、助手回复、独白都会驱动快慢弦；闭环双向反馈（慢→快 `slow_mod`、快→慢 64 维事件） |
| 快速召回 | F1d 召回头（2.313M）+ 字段/模板从**自己的历史**抽事实（名字/年龄/城市/偏好/计划/话题/关系/宠物…），最多 3 条短事实；无 eval-gold 冲突词表 |
| 场门控召回 | 当前快弦能量/触发/注意 + 慢弦 `slow_mod` 计算软门；决定保留哪几条、`top-k`、是否注入 `【记忆】` |
| 语气调制 | 慢+FiLM v3a：run6 慢状态 → 1 维暖度 `c` + `z` → L12/L16 FiLM 残差；持久慢弦状态还调强度 `β_eff`；默认 `β=.25` |
| 纯弦上下文 | 生成 prompt 只含静态 behavior3 系人设 + 可选 `【记忆】` + 当前句；`raw_history_in_prompt=false` |
| 弦·独白 / 主动开口 | P1 `p_speak` 概率采样→候选；最近一句/主动气泡；可 `both/inner/chat/off`；回写弦；无 Qwen 的 tick 不生成 |
| 新建对话 | 旧会话保存并冻结（不再 tick/独白），新会话清空、快慢弦从零开始；第一句话前保持安静 |
| 托盘 | 关闭窗口→隐藏到托盘（后台弦继续）；双击恢复；右键显示/新建会话/退出 |
| 外观 | 深海极光/双弦主题、极简波浪图标（`icon_wave.*`）、星空/弦仪侧栏；Tkinter 旧壳，**界面重做未完成** |
| 安全限制 | **当前默认全部关闭**（见 §8）；安全代码保留给后来者 |
| 封存 test | 未读；评测只用于研究记录，不参与产品运行 |

**当前默认行为（2026-12-19）**
- 启动：`--humanlike --humanlike-realtime`；桌面快捷方式 `SurgeMind.lnk`。
- 独白：`mode=both, proactive_prob=1.0`（候选命中即主动气泡+独白）；`require_user_message=true`（**用户第一句话前绝不独白/不主动开口**）；之后 `warmup_s=0, min_interval_s=0, max_per_minute=0(不限), trigger_boost=1.5, randomize_seed=true`；P1 自身的不应期/链预算仍自然节拍。
- 安全：`safety.enabled=false`、`humanlike.safety_enabled=false`、`string_core.safety_enabled=false`。

---

## 2. 快速开始（当前树为本机 Windows 实验环境）

> 这是一个**本机开发树**，不是已经整理好的跨平台发行包；路径里有 `D:\SurgeMind`、`D:\models\qwen3.5-2b-official` 等本机路径，开源/换机前需按 §10 调整。

**环境**
- Windows 10/11 64 位；NVIDIA GPU ≥8GB（本机 RTX 4060 Laptop 8GB；真实 Qwen 全卡约 4.7–5GB，前端/其他程序还需余量）。
- Python 3.12 环境：`D:\SurgeMind\.venv\Scripts\python.exe`（torch cu130 / transformers 等，见 `product/surge_chat_v0/requirements.txt`）。
- 模型：把官方 **Qwen3.5-2B** 权重放到 `D:\models\qwen3.5-2b-official`（**不随仓库分发**，遵循 Qwen 模型许可），或改 `product/surge_chat_v0/config/default.json` 的 `model.path`。
- 资源：单 Qwen 实例；不训练/不微调/不 LoRA；运行时无梯度/无 `backward`/无在线反传（参数哈希启动/退出校验）。

**启动**
- 双击桌面 **SurgeMind**（`SurgeMind.lnk` → `pythonw.exe -X utf8 "D:\SurgeMind\app\SurgeChat\main.py" --humanlike --humanlike-realtime`）。
- 或 `app\SurgeChat\start_surgemind.bat`（默认实时纯弦）；旧入口：`start_surgemind_hybrid.bat`（旧混合档）、`start_surgemind_classic.bat`（旧 history+field）、`start_surgemind_string.bat`（旧软前缀弦；**默认新档不用**）。
- 无 GPU/链路测试：`start_surgemind.bat --mock`（回复是 `[mock]` 占位；不是真实生成；FiLM 标 `mock_no_qwen`）。
- 清空当前会话数据后再启动是全新状态：`product\surge_chat_v0\state\<id>\`、`app\SurgeChat\data\`、`app\SurgeChat\logs\` 都已清空；`product\surge_chat_v0\data\` 是运行时词表夹具，不是聊天数据，不要删。

**高频操作**
- 发送：`Enter`；换行：`Shift+Enter`。
- 新会话：界面「＋ 新会话」或托盘右键「新建会话」；旧会话保存并冻结，新会话第一句话前安静。
- 托盘：点 × 隐藏到托盘（弦继续涨落/可能独白）；双击恢复；右键「退出 SurgeMind」才真正结束并保存/校验。
- 调独白频率：改 `product/surge_chat_v0/config/default.json` → `humanlike.realtime.self_talk`，或 CLI 透传（如 `--self-talk-mode inner|chat|both|off`、`--self-talk-min-interval`、`--self-talk-proactive-prob`、`--self-talk-trigger-boost` 等）。
- 当前没有安全限制；若要重新加回，见 §8 与 `docs/design/NO_SAFETY_RESTRICTIONS_2026-12-19.md`。

---

## 3. 原理总览

### 3.1 角色分工（按最初设计）
- **Qwen3.5-2B（冻结）**：只负责“说”——把内容组织成自然中文；不训练、不改权重、不 LoRA。
- **快弦（fast）**：负责“按关联度 + 涨落幅度 + 注意召回内容/词包”；持久快涨落场 + F1d 召回头；只给内容，不碰语气。
- **慢弦（slow）**：黑盒慢状态；负责语气/情绪/驱力/关系慢变量；不手写 tone 标签、不监督训练 tone；通过 `slow_mod` 调快弦、通过 FiLM 调语气强度/方向。
- **注意力的现实选择**：纯软前缀弦（旧 `--string`）在 2B 上内容承接不成立；最终实时档用 **F1d 召回事实块 + 纯弦上下文 + 慢 FiLM** 这条折中但可用的组合；旧软前缀路径保留为旧模式，不默认启用。

### 3.2 一轮对话的闭环（实时纯弦）
```
你的一句话
  │
  ├─→ 快弦场 tick（消息驱动）──→ 快弦显著度/触发/换手 ──┐
  │                                                      ├─→ 快→慢反馈（64 维）→ 慢弦状态更新
  └─→ 慢弦 tick（消息驱动）←──────────────────────────────┘
          │ slow_mod 6 量（每 tick 回写快弦参数）
          ▼
   快弦当前场状态 ──→ 场门控 F1d 召回 ──→ 【记忆】事实块
          │                                      │
          └─→ 慢状态 → run6 → c/z → FiLM（L12/L16）│
                                                 ▼
                      纯弦 prompt = 静态人设 + 【记忆】 + 当前句
                                                 │
                                                 ▼
                                       冻结 Qwen 生成回复
                                                 │
                    回复写回快弦 + 慢弦（on_message assistant）→ 下一轮
```
- **独白/主动开口**：后台每 ~500ms tick（不调 Qwen）→ `p_speak` 概率采样 → 候选 → 冷却/配额/冷启动门控 → `generate_self_talk`（单 Qwen + FiLM，纯弦独白 prompt）→ 文本 `on_message("self")` 回写 → 独白/主动气泡；再随下一轮/下一次 tick 继续演化。
- **新建对话**：旧会话 `engine.close()` 保存（历史、coupled 快慢弦、self_talk、session），旧会话 tick 停止并冻结；新 id、新弦从零开始；第一句前安静。

### 3.3 为什么叫“纯弦上下文”
- 生成 prompt 不含最近几轮原文（`raw_history_in_prompt=false`，`kept_history_turns=0`）；历史只用于：弦状态/反馈、F1d/模板召回、slow 状态 `prepare`（截图/日志逐轮审计过无 raw leak）。
- 代价：最近闲聊里的非事实信息（语气、临时指代、复杂上下文）容易丢；聊远了、复杂 topic 可能忘/答偏；长时间静默后门控也可能暂时压住召回（用户 cue/冥想会恢复）。这是真实折中，不是“已解决”。

---

## 4. 数学与算法

> 以下是**当前实时档实际使用**的模型/规则；研究性变体、失败路线与完整参数表在 `docs/design/` 与 `docs/archive/experiments_2026-12-19/`。记号用简写，完整实现见 `product/surge_chat_v0/surge_string_v2/` 与 `assets/{fast,tone,coupled}/vendor/`。

### 4.1 快弦：FastFieldP1（快涨落场）
**节点与输入**
- 每个对话的节点集合 = 历史里的唯一内容 token 类型 + 当前 cue token 类型（开放词表，每个对话单独建）。节点 $i$ 有冻结 Qwen 输入 embedding $e_i\in\mathbb{R}^{2048}$（运行时用 int8 量化子表，35,759×2048，cos≈0.99995，仅查表，不训练）。
- cue→节点匹配：$m_{ij} = \cos(e_i,e_j) + \text{exact-id boost}$（再叠 age/role 偏置）；外部驱动（消息事件）$ext_i = \text{cue\_strength}\cdot m_i$；历史事件按 recency 权重 $\propto (0.5+0.5\,role)\exp(-age/2)$。
- 节点状态：快振幅 $a_i$、慢迹 $s_i$、相位 $\phi_i,\psi_i$、注意矩阵 $\alpha_{ij}$、关联矩阵 $C_{ij}$、语义相似 $S_{ij}$、输入记忆 $u_j$、随机 OU 项。

**注意与动力学（每 tick，dt=0.1 默认）**
- 关联门：$g_{ij} = \text{assoc\_floor} + (1-\text{assoc\_floor})\,\sigma\big((C_{ij}-\theta_a)/w_a\big)$。
- 注意 logits：$\ell_{ij} = \log g_{ij} + \beta_C C_{ij} + \beta_{sem} S_{ij} + \beta_a u_j$（对角屏蔽），$\alpha_{ij}=\mathrm{softmax}_j(\ell_{ij})$（实现先减 max 再 exp，数值稳定；温度/锐度折进 $\beta$ 与配置）。
- 耦合输入：$c_i = \sum_j \alpha_{ij} a_j$；点火 sigmoid：$H_i=\sigma((a_i-a_{ign})/w_{ign})$；驱动 $drive_i = \kappa c_i\,(g_0+(1-g_0)H_i)$。
- 冥想/相位重叠：$ov_{ij}=\sigma((\cos(\phi_i-\phi_j)-\theta_{med})/w_{med})$；$med_i = I_{med}\sum_j \alpha_{ij} ov_{ij}\cdot(\text{selective})$。
- 快振幅更新：
  $$\Delta a_i = -\lambda(a_i-a_{rest}) + drive_i + med_i + ext_i - \mu\,\max(0,a_i-a_{soft})^2 + extra_i$$
  $$ou_i \leftarrow \rho\,ou_i + \sqrt{1-\rho^2}\,\varepsilon_i,\qquad a_i \leftarrow \max\!\big(0,\; a_i + dt\cdot\Delta a_i + \sqrt{dt}\,\sigma_a\,ou_i\big)\ \text{clip}(6)$$
- 慢迹/相位：
  $$\Delta s_i = -\lambda_s(s_i-s_{rest}) + \eta_{fs}(H_s(a_i)-H_{s0}) - \mu_s\max(0,s_i-s_{soft})^2$$
  $$\phi_i \leftarrow \phi_i + dt(\omega_0+\omega_a a_i) + \sqrt{dt}\sigma_\phi\varepsilon,\qquad \psi_i \leftarrow \psi_i + dt(\nu_0+\nu_a s_i)+\sqrt{dt}\sigma_\psi\varepsilon$$
- 关键默认：$dt=.1,\lambda=3,a_{rest}=.05,\kappa=2.56/.65\approx3.938,g_0=.65,a_{ign}=1.2,w_{ign}=.12,a_{soft}=.9,\mu=12,\sigma_a=.05,\rho=.9,\sigma_\phi=.08,\omega_0=.04,\omega_a=.20,\beta_C=3,\beta_{sem}=1.5,\beta_a=1.5$；产品实时档 `cue_strength=3.0, hist_strength=3.0, hist_ticks=10, med_I=0.6, sigma_a=0.05, swap_p0=0.0, fast_swap_p0=0.35, kappa≈3.938` 等（`config/default.json` → `humanlike.realtime.fast_p1`；部分运行期可调）。
- **联想可塑性**（软规则，非硬阈值）：共驱动对 Hebbian $C_{ij}\leftarrow C_{ij}+\eta\,co\,q$；cue-only 驱动旧伙伴幅度侧抑制；新伙伴覆盖旧边 $C_{ij}\leftarrow C_{ij}(1-\eta\,co)$；异质耐久度/键交换（`bond swap`，`swap_p0`）；全部连续软门，无硬 clip/top-k。

**运行期由慢弦调制的 6 个量（`slow_mod`）**
- `gain_a`：乘 $\kappa$（幅度增益）；`noise_amp`：乘 $\sigma_a$；`med_I`：乘冥想增益；`attention_temp`：乘 $\beta_C/\beta_{sem}/\beta_a$；`swap_rate`：乘 `swap_p0`；`trigger_bias`：加到触发 logit，并按规则增强 cue/history 驱动（见 §4.3）。每 tick `_apply_mods()` 应用，tick 后恢复基线；不是改权重，只是软参数。

### 4.2 慢弦：SlowBlackbox（黑盒慢状态）
- 状态 $h\in\mathbb{R}^{12\times64}$（768 维）；12 个通道的 $\tau$ 从 0.25 到 128 轮对数间隔（可学习的 $\log\tau$，本实现仅 12 个训练参数；其余投影是固定随机缓冲，不计入已训练权重）。
- 输入：消息事件用 64 维轻量文本特征（或未来 2048 维冻结 Qwen 特征经固定投影）；静默/冥想无文本输入，靠内部自驱动。
- 软模式权重（都不是硬 0/1）：
  $$w_{msg}=\sigma(b_{msg}+g_{msg}m+g_{str}(e-0.5)m),\quad p_{med}=\sigma(b_{med}+g_{med} c_{med})$$
  $$w_m=w_{msg}g_{drive},\quad w_q=(1-w_{msg})(1-p_{med})g_{relax},\quad w_{md}=(1-w_{msg})p_{med}g_{medself}$$
  $$\alpha_k=1-e^{-dt/\tau_k},\quad \alpha_{eff,k}=\alpha_k(w_m+w_q+w_{md})$$
- 目标与更新：
  $$drive=\tanh(W_d x),\quad self=\text{med\_self}\cdot\sin(\text{phase})+\text{med\_state}\cdot\tanh(h)$$
  $$target=\frac{w_m\cdot drive+w_{md}\cdot self}{w_m+w_q+w_{md}},\quad phase\leftarrow phase+dt\cdot\omega(\text{quiet\_rate}+(1-\text{quiet\_rate})p_{med})$$
  $$h \leftarrow (1-\alpha_{eff})\,h + \alpha_{eff}\,target + \text{noise}_{quiet/med/event};\quad \|h\|\text{ 由软饱和半径 }3.0\text{ 约束（不是硬 clip）}$$
- 静默/冥想差异：quiet 的 target 基线≈0、相位慢、噪声低；meditation 的自驱动 $\sin$ 项/相位快/噪声高；`med_self_gain=.55, med_state_gain=.25, drive_gain=.92, relax_gain=.70, noise_quiet=.035, noise_meditation=.085, state_l2_radius=3.0` 等。
- **`slow_mod(state)`**：从慢状态摘要/投影得到 6 个软乘子；默认权重体现：冥想/高能量→提高 `gain_a/med_I/attention_temp/trigger_bias`；静默→提高 `noise_amp/swap_rate`；不是手写 tone 标签，不含事实/内容注入；权重见 `slow_blackbox.py` 的 `DEFAULT_MOD_WEIGHTS`。
- 旧研究里还有 $h\to K\times2048$ 软 token 头（固定随机占位，未训练）；实时档**不用**软前缀，采用 slow+FiLM 与 slow_mod。

### 4.3 慢→快 / 快→慢 闭环
- **慢→快**：每个 tick 前 `slow_mod` 作用到快弦参数（上节 6 量）；慢状态也经 `signal` 调 FiLM 强度 `β_eff`。
- **快→慢反馈**（`CoupledStringRuntime._feedback_step`）：每个消息/独白/空闲 tick 后，把快弦事件压成 64 维向量：
  - `[raw, eff, energy, a_top/2, a_mean, attn_peak, swaps_delta/6, phase_coh, med_mean, p_msg, cue_match, role±, swaps_delta/12, a_std, energy/2, 1, top-6 节点 token-id 折叠签名(16..63)]`；
  - 权重 `weight=0.85 × role`（user 1.0 / assistant .85 / self .70 / idle .55），然后作为 `kind="message"` 事件注入 `SlowBlackbox._step`；更新慢状态后刷新 `slow_mod`，下一 tick 再作用回快弦。这是“快弦自己的动静真的改变慢弦”，不是只让慢弦读文本。
- **回写**：用户消息、助手回复、独白文本分别驱动快/慢弦（`on_message` role = user/assistant/self）；`self` 权重 0.70，并计入 `self_msgs_fed`；`assistant`/`self` 的历史记录分别持久化；`history.jsonl` 里独白为 assistant-only (`proactive=true, kind=self_talk, user=""`)，避免污染用户事实。

### 4.4 快速召回：F1d 头 + 场门控 + gold-free 事实
**F1d（冻结召回头，2,313,469 参数）**
- 每个节点输入 12 维旧场特征：`[a, s, match, assoc, attn, recency, age, role, count_log, med_gain, first_pos, match_logit]`，并查冻结 Qwen token embedding（int8 子表）。
- 头部用 cue-mean + 低秩 bilinear（r=32）做内容-查询匹配；训练目标包括 listwise 正例锚、pair margin、覆盖/关联、Brier/中段校准（raw 与 effective 两套都报，不靠 gain 冒充 raw）；输出逐节点 `raw_p`（校准概率）、`effective_gate`（软锐化）、bundle 槽位权重（无硬 top-k）。
- 状态：2.313M 参数；训练数据由合成短事实/长历史/冲突/否定/多事实 + 自然对话场 item 构成（约 3600 items，去泄漏后训练；封存 test 从未读）；训练/评测记录在 `docs/archive/.../exp30_fast_field_recall/`（`P2_REPORT`、`P2_DIRECT`、`F1_REPORT` 等）。
- **运行时不是拿它直接生成文本**：`fast_recall.py` 先由**自己的历史**（当前会话）构建场 item → P1 场特征 + F1d 节点显著度；事实文本来自 **gold-free 规则/模板**（名字/年龄/城市/偏好/计划/话题/关系/宠物等显式陈述），用 F1d 显著度做候选排序；只返回 1–3 条短事实，不拼原始句子/token；无事实/无关问题返回空块；缺资产降级 lexical；不读任何 test/eval gold。
- 取舍：模板+排序对显式表达好；复杂/隐式/跨多轮话题不保证，可能漏/错（见 §7）。

**场门控（实时弦状态决定“这次想不想得起”）**
令快弦当前场特征：`trigger_eff`、$a_{top}$、`attn_peak`、`energy`，慢弦 6 量中取 `gain_a/attention_temp/trigger_bias`：
$$s_{field}=0.35\,trigger_{eff}+0.30\,\min(1,a_{top}/a_{ref})+0.20\,attn_{peak}+0.15\,\min(1,energy/e_{ref})$$
$$slow_{factor}=1+0.5(gain_a-1)+0.5(attention\_temp-1)+0.4\cdot trigger\_bias$$
$$gate=\sigma\!\left(field\_weight\cdot\frac{s_{field}\cdot slow_{factor}-gate\_center}{gate\_temp}\right)$$
每条 fact 分数：
$$score_f=0.6\cdot F1d\_salience_f+0.25\cdot field\_rel_f+0.4\cdot gate\cdot field\_rel_f\cdot \max(0,slow_{factor})$$
- 默认：`top_k=2`，`field_weight=3.0`，`gate_center≈0.42`，`gate_temp≈0.22`，`min_gate≈0.20`，`fact_threshold≈0.12–0.22`（配置为准）；`k_eff=ceil(top_k·gate)`（自适应）；`gate<min_gate` 或分数不足→不注入（`gate_suppressed` / `no_facts`）。
- 结果：同一问题在不同 tick/quiet/meditation/slow_mod 下 `facts/顺序/是否注入` 可以不同；连续 quiet 太久可能压住记忆（实测 quiet 60 tick→block 空；med 40 tick→恢复 2 facts）——这是场门控直接效果，也是“会忘事”的来源之一。
- 返回值：`block`（`【记忆】- …`）、`facts`、`gate{gate,field_signal,slow_factor,selected,dropped,top_k_eff,...}`、`field`、`slow`、`feedback`、`loop`；纯弦 prompt 只用 `block`，不拼 raw history。

### 4.5 慢 + FiLM v3a：语气/关系状态调制
- **慢语气读出（run6）**：`P2SlowNet` 在 extractor prompt（固定 `SYS_HARNESS` + ≤8 轮 history pairs + current，cap 256）上取 Qwen final hidden → `z_cur=h[P-1]`、`z_ctx=mean(h[:P-1])`、light features → run6 慢编码器 → `h_slow∈R^{768}` → 岭回归 `c_slow=w·h_slow+b`（1 维暖度标定）→ 标准化/clamp 得 `z`。
- **FiLM v3a**：L12（bottleneck 64）+ L16（bottleneck 128）两层条件 FiLM，共 **942,464 参数**；条件为 `[z, h_slow]`，输出每层 $\gamma,\delta$；生成时对隐藏态施加残差：
  $$h^{(\ell)}\leftarrow h^{(\ell)}+\beta_{eff}\cdot\big(h^{(\ell)}\odot\gamma^{(\ell)}+\delta^{(\ell)}\big)$$
  仅生成时挂钩（L12/L16），生成完 `end()` 摘掉；不训 Qwen、不改权重、无 CFG、无 c-dropout；Qwen 权重冻结。
- **训练（v3a）**：900 条 cached-train 原回复（c 四分位分层）、slow-c 单目标、原回复 CE + KL 1.5 + style 0.3 + 长度正则；320 步；β 评测取 .25（.5/1 也测过，长度仍接近 base）；`len_hat` 长度预测无效，如实记录。
- **β_eff 小耦合**：持久慢弦状态给标量 `slow_tone_signal`，产品计算
  $$\beta_{eff}=\beta_{base}\cdot\mathrm{clip}(1+slow\_tone\_gain\cdot signal,\;0.75,\;1.25)$$
  `β_base=.25`，`slow_tone_gain=.2`（0=严格还原 v3a 的 .25）；只调残差强度，不改 `c/z` 方向与权重。
- **慢弦两路/三路读出不混用**：run6 的 `c/z` 只喂 FiLM 方向；P1 SlowBlackbox 的持久状态负责 `slow_mod→快弦` 与 `β_eff`；P1 slow **不直接**喂 FiLM c（未训练/OOD），也不宣称“同一个 c/h”。`prepare(history=完整历史)` 与生成 prompt 解耦；独立生成纯弦 prompt 里没有历史原文。

**证据（仅 16 题、双 LLM judge、非人评；PENDING 人评）**
- film_slow−base：暖度 GLM +.25 [−.17,.67] / Doubao +.25 [−.272,.772]（6/7/3）、emo 0/+.188、自然度 +.312/+ .312、内容 +.375/+ .375；长度 +2.7%；套话 .25≤.375；major 1–2/16；guard film_slow fact/digits 1.0、eos .75（3/4 caveat）。
- slow 参与仅**边界信号**：film_slow−zero GLM +.188 [−.010,.385]（3/13/0）、Doubao +.062；film_slow−low +.375/+ .188；high−low GLM +.375 [.072,.678]/Doubao +.125；slow≈high，**不满足严格 CI>0、非稳定净增益**。
- v2（slow≈zero/甚至 content −.375）封存；v3b（c-dropout+CFG w=1.0）更弱（slow≈zero/low<high；仅 high 偏暖/自然）不采纳；更早的软前缀、teacher steering、hard token、slow→α、FiLM v1 等均无 slow 净增量，保留失败记录、不默认启用。详见 `F_V3_REPORT`、`TONE_BAKEOFF_REPORT`、`OPEN_SOURCE_HANDOFF_SLOW`、`docs/archive/`。

### 4.6 独白/主动开口：P1 概率采样 → Qwen 独白
- 快弦/慢弦每 tick 计算显著度 $s$（a_top、attn、med、phase coherence、turnover、event strength、message echo 等）和触发 logit：
  $$\text{logit}=b_0+w_a\frac{a_{top}-a_{mid}}{s_a}+w_{tb}\frac{trigger\_bias}{s_{tb}}+w_{attn}\frac{attn_{peak}-a^{attn}_{mid}}{s_{attn}}+w_{med}\frac{med_{mean}}{s_{med}}+w_{coh}\frac{phase\_coh-c_{mid}}{s_{coh}}+w_{echo}\frac{echo}{s_{echo}}+w_{event}\cdot event+w_{turn}\cdot turnover$$
  $$p_{raw}=\sigma(\text{logit}),\qquad p_{eff}=\sigma(g_{trig\_gain}\cdot \text{logit})$$
  默认 $b_0=-1.5, w_a=1.8, w_{tb}=1.0, w_{attn}=0.3, w_{med}=0.5, w_{coh}=0.3$ 等；`trigger_boost` 只加到 `trigger_bias`（不改采样/不应期/链预算）。
- 候选采样：$p_{cand}=p_{raw}\cdot r_{refractory}\cdot b_{chain}$，
  $$r_{refractory}=r_0+(1-r_0)(1-e^{-\Delta t/\tau_{ref}}),\qquad b_{chain}=\frac{1}{1+e^{(chain\_len-chain\_max)/slope}}$$
  `draw~U(0,1)`，`draw<p_cand` 即候选；候选链/不应期自然节流；**不是定时器，也不是每个 tick 必说**。
- **门控/默认**：`require_user_message=true`（**新会话/清空后、用户第一句话前不生成独白、不主动开口**）；之后 `warmup_s=0, min_interval_s=0, max_per_minute=0(不限), proactive_prob=1.0, trigger_boost=1.5, mode=both, randomize_seed=true`；只有 `due` 时 APP worker 才调 `generate_self_talk`；tick 本身绝不调 Qwen。想收紧可改 `self_talk` 配置/CLI（`inner/chat/off`、`min_interval`、`proactive_prob`、`trigger_boost`）；旧版曾默认冷启动也触发，已废弃。
- 生成：纯弦独白 prompt（静态“内心独白”system + `【此刻】` 弦状态的自然语言提示 + 可选 `【记忆】` + 固定指令；**无 raw history**）；单 Qwen；可走 FiLM `β_eff`；`max_new_tokens=48`、`max_chars=48`、seed 混时间熵；文本清理后 `on_message("self", text)` 回写快慢弦；`inner` 只记独白/展示，`chat`/`both` 追加 assistant-only 主动气泡并写历史；`self_talk.jsonl` 留档。
- 没有独白文本时 P1 只提供“要不要说”的采样，**独白文字完全由 Qwen 生成**；实现不伪造独白。

### 4.7 参数预算（保守口径）

| 模块 | 参数/预算 | 说明 |
|---|---:|---|
| Qwen3.5-2B（冻结） | 2,274,069,824 保守预算 | 实际加载文本解码器约 1.882B；视觉/MTP 塔不加载；不训练 |
| FastRecall F1d | 2,313,469 | 冻召回头；int8 token embedding 表为查表、非训练权重 |
| slow+FiLM v3a | 942,464 | L12+L16 双层 FiLM |
| run6 慢编码器 | 8,400,640 保守（运行时子集约 604,940） | 只做 c/z 读出，冻结 |
| P1 SlowBlackbox | 1,868,440 保守（仅 12 个可训练 log_tau；其余固定随机缓冲） | 持久慢弦；CPU |
| 实时档外挂合计 | **13,525,013** | 2,313,469 + 942,464 + 8,400,640 + 1,868,440 |
| 总计（实时档） | **2,287,594,837 < 3B** | 余量 712,405,163；旧混合档外挂 11,656,573 更小 |

> 预算数按“保守完整 checkpoint/固定缓冲”口径统计，不把冻结查表 embedding 或旧未用模块算成可训练参数；所有 Qwen 权重冻结。

---

## 5. 设计思路与取舍

1. **先机制，后参数**：先把“持续涨落→闭环→影响召回/语气/独白→回写”全部接起来并留下可复现证据，再调参数；参数必须在完整机制上调，否则只是调一个没有闭环的壳。
2. **黑盒慢弦，不手写 tone 标签**：慢状态由无监督/自组织的多时间尺度动力学产生，不用人工 tone 标签监督训练，不把规则情绪贴纸当慢弦；语气方向用极少量原回复 + 慢状态自监督的 FiLM 去学，证据不足以“稳定净增益”就如实只记录边界信号。
3. **soft gate，无硬阈值**：快弦/慢弦/注意/召回/触发/抽样全部连续或概率；`raw` 与 `effective` 分开报告，不靠 gain 冒充 raw；门控、概率、不应期、链预算都是软的，不做硬截断/硬 top-k。
4. **纯弦上下文 + 显式记忆块**：旧纯软前缀在 2B 上“问名字答不知道”，所以改用“F1d 场门控召回出的短事实块”进入 Qwen 文本上下文；原文不直接进 Qwen，以符合“弦当上下文”的初衷；代价是忘事/漂移，已在 §7 明示。
5. **slow+FiLM 只做语气，不碰内容**：慢状态不写事实、不改 fast；FiLM 只在生成时锚 L12/L16；A（slow 参与）只是边界信号，不把 `high` 的功劳记给 slow。
6. **失败也保留**：慢→fast 召回头（P4e/P4f；real<zero、D_shuf 代价、headroom 符号误读更正）、FiLM v2/v3b、软前缀、teacher steering、hard token、slow→α、外部豆包选择器/guard 等，都保留了失败记录与数据摘要；不把失败包装成成功，也不把“没有证明”说成“永远不可能”。
7. **安全当前不做**：用户明确要求本阶段不做任何安全限制，把精力放在机制完整；安全代码保留但默认关，后续开发者自行加回（§8）。
8. **小模型现实**：2B 的表达/推理上限、8GB 单卡、有限语料与时间，导致“机制跑通但效果不稳”；**没有拿更大参数/更大算力做对比**，不宣称当前参数/算法已是最优，更不宣称“像人”。

---

## 6. 诚实评测摘要（实验记录，不是产品承诺）

- **封存 test 未读**；所有早期数字来自训练/验证/内部探针，非人评；样本量很小（很多是 16 题双 judge 或 35/32/96/64 探针），不能外推为“真实用户体验”。
- **Fast / 内容协议（研究档，非当前 Qwen 生成质量）**：
  - F1d 召回基础：2.313M；v4/v5 template-first 候选在 probes/synth 上：`v5_blend_K1` alias .7714（27/35）、complete .4000（14/35）、refusal 0、own_wrong_fact .0286（1/35）、age 12/12；synth alias 1.0、complete .50。
  - `v5_selector`（+外部豆包 gold-free 选择器）probes alias .8857（31/35）、complete .5143（18/35）；但 gold-free 规则 guard 误杀 3/31、漏 1/1 → 不可作为产品 guard；v4 Qwen-hybrid 原数字（alias .7429/complete .3429）不变；这些是**模板优先/实验协议**，不是本 README 默认 Qwen 纯弦对话成绩。
- **slow+FiLM v3a**：见 §4.5；B 无明显负面成立、A 仅边界信号、C 小幅正；16 题、单 seed、双 LLM judge、非人评；人评 PENDING。
- **E1 tone 淘汰赛**：slow 原版特征 `slow_alpha` 暖度 +.125 [−.270,.520]（CI 含 0）< 固定 α.5 +.312 < explicit_warm +.938/+.812（但自然度 −.688 GLM）；behavior3（不评判/复述/不主动建议）自然度 +.75/+.69、内容 +1.13/+1.00、历史贴合最好，但暖度不增、emo 更低；**结论：当前 slow 不驱动语气；固定行为指令/explicit 更优**；`slow+FiLM v3a` 只作为边界候选保留。
- **真实 Qwen 观察**：曾出现“你叫林见夏”答对、但多一句奇怪/略责备尾句“刚才没听清吗？这次说清楚点。”；CLI 里出现过把“你今年 33 岁”答成“我今年 33 岁”的主语错误；T1/T2 偏长模板化；纯弦忘事；长时间 quiet 可能压记忆；真实 smoke 只覆盖很短轮次，**未验长对话、更多独白、真实重启续跑等**。最新一轮“安全关闭 + 独白想说就说 + 托盘/新会话”之后只做了 mock 验证，**真实 Qwen 还需重新验收**。
- **其他局限**：Windows 专用（Tkinter/Win32 托盘；无 Linux/macOS）；未打包安装器；路径硬编码；当前前端旧 Tk（重做方案见 `docs/design/FRONTEND_REWRITE_BRIEF_2026-12-19.md`）；未训练 Qwen；无多模态/向量库/TTS；未做人评 100–150×3；未做更大参数/更大语料实验。

**失败/未采纳路线（保留记录，不默认启用）**：旧 slow→fast 召回头（P4e/P4f；D_shuf 代价、real<zero、对齐不足）；FiLM v2/v3b、CFG；软前缀弦（旧 `--string`/classic 保留为旧入口）；teacher 反事实 steering；hard token；slow→α；外部豆包 gold-free 选择器/guard（误杀/漏）；旧 `F2a`、`v5 hybrid`、整合器未训；详见 `docs/design/PRODUCT_INTEGRATION_AUDIT_2026-12-19.md`、`OPEN_SOURCE_HANDOFF_*`、`docs/archive/experiments_2026-12-19/`。

---

## 7. 当前没有安全限制（重要）

按用户 2026-12-19 要求，**当前默认不做任何安全限制**：不做危机/自伤识别与固定安全回复，不做第三方/谨慎场景处理，不做健康/用药主题缓冲与有害建议后检替换，不弹安全提示，不因安全跳过记忆/FiLM；聊天与独白都不做。UI 只有极简提示“本地程序 · 非真人 · 自用实验版（未启用安全限制）”。

- 这是**自用实验版**的明确选择；**不代表安全上适合公开部署/给普通用户/未成年人使用**；不构成心理、医疗、法律或任何专业建议。
- 安全代码**没有删除**：`product/surge_chat_v0/surge_chat/safety.py` 与规则/门控入口保留；相关 `safety_enabled` 门控仍在，只是默认 false。
- **后来者加回清单**：`config/default.json` 将 `safety.enabled / humanlike.safety_enabled / string_core.safety_enabled` 设 true；在 humanlike turn、legacy ChatEngine、old string 后检、self-talk 的危机/有害后检处恢复/设计规则；同步更新 app 提示/测试/文档；详见 `docs/design/NO_SAFETY_RESTRICTIONS_2026-12-19.md`。公开分发前强烈建议至少重新开启基础护栏或明确显著告知无护栏风险。

---

## 8. 已知问题 / 未完成（PENDING）

- **质量**：2B 奇怪尾句、主语偶错、模板化/偏长、纯弦忘事、复杂隐式 topic 漏/错、self-talk 可能空泛/偏密；未人评、无稳定净增益结论。
- **慢弦**：当前 slow 不驱动语气（E1）；FiLM v3a 只是边界信号；slow→fast 旧路线失败；P1 SlowBlackbox 与 run6 的读出关系已写清，但离“慢状态稳定改变输出”还有距离。
- **持续思考**：已有真实 tick/闭环/持久化；但“长时程/跨会话持久慢状态/更多自组织行为”尚未充分验证；当前新建会话旧会话冻结不后台 tick；休息/离线期间不补算。
- **安全**：当前无任何限制（见 §7）；公开使用前需决策。
- **前端**：旧 Tkinter 界面被用户认为不够美观；重做方案在 `docs/design/FRONTEND_REWRITE_BRIEF_2026-12-19.md`，尚未完成；旧 Tk 保留 fallback。
- **工程**：Windows-only、硬编码路径/venv、无安装包/CI/完整测试套件（旧 product tests 在清理中移除）、`README` 本轮刚重写、依赖/字体离线打包未做；新前端若加 WebView/Electron 需薄壳。
- **开源合规**：代码许可证未定；模型权重/数据集/文献 PDF 的再分发许可未核；`docs/archive` 与日志/截图需脱敏；未做 secret scan；未确定是否随包发布 `product/data` 夹具。**正式开源前必须完成这些，不要直接 `git push` 全目录。**
- **更大参数/更大算力实验**：没有做；受 8GB 单卡、数据/时间/成本限制；当前 2B 是硬上限；换更大 Qwen/更多数据/更优算法可能显著改善，但不在本版本范围内。

---

## 9. 目录结构（当前工作区）

```
D:\SurgeMind\
  README.md                  ← 本文件（开源介绍；旧内部 README 备份在 docs/archive/）
  app\SurgeChat\             ← 当前 Tkinter 前端（旧壳；可运行；含资产/图标/托盘/文档/截图）
  product\surge_chat_v0\     ← 运行时引擎（ChatEngine、surge_string_v2、assets/{fast,tone,coupled}、config、旧入口）
  docs\design\               ← 设计/验收/交接/失败记录/前端重做 brief/NO_SAFETY/REBRAND/CURRENT 等
  docs\archive\              ← 旧实验失败记录/报告/manifests/日志文本（exp 失败记录、旧 README 等）
  docs\literature\           ← 文献 PDF（公开仓库建议排除/改链接，尊重版权）
  .venv\                     ← 本机运行环境（不要提交/打包）
```

- 现役运行时资产：`product/surge_chat_v0/surge_string_v2/assets/fast`（F1d + int8 tokemb）、`assets/tone`（run6 + FiLM v3a + 校准）、`assets/coupled`（vendored P1/SlowBlackbox）；**不包含 Qwen 权重**。
- 关键文档：`docs/design/PRODUCT_REALTIME_STRING_2026-12-19.md`、`PRODUCT_INTEGRATION_AUDIT_2026-12-19.md`、`OPEN_SOURCE_HANDOFF_2026-12-19.md` + `_SLOW/_FAST`、`F_V3_REPORT.md`、`TONE_BAKEOFF_REPORT.md`、`SELFTALK_COLD_START_FIX_2026-12-19.md`、`NO_SAFETY_RESTRICTIONS_2026-12-19.md`、`FRONTEND_REWRITE_BRIEF_2026-12-19.md`、`CLEANUP_*`、`REBRAND_*`。
- 数据：`product/surge_chat_v0/state/<会话id>/`（`history.jsonl`、`coupled_state.json`、`self_talk.jsonl`、`session.json` 等）；`app/SurgeChat/data`、`logs`；当前已清空（仅干净 `gui_state.json`）。

---

## 10. 开源前待办（给发布者）

1. **选许可证**：给代码加 `LICENSE`（MIT/Apache-2.0/AGPL…按你的意愿）；README 注明；确认 `product/requirements.txt` 依赖许可。
2. **模型/数据/文献**：Qwen 权重不打包，README 写清下载与 Qwen 许可证；`product/data` token 夹具来源/许可确认；`docs/literature` PDF、评测数据、`docs/archive` 日志/截图按许可排除或脱敏；不要把个人路径/聊天记录/API 信息带出去；做 secret scan。
3. **新前端**：按 `FRONTEND_REWRITE_BRIEF_2026-12-19.md` 验收后再发布更合适；至少把其视觉标准写进 release notes。
4. **重测**：最新“安全关闭 + 独白自由 + 新会话 + 托盘”用真实 Qwen 跑一次完整 GUI smoke；补最小测试/CI；重新检查“第一句话前无独白、第一句后想说就说、旧会话冻结、后台 tick 继续、退出保存”。
5. **可移植**：去掉硬编码 `D:\SurgeMind`/`D:\models\...`、venv 路径；给安装说明/`--product-root`/配置模板；或明确“仅本机实验树，Windows + 8GB NVIDIA 自备环境”。
6. **安全声明**：若保持无安全限制，必须在 README/启动界面/关于页显著说明“自用实验版、无安全护栏、生成内容可能伤害/不准、非专业建议、勿用于高风险/未成年人”；如面向公众发布，建议重新启用基础安全护栏（默认开）并保留研究开关。
7. **清理测试数据**：`product/state`、`product/logs`、`app/data`、`app/logs` 只留干净 `gui_state.json`；别提交 `.venv`、模型、state/logs/临时文件。

---

## 11. 给后来者 / 更强模型

- 优先延续的方向：
  1. **larger base / more compute**：换更强 Qwen（在 8GB 之外或量化/更大机器）验证同一套闭环是否随底座规模和参数提升而变好；当前 2B 是主要瓶颈。
  2. **持续思考与闭环**：长时程/跨会话持久慢状态、更多自组织节拍、慢→快→慢真正影响内容/语气；当前只证明机制接线与短程现象。
  3. **slow→tone**：用原版 slow 特征重算 c、多 seed/32+ 题、预注册 C/S 非劣、人评 100–150×3；FiLM v3a 只是边界候选；FiLM v2/v3b 已失败，别重复踩。
  4. **fast 内容**：补 8 个 topic miss/complete/refusal/guard 去 gold 化；F1d 召回头与模板的覆盖/误召回；不要伪造“无 gold 全过”。
  5. **安全**：按实际使用场景设计，别把安全固定回复记成 slow 机制；当前版本完全没做。
  6. **前端**：当前 Tk 旧壳只是可运行；`FRONTEND_REWRITE_BRIEF` 里的华丽/极简方向是下一步。
- 失败记录、完整交接、审计与实验数据摘要都在 `docs/` 与 `docs/archive/`；请先读失败，再重复造轮子。

---

## 12. 许可与致谢（开源前由发布者补全）

- **代码许可证**：当前尚未附 `LICENSE`（发布前选定并加入）；在许可证明确前，本仓库仅作作者自用实验记录/交接，不构成再分发授权。
- **模型**：Qwen3.5-2B 权重不随本仓库分发；使用须遵守其官方模型许可与条款（请自行下载并查阅）。
- **第三方**：PyTorch、Hugging Face Transformers、NumPy、Pillow（仅图标生成，非运行时）、Python/Tk 等，遵循各自许可证。
- **数据/文献**：本仓库不包含训练语料原始大件；`docs/literature` 与 `docs/archive` 中的论文/评测/日志文本仅供研究记录，公开前请核查再分发许可并按需移除。
- **致谢**：Qwen 团队开源底座；以及所有在失败记录里留下证据的实验。  
- **免责声明**：本项目为个人自用实验原型，不提供任何明示/默示担保；生成的文字可能错误、冒犯或有害；当前未启用安全限制；请勿将其用于医疗、心理、法律、财务等专业决策，勿让未成年人或依赖者单独使用；使用风险自负。

---

*SurgeMind / 涌澜之心 · 机制完整只是起点，效果留给更强底座、更多数据和后来的人。*
