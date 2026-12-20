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

> 为避免不同 Markdown 渲染器对 LaTeX 的支持不一致，本节公式统一用**纯文本 / Unicode + 代码块**排版（不再使用 dollar-LaTeX 语法）；实现见 `product/surge_chat_v0/surge_string_v2/` 与 `assets/{fast,tone,coupled}/vendor/`。

### 4.1 快弦：FastFieldP1（快涨落场）

**节点与驱动**
- 节点 = 历史里的唯一内容 token 类型 + 当前 cue token（开放词表，每对话单独建）。节点有冻结 Qwen 输入 embedding（int8 查表，35,759×2048，不训练）。
- cue→节点匹配 `m_ij = cos(e_i, e_j) + exact-id boost`（再叠 age/role 偏置）；消息驱动 `ext_i = cue_strength · m_i`；历史驱动按 recency 权重 `∝ (0.5 + 0.5·role)·exp(−age/2)`。

**注意与动力学（每 tick，默认 dt=0.1）**
- 关联门：`g_ij = assoc_floor + (1 − assoc_floor) · σ((C_ij − θ_a) / w_a)`
- 注意：`ℓ_ij = log(g_ij) + β_C·C_ij + β_sem·S_ij + β_a·u_j`（对角屏蔽）；`α_ij = softmax_j(ℓ_ij)`（实现先减 max 再 exp）。
- 耦合：`c_i = Σ_j α_ij·a_j`；点火：`H_i = σ((a_i − a_ign) / w_ign)`；驱动：`drive_i = κ·c_i·(g_0 + (1 − g_0)·H_i)`。
- 冥想相位重叠：`ov_ij = σ((cos(φ_i − φ_j) − θ_med) / w_med)`；`med_i = I_med · Σ_j α_ij·ov_ij·selective`。

**振幅更新**
```text
Δa_i = −λ(a_i − a_rest) + drive_i + med_i + ext_i − μ·max(0, a_i − a_soft)²
ou_i ← ρ·ou_i + sqrt(1 − ρ²)·ε_i
a_i  ← max(0, a_i + dt·Δa_i + sqrt(dt)·σ_a·ou_i)，再 clip 到 6
```

**慢迹 / 相位**
```text
Δs_i = −λ_s(s_i − s_rest) + η_fs(H_s(a_i) − H_s0) − μ_s·max(0, s_i − s_soft)²
φ_i ← φ_i + dt·(ω_0 + ω_a·a_i) + sqrt(dt)·σ_φ·ε
ψ_i ← ψ_i + dt·(ν_0 + ν_a·s_i) + sqrt(dt)·σ_ψ·ε
```

**默认参数**
```text
dt=.1   λ=3   a_rest=.05   κ≈3.938   g_0=.65   a_ign=1.2   w_ign=.12
a_soft=.9   μ=12   σ_a=.05   ρ=.9   ω_0=.04   ω_a=.20
β_C=3   β_sem=1.5   β_a=1.5
```
实时档：`cue_strength=3.0, hist_strength=3.0, hist_ticks=10, med_I=0.6, sigma_a=0.05, swap_p0=0.0, fast_swap_p0=0.35`（`config/default.json` → `humanlike.realtime.fast_p1`）。

- **联想可塑性（软规则）**：共驱动对 Hebbian 重绑 `C_ij ← C_ij + η·co·q`；cue-only 驱动旧伙伴幅度侧抑制；新伙伴覆盖旧边；异质耐久度与键交换（`swap_p0`）；全部连续软门，无硬 clip/top-k。

### 4.2 慢弦：SlowBlackbox（黑盒慢状态）

- 状态 `h ∈ ℝ^(12×64)`（768 维）；12 通道时间常数 `τ` 从 0.25 到 128 轮对数间隔（可学习 `log τ`；仅 12 个可训练参数，其余固定随机投影作为保守预算计入）。
- 输入：消息用 64 维轻量文本特征（或 2048 维冻结 Qwen 特征经固定投影）；静默/冥想无文本，靠自驱动。

**软模式权重**
```text
w_msg = σ(b_msg + g_msg·m + g_str·(e − 0.5)·m)
p_med = σ(b_med + g_med·c_med)
w_m   = w_msg·g_drive
w_q   = (1 − w_msg)(1 − p_med)·g_relax
w_md  = (1 − w_msg)·p_med·g_medself
α_k   = 1 − exp(−dt / τ_k)
α_eff,k = α_k·(w_m + w_q + w_md)
```

**目标 / 更新**
```text
drive = tanh(W_d·x)
self  = med_self·sin(phase) + med_state·tanh(h)
target = (w_m·drive + w_md·self) / (w_m + w_q + w_md)
phase ← phase + dt·ω·(quiet_rate + (1 − quiet_rate)·p_med)
h ← (1 − α_eff)·h + α_eff·target + noise_{quiet/med/event}
```
`‖h‖` 由软饱和半径 3.0 约束（不是硬 clip）。

- 静默基线≈0、相位慢、噪声低；冥想自驱动/相位/噪声高；`med_self_gain=.55, med_state_gain=.25, drive_gain=.92, relax_gain=.70, noise_quiet=.035, noise_meditation=.085` 等。
- `slow_mod(state)`：从慢状态得到 6 个软乘子——冥想/高能量抬 `gain_a/med_I/attention_temp/trigger_bias`；静默抬 `noise_amp/swap_rate`；不含事实/内容注入，不是手写 tone 标签。

### 4.3 慢→快 / 快→慢 闭环

- **慢→快**：每 tick 前 `slow_mod` 作用于快弦：`gain_a` 乘 `κ`；`noise_amp` 乘 `σ_a`；`med_I` 乘冥想增益；`attention_temp` 乘 `β_C/β_sem/β_a`；`swap_rate` 乘 `swap_p0`；`trigger_bias` 加触发 logit 并按规则影响 cue/history 驱动。tick 后恢复基线，只是软调参、不改权重。
- **快→慢反馈**：每个消息/独白/空闲 tick 后，把快弦事件压成 64 维向量：`trigger_raw/eff、energy、a_top、a_mean、attn_peak、swaps_delta、phase_coh、med、p_msg、cue_match、role、a_std、top-node 签名（16..63）`等；`weight=0.85×role`（user 1.0 / assistant .85 / self .70 / idle .55）→ `SlowBlackbox._step(kind="message", features=fb)` → 刷新 `slow_mod` → 下一 tick 作用回快弦。
- **回写**：user/assistant/self 都写回；self 权重 .70；`history.jsonl` 里独白是 assistant-only（`proactive=true, kind=self_talk, user=""`），不污染用户事实；`assistant_msgs_fed/self_msgs_fed/feedback_events/f2s_applied/s2f_applied` 记录在状态里。

### 4.4 快速召回：F1d 头 + 场门控 + gold-free 事实

- **F1d 召回头（2,313,469 参数，冻结）**：每节点 12 维场特征 `[a,s,match,assoc,attn,recency,age,role,count_log,med_gain,first_pos,match_logit]` + 冻结 Qwen token embedding；cue-mean + 低秩 bilinear（r=32）匹配；训练含 listwise 正例锚、pair margin、覆盖/关联、Brier/中段校准；输出逐个节点 `raw_p`、`effective_gate`、bundle 槽权重，无硬 top-k。训练/评测只作研究记录，不读封存 test。
- **运行时事实文本**由 gold-free 规则/模板从**自己的历史**抽取（名字/年龄/城市/偏好/计划/话题/关系/宠物等显式陈述），用 F1d 节点显著度排序；只返回 1–3 条短事实，不拼原始句子/token；无事实/无关问题返回空；缺资产降级 lexical；不读 eval-gold 冲突词表。

**场门控（弦状态决定“这次想不想得起”）**
设快弦 `trigger_eff, a_top, attn_peak, energy`，慢弦 `gain_a, attention_temp, trigger_bias`：

```text
s_field     = 0.35·trigger_eff + 0.30·min(1, a_top / a_ref) + 0.20·attn_peak + 0.15·min(1, energy / e_ref)
slow_factor = 1 + 0.5·(gain_a − 1) + 0.5·(attention_temp − 1) + 0.4·trigger_bias
gate        = σ( field_weight · (s_field · slow_factor − gate_center) / gate_temp )
score_f     = 0.6·salience_f + 0.25·field_rel_f + 0.4·gate·field_rel_f·max(0, slow_factor)
```

默认 `top_k=2, field_weight=3.0, gate_center≈0.42, gate_temp≈0.22, min_gate≈0.20, fact_threshold≈0.12–0.22`（以配置为准）；`k_eff = ceil(top_k·gate)`；gate 过低/分数不足→不注入；所以同一问题在不同 tick/静默/冥想下 `facts`、顺序、是否注入都会变。

### 4.5 慢 + FiLM v3a：语气调制

- **语气读出（run6）**：extractor prompt（固定 system + ≤8 轮历史 + 当前句，cap 256）→ Qwen final hidden → `z_cur = h[P−1]`、`z_ctx = mean(h[:P−1])` + light → run6 慢编码器 → `h_slow ∈ ℝ^768` → 岭回归 `c_slow = w·h_slow + b` → 标准化/clamp → `z`。
- **FiLM v3a**：L12（bottleneck 64）+ L16（bottleneck 128），共 **942,464 参数**；条件 `[z, h_slow]` 输出 `γ, δ`；生成时残差：

```text
h^(ℓ) ← h^(ℓ) + β_eff · ( h^(ℓ) ⊙ γ^(ℓ) + δ^(ℓ) )
```

只生成时挂钩、生成完摘除；不训 Qwen、不改权重、无 CFG/c-dropout。

- **β_eff**：持久慢弦状态 → 标量 `signal` →

```text
β_eff = β_base · clip(1 + slow_tone_gain · signal, 0.75, 1.25)
```

`β_base=.25`，`slow_tone_gain=.2`（0=严格 .25）；只调强度，不改 `c/z` 方向。
- 训练：900 条缓存的原始回复（c 四分位分层）、原回复 CE + KL 1.5 + style 0.3 + 长度正则、320 步；v3a β=.25；仅用于生成时语气调制，不碰快弦/召回/内容；失败/弱于预期时不启用（当前按用户口径保留为**边界候选**，不是稳定净增益）。
- run6 `c/z` 方向、P1 持久慢弦 `slow_mod/β_eff`、FastRecall 内容三条读出各司其职；不混称同一 c/h。

### 4.6 独白 / 主动开口

- 每 tick 由显著度 `s`（`a_top、attn、med、phase coherence、turnover、event strength、message echo` 等）算触发 logit：

```text
logit = b_0 + w_a·(a_top − a_mid)/s_a + w_tb·trigger_bias/s_tb
      + w_attn·(attn_peak − a_attn_mid)/s_attn + w_med·med_mean/s_med
      + w_coh·(phase_coh − c_mid)/s_coh + w_echo·echo/s_echo
      + w_event·event + w_turn·turnover

p_raw = σ(logit)
p_eff = σ(g_trig_gain · logit)
```
默认 `b_0=-1.5, w_a=1.8, w_tb=1.0, w_attn=0.3, w_med=0.5, w_coh=0.3`；`trigger_boost` 只加在 `trigger_bias`。

- 候选概率：

```text
p_cand = p_raw · r_refractory · b_chain
r_refractory = r_0 + (1 − r_0) · (1 − exp(−Δt / τ_ref))
b_chain = 1 / (1 + exp((chain_len − chain_max) / slope))
```

`draw ~ U(0,1)`，`draw < p_cand` 命中；候选链/不应期自然节流，**不是定时器**。
- **门控**：`require_user_message=true`（新会话/清空后第一句话前不生成独白、不主动开口）；之后 `warmup_s=0, min_interval_s=0, max_per_minute=0(不限), proactive_prob=1.0, trigger_boost=1.5, mode=both, randomize_seed=true`；仅 `due` 才调 `generate_self_talk`，tick 本身绝不调 Qwen。
- 生成：纯弦独白 prompt（静态“内心独白”system + `【此刻】` 状态提示 + 可选 `【记忆】` + 固定指令；无 raw history）→ 单 Qwen（可走 FiLM `β_eff`）→ `max_new_tokens=48, max_chars=48`、seed 混时间熵 → 清理文本 → `on_message("self", text)` 回写；`inner` 只独白区，`chat`/`both` 主动气泡写 assistant-only 历史 + `self_talk.jsonl`。P1 只给“要不要说”的采样，文字由 Qwen 生成，不伪造。

### 4.7 参数预算（保守口径）

| 模块 | 参数/预算 | 说明 |
|---|---:|---|
| Qwen3.5-2B（冻结） | 2,274,069,824 保守预算 | 实际文本解码器约 1.882B；视觉/MTP 不加载；不训练 |
| FastRecall F1d | 2,313,469 | 冻结召回头；int8 token embedding 是查表不是训练权重 |
| slow+FiLM v3a | 942,464 | L12+L16 双层 FiLM |
| run6 慢编码器 | 8,400,640 保守（运行时子集约 604,940） | 冻结，只做 c/z 读出 |
| P1 SlowBlackbox | 1,868,440 保守（仅 12 个可训练 log_tau，其余固定缓冲） | 持久慢弦，CPU |
| 实时档外挂合计 | **13,525,013** | 上述外挂 + 慢黑盒 |
| 总计 | **2,287,594,837 < 3B** | 余量 712,405,163 |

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
