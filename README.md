# SurgeMind · 涌澜之心

> **一个在本机持续思考、会随对话自己更新的中文对话小搭档。**（v0.4.0 · 2026-12-19 · 自用实验版）
> 底座是冻结的 **Qwen3.5-2B**；快弦负责“想起什么”，慢弦负责“语气与状态”，两根弦在后台一直涨落，互相影响，也把你说的话、它回的话、它自己冒出的念头都写回去。

---

## 1. 核心优势：持续思考 + 随对话自己更新

这是 SurgeMind 最想做的事，也是它和普通本地聊天框最大的区别。

- **持续思考**：即使你不发消息，快弦（快涨落场）和慢弦（黑盒慢状态）也每 ~500ms 继续 tick——有静默、有冥想、有振幅/相位/注意/换手/触发；不是“你问一句它才算一次”。
- **随对话自己更新**：你说的每句话、它回的每句话、它自己冒出来的一句独白，都会写回快慢弦；状态跨轮、跨重启保存。
- **闭环**：慢状态通过 6 个软调制量（增益/噪声/冥想/注意/换手/触发）影响快弦；快弦的显著度、触发、换手、能量再反馈回慢弦；当前快弦场状态去门控“这次想起哪些记忆”；慢状态再通过 FiLM 和 `β_eff` 调语气；独白也回写弦里、进入下一轮演化。
- **它会自己开口**：新会话你说第一句话之前保持安静；说过第一句后，弦涨落采样命中就会自言自语/主动发一条；不是定时播报。
- **纯弦当上下文**：Qwen 生成时只看到「静态人设 + 快弦门控后的 `【记忆】` 事实块 + 你当前这句话」；不把最近原文塞进 Qwen。历史只用于弦状态、召回和语气状态抽取。

---

## 2. 现在是什么状态

### 2.1 现在能用的
- 中文对话：冻结 Qwen3.5-2B 本地生成、流式回复；真实模式单 Qwen、无第二个模型。
- 后台快慢弦持续涨落；用户消息、助手回复、独白都驱动状态；跨轮/重启保存。
- 快弦场门控召回 + `【记忆】` 事实块（从**自己的历史**抽名字/年龄/城市/偏好/计划/话题/关系/宠物等，最多 3 条短事实）；无 eval-gold 冲突词表。
- slow+FiLM v3a 语气调制 + 持久慢弦调 `β_eff` 强度。
- 弦·独白 / 主动开口：`both / inner / chat / off`；可由对话历史/后台 tick 触发；真实生成才显示，不伪造。
- 新建对话：旧会话保存并冻结；新会话清空、快慢弦从零开始；第一句前安静。
- 系统托盘（右下角）：点 × 隐藏到托盘继续后台；双击恢复；右键显示/新建会话/退出。
- 品牌与外观：显示名 **SurgeMind**，中文副标题 **涌澜之心**；极简波浪图标（`icon_wave.*`）；深海极光/双弦主题。

### 2.2 当前默认行为
- 启动默认：实时纯弦 + 独白（`--humanlike --humanlike-realtime`）；桌面快捷方式 `SurgeMind.lnk`。
- 独白：`mode=both, proactive_prob=1.0`（候选命中即主动气泡 + 独白）；`require_user_message=true`（**用户第一句话前绝不独白/不主动开口**）；说过第一句后 `warmup_s=0, min_interval_s=0, max_per_minute=0(不限), trigger_boost=1.5, randomize_seed=true`；P1 自身的不应期/链预算仍自然节拍（不是每个 tick 都说）。
- 安全限制：**默认全部关闭**（`safety.enabled=false`、`humanlike.safety_enabled=false`、`string_core.safety_enabled=false`）；安全代码保留，未来开发者可加回；当前不做任何安全拦截/过滤/提示。
- 数据：当前已清空（干净 `gui_state`）；`product\surge_chat_v0\state\` 存会话数据；`app\SurgeChat\data\` 是 APP 状态；`product\data\` 是运行时词表夹具，不是聊天数据。

### 2.3 现在明确还没做到 / 受限
- **底座只有 Qwen3.5-2B**；受 8GB 消费卡、算力、数据与评测条件限制，**没有做更大参数、更大规模或更强算法的实验**；当前参数/算法不是最优，只是把机制接完整。
- **机制完整 ≠ 效果强**：生成偶有奇怪尾句、主语错误、偏长/模板化；纯弦上下文会忘掉最近非事实闲聊、聊远/复杂话题可能答偏；长时间静默后门控可能暂时压住记忆；独白可能空泛或偏密。
- **没有人评**、未读封存 test；真实 Qwen 只做过短轮次 smoke；最新“关闭安全限制 + 独白自由 + 托盘/新会话”之后仅做过离线 mock 验证，真实 Qwen 尚待复验。
- **当前前端是旧 Tkinter 壳**，界面重做尚未完成（视觉方案另见 `docs/design/FRONTEND_REWRITE_BRIEF_2026-12-19.md`）；Windows 专用，未打包安装器，本机路径硬编码。
- 不宣称真实情绪/意识/像人/稳定记住；它不是临床、心理、医疗或法律工具。

---

## 3. 它是怎么工作的

### 3.1 角色分工
- **Qwen3.5-2B（冻结）**：只负责“说”——把内容组织成中文；不训练、不改权重、不 LoRA。
- **快弦（fast）**：负责按关联度、涨落幅度、注意召回内容/词包；持久快涨落场 + F1d 召回头；只给内容，不碰语气。
- **慢弦（slow）**：黑盒慢状态；负责语气/情绪/驱力/关系慢变量；不手写 tone 标签、不用人工情绪标签监督；通过 `slow_mod` 调快弦、通过 FiLM 调语气；P1 持久慢弦与 run6 语气读出分开，互不冒充同一个 c/h。

### 3.2 一轮对话的闭环
```
你的一句话
  │
  ├─→ 快弦 tick（消息驱动）──→ 显著度/触发/换手 ──┐
  │                                                ├─→ 快→慢反馈（64 维）→ 慢弦状态更新
  └─→ 慢弦 tick（消息驱动）←────────────────────────┘
          │ slow_mod 6 量（每 tick 回写快弦参数）
          ▼
   快弦当前场状态 ──→ 场门控 F1d 召回 ──→ 【记忆】事实块
          │                                    │
          └─→ 慢状态 → run6 → c/z → FiLM(L12/L16)│
                                               ▼
             纯弦 prompt = 静态人设 + 【记忆】 + 当前句
                                               │
                                               ▼
                                 冻结 Qwen 生成回复
                                               │
               回复写回快弦/慢弦（on_message assistant）→ 下一轮
```
- **持续思考**：后台每 ~500ms `autonomous_tick(1)`，只推进快慢弦、不调 Qwen、不写历史；对话/独白生成/关闭期间串行暂停。
- **独白**：tick 计算 `p_speak` 并采样候选 → 冷启动门控/冷却/配额 → 候选命中才调一次 Qwen 生成纯弦独白 → 文本 `on_message("self")` 回写弦 → 独白/主动气泡。
- **新会话**：旧会话 `close()` 保存（历史、快慢弦、独白、session），旧会话不再 tick（冻结）；新 id、新弦从零开始；第一句话前安静；旧会话仍可用 `--conversation <旧id>` 重开。
- **托盘**：隐藏只停渲染，不停后台 tick；退出走正常保存/参数哈希校验。

### 3.3 纯弦上下文的取舍
生成 prompt 里没有最近原文（`raw_history_in_prompt=false`），历史只喂弦状态、召回、slow 语气抽取。好处是内容来自“弦想起来的事”而非整段聊天记录；代价是最近闲聊里的语气/临时指代/复杂上下文容易丢。这是当前设计选择，不是已解决的完美方案。

---

## 4. 数学与算法

> 当前实时档实际使用的模型与规则；实现见 `product/surge_chat_v0/surge_string_v2/` 与 `assets/{fast,tone,coupled}/vendor/`。

### 4.1 快弦：FastFieldP1（快涨落场）
**节点与驱动**
- 节点 = 历史里的唯一内容 token 类型 + 当前 cue token（开放词表，每对话单独建）。节点有冻结 Qwen 输入 embedding（int8 查表，35,759×2048，不训练）。
- cue→节点匹配 `m = cos(e_i,e_j) + exact-id boost`（叠 age/role 偏置）；消息驱动 `ext_i = cue_strength·m_i`；历史驱动按 recency `∝ (0.5+0.5·role)·exp(-age/2)`。

**注意与动力学（每 tick，默认 dt=0.1）**
- 关联门 $g_{ij}=\text{assoc\_floor}+(1-\text{assoc\_floor})\sigma((C_{ij}-\theta_a)/w_a)$。
- 注意 $\ell_{ij}=\log g_{ij}+\beta_C C_{ij}+\beta_{sem}S_{ij}+\beta_a u_j$（对角屏蔽），$\alpha_{ij}=\mathrm{softmax}_j(\ell_{ij})$。
- 耦合 $c_i=\sum_j\alpha_{ij}a_j$；点火 $H_i=\sigma((a_i-a_{ign})/w_{ign})$；驱动 $drive_i=\kappa c_i(g_0+(1-g_0)H_i)$。
- 冥想相位重叠 $ov_{ij}=\sigma((\cos(\phi_i-\phi_j)-\theta_{med})/w_{med})$；$med_i=I_{med}\sum_j\alpha_{ij}ov_{ij}\cdot\text{selective}$。
- 振幅：
$$\Delta a_i=-\lambda(a_i-a_{rest})+drive_i+med_i+ext_i-\mu\max(0,a_i-a_{soft})^2$$
$$ou_i\leftarrow\rho\,ou_i+\sqrt{1-\rho^2}\,\varepsilon_i,\quad a_i\leftarrow\max(0,a_i+dt\cdot\Delta a_i+\sqrt{dt}\,\sigma_a\,ou_i)\ \text{clip}(6)$$
- 慢迹/相位：
$$\Delta s_i=-\lambda_s(s_i-s_{rest})+\eta_{fs}(H_s(a_i)-H_{s0})-\mu_s\max(0,s_i-s_{soft})^2$$
$$\phi_i\leftarrow\phi_i+dt(\omega_0+\omega_a a_i)+\sqrt{dt}\sigma_\phi\varepsilon,\quad \psi_i\leftarrow\psi_i+dt(\nu_0+\nu_a s_i)+\sqrt{dt}\sigma_\psi\varepsilon$$
- 默认：$dt=.1,\lambda=3,a_{rest}=.05,\kappa\approx3.938,g_0=.65,a_{ign}=1.2,w_{ign}=.12,a_{soft}=.9,\mu=12,\sigma_a=.05,\rho=.9,\omega_0=.04,\omega_a=.20,\beta_C=3,\beta_{sem}=1.5,\beta_a=1.5$；实时档 `cue_strength=3.0,hist_strength=3.0,hist_ticks=10,med_I=0.6,sigma_a=0.05,swap_p0=0.0,fast_swap_p0=0.35`（`config/default.json` → `humanlike.realtime.fast_p1`）。
- **联想可塑性（软规则）**：共驱动对 Hebbian 重绑 $C\leftarrow C+\eta\,co\,q$；cue-only 驱动旧伙伴幅度侧抑制；新伙伴覆盖旧边；异质耐久度与键交换（`swap_p0`）；全部连续软门，无硬 clip/top-k。

### 4.2 慢弦：SlowBlackbox（黑盒慢状态）
- 状态 $h\in\mathbb{R}^{12\times64}$（768 维）；12 通道时间常数 $\tau$ 从 0.25 到 128 轮对数间隔（可学习 $\log\tau$；仅 12 个可训练参数，其余固定随机投影作为保守预算计入）。
- 输入：消息用 64 维轻量文本特征（或 2048 维冻结 Qwen 特征经固定投影）；静默/冥想无文本，靠自驱动。
- 软模式权重：
$$w_{msg}=\sigma(b_{msg}+g_{msg}m+g_{str}(e-0.5)m),\quad p_{med}=\sigma(b_{med}+g_{med}c_{med})$$
$$w_m=w_{msg}g_{drive},\quad w_q=(1-w_{msg})(1-p_{med})g_{relax},\quad w_{md}=(1-w_{msg})p_{med}g_{medself}$$
$$\alpha_k=1-e^{-dt/\tau_k},\quad \alpha_{eff,k}=\alpha_k(w_m+w_q+w_{md})$$
- 目标/更新：
$$drive=\tanh(W_d x),\quad self=\text{med\_self}\cdot\sin(phase)+\text{med\_state}\cdot\tanh(h)$$
$$target=\frac{w_m drive+w_{md}self}{w_m+w_q+w_{md}},\quad phase\leftarrow phase+dt\cdot\omega(\text{quiet\_rate}+(1-\text{quiet\_rate})p_{med})$$
$$h\leftarrow(1-\alpha_{eff})h+\alpha_{eff}target+\text{noise}_{quiet/med/event};\quad \|h\|\text{ 由软饱和半径 }3.0\text{ 约束}$$
- 静默基线≈0、相位慢、噪声低；冥想自驱动/相位/噪声高；`med_self_gain=.55, med_state_gain=.25, drive_gain=.92, relax_gain=.70, noise_quiet=.035, noise_meditation=.085` 等。
- `slow_mod(state)`：从慢状态得到 6 个软乘子——冥想/高能量抬 `gain_a/med_I/attention_temp/trigger_bias`；静默抬 `noise_amp/swap_rate`；不含事实/内容注入，不是手写 tone 标签。

### 4.3 慢→快 / 快→慢 闭环
- **慢→快**：每 tick 前 `slow_mod` 作用于快弦：`gain_a` 乘 $\kappa$；`noise_amp` 乘 $\sigma_a$；`med_I` 乘冥想增益；`attention_temp` 乘 $\beta_C/\beta_{sem}/\beta_a$；`swap_rate` 乘 `swap_p0`；`trigger_bias` 加触发 logit 并按规则影响 cue/history 驱动。tick 后恢复基线，只是软调参、不改权重。
- **快→慢反馈**：每个消息/独白/空闲 tick 后，把快弦事件压成 64 维向量：trigger_raw/eff、energy、a_top、a_mean、attn_peak、swaps_delta、phase_coh、med、p_msg、cue_match、role、a_std、top-node 签名（16..63）等；`weight=0.85×role`（user 1.0 / assistant .85 / self .70 / idle .55）→ `SlowBlackbox._step(kind="message", features=fb)` → 刷新 `slow_mod` → 下一 tick 作用回快弦。
- **回写**：user/assistant/self 都写回；self 权重 .70；`history.jsonl` 里独白是 assistant-only（`proactive=true, kind=self_talk, user=""`），不污染用户事实；`assistant_msgs_fed/self_msgs_fed/feedback_events/f2s_applied/s2f_applied` 记录在状态里。

### 4.4 快速召回：F1d 头 + 场门控 + gold-free 事实
- **F1d 召回头（2,313,469 参数，冻结）**：每节点 12 维场特征 `[a,s,match,assoc,attn,recency,age,role,count_log,med_gain,first_pos,match_logit]` + 冻结 Qwen token embedding；cue-mean + 低秩 bilinear（r=32）匹配；训练含 listwise 正例锚、pair margin、覆盖/关联、Brier/中段校准；输出逐个节点 `raw_p`、`effective_gate`、bundle 槽权重，无硬 top-k。训练/评测只作研究记录，不读封存 test。
- **运行时事实文本**由 gold-free 规则/模板从**自己的历史**抽取（名字/年龄/城市/偏好/计划/话题/关系/宠物等显式陈述），用 F1d 节点显著度排序；只返回 1–3 条短事实，不拼原始句子/token；无事实/无关问题返回空；缺资产降级 lexical；不读 eval-gold 冲突词表。
- **场门控（弦状态决定“这次想不想得起”）**：设快弦 `trigger_eff, a_top, attn_peak, energy`，慢弦 `gain_a, attention_temp, trigger_bias`：
$$s_{field}=0.35\,trigger_{eff}+0.30\min(1,a_{top}/a_{ref})+0.20\,attn_{peak}+0.15\min(1,energy/e_{ref})$$
$$slow_{factor}=1+0.5(gain_a-1)+0.5(attention\_temp-1)+0.4\,trigger\_bias$$
$$gate=\sigma\left(field\_weight\cdot\frac{s_{field}\cdot slow_{factor}-gate\_center}{gate\_temp}\right)$$
$$score_f=0.6\,salience_f+0.25\,field\_rel_f+0.4\,gate\cdot field\_rel_f\cdot\max(0,slow_{factor})$$
默认 `top_k=2, field_weight=3.0, gate_center≈0.42, gate_temp≈0.22, min_gate≈0.20, fact_threshold≈0.12–0.22`（以配置为准）；`k_eff=ceil(top_k·gate)`；gate 过低/分数不足→不注入；所以同一问题在不同 tick/静默/冥想 下 `facts/顺序/是否注入` 会变。

### 4.5 慢 + FiLM v3a：语气调制
- **语气读出（run6）**：extractor prompt（固定 system + ≤8 轮历史 + 当前句，cap 256）→ Qwen final hidden → `z_cur=h[P-1]`、`z_ctx=mean(h[:P-1])` + light → run6 慢编码器 → `h_slow∈R^768` → 岭回归 `c_slow=w·h_slow+b` → 标准化/clamp → `z`。
- **FiLM v3a**：L12（bottleneck 64）+ L16（bottleneck 128），共 **942,464 参数**；条件 `[z,h_slow]` 输出 $\gamma,\delta$；生成时残差：
$$h^{(\ell)}\leftarrow h^{(\ell)}+\beta_{eff}\cdot(h^{(\ell)}\odot\gamma^{(\ell)}+\delta^{(\ell)})$$
只生成时挂钩、生成完摘除；不训 Qwen、不改权重、无 CFG/c-dropout。
- **β_eff**：持久慢弦状态 → 标量 signal →
$$\beta_{eff}=\beta_{base}\cdot\mathrm{clip}(1+slow\_tone\_gain\cdot signal,0.75,1.25)$$
`β_base=.25`，`slow_tone_gain=.2`（0=严格 .25）；只调强度，不改 `c/z` 方向。
- 训练：900 条缓存的原始回复（c 四分位分层）、原回复 CE + KL 1.5 + style 0.3 + 长度正则、320 步；v3a β=.25；仅用于生成时语气调制，不碰快弦/召回/内容；失败/弱于预期时不启用（当前按用户口径保留为**边界候选**，不是稳定净增益）。
- run6 `c/z` 方向、P1 持久慢弦 `slow_mod/β_eff`、FastRecall 内容三条读出各司其职；不混称同一 c/h。

### 4.6 独白 / 主动开口
- 每 tick 由显著度 $s$（a_top、attn、med、phase coherence、turnover、event strength、message echo 等）算触发 logit：
$$\text{logit}=b_0+w_a\frac{a_{top}-a_{mid}}{s_a}+w_{tb}\frac{trigger\_bias}{s_{tb}}+w_{attn}\frac{attn_{peak}-a^{attn}_{mid}}{s_{attn}}+w_{med}\frac{med_{mean}}{s_{med}}+w_{coh}\frac{phase\_coh-c_{mid}}{s_{coh}}+w_{echo}\frac{echo}{s_{echo}}+w_{event}event+w_{turn}turnover$$
$$p_{raw}=\sigma(\text{logit}),\quad p_{eff}=\sigma(g_{trig\_gain}\cdot\text{logit})$$
默认 $b_0=-1.5,w_a=1.8,w_{tb}=1.0,w_{attn}=0.3,w_{med}=0.5,w_{coh}=0.3$；`trigger_boost` 只加在 `trigger_bias`。
- 候选：$p_{cand}=p_{raw}\cdot r_{refractory}\cdot b_{chain}$，
$$r_{refractory}=r_0+(1-r_0)(1-e^{-\Delta t/\tau_{ref}}),\quad b_{chain}=\frac{1}{1+e^{(chain\_len-chain\_max)/slope}}$$
`draw~U(0,1)`，`draw<p_cand` 命中；候选链/不应期自然节流，**不是定时器**。
- **门控**：`require_user_message=true`（新会话/清空后第一句话前不生成独白、不主动开口）；之后 `warmup_s=0,min_interval_s=0,max_per_minute=0(不限),proactive_prob=1.0,trigger_boost=1.5,mode=both,randomize_seed=true`；仅 `due` 才调 `generate_self_talk`，tick 本身绝不调 Qwen。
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

## 5. 设计思路

- **先机制，后参数**：先把“持续涨落→闭环→影响召回/语气/独白→回写”接完整，再谈调参；没有闭环的参数调优没有意义。
- **黑盒慢弦，不手写 tone 标签**：慢状态由多时间尺度动力学自组织；不把规则情绪标签当慢弦，不手写 tone 监督；语气用极少量原回复 + 慢状态的 FiLM 学，证据不足就不称有效。
- **软门控/概率，不硬阈**：注意、耦合、召回门、触发、抽样全连续或概率；`raw` 与 `effective` 分开；不做硬截断/硬 top-k。
- **纯弦上下文 + 显式记忆块**：旧纯软前缀在 2B 上内容承接不成立，所以改用“场门控召回的短事实块”进 Qwen 文本上下文，原文不进 Qwen；代价是忘事/漂移，已在 §2.3 写明。
- **slow+FiLM 只做语气、不碰内容**：慢状态不写事实、不改 fast；FiLM 只在生成时挂 L12/L16；slow 参与的只是一条边界候选，不夸大。
- **小模型现实**：2B + 8GB 单卡决定了效果上限；当前优先把“持续思考/闭环/自更新”做成真的，而不是堆参数或假装已经像人；更大参数/更强算法留给后来者。
- **保留研究记录**：历史失败尝试与实验数据不写进本介绍，统一放 `docs/design/` 与 `docs/archive/`，避免把“尝试过/失败过”混成现状宣传。

---

## 6. 快速开始与目录

**环境**
- Windows 10/11 64 位；NVIDIA GPU ≥8GB（本机 RTX 4060 Laptop 8GB；真实 Qwen 全卡约 4.7–5GB）。
- Python 3.12 虚拟环境：`D:\SurgeMind\.venv\Scripts\python.exe`（依赖见 `product/surge_chat_v0/requirements.txt`）。
- 模型：官方 **Qwen3.5-2B** 权重放在 `D:\models\qwen3.5-2b-official`（**不随仓库分发**，遵循 Qwen 模型许可），或改 `product/surge_chat_v0/config/default.json` 的 `model.path`。
- 单 Qwen；不训练、不微调、不 LoRA；无 backward/在线反传；参数哈希启动/退出校验。

**启动**
- 双击桌面 **SurgeMind**（`SurgeMind.lnk` → `pythonw.exe -X utf8 "D:\SurgeMind\app\SurgeChat\main.py" --humanlike --humanlike-realtime`）。
- 或 `app\SurgeChat\start_surgemind.bat`；无 GPU 联调加 `--mock`（回复是 `[mock]` 占位，不是真实生成）。
- 旧模式入口仍保留：`start_surgemind_hybrid.bat`、`start_surgemind_classic.bat`、`start_surgemind_string.bat`（默认新档不用）。
- 发送 `Enter`，换行 `Shift+Enter`；新会话：界面「＋ 新会话」或托盘菜单；隐藏到托盘：点 ×；退出：托盘右键「退出 SurgeMind」。
- 旧会话保存/冻结在 `product\surge_chat_v0\state\<会话id>\`；可用 `--conversation <旧id>` 重开。`product\surge_chat_v0\data\` 是运行时词表夹具，不是聊天数据，不要删。
- 清空数据：`product\surge_chat_v0\state\`、`product\surge_chat_v0\logs\`、`app\SurgeChat\data\`、`app\SurgeChat\logs\`；只留干净 `gui_state.json`。

**目录**
```
D:\SurgeMind\
  README.md                  ← 本介绍
  app\SurgeChat\             ← 当前 Tkinter 前端（旧壳；含资产/图标/托盘/文档/截图）
  product\surge_chat_v0\     ← 运行时（ChatEngine、surge_string_v2、assets/{fast,tone,coupled}、config、旧入口）
  docs\design\               ← 设计/验收/交接/前端重做 brief/当前状态文档
  docs\archive\              ← 历史失败记录、实验数据摘要、日志文本（不在本 README 展开）
  docs\literature\           ← 文献笔记（PDF 因版权不随仓库分发）
  .venv\                     ← 本机运行环境（不要提交/打包）
```

---

## 7. 当前边界与诚实声明

- **底座是 Qwen3.5-2B 小模型**；受 8GB 消费卡、算力、数据与评测条件限制，**没有做更大参数/更大规模实验**；这是机制验证版，不是效果上限版。
- **当前没有安全限制**：不做危机/自伤拦截、不做第三方/谨慎处理、不做健康/用药缓冲、不做有害建议后检替换、不弹安全提示；聊天和独白都不做。这是自用实验版的明确选择，不代表适合公开部署/给普通用户或未成年人使用；不构成心理/医疗/法律建议。安全代码仍保留在 `product/surge_chat_v0/surge_chat/safety.py`，未来开发者可按 `docs/design/NO_SAFETY_RESTRICTIONS_2026-12-19.md` 重新开启。
- **质量边界**：2B 偶有奇怪尾句、主语错误、偏长模板化；纯弦会忘最近非事实闲聊、长静默可能压记忆、复杂话题可能漏/偏；独白可能空泛/偏密；未人评、未读封存 test；最新改动仅 mock 验证过，真实 Qwen 待复验。
- **界面**：当前为旧 Tkinter 壳；界面重做方案见 `docs/design/FRONTEND_REWRITE_BRIEF_2026-12-19.md`；未做安装包；Windows-only、路径硬编码。
- **开源/许可**：代码许可证与模型/数据/文献再分发许可由发布者最终确认；Qwen 权重不随仓库分发；`docs/archive` 里的历史实验数据/失败记录仅在本地归档，不进入本介绍、发布时可按需脱敏或排除。

**历史失败记录、实验数据、评测摘要与交接细节**见：`docs/design/`（如 `PRODUCT_REALTIME_STRING_2026-12-19.md`、`PRODUCT_INTEGRATION_AUDIT_2026-12-19.md`、`OPEN_SOURCE_HANDOFF_*`）与 `docs/archive/`。本文只描述**现在是什么、怎么运转、边界在哪**。

---

*SurgeMind / 涌澜之心 · 持续思考、随对话更新；机制完整只是起点，效果留给更强底座与后来的人。*
