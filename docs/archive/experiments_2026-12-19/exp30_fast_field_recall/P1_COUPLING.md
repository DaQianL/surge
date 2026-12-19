# P1 耦合与触发：整弦自主涨落 + slow→fast 调制 + p_speak 标定 + 消息竞争

> 2026-12-19 12:25 用户补充（`docs/design/P1_COUPLING_AND_TRIGGER_SPEC.md`）：fast P1 不能只做单场诊断；整弦（fast+slow）无消息也要自主 tick；slow 黑盒状态必须真的调制 fast 的幅度/涨落/冥想/注意力/换手/触发；p_speak 要有 raw/effective 两套、软冷却/链预算、quiet/med/seeded/after-message 四类分布；消息 vs 自思软竞争（高但<1）；重启一致；并保留/修旧“符合”项。
>
> **边界**：CPU-only；**不加载 Qwen、不训 MLP、不生成文本、不跑 direct**；`slow` 复用 `exp31_slow_blackbox/src/slow_blackbox.py`（只读 import，不改 exp31）；数据/场来自 `exp30`；product 未改。
>
> **结论（先看）**：
> 1. 整弦自主 tick 已非 no-op：quiet / meditation / auto 无消息 400 tick × 3 seed，fast 幅度/慢迹/相位/换手在演化，slow h/phase 在漂移；**重启（同进程 + 跨进程新进程）逐位一致**（sha256 相同）。
> 2. **raw p_speak 已两极**：quiet raw mean **0.0197**（high-conf 0.991 / mid 0.000 / 熵 0.129）；meditation raw mean **0.9825**（high-conf 0.9825 / mid 0.0067 / 熵 0.076）；auto raw mean 0.9415（high-conf 0.9775 / mid 0.0092）。effective（gain=3）quiet 0.00006 / med 0.9894（high-conf 0.9942 / mid 0.0025）——raw 已分开，不是靠 gain 制造；但 **raw 校准（ECE/Brier）没有真值标签可算，P1 只做分布/候选自洽，P2 召回头再训校准**。
> 3. **候选/链/冷却**：quiet **10/1200 = 8.33/1000t**（chains mean 1.0 / max 1）；meditation **78/1200 = 65.0/1000t**（chains mean 3.55 / max 5；间隔 mean 15.55 / median 15）；auto **77/1200 = 64.2/1000t**（chains 3.5/max 5）。不再 180/180 自燃；软耐火（floor .02, τ 40）+ 软链预算（chain_max 2.0, gap reset 24）连续衰减，无硬阈值/硬切。
> 4. **seeded / after-message 与 quiet 拉开**：seeded（消息后 quiet 112 tick）raw mean **0.0827**（quiet 0.0197 的 4.2×）、候选 **14.88/1000t**（quiet 8.33 的 1.79×）；after-message（消息 tick+8）raw mean **0.6805**、候选 **4/27 ≈ 148/1000t**；raw 按 tick 衰减 0.898→0.782→0.740→0.694→0.659→0.618→0.599→0.580→0.556（t0..t8），候选率 t0 0.667 → t8 0；消息 echo（slow event aftereffect τ=24）自然衰减，不是硬开关。
> 5. **消息 vs 自思软竞争**：quiet 自思态 P(msg wins)=**0.978** [0.977,0.981] normal / **0.910** short / **0.697** empty；meditation 自思态 **0.960** / **0.844** / **0.550**；P(self continues)=1−P_msg（0.022/0.090/0.303；0.040/0.156/0.450）；delay 均值 1.0–1.5 tick，normal delay>1=0%，empty quiet 25%、empty med 50%；无硬 100%/硬打断/硬抢占；消息 drive 以 P_msg 软加权并叠加 3× 事件 boost，自思以 (1−P_msg) 软保留。
> 6. **slow_mod → fast 有可测差异**：同一编码后 fast 状态、同步 120 tick（3 seed）——quiet_active：a_mean **0.255** / a_top **0.330** / a_pos **0.241** / s_mean 0.627 / p_speak raw **0.0588**；med_active：a_mean **1.591** / a_top **1.756** / a_pos **1.590** / s_mean 1.168 / raw **0.9965**；med_neutral（slow_mod 置 1，仅保留 fast 冥想）：a_mean **0.581** / a_top **0.701** / raw **0.4655**；med_fast_med_off（slow 仍 med，但 fast 冥想关）：a_mean **1.535** / raw **0.9926** → slow 调制（gain_a/trigger_bias/med_I 等）贡献了绝大部分差异；fast 冥想本身贡献较小（1.535→1.591）。`slow_mod` 值：quiet gain .956/noise 1.517/med .948/attn 1.036/swap 1.50/tb −0.601；med gain 1.730/noise .807/med 1.772/attn 1.659/swap .828/tb 1.044。
> 7. **quiet 换手 > med**：autonomous 400t×3 seed：quiet swaps **[7, 3, 0]**（合计 10）vs meditation **[0,0,0]** vs quiet_no_swap **[0,0,0]**；quiet_no_swap 对照同时把 raw mean 从 .0197 降到 .0139（换手贡献一部分自发涨落），C/幅度在 slow_to_fast 中 quiet 与 med 差异明显（该 120t 臂 swaps=0，属采样随机；换手结论以 autonomous 与 no_swap 对照为准）。
> 8. **缺口如实**：① raw 校准无真值（P1 只有分布/自洽，P2 训召回头 + ECE/Brier）；② P1 候选抽样用 raw（effective 仅报告；若用 effective 由于 gain 把低 raw 压到 ~0，候选会接近 0——不拿 gain 冒充校准）；③ seeded 的 raw high-conf 0.786 / mid 0.092（过渡态中段偏高，为 P2/P3 要压的）；④ 干扰代价、longtail 早降+平尾、RIF 等旧项见 `P1_MECHANISMS.md`（未达/部分/PENDING，不在此重复宣称）；⑤ 链长观测 400t（满足 200–1000t 下限），长程 1000t 多 seed 与真实候选→发送链（P2+）尚待；⑥ `med_fast_med_off` 只做了 120t 单组对照；⑦ 未做 slow→fast 的可学映射（P1 为固定映射；P2 随 slow soft-token 头/小映射学）；fast→slow 反馈未做（PENDING）。

## 1. 实现（`src/string_coupled_p1.py`，CPU，约 0.6s/400tick 每 seed）

每 tick：
1. **slow 黑盒**（只读 import exp31）：`quiet_idle` / `meditation` / `auto` 自主 tick，或消息事件 `step_message(text=...)`（light features，不含 Qwen）；状态 h/phase/prev_h/tick/rng_state 可保存。
2. `slow_mod`（6 维软量，exp31 输出）：`gain_a`（幅度增益，[0.5,2]）、`noise_amp`（OU 涨落倍率）、`med_I`（冥想强度倍率）、`attention_temp`（注意力锐度倍率）、`swap_rate`（换手率倍率）、`trigger_bias`（[-1.5,1.5] 触发偏置）；**无事实/内容/token 注入**。
3. `slow_mod → fast`（软乘子，不改 fast 权重/标签）：
   - `kappa ← kappa0·gain_a`；`sigma_a ← sigma_a0·noise_amp`；`med_I ← med_I0·mod.med_I`（消息 tick 再乘 `0.5+0.5(1−P_msg)` 软自思延续）；`beta_C/beta_sem/beta_a ← 基数·attention_temp`；`swap_p0 ← swap_p0_0·swap_rate`（0.35×[0.5,2]）。
4. **fast 场**（`fast_field_p1.FastFieldP1`）：无消息 tick = 无外驱 `ext=None`，quiet 时 `meditation=False`、med/auto 时 True；幅度 a / 慢迹 s / 相位 φ/ψ / OU 噪声 / 饱和 / 注意力 / 冥想相位重合 / 换手（bond swap）照常演化；消息 tick = `ext = cue_strength·gain_a·cue_match·P_msg·3.0`（3× 事件 boost，单 tick），并保持软冥想延续。
5. **触发**：`salience = {a_top(前三节点均值), a_mean, attn_peak, med_mean, phase_coh, turnover, event_strength, trigger_bias, slow_mod..., message_echo}`。
   **raw logit**（归一化陡峭显著性）：
   ```
   a_t=(a_top−0.75)/0.35; tb_t=trigger_bias/0.8; at_t=(attn_peak−0.65)/0.25;
   md_t=med_mean/0.15; ch_t=(phase_coh−0.40)/0.20; ec_t=message_echo/0.4
   logit = −1.5 + 1.8·a_t + 1.0·tb_t + 0.3·at_t + 0.5·md_t + 0.3·ch_t + 2.6·ec_t
   raw p_speak = sigmoid(logit);  effective_gate = sigmoid(gain·logit) (gain=3.0)
   ```
   `message_echo`：消息事件 `event_strength` 写入（取 max），随后每 tick 乘 `exp(−1/24)` 自然衰减（无硬开关）。
   候选采样：`p_cand = raw p_speak · refractory(t) · chain_budget(chain_len)`，用耦合 RNG Bernoulli 采样；**reference/cooldown 连续**：`refractory = floor + (1−floor)(1−exp(−Δt/τ))`，floor=0.02，τ=40；`chain_budget = 1/(1+exp((chain_len−2.0)/0.6))`（链长 0→~0.97，2→0.5，4→~0.04，永不为 0）；连续候选间隔 >24 tick 时 chain_len 归 0（软重置）；**无硬阈值 / 无 clip / 无硬 top-k**。
   候选只是“自发候选事件”，不等于实际发送；实际发送/Qwen 属 P2+；P1 不生成文本。
6. **消息 vs 自思软竞争**：
   ```
   msg_salience = 0.5·field_match(mean top-3 cue_match, 归一) + 0.5·min(1, n_content/6)
   self_salience = min(1, a_top/1.2)
   logit_comp = 1.2 + 3.2·msg_salience − 1.0·self_salience
   P(msg wins)=σ(logit_comp); P(self continues)=1−P; delay ~ 1+Geometric(P) (cap 12, soft)
   ```
   消息 drive 乘 P_msg；自思/冥想 soft 权重 `(0.5+0.5(1−P_msg))`；无硬中断。
7. **持久化**：`state_dict` 含 fast 全状态（C,a,s,φ,ψ,ou,ou_s,r,partners,swaps RNG…）、slow_state（h,phase,prev_h,rng_state,tick…）、耦合 RNG（候选采样/延迟）、日志（p_speak_log/candidate_log/message_log）、message_echo、chain 状态；`save/load` pickle；`clone` deepcopy。

## 2. 诊断协议与结果（`src/run_p1_coupled_diagnostics.py` → `results/p1_coupled_trigger.json`, `p1_coupled_traj.json`；日志 `logs/p1_coupled_diagnostics.log`）

场：9 节点受控场景（`今年/上海` 对 + `名字/焦虑` 对 + 5 个干扰/竞争词；C0：对边 .60/.55，干扰边 .08，竞争边 .15/.25）；嵌入=Qwen 输入 embedding 子表（不加载 Qwen）；labels 只用于内容保持探针，**不进入 slow/trigger**。共 3/4 seeds；CPU 总耗时 23.8s。

### 2.1 四类 p_speak 分布（raw 与 effective；high-conf = p≤.1 或 ≥.9；mid = [.3,.7]）

| 条件 | ticks×seeds | raw mean | raw high-conf | raw mid | raw 熵 | eff mean | eff high-conf | eff mid | eff 熵 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **quiet_idle** | 400×3 | **0.0197** | 0.9908 | **0.0000** | 0.1291 | 0.00006 | 1.0000 | 0.0000 | 0.0008 |
| quiet_no_swap（对照） | 400×3 | 0.0139 | 1.0000 | 0.0000 | 0.1024 | 0.00001 | 1.0000 | 0.0000 | 0.0001 |
| **meditation** | 400×3 | **0.9825** | **0.9825** | **0.0067** | 0.0764 | 0.9894 | 0.9942 | 0.0025 | 0.0061 |
| **auto** | 400×3 | 0.9415 | 0.9775 | 0.0092 | 0.2497 | 0.9785 | 0.9925 | 0.0033 | 0.0092 |
| **seeded**（消息后 quiet 112t） | 112×3 | **0.0827** | 0.7857 | 0.0923 | 0.2902 | 0.0371 | 0.9137 | 0.0417 | — |
| **after-message**（消息 tick+8） | 9×3 | **0.6805** | — | — | — | 0.8507 | 0.4444 | — | — |

- 说明：quiet/med/auto 的 raw 分布接近 0 或 1（raw 自身已两极，不靠 gain）；seeded 是过渡态（消息后 112t 内由高衰减到 quiet，含 9% 中段，属 P2/P3 需压的项）；after-message 是短窗（9 tick）均值。
- **seeded vs quiet**：raw mean 0.0827 vs 0.0197（4.2×）；候选 14.88 vs 8.33/1000t（1.79×）；after-message 候选 148/1000t。
- **after-message raw 衰减曲线**（t=0 消息 tick → t=8；3 seeds）：0.898, 0.782, 0.740, 0.694, 0.659, 0.618, 0.599, 0.580, 0.556；候选率：0.667, 0, 0.333, 0, 0, 0, 0.333, 0, 0。
- raw 校准缺口：P1 没有“真实应触发”标签，ECE/Brier 不可证；high-conf/mid 是分布指标，不等同校准；P2 召回头/触发头训练 + 标签才能做真校准（PENDING）。

### 2.2 候选/间隔/链长/冷却（raw 采样；effective 仅报告）

| 条件 | 候选数 | /1000 tick | 间隔 mean | 间隔 median | 链长 mean | 链长 max | 链分布（合并 seeds） |
|---|---:|---:|---:|---:|---:|---:|---|
| quiet_idle | 10 / 1200 | **8.33** | 75.0 | 53.0 | 1.00 | 1 | [1]×10 |
| quiet_no_swap | 11 / 1200 | 9.17 | 122.6 | 89.0 | 1.00 | 1 | [1]×11 |
| meditation | 78 / 1200 | **65.0** | 15.55 | 15.0 | **3.55** | **5** | 以 2–5 为主（见 JSON chain_lengths） |
| auto | 77 / 1200 | 64.2 | 15.72 | 15.0 | 3.50 | 5 | 2–5 |
| seeded | 5 / 336 | 14.88 | — | — | 1.25 | 2 | 1–2 |
| after-message | 4 / 27 | ~148 | — | — | — | — | 消息 tick/2/6 有候选 |

- 不再每 tick 触发（med 6.5% tick），不再是 180/180 无限链；quiet 仍非零（~8/1000t，floor=.02 软耐火保留小概率）。
- 软耐火：`refractory(Δt)=.02+.98(1−e^{−Δt/40})`；链预算：`1/(1+e^{(L−2)/.6})`；候选后链长 +1，间隔>24 tick 归 0；无硬阈值/clip。
- 300–1000 tick 长程、链内重复/发散/回到安静统计：本轮 400t×3；长程 1000t 多 seed 与“真实发送/冷却预算”P2+ 待做（PENDING）。

### 2.3 消息 vs 自思软竞争（normal 3 问 / short 3 短句 / empty；4 seeds；quiet vs meditation 自思态）

| 自思态 | 消息类 | P(msg wins) mean [min,max] | P(self continues) | delay mean | delay>1 率 | msg_sal | self_sal |
|---|---|---:|---:|---:|---:|---:|---:|
| quiet | normal | **0.978** [0.977, 0.981] | 0.022 | 1.00 | 0.00 | 0.932 | 0.368 |
| quiet | short | **0.910** [**,**] | 0.090 | 1.00 | 0.00 | ~0.34 | 0.368 |
| quiet | empty | **0.697** [0.685,0.722] | 0.303 | 1.25 | 0.25 | 0.0 | 0.368 |
| meditation | normal | **0.960** [0.959, 0.961] | 0.040 | 1.00 | 0.00 | 0.932 | 1.000 |
| meditation | short | **0.844** [0.828, 0.868] | 0.156 | 1.00 | 0.00 | ~0.34 | 1.000 |
| meditation | empty | **0.550** [0.550, 0.550] | 0.450 | 1.50 | 0.50 | 0.0 | 1.000 |

- 正常消息 P(msg wins) 0.96–0.98（高但<1）；短消息/空消息更低；自思态高（meditation）时 P 下降；delay 分布：normal 基本立即（delay>1=0%），empty 可延迟 1–数 tick（mean 1.25–1.50）；无硬 100%/硬抢占。
- 竞争公式/软 drive 见 §1.6；P1 未把“实际发送/链长预算”接入（P2+）。

### 2.4 slow_mod → fast 调制 & 内容保持（同一编码 fast 状态，120 tick，3 seeds）

| 臂 | a_mean | a_top | a_pos（fact/rel 节点 1,8） | s_mean | swaps | C_01/C_78 | p_speak raw mean | eff mean | top8 保留 pos |
|---|---:|---:|---:|---:|---:|---|---:|---:|---:|
| quiet_active_slow | 0.2553 | 0.3295 | 0.2407 | 0.6271 | 0 | .60/.55 | 0.0588 | 0.0121 | 1.000 |
| med_active_slow | **1.5911** | **1.7555** | **1.5895** | 1.1681 | 0 | .60/.55 | **0.9965** | 1.000 | 0.833 |
| med_neutral_slow（slow_mod=1） | 0.5806 | 0.7008 | 0.5176 | 0.7089 | 0 | .60/.55 | 0.4655 | 0.5395 | 0.833 |
| med_fast_med_off（slow med，fast 冥想关） | 1.5351 | 1.7068 | 1.5233 | 1.1685 | 0 | .60/.55 | 0.9926 | 1.000 | 0.833 |

- slow_mod 值（末态均值）：quiet `gain_a .956 / noise 1.517 / med_I .948 / attn 1.036 / swap 1.500 / tb −.601`；med `1.730 / .807 / 1.772 / 1.659 / .828 / +1.044`。
- 差异来源：slow_mod 主导（quiet→med a_mean 0.255→1.591；neutral→med 0.581→1.591；fast 冥想自身仅 1.535→1.591）；attention/幅度/触发偏置同向。
- 内容探针（仅作机制级）：slow 只接收文本 light features/状态，不接收 labels/fact 字符串；slow_mod 只 6 个标量；同 fast 输入下，top-8 幅度集合 Jaccard：med vs neutral **0.778**、quiet vs neutral **0.778**；事实/相关节点 top-8 保留 0.833–1.0。无“slow 注入事实”通路；但 slow_mod 改变场分布会改变 top-8 排序（Jaccard<1），**内容保持的严格语义/泄漏探针（问句级）留 P2**（PENDING）。
- 换手：autonomous 400t quiet swaps [7,3,0] > med [0,0,0]；quiet_no_swap [0,0,0]；本表 120t 臂全 0（采样随机），故换手结论以 §2.1 的 400t 对照为准。

### 2.5 重启一致（同进程 + 跨新进程）

- 同进程（`results/p1_coupled_trigger.json` → restart）：`quiet_med_messages`（消息/冥想/候选混合，92 tick）与 `auto`（消息+auto，81 tick）：**all_exact_equal=True**；fast 数组 max|diff|=0；slow h/phase diff=0；fast/coupled RNG state 相等；slow rng 相等；p_speak_log/message_log/candidate_log 全部相等。
- **跨新进程**（`src/p1_restart_crossproc.py --phase pre` 然后另起 python `--phase post`；`results/p1_restart_crossproc.json`）：
  - 存盘 state 47,524 B；保存态 sha256 `9423b31e…`（pre 读回相等 true）；
  - 新进程加载后继续同一 schedule（消息×2、quiet/med/auto）最终 sha256 **`cf26dba559f9f83b…`** = 原进程继续最终 sha256 **`cf26dba559f9f83b…`**；`state_digest_equal=true`、`final_digest_equal_cross_process=true`；tick 66→138、candidate 4→9、message 1→3 一致。
  - sha256 覆盖 fast 全数组、slow h/phase/prev_h、slow tick 计数、fast/coupled RNG state、p_speak/candidate/message logs。
- 说明：跨进程 schedule 中 swaps=0（此场 138 tick 内未触发换手）；带换手的重启逐位一致另见 `results/p1_diagnostics.json` → controlled.restart（swap_on 场景 swaps=1，fast 数组/RNG/swap_log 全等；上一版）与 `p1_extra.exp_restart`（重启动作包含 swap 路径，swap_on 场景 swaps≥1；见最终 `p1_diagnostics.json`）。

## 3. 对照/消融一览

- `quiet_no_swap`（swap_p0=0）：swaps [0,0,0]（vs quiet [7,3,0]）；raw mean .0139 vs .0197；说明自动换手贡献一部分自发挥动，但 quiet 低触发不依赖换手。
- `med_neutral_slow`（slow_mod 置 1）：a_mean .581 vs med 1.591；raw .466 vs .997 → slow_mod 是 med 高幅度/高触发的必要条件。
- `med_fast_med_off`（fast 冥想关、slow 仍 med）：a_mean 1.535 vs 1.591；raw .993 vs .997 → 在 slow med 状态下 fast 冥想项贡献小（slow 的 gain/trigger 是主因）；单独 fast 冥想（neutral 对照）有一定作用（.466 vs quiet .059，其中还含 slow med 的 tb=0 与 med 参数 neutral）。
- 消息正常/短/空与自思 quiet/med 的 2×3 对照见 §2.3。
- 未做：no-attention、slow 完全冻结（除 neutral 外）、p_speak 的随机/常数基线（可作为 P2 前补；PENDING）。

## 4. 局限 & PENDING（不冒充）

1. **p_speak 是启发式未训练函数**；quiet/med/auto 的 raw 分布两极了，但没有“真实应触发”标签，**raw 校准（ECE/Brier）未验证**；seeded 过渡态 raw mid 9.2%、eff mid 4.2%；P2 需用召回头/触发头 + 候选标签训练并报校准。
2. **候选 ≠ 实际发送**：P1 只做候选采样与软链预算；链内重复/发散、发送冷却、消息到达后实际自思链中断/恢复、Qwen 生成均未做（P2+）。
3. **slow→fast** 目前是 exp31 固定映射；P2 才学小映射/门控；fast→slow 反馈未接（PENDING）。
4. 场规模小（9 节点受控场；非真实对话 100+ 节点）；400 tick×3 seeds；链长/间隔统计样本小（quiet 10 候选），置信区间未做（P2 前可补 bootstrap）。
5. 内容保持只做 top-8 幅度 Jaccard/pos 保留；未做“同内容不同 slow 状态的生成内容保持”（需 Qwen，属 direct 阶段，P2+）。
6. 干扰代价 / longtail 早降+平尾 / RIF / 真 savings 等旧项见 `P1_MECHANISMS.md` §缺口：部分未达/负结果/PENDING；**不因耦合通过而宣称这些已完成**。
7. 换手在 slow_to_fast 120t 臂中为 0（随机采样）；quiet>med 由 400t autonomous 与 no_swap 对照支撑；更长多 seed 复核留 P2/P3。
8. `quiet_no_swap` 的 raw mean 反而更低（.0139 vs .0197），说明换手给 quiet 带来少量额外涨落；not harmful，但与“no_swap 更低触发”一致。

## 5. 复现

```powershell
cd D:\SurgeMind\experiments\exp30_fast_field_recall
$py = D:\SurgeMind\.venv\Scripts\python.exe
$env:PYTHONIOENCODING='utf-8'; $env:TOKENIZERS_PARALLELISM='false'
& $py -X utf8 -u src\run_p1_coupled_diagnostics.py      # ~24s CPU; -> results/p1_coupled_trigger.json, p1_coupled_traj.json
& $py -X utf8 -u src\p1_restart_crossproc.py --phase pre
& $py -X utf8 -u src\p1_restart_crossproc.py --phase post   # 另起进程; -> results/p1_restart_crossproc.json
```
不加载 Qwen、不训练 MLP、不生成文本；GPU 未使用。
