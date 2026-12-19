# exp6 阶段报告：把 exp4 的手调局部规则神经化（最小闭环 + 失败分析）

- 日期：2026-12-18（15:35 暂停落盘；18:00 后由根代理继续）。
- 状态：**最小闭环跑通（离线蒸馏/训练、checkpoint 保存加载、无梯度运行时、同协议评估、扩容基准）；但“神经化能改善手调难题”在本轮只得到部分支持：idle 与消息唤醒改善/保持，seeded 冥想点火、平滑遗忘、行为训练稳定性均未达成。**
- 范围：`experiments/exp6_neural_field/`；只读 exp4 数据/代码；未修改 exp4/exp5/docs 或旧 run。数据固定 v0 128 token（未用 v1 512：lead 的 criticality 结论显示 512 在旧参数下 idle 自燃且 70–120 ms/tick）。
- 最终交付 checkpoint：`runs/neural_field.pt`（6835 参数，`stage=distill_gateoff_safe`，详见 §6/§8）。热档消融：`runs/neural_field_mult1.pt`。

## 1. 结论先行（TL;DR）

1. **离线/运行时边界 100% 守住**：梯度、Adam、backward、可微 mean-field swap 只出现在 `tools/train_distill.py` 与 `tools/train_behavior.py`；运行时 `src/runtime.py`、`tools/eval_neural.py` 全程 `no_grad`，`swap_mode="hard"` 离散 Bernoulli，无 optimizer；`smoke.py` 与 `eval_neural.py` 均对参数做前后哈希比对，`params_unchanged=True`、`any_param_grad=False`（见 §3）。
2. **最小闭环可用**：5 类手调规则（注意力 pair 打分/软门、冥想重合+增益、快层 drive、慢层 L3 写入/时间常数、开口/回忆软门、swap hazard）全部换成共享小网络的局部规则；模型 6835 参数（预算 0.726B 的 0.00094%）；离线蒸馏 16.3 s 收敛；checkpoint 可加载、可复现、可保存/恢复状态；接口见 §8 与 `README.md`。
3. **最终 safe 档 vs exp4 手工基线（同协议、8 seeds）**：
   - **支持**：idle 明显更安静（mean `p_speak` .089 vs .184；过 0.9 的 seed **0/8 vs 5/8**；采样开口 tick 77/900 vs 168/900）；正文消息 8/8 `p_speak=.99`、wake latency 0、top1 全部落入消息簇；打断后同样 8/8 即时接管；遗忘出现明确长 lag 下降（r75−r4800 **.856 vs −.148**，Spearman **−.832 vs +.051**，多 seed 平均 CV **.172 vs .512**，单调违例 1 vs 5）；ping 在冥想中抢 top1 1/8 vs 2/8。
   - **未达成/变差**：seeded 点火 **0/8 过 0.9**（exp4 1/8；mean max p .135 vs .572）；遗忘**不平滑**（相邻 lag 平均绝对变化 .302 vs .115；1200 处反弹 .643）；review 均值 boost .177 vs .232；ping(idle) 抢 top1 3/8 vs 2/8；空闲平均幅度 .706 vs .605。
   - 热档（mult=1.0）：seeded mean max p 升到 **.756**（exp4 .572，仍 0/8 过 .9），但 idle mean `p_speak` 回到 **.399**、4/8 过 0.9 → **仍是无解的 tradeoff**。
4. **行为训练两次均失败**（归档保留）：一次（旧架构，30 步）与一次（当前架构，20 步，idle-heavy 损失）都把 seeded 推到 8/8 过 .9，同时把 idle 也推到 8/8 过 .9，并把 hazard 压到接近 0（swaps 0.67/run、遗忘曲线平坦 ~.98、review boost ~0）。根因不是“少调一个参数”，而是（a）128 token 随机相位下 `P(cosφ>0.86)≈17%`，per-token 相干与 top-k 相干和 seeded 簇高度重叠，模型很容易用全局提高 med 增益来降低 seeded loss；（b）训练仅 20–30 步、Adam 步长相对 skip 权重尺度（40/50/25/14.3）太小，学到的改动集中在少数快速方向；非相干特征路径没有学到足够分离。（c）hazard 与 recall 由同一条遗忘损失牵引时，模型选择“不换手 → recall 恒高”的退化解。
5. **扩容**：参数量从 6.8k 到 681k（hidden 32→512）都在预算零头（≤0.094%）；延迟 B=8 0.72→3.52 ms/tick/seed、显存 51→566 MB；训练代理峰值 148→1526 MB。**建议成品默认 hidden=64/local_hidden=48（22k 参数），上限 128/96（80k）**；S3/S4 需要配合学出来的路由/抗 hub 归一化再启用，单纯加宽在当前损失下会放大 idle 自燃风险。预算主体应留给读出头/适配器/Qwen 接口。

## 2. 设计：保留路线精髓，神经化哪些手工规则

骨架直接沿用 exp4（未改控制方程）：快层 `(a_i,φ_i)`、慢层 `(s_i,ψ_i)`；`da=-λ(a-a_rest)+drive+med+ext-μ·relu(a-a_soft)²+OU`；`ds=-decay_i(s-s_rest)+write_i-μ_s·relu(s-s_soft)²+噪声`；相位 `ω0+ω_a·a`（幅度↑频率↑）；`meditation=True` 时才有 `med_i=Σ_j α_ij·ov_ij·gain_ij·mult_i`；`ext` 是唯一外部抬升；低幅/弱关联 bond swap 用学出来的 hazard 做 Bernoulli；开口/回忆是 floor=.01、ceil=.99 的软门，无硬 `a>T`。训练用 mean-field 松弛 swap，评估用离散 Bernoulli bond swap。

网络结构（`src/neural_field.py`，`FieldConfig(hidden=32, local_hidden=24)`）：

- **共享 pair 主干**：16 维 pair 特征 `[C,S,edge,a_i,a_j,s_i,s_j,cosφ,cosψ,dist,zdeg_i,zdeg_j,zcount_i,zcount_j,deg_i,deg_j]` → `16→32→32`（SiLU）→ 4 个头：
  - attn 头 + attn 线性 skip（9 维）+ 可学 token 偏置 `qb,kb` → `α=softmax(logits)`；
  - med_ov 头 + 线性 skip（8 维）→ `ov_ij`；med_gain 头 + skip（7 维）→ `gain_ij`；
  - hazard 头 + 线性 skip（16 维）→ `logit p_ij`。
- **冥想相干门**（新增结构，针对 lead criticality 结论）：`coh_i=Σ_j α_ij ov_ij`；`coh_nb_i=Σ_j α_ij ov_ij coh_j/(coh_i+ε)`（对齐邻域的相干度）；`coh_mix=½(coh+coh_nb)`；`cgate_i=σ((coh_mix-c)/w)`；`med_mult_i=softplus(b + a·cgate_i + residual_i)`（`c,w=softplus(raw),a,b` 及 residual MLP 全部可学）。初始 `c=.33,w=.07,a=2.6,b=-.45` 是“只有互相相干的簇才抬升”的归纳偏置；`mult` 期望把 seeded 与 idle 分开（失败分析见 §7）。
- **局部头**（每个 token，输入 `[a,s,coupling,zdeg,zcount,coh]` → `6→24→24→1` + 线性 skip）：
  - drive：`gain_i=softplus(...)`，`drive_i=coupling_i·gain_i`；
  - 慢层：`decay_i=softplus(...)`，`write_i=w_gain·σ(write_raw)-w_base`（`w_gain/w_base` 可学）；
  - 开口/回忆门：`p=floor+(ceil-floor)σ(logit)`。
- **swap**：`p_ij=σ(hazard_logit_ij)`。评估：`_hard_swaps` 逐事件选随机邻居交换 bond 权重（exp4 操作化；8 次尝试上限，自环/重边跳过）；训练：`_soft_swaps` 用 `A_ik=-R_ik C_ik·Σ_j P_ij+Σ_j P_ij R_jk Ew_j`、`ΔC=A+Aᵀ` 的 mean-field 期望（总边权守恒；仅梯度训练用；推导与一维 Monte Carlo 对照见 `neural_field.py` 注释）。**诚实标注**：mean-field 忽略了 exp4 的“p==j/q==i/已有边则重试”约束，swap 率与 bond 选择是近似，不是精确松弛；因此训练/评估 swap 分布存在 gap。
- **warm start**：线性 skip 初始化到 exp4 手工式对应系数（attn `6·edge−6.2+3C+1.5S+1.5a_j+.525s_j`；med ov `40cos−34.4`；med gain 使 softplus≈0.5；hazard `−5.52−1·(a_i+a_j)−5·(s_i+s_j)−.8(deg_i+deg_j)−3·edge`；drive `softplus(.8a+1.9)`；decay≈.008；write≈`.5σ((a−1.2)/.07)−.0017`；speak `50a−55`；recall `25a−21.25`）。这是**初始化**，之后所有 skip/MLP/偏置都参与训练；最终推理没有 exp4 公式。

蒸馏（`tools/train_distill.py`）从 exp4 只读轨迹采集 2100+ 状态（idle/seeded/message/ping/forget 混合），对 9 个局部规则目标做回归/KL（权重：attn 1.0、ov .5、gain .2、drive 1.0、decay .2、write 5.0、speak .02、recall .02、hazard .10），batch 16、200 步、lr 2e-3 cosine、AdamW。**这是局部规则 warm start，不是“监督训练外挂预测器再冻结”**：蒸馏后所有参数继续由行为/机制约束更新；行为训练用 BPTT 过短 rollout + mean-field swap，从不在运行时发生。

## 3. 离线训练 vs 运行时更新（硬边界与代码位置）

| | 离线（仅此两处有梯度/优化器） | 运行时 / 评估（无梯度、无优化器、无在线反传） |
|---|---|---|
| 入口 | `tools/train_distill.py`、`tools/train_behavior.py` | `src/runtime.py`、`tools/eval_neural.py`、`tools/eval_baseline.py`、`tools/smoke.py` |
| 代码标志 | `loss.backward()`、`torch.optim.AdamW`、`swap_mode="soft"`、`use_checkpoint=True` 只在这些训练路径；`exp4_reference.py` 仅被 `train_distill.py` 导入 | `eval_neural.py` 启动即 `torch.set_grad_enabled(False)` 并断言；`runtime.py` 每个入口 `@torch.no_grad()`；`swap_mode="hard"`；不 import `exp4_reference`；`NeuralField` 自身无 optimizer/无 buffer 优化器/无 target 网络 |
| 更新内容 | 局部规则参数（pair 主干/头、局部头、相干门、hazard）；**不训练下一轮预测器、不冻结推理** | 新消息/冥想只做 `ext` 注入 + 一次前向状态演化；慢层 `s`/`ψ` 是可学习参数的局部慢状态（L3），不是每消息反传；无任何参数更新 |
| 自检 | `smoke.py` `offline_grad_check`：8 tick soft rollout，63 个参数得到有限非零梯度（grad norm .02215），Adam 后 57 个参数变化；loss .030364 | `results/smoke.json`（记录于 mult=1 同架构 checkpoint）：`all_grad_disabled=true`、`any_param_grad=false`、`params_unchanged=true`、`optimizer_constructed=false`、`model.training=false`；`results/neural_field.json` 的 `runtime_check`（safe 最终档）：`params_unchanged=true`、`any_param_grad=false`、`optimizer_constructed=false`；`eval_neural.py` 用 `param_hash` 前后 SHA-256 比对 |
| 说明 | 训练时 `use_checkpoint=True` 只为省显存（T=140、B=4 不用时峰值 6.99GB；用后 133MB；梯度检查 30 tick/B=2 仅多 1.85× 时间） | **smoke 的 runtime 轨迹是在 mult=1 同架构 checkpoint 上录的**（15:28，早于 15:31 的 safe 标定）；因 15:35 暂停未重跑 smoke；safe 档的无梯度自检由 `neural_field.json` 覆盖。18:00 后建议先 `python tools/smoke.py --ckpt runs/neural_field.pt` 重录一次（~25s）。 |

`runs/neural_field.pt` 的最终“safe”标定：关闭相干门（`coh_gate_amp=base=0`、residual 清零），令 `med_token_bias=-0.05` → `med_mult=softplus(-0.05)=0.668`。**这是手工全局标定（一个标量），不是学出来的**；选它的依据是 `runs/probe_medscale.txt`：mult 0.263→idle/seeded 全 0.01（死场）；0.474→idle .01–.04 / seeded ≤.06；0.598→idle .01–.12 / seeded ≤.19；0.798→idle .10–.41 / seeded ≤.74；1.0→idle .25–.63 / seeded .57–.89。0.668 是“idle 基本压住 + message 仍 8/8 唤醒”的折中；seeded 因此更弱。报告不把 safe 档的 idle 改善归功于训练。

## 4. 原始数字：最终 safe 档 vs exp4 vs hot 消融

完整表见 `results/comparison.md`、`results/comparison_mult1.md`；原始逐 seed 见 `results/baseline_exp4.json`、`results/neural_field.json`、`results/neural_field_mult1.json`。8 seeds（forget/review 6 seeds）；协议见 README。

### 4.1 idle / seeded / message / interrupt / ping

| 指标 | exp4 手工 | exp6 safe（最终） | exp6 hot（mult=1） |
|---|---:|---:|---:|
| idle: mean `p_speak`（8 seed 均值） | 0.184 | **0.089** | 0.399 |
| idle: max `p_speak`>0.9 的 seed 数 | 5/8 | **0/8** | 4/8 |
| idle: 采样开口 tick /900 | 167.6 | **77.2** | 359.2 |
| idle: mean `max_a` / `mean_a` | 1.115 / 0.605 | 1.107 / 0.706 | 1.148 / 0.918 |
| seeded: 点火成功（max p>0.9） | 1/8 | 0/8 | 0/8 |
| seeded: mean max `p_speak` | 0.572 | 0.135 | **0.756** |
| seeded: mean `max_a` | 1.097 | 0.973 | 1.125 |
| seeded: top1 在种子簇 | 1/8 | 0/8 | 1/8 |
| message: mean `max_a` after | 2.126 | 2.077 | 2.104 |
| message: seeds max p>0.98 | 8/8 | 8/8 | 8/8 |
| message: wake latency 均值 | 0.00 | 0.00 | 0.00 |
| message: top1 在消息簇 | 8/8 | 8/8 | 8/8 |
| interrupt: `max_a` before→after | 1.065→2.069 | 0.943→2.031 | 1.096→2.101 |
| interrupt: `max_p` before | 0.413 | 0.091 | 0.563 |
| interrupt: wake latency after / top1 在消息簇 | 0.00 / 8/8 | 0.00 / 8/8 | 0.00 / 8/8 |
| ping(idle): ping 抢 top1 | 2/8 | 3/8 | 1/8 |
| ping(seed): ping 抢 top1 | 2/8 | 1/8 | 0/8 |
| ping(seed): 种子簇守 top1 | 0/8 | 0/8 | 0/8 |

读法：

- **idle 被显著压住**是 safe 档的真实收益（0/8 vs 5/8；mean_p .089 vs .184），但部分来自全局冥想乘子 0.668 的手工标定 + 蒸馏后的局部规则，不是训练成果；代价是 seeded 更弱。
- **正文消息的峰值/唤醒/top1 优先级在全部档位都稳**：`max_a≈2.0–2.1`、p=.99、wake=0、8/8 在消息簇；打断场景 8/8 立即被消息组接管，说明“正文消息 > 冥想”的硬次序保持。
- **seeded 是核心失败**：safe 档 mean max p 仅 .135；hot 档均值 .756（比 exp4 .572 高、分布更均匀，逐 seed .568–.886），但仍 **0/8 过 .9**，且 idle 同时被点燃（4/8、mean_p .399）。exp4 的 1/8 来自极端 seed（seed5 .971）；本实验无任何配置两者兼得。
- **ping**：seed 冥想中 ping 抢 top1 比 exp4 少（1/8 或 0/8 vs 2/8），但 top1 仍不在种子簇（0/8，与 exp4 一致）→ 与 lead 的 criticality 结论一致：种子簇不是峰值，注意力列和向 hub 汇聚。

### 4.2 遗忘（7 cue × 3 伙伴，lags 75..4800，6 seeds）

| lag | 75 | 150 | 300 | 600 | 1200 | 2400 | 4800 | 单调违例 | 平均步长 | r75−r4800 | Spearman | 平均 CV | swaps/run |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| exp4 手工 | .481 | .590 | .319 | .354 | .379 | .425 | .628 | 5 | .115 | −.148 | +.051 | .512 | 32.7 |
| exp6 safe | .870 | .660 | .567 | .164 | .643 | .091 | .014 | 1 | .302 | **+.856** | **−.832** | **.172** | 21.3 |
| exp6 hot | 同 safe（见下） | | | | | | | | | | | | |

（`meditation=False` 的遗忘协议里 `med` 恒为 0，所以 safe/hot 的遗忘结果逐位相同；这本身是一个干净的对照：遗忘形状完全来自注意力/局部头/慢层/hazard，与冥想乘子无关。）

- **支持**：长 lag 确实单调下降的总体趋势（Spearman −.832，r75−r4800=.856；4800 到 .014；多 seed 方差 CV .172，远低于 exp4 .512）；2400/4800 不再像 exp4 那样反弹到 .63。机制上：伙伴 `partner_a_max` 随 lag 下降（.914→.582，见 `distill_before_behavior.json` 同协议特征），learned recall 门 + 慢层/注意力衰减在长 lag 给出低召回；swap 21.3/run，伙伴边保留 .984（与 exp4 .992 接近，说明下降不是靠把边删光）。
- **失败**：**不平滑**——600 掉到 .164、1200 反弹到 .643、2400 再掉到 .091；`mean_abs_step .302` 比 exp4 .115 大；单调违例 1（1200 反弹）。这是“双峰/门槛”形状：learned recall 门仍然陡（蒸馏目标 w=.04，加上全局幅度在 600–1200 间的波动），伙伴幅度在阈值附近切换；不是类艾宾浩斯平滑长尾。**没有**拿七点曲线做 loss（约束只有：短 lag 锚点、短>长、长 lag 下限、相邻单调 margin、review boost）。
- **review**（6 seeds，reviewed 在 lag/2 追加 ext=6×12）：均值 boost .177 vs exp4 .232；600: .402 vs .438；1200: .017 vs .047；2400: .112 vs .212。方向正确（复习提升）但普遍弱于手工；1200 处几乎无增益（与遗忘曲线 1200 反弹同源）。

### 4.3 其他保留的中间/失败结果

| run | 配置/训练 | idle mean_p / >0.9 | seeded 点火 / mean max p | 遗忘曲线（6 seeds） | 结论 |
|---|---|---|---|---|---|
| `distill_before_behavior.json`（v0 旧架构，5909 参数，local 5 维、无相干特征/乘子；checkpoint 已被后续架构覆盖，仅结果保留） | 250 步蒸馏，无行为训练 | .02–.16 / **0/8** | 0/8，mean .16（max .32） | [.661,.651,.548,.097,.563,.061,.013]，swaps 29.7，CV? | 与最终 safe 类似：idle 静、seeded 弱、遗忘反弹；说明“纯蒸馏≈复制手调困境” |
| `stageA.json`（`archive/stageA_v1_no_cohskip.pt`，旧架构，不可当前代码加载） | 30 步 Stage A（old loss，lr 1.5e-3，T=140/B=4，无 checkpoint），121.8 s，峰值 6.99GB | **.71–.91 / 8/8** | **8/8**，max_a 1.23–1.32 | [.986,.979,.985,.985,.987,.983,.983]，swaps **0.67**，review boost .001 | **失败**：idle 自燃；hazard 塌缩 → 遗忘平坦 |
| `stageA_gateoff.json`（`archive/stageA_gateoff_20steps.pt`，当前架构 gate off） | 20 步 idle-heavy Stage A，lr 3e-3，155.7 s，峰值 133MB（checkpointed） | **.74–.91 / 8/8** | **8/8**，max_a 1.16–1.20 | [.987,.982,.985,.986,.987,.984,.984]，swaps **0.67**，review boost .002 | **失败**：同上去耦失败；行为训练把“冥想乘子/增益”抬高 → idle 也过阈，Hazard 同时学成 0 |
| 当前 `runs/distill.pt` + gate on（init） | 200 步蒸馏，相干门开启（amp 2.6） | **.91–.98 / 8/8** | 8/8，max_a 1.23–1.32 | — | 探针观察到：相干门先把随机 aligned 簇乘大 → 立即自燃；不用于最终交付 |
| Stage B（遗忘训练） | 两次尝试：① `aux` 非标量 bug；② loss 非标量 bug（`grad can be implicitly created only for scalar outputs`） | — | — | — | **未成功产出**（第一次 bug 已修；第二次 bug 修好后因 15:35 暂停未再启动；`runs/train_stdout_B.txt` 为报错记录）。18:00 后可直接重跑：`python tools/train_behavior.py --init runs/distill.pt --stage-a-steps 0 --stage-b-steps 12 --refresh-steps 6 --lr-b 1e-3 --lr-a 1e-3`（checkpointed，约 4–5 min）。 |

诊断探针（`runs/probe_*.txt`，均为短评估，不是训练）：

- `probe_overlap.txt`：把 overlap 门从 `(cos−.86)/.025` 收紧到 `(cos−.95)/.02`，idle mean_p 仍 .5–.9（4 个阈值下）；说明单靠 overlap 更尖不能解决，因为随机相位仍产生可点燃的局部相干。
- `probe_support.txt`：top-6 对齐共现支撑 `Σ C·ov` 在 seeded 与 idle 的分布重叠（th=.95 时 seed mean 2.34/min 1.79，idle mean 1.74/max 2.56）→ 任何 per-token/top-k 静态阈值都不能干净分开。
- `probe_gate.txt`：相干门 amp/base/c 的 8 组组合；amp=0（gate off）idle .25–.64 / seeded .57–.89；amp≥.8 时 idle 与 seeded 一起升到 .6–.99（8/8 过 .9）→ **没有中间档能同时满足 idle≤1/8 与 seeded≥6/8**。
- `probe_medscale.txt`：全局冥想乘子扫描（见 §3），呈现明显分岔：<0.5 时死场；0.6–0.8 时 idle 安静但 seeded ≤.74；1.0 时 seeded .57–.89 但 idle .25–.63。

## 5. 成本与资源（实测）

- 模型参数量：**6835**（trunk 1600 + pair heads 132 + pair skips 44 + token bias 256 + local heads 4803；`smoke.json`）。占 0.726B 外挂预算 **0.00094%**。纯 fp32 权重 27 KB。
- 蒸馏：200 步 batch16，16.3 s（RTX4060 Laptop；含 exp4 状态采集缓存/首次加载；仅算训练 10–16 s）；显存峰值 <1 GB；状态缓存 `runs/distill_states.pt` 432 MB。
- 行为训练（失败 run）：Stage A 30 步 121.8 s（T=140,B=4，无 checkpoint，峰值 **6.99 GB**——紧贴 8GB 上限，不推荐）；Stage A 20 步 155.7 s（checkpointed，峰值 **133 MB**，约 1.85× 时间换内存）；Stage B 设计 12 步 T=420/B=2 checkpointed 估算 ~4–5 min（未完成）。
- 评估（safe 最终档）：`eval_neural.py` 全协议 55.1 s（GPU；B=8 时约 0.72 ms/tick/seed、整批 5.75 ms/tick；纯 forward 100 tick/B=8 约 0.54 s）；峰值评估显存约 51–100 MB。exp4 基线（CPU，单线程）全协议 162.1 s（1.97 ms/tick；8 seeds idle + 6 seeds 4860-tick 遗忘 + review）。
- 单进程；未加载 Qwen；显存总占用（含其他程序 ~1.7GB）远低于 8GB。

## 6. 扩容表（参数量 / 显存 / 延迟 / 训练成本 / 效果）

`tools/scale_bench.py` 的实测输出（`runs/scale_bench.json`；**测量时脚本为 T=10,B=1 训练代理、无预热**；首个配置含首次 CUDA 预热，训练时长列偏大；脚本随后已改为 T=8,B=2+2-tick warmup，18:00 后重跑即可得到更稳数据；下表数字是实际已落盘 JSON，不替未测项补数）：

| 配置 hidden/local | 参数量 | pair trunk | local heads | 占 0.726B | eval B=8 per-seed ms/tick | eval 峰值显存 | 训练代理峰值显存 | 训练代理 ms/tick（T=10,B=1） | 估算 T=140,B=4 步时（线性、含噪声） |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| S0 32/24（当前） | 6,835 | 1,600 | 4,803 | 0.00094% | 0.80 | 51 MB | 148 MB | 46.6（含预热） | 26.1 s（偏高） |
| S1 64/48 | 22,275 | 5,248 | 16,467 | 0.00307% | 1.02 | 93 MB | 240 MB | 18.5 | 10.4 s |
| S2 128/96 | 80,035 | 18,688 | 60,531 | 0.01102% | 1.11 | 161 MB | 425 MB | 19.9 | 11.1 s |
| S3 256/128 | 176,739 | 70,144 | 105,267 | 0.02434% | 1.70 | 295 MB | 790 MB | 18.2 | 10.2 s |
| S4 512/256 | 680,803 | 271,360 | 407,091 | 0.09377% | 3.52 | 566 MB | 1,526 MB | 22.3 | 12.5 s |

说明与建议：

- 参数量随 hidden 粗略平方增长；S4 也仅 0.68M（0.094% 外挂预算），参数预算完全不是瓶颈。**瓶颈是训练/稳定性/机制**。
- 延迟：B=8 整批 6.39→28.2 ms/tick（per-seed 0.80→3.52）；B=1 计时受首次调用/预热影响不可靠（S0 17.96 ms 反高于 S1 5.94 ms），只作参考。
- 显存：eval 峰值 51→566 MB；训练代理 148→1526 MB（T=10,B=1 无 checkpoint；真实 T=140/B=4 需 checkpointing 或降 batch，否则 S2 以上会 OOM）。
- **效果对比**：受暂停限制，本轮只对 S0 完成了行为评估与蒸馏；S1–S4 只测了参数量/显存/延迟，**没有**测“加宽后 seeded/遗忘是否变好”。因此不能声称“更大更好”；根据本轮的失败机制，单纯加宽会让 med/attention 的表达力更强，但在没有可靠相干/路由约束时会更容易 idle 自燃。
- **建议最终配置**：默认 `hidden=64, local_hidden=48`（22k 参数；延迟 +~25%，显存 +~60%，仍 0.003% 预算）；若接入读出头并愿意做路由/抗 hub 训练，可用 `hidden=128, local_hidden=96`（80k）；`256/128` 及以上应等“学出来的路由/抗 hub 归一化”验证通过再启用。读出头/适配器/Qwen 接口才是 0.726B 预算主体。

## 7. 为什么神经化没解决（根因分析）与 lead 结论的对接

1. **seeded 信号本身弱，正反馈有分岔**：128 token 随机相位下，`cosφ` 在 [-1,1]，`P(cosφ>0.86)≈17%`；每 token 平均有 1–2 条高 α 边随机对齐（p90 `coh` .457，p99 .803，idle 也有 1–2 个 token 与 seeded 簇同量级）。`probe_support` 显示 top-6 对齐共现支撑分布重叠。任何“per-token 相干 / top-k 相干阈值”都会在提高 seeded 的同时抬高一部分 idle token；由于 `drive+med` 的正反馈 + 相位加速，**一两个被抬高的 idle token 就足以点燃全场**（probe_gate：amp=0.8 时 idle mean_p .6–.93）。
2. **单靠全局冥想增益无法解耦**：`probe_medscale` 显示 idle 与 seeded 随乘子一起过阈：mult .6 → idle 静、seeded 弱；mult 1.0 → seeded .57–.89、idle .25–.63；中间没有满足 idle≤1/8 且 seeded≥6/8 的点。这与 lead 的 criticality 结论一致：exp4 是亚临界可激发 + hub 主导；种子簇的 med 抬升（.095→.235）不足以越过窄 speak 门，而消息直接 ext 可到 2.1。
3. **路由到 hub，而非种子簇**：所有 seeded 档 top1 在种子簇 0–1/8；`消息簇 top1 8/8` 说明注意力列和向 hub（寻求/一起）汇聚，种子簇（情绪+5 邻居）自身成不了峰值。lead 的 `gate_probe`：hub 簇本来 7–8/8；非 hub 簇（情绪 0/8、焦虑 1–2/8）才是卡点；手工 A/B/C 无解；抑制 λ 压点火；读出相干偏置保 hub 但 idle 3/8。**需要学出来的局部路由/簇内相干/抗 hub 归一化**（或把验收拆成 hub 与非 hub 两条），而不是继续调软门/慢层/单 tick 读出偏置。
4. **训练本身的数值/优化问题**：skip 初值量级 40/50/25/14.3，Adam 步长 lr=2e-3~3e-3 在 20–30 步内只能移动 ~0.05，远不足以改变 overlap 阈值或 med/attention 的形状；学到的改动集中在少数快速方向，相干门/MLP 残差几乎没动（StageA 检查：`med_token_mlp.fc3` ~0.006、`drive_skip` 的 coh 权重 .026）。同时无行为训练时，v0 蒸馏能保持 idle 静；加上“相干特征”进局部头后，当前架构的蒸馏点本身 idle 偏热（gate off 也 .25–.64），说明局部头的 coh 输入/额外容量把工作点推向临界。**下一步应先用“冻结其余、只学局部路由/相干阈值”的参数化 + 更大有效学习率/归一化，或直接用 ES/策略梯度，而不是端到端 BPTT 全参数。**
5. **遗忘是门槛/双峰，不是平滑衰减**：recall 门仍陡；partner 幅度随 lag 下降但叠加波动，600/1200 处幅度在阈值附近切换形成反弹；hazard 与 recall 由同一目标牵引时，训练会走“hazard→0、recall 恒高”的捷径（Stage A 失败 run 的 swaps .67、曲线平坦 .98 即证据）。需要（a）独立/分阶段的遗忘课程 + hazard 率约束/机制正则（弱边更易失稳），（b）更平滑的 recall 读出（用慢层/边权/多 tick 聚合），（c）把 s 的异质寿命（数据驱动 z）真正打开；训练 horizon 需覆盖多尺度（当前训练 420，评估 4800，外推困难）。

## 8. 与 exp4/exp5 手工基线对照与使用

- exp4 只读基线：`tools/eval_baseline.py` 用与 exp6 完全相同的协议重跑（idle 8 seeds、seeded 8、message 8、ping、interrupt、forget 6、review 6），结果 `results/baseline_exp4.json`；不覆盖 exp4 已有结果。exp4 原 `soft_priority_bench.json` 的 4-seed 数字（idle mean_p .01–.29；seeded 0/5 过 .9，max_p .18–.90；message max_a 2.10–2.14）与本轮 8-seed 复测（idle .01–.40；seeded 1/8 过 .9，mean .572；message 2.01–2.18）一致，差异来自 seeds 数与协议细节。
- exp5 手工基线：本目录未读取/未改动 exp5；README/根代理可将其与 `results/baseline_exp4.json` 并列。若 exp5 有不同协议的遗忘曲线，需先对齐协议再比较。
- 读出：本实验**不接 Qwen**，评估的是场本身（idle/seeded/message/ping/forgetting/review 的场统计）；没有做 Qwen soft-prefix/生成质量对比（exp4 的零训练读出本就没有稳定优势）。3B 预算内，场 6.8k/22k/80k 参数只占零头，读出头/适配器需要产品端另行训练与评估。
- 接口与加载：见 `README.md` §Checkpoint/§运行时接口；`SurgeFieldRuntime` 支持 idle/feed/feed_tokens/meditate/observe/save_state/load_state；`load_checkpoint` 返回 `(model, ckpt)`。

## 9. 下一步（18:00 后可直接执行，按优先级）

1. **先重录 smoke + 复跑 scale_bench（已改进脚本）**（各 <1 min）：`smoke.py --ckpt runs/neural_field.pt`；`scale_bench.py`。
2. **修行为训练的参数化/优化**（先小范围验证）：把“相干阈值/路由”做成低维可学参数（如 `c,w,amp` + 每 token 路由 logit `r_i`），冻结其余模块；用更高有效 lr/归一化或 ES；loss 加入“只有种子簇（非 hub）可点火”的显式机制约束（lead 的 hub/非 hub 拆分验收），先验证 idle≤1/8 + seeded≥6/8 是否存在解。
3. **学出来的局部路由/抗 hub 归一化**：per-token 路由（cue 簇 vs hub）或按列/度归一化的 attention（抑制 hub 汇聚）；簇内相干（2-hop / 时序持续）而非 per-token 瞬时 coh；把“种子簇自身成峰”作为验收；这是 lead `gate_probe` 指出的真正卡点。
4. **遗忘分阶段训练**：Stage B 单独跑（修好的 mean-field 版本，T=420/B=2 checkpointed）；加 hazard 率/弱边选择正则，防“不换手”退化解；recall 读出用慢层/边权/多 tick 聚合；horizon 课程 420→1500→3000，评估 4800；用宽泛排序约束（短>长、review boost、长 lag 下限）而非七点曲线；同时报告幅度/边保留/swaps 作为机制证据。
5. **扩容实测**：S1 (64/48) 与 S2 (128/96) 各跑完整蒸馏 + 修复后的行为训练 + 8-seed 评估；对比 seeded/遗忘/稳定性；S3/S4 只在有路由/归一化后测。记录每配置的训练时长/显存/参数。
6. **读出/产品接口**：在 0.726B 预算内加 readout（场状态→prefix/适配器），用行为/盲评检验；本目录只提供场 checkpoint 与 `SurgeFieldRuntime`。
7. **词表**：仍用 v0 128；若扩到 512，先做 idle 稳定性/自燃评估（lead 已发现 v1 512 自燃且 70–120 ms/tick），不要直接切。

## 10. 文件与复现

- 模型：`src/neural_field.py`（`NeuralField`, `FieldConfig`, `load_checkpoint`；soft/hard swap；coherence gate；`step(..., use_checkpoint=)` 仅训练用）。运行时：`src/runtime.py`（`SurgeFieldRuntime`，`@torch.no_grad()`）。评估工具：`tools/eval_baseline.py`、`tools/eval_neural.py`、`tools/compare.py`、`tools/smoke.py`。训练：`tools/train_distill.py`、`tools/train_behavior.py`、`tools/finalize_checkpoint.py`。扩容：`tools/scale_bench.py`。探针：`tools/probe_*.py`。
- 最终 checkpoint：`runs/neural_field.pt`（safe, 6835 params）；热档 `runs/neural_field_mult1.pt`；蒸馏点 `runs/distill.pt`；历史/失败：`runs/archive/`（`stageA_gateoff_20steps.pt`、`stageA_v1_no_cohskip.pt`、`distill_v1_no_cohskip.pt`、`distill_v2_cohskip_prior.pt`）；旧架构 `runs/neural_field_stageA.pt` 当前代码不可加载。注意：`runs/distill_states.pt` 432 MB 可删/可重建。
- 结果：`results/baseline_exp4.json`、`results/neural_field.json`（safe 最终）、`results/neural_field_mult1.json`（热档）、`results/stageA.json`（旧架构失败 run）、`results/stageA_gateoff.json`（当前架构失败 run）、`results/distill_before_behavior.json`（v0 蒸馏，仅结果）、`results/smoke.json`（mult=1 同架构录制；见 §3 说明）、`results/comparison*.md/json`、`results/*_stdout.txt`。
- 复现命令：见 `README.md` §复现命令（从 `$py tools\smoke.py` 到 `compare`/`scale_bench`）。所有 seeds、失败 run、训练曲线（`runs/train_curve.json` 为 Stage A 20 步 gate-off；`runs/archive/*` 保留前序）均保留；没有为结果好看而删 run 或改旧数据。

## 11. 诚实声明

- 本报告支持的是：**“用小型神经网络参数化局部规则 + 离线蒸馏/短 rollout 训练 + 无梯度运行时”的最小闭环可跑、可复现、可接入**；不支持“神经化已经改善手调难题”。本轮 final 的 idle 改善部分来自手工标定冥想乘子 0.668；seeded 点火未解决；平滑遗忘未解决；行为训练两次均失败并产生退化解。所有负面结果与失败 run 保留。
- 未做/未完成：Stage B 遗忘训练成功 run、S1–S4 的行为效果对比、readout/Qwen 接口、v1 512 词表、在线持久运行时、长期多轮交互；这些是 18:00 后/产品端的下一步。
- 不宣称意识、真实主观情绪或类人记忆；机制仅限 v0 128 真实 token、上述协议与 seeds 内的场统计。
