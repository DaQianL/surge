# exp6 神经场原型（Neural Field on the exp4 fluctuation skeleton）

日期：2026-12-18。状态：**最小闭环跑通（训练/保存/加载/无梯度评估/接口）；seeded 冥想点火与平滑遗忘仍未解决，见 [REPORT.md](REPORT.md)。**

本目录只读引用 exp4 的数据与代码（`../exp4_real_tokens/`），所有写入都在 `experiments/exp6_neural_field/` 内；没有修改 exp4/exp5/docs 或任何旧 run。

## 先看结果

- [REPORT.md](REPORT.md)：设计、神经化了哪些手工规则、训练/显存/时间成本、与 exp4 同协议对比、失败 run、下一步。
- [results/comparison.md](results/comparison.md)：exp4 手工基线 vs exp6 最终 checkpoint 的并排表（原始数字见 `results/baseline_exp4.json`、`results/neural_field.json`）。
- [results/smoke.json](results/smoke.json)：无梯度运行时自检、checkpoint 保存/加载、参数统计。
- [results/neural_field_mult1.json](results/neural_field_mult1.json)：最终神经场的“冥想乘子 1.0”消融（idle 偏热、seeded 更高）。
- [runs/scale_bench.json](runs/scale_bench.json)：hidden 32→512 的参数量/显存/延迟/训练成本扩容表。

**最终交付 checkpoint：`runs/neural_field.pt`**（6835 参数，`stage=distill_gateoff_safe`）。它是“离线蒸馏得到局部规则 + 关闭相干门 + 全局冥想乘子 0.668（手工标定）”的安全档：idle 基本压住、正文消息 8/8 唤醒；seeded 点火弱于手工基线（0/8 过 0.9），详见 REPORT。**更热的消融版**见 `runs/neural_field_mult1.pt`。

## 目录

```
exp6_neural_field/
  data/real_tokens_v0.npz        # 从 exp4 复制的 128 token 数据（只读来源，未改原文件）
  src/
    neural_field.py              # 神经场模型：骨架 + 共享 pair 主干/头 + 局部头 + 相干门 + soft/hard swap
    runtime.py                   # 产品端无梯度运行时封装 SurgeFieldRuntime
    exp4_reference.py            # 仅离线：exp4 状态采集 + 手工规则目标（蒸馏 warm start 用）
    protocols.py                 # 评估协议常量（与 exp4 对齐）
    eval_utils.py                # 遗忘/review 聚合
  tools/
    train_distill.py             # 离线 Stage 0：从 exp4 轨迹蒸馏局部规则
    train_behavior.py            # 离线 Stage A/B/R：短 rollout 行为约束微调（soft swap 松弛）
    eval_baseline.py             # exp4 手工基线（只读 import）同协议评估
    eval_neural.py               # 神经场评估（torch.no_grad + hard Bernoulli swap）
    smoke.py                     # 最小闭环自检
    compare.py                   # 生成 comparison.json / comparison.md
    scale_bench.py               # 32→512 扩容基准
    finalize_checkpoint.py       # 从 distill.pt 生成最终 safe / mult1 checkpoint
    probe_overlap.py / probe_support.py / probe_gate.py / probe_medscale.py  # 诊断探针（结果在 runs/probe_*.txt）
  runs/                          # checkpoint、训练曲线、蒸馏状态缓存、原始 stdout、扩容表
    archive/                     # 历史失败/中间 run（未删除）
  results/                       # 评估原始 JSON、smoke、comparison、stdout
```

## 机制：保留路线精髓，神经化局部规则

骨架沿用 exp4：每 token 的**快层** `(a_i, φ_i)` + **慢层** `(s_i, ψ_i)`，OU 噪声、泄漏、二次饱和、相位随幅度加速（幅度↑频率↑）；注意力 `α_ij` 是耦合通道；抬升只有两种来源：外部消息 `ext` 与冥想相位重合（`meditation=True` 时）；低幅/弱关联对以 Bernoulli hazard 做 bond swap；开口/回忆用软概率门（无硬 `a>T`）。

被神经化的手工规则（全部共享小网络 / 小 MLP，无外挂预测器）：

| exp4 手工规则 | exp6 神经化 | 位置 |
|---|---|---|
| 注意力 logits `log g(C)+β_C C+β_sem S+β_a u_j` | 共享 pair 主干 `16→32→32` 输出表示 + 四个头（attn/med_ov/med_gain/hazard）+ 线性 skip + 可学 token 偏置 `qb/kb` | `NeuralField.encode/attention_logits` |
| 冥想重合 `σ((cosφ−.86)/.025)`、`med_I=0.5` | 学习 overlap 门 + 学习 boost gain（同一主干）；相干门乘子 `mult_i`（`coh_i=Σα ov`、`coh_nb_i` 邻域相干；`c,w,amp,base` 可学） | `meditation_terms` + `_step_core` |
| 快层 drive `κ·coupling·(g0+(1−g0)H(a))` | 局部 MLP + skip → `gain_i=softplus(...)`；`drive_i=coupling_i·gain_i` | `local_terms` |
| 慢层写入/时间常数 `λ_s=0.008`、`eta_fs(Hs−Hs0)` | 局部 MLP + skip → per-token `decay_i` 与 `write_i` | `local_terms` + `_step_core` |
| 开口/回忆门 `σ((a−θ)/w)` | 局部 MLP + skip → soft 门（floor .01 / ceil .99） | `gates` |
| 换手 hazard 手工 logp | 共享主干 hazard 头 + 线性 skip；训练用**可微 mean-field 松弛**，评估用**离散 Bernoulli bond swap** | `_soft_swaps` / `_hard_swaps` |

可学参数量：6835（hidden=32, local_hidden=24）。线性 skip 以 exp4 手工式为初值，MLP 残差零初始化；之后由离线蒸馏 + 行为训练更新。**最终运行时没有任何 exp4 手工公式参与**（`exp4_reference.py` 只被离线 `train_distill.py` 导入）。

## 离线训练 vs 运行时更新（硬边界）

| | 离线（仅此两处有梯度/优化器） | 运行时 / 评估（无梯度、无优化器、无在线反传） |
|---|---|---|
| 入口 | `tools/train_distill.py`、`tools/train_behavior.py` | `src/runtime.py`、`tools/eval_neural.py`、`tools/eval_baseline.py` |
| 代码标志 | `loss.backward()`、`torch.optim.AdamW`、`.backward()` 仅出现在 tools 训练脚本；`swap_mode="soft"` 仅训练用；`use_checkpoint=True` 仅训练省显存 | `eval_neural.py` 进程启动即 `torch.set_grad_enabled(False)`；`runtime.py` 每个入口 `@torch.no_grad()`；`step(..., swap_mode="hard")` 离散采样；无 optimizer/无 backward |
| 学习内容 | 局部规则参数（pair 主干/头、局部头、相干门）；不训练外挂下一轮预测器，不冻结推理 | 场只按涨落/注意力耦合/两种抬升/低维慢层/低幅换手自然演化；**每来一条消息只做一次 `ext` 注入 + 前向演化，不做任何反传/参数更新** |
| 验证 | `smoke.py` 的 `offline_grad_check`：8 tick soft rollout 有 63 个参数拿到有限非零梯度，Adam 后 57 个参数变化 | `smoke.py`：`all_grad_disabled=true`、`any_param_grad=false`、`params_unchanged=true`、`optimizer_constructed=false`；`eval_neural.py` 的 `runtime_check` 对全部评估前后做参数 SHA-256 比对 |

模型自身不保存 optimizer、不存 target network、不做在线可塑性；慢层 `s` 是可学习的局部慢状态（L3），新数据只改场状态。

## 复现命令

环境：`D:\SurgeMind\.venv\Scripts\python.exe`（PyTorch 2.14.1+cu130，RTX4060 Laptop 8GB；单进程，显存峰值 <4GB）。以下在 `D:\SurgeMind\experiments\exp6_neural_field` 下运行：

```powershell
$env:PYTHONUTF8='1'
$py = 'D:\SurgeMind\.venv\Scripts\python.exe'

# 0) 自检（约 20–30 s）：checkpoint、无梯度运行时、确定性、保存/加载、离线梯度
& $py tools\smoke.py --ckpt runs\neural_field.pt

# 1) 离线蒸馏 warm start（约 10–20 s；从 exp4 轨迹采局部规则目标）
& $py tools\train_distill.py --steps 200 --batch 16 --lr 2e-3      # -> runs/distill.pt

# 2) 离线行为训练（可选；本次跑出的都是失败 run，见 REPORT；约 3–5 min/阶段）
& $py tools\train_behavior.py --init runs\distill.pt --stage-a-steps 20 --stage-b-steps 0 --refresh-steps 0 --lr-a 3e-3 --gate-off

# 3) 生成最终 safe checkpoint（关闭相干门 + 冥想乘子 0.668）
& $py tools\finalize_checkpoint.py                               # -> runs/neural_field.pt

# 4) 评估（原始 JSON）
& $py tools\eval_baseline.py                                     # exp4 手工基线 -> results/baseline_exp4.json（~160 s CPU）
& $py tools\eval_neural.py --ckpt runs\neural_field.pt --tag neural_field   # -> results/neural_field.json（~80–150 s GPU）

# 5) 对比 + 扩容基准
& $py tools\compare.py                                           # -> results/comparison.json/.md
& $py tools\scale_bench.py                                       # -> runs/scale_bench.json
```

说明：`runs/distill_states.pt`（约 432 MB）是 exp4 轨迹状态缓存，可从 `train_distill.py` 重新生成；`runs/neural_field_stageA.pt` 与 `runs/archive/stageA_v1_no_cohskip.pt` 是旧架构（local 5 维/无相干门）失败 run，当前代码不可 `strict` 加载；可加载的当前架构 checkpoint 为 `runs/distill.pt`、`runs/neural_field*.pt`、`runs/archive/stageA_gateoff_20steps.pt`。

## Checkpoint 格式与加载

`torch.load(path, map_location=..., weights_only=False)` 得到 dict：

- `model`: `state_dict`；`field_config`: `FieldConfig` 字段；`param_count`；`stage`；`args`；`history`/`train_history`/`val_history`；`finalize`（最终 safe 档的标定说明）。
- 加载：`from neural_field import load_checkpoint; model, ck = load_checkpoint(path, device="cpu")`（返回 `(model, ckpt)`，模型已 `eval()`）。
- 或者直接用产品端封装：`from runtime import SurgeFieldRuntime`。

## 运行时接口（产品端接入）

```python
from runtime import SurgeFieldRuntime

rt = SurgeFieldRuntime("runs/neural_field.pt", device="cpu", seed=0)  # 或 "cuda"
obs = rt.idle(ticks=20, meditation=True)           # 无消息，场自然涨落
obs = rt.feed({"情绪": 10.0}, ticks=12)            # 正文消息：ext 注入（exp4 协议 10×12 tick）
obs = rt.feed_tokens(["我", "最近", "焦虑"], amp=3.0, ticks=20)  # 多 token 正文消息
obs = rt.meditate(cue="情绪", neighbors=5, ticks=350)  # seeded 冥想：cue+5 邻居相位对齐后演化
print(obs["top"], obs["p_speak"], obs["max_a"], obs["grad_enabled"])  # grad_enabled 恒 False
rt.save_state("state.pt"); rt.load_state("state.pt")
```

- 观测字段：`tick, top[{token,id,amp,speak_p,recall_p}], p_speak, p_speak_token, max_a, mean_a, mean_s, gate_frac_mid, swap_count, top_states, grad_enabled`。
- 词表固定为 128 个 v0 Qwen token（`model.strings`）；不在词表的 token 会被忽略（`feed_tokens` 自动过滤）。v1 512 词表在本参数下 idle 自燃（lead 的 criticality 结论），本实验只用 v0 128。
- 接口每次 `step` 都做一次完整前向（`hard` bond swap + OU 采样）；**不含任何梯度/优化器**。需要“消息—演化”交替时由调用方决定 `idle`/`feed`/`meditate` 的顺序与 tick 数。
- 参数预算：字段 6835 参数（≈0.00094% of 0.726B 外挂预算）；即使 hidden=512/local=256 也只有 680,803 参数（≈0.094% 预算，见 `runs/scale_bench.json`）。预算余量应留给产品端读出头/适配器/Qwen 交互层。

## 评估协议（与 exp4 对齐）

- `idle`：8 seeds，900 tick，meditation=True；统计 mean/max `p_speak`（field = max over tokens）、过 0.9 seed 数、`max_a/mean_a`、采样开口 tick。
- `seeded`：8 seeds，cue「情绪」+ top-5 共现邻居相位归零，350 tick，无 ext；`max p_speak > 0.9` 记为点火成功。
- `message`：8 seeds，`情绪` ext=10×12 tick（t=100..112），300 tick；峰值/唤醒延迟/top1 是否在消息簇。
- `ping`：弱空 ping（`我/你/了` ext=0.8×4 tick）；`ping_from_idle` 与 `ping_during_seed`（t=150）；检查 ping 是否抢 top1。
- `interrupt`：seeded 后在 t=180 注入 `焦虑` ext=10×12；检查打断与峰值。
- `forgetting`：7 cue（自己/尝试/情绪/感受/理解/谢谢/焦虑）× top-3 伙伴 × lags 75..4800，6 seeds；t=0 全 cue ext=10×12；各 cue 在 lag 处 ext=4×12 探针，`soft_recall` = 3 伙伴 `p_recall` 在 12 tick 内最大值之均值；同时记录伙伴边保留率、swaps。
- `review`：6 seeds，reviewed cue 在 lag/2 追加 ext=6×12，其余 cue 不复习；比较同 lag。
- `ping`/`interrupt` 的 exp4 基线也在 `results/baseline_exp4.json` 中、同一实现（`eval_baseline.py`）。

## 扩容与建议配置（详见 REPORT 表）

`tools/scale_bench.py` 实测（同一模型架构，只改 `hidden/local_hidden`）：S0 32/24：6,835 参数；S1 64/48：22,275；S2 128/96：80,035；S3 256/128：176,739；S4 512/256：680,803。评估 B=8 时 per-seed 延迟 0.8→3.5 ms/tick，显存峰值 51→566 MB；训练代理（T=8,B=2,soft）峰值 148→1526 MB。**建议**：最终成品用 `hidden=64, local_hidden=48`（22k 参数，~0.003% 预算）作为默认起点，`hidden=128/local=96`（80k）为推荐上限；S3/S4 的增益需要配合更强的局部路由/抗 hub 结构，单纯加宽在当前损失下只会放大 idle 自燃风险。读出头/适配器才是 0.726B 预算的主要去处（不在本目录参数内）。

## 已知限制（务必先读 REPORT）

- `seeded` 冥想点火：最终 safe 档 0/8 过 0.9（exp4 手工 1/8；本实验最早的 v0 蒸馏也是 0/8）；“hot”档（mult=1.0）seeded 提升到均值 .756 但 idle 4/8 过 0.9、mean `p_speak` .399（比 exp4 的 .184 热）。行为训练两次都出现“idle 自燃 + hazard 塌缩”。这不是调参能解决的，根因分析见 REPORT §7。
- `forgetting`：最终档曲线 [.870,.660,.567,.164,.643,.091,.014] —— 长 lag 确实下降（r75−r4800=.856、Spearman −.832、多 seed CV .172），但 1200 处反弹（单调违例 1），**不是平滑长尾**；`review` 均值 boost .177（exp4 .232）。
- `ping`：ping(seed) 0/8 抢 top1（exp4 2/8）；ping(idle) 1/8（exp4 2/8）。
- 训练量小（蒸馏 10–16 s；行为训练 20–30 步失败 run）；没有做真正的“学出来的路由/抗 hub 归一化”；没有接 Qwen 读出；没有在 v1 512 词表上测试（已知自燃）。
- 所有“支持/失败”都限定在 v0 128 真实 token、上述协议与 seeds 内；不宣称意识/真实情绪。
