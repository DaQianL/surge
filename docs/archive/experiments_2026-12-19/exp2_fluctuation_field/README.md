# exp2 涨落场最小实验（无 Qwen、无反向传播）

2026-12-18。按 [ROUTE_2026-12-18_FLUCTUATION_FIELD.md](../../docs/design/ROUTE_2026-12-18_FLUCTUATION_FIELD.md) 新建；昨天的 P1/P3 监督管线不再作主线，原样留在 `exp1_third_layer_blackbox/`。

## 先读什么

1. [REPORT.md](REPORT.md)：结果、判定、限制、下一步。
2. [PREREGISTRATION.md](PREREGISTRATION.md)：冻结参数、协议、假设与操作化假设（哪些不是用户原话）。
3. [results/summary.md](results/summary.md)：自动汇总表（`results/summary.json` 为机器可读）。
4. [runs/_calibration_notes.md](runs/_calibration_notes.md)：正式运行前的探索性校准记录。

## 代码

| 文件 | 作用 |
|---|---|
| `src/field.py` | 纯 NumPy 涨落场 toy：24 槽、幅度/相位/慢迹、关联图注意力、消息/相位重合两类抬升、概率换手、读出阈值；**无 torch/无梯度/无优化器** |
| `src/run_experiments.py` | 跑正式协议：P-A 优先级/三档、P-B 遗忘/复习、消融、复现；run 目录已存在即拒绝覆盖 |
| `src/summarize.py` | 汇总 `runs/` → `results/summary.json` / `.md` |
| `src/test_invariants.py` | 静态 no-torch 检查、确定性、C 对称/无自环、总边守恒、长跑有限 |
| `src/fit_shape.py` | 对 retention 曲线做 5 点指数/幂律/拉伸指数粗略形状对照（`results/ebbinghaus_shape_fit.json`；**不是类艾宾浩斯拟合**） |
| `src/explore_dynamics.py` | 早期探索脚本（初版参数会全场点火，**不是正式结果**） |

## 复现

```powershell
$py = "D:\SurgeMind\.venv_cpu\Scripts\python.exe"
cd D:\SurgeMind\experiments\exp2_fluctuation_field
& $py src\test_invariants.py
& $py src\run_experiments.py --protocol priority --seeds-priority 0-9
& $py src\run_experiments.py --protocol forgetting --seeds-forget 0-19
& $py src\run_experiments.py --protocol ablations --seeds-ablation 0-7
& $py src\run_experiments.py --protocol replicate
& $py src\summarize.py
& $py src\fit_shape.py
```

## 目录

```text
exp2_fluctuation_field/
├─ README.md / PREREGISTRATION.md / REPORT.md
├─ src/                  field.py, run_experiments.py, summarize.py, test_invariants.py, explore_dynamics.py
├─ runs/                 每个正式 run 一个目录（config.json + result.json）；失败/探索记录也保留
│  ├─ priority_primary_s00..09
│  ├─ forget_primary_{none,one,two}_s00..19
│  ├─ priority_{no_attention,no_meditation}_s00..07
│  ├─ forget_{no_attention,no_swap}_none_s00..07
│  ├─ forget_{flat_swap,no_slow_trace}_{none,two}_s00..07
│  ├─ priority_replicate_s100..109 / forget_replicate_{none,two}_s100..119
│  └─ _calibration_notes.md
└─ results/              summary.json / summary.md / summary_stdout*.txt
```

## 一句话状态

核心动力学现象（三档、冥想过阈读出、正文>冥想且能打断、空 ping 不抢、低幅换手主导、原伙伴绑定遗忘、无换手不遗忘、慢迹/幅度选择性与复习的部分作用）在 toy 里已有初步支持；**真正的注意力（Q/K 学出来）、真正的 L3 慢向量、可解释的互换语义、类艾宾浩斯曲线拟合、真实 token/Qwen 读出与生成、单弦持久运行时都还没做**。详见 REPORT 的限制与下一步。
