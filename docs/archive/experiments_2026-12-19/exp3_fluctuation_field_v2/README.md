# exp3 涨落场 v2（2026-12-18 第二轮）

在 exp2 基础上修：冥想 boost 经注意力 α；L3 改为慢复向量层（慢相位/频率/噪声/快→慢写入，经 logits 调制注意力、参与几何与换手保护）；换手改局部 **bond 伙伴交换**（保度、保总边）；自适应打断/ping；密集 7 lag 与复习协议；真实 token 数据准备移至 `../exp4_real_tokens/`。

## 先读什么

1. [REPORT.md](REPORT.md)：结果、Ebbinghaus 事后对照（不通过）、消融、限制、下一步。
2. [PREREGISTRATION.md](PREREGISTRATION.md)：冻结配置/协议/假设；“Ebbinghaus 是果不是因”的约束写死。
3. [results/summary_v2.md](results/summary_v2.md)：自动汇总（`summary_v2.json` 机器可读）。
4. [fit_search/REPORT_FIT.md](fit_search/REPORT_FIT.md)：拟合诊断附录——机制冻结配置不像 Ebbinghaus；直接对七点 target-fit 是 threshold 伪影+破坏 priority 的反面教材。
5. `../exp4_real_tokens/README.md`：128 个真实 Qwen token / 2048 维 embedding / 474 条共现边准备。

## 关键结论（详见 REPORT）

- **优先级/唤醒/慢层更名实**：seeded 10/10 读出；消息峰 2.18 > 冥想 1.20；自适应打断 wake 10/10；弱 ping 0/10；快频 .121 vs 慢频 .023；no_slow 让 lag600 recall .97→.58。
- **复习**：lag2400 两批均 +.20 [.03,.37]；lag1200 仅 primary +.23；其余混合 → 中段正信号，不宣称间隔效应成立。
- **Ebbinghaus 事后对照不通过**：mechanism-frozen primary recall `[1,1,1,.97,.90,.80,.55]`，7 点 RMSE .547/.536；是平台后塌，不是先快后慢。**没有为变像而改 primary 参数**。
- **类似对数曲线数学上不难**：异质 hazard 的纯生存模型 RMSE 可到 .023–.035（幂律/双指数/log-uniform rates）；当前场因均匀慢迹保护太强+7 簇太粗。探索性 gated durability 先验把事后 RMSE 压到 ~.13–.18，但 swaps 爆涨、不稳、且是看到曲线后试的 → 仅方向诊断，不作主结果。
- **下一步**：异质关联强度/寿命从真实共现/频率数据定（exp4）；前向跑；Ebbinghaus 只做 held-out 对照；再接 Qwen 读出。

## 目录

```text
exp3_fluctuation_field_v2/
├─ README.md / PREREGISTRATION.md / REPORT.md
├─ src/          field_v2.py, run_v2.py, summarize_v2.py
├─ runs/         v2_primary_* / v2_primary_replicate_* / v2_no_* / v2_row_swap_* / v2_flat_swap_*
├─ results/      summary_v2.json / .md / stdout
└─ fit_search/   子智能体拟合诊断：field_fit.py, fit_protocol*.py, search_results.*, best_config.json, formal_eval_*.json, REPORT_FIT.md
```

## 复现

```powershell
$py = "D:\SurgeMind\.venv_cpu\Scripts\python.exe"
cd D:\SurgeMind\experiments\exp3_fluctuation_field_v2
& $py src\run_v2.py --protocol priority --variant primary --name-prefix v2_primary --seeds 0-9
& $py src\run_v2.py --protocol dense --variant primary --name-prefix v2_primary --seeds 0-19
& $py src\run_v2.py --protocol review --variant primary --name-prefix v2_primary --seeds 0-9 --conditions none,one,two
& $py src\run_v2.py --protocol priority --variant primary_replicate --name-prefix v2_primary_replicate --seeds 100-109
& $py src\run_v2.py --protocol dense --variant primary_replicate --name-prefix v2_primary_replicate --seeds 100-119
& $py src\run_v2.py --protocol review --variant primary_replicate --name-prefix v2_primary_replicate --seeds 100-109 --conditions none,two
& $py src\summarize_v2.py
```

消融示例：`--protocol dense --variant no_slow --name-prefix v2_no_slow --seeds 0-7 --override-kv slow_on=false`。

