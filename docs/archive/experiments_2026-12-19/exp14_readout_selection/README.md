# exp14 — 读出选取 / 前缀预算小实验

**问题**（用户 2026-12-18 19:30）：八个词会不会太少、不用限量？按幅度给每个场 token 入选概率（越高越可能被选中），能不能既全面又不超输入上限？
**结论**（详见 [REPORT.md](REPORT.md)）：**8 不是硬限制，但更多词/概率式在本留出集上没有收益；稀疏 512 上 K 越大 NLL 越差；建议默认保持 `topk_8`，概率式/软权重只留作实验。** 预算公式与产品旧双计数 bug 见 REPORT §7；该 bug 已由 root 修复（产品 `REPORT.md §11.9` / `README.md §8.7`），本实验脚本使用精确记账。

## 一分钟看数字

| 留出集 | none | topk_8（默认） | topk_16 | topk_32 | topk_64 | topk_128 | prob 概率式 | rand_32 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| sparse512 72 条 / 1886 tokens | **2.8973** | 2.9101 (+0.0128*) | 2.9182 (+0.0209*) | 2.9276 (+0.0302*) | 2.9293 (+0.0320*) | 2.9337 (+0.0364*) | 2.9079–2.9138（vs top-8 CI 跨 0） | 2.9266 (+0.0293*) |
| field128 40 条 / 578 tokens | 1.8342 | **1.8334** (−0.0007, 平) | 1.8471 (+0.0137* vs top-8) | 1.8499 (+0.0165* vs top-8) | 1.8585 (+0.0250* vs top-8) | 1.8854 (+0.0520* vs top-8) | 1.8359（K≈9.8；vs top-8 平） | 1.8769 (+0.0435* vs top-8) |

`*` = paired bootstrap 95% CI 不含 0；数值为教师强制 assistant NLL（越低越好）。`+` 表示比对照差。sparse 的 prob 为 T=0.025、ε=.02、ρ=.9、K_max=64、三 seed；v0 仅 seed101。

- 只有 sparse512 的 **fact token** 上 top-8 略优（0.3130 vs none 0.3157，CI 跨 0，不显著）；K≥64 显著更差。
- 软权重（top-32 + `w=a/mean(a)`）与等权差：sparse −0.0003 CI 跨 0，v0 +0.0001 CI 跨 0 → **无效果**。
- 静态：sparse top-8 的 linked 占 41%、matched 占 19%；K=128 时 linked 占比 17%、matched 4%；新增名额多数是深尾/泛化词。softmax 概率式 K≈15 的 matched 只有 1.65（top-8 1.51，top-16 2.50）→ **并不自动更聚焦**。
- 预算：短 prompt 下 K=8→128 只差 120 tokens；长历史 32 轮（n_text=7856）时 prefix 余量仅 64。**产品旧逻辑把 prefix 计两次**（K=64 白丢 3 轮、总占用 7878）；root 已修，默认 K=8 不变。
- 生成：**仅 none 基线 12 条完成**；其余 4 臂为让卡给 context-string D 训练未跑，无生成对比结论。样例见 [samples/generation_samples.md](samples/generation_samples.md)。

## 目录

```
exp14_readout_selection/
  README.md / REPORT.md
  configs/resolved_arms.json        # 21 臂 + T/γ/ε 预注册
  data/eval_items.jsonl             # 72 条留出（32 exp13 synth + 40 exp9-val；后 32 由 pairs_val 固定 seed 追加）
  data/eval_items_provenance.json   # 源 sha256 / 追加规则
  data/field_states_{sparse512,field128}.npz/jsonl  # 全量 a、s、top-128、matched、统计
  data/selections_{sparse512,field128}.json        # 21 臂选取结果（含未上 Qwen 的臂）
  src/                              # 选取/预算/预计算/评测/分析（详见 REPORT §10）
  results/nll_sparse512.json        # 主结果：72条×13臂 per-item NLL + paired CI
  results/nll_field128.json         # v0：40条×9臂 + paired CI
  results/gen_sparse512.jsonl       # 仅 none 臂 12 条（partial_none_only）
  results/budget_tests.json         # 预算原始测试
  results/summary_tables.md         # 自动汇总表
  results/eval_run_meta.json        # 事后按日志汇总的运行/显存信息（诚实标注）
  samples/generation_samples.md     # none 基线可读小样
  logs/                             # 全流程日志（含两次让卡中止记录）
```

## 复现（CPU 部分无需 GPU；Qwen 部分必须独占 8GB 卡）

```powershell
$py = 'D:\SurgeMind\.venv\Scripts\python.exe'
$d  = 'D:\SurgeMind\experiments\exp14_readout_selection'
& $py -X utf8 "$d\src\prepare_eval.py"
& $py -X utf8 "$d\src\precompute_field.py"
& $py -X utf8 "$d\src\plan_selections.py"
& $py -X utf8 "$d\src\calibrate.py"
& $py -X utf8 "$d\src\analyze_selection_content.py"
& $py -X utf8 "$d\src\test_budget.py"
& $py -X utf8 "$d\src\test_nll_alignment.py"
& $py -X utf8 "$d\src\eval_qwen.py" --dry-run
# 以下会加载 Qwen3.5-2B（约 3.5GB allocated / 4.6GB whole-GPU），先 nvidia-smi 确认无其他 Qwen：
& $py -X utf8 "$d\src\eval_qwen.py" --modes nll,gen --backends sparse512,field128 --sparse-limit 72 --field128-limit 40 `
   --arms none,topk_8,topk_16,topk_32,topk_64,topk_128,prob_s101,prob_s202,prob_s303,prob_gamma32_s101,nucleus_rho90,topk_32_softw,rand_32 `
   --gen-arms none,topk_8,topk_16,topk_32,prob_s101
& $py -X utf8 "$d\src\analyze_results.py"
```

## 边界与诚实声明

- 只写 `experiments/exp14_readout_selection/`；未改产品/APP/旧实验/旧数据；不训练、不微调、不 LoRA、运行时无反向传播、无优化器。
- 留出集只用 eval；未用 exp9 test / exp7 test；未按 NLL 结果调选取超参（T/γ 仅幅度统计校准）。
- 仅 sparse512 为 72 条全量；v0 为 40 条；fact NLL 仅 70 tokens；v0/生成样本量小；结论依赖短中性 system prompt 与 gold 参考，不等于产品真实聊天质量。
- 两次与 context-string 的 `train_ms_context` 在 8GB 卡上撞车（第一次卡死已 kill；第二次提前让卡），最终在生成中途主动停机让卡；**NLL 数字来自 19:36:45–19:39:49 的独占窗口**；`eval_run_meta.json` 为事后人工汇总，未做全参数 hash。生成对比未完成，不声称任何生成效果。
- 产品接入由 root 决定；`Readout.plan` 目前只拿 `field_result.top`，概率式需暴露全量 `a`（本实验原型未改产品）。

详细数字、预算表、推荐配置与局限见 [REPORT.md](REPORT.md)。
