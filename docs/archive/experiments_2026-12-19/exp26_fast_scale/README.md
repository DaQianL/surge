# exp26 快读出参数+训练扩容（MS-Ctx Scale v3）— 负结果交付

> 2026-12-18 22:07 训练完成；22:15 评估/报告；**GPU 已释放**（交 slow-scale）；写入仅本目录；未改 product/exp13/15/17/旧数据；Qwen 冻结、无 LoRA、运行时无 BP；exp9 test / exp19 eval_natural_test 封存未读。

## 一句话结论

**堆参数（0.66M→10.86M）、堆数据（28k→74.4k，合成 50.4k）、堆步数（2,400→4,200）没有改善内容召回，反而更差；NLL 改善不是内容证据。**
- probes 生成 **0/35**（exp15 2/35 = .057）；synth **2/32 = .0625**（exp15 .156）。
- **D ≈ D_shuf**：probes NLL +0.002 / synth +0.004 / fact_long −0.002（均 NS）；仅 natural NLL D−D_shuf −0.054 显著（约为 exp15 −0.102 的一半）。
- 自然 reply NLL **3.0614** vs exp15 3.0844（略好、配对显著），probes reply NLL 2.187 vs 2.601（降）——但 **probes fact NLL 4.888 vs 4.183 更差**、synth fact NLL 3.037 vs 2.762 更差；D_shuf 同步变化 → 学到的是 state-agnostic 的**回答格式/风格/query 前缀**，不是内容桥。
- 生成**全部撞 32-token 上限**（probes 35/35、synth 32/32）并续写 `user/assistant/<think>`；CPU 后验截到首句/首段 recall 仍为 0/35、2/32；D 与 D_shuf 首句 25/35 相同、全文 24/35 相同；D probes 35 条只有 8 种首句（18×“你最近担心项目延期。”）、12/35 年龄只输出 40/42 先验。**续写严重，但不是召回失败的唯一原因。**
- fact_long：D reply NLL 1.3882 / fact 3.2925 ≈ D_shuf 3.2862；A 0.1779；exp19 Fast 0.6188 是 **52/64 answer-pair 污染口径**，不可直接比（本实验 fact_long pair_overlap=0）。

完整诊断、限制、未做项、下一步见 [REPORT.md](REPORT.md)；生成问题见 [results/generation_issue.md](results/generation_issue.md)。

## 关键数字

| 项 | 值 |
|---|---|
| 读出参数 | **10,856,022**（exp15 659,512；≈16.5×）；8×2048 soft-prefix；10 τ 通道；2 层 encoder + 2 层 cross-attn readout + 10 通道 timescale bank + gated MLP；max_mem 384 |
| 数据 | train_mix_scale **74,420 行** = 自然 23,996 + 合成 50,424（natstyle 20k / exp13 14,424 / exp25 synth_plus 16k）；合成占池 67.8% |
| 实际训练 | 4,200 步 × batch2 = **8,400 行**；**0.113 epoch**；synth 采样 3,522（41.9%）；来源 age 1,002 / exp25 811 / exp13 939 / natstyle 其它 770 |
| 目标 | reply NLL + fact-span token 2.0× + fact attention coverage aux 0.30；dev 选 ckpt = fact NLL + 0.15×natural NLL |
| 时间 | 21:50:17–22:07:29；训练 1,032.7s（总 1,049.1s）；0.24s/step（含 eval） |
| 显存 | torch peak **6.41GB**；nvidia-smi 整卡最高 **7.85GB/8.19GB**（free 一度 106MB，未 OOM；目标 7.2GB 整卡口径未达，明确披露） |
| dev（step0→4200） | natural 3.6687→**2.9310**；synth 2.637→**0.925**；fact NLL 6.249→**3.063**；fact token acc 7.9%→**25.4%**；best=step4200 |
| 主结果 | 见上；D−D_shuf 在 probes/synth/fact_long 全 NS；probes recall 0/35、synth 2/32 |
| ckpt | `checkpoints/msctx_scale_best.pt` = `release/msctx_scale_v3.pt`；SHA256 `1B48F2A2429C6D335598D36DDC1237B658351596D353AD84C5E5B3364E92D5A3` |

## 交付

- ckpt：`checkpoints/msctx_scale_best.pt`（step 4200，config+state_dict，同 exp13/15 容器格式）、`checkpoints/msctx_scale_best_last.pt`、`checkpoints/candidates/step_*.pt`、`checkpoints/periodic/step_*.pt`
- release：`release/` 自包含 runtime（`MSCtxV3Runtime`，同 exp15 方法名）、模型定义、`fast_context_scale.py`（exp17 风格 shim，未改 exp17）、`README_INTEGRATION.md`、`selfcheck_runtime.py`（stub PASS；`--with-qwen` PASS，**max|err|=0.0**；prefix norm 869.6）；`release/msctx_scale_v3.pt` 同哈希
- 数据：`data/train_mix_scale.jsonl`、`data/dev_select_scale.jsonl`、`data/build_stats.json`、`data/eval_*.jsonl`
- 结果：`results/eval_final.json`、`summary_scale.{json,md}`、`examples_scale.md`、`generation_issue.md`、`generation_diag.json`、train JSONL/summary
- 报告/索引：`REPORT.md`、`PLAN.md`、`MANIFEST.json`（全文件 SHA256/大小/计数）；日志 `logs/`

## 接入注意

- **不建议**用 exp26 替换 exp15 默认 fast：自然 NLL 微好，但内容召回更差、D≈D_shuf、生成停止更差。
- ckpt 顶层格式同 exp13/15，但 exp15/exp17 旧 `MSContextModel` 只认 6 槽，**不能 strict-load**；用 `release/msctx_v3_runtime.py` 或 `fast_context_scale.py`。exp17 当前 fast6+slow6+behavior4=16 槽预算，8 槽需改 8+6+4=18（**未改 product/exp17**）。
- 训练数据 unfiltered（研究用途）、未做安全过滤；产品化前必须 stop/EOS + 内容特异目标 + 防编造/安全评估。

## 最短复现

```powershell
cd D:\SurgeMind\experiments\exp26_fast_scale
$py = D:\SurgeMind\.venv\Scripts\python.exe
& $py -X utf8 src\build_data_scale.py --exp25-synth-n 16000 --exp25-natural-n 0
& $py -X utf8 -u src\train_msctx_scale.py --max-steps 4200 --max-train-seconds 1230 --eval-every 600 --save-every 250 --eval-batch 2 --val-n 192 --out checkpoints\msctx_scale_best.pt --tag main --synth-prob 0.42 --age-boost 0.55 --fact-weight 2.0 --aux-attn-weight 0.30 --lr 8e-4
& $py -X utf8 -u src\eval_qwen_scale.py --conditions D,D_shuf,C,A --items natural,probes,synth,fact_long --a-items fact_long --gen-conditions D,D_shuf --gen-items probes,synth --gen-max-new 32 --tag final
& $py -X utf8 src\summarize_scale.py
& $py -X utf8 src\analyze_generation.py
& $py -X utf8 release\selfcheck_runtime.py --with-qwen
& $py -X utf8 src\make_manifest.py
```
（GPU 独占；`PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`。eval 实际在 461s 处时间盒收尾：D_shuf synth 生成未跑，见 REPORT。）

## 下一步（不要只靠 NLL 堆）

1. 归因消融：content-only vs deep-only / prefix 范数约束（当前 prefix norm ~870，deep 可能淹没 content）。
2. 内容特异目标：history-shuffle 负例 margin、memory dropout、fact copy/pointer、正/干扰 fact 对比 QA（当前 aux 只看 attention，不奖励答对）。
3. 课程与曝光：先小事实池高重复学会“复制事实”，再上长历史/冲突/多事实；当前 0.113 epoch、每行 0.05–0.13 次太散。
4. 生成：EOS/stop 训练 + 短答课程；修掉 32-token 模板续写后再谈召回。
5. 评测：补 D_shuf synth 生成、未见事实/问法长程集、多 seed、自然生成低风险人工核。

*负结果如实保留；完整证据与原始 JSON 见 `results/`、`logs/`。*
