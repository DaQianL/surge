# exp27 — 慢 L3 参数+数据+步数扩容（2026-12-18）

> 新建 `experiments/exp27_slow_scale/`，不覆盖 exp19/exp23；只读 exp15/exp19/exp23/exp25/product/docs；不改 product；不跑生成/test；不读封存 `eval_natural_test`；无 R 门控 / FSRS / 曲线公式；Qwen 冻结、运行时无 BP。
> **完整报告见 [`REPORT.md`](REPORT.md)**；原始结果在 `results/`，数据卡在 `data/DATA_CARD.md`，清单在 `MANIFEST.json`。
>
> ## ⚠️ 停训声明（2026-12-18 22:30，用户角色纠偏）
> 用户 22:32 明确：“**说话造词组句是底座该干的事；语气、底层欲望、情绪是 slow 该干的事**”。exp27 的 content 方向（reply NLL / gold-reply embedding probe / shuf-NLL / 事实内容）训错了对象；root 于 22:30:12 终止训练。**训练止于 step ~1425；content-first best ckpt = step 1350（22:29:45）；未跑 eval，无 Slow−SlowShuf 评测结论，不作主判定；不重启、不再训 content、不上 GPU。** 旧 ckpt/日志/数据保留为工程与负结果存档，不用于 content 结论、不建议替换产品。角色纠偏后的新方向见 [`ROLE_REALIGNMENT_DRAFT.md`](ROLE_REALIGNMENT_DRAFT.md)（slow = 语气/底层欲望/情绪/长期关系慢变量；只写草案，未实现/未训练）。
>
> **清理记录（用户指示，root 执行）**：`data/train_mix.jsonl`（~256MB）与多余 ckpt（`_step600`/`_step1200`/`_last`/`_best_gap`/`_fake_scale*`）已删除；保留 **`checkpoints/slow_scale_seed20261218.pt`**（content-best step1350，55MB，作错误方向文物）+ 全部 `logs/`、`results/`、`README.md`、`REPORT.md`、`ROLE_REALIGNMENT_DRAFT.md`、`data_stats.json`/`DATA_CARD.md` 与 dev/eval 小副本。以下数字来自保留记录；**已删的 train_mix 不再作为可用数据/复现输入引用，不再跑 content 训练或 content eval**。

## 一句话
<!-- RESULTS_SUMMARY -->
**Content 方向停训、未评估。** 工程上跑通了 14.05M / 1536 state / 12 τ 的慢 L3 扩容训练管线：数据 36,013 行（30.9% synth，age≤7 + exact-pair 去泄漏后与 eval/dev pair 重叠 0）、batch 2 × 0.37s/step、peak_alloc 5.83GB、τ 明显学动（0.25–128 → 0.34–52 轮/重排）、dev content NLL 2.29（step1350；nat 2.78/synth 2.10/fact 1.99）、dev mean gap(Shuf−Own) +0.0136（nat +0.0426）——但这是在学“内容/回答适配”，与用户 22:32 角色纠偏相反，因此 **停止并归档**，不做 Slow−SlowShuf 评估结论。完整停训记录见 [`REPORT.md`](REPORT.md) §0/§5；新方向草案见 [`ROLE_REALIGNMENT_DRAFT.md`](ROLE_REALIGNMENT_DRAFT.md)。

## 1. 设计（相对 exp23 的扩容）
| 维度 | exp23 (v2) | exp27 (scale) |
|---|---|---|
| 可部署参数 | 2,445,352 | **14,049,068**（10–20M 目标内；<30M） |
| 状态 | 8 通道 × 48 = 384 | **12 通道 × 128 = 1536** |
| τ（轮） | 8 档 0.375–48 | **12 档 0.25–128**（log-spaced，init 0.5–256 messages） |
| 读出 | q 128 → readout 128 → 6×2048 | **q 512 → readout 768 → 6×2048**（低秩 query-conditioned MLP，接口不变） |
| 消息编码 | pool 64 → in 128 | pool 128 → in 256 |
| 辅助 probe（不部署） | 384→64→2048 (157,760) | **1536→128→2048 (460,928)** |
| 训练步数/样本 | 240 步 × batch 2 = 480 | 见 REPORT（目标 1500–2000 步 × batch 4，20–25min 上限） |
| 训练数据 | 9000 natural + 1600 synth (15.1%) | **36,013 行 = 24,899 natural + 11,114 synth (30.9%)**（已剔除与 eval/dev exact-pair 重合的 603 行），见 §2 |
| 目标 | probe + 每4步 shuf-NLL margin + q-drop 0.2 | probe + **in-batch InfoNCE** + **每2步 shuf-NLL margin(0.25)** + **q-drop 0.30** + τ 单独 lr×10/eps 1e-10 |
| 选 best | dev nat+synth own NLL | **content-first：dev nat/synth/fact 等权 reply NLL；tie-break mean gap**；另存 best_gap 诊断（不作主 ckpt） |

- 未改变：`SlowL3Runtime` 接口（`update_message` / `update_turn` / `readout` → `[6,2048]` CPU float32；state save/load；`state_vec` 动态维度）；`SlowL3Config` 旧字段语义，旧 exp19/exp23 ckpt 可直接加载（`src/test_compat.py` 验证）。

## 2. 数据（**准备记录**；`data/train_mix.jsonl` 已按用户指示清理，仅保留 `data_stats.json`/`DATA_CARD.md`/dev/eval 副本；`src/prepare_data.py` 22:16 重建 + `src/filter_train_pairs.py` 22:18 去泄漏）
- **train_mix 36,013 行**（原 ~256MB，已删）：natural 24,899 = exp23 `train_natural` 9000 + exp15 `train_natural` 过滤 history≥3 轮 15,899；synth 11,114 = exp23 `train_synth` 1,281（原 1600，剔除 168 命中 eval_fact_long + 151 命中 dev_synth）+ exp25 `synth_plus` age≤7 抽 10,117 后剔除 284 命中 dev_fact = 9,833；**synth 30.86%**（25–40% 目标内）。按完整内容去重（同 current/gold/fact 不同 history 保留）。median history 5 轮（max 19）；慢历史中位 245 tokens。**该文件已删，不再引用为可用数据；以下统计/日志为历史记录。**
- **age 窗口**：慢历史=最近 16 消息=8 轮；exp25 `synth_plus` fact_age 1–16 中 age≥8 的 fact 在慢窗口外；训练与 dev_fact 仅保留 **fact_age≤7**（48k→27,611 可用；抽 10,117）；exp23 synth（age 0–3）全保留（除 pair 过滤）。
- **exact-pair 去泄漏**：`filter_train_pairs.py` 流式剔除 603 行；`results/data_overlap_check.json` 显示 train 与 4 个 eval + 3 个 dev 的 (current,gold) 对重叠 **全 0**（仅 current 字符串有 26–61 条弱重合，保留）。注：Fast=exp15 在 fact_long 上有 415 行训练 pair 重合（eval 52/64 受影响）；exp15 在 natural_val/long/synth32 上 pair 重合 0。
- **dev**：`dev_natural`(64) + `dev_synth`(64) 同 exp23（可比）；`dev_fact`(64) 取自 exp25 `synth_plus/dev.jsonl`（held-out，按 fact_type 分层，未训练；不含 eval 冲突）。
- **eval**：`eval_natural_val`(160)、`eval_natural_long`(88 = long_dep)、`eval_synth32`(32)、`eval_fact_long`(64) 原样复制自 exp23；**`eval_natural_test` 未读**。
- 协议同 exp23：train/eval **target cap 64 / prompt cap 192 / 慢历史最近 16 消息 × 64 token**；train 时 history 超过 16 消息仅取最近 16 条。与 exp19 未 cap 不可直接比绝对值；与 exp23 同 cap 可比。
- exp25 状态：`synth_plus` 48k/1.2k 已落盘并使用；`exp_full_plus` 与 `train_mix`（120k）在 22:18 才落盘（晚于本实验准备），未重跑/未混入；natural 用 exp15/exp23 回退；报告注明。

## 3. 代码
- `src/slow_l3.py`：exp27 慢 L3 模型（12×128、12 τ、宽读出；旧 config 兼容；可选 `readout_style=film` 仅诊断保留）；`SlowL3Runtime`、`save_checkpoint`。
- `src/prepare_data.py`：数据混合/字段补齐/dev_fact/eval 复制/统计。
- `src/train_slow_l3_scale.py`：训练（state-specific 目标、content-first dev 选 best、中间 ckpt、deadline、peak guard）。
- `src/eval_slow_l3_scale.py`：NLL + paired bootstrap（C/Fast/Slow/SlowShuf/SlowZero/SlowStateOnly/FastSlow）。
- `src/summarize.py`：生成 `summary_scale_*.md/.csv`。
- `src/make_fusion_ckpt.py`：FastSlow fusion-only（exp15 fast + exp27 slow，elementwise sum，6 槽）。
- `src/test_slow_l3_state.py`：接口/持久化/延迟（CPU，无 Qwen）。
- `src/test_compat.py`：旧 exp23 ckpt 兼容 + exp17/product `SlowL3Module` 加载新 ckpt（只读）。
- `src/microbench_scale.py`：GPU 步时/显存 bench（batch 2/4）。
- `src/fast_msctx.py`、`src/fake_runtime.py`：exp15 fast 定义 / CPU 假运行时（仅 smoke）。

## 4. 历史复现命令（**仅存档，不再执行**；train_mix 与多余 ckpt 已删，content 方向已停）
```powershell
cd D:\SurgeMind\experiments\exp27_slow_scale
$env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'; $env:PYTHONUTF8='1'
# 1) bench（先看 batch2/4 步时与 peak，再定步数）
.\.venv\Scripts\python.exe src\microbench_scale.py --batches 2,4 --steps 4 --shuf-every 2 --out results\bench_scale.json
# 2) train（示例参数；实际见 REPORT 顶部与 run_gpu.ps1）
.\.venv\Scripts\python.exe src\train_slow_l3_scale.py --out checkpoints\slow_scale_seed20261218.pt --batch 4 --max-steps 1800 --eval-every 150 --save-every 150 --mid-every 600 --deadline 22:42 --device cuda
# 3) fusion-only ckpt
.\.venv\Scripts\python.exe src\make_fusion_ckpt.py --slow checkpoints\slow_scale_seed20261218.pt --fast ..\exp15_context_string_v2\checkpoints\msctx_natural_best.pt --out checkpoints\fast_slow_scale_seed20261218.pt
# 4) eval
.\.venv\Scripts\python.exe src\eval_slow_l3_scale.py --tag scale_seed20261218 --datasets eval_natural_val,eval_natural_long,eval_synth32,eval_fact_long --conditions C,Fast,Slow,SlowShuf,SlowZero,SlowStateOnly,FastSlow --no-gen --n-boot 500 --batch 4 --ckpt-slow checkpoints\slow_scale_seed20261218.pt --ckpt-fast ..\exp15_context_string_v2\checkpoints\msctx_natural_best.pt --ckpt-both checkpoints\fast_slow_scale_seed20261218.pt
# 5) tests + summary
.\.venv\Scripts\python.exe src\test_slow_l3_state.py --ckpt checkpoints\slow_scale_seed20261218.pt --out results\state_interface_test_scale.json
.\.venv\Scripts\python.exe src\test_compat.py --new-ckpt checkpoints\slow_scale_seed20261218.pt --out results\compat_test.json
.\.venv\Scripts\python.exe src\summarize.py --eval results\eval_scale_seed20261218.json --out-prefix results\summary_scale --tag scale_seed20261218
```

## 5. 产物索引
<!-- ARTIFACTS_INDEX -->
- 保留：`checkpoints/slow_scale_seed20261218.pt`（content-best step1350，错误方向文物，未评估/未用于产品）；`logs/`（训练/bench/prepare/overlap/fake eval 日志）；`results/`（`bench_scale*.json`、`data_overlap_check.json`、`train_slow_scale_seed20261218_dev.jsonl`、`..._steps.jsonl`、`_fake_eval/` 等）；`data/data_stats.json`、`data/DATA_CARD.md`、dev/eval 小副本；`MANIFEST.json`。
- 已删（用户指示清理）：`data/train_mix.jsonl`、`_step600.pt`、`_step1200.pt`、`_last.pt`、`_best_gap.pt`、`_fake_scale*.pt`。
- 未生成（因停训）：`eval_scale_seed20261218.json`、`summary_scale.*`、`state_interface_test_scale.json`、`compat_test.json`、`engine_compat_test.json`。
