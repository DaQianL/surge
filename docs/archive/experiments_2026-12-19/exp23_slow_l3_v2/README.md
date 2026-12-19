# exp23 — 慢弦 L3 v2：state-specific 目标修复尝试（2026-12-18）

> 新建目录，不覆盖 exp19；只读 exp19/exp15/exp9/exp13/product/docs；不改产品；不扩数据/不扩部署参数（仍 2,445,352）；不加 R 门控/FSRS/曲线公式；运行时无在线反传；test 封存未读。
> **完整报告见 [`REPORT.md`](REPORT.md)**；核心结论见 [`results/interpretation_v2_seed20261218.md`](results/interpretation_v2_seed20261218.md)。

## 一句话
**边际/基本负结果，但方向有效**：v2 目标（state-probe 对比 + 每 4 步真实 shuffled-NLL margin + q-dropout 0.2）让慢状态**真正开始承重**（Slow−SlowZero 从 exp19 的 −0.04~−0.11 扩大到 **−0.40~−0.63**），并在**自然 val 上首次把 Slow−SlowShuf 的 CI 翻负**（**−0.0019 [−0.0036,−0.0001]**，显著但仅 −0.06%、刚过线）；但 **long_dep/synth32/fact_long 均 NS 未复现**；Slow 仍明显不如 exp15 Fast（自然 +0.0466、synth +0.4332、fact +1.6832）；FastSlow fusion 仍不叠加（比 Fast +0.0502）；τ 仍几乎没动。**不能称“已解决慢状态内容问题”。**

## 关键工程发现（为什么之前慢/吃显存）
长 gold target / 长 current 的 batch 让 Qwen 图峰值冲到 **8.5–10.3GB**（WDDM 溢内存；microbench：短 batch 0.36s fwd/0.28s bwd/6.77GB；长 batch fwd 1.9–6.25s/**bwd 3.7–20.9s**/8.52–10.26GB）。exp15 快是因为 target cap 160 / prompt cap 180。v2 加 **target cap 64 + prompt budget 192 + batch 2** 后：**0.24–0.43s/step（均值 0.40）、peak 5.69GB**，240 步含 dev 共 128.7s。→ 以后 10 分钟 GPU 窗口可跑 1200–1500 步。

## 配置与产物
- 训练：Slow-only，batch 2，max_steps 240（best=240；deadline 21:31 未触发）；lr 1.5e-3 AdamW cosine+50 warmup；L = NLL_own + 0.5·L_state + 每 4 步 1.0·relu(0.2−(NLL_shuf−NLL_own.detach()))；q-dropout 0.2；λ_fo=0（一阶 prefix margin 需二次 Qwen backward，未用）；慢历史最近 16 消息×64 token；target cap 64 / prompt 192（与 exp19 未 cap 的绝对值不可直接比；同轮对照有效）。dev own 3.6855→2.8133（nat 2.8600/synth 2.5702；dev gap nat −0.0015/synth −0.0138）。
- 部署参数 **2,445,352**（模型同 exp19，未改 `slow_l3.py`）；**aux state-probe 157,760 仅训练用、不部署**（ckpt `aux_probe`；`SlowL3Runtime` 忽略；接口同 exp19，`test_slow_l3_state.py` 29/29 PASS）。
- τ_turns：`[0.3766, 0.7524, 1.4882, 2.9803, 5.9907, 11.8221, 23.9932, 47.8632]`（init `[0.375,0.75,1.5,3,6,12,24,48]`；未塌缩 max/min=127×，仍几乎没学开）。

| 条件 | 自然 val (160) | long_dep (88) | synth32 | fact_long (64) |
|---|---|---|---|---|
| C | 3.8717 | — | 3.4837 | 3.5623 |
| Fast（exp15, 2400 步） | **2.9694** | **3.0600** | **2.1313** | **0.6158** |
| Slow v2（240 步） | 3.0160 | 3.1306 | 2.5645 | 2.2990 |
| SlowShuf | 3.0179 | 3.1317 | 2.5644 | 2.2974 |
| SlowZero | 3.4121 | 3.5213 | 2.9910 | 2.9288 |
| FastSlow（fusion-only） | 3.0196 | 3.1351 | 2.6640 | 2.4091 |

关键 CI：**Slow−SlowShuf：自然 −0.0019 [−0.0036,−0.0001] 显著；long_dep −0.0011 [−0.0029,+0.0008] NS；synth +0.0001 NS；fact +0.0016 NS**；Slow−SlowZero 自然 −0.3961 [−0.4275,−0.3641]（synth −0.4264 / fact −0.6298）；Slow−Fast 自然 +0.0466 [+0.0158,+0.0798]；FastSlow−Fast 自然 +0.0502 [+0.0184,+0.0833]；FastSlow−Slow 自然 +0.0036 [+0.0006,+0.0067]。

## 文件
- 代码：`src/train_slow_l3_v2.py`、`src/microbench.py`、`src/common.py`（cap）、`src/eval_slow_l3.py`、`src/slow_l3.py`（同 exp19）、`src/make_fusion_ckpt.py`、`src/summarize.py`、`src/test_slow_l3_state.py`。
- ckpt：`checkpoints/slow_l3_v2_seed20261218.pt`（trained, step 240；sha256 见 `checkpoints/slow_l3_v2_meta.json`）、`_last.pt`、`fast_slow_l3_v2_seed20261218.pt`（=`slow_l3_v2_both_seed20261218.pt`，fusion-only）、`slow_l3_v2_meta.json`。
- 结果：`results/eval_v2_seed20261218.json`、`summary_v2_seed20261218.md/.csv`、`interpretation_v2_seed20261218.md`、`train_slow_l3_v2_seed20261218*.json*`、`state_interface_test_v2.json`。
- 日志：`logs/train_slow_l3_v2_seed20261218.log`、`logs/eval_v2_seed20261218.log`。

## 限制 / 未跑
单 seed；240 步 × batch 2（480 样本）；target cap 64/prompt 192 截断长样本（mismatch 362/10600）；dev gap 为负、eval 自然仅边际翻负；long_dep/synth/fact 未复现；τ 几乎未学；λ_fo 未用；A/BothSlowShuf/生成/封存 test/多 seed/GPU 延迟未跑；aux probe 不部署；未加 R 门控/FSRS。
**下一步**：多 seed + 1000–2000 步（现 0.40s/step、5.69GB；10–13min 可跑 1500 步）、每步真实 shuf margin/更强对比、state-only 读出消融、恢复 16 轮×128 token 慢历史、标准未 cap 协议复测、生成/test。
