# exp23 REPORT — 慢弦 L3 v2：state-specific 目标修复 Slow≈SlowShuf 的尝试（2026-12-18）

> 新建 `experiments/exp23_slow_l3_v2/`，不覆盖 exp19；只读 exp19/exp15/exp9/exp13/product/docs；不改产品；不加 R 门控/FSRS/曲线公式；运行时无在线反传；test 封存未读。
> 数据：exp9 `exp_full` unfiltered（结构清理、不做安全/内容过滤；与 exp19 同一份数据拷贝，未扩数据）；部署模型/参数不变（2,445,352；不扩参）。

## 0. 一句话结论（如实：边际/基本负结果）
**state-specific 目标让慢状态真正开始承重**：Slow−SlowZero 从 exp19 的 −0.04~−0.11 扩大到 **−0.40~−0.63**（约 4–10×；query-only/零状态显著更差）；**自然 val 上 Slow−SlowShuf 的 CI 首次翻负：−0.0019 [−0.0036, −0.0001]**（显著，但只有 −0.06%，刚过线）。**但**：long_dep −0.0011 NS、synth32 +0.0001 NS、fact_long +0.0016 NS → **未在长程/合成/事实子集复现**；Slow 仍明显不如 exp15 Fast（自然 +0.0466、synth +0.4332、fact +1.6832）；FastSlow fusion 仍不叠加（比 Fast +0.0502）；τ 仍几乎没动。**这不是“已解决慢状态内容问题”，只是方向有效的边际信号 + 一套已跑通、可扩展的 v2 训练/评测管线。**

## 1. 根因诊断（本轮关键工程发现：为什么之前 3–4.5s/step、peak 8–8.3GB）
- `src/microbench.py`（组件计时）显示：**短序列 batch**（rows 0–3，prompt 61–87 / target 23–37）：embed 58ms、slow_forward 179ms、qwen fwd+ce 357ms、**bwd 278ms、peak 6.77GB**；**长 target batch**（rows 4–7，含 target 128/96，seq≈197）：qwen fwd+ce 1926ms、**bwd 3662ms、peak 8.52GB**；未 cap 时最坏 **peak 10.26GB、fwd 6.25s、bwd 20.9s**（WDDM 溢到共享内存 → 整体变慢、贴近 8GB 上限）。
- exp15 快（0.36–0.45s/step，peak 6.31GB）是因为它做了 **target cap 160 / prompt cap 180**；exp19/初版 exp23 没 cap，长 gold/长 current 的 batch 拉高均值到 2.8–4.5s/step。
- **修复**：`common.py` 加 `TRAIN_MAX_TARGET_TOKENS=64`、`PROMPT_MAX_CONTEXT_TOKENS=192`（reserve 48 → 文本预算 128；current 过长由 `build_prompt` 截断）、`SLOW_MAX_MSGS=16 × SLOW_MAX_MSG_TOKENS=64`；训练 **batch 2**。结果：**0.24–0.43s/step（均值 0.40），peak 5.69GB（vram_alloc ~3.65GB）**。→ 以后 10 分钟 GPU 窗口可跑 1200–1500 步；本轮受时间限制只跑了 240 步。
- 注意：cap 64 截断长 gold/长 current（mismatch=362/10600 行；target 均值约 30 tokens），**本轮数值与 exp19 未 cap 不可直接比绝对值**；同轮对照（C/Fast/Slow/SlowShuf/SlowZero/FastSlow）有效。

## 2. v2 目标（状态特异；不扩参、不扩数据）
`L = NLL_own + λ_state·L_state + (每 4 步) λ_shuf·relu(margin_shuf − (NLL_shuf − NLL_own.detach()))`
- `NLL_own`：冻结 Qwen 上 own 慢状态 6×2048 prefix 的 teacher-forced reply NLL（唯一经过 Qwen 的项）。
- `L_state`（训练专用 state probe，**不部署**）：`probe: 384→64→2048`（157,760 参数）从 h 预测 gold reply token 的冻结 Qwen 均值嵌入；`L_state = (1−cos(probe(h_own), g)) + relu(0.1 − (cos_own − cos_shuf))`，`h_shuf` = batch 内另一行状态（循环错位）；迫使 h 携带样本特异、可预测回复的信息且 own 优于 shuf。probe 存 ckpt `aux_probe`，`SlowL3Runtime` 不加载；**部署参数仍 2,445,352**。
- 真实 shuffled-NLL margin：每 4 步单独一次 Qwen forward+backward（**顺序 backward，不叠双图**）：`λ_shuf·relu(0.2 − (NLL_shuf − NLL_own.detach()))`（`NLL_shuf` 用同一 q、另一行 h 的 prefix）；own 图先 backward 释放，再做 shuf 图；显存不叠加（peak 5.69GB 证实）。
- **q-dropout 0.2**（仅训练）：每行 20% 概率把 query 向量清零（own/shuf 用同一 dropped q）→ 逼读出依赖慢状态；评估不丢。
- `λ_fo`（一阶 prefix margin，`g=∂NLL/∂prefix`）**默认 0、本轮未用**：`torch.autograd.grad` 需第二次完整 Qwen backward，导致 step >5s，已关闭（代码保留，`--lambda-fo > 0` 可启用）。
- 其它：shuffle 用 batch 内循环错位（batch 2 → 互换）；`h_shuf=h_own[perm]` 零额外 slow forward；每 4 步真实 shuf pass 重算 slow 前向（便宜）。

## 3. 训练（240 步，128.7s，peak 5.69GB）
- 配置：Slow-only；batch 2；max_steps **240**（best=240；deadline 21:31 未触发）；lr 1.5e-3 AdamW(β=0.9/0.95, wd 0.01)，cosine+50 warmup，clip 1.0；q-dropout 0.2；shuf-nll-every 4；λ_state 0.5；λ_shuf 1.0；margin_state 0.1；margin_shuf 0.2；seed 20261218；`PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True`。
- 数据：train natural 9000 + synth 1600（同 exp19，未扩）；dev 64 自然 + 64 合成；eval 独立（同 exp19 切分）。
- 耗时：0.24–0.43s/step，均值 **0.40s/step**；训练循环 240 步 + 每 40 步 dev（own+shuf 两遍）共 **128.7s**；**peak 5.69GB**（alloc 3.65GB）。
- dev（own vs shuf 两遍）：untrained own 3.6855 → step 40 3.6155 → 80 3.0785 → 120 2.9498 → 160 2.8847 → 200 2.8311 → **240 2.8133**；final nat own 2.8600 / synth 2.5702；**dev gap(shuf−own)：nat −0.0015 / synth −0.0138**（dev 上 own 略差，说明效应在噪声边缘）；L_state 1.05→0.29；真实 shuf_gap 在训练 batch 上波动（step 225 批 +0.0499、step 200 +0.0003、step 150 +0.0159）。
- τ：turns=[0.3766,0.7524,1.4882,2.9803,5.9907,11.8221,23.9932,47.8632] vs init [0.375,0.75,1.5,3,6,12,24,48] → **仍几乎没动**（未塌缩，max/min=127×；240 步/短 schedule 下 τ 学习信号弱）。
- best ckpt：`checkpoints/slow_l3_v2_seed20261218.pt`（trained=true, step=240, deployable 2,445,352, aux 157,760；`test_slow_l3_state.py` **29/29 PASS**，24 轮 save→load 续跑一致）。

## 4. 评估（57.9s；21:28:54 完成；GPU 已释放）
条件：C / Fast（exp15 `msctx_natural_best.pt`, step 2400, 659,512）/ Slow（v2, 240 步）/ SlowShuf（循环 offset 7）/ SlowZero（零状态+own query）/ FastSlow（**fusion-only** = exp15 fast + v2 slow，未联合训练）；datasets `eval_natural_val`(160) + `eval_synth32`(32) + `eval_fact_long`(64)；batch 4；bootstrap 500；**无 A、无 BothSlowShuf、无生成、test 封存**。

### 4.1 reply-token NLL ↓（target cap 64 / prompt 192）
| 条件 | 自然 val (160) | long_dep (88) | synth32 | fact_long (64) |
|---|---|---|---|---|
| C | 3.8717 | — | 3.4837 | 3.5623 |
| Fast（exp15, 2400 步） | **2.9694** | **3.0600** | **2.1313** | **0.6158** |
| Slow v2（240 步） | 3.0160 | 3.1306 | 2.5645 | 2.2990 |
| SlowShuf | 3.0179 | 3.1317 | 2.5644 | 2.2974 |
| SlowZero | 3.4121 | 3.5213 | 2.9910 | 2.9288 |
| FastSlow（fusion-only） | 3.0196 | 3.1351 | 2.6640 | 2.4091 |

all-token NLL：自然 C 3.6762 / Fast 2.8199 / Slow 2.8642 / SlowShuf 2.8659 / SlowZero 3.2361 / FastSlow 2.8687；synth C 2.8314 / Fast 1.6793 / Slow 2.0272 / SlowShuf 2.0273 / SlowZero 2.3902 / FastSlow 2.1119；fact C 2.7828 / Fast 0.4743 / Slow 1.7723 / SlowShuf 1.7709 / SlowZero 2.2683 / FastSlow 1.8619。
fact-span NLL：synth C 5.2923 / Fast 2.7693 / Slow 4.0790 / SlowShuf 4.0702 / SlowZero 4.6444 / FastSlow 4.1825；fact_long C 6.7417 / Fast 0.7334 / Slow 4.7611 / SlowShuf 4.7234 / SlowZero 5.7859 / FastSlow 4.8517。

### 4.2 配对 bootstrap（ΔNLL=a−b，500 次；负=a 更好）
| 数据集 | 比较 | ΔNLL | 95% CI | 显著 |
|---|---|---|---|---|
| 自然 val | **Slow−SlowShuf** | **−0.0019** | **[−0.0036, −0.0001]** | **是** |
| 自然 val | Slow−SlowZero | −0.3961 | [−0.4275, −0.3641] | 是 |
| 自然 val | Slow−Fast | +0.0466 | [+0.0158, +0.0798] | 是 |
| 自然 val | FastSlow−Fast | +0.0502 | [+0.0184, +0.0833] | 是 |
| 自然 val | FastSlow−Slow | +0.0036 | [+0.0006, +0.0067] | 是 |
| long_dep | Slow−SlowShuf | −0.0011 | [−0.0029, +0.0008] | 否 |
| long_dep | Slow−SlowZero | −0.3907 | [−0.4392, −0.3488] | 是 |
| long_dep | Slow−Fast | +0.0705 | [+0.0208, +0.1315] | 是 |
| long_dep | FastSlow−Fast | +0.0751 | [+0.0271, +0.1369] | 是 |
| long_dep | FastSlow−Slow | +0.0046 | [+0.0008, +0.0091] | 是 |
| synth32 | **Slow−SlowShuf** | +0.0001 | [−0.0085, +0.0088] | 否 |
| synth32 | Slow−SlowZero | −0.4264 | [−0.5893, −0.2957] | 是 |
| synth32 | Slow−Fast | +0.4332 | [+0.1970, +0.6854] | 是 |
| synth32 | FastSlow−Fast | +0.5326 | [+0.2949, +0.7851] | 是 |
| synth32 | FastSlow−Slow | +0.0995 | [+0.0711, +0.1283] | 是 |
| fact_long | **Slow−SlowShuf** | +0.0016 | [−0.0251, +0.0296] | 否 |
| fact_long | Slow−SlowZero | −0.6298 | [−0.7255, −0.5340] | 是 |
| fact_long | Slow−Fast | +1.6832 | [+1.5413, +1.8428] | 是 |
| fact_long | FastSlow−Fast | +1.7933 | [+1.6336, +1.9656] | 是 |
| fact_long | FastSlow−Slow | +0.1100 | [+0.0718, +0.1479] | 是 |

慢−C 原始差（未列 CI）：自然 −0.8557；synth −0.9192；fact_long −1.2633（Slow 大幅优于 C，但 SlowZero 也优，状态内容证据看 Slow−Zero）。

## 5. 与 exp19 对比（读法）
| 指标 | exp19（150 步, batch4, 无 cap） | exp23 v2（240 步, batch2, cap64） | 读法 |
|---|---|---|---|
| Slow−SlowShuf 自然 | +0.0003 [−0.0012,+0.0015] NS | **−0.0019 [−0.0036,−0.0001] 显著** | 首次翻负，但极小/边缘 |
| Slow−SlowShuf 长程 | −0.0002 NS | −0.0011 [−0.0029,+0.0008] NS | 未复现 |
| Slow−SlowShuf synth / fact | −0.0038 / +0.0032 NS | +0.0001 / +0.0016 NS | 未复现 |
| Slow−SlowZero 自然 | −0.0385 | **−0.3961** | 状态承重 ↑≈10× |
| Slow−SlowZero synth / fact | −0.0720 / −0.1113 | **−0.4264 / −0.6298** | ↑≈6× |
| Slow−Fast 自然 | +0.0222 | +0.0466 | 相对 Fast 更差（预算/cap 不同） |
| FastSlow−Fast 自然 | +0.0698 | +0.0502 | fusion 仍有害 |
| FastSlow−Slow 自然 | +0.0476 | +0.0036 | Slow 变强到接近 fusion；fusion 仍无增益 |
| τ_turns max/min | 127×（几乎未动） | 127×（几乎未动） | τ 仍没学开 |
| peak VRAM / step 时间 | 8.04–8.29GB / ~3s | **5.69GB / 0.40s** | 根因修复：cap 64+prompt192+batch2 |

## 6. 失败 / 限制 / 诚实边界
- **边际正信号、总体基本负结果**：仅自然 val 的 Slow−SlowShuf CI<0（−0.0019），long_dep/synth/fact 均 NS；dev gap 为负；不能宣称“慢状态内容有效”已解决。Slow 仍明显不如 exp15 Fast；fusion 仍不叠加。
- **协议变化**：cap 64（target）/prompt 192 截断长样本（mismatch 362/10600），与 exp19 未 cap 数值不可直接比；跨轮比较仅作方向参考。
- **训练预算小**：240 步 × batch 2 = 480 样本（exp19 150×4=600；Fast 2400×4=9600）；单 seed；无早停（best 在最后一步，仍在下降趋势）；τ 几乎未学；λ_fo 未用；state probe 仅训练、未部署；未做 aux 权重/每步 shuf 的消融。
- **未跑**：A、BothSlowShuf、生成小样/合成 recall、封存 `eval_natural_test`、多 seed、GPU 延迟、长历史（16 轮×128 token）消融。
- **数据**：exp_full unfiltered（聚合统计见 exp19 `data/DATA_CARD.md`；本报告不贴原文）；不做安全结论。
- **机制边界**：未加 R 门控/FSRS/曲线公式；遗忘/涌现保留后续 CPU 另做；不改产品；exp17 接口兼容（`SlowL3Runtime` 可直接加载 v2 ckpt；`aux_probe` 被忽略；部署参数不变）。

## 7. 下一步（按证据优先级）
1. **多 seed + 1000–2000 步**（现在 0.40s/step、peak 5.69GB → 10–13 分钟可跑 1500 步）：验证 Slow−SlowShuf 是否稳定为负、效应能否放大；best 在第 240 步仍降，延长训练很可能改善。
2. **加强 state-specific 目标**：(a) 每步真实 shuf-NLL margin（而非每 4 步；或 batch 4 但保持 cap，用梯度累积/两段 backward）；(b) 更大 λ_state / margin；增加 **state-only 读出消融**（query 不进读出或仅作门控；看 SlowZero/SlowShuf 差距）；(c) 对比损失用 in-batch negatives + 更长 shuffle；(d) 给 h 加 LayerNorm/信息瓶颈正则，防状态塌成通用偏置。
3. **恢复慢历史**：16 轮 × 128 token（配 target cap 64 与 batch 2，显存应仍 <7GB）；测长程更充分。
4. **标准协议复测**：未 cap/统一 target 长度下重评 Slow/Fast/SlowShuf/A；加生成与 recall、封存 test（仅一次）；A/BothSlowShuf 补齐。
5. **τ 学习**：更长训练/更高 τ 学习率/τ 先验正则；检查 τ 是否仍不动（当前 τ 几乎=初值）。
6. 产品/exp17：先不要把 v2 当成“慢状态有效”的依据；若要接，只读 `slow_l3_v2_seed20261218.pt`（接口同 exp19；`aux_probe` 不加载），并标注边际结果。

## 8. 文件与复现
- 代码：`src/train_slow_l3_v2.py`（v2 目标/训练）、`src/microbench.py`（根因诊断）、`src/common.py`（cap 64/prompt 192）、`src/eval_slow_l3.py`、`src/slow_l3.py`（同 exp19，未改）、`src/make_fusion_ckpt.py`、`src/summarize.py`、`src/test_slow_l3_state.py`。
- ckpt：`checkpoints/slow_l3_v2_seed20261218.pt`（trained, step 240, best 240；deployable 2,445,352；aux_probe 157,760 训练专用；sha256 见 `checkpoints/slow_l3_v2_meta.json`）、`_last.pt`、`fast_slow_l3_v2_seed20261218.pt` / `slow_l3_v2_both_seed20261218.pt`（fusion-only）、`checkpoints/slow_l3_v2_meta.json`。
- 结果：`results/eval_v2_seed20261218.json`、`results/summary_v2_seed20261218.md/.csv`、`results/interpretation_v2_seed20261218.md`、`results/train_slow_l3_v2_seed20261218.jsonl`、`results/train_slow_l3_v2_seed20261218_summary.json`、`results/state_interface_test_v2.json`。
- 日志：`logs/train_slow_l3_v2_seed20261218.log`、`logs/eval_v2_seed20261218.log`、`logs/train_slow_l3_v2_seed20261218.stdout.log`。
- 复现：
```powershell
cd D:\SurgeMind\experiments\exp23_slow_l3_v2
$env:PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True'
python src\train_slow_l3_v2.py --out checkpoints\slow_l3_v2_seed20261218.pt --batch 2 --max-steps 240 --eval-every 40 --save-every 20 --deadline 21:31 --lambda-fo 0 --shuf-nll-every 4 --q-dropout 0.2 --device cuda --seed 20261218
python src\make_fusion_ckpt.py --slow checkpoints\slow_l3_v2_seed20261218.pt --fast D:\SurgeMind\experiments\exp15_context_string_v2\checkpoints\msctx_natural_best.pt --out checkpoints\fast_slow_l3_v2_seed20261218.pt
python src\eval_slow_l3.py --tag v2_seed20261218 --datasets eval_natural_val,eval_synth32,eval_fact_long --conditions C,Fast,Slow,SlowShuf,SlowZero,FastSlow --no-gen --n-boot 500 --batch 4 --ckpt-slow checkpoints\slow_l3_v2_seed20261218.pt --ckpt-fast D:\SurgeMind\experiments\exp15_context_string_v2\checkpoints\msctx_natural_best.pt --ckpt-both checkpoints\fast_slow_l3_v2_seed20261218.pt
python src\test_slow_l3_state.py --ckpt checkpoints\slow_l3_v2_seed20261218.pt --out results\state_interface_test_v2.json
```
