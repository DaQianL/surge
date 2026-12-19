**一句话**：v2 的 state-specific 目标（state-probe 对比 + 每 4 步真实 shuffled-NLL margin + q-dropout 0.2）**让慢状态真正承重**（Slow−SlowZero 从 exp19 的 −0.04~−0.11 扩大到 **−0.40~−0.63**，≈4–10×），并在**自然 val 上把 Slow−SlowShuf 的 CI 首次翻负**（**−0.0019 [−0.0036, −0.0001]**，显著但效应量极小/刚过线）；但 **long_dep（−0.0011 NS）、synth32（+0.0001 NS）、fact_long（+0.0016 NS）未复现**；Slow 仍明显不如 exp15 Fast（自然 +0.0466），FastSlow fusion 仍不叠加（比 Fast +0.0502，比 Slow +0.0036）；τ 仍几乎没动。**结论：边际/基本负结果——目标改动方向有效（状态开始被读出使用），但尚未证明慢状态内容带来稳健的上下文增益，不能称“已解决”。**

**根因诊断（本轮重要工程发现）**：之前 2.8–4.5s/step、peak 8.04–8.29GB 且贴近 8GB 的原因不是 aux 损失，而是**长 gold target / 长 current 的 batch**：microbench 显示短 batch fwd 357ms/bwd 278ms/peak 6.77GB；长 batch（target 128/96）fwd 1.9–6.25s/**bwd 3.7–20.9s**/**peak 8.52–10.26GB**（WDDM 溢内存）。exp15 快（~0.36s/step, peak 6.31GB）是因为它做了 target cap 160 / prompt cap 180。v2 加 **target cap 64 + prompt budget 192** 后：**0.24–0.43s/step（均值 0.40），240 步含 eval 共 128.7s，peak 5.69GB**（batch 2）。→ 以后 GPU 窗口 10 分钟可跑 ~1200–1500 步。

**训练（exp23_slow_l3_v2，不改 exp19）**：Slow-only，batch 2，max_steps **240**（best=240；deadline 21:31 未触发），lr 1.5e-3 AdamW cosine+50 warmup、wd 0.01、clip 1.0；L = NLL_own + 0.5·L_state + 每 4 步 1.0·relu(0.2 − (NLL_shuf − NLL_own.detach()))；q-dropout 0.2；**λ_fo=0**（一阶 prefix margin 需额外一次 Qwen backward，太慢，关掉；未用）；`L_state = (1−cos(probe(h_own), gold_emb)) + relu(0.1 − (cos_own − cos_shuf))`，gold_emb=gold reply token 的冻结 Qwen 均值嵌入；**probe 384→64→2048 = 157,760 参数，仅训练用、不部署**（存在 ckpt `aux_probe`，SlowL3Runtime 忽略；部署参数仍 **2,445,352**）。dev（64 自然+64 合成，**own vs shuf 两遍评测**）：own 3.6855→**2.8133**；final nat own 2.8600 / synth 2.5702；**dev gap（shuf−own）nat −0.0015 / synth −0.0138（dev 上 own 略差）**；L_state 1.05→0.29。τ_turns（learned）=[0.3766,0.7524,1.4882,2.9803,5.9907,11.8221,23.9932,47.8632] vs init [0.375,0.75,1.5,3,6,12,24,48] → **仍几乎没动**（max/min=127×，未塌缩；240 步不足）。

**评估（21:28:54，57.9s：natural 35.8s + synth 4.8s + fact 9.6s + bootstrap 500；batch 4；无 A/BothSlowShuf；无生成）**

reply NLL ↓（target cap 64/prompt 192；**与 exp19 未 cap 的绝对值不完全可比**；同轮对照有效）：

| 条件 | 自然 val (160) | long_dep (88) | synth32 | fact_long (64) |
|---|---|---|---|---|
| C | 3.8717 | — | 3.4837 | 3.5623 |
| Fast（exp15, 2400 步） | **2.9694** | **3.0600** | **2.1313** | **0.6158** |
| Slow v2（240 步） | 3.0160 | 3.1306 | 2.5645 | 2.2990 |
| SlowShuf | 3.0179 | 3.1317 | 2.5644 | 2.2974 |
| SlowZero | 3.4121 | 3.5213 | 2.9910 | 2.9288 |
| FastSlow（fusion-only） | 3.0196 | 3.1351 | 2.6640 | 2.4091 |

配对 bootstrap（ΔNLL=a−b，500 次按行重采样 token 加权）：
- **Slow−SlowShuf：自然 −0.0019 [−0.0036,−0.0001]（CI<0，显著，但仅 −0.06%）**；long_dep −0.0011 [−0.0029,+0.0008] NS；synth32 +0.0001 [−0.0085,+0.0088] NS；fact_long +0.0016 [−0.0251,+0.0296] NS。
- **Slow−SlowZero：自然 −0.3961 [−0.4275,−0.3641]；long_dep −0.3907 [−0.4392,−0.3488]；synth −0.4264 [−0.5893,−0.2957]；fact_long −0.6298 [−0.7255,−0.5340]** → 状态内容大幅承重（exp19：−0.0385/−0.0444/−0.0720/−0.1113）。
- Slow−Fast：自然 +0.0466 [+0.0158,+0.0798]；long_dep +0.0705 [+0.0208,+0.1315]；synth +0.4332 [+0.1970,+0.6854]；fact_long +1.6832 [+1.5413,+1.8428] → Slow 仍明显不如 exp15 Fast。
- FastSlow−Fast：自然 +0.0502 [+0.0184,+0.0833]；long_dep +0.0751；synth +0.5326；fact_long +1.7933 → fusion 仍不叠加、反而伤害 Fast；FastSlow−Slow：自然 +0.0036 [+0.0006,+0.0067]、synth +0.0995、fact_long +0.1100 → 把 v2 slow prefix 加到 exp15 fast 上仍轻微有害。
- Slow−C 原始差：自然 −0.8557；synth −0.9192；fact_long −1.2633（大幅优于 C；但 SlowZero 也大幅优于 C，见 Slow−Zero 才是状态内容证据）。

**与 exp19 对比（同口径读）**：① Slow−SlowZero 效应放大约 4–10×（状态从“几乎不被用”到“承重”）；② Slow−SlowShuf 自然从 +0.0003 NS → −0.0019 CI<0（边际翻负）；但 long_dep/synth/fact 仍 NS；③ Slow 相对 Fast 更差（+0.022→+0.047；cap64/240步/batch2 不同预算）；④ FastSlow−Slow 从 +0.0476 缩到 +0.0036（Slow 本身变强到接近 fusion），但 fusion 仍无增益；⑤ τ 仍几乎没学。

**限制/未跑**：单 seed；240 步短训、batch 2（480 样本）；**target cap 64 / prompt 192** 截断部分长 gold/长 current（mismatch=362/10600；均值 target ~30），与 exp19 未 cap 数值不可直接比；dev gap 为负、eval 自然仅边际翻负 → 效应在噪声边缘；synth/fact/long_dep 未复现；τ 几乎未学；λ_fo 未用；A/BothSlowShuf/生成/封存 test/多 seed/GPU 延迟未跑；aux probe 不部署；未加 R 门控/FSRS。**下一步**：多 seed + 1000–2000 步（现在 0.4s/step，10–13min 可跑完）、state-only 读出/更弱 query 路径消融、提高 λ/margin 或每步真实 shuf margin、恢复 16 轮×128 token 慢历史（配 target cap）、标准未 cap 评测协议、生成与封存 test。
