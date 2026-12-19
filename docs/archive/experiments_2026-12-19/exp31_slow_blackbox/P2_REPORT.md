# exp31_slow_blackbox — P2 尝试 1 报告（2026-12-19 12:25–12:52；单 Qwen 前向/cache；未反传/未训 Qwen；test 未读；direct 未跑）

> **结论（先说）：P2 第一轮未通过预注册门禁——G1 内容泄漏门禁 FAIL、G4 raw gate 校准 FAIL；G2 风格保持仅在改用 raw low-rank style target 的 run1 通过（残差 style target 的 run0 FAIL）；G5 PASS；G3/direct 未跑（因 G1/G4 不达，按规则不跑 direct/test）；不宣称 P2 成功/泄漏已修。** 这是一次有价值的负结果 + 关键 ceiling 证据，下一轮（P2b/P3）方向明确（见 §7）。
> 约束：Qwen3.5-2B 冻结、仅前向/cache（no-grad、单进程、未反传/未训练）；不手写 tone/策略/11act 标签；无 reply NLL/fact 主目标；未改 product、未删数据、未读 `labeled_test`；旧 nohistory_BUG 归档保留；direct 未运行（故未做 judge/人评；不伪造）。
>
> **P2b/P3 修正（13:05，见 `P3_REPORT.md` §4）**：`src/p3_eval_g1.py` 的**正对照全部失败**（即使 `z_reply` 也预测不了 topic/content_bin/hash/entity：topic kNN=.573=多数类、content_bin 正对照 .534、hash R² 负、entity 数值爆炸）→ **G1 不是“无内容可恢复证据”，而是“当前标签/探针测不了/不可判（G1-C）”**；本轮 G1 应正式标 **FAIL + 工具无效**；不宣称泄漏已修，也不宣称已证明无泄漏。run2（slot_orth .3）G2 仍 PASS、slot mean cos .117→.027（max .996 未修）、G4 新 gate 仍 FAIL（tone raw_pre 76.58%/8.25% 有进展但未达 85%；Platt 与两极冲突；content 目标无信号）；**不请求 Qwen direct 窗口、不读 test**。下文 §4.2 的“无内容可恢复/近随机”读法以本修正为准。
>
> **再修正（13:08，`P3_REPORT.md` §8）**：① **slot 度量**：本报告/`p2_eval.json` 的 `slot_pair_cos` 是**跨样本**混算（把不同样本的 slot 放一起），不是同一样本 6 槽；按同一样本 6 槽重算：run1 mean .9701/max .9905（真塌缩），**run2 mean .1302/max .3492（max 已≤.5）**；再经 per-sample Gram whitening（post-hoc）mean .0001/max .0002；此前“slot max .998/.996 塌缩”的表述按此更正。② 内容标签：**bow_svd8 是唯一通过正对照的内容标签**（z_reply ridge R² .3315）；G1 重判仍 **G1-C**（full R² 负/≤chance、无泄漏证据；严格 ΔCI 3 项未过）；其余标签仍无效。③ tone 小网格 CPU 最佳 raw_pre 66.08%/14.42%（不如 full-batch 76.58%/8.25%，均未达 85）；content Δbow_svd8 对 h 探针 .486≈chance（目标不可学）；G4 仍 FAIL；**仍不请求 direct**。

## 1. 数据/特征抽取（真实冻结 Qwen；`data/qwen_features/`）
- 模型：Qwen3.5-2B frozen（hidden 2048，bf16，末层 `last_hidden_state`；只前向 no-grad；单 Qwen 进程）。**未反传/未训练/未 LoRA Qwen**。
- **发现并修复数据格式 bug**：exp28 `context` 是 `[{role,content}]` 消息列表（不是 exp27 的 `{user,assistant}` pairs）；首轮沿用 pairs 解析导致 `kept_history_turns=0`（模型只看到 system+current）。**首轮 5000+1600 结果已归档 `data/qwen_features_nohistory_BUG/`，不用于任何训练/结论**（保留为 ops 负记录）。修复：`context_to_pairs()` 转成 user/assistant pairs、`apply_chat_template(system+history+current)`，prompt cap 256 内丢最旧轮；dry-run 验证 kept_hist>0。
- 重抽（正确历史）：**train 4000 行 / 94 dialogues；val 1200 行 / 29 dialogues**（时间盒内缩小；只 train/val；**test 未读**）；耗时 **408.7s**（13.5 rows/s）；**peak_alloc 4.18GB / reserved 4.80GB**（总 used ~6.4GB 含环境 1.8GB；<7.2GB；free virtual 期间 8.8–16.7GB，未触发暂停）。
- **短历史窗口**：`kept_history_turns_mean` train 2.42 / val 2.35（cap 256；dropped 0.44/0.50 轮）；prompt_len mean 214/p95 252/max 256；target mean 30.2/max 64；user_truncated=0；kept/drop 记录在 `data/qwen_features/extract_stats.json`。**长程历史留后续**。
- 特征：`z_ctx`（mean(h[:P-1])，context+history）、`z_cur`（h[P-1]，生成位）、`z_reply`（mean(h[P-1:P-1+T])，仅目标）、`z_reply_last`；fp16 缓存（train 69.6MB / val 22.3MB）；`z_ctx` vs `z_reply` cos 0.648（train）。抽取脚本 `src/extract_qwen_features.py`；修正后**不再重跑 Qwen**。

## 2. 目标与自监督标签（`src/p2_train_eval.py`；train-fit）
- **content 目标（仅泄漏探针/对抗，非 slow 主目标）**：`content_hash(assistant)` = signed char 3-gram crc32 64-d L2 归一；粗内容轴 `ybin` = train hash top-SVD v1 中位分裂（val pos rate .5）。
- **content predictor**：随机投影 1024 维 + ridge（λ=10；中心化 target + 截距）从 `[z_ctx,z_cur]` 预测 `z_reply`：**train R² .5411 / val R² .1592**（明显过拟合；首版漏截距 R² −0.87 已修，但 val 仍低）。
- **style target（run0 = P2_PLAN 残差方案）**：`z_style = top-64 PCs of (z_reply − content_pred)`，标准化；top64 解释残差方差 61.15%。**Ceiling 发现：残差 z_style 从 context 线性不可预测**（见 §3）。→ **run1 改用 raw z_reply top-16 PCA（标准化；解释原始 reply 方差 45.0%）**作为 tradeoff 对照。
- **gate 自监督目标**（非人评真值）：`y_tone = I(Δstyle_i > median)`，`Δstyle_i = ||z_style_i − z_style_donor||`（donor=另一对话）；`y_content = I(Δcontent_i > median)`，`Δcontent_i = 1 − cos(hash_i, hash_donor)`；pos rate：y_tone .50、y_content .434。BCE + 0.5·middle-band 惩罚；无 clip/硬切；raw/effective 分报；Brier/ECE 仅对上述自监督 target。
- **模型**：`P2SlowNet` **8.19M**（run1 8.08M）：encoder `Linear(4224→128)→…→bottleneck(64/32)→64`；12×64 慢状态（τ 可学，P1 式 message 软权重/软 L2 R=3；无 Qwen）；`style_head`（LayerNorm(h_unit)→256→r）；`soft_head` 6×2048（768→512→12288，~6.7M）+ style 辅助 readout；`slow_mod_head`（64）与 P1 式 base 75%+学习 25% 混合；`gate_head`（→2 logits）；content GRL probe（768→64→64）；`next_head`（768→256→768）；`h_ln` LayerNorm（run1 加入，缓解 h 近常数）。
- **loss（run0）**：style 1.0 + soft .4 + gate 1.0(+mid .5) + λ_adv 2.0 + slowmod .2 + h-orth .2 + next .15；input content orth r=8；bottleneck 32；7 epochs lr 2e-3（3s/epoch）。
- **loss（run1）**：style **raw lowrank r16** 1.0 + soft .2 + gate 1.0(+mid .5) + λ_adv 0.2 + slowmod .1 + next .05；**input orth 0 / h-orth 0**；bottleneck 64；12 epochs lr 3e-3（~2–3s/epoch）。

## 3. Ceiling 诊断（先于重训；CPU/numpy；`results/p2/` + 日志；不改缓存）
| 目标 | 从 context（z_ctx+z_cur 1024 随机投影 ridge）预测的 val R² / cos | 说明 |
|---|---:|---|
| raw z_reply（全 2048） | **0.272 / 0.874** | 内容/风格大部分可由 context 预测；但全维含大量噪声 |
| raw z_reply top-8 / 16 / 32 / 64 PCA | **0.376 / 0.400 / 0.353 / 0.302**（cos .993/.985/.968/.934） | **raw low-rank 可学**（r16 最好） |
| content-residual z_style（λ=10） | **−0.039 / −0.312** | **不可预测**（train 过拟合，val 无信号） |
| content-residual z_style（λ=100 / 1000） | −0.068 / −0.119（cos 负） | 调 λ 也救不了 |
- 另：run0 的 h_unit 跨样本 pairwise cos **mean .9915 / min .907 / max 1.0**（h 变化近塌缩；orth+adv+bottleneck+初版训练过强）；这是 run0 style≈0 的直接原因之一。
- **结论**：P2_PLAN 的“content 残差化 z_style”目标在当前 4k 样本/线性 content predictor 下 **不可从 context 预测** → G2 必败（run0 实测 R²≈−.03~−.09）。raw low-rank target 可学（G2 可过），但把内容重新带入 → G1 风险（run1 实测见 §4）。这是本轮最重要的负结果/设计教训。

## 4. 门禁结果（val；`results/p2/run0/p2_eval.json` 与 `results/p2/run1_rawstyle/p2_eval.json`）
### 4.1 总表
| Gate | run0（resid style, orth 8, λ_adv 2, bn32, 7ep） | run1（raw lowrank r16, orth 0, λ_adv .2, bn64, 12ep） |
|---|---|---|
| **G1 内容泄漏**（ridge+kNN+RFF；full−shuffled/current-only Δacc≤.05 且 95%CI upper≤.05；hash ΔR²≤.05 同 CI） | **FAIL**（2 项 CI upper 略超；且探针≈随机=退化解空洞） | **FAIL**（kNN full−shuffled Δacc .0167 CI upper .064；hash full−current-only ridge ΔR² +.1605、RFF +.4843） |
| **G2 风格保持**（style_resid full R² ≥ max(shuf,cur,zero)+.05 且显著；ridge/kNN/RFF） | **FAIL**（full R² −.029/−.079/−.093，cos ≈.01） | **PASS**（full R² **.384/.289/.354**，cos **.636/.557/.620**；shuf/cur/zero 均负；Δ vs max baseline **+.607/+.537/+.873**，显著） |
| **G4 raw gate 校准**（raw high-conf≥85%、middle<10%） | **FAIL**（raw tone 0%/37.6%；content 0%/79.5%；eff 67.9%/25.6%） | **FAIL**（raw tone 3.08%/76.33%；content 0.5%/75.08%；eff 29.8%/34.7%） |
| **G5 τ/历史/顺序/重启** | **PASS**（τ 5/12 >5%、0 >20%、distinct；hist L2 .232；order L2 1.208；restart 0.0） | **PASS**（τ 11/12 >5%、0 >20%、distinct；hist L2 .183；order L2 .986；restart 0.0） |
| **G3 direct 内容保持** | not run | not run |
| **overall** | **FAIL** | **FAIL**（G1/G4 不达） |

### 4.2 G1 细节（run1；principal failed）
- 内容探针（train on full train states; eval val）：
  - content_bin_acc（ridge/kNN/RFF）：full **0.494/0.507/0.503**；shuffled 0.486/0.490/0.498；current-only 0.500/0.500/0.500；zero 0.500。
  - content_hash R²（ridge/kNN/RFF）：full **−0.127/−0.141/−0.172**；shuffled −0.126/−0.140/−0.176；current-only −0.287/−0.162/−0.657；zero −0.157/−0.152/−1.558。
  - → **full≈shuffled≈chance**：没有“full 比打乱历史更会泄漏内容”的证据；**但 full 相对 current-only 在 hash R² 上更高（ridge +.1605、RFF +.4843）**，且 kNN full−shuffled Δacc +.0167 的 95% CI upper .064 > .05 → **按预注册 G1 判 FAIL**。
  - 解释（不洗地）：full−current-only 的差距部分来自 current-only baseline 的 RFF 严重负 R²（−.657/−1.56），不是 full 本身高（full R² 仍为负、acc≈chance）；full−shuffled 全部通过。严格门禁下不能宣称“泄漏已修”；同时 run0 的“无泄漏”只是 h 塌缩/无信号，不可作为通过。**P2b 需更强/更干净的内容标签（fact/实体、多类 topic）、更多 val dialogues（29→更大，缩 CI）、及真正的内容不变约束后再判 G1。**
- run0 G1：content_bin_acc full .4975/.510/.5025；hash R² 全负；full−shuffled ridge Δacc +.0025 CI [−.048,.059]（upper .059>.05）；full−current-only kNN +.0100 CI [−.035,.051]（upper .051>.05）→ FAIL；但探针≈随机，属退化解空洞。

### 4.3 G2 细节
- run0：full style_resid R² −.029/−.079/−.093（cos .014/.007/.011）；full−max baseline −.021/−.014/+.003（fail）；**模型没学到残差风格**（见 §3 ceiling）。
- run1：full **ridge .3837 / kNN .2890 / RFF .3543**；shuffled −.4865/−.4171/−.5190；current-only −.6277/−.5085/−1.0312；zero −.2237/−.2484/−1.0308；full−max baseline **+.6074/+.5374/+.8733**；vs zero 与 vs shuffled 95% CI 均 >0（显著）；**raw lowrank 风格可学**。
- 代价：raw style 与内容纠缠 → G1 不达标（见 §4.2）。**run1 的“G2 过”不能单独当成功。**

### 4.4 G4 raw gate 细节（自监督 target；非人评真值）
- run1 val：tone raw mean .4993、high-conf **3.08%**、middle **76.33%**、Brier .2678、ECE .1025；content raw mean .3756、high-conf **0.5%**、middle **75.08%**、Brier .2685、ECE .1224；effective(gain3) tone high-conf 29.83%/middle 35.0%；content 34.67%/25.25%。train：raw high-conf 2.88%/0.83%；eff 32.9%/31.3%。
- run0 val：raw tone mean .448、high-conf 0%、middle 37.58%、Brier .356、ECE .532；content mean .417、high-conf 0%、middle 79.5%、Brier .265、ECE .091；eff tone 67.9%/10.9%、content 25.6%/38.8%。
- 归因：gate head 只从 h（+LayerNorm）→2 logits；y_tone/y_content 中位分裂 target 与 h 的相关弱/噪声大；BCE 最优退化为先验（~.50/.43→raw 均值 .50/.38），middle-band 惩罚（0.5·p(1−p)）把 raw 推向中间（与“两极”目标相反方向；应改用 middle-band **mass penalty** 或先 pretrain 再调）；未做独立校准集/温度/Platt；raw 校准未学。**G4 是真实未做好的独立缺口，不是 gain/clip 问题。**

### 4.5 G5 / τ / slow_mod / soft tokens
- τ：run1 init 0.25–128 → final 各 −4.0%~−7.3%（11/12 >5%、0/12 >20%；12 档全不同；ratio 629.7）→ τ **确有移动但幅度小（≤~7%）**；run0 5/12 >5%、0 >20%；P3 可调 tau_lr。
- 历史/顺序：run1 full-last vs zero-history L2 .183/cos .983；正序 vs 倒序 L2 .986/cos .503；run0 .232/.971、1.208/.236；确定性/保存-重载重跑 max diff **0.0**；G5 pass。
- slow_mod 学习头（75% P1 式 base + 25% 头）：run1 med−quiet **+0.574 / −0.549 / +0.617 / +0.470 / −0.493 / +1.234**（6/6 软方向；与 P1 一致，但主要来自 base 75%，学习头贡献有限）；quiet/med 值在范围内；P2/P3 与 fast 耦合验证仍 PENDING。
- soft tokens：run1 `[256,6,2048]`（样本）、finite、slot 范数 1；slot 两两 cos 均值 .117、min −.817、**max .991**（run0 max .998）；**仍有部分 slot 近似塌缩**，需要槽间去相关/正交损失；未修好，如实报。
- content 模型/G4 等：不把 NLL/风格当内容/情绪成功；本轮未做 direct，故无语气/内容保持/独立 judge/人评结论。

## 5. 未做/未读（明确）
- **未跑 direct**：G1/G4 不达 → 按预注册不跑 direct（G3 未评）；**未构建 judge packet/人评包**（`src/p2_packets.py` 已写但未运行，因无 direct 输出）；**人评未征集**（PENDING，不伪造）；未加载 Qwen 做 direct（Qwen 仅在抽取时加载一次，之后释放；训练/eval 未加载 Qwen）。
- **未读 test**：`labeled_test.jsonl` 未抽取/未评估；test 封存。G1/G4 不达，按规则不跑 test。
- 未做：LLM 教师/judge 训练；intent/behavior head；fast 耦合实际场统计（slow_mod 仅接口/学习头，fast 侧联合验证 PENDING）；多 seed；长程历史（当前 1–3 轮窗口）；更多数据（20k）；独立校准集/Platt；slot 正交损失；P3 反调。
- 负结果/边界：G1/G2 tradeoff（残差 style 不可学 vs raw style 可学但内容/current-only 门禁失败）；G4 未校准；soft slot 部分塌缩；短历史窗口；4k train/29 val dialogues 单 seed；Qwen 特征抽取初始格式 bug（已修、归档不再用）。

## 6. 产物
- 特征：`data/qwen_features/`（correct；`extract_stats.json`）；`data/qwen_features_nohistory_BUG/`（归档，不用于训练）；`data/qwen_features_dry/dry_run_stats.json`。
- 训练/eval：`results/p2/run0/`、`results/p2/run1_rawstyle/`（`p2_model.pt`、`p2_eval.json`、`ckpt_ep*.pt`）；日志 `logs/p2_train_run0.log`、`logs/p2_eval_run0.log`、`logs/p2_train_run1.log`、`logs/extract_full.log`、`logs/extract_smoke.log`。
- 代码：`src/extract_qwen_features.py`、`src/p2_common.py`、`src/p2_train_eval.py`、`src/direct_tone_eval.py`（未运行）、`src/p2_packets.py`（未运行）、`src/diagnose_p2_ceiling.py`（见日志/§3；内联 ceiling 诊断，可补脚本）。
- 报告：本文件 + `P2_PLAN.md` §3.3 预注册门禁 + `P1_MECHANISMS.md` + `STATUS.md` + `MANIFEST.json`。

## 7. 下一轮（P2b/P3）建议（按优先级）
1. **修 style 目标**：用 **raw z_reply low-rank**（r8–16；ceiling 可学）作为 primary；同时保留残差对照；若要拆内容，不要用“ridge 残差 top-PC”（不可预测）；可试 **联合低秩分解**（reply hidden 表示为 content 方向+style 方向，用 input content 正交/监督 content 子空间约束 style 方向），或 **style 只在可预测子空间**定义（content predictor 分块/交叉验证；train/val 一致性筛选）。
2. **内容不变约束（G1）**：input orth 与 h-orth 要真正针对内容方向；GRL 独立 probe 更强/更大；内容目标用多类 fact/实体/主题（当前二进制 hash 太粗、hash R² 噪声大）；增加 val dialogues（29→≥200）缩 CI；full−shuffled 与 full−current-only 都要过；当前 run1 只差 full−current-only/CI，但 full≈shuffled≈chance，需用信息量更足的内容标签重判，不能宣称已修。
3. **G4 校准**：先 pretrain gate（或 gate 目标改为 **模型自身 Δstyle**：own vs zero/shuffled 慢状态预测风格差；content risk 用 held-out probe/Δcontent），用 **BCE + middle-band mass 惩罚**（不要 p(1−p) 反向推中间）+ 独立校准集/温度；报告 raw/effective Brier/ECE；held-out 自监督 target 非真值。
4. **soft token 槽塌缩**：加槽间去相关/正交损失、slot bias 初始化；监控 max pair cos。
5. **训练规模**：train 12k–20k、val≥2k/多 dialogues；epochs 20–30（每 epoch 仅 ~2–3s）；多 seed；bottleneck/orth/λ_adv 小网格；早停。
6. **direct（仅 G1/G2/G4 过且时间足）**：`direct_tone_eval.py` + `p2_packets.py` + 外部独立 judge（mmr_chat）+ 16 人评包（未征集）；反事实 8 组；内容 guard 16 条；greedy+显式 eos；test 仅最终一次。
7. **P3**：用 P2b/direct 反调 τ/惯性/噪声/gate/slow_mod；与 fast 整弦耦合验证（slow_mod 学头→场统计/p_speak；内容不恶化）。
