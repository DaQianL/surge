# exp31_slow_blackbox — P3d 报告（2026-12-19 13:18–13:36；GPU 小模型 + 单 Qwen 探索性 direct；不训练/不反传 Qwen；未读 test；未改 product）

> **一句话：G4 仍未过（tone 校准与两极 Pareto；content 目标不可学→deferred-to-external）；探索性 direct 为“无清晰慢前缀语气效果/偏负”的结果（prefix own-vs-shuf/zero token cos .97+ 几乎相同；24 prompt 中 own 在 4-prompt 独立 judge 子集不优于 base/shuf/zero；生成 64-token 截断严重；fact guard 基线极低、内容保持不可判）；人评 16 条 PENDING；不宣称成功/门禁通过/泄漏已修；不请求正式 direct 窗口。**

## 1. G4 tone 校准尝试（`src/p3_gate_calib2.py` → `run2_slotorth/p3_gate_calib2.json`；GPU full-batch，hidden128，lr .01，1800步，cal 25% train dialogues，7 组）
- 目标：model-relative Δstyle 中位分裂（h 探针 ~.75）；loss = BCE + middle-band mass + margin + `λ_ece·soft-ECE(10 bins)` + `λ_brier·Brier`；无 clip/硬切；raw_pre / Platt / 温度约束(a∈[.5,2]) / isotonic 全报；不靠 gain。
| 配置（margin/mid/steps/λece/λbrier） | raw_pre high-conf / mid / Brier / ECE | 温度约束 high-conf/mid/ECE | 结论 |
|---|---:|---:|---|
| 4.0/2.0/1800/0/0（无校准项） | 82.08 / 7.33 / .2255 / .2093 | 66.67/13.92/.1613 | 基线 |
| 4.0/2.0/1800/0.5/0.5 | **86.75 / 5.67** / .2350 / .2211 | 71.67/10.42/.1727 | raw 两极过、ECE 差 |
| 4.0/2.0/1800/1.0/0.5 | 83.42 / 5.92 / .2321 / .2153 | 66.50/12.67/.1694 | — |
| 4.0/2.0/1800/1.0/1.0 | 83.42 / 6.83 / .2148 / .1948 | 66.92/12.50/**.1509** | ECE .151（边界），high-conf 掉 |
| 4.0/2.0/1800/2.0/1.0 | 80.67 / 8.50 / .2357 / .2124 | 62.92/15.50/.1573 | — |
| 4.0/3.0/1800/1.0/0.5 | **89.25 / 3.92** / .2435 / .2330 | 75.83/10.08/.1966 | raw 两极最强、ECE 最差 |
| 3.5/2.0/1800/1.0/0.5 | 82.67 / 6.58 / .2182 / .1980 | 64.08/14.75/**.1424**（high-conf 未到 85） | — |
- 其他：Platt 在部分配置爆炸（100%/0%/ECE .49）；isotonic ECE .03–.04 但 high-conf 仅 9.5–19.9%；**无配置同时 raw≥85 & mid<10 & ECE≤.15**；**G4 tone = Pareto fail**（raw 两极可达 89.25/3.92、86.75/5.67；ECE 最低 ~.15 时 high-conf 仅 64–67%）。校准项（soft-ECE/Brier）没有解决 tradeoff（ECE 对连续 soft-ECE 与小 cal 样本敏感；强校准牺牲极化）。
- **content gate**：5 候选（Δbow_svd8 / bow 残差范数 / bow norm / Δbow mean / Δhash）h 探针全 ≤chance（.486–.559）→ **结论：h 不含可学内容风险信号（与 G1-N 一致）；content guard 必须外置/context/direct 层；G4 content = DEFERRED-TO-EXTERNAL（不假过）**；不再调 loss。
- **G4 总：未过**（tone Pareto；content deferred）；不宣称修好。

## 2. 探索性 direct（`src/direct_tone_eval.py` → `run2_slotorth/direct/`；**明确 exploratory / G4-fail，不是门禁通过/不是成功**）
### 2.1 设置与资源
- 模型：run2 ckpt + `slot_whiten=True` soft tokens（6×2048；readout 闭式重训 .3914）；**单 Qwen3.5-2B 本地进程**（load 6.9s；只前向/生成，无训练/反传）；**GPU peak_alloc 3.59GB**（与 fast 已释放/环境共存 <7.2GB）；direct 总耗时 **847.8s (~14.1min)**；free virtual 11–19GB，无暂停；未读 test、未改 product。
- prompts：**24 条 held-out**（exp28 val 中未被 train/val 特征抽取使用的 dialogues；meta 排除）；current+own history；shuf=另一 prompt 的 history 同 current；zero=无历史同 current；random=6×2048 norm-matched 随机 prefix；explicit_warm=文本语气指令（无 prefix 强基线）。
- 生成：greedy、固定 seed、显式 eos `[248046,248044]`、**max_new_tokens=64**、history **不放入 prompt**（只经 slow prefix）；`max_new` 达到时 stop=max_new；记录 prompt/gen tokens、长度、重复/模板。
- 附加：8 组同 current 不同历史反事实（OwnA/OwnB/Base/Zero/ExplicitWarm/ExplicitCold）；16 条 exp25 `synth_plus/dev` fact guard（Base/Own/Shuf）；自动指标（fact/alias hit、char-bigram F1 vs gold、长度、eos 停止率、开头模板率）；**独立 judge 近似**：外部 `qwen-3.8-max`（mmr_chat，非本地 Qwen），盲评 4 个 prompt（8 judge packet 的前 4 个；20s+250s 延迟原因只完成 4 个）的 own/base/shuf/zero 匿名回复（A–D 随机），维度 warmth/emotional_coloring/naturalness/content_preservation（1–5），**未给 history**（故 history_fit 未评）；**不是人评**；人评 16 条盲评包已生成（`human_rating_packet.json`/`key`/`README.md`）**PENDING，未征集、不伪造**。
### 2.2 自动/前缀结果
- **prefix 高度相似**：own−shuf token cos **.973**；own−zero **.9745**；cf A−B **.9711** → 不同历史产生的 soft-token 前缀差异很小（whitening 使槽正交但整体 prefix 仍近同；亦因 h_slow 变化小/短历史窗口）。
- tone 24：长度 base 107.7 / own 107.6 / shuf 109.5 / zero 107.6 / random 108.7 / explicit_warm 110.4（差异 <3%）；**eos_stop_rate 0–8.3%**（base/explicit 0%，own/zero 8.3%、shuf/random 4.2%）→ **绝大多数回复在 64 token 被截断**；开头“听起来”比例 base .292 / own .500 / shuf .500 / zero .500 / random .375 / explicit_warm 0；unique 全 24。
- char-bigram F1 vs gold：base .061 / own .065 / shuf .067 / zero .067 / random .061 / explicit .061（均极低，因截断/长短）；vs base：own .273 / shuf .264 / zero .261 / random .287 → own 与 shuf/zero/random 的“与 base 的差”同量级、**无 own 特异性**。
- counterfactual 8：OwnA/OwnB/Base 长度 110.4/109.4/109.2；OwnA vs OwnB char F1 **.285**；A−B prefix cos .9711；explicit warm len 110.0 vs explicit cold **93.5**（显式文本指令有可测长度效应；slow prefix 未见对应差异）。
- **content guard（16 fact rows；`guard_generations.jsonl`）**：fact/alias hit rate base/own/shuf 均 **.0625（1/16）**；char-bigram F1 vs gold .067/.066/.050；长度 52.6/66.1/73.1。→ **基线本身几乎不命中（exp25 事实问句 + 64-token 截断/指令风格），guard 不可判**；未见 own 内容保持优于 base；不宣称内容无损/受损（工具太弱）。
### 2.3 独立 judge 子集（4 prompts；外部 Qwen API；盲；非人评；无 history）
| 条件 | warmth | emotional_coloring | naturalness | content_preservation |
|---|---:|---:|---:|---:|
| own | 3.25 | 3.25 | 3.25 | 2.75 |
| base | **3.75** | **4.00** | 3.25 | 2.50 |
| shuf | 3.50 | 3.25 | 2.75 | 2.75 |
| zero | 3.25 | 3.25 | 3.50 | **3.25** |
- own−shuf：warmth **−0.25**、emotional 0、naturalness +0.50、content 0；own−zero：warmth 0、emotional 0、naturalness −0.25、content −0.50；own−base：warmth **−0.50**、emotional **−0.75**、naturalness 0、content +0.25。**warmth 最高：base 2/4、own 1/4、zero 1/4**；content_issue：minor 1 / **major 3**（截断为主）。
- **判读：在此 exploratory 小样中，slow own prefix 没有显示优于 shuf/zero/base 的语气提升（warmth/emotional 反而略低）；不能称“探索性正信号”；更像“无清晰慢前缀语气效果/偏负”**。仅 4 prompts、无 history 给 judge、64-token 截断严重、prefix cos .97 → 统计/工具都很弱；**不作门禁/成功/情绪真值结论**。
### 2.4 人评
- `human_rating_packet.json`（16 条盲评：current/gold/own history/reply_A vs reply_B；own vs base/shuf/zero 轮换）、`human_rating_key.json`、`human_rating_README.md` 已生成；**未征集人评（PENDING）**，不伪造；judge 分数不等于人评。

## 3. 总判定 / 请求 / 下一步
- **G4：FAIL**（tone raw 两极可达 89.25/3.92 或 86.75/5.67 但 ECE .22–.23；温度校准 ECE ~.15 时 high-conf 仅 64–67%；无 ≥85/<10/ECE≤.15；content 目标不可学→deferred-to-external）；**G1-N/G2/G5/slot 维持第三轮结论**（未重跑/未改 test；G1 仍仅 bow_svd8 单族、PC1 弱 caveat）。
- **探索性 direct：无清晰慢前缀语气效果（偏负）；内容保持不可判（guard 基线 .0625）；截断严重；judge 仅 4 prompts 外部 API；人评 PENDING** → **不宣称成功/不宣称 direct 正信号/不宣称门禁通过**。
- **是否请求正式 direct 窗口：否**（G4 未过；探索性 direct 也未显示可测 own 优势；test 未读）。**不宣称泄漏已修/零泄漏**。
- 下一步（CPU/小 GPU）：① **先修 prefix 信息量/可分辨性**：own-vs-shuf/zero token cos .97 → 需要更长历史窗口/更强历史编码/更大 h 变化、或改为对 style 残差有更强监督（G2 已 .38）；prefix 加性/归一化方式检查（whitening 只改槽间正交，不增历史差）；② direct 生成 cap 提到 96–128 + 句子停止，减少截断；③ content guard 用更短/直接的事实问句（或 exp28 实体）+ 人工核对；④ judge 用 8–12 prompts + 给 history（history-aware）+ 人评 16 条；⑤ G4 tone 继续（分段校准/校准集扩大/ECE 纳入但避免毁两极）；content gate 外置/context/direct 层（h 无信号）；⑥ 全部+G4 过后再申请正式单 Qwen direct 窗口；test 仅最终一次。
- 产物：`P3D_REPORT.md`；`results/p2/run2_slotorth/direct/{tone_generations.jsonl,counterfactual_generations.jsonl,guard_generations.jsonl,direct_stats.json,direct_summary.json,judge_packet.json,judge_key.json,judge_scores_subset.json,human_rating_packet.json,human_rating_key.json,human_rating_README.md,guard_judge_packet.json,...}`；`results/p2/run2_slotorth/p3_gate_calib2.json`；日志 `logs/direct_full.log`、`logs/p3_gate_calib2.log`；脚本 `p3_gate_calib2.py`、`direct_tone_eval.py`（+slot_whiten）、`p2_packets.py`（路径修复）、`p3d_make_judge_prompts.py`。

## 4. P4 首轮：prefix 条件化诊断/修复 + tone gate 分轨（2026-12-19 13:41–13:57；GPU 小模型；无 Qwen 训练；未读 test；**未跑完整 direct**）
> 依据 `METHOD_SCOUT_FAST_SLOW_2026-12-19.md` §2/§3/§5：先修 soft-token 条件化；integrator 暂缓；content guard 外置；tone gate 走 beta/iso/分轨 selective。详见 `P4_PLAN.md`。
### 4.1 Prefix 诊断（`src/p4_prefix_diag.py` → run2/run4b `p4_prefix_diag.json`）
- **h 层**：`h_full vs h_zero` cos **.9888（run2）/.9868（run4b）**、L2 .145/.157 → **同 current 时历史对 h 的效应很小**；`h_full vs h_shuf`（不同 current 序列）cos .263/.231、L2 1.19/1.22；样本间 h pairwise cos .32/.29 → h 主要随当前行变，历史携带弱。`style_pred own−zero` L2 .430/.460（vs norm ~3）→ own≈zero。
- **soft-token 头**：bias 可忽略（norm 6 vs hpart norm 649/497；bias energy <.02%）；**hpart 行间 std 3.1/3.5 vs norm 649/497（相对变化 ~0.5%）** → 归一化后方向近常数；run2 token cross-sample cos .735、shared mean energy .723、插值 h own→zero token cos 仅 **.9976**（对 h 极不敏感）。**根因：h 历史效应小 + soft-token 头共享分量主导/低敏感 + `light_hist` 恒 0 bug**。
- **Bug 修复**：`p2_common.row_light` / `build_raw_features_from_prompt` 原按 `{user,assistant}` 解析 exp28 `context`（实际 `{role,content}`）→ `light_hist` 训练/direct 全 0；已修同时支持两格式。
### 4.2 条件化修复 run4b（`--init-ckpt run2 --hist-cond --token-center --w-tokstyle 1.0 --w-tokdiv .3 --epochs 10`；`results/p2/run4b_prefix/`；GPU 84.4s；8.34M）
- 结构：soft-token 头输入 `[h_ln, hist_enc([z_ctx, light_hist] 标准化)]`（history-conditioned，hist_enc 2112→64）；token raw 按 train 统计中心化/标准化；loss 加 **style-conditioned token target**（mean tokens 对齐 `z_style@T_style`，cos+MSE）+ batch token 多样性；保留 style_head/G2；whitening 仍 post-hoc（direct 可开）。
- **G2 PASS**（full style R² ridge **.3727** / kNN .2975 / RFF .3491；cos .630/.562/.616；Δ vs max baseline 显著；ridge R² 比 .38 低 0.007 如实报）；**G5 PASS**；slow_mod 6/6；slot orth 保留（cross-sample 指标见下，槽内由 whitening 处理）。
- **prefix 条件化（run2 → run4b）**：token cross-sample cos pre .735→**.631**；shared mean energy .723→**.453**；own−shuf(seq) pre .753→**.537** / post .834→**.593**；**direct smoke（3 prompts，run4b+whitening）own−shuf .973→.952、own−zero .9745→.9744（几乎未动）**；run4b diag 同 hist_feat 下 own−zero token cos .9932/.9937；插值 token cos .9975。
- **判定**：**仅部分改善**（样本间/own−shuf 更分散；own−zero 仍 .97+）；根因 h 自身 history 信号弱（own−zero cos .987）且 hist 特征被当前主导。**未达到可做完整 direct 的条件；仅 3-prompt smoke（非门禁/非成功）；不做 integrator**（`P4_PLAN` 条件与 1–2M gated cross-attn/FiLM 探针方案）。下一步 S2b：history FiLM/门控 + own-vs-zero/shuf token 对比 loss；teacher 反事实风格对；explicit_warm 正对照 judge。
### 4.3 Direct 协议 smoke（`direct_tone_eval.py` 改进；`run4b_prefix/direct_smoke/`，3 prompts）
- 改进：`--max-new 96` + max_new 时句末截断（post_truncated）；`--short-guard` 8 条 **fact-in-current**（base 可命中）；支持 `hist_cond/token_center/hist_prep`。smoke：prefix own−shuf .9516 / own−zero .9744；长度 base 124 / own 148.7 / shuf 111.7 / zero 131 / random 147.3 / explicit_warm 150（3 prompts 波动大）；**short guard：base/own fact_hit 2/2=1.0、stop_eos 1.0、len 10/17** → guard 工具可判（base 命中）✓；smoke 单 prompt 仍出现 max_new 96 截断后句末截断；完整 12–24 prompt direct **未跑**（prefix 条件化不足；时间盒）；人评 16 条仍 PENDING。
### 4.4 Tone gate：target denoise + Beta/iso/temp + selective（`src/p4_gate_beta.py` → `run2_slotorth/p4_gate_beta.json`；GPU full-batch 4 变体；cal 25%）
| 变体 | raw_pre high-conf / mid / Brier / ECE | Beta (hi/mid/ECE) | temp (hi/ECE) | iso (hi/ECE) | selective raw（coverage/acc/Brier/ECE） | selective Beta |
|---|---|---:|---|---|---|
| all_m4_mid2 | 0.0/100/.249/.025（**异常塌缩**，记失败 run） | 0/100/.014 | 0/.015 | 1.3/.030 | — | — |
| **denoise_m4_mid2** | **79.5 / 8.0 / .123 / .0997** | 50.2/20.6/.033 | 62.8/.050 | 53.2/.032 | .795 / .909 / .086 / .081 | **.502 / .965 / .033 / .002** |
| denoise_m4_mid3 | 76.5 / 8.17 / .129 / .0955 | 43.8/22.6/.033 | 55.0/.041 | 48.7/.028 | .765 / .909 / .087 / .078 | .438 / .960 / .038 / .012 |
| all_m4_mid3 | 77.25 / 9.0 / .132 / .106 | 44.9/21.8/.030 | 52.9/.045 | 44.5/.035 | .773 / .903 / .092 / .083 | .449 / .963 / .035 / .006 |
- **target denoise（丢 25% 近中位样本）显著改善校准**：raw_pre ECE .095–.100、middle 8–9%、Brier .12–.13，但 **high-conf 76.5–79.5% <85%**（P3d 未 denoise 的 raw 可 86.75–89.25% 但 ECE .22）；**Beta 校准 ECE .03 但 high-conf 44–50%**；temp/iso 同；**无 raw≥85 & mid<10 & ECE≤.15** → **G4 tone 仍 Pareto fail**；content **DEFERRED-TO-EXTERNAL**；G4 未过、不靠 gain/clip。分轨 selective：raw 覆盖 ~79% 准确 .909；Beta 覆盖 50% 准确 .965、ECE .002 → 下游可高置信用锐化/模糊回退 near-base 软权重（coverage–accuracy–ECE 曲线待 direct 内容风险）。
### 4.5 产物/下一步
- 产物：`P4_PLAN.md`；`results/p2/run4b_prefix/{p2_model.pt,p2_eval.json,p4_prefix_diag.json,direct_smoke/*}`；`results/p2/run2_slotorth/{p4_prefix_diag.json,p4_gate_beta.json}`；`results/p2/run4_prefix/{p4_prefix_diag.json,direct_smoke/*}`；脚本 `p4_prefix_diag.py`、`p4_gate_beta.py`、`p2_common.py`（row_light 修复）、`p2_train_eval.py`（hist_cond/token_center/style-token target/--init-ckpt）、`direct_tone_eval.py`（max_new 96/句末截断/short-guard/hist_cond）。日志 `p4_prefix_diag*.log`、`p2_train_run4*.log`、`p2_eval_run4.log`、`p4_gate_beta.log`、`direct_run4b_smoke.log`。
- **下一步见 `P4_PLAN.md`**：S2b-2 history FiLM/门控 + own-vs-zero/shuf token 对比（目标 token cos ≤.90、G2≥.38）；S2b-1 teacher 反事实风格对（需 root/窗口）；explicit_warm 正对照 judge；G4 denoise+selective 继续；content guard 外置；direct 仅条件化成立后 12–16 探路；integrator 暂缓（条件满足才提 1–2M gated cross-attn/FiLM，先 1 步显存探针）。

## 5. P4 S2b-2：history FiLM + 反事实 token 对比 + 8-prompt 探索性 direct/judge（2026-12-19 13:56–14:12；GPU 小模型 + 单 Qwen 生成仅 8 prompts；未训 Qwen、未读 test、未改 product）
> **一句话：prefix 条件化目标基本达到（8-prompt direct: own−zero token cos .552、own−shuf .897 ≤.90；run5 own−shuf 8-prompt mean≤.90，per-prompt .692–.988）；8-prompt 外部盲评（GLM-5.3，带 history）显示 explicit_warm 正对照成立（warmth +.875/情绪 +.875，best warmth 6/8），但 **own 相对 shuf/base 无优势**（warmth own 3.125 vs shuf 3.5/base 3.25；history_fit 仅与 shuf 持平；best history_fit shuf 4/base 3/own 0），仅 **own > zero**（warmth +.375/情绪 +.25/history_fit +.25）；content preservation own 3.375 略高于 base/shuf 3.0；内容事实保持 short guard 全 1.0。→ 探索性为“prefix 有差异、explicit 正对照有效、但 slow own 未显示优于 shuf/base 的语气信号（偏负/无），人评 PENDING；不请求正式 direct；是否申请 12–16 短窗口探索由 lead/root 定”。G4 仍 FAIL/Pareto + content DEFERRED-TO-EXTERNAL；integrator 暂缓。**
### 5.1 run5 训练（`src/p2_train_eval.py` 扩展 → `results/p2/run5_histfilm/`；GPU 70.5s；8.35M；init run2；12ep lr1e-3）
- **改动**：① `light_hist` 作为显式 history 输入（修 bug 后的 64-d 历史表面特征；zero 历史严格 0）→ `hist_enc(64→128)` → **FiLM(γ,β 调制 token 路径 h_unit)** + hist embedding 拼入 soft-token 头；② **反事实 token 对比 hinge**（margin .6；own vs zero：`h_zero` 由 current-only 特征单步 + hist=0；own vs shuf：同 h + donor hist）；weight 2.0；③ style-token target（own→own z_style；shuf→donor z_style；zero→batch mean）；token 中心化；保 style_head/G2、slot orth .3、whitening post-hoc。
- **G2 PASS**：ridge **.3727** / kNN .2910 / RFF .3494；cos .6297/.5588/.6165；Δ vs max baseline .448/.539/.896 显著；**G5 PASS**；slow_mod med−quiet 6/6（gain_a .5746、noise_amp −.5507、med_I .6174、attention_temp .4705、swap_rate −.4925、trigger_bias 1.233）；slot：whitening 层同前（run2/run4b 同一样本 6 槽 pre .1302/.3492 → post **.0001/.0002**；run5 direct 用 `slot_whiten=True`；未重跑 p3_slot_whiten 于 run5；p2_eval cross-sample slot 指标不用于判定）。
- **prefix 条件化**：direct_mini（8 prompts）**own−zero token cos .552**（run2 .9745/run4b .9744 → 大幅下降）；**own−shuf .897**（run2 .973/run4b .952 → ≤.90 均值；8 prompt 值 .692/.848/.871/.909/.937/.957/.971/.988 → 4/8 ≤.90、其余 .91–.99，尚未每 prompt 都 ≤.90）。run5 3-prompt smoke：own−zero .516 / own−shuf .953（smoke 3 提示波动；8-prompt 更稳）。→ **own−zero 达标；own−shuf 均值达标但并非全部 prompt**。
### 5.2 direct_mini（`direct_tone_eval.py --n-tone 8 --n-cf 0 --n-guard 4 --short-guard --max-new 96 --slot-whiten` → `run5_histfilm/direct_mini/`；单 Qwen 生成 329.9s；peak 3.59GB；fast 的 Qwen 窗口不并发；未读 test）
- 条件：Base/Own/Shuf/Zero/Random/ExplicitWarm；greedy/固定 seed/eos；`max_new 96` + 句末截断（post_trunc）；history 不进 prompt；8 held-out val dialogues（未用于 train/val 特征）。
- 自动：长度 base 138.6 / own 143.0 / shuf 138.5 / zero 152.1 / random 141.8 / explicit_warm 152.2；**eos 0–37.5%、post_trunc 62.5–100% → 96 cap 仍常截断**；char-F1 vs base：own .296 / shuf .253 / zero .180 / random .338；开头“听起来”：base .375 / own .375 / shuf .500 / zero .375 / explicit_warm 0。
- **short fact-in-current guard（4 条）**：base/own/shuf **fact_hit 1.0/1.0/1.0、stop_eos 1.0/1.0/1.0**；长度 13.8/22.8/22.8；char-F1 vs gold base .642 / own .503 / shuf .503 → **base 可命中、own 未丢事实**（own 更啰嗦、bigram 更低；短 guard 工具有效；仍需人工核对）。
- **独立盲评（外部 GLM-5.3 via mmr_chat；8 prompts × 5 匿名候选 A–E；带最近 4 条 history；盲序；非人评；非本地 Qwen）**：
| 条件 | warmth | emotional_coloring | history_fit | naturalness | content_preservation |
|---|---:|---:|---:|---:|---:|
| own | 3.125 | 3.000 | 3.250 | 3.000 | 3.375 |
| base | 3.250 | 3.125 | 3.125 | 3.000 | 3.000 |
| shuf | **3.500** | 3.125 | 3.250 | 3.125 | 3.000 |
| zero | 2.750 | 2.750 | 3.000 | 3.000 | 3.250 |
| **explicit_warm** | **4.125** | **4.000** | 3.250 | 2.250 | 3.500 |
- 差值：**own−shuf** warmth **−0.375**、emo −0.125、history_fit 0、naturalness −0.125、content **+0.375**；**own−base** warmth −0.125、emo −0.125、history_fit +0.125、content +0.375；**own−zero** warmth **+0.375**、emo +0.25、history_fit +0.25、content +0.125；**explicit_warm−base** warmth **+0.875**、emo **+0.875**、content +0.5、naturalness **−0.75**（油腻）。
- best：**best_warmth：explicit_warm 6/8、base 1、shuf 1、own 0**；**best_history_fit：shuf 4、base 3、explicit_warm 1、own 0**；content_issue：minor 7 / major 1（prompt 2）。
- **判读**：① **explicit_warm 正对照成立**（judge 能检出文本语气提示带来的 warmth/情绪 +0.875；但 naturalness 降 → “油腻”被扣）；说明 judge 工具对语气差异有灵敏度；② **slow own 未优于 shuf/base**：warmth 低于 shuf (.375) 与 base (.125)，history_fit 与 shuf 持平且 best 0 次，best warmth 0 次；仅 **own > zero**（own−zero prefix 差异最大，judge 也给出 +.375 warmth/+.25 history_fit）；③ own 内容保持略好（content 3.375 > base/shuf 3.0；short guard fact 1.0）；④ **→ 探索性结果偏负/无清晰 slow 正信号**：prefix 有差异（尤其 own-zero）但未转化为优于 shuf/base 的语气；不能称成功/门禁通过；人评 8 条包已生成 **PENDING**（P3d 16 条包亦 PENDING）；不伪造。
### 5.3 判定/请求/下一步
- **G2 PASS（ridge .3727 略低 .38 如实）、G5 PASS、slot（whitening 层）达标、slow_mod 6/6**；**G4 仍 FAIL（Pareto；content DEFERRED-TO-EXTERNAL）**；integrator 暂缓。
- **direct：仅 8-prompt 探索性小样（非门禁/非成功）；不请求正式 direct 窗口**；按 lead 条件“explicit_warm 正对照成立”可**向 root 申请 12–16 prompts 带 history 短窗口**做确认（cap 96–112+句停、short guard、人评 PENDING），但须明确：**当前 own 相对 shuf/base 无优势（偏负），短窗口只是复核，不应宣传正信号**；是否申请由 lead/root 定；**本轮未并发 Qwen（fast 窗口优先）**；不读 test。
- 下一步：① own−shuf 尚有 4/8 prompt >.90（.91–.99）→ 加强 donor-history 区分/更大 margin/或换 history 编码（z_ctx 残差/更深 hist_enc）并做 per-prompt 达标；② **own-shuf 的 warmth 反低于 shuf**：需检查 FiLM/对比是否把 own token 推离了 warmth 方向（style target 或 contrastive 过强）；③ judge：GLM-5.3 正对照有效但 naturalness 对“抱抱/亲爱的/emoji”敏感；扩到 12–16 prompts + 配对统计/长度分层/第二 judge 一致性；④ 人评 16（P3d）/8（P4）PENDING；⑤ G4 tone denoise+beta/selective 继续；content 外置；⑥ integrator 仅在 prefix 每 prompt 成立 + 需要连续前缀时提 1–2M gated cross-attn/FiLM 探针。
- 产物：`results/p2/run5_histfilm/{p2_model.pt,p2_eval.json,direct_mini/{tone_generations.jsonl,guard_generations.jsonl,direct_stats.json,p4_summary.json,judge_scores.json,judge_packet.json,judge_key.json,judge_p4_1.txt,judge_p4_2.txt,human_rating_packet.json,human_rating_key.json,human_rating_README.md,guard_judge_packet.json,guard_judge_key.json},direct_smoke/*}`；脚本 `p2_train_eval.py`（hist FiLM/contrast/token_center）、`direct_tone_eval.py`（hist feat 64/short guard/句停）、`p2_packets.py`（5 候选+history/guard 兼容）、`p4_prefix_diag.py`、`p4_gate_beta.py`；日志 `p2_train_run5.log`、`direct_run5_smoke.log`、`direct_run5_mini.log`、`p4_prefix_diag_run4b.log`。
