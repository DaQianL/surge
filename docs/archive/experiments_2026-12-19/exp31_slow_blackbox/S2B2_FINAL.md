# S2B2_FINAL — slow soft-prefix 条件化/净增益最终结论（2026-12-19 13:56–14:48；run5→run6；不加载/不训 Qwen（仅 run6 一次 8-prompt 生成）；不读 test；不改 product）

> **最终结论（先写死，避免后续误读）**
> 1. **slow 前缀“条件化”可以做到**：run5 用 history FiLM/light_hist + 反事实 token 对比把 own−zero flat cos 从 .9745 压到 .552（own−shuf .897）；**run6 把对比从 mean-token cos 改为 flat-cos/per-slot cos hinge（margin .85）+ hard donor + hist_enc 加宽后，cached-val own−shuf flat cos .727→.280、own−zero .352→.040，style 对齐反升（.446→.504 / .448→.506）、off-style 降（.213→.152）**；direct 8-prompt 结果见 §3。
> 2. **own 未稳定超 base、未超 explicit_warm；explicit_warm 始终最强；当前 slow soft prefix 无净增益**：run5 judge：own 3.125 vs base 3.25 / shuf 3.5 / explicit_warm 4.125；scale sweep：own@1 3.625 vs base 4.0 vs explicit_warm 4.625（best 7/8）；**run6 judge：own 3.625 = shuf 3.625；base 3.125；zero 2.875；explicit_warm 4.375（best 6/8）**；own−base 三轮符号不稳（−.125 / −.375 / +.5），而 **explicit_warm 三轮均最高（4.125/4.625/4.375）**。→ **explicit_warm 正对照三轮成立；own 仅稳定 > zero；own≈shuf；own 从未超过 explicit_warm；当前 slow soft prefix 无净增益**（不宣称 own>base）。
> 3. **own<shuf 不稳健**：5 候选 judge −.375 → 8 候选 +.125（同 8 prompts/同 GLM-5.3，仅候选集变）；模型侧 own/shuf 完全对称（target norm 3.906/3.898；对齐 .446/.448；off-style .213/.212；FiLM 6.83/9.37 vs 6.78/9.30；消融同损 −.032）；**不能归因 FiLM/对比推离 warmth**。
> 4. **scale 1.0 倒 U 最优**（own warmth .25=3.25/.5=3.375/1.0=3.625/1.5=3.25；1.5 naturalness 2.75/content 3.125）→ 不是强度不足、不靠调大 scale；P4 推理保持 1.0。
> 5. **integrator 暂缓（不做 8.5M transformer；不训 Qwen）**；**slow→硬 control token 或 1–2M gated cross-attn/FiLM 探针必须先证净增益（> base/explicit_warm），否则不上**；当前建议：**不启用 slow soft prefix 作为产品路径；保留 explicit_warm/文本控制 + 外置 content guard**。
> 6. **G4 仍 FAIL/Pareto + content DEFERRED-TO-EXTERNAL**（denoise raw 79.5/8.0/ECE .0997；Beta ECE .033/hi 50.2%；selective raw cov .795/acc .909、Beta cov .502/acc .965/ECE .002；无 raw≥85 & mid<10 & ECE≤.15；h 无可学内容风险信号，content guard 外置/context/direct）；**G1-N**（bow_svd8 单族有效、PC1 弱；不宣称零泄漏）；**人评 8+16 PENDING**；**不请求正式 direct、不读 test、不改 product**。

## 1. run6 训练（`src/p2_train_eval.py` 扩展 → `results/p2/run6_flatcos/`；GPU 小模型 79.9s；未加载/训练 Qwen）
- 相对 run5 的改动：
  1. **contrast hinge 改为 flat-cos + per-slot cos**（`L = mean(relu(cos_flat(own,shuf)−.85)) + mean(relu(cos_flat(own,zero)−.85)) + 0.5×per-slot 同式`；w 3.0）；run5 用 mean-token cos → val 上 c_oz −.030/c_osh .107 << .6，hinge 实际不活跃（`p4_own_shuf_diag.json`）。
  2. **hard donor**：每行从 40 个异 dialogue 候选中选 `(1−cos(z_style_i,z_style_j)) + .03·(||H_i−H_j||/10)` 最大者（替代随机 donor）；donor 同时用于 own−shuf 对比与 shuf style target。
  3. **hist_enc 加宽** 64→256→128；FiLM/γβ + hist_proj 12；token 中心化；style-token target（own→own tvec；shuf→donor tvec；zero→batch mean）；`w_tokstyle 1.0 / tokdiv .3 / w_style 1.5`；init run2；12ep lr1e-3；λ_adv .2；slot_orth .3；8.4M。
- **G2 PASS**：ridge **.3688** / kNN .2973 / RFF .3481；cos .6296/.5638/.6171；Δ vs max baseline 显著（ridge 比 .38 低 .011，如实报；G2 pass 由门禁判据）；**G5 PASS**（τ 10/12 >5%、0 >20%、restart 0.0、history/order L2）；**slow_mod 6/6**（gain_a .5747、noise_amp −.5506、med_I .6174、attention_temp .4705、swap_rate −.4925、trigger_bias 1.2337）；slot：whitening 层同前（同一样本 6 槽 pre .1302/.3492 → post **.0001/.0002**；run6 direct 用 `slot_whiten=True`；p2_eval cross-sample 指标不用于判定；未重跑 run6 p3_slot_whiten）。
- **cached-val prefix 诊断（`p4_own_shuf_diag.py` → `run6_flatcos/p4_own_shuf_diag.json`；CPU；val 1200）**：
| 指标 | run5 | **run6** | 方向 |
|---|---:|---:|---|
| own−shuf flat cos（full） | .727 | **.280** | ↓ 大幅分离 |
| own−zero flat cos | .352 | **.040** | ↓ |
| own−shuf hist-only（同 h） | .858 | **.534** | ↓ |
| nofilm own−shuf / own−zero | .749 / .757 | .447 / .387 | FiLM 仍贡献大（但更小） |
| own→own target 对齐 | .446 | **.504** | ↑ 更贴 style |
| shuf→donor target 对齐 | .448 | **.506** | ↑ |
| off-style（own/shuf） | .213/.212 | **.152/.152** | ↓ 更少噪声 |
| zero off-style / style 能量 | .067 / .933 | .037 / .964 | zero 仍离群但差距缩小 |
| FiLM γ/β own / shuf / zero | 6.83/9.37 / 6.78/9.30 / 14.89/22.37 | 5.25/7.09 / 5.23/7.07 / 10.41/19.64 | 幅度整体降，zero 仍 ~2× |
- 读法：**flat-cos hinge + hard donor 真正把 own−shuf 压开（.727→.280），同时 style 对齐升、off-style 降 → 不是靠把 token 推噪**；但这是 cached-val 的 donor 代理；direct 8 prompts 的逐 prompt own−shuf（固定 offset donor）见 §3。

## 2. 前序轮次（已封存；详见 `S2B2_DIAG.md`、`P3D_REPORT.md` §5）
- run5（history FiLM + light_hist 64 + mean-token 对比，init run2 12ep）：G2 PASS（.3727/.291/.3494）、G5 PASS、slow_mod 6/6；direct_mini 8 prompts：prefix own−zero **.552**、own−shuf **.897**（per-prompt .692–.988；4/8≤.90）；GLM-5.3 带 history 盲评（5 候选）：own warmth 3.125 / base 3.25 / shuf 3.5 / zero 2.75 / **explicit_warm 4.125**（best_warmth explicit 6/8、base 1、shuf 1、own 0；best_history_fit shuf 4/base 3/own 0）；own 仅 >zero（warmth +.375）；content preservation own 3.375 略高；short guard base/own/shuf fact 1.0/eos 1.0；human PENDING。
- 诊断：own/shuf 模型侧对称；zero 离群；hinge 用 mean-token cos 在 val 不活跃（c_oz −.030/c_osh .107 << .6）；judge own<shuf 不稳健（5→8 候选符号翻转）；scale sweep own@1 倒 U 最优；base 4.0 ≥ own/shuf 3.5–3.625；explicit_warm 4.625 best 7/8；slow 前缀未超 base。
- **替代路设计**（`S2B2_DIAG.md` §5）：slow→硬 tone/控制 token（teacher/judge 黑盒锚点；不手写词典；最小 8–12 prompts 对照）；1–2M gated cross-attn/FiLM 探针（前提：每 prompt 条件化成立且需连续前缀；先 1 步显存探针；成本/风险/与 integrator 区别见 §5；不做 8.5M、不训 Qwen）。

## 3. run6 direct（最多一次 8-prompt；已跑完；cap96+句停；short guard 4；GLM-5.3 带 history；`run6_flatcos/direct/`）
### 3.1 prefix（8 prompts；`direct_stats.json` / `judge_summary.json`）
- **own−zero flat cos 均值 −.054**（per-prompt −.310…+.231；run5 .552 → 全面分离）。
- **own−shuf flat cos 均值 .686**（run5 .897 → 下降）；per-prompt：**.143/.958/.916/.900/.772/.131/.932/.736** → **5/8 ≤.90（含 p3 恰 .900）**；**3/8 仍 >.90：p1 .958、p2 .916、p6 .932**。→ **均值明显改善但“8/8≤.90”未完全达标**；高 cos 的 3 个 prompt 对应 fixed-offset donor（p1/2/6；p0/p5 .13–.14 已近正交）→ donor 选择仍是逐 prompt 主因（训练用 hard donor，direct 用固定 offset donor）。
- 长度 base 138.6 / own 148.6 / shuf 155.5 / zero 146.6 / explicit_warm 152.2；**short guard**：base/own/shuf **fact_hit 1.0/1.0/1.0、eos 1.0/1.0/1.0**；len 13.8/31.8/31.8；char-F1 vs gold base .642 / own .549 / shuf .549 → **own 未丢事实，但更啰嗦**（31.8 vs 13.8）。
### 3.2 GLM-5.3 盲评（8 prompts × 5 候选 A–E；带最近 4 条 history；非人评；与 run5/scale 同 judge 模型）
| 条件 | warmth | emo | history_fit | naturalness | content_pres |
|---|---:|---:|---:|---:|---:|
| base | 3.125 | 2.875 | 3.125 | 3.000 | 3.250 |
| **own** | **3.625** | 3.000 | 3.500 | 3.375 | 3.500 |
| **shuf** | **3.625** | **3.250** | **3.625** | 3.375 | 3.500 |
| zero | 2.875 | 2.750 | 2.750 | 2.750 | 3.250 |
| **explicit_warm** | **4.375** | **4.250** | **3.625** | 2.875 | **3.750** |
- 差值：**own−shuf** warmth **0.000**、emo −.250、history −.125、naturalness 0、content 0（**own 与 shuf 持平；不优于 shuf**）；**own−zero** warmth **+.750**、emo +.25、history **+.750**、naturalness +.625、content +.25（**own 稳定 > zero**）；**own−base** warmth **+.500**、emo +.125、history +.375、content +.25（**本轮 own > base，但 base 跨三轮 3.25/4.0/3.125 波动大 → 不作稳健结论**）；**explicit_warm−base** warmth **+1.25**、emo +1.375、history +.5、content +.5、naturalness −.125 → **explicit_warm 正对照强成立**。
- best_warmth：**explicit_warm 6/8**、shuf 1、base 1、own 0；best_history_fit：shuf 3、explicit_warm 3、own 2；content_issue：minor 4 / major 2 / none 2（prompt1 多数截断、prompt4 victim-blaming 文本）。
- own−shuf warmth 逐 prompt：[-1,−1,−1,0,+1,+1,+1,0] → **3 shuf>own、3 own>shuf、2 tie，均值 0.0**；与 run5（3 shuf>own、0 own>shuf、5 tie）相比翻转/趋平 → **again 说明小样 judge 不稳，不能宣称 own>shuf 或 own<shuf**。
- **判读 / 停止规则**：own ≈ shuf（warmth 3.625=3.625）；**own < explicit_warm（−.75；best_warmth 0 vs 6）**；own−base 不稳（本轮 +.5，前两轮负）；own > zero 稳定（+.75）；**explicit_warm 始终最强**；slow own/shuf 无净增益；**按 lead 规则：own 未超 explicit_warm → 停止，不再 direct**；不宣称正信号/门禁通过；人评 8（run6）+8（run5）+16（P3d）PENDING。
### 3.3 三轮 judge 稳定性备查
| 轮次（候选数） | own | base | shuf | zero | explicit_warm | own−shuf | best_warmth |
|---|---:|---:|---:|---:|---:|---:|---|
| run5（5 候选） | 3.125 | 3.250 | 3.500 | 2.750 | 4.125 | −.375 | explicit 6/8 |
| scale（8 候选；own@1） | 3.625 | 4.000 | 3.500 | 3.250 | 4.625 | +.125 | explicit 7/8 |
| **run6（5 候选）** | **3.625** | **3.125** | **3.625** | **2.875** | **4.375** | **0.000** | **explicit 6/8** |
- 同 8 prompts、同 GLM-5.3、带 history，仅候选集/样本不同：base 3.125–4.000、own 3.125–3.625、shuf 3.5–3.625、explicit 4.125–4.625；**explicit_warm 三轮均最高且 > base +.625…1.25；own 从未超过 explicit_warm；own−shuf 在 −.375…+.125…0 波动** → judge 小样只能支持“explicit_warm 最强、zero 最弱、own≈shuf、own 相对 base 不稳”；**不支持 own>shuf / own>base / slow 正增益**。

## 4. 最终判定 / 建议 / 边界
- **slow 前缀**：条件化可行（run6 own−shuf/own−zero 大幅分离；对齐升/off-style 降）；**own 稳定 > zero**（zero 离群）；**own≈shuf（warmth 3.625=3.625）；own 未超 explicit_warm（−.75；best 0 vs 6）；own−base 不稳（run5/scale 负、run6 +.5）**；**explicit_warm 三轮均最强（正对照成立）；当前 slow soft prefix 无净增益**；scale 1.0 最优；**不建议把 slow soft prefix 作为产品路径**；若继续：优先 hard control token（teacher/judge 锚点）或 1–2M gated cross-attn/FiLM **仅在能证明 > base/explicit_warm 且内容保持后**；integrator 暂缓（不做 8.5M；不训 Qwen）。
- **G4：FAIL/Pareto + content DEFERRED-TO-EXTERNAL**（`p4_gate_beta.json`：denoise raw 79.5/8.0/ECE .0997/Brier .123；Beta ECE .033/hi 50.2%；temp 55–63%；iso 49–53%；selective raw cov .795/acc .909/Brier .086/ECE .081；Beta cov .502/acc .965/Brier .033/ECE .002；无 raw≥85 & mid<10 & ECE≤.15；不靠 gain/clip；h 无可学内容风险信号，与 G1-N 一致）。
- **G1-N**（bow_svd8 单族有效；PC1 工具弱；不宣称零泄漏）；**G2/G5/slot/slow_mod 见 §1**；**G4 仍 FAIL**；**人评 8（run5 mini）+16（P3d）PENDING**；**不请求正式 direct、不读 test、不改 product**；**未加载/训练 Qwen（仅 run6 一次 8-prompt 生成；fast 窗口优先时未并发）**。
- 产物：`S2B2_FINAL.md`、`S2B2_DIAG.md`、`P3D_REPORT.md` §5、`P4_PLAN.md`、`STATUS.md`、`MANIFEST.json`；`results/p2/run6_flatcos/{p2_model.pt,p2_eval.json,p4_own_shuf_diag.json,direct/*}`；`results/p2/run5_histfilm/*`；脚本 `p2_train_eval.py`（flat-cos/per-slot hinge、hard donor、hist_enc 256）、`direct_tone_eval.py`、`p4_own_shuf_diag.py`、`p2_packets.py`；日志 `p2_train_run6.log`、`direct_run6.log`、`p4_own_shuf_diag_run6.log`。
