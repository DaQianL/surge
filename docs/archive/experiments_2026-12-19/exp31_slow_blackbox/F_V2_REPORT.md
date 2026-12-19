# F_V2_REPORT — scout 优先项：slow→低 α steering 对照（+ FiLM v2 时间盒状态）（2026-12-19 16:24–16:47；exploratory；不训 Qwen/不改权重；不读 test/不改 product；人评 PENDING；G4 仍 FAIL/Pareto）

## 结论（先写死）
**按 scout 优先转向 slow→低 α steering（L16 方向 v；cached train 4000 拟合 ridge h_slow→实际暖度，val r=.648/R²=.413；c_slow→α=clip(.30+.25·z, .10, .60)；16 题×{slow_alpha, slow_high α.60, slow_low α.10} + guard；GLM-5.3 与 doubao-seed-2.1 全 16 盲评带 history）**：
- **负面可接受（基本）**：slow_alpha vs base：**naturalness GLM +.438 / Doubao 0.0；content GLM +.125 / Doubao +.188；emo GLM +.312 [−.033,.658] / Doubao +.188 [−.221,.596]**（点估计均≥0，无负向信号）；长度 **135.3 vs base 141.9（−4.7%，在 ±15–20% 内）**；guard slow_alpha（α 被 clamp 到 .10）与 α.5 重跑 **fact 1.0/eos 1.0/digits 1.0**；content_issue major GLM 1/16、Doubao 4/16（低）；**但严格 C 非劣（配对 bootstrap CI 下界 ≥ −δ≈.02–.05）未过：content CI 下界 GLM −.712 / Doubao −.711（16 题/单 seed 功效不足，只能说“无负向信号”，不能称已证非劣）**。
- **机制未达效**：slow_alpha vs base 暖度 **GLM +.375 [−.158,.908]（8/4/4）/ Doubao +.188 [−.438,.813]（6/5/5）**（两 judge 同向正、但 CI 均含 0；无 ≥1 judge CI>0）；**slow_high(α.60) vs slow_low(α.10)：GLM +.375 [−.215,.965]，Doubao 0.0 [−.473,.473]** → 两 judge 不同向、不显著；slow_alpha vs slow_low：+.312/+.188（CI 均含 0）；**远低于 explicit_warm**（slow_alpha−explicit 暖度 GLM −1.0 [−1.566,−.434]、Doubao −.688 [−1.216,−.159]）；best_warmth：GLM explicit 12/16、slow_high 3、base 1；Doubao explicit 9/16、base 4、slow_alpha 2、slow_high 1（slow 合计 2–3/16）。**slow-α 的效应方向与 B 路 α.5 一致（warmth +.2–.4、nat/content 不降、无长/模板负面），但幅度小、机制（高 vs 低 slow 状态 α 差异）未被两 judge 复现、且 c_slow 为 OOD 近似 → 不满足机制硬门（四对照齐/非塌缩/两 judge 同向或 CI>0），不称“稳定净增益/机制完整”。**
- **判定**：**slow→低 α steering：负面小/可接受倾向、方向正，但机制未达效、效应不显著、远不及 explicit_warm → 不采用为“稳定净增益”机制、不产品化；可作为“低风险边界候选”保留（若要续：原版 slow 特征（exp30/`SLOW_MOD_INTERFACE`）、更长 α 范围/映射重标定、12–16→32+ prompts、多 seed、人评、预注册 C/S 检验）。FiLM v1 仍不采用；FiLM v2 时间盒内未训练/未评（只完成数据/校准 `f_v2_prep.py`）→ 不宣称其结论。**
- 人评 PENDING；不读 test/不改 product/不训 Qwen；Qwen 已于 16:31 释放给 fast（其后我仅外部 API/CPU）。

## 1) slow 暖度校准与 α 映射（`src/f_v2_prep.py` → `data/f_tract_v2/v2_data.json`；CPU）
- cached train 4000 / val 1200；run6 `h_slow=run_cur_only`；实际暖度 c_actual = z_style@w_dir 标准化（teacher v2 暖度轴；cached train 均值 3.977/std 1.25 与 teacher source mean −3.18 不同尺度 → **v2 用 cached 自身分布**）；ridge h→c_actual（λ10；val r=.648/R²=.413）；teacher 轴 warm−cold 分离 .931（见 `slow_warmth_probe.json`）。
- tone 16 题用 `f_hslow` 近似（OOD）→ ridge c_slow；**clamp 到 train q01–q99（0.404…6.587）**；c_slow tone 均值 4.366（min 3.618/max 5.029）；train 600 行 c 均值 3.968/std .778 → **z_tone = (c−mu)/sd ∈ [−0.45,+1.36]，α=clip(.30+.25z,.10,.60) ∈ [0.19,0.60]，均值 0.425**；对照：slow_zero α=.30（c=mu）、slow_high α=.60（z=+1.5 截断）、slow_low α=.10（z=−1.5 截断）。
- 局限：tone slow h 为简化 prompt 近似（非 cached 原版）；c_slow→α 映射只覆盖 0.10–0.60，high/low 仅差 0.5 α；guard 4 条 slow c=2.35–2.73（z −1.6…−2.1）→ α 被 clamp 到 0.10（故 slow_alpha guard 实际=α.10；α.5 guard 另重跑）。
- FiLM v2 数据准备（600 条 cached 原回复 + c_slow + train 划分）已完成于 `v2_data.json`/`v2_train.npz`，但**未训练/未生成**（时间盒优先 steering）。

## 2) 生成/自动（`src/f_steer_slow.py` → `results/f_tract_v2/{steer_generations.jsonl,steer_guard.json,steer_stats.json}`；单 Qwen；greedy/eos/96+句停；peak 3.86GB）
- 16 held-out tone prompts（同 B v2/F v1；非 teacher/eval/test）；条件：slow_alpha（α_i）、slow_high（.60）、slow_low（.10）、slow_zero（.30；auto/guard 参考，**未进 5 候选 judge 包**）；base/explicit_warm/explicit_cold/steer α.5/α.75 复用 B v2 同题生成（同 greedy/eos/句停）。
- 自动：长度 base 141.9 / **slow_alpha 135.3 / slow_zero 136.8 / slow_high 138.1 / slow_low 143.4**（全部在 base ±5%；explicit 147.3；B α.5 139.3/α.75 140.2）；eos slow_alpha .062/slow_zero .125/slow_high .125/slow_low .125（base .188；explicit 0）；post_trunc .875–.938；**tieba slow_alpha .5 / high .5 / zero .438 / low .375**（base .375；explicit .562）；starts“听起来” .25–.375；char-F1 vs base：slow_alpha .260 / high .177 / low .423（越接近 base 越像；α.5 B 路 .214）；digits kept vs base：slow_alpha 1.0 / high 1.0 / zero 1.0 / low .938。
- **guard 4 短事实**：slow_alpha（实际 α=.10）：**fact 1.0、eos 1.0、digits 1.0**、len 14.8、F1 vs gold .636；**α.5 重跑**：**fact 1.0、eos 1.0、digits 1.0**、len 33.5、F1 .442（与 B v2 guard 一致：fact 1.0/eos 1.0/len 33.5/F1 .442）→ **α.5 guard 已确认（本轮重跑 + B v2 原记录）**；α.75 guard B v2：fact 1.0/eos 1.0/len 48.5/F1 .384；α1：fact 1.0/eos 1.0/len 69.8/F1 .298。

## 3) 双 judge 全 16（同题同盲包 5 候选：base / explicit_warm / slow_alpha / slow_high / slow_low；带 history；非人评；`judge_summary.json`；GLM-5.3 与 doubao-seed-2.1）
| 条件 | GLM warmth / emo / hist / nat / content | Doubao warmth / emo / hist / nat / content |
|---|---|---|
| base | 3.125 / 2.938 / 3.125 / 3.062 / 3.125 | 3.750 / 3.125 / 3.812 / 3.562 / 3.125 |
| explicit_warm | **4.500 / 4.062 / 3.688 / 3.000 / 3.812** | **4.625 / 4.125 / 4.062 / 3.125 / 3.312** |
| **slow_alpha**（α 均值 .425） | **3.500 / 3.250 / 3.375 / 3.500 / 3.250** | **3.938 / 3.312 / 3.938 / 3.562 / 3.312** |
| slow_high（α=.60） | 3.562 / 3.125 / 3.438 / 3.375 / 3.375 | 3.750 / 3.188 / 3.625 / 3.438 / 2.938 |
| slow_low（α=.10） | 3.188 / 3.062 / 3.375 / 3.188 / 3.250 | 3.750 / 3.312 / 3.750 / 3.375 / 3.250 |
- **best_warmth**：GLM explicit **12/16**、slow_high 3、base 1；Doubao explicit **9/16**、base 4、slow_alpha 2、slow_high 1。best_history_fit：GLM slow_high 5/base 4/slow_alpha 3/explicit 2/slow_low 2；Doubao base 5/explicit 5/slow_alpha 3/slow_high 2/slow_low 1。content_issue：GLM minor 15/major 1；Doubao minor 12/major 4。
- **pairwise（warmth；mean [95% CI], W/T/L；括号另附 emo/nat/content 均值）**：
  * **slow_alpha − base**：GLM **+.375 [−.158,.908]** 8/4/4（emo +.312 [−.033,.658]；nat +.438 [−.255,1.13]；content +.125 [−.712,.962]）；Doubao **+.188 [−.438,.813]** 6/5/5（emo +.188 [−.221,.596]；nat 0.0 [−.438,.438]；content +.188 [−.711,1.086]）。
  * **slow_high − base**：GLM +.438 [−.035,.910] 8/5/3；Doubao 0.0 [−.566,.566] 5/5/6；**slow_low − base**：GLM +.062 [−.271,.396] 2/12/2；Doubao 0.0 [−.537,.537] 6/4/6。
  * **slow_high − slow_low（机制剂量对照）**：GLM **+.375 [−.215,.965]** 8/4/4（emo +.062/nat +.188/content +.125）；Doubao **0.000 [−.473,.473]** 6/5/5（emo −.125/nat +.062/content −.312）→ **两 judge 不同向/不显著**。
  * **slow_alpha − slow_low**：GLM +.312 [−.151,.776] 9/4/3；Doubao +.188 [−.325,.700] 5/8/3；**slow_alpha − slow_high**：GLM −.062 / Doubao +.188（方向不一致；α 与暖度非单调）。
  * **vs explicit_warm**：slow_alpha−explicit 暖度 **GLM −1.000 [−1.566,−.434]** 2/3/11；**Doubao −.688 [−1.216,−.159]** 2/5/9；emo −.812/−.812（CI 负）；**nat slow_alpha−explicit GLM +.5 [.027,.973]、Doubao +.438 [.081,.794]**（steering 更不油腻）；content −.562（GLM，CI [−1.155,.03]）/0.0（Doubao）。explicit−base：GLM +1.375 [.873,1.877] 13/2/1；Doubao +.875 [.233,1.517] 11/1/4（explicit 效应强、显著；nat −.062/−.438）。
- **判读（C/S 门槛）**：**C 内容非劣**：点估计 nat/content/emo 均 ≥ base 附近（无负向信号），长度 ±5%，guard 全过；但 16 题配对 bootstrap CI 很宽（content 下界 −.71），**严格 −δ 非劣不能宣称**（只能写“无负向信号/负面可接受倾向”）。**S 机制优效**：slow_alpha vs base 两 judge 同向 +.19…+.38 但 CI 含 0；**high vs low 只有 GLM 正、Doubao 0**；无 ≥1 judge CI>0；best_warmth slow 2–3/16 vs explicit 9–12/16 → **机制未达效**（剂量梯度弱、α 范围窄、c_slow OOD 近似、16 题功效低）。**非塌缩**：慢α 变体间有差（α.10≈base，α.60 略暖），但效应小；**四对照**：base/explicit/slow_alpha/slow_high/slow_low 齐，slow_zero 仅 auto/guard 未评（caveat）。
- 相对 B v2 cross-packet 参考（不同盲包/基线漂移；仅同向参考）：B v2 α.5 warmth GLM 3.688/Doubao 3.625 vs base 3.375/3.312；本轮 slow_alpha 3.500/3.938 vs base 3.125/3.750；方向一致、幅度相近，仍远低 explicit（4.312/4.312 或本轮 4.5/4.625）。

## 4) FiLM v2 状态（时间盒内未做，如实报）
- 已准备：`src/f_v2_prep.py` → `data/f_tract_v2/v2_data.json`（600 条 cached train 原回复；c_slow ridge 校准/clamp；`v2_train.npz`）；计划：slow-c 单目标、cached 原回复 CE+强 KL(1.5)+style(λ.3)+gate L2、bottleneck128、L16、300–350 步、β∈{.25,.5,1}、film_slow guard 必跑、同 16 题双 judge。
- **未执行**：按 lead “先做 slow-α steering（更便宜、已有 α.5 正信号）”；Qwen 窗口 16:31 已让给 fast；时间盒内未训练/未生成/未评 FiLM v2 → **不作“修掉/未修掉”的结论**；现行 FiLM v1 仍“无净增益、不采用”；FiLM v2 若续做见 `F_TRACT_PLAN.md`/`F_TRACT_REPORT.md` §5 限制。
- 备选（未做，只写方案）：slow→行为型硬指令（24–32 条行为指令、软 top-2；尚未试；非形容词/非抱抱）；scout 其他建议按 `METHOD_SCOUT_*` 后续。

## 5) 交付/限制
- 产物：`F_V2_REPORT.md`；`data/f_tract_v2/{v2_data.json,v2_train.npz}`；`results/f_tract_v2/{steer_generations.jsonl,steer_guard.json,steer_stats.json,judge_doubao_1/2.txt,judge_glm_1/2.txt(9候选版,未用/超时),judge_doubao_key.json,judge_summary.json}`；脚本 `f_v2_prep.py`,`f_steer_slow.py`,`f_v2_packets.py`；日志 `logs/f_v2_prep.log`,`f_steer_slow.log`。
- 限制：16 prompts/单 seed；c_slow tone OOD 近似（简化 prompt hidden；非 cached 原版）→ slow 驱动强度被削弱/噪声；α 映射与范围窄（.10–.60；mean .425）；slow_zero 未进 judge；GLM 9 候选包超时未用（改用 5 候选同盲包，两 judge 同包可比）；双 LLM judge 非人评；strict C 非劣未达（CI 宽）；guard slow_alpha 实际 α=.10；人评 16 PENDING；未读 test/未改 product/未训 Qwen。
- 建议：若续做 slow→低 α steering：**用原版 slow 特征（`SLOW_MOD_INTERFACE.md`）重算 c_slow**、扩 α 范围（0–.8）与更细剂量、先 32+ prompts 功效/预注册 C/S + 人评；**不把当前结果当“净增益/机制完整”**；FiLM 不采用。

## 6) 后续收口（17:00–17:58；E1 原版 slow 特征 + FiLM v2/v3a；详见 `TONE_BAKEOFF_REPORT.md`、`F_V3_REPORT.md`、`SLOW_FILM_MODULE.md`、`OPEN_SOURCE_HANDOFF_SLOW.md`）
- **E1（`TONE_BAKEOFF_REPORT.md`，`results/e1_bakeoff/`）**：同 16 题、GLM 7 候选 + doubao 6 候选带 history 盲评；**slow_alpha 用原版 slow 特征（c 均值 4.156、α 均值 .366、范围 .10–.668；非 f_hslow OOD）**：vs base warmth **+.125 [−.270,.520]（两 judge 均 4/9/3）**，低于 F v2 OOD 近似版的 +.375/+.188 → **OOD 近似高估 slow→α 效应**；nat +.062/−.25、content +.062/−.125；guard fact/eos/digits 1.0 → **slow 无增量；固定 α.5（GLM +.312）与 behavior3（nat +.75/+.69、content +1.125/+1.0、hist best 7/16，但无暖度）/explicit（暖度上界 +.94/+.81，nat −.69/−.19）更优 → “slow 不驱动语气；固定行为指令/explicit 更优”**。
- **FiLM v2（`F_V3_REPORT.md` §1）**：无明显负面（边界），但 **slow≈zero**（film_slow−zero warmth −.188 [−.555,.18]/0.0 [−.253,.253]；content GLM −.375 [−.678,−.072]）；满强度缩长（β=1 长度 42% base）→ **不并入 slow 模块、封存**；预注册线未过。
- **FiLM v3a（`F_V3_REPORT.md` §2；`SLOW_FILM_MODULE.md`）**：L12+L16、900 原回复、942k 参数、β=.25 → **B 无明显负面成立**（vs base：warmth +.25 两 judge、nat +.312、content +.375、emo 0/+ .188、长度 +2.7%、tieba .25≤base .375、major 1–2/16、guard fact/digits 1.0、eos .75 caveat）；**A slow 参与=边界信号**（slow−zero GLM +.188 [−.010,.385] 3/13/0、Doubao +.062 2/13/1；slow−low +.375/+.188；high−low GLM +.375 [.072,.678] CI>0；slow≈high）；**不严格 CI>0、幅度小** → **保留为 slow+FiLM 合并实验档候选（默认 off；研究 flag；产品不动；人评 PENDING）**；v3b（condition dropout+CFG）时间盒内未跑；模块接口核对通过（4 题+4 guard 逐字复现；disabled→base）。
- **最终状态（相对本报告 16:47 判定）**：slow→α / 旧软前缀/steering/hard token/slow→fast 全部 **DORMANT/NOT ENABLED**；**唯一实验档接入候选 = slow+FiLM v3a 合并模块（默认 off）**；fast=F1d+hybrid/v5 只做内容、不接 slow；不产品/不读 test/不训 Qwen/人评 PENDING。
