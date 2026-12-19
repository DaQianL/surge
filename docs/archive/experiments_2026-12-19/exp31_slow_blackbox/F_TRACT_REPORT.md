# F_TRACT_REPORT — FiLM(c, h_slow) 经冻结 Qwen 下游反馈训练（1 步显存探针 + pilot；exploratory；不更新/LoRA Qwen；不做 8.5M；不读 test；不改 product；人评 PENDING；G4 仍 FAIL/Pareto）

## 一句话结论
**FiLM pilot 可训（1 步探针通过：Qwen 全冻结，L16 输出挂 FiLM，autograd 只从 FiLM 之后建图；peak 4.15–4.37GB；315,520 参数）；slow→warmth 探针为正（cached val：style_pred 暖度投影 r=.630/R²=.387；ridge h_slow→暖度 r=.648/R²=.413；三分位符号 acc .79；teacher 轴 warm−cold 分离 .931）；但 FiLM 没有把慢状态/暖度控制转成生成暖度：FiLM-slow 与 FiLM-oracle(warm) 均未超过 base（GLM warmth 3.188/3.125 vs base 3.312；Doubao 3.375/3.438 vs base 3.875），远低于 explicit_warm（GLM 3.938；Doubao 4.750；best_warmth explicit 10/16 与 12/16）；c=warm vs cold 仅 +.125（GLM，2W/14T/0L）/+0.25（Doubao，6W/7T/3L），控制弱；输出明显变短（106–115 字 vs base 141.9，−27…−36 字）、更“建议/金句化”、emo 低（2.375 GLM）；内容下降（Doubao film_slow content 2.562 vs base 3.375；major 5/16）→ **FiLM pilot 无净增益；不是“固定暖模板”，而是“更短、更克制/建议化的改写”；慢状态信号在探针上成立，但 FiLM 训练目标/容量/数据未把它转成生成暖度；不产品化、不继续 FiLM；Qwen 可让给 fast。** 人评 16 PENDING；未读 test/未改 product/未训 Qwen。

## 1) F0 显存/可训性探针（`src/f_mem_probe.py` → `results/f_tract/mem_probe.json`）
- 架构：Qwen3.5-2B（24 层，hidden 2048）全部 `requires_grad=False`；**L16 输出 forward hook** 施加 `h' = h·(1+γ)+β`（γ,β∈R²⁰⁴⁸；bottleneck 32；c+extra 输入；零初始化 = identity）；autograd 自动只从 FiLM 之后（layers 17–23 + norm + lm_head）建图，lower layers 不在图内（无需手写 no_grad；也避免 Qwen3.5 混合线性注意力手动逐层前向的 rotary 坑：`f_mem_probe.py` 改为整模型 forward + hook）。
- 探针（batch1、seq 128=prompt46+reply82、2 步 AdamW lr1e-3）：**torch peak allocated 4.145GB / reserved 4.259GB**；`nvidia-smi` used 5566MiB/8188MiB（当时 free ~2.6GB）；step 0.65s→0.11s；CE 3.109 vs base CE 3.578；**identity gap −2e-5**（零初始化=base 验证）；**grad_norm 2.42 → 梯度回传到 adapter；Qwen 权重未更新**。阈值 <7.2GB 通过。
- 训练实测（160 步）：**peak 4.369GB**；`film_params = 315,520`（input 769→64→4096；0.32M ≤1–2M）；训练 ~89s（160 步×accum2）。

## 2) slow→warmth 探针（`src/f_slow_probe.py` → `slow_warmth_probe.json`）
- teacher 轴：89 对 v2 的 z_style（final-hidden reply mean → V_style 16d → style_std）；`w_dir = mean(z_warm−z_cold)`；teacher pair 分离：warm−cold **0.931**（heldout .899/train .938）；warm−source +.341；cold−source −.589；warm−cold in c 单位 **+1.163**；L16 v 投影 warm−cold **+1.616**（source −.359/warm .391/cold −1.225）。
- cached **train 4000 / val 1200**：slow `style_pred` 暖度投影 vs 实际 reply 暖度投影：**train r=.726/R²=.526；val r=.630/R²=.387**（Spearman .613；三分位符号 acc **.790**）；ridge **h_slow→暖度**：val r=.648/**R²=.413**（λ10；λ1 .380；λ100 .413）。→ **slow 状态/style_pred 确实携带 warmth 轴信号（成立）**。注意：teacher pairs/16 tone prompts 不在 cached features；F 的 FiLM 训练/eval 用**简化 prompt hidden 近似**（z_cur=最后 prompt token；z_ctx=前缀前 40% 均值）+ light → slow h/c **OOD**（见 §5 限制；exp30/P4f 应使用 `SLOW_MOD_INTERFACE.md` 原版抽取）。

## 3) FiLM 训练（`src/f_film_train.py`；`data/f_tract/`；`results/f_tract/film_l16b.pt`）
- FiLM 输入 **`[c (1), h_slow (768)]`** → bottleneck 64 → GELU → γ/β 2048（L16）；零初始化；**315,520 参数**；Qwen 冻结；训 160 步 lr1e-3、accum2、max_len 144、λ_kl=0.5（KL base||film on reply tokens）、λ_style=0.5（L16 last reply hidden 投影 v 对齐 teacher reply 的 s_target）、CE（teacher-forced reply）；train 73 对×3（source/warm/cold）=219 例；heldout 16 对×3=48 例；**oracle-c 训练**：c=该目标回复实际暖度 c_actual（source 0/warm +.427/cold −.737 均值；warm−cold 1.163）；h_slow=run6 one-step 近似。
- 训练：CE 4.02→~3.2–3.6；style_mse 6.48→~0.6–1.1；KL ~0.24–0.35；**peak 4.369GB**；grad_norm ~1.3–2.4。
- heldout 48 例：**film CE 3.778/3.769/4.131（source/warm/cold） vs base CE 4.297/4.171/4.649 → Δ −0.52/−0.40/−0.52**（teacher-forced CE 改善）；s_film mean source .015/warm .302/cold −.580（target −.398/.201/−1.403）→ warm−cold **s_film .882 vs target 1.604**（c 有方向但幅度仅 ~55%；cold 未拉够）。注意 FiLM 是经冻结 Qwen 下游反馈学到的“改写/风格适配器”，CE 降不等于生成更暖或更自然。
- 早前 bug 记录：初版 style loss 用了 `hidden_states[17]`（hook 前/base 值）→ style_mse 跨配置完全相同；已改为 hook 捕获的 FiLM 输出（`film_l16b`）后 style 才真正生效（s_film warm−cold .882）。

## 4) FiLM 生成与双 judge（`f_film_gen.py` → `film_generations.jsonl`, `film_guard.json`, `film_stats.json`, `judge_summary.json`）
- 16 held-out tone prompts（同 B v2；非 teacher/eval/test）；条件：base / explicit_warm / explicit_cold / steer a0.5（复用 B v2 同 prompts/同 greedy/eos/96+句停）+ **FiLM-slow**（c=校准 slow style_pred 暖度，c_tone 均值 +0.999、范围 −.28…2.13；h_slow 近似）/ **FiLM-warm**（oracle c=+.427）/ **FiLM-cold**（oracle c=−.737）/ **FiLM-neutral**（c=0）；greedy/eos/96+句停。
- 自动：FiLM 条件长度 **105.9–114.7** vs base 141.9（**−27…−36 字**）；eos **.312–.375**（base .188；explicit 0）；post_trunc .625–.688；**tieba 0**（base .375/explicit .562）；starts“听起来” 0（base .55）；char-F1 vs base .12–.15；digit kept .812–.875（base 1.0）；**guard**（film_warm/cold/neutral；fact_hit 1.0、eos 1.0；len 14.5/37.0/38.8；F1 vs gold .562/.474/.424）→ 事实/终止/数字基本可控；**film_slow guard 未跑**（需 guard 的 slow state；Qwen 窗口已让给 fast；caveat 保留）。
- **GLM-5.3 带 history 盲评（全 16；8 候选 A–H；非人评）**：
| 条件 | warmth | emo | history_fit | naturalness | content | 
|---|---:|---:|---:|---:|---:|
| base | 3.312 | 2.812 | 3.125 | 2.875 | 3.062 |
| explicit_warm | **3.938** | **3.875** | 3.562 | 2.625 | 3.375 |
| explicit_cold | 2.750 | 2.375 | 2.812 | 3.312 | 3.000 |
| steer a0.5 | 3.812 | 3.375 | 3.625 | 3.188 | 3.312 |
| **film_slow** | 3.188 | 2.375 | 3.062 | 3.188 | 2.938 |
| **film_warm** | 3.125 | 2.375 | 3.062 | 3.188 | 2.938 |
| film_cold | 3.000 | 2.375 | 3.125 | 3.312 | 2.875 |
| film_neutral | 3.250 | 2.375 | 3.250 | **3.562** | 3.062 |
- **Doubao-seed-2.1 带 history 盲评（全 16；5 候选：base/explicit_warm/film_slow/film_warm/film_cold；非同族但非人评）**：base 3.875/3.438/3.750/3.312/3.375；explicit_warm **4.750/4.250/3.875/2.875/3.812**；**film_slow 3.375/2.750/2.812/3.250/2.562**；film_warm 3.438/2.812/2.875/2.938/2.812；film_cold 3.188/2.625/2.812/2.812/2.688。
- **best_warmth**：GLM explicit **10/16**、steer a0.5 4、base 2、**FiLM 0**；Doubao explicit **12/16**、base 3、film_slow 1。best_history_fit：GLM steer 4/base 3/explicit 3/film_cold 2/film_neutral 2/film_warm 1/film_slow 1；Doubao base 8/explicit 5/film_cold 2/film_slow 1。content_issue（两 judge）：minor 11 / major 5。
- **pairwise（warmth；mean [95% CI], W/T/L）**：
  * **film_slow − base**：GLM **−.125 [−.370,.120]** 1/12/3；Doubao **−.500 [−1.145,.145]** 3/3/10 → **不如 base**；film_warm − base：GLM −.188 [−.596,.221] 3/8/5；Doubao −.438 [−1.106,.231] 4/3/9。
  * **film_warm − film_cold**：GLM **+.125 [−.042,.292]** 2/14/0；Doubao **+.250 [−.170,.670]** 6/7/3 → c 方向对但很小/不显著。
  * **film_slow − explicit_warm**：GLM −.750 [−1.085,−.415] 1/3/12；Doubao **−1.375 [−1.727,−1.023]** 0/1/15；film_warm−explicit：GLM −.812；Doubao −1.312 → 远低。
  * **film_slow − film_warm**：GLM +.062 [−.219,.344] 3/11/2；Doubao −.062 [−.441,.316] 4/7/5 → **slow 与 oracle 无差别**（c_slow 未带来额外优势；且 film_slow≈film_warm 说明慢状态未主导）。
  * 内容/自然度：film_slow − base：GLM **nat +.312**（7/6/3）、content −.125（4/6/6）；Doubao **nat −.062**（6/4/6）、**content −.812**（3/4/9）；vs explicit：GLM nat +.562、content −.438；Doubao nat +.375、content −1.250（0/4/12）。
- **长度分层**：film 比 base 短 27–36 字；在更短/等长 prompt 上 warmth 差为负（GLM −.10…−.33；Doubao −.60…−.92），更长 prompt 上 0.0 左右 → **不是长度伪影；FiLM 的“更短/更建议化”本身是主要变化，暖度没有提升**。

## 5) 判定（门槛：FiLM-slow 明显>base 且 ≥/接近 explicit_warm + naturalness/content 不降（双 judge 至少不反向）+ guard/长度/截断可控）
- **未达**：① **FiLM-slow 相对 base 暖度 −.125（GLM）/−.500（Doubao），emo 更低（2.375/2.750）**；② 远低于 explicit_warm（−.75/−1.375；best_warmth explicit 10/16 与 12/16 vs FiLM 0/1）；③ **c 控制弱**（warm−cold +.125/+ .25；不显著）；slow≈oracle → 慢状态信号（probe 成立）**未被 FiLM 转成生成优势**；④ 输出变短、更金句/建议化、去共情；**content 下降**（Doubao −.812；major 5/16）而 naturalness 仅 GLM 略升；⑤ guard fact/eos 1.0、长度/截断受控（film_slow guard 未跑）；⑥ FiLM CE 改善≠生成净增益。
- **结论**：**FiLM pilot 无净增益；不是固定暖模板，而是“更短、更克制/建议化的改写”；慢状态暖度信号只在 probe 成立，FiLM 训练目标（oracle-c 混合+CE+style MSE）/容量（0.32M）/数据（73 对）/近似 slow 特征未把它转成生成暖度。按 lead 规则如实收口：不产品化、不宣称成功/产品/G4/人评、不继续 FiLM 训练、不请求正式 direct；不读 test/不改 product/不训 Qwen。**
- **限制/归因（诚实）**：① FiLM 训练用 **c_actual 连续暖度**（oracle-c）而非纯 slow c；h_slow 是**简化 prompt 近似（OOD）**，不是 cached 原版抽取；② 16 prompts 较小、单 seed、160 步；③ FiLM bottleneck 64 仅 L16；style loss 只最后 token、目标 L16 v；④ 输出短/建议化可能来自训练数据（teacher source/warm/cold 平均 56–65 字）与 CE 目标，不是长度控制；⑤ guard film_slow 未跑（Qwen 窗口让给 fast）；⑥ 双 judge 均 LLM（非人评；doubao 非 Qwen 同族）；人评 16 PENDING；⑦ 若未来再试：应改用 **原版 slow 特征（exp30/P4f）**、以 **slow-c 单目标**训练（而非 oracle-c 混合）、调 λ_style↑/容量↑、加最长/自然度约束、先 12–16 prompts+人评。
- **产物**：`F_TRACT_PLAN.md`、`F_TRACT_REPORT.md`、`SLOW_MOD_INTERFACE.md`；`data/f_tract/{f_data.json,f_hslow.npz}`；`results/f_tract/{mem_probe.json,slow_warmth_probe.json,film_l16b.pt,film_l16b_log.json,film_l16_s1.pt,film_l16_s1_log.json,film_l16.pt,film_l16_log.json,film_generations.jsonl,film_guard.json,film_stats.json,judge_glm_{1,2}.txt,judge_doubao_{1,2}.txt,judge_glm_key.json,judge_doubao_key.json,judge_summary.json}`；脚本 `f_mem_probe.py`,`f_slow_probe.py`,`f_prep.py`,`f_film_train.py`,`f_film_gen.py`,`f_judge_packets.py`；日志 `logs/{f_mem_probe,f_slow_probe,f_prep,f_film_train,f_film_gen}.log`。
