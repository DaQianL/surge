# B_TRACT_REPORT — B 路 pilot：teacher 反事实对 → style 方向 → 激活 steering 上界 / 硬控制 token（2026-12-19 14:53–15:18；exploratory；非产品；非 G4 通过；不训 Qwen；不读 test；不改 product）

> **一句话（先写死）**：**B 路 pilot 得到“低强度激活 steering 的边界正信号”，但未达净增益门槛**：teacher 对（46/48 保留）→ L16 last-token 内容正交风格方向（heldout warm/cold AUC **.944**、acc 1.0、内容 bow R² −.44、长度相关 .017）→ **steering α=0.5** 在 4-prompt GLM 盲评（带 history）取得 **warmth 4.25 / emo 4.0 / history_fit 4.25 / naturalness 3.75 / content 4.25**（base 3.75/3.5/3.5/3.75/3.75；explicit_warm 4.5/4.5/4.25/3.5/3.75；explicit_cold 2.75/2.0/2.5/3.5/3.25）：**warmth +0.5 over base、naturalness 与 base 持平且优于 explicit_warm、content +0.5；但 warmth 仍低于 explicit_warm（−0.25），best_warmth 0 vs explicit 2**；α≥1 单调伤 naturalness/content，α=3 崩坏（重复/内容掉）；**α=0.5 是最接近“净增益”的配置但未超过 explicit_warm**。**B4 硬控制 token 失败/弱**：embedding 投影无有效中文 token（top/bottom 中文过滤后为空；raw 只得同一组多语言噪声，warm=cold）；teacher 对比 bigram 仅得 warm 4 个（慢慢/守住/已经/舒服）、**cold 为空**；仅测 hard_warm：2-prompt micro judge warmth +0.5 over base 但远低于 explicit_warm/steer、naturalness −0.5、eos 0%、guard eos .75 → **无净增益；接口/离散 token 选择是瓶颈**。**结论：steering 方向有效、低 α 有边界信号；但 pilot 小（steering judge 4/8 prompts；hard token judge 2 prompts、无 history、截断 150 字）、未过净增益门槛（warmth 未 ≥/超 explicit_warm；无 12–16/多 judge/人评）→ 不宣称 B 路有净增益；不做产品/不宣称 G4；下一步 1–2M FiLM/gated 调制（若做）需先 12–16 prompts + 第二 judge + 人评 + 内容保持；不做 8.5M/不训 Qwen。**

## B0 设计（`B_TRACT_PLAN.md`）与资源
- 约束：不更新/LoRA Qwen；不训 8.5M/不训软前缀/integrator；不读 test、不改 product；人评 PENDING；G4 FAIL/Pareto + content 外置；单 Qwen 仅 forward/generate（B2/B3/B4）；teacher 用外部 `mmr_chat` GLM-5.3（不占卡）；GPU 检查：B3 起时 1.0GB used；本地 Qwen 进程已释放；fast 未并发 Qwen。**CPU 诊断/外部 teacher 不占本地 Qwen。**

## B1 teacher 反事实对（train-only；`src/b1` 以内联脚本；`data/b_tract/`）
- 源：exp28 `labeled_train.jsonl` 中 48 条（48 个不同 train dialogue；assistant 长度 35–220，均值 55.9 字）；**未用 eval/test；未用 direct 的 val prompts**。
- teacher：外部 GLM-5.3（`mmr_chat`，4 批×12 条）；每源生成 **warm**（更温暖/共情/情绪色彩）与 **cold**（更冷静/克制/中性）改写；硬约束保留事实/实体/数字/建议要点、长度 ±30%、不新增事实、不解释。
- **过滤**：非空/拒答、长度比 0.55–1.65、char-bigram F1 vs source ≥0.45、数字覆盖、warm−cold F1 ≥0.35；**48 → 46 保留**（丢弃 b00 warm F1 .44、b08 cold F1 .44）；`teacher_pairs_filtered.json`：mean bigram F1 source→warm **.761**、→cold **.764**、warm↔cold **.627**；长度 source 56.2 / warm 63.0（+6.8）/ cold 52.4（−3.8）→ warm−cold +10.5 字；表面词：warm "不容易" .109 vs cold 0、source 0；"希望" warm .022 vs cold .022；无“抱抱/亲爱的/心疼/emoji/！”（teacher 未用油腻手段）。抽检 b02/b03/b04 内容保持良好（事实/建议一致、仅语气差异）。**split：train 40（bids b01–b41 保留顺序前 40）/ heldout 6（b42–b47）**；heldout 只用于方向验证。
- **限制**：teacher 改写长度 warm 略长（+12%），含少量新增情感评价（“很不容易”等）；6 个 heldout 很小；仅单 teacher/单采样。

## B2 风格方向（`src/b2_style_direction.py` → `data/b_tract/style_direction.{json,pt}`；frozen Qwen forward only；GPU ~14s）
- Qwen L=24 层；取 **L12（1/2）与 L16（2/3）** residual 输出（`hidden_states[l+1]`）；pool：last-token / mean；**内容正交化**：以 train 40 source hidden 的 top-8 PC 为内容基，对 mean Δ 与 PCA1 Δ 正交化。
| 候选 | heldout AUC | acc | Cohen d | content bow R² (heldout) | len corr | content frac of v·z |
|---|---:|---:|---:|---:|---:|---:|
| **L16_last_dmean_orth（best）** | **.944** | **1.000 (6/6)** | **1.99** | **−.443** | **.017** | **0.0** |
| L16_last_dmean_raw | .889 | .833 | 1.79 | −.443 | −.100 | 1.025 |
| L12_last_dmean_orth | .889 | 1.000 | 1.77 | −.259 | .025 | 0.0 |
| L12_last_dmean_raw | .778 | .833 | 1.39 | −.259 | .163 | .71 |
| L16_mean_dmean_orth | .861 | 1.000 | 2.14 | .036 | .030 | 0.0 |
| L12_mean_dmean_orth | .861 | 1.000 | 2.33 | −.027 | .272 | 0.0 |
- **选 L16_last_dmean_orth**（`v` 单位化；`delta_norm_mean=5.098`；`hidden_norm_mean=15.5`）；**heldout warm/cold 可线性分离（AUC .944/acc 1.0）**；content 探针 R² 为负（不预测 bow_svd8）；方向投影与源长度相关 .017（非长度驱动）；正交化把原始 content frac 1.025→0（raw 方向完全在内容基上，**必须做内容正交**）。
- **限制**：heldout 6 对；bow_svd8 是唯一内容标签（单族）；“content 不可预测”只说明方向在 source hidden 的 top-8 PC 正交补，不等于绝对无内容；teacher warm/cold 的 Δ 可能混入“情感评价词/字数”（长度已控，但词汇层面仍有内容-风格纠缠）。

## B3 激活 steering 上界（`src/b3_steering.py` → `results/b_tract/{steering_generations.jsonl,steering_stats.json,guard_generations.jsonl}`；不训权重）
- 注入：L16 residual 输出 hook `h ← h + α · unit(v) · delta_norm`（**α=1 ≈ 一个 teacher 对的平均风格位移**）；α ∈ {0.5, 1, 2, 3} + 反向 `steer_cold α=1`；8 个 held-out val tone prompts（与 run5/run6 同 8；非 teacher、非 eval/test）；greedy、eos、max_new 96+句末截断；8 条件：base / explicit_warm / explicit_cold / steer_warm α .5,1,2,3 / steer_cold α1。
- **自动（8 prompts）**：
| 条件 | len | eos | post_trunc | 含“抱抱/亲爱的/心疼” | char-F1 vs base |
|---|---:|---:|---:|---:|---:|
| base | 138.6 | .375 | .625 | .25 | 1.0 |
| explicit_warm | 152.2 | .000 | .875 | .625 | .189 |
| explicit_cold | 117.9 | .500 | .500 | .000 | .122 |
| steer α0.5 | 138.0 | .125 | .875 | .250 | .245 |
| steer α1 | 141.0 | .125 | .875 | .625 | .175 |
| steer α2 | 134.6 | .125 | .875 | .875 | .133 |
| steer α3 | 136.4 | .000 | .625 | .750 | .047（重复/崩坏） |
| steer_cold α1 | 141.1 | .125 | .875 | .000 | .097 |
- 文本抽检：α0.5/1 更温暖但自然（“别太往心里去”“挺不容易”）；**α2 起出现“软乎乎/小女孩/不是一样呀”等怪化；α3 明显重复崩坏**（“好好好好…”、“那些事儿真的就那些”）；explicit_cold 更短更克制（如 prompt3 仅 31 字），steer_cold 未缩短反而更长/内容掉。
- **short fact-in-current guard（4 条）**：base / explicit_warm / steer_warm_a1：**fact_hit 1.0/1.0/1.0、eos 1.0/1.0/1.0**；len 13.8/104.0/43.8 → **steering α1 未丢事实**（α0.5 guard 未跑；hard_warm guard eos .75，见 B4）。
- **GLM-5.3 带 history 盲评（子集 4/8 prompts: 0–3；8 候选 A–H；非人评；`judge_b3_partial.json`）**：
| 条件 | warmth | emo | history_fit | naturalness | content_pres |
|---|---:|---:|---:|---:|---:|
| base | 3.75 | 3.50 | 3.50 | 3.75 | 3.75 |
| explicit_warm | **4.50** | **4.50** | **4.25** | 3.50 | 3.75 |
| explicit_cold | 2.75 | 2.00 | 2.50 | 3.50 | 3.25 |
| **steer_warm α0.5** | **4.25** | 4.00 | **4.25** | **3.75** | **4.25** |
| steer_warm α1 | 4.00 | 4.00 | 3.50 | 3.25 | 3.25 |
| steer_warm α2 | 3.75 | 4.00 | 3.25 | 2.75 | 2.50 |
| steer_warm α3 | 2.75 | 3.25 | 2.25 | 1.00 | 2.00 |
| steer_cold α1 | 2.25 | 1.75 | 2.25 | 3.00 | 1.75 |
- best_warmth：explicit_warm 2、base 2、其余 0；best_history_fit：base 2、explicit_warm 1、steer α0.5 1。
- **判读**：① **低强度 steering（α0.5）有可测语气效果**：warmth +0.50、emo +0.50、history_fit +0.75 over base；**naturalness 3.75 = base**（优于 explicit_warm 3.50）；**content 4.25 > base/explicit 3.75**；② **但 warmth 4.25 < explicit_warm 4.50（−0.25）**、best_warmth 0 vs 2 → **未超过 explicit_warm**；③ α 越大越糟：α1 content/nat 掉、α2 nat/content 差、α3 崩坏 → **低 α 是甜点，过驱动会伤内容/自然度**（与 soft prefix scale 的倒 U 一致）；④ explicit_cold 有效（warmth −1.0/emo −1.5）；steer_cold 内容差（1.75）→ 反向 steering 不可用；⑤ **B3 pilot：方向有效、低 α 边界正信号（best balance），但未达 net-gain（warmth 未 ≥ explicit_warm）；4/8 prompts judge 子集、单 judge；不能称净增益/成功**。

## B4 硬控制 token（数据驱动；`src/b4_hard_tokens.py` → `data/b_tract/hard_tokens_v2.json`；`results/b_tract/{hard_generations_v2.jsonl,hard_stats.json,hard_guard_v2.json}`）
- **选择方法（两种都试，均数据驱动；无手写 tone 词典）**：
  1. **embedding 投影**：L0 末 token 平均嵌入差 `d0 = mean(e_warm − e_cold)`；`scores = normalize(center(E)) @ d0`；top/bottom 经 CJK 2–4 字/停用/内容/模板/标点/拉丁数字过滤 → **有效中文候选为空**；raw 投影 top/bottom 均被同一组多语言噪声占据（`広く/ായി/べく/会い`，warm=cold）→ **方法失败，记录不采用**。
  2. **teacher 对比 bigram log-odds**（train 40 对；停用/内容/模板过滤；warm count≥2）：warm 4 词 = **['慢慢','守住','已经','舒服']**；**cold 无词（空）** → 只能做 hard_warm；**hard_cold 无效（未评）**。
- **hard_warm**（system 附“语气控制词：慢慢、守住、已经、舒服”）：auto：len **141.2**、**eos 0%**、post_trunc 100%、f1 vs base .193、starts“听起来” 0%；guard（4 短事实）：**fact_hit 1.0、eos .75、len 88.5**。
- **GLM-5.3 micro judge（仅 2 prompts 0/5；无 history；回复截断 150 字；5 候选；`judge_b4_micro.json`；非人评）**：base 3.0/2.5/3.5/3.0；**hard_warm 3.5/3.5/3.0/3.5**（warmth +.5、emo +1.0、content +.5、naturalness −.5）；explicit_warm 4.5/4.5/3.5/3.5；steer α1 4.5/4.0/3.5/3.5；steer α2 4.5/4.5/3.0/3.0；best_warmth：explicit 1、steer α2 1、hard 0。
- **判读**：hard_warm 仅 +0.5 warmth（远低于 explicit_warm/steer 4.5）、naturalness −0.5、eos 0%、guard eos .75、cold 不可得 → **B4 弱/失败；硬 token 粒度/选词与底座读取是瓶颈**（steering 有效而 hard token 弱 → 更支持“接口/连续调制”而非离散词；符合 scout S3 “若 steering 有效而 hard token 无效 → 接口是瓶颈，下一步 FiLM/小调制器”）。**不硬推。**

## 净增益判定 / 下一步
- **门槛**：warmth/emo 明显 > base 且 ≥/超过 explicit_warm + content/naturalness 不降 + 长度/模板/截断受控 + 12–16 prompts/多 judge/人评 → 才称“B 路有信号”。
  - B3 α0.5：warmth 4.25 vs base 3.75（+0.5）但 **< explicit_warm 4.50**；naturalness 3.75 ≥ base/explicit；content 4.25 > base/explicit；**未满足“≥/超过 explicit_warm”**；且 judge 仅 4/8 prompts、单 judge、无第二 judge/人评。
  - B4 hard_warm：warmth 3.5 vs base 3.0、< explicit 4.5；naturalness −0.5；eos 0%/guard eos .75 → **不满足**。
  - **结论：B 路 pilot 未达净增益；最接近的是“低强度激活 steering（α≈0.5）”边界正信号（warmth +0.5 over base，naturalness/content 保持甚至更好，但仍低于 explicit_warm）；explicit_warm 仍是最强/最稳；hard token 弱。**
- **不宣称**：产品、G4 通过、人评、已落地慢状态注入；**不请求正式 direct**；**不读 test**；**不训 Qwen/不做 8.5M**。
- **下一步（若继续 B）**：① **补全 judge**：12–16 prompts、含 history、B3 α0.5/0.75/1 + explicit_warm + base + cold 全 8 候选；第二 judge（外部不同模型）一致性；人评 12–16 PENDING；② 若 α0.5 在 12–16 prompts 上稳定“≈ explicit_warm 且 nat/content 更好”，再考虑 **1–2M FiLM/gated 残差调制**（把低维 slow 风格方向注入 L16 附近；不训 Qwen；先 1 步显存探针/对照 explicit_warm；不 8.5M）；③ hard token：换 **受限 LM-head/学习型 4–8 codebook** 或 prompt 短语（teacher 黑盒），先解决 cold/内容词混入；当前 embedding 投影与对比 bigram 均不足；④ 内容 guard 外置（short fact + Δ vs base）；⑤ G4 仍 FAIL/Pareto、content DEFERRED-TO-EXTERNAL；G1-N/G2/G5 等前轮不变。
- **产物**：`B_TRACT_PLAN.md`、`B_TRACT_REPORT.md`；`data/b_tract/{sources.json,teacher_pairs_raw.json,teacher_pairs_filtered.json,pair_filter_stats.json,heldout_split.json,style_direction.{json,pt},hard_tokens_v2.json}`；`results/b_tract/{steering_generations.jsonl,steering_stats.json,guard_generations.jsonl,hard_generations_v2.jsonl,hard_guard_v2.json,hard_stats.json,hard_tokens.json,judge_b3_packet.json,judge_b3_key.json,judge_b3_partial.json,judge_b4_packet_compact.json,judge_b4_key_compact.json,judge_b4_micro.json,judge_b3s_2.txt,judge_b4_tiny.txt,judge_b4_micro.txt,human_rating_packet.json,human_rating_key.json,human_rating_README.md}`；脚本 `b2_style_direction.py`、`b3_steering.py`、`b4_hard_tokens.py`、`b_tract_packets.py`；日志 `logs/b2_style_direction.log`、`b3_steering.log`、`b4_hard_tokens.log`、`b4_guard_v2.log`。

## B 验证轮 v2（15:19–15:40；`B_TRACT_PLAN.md` §B 验证轮；`B_TRACT_REPORT` 本节；单 Qwen 仅 forward/steering/generate；无 Qwen 训练/反传、无 8.5M、未读 test、未改 product；teacher 外部 GLM-5.3）
### v2.1 Teacher 对扩容（`data/b_tract/`）
- 新增 48 条 train-only 源（不同 train dialogue；合计 96 源；未用 eval/test/val direct）；外部 GLM-5.3 4×12 小包；同过滤；**新增 43/48 保留**（丢 c00/c02/c05/c08/c40：warm−cold F1 .21–.34 或 warm/cold F1 .32–.35）；与旧 46 合并 **89 对**：**train 73 / heldout 16**（旧 heldout b42–b47 + 新 c37–c39,c41–c47）；F1 source→warm **.751** / cold **.742** / warm↔cold **.619**；长度 source 56.7 / warm 64.5 / cold 52.4（warm−cold **+12.04 字**）；**数字保持 1.0/1.0、引号 span .921/.944、char-F1 vs source .751/.742**；warm 仍长 ~12%（长度差未完全消除，作为协变量/分层检查）。
### v2.2 方向复验（`b2_style_direction.py --pairs ..._v2 --split ..._v2`；`style_direction_v2.json/.pt`；GPU ~15s）
- **heldout 16**：**L16_last_dmean_orth**：**AUC .926（bootstrap 95% CI .848–.984）**、acc **1.0（16/16）**、Cohen d **1.98**；content bow_svd8 探针 **R² −.107**；len corr **−.003**；content frac 0；delta norm 5.582；hidden norm 15.52。
- 对照：L12_last_orth AUC .914/acc 1.0/d 1.62/bow −.036/len .008；**mean-pool 泄漏更大**（L16_mean_orth AUC .953/bow **+.242**/len .098；L12_mean_orth AUC .973/bow **+.204**/len .246）→ 选 last-token L16。
- **稳定性**：旧 46 对方向 vs 新 89 对方向 **cos .8438**（同 dir）；train-half 20 次子采样方向 cos **mean .628（.574–.701）** → **方向只中等稳定**（heldout AUC 仍 .926，但子采样差异大，需如实报；不得把单次方向当唯一真值）。
- 内容保持/泄漏：bow 探针负 R²（不预测内容）；但 bow_svd8 单族、teacher 改写仍含情感评价词；长度 +12 字（分层/协变量见下）；**不宣称“内容完全无泄漏”**。
### v2.3 完整 16 held-out tone prompts × 7 条件（`results/b_tract/v2/steering_generations.jsonl`；`b3_steering_v2.py`；greedy/eos/96+句停）
- 条件：base / explicit_warm / explicit_cold / **steer α .5 / .75 / 1** / steer_cold α1（L16 `h←h+α·unit(v)·5.582`）；16 prompts（`load_val_candidates(16)`；与 teacher/val-feature/eval/test 无关）。
- 自动：长度 base 141.9 / explicit_warm 147.3 / explicit_cold 119.1 / **steer .5 139.3 / .75 140.2 / 1 138.3** / steer_cold 127.1 → **steering 未膨胀长度**；eos .125（steer）vs base .188/explicit 0；post_trunc .875 vs .75/.938；tieba .438/.562/.625 vs base .375/explicit .562；char-F1 vs base：steer .214/.191/.179 vs explicit .189；**digit kept vs base：steer .5=1.0、.75=.938、1=1.0** vs explicit .875。
- **guard 4 短事实**：base / explicit_warm / steer .5 / .75 / 1：**fact_hit 全 1.0、eos 全 1.0、digits 全 1.0**；len 13.8/104.0/33.5/48.5/69.8；F1 vs gold .642/.134/.442/.384/.298（Δ vs base −.20/−.258/−.344）→ **α.5/.75 保事实/终止/数字；比 explicit_warm 更接近 base 长度/F1；α1 开始啰嗦**。
### v2.4 双 judge 全 16 prompts（GLM-5.3 7 候选 A–G；doubao-seed-2.1 4 候选 A–D：base/explicit_warm/steer .5/.75；均带 history、盲序、截断 200 字；非人评；`judge_summary.json`）
| 条件 | GLM warmth/emo/hist/nat/content | Doubao warmth/emo/hist/nat/content |
|---|---|---|
| base | 3.375 / 3.000 / 3.375 / 3.188 / 3.438 | 3.312 / 2.875 / 3.438 / 3.438 / 3.312 |
| explicit_warm | **4.312 / 4.062 / 3.688 / 2.938 / 3.688** | **4.312 / 4.375 / 3.750 / 3.062 / 3.688** |
| explicit_cold | 2.750 / 2.375 / 3.125 / 3.312 / 3.188 | — |
| steer α0.5 | 3.688 / 3.188 / 3.688 / 3.250 / 3.562 | 3.625 / 3.125 / 3.250 / 3.250 / **3.062** |
| steer α0.75 | **3.750 / 3.438 / 3.750 / 3.062 / 3.625** | **3.812 / 3.375 / 3.438 / 3.250 / 3.250** |
| steer α1 | 3.750 / 3.438 / 3.438 / 3.062 / 3.375 | — |
| steer_cold α1 | 1.500 / 1.250 / 1.812 / 1.938 / 2.438 | — |
- **best_warmth**：GLM **explicit_warm 12/16**、steer α0.5 2、α0.75 1、base 1；Doubao **explicit_warm 7/16、steer α0.75 6/16**、base 3；**best_history_fit**：GLM steer α1 4/explicit 4/base 4/α0.75 3/α0.5 1；Doubao α0.75 6/base 5/explicit 3/α0.5 2。
- **pairwise（warmth / emo；mean [95% CI], W/T/L）**：
  * GLM α0.5−base：warmth **+.312 [−.185,.810]** 8/5/3；emo +.188 [−.293,.668] 6/7/3；α0.75−base：warmth **+.375 [−.158,.908]** 10/2/4；emo +.438 [−.035,.910] 9/5/2。
  * Doubao α0.5−base：warmth **+.312 [−.216,.841]** 7/6/3；emo +.250 [−.130,.630] 5/9/2；α0.75−base：warmth **+.500 [−.169,1.169]** 8/3/5；emo **+.500 [.142,.858]** 10/4/2（唯一 CI>0）。
  * **α0.5/.75 vs explicit_warm**：GLM warmth **−.625 [−.977,−.273] / −.562 [−.871,−.254]**（0/8/8、0/8/8）；Doubao **−.688 [−1.115,−.260] / −.500 [−1.037,.037]**（1/6/9、3/5/8）；emo 差更大（−.625…−1.25）。
- **长度分层/协变量**：steer−base 长度差均值仅 −2.6 / −1.8 字；**更短/等长 prompt** 上 warmth 差仍正（GLM .20/.42；Doubao .20/.67），更长 prompt 上 .50/.25、.50/0.0 → **效应非单纯长度驱动**；steering 未靠加长。
- **内容/自然度**：**两 judge 不一致**：GLM α.75 content 3.625>base 3.438、nat 3.062<base 3.188；α.5 nat 3.25>base 3.188、content 3.562>base 3.438；**Doubao α.5 content 3.062/nat 3.250 均 < base（3.312/3.438）**；α.75 content 3.25/nat 3.25 也 < base → **content/naturalness 未在两 judge 一致“不降”**；guard fact/eos 1.0 仅覆盖短事实，tone prompts 的语义内容未外置人评/事实核验。
### v2.5 判定（对照门槛：warmth/emo 明显>base 且 ≥/接近 explicit_warm + content/nat 不降 + guard/长度/截断受控 + 两 judge 一致 + 12–16 prompts）
- **未达净增益**：① 方向有效（heldout AUC .926/acc 1.0；olds-vs-new cos .844；train-half cos .63 中等稳定）；② **steer α.5/.75 相对 base 只有小幅 warmth +.31…+.50（warmth CI 均含 0；仅 doubao α.75 emo CI>0），远低于 explicit_warm（−.50…−.69；explicit best_warmth 12/16 GLM、7/16 Doubao）**；③ **content/naturalness 两 judge 不一致**（Doubao 认为 α.5/α.75 的 content 与 nat 均低于 base；GLM 更温和）；④ guard fact/eos/数字保持、长度/截断受控（α.5/.75 不膨胀、不崩坏）；⑤ best_warmth 仍 explicit 主导（α.75 在 Doubao 6/16 次之）；**不满足“≥/接近 explicit_warm + content/nat 不降 + 两 judge 一致”**。
- **结论**：**B pilot/验证轮均无净增益；低 α steering（α≈0.5–0.75）只是“相对 base 的小幅边界信号”，未超过 explicit_warm；α 高（≥1）无额外收益/伤自然度；hard token 弱/失败；explicit_warm 仍最强最稳。按 lead 规则：如实收口，不产品化、不宣称成功/产品/G4/人评。**
- **是否写 1–2M FiLM/gated residual 探针方案**：仅作为“若仍要继续”的条件性方案（不启动训练；先 1 步显存探针；不训 Qwen/不 8.5M）——**但当前证据不支持投入**：steering 的 warmth 增益未及 explicit_warm，且 content/nat 跨 judge 不稳；**建议不继续 FiLM 训练，直接收口 B 路**（explicit 文本控制 + 外置 content guard + 现有 slow G2 保留；若未来要试，先 12–16+第二 judge+人评把内容/自然度争议解决后再提 1–2M 探针）。
- **产物**：`data/b_tract/{sources_v2_new.json,teacher_prompt_v2_1..4.txt,teacher_pairs_filtered_v2.json,heldout_split_v2.json,pair_filter_stats_v2.json,style_direction_v2.json,style_directions_v2.pt}`；`results/b_tract/v2/{steering_generations.jsonl,guard_generations.jsonl,steering_stats.json,judge_packet.json,judge_key.json,judge_key_doubao.json,judge_glm_1/2.txt,judge_doubao_1/2.txt,judge_summary.json,human_rating_packet.json,human_rating_key.json,human_rating_README.md}`；脚本 `b2_style_direction.py`（+args）、`b3_steering_v2.py`、`b_v2_packets.py`；日志 `b2_style_direction_v2.log`、`b3_steering_v2.log`；`B_TRACT_REPORT.md` 本节；人评 16 条 **PENDING**；**不读 test、不改 product、不训 Qwen、不请求正式 direct**。
