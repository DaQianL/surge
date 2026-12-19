# exp31_slow_blackbox — P2b/P3 CPU 反调报告（2026-12-19 12:51–13:05；不加载 Qwen；未读 test；未跑 direct）

> **结论**：本轮 2 个 CPU 反调 config（run2 slot 去相关；gate 预训练/校准；G1 新判据多标签+对照）**仍未通过 G1+G2+G4 全部门禁** → **不请求 Qwen direct 窗口、不读 test、不宣称修好**。得到 4 个明确结论：① **slot 平均塌缩显著改善**（mean cos .117→.027）且 G2 守住，但 **max pair cos 仍 .996**（未修好，不能宣称）；② **tone gate raw 校准有实质进展**（raw tone high-conf 3.08%→**76.58%**、middle 76.3%→**8.25%**，用模型相对 Δstyle 目标 + gate pretrain + middle-band **mass** + margin），但 **Platt 校准与两极冲突**（raw_cal high-conf 7.08%/mid 51.5%，ECE .042；raw_pre ECE .205）→ **G4 仍 FAIL**；③ **content gate 目标无信号**（线性探针 val acc .535≈chance；raw 59%/17%、Platt 塌到 0%/100%）；④ **G1 现有内容标签/探针正对照全部失败**（z_reply 也预测不了 topic/content_bin/hash/entity）→ **G1 判 G1-C（不可判/未通过），不能把“full≈chance”解读成“无泄漏”；之前 P2 的 G1 结论要按此修正**。CPU/G1/gate 校准本轮全部 CPU；run2 小模型训练在 GPU 约 55s（<1GB，已释放；未加载 Qwen）；之后未再占 GPU。

## 1. 改动/配置（P2b）
- **run2_slotorth**（在 run1 配置上）：`--style-mode raw_lowrank --style-rank 16 --epochs 12 --lr 3e-3 --lambda-adv 0.2 --orth-r 0 --orth-h-r 0 --bottleneck 64 --w-soft 0.2 --w-next 0.05 --w-gate 1.0 --w-slowmod 0.1` + **`--slot-orth 0.3`**（soft-token 槽间 cos² 损失；soft_head 末层 bias 小随机初始化打破对称）；8.08M 参数；train 4000/val 1200（同缓存，不重抽 Qwen）。
- **`src/p3_gate_calib.py`**：在缓存 h 状态上单独训练 gate head（768→128→2；pretrain 900 步 lr .01），目标可换：
  - `model_delta_tone`: `y_tone = median split ||style_pred(h_full) − style_pred(h_zero)||`（**模型相对 Δstyle**；h_zero=仅当前行从零状态；线性探针 val acc **.738** ⇒ 有信号）；
  - `ctx_delta_tone`: `||z_ctx_own − z_ctx_donor||` 中位分裂（线性探针 .601 ⇒ 弱）；
  - `y_content = median split Δcontent_hash own-vs-donor`（线性探针 **.535** ≈ chance ⇒ 无信号）；
  - loss = BCE + **`w_mid 1.0` · soft middle-band MASS**（`clamp((p−.25)/.05,0,1)*clamp((.75−p)/.05,0,1)`，**不是** 0.5·p(1−p)）+ `w_margin 1.0` · hinge(`margin 2.0 − s·logit`)；无 clip/硬切；
  - Platt（2 参数 a·logit+b）在 **独立 cal split（最后 15% train dialogues, n≈?）** 上拟合；val 完全 held out；报 **raw_pre / raw_cal / effective(gain3)** 的 high-conf%、middle-band%、熵、Brier、ECE（10-bin，对自监督 target，非人评真值）。
- **`src/p3_eval_g1.py`**（G1 新判据）：CPU 重算 run2 状态；**正对照** z_reply / z_ctx / z_cur；**负对照** shuffled labels、zero states；**公平 baseline**：shuffled_own（同 encoder 打乱历史状态，own probe）、current_only_own（同 encoder 只 current light 特征状态，own probe）、current_light；full probe transfer；**多标签**：topic（exp28 粗主题；仅诊断标签，**不作 slow 训练**）、content_bin（train hash top-SVD 中位）、hash（64-d 3-gram 连续 R²）、entity（32-d 实体/数字/时间词 hash，fact/实体代理）；ridge/kNN/RFF；cluster bootstrap by dialogue 300；G1-L/N/C 判定。

## 2. Slot 去相关（run1 → run2；G2 守住？）
| 指标 | run1_rawstyle | run2_slotorth（slot_orth .3） |
|---|---:|---:|
| slot pair cos **mean** | .117 | **.0269**（≤.1 目标达成） |
| slot pair cos **min** | −.817 | −.3795 |
| slot pair cos **max** | .991 | **.9963**（仍 >.5；**未修好**） |
| slot norm mean | 1.0 | 1.0 |
| G2 full R² ridge/kNN/RFF | .3837/.2890/.3543 | **.3856/.2897/.3546** |
| G2 full cos ridge/kNN/RFF | .6356/.5569/.6200 | **.6359/.5571/.6190** |
| G2 Δ vs max baseline (R²) | +.6074/+.5374/+.8733 | **+.5835/+.5381/+.8753**（均显著） |
| G2 pass | PASS | **PASS（未崩）** |
| G5 | PASS | **PASS**（τ 10/12 >5%、0 >20%、distinct；restart 0.0） |
| old G1 strict | FAIL | FAIL（full content_bin acc .518/.515/.501；hash R² 负；Δ CI 仍 fail） |
- **解读**：槽间 cos² 损失把**平均**相似度从 .117 压到 .027（-77%），且 G2/G5 未受影响；但仍有**一对槽** cos .996（max 基本没动）→ **部分槽塌缩未解决**。原因：slot_orth 只罚均方，单对高 cos 被其他 14 对稀释；需 **max-pair / L1 / log-sum-exp 惩罚** 或 **槽正交初始化/固定近正交基 + 投影**。**不宣称 slot 已修好**（mean 达标、max 未达标）。

## 3. G4 raw gate 校准（P2b 重点；**仍 FAIL**，tone 有进展）
### 3.1 run2（slot orth；model_delta_tone + hash content）与 run1 对照
| Gate / 设置 | run1 raw gate（P2 旧） | run2 raw gate（P3 pretrain 新） |
|---|---|---|
| tone 目标 | Δstyle donor（自监督，弱） | **model_delta Δstyle**（线性探针 .719 run1 / **.738** run2） |
| tone raw_pre high-conf / mid | 3.08% / 76.33% | **76.58% / 8.25%** |
| tone raw_pre Brier / ECE | .268 / .103（P2 joint head） | **.230 / .205**（新 pretrain；ECE 差） |
| tone raw_cal (Platt) high-conf / mid | — | **7.08% / 51.50%**（a=.162；Brier .184 / **ECE .042**） |
| tone effective gain3 high-conf / mid | 29.83% / 35.0% | 54.92% / 18.50% |
| content 目标（Δhash donor）线性探针 acc | .515 | **.535**（≈chance，无信号） |
| content raw_pre high-conf / mid | 0.5% / 75.08% | 59.0% / 17.0%（ctx variant；model variant 61.5/17.17） |
| content raw_pre Brier / ECE | .269 / .122 | **.396 / .359**（过拟合/无信号） |
| content raw_cal (Platt) high-conf / mid | — | **0.0% / 100.0%**（a≈−.008；Brier .244 / ECE .020） |
| content effective gain3 | 34.67% / 25.25% | 0.0% / 76.67% |
| **G4 pass** | **FAIL** | **FAIL**（raw_cal: tone hi 7.08<85、mid 51.5>10；content hi 0<85、mid 100>10；raw_pre tone hi 76.58<85；eff 仅 54.9%） |
### 3.2 读法与根因
- **Tone 有真实信号**：`model_delta` 目标线性探针 .738；gate pretrain + mid-mass + margin 把 raw_pre **从 3.08%/76.3% 拉到 76.58%/8.25%**（middle 已 <10；high-conf 差 ~8.4pt 未到 85）；**但 raw_pre ECE .205 差**；独立 cal 上 Platt 拟合出 a=.162（强收缩）→ 校准后 ECE .042、Brier .184，但 high-conf 只剩 7%、mid 51.5%。**“校准良好”与“两极（高-conf）”在这个目标/样本上互相拉扯**（目标线性可分度只有 ~.74；强收缩才能校准，弱收缩才两极）。**没有用 gain 冒充 raw**（raw_pre 与 raw_cal 均报；effective 仅对照）。
- **Content 无信号**：`y_content`=Δhash own-vs-donor 中位分裂不可从 h 学（线性探针 .535≈chance；Pretrain 的 raw_pre 59–61%/17% 是过拟合/先验的假象，Brier .396、ECE .359 比常数还差；Platt 直接塌到 0%/100%）。→ **content gate 必须先换目标**（held-out content risk / 真实 fact/实体可预测性 / 模型自身 Δcontent 或 direct guard 反馈），不是调 loss 能救。
- 试过的目标：`ctx_delta_tone` 更差（线性 .601；raw_pre tone 70.3%/11.08%、Brier .407、ECE .385）；`model_delta_tone` 优。已实现/保留 ctx 对照，未采用。
- **仍 FAIL**，不宣称 G4 修好；但 tone 的 raw_pre 指标（76.6%/8.25%）与校准 tradeoff 是下一轮可继续的起点（目标：在 raw_pre high-conf≥85、mid<10 的同时把 ECE 压到可接受；可试 margin/mid 权重网格、温度约束/分段校准、更多 gate 训练、目标去噪、以及把校准写进 loss）。

## 4. G1 新判据结果（run2；`results/p2/run2_slotorth/p3_g1_eval.json`）— **G1-C：不可判/未通过**
### 4.1 正/负对照（先看：**探针/标签本身失效**）
| 标签 | 随机/多数 chance | 正对照 z_reply（ridge / kNN / RFF） | 正对照 z_ctx | 结论 |
|---|---:|---|---|---|
| topic（exp28 粗主题；仅诊断，不作 slow 目标） | .5733（多数类） | .3025 / **.5733** / .3292 | .3242 / .5733 / .355 | **正对照失败**：z_reply 线性和 kNN 都预测不了 topic（kNN=多数类）；topic 是用户议题，不是回复内容；标签/探针不可用 |
| content_bin（hash top-SVD 中位） | .500 | .5342 / .5333 / .4925 | .5125 / .5258 / .4825 | **正对照失败**：z_reply 仅 .534；标签弱/不可线性预测 |
| hash（64-d 3-gram R²） | 0 | **−1.009 / −.098 / −.151** | −1.923 / −.140 / −.157 | **正对照失败**：z_reply 也预测不了；连续稀疏高维 R² 不稳定/标签噪声大 |
| entity（实体/数字/时间词 hash R²；fact/实体代理） | 0 | **−1.5e11 / −2.9e10 / −1.7e10**（数值爆炸） | 同样爆炸 | **标签退化**（大量零向量/极稀疏，R² 分母近 0）→不可用；fact/实体真实标签需 exp25/人工抽取（本轮未加载 Qwen，无法抽 dev 特征） |
- 负对照（shuffled labels / zero states）：topic 均 .573（多数类）、content_bin .50–.51、hash 负、entity 爆炸——**同样没有信息量**；说明目前标签/探针无法区分“有内容/无内容”。
- **`positive_control_ok` = {topic: False, content_bin: False, hash: False, entity: False}** → 按预注册 **G1 结论不可解释**。
### 4.2 full states 结果（仅作记录，不能当“无泄漏证明”）
- topic：full ridge .3492 / kNN **.5733**（=chance 多数类）/ RFF .320；shuffled_own .310/.5733/.299；current_only_own .3125/.5733/.336；full−shuffled/current ΔCI 不达标（ridge）；leak_evidence 全 False（但正对照失败，不能解释）。
- content_bin：full .5183/.5150/.5008；shuffled_own .4983/.5092/.4992；current_only_own .5058/.5308/.5067；full−shuffled/current ΔCI 部分不达标（ridge）；绝对近 chance（≤.55）但 **content_bin 正对照仅 .534 ⇒ 不可判**。
- hash：full R² −.121/−.139/−.174；shuffled_own −.130/−.140/−.178；current_only_own −.018/−.141/−.033；全负/近 0；正对照失败 → 不可判。
- entity：数值爆炸；不可用。
- **G1 判定：`UNRESOLVED / NOT PASSED (G1-C)`**：`positive_control_ok` 全 False；`full` 绝对近 chance（topic/content_bin/hash）但 **严格 ΔCI 多项不达标**，且 **探针无灵敏度**；`leak_evidence` 全 False（**不等于无泄漏**）。
### 4.3 对 P2 结论的修正（重要）
- P2_REPORT 中 run1 “full≈shuffled≈chance（acc .494–.507；hash R² 负）→ 无内容可恢复证据”的说法**过强**：在**没有正对照**前，只能说“**当前探针在这些标签上测不到内容**”，**不能**推出“模型无内容泄漏/无内容可恢复”。本轮正对照直接显示：**即使 z_reply 本身也预测不了这些标签**（topic kNN=多数类；hash R² 负；entity 爆炸；content_bin 正对照仅 .534）→ **G1 目前是“测不了/不可判”，不是“无泄漏”**。P2 的 G1 应正式标 **FAIL + 工具无效（G1-C，待修标签/探针）**；不宣称修好、也不宣称已证明无泄漏。已在 `P3_REPORT`/`STATUS` 更正；`P2_REPORT` 保留原文并加此修正说明。
- 公平 baseline（shuffled_own/current_only_own/current_light）已实现；但 **标签无效导致整个 G1 判据无法执行** → 下一步先做“内容标签/正对照”而不是调阈值。

## 5. G5 / 其他（run2）
- G5 PASS：τ init 0.25–128 → final 各移动（10/12 >5%、0/12 >20%、12 档 distinct）；history full-last vs zero-history L2（run2 与 run1 接近，见 `p2_eval.json`）；order 正序 vs 倒序 L2 ~.99；确定性/重载重跑 max diff 0.0。
- slow_mod 学习头：run2 med−quiet 六方向 6/6（约 +.57/−.55/+.62/+.47/−.49/+1.23；与 run1 一致，主要来自 75% P1 base；学习头 25% 贡献有限）。
- 旧 G1 strict / G4 joint（`p2_eval.json`）：run2 G1 FAIL、G2 PASS、G4 FAIL、G5 PASS；G4 以 `p3_gate_calib.json` 新结果为准仍 FAIL。
- **未做**：direct/G3（G1/G4 不达，**不请求 Qwen direct 窗口**）；test 未读；人评未征集；无 Qwen 加载/反传；fast 耦合未跑；RFF 的 R² 在退化 baseline 上极不稳定（仅诊断，G1 主判用 ridge+kNN）。

## 6. 下一步（P3 小网格/验收；CPU 优先）
1. **先修内容标签/正对照（G1 前置；最高优先）**：
   - 用**真实 fact/实体数据**：exp25 `synth_plus/dev`（16–64 条）或从 exp28 抽取回复中的**可验证实体/数字/时间/主题**；需 Qwen 前向缓存这些行（单 Qwen 窗口，~1–2min；不与 fast 抢卡，等 root 排）；或直接用**已有缓存特征**做**回复主题/内容可预测性**：如用 assistant 文本训练一个**内容分类器**（topic/claim/关键词），用其预测作标签（自监督），并验证 z_reply 正对照 ≥0.8；或换连续目标为 **content SVD top-k（k=4–8）**（方差更集中，R² 稳定；先测 z_reply 正对照）。
   - 正对照必须：z_reply 或 z_ctx 在该标签上 acc ≥ max(chance+.2, .8) / R²≥.3；负对照（shuffle labels/zero states）≈chance；正对照不过 → G1 不判。
   - 公平 baseline：current_only 用同 encoder 的 current-only 状态（去 history 的 light/或 z_cur-only）；shuffled 同 encoder；同时报 full probe transfer & own probe；不拿负 R² baseline 放大 Δ。
2. **content gate 目标**：别再 used Δhash 中位分裂（探针 .535 无信号）；用 ① 模型相对内容风险（如内容探针在 held-out 的可预测性/Δcontent）；② fact/实体回召差（direct guard 时）；③ 与 G1 相同、但**有效的**内容标签；gate 与 G1 用独立 split/探针族，避免自证。
3. **tone gate 校准**：在 raw_pre 76.6%/8.25% 基础上，网格 margin∈{2,2.5,3}、w_mid∈{1,2,3}、w_margin∈{.5,1,2}、steps∈{900,1800}、cal 方法 {Platt, 温度约束 a≥0.5, 分段}；目标 raw high-conf≥85 & mid<10 + ECE 可接受（报 raw_pre/raw_cal/eff 三套，不靠 gain）；若不可兼得→报 tradeoff，不宣称校准。
4. **slot max**：slot_orth 改 **max-pair/log-sum-exp/L1** + 槽正交初始化/固定基；目标 max cos ≤.5（先 ≤.6）、mean ≤.1；G2 不崩；不因 mean 达标就宣称修好。
5. **run3 小网格**（CPU/GPU 小模型，每 run 1–2min）：style raw_lowrank r8/16；slot loss 变体；gate 不 joint 或小权重；λ_adv/orth 小网格；按 G1（正对照过后）+G2+G4+G5 选；不达报负结果。
6. **direct**：仅当 G1 有效判定 + G2 + G4 全过，再向 root 申请单 Qwen 窗口（24 tone + 8 反事实 + 16 fact guard；独立 blind judge + 内容保持 + 16 人评[未征集标 PENDING]；test 仅最终一次）；**本轮不请求窗口**。

## 7. 产物/命令
- 代码：`src/p3_gate_calib.py`、`src/p3_eval_g1.py`、`src/p2_train_eval.py`（+slot_orth/bias init/LayerNorm/raw_lowrank）；`src/p2_packets.py`/`direct_tone_eval.py` 未运行。
- 结果：`results/p2/run2_slotorth/{p2_eval.json,p3_g1_eval.json,p3_gate_calib.json,p2_model.pt}`；`results/p2/run1_rawstyle/p3_gate_calib.json`；日志 `logs/p2_train_run2.log`、`logs/p3_gate_calib_run1.log`、`logs/p3_gate_calib_run2.log`、`logs/p3_g1_run2.log`。
- 复现（CPU；不加载 Qwen）：
  ```powershell
  & $py src\p3_gate_calib.py --run-dir results\p2\run2_slotorth
  & $py src\p3_eval_g1.py --run-dir results\p2\run2_slotorth
  ```
- **是否请求 Qwen direct 窗口：否**（G1=不可判/未过、G4 未过；不读 test、不宣称修好）。

## 8. 第二轮 CPU 反调（13:00–13:08；不加载 Qwen；fast Qwen direct 不抢卡）— 结果与更正
### 8.1 内容标签/正对照修复（`src/p3_content_labels.py` → `results/p3/p3_content_labels.json`）
从回复文本派生多族标签，正对照 ridge/kNN 用 z_reply / z_reply_last（缓存已有）held-out val：
| 标签 | kind | chance | 正对照（最佳 z_reply/z_reply_last） | 结论 |
|---|---|---:|---|---|
| **bow_svd8**（回复 char-2gram BoW top-64 → top-8 SVD） | reg | 0 | **ridge R² .3315**（z_reply；kNN .2698；shuffled −1.16） | **有效内容标签（唯一通过正对照）** |
| len（log 回复长度；仅灵敏度 sanity，**非内容**） | reg | 0 | z_reply_last kNN .9059（ridge 不稳定）；shuffled 负 | 仅 sanity；不作内容泄漏目标 |
| has_entity（数字/时间/ASCII 实体二值；fact/实体代理） | cls | .5875 | best .7317（+0.144，未达 chance+.2/.8） | 弱，不作 G1 门禁 |
| topic（用户粗议题；仅诊断） | cls | .5733 | .5733（=多数类） | 无效 |
| content_bin（hash top-SVD 中位） | cls | .500 | .534 | 无效 |
| hash64 / hash_svd8 | reg | 0 | −.098 / −.054（z_reply） | 无效（稀疏高维噪声） |
| bow_top64 / cluster8 | reg/cls | — / .5133 | .090 / .539 | 无效 |
- **结论**：当前缓存**有一个可用内容标签族：reply BoW-SVD8**（z_reply 正对照 R² .3315）；粗 topic/稀疏 entity/64-d hash 均无效；fact/真实实体标签需 exp25/fact 行缓存（本轮不加载 Qwen，未抽）。**“当前缓存完全不能做泄漏门禁”不成立；但内容门禁只能用 bow_svd8 这一族，需在报告中明示单族限制**。
### 8.2 G1 重判（`src/p3_eval_g1.py`，run2；正对照有效标签 bow_svd8）
- full（bow_svd8 R²）：ridge **−.0707** / kNN **−.0891** / RFF −.0914；baseline own：shuffled_own −.1066/−.1335/−.1562；current_only_own −.0080/−.1366/−.0181；full_probe transfer 更低；**full 绝对 ≤chance（R² 为负/近 0）**；`leak_evidence` 全部 False（无泄漏证据）。
- 但严格 Δ 检查：`bow_svd8__ridge__full_minus_shuffled_own`、`knn__full_minus_shuffled_own`、`knn__full_minus_current_only_own` **3 项 CI upper > .05** → **G1-C UNRESOLVED / NOT PASSED**（有效标签 bow_svd8；full 近/低于 chance；无泄漏证据；严格非劣 CI 未过，因 baseline R² 比 full 更负 → Δ 为正；R² 的负 baseline 使 Δ 判据失真，**不能靠放宽阈值解决**）。其他标签（topic/content_bin/hash/entity）仍正对照失败，仅诊断。
- **下一步 G1 工具修正**：改用分类/检索型内容指标（如 bow_svd8 PC1 中位二分类 acc、top-k 检索命中）并先过正对照；或预注册 **noise-floor 判据**（full ≤ max(chance, baseline)+.05 且 full 不显著>0；baseline R² clip 到 0 / 用 cross-validated 稳定估计）；扩 val dialogues（29→≥100）缩 CI；不放过阈值。
### 8.3 Slot 度量更正 + 去相关（`src/p3_slot_whiten.py`；同一样本 6 槽）
- **更正**：P2 `p2_eval.json` 的 `slot_pair_cos` 把**不同样本的 slot 混在一起**（cross-sample），不是同一样本 6 槽；此前“run2 max .996 仍塌缩”是**错误度量**的结论。按**同一样本 6 槽**重算：
  - run1_rawstyle：mean **.9701** / min .94 / max **.9905** / frac>0.5 **1.0** → 真塌缩（所有槽近乎相同）。
  - run2_slotorth（slot_orth .3 + bias init）：mean **.1302** / min −.051 / max **.3492** / frac>0.5 **0** → **max 塌缩已解决（≤.5 目标达成）**；mean .130 仍略 >.1。
  - **per-sample Gram whitening 层**（6 槽 Gram^{-1/2} 线性去相关 + 行归一；training-free；不重训）：mean **.0001** / max **.0002** / 范数 1 / 同 shape；**G2 不变**（style_head 只看 h；run2 R² .3856/.2897/.3546、cos .6359/.5571/.6190）；耗时 1.1s。
  - 边界：whitening 是**事后确定性线性层**（非学习；soft-token 风格 aux readout 在 whitening 前训练，未来应带 whitening 重训/或合入 `soft_tokens`）；G5/G1 不变（h 不变）。
### 8.4 G4：tone 小网格 + content 目标验证（`src/p3_gate_grid.py`，CPU minibatch；run2）
- content 目标 `Δbow_svd8`（validated label）线性探针从 h 预测：**val acc .4858≈chance** → **content gate 目标不可学/工具无效**（不训练/不调 loss 假过）；G4 content 仍 FAIL。
- tone 目标 model_delta 线性探针 acc **.7492**（有信号）；CPU minibatch（hidden 64、batch 256、lr .02）5 组网格：
  - 最佳 raw_pre：margin 4.0/mid 2.0/steps900 → high-conf **66.08%** / mid **14.42%** / Brier .206 / ECE .158；其余 54–66%/12–19%；temperature-constrained 校准后 high-conf 38–40%/mid 27–28%/ECE .078–.14；**无一满足 raw≥85 & mid<10 & ECE≤.10**。
  - 对照上一轮 full-batch GPU pretrain（hidden 128、batch 全量、lr .01）：tone raw_pre **76.58%/8.25%**（Brier .230/ECE .205）；Platt → 7.08%/51.5%（ECE .042）；**minibatch 小网格反而不如 full-batch**（tone 达 85% 仍差 ~8–19pt）；说明 gate 优化需 full-batch/更大 hidden/更多 steps，且**校准-两极 tradeoff 仍在**。**G4 仍 FAIL**；不靠 gain/clip。
### 8.5 总判定与请求
- **G1 = G1-C（有效标签 bow_svd8；full 近/低于 chance、无泄漏证据；严格 ΔCI 3 项未过；其余标签正对照失败）**；**G2 PASS**（run2）；**G4 FAIL**（tone 未达 85/cal 冲突；content 目标不可学）；**G5 PASS**；slot：run2 max .349 达标、whiten 后 mean/max ~0（post-hoc 层）。
- **是否请求 Qwen direct 窗口：仍为否**（G1 未过 + G4 未过）；不读 test、不跑 direct、不宣称修好。
- 下一步（CPU）：① G1 改分类/检索指标或预注册 noise-floor 判据；扩 val dialogues；② content gate 需**可学目标**（模型 Δcontent / held-out 内容探针 / direct guard 反馈；bow_svd8 Δ 对 h 无信号）；③ tone gate 用 full-batch/large hidden 做 margin/mid/steps 网格 + 窄校准；④ 把 whitening 合入 `soft_tokens` 并带 whitening 重训 readout（保 G2）；⑤ 仍全过后才申请单 Qwen direct。
- 产物：`results/p3/p3_content_labels.json`；`results/p2/run2_slotorth/{p3_g1_eval.json,p3_gate_grid.json,p3_slot_whiten.json}`；`results/p2/run1_rawstyle/p3_slot_whiten.json`；日志 `p3_content_labels.log`、`p3_g1_run2_bowsvd.log`、`p3_gate_grid_run2.log`、`p3_slot_whiten.log`；脚本 `p3_content_labels.py`、`p3_slot_whiten.py`、`p3_gate_grid.py`、`p3_eval_g1.py`（+bow_svd8）。

## 9. 第三轮 CPU/GPU 反调（13:04–13:10；GPU 仅小模型/gate full-batch，与 fast Qwen 并存，总额 <7.2GB；未加载 Qwen/未读 test/未跑 direct）
> 用户 13:07：尽量用 GPU；本轮 GPU 仅小模型状态前向/gate pretrain（fast Qwen ~5GB 并存，nvidia-smi total 5.4–5.5GB <7.2GB）；CPU 仅单线程数据/标签/探针；**未起 Qwen 进程**。
### 9.1 G1 v2（`src/p3_eval_g1_v2.py` → `run2_slotorth/p3_g1_eval_v2.json`）— **G1-N（no leak evidence under noise-floor）**
- 评估：**5-fold dialogue CV OOF over train+val = 123 dialogues / 5200 rows**（解决 val 仅 29 dialogues 的 CI 过宽；不重抽 Qwen）；probes 每折重训；正对照在 z_reply OOF；baseline own-probe（shuffled_own/current_only_own）；noise-floor = full ≤ max(chance, baseline_clipped0)+.05 且 CI 下界 ≤ clipped baseline；leak evidence = full 显著>chance+baseline 且 >floor。
- 正对照 OOF：**bow_svd8 R² 有效**（z_reply OOF ridge/kNN≥.30；`tool_validity.bow_svd8=True`）；**PC1 二分类/检索型正对照不达标**（PC1 chance .5046；z_reply ridge acc **.7175**、kNN .6758（<.80）；hit@5 .6233 vs random .5/majority .674）→ **PC1 工具弱，不作门禁，仅诊断**。
- **bow_svd8（valid）**：full R² ridge **−.0498** / kNN **−.0971**；shuffled **−.1060/−.1256**；current-only **−.0078/−.1330**；baseline clipped 0 → floor .05；full ≤.05 且 CI 下界 ≤0 → **noise-floor pass**；**leak_evidence 全 False**。
- PC1（诊断，工具弱）：full acc ridge/kNN **.5188/.5033**（chance .5046）；shuffled .4931/.5073；current-only .5113/.5098；full hit@5 **.5084** vs shuf .5015/cur .5028/random .5；noise-floor 全 pass；无泄漏证据。
- **G1 判定：`G1-N NO LEAK EVIDENCE under noise-floor`（valid label bow_svd8；PC1 工具弱仅诊断；无泄漏证据；不是“泄漏已修”的证明，也不宣称零泄漏；有效内容标签仅 1 族、内容标签灵敏度有限，仍需更多内容敏感缓存/真实 fact-实体标签复验）**。旧严格 Δ 对负 baseline 的问题不再用于判定（保留 `p3_g1_eval.json` 透明记录）。
### 9.2 G4：full-batch GPU tone 网格 + content 候选（`p3_gate_grid_full.py` → `run2_slotorth/p3_gate_grid_full.json`；12 组 GPU）
- tone 目标 model-relative Δstyle（h 线性探针 acc ~.75）；full-batch（hidden 128、lr .01、batch 全量）12 组：
  - **raw_pre 两极达标**：m4.0/mid2.0/steps1800 → **high-conf 86.75% / mid 5.75%**；m4.0/mid3.0/steps900 → **85.58% / 5.25%**；m4.0/mid2.0/steps900 84.17%/6.25%；m3.0/mid3.0/steps900 81.33%/5.75%。
  - **但 raw ECE .203–.223（差）**；Platt 在后两组爆炸（100%/0%/ECE .49，a 过大）；温度约束（a∈[.5,2]）→ high-conf 67–74% / mid 10–12% / ECE .15–.18；isotonic 同报（JSON）；**无配置同时满足 raw≥85 & mid<10 & ECE≤.12** → **Pareto tradeoff：raw 两极达标 vs 校准差；不靠 gain/clip；G4 tone 未完整通过（raw polarization pass, ECE fail）**。
- content 目标 5 候选（Δbow_svd8、bow 残差范数、bow norm、Δbow mean、Δhash）：h 探针 acc **.486–.559 vs chance .50–.69**（全部 ≤ chance+.10）→ **全部不可学 → content gate 记“目标不可学/需补内容敏感缓存”；未训练、不硬调 loss；G4 content FAIL**。
- **G4 总：FAIL**（tone 两极过了但 ECE 未达 ≤.12；content 目标不可学）。不靠 gain/clip。
### 9.3 Slot whitening 合入 + readout 闭式重训（`p3_slot_whiten.py`；run2）
- `P2SlowNet.soft_tokens` 新增 **`slot_whiten` 可选层**（per-sample 6-slot Gram^{-1/2} + 行归一；deterministic；不改 h/G2；状态字典兼容；默认 False）。
- 同一样本 6 槽：pre mean **.1302** / max **.3492** → post-whiten mean **.0001** / max **.0002** / 范数 1；train 同量级。
- readout 闭式 ridge 重训（mean soft tokens [2048] → z_style r16；train 4000/val 1200；λ=10）：existing readout（pre-whiten）val R² **.2578**/cos .5385；refit pre-whiten val R² **.3953**/cos .6390；**refit post-whiten val R² .3914 / cos .6374（≥.38，保 G2）**；G2 style_head 不变（R² .3856/.2897/.3546；cos .6359/.5571/.6190）。
- 边界：whitening 为训练无关层；readout 为闭式重训（非梯度/未改 style_head）；soft-token 头权重未重训；direct 未跑。
### 9.4 总判定（run3 = run2 + slot whitening/readout refit + G1 v2 + gate full grid）
- **G1 = G1-N（no leak evidence under noise-floor；valid label bow_svd8；PC1 工具弱仅诊断；有效内容标签仅 1 族）**；**G2 PASS**（run2 不变）；**G4 FAIL**（tone raw 两极达 86.75/5.75 但 ECE .223；温度校准 73.7/9.6/ECE .18；无 ≤.12；content 目标全不可学）；**G5 PASS**（run2 不变：τ 10/12 >5%、0 >20%、restart 0.0）；**slot**：pre .1302/.3492 → whitening .0001/.0002（mean≤.1、max≤.5 达标；post-hoc 层；readout refit .3914）。
- **是否请求 Qwen direct 窗口：仍为否**（G4 未过；G1 仅 G1-N 且内容标签单族/工具有限；不读 test、不跑 direct、不宣称修好/不宣称零泄漏）。
- 下一步：① content gate 需**可学内容风险**（模型相对内容差、held-out 内容探针、direct guard 反馈、真实 fact/实体缓存；当前 5 候选皆不可学）；② tone gate：full-batch 上继续优化校准（分段/窄温度/把 ECE 纳入 loss/增加 cal 样本/目标去噪；raw 两极已可达 86.75/5.75）；③ G1：补真实 fact/实体标签与更长历史/更多 val；PC1 工具弱（.718/.623）需更强分类/检索标签；④ 把 whitening 设为默认并重训 soft-token 头/readout（保 G2）；⑤ 全过后再申请单 Qwen direct。
- 产物：`results/p2/run2_slotorth/{p3_g1_eval_v2.json,p3_gate_grid_full.json,p3_slot_whiten.json}`；日志 `p3_g1_v2_run2.log`、`p3_gate_grid_full.log`、`p3_slot_whiten.log`；脚本 `p3_eval_g1_v2.py`、`p3_gate_grid_full.py`、`p3_slot_whiten.py`、`p2_train_eval.py`（slot_whiten）。
