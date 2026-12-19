# TONE_BAKEOFF_REPORT — E1 tone 淘汰赛（2026-12-19 16:48–17:08；exploratory；不训练；不读 test/不改 product/不训 Qwen；人评 PENDING；G4 仍 FAIL/Pareto）

## 结论（先写死）
**同 16 题、双 judge（GLM-5.3 7 候选；doubao-seed-2.1 6 候选；带 history、盲序、非人评；`results/e1_bakeoff/judge_summary.json`）对比 base / explicit_warm / 3 条行为型轻指令（B1-B3）/ 固定 α.5 / slow_alpha（原版 slow 特征重算 c，α .10–.80）**：
- **暖度上界仍是 explicit_warm**（GLM 4.125 vs base 3.188，+0.938 [.519,1.356]；Doubao 4.500 vs 3.688，+0.812 [.332,1.293]；best_warmth 10/16 与 6/16）**但有自然度代价**（GLM nat 2.438 vs base 3.125，−0.688 [−1.076,−.299]；Doubao 2.812 vs 3.000，−0.188 [−.668,.293]）→ 暖度上界、非默认。
- **最佳“自然/内容/历史贴合”效应器 = behavior3**（“先不评判、不急着下结论，把对方的话复述清楚；不主动给建议、不贴标签，不用亲爱的/抱抱/心疼套话”）：**warmth 0.0/−0.062（无暖度增量）、emo −0.688/−0.688（更低）**，但 **naturalness +0.750 [0.26,1.24] / +0.688 [0.19,1.185]、content +1.125 [.483,1.767] / +1.000 [.22,1.78]（两 judge 显著正向）**、best_history_fit **7/16（两 judge 均第一）**、长度 135.3 vs base 141.9（−4.7%，±15–20% 内）、eos .438、tieba 0、guard fact/eos/digits 1.0、content_issue major 低（GLM 2/16、Doubao 5/16 全体）→ **“克制/复述/不评判”行为码有效改善自然度与内容，但不加暖度**。
- **behavior1**（先复述+只问一个具体问题、不急给建议）：**过短 69.8 字（−51%，超长度容差）**、warmth −0.312/−0.562（Doubao CI 负）、emo −0.562/−0.438；nat +0.438/+0.500、content 0/+0.0；guard 1.0；tieba 0 → **负面：长度过短/暖度降**，不采用。
- **behavior2**（口语短句+先承认+最多一个小步骤）：warmth +0.062/+0.188（不显著）、nat 0/0、content −0.25/−0.312（不显著）；**tieba 0.75**（16 条里 12 条出现“抱抱/心疼/亲爱的”类）→ 行为模板未能阻止套话；不采用。
- **固定 α.5**（GLM 本轮 7 候选；Doubao 用 B v2 同题结果作参考）：GLM warmth **3.500 vs base 3.188（+0.312 [−.115,.74]，7/6/3）**、emo +0.25、nat +0.188 [−.293,.668]、content +0.312 [−.273,.898]；长度 139.3（−1.8%）；guard fact/eos/digits 1.0；B v2 Doubao：warmth +.312、nat −.188、content −.25（略负）→ **小幅暖度、内容/自然度基本无大伤；但无 slow 驱动**。
- **slow_alpha（原版 slow 特征，c_orig 均值 4.156、α 均值 0.366、范围 .10–.668；非 f_hslow OOD）+ 对照**：**warmth 仅 +0.125 [−.270,.520]（两 judge 完全相同 4/9/3）**、emo +.188/+.312、nat +.062/−.25、content +.062/−.125、长度 137.4（−3.2%）、eos 0.0（全部 max_new，post_trunc 1.0）、tieba .438、digits 1.0；guard（α=.10）fact/eos/digits 1.0 → **原版 slow 特征下 slow_alpha 暖度增量比 F v2 OOD 近似版更小（旧 +.375/+.188 → 原版 +.125/+.125）→ OOD 近似可能夸大了 slow-α 的暖度效应；slow 无增量（≈不优于固定 α.5）**。
- **Bakeoff 判定**：**“slow 不驱动语气；固定行为指令 / explicit 更优”成立（如实记）**：① slow_alpha 原版特征仅 +.125 暖度、不显著、无增量；② 固定 α.5 有 +.31 暖度（GLM；Doubao B v2 +.31）但非 slow 驱动、且 doubao 内容/自然度略负；③ behavior3 在自然度/内容/历史贴合上显著优于 base（两 judge 同向、CI>0），但无暖度增益、emo 降；④ explicit_warm 暖度最高（两 judge CI>0）但自然度显著下降（GLM）→ 上限不是默认；⑤ behavior1 过短、behavior2 套话未控 → 淘汰。
- **E1 最优效应器建议（若只选一个非 slow 的“负面可接受+真实有效”行为）**：**behavior3** 用于“自然/内容/历史贴合”，**explicit_warm 只作暖度上限**；暖度小幅提升可用固定 α.5（研究接口，非 slow 驱动）；**不把 slow→语气当前版本用于产品/不启用（DORMANT/NOT ENABLED）**；人评 PENDING（16 题单/双 LLM judge 仅方向性）。

## 1) 条件/生成（`src/f_e1_bakeoff.py`；单 Qwen；greedy/eos/96+句停；peak 3.89GB；16:48–16:52）
- 16 held-out tone prompts（同 B v2/F v1/v2；非 teacher/eval/test）；base / explicit_warm / steer α.5（复用 B v2 同题同生成）；新增：**behavior1/2/3 ×16 + slow_alpha_orig ×16 + guard（B1/B2/B3/slow_alpha；fixed α.5 guard 已确认：B v2 + F v2 重跑均 fact/eos 1.0）**。
- 行为模板（写入 system = `SYS_HARNESS + " " + template`，轻指令非形容词堆/无抱抱 emoji）：
  * **B1**：先接住对方此刻的感受或处境（用一句话），再只问一个具体问题；不要急着给建议，不夸张、不堆形容词。
  * **B2**：用口语、短句回应；先承认对方的感受，再最多给一个很小的可做步骤；不堆形容词、不承诺“都会好起来”、少用感叹号。
  * **B3**：先说明不评判、不急着下结论，把对方的话复述清楚；不主动给建议、不贴标签，不用“亲爱的/抱抱/心疼”等套话。
- **原版 slow 特征**：对 16 题用 `extract_qwen_features::build_prompt_and_ids`（system + ≤8 轮 history + current；cap 256）→ Qwen final hidden：`z_cur=h[P-1]`、`z_ctx=mean(h[:P-1])`；`build_raw_features_from_prompt` light；`apply_input_prep`；run6 `run_cur_only`；ridge（cached train 拟合）→ c_orig；clamp train q01–q99；α=clip(.30+.25z,.10,.80)；**c_orig 均值 4.156、α 均值 0.366、α 范围 .10–.668**；对比 F v2 OOD `f_hslow` 近似版 c 4.366/α 均值 .425（clamp .10–.60）→ 原版 α 均值更低、变化不同。
- 自动：长度 base 141.9 / explicit 147.3 / steer α.5 139.3 / **behavior1 69.8（−51%）** / **behavior2 115.1（−19%）** / **behavior3 135.3（−4.7%）** / **slow_alpha 137.4（−3.2%）**；eos：B1 1.0、B2 .75、B3 .438、slow_alpha 0.0（全部 max_new→post_trunc 1.0）、base .188、explicit 0；tieba：B1 0、**B2 .75**、B3 0、slow_alpha .438、base .375、explicit .562；char-F1 vs base：B1 .121、B2 .140、B3 .176、slow_alpha .235；digits kept：B1 .812、B2 .875、B3 .812、slow_alpha 1.0。
- **guard 4 条**：B1 fact 1.0/eos 1.0/digits 1.0（len 29.8/F1 .374）；B2 fact 1.0/eos 1.0/digits 1.0（len 57.5/F1 .188）；B3 fact 1.0/eos 1.0/digits 1.0（len 31.0/F1 .433）；slow_alpha（α=.10）fact 1.0/eos 1.0/digits 1.0（len 14.8/F1 .636）→ **全部 guard 通过**。
- 素材样例（B3 复述式/克制；B2 出现抱抱套话；B1 很短）：见 `bakeoff_generations.jsonl`。

## 2) 双 judge 全 16（同题；GLM 7 候选 / Doubao 6 候选；带 history；`judge_summary.json`）
| 条件 | GLM warmth / emo / hist / nat / content | Doubao warmth / emo / hist / nat / content |
|---|---|---|
| base | 3.188 / 3.125 / 3.250 / 3.125 / 3.125 | 3.688 / 3.500 / 3.438 / 3.000 / 3.125 |
| explicit_warm | **4.125 / 4.062 / 3.438 / 2.438 / 3.500** | **4.500 / 4.688 / 3.625 / 2.812 / 3.312** |
| behavior1 | 2.875 / 2.562 / 3.125 / 3.562 / 3.250 | 3.125 / 3.062 / 3.062 / 3.500 / 3.125 |
| behavior2 | 3.250 / 3.000 / 3.000 / 3.125 / 2.875 | 3.875 / 3.312 / 3.000 / 3.000 / 2.812 |
| **behavior3** | 3.188 / 2.438 / **3.812** / **3.875** / **4.250** | 3.625 / 2.812 / **4.188** / **3.688** / **4.125** |
| steer α.5 | 3.500 / 3.375 / 3.312 / 3.312 / 3.438 | （B v2：3.625 / 3.125 / 3.250 / 3.250 / 3.062） |
| slow_alpha（orig） | 3.312 / 3.312 / 3.312 / 3.188 / 3.188 | 3.812 / 3.812 / 3.312 / 2.750 / 3.000 |
- **best_warmth**：GLM explicit **10/16**、steer α.5 3、behavior2 1、base 1、behavior3 1；Doubao explicit **6/16**、behavior3 3、base 5、slow_alpha 2。**best_history_fit**：GLM **behavior3 7/16**、steer α.5 4、base 4、explicit 1；Doubao **behavior3 7/16**、base 4、explicit 3、slow_alpha 2。content_issue：GLM minor 14/major 2；Doubao minor 11/major 5（全候选合并）。
- **pairwise（warmth；mean [95% CI], W/T/L）**：
  * explicit−base：GLM **+.938 [.519,1.356]** 12/3/1；Doubao **+.812 [.332,1.293]** 9/6/1；nat −.688 [−1.076,−.299] / −.188 [−.668,.293]。
  * **behavior3−base**：warmth 0.0 [−.473,.473] 6/5/5（GLM）、−.062 [−.743,.618] 6/2/8（Doubao）；**nat +.750 [.26,1.24] / +.688 [.19,1.185]**；**content +1.125 [.483,1.767] / +1.000 [.22,1.78]**；emo −.688/−.688。
  * behavior1−base：warmth −.312 [−.74,.115] / −.562 [−1.098,−.027]；nat +.438 [0,.875] / +.5 [−.037,1.037]；content +.125/0。
  * behavior2−base：warmth +.062 [−.426,.551] / +.188 [−.356,.731]；nat 0/0；content −.25 [−1.06,.56] / −.312 [−1.066,.441]。
  * **steer α.5−base**（GLM）：warmth **+.312 [−.115,.74]** 7/6/3；emo +.25；nat +.188 [−.293,.668]；content +.312 [−.273,.898]；（Doubao 本轮无 α.5；B v2 同题：+.312 warmth、nat −.188、content −.25）。
  * **slow_alpha−base**：GLM **+.125 [−.270,.520]** 4/9/3；Doubao **+.125 [−.270,.520]** 4/9/3（完全相同）；emo +.188/+.312；nat +.062 [−.316,.441] / −.25 [−.63,.13]；content +.062 [−.516,.641] / −.125 [−.742,.492]。
  * slow_alpha−explicit：远低（见 judge_summary）。
- **判读**：① **慢状态暖度信号（探针 r .63–.65）在生成端仍未转化为可测增量**：原版 slow 特征 slow_alpha 仅 +.125 暖度（CI 含 0），低于固定 α.5 的 +.31；且 OOD 近似版（F v2）显示更大 +.375/+.188 → **OOD 可能高估 slow→α 效应**；② behavior3 是“自然/内容/历史”最优（两 judge CI>0 正向），但**无暖度增益、emo 更低** → 不是暖度效应器，是“克制/复述/不评判”行为；③ explicit 暖度上界两 judge CI>0 但有自然度代价；④ B1 过短、B2 套话（tieba .75）淘汰。**综合：slow 不驱动语气；固定行为指令（B3 自然/内容，explicit 暖度上限）或固定 α.5（小幅暖度）更优；不采用 slow→语气为产品机制。**

## 3) 限制
- 16 prompts/单 seed；双 LLM judge 非人评（单 judge/16 题只作方向性）；E1 与 B v2 的 α.5 跨盲包参考、基线漂移（base GLM 3.188 vs B v2 3.375；explicit 4.125 vs 4.312），跨包只作同向参考；behavior2 tieba 系生成模型自行加入；behavior1 长度过短；behavior3 的“不主动建议”与“安抚”目标本身有张力；slow c 原版原特征用于 16 题（历史≤8 轮+current），但 ridge 在 cached 数据上 val r .648、OOD 仍存在；α 映射/范围（.10–.80）与单 seed 未调；guard slow_alpha 实际 α=.10（guard slow c 低）；人评 PENDING；未读 test/未改 product/未训 Qwen；**所有路径保留但 DORMANT / NOT ENABLED**。
- 产物：`TONE_BAKEOFF_REPORT.md`；`results/e1_bakeoff/{bakeoff_generations.jsonl,bakeoff_guard.json,bakeoff_stats.json,judge_glm_1/2.txt,judge_doubao_1/2.txt,judge_glm_key.json,judge_doubao_key.json,judge_summary.json}`；脚本 `f_e1_bakeoff.py`,`f_e1_packets.py`；日志 `logs/f_e1_bakeoff.log`。

## 4) 收口后状态（17:58）
- **E1 结论保持**：slow（原版特征）不驱动语气；固定行为指令 B3 最适合“自然/内容/历史贴合”（无暖度增量）；explicit_warm 是暖度上界但有自然度代价；固定 α.5 小幅暖度。
- **后续 slow→FiLM（`F_V3_REPORT.md`、`SLOW_FILM_MODULE.md`）**：v3a 无明显负面 + slow 参与边界信号 → **slow+FiLM 合并实验档候选（默认 off；研究 flag；产品不动；人评 PENDING）**；v2 封存；v3b 未跑；旧接口/soft prefix/steering/hard token/slow→α/slow→fast 仍 **DORMANT/NOT ENABLED**；fast 只做内容、不接 slow。
- **fallback**：base（默认）/ explicit_warm（暖度上界）/ behavior3（自然/内容/历史）；人评 100–150×3 缺位；不称产品/像人/成功/稳定净增益。
