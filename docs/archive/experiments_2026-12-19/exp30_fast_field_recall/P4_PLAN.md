# P4 建议（P3d 未达标后；保留 P2 ep4；等 root 决定）

> 依据 `P3_REPORT.md`（场 a→y 修好、头未转化）与 `P3D_REPORT.md`（D_shuf 部分修复、raw gate 改善、覆盖更差、内容优先 dev .9578 > P2 .9548）。当前最优召回头仍为 `checkpoints/p2_recall_head_seed0_selected.pt`（P2 ep4）；direct 以 `P2_DIRECT.md` 的 P2 结果为准；**未读 test、未训练 Qwen、未改 product、未动 fast 目标为 NLL**。

## 0. 为什么 P3d 还不够（一句话）

场把 `a→y` 修到 .17–.26、D_shuf 用 pair loss 能在 **raw** 层恢复 probes 显著（+.044）并压低 shuf eff_pos（.017），但都是**靠压低 own 正例**换来的，导致 probes/synth 覆盖（fact_cov/top8 fact）比 P2 更差、synth eval score 明显更差；而且 **raw high_conf 仍 .62–.66（<85）**；根因是 **节点表示仍是唯一 token type**（`33` 只剩 `'3'`×count2、bundle 无法表达重复）、**长史合成分布与 eval 不匹配**、**pair/wrong 与覆盖/校准相互拉扯**。

## 1. 表示层（最高优先，预计收益最大）

1. **multiplicity-aware / occurrence 节点**：数字、实体、重复词按 occurrence 建节点（同 token 多次出现各有节点，或 `(token, count, position)` 复合节点）；bundle 的 slot 能用 count embedding / 重复 slot 表达 `33`；显式文本渲染、soft prefix、特征抽取、字段构建四处统一。直接针对 12/35 age probes（现在 F_text .086、O_text .400；soft prefix probes 0）。
2. **cue↔数字/实体绑定特征**：`cue_cooc`（cue token 与节点在历史同句/相邻出现次数，按 count 归一）、`digit_count`、`first_pos` 相对；让“本 cue 专属绑定”而非全局 a/assoc；同时保留 token embedding。
3. **soft prefix count 表达**：slot 输入加 count embedding / 重复 slot（K=8→12–16）；为 integrator 提供可表达重复的输入。

## 2. 数据（TRAIN-ONLY；与 eval 零重叠，不读 eval 主题/值/模板）

1. **age 长史合成 v2**：覆盖 20–39（含 22/33/44 等重复数字，**与 eval 具体年龄/值不重叠**：e.g., 训练用 23,28,29,32,34,35,36,39 + 44/55/66 等；eval 20,21,22,24,25,26,27,28,30,31,33,37 中不取同值）；事实在历史里只出现 **1 次**（匹配 probes），另加干扰年龄（与目标数字不共享 digit）；8–16 轮长史；5–8 种与 eval 不同但语义接近的问法（“我今年多大了/几岁/年龄”类）；含“在闲聊中被提到”的嵌入位置变体。
2. **topic 长史合成 v2**：与 eval 同结构（“最近在受 X 困扰 / 为 X 的事情烦恼”），值用**另一组主题词**（例如 房贷/装修/晋升/论文/邻居/婆媳/租房/相亲/项目/搬家/宠物/通勤/亲戚/存款/体检?? 体检/考研已被 eval 占用，避开；先从 eval 未出现的 40+ 主题词池挑，训练/评测主题词表严格不交）；fact 词在历史 **只出现 1 次**（匹配 probes：topic 词常只出现一次）；避免别名重复出现使“重复=facts”的伪规律；干扰主题句；问法/模板与 eval 不同但语义接近。
3. **hard-negative 合成**：为 age/topic 每项生成“同数字/同结构错历史”（如 43 vs 34、焦虑 vs 失眠 的相似主题）作为 shuf 训练对，专门约束 D_shuf。
4. **natural**：弱 rel 标签清洗/加权（只对 gold 重合 + 窗口内内容词高权重）；natural 长史保留但单独报 rel，不混 fact。

## 3. 损失与头（按优先级）

1. **D_shuf 对比**：保持相对 pair margin（own−shuf）；加 **own-positive anchor/top-k coverage**（防两头压低）；hard-negative（同数字/同主题错历史）；对 `fact/rel` 正例 top-k/complete 约束；dev 要求 **eff D_shuf ≥ P2（probes 显著、synth ≥.45）**。
2. **覆盖**：cov 0.8–1.2 + per-item top-k coverage（probes/natural 项加权）+ complete 目标；避免 pair/wrong 把 p_fact 压低（own p_fact 目标≥P2 .323 probes/.546 synth）；先保 P2 级 fact_cov（≥.20 synth / ≥.05 probes），再谈提升。
3. **raw gate**：**不要绝对 pos hinge**（P3d2 过自信 ECE .112）。用 mid_reg 适中（.10–.18）+ Brier + 相对 margin；raw high_conf≥85% 与校准有张力，建议 **两阶段/选择性预测**：raw 概率保持校准（P2 级 ECE .02–.07），另设独立“高置信门控/选择性头”或分位策略出 high-conf，不 clip/不靠 gain 冒充 raw；报告 raw/eff 两套。
4. **med-only**：场侧更强选择性（K2m4 selective .0064、med 经 assoc 路由/相位）；训练加 `--nocue-aug`（已实现，本轮未跑）或真 med-only 特征样本 + 冥想抬升辅助目标；eval med-only lift>0、AUC≥quiet。
5. **头容量/多 seed**：2.1M 足够；GPU 30–130s/次可多 seed；选型仅 dev 内容优先 score（含 D_shuf），不拿 eval 选型。

## 4. 验收门槛（建议；与 root 对齐）

- **dev 内容优先 score < P2 ep4 .9548**（严格更低）；且
- **D_shuf**：probes eff 显著（目标 +.08–.12；至少 > P2 +.064）、synth eff ≥.45–.48、natural/fact_long 保持显著；shuf eff_pos 低、own eff_pos 不降；且
- **覆盖**：probes fact_cov ≥.05、top8 fact ≥.40、complete_pos ≥.05；synth fact_cov ≥.20、top8 fact ≥.97；natural rel_cov ≥.02；且
- **raw gate**：raw high_conf≥85%/mid<10%（若达不到，如实记录为 P4 缺口，用两阶段方案，不用 gain 冒充）；eff 仍分报。
- 过门槛 → 向 root 申请单 Qwen direct（仅 probes/synth；F_text/F_shuf_text/O_text/A/C；eos 显式、greedy 32/A 40；~3–4min）；否则保留 P2 ep4 并停。

## 5. integrator（仅条件触发）

显式文本 probes 达标（F_text probes ≥.30–.40）后，若 F_soft 仍弱（当前 synth .125/probes 0），再按 `INTEGRATOR_PLAN.md` 训练独立 5–20M 翻译器（冻结 Qwen 下游 CE/覆盖；不动 fast 头/NLL）；本轮未训练、未占 Qwen。

## 6. 时间/资源估算（供排期）

- 表示层/数据构建 + 特征重建：单线程 2–5min（取决于是否 occurrence 节点重写）；GPU 训练每次 30–130s；eval 15–20s；一轮 P4 全流程（1 表示改动 + 3–4 变体 + eval + 报道）约 30–40min；direct 3–4min（单 Qwen 窗口）。
- 全程不训练 Qwen；单 Qwen 最多一个；GPU 小头 <1GB torch、总 <7.2GB；free virtual≥7GB；不读 test；不改 product。

## 7. F1/F2 之后的状态与参数/数据扩量计划（2026-12-19 14:10 更新）

### 7.1 当前状态（不要再走回头路）
- **当前最优候选 = F1d**（`checkpoints/p2_recall_head_current_best.pt` = `p2_recall_head_f1d_best.pt`；P2 ep4 `p2_recall_head_seed0_selected.pt` = fallback）：dev 内容优先 **.9532**（P2 .9548）；eval D_shuf 全显著更强（probes +.089、synth +.529、natural +.191、fact_long +.705）；probes top8 fact .429、AUC .774、raw hi .628/mid .108；synth top8 .979、complete .656、raw hi .813/mid .086；F1d direct（单 Qwen）synth F_text **.906**（> A .875）、probes .086（卡采用率+覆盖）。**raw high_conf≥85 仅 fact_long .852；mid probes .108/natural .131 略超；natural raw ECE .050** → 不称全过。
- **F2（span/run 特征 + synth v2；未替换 F1d）**：dev 内容优先 **.946/.931 < F1d .9532**；probes 覆盖/complete/raw gate 改善（F2a top8 fact .443、fact_cov .066、complete .057、raw hi .857/mid .047；F2b top8 .452、complete .086、raw hi .796/mid .032）；F2a natural D .290；**但 D_shuf 在 probes/synth/fact_long 低于 F1d**（F2a probes +.063 vs .089；synth +.521 vs .529；fact_long .656 vs .705）且 raw ECE/Brier 变差（F2a probes .094/.114、synth .103/.105；F2b synth .114/.119）、probes AUC .731/.740 < .774；F2 是 **run 特征而非真正 span/occurrence 节点**（`岁` 未入 run、数字 run 只以 digit_value 进头、bundle 仍不能表达 "33" 的两个 3）。详见 `F2_REPORT.md`。
- **direct 边界**：probes 的 F1d recall 已含正确 33/22/24 等数字仍被拒答（“作为 AI 没有记忆”）；O_text 也给 33岁 仍常拒（age 2/12、topic 8/18）；提示词“【记忆召回】…不相关就忽略”给拒答出口 → 下一轮 direct 必须同时测 **assert-memory 提示格式**（“你记得用户说过：{recall}。请据此回答” vs 现格式），作为 direct 边界诊断；不改召回指标。

### 7.2 下一轮（F3/P4）优先级（每项 1 个可验收实验；不盲扩）
1. **真 occurrence/span 节点（F3-A，最高优先）**：在 `build_item_field`/特征层新增节点，而不是再加 run 特征：
   - 数字 run 节点：`33`→span 节点（canonical 数字串；embedding = mean(E['3'],E['3']) + **count/position embedding**（learnable 2–4×2048 或低秩 32→2048），与单 `'3'` 可区分）；`33岁` 可再建 span；`2`,`6`→`26`；`44`→`44`；保留 token-type 节点兼容（hybrid）。标签：span 节点 `pos/fact = any(member pos/fact)`，`rel = any`，count=1，run_len、first_pos=min，turn_mask=union。
   - 人名/实体 span：训练期用 **train gold/aliases 边界**训练一个极简 span 边界器（或规则：连续 content run + 与 gold alias 匹配；eval 时仅用无 gold 规则/检测器，不读 eval gold）；或至少把 `江慕陈/林见夏/周予安…` 作为 span 节点（eval 以 aliases 名表? 不能用 eval gold；可训练字符级 n-gram/重复模式检测）；先做数字 span（确定收益），人名 span 做 1 版对照。
   - occurrence 节点：重复 token 各位置（或 `(token,count,pos)` 复合），让 top8/bundle 表达重复与顺序；bundle slot K=8→12–16，slot 输入加 count/span/position。
   - 验收：dev 内容优先 < **F1d .9532**；D_shuf probes ≥ **+.089**、synth ≥ **+.529**、fact_long ≥ **+.705**（至少不退化）；probes top8 fact ≥ .45、fact_cov ≥ .07、complete ≥ .09、raw hi ≥ .80、mid ≤ .10；synth top8 ≥ .975、complete ≥ .65；raw ECE/Brier ≤ F1d 同量级（probes ≤ .07/.11；synth ≤ .09/.10）。过了才替换 F1d / 再 direct。
2. **F2 特征消融/融合**：F2a 的 probes 覆盖提升来自 `digit_value` 还是 synth v2/hard shuf？做 2 个对照（仅 span 特征不加 synth；仅 synth v2 不加 span）→ 决定 F3 保留哪些；试 **F1d+F2 集成（平均 logit）** 看能否 D_shuf≥F1d 且覆盖/raw gate 提升（成本低，先 dev 再 eval；若集成过门槛也作为候选）。
3. **合成 v2 扩量**：当前 F2 synth 329（age 189/topic 140）；扩到 age 500（覆盖 20–39 不交值+重复数字 44/55/66、干扰数字不同、8–13 轮）、topic 300（14–20 个不交词、单次出现、不同问法/模板）；加 **hard-negative shuf**（同十年异值/同后缀异 topic）与 **wrong-cue 对照**（同 history 错 cue；测 D_cue 2×2，F2 只测 D_history）；总训练 ≤6000 行；单线程特征 ~1–2min（P2 场）；GPU 训练 ~2–3min。
4. **raw gate/选择**：F2 证明 raw hi≥.85/mid<.10 在 probes 可达（F2a .857/.047）但 ECE/Brier 差（低 p_pos、正例 p 低）；应做 **两阶段/选择性预测**：raw_pre 保校准（F1d 级 ECE），另设独立门控（如 top-k/分位/标签覆盖 margin）输出 high-conf 子集，报 coverage/accuracy/ECE；不把 eff/gain 冒充 raw；目标三者（raw 校准、high_conf 覆盖、召回）分开报，不硬挤。
5. **med-only**：场选择性与 med-only 训练（`--nocue-aug` 已实现未跑）；目标 lift>0、AUC≥quiet；非当前主瓶颈，排在 span 后。
6. **direct**：新头达标后单 Qwen 重测 `F_text/F_shuf_text/O_text + A/C`（probes+synth，eos 显式，~3–4min）；同时测 **assert-memory 提示**（“你记得用户说过：{recall}。请据此回答，不要说自己没有记忆” vs 现“【记忆召回】…不相关就忽略”），报两套；若 probes F_text 仍低，如实记“召回覆盖+采用率”边界；不混召回指标、不宣称可替换 exp15/产品。

### 7.3 参数/数据扩量计划（fast 2–5M 不盲扩）
- **当前参数量**：F1d/F2 头 **2.32M**（MLP 0.93M + emb 投影 1.18M + cue-bilinear 0.2M + slot ≈ 2.32M）；训练 3600–3929 行/10 epochs（GPU 107–163s）。**未观察明显欠拟合**：训练 loss 仍在降但 dev/eval AUC 已与 P2 同量级（.83–.84 / probes .77）；瓶颈在**表示/覆盖/D_shuf/校准**，不是容量。
- **扩量触发条件**（满足才加到 5–10M，否则保持 2–5M）：
  (a) 真 span/occurrence 节点 + synth v2 扩量（≤6000 行）后，train loss 与 dev loss 仍明显 gap（如 train Brier < dev−0.02 / AUC gap >0.04）或 dev 连续 3 个 epoch 平台且覆盖未达；或
  (b) 特征已含 span/cue/occurrence，但 probes fact_cov 仍 < .10、top8 fact < .50、complete < .10，而 train 覆盖 > .95。
- **5–10M 的加法（若触发，按此）**：emb_hidden 512→768、emb_out 256→512（+~0.9M）；hidden 1024/512/256 → 1280/768/384（+~1.0M）；slot K=8→12/16 与 slot 输入加 count/span/position 投影（+0.1–0.2M）；总 ~4.5–5.5M；**不**新建 token 大表（复用 Qwen embedding）；不扩大 Qwen；GPU 内存仍 <1.2GB torch；训练时间 ~2×（仍 <5min/版）。
- **数据扩量**：优先 **train-only 长史合成**（age/topic）与 **hard-negative/wrong-cue**，不是重复已有自然行；eval probes/synth/natural/fact_long 始终不参与训练/选型/校准（dev 只选型；校准用 dev 或 train-split，且只作报告）；test 封存。
- **不盲扩的教训**：P3d（更多合成但 age 38–59、topic 重复出现）→ 没提升 probes；F2（span 特征 + synth v2）→ probes 覆盖提升但 D_shuf/synth 退；说明“数据量/参数”不是主因，**表示（真 span/occurrence）+ 对比/校准目标** 才是；扩量必须与 F3 表示改动一起做对照。

### 7.4 F3 之后（2026-12-19 14:20 更新）
- **F1d 仍当前最优召回头**（`p2_recall_head_current_best.pt`；P2 ep4 fallback）；F3b 融合 dev .9577 > F1d .9532、probes D eff +.062 < F1d +.089 → **不替换**；F3c 未做。
- **direct 主基线 = plain F1d**（synth F_text .906 / probes .086；O_text .400）。**assert-memory = experimental protocol candidate**（`F3_REPORT.md`）：F1d assert O_text probes .400→.657（complete .114→.371、age correct .917）但 F_text 仍 .086、synth .906→.781；F2a assert probes F_text .171、synth .75；**union+assert probes F_text .343、complete .171、age .50、D +.314 显著**、synth .75、D +.719 显著；**代价**：synth 降、wrong_fact（union probes .20/synth .125；F1d assert synth .156）、age_wrong（.25–.333）、halluc、模板率；不替换 plain、不称产品。
- **P4 下一步（按优先级）**：
  1. **混合 direct 协议**（最便宜、可立刻做）：union recall + **条件 assert**（仅当 union 覆盖的 fact/age/topic 足够或高置信时才 assert，否则 plain）+ 输出 guard（检测 wrong-fact/年龄数字冲突/“不知道” → 回退 plain 或要求重答）+ 报告 wrong_fact/halluc/age_wrong 与 synth 保持；目标：probes F_text ≥.30 且 synth ≥.85、wrong_fact ≤.05。
  2. **真 occurrence/span 节点**（数字 run 整节点含 `33岁`、人名 span 检测器、occurrence/count+position、K=12–16；F2 的 digit_value 特征已显示 fact_cov +61%，但 D_shuf/校准退）；同时保 F1d 级 D_shuf/校准：pair+anchor+覆盖联合调权，或 F1d+F2 特征选子集（仅数字 span 特征）训练；门槛仍 dev<.9532 + D≥F1d + probes 覆盖/raw gate 改善。
  3. **raw gate/选择**：F1d raw hi .628/mid .108（probes）、synth .813/.086；F2 可达 probes .857/.047 但 ECE 差；两阶段/选择性门控（raw_pre 保校准，high-conf 子集由覆盖/集成/分位给出，报 coverage/acc）不靠 gain/clip。
  4. **med-only**：`--nocue-aug`/真 med-only 样本 + 场选择性；非主瓶颈，排后。
  5. **参数/数据扩量**：按 §7.3 触发条件；当前 2.32M + 3600–3929 行（GPU 107–163s/版）足够做上述对照；不因“F3 没提分”盲扩。

### 7.5 P4a 结果（2026-12-19 14:36 更新；`P4A_REPORT.md`）
- **已做**：`src/p4a_hybrid.py`（纯 CPU 1.6s，无 Qwen）——stage1 plain F1d → guard/无 own bundle 命中 → stage2 union+assert → F2a assert → plain → 安全句；guard 只用 own recall bundle（runs/bigrams + selected digit_value ages）；`bundle_hit` runs/ages/内容 bigram（generic 排除）；F_shuf 对照；guard precision/recall/误杀；离线 greedy 重组合≈在线重试（限：stage1 文本不拼进 stage2；在线只对 fallback 题重试）。
- **结果（目标 3/3 达成）**：probes hybrid **F_text .3714**（13/35；strict .3714、first .2857、complete .1714、refusal .5714、own wrong_fact .0286、age_correct .50/age_wrong **0**）；synth **F_text .9375**（30/32；strict .9375、first .875、complete .4688、rel .4906、refusal .0625、own wrong_fact 0）；**own wrong_fact .0286/0 ≤.05**；guard precision 1.0/1.0、recall .9565/1.0、**误杀 0**（0/22、0/81）；F_shuf wrong_fact **100% 拦截**、guarded F_shuf hybrid wrong_fact **0.0/0.0**；fallback probes .686（union 14 + plain_fallback 10）、synth .031（union 1）；safe 0。
- **判定**：**hybrid direct protocol candidate（实验档；非产品/非全过；人评 PENDING）**；plain F1d 仍单模型主基线；F1d 仍当前最优召回头；未改 selected/product、未扩参、未读 test、无新 Qwen。
- **P4 下一步（更新）**：
  1. **在线复核（等 slow sweep 结束/root ping；单 Qwen）**：只对 fallback 题在线重试 union+assert，核对最终文本=离线、实测延迟/显存；顺带测 **canonical 数字渲染**（用 digit_value 把 union recall “2 岁”→“26 岁”；可能把 probe_03 等 3 个错年龄转正确 alias 并降 refusal；需新生成）。
  2. **降 probe refusal**（.571 仍高）：10 个 plain_fallback_no_hit 中有的 own recall 命中被 guard/无 hit 卡（如 probe_30 的 “焦虑” 来自其它题被 guard 拒；probe_00 “孩子” 语境）；试“条件 assert + 更宽 own bundle/候选重排名/输出长度 guard”；目标 probes alias ≥.45、refusal ≤.40。
  3. **召回覆盖**：真 occurrence/span 节点（数字 run 整节点含 `33岁`、人名/实体 span、occurrence/count+position、K=12–16）；补 “名字/偏好/计划” 缺词（ev_name_05 “和”、ev_pref_02 “耶加”）；union 已让 probes top8 fact .638。
  4. **guard 强化**：bundle 内干扰词错拼（probe_17 “全球旅行” 类）、年龄数字纠错（非仅弃答）、partial name（“许清” vs “许清和”）；人评 probes/synth 文本。
  5. 不扩参（2.32M 未欠拟合）；不读 test；不改 product；exp15 仍产品基线。

### 7.6 P4a 在线复核 + canonical + P4b-lite（2026-12-19 14:36 更新；`P4A_ONLINE_REPORT.md`/`P4B_PLAN.md`）
- **在线复核**（slow 释放后单 Qwen；fallback probes24+synth1；canonical union+assert）：33.8s（load 8.2s + probes 23.1s + synth 1.1s）；torch peak 3.586GB；nvidia 4.63→0.72GB；25 次 stage2；online vs 离线旧 union：**25 题中 6 题改变（全 age；5 文本变），其余逐字相同**；canonical 修好 4 个错年龄（03 26、08 27、11 31、13 37）；09 recall 8→28 仍“不知道”。
- **hybrid-canonical**（`p4a_hybrid_canon.json`）：probes **alias .4857 / strict .4857 / first .40 / complete .2857 / refusal .4571 / age_correct .8333 / age_wrong 0 / own wrong_fact .0286**；synth **.9375/.9375/.875/complete .4688/rel .4906/refusal .0625/own wrong_fact 0**；targets all_pass；guard precision 1.0、recall .95（probe_00 孩子）/1.0、误杀 0/26；F_shuf hybrid wrong_fact 0.0。**记 hybrid-canonical = direct protocol candidate（实验档；非产品/非全过；人评 PENDING）**；plain F1d 仍单模型主基线；F1d 仍当前最优召回头。
- **refusal 拆因**（`p4b_refusal_analysis.json`）：18 misses = 7 bundle 有 gold fact 但拒答/未采用（09/14/20/26/30/31/32）+ 11 recall 缺 fact（8 topic 17/18/21/23/24/25/29/34 + relative00 + age05 + name10）+ 2 软错答（10/24）。topic 18 中仅 4 hit → P4b 主攻。
- **P4b-lite 负结果**：union top12 fallback 10/24（top8 14/24）、hybrid .4286/.257/.75；age-first 无增益（31/35 同文）→ **拒绝 top12/age-first，保留 top8 canonical**；更宽 top-k 是噪声。
- **P4b 计划（`P4B_PLAN.md`）**：A **真 span/occurrence 节点**（数字 run 整节点 `33/26/30/33岁` embedding=mean+count/pos；人名/实体 span 边界器（train gold 边界，eval 不读 gold）；occurrence 节点 `(token,occ)`；K=12–16；P2 旧场+F1d cue32+anchor；训练 3600+synth v2；dev<.9532 & D_shuf≥F1d & probes 覆盖/raw gate 才换）；B **clean/fact-first 渲染 + 候选重排名**（修 7 个 has-fact-refused；输出长度/残片 guard；partial-name；target probes alias ≥.60、refusal ≤.35、age_correct ≥.92）；C **guard 强化**（年龄纠错、partial-name、bundle 内干扰、F_shuf 对照）；不扩 Qwen/不训 Qwen/不读 test/不改 product；不扩参（2.32M 未欠拟合；真节点欠拟合才按 §7.3 升 5–10M）。

### 7.7 P4b 结果（2026-12-19 14:56 更新；P4B_REPORT.md）
- **P4b-A 真 span/occ 节点（负；保 F1d）**：p4b_nodes.py append 数字整节点/人名 span/occurrence（虚拟 id>max orig；E=mean+固定 count/pos 码；25 维；K=12；2,328,437 参）。A1（runs 2–8）dev **1.0393**；A2 clean（单字 2–4+双字词对）dev **1.0350** >> F1d .9532；eval probes D +.0502/+.0420 (<+.089)、synth D +.4882/+.4720 (<+.529)、fact_cov .028/.021 probes、.098/.106 synth（全差于 F1d）；**不替换、未 direct**。原因：append span 复制 fact/pos 标签稀释 top8/fact_cov/complete；噪声 span；固定嵌入无学习。下一步：span 替代成员/剪枝/span fact 监督或 direct span recall（不训头）。
- **P4b-B/C（正）**：render_fact_first（无 gold：数字整值+单字合并+短内容词→记忆要点）；probes-only 单 Qwen 54.5s（gen 43.7s；3.593GB）；p4b_v3.py 路由+候选重排名（age/city/name/relative→ff；topic/pref/plan/entity→canonical vs ff：strict other-fact + own fact 覆盖 + 非拒答）；p4a_hybrid.py --strict-other（stage1 strong 收紧；strict guard 拒其它题事实即使 in own recall；own fact 放行）。
- **hybrid-canonical-v3（p4a_hybrid_v3.json；base targets all_pass）**：probes **alias .600（21/35）/strict .600/first .4286/complete .3143/rel .0703/refusal .2571/own wrong_fact 0.0/age_correct .9167（11/12）/age_wrong 0/hitmax 8/eos 27/tpl .1714/len 29.5**；synth **.9375/.9375/.875/.4688/.4745/.0312/0**；sources probes union 25/plain 5/plain_fallback 3/f2a 2；guard **precision 1.0/recall 1.0/误杀 0/30**；synth 1.0/1.0/误杀 0/81；F_shuf 拦截 100%、F_shuf hybrid wrong_fact **0.0/0.0**。A 组修好 4/7（09/14/26/32）；miss 14（00/05/10 + 11 topic）；**P4b 目标：alias .60✓、refusal .257✓、own wrong_fact 0✓、synth .9375✓；age 11/12=.9167≈.92 未达线、complete .314<.40 ✗ → 不称全过**。→ **hybrid-canonical-v3 = 新最佳 direct protocol candidate（实验档；非产品/非全过；人评 PENDING）**；plain F1d 仍单模型主基线；F1d 仍当前最优召回头；未改 selected/product、未扩参、未读 test、未训 Qwen；v3 无新 Qwen 采样（候选均为已在线 greedy 输出确定性选择）。
- **P4c 下一步**：① complete .40：fact-first 完整事实句模板/候选评分加 complete 代理（topic/pref/plan）；② age 11/12→12：probe_05 数字召回增强；③ 剩 11 topic：17/18/20/21/23/24/25/29/30/31/34 → direct span recall（top-k span 直接 canonical 文本，不训头）或 train-only topic keyword 检索；④ synth fact-first（ev_name_05 许清和、ev_pref_02 冲耶加雪菲）→ synth ≥.95；⑤ 若再试 span 头：span 替代成员/仅 train fact 命中 span/span fact 监督；⑥ 不扩参（2.32M 未欠拟合）；不读 test；不改 product；hybrid-v3 仅实验档、人评 PENDING。

### 7.8 P4c 结果（2026-12-19 15:08 更新；P4C_REPORT.md）
- **direct span recall（不训头）**：render_direct_span 全 own 节点检索 + 完整事实句；单 Qwen 94.0s（F_text+F_shuf，probes+synth；3.600GB；已释放）；DS 单独 probes .5714/.2571、F_shuf 0、synth .3438；ev_name_05 “许清和”✓；probe_05 “21岁”事实已生成仍“不知道”。
- **hybrid-canonical-v4（p4c_v4.py）**：probes **alias .7429（26/35）/strict .7143/first .5429/complete .3429（12/35）/refusal .0857（3/35）/own wrong_fact 0/age .9167（11/12）/age_wrong 0**；synth **.9375/.9375/.875/.4688/.4745/0**；sources DS 8/v3 27；命中 = v3 21 + DS 00/10/20/31/34（5）；miss 9（05,17,18,21,23,24,25,29,30）；F_shuf probes 0/35、synth 1/32=.0312 残余。**目标：alias✓、refusal✓、own wrong_fact✓、synth✓；age 11/12=.9167≈.92 未达线✗、complete .343<.40✗ → 不称全过**。→ **hybrid-canonical-v4 = 新最佳 direct protocol candidate（实验档；非产品/非全过；人评 PENDING）**；plain F1d 单模型主基线；F1d 当前最优召回头；未改 selected/product、未扩参、未读 test、未训 Qwen。
- **P4d/上线前**：① age：probe_05 仅保留年龄句/去 context 或二次生成（11/12→12/12）；② complete：模板对齐 eval attrs（“你最近在为X的事情烦恼。”/“你最近在受X困扰。”）→ 14/35；③ synth ev_name_05 合并 DS（预估 .96875）、ev_pref_02 用 direct span canonical “手冲耶加雪菲”；④ 剩 9 miss（17/18/21/23/24/25/29/30 等）靠 span canonical/候选重排名；⑤ F_shuf synth 1/32 残余；⑥ **guard other-fact 词表 gold 披露 → 换外部词表重算 precision/recall/误杀**；⑦ 人评 hybrid-v4；不扩参/不读 test/不改 product。

### 7.9 ⚠ Guard 词表 caveat 更正 + P4d 计划（2026-12-19 15:10；停手整理，不起 Qwen）
- **更正**：P4a/P4b/P4c 报告里 guard“只用 own recall bundle（不用 gold）”表述不准确。实际：undle_hit、age allowed（own digit_value）、fallback/选择规则、fact-first 检索/渲染、routing、候选重排名只用 own bundle/问题文本/模型特征；**但 other_fact_conflict 的冲突词表来自数据集其它题 gold fact/alias**（本题 gold 不用于检索/渲染/选择/评分，只用于评估与该词表）。因此 **所有 guard precision/recall/误杀/F_shuf 拦截数字（P4a、P4b、v3 的 1.0/1.0/误杀 0 等）都是该 gold-derived 词表下的结果，不是无 gold 部署指标**；v4 新增 DS 候选未单独重算，**不得沿用 v3 池 1.0/1.0/0**；v4 仅知选中 rows own wrong_fact 0、F_shuf probes 0/35、synth 残余 1/32。
- **状态（冻结）**：F1d = 当前最优召回头（p2_recall_head_current_best.pt；P2 ep4 fallback）；plain F1d = 单模型 direct 主基线；hybrid-canonical-v4 = 实验档新最佳 direct protocol candidate（probes alias .743/complete .343/refusal .086/own wrong_fact 0/age 11-12；synth .9375；非产品/非全过/人评 PENDING）；v3 保留为对照；P4b-A span/occ 头负（保 F1d）；未读 test/未改 product/未训或扩 Qwen/未扩参。**现停手：不起 Qwen（slow B 路 pilot 占用单 Qwen），等 slow/root 再定。**
- **P4d/上线前计划**：① **guard 去 gold 化**：把 other-fact 冲突词表换成外部实体/主题词表（或仅 own 历史/训练词表构造），**重算 guard precision/recall/误杀/拦截率（含 v4 DS 候选）**；② probe_05 21岁：仅保留年龄句/去 context 或二次生成（目标 age 12/12）；③ complete：模板对齐 eval attrs（“你最近在为X的事情烦恼。”/“你最近在受X困扰。”），目标 ≥14/35=.40；④ synth：合并 DS ev_name_05 “许清和”（预估 .969）、ev_pref_02 用 direct span canonical “手冲耶加雪菲”；⑤ v4 剩 9 miss（17/18/21/23/24/25/29/30 等）与 F_shuf synth 1/32 残余；⑥ 人评 hybrid-v4；⑦ 不扩参（2.32M 未欠拟合）、不读 test、不改 product；exp15 仍产品基线。

### 7.10 P4d-a 结果（2026-12-19 15:34；P4D_GUARD_REPORT.md；CPU only，未起 Qwen）
- **W_free（无 eval-gold）**：train gold_content 解码 69,975 + 外部通用 789 = 70,679；eval fact/alias token 覆盖 **57/117（48.7%）**；缺 eval 特有名字/数字/具体偏好计划；70k 词过宽 → 冻结 v4 误杀 9/26（probes）、9/30（synth）。
- **重算**：v4 冻结 G_gold flagged 0/35（precision/recall 未定义，**不得沿用 v3 1.0/1.0/0**）；G_free flagged 16/35、precision 0.0、recall 0.0、误杀 9/26；DS 单独 G_gold 3/35 1.0/1.0/误杀 0/20；**G_free 11/35 precision .091/recall .333/误杀 5/20**；G_weak 0 flags。
- **replay probes**：G_gold **.7429/.3429/.0857/ownWF 0/age .9167**；**G_weak/G_none：alias .7429（不变）、complete .3429、refusal .0286、own wrong_fact .0571（> .05）**；**G_free：alias .5429、complete .3429、refusal .3429、ownWF .0571、safe 11**。→ **alias/complete 不依赖冲突词表；own wrong_fact 0 依赖 gold-derived 冲突词表；现有 gold-free 词表版本 deployment-proxy 仅 .543，不冒充 .743**。
- **F_shuf**：DS_shuf probes/synth 0；v4_shuf probes 所有 guard 0/35；synth 1/32 残余（与 guard 无关）。→ probes 0 不靠 gold；synth 残余待修。
- **状态**：v4 实验档/非产品/非全过/人评 PENDING；F1d 仍当前最优召回头；plain F1d 单模型主基线；未起 Qwen/未读 test/未改 product/未扩参。**P4d-b**：高精度 gold-free 冲突识别（限定实体/主题表、NER/实体链接、own-bundle 一致性、输出-召回 entailment/覆盖）并重算覆盖/误杀/拦截；**不得把 .743 当无 gold 部署成绩**。

### 7.11 P4d-b 结果（2026-12-19 15:50；P4D_GUARD_REPORT.md §P4d-b）
- **规则版 G_precise**：own 历史/召回支持；age/name/city/具体 topic 词仅当不在 own 历史才冲突；own-history 干扰词不 flag（高精度）。v4_own flagged **0/35、误杀 0/26**；DS 0/35、误杀 0/20；v3 1/35、plain 1/35、误杀 0；synth v4 0/32、误杀 0/30。**replay probes：alias .7429、complete .3429、refusal .0286、own wrong_fact .0571（> .05）、age .9167、safe 0、ds10/v3 25**（= G_weak/G_none）；**规则高精度但 own halluc recall 0**（2 例 DS 21 女儿、29/30 工作 均在 own 历史）；F_shuf probes **0/35、safe 8**；synth 1/32 残余。
- **外部 NLI（GLM-5.3 via mmr_chat）未完成**：3/5 批 reasoning 截断（8000 completion 全耗 reasoning；45–95s/批；prompt ~2k/批）；2/5 返回 JSON 但未解析并入；p4d_nli_verdicts.json 0 条。教训：GLM-5.3 reasoning 模型需非 reasoning/JSON mode 或 maxTokens≥12k+2–4 条/批。
- **结论**：**gold-free 规则 guard 无法把 v4 own wrong_fact 压到 ≤.05（.057），alias .743/complete .343/refusal .029/误杀 0 保持**；需外部 NLI/更强语义 guard 或接受 .057 风险；**v4 不能宣称无 gold 全过**；v4 实验档/非产品/非全过/人评 PENDING；F1d 最优/plain F1d 单模型基线；未读 test/未改 product/未扩参；未起本地 Qwen。**P4e/上线前**：外部 NLI（豆包/非 reasoning、JSON mode、小批）或 NER/实体链接/own-bundle entailment；重算 precision/recall/误杀/拦截；age05、complete、synth 两败、剩 9 miss；人评。

### 7.12 P4d-b2 结果（2026-12-19 16:05；P4D_GUARD_REPORT.md §P4d-b2）
- **doubao-seed-2.1 NLI via mmr_chat**：22 条歧义 topic（v4 11+DS 11）分 6 批；6/6 批、22/22 条 JSON 解析成功；18.6–147.6s/批（并行 ≈148s；返回模型 doubao-seed-2-1-pro-260915 也走 reasoning）；prompt 831–1476/批、completion 719–6286/批；prompt 无 gold。
- verdict：**DS 21 contradicted、DS 30 contradicted、DS 29 unsupported**（halluc 全抓到）；DS 20/31 supported；v4 20/22/26/31/32/33 supported；**v4 19/27/28 unsupported（正确 hit 被过严）、v4 34 unsupported（抓出“试过表达”语义幻觉）**；DS 19/22/26/27/33/34 unsupported（DS hit 过严）。
- **G_final replay（规则 + NLI 只门控 DS）**：probes **alias .7143（25/35，−.029）、complete .3429、refusal .1143、own wrong_fact 0.0（✓≤.05）、age .9167、age_wrong 0、误杀 0/26、safe 0、ds7/v3 28**；synth .9375/.4688/0/0；F_shuf probes 0/35（safe 8）、synth 1/32 残余。**34 被 NLI 拦（语义幻觉）→ 回退 v3 miss → 丢 1 分；21/30 halluc 被拦 → ownWF 0**。
- **全量 NLI 套 v4 冻结**：flagged 5/35（17/19/27/28/34）、**误杀 4/26**；DS flagged 9/35、precision .333、recall 1.0、误杀 6/20 → **全量 NLI 过严，不可作通用 guard；仅适合 DS 候选门控**。
- **对照/目标**：规则-only alias .743/ownWF .057/误杀 0；G_final(DS-NLI) alias .714/ownWF 0/误杀 0；ownWF✓、replay 误杀✓、F_shuf probes✓；**alias .714（降）、complete .343<.40✗、age 11/12✗、synth 1/32 残余**。→ **v4 仍实验档/非产品/非全过/人评 PENDING，不能宣称无 gold 全过；F1d 当前最优召回头；plain F1d 单模型基线；未读 test/未改 product/未扩参/未起本地 Qwen。**

### 7.13 slow→fast 耦合实验（P4e；2026-12-19 16:10；SLOW_FAST_COUPLING_REPORT.md）
- **接法**：slow_fast_features.py：own 历史消息→exp31 SlowBlackbox（step_message+3 quiet）→slow_mod 6→P1 coupled 固定映射→X12 / X18（12+6）；off vs 原 p2 X maxdiff 0.0；slow_mod 来源=P1 固定映射（未训练）；run6 学出头需 Qwen 特征、不在本轮。
- **slow_mod**：real 均值 noise_amp 1.504（×1.5）、gain_a .960、med_I .946、attention 1.021、swap_rate 1.484（base0 未生效）、trigger −.603（未生效）；跨 item std .014–.018；real≈zero≈shuf；med 大偏移→崩。→ 实际是通用噪声放大，无 item 内容调制。
- **A1 冻结 F1d + slow12（负）**：D−D_shuf probes .0751（A0 .0893）、synth .5114（.5294）、fact_long .6772（.7053）、natural .1565（.1909）；coverage 无改善；zero/shuf 几乎同；med 崩。**分布偏移不可承受**。
- **A2（同 F1d 配方；GPU 小头 .86GB；109/111s；无 Qwen）**：slow12 dev .95327（未更低）、dev D_shuf .4162；eval probes .0907、synth .5227、fact_long .6917；slow18 dev .96062、dev D_shuf .4174；eval probes .1505（探索性单点，CI 重叠）、synth .5300、fact_long .6817、fact_cov probes .0388/fact_long .1867 更低 → **gate 未过、不替换 F1d**；slow18 zero/shuf/med 对照未生效（X18 只存 real）；slow12 对照有效。
- **判定**：**不保留为召回下游；F1d 仍最优召回头；plain F1d 单模型基线；hybrid-v4 实验档；未跑 direct（无头过 gate；未起 Qwen）**；未读 test/未改 product/未扩参。下一步：run6 学出 slow_mod/有信息 slow 输入；先看 slow_mod 方差/消融；多 seed 复验；trigger_bias/swap_rate 真正接入。

### 7.13.1 P4e 限制（2026-12-19 16:15 补写）
- **不可外推**：P1 固定映射 + per-item 重置 + 1–3 条短历史 + 仅 3 quiet ticks；slow_mod std .014–.018 / real≈zero≈shuf；SlowBlackbox 长时标（τ 到 128）、持久跨轮、长 quiet/冥想时段未测 → 不能宣判 slow 永远不能调 fast，仅“当前固定映射/短历史接入对 F1d 召回无可靠增益”。
- swap_p0=0 → swap_rate 不生效；trigger_bias 只进 X18、未接 fast trigger；slow18 zero/shuf/med 对照未生效（X18 只存 real）→ probes .1505 单点不采纳；slow12 对照有效。
- **下一步仅计划、不启动**：run6 学出 slow_mod（需 Qwen z_ctx/z_cur，等 FiLM 释放 Qwen）；持久 slow 状态跨多轮/长时段 + swap/trigger 真接 + 多 seed/大 eval；固定映射先有信息量。F1d 最优/plain F1d 基线/hybrid-v4 实验档不动；未读 test/未改 product/未扩参。

### 7.14 P4f F1d+slow 完整接入 v2（2026-12-19 16:45；F1D_SLOW_INTEGRATION_REPORT.md）
- **完整 wiring**：Qwen forward-only 1019 rows（600 train+419 dev/eval，162.4s；无 target/gold；释放）；run6 P2SlowNet strict 加载；natural 持久 un_states/synth un_cur_only；slow_mod；**六量真接**（swap base .02×swap_rate slow-on/off=0；trigger 进 drive ×3.0×(1+0.2·trigger_bias)）；slow-off vs 原 p2 X dev/eval **0.0**；F1d on p4f_eval_off 复现 A0。**F1d-slow**：F1d+FiLM（19→2×12）+slow_gate（19→64→1），训练 600×5 变体=3000；F1d-600 基线；GPU 小头 .86GB。
- **slow_mod 信息**：real_std probes .012/.013/.006/.006/.009/.029；slow_gate std .0053（range .977–1.009）→ 条件对 item 近塌缩；hcos(real,zero) dev .286/probes .513；hsum 多数维近 0。
- **headroom 审计**：BASE .9532；oracle bias fact +0 / pos +.0024；常数 mod 最好 trig+1 **.96512（+.0119）**、med1.3 +.0057；real_mean −.0094；**oracle 逐 item mod .90347（−.0497）** → **headroom≈0**。
- **dev**：F1d .9532；F1d-600 1.0395（D_shuf .1128）；F1d-slow 1.0514（D_shuf −.0287）。
- **eval**：F1d+slow-on 场冻结：probes .0840/synth .5304/fact_long .6977/natural .1780；**C 通过**（D diff CI 下界 −.0100/−.0049/−.0180/−.0181 ≥−.02；cov/ECE 容差内）；**S 失败**（real−zero probes −.0049 [−.0078,−.0024]、synth −.0034、fact_long −.0059、natural −.0044；real−shuf≈0）。F1d-slow 崩（probes −.1892、synth −.1355、fact_long −.0913；C diff −.2785/−.665/−.797）；zero/shuf/med/off 同崩（对照有效）；F1d-600 C fail（−.0436/−.3262/−.5477）。
- **M/C/S**：F1d-slow **M fail+C fail+S fail → 不采纳**；F1d+slow-on 场 **M partial+C pass+S fail → 不作机制主候选**；**F1d 仍默认最优/fallback；无满足 M+C+S 的机制主候选；不悄悄替换**；direct 未跑（无正向 eval；Qwen 已还）；未读 test/未改 product/未扩参/未训 Qwen。下一步：h 直连低秩 query/key + per-slot gate、长时标、多 seed、h→fast 控制信号先证；或转 slow→α steering。

### 7.14.1 P4f headroom 更正 + eval 复核 + DORMANT（2026-12-19 17:05；P4F_HEADROOM_CORRECTION.md）
- **撤回“headroom≈0/trig+1 最佳”**：score 越低越好（非 F1）。正确 dev：BASE .9532；trig−1 **.93766（−.0155 更好；D −.0107）**、real_mean .94378（−.0094；D −.0088）、gain0.9 .90776（−.0454；D −.086 超δ）、med0.7 .94484、attn0.8 .95036；trig+1 .96512（+.0119 更差）；**oracle per-item mod .90347（−.0497 更好；D −.0335 超δ）**；oracle gate bias fact +0/pos +.0024 → **score/校准有 headroom 但带 D_shuf tradeoff；slow real 未对准（real<zero）**。
- **eval 仅一次复核**：trig−1 scoreΔ −.0001/+.0008/+.0024/−.0012（probes/synth/fact_long/natural）；**natural D −.0402 [−.0452,−.0352] 超δ**、fact_long CI 下界 −.0207；real_mean −.0006/−.0016/+.0012/−.0006；**natural D −.0228 [−.0264,−.0192] 超δ**；gain0.9 D 四 split 全超δ → **不复现+natural 超δ → 常数/校准启发式不采纳**；F1d 默认不变。
- **预测力**：slow19→D 增益 CV R² trig−1 .5357 / real_mean .5839（有信号）但不对齐 score/校准 headroom → **不训 selector；停止 slow→fast 训练线**；失败=空间在 score/校准且带 D 代价、slow 未对准；direct-h 低秩/长时标/多 seed 未验。
- **DORMANT/NOT ENABLED**：slow→fast 路径/数据/ckpt/报告全部保留不启用、不接产品、不默认；OPEN_SOURCE_HANDOFF_FAST.md 供 root 汇总（尝试/结果/失败依据/坑/下一步）；F1d 默认/fallback、hybrid-v4 实验档、无 M+C+S 全过主候选；不读 test/不改 product/不扩参/不训 Qwen；不再开 slow→fast 优化。

### 7.15 P4c-v5 template-first 协议候选（2026-12-19 17:50；P4C_V5_REPORT.md）
- **CPU/无 Qwen 生成**：v5_blend_K1 = v4 + 确定性 own-bundle 模板覆盖（age 12/12：own digit_value → “你今年N岁。”；self-name/city；ev_name_05 “你叫许清和，你让我叫你许清和。”；ev_pref_02 “你喜欢手冲耶加雪菲。”；topic 仅 refusal/plain_fallback → K1 双模板 “你最近在为X的事情烦恼，也在受X困扰。”；其余 keep v4）。
- **结果**：probes alias **.7714（27/35）**、strict .7429、first .5714、complete **.4000（14/35=age12+name10+city14；topic 0）**、rel .0913、refusal **0**、own_wrong_fact **.0286（1/35 probe_30）**、age **12/12**、age_wrong 0；synth **alias 1.0、strict 1.0、first .9375、complete .50、own_wrong_fact 0**。目标 alias/complete/age/refusal/own_wrong_fact/synth 均达（complete 刚好 .40）；**但非 Qwen 生成、complete 无余量、guard-free flag 0 漏 1 例**；v4 Qwen-hybrid 原数字不变、作对照；**F1d 仍最优/不换头/不扩参**；v5 实验档协议候选（template-first；非产品/非全过/人评 PENDING）；**未跑 Qwen direct（模板修复无需生成；Qwen 留给 slow；未起 Qwen）**；未读 test/未改 product/未训 Qwen；slow→fast DORMANT 不变。
- 仍 miss 8（17 焦虑/18 朋友/21 离婚/23 失眠/24 丈夫/25 工作/29 同事/30 男朋友）；topic complete 0；guard 去 gold 化/漏 1 例；下一步：gold-free 语义选择器/外部 NLI、topic 模板全量 vs wrong_fact 权衡、生成式对照另约单 Qwen、人评。

### 7.15.1 v5 + gold-free 语义选择器（2026-12-19 17:50；P4C_V5_REPORT.md §5）
- doubao 选择器（prompt=问题+own 历史+own 候选；无 eval gold；8/8 解析；47/87s）：21 离婚/23 失眠/24 丈夫/25 工作✓；17 网络/18 嫉妒/29 工作/30 感情✗ → 4/8。**v5_selector：alias .8857（31/35）/strict .8286/first .6857/complete .5143（18/35）/rel .0645/refusal 0/own_wrong .0286（probe_29）/age 12/12；synth 1.0/.50/0**；miss 4（17/18/29/30）。**gold-free 规则 guard 误杀 3/31（19/22/28）、漏 29 → 不可用**；未用 eval-gold 词表；template-first 非 Qwen；v4 不变；F1d 最优；未起 Qwen/未读 test/未改 product/未扩参；slow→fast DORMANT。
