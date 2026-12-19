# P3d 报告：own/shuf 对比 + cue-conditioned 特征 + 长史合成训练（2026-12-19 13:19–13:34）

> 依据 root 13:16 指示：P3d = D_shuf 退化修复（own/shuf 成对对比/margin + cue-conditioned/相对特征）+ probes/natural 结构问题（multiplicity-aware digit 特征、长史 age/topic 合成训练、natural 弱 rel/难例）+ raw gate/覆盖；GPU（CUDA，threads≤2），特征单线程低优；不加载 Qwen、不训 Qwen、不读 test；**不更新 P2 最优**；新头须内容优先 score 超过 P2 ep4 **.9548** 且 D_shuf 保持显著 + raw gate 才申请单 Qwen direct。
> **结论（先看）**：**未达标 → 保留 P2 ep4（`selected`）；未申请/未跑 Qwen direct；P4 建议见 `P4_PLAN.md`。** P3d 证明了三件有价值的事：① **cue-conditioned 22 维特征 + 成对 margin/wrong 能把 probes 的 D_shuf 从“eff 不显著、shuf eff_pos .125–.172”拉回 raw 显著（+.044 [+.008,+.082]）且 shuf eff_pos 降到 .017**；② **raw gate 可改善**（dev raw high_conf .607→**.662**、mid .081→**.067**；eval probes raw high_conf .450→**.620**、mid .133→**.038**；eff .972/.006；不过 raw high_conf 仍 <85%）；③ **但召回覆盖进一步下降**（probes fact_cov .0345→.0245、top8 fact .333→.210；synth fact_cov .193→.147、top8 fact .974→.921），dev 内容优先 score **.9578 > .9548**（差 .003），未能同时满足“D_shuf + raw gate + 覆盖/内容优先”。P3d2（绝对 pos margin）过自信（ECE .112/Brier .113/mid .205）不可取；P3d3/4 亦未过 .9548。

## 1. 设计（对应 root 要求 1–3）

### 1.1 数据（`src/p3d_synth.py`；TRAIN-ONLY，与 eval 零重叠）
- 程序化生成 **338 条长史合成训练项**：age 198（年龄 **38–59**，eval probes 20–37 不重叠；每位 9 行；8–13 轮长史；事实句 + 2 个不同数字干扰年龄 + filler；5 种问法/4 种 gold 变体，均与 eval current/gold 不同）+ topic 140（14 个与 eval topic 词表 **不交**：房贷/装修/晋升/论文/邻居/婆媳/租房/相亲/项目/搬家/宠物/通勤/亲戚/存款；10 行/主题，含别名与干扰主题；5 种问法/4 种 gold）。
- 生成后核对：**pair=0、current=0、history_turn=0、fact/alias=0**（`data/p3d_synth_stats.json`）；M mean **91.9**（48–135），pos rate .081，fact nodes/item 2.7；age fact 节点如 `['3','8','岁']`（'33' 为 `'3'`×count2 + `'岁'`）。
- 训练集 = p3_train 2400 + synth 338 = **2738 items**；`--nat-oversample 2` 使 natural 权重 ×2（实际每 epoch 3288 行；用于长史校准）；dev 192 不变（选型）；eval 不改。

### 1.2 头特征（`src/p2_head.py`）
- 原始 K2m2 场特征 12 列 + 追加 `is_digit`、`digit_count_log` = 14 列（`p3d_features.py`，已有 p3 特征不重抽；只对 338 synth 项单线程抽特征 **20.4s**）。
- **`augment_p3d`（22 维，P3d1/P3d4 用）**：`a_z, a_rank, s_z, assoc_z, assoc_rank, match_z, match_rank, attn_z, attn_rank, recency_z, recency_rank, med_z, med_rank, age, role, count_log, first_pos, is_digit, digit_count_log, a_z×assoc_z, a_z×attn_z, assoc_z×attn_z`。**丢弃 raw 全局 a/s/recency/med**，按 item 内 z/分位 + 交互 + 静态元数据；即 root 建议的“cue-conditioned 子集 / 相对场均值/分位”。
- **`augment_p3d_full`（36 维，P3d2/P3d3 用）**：raw 14 + 上述 22（保留全局 a/assoc 以保覆盖，同时加相对特征）。
- 多位数：`is_digit` 来自 tokenizer 的 0–9 单 token id（[15..24]）；`digit_count_log = is_digit × count_log`（`'3'`×2 → .69）；轻量 multiplicity-aware（**不是真正的 occurrence 节点**；见 §4）。

### 1.3 损失（`src/train_p2_head.py` 扩展；无 Qwen/NLL）
- P2 原项：BCE（fact 2×/rel 1.2–1.6×）+ Brier 0.5 + cov（fact 2×/rel 1.5–2.5×）+ precision 0.15–0.2 + wrong BCE（shuf 全节点→0，正例 2×）+ mid。
- **own/shuf 成对 ranking/margin**（P3d1–4 均开）：每 item 算 `own_pos`（own 正例平均 logit）与 `shuf_pos`（错历史正例平均 logit），`pair_pos = relu(margin − (own_pos − shuf_pos))`，fact 同理，`pair = 0.5(pair_pos + pair_fact)`；`--pair-weight 0.8–1.0 --pair-margin 1.5`；`--wrong-weight 1.8–2.0`（P2 0.6→约 3×）。
- **P3d2 额外绝对 pos hinge**：`relu(1.5 − own_pos)` / `relu(1.5 − own_fact)` ×0.3——结果过自信（见 §3）。
- `--nocue-aug`（按批零掉 cue 条件列、保留 a/s/age/embedding）已实现用于 med-only 训练，但本轮 4 个 variant 未启用（时间/先保内容指标），med-only 仍 P4。

## 2. 结果：P3d 变体（dev 192，内容优先 score；GPU 2400+338 训练）

| 变体 | 特征/损失 | dev best | dev raw ECE/Brier | dev raw hi/mid | dev eff hi/mid | dev AUC | dev fact_cov/rel/prec | dev D_shuf eff_pos | dev top8 fact/rel/complete |
|---|---|---|---|---:|---|---:|---|---:|---:|---|
| **P2 ep4（保留）** | P2 旧场 12 维 | — | .0201/.0792 | .607/.081 | .934/.023 | .834 | .225/.032/.586 | +.325 | .970/.624/.439 |
| **P3d1** | 22 cue/相对 + 14 raw；pair .8/wrong 2.0/cov .8/rel 2.0/mid .18/nat×2 | **ep5 .9578** | .0229/.0787 | **.662/.0667** | .946/.0179 | **.847** | .185/.0377/.577 | +.267 | .945/.654/.466 |
| P3d2 | 36 full + pos hinge 1.5×0.3；其余同 | ep12 1.0317 | .1123/.1139 | .595/.205 | .821/.072 | .843 | .194/.0385/.598 | **+.634** | .942/.652/.455 |
| P3d3 | 36 full；pair .8/wrong 2.0/cov .9/rel 2.0/mid .16/nat×2 | ep2 1.0025 | .0406/.0917 | .656/.130 | .889/.040 | .805 | .207/.0369/.604 | +.167 | .973/.646/.503 |
| P3d4 | 22 cue；cov 1.0/rel 2.5/mid .22/wrong 1.8/pair 1.0/lr 7e-4 | ep5 .9685 | **.0213/.0777** | **.672/.0637** | .949/.019 | .849 | .165/.0382/.552 | +.292 | .940/.660/.471 |

- **内容优先 score 全部 > .9548**（越低越好；P3d1 最接近 .9578，差 .003）→ 按约定**不替换 ep4**；P3d2/3/4 明显更差。
- **D_shuf dev**：P3d1 .267（< P2 .325，因 cov/相对特征牺牲覆盖）；P3d2 绝对 hinge 把 D 拉到 .634 但校准崩；P3d3 后期 D .44 但 raw ECE .064/mid .19、score 1.0+；P3d4 .292。
- **raw gate**：P3d1/P3d4 把 raw high_conf 从 .607 提到 .66–.67、mid .081→.064–.067，ECE/Brier 保持（.021–.023/.078），eff high_conf .946–.949/mid .018–.019；**dev raw high_conf 仍 <85%**。P3d2 的绝对 pos hinge 把 p_pos 推到 .54/p_neg .165 → 过自信，不可取（这是“绝对 margin 伤校准”的直接证据）。

## 3. P3d1 eval（`results/p3d1_eval.json`；**唯一超过 dev 门槛附近、值得 eval 的变体**；P3d2/3/4 dev 已明显差，未 eval/direct）

| 指标 | P2 ep4 | **P3d1** | 说明 |
|---|---|---|---|
| **probes** raw ECE / Brier | .0668 / .1084 | **.0486 / .1068** | raw 校准更好 |
| probes raw high_conf / mid | .450 / .133 | **.620 / .038** | mid<10 ✓；high_conf 仍<85 |
| probes eff high_conf / mid | .902 / .032 | **.972 / .0056** | 软门很强（主要 low_zero；own eff_pos 仅 .027） |
| probes AUC_pos | .693 | .698 | 持平 |
| probes p_pos / p_fact / p_neg | .227/.323/.131 | .146/**.130**/.084 | fact 概率被压低（覆盖/召回更弱） |
| probes fact_cov / rel_cov / precision | .0345/.0141/.211 | .0245/.0155/.205 | **覆盖更差** |
| probes top8 fact / rel / complete | .333/.125/.029 | **.210**/.162/.029 | **fact 召回更差** |
| probes D−D_shuf eff | +.064 [+.011,+.116] 显著 | +.014 [−.003,+.035] **NS** | shuf eff_pos .017（↓）但 own eff_pos .027（↓更多） |
| probes D−D_shuf raw | +.098 [+.051,+.144] 显著 | **+.044 [+.008,+.082] 显著** | **raw 层 D_shuf 恢复显著**（P3/P3b/c 均 NS） |
| probes shuf eff_pos / raw pos | .038 / .135 | **.017** / .101 | 错历史被压低 |
| **synth** raw ECE / Brier | .0820 / .0910 | .0987 / .1003 | 更差 |
| synth raw hi / mid | .735 / .141 | .735 / .142 | 持平 |
| synth eff hi / mid | .873 / .039 | **.879 / .053** | 持平（mid 更差） |
| synth AUC_pos | .941 | .936 | 持平 |
| synth fact_cov / rel_cov / precision | .193/.099/.803 | **.147**/.118/.762 | **覆盖/精度更差** |
| synth top8 fact / rel / complete | .974/.847/.563 | .921/.871/.563 | fact 召回更差 |
| synth D−D_shuf eff | +.476 [+.391,+.559] | **+.385 [+.285,+.482] 显著** | 显著但幅度 < P2；raw +.357 显著 |
| **natural** raw ECE / hi / mid | .0228/.540/.074 | .0242/.572/.065 | 稍好 |
| natural eff hi / mid | .943/.018 | **.951/.014** | 稍好 |
| natural D−D_shuf eff | +.064 [+.053,+.075] | +.060 [+.044,+.079] 显著 | 保持 |
| **fact_long**（诊断）D / raw hi / fact_cov | +.495/.788/.187 | **+.518**/.800/.166 | D 稍好，覆盖略低 |
| **med-only** lift p_pos（probes/synth） | +.00131/+.00196 | **−.00079/−.00023** | 未训练 med-only；P4 |
| eval 内容优先 score（probes/synth/natural/fact_long） | 1.313/.877/1.265/.809 | **1.291**/.914/**1.254**/**.795** | probes/natural/fact_long 略优；**synth 明显差**；**不是选型依据（选型只 dev）** |

**判读**：
1. **D_shuf 修复部分成功**：cue-conditioned 22 维 + pair margin/wrong 把 probes **raw** D_shuf 从 P3 的不显著拉回 **+.044 [.008,.082] 显著**，shuf eff_pos 从 .125–.172 压到 **.017**；synth/natural/fact_long D_shuf 均保持显著（+.385/+.060/+.518）。但 probes **eff** D_shuf 仍 NS：own positives 的 eff 被压到 .027（P2 .099），pair/wrong 把 own 也压低了 → D_shuf 靠“两头都低”而非“own 高、shuf 低”。synth D eff 低于 P2（.385 vs .476）。
2. **raw gate 改善但未达 85%**：P3d1 probes raw high_conf .620、mid .038（mid<10 ✓）；dev .662/.067；fact_long .800；natural .572/.065；synth .735/.142（mid 未达）。**raw high_conf 仍 <85%**；eff high_conf 达 ≥85（probes .972/synth .879/natural .951/fact_long .934）但主要来自 low_zero（own eff_pos 极低）。不靠 gain/clip：raw p 自身极化改善（mid 降），但 high_conf 目标未达。P3d2 的绝对 pos hinge 过自信（ECE .112），说明不能靠硬推正例。
3. **覆盖/召回仍差，且比 P2 更差**：probes top8 fact .333→**.210**、fact_cov .0345→.0245；synth .974→.921、.193→.147。338 条长史合成 age/topic **没有**提升 probes/natural 覆盖（原因见 §4），pair/wrong 进一步压低 own 正例（p_fact .323→.130、p_pos .227→.146）。→ 内容优先 score 在 dev 上输 .003（.9578 vs .9548）；synth eval 明显更差；**不能替换 ep4**。
4. **med-only**：P3d1 eval lift 负（−.0008/−.0002），未运行 `--nocue-aug`；P4。
5. **direct 未申请/未跑**：未同时过内容优先 + D_shuf + raw gate；按 root 指示停，不浪费 Qwen 窗口。

## 4. 为什么 P3d 仍没解决 probes/natural（诊断更新）

1. **age 多位数**：P3d 只加 `is_digit/digit_count` 轻量特征；节点仍是唯一 token type（`'3'`×count2），bundle/soft prefix 仍不能表达“两个 3”的**位置/序列**；训练合成 age 38–59 多为**不同数字**（仅 44/55 重复数字），而 eval probes 重复数字 22/33（count2）→ 分布不匹配；eval age 10/12 的 p_fact 被压到很低。**需真正 multiplicity-aware/occurrence 节点**，而不是 digit 标记。
2. **topic 合成词表与 eval 完全不交**：模型不能从 14 个训练主题词迁移到 eval 18 个主题词（焦虑/失眠/朋友/…）；cue "为什么事情烦恼" 的 assoc/a 对 topic 词（历史只见 1 次、与 cue 无直接语义）弱；合成 topic 长史中 topic 词+别名各出现多次（fact nodes 2）反而教模型“重复出现的词是 fact”，而 eval topic 词常只出现 1 次 → 可能反向。**需更接近 eval 的 topic 生成分布（同结构、不同值/模板），并做词级去重；不可用 eval 主题词训练**。
3. **own/shuf 特征在 age 上不可分**：当 own 与错历史都含相同数字 token（不同年龄共享 `'3'`/`'2'`）时，cue-conditioned 特征（match/assoc/a_z）也几乎相同；pair margin 只能把两者都压低（shuf 低、own 也低）→ probes eff D_shuf NS、top8 fact 下降。**需 token 身份之外的绑定特征**（count/位置/与 cue 的数字共现、历史句/实体槽），或对 age 用 occurrence 节点。
4. **绝对 pos hinge 伤校准**：P3d2 p_pos .54/p_neg .165 → ECE .112；raw high_conf 未升反降（.595）。**margin 只应相对（own−shuf），且需与校准损失平衡**。
5. **natural**：弱 rel 标签（±6 窗口/gold 弱重叠）+ 长史 M 178；natural oversample×2 略改善 natural raw ECE/hi/mid（.024/.572/.065 vs P2 .023/.540/.074）与 eff（.951/.014），但 rel_cov 仍 .0105、precision .214；不解决标签质量问题。
6. **raw high_conf≥85%**：P2/P3d 的 raw p 在正例上平均 .15–.45，负例 p≤.1；high_conf 主要来自负例 low_zero；要把 raw high_conf 提到 85% 须让正例 p≥.9（或负例更极端）——与校准/Brier 有张力；在 fact_cov 低（正例未被选中/置信低）时不可兼得。P4 需分开“raw 校准”与“高置信召回”（例如两阶段/选择性预测），不能靠 clip/gain 伪装。

## 5. P4 建议（详见 `P4_PLAN.md`；本轮停，保留 P2 ep4）

1. **multiplicity/occurrence-aware 节点**（最高优先）：数字/实体/重复 token 按 occurrence 建节点（或 token+count+position 复合节点），bundle 能表达 `3`×2；soft prefix 同时加 count embedding；数据构建/特征/头/渲染四处一致。
2. **长史 age/topic 合成 v2**：age 覆盖 20–39 且含重复数字（22/33/44）、与 eval **不同值**；topic 用**与 eval 同类的烦恼问法**但值/模板分开（可从公开/自造主题词池 40+，训练/评测主题词表严格不交）；让 fact 词在历史中**只出现 1 次**（匹配 probes）；加入不同位置/干扰数字；不读 eval。
3. **D_shuf 对比设计**：pair margin 保持相对（own−shuf）+ **own-positive anchor/coverage**（避免两头压低）；hard-negative 选择（同数字/同结构 wrong 历史）；top-k ranking 损失；dev 上要求 **eff D_shuf ≥ P2 且 probes eff 显著**；训练数据里增加“同数字/同主题错历史”难负例（合成，不与 eval 重叠）。
4. **覆盖/校准**：先保 P2 级 fact_cov（≥.20 probe? 目标≥.25）+ complete；cov 权重 + per-item top-k coverage + 难例（probes 类自然问法/多轮）；raw gate 用“选择性预测/两阶段”（先校准 raw，再由独立门控/阈值策略给 high_conf），mid_reg 适中；不在训练中用绝对 pos hinge。
5. **med-only**：场侧更强选择性（K2m4 med_selective_w=4；或 med 权重经 assoc 路由）；训练加入 `--nocue-aug`/真 med-only 特征样本 + “冥想抬升”辅助目标；eval med-only lift>0、AUC≥quiet。
6. **natural**：rel 弱标签清洗/加权（只对 gold 重合+窗口内内容词高权重）；natural 占比/长史；不与 fact 指标混报。
7. **integrator**：显式文本召回达标后再评估（当前 F_text synth .844/probes .086；P3d1 probes 更差）；软前缀仍弱；`INTEGRATOR_PLAN.md` 最小方案保留，不先训。
8. **direct 触发条件**：新头 dev 内容优先 score < .9548 且 probes eff D_shuf 显著、raw gate 改善、probes top8 fact/fact_cov 超 P2 → 再向 root 申请单 Qwen direct（probes/synth；F_text/F_shuf_text/O_text/A/C；显式 eos）。

## 6. 资源/合规（GPU/CPU）

- **无 Qwen 加载/训练/第二 Qwen**（P3d 全程未起 Qwen；GPU 上 5.0–5.2GB 是 slow 侧 Qwen；我们只 CUDA 小头）。
- 合成数据 `p3d_synth.py`：单线程 **5.3s**；`p3d_features.py`：单线程 + BelowNormal **20.4s**（仅 338 synth 项抽特征；已有 p3 特征不重抽）。
- GPU 训练（CUDA，threads≤2，2400+338、nat×2=3288 行/epoch）：P3d1 **112.0s**、P3d2 103.8s、P3d3 104.9s、P3d4 128.7s；torch peak **0.861–0.863GB**；eval P3d1 16.6s。nvidia-smi：开始前 5.2GB（slow Qwen）、eval 后 4.94GB；训练期估算总 ~6.2–6.9GB（<7.2GB）；free virtual 观测 ≥12.8GB（>7GB）。**未逐秒采样 nvidia peak**（如实说明）；若按估算超限风险，训练均短且已结束。
- 未读 test；未改 product；未改 fast 目标为 NLL；P2 `selected` 未动。

## 7. 文件

- 数据：`data/p3d_synth_raw.jsonl`、`p3d_synth_items.pkl`、`p3d_synth_stats.json`、`p3d_train.pkl`(2738)、`p3d_dev.pkl`、`p3d_eval.pkl`、`p3d_feature_stats.json`；`logs/p3d_features.log`。
- 代码：`src/p3d_synth.py`、`src/p3d_features.py`、`src/p2_head.py`（`augment_p3d/_full`、`FEAT_NAMES_P3D/_FULL`）、`src/train_p2_head.py`（`--p3d/--p3d-full/--pair-margin/--pair-weight/--pos-margin/--pos-margin-weight/--nat-oversample/--nocue-aug`）、`src/eval_p2_head.py`（同上 p3d 参数）。
- ckpt：`checkpoints/p2_recall_head_p3d1_best.pt`（P3d 最佳，未采纳）、`p3d1_last.pt`、`p3d2/3/4_best/_last.pt`；**保留 `p2_recall_head_seed0_selected.pt`**。
- 结果：`results/p3d1_eval.json`、`logs/eval_p2_head_p3d1.log`；训练 `results/train_p2_head_p3d{1,2,3,4}{.jsonl,_summary.json}`、`logs/train_p2_head_p3d*_stdout.log`。
- 报告：本文件、`P4_PLAN.md`、`STATUS.md`、`README.md`、`MANIFEST.json`；direct 仍以 `P2_DIRECT.md`（P2 头）为准，未改。
