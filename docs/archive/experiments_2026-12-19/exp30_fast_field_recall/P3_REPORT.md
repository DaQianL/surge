# P3 调场/重训召回头 — REPORT（2026-12-19 13:07–13:25）

> 依据 root 13:07 指示：P3 用 MLP 指标反调场/头；CPU 重任务停、改 GPU（小模型）；不加载 Qwen、不跑 direct（原计划 direct 重测未执行：新头未达标）；不改 fast 目标为 NLL；不用 eval probes 训练/选型（选型只用 dev 内容优先 score）；fact_long 仅诊断；test 封存；product 未改。
> **一句话**：P3 的**场机制目标达成**——通过把 `assoc = cue_match @ C` 的 C 传播关联加入 cue 驱动（`cue_assoc_w=3`）+ 低耦合/选择性冥想，节点幅度方差 `a_std` 从 **.049→.366**，dev 上 **Spearman(a, positiveness) 从 −.012→+.211**，eval 上 **probes .008→.257、synth −.021→.186、natural .078→.167、fact_long .059→.229**（幅度→召回方向成立，超 root >.2 目标）；冥想选择性从 +.0014→+.0050（约 3.6×）但仍小。**但重训召回头（P3/P3b/P3c 三版）未把场改进转成更好的召回**：probes 上 raw 校准/mid 变差（ECE .067→.104–.118、mid .133→.27–.36）、eff high_conf .902→.68–.78（<85）、**D_shuf 不显著**（+.04–+.08 [CI 含 0]；shuf eff_pos .125–.172 vs P2 .038）、fact_cov .024–.033 仍低；synth D_shuf .35–.47（仍显著但 ≤ P2 .476）、eff high_conf .84–.88、fact_cov .15–.16（<P2 .193）。**结论：保留 P2 epoch4 召回头（`selected`）为当前最优；P3 场发现与失败归因如实上报；direct 仍以 `P2_DIRECT.md` 的 P2 结果为准（未用 P3 头重测）；integrator 最小方案见 `INTEGRATOR_PLAN.md`。**

## 1. 约束/资源（GPU/CPU 占用）

- 单 Qwen 窗口：P3 全程**未加载 Qwen**；direct 早前（12:53–13:09）单 Qwen 已结束，GPU 期间仅 slow 的轻量评估/我们的训练；当前 GPU 1.06GB baseline。
- **GPU 训练/评估**：P3 三次训练在 **CUDA**（`device=cuda`，CPU threads=2）：P3 31.6s、P3b 39.1s、P3c 47.9s（2400 train rows，8–12 epochs）；torch peak **0.85–0.86GB**，nvidia-smi 观测训练时 **2.78GB used**；评估每次 15.2–15.4s（GPU forward；med-only 的 field sims 只 67×2×2 小量 CPU）。无 Qwen 训练/第二 Qwen。
- **CPU 特征重建**：`src/p3_features.py` 单线程 + BelowNormal，2400 train(own+shuf)+dev 192+eval 419 = **125.6s**（a_std 大、驱动更短）；无 16 线程重任务；该步必须 CPU（field sim）。
- free virtual 全程 ≥16.5GB；无 >7.2GB GPU；未占 CPU 重任务（上述 125.6s 单核 + 训练 threads 2）。
- 原 `p3_field_sweep.py` 在 13:06 前被 root kill 后**未再以 16 线程跑**；重启版为单线程、48 dev items、5–6 配置，各 ~25–34s（13:07–13:10）。

## 2. 场扫描（`src/p3_field_sweep.py` → `results/p3_field_sweep.json`；48 dev items，单线程）

| 配置 | 关键改动 | a_std | a_mean | a_pos/a_neg | **Spearman(a,y)** | s_std / s_y | med lift pos / neg / selective | frac a>1.5 |
|---|---|---:|---:|---|---:|---|---|---:|
| base（P2 用） | 原 P1：direct cue match 驱动、κ=3.94、10 tick hist | .049 | 1.016 | 1.021/1.016 | **−.012** | .133 / .032 | .0652/.0639/**.0014** | 0 |
| A/B/G/H（降 κ/耦合，未加 assoc） | κ .6–1.5 等 | .07–.19 | .19–.28 | pos<neg | −.05 … +.01 | — | +.0003…+.0009 | — |
| **K2_assoc3** | **cue_assoc_w=3**，κ=1.0, g0=.2, βC=2.5, βsem=.2, βa=2.0, λ=2.5, σa=.10；hist 5×1.2、cue 10×2.5；med_I=.8, θ=.80,w=.04 | .362 | 1.123 | 1.331/1.096 | **+.211** | .181 / .201 | .0591/.0553/.0038 | 5.6% |
| **K2m2_medsel（采用）** | K2 + med_I=1.0, med_selective_w=2.0 | **.366** | 1.152 | 1.362/1.125 | **+.211** | .184 / .205 | .0758/.0708/**.0050** | 10.0% |
| K2m4_medsel | med_I=1.2, med_selective_w=4.0 | .374 | 1.193 | 1.403/1.164 | +.210 | .185 / .208 | .0931/.0867/**.0064** | 19.1% |
| K1m2_medsel | assoc=2, 其他较低 | .360 | .995 | 1.213/.966 | +.213 | .157 / .174 | .0693/.0655/.0038 | 0 |

- **关键诊断（为什么 base a→y 弱）**：在 dev 特征上 `match`（direct cue→node）与 y **负相关（−.093）**：cue token 本身多为负例（"我/今年/多大/了"），fact 节点 direct match 很低；而 `assoc = match @ C`（C=语境邻接）与 y **强正相关（+.36）**（`assoc_pos .215` vs `assoc_neg .136`）。base 场用 `ext = strength·match`，只驱动 cue token 和少量直接匹配 → a 近均匀（std .049）且 cue 负例略高；单纯降耦合反而 a_pos<a_neg（负相关）。**把 assoc（C 传播）加入 cue 驱动** `ext = strength·(match + w·assoc/max(assoc))` 后，fact 邻接节点被抬起，a→y 转正且达 .21。
- 冥想：`med = med_I·(α·ov).sum`；加 `med_selective_w` 使高 a 节点 med 增益更大（`×(1+w·H(a))`）。selective lift 从 +.0014 → +.0050（K2m2）/ +.0064（K2m4），仍小；med-only 绝对抬升受短 hist/低基线下调（见 §3 med-only 仍近 0）。
- P3 特征分布（`data/p3_feature_stats.json`）：a_std train **.453**、dev .363、probes .265、synth .332、natural .345；med_gain std .25（旧 .045）；**但 probes a_mean 1.398 vs train .982**、recency mean 5.40 vs train 2.87（长史 OOD；见 §4）。

## 3. 重训召回头三版（GPU；2400 train，A1200+B650+N550；dev 192 选型；内容优先 score；无 Qwen/NLL）

| 版本 | 特征 | 损失侧重（其余同 P2） | dev best | dev raw ECE/Brier | dev raw hi/mid | dev eff hi/mid | dev fact_cov/rel_cov/prec | dev D_shuf eff_pos | dev top8 fact/rel/complete |
|---|---|---|---|---|---|---|---|---|---|
| P2 ep4（基线） | 12 维旧场 | BCE+0.5Brier+0.3cov+0.1prec+0.6wrong+0.08mid | — | .0201/.0792 | .607/.081 | .934/.023 | .225/.032/.586 | +.325 | .970/.624/.439 |
| **P3** (12 维新场) | 12 维 | cov .6、rel 1.5、mid .12、wrong .7、brier .5、fact2/rel1.2 | ep5 score .9829 | .0202/.0813 | .617/.101 | .915/.033 | .187/.036/.565 | +.236 | .951/.634/.450 |
| **P3b** (15 维) | +a_z,s_z,med_z | cov .6、rel 1.5、mid .10、wrong .7 | ep10 .9757 | .0225/.0788 | .606/.114 | .905/.033 | .190/.038/.583 | +.355 | .949/.639/.444 |
| **P3c** (19 维) | +7 动态列 z（a,s,match,assoc,attn,recency,med） | cov .8、rel 1.5、mid .10、wrong .7 | ep10 .9847 | .0264/.0800 | .598/.140 | .882/.042 | .192/.036/.576 | +.350 | .958/.635/.450 |

**eval（`results/p3_eval.json` / `p3b_eval.json` / `p3c_eval.json`；probes/synth/natural/fact_long；训练/选型未用 eval）**

| 指标 | P2 ep4（保留） | P3 | P3b | P3c |
|---|---|---|---|---|
| **probes** raw ECE / Brier | **.067 / .108** | .118 / .125 | .104 / .119 | .108 / .120 |
| probes raw high_conf / mid | **.450 / .133** | .388 / **.359** | .408 / .268 | .417 / .291 |
| probes eff high_conf / mid | **.902 / .032** | .678 / .128 | .779 / .068 | .753 / .077 |
| probes AUC_pos | .693 | **.711** | .687 | .689 |
| probes p_pos / p_neg | .227 / .131 | .345 / .200 | .292 / .173 | .295 / .175 |
| probes fact_cov / rel_cov / precision | **.0345/.0141/.211** | .0325/.0163/.229 | .0250/.0156/.207 | .0238/.0154/.203 |
| probes top8 fact / rel / complete | .333/.125/.029 | **.352/.212/.0** | .314/.201/.0 | .319/.178/.0 |
| probes **D−D_shuf eff** [95%CI] | **+.064 [+.011,+.116] 显著** | +.077 [−.008,+.163] **NS** | +.048 [−.022,+.119] **NS** | +.039 [−.026,+.106] **NS** |
| probes shuf eff_pos | **.038** | .172 | .125 | .137 |
| **synth** raw ECE / hi / mid | **.082 / .735 / .141** | .097 / .740 / .166 | .084 / .749 / .142 | .093 / .755 / .154 |
| synth eff high_conf / mid | **.873 / .039** | .839 / .068 | .883 / .053 | .864 / .056 |
| synth AUC_pos | .941 | .938 | .940 | **.941** |
| synth fact_cov / rel_cov / precision | **.193/.099/.803** | .151/.109/.740 | .155/.108/.745 | .161/.103/.742 |
| synth top8 fact / rel / complete | **.974/.847/.563** | .917/.846/.469 | .922/.836/.469 | .932/.840/.531 |
| synth D−D_shuf eff | **+.476 [+.391,+.559]** | +.351 [+.282,+.420] | +.468 [+.374,+.558] | +.425 [+.342,+.507] |
| **natural** D−D_shuf / eff hi / mid | +.064 / .943 / .018 | +.088 / .918 / .028 | +.112 / .904 / .030 | **+.132** / .878 / .039 |
| **fact_long**（诊断）D / raw hi / fact_cov | +.495 / .788 / .187 | +.374 / .803 / .155 | +.576 / .801 / .163 | +.556 / .804 / .164 |
| **amp→recall Spearman(a,y)** probes/synth/natural/fact_long | .008 / −.021 / .078 / .059 | **.257 / .186 / .167 / .229** | 同左 | 同左 |
| **med-only p_pos** med vs quiet（probes/synth） | .00848/.00717（+0.0013）；AUC 持平 | .00255/.00293（−.0004）；AUC 持平 | .00051/.00032（+0.0002）；AUC 降 | .00005/.00003；AUC 降 |
| 内容优先 dev score（越低越好） | **0.9548** | .9829 | .9757 | .9847 |

**结论（未达标，保留 P2）**：
1. **场的 a→y 修好了**：eval 幅度分箱→正例率在 synth .044/.009/.080/.150/.342/.363/.434/.246、natural .038/.074/.079/.116/.147/.119/.144/.146、fact_long 0/.019/.027/.023/.137/.237/.351/.293、probes .068/.124/.131/.155/.166/.101/.108/.138（比 P2 明显有梯度）；Spearman .17–.26。
2. **但 head 未把 a 信号转成更好召回**：三版 dev 与 eval 的 fact_cov/top8 fact 均未超过 P2（probes .024–.033 vs .0345；top8 .31–.35 vs .333；synth fact_cov .15–.16 vs .193、top8 .92–.93 vs .974）；probes D_shuf 全部失去显著性且错历史正例 eff_pos 高（.125–.172 vs .038）；raw mid 恶化（.27–.36 vs .133）、eff high_conf probes .68–.78（<85）；med-only 仍近 0/负。
3. **三版 head 都比 P2 内容优先 dev score 差**（.976–.985 vs .9548）→ 按预先约定与“不拿 eval 选型”原则，**不替换 P2 selected epoch4**；P3c 仅 natural/fact_long 的 D_shuf 更好（.132/.556），但不能抵消 probes 退化。

## 4. 为什么 probes/natural 头仍选不中 fact（root #3 诊断；不用 eval 训练）

1. **probes 的 age 12/35：节点是唯一 token type，多位数被合并**。"33" → 节点 `'3'` 一次、count=2；"22"→`'2'` count=2。head 输入有 count_log，但节点身份/embedding 只有 `'3'`；cue "多大" 与 `'3'` direct match≈0，靠 C 邻接（今年/岁）产生 assoc。P2/P3 的 top8 常常只选中其中一个数字/岁 → alias 失败。**direct 侧已用 count 重复修复渲染**（"33岁"）使 probes F_text 0→.086、O_text .171→.400；但**召回包本身**仍只有单类型 embedding，soft prefix 无法表达 "33" 的重复（O_soft probes .286）。这是场/头特征表示层缺口。
2. **probes 的 topic 18/35**：gold 为"你最近在受 X 困扰"类（如 焦虑/失眠/压力）；X 词在历史里可能只出现 1 次、与 cue 无语义/邻接强关联，且 18/35 是自由文本主题；A 也仅 .556；head embedding 依赖 token 身份（topic 词在训练分布少/值不同）；场 assoc 信号弱。需 topic 类**独立合成训练数据**（与 eval 主题/值不重叠）与多跳 C/主题词特征。
3. **长史分布偏移**：probes mean M=92（natural 178；train stage_a ~37）→ P3 的 a mean 1.398 vs train .982、recency 5.40 vs 2.87、attn 1.325 vs 1.162；P3b/c 的 per-item z 只部分缓解；高 p 泛滥（probes p_neg .17–.20）与 mid 升高。P2 旧场 a≈1 近常数、对长史不敏感，反而校准更稳。
4. **P3 的 a/assoc 对“错历史”同样响应**：shuf 场（错历史+own cue）中错历史正例也得到较高 a/assoc（shuf eff_pos .125–.172）→ 头过度依赖 cue-nonspecific 的 a 信号，D_shuf 变弱（P2 靠 embedding/关联特异性，shuf .038）。
5. **natural**：无 fact 标签（fact_cov=0 定义），rel 是 ±6 窗口/gold 重叠的宽弱标签 → rel_cov .010、precision .21、top8 rel .13–.16；属标签/任务定义限制，不能当 fact 召回评估；natural 只宜作弱参照。
6. **med-only**：新场 med 绝对抬升（+0.076/+0.071）在短 hist/低基线后只剩小量；head 训练无“无 cue/纯冥想”样本 → med-only 特征 OOD（p≈0）；P3b/c lift +.0001–.0002，AUC 降。需场侧更强选择性 + 训练加入 med-only 目标（P4）。
7. **评估口径局限**：P2/P3 的 `shuf` 是“错历史场 + own cue”特征级重算；D_shuf 高说明对错历史敏感，但不等于完整召回（probes/natural 覆盖差）——与 direct 边界一致。

## 5. 下一步（P4 建议；需 root 决定）

1. **表示层（优先）**：multiplicity-aware 节点——对数字/重复词保留 occurrence 节点（同 token 多次出现在场中各有节点或 count-aware 累加）；或在 bundle 里把 count 编码进 slot（如 E×count 或 count embedding）；soft prefix 也应能表达“33”的重复。这直接针对 12/35 age probes。
2. **训练数据**：新增与 eval 不重叠的**长史/topic/年龄**合成（长 M 80–180、多轮、topic 词只出现 1 次的“被困扰”问法）；自然 550 行改为主题分层；不读 eval 做训练/选型。
3. **头/损失**：D_shuf 的对比损失需作用在 a 特征上（或 a 与 cue-specific 特征交互门控）；fact_cov（probes）用 per-item top-k coverage / 难例加权；raw 两极化（mid 抑制/对比 margin）在 P2 上更好，P3 的 cov 提高伤了校准 → 折中；槽温度/熵。
4. **冥想**：场侧提高 `med_selective_w`/med_I（K2m4 selective .0064）并让 med 权重经 assoc 路由；头训练加入 med-only 样本与“冥想抬升”目标；单独验证。
5. **integrator**：仅当 soft prefix 仍弱（当前 F_soft synth .125/probes 0）；见 `INTEGRATOR_PLAN.md` 最小方案（独立 5–20M，下游利用/覆盖，不动 fast 头/NLL）。
6. direct：等新头达标后再单 Qwen 重测显式文本（probes+synth F_text/F_shuf_text/O_text/A/C）；本次**未重测**（P3 头未达标，避免用差头浪费 Qwen 窗口）。

## 6. 文件/复现

- 场：`src/fast_field_p1.py`（新增 `cue_assoc_w`、`med_selective_w`，默认 0 保持 P1 行为）、`src/p3_field_sweep.py` → `results/p3_field_sweep.json`；`src/p3_features.py` → `data/p3_{train,dev,eval}.pkl`、`p3_feature_stats.json`、`logs/p3_features.log`。
- 头：`src/p2_head.py`（`augment_rel`，15/19 维实测用 19 维 7 z 列）、`src/train_p2_head.py`（`--device cuda --add-rel --train-file/--dev-file`）、`src/eval_p2_head.py`（`--device cuda --add-rel --field-preset p3 --eval-file`）；`checkpoints/p2_recall_head_p3{,_b,_c}_best.pt`（+ `_last`）；`logs/train_p2_head_p3*.log`、`results/train_p2_head_p3*.jsonl`/`_summary.json`、`results/p3{,_b,_c}_eval.json`、`logs/eval_p2_head_p3*.log`。
- **保留**：`checkpoints/p2_recall_head_seed0_selected.pt`（P2 ep4）= 当前最优召回头；`results/p2_eval.json`、`P2_DIRECT.md` 的 direct 结果仍基于它。
- 复现（GPU）：
```powershell
$py = D:\SurgeMind\.venv\Scripts\python.exe
# 场扫描（单线程）
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; & $py -X utf8 -u src\p3_field_sweep.py
# 特征（单线程+BelowNormal；~126s）
& $py -X utf8 -u src\p3_features.py
# 训练（GPU，threads=2；P3 12 维 / P3b 15 维 / P3c 19 维）
& $py -X utf8 -u src\train_p2_head.py --device cuda --threads 2 --train-file p3_train.pkl --dev-file p3_dev.pkl --epochs 12 --max-seconds 120 --tag p3c --add-rel --cov-weight 0.8 --cov-rel-weight 1.5 --mid-weight 0.10 --wrong-weight 0.7 --out checkpoints\p2_recall_head_p3c_best.pt
& $py -X utf8 -u src\eval_p2_head.py --ckpt checkpoints\p2_recall_head_p3c_best.pt --eval-file p3_eval.pkl --field-preset p3 --add-rel --device cuda --out results\p3c_eval.json
```
