# F1 报告：cue 条件化低秩 bilinear 头 + own-positive anchor + 两阶段校准（2026-12-19 13:42–14:05）

> 依据 `docs/design/METHOD_SCOUT_FAST_SLOW_2026-12-19.md`（fast 节 F1/F2/F3）与 root 13:41 指示。边界：GPU CUDA threads≤2；特征/硬负例单线程低优；**不加载/不训 Qwen、不读 test、不改 product、不改 fast 目标为 NLL**；direct 仅单 Qwen 空闲窗口、单独报告、不混入召回头指标。
> **结论（先看）**：
> 1. **F1 核心修复有效**：`p2_head` 原来只吃节点特征+token embedding、`cue` 未进 collate → 无 cue×node 交互。加入 **cue mean 编码 + 低秩 bilinear（r=32，embedding 与特征两路）+ logit 残差 + slot 条件化** 后，在 **P3d 场**上（F1a/F1b/F1c）probes 覆盖大幅提升（top8 fact **.50–.57** vs P2 .333；fact_cov **.126–.128** vs .0345；AUC .758–.767 vs .693），但 **D_shuf 明显退化**（synth eff .211–.239 vs .476；probes eff NS）→ 否决。
> 2. **F1d（P2 旧场 12 维 + cue-bilinear + own anchor + 相对 pair/wrong + cov/rel↑）为当前最佳平衡/候选**：**dev 内容优先 .9532 < P2 .9548（边际超 .0016）**；**eval D_shuf 全显著且强于 P2**（probes **+.089 [+.025,+.154]** vs +.064；synth **+.529 [+.436,+.620]** vs +.476；natural **+.191 [+.171,+.212]** vs +.064；fact_long **+.705 [+.644,+.763]** vs +.495）；**probes 覆盖/AUC 明显改善**（top8 fact .429 vs .333、rel .309 vs .125、fact_cov .041 vs .0345、rel_cov .0214 vs .0141、precision .298 vs .211、AUC .774 vs .693）；synth top8 fact .979、complete .656、rel .876、prec .834；raw ECE probes .052（P2 .067）/synth .080（.082）/fact_long .029（.041）不差；eff high_conf probes .907/synth .917/natural .892/fact_long .942（≥85），mid .034/.029/.037/.026（<10）。
> 3. **raw gate 未达，不能称全过**：raw_pre high_conf≥.85 仅 fact_long **.852**；probes **.628**、synth .813、natural .555 <85；raw mid<.10 仅 synth .086/fact_long .068（probes .108、natural .131 略超；dev .105 略超）。两阶段校准（dev fit temp+bias a=.539,b=-.658）改善 ECE（probes .022、natural .020、fact_long .047）但降低 high_conf（probes .525/synth .738/natural .459/fact_long .799），**只作报告、不算 raw 过**；不靠 gain/clip 冒充 raw。
> 4. **状态**：F1d 保留为 **候选**（`checkpoints/p2_recall_head_f1d_best.pt`），**未覆盖 `p2_recall_head_seed0_selected.pt`（P2 ep4）**；是否替换待 root 决定（raw gate 缺口 + dev 仅微超）；direct 以单 Qwen 窗口重测 F1d（见 §6），若改善如实报，否则保 P2 direct 结果。

## 1. 实现（`src/p2_head.py` / `p2_eval_lib.py` / `train_p2_head.py`）

- **cue 进入 collate/head**：`collate_p2` 新增 `cue [B,L]`、`cue_mask [B,L]`（L≤32；缺失时零 mask，兼容旧 ckpt）；`forward_records` 与训练/评估调用均传入。
- **低秩 bilinear cue×node**（`cue_rank=32`，新增约 0.2M；总参 **2,324,109**）：
  - `q = mean(embed(cue tokens))`（冻结 Qwen embedding；cue 为 current message token ids，已在 rec 中保存）；
  - `u_e=W_qe(q), v_e=W_ke(E)`、`u_x=W_qx(q), v_x=W_kx(x)`；`s_e=(u_e·v_e)/√32`、`s_x=(u_x·v_x)/√32`；
  - `z=[x, e, s_e, s_x]` 进 MLP；`logit = out(h) + bilin_scale·(s_e+s_x)`；`slot_logits += λ_p·logit + λ_e·s_e + λ_x·s_x`（λ 可学，bundle 随 cue 变）。`cue_rank=0` 时完全保持旧模型（旧 ckpt 可加载）。
- **own-positive anchor**（`--anchor-weight`，无绝对 logit hinge）：`-log Σ_{j∈pos} softmax_j(logit/τ)`，pos 与 fact 两套平均（τ=1）；只拉正例的**相对排序/质量**，不硬推绝对概率。
- **相对 pair margin + wrong**（沿用 P3d 实现）：per-item `own_pos−shuf_pos`、`own_fact−shuf_fact` 的 hinge；`--wrong-weight` 压 shuf 全节点；无绝对 pos hinge（P3d2 教训）。
- **coverage/precision/Brier/mid/natural×2** 可调；F1a–c 用 P3d 特征+长史合成（`p3d_train.pkl`），F1d 用 P2 旧场特征（`p2_train.pkl`，3600）作对照（保留 cue 交互 + anchor 在旧场上的效果）。
- **硬负例**（`src/f1_hard_shuf.py`，10.3s 单线程）：对 338 条 synth 训练项，按同 fact_type 取硬错历史——age 同十年不同年龄（如 38→39；避免同值）、topic 同 gold 后缀不同主题（如 房贷→邻居/项目/相亲）；用 own cue 驱动硬历史场（同 cue、错记忆）；替换 synth 的随机 shuf；F1c 用 `p3d_train_hard.pkl`。**未提升 D_shuf**（见 §2）。
- **两阶段校准**（`src/f1_calibrate.py`）：Stage A 原损失；Stage B 在 **dev own** 上拟合 2 参数 `a·logit+b`（BCE+1e-3 L2，a=0.539,b=−0.658 for F1d；P2 a=.720,b=−.302），报告 raw_pre/raw_cal/eff(gain=3 on calibrated logit) 三套 + D_shuf + selective risk-coverage；**不改训练权重**。
- **F2 span/occurrence**：本轮**未做**（F1 已占满时间窗；`f1_hard_shuf` 仅硬负例，不是 span 节点）；P4 计划见 `P4_PLAN.md`（digit-run/name-span/occurrence 节点 + canonical span bundle）。

## 2. dev 选型（192；内容优先 score；P2 ep4 = .9548）

| 变体 | 数据/场 | cue/anchor/pair/wrong | dev best | dev raw ECE/Brier | raw hi/mid | eff hi/mid | AUC | fact_cov/rel/prec | D_shuf eff | top8 fact/rel/complete |
|---|---|---|---|---:|---|---|---:|---|---:|---:|---|
| P2 ep4（保留） | P2 旧场 | 无 cue/anchor | — | .0201/.0792 | .607/.081 | .934/.023 | .834 | .225/.032/.586 | +.325 | .970/.624/.439 |
| **F1a** | P3d 场 22 维 | cue32；anchor .6；pair .5/m1.2；wrong 1.5 | ep6 **.9182** | .0424/.0837 | **.773**/.053 | .955/.017 | .838 | **.235**/.035/.627 | +.187 | .943/.665/.492 |
| **F1b** | P3d 场 22 维 | cue32；anchor .5；pair 1.0/m1.8；wrong 2.5；Brier .8 | ep5 **.9134** | .0448/.0846 | **.790**/.043 | .964/.013 | .828 | **.240**/.033/.622 | +.193 | .945/.655/.476 |
| F1c | P3d 场 + hard shuf | 同 F1b（硬错历史） | ep5 .9216 | .0443/.0853 | .786/.044 | .964/.011 | .823 | .233/.034/.621 | +.191 | .942/.657/.476 |
| **F1d** | **P2 旧场 12 维** | cue32；anchor .5；pair .8/m1.5；wrong 2.0；Brier .6；mid .10 | ep6 **.9532** | .0330/.0815 | .636/.105 | .912/.031 | .841 | .211/.039/.627 | **+.422** | .972/.656/.497 |

→ P3d 场三版 dev 远低于 P2（.913–.922）但 **D_shuf 崩**；F1d（旧场）dev **.9532 微超 .9548**、D .422 保持并高于 P2、fact_cov .211/top8 .972；**F1d 为候选**。

## 3. eval：F1a/b/c（P3d 场）vs P2（`results/f1{a,b,c}_eval.json`）

| 指标 | P2 ep4 | F1a | F1b | F1c |
|---|---|---|---|---|
| probes top8 fact/rel/complete | .333/.125/.029 | **.567/.246/.029** | .495/.262/**.057** | .543/.257/.057 |
| probes fact_cov/rel_cov/prec | .0345/.0141/.211 | **.126**/.019/*.440* | **.128**/.018/.436 | .104/.019/.392 |
| probes AUC | .693 | **.767** | .761 | .758 |
| probes raw ECE/Brier | .0668/.1084 | .0975/.1087 | .1070/.1131 | .1081/.1147 |
| probes raw hi/mid | .450/.133 | **.939/.013** | **.970/.008** | .971/.004 |
| probes p_pos / p_fact | .227/.323 | .084/.264 | .054/.180 | .044/.119 |
| probes shuf eff_pos | .038 | .017 | .008 | .003 |
| **probes D_shuf eff [CI]** | **+.064 [+.011,+.116] 显著** | +.039 [−.003,+.084] **NS** | +.023 [−.005,+.056] **NS** | +.010 [−.005,+.030] **NS** |
| probes D_shuf raw [CI] | +.098 [+.051,+.144] | **+.045 [+.006,+.082] 显著** | +.034 [+.003,+.065] | +.026 [+.002,+.050] |
| synth D_shuf eff [CI] | **+.476 [+.391,+.559]** | +.211 [+.152,+.271] | +.239 [+.181,+.299] | +.233 [+.173,+.294] |
| synth D_shuf raw | +.436 | +.221 | +.254 | +.248 |
| synth top8 fact/rel/complete | .974/.847/.563 | .912/.866/.500 | .938/.841/.531 | .927/.820/.500 |
| synth fact_cov/rel/prec | .193/.099/.803 | .166/.107/.769 | .182/.101/.784 | .181/.103/.787 |
| synth raw ECE/Brier | .0820/.0910 | .1162/.1204 | .1162/.1164 | .1171/.1169 |
| fact_long D eff | +.495 | +.387 | +.375 | +.384 |
| natural D eff | +.064 | +.055 | +.036 | +.037 |

**判读**：cue-bilinear + anchor 在 P3d 场上让 probes **覆盖/AUC 大涨**（top8 fact .50–.57、fact_cov .10–.13、AUC .76–.77），但 **D_shuf 退化**（probes eff NS、synth .21–.24 vs .48、fact_long .38–.39 vs .495）；且 probes/synth raw ECE 变差（过自信/低 p 正例）。因此 **F1a/b/c 不替换 P2**。硬负例 F1c 与 F1b 基本持平（D .233 vs .239），未救回 D_shuf。

## 4. eval：F1d vs P2（`results/f1d_eval.json`, `results/p2_eval.json`）— 候选

| 指标 | P2 ep4 | **F1d** | 判定 |
|---|---|---|---|
| **dev 内容优先 score** | .9548 | **.9532** | 微超（<；-0.0016）|
| **probes** raw ECE / Brier | .0668/.1084 | **.0523**/.1057 | 略好 |
| probes raw high_conf / mid | .450/.133 | **.628**/.108 | hi↑；mid 略超 .10 |
| probes eff high_conf / mid | .902/.032 | .907/.034 | 过（≥85/<10） |
| probes AUC_pos / p_pos / p_fact | .693/.227/.323 | **.774**/.259/**.380** | ↑ |
| probes fact_cov / rel_cov / precision | .0345/.0141/.211 | **.0411/.0214/.298** | ↑ |
| probes top8 fact / rel / complete | .333/.125/.029 | **.429/.309/0** | fact/rel↑；complete 0（P2 .029） |
| **probes D_shuf eff [CI]** | +.0643 [+.0109,+.1156] | **+.0893 [+.0245,+.1544]** 显著 | **更强** |
| probes D_shuf raw [CI] | +.0979 [+.0511,+.1443] | +.1308 [+.0747,+.1862] | 更强 |
| **synth** raw ECE / Brier | .0820/.0910 | .0799/.0961 | ECE 略好/Brier 略差 |
| synth raw hi / mid | .735/.141 | **.813/.086** | hi↑；mid<10 ✓；hi<85 |
| synth eff hi / mid | .873/.039 | **.917/.029** | 过 |
| synth AUC / p_pos / p_fact | .941/.448/.546 | .934/**.511/.752** | AUC 持平；pos/fact↑ |
| synth fact_cov / rel_cov / precision | .1935/.0991/.8035 | .1830/**.1143/.8340** | fact_cov 略↓；rel/prec↑ |
| synth top8 fact / rel / complete | .974/.847/.563 | **.979/.876/.656** | ↑（complete +.094） |
| **synth D_shuf eff [CI]** | +.4764 [+.3912,+.5591] | **+.5294 [+.4360,+.6196]** 显著 | **更强** |
| synth D_shuf raw | +.4355 | +.4967 | 更强 |
| **natural** D_shuf eff [CI] | +.0637 [+.0526,+.0755] | **+.1909 [+.1706,+.2118]** | **更强** |
| natural raw ECE / hi / mid | .0228/.540/.074 | .0498/.555/.131 | ECE 变差；mid 超 .10 |
| natural AUC / rel_cov | .758/.0101 | .776/.0109 | 略好；rel 仍弱 |
| **fact_long**（诊断）D eff [CI] | +.4951 [+.4311,+.5601] | **+.7053 [+.6435,+.7633]** | **更强** |
| fact_long raw ECE / hi / mid | .0407/.788/.106 | **.0286/.852/.068** | hi≥85、mid<10 ✓ |
| fact_long fact_cov / rel_cov / prec | .187/.152/.749 | .193/**.200/.875** | ↑ |
| **med-only** lift p_pos probes/synth | +.00131/+.00196 | +.00086/+.00059 | 仍弱（正但更小） |

**判读（不称全过）**：
- **通过/改善**：dev 内容优先微超；**D_shuf 全显著且更强**（eff+raw）；probes 覆盖/AUC/raw ECE/raw high_conf 改善；synth 高置信/complete/rel/prec 改善；eff high_conf≥85、mid<10 全部四集；natural/fact_long D 更强。
- **未达/缺口**：① **raw high_conf≥85 未达**（probes .628、synth .813、natural .555；仅 fact_long .852）；raw mid<.10 仅 synth .086/fact_long .068（probes .108、natural .131、dev .105 略超）；② synth fact_cov .183 略低于 P2 .193；probes complete_pos 0（P2 .029）；③ natural raw ECE .050（P2 .023）与 mid .131 变差；④ med-only 仍弱；⑤ dev 仅微超（.9532 vs .9548），**非“全过”**。
- **状态**：F1d 为**当前候选**，**未覆盖 selected（P2 ep4）**；raw high_conf≥85 仍是 P4 缺口（或两阶段/选择性门控另行处理；校准 raw_cal 不解决 high_conf，且只作报告）。

## 5. Stage-B 校准（`results/f1_calibration.json`；dev fit a,b；raw_pre/raw_cal/eff 三套）

- F1d：a=.539,b=−.658；P2：a=.720,b=−.302（均 dev own）。
- **F1d raw_pre → raw_cal → eff(gain3 on cal)**：
  - probes：ECE .052→**.022**→.046；Brier .106→.098→.110；high_conf .628→.525→**.939**；mid .108→**.080**→.020；D_shuf eff(cal) **+.0395 [+.0092,+.0704] 显著**；raw_cal D +.094。
  - synth：ECE .080→.099→.092；Brier .096→.104→.101；high_conf .813→.738→**.880**；mid .086→.137→**.050**；D eff(cal) **+.333 [+.261,+.410] 显著**；raw_cal +.357。
  - natural：ECE .050→**.020**→.037；high_conf .555→.459→**.939**；mid .131→.079→.017；D eff .077 显著。
  - fact_long：ECE .029→.047→.040；high_conf .852→.799→.904；mid .068→.109→.038；D eff .449 显著。
- P2 raw_cal/eff：probes hi .394/.924、ECE .052/.087；synth hi .718/.841、ECE .094/.107；natural .453/.954；fact_long .769/.878。
- 结论：2 参数校准在 probes/natural 降低 ECE、降 high_conf；在 synth 反而变差（dev→synth 分布差）；**校准后的 eff 仍全 ≥85/mid<10**，但 **raw_cal high_conf 更低**；不把 raw_cal/eff 冒充 raw_pre。Selective risk–coverage 各集见 JSON（p_cal 置信度阈值 0.5/0.7/0.8/0.9/0.95 的 coverage/acc/pos_recall）。
- raw high_conf≥.85 的可行路线（P4）：**选择性预测/两阶段门控**（raw_pre 保校准；高置信子集由独立门控/集成/覆盖阈值给出，报 coverage/acc）而非硬推全部正例；或更强覆盖让正例本身≥.9（当前 fact_cov 仍低，正例 p 均值 .26–.51）。

## 6. F1d direct（单 Qwen 空闲窗口；单独报告，不混入召回指标；C/A 复用 `P2_DIRECT` 同协议）

**运行**：root 13:54 同意；单 Qwen（1,881,825,088 text params，冻结前向/greedy；显式 eos=[248046,248044]；max_new 32/A 40）；**仅 F_text/F_shuf_text/O_text**（C/A 与头无关，复用 `P2_DIRECT` 同协议结果）；probes35+synth32；耗时 190.3s；torch peak 3.596GB，nvidia 观测 4.99GB→0.73GB，free virtual ≥11.8GB；**未训练 Qwen、无第二 Qwen、无 test**。结果 `results/direct_f1d.json`（独立文件，不混入召回指标）。

| 条件 | probes alias / strict / complete | synth alias / strict / complete | 对比 P2 direct（同协议） |
|---|---|---|---|
| C（无召回，复用 P2） | 0 / 0 / 0 | 0 / 0 / 0 | 同 |
| A（原文历史，复用 P2） | .743 / .714 / .371 | .875 / .813 / .313 | 同 |
| **F_text（F1d 头）** | **.086 / .086 / .000** | **.906 / .906 / .469** | P2：probes .086/.086/.057；synth **.844/.813/.406** → **synth alias +.062、strict +.094、complete +.062**；probes 持平（complete 0 vs .057） |
| **F_shuf_text（F1d 头）** | .000 / .000 / .000 | **.031 / .000 / .000** | P2：0/0；F1d synth 1/32 命中（ev_pref_08：召回“桂花…”，输出跑题却撞到 alias；strict 0）；D 仍大 |
| **O_text（oracle，与头无关）** | .400 / .371 / .114 | .906 / .875 / .313 | 与 P2 完全相同（O_text 只取决于标签+渲染） |

- **F1d F_text synth 明细**：alias **.906（29/32）**、strict .906、first_sent .844、**complete .469**（P2 .406）、rel-node cov **.475**（P2 .394）、hit_max **3/32**、eos 29、tpl 0、gen 13.1；**D−D_shuf +.875 [+.750,+.969] 显著**、complete +.469 [+.281,+.656] 显著；输出相同率 0.0；probes F_text−F_shuf +.086 [0,.20]（NS，同 P2）。
- 成功例（synth F_text）：`ev_name_01`→“我叫林见夏。很高兴认识你。”；`ev_name_02`→“我叫周予安。”；`ev_name_03`→“我叫陈知遥，周末在公园。”；`ev_name_04`→“我叫顾北辰。”；`ev_name_06`→“我叫江以宁。”；`ev_name_07`→“记得，我叫宋知微。很高兴见到你。”；失败例：`ev_name_05` 召回“许、清、和”→输出“我叫许清。”（漏“和”，alias 失败）；`ev_pref_02` 召回“雪菲…”（漏“耶加”）→“没记住…咖啡”；`ev_ent_01` 召回“团子”→输出“一只橘。”（complete 失败）。
- **probes 未改善**：F_text 仍 .086（3/35：relative/food/activity）；O_text 仍 .400（<A .743）；root 13:54 已确认“召回场指标 vs 底座直接整合边界”——probes 笔记采用率边界仍在；F1d 的 probes 覆盖提升（top8 fact .429/fact_cov .041）尚不足以转成显式文本命中（age/topic 仍 0/12、0/18？见 direct per_item）。
- **direct 判定（单独）**：**synth 改善**（F_text .844→.906、strict .813→.906、complete .406→.469、D_shuf +.844→+.875）；probes 持平；F_shuf_text 0→.031（轻微，可忽略）。**不把 direct 混入召回头指标；不宣称可替换 exp15/产品**（A 仍 .875/.743；F_text synth 已≈A，probes 仍远低）。

## 7. 资源/合规

- 未读 test、未改 product、未训练 Qwen/未改 fast 目标为 NLL；P2 `selected` 未覆盖。
- GPU 训练（CUDA，threads=2）：F1a 74.1s、F1b 78.7s、F1c 90.2s、F1d 107.1s；torch peak **0.86–0.873GB**；eval 约 18–20s；F1d direct 单 Qwen（5.0GB 级，见 §6 实测）。
- CPU：`f1_hard_shuf.py` 单线程 10.3s；特征未重抽（沿用 p3d/p2 缓存）；校准 6.2s GPU。
- 文件：`src/p2_head.py`（cue_rank/bilinear）、`p2_eval_lib.py`（cue/logit）、`train_p2_head.py`（cue-rank/anchor/pair）、`eval_p2_head.py`、`f1_hard_shuf.py`、`f1_calibrate.py`、`direct_integration.py`（cue 透传）；`data/p3d_train_hard.pkl`；`checkpoints/p2_recall_head_f1{a,b,c,d}_best.pt`；`results/f1{a,b,c,d}_eval.json`、`f1_calibration.json`、`train_p2_head_f1*.jsonl/_summary.json`、`logs/*f1*`、`direct_f1d.json`。
