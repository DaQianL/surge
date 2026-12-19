# P2 fast 召回头 MLP — REPORT（2026-12-19）

> 依据 `TRAINING_OBJECTIVES_FAST_SLOW.yaml`（P2 `fast_recall_head`）、`TRAINING_FRAMEWORK_FAST_SLOW_2026-12-18.md` §2、`ARCHITECTURE_ROLES.md`、`P1_COUPLING.md`/`P1_MECHANISMS.md`。
> **边界**：CPU-only（16 线程训练；**未加载 Qwen、未跑 Qwen forward、无 reply NLL、无生成、无 direct**）；`tok_emb.npz`（Qwen 输入 embedding 子表）仅作冻结输入特征；`exp31`/product 未改；fact_long 仅诊断；test 封存；GPU 未占用（slow 侧 Qwen 独占）。
> **一句话**：2.11M 召回头（场特征 + 冻结 embedding→raw_p/effective_gate/8 槽包）在 3600 items、4 epochs/415s 内学会**校准的召回概率**（raw ECE .023–.082、Brier .052–.108；reliability 单调）并**修复了 P1 占位头的 D≈D_shuf**（synth D−D_shuf eff_pos **+0.476** [0.391,0.559]，fact_long +0.495，probes +0.064，natural +0.064，配对 bootstrap 全显著；错历史正例 raw high-conf=0）；**effective gate** 达到 high-conf≥85%/mid<10% 目标（.873–.943 / .018–.039）；**raw 概率**的 high-conf/mid 目标未达（raw high-conf .45–.79、mid .074–.141；epoch1 曾 raw high-conf .65–.84/mid .02–.04 但 D−D_shuf 弱），**raw 校准好但 raw 两极化不足**，如实列为 P3 首要项。幅度→召回（Spearman a→y .008/.021/.078/.059）与关联→召回（match→y .117/.011/−.015/.016）仍然弱/不稳（场 a/s 在节点间方差过小：a std .085），包覆盖 probes 弱（fact_cov .034、precision .21；synth fact_cov .193/precision .803/top8 fact .974/rel .847）、冥想无输入抬升未达（+0.0013/+0.0020 raw p，AUC 持平）。**不靠 gain 冒充 raw：raw 与 effective 两套全报；不宣称已可替换 exp15/接入产品。**

## 1. 模型与训练

| 项 | 值 |
|---|---|
| 可训练参数 | **2,114,410**（`P2RecallHead`：冻结 Qwen embedding 2048→512→256 投影 1.18M；场特征 12 维 + 256 = 268→1024→512→256→1 约 0.93M；K=8 包槽 8×268 + λ_p） |
| 输入（每节点） | `[a, s, match, assoc, attn, recency, age, role, count_log, med_gain, first_pos, match_logit]`（`match_logit` 初版与 match 同列占位）+ 冻结 Qwen token embedding |
| 输出 | `raw_p=σ(logit)`（校准报告）；`effective_gate=σ(gain·logit)`（gain=3.0，软锐化不 clip）；K=8 槽 `α_b=softmax(slot(z)+λ_p·logit)`（无硬 top-k）；`bm=mean_k α_b`；`bundle=Σα_b·E`（供后续 direct） |
| 训练数据 | 3600 items = stage_a 1800 + stage_b 1000 + natural 800（own+shuf；P1 去泄漏后 pair/current 对 probes/synth/natural/fact_long 全 0）；节点 287,699；正例率 9.84%；dev 192；eval probes35/synth32/natural96/fact_long64 |
| 损失 | 加权 BCE（fact 2×/rel 1×）+ 0.5 Brier + 0.3 包覆盖（fact 2×/rel 1×）+ 0.1 (1−precision) + 0.6 错历史（同 cue、错历史场，raw_p→0，错历史正例 2×）+ 0.08 软中段正则 `4p(1−p)`；**无 NLL/Qwen** |
| 优化 | AdamW lr 1e-3、wd 0.01、warmup 40、cosine、grad clip 1.0、batch 32、CPU 16 线程；**4 epochs / 452 steps / 14,464 行 / 415s**（时间盒 390s 在 epoch 4 后触发；慢于预算因 CPU 共享；未上 GPU） |
| 选择 | dev score = Brier_raw + 0.5(1−fact_cov)+0.2(1−precision)+0.3(1−AUC)+0.35·mid_raw+0.25·max(0,.85−hi_raw)+0.25·max(0,.85−hi_eff)。公式选了 epoch1（raw high-conf 更高）；**按主验收 D≫D_shuf + 校准/AUC 人工改选 epoch4（`p2_recall_head_seed0_selected.pt` = `_last.pt`）**；两版都评估（`results/p2_eval.json`=epoch4、`p2_eval_epoch1.json`=epoch1） |

**dev 逐 epoch（`results/train_p2_head_seed0.jsonl`）**
| epoch | raw ECE | raw Brier | raw high_conf | raw mid | eff high_conf | eff mid | AUC | p_pos | p_fact | p_neg | fact_cov | rel_cov | precision | D−D_shuf eff_pos | top8 fact/rel/complete_pos |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---|
| 1 | .0479 | .0895 | **.750** | **.026** | .980 | .003 | .808 | .151 | .259 | .053 | .216 | .027 | .538 | +.0167（弱） | .981/.594/.392 |
| 2 | .0222 | .0822 | .617 | .057 | .953 | .018 | .821 | .234 | .451 | .074 | .231 | .028 | .570 | +.162 | .965/.616/.418 |
| 3 | .0205 | .0796 | .602 | .089 | .927 | .024 | .834 | .291 | .555 | .086 | .227 | .031 | .583 | +.314 | .973/.625/.439 |
| 4 | **.0201** | **.0792** | .607 | .081 | .934 | .023 | **.834** | .289 | .551 | .083 | .225 | .032 | .586 | **+.325** | .970/.624/.439 |

→ 随训练：校准（ECE .048→.020）与 D−D_shuf（+.017→+.325）持续改善；raw high_conf 下降（p_pos 从 .15 升到 .29、更多正例落入中段）——**校准/排序与 raw 两极化存在权衡**，epoch4 为 D≫D_shuf/校准优的解，raw 两极化留 P3（见 §4）。

### 1.1 选型复评（root 12:50 要求：ep1 vs ep3 vs ep4 vs last；按内容优先重选）

**为什么旧 `done best` 是 epoch1**：旧 dev score 公式**没有包含 D−D_shuf**，且对 raw high_conf 罚得重（0.25×缺口，而 mid 0.35、brier 0.5、fact_cov 0.5）——epoch1 raw high_conf .750 / mid .026 高于 epoch4 的 .607 / .081，所以旧分数 ep1 .6654 < ep4 .6883 选了 ep1；**不是保存 bug**（`_best.pt`=ep1 正确落盘于 12:39:29；`_last.pt` 每 epoch 覆盖，最终为 ep4；ep3 未单独存盘，仅训练日志有 dev 指标）。**这是 score 设计错误，已修正**。

**内容优先 score（已写入 `train_p2_head.py` 供以后；重选用 `src/select_p2_head.py`）**：
`score = Brier_raw + 0.5(1−fact_cov) + 0.3(1−rel_cov) + 0.2(1−precision) + 0.35(1−AUC_pos) + 0.25·mid_raw + 0.15·max(0,.85−hi_raw) + 0.10·max(0,.85−hi_eff) + 0.50·max(0,.20−D_shuf_eff_pos)`（越低越好；含 D_shuf、rel 覆盖、AUC、校准、precision、raw/eff 两极化）。

| 候选 | epoch | old score | **content-first score** | raw ECE/Brier | raw high_conf/mid | eff high_conf/mid | AUC | p_pos/p_fact/p_neg | fact_cov/rel_cov/prec | top8 fact/rel/complete_pos | D−D_shuf eff_pos [95%CI] | 判定 |
|---|---:|---:|---:|---|---|---|---|---|---|---|---|---|
| `_best.pt` | 1 | .6654 | **1.0459** | .0479/.0895 | .750/.026 | .980/.003 | .808 | .151/.259/.053 | .216/.027/.538 | .981/.594/.392 | +.0167 [+.008,+.026] | 旧分数选它；D_shuf 弱、Brier 差 |
| epoch3（仅日志） | 3 | .6923 | （估≈.957*） | .0205/.0796 | .602/.089 | .927/.024 | .834 | .291/.555/.086 | .227/.031/.583 | .973/.625/.439 | +.314 [+.289,+.363] | 与 ep4 接近；**未单独存盘**（被 last 覆盖） |
| `_last.pt`=`_selected.pt` | 4 | .6883 | **.9548** | **.0201/.0792** | .607/.081 | .934/.023 | **.834** | .289/.551/.083 | .225/.032/.586 | .970/.624/.439 | **+.325 [+.289,+.363]** | **选中**（D_shuf/eff high_conf/Brier 略优；完整簇同） |

*epoch3 内容分数按同公式从日志指标估算；无 ckpt 可复算，仅作排序参考。* → **重选 `epoch4_last` 为 final（`checkpoints/p2_recall_head_seed0_selected.pt` = `_last.pt`）**；`_best.pt` 保留为旧分数/对照。`results/p2_selection.json`、`logs/p2_selection.log`。选型理由：主验收 D≫D_shuf（+.325 vs +.017）、AUC/TASK 校准（Brier .079 vs .089、ECE .020 vs .048）与 eff 两极化均优于 ep1；ep3/4 差距小（D .314 vs .325、eff_hi .927 vs .934、fact_cov .227 vs .225），ep4 略优。

### 1.2 raw 门两极化：温度/增益诊断（不重训；dev 192，`results/p2_selection.json`）

对 selected ep4 的 dev raw logit 做 post-hoc 温度 `σ(T·logit)`（T=1 即 raw；T=3 等价于当前 effective gain=3）：

| T | raw ECE | raw Brier | high-conf | mid | 熵 |
|---:|---:|---:|---:|---:|---:|
| 0.75 | .0342 | .0810 | .502 | .127 | .423 |
| **1.0（raw）** | **.0201** | **.0792** | **.607** | **.081** | .344 |
| 1.25 | .0300 | .0797 | .714 | .060 | .281 |
| 1.5 | .0403 | .0810 | .795 | .049 | .232 |
| **2.0** | **.0579** | **.0840** | **.879** | **.035** | .162 |
| 3.0（=gain3 eff） | .0752 | .0881 | **.934** | **.023** | .090 |
| 4.0 | .0825 | .0904 | .953 | .017 | .059 |

→ **raw（T=1）校准最好（ECE .020/Brier .079）但 high-conf 仅 .607、mid .081**；把 T 提到 2.0 可让 dev raw 概率达到 high-conf .879/mid .035（ECE 升到 .058、Brier .084），T=3 即当前 eff（.934/.023，ECE .075）。**结论：raw 两极化未达因为校准与锐化是同一 logit 上的权衡；不把 T>1 后的概率冒充 raw**。

**gain=2 的 eval 敏感性**（只改 ckpt 的 `args.gate_gain=2.0`、权重不变；`results/p2_eval_gain2.json`、`checkpoints/p2_recall_head_seed0_gain2.pt`）：eff high-conf/mid = probes **.788/.047**、synth **.821/.074**、natural **.880/.029**、fact_long **.866/.056**；eff ECE/Brier 为 .079/.112、.088/.097、.075/.098、.052/.058。→ **gain=2 在 dev 看着达标，但 eval probes/synth 的 eff high-conf 未到 85%**；gain=3（本报告主表）eval 全 ≥85% / mid<10%，代价是 eff ECE .089–.100（>raw .023–.082）、high-conf 主要是 low_zero。**所以有效门达标依赖 gain=3 的软锐化；raw 两极化未达，P3 必须从训练目标（中段抑制/对比 margin/负例）而非事后温度解决；不宣称 raw 达标。**

## 2. 评估（`src/eval_p2_head.py` → `results/p2_eval.json`；epoch4 selected；CPU 20s；无 Qwen）

### 2.1 校准 / 两极化 / 排序（own 全节点）

| 集 | n nodes | raw ECE | raw Brier | raw high-conf | raw mid | raw 熵 | eff ECE | eff Brier | eff high-conf | eff mid | eff 熵 | AUC_pos | AUC_fact | AUC_rel |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| probes35 | 3,415 | .0668 | .1084 | .450 | **.133** | .461 | .0998 | .1164 | **.902** | **.032** | .143 | .693 | .814 | .659 |
| synth32 | 907 | .0820 | .0910 | .735 | **.141** | .248 | .0888 | .1020 | **.873** | **.039** | .124 | **.941** | .925 | .869 |
| natural96 | 5,734 | **.0228** | .0908 | .540 | .074 | .394 | .0934 | .1031 | **.943** | **.018** | .090 | .758 | — | .758 |
| fact_long（仅诊断） | 2,097 | .0407 | .0525 | .788 | .106 | .204 | .0621 | .0626 | **.906** | **.037** | .096 | .972 | .929 | .946 |

- **校准**：raw ECE .023–.082、Brier .052–.108；reliability 单调（synth：p 0–.1 实际 .048 → .2–.3 .515 → .6–.7 .919 → .8–.9 **1.00**；fact_long .009→.484→.862→.944；probes .053→.189→.252→.358→.476；natural .041→.21→.30→.325 后高 bin 样本少噪声）。raw 概率是可用的校准概率。
- **两极化**：**effective** 达到目标（high-conf .873–.943 ≥85%；mid .018–.039 <10%），但 **raw 未达**（high-conf .45–.79 <85%；mid .074–.141；probes/synth/fact_long mid >10%）。raw mid 与 epoch1 对比：epoch1 raw high_conf .647/.802、mid .032/.040（更好两极化）但 raw ECE 更差（.044/.156）、Brier 更差、D−D_shuf 弱；epoch4 校准好、D≫D_shuf 强但 raw 中段偏多。→ **不能用 gain 把 raw mid 变没；raw 校准达标 ≠ raw 两极化达标**；P3 需调 mid_reg/Brier 权衡或加中段抑制/对比 margin（见 §4）。
- **effective 的代价**：eff ECE/Brier 比 raw 略差（.089–.100 / .102–.116），且把多数低 raw 压到 0：eff high_conf 中 `high_one` probes .003 / synth .052 / natural .002 / fact_long .037，即 high-conf 主要是 **low_zero**；own eff_pos_fact 显著高于 eff_neg（synth .619 vs .026；probes .202 vs .037；fact_long .487 vs .018）→ 锐化后仍保留排序（AUC_eff 同 raw 排序）。报告两套，不混。

### 2.2 幅度分箱→召回率 / 关联分箱→召回率 / 排序相关

| 集 | Spearman(a,y) | Spearman(match,y) | Spearman(raw_p,y) | 幅度 8 分位→实际正例率（低→高） | match 8 分位→实际正例率（低→高） |
|---|---:|---:|---:|---|---|
| probes | **.008** | .117 | .126 | .127/.150/.127/.124/.162/.129/.108/.066（无单调） | .056/.070/.094/.099/.127/**.178**/**.218**/.150（上升后顶箱回落） |
| synth | **−.021** | .011 | **.402** | .193/.195/**.274/.283/.263**/.186/.097/.175（中高→低，顶箱低） | .184/.186/.221/**.354**/.263/.204/.089/.167（中段峰） |
| natural | .078 | −.015 | .184 | .068/.106/.112/.109/.111/.121/**.130**/.106（弱升） | .056/.114/.158/**.172**/.141/.080/.069/.073（倒 U） |
| fact_long（诊断） | .059 | .016 | .351 | .095/.103/.092/.145/.145/.122/**.187/.198**（弱升） | .126/.042/.115/**.244**/.157/.073/.137/.194（非单调） |

- **幅度→召回**：仅在 natural/fact_long 有弱正向；probes/synth 无（Spearman≈0）。原因：P1 场在节点间 **a 方差极小**（train X: a mean .988, std .085；s std .149；med_gain std .045），cue 驱动后几乎所有节点 a≈1.0——场机制上“高幅/低幅”差异被全局耦合压平；MLP 主要靠 **embedding + match/assoc 组合**做校准（raw_p→y Spearman .13–.40，reliability 单调），而非靠 a 分箱。**这是 P2 关键负结果，P3 应先调场（降低全局耦合/冥想基线、提高 a/s 节点间离散度）再验 a→recall 单调。**
- **关联→召回**：probes 低→次高 bin 单调上升（.056→.218，顶箱 .150 回落）；natural 倒 U（.056→.172→.073）；synth 中段峰后降；fact_long 非单调。部分信号但不稳；`match_logit` 占位列同 match；P3 用原始 logit/多跳 assoc 改善。
- 幅度/关联分箱的 `mean_p` 见 `p2_eval.json`（与 actual 同向者多，但顶箱受样本少影响）。

### 2.3 召回包覆盖 / precision / top-k / 完整簇（bm 软包，K=8）

| 集 | fact_cov | rel_cov | pos_cov | precision | neg_mass | top8 fact 召回 | top8 rel 召回 | top8 complete_fact | top8 complete_pos | top1 pos | top1 fact |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| probes | **.0345** | **.0141** | .0174 | **.211** | .789 | .333 | .125 | .257 | **.029** | .40 | .143 |
| synth | .1935 | .0991 | .1360 | **.803** | .197 | **.974** | **.847** | .938 | .563 | .969 | .594 |
| natural | — | .0101 | .0101 | .205 | .795 | — | .130 | — | .000 | .302 | — |
| fact_long（诊断） | .1871 | .1524 | .1682 | .749 | .251 | .966 | .996 | .906 | .891 | .844 | .453 |

- synth/fact_long 包很好（precision .75–.80；top8 fact/rel 召回 .85–1.0；complete_pos .56/.89）；**probes/natural 包弱**（fact_cov .035/—、rel_cov .014/.010、precision .21、top8 fact .33、complete_pos .03/0；top1_pos .40/.30）。原因：probes 节点多（mean 91.7，fact 常为 1–3 个分散子词）、fact/rel 正例占比低（13%/11%），覆盖损失权重 0.3 被 BCE 主导，bm 质量分散到 embedding 相似的高频节点；rel 覆盖普遍偏低（.01–.15）。**包覆盖部分达成（synth/fact_long），probes/natural 未达** → P3 提高 cov 权重/加包熵-精度权衡、槽数/温度、或对 probes 类自然问法做难例加权。

### 2.4 D vs D_shuf（同 cue、错历史场；配对 bootstrap 5000；逐题 eff_pos/raw_pos/high_conf_pos/precision）

| 集 | own eff_pos | shuf eff_pos | **D−D_shuf eff_pos [95%CI]** | own raw_pos | shuf raw_pos | **raw_pos diff [CI]** | high_conf_pos diff [CI] | shuf raw high-conf pos | shuf eff high-conf pos |
|---|---:|---:|---|---:|---:|---|---:|---:|---:|
| probes | .0993 | .0378 | **+.0643 [+.011, +.116] 显著** | .227 | .135 | +.0979 [+.051, +.144] 显著 | +.0117 [+.001,+.027] 显著 | **0.0** | **0.0** |
| synth | .4805 | .0207 | **+.4764 [+.391, +.559] 显著** | .448 | .024 | +.4355 [+.374, +.493] 显著 | +.2363 [+.156,+.320] 显著 | **0.0** | **.016** |
| natural | .0692 | .0043 | **+.0637 [+.053, +.075] 显著** | .206 | .065 | +.1368 [+.125, +.150] 显著 | +.0055 [+.001,+.012] 显著 | **0.0** | **.0005** |
| fact_long（诊断） | .4997 | .0093 | **+.4951 [+.431, +.560] 显著** | .488 | .033 | +.4591 [+.419, +.498] 显著 | +.2331 [+.164,+.306] 显著 | **0.0** | **.007** |

- **D≫D_shuf 达成（修复 P1 占位头 ≈无差）**：同 cue 换错历史后，正例 raw/eff 概率显著下降（synth/fact_long 降 ~0.45–0.50 eff；probes/natural +.064 也显著）；错历史正例 **raw high-conf 均为 0**；synth 包 precision 也显著提升（+.162 [+.078,+.245]）；probes/natural precision 差 NS（+.019/−.012）→ 错历史主要压低概率，包重排弱。
- 「输出相同率」：P2 为召回头、无生成；own vs shuf 的 **top-8 包集合不可按索引跨场比较**；生成输出相同率留 direct 阶段（P2 后另排）。当前以 eff/raw 概率差 + high-conf + 包 precision 作 D_shuf 证据。
- epoch1 对照：probes D diff +.007 [−.012,+.025] NS；synth +.028 [+.008,+.057] 弱；fact_long +.005 NS → **epoch1 尚未修复 D≈D_shuf，epoch4 才修复**；故选择 epoch4。

### 2.5 冥想无输入抬升（history encode 后 10 tick idle，无 cue；med vs quiet；`p_raw_pos`/AUC/fact_cov）

| 集 | med p_raw_pos | quiet p_raw_pos | lift p_raw_pos | med AUC | quiet AUC | lift AUC | lift fact_cov |
|---|---:|---:|---:|---:|---:|---:|---:|
| probes | .00848 | .00717 | **+.00131** | .6187 | .6192 | **−.0005** | +.0002 |
| synth | .01011 | .00815 | **+.00196** | .9212 | .9217 | **−.0005** | +.0011 |

- **未达**：冥想 tick 让正例 raw p 只 +0.0013/+0.0020，AUC 不变；无 cue 时 `match/assoc/attn=0`，MLP 对正例只给很低概率；`med_gain` 特征的区分度弱（场 a 在 idle 后普遍衰减到 ~0.4–1.0，正例不突出）。→ P3 需让冥想确实抬升相关 token（P1 仅弱：med_I=.6 t60 a +.08）并把该信号接入召回头；P2 只完成有 cue 时的召回校准。

## 3. 与 P1/旧目标对照（诚实）

| 目标 | P1 占位头 | **P2 召回头（epoch4）** | 判定 |
|---|---|---|---|
| raw 校准（ECE/Brier） | ECE .29–.35 / Brier .27–.35 | ECE **.023–.082** / Brier **.052–.108** | ✅ 明显改善 |
| raw 高置信≥85% | .39–.52 | .45–.79（epoch1 .65–.84） | ❌ 未达（P3） |
| raw 中段<10% | .20–.26 | .074–.141（epoch1 .02–.04） | ❌ 部分未达（P3） |
| effective 高置信≥85%/中段<10% | .77–.83 / .06–.10 | **.873–.943 / .018–.039** | ✅（但靠软锐化；不冒充 raw） |
| D≫D_shuf | ≈无差 | **eff_pos +.064 / +.476 / +.064 / +.495（全显著）**；错历史 raw high-conf=0 | ✅ 修复（P1 缺口） |
| 幅度→召回 | 无单调 | Spearman .008/−.021/.078/.059 | ⚠️ 弱/无（场 a 方差小）→ P3 |
| 关联→召回 | probes 有信号 | Spearman .117/.011/−.015/.016；probes 分箱 .056→.218 | ⚠️ 部分 |
| 包/完整簇 | 弱 | synth/fact_long 好（top8 fact .97/.97、rel .85/.996、complete_pos .56/.89、prec .80/.75）；probes/natural 弱（top8 fact .33/—、complete_pos .03/0、prec .21/.21） | ⚠️ 部分 |
| 冥想无输入抬升 | +.015 幅度（弱） | p_pos lift +.0013/+.0020、AUC 不变 | ❌ 未达（P3） |
| 无 Qwen/NLL/硬阈值 | ✅ | ✅（无 Qwen、无 NLL；概率无 clip/硬切；gain 软锐化） | ✅ |

**旧 exp15/26 对照**：P2 不涉及生成/direct/NLL，无法与 exp15 probes 2/35、synth .156 或 exp26 NLL 直接比；下游 direct 生成等 slow 单 Qwen 窗口释放后另排（需测：fast 召回包/显式 token 上下文喂冻结 Qwen，eos=[248046,248044]，probes/synth 的 alias/strict/完整簇；oracle/C/A 对照）。**因此本报告不能声称“已超过 exp15”或“可替换 fast”。**

## 4. 已知缺口 / PENDING / 负结果（不静默）

1. **raw 两极化未达**：raw high-conf .45–.79、mid .074–.141；epoch1 raw 两极化更好但 D−D_shuf/校准更差；mid_reg 0.08 与 Brier 0.5 的权衡未调好。P3：调 mid_reg/负例 margin/对比损失/温度；**不能直接 clip/cut/靠 gain**；报 raw/eff 两套。
2. **幅度→召回弱**：a 在节点间 std 仅 .085（场全局耦合/冥想使 a≈1）；P3 先调场（降低全局 coupling/med 基线、增加 query 条件差异、调 slow_mod gain_a）使 a 分箱有梯度，再训 head。
3. **关联→召回部分**：match 方差小（std .041）；顶箱回落；`match_logit` 为占位列；P3 抽真实 logit / 多跳 assoc / 候选集。
4. **包覆盖 probes/natural 弱（原因分析）**：fact_cov .034/—、rel_cov .014/.010、precision .211/.205、top8 complete_pos .029/0；synth/fact_long 则 fact_cov .19/.19、prec .80/.75、top8 fact .97/.97、rel .85/.996、complete_pos .56/.89。**为什么 probes/natural 低**：① 节点多（probes mean 91.7 / natural 178 vs synth 23.9）而正例少（pos 13%/11% vs synth 25%），fact 常是 1–3 个分散子词，`bm=mean_k α_b`（K=8/节点 M）单节点质量天然小；② 损失中 BCE 主导，覆盖权重仅 0.3、precision 0.1，训练 4 epochs 优先拟合校准/错历史，包质量未充分优化；③ `rel` 标签是 ±6 窗口/gold 重合的宽弱标签（含通用上下文词），边界噪声大，rel_cov 在四集都低（.010–.152）；④ probes 的自然 topic（18/35，gold “你最近在受 X 困扰”）需要从长 user 文里抽主题词，短史/合成训练覆盖不足（训练池 topic 少）；⑤ 软包无硬 top-k，embedding 相似的高频词分走质量；top8 fact .97 只说明 fact 子词能被包住，**不能掩盖 rel/complete 低**。P3：提高 cov 权重/槽温度与熵-精度权衡、反 hub/节点先验、难例（topic/probes 类）加权、更多自然长史曝光、`bundle_tau` 实际接入 slot softmax（当前仅配置）。注意：probes/natural 为未参与训练评估；fact_long 仅诊断。
5. **冥想无输入抬升未达**：p lift +0.001–0.002、AUC 持平；需场侧冥想更强/更 selective + head 特征（P3）。
6. **D_shuf 只做特征级/评估**：训练错历史是错历史场特征 + 本 cue 的关联重算（非完整重跑场）；评估 shuf 为字段重抽（p2_features 用错历史场 + own cue drive，实际跑了场），与训练 shuf 一致；未做「own 场 + 错 cue」对照（可补）；生成输出相同率未测（无生成）。
7. **单 seed、4 epochs、CPU 时间盒**：未多 seed；epoch4 为时间盒末；训练 415s 超 390s 预算（CPU 共享），无 GPU；未做超参搜索；dev 仅 192；eval 小（probes35/synth32）；fact_long 仅诊断（row-level 0 重叠但模板/词重叠）。
8. **环境/资源**：未占 GPU（slow 侧 Qwen 6.8GB 独享）；free virtual 全程 ≥6.8GB（最低 6.8GB，未破 7GB 红线）；内存峰值约 1.2GB（训练）+ 特征抽取 1.0GB；未启动第二 Qwen。
9. 未做：no-attention/force_drop/clean filler、spacing/savings 等 P1 遗留仍 PENDING（见 P1_MECHANISMS §4）；P2 不改变这些结论。
10. 未做：direct/generation、integrator 评估；P2 只交 fast 自身指标与 ckpt；产品默认仍 exp15/旧场。

## 5. 交付

| 交付 | 路径 |
|---|---|
| **选中 ckpt（epoch4）** | `checkpoints/p2_recall_head_seed0_selected.pt`（= `_last.pt`；2,114,410 参数；SHA256 见 MANIFEST） |
| best-by-score（epoch1） | `checkpoints/p2_recall_head_seed0_best.pt`（对照） |
| 特征/数据 | `data/p2_{train,dev,eval}.pkl`、`p2_feature_stats.json`（train 3600/dev192/eval419） |
| 训练日志/曲线 | `logs/train_p2_head_seed0.log`、`logs/train_p2_head_seed0_stdout.log`、`results/train_p2_head_seed0.jsonl`、`..._summary.json` |
| 评估 | `results/p2_eval.json`（epoch4）、`results/p2_eval_epoch1.json`（epoch1）、`logs/eval_p2_head_selected.log` |
| 代码 | `src/p2_head.py`、`p2_features.py`、`p2_eval_lib.py`、`train_p2_head.py`、`eval_p2_head.py` |
| 文档 | `P2_PLAN.md`、`P2_REPORT.md`、`P1_MECHANISMS.md`、`P1_COUPLING.md`、`STATUS.md`、`README.md`、`MANIFEST.json` |

**下一步建议（P3，等 root 验收）**：① 先调场：降全局 coupling/冥想基线、增大节点间 a/s/assoc 离散度（目标 a std ≳0.3），使 amplitude/association 分箱有梯度；② head：提 cov 权重/槽温度/熵正则 + 中段抑制（raw high-conf≥85%、mid<10%）与 D_shuf/校准平衡，多 seed；③ 冥想无输入：场 med 对相关节点选择性抬升 + head 输入；④ 仍不训 Qwen；direct 生成等慢侧 Qwen 窗口释放后单进程另排（fast 包/显式上下文 + oracle/C/A，eos=[248046,248044]）。

## 6. P2 direct 整合（后补；详见 `P2_DIRECT.md`；冻结 Qwen 前向/greedy，不训练 Qwen）

**结果不混入本报告召回头指标**；直接整合边界摘要（probes35/synth32；显式 eos=[248046,248044]；max_new 32/A 40；单 Qwen 峰值 torch 3.67GB / nvidia 5.4GB）：

| 条件 | probes alias raw / strict / complete | synth alias raw / strict / complete | 关键 |
|---|---|---|---|
| C（无召回） | 0 / 0 / 0 | 0 / 0 / 0 | 基线 |
| A（原文历史） | **.743** / .714 / .371 | **.875** / .813 / .313 | 复现 exp15 A（.743/.875） |
| **F_text（own 召回 token 显式）** | **.086** / .086 / .057 | **.844** / .813 / **.406** | **synth D−D_shuf +.844 [.719,.969] 显著**、complete +.406 显著、输出相同率 .031、模板率 0、hitmax 2/32；probes 仅 3/35（relative/food/activity），age 0/12、topic 0/18 |
| F_soft（own 包软前缀） | 0 / 0 / 0 | .125 / .094 / .031 | 远弱于显式文本；synth D−D_shuf +.125 [.031,.25] 显著 |
| F_shuf_text / F_shuf_soft | 0 / 0 / 0 | 0 / 0 / 0 | 错历史包不产生对 gold 的命中 |
| O_text（oracle 正例 token） | **.400** / .371 / .114 | **.906** / .875 / .313 | evals：probes 即便 oracle 文本也仅 .40（age 2/12、topic 8/18；A .743）→ 底座采用率边界 + 召回覆盖不足叠加 |
| O_soft（oracle 正例 embedding） | .286 / .257 / .171 | .844 / .750 / .344 | 软前缀仅 oracle 级可用；integrator 候选 |

**重要修正**：显式文本旧渲染逐 token 用“、”连接，把数字/姓名拆开（`33岁`→`3、岁`、`江慕陈`→`江、慕、陈`）；已改 **runs+digit-multiplicity v2**（连续 first_pos 合并；数字按 node count 重复；`3`×2+`岁`→`33岁`）；**probes 旧 F_text=0 / O_text=.171 是格式伪影**，修正后 F_text .086、O_text .400；synth F_text .75→.844、O_text .844→.906；C/A/soft 不受影响。旧版留档 `direct_integration_pre_textfix.json`，修正 merge 见 `direct_integration.json`。

**边界结论**：① synth 上显式召回文本可被冻结底座直接利用（F_text .844 ≈ A .875、D_shuf 显著、内容特异），说明召回头包有真实可整合信号；② probes 上 F_text .086 主要因召回头覆盖不足（fact_cov .035、top8 fact .333；age 0/12、topic 0/18），O_text 仅 .40 说明即使 oracle 文本底座采用也不完整；③ 软前缀显著弱于显式文本（F_soft synth .125/probes 0；仅 O_soft synth .844），integrator 只对 soft prefix/表示对齐有需求；④ natural/fact_long 未 direct；不宣称可替换 exp15/产品。

## 7. F1d 召回头（当前最优候选；P2 ep4 = fallback）与 F1d direct（2026-12-19 13:57，lead promote）

- **F1d**（`checkpoints/p2_recall_head_f1d_best.pt`；P2 旧场 12 维 + **cue mean→低秩 bilinear r=32** + **own-positive listwise anchor** + 相对 pair margin/wrong + cov/rel↑ + Brier/mid；dev best ep6）：**dev 内容优先 .9532 < P2 ep4 .9548（边际）**；eval **D_shuf eff 全显著更强**（probes **+.089 [+.025,+.154]** vs +.064；synth **+.529 [+.436,+.620]** vs +.476；natural **+.191 [+.171,+.212]** vs +.064；fact_long **+.705 [+.644,+.763]** vs +.495）；probes **top8 fact .429**（P2 .333）、rel .309（.125）、fact_cov .041（.0345）、rel_cov .0214（.0141）、precision .298（.211）、**AUC .774**（.693）、raw ECE .052（.067）、raw hi .628（.450）/mid .108（.133）；synth top8 .979/.876/**.656**、prec .834、rel .114、raw hi .813/mid .086、ECE .080；fact_long raw hi .852/mid .068/ECE .029、D .705；natural D .191、AUC .776，但 raw ECE .050（.023）/mid .131 变差。**缺口**：raw high_conf≥.85 仅 fact_long .852（probes .628/synth .813/natural .555）；raw mid<.10 仅 synth/fact_long（probes .108/natural .131/dev .105 略超）；probes complete 0；med-only lift +.0009/+.0006 弱；**不称全过**。F1d 已复制为 `checkpoints/p2_recall_head_current_best.pt`；`p2_recall_head_seed0_selected.pt`（P2 ep4）保留 fallback。F1a/b/c（P3d 场 + cue）probes 覆盖大升但 D_shuf 崩，已否决；详见 `F1_REPORT.md`。
- **F1d direct**（单 Qwen 空闲窗口，仅 F_text/F_shuf_text/O_text；C/A 复用 §6 同协议；`results/direct_f1d.json`；190.3s）：**synth F_text alias .906/strict .906/first_sent .844/complete .469/rel_cov .475/hitmax 3/32/tpl 0，D−D_shuf +.875 [+.750,+.969] 显著**（P2 direct .844/.813/.8125/.406/.394/+.844；A .875）→ **synth 改善且首超 A**；F_shuf_text .031/0；**probes F_text .086（同 P2）、O_text .400（同 P2）、F_shuf 0**；D probes +.086 [0,.20] NS。→ **probes direct 仍卡“召回覆盖 + 底座采用率”**（召回已含 33/22/24 等仍被拒答；O_text 也仅 .400<A .743）；**不混入召回指标、不宣称可替换 exp15/产品**；详见 `P2_DIRECT.md` 与 `F1_REPORT.md` §6。
