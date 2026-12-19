# F2 报告：span/run/multiplicity 特征 + 合成 v2 + F1d 头（2026-12-19 14:00–14:12）

> 依据 root 14:00 指示：F2 = span/occurrence/multiplicity-aware 节点（数字 run/人名实体 span/occurrence/position 特征；保留 cue-bilinear+anchor F1d 头）专攻 probes/natural；合成/长史训练 v2（重复数字/数字整体、topic 单次出现、同结构不交词；与 eval 不重叠）；可选两阶段校准；**必须 dev 内容优先 + D_shuf + probes 覆盖/raw gate 均优于 F1d 才替换**；否则保 F1d + F2 负结果 + P4_PLAN。不读 test、不改 product、不加载/不训 Qwen；本轮**未再跑 direct**（F2 未达标）。
> **结论（先看）**：F2 做出 **span/run/multiplicity 特征 + synth v2**，dev 内容优先 **.9460（F2a）/ .9310（F2b）< F1d .9532 < P2 .9548**；**probes 覆盖/raw gate 明显改善**（F2a：top8 fact **.443**、fact_cov **.066**、complete **.057**、raw hi **.857**/mid **.047**；F2b：top8 fact **.452**、complete **.086**、raw hi **.796**/mid **.032**），**natural D_shuf 提升**（F2a **+.290**、F2b .193 vs F1d .191），**但 D_shuf 在 probes/synth/fact_long 低于 F1d**（F2a probes +.063 vs F1d +.089；synth +.521 vs +.529；fact_long +.656 vs +.705；F2b probes +.048、synth +.359、fact_long +.411），且 **raw ECE/Brier 变差**（probes .094/.114；synth .103/.105；F2b probes .072/.108、synth .114/.119；F1d .052/.106、.080/.096）、synth top8/complete 略降（F2a .969/.563 vs F1d .979/.656），probes AUC 降低（.731/.740 vs .774）。→ **未同时满足“dev + D_shuf + probes 覆盖/raw gate 均优于 F1d” → 保留 F1d（当前最优候选）；F2 记为 mixed/negative；未申请/未跑 Qwen direct；P4 见 `P4_PLAN.md`。**

## 1. 实现

### 1.1 F2 span/run/multiplicity 特征（`src/f2_features.py`，F2-lite，非真正新节点）
- 在 P2 旧场 12 维特征上追加 **9 维**：`run_len, run_pos, run_is_digit, digit_value, run_head, run_ge2, is_digit, digit_count_log, is_repeated`（共 21 维）。
- **run 规则（无监督，train/dev/eval 同规则、不用 gold）**：按 `first_pos` 排序；content 节点（非 STOP_WORDS/标点；digit 也算）按相邻 gap ≤ `max(4×median_step, .025)` 合并成 run；stopword/标点打断 run。数字 run 按 first_pos 顺序取 digit 前缀，重复数字按 node count 重复（cap 4）成整数字符串 → `digit_value = number/100`（`'3'`×count2 → **.33**；`'2','6'` → **.26**；`24`→.24；`44`→.44；`55`→.55）；run 成员共享 `run_len/run_pos/run_head/run_ge2/run_is_digit/digit_value`。
- 实测：age 33：node `'3'` → `digit_value .33, run_is_digit 1, is_digit 1, digit_count .37`；age 26：`'2'`/`'6'` → `.26, run_len .33, run_pos 0/.2`；`'岁'` 是 STOP_WORD，默认 run_len=1（未入 run）——**注意：'33岁' 并未合并成 span 节点**，`岁` 未入 run；人名/实体：`江/慕/陈` 入同一 run（run_len=1.0(L≥6), run_pos 0/.2/.4, run_head1, run_ge2=1）但常与后续 content 词合并成较长 run（如 江慕陈因为我姓）；topic 单词 run_len=1（无 span 帮助）。
- **局限（如实）**：这是 **特征级 span/run**，不是 root/ scout 要的 **occurrence/span 节点**；bundle/top8 仍只有 token-type 节点；数字 run 只以 `digit_value` 特征进头，soft prefix 仍不能表达“两个 3”；`'岁'` 未与数字合并成整 span；人名 span 检测为弱规则（无 gold 边界）。真正 occurrence/span 节点留 P4（`P4_PLAN.md` §1）。

### 1.2 合成 v2（`src/f2_synth.py`；TRAIN-ONLY；与 eval 零重叠；14.1s 单线程）
- **329 条**（age 189 + topic 140；8–13 轮长史；M mean 92.7；D 0 overlap）：
  - age：**21 个与 eval 不重叠年龄** `{23,29,32,34,35,36,38,39,44,46,47,48,49,53,54,55,56,57,58,59,66}`（含 **44/55/66 重复数字整体 run**；eval 20–37）；事实**只出现 1 次**；干扰年龄 digit 与目标不共享；9 行/年龄；问法/gold 与 eval 不同。
  - topic：14 个与 eval 不交主题（房贷/装修/晋升/论文/邻居/婆媳/租房/相亲/项目/搬家/宠物/通勤/亲戚/存款）；**topic 词在历史只出现 1 次**（删除 p3d 的 alt 别名共现；fact nodes/item **1**，修“重复=fact”伪规律）；10 行/主题。
  - 核对：**pair=0、current=0、history_turn=0、fact/alias=0**（`data/f2_synth_stats.json`）。
- 用 **P2 旧场配置**（`P1Config(seed=0, swap_p0=0, med_I=.6, sigma_a=.05)`；hist 10×3.0、cue 8×3.0）抽 own+**hard shuf**（age 同十年不同值，如 23→29；topic 同后缀异主题）→ 21 列；`data/f2_synth.pkl`；拼入 p2_train 3600 → **f2_train_full 3929**；`--nat-oversample 2/3` 后训练行 4729/5529。

### 1.3 头/损失（沿用 F1d，保留 cue-bilinear+anchor）
- `P2RecallHead` **cue_rank=32 低秩 bilinear**（embedding+特征两路、logit 残差、slot λ）**+ own-positive listwise anchor + 相对 pair margin + wrong + cov/rel + Brier/mid**；F2 特征 21 维；总参 2,323,045（+0.2M cue）。F2 未加绝对 pos hinge。

## 2. dev 选型（192；内容优先 score；F1d=.9532；P2=.9548）

| 变体 | 损失侧重 | dev best | ECE/Brier | raw hi/mid | eff hi/mid | AUC | fact_cov/rel/prec | D_shuf eff | top8 fact/rel/complete |
|---|---|---|---|---:|---|---:|---|---:|---:|---|
| F1d（保留） | anchor .5/pair .8/m1.5/wrong 2.0/cov .9/Brier .6/mid .10/nat2 | ep6 .9532 | .0330/.0815 | .636/.105 | .912/.031 | .841 | .211/.039/.627 | +.422 | .972/.656/.497 |
| **F2a** | 同 F1d（F2 特征 + synth v2 + hard shuf） | **ep8 .9460** | .0549/.0913 | .664/.121 | .895/.039 | .837 | **.235**/.038/.656 | +.432 | .977/.644/.487 |
| **F2b** | anchor .8/τ.8/pair .6/wrong 2.0/cov 1.0/rel 1.8/Brier .9/mid .12/nat3 | **ep3 .9310** | .0388/.0865 | **.680/.075** | .939/.021 | .832 | **.241**/.035/.639 | +.302 | .975/.652/.471 |

→ F2a/F2b dev 内容优先均低于 F1d/P2；F2a D/fact_cov/top8 略高；F2b raw gate 更好（dev mid .075<.10、hi .680）但 D .302 较低。

## 3. eval：F2a / F2b vs F1d（`results/f2_eval.json`, `results/f2b_eval.json`, `f1d_eval.json`；同 P2 旧场 419 题；F2 头用 span 特征；F1d 12 维）

| 指标 | F1d（保留） | **F2a** | **F2b** |
|---|---|---|---|
| **probes** top8 fact / rel / complete | .429/.309/**.000** | **.443**/.212/**.057** | **.452**/.258/**.086** |
| probes fact_cov / rel_cov / precision | .0411/.0214/.298 | **.0663**/.0192/.325 | **.0609**/.0182/.304 |
| probes AUC_pos | **.774** | .731 | .740 |
| probes raw ECE / Brier | **.052/.106** | .094/.114 | .072/.108 |
| probes raw high_conf / mid | .628/.108 | **.857/.047** | .796/.032 |
| probes eff high_conf / mid | .907/.034 | **.959/.014** | **.975/.009** |
| probes D_shuf eff [CI] | **+.089 [+.025,+.154]** | +.063 [+.008,+.122] | +.048 [+.002,+.095] |
| probes D_shuf raw | +.131 | +.086 | +.083 |
| probes p_pos / p_fact | .259/.380 | .128/.297 | .146/.281 |
| **synth** top8 fact / rel / complete | **.979/.876/.656** | .969/.843/.563 | .964/**.884/.656** |
| synth fact_cov / rel / prec | .183/.114/.834 | .183/.111/.822 | **.192**/.106/.824 |
| synth AUC / raw ECE / Brier | .934/.080/.096 | .927/.103/.105 | .929/.114/.119 |
| synth raw hi / mid | .813/.086 | **.848/.072** | .816/.066 |
| synth eff hi/mid | .917/.029 | .931/.031 | **.943/.025** |
| synth D_shuf eff [CI] | **+.529 [+.436,+.620]** | +.521 [+.437,+.603] | +.359 [+.292,+.433] |
| **natural** D_shuf eff [CI] | +.191 [+.171,+.212] | **+.290 [+.261,+.318]** | +.193 [+.172,+.214] |
| natural AUC / raw ECE / Brier | .776/.050/.093 | **.789/.075/.105** | .789/.043/.093 |
| natural raw hi/mid | .555/.131 | .582/.151 | .602/.094 |
| natural eff hi/mid | .892/.037 | .870/.047 | **.921/.026** |
| **fact_long** D eff [CI] | **+.705 [+.644,+.763]** | +.656 [+.598,+.710] | +.411 [+.347,+.474] |
| fact_long raw ECE/Brier; hi/mid | **.029/.040**; .852/.068 | .036/.045; .867/.071 | .058/.062; .862/.056 |
| **med-only** lift p_pos（probes/synth） | +.00086/+.00059 | +.00077/+.00097 | −.01409/−.? (probes negative; AUC flat) |

**判读（未替换 F1d）**：
- **F2 的收益**：① dev 内容优先 **.946/.931 < F1d .9532**；② probes **coverage/complete/raw gate 改善**——top8 fact .443/.452（F1d .429）、fact_cov .061–.066（.041）、complete .057–.086（0）、raw high_conf **.857/.796**（.628）、raw mid **.047/.032**（.108）；③ F2a **natural D_shuf +.290**（F1d +.191）；④ synth complete F2b .656（=F1d）、fact_cov F2b .192（≈F1d .183）；⑤ fact_cov 提升说明 **digit_value/span 特征让 age 数字更可召回**（probes fact_cov .041→.066，+61%）。
- **未过替换门槛**：① **D_shuf 未优于 F1d**：probes +.063/+.048 < +.089；synth F2a +.521≈F1d +.529、F2b +.359 明显低；fact_long .656/.411 < .705；仅 natural F2a 更高；② **raw ECE/Brier 变差**：probes .094/.114（F2a）/.072/.108（F2b）vs F1d .052/.106；synth .103/.105 / .114/.119 vs .080/.096；fact_long .036/.045 vs .029/.040；③ probes AUC .731/.740 < F1d .774；p_pos .13–.15 < F1d .259（positives 绝对概率更低，high_conf 主要来自 low_zero；虽然 raw hi≥.85、mid<.10 达标，但 ECE/Brier 差、fact 概率低）；④ synth top8/complete F2a 略低；⑤ natural raw ECE .075/.043 波动；⑥ **F2 特征是 run 特征，不是真 occurrence/span 节点**；age 33 的 `'岁'` 未入 run，bundle 仍不能表达 “33” 两个 3；对 topic 无 span 帮助。
- **F1d 保留**（当前最优候选；raw gate 缺口仍在）；**未申请/未跑 Qwen direct**（F2 未达标）；direct 以 F1d 的 `direct_f1d.json` 为准（synth F_text .906；probes .086）。
- 可选两阶段校准：本轮未对 F2 拟合（F1d 校准见 `f1_calibration.json`）；F2 的 raw_pre/eff 已分报；raw_cal 若拟合 dev（probes 过自信）预计仍会降 high_conf；不改变“F2 未过”的结论。

## 4. 资源/合规

- 未加载/未训 Qwen（F2 无 Qwen；GPU 上 4.8–5.0GB 为 slow 侧 Qwen）；未读 test、未改 product、未改 fast 为 NLL；F1d `current_best`/`selected` 未动。
- CPU 单线程：`f2_features.py` **5.4s**（3600+192+419 记录 transform）；`f2_synth.py` **14.1s**（raw 生成+items+329×2 P2 场特征+span）；无重抽 p2 特征。
- GPU（CUDA threads=2）：F2a 122.9s、F2b 162.9s；torch peak **0.869–0.871GB**；eval 19.4s；nvidia 期间 ~?（训练时 slow Qwen 未起，baseline 0.7–1.2GB；后 slow 起至 4.8GB）；free virtual 观测 ≥12.3GB。
- 文件：`src/f2_features.py`、`src/f2_synth.py`、`data/f2_{train,dev,eval}.pkl`、`f2_train_full.pkl`、`f2_synth{,_raw,_items,_stats}.pkl/jsonl`、`f2_feature_stats.json`、`checkpoints/p2_recall_head_f2{,b}_best.pt`、`results/f2{,b}_eval.json`、`results/train_p2_head_f2*.jsonl/_summary.json`、`logs/*f2*`；本报告、`P4_PLAN.md`（更新）、`STATUS.md`、`README.md`、`MANIFEST.json`。

## 5. 下一步（P4；见 `P4_PLAN.md`）

1. **真 occurrence/span 节点**（不是 run 特征）：数字 run 作为整体节点（含 `'岁'` 合并或独立 span 节点；canonical `"33"` 嵌入 = 成员均值+count/位置嵌入）；人名/实体 span（用训练 gold/aliases 边界训练 span 检测器，eval 不读 gold；或用 NER/词性/重复模式）；occurrence 节点（重复 token 各位置）；bundle 能表达重复/顺序；soft prefix 加 span slot（K=12–16）。
2. probes 覆盖已由 F2 的 digit_value 提升（fact_cov .066、top8 .45、complete .086）；下一步把 **D_shuf 与校准** 一起保住：span 节点须含 cue/位置/身份信息（让 33 vs 34/43 可分）；hard-negative pair 与 anchor 平衡；用 F1d/F2 对照选型。
3. **raw gate**：F2 证明 probes raw high_conf/mid 可达（.857/.047；.796/.032），但靠低 p_pos + 低 ECE 差；需 **选择性门控/两阶段**（保 raw 校准，高置信子集另报 coverage/acc）或更强正例覆盖；不靠 gain/clip。
4. **direct**：probes 仍有“召回含 33 仍拒答”的采用率边界（F1d direct 观察）；新头达标后 direct 同时测 **assert-memory 提示格式**（“你记得用户说过：{recall}” vs “【记忆召回】…不相关就忽略”）作为 direct 边界诊断；不改召回头指标。
5. **参数/数据扩量**：见 `P4_PLAN.md` §7（2–5M 优先，5–10M 仅在欠拟合证据下）。
