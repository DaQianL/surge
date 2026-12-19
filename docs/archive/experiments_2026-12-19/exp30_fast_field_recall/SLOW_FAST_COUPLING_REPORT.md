# slow→fast 耦合实验报告（P4e；2026-12-19 15:47–16:10；纯 CPU 特征 + 小 GPU 头训练；**不起本地 Qwen**）

> 依据 lead 15:47/15:49/用户 15:45：把 slow（exp31 FiLM/blackbox）接入最新 fast（F1d 召回头 / hybrid-v4 链路）；不读 test、不改 product、不扩参；保 F1d fallback/hybrid-v4 实验档；不抢 slow FiLM 的 Qwen；先回计划/ETA。
> **结论（先看，不掩盖）**：
> 1. **可行接法（已实现、非 fake、slow-off 等价校验通过）**：`src/slow_fast_features.py` 对每个 item 用 **own 历史消息**（`tok` 按 `turn_mask`/`role`/`first_pos` 解码成逐 turn 文本；**不含 eval/test labels/gold**）走 exp31 `SlowBlackbox`（`step_message` + 3× `quiet_idle`）→ state + `slow_mod`（6：gain_a/noise_amp/med_I/attention_temp/swap_rate/trigger_bias）；用 **P1 coupled 固定映射** 驱动 fast 场：`kappa*=gain_a；sigma_a*=noise_amp；med_I*=med_I；beta_C/beta_sem/beta_a*=attention_temp；swap_p0*=swap_rate`（F1d 原 `swap_p0=0` → swap_rate 在本 12 维路径不生效；`trigger_bias` 仅作 X18 附加列，不参与 12 维场路径）→ 同 `extract_one` 产出 **12 维**（X12）与 **12+6**（X18）两版特征；**slow-off（neutral mods）与原始 p2 特征逐元素 maxdiff=0.0**（dev/eval 全 splits）→ 等价校验通过。**slow_mod 来源 = P1 SlowBlackbox 固定映射（未训练；本轮不用 run6 学出 slow_mod 头——需 4224 维 Qwen 特征，不在本轮）**。
> 2. **slow_mod 实际形态：近乎常数、以“通用噪声↑”为主、历史内容差异极小**（probes 35）：real 均值 gain_a .960 / **noise_amp 1.504** / med_I .946 / attention 1.021 / swap_rate 1.484（本路径不生效）/ trigger_bias −.603（本路径不生效）；**跨 item std 仅 .014–.018（trigger .037）**；real vs zero（无历史）：noise_amp 1.504 vs 1.550、attention 1.021 vs .993、med_I .946 vs .937、trigger −.603 vs −.560；real vs shuffled 均值相等（置换）且 eval 结果几乎相同；**meditation ticks 则大幅偏移**（gain 1.735/noise .761/med 1.758/attn 1.648/swap .841/trigger 1.026）→ 崩溃。→ **固定映射下 slow 对 fast 的主要作用是把 fast 噪声放大 ~1.5×、med_I 略降、attention 略升；未提供可用的 item 级内容调制**。
> 3. **A1 冻结 F1d + slow-modulated 特征 = 负**：D−D_shuf probes **.0751**（A0 .0893）、synth **.5114**（.5294）、fact_long **.6772**（.7053）、natural **.1565**（.1909）→ 全部下降；coverage 无改善（probes .0411→.0413、synth .1830→.1818、fact_long .1925→.1869、natural 0）；raw high_conf 升（probes .6275→.6741）但 D 降；**分布偏移不可承受**。zero/shuf 与 real 几乎同（probes .0747/.0730；synth .5070/.5125；fact_long .6770/.6793）→ **不是内容信号，是通用调制**；med 全崩（probes −.0128、synth .2774、fact_long .3858）。
> 4. **A2 同配方重训（3600 train/192 dev；F1d 全部超参；GPU 小头 peak .86GB，109s/111s）**：
>    - **slow12（12 维 slow-modulated）**：dev best score **.95327**（F1d .9532，未更低）、dev D_shuf .4162（F1d .4224）；eval probes D−D_shuf **.0907**（+.0014，CI 重叠）、synth **.5227**（−.0067）、fact_long **.6917**（−.0136）、natural .1880（−.0029）；fact_cov probes .0407（−.0004）、synth .1846（+.0016）、fact_long .1921（−.0004）；**dev gate 未过、eval D_shuf 未过、coverage/raw gate 无改善 → 不替换 F1d**。
>    - **slow18（12+6，附加 6 slow_mod 列）**：dev best score **.96062**（更差）、dev D_shuf .4174；eval **probes D−D_shuf .1505**（CI [.0803,.2186]；vs A0 .0893；+ .0612，但 n=35 且两支 CI 重叠、dev 更差）、synth **.5300**（≈.5294）、**fact_long .6817**（−.0236）、natural .1973（+.0064）；fact_cov probes **.0388**（低于 .0411）、fact_long **.1867**（低于 .1925）、synth .1842（+.0012）；raw_hi probes .5748（更低）、raw_mid .1751（更高）；**dev gate 未过、fact_long/coverage 下降 → 不替换 F1d；仅记“probes D_shuf 有探索性信号（6 维 slow_mod 特征），不稳健”**。
> 5. **判定**：**本轮 slow→fast 机制接入（P1 SlowBlackbox 固定映射）对 F1d 召回不带来可靠增益——A1 负、A2 slow12 近持平略负、A2 slow18 仅 probes 单点改善但 dev/fact_long/coverage 更差 → 不保留为召回下游；保 F1d（当前最优召回头）、plain F1d（单模型基线）、hybrid-v4（实验档 direct protocol candidate，非产品/非全过/人评 PENDING）**。**未跑端到端 direct**（无新头通过 gate；Qwen 留给 slow FiLM；本轮未起本地 Qwen）。未读 test/未改 product/未扩参。
> 6. **保留意见/后续**：① 本轮 slow_mod 几乎常数是因为 P1 SlowBlackbox **light_features + 3 quiet ticks** 在无 Qwen 特征下的基线态主导；要真正测量“slow 内容→fast”需 **run6 学出 slow_mod**（需 Qwen 特征/z_ctx）或让 slow 先经 FiLM/真实多轮轨迹；② A2 slow18 的 probes 信号需更大样本/多次 seed 复验；③ A2 slow18 的 zero/shuf/med 对照因 X18 只存 real 未生效（当前结果中 slow18 四条件相同，**不能当对照**）；A2 slow12 对照有效（real≈zero≈shuf、med 崩）；④ 固定映射里 swap_rate（base 0）与 trigger_bias（12 维路径不用）**未被真正测试**；⑤ 不扩参（2.32M 未欠拟合）、不读 test、不改 product。

## 1. 接法/实现（`src/slow_fast_features.py`）
- **slow 输入**：每 item 的 own 历史节点 `tok` 按 `turn_mask` 分组、`first_pos` 排序、Qwen tokenizer 解码为逐 turn 文本（`role>=0.5`→user，否则 assistant）；**不读 eval/test labels/facts/gold**；slow 用 `SlowBlackbox(SlowBlackboxConfig(seed=20261219))`，`new_state(seed=hash(id))` → 逐 turn `step_message(text, role)` → 3× `tick('quiet_idle')`（或 meditation 对照）→ `slow_mod(state)`；记录 state energy/change/p_med。
- **fast 映射（P1 coupled 同字段）**：`P1Config(seed=0, swap_p0=0.0, med_I=0.6, sigma_a=0.05)` 复制后按上表乘 mods → `extract_one(hist_item, emb, cfg, seed, cue_override)`；shuf 行 = wrong history 场 + own cue（与原 `p2_features` 一致，seed=base+j）。
- **特征版本**：X12 = 12 维（slow-modulated）；X18 = X12 + 6 slow_mod 值。保存 `data/p2_{train,dev,eval}_slow.pkl`（own/shuf 的 X、X18、slow_mod、controls）与 `data/slow_feature_meta.json`。
- **等价校验**：off（neutral mods）与原 p2 X **maxdiff 0.0**（dev 192、probes 35、synth 32、natural 96、fact_long 64 的 own/shuf 全 0.0）；A1 off 结果与 A0 引用逐项一致 → 管线非 fake、无特征泄漏。
- **数据/资源**：CPU 特征抽取 354s（train 3600 + eval 227；dev 56s）；GPU 小头训练仅在 slow FiLM 释放窗口（启动前 nvidia used 1.2GB/free 6.75GB、free virt 18.2GB；F1d 配方 peak .86GB；109.3s + 111.3s）；**未起本地 Qwen**；未与 slow 并发第二个 Qwen。

## 2. A/B 结果（D−D_shuf = own eff_pos − shuf eff_pos；bootstrap CI；A0/A1 off 相同）

| 条件 | probes D−D_shuf / D / fact_cov | synth D−D_shuf / D / fact_cov | fact_long D−D_shuf / D / fact_cov | natural D−D_shuf / D |
|---|---|---|---|---|
| **A0 F1d（引用）** | **.0893** / .0651 / .0411 | **.5294** / .1446 / .1830 | **.7053** / .1168 / .1925 | .1909 / .0661 |
| **A1 冻结 F1d + real slow12** | **.0751** / .0543 / .0413 | **.5114** / .1367 / .1818 | **.6772** / .1100 / .1869 | .1565 / .0509 |
| A1 zero（无 slow 历史） | .0747 / .0524 / .0412 | .5070 / .1352 / .1816 | .6770 / .1093 / .1864 | .1452 / .0459 |
| A1 shuf（乱序 slow 历史） | .0730 / .0542 / .0411 | .5125 / .1371 / .1820 | .6793 / .1098 / .1875 | .1580 / .0517 |
| A1 med（历史+meditation ticks） | −.0128 / .0250 / .0511 | .2774 / .0790 / .1478 | .3858 / .0645 / .1402 | .1231 / .0413 |
| **A2 slow12 real（重训）** | .0907 / .0668 / .0407 | .5227 / .1428 / .1846 | .6917 / .1147 / .1921 | .1880 / .0645 |
| A2 slow12 zero / shuf | .0909 / .0903 | .5233 / .5235 | .6938 / .6931 | .1815 / .1885 |
| A2 slow12 med | −.0775 / .0065 / .0612 | .1346 / .0373 / .1657 | .2238 / .0383 / .1657 | .0323 / .0089 |
| **A2 slow18 real（重训）** | **.1505** / .1063 / .0388 | **.5300** / .1434 / .1842 | **.6817** / .1179 / .1867 | .1973 / .0681 |
| A2 slow18 zero/shuf/med | 同 real（**对照未生效，见 §3**） | 同 real | 同 real | 同 real |

- 其他：raw high_conf（probes/synth/fact_long/natural）：A0 .6275/.8126/.8522/.5553；A1 real .6741/.8170/.8555/.6071；A2 slow12 .6231/.8104/.8488/.5585；A2 slow18 .5748/.8258/.8550/.6075。raw_mid（probes）：A0 .1078 → A1 real .0899 → A2 slow12 .1098 → A2 slow18 .1751。
- precision（probes/synth/fact_long）：A0 .2978/.8340/.8752；A1 real .2981/.8437/.8833；A2 slow12 .2950/.8353/.8728；A2 slow18 .2918/.8451/.8598。
- dev（192）：A0/F1d best score **.9532**（D_shuf .42238、fact_cov .21054、rel_cov .03923、precision .62716、topk_fact .972、topk_rel .6562、topk_complete .4974）；**A2 slow12** score **.95327**、D_shuf .4162、fact_cov .21007、rel_cov .03916、prec .6259、topk_fact .974、topk_rel .6573、topk_complete .4974；**A2 slow18** score **.96062**、D_shuf .41744、fact_cov .20683、rel_cov .03919、prec .62135、topk_fact .9577、topk_rel .652、topk_complete .4815。
- **gate 判定**：要求“dev < .9532 且 D_shuf 不低于 F1d、覆盖/raw gate 改善才替换”。A2 slow12：dev 未更低、dev D_shuf 更低、eval synth/fact_long 更低 → **不替换**。A2 slow18：dev 更差、fact_long/coverage 更低 → **不替换**（probes D_shuf +.061 仅单点、n=35、CI 与 A0 重叠、dev 不支持 → 记探索性信号，不采纳）。
- **对照结论**：real ≈ zero ≈ shuffled → **slow 历史内容对 fast/召回几乎无 item 级影响**；med 大幅改变 slow_mod 并导致 D 崩塌（A1/A2 slow12 均如此）；故“慢状态调制 fast”在本接法下**实际是通用噪声调制**（noise_amp×1.5），A1 冻结 F1d 直接受害，A2 重训只能部分适应、无净增益。
- **A2 slow18 对照 caveat**：`X18` 只存 real；eval 的 zero/shuf/med 对 slow18 被 X18 覆盖 → 四条件相同，**不能当对照**；slow12 对照有效。A2 slow12 的 real/zero/shuf 差异（probes .0907/.0909/.0903）也说明无内容效应。

## 3. 是否值得保留
- **不保留为召回下游**：slow12 无增益；slow18 仅 probes 单点 D_shuf 提升、dev/fact_long/coverage 更差；A1 明确负。**F1d 仍当前最优召回头；plain F1d 仍单模型基线；hybrid-v4 仍实验档 direct protocol candidate（非产品/非全过/人评 PENDING）**。
- **本轮未跑端到端 direct**：无新头通过 gate；Qwen 留给 slow FiLM（本轮未起本地 Qwen；训练仅 GPU 小头 .86GB；结束时 slow `f_film_gen.py` 在跑，未干扰）。
- **要真测 slow→fast 内容耦合的下一步**：① 用 **run6 学出 slow_mod**（`results/p2/run6_flatcos/p2_model.pt` + `src/p2_train_eval.py::P2SlowNet`；需 Qwen z_ctx/z_cur 4224 维特征，非本轮）；② 或把 slow 换成有信息的输入（Qwen 特征/FiLM 后状态/长轨迹），并先做 slow_mod 方差/消融检查（本轮 std 太小，机制上无法承载 item 信号）；③ 用多 seed/更大 eval 复验 probes 单点；④ 若保留固定映射，只建议把 trigger_bias/swap_rate 真正接入（当前未测试）。

## 4. 文件/合规
- 新增：`src/slow_fast_features.py`、`src/slow_fast_summary.py`、`src/slow_fast_print.py`；`data/p2_{train,dev,eval}_slow.pkl`、`data/slow_feature_meta.json`；`checkpoints/p2_recall_head_slow12_best.pt`、`p2_recall_head_slow18_best.pt`；`results/slow_a1_f1d_{real,off,zero,shuf,med}.json`、`slow_a2_slow12_{real,zero,shuf,med}.json`、`slow_a2_slow18_{real,zero,shuf,med}.json`、`slow_fast_summary.json`、`train_p2_head_slow12_summary.json`、`train_p2_head_slow18_summary.json`；`logs/slow_fast_features.log`、`logs/train_slow12.log`、`logs/train_slow18.log`、`logs/slow_a1_f1d_*.log`、`logs/slow_a2_*.log`。
- 更新：`P2_DIRECT.md` §13、`P4_PLAN.md` §7.13、`STATUS.md` 2.16、`README.md`、`MANIFEST.json`。
- 未读 test、未改 product、未扩参（slow12 仍 2,313,469 参数；slow18 2,319,853，+6 维输入）；未起本地 Qwen；未改 F1d/v4 产物。

## 5. 限制与不可外推（2026-12-19 16:15 补写；lead 要求）
> **结论边界（必读）**：本轮**不能**宣判“slow 永远不能调 fast”；只能说 **“P1 SlowBlackbox 固定映射 + 每 item 重置 + 1–3 条短历史 + 仅 3× quiet_idle 的接入方式，对 F1d 召回无可靠增益”**。
1. **短历史/per-item 重置/仅 3 quiet ticks → 长时标未被测试**：本轮每个 item 都 
ew_state 重置，只喂该 item 的 **1–3 条短历史**（own 历史节点按 turn 解码），然后 **仅 3× quiet_idle** 就取 slow_mod。SlowBlackbox 设计的长时标（	au_turns 到 **128 turns**）、**跨轮/跨 item 持久状态**、**长 quiet 时段/冥想时段**、真实多轮对话中的 slow 轨迹均**没有在本轮被覆盖**；因此本轮测到的 almost-constant slow_mod（跨 item std .014–.018；real≈zero≈shuf）**只说明短历史/3 quiet ticks 下慢状态未积累出 item 差异**，不能推断长时标/持久 slow 状态也无用。
2. **映射未完整接入**：swap_p0=0（F1d 原配置）使 swap_rate 乘 0 → **swap_rate 实际不生效**；	rigger_bias 只进 X18 附加特征，**没有真正接进 fast 的 p_speak/trigger 采样**（F1d 12 维召回特征路径也不含 trigger）；所以“slow 调 fast 的换手率/触发偏置”这两个机制本轮**没有被真正测试**，不能据此否定它们。**A2 slow18 的 zero/shuf/med 对照未生效**（X18 只存 real，eval 时 controls 被 X18 覆盖 → 四条件相同），所以 slow18 的 probes D−D_shuf .1505 **只是单点、无对照的探索性数字，不采纳、不作结论**；slow12 对照有效（real≈zero≈shuf、med 崩）。
3. **评价范围有限**：只评了 F1d 召回特征/头（probes/synth/natural/fact_long；probes n=35），未评端到端 direct、未评 hybrid-v4 生成质量、未做多 seed/更大 eval；slow_mod 来源是 P1 固定随机映射（SlowBlackbox 未训练；非 run6 学出的慢状态头）。**F1d 仍当前最优召回头；plain F1d 单模型基线；hybrid-v4 仍实验档 direct candidate（非产品/非全过/人评 PENDING）**；未读 test/未改 product/未扩参；未起本地 Qwen。
4. **下一步若要真测 slow→fast（仅作 P4 计划，当前不启动）**：
   - **路线 A**：等 slow FiLM 释放单 Qwen 后，用 **run6 学出 slow_mod**（esults/p2/run6_flatcos/p2_model.pt + src/p2_train_eval.py::P2SlowNet；需 **Qwen z_ctx/z_cur 4224 维特征**；un_cur_only/slow_mod(h)/style_pred/T_style）——本轮不用，因为 exp30 item 无 Qwen z_ctx/z_cur；先确认学出 slow_mod 的跨 item 方差与稳定性，再决定是否接 F1d。
   - **路线 B**：**持久 slow 状态跨多轮/长时段**（不每 item 重置；跨轮累计、长 quiet/冥想时段、真实 session 时间线），并把 **swap_rate/trigger_bias 真正接入**（如 base swap_p0>0 或 trigger 进 fast 采样/特征），再做 slow on/off、real vs shuffled/zero、quiet vs meditation 对照；**多 seed/大 eval** 复验。
   - **路线 C**：如保留固定映射，先把 slow_mod 扩展到有信息量（当前 near-constant，噪声×1.5 主导），否则只会在 A1 拖低 D、A2 需重新适应噪声而无净增益。
   - 以上均不读 test、不改 product、不扩参；不启动，仅记录计划。
