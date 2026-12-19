# exp24 · 场边级可塑性/竞争机制：从 exp22 v2 到产品 `field_real` 可用的最小改动（seed0 + 少量 seed1/10）

- 日期：2026-12-18；执行：field-plasticity 子智能体；目录：`experiments/exp24_field_plasticity/`。
- 约束：**只写 exp24 目录 + `docs/design/FIELD_PLASTICITY_INTEGRATION_PLAN.md`**；未改 `product/`、未改 exp17–23 旧结果、未改旧数据；CPU-only、单进程 `OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`、`CUDA_VISIBLE_DEVICES=""`；不占 GPU/Qwen；不扩参、不扩数据、不写曲线公式、不拟合 Ebbinghaus、无在线 BP、不删数据；test 封存未用。
- 证据边界（先写死）：本轮是**机制/接入可行性**验证，**不是**行为层/生成层效果验证。review/compete 为 seed0 全量 + seed1/10 小样本；filler、longtail 为 seed0；n=3–6、非平衡、无 CI/显著性检验。**长尾与耐久仅 seed0**。所有“支持/有效”均为方向性/机制性证据，不宣称达成人类遗忘曲线。
- **重要未完成项（因 lead 内存闸门中止，不隐藏）**：21:44:55 lead 报 free virtual 5.6GB（<6GB 暂停线）并要求“longtail 跑完即收尾，不再起新阶段/新 python”；本轮在 longtail（21:46:18 落盘）后立即 kill 链，**未跑**：完整 controls（仅 `controls_partial.json`）、额外 seeds（seed1/10）长尾、filler 重跑（配对修正后）、`regression`（bit-exact/确定性/成本/优先级）、`test_patch_copy.py`（产品副本测试/旧状态迁移运行）。`suggested_patch.diff` 仅做了生成 + `py_compile`。这些是合并前必须补跑的清单（§7、集成方案 §7）。

---

## 1. 一句话结论（先给最终判定，数字见 §3）

1. **边级共激活再绑/巩固（通用机制，非 pair-specific）在 128 场上成立**：review 窗口内对共驱 cue+partner 做 Hebbian C 回写（`rebind_eta=0.12`, `rebind_max=1.0`），弱边（焦虑→不知道，初始 C=.391）在 T480/960 从 0 恢复到 1.0；rebind 相对 none：T480 晚 ISI peak .75→1.07、soft .34→.84、latency 68→5.3；T960 晚 ISI peak .85→1.05、soft .39→.80、top5 .33→1.00；T1920 晚 ISI edge .33→1.00、peak .78→.99、soft .32→.76。**co-drive-only 无效**（弱边仍 0、soft≈.01–.05、latency 99；中等边 peak/soft 无改善）；**晚 ISI ≥ 早 ISI**（T1920 rebind：Δpeak +.21、Δsoft +.41；weak@1920 晚 ISI edge 1.0/peak 1.10，早 ISI edge 0/.59；强边主要靠 a/s 提升、rebind 增益≈0）。seed1/10 晚 ISI 方向一致（seed1 T480/960 rebind peak .98/.97 vs none .79/.70；seed10 .1.01/1.04 vs .85/.61），但 seed1 T1920 rebind 的边在 review 后又被随机 swap 换走（edge 0、peak .77），**随机 swap 的尾部风险仍在**、少 seed 波动大。
2. **旧→新竞争：覆盖（overwrite）与侧抑制（inhibit）在 128 场上成立**（任务边冻结，与 exp22 v2 同协议）：seed0 additive 旧边 C_old=1.0、old_peak .97–1.00、old_rank 4–9；**overwrite** 旧边 C_old=.20、old_peak .72–.76、old_rank 12–23、old_top3 0、新边 C_new=1.0、new_rank 3–6；**inhibit** 边保留 C_old=1.0，但 cue-only 探测时旧值 old_peak .51–.57、old_rank 91–119、old_top3 0、old_soft≈.01，新值 new_peak .99–1.00、new_rank 4–7；seed1/10 方向一致（overwrite C_old .20–.21、old_rank 11.7–41.7；inhibit old_rank 43–88；additive old_rank 4–9）。**注意**：inhibit 只在 cue-only 驱动/probe 时触发（field 的旧伙伴幅度压低），普通新消息共驱时不会；RIF（cue-only 回取后进一步削弱旧边）本轮未重测/exp22 v2 未触发，不宣称。
3. **干扰/静息对照方向保持**：filler 协议（clean timing ≥70 tick）下，idle_med 的 edge/峰值/soft 高于 idle_quiet（960：edge .33 vs .17、peak .79 vs .59、soft .36 vs .08；换手 710 vs 2310），不相似 filler 有代价（filler_unrelated@960 edge .50/peak .74/soft .19；filler_strong .33/.74/.21，均低于 idle_med 的 .79/.36），与 exp22 v2 方向一致。**但本轮 filler 的 6 对中 weak `自己→放松` 与 exp22 v2 的 `自己→和` 不同（见 §3.3），不能当作逐数字复现，仅作机制方向验证；未重跑（内存闸门）。**
4. **长尾/耐久（探索性，seed0 only）**：单 `dur_eta` 仍为对照；`mid_A` 的 edge 均值 `1.00/.67/.67/.33/.67`（medium 在 1920 失边、4800 回弹，非单调 1/3）。**per-edge durability（`hetero_durability="edge_partner", edge_dur_eta=2.0`）** 给出 `1.00/.67/.67/.67/.67`（480 早降后平尾，非单调 0/3，强+中边保留到 4800、弱边 480 前丢，peak@4800 .87 vs mid_A .76）——**seed0 初步符合“早降+平尾、少非单调”**；但① 只是“强/中存活+弱早丢”的分组平尾，不是平滑 graded 曲线；② peak 轨迹并未更平滑（总变差 .22 vs .21）；③ 仅 seed0、n=3，**不能定论**。`edge_dur_eta=1.0` 过强（medium 也在 480 丢）；**两档慢迹**单独也能得单调平尾（1.00→.67 flat，换手 1167 vs 3336），但 peak TV .24、无叠加收益（edge2+s2 TV .34、弱边延迟到 960 丢），**两档慢迹不推荐进产品，仅留代码候选**。全部长尾/耐久留实验档，不进默认。
5. **产品接入**：推荐**默认关闭、独立 drop-in 模块 + `field_backends.py` 两处接线**（`suggested_patch.diff`）：`PlasticFieldConfig` 继承 `RealFieldConfig`；`RealFieldBackend` 用 `PlasticField/PlasticFieldConfig`；`export_state` 仅在 `plasticity_enabled=True` 时追加新数组；`load_state` 兼容旧状态迁移。`field_real.py`/`engine.py`/`config/default.json`/safety/readout 均不改；无新可训练参数，param hash 不受影响；OFF 时状态布局/哈希设计不变（**独立 bit-exact regression 未跑，合并前必须补**）。安全路径（危机时禁场前缀/文本提示、缓冲审计）与消息直达回复路径未触碰；inhibit 只在外部 drive 时压旧伙伴幅度，不触发冥想/待命。
6. **建议合并级别**：代码框架（默认 off 的 `PlasticField` drop-in + 后端接线 + 状态可选持久化）可合并为**实验后端能力**；review/rebind、overwrite、inhibit 作为**实验档开关**（默认 off；`rebind_scope="manual"` 需上层 review/再提及事件；`driven` 多轮未验证）；per-edge durability 作为**实验候选（仅 seed0，先 seed1/10）**；两档慢迹/RIF 留实验/不推荐；长尾不作为产品卖点。**行为层 M6 / 真 Qwen 重跑未做**，留 root。

---

## 2. 机制与实现（`src/field_plasticity.py`；不改产品源文件）

`PlasticField(RealField)` + `PlasticFieldConfig(RealFieldConfig)`，128 场、复用产品数据/注意力/冥想/慢迹/swap/RNG；所有机制默认 off（`plasticity_enabled=False`）。`step` 是与产品同序的副本 + 末尾 `_apply_plasticity(ext)` 钩子；durability 在 swap 选伙伴处；two-slow 加在慢层/注意力/swap/z；不增可训练参数。机制与字段见集成方案 §2；要点：

- **rebind**：仅共驱窗口内、仅被驱动 token 对（无序，对称写 C）；`co=σ((a_i−.9)/.06)σ((a_j−.9)/.06)>0.02`；`C←max(C, min(rebind_max, C+rebind_eta·co·quality))`；`rebind_min_mass=0` 允许从 0 重建（弱边恢复需要）；`manual` 窗口用于 review 隔离（初始编码不写），`driven` 自动按 `ext>0.5` 的 ≥2 token 共驱窗口打开（每轮 turn 候选）。不写未驱动对，不全局增强。
- **overwrite**：窗口开启时记录 `old_partners`（上一窗口 recency）与 `C_pre`；仅当被驱动 cue 的旧 recency 伙伴非本轮驱动、且 `C_pre[old] > C_pre[new]+margin` 时，按 `(1−overwrite_eta·co·quality)` 压旧边至 floor；初始习得无 old recency → 不误压；每 cue 只压 top-k（默认1）。
- **inhibit**：仅外驱 cue-only/带新伙伴的 tick，且某个“最新 recency 伙伴 new”活跃 `gate=σ((a_new−.75)/.08)>0.05` 时，对旧 recency 伙伴（`old_partners & ~recent`、非驱动）幅度乘 `(1−inhibit_eta·inhibit_gain·gate)`；不改 C；默认 `inhibit_dominance=False`（与 exp22 一致）；idle/冥想不触发。
- **per-edge durability**：`hetero_durability="edge_partner"` 时，bond swap 中被选中节点选择“换出哪个伙伴”按 `exp(−edge_dur_eta·z(log C_init[row,partner]))` 加权；弱初始边更容易被换走、强边更耐久；`C_init` 初值快照、`eta=2.0` 时 1.0 vs .39 边约 10× 以上权重差；不改 swap 总率/其他项；`mid_A` base 不变。
- **two-slow**：`s2` 第二慢迹（`lam_s2=.0005`、`s2_gain=1.0`），加在 `_u`/swap 保护/`z`；`s2` 初值 = `s`（确定性、无额外 init RNG）；开启后 RNG 流因 `ou_s2/psi2` 采样改变（同 seed 可复现）；OFF 不影响 RNG。
- **状态/持久化**：新增 `C_init`(128×128 f64)、`recent/old_partners`(128×128 bool)、`s2/psi2/ou_s2`(128 f64，two-slow 时)；`snapshot/clone/export/restore` 均包含；旧状态缺数组时迁移（`C_init←C`、recency 0、`s2←s`）；建议补丁 `export_state` 仅在 `plasticity_enabled=True` 时追加，OFF 布局不变。产品侧不保证新状态→旧代码降级（见方案 §5.3）。
- **安全检查（静态确认，未改动）**：`engine.py:513-522` 先 detect_crisis；`:547-553` crisis 清空前缀/文本提示；`:559-565` 加安全 addendum；`:604-619` buffered fallback；本轮所有改动只在 `PlasticField` 内部状态 + 可选持久化，不触碰这些路径。**未跑** `test_safety.py`（内存闸门）；合并前补。

---

## 3. 结果

完整表见 `results/REPORT_TABLES.md`（自动生成；`results/*.json` 为源）。以下只列关键数字与判读。

### 3.1 复习/边级再绑（`review.json`；3 seeds；`min_repro.json` 为最小复现）

协议：encode cue+partner ext3×20 → settle 20 → review 在 `isi_frac*T`（cue+partner ext3×12，`manual` 窗口仅此开 rebind；`codrive` 同驱动但 rebind off；`none` 无 review）→ idle 到 T → clone + cue-only probe ext4×12；早 ISI=.25、晚=.75；T=480/960/1920；3 对：strong 自己→我觉得、medium 情绪→和、weak 焦虑→不知道。

**seed0 均值（3 对）**

| arm | T | isi | edge_kept | peak | top5 | soft | latency | c_before→c_after | rebind gain |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| none | 480 | — | 0.67 | 0.75 | 0.33 | 0.34 | 68.0 | — | 0 |
| codrive | 480 | .25 | 0.67 | 0.83 | 0.33 | 0.35 | 67.7 | .702→.572 | 0 |
| codrive | 480 | .75 | 0.67 | 0.85 | 0.33 | 0.35 | 66.3 | .702→.572 | 0 |
| **rebind** | 480 | .25 | **1.00** | **1.04** | **0.67** | **0.78** | **36.0** | .702→**1.0** | 0.428 |
| **rebind** | 480 | .75 | **1.00** | **1.07** | **0.67** | **0.84** | **5.3** | .702→**1.0** | 0.428 |
| none | 960 | — | 0.67 | 0.85 | 0.33 | 0.39 | 67.0 | — | 0 |
| codrive | 960 | .25 | 0.67 | 0.81 | 0.33 | 0.35 | 67.7 | .702→.572 | 0 |
| codrive | 960 | .75 | 0.67 | 0.82 | 0.33 | 0.35 | 67.7 | .702→.572 | 0 |
| **rebind** | 960 | .25 | **1.00** | **0.99** | **0.67** | **0.75** | **36.0** | .702→**1.0** | 0.428 |
| **rebind** | 960 | .75 | **1.00** | **1.05** | **1.00** | **0.80** | **36.0** | .702→**1.0** | 0.428 |
| none | 1920 | — | 0.33 | 0.78 | 0.67 | 0.32 | 68.7 | — | 0 |
| codrive | 1920 | .25 | 0.67 | 0.82 | 0.33 | 0.41 | 68.3 | .702→.572 | 0 |
| codrive | 1920 | .75 | 0.67 | 0.77 | 0.33 | 0.37 | 67.7 | .702→.572 | 0 |
| rebind | 1920 | .25 | 0.67 | 0.79 | 0.33 | 0.35 | 68.3 | .702→**1.0** | 0.428 |
| **rebind** | 1920 | .75 | **1.00** | **0.99** | **0.67** | **0.76** | **35.7** | .702→**1.0** | 0.428 |

- **弱边（焦虑→不知道）**：none T480/960 edge 0、peak .53/.78、soft .01/.16、lat 99；codrive edge 0、peak .71/.64–.70、soft .01–.05、lat 99；**rebind T480/960 edge 1.0、C .391→1.0（gain 1.0）、peak 1.16–1.21、soft .99、lat 3–4、top5 命中**。T1920：早 ISI rebind edge 0/peak .59（复习后又丢）；**晚 ISI rebind edge 1.0/peak 1.10/soft .99/lat 3** → 晚复习显著更好，且与“越接近遗忘时复习增益更大”方向一致。
- **中边（情绪→和）**：none peak .69–.71/soft .03–.04/rank~20；codrive peak .64–.80/soft .02–.23；**rebind peak .81–.86/soft .28–.54**（C .715→1.0，gain .285）；仍达不到 weak 的 1.2/soft .99，因为 partner 是 hub（度 15.91、dur_mult=.02）且边未到 1.0 前易换手；方向性有效。
- **强边（自己→我觉得）**：初始边 1.0、C 一直保留；rebind gain 0；codrive/rebind 相对 none 提升 peak/latency（如 T480 none peak 1.03/lat6 → codrive late 1.15/lat1；T1920 none .93/lat8 → codrive late 1.06/lat5），**强边收益来自 a/s 提升而非再绑**；与 exp22 v2 一致。
- **晚 ISI − 早 ISI（mean）**：T480 rebind Δpeak +.04/Δsoft +.06/Δlat −30.7；T960 +.06/+.04/0；T1920 **+.21/+.41/−32.7**；codrive 仅 +.02/−.05 级 → 晚复习优势主要在 rebind。
- **额外 seeds（seed1/10；晚 ISI；3 对均值）**：seed1 T480 rebind edge 1.0/peak .98/top5 1.0/soft .75 vs none .79/.33/.34；T960 rebind 1.0/.97/.67/.72 vs none .33/.70/.0/.04；T1920 rebind edge .33/peak .77 vs none 0/.66。seed10 T480/960/1920 rebind 1.0/1.0/1.0、peak 1.01/1.04/1.02 vs none .85/.61/.63；方向一致。但 seed1 T1920 rebind gain .762（复习时把强边也重绑了？C_before=1.0；gain 来自某些对/窗口）、且 review 后边仍被 swap 换走 → **单 seed/少量 seed 波动大**。
- **再学节省代理（弱；非 Ebbinghaus 范式）**：seed0 3 对均值 rebind/none：T480 sav_t1.0 .389/.333、T960 .333/.556、T1920 .333/.444；三 seed 总体无稳定 rebind 优势，**如实判为弱/不稳定**，因 T_init 仅 3–4 tick 噪声大，不能作“巩固/节省”证据；仅事后参考。

### 3.2 旧→新竞争（`compete.json`；3 seeds；任务边冻结）

协议：encode cue+old ext3×20 + settle 20；t_new=240 新消息 cue+new ext3×20；任务边冻结（避免随机 swap 混杂）；probe cue-only ext4×12；三臂新边均共驱回写（`rebind_eta=.10`，C_new .619–.72→1.0），差异只在旧边处理。

**seed0 均值（3 对）**

| arm | lag | C_old | C_new | old_peak | new_peak | old_rank(med/mean) | new_rank(med/mean) | old_top3 | new_top3 | margin_rank | old_soft |
|---|---:|---:|---:|---:|---:|---|---|---:|---:|---:|---:|
| additive | 480 | 1.00 | 1.00 | 0.97 | 1.00 | 4/9.3 | 5/8.3 | 0.33 | 0.00 | −1.0 | 0.67 |
| additive | 960 | 1.00 | 1.00 | 0.99 | 1.02 | 4/4.3 | 5/5.0 | 0.33 | 0.33 | +0.7 | 0.75 |
| additive | 1920 | 1.00 | 1.00 | 1.00 | 1.01 | 4/4.7 | 4/7.7 | 0.33 | 0.33 | +3.0 | 0.88 |
| overwrite | 480 | **0.20** | 1.00 | **0.73** | 0.93 | 12/12.0 | 4/6.3 | 0.00 | 0.00 | −5.7 | 0.08 |
| overwrite | 960 | **0.20** | 1.00 | **0.72** | 0.97 | 16/23.0 | 3/3.7 | 0.00 | 0.67 | −19.3 | 0.06 |
| overwrite | 1920 | **0.20** | 1.00 | **0.76** | 0.89 | 16/21.3 | 6/5.3 | 0.00 | 0.33 | −16.0 | 0.30 |
| inhibit | 480 | 1.00 | 1.00 | **0.57** | 0.99 | 114/91.0 | 5/7.0 | 0.00 | 0.00 | −84.0 | 0.01 |
| inhibit | 960 | 1.00 | 1.00 | **0.54** | 0.99 | 119/108.0 | 5/4.7 | 0.00 | 0.33 | −103.3 | 0.01 |
| inhibit | 1920 | 1.00 | 1.00 | **0.51** | 1.00 | 117/117.3 | 4/8.0 | 0.00 | 0.33 | −109.3 | 0.01 |

- 逐对 @960（old_peak / old_rank / C_old / new_rank / new_top3 / probe_inhibit_events）：自己 我觉得→不要 additive 1.05/4/1.00/2/1/0；overwrite .66/42/.20/2/1/0；inhibit .50/119/1.00/2/1/12。情绪 这种→和：additive 1.10/2/1.00/8/0/0；overwrite .75/16/.19/6/0/0；inhibit .51/124/1.00/7/0/12。焦虑 和→感到：additive .81/7/1.00/5/0/0；overwrite .75/11/.20/3/1/0；inhibit .60/81/1.00/5/0/12。
- 机制计数（seed0 均值）：overwrite 每 run 20 次旧边更新、old_c_loss .801；new_rebind_gain .276（三臂同）；additive/inhibit overwrite_events 0；inhibit 的 field 事件 0（因主轨迹无 cue-only 回取；probe_inhibit_events=12/run，probe_inhibit_delta 见 JSON 约 5–6），**与 exp22 v2 的“inhibit 在读出侧生效、边保留”一致**。
- 额外 seeds（seed1/10；lag480/960；3 对均值）：additive old_peak 1.01–1.02、old_rank 4.0–9.0；overwrite old_peak .67–.80、old_rank 11.7–41.7、C_old .20–.21；inhibit old_peak .50–.65、old_rank 43.0–88.3、C_old 1.00；方向稳定。new top3 仍偶发命中（如 seed1 overwrite@960 0.33），说明 overwrite 后新值也并非必然抢到 top-3——与 exp22 v2 “new_rank 4–7” 一致，**不要夸大为完全压制新值**。
- 小结：**overwrite 通过 C 覆盖改变旧值可读出性；inhibit 保留边、通过读出侧幅度抑制压旧值；additive 旧值保持强势**。RIF 未做；新值 top3 不完全稳定；冻结任务边是为隔离竞争（自然 swap 下新边会自己丢，exp22 v2 已示）；未冻结版本轮未跑。

### 3.3 Filler / quiet / 强新消息（`filler.json`；seed0；`filler_rec` 未跑）

**配对差异（如实）**：本轮 `FILLER_PAIRS` 的 weak 对用了 `自己→放松`（C=.55），而 exp22 v2 的 `FILLER_PAIRS` weak 是 `自己→和`（C=.48）；其余 5 对一致。因此不是逐数字复现；且因内存闸门**未重跑**修正版。**不要引用为“精确复现 exp22”**。

协议：clean timing（filler_unrelated 脉冲 t=60..660，末脉冲止 670；filler_strong 240–259），lags 0/240/480/760/960；本轮 filler 的 lag 0 未探测（run_filler 初始未探 0，后已修但未重跑）；表中从 240 起。

| arm | lag | edge_kept | peak | top5 | soft | latency | swaps |
|---|---:|---:|---:|---:|---:|---:|---:|
| idle_med | 240 | .67 | .90 | .50 | .57 | 51.3 | 710 |
| idle_med | 480 | .67 | .79 | .33 | .44 | 53.2 | 710 |
| idle_med | 760 | .50 | .78 | .17 | .34 | 68.3 | 710 |
| idle_med | 960 | .33 | .79 | .17 | .36 | 67.8 | 710 |
| idle_quiet | 240 | .50 | .65 | .17 | .14 | 84.3 | 2310 |
| idle_quiet | 480 | .33 | .58 | .00 | .03 | 99.0 | 2310 |
| idle_quiet | 960 | .17 | .59 | .17 | .08 | 99.0 | 2310 |
| filler_unrelated | 240 | .83 | .93 | .50 | .59 | 51.3 | 578 |
| filler_unrelated | 480 | .67 | .90 | .33 | .57 | 51.5 | 578 |
| filler_unrelated | 960 | .50 | .74 | .33 | .19 | 83.2 | 578 |
| filler_strong | 240 | .67 | .90 | .50 | .57 | 51.3 | 632 |
| filler_strong | 480 | .67 | .81 | .17 | .35 | 83.3 | 632 |
| filler_strong | 960 | .33 | .74 | .17 | .21 | 83.5 | 632 |

- 判读：**idle_med > idle_quiet**（960 edge .33/.17、peak .79/.59、soft .36/.08；quiet 换手 2310 vs 710）；**filler 相对 idle_med 有代价**（960：filler_unrelated edge .50/soft .19/lat 83.2；filler_strong .33/.21/83.5 vs idle_med .33/.36/67.8；filler_strong 在 480 已把 peak 压到 .81 vs med .79 接近但 latency 83 vs 53；filler_unrelated 保持 edge 更好但 soft 更低），方向与 exp22 v2 一致（新消息/干扰有代价，强新消息不优于无关 filler；clean timing 下无近因伪影）。本轮 weak 配对差异与未重跑限制结论强度。
- **注意**：本表全部是 `rebind_scope="manual"` 且 filler 脉冲期间 `write_window=True, rebind_active=True` 但 `rebind_enabled=False`（`filler` stage 用 plasticity={} 全部 off）→ 实际上 **filler.json 是“全机制 off”的基线**（PlasticField 的 OFF/全 off 路径）；它不能验证“turn-scoped rebind/durability 下干扰代价是否仍成立”。`filler_rec` stage 未跑（内存闸门）；集成方案中相应结论标为待验证。

### 3.4 长尾/耐久（`longtail_seed0.json`；seed0 only；3 对 × 480/960/1920/4800；lag0 未探，初始边 C>0 记 1）

| cfg | edge 均值（含初始1） | 非单调轨迹 | peak TV | Δedge(0→480) | Δedge(480→4800) | peak@4800 | swaps/run |
|---|---|---:|---:|---:|---:|---:|---:|
| mid_A | 1.00/.67/.67/.33/.67 | 1/3 | .21 | −.33 | .00 | .76 | 3336 |
| mid_A_edge1 | 1.00/.33/.33/.33/.33 | 0/3 | .18 | −.67 | .00 | .79 | 3335 |
| **mid_A_edge2** | **1.00/.67/.67/.67/.67** | **0/3** | .22 | −.33 | .00 | **.87** | 3488 |
| mid_A_s2 | 1.00/.67/.67/.67/.67 | 0/3 | .24 | −.33 | .00 | .83 | 1167 |
| mid_A_edge2_s2 | 1.00/1.00/.67/.67/.67 | 0/3 | .34 | .00 | −.33 | .77 | 1168 |

逐对 edge 序列（初始/480/960/1920/4800）：
- mid_A：strong 1/1/1/1/1；medium 1/1/1/0/1（1920 失、4800 回）；weak 1/0/0/0/0。
- edge2：strong 1/1/1/1/1；medium 1/1/1/1/1；weak 1/0/0/0/0。
- edge1：strong 1/1/1/1/1；medium 1/0/0/0/0；weak 1/0/0/0/0。
- s2：strong 1/1/1/1/1；medium 1/1/1/1/1；weak 1/0/0/0/0。
- edge2_s2：strong 1/1/1/1/1；medium 1/1/1/1/1；weak 1/1/0/0/0。

判读：见 §1.4；**长尾仅 seed0 初步方向**；edge2 是唯一在“非单调更少 + 平尾保持 + peak@4800 较高”上同时占优的候选，但并非峰值更平滑，且 n=3；`mid_A_s2` 通过大幅减少换手得到单调平尾（与 edge2 不叠加）；`edge2_s2` 组合更差（weak 延迟到 960 丢但 peak TV .34）；`edge1` 过强导致 medium 与 weak 都在 480 前丢。两档慢迹报告为**探索性中性/负（不推荐进产品）**，不是“未完成”；完整两档慢迹 per-edge 联合扫描未做。

### 3.5 核心因果对照（**部分**：`controls_partial.json`；完整 `controls.json` 未跑）

因 lead 内存闸门，在 longtail 完成后 kill 链；`controls_partial.json` 只落盘了 `mid_A` 3 对 + `no_swap` 3 对（rows=6）；`partner_edge_frozen` 只在 `logs/run_controls.log` 打出第一条（自己→我觉得 edge 1/1、swaps 669、broken None、restores 0）但未写入 JSON，`random_swap`/`mid_A_edge2` 未跑。**不能声称完整对照在本轮全部复现**；但已有部分 + exp22 v2 全量（同协议、产品 RealField）可作证据：

- **mid_A 部分**（3 对）：edge@480/960 mean .67/.67；tracked target edge 只有 weak 在 tick 89 被换走（strong/medium 保留）；swaps mean 755/run（lags 480/960 行同 trajectory）。
- **no_swap**（3 对）：swaps 0；edge@480/960 **1.00/1.00**；weak peak@480 .81/soft .26 vs mid_A weak peak .53/soft .01；strong/medium 与 mid_A 同 1.0（边保留）；→ **swap 因果**：去掉 swap 后弱边不再丢失/读出恢复，strong/medium 原本保留故不变。
- **hazard by 端点 a（mid_A 3 对汇总；bins [0,.2,.4,.6,.8,1.0,…]）**：`[0, .0073, .0037, .0028, .0013, 0, 0, 0, 0]` → **低幅边更易被删**；no_swap 全 0。
- **hazard by 端点 s（mid_A）**：`[.0038, .0027, .0019, .0009, 0, 0, 0]`（bins [0,.15,.3,.5,.8,1.2,2.0,100)）→ **低慢迹边更易被删、高 s（≥.8）0 删边** → 低幅/高 s 保护方向成立（部分数据）。
- **未完成**：`partner_edge_frozen`（仅日志 1 条，未落盘）与 `random_swap` 未跑；`mid_A_edge2` 对照未跑。exp22 v2 全量（3 对、同协议）：partner_edge_frozen edge 1.0/soft .67/lat 35.7；random_swap edge 0/soft .01/lat 99；hazard 梯度同向。**本轮只部分复现了 mid_A/no_swap + hazard**；完整对照合并前补跑 `tools/run_exp24.py controls`（约 1 分钟、<100MB）。

### 3.6 回归 / 成本 / 优先级 / 补丁测试（**未跑，如实**）

- **未跑**：`tools/run_exp24.py regression`（baseline bit-exact、determinism/restart、old-state migration、cost_state、priority_check）；`tools/test_patch_copy.py`（产品副本 unittest + 后端往返/旧状态迁移/机制 sanity）。原因：lead 内存闸门（21:44:55 free virtual 5.6GB；21:46 指示 longtail 后收尾、不再起新阶段/新 python）；本机另一 fast-scale 训练进程占用大。**没有 `regression.json` / `patch_test.json` / `logs/product_tests.log`，不要引用不存在的数字。**
- **已做**：`python -m py_compile`（exp24 模块 + 生成到 `patch_work/` 的补丁副本）通过；`tools/run_min.py` 跑通（results/min_repro.json）；`tools/make_suggested_patch.py` 生成 `suggested_patch.diff`（35,780 bytes；新模块 + `field_backends.py` 接线；无产品改动）。
- **成本量级旁证（非正式）**：longtail 15 条轨迹（每条 encode 40 + idle 4800 + 4 次 probe×12 等 ≈ 4,900 tick）总 146.4s → 约 **2.0 ms/tick**（含探针/clone/启动），与产品 128 场 ~1.5–2 ms/tick 同量级；各机制与基线无数量级差异的迹象，但**没有正式同机 baseline vs enabled cost 表**。状态大小理论：OFF 8 数组 ≈141KB（C 131KB + 其余 ~10KB）；启用新数组 +C_init≈131KB、+recent/old_partners≈32KB、+s2/psi2/ou_s2≈3KB → ~307KB（<0.4MB）；**未实测 npz 大小**。
- **优先级（未跑）**：静态确认引擎回复不依赖 p_speak（`engine.py:524-545`），消息总是直接回复；安全路径未改（§2）；filler 显示 idle_med > idle_quiet 的方向；message>med>quiet 最小数值检查待跑 `regression` 的 `priority_check`。
- **参数 hash**：场无训练参数（`param_count=0`）；`engine.py` param hash 只对 runtime 参数（`:164-169,1066-1074`）；新 dynamics 字段不参与；未跑验证但代码路径未改。

---

## 4. 推荐配置 / 合并建议（给 root）

**可以合并（默认 off 的框架，作为实验后端能力）**
- `PlasticFieldConfig`/`PlasticField` drop-in + `field_backends.py` 接线 + 可选状态数组持久化/迁移（`suggested_patch.diff`）；默认全 off、`field_real.py` 不动。**合并前补跑 regression + patch copy 测试 + 产品 tests**。

**建议进实验档（显式开启，非默认）**
- **复习/再提及 rebind（review 窗口）**：`rebind_enabled=True, rebind_eta=0.12, rebind_max=1.0, rebind_min_mass=0.0, rebind_scope="manual"`；需要上层在 review/再编码/再提及事件打开 `write_window` + `rebind_active`；exp24 3 seeds 复现 exp22 方向（弱/中恢复、co-drive 无效、晚 ISI≥早）。若暂时没有 review 事件钩子，先不开启，或只做 `driven` 的小规模多轮验证后再定。
- **旧→新覆盖**：`compete_mode="overwrite", overwrite_eta=0.08, overwrite_floor=0.02, overwrite_topk=1, overwrite_require_recent=True`；依赖上一窗口 recency；旧状态迁移后第一次共现只建 recency、不误压；留实验档。
- **侧抑制**：`compete_mode="inhibit", inhibit_enabled=True, inhibit_eta=0.75, inhibit_gain=1.0, inhibit_theta=0.75, inhibit_w=0.08, inhibit_dominance=False`；只读侧幅度抑制（当前实现会写回 a），留实验档；产品若采用建议再评估纯读出门控（不改 a）版本。
- **per-edge durability**：`hetero_durability="edge_partner", edge_dur_eta=2.0`；**仅 seed0 初步支持**，先 seed1/10 + 多 cue 复跑；作为长尾实验候选，不进默认/不作卖点。
- **`rebind_scope="driven"`（每轮自动）**：仅验证单次新消息共驱→新边增强 + 竞争；多轮自动巩固/首次共现推满弱边风险未验证；如启用先 `rebind_eta=0.02–0.05` 并跑多轮回归。

**留实验 / 不推荐**
- RIF（未触发/未重测）；单 `dur_eta` 异质（exp22 v2 无效）；两档慢迹（本轮 seed0 单调平尾但无叠加收益，仅留代码候选）；`edge_dur_eta=1.0`（过强）；`edge2+s2`（更差）；Ebbinghaus/曲线拟合（永不进产品）；行为层 M6 未做。

---

## 5. 负结果与限制（必须随报告一起读）

1. **长尾非定论**：仅 seed0、n=3；edge2 的平尾是“强+中存活、弱早丢”的分组结果，不是 graded 连续曲线；peak TV 未改善（.22 vs .21）；seed1/10 未跑；tick 仍是分钟级，不是天级；两档慢迹/耐久联合未扫完。
2. **复习增益并非万能**：seed1 T1920 rebind 后边仍被随机 swap 换走；强边增益主要来自 a/s；中等边（hub partner）即使 rebind 也到不了 weak 的 1.2/soft .99；savings 代理弱/不稳定（T_init 3–4 tick 噪声、非 Ebbinghaus 范式），不宣称“节省/巩固”实证。
3. **竞争依赖冻结任务边与 recency**：compete 任务边冻结（隔离随机 swap，与 exp22 v2 同）；自然 swap 下新边可能自己丢；`overwrite` 只在有 old recency 时生效；新值 top-3 不保证；`inhibit` 是幅度抑制（会写回 a），长期漂移/纯读出门控未测；多 token（8 matched）消息上 old/new 关系更复杂，未测。
4. **RIF 未做**：exp22 v2 `rif_events=0`；本轮无 retrieval 条件；不称提取诱发遗忘/再巩固。
5. **filler 配对差异**：weak 自己→放松 vs exp22 的 自己→和；未重跑；且本轮 filler 是全机制 off 基线，未验证新机制开启后的干扰代价（`filler_rec` 未跑）。
6. **controls 仅部分**：仅落盘 mid_A/no_swap ×3 对（rows=6）；partner_edge_frozen 仅日志 1 条未落盘；random_swap / 完整 frozen 未跑；完整因果链引用 exp22 v2。
7. **回归/成本/优先级/补丁副本测试未跑**：没有正式 bit-exact、determinism、state bytes、ms/tick、priority 数值、产品 tests；合并前必须补（方案 §7）。
8. **样本/统计**：seed0 为主 + 少量 seed1/10；n=3–6；无 CI/显著性；test 未用；所有结论仅机制方向。没有真 Qwen/行为层评估；不宣称类人遗忘或 M6 通过。
9. **实现风险**：`PlasticField.step` 是产品 `step` 的副本（上游若改 step 需同步）；`inhibit` 写回 a；`rebind_scope="driven"` 首次共现即推满弱边风险；旧状态→新代码迁移未跑运行测试；补丁仅 py_compile。

---

## 6. 文件与复现

- 代码：`src/field_plasticity.py`（机制模块/drop-in）、`src/exp24_lib.py`（协议/探针/runners）、`tools/run_min.py`、`tools/run_exp24.py`、`tools/analyze_exp24.py`、`tools/make_suggested_patch.py`、`tools/test_patch_copy.py`（未跑）。
- 结果：`results/min_repro.json`、`review.json`、`compete.json`、`filler.json`、`longtail_seed0.json`、`controls_partial.json`、`REPORT_TABLES.md`。**不存在**：`longtail_seed1/10.json`、`filler_rec.json`、`controls.json`、`regression.json`、`patch_test.json`（按 lead 内存闸门中止）。
- 日志：`logs/run_all.log`（review/compete/filler）、`logs/run_longtail0.log`（修正版 longtail）、`logs/run_controls.log`（部分）、`logs/analyze_final.log`。
- 补丁：`suggested_patch.diff`、`patch_work/`（生成副本；可删）；`patch_test/` 未生成（测试未跑）。
- 集成方案：`docs/design/FIELD_PLASTICITY_INTEGRATION_PLAN.md`。
- 复现（内存空闲时）：
  - `python tools/run_exp24.py regression`（bit-exact/确定性/旧状态/成本/优先级；~15s）
  - `python tools/run_exp24.py controls`（完整对照；~1min）
  - `python tools/run_exp24.py filler_rec`（推荐配置下 filler；~45s）
  - `python tools/run_exp24.py longtail 1 mid_A,mid_A_edge2,mid_A_edge2_s2` / seed10（额外 seeds；每条 ~10s ×3 对）
  - `python tools/make_suggested_patch.py && python tools/test_patch_copy.py`（补丁副本测试；~40s，写 `results/patch_test.json`）
  - `python tools/analyze_exp24.py`（重生成 `results/REPORT_TABLES.md`）
- 实现过程中修过两个问题（如实记录）：① 首次 longtail 误把 overrides 传成 `{}`（漏 `mid_A` 的 `swap_p0=.05...`，换手仅 ~6/4800），已 kill 并用修正版重跑（`run_longtail0.log`/`longtail_seed0.json` 为修正版）；② filler weak 配对 `自己→放松` 应为 `自己→和`，已改 `exp24_lib.py`/`run_filler`（含 lag0 probe），但按 lead 指示未重跑，`filler.json` 仍是旧配对。

---

*本报告为 exp24 机制/接入可行性初步验证；数字以 `results/*.json` 与 `results/REPORT_TABLES.md` 为准；未完成项/负结果见 §3.6、§5；合并前补齐 regression/controls/patch tests/seed1-10 长尾。*
