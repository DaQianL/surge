# exp30 fast-field P1：涨落机制完整性、诊断与缺口（2026-12-19）

> **角色边界**（`docs/design/ARCHITECTURE_ROLES.md`）：fast 只做“收到消息/冥想时按输入关联+幅度+注意力召回 token 与相关包”；P1 **不训 MLP、不加载 Qwen、不生成文本、不跑 direct、不改 product/exp31**；CPU-only。
> **P1 交付物**：`src/fast_field_p1.py`（场机制）、`src/p1_extra.py`（长尾/干扰/复习/重启/自主性）、`src/string_coupled_p1.py`（fast+slow 整弦自主 tick + 触发 + 消息竞争）、`src/run_p1_diagnostics.py`、`src/run_p1_coupled_diagnostics.py`、`src/p1_restart_crossproc.py`；`results/p1_diagnostics.json`、`p1_trajectories.json`、`p1_coupled_trigger.json`、`p1_coupled_traj.json`、`p1_restart_crossproc.json`；`P1_COUPLING.md`（耦合/触发细节）、`P2_PLAN.md`。
> **P1 验收**：root 已于 12:25 左右通过耦合/触发结果（quiet 8.33/1000t、med 65/1000t、raw 两极、重启 sha 一致等）；**但本文件如实列出未达/负结果/PENDING，不因耦合通过而宣称全部涨落机制完成**。2026-12-19 12:20 用户“之前说涨落机制欠缺的东西别忘了补”的欠账逐项见 §2。

## 1. 数据与泄漏（先修）

- `build_field_items.py` 重跑（exp25 `train_mix` 自然 reservoir 6k + `synth_plus` 短/长史 + 自建短史年龄池 380；不引用已删 exp29 pkl/exp26 caches）：
  - 去泄漏前：`stage_a→probes` **pair 4**、**current 76**；去泄漏后：**pair_overlap_after={}、current_overlap_after={}**（对 probes/synth/natural/**fact_long** 全部 0）；stage_a 4380→**4304**；`logs/build_field_items.log`、`data/field_stats.json` 记录。
  - 最终池：stage_a 4304、stage_b 3200、natural 6000、dev 192、eval probes35/synth32/natural96/fact_long64；节点=对话内去重历史 token 类型（开放词表；eval 事实 token 即使训练未见也会成为节点）；tok_emb 35,759×2048 冻结 Qwen 输入 embedding。
  - **fact_long 仅诊断**：与训练 row-level 0 重叠，但 known 模板/词重叠，不作主判定、不与旧污染口径比。
- 标签：`fact`（fact/aliases 命中，2×）、`rel`（事实句 ±6 token 内容词 + gold 相关内容，1×）、`pos=fact|rel`、`old`（old_fact）与其余=负；自然行弱标签（gold∩历史，4725/6000 行有正例）。

## 2. 机制完整性矩阵（对照用户 12:20 欠账清单；✅达标 / ⚠️部分 / ❌未达 / PENDING）

| # | 欠账项 | 实现 | P1 诊断结果 | 判定 |
|---|---|---|---|---|
| ① | **幅度-频率/重组**：低幅→更高 swap；OU/噪声；hazard 随 a/s 梯度；显式规则（−βa·avg(a)+proximity），no_swap/fixed/random/frozen-edge 对照 | `fast_field_p1._apply_swap`：`logp=log p0+log p_close −βa·½(a_i+a_j) −βs(s_i+s_j) −γdeg(deg_i+deg_j) + assoc_factor + dur_gate·½(log dur_i+log dur_j)`；`swap_mode=random` 为均匀对照（忽略 a/s/deg/prox）；`swap_p0=0` 为 frozen/no_swap；OU 噪声每 tick；`a` 软饱和 | longtail 5 seeds：`swap_off` 0 swaps、边保留 1.0 全 lag；`swap_explicit` 68.8 swaps、低幅 bin loss .041 > 高幅 bin .0205（**约 2×，但中段非严格单调：.027/.034/.021**）；`swap_random` 3710 swaps、retention 乱（weak 高/strong 低）→ 显式规则显著抑制高 a/高 s 边；hazard_a 4 分位见 JSON；无固定/冻结边对照（用 swap_off 代替）；`no_attention` 未做 | ⚠️ 规则级成立（高幅/高 s 保护、低幅先掉方向）；**早降+平尾未出**；hetero 弱；`no_attention` PENDING |
| ② | **输入关联 + 相关词完整包**：OOV 软投影/全词表驱动；多跳/C 注意力；别名/属性/时间/地点/关系词 | `cue_association`（cos+exact+age/role）+ `C` 扩散 + `assoc_C`；节点开放词表（事实 token 必为节点）；`rel` 标签覆盖属性/关系词；`bundle`/`bm` | 真实 items（占位头，**非 P2 性能**）：`match` 分箱→正例率 probes 0.058→0.172（末箱）、0.197（次末）总体上升但顶箱回落；synth/natural 非单调；占位 top-8 precision .12–.16，fact 召回 .076–.135；`rel` top-k 仅随 P2 评估补报；**关联/包召回要 P2 召回头学习** | ⚠️ 结构与软驱动具备；**召回质量 PENDING→P2**；OOV：eval 全部 cue/nodes 都在 tok_emb 子表（`cue_oov_tokens_total=0`），跨全词表 OOV 软投影仅设计（未测未知 token） |
| ③ | **干扰/竞争/覆盖/RIF**：overwrite/侧抑制/old→new intrusion + 不相似/强/相似干扰 + cue-only RIF；测“忘”和“错” | overwrite（co-drive cue+new 压 old 边）、inhibit（cue-only 时旧伙伴幅度抑制）、`recent/old_partners` 窗口、rebind；干扰=filler/competitor drive | **overwrite ✅**：C_old .70→**.0272**（ratio .039），old a 1.210→**1.126**，old rank 2→**5**，new rank 1；**inhibit ✅**：C 不变(.70)、old a→**.606**（−50%）、old rank 5、new rank 1；both：old a **.613**、C_old .027；**干扰 ❌**：240 tick 下 `filler_unrelated`/`filler_competitor`(北京, cos .474) 的边保留均 **1.0**、swaps 0；仅残余 a_partner_end .358→.690/.711（C 扩散的“预热”而非遗忘代价）；RIF 未做；filler 末脉冲距探测仅 8 tick（未满足 clean ≥60–70） | 覆盖/侧抑制 ✅；**干扰代价 ❌**（与 root 12:21 观察一致）；RIF/clean filler PENDING |
| ④ | **异质耐久/长尾**：per-edge durability 先验（真实共现/频率/返回间隔）或两档慢迹；480/960/1920/4800 多 seed；单 dur_eta 不够 | 节点级 `dur_mult`（初始度 z）+ `hetero_durability` 在 bond 交换选伙伴时按 `exp(−η·z(log C_init))` 加权（接 exp24）；`traded_init` 记录被交易边的初始 C | 5 seeds lags 0/60/180/480/960/1920/4800：explicit retention strong 1.0→.8→.4→.2→.2→.18→0；medium 1.0→1.0→.69→.42→.29→.20→.09；weak 1.0→.8→.2→0→0→0→.44（>1/回弹来自换手重连，不是保留）；**无早降+平尾**；hetero：swaps 20.6（vs explicit 68.8），`traded_init_mean` .068 vs .0715（略微更偏弱边，方向弱），hazard_a 高幅 bin .0064 vs 低幅 .0256（更陡），retention 噪声大（weak 4800=2.76 为 reattachment）；**先验仍是度/边强启发式，非真实共现/频率/返回间隔**；单 dur_eta 的两档慢迹未做（two-slow 属 exp24 可选，未接） | ⚠️ 机制存在、弱支持；**长尾候选未达**；hetero 仅候选；真实先验/两档慢迹 PENDING |
| ⑤ | **复习/间隔/savings**：复习=边级再绑（co-drive 无效）；早/晚 ISI × retention；真 savings；Ebbinghaus 事后对照 | rebind（driven/manual；仅 review 窗口开）；`review_spacing`：none/codrive early/late/rebind early/late，T=120 probe | **复习=边级再绑 ✅**：none/codrive 边 .1→.1（0 gain）；rebind 边 .1→**1.0**（gain .9，12 events）；probe partner−max distractor .033/.066→**.071**；codrive-only 无效；**spacing**：rebind early(isi10)/late(isi50) 在 swap off、T=120 都保持 1.0 → **未测出间隔效应**（无遗忘动力参与）；**真重学 savings 未实现**（旧 3/4 tick 代理不算）；Ebbinghaus 未做 | 边级再绑 ✅；spacing/savings/Ebbinghaus **PENDING**（需 swap/长时程 + 真重学范式） |
| ⑥ | **controls/指标**：no_swap/fixed/random/frozen-edge/no-slow/no-attention；force_drop 断崖 vs graded；soft_recall 饱和非主；clean filler | swap_off/swap_random/quiet_no_swap/med_neutral_slow/med_fast_med_off；`soft_recall` 仍记录但饱和 | `swap_off`/`quiet_no_swap` swaps 0；`swap_random` 3710 swaps；`med_neutral_slow` a .581/raw .466 vs med 1.591/.997；`soft_recall` 全 0.999–1.0（**饱和，不作主指标**；主用 edge_kept/rank/a−distractor gap/hazard/候选）；`force_drop` 未做；no-attention 未做；filler 非 clean；no-fixed-edge 只做 no_swap | ⚠️ 主要对照有；force_drop/no-attention/clean filler PENDING；soft_recall 饱和如实报 |
| ⑦ | **自主性/竞争**：无消息自主 tick；冥想=关联重合/相位自抬升；quiet vs med；消息 vs 自思软竞争；p_speak/候选 vs 发送/链长冷却 | `string_coupled_p1.py`：slow 黑盒（exp31 只读）+ slow_mod 6 软乘子 → fast；自主 tick；p_speak 陡峭显著度 raw；软耐火/链预算/软采样；消息-自思 logistic 竞争 + 软 drive/延迟；`message_echo` 衰减 | 见 `P1_COUPLING.md`：quiet raw .0197/high_conf .991/mid 0、**8.33/1000t**、chains 1.0/1；med raw .9825/mid .0067、**65/1000t**、chains 3.55/max5；auto .9415、64.2/1000t；seeded raw .0827、**14.88/1000t（1.79×quiet）**；after-message raw .680（t0 .898→t8 .556 衰减）、**4/27**；消息竞争 P_msg .978/.910/.697（quiet）与 .960/.844/.550（med），P_self 非零、delay 1–1.5；slow_mod→fast：quiet a .255/p .0588 vs med 1.591/.9965 vs neutral .581/.4655；quiet swaps [7,3,0] > med 0；no_swap 0；**重启同进程+跨新进程 sha 完全一致**（`cf26db…`） | ✅ 自主 tick/冥想/竞争/触发/慢调制/重启（P1 验收通过）；**候选≠实际发送**（P2+）；fast→slow 反馈未接；真实发送链/链内重复/发散 PENDING |
| ⑧ | **持久化/重启、软 gate 两极、泄漏=0、无硬阈值/clip** | fast `state_dict/load/clone`（含 RNG）；coupled 含 slow state+耦合 RNG+logs；`effective_gate=σ(gain·logit)`；P1 占位 raw_p；`restart` 同进程+跨新进程 | fast：`swap_off`/`swap_on`（swaps=1）**all_exact_equal=True**、max diff 0、RNG/swap_log equal；coupled：in-process 2 schedule + cross-process（sha `9423b331…`→`cf26dba5…` 两端一致）；**软 gate**：占位头 raw high_conf .39–.52、mid .20–.26，eff(gain=3) high_conf .77–.83、mid .063–.096；gain scan [1,2,3,4,8]→high_conf ↑、mid ↓（gain8 .91–.94 / .024–.034）；**这是锐化分布，不解决排序/校准**；真实 items raw ECE .293/.350/.342、Brier .270/.354/.326（占位头差）；`D vs D_shuf` 占位头 **≈无差**（probes eff_pos .521 vs .553/.546；synth .225 vs .231/.242；natural .440 vs .451/.460）| 重启/泄漏/无硬阈值（概率无 clip；a 仅数值 `.clip(max=6.0)`、logit eps 防 log0；未用于概率截断）✅；**软 gate 只完成接口+分布诊断，判别/校准由 P2 召回头负责**；D_shuf 占位无效如实报 |

## 3. 受控机制诊断数字（`results/p1_diagnostics.json`，CPU 179s，无 Qwen/无 MLP）

### 3.1 再绑（cue-partner 复习；none / codrive / rebind_driven / rebind_manual；20 encode + 10 idle + 12 review + 30 idle + probe 20）
| 臂 | 边 encode 后 | 边 review 后 | edge gain | probe partner−max distractor | rank(non-cue) | soft_recall |
|---|---:|---:|---:|---:|---:|---:|
| none | 0.10 | 0.10 | 0.0 | 0.0328 | 1 | 0.9999 |
| codrive（只共驱不写边） | 0.10 | 0.10 | 0.0 | 0.0655 | 1 | 1.0 |
| rebind_driven | 0.10 | **1.00** | **+0.90**（12 events） | **0.0714** | 1 | 1.0 |
| rebind_manual | 0.10 | **1.00** | +0.90（12 events） | 0.0714 | 1 | 1.0 |

→ 复习必须边级再绑；co-drive-only 边不增；probe 上 partner 幅度高于最大干扰 0.033→0.071（约 2.2×），但 soft_recall 饱和不可作主指标。

### 3.2 覆盖/侧抑制（old→new；C0 cue-old .70、cue-new .10；encode old→encode new→probe cue）
| 臂 | C_old before→after new | C_old ratio | C_new | probe new a | probe old a | new rank | old rank | events |
|---|---|---:|---:|---:|---:|---:|---:|---|
| base | .70→.70 | 1.0 | .10 | 1.273 | 1.210 | 1 | 2 | 0/0 |
| overwrite | .70→**.027** | **.039** | .10 | 1.277 | **1.126** | 1 | **5** | 20/0 |
| inhibit | .70→.70 | 1.0 | .10 | 1.192 | **.606** | 1 | **5** | 0/20（delta 3.20） |
| both | .70→**.027** | .039 | .10 | 1.276 | **.613** | 1 | **5** | 20/20 |

→ “忘”（C_old 压到 3.9%）与“错/旧值侵入”（old 幅度被侧抑制压 −50%，rank 5）都可测；new 稳居非 cue 第 1；这是机制级，不是 P2 召回质量。

### 3.3 干扰/竞争（2 对 + 5 干扰/竞争词，M=7–9；4 seeds；240 tick；competitor=北京，cos 0.474）
- 4 臂 `edge_kept_frac_mean` 均 **1.0**、swaps_mean **0.0**；`a_partner_end_idle`：quiet_med .358、quiet_nomed .392、filler_unrelated **.690**、filler_competitor **.711**（残余幅度被 C 扩散抬高）；probe partner a 1.147→1.173、rank(non-cue) 1.0。→ **未观察到干扰导致的边遗忘代价**；小场 bond swap 在“单对/共享 filler”拓扑下无法交换（冲突条件全失败），filler 末脉冲距探测 8 tick 不合 clean 要求；**如实记为未达/PENDING**。

### 3.4 长尾/异质耐久/swap 规则对照（5 seeds；lags 0,60,180,480,960,1920,4800；3 对 strong/medium/weak C0 .90/.55/.25；encode 关 swap）
| 臂 | swaps mean | traded_init mean | 低 a–高 a hazard 4 分位 | retention 60→480→1920→4800 (strong/medium/weak) |
|---|---:|---:|---|---|
| swap_off | 0 | — | 0/0/0/0 | 1/1/1 → 1/1/1 → 1/1/1 → 1/1/1 |
| swap_explicit | 68.8 | .0715 | **.0411/.0274/.0342/.0205** | (.8/.1/.8)→(.2/.42/0)→(.18/.20/0)→(0/.09/.44) |
| swap_random | 3710.4 | .0747 | .0070/.0352/.0282/.0909（高幅反而最易掉，因随机不看 a） | (.2/.2/.4)→(0/.33/.2)→(.32/.29/.72)→(0/.2/1.16) |
| swap_explicit_hetero | 20.6 | **.0680** | .0256/.0064/0/.0064 | (1/1/1)→(1/1/1)→(.6/.6/.6)→(.42/1.15/2.76) |

→ **swap 因果对照成立**：swap_off 全保留；随机 swap 把边打散且无 a 保护；显式规则低幅先掉（~2× 高幅）但中段非单调；hetero 选的被交易边初始 C 略低（.068 vs .0715，弱），retention 高噪声/reattachment（>1）→ **长尾早降+平尾未出**；`dur_eta`/durability 先验非真实共现/频率/返回间隔。

### 3.5 复习间隔 / 边级再绑（T=120，swap off）
- none / codrive_early / codrive_late：`edge_kept_at_T120` 0.10、gain 0；rebind_early(isi10) / rebind_late(isi50)：**1.00**、gain +0.90；probe gap .0281–.0282。→ **spacing 效应未测出**（无 swap 时边不衰减）；早/晚 ISI 无差异；savings 未做。

### 3.6 自主 idle / 冥想扫描（3 对场景，swap off；med_I ∈ {.15,.6,1.5}；60 tick；4 seeds）
| med_I | 臂 | a_partner after enc | t=10 | t=20 | t=60 | edge kept t60 | swaps |
|---:|---|---:|---:|---:|---:|---:|---:|
| .15 | med_on / off | 1.4985 | .840 / .8377 | .573 / .567 | .400 / .392 | 1.0 | 0 |
| .6 | med_on / off | 1.4989 | .8487 / .8378 | .596 / .568 | **.4199** / .3404 | 1.0 | 0 |
| 1.5 | med_on / off | 1.5012 | .8772 / .8421 | .6695 / .5796 | **.5815** / .3586 | 1.0 | 0 |

→ 冥想对相关 token 幅度有**可测抬升**（但弱，med_I=.6 时 t60 +0.080，med_I=1.5 时 +0.223；边缘无换手时边保留均 1.0，故无“保留差异”）；绝对“超过编码峰值”不成立（衰减主导）；quiet vs med 换手在整弦自主 tick 中成立（§P1_COUPLING：quiet [7,3,0] vs med 0）。独立消息-自思竞争（受控 6 seeds）：P(msg wins global) .9764、partner .9676、cue node .9961；a_msg_partner 1.21 vs a_self_partner .81。

### 3.7 真实 items：占位头（**非 P2 性能**）、幅度/关联分箱、冥想、D vs shuffle
| 集 | 节点 | raw high_conf | raw mid | eff(gain3) high_conf | eff mid | eff_pos | eff_neg | raw ECE/Brier | 占位 top8 precision / fact recall |
|---|---:|---:|---:|---:|---:|---:|---:|---|---|
| probes35 | 3,415 | .394 | .259 | .767 | .096 | .521 | .350 | .293 / .270 | .121 / .076 |
| synth32 | 907 | .462 | .206 | .817 | .079 | .225 | .371 | .350 / .354 | .145 / .135 |
| natural96 | 5,734 | .519 | .197 | .828 | .063 | .440 | .398 | .342 / .326 | .160 / — |

- 幅度分箱→正例率：probes .135/.135/.142/.107/.127/.097（无单调）；synth .199/.146/.272/.298/.199/.138；natural .127/.141/.137/.130/.151/.116（**占位头下无高幅→高召回**，属 P2 要学的映射）。
- 关联 `match` 分箱→正例率：probes .058/.088/.093/.135/.197/.172（整体上升、顶箱回落）；synth .179/.192/.338/.238/.166/.138（非单调）；natural .070/.167/.195/.185/.099/.086（中段高）。→ 输入关联有信号但非线性，需 P2 学映射。
- 冥想（10t）`med_lift_pos`：probes +.0160、synth +.0154、natural +.0163；cue_vs_idle_pos +.032/.054/.035；消息后自思竞争 p_msg_wins_pos .507/.562/.510（真实消息的 field_match 弱；受控场 .97+，说明竞争公式对真实问法需 P2/特征校准）。
- **D vs shuffle（占位头）**：probes eff_pos own .5207 vs cue_shuf .5528 / field_shuf .5457；synth .2249 vs .2311/.2423；natural .43997 vs .45075/.46032 → **≈无差**（占位权重不依赖 cue 条件；与 P1 预期一致，**P2 召回头负责**）；top8 same rate own vs cue_shuf：probes .457、synth 0、natural 0（top8 集合变但未偏向正例）。
- `cue_oov_tokens_total=0`（eval cue 均在 tok_emb）；`raw_p_cal` 仅作占位基线，不是 P2 结果。

## 4. 负结果与 PENDING（不静默跳过）

1. **D vs 错历史**：P1 占位头 ≈无差（§3.7）；P2 召回头必须修复（own≫shuf；见 `P2_PLAN.md` / `P2_REPORT.md`）。
2. **干扰代价**：未达（边保留 1.0，swap 0；filler 非 clean、小场拓扑）；RIF 未做；clean filler（末脉冲距探测 ≥60–70）重跑留 P2/P3。
3. **长尾早降+平尾/异质耐久**：未达；hetero 只弱支持；先验非真实共现/频率/返回间隔；两档慢迹/two-slow 未接；小场 M=9 的 reattachment 使 edge_kept>1（已注明）；单 seed 只能候选。
4. **spacing/savings/Ebbinghaus**：未做（仅边级再绑验证）；真重学范式未实现；Ebbinghaus 只可事后对照，不拟合。
5. **controls 缺项**：`no_attention`、`force_drop`（断崖 vs graded）、`partner_edge_frozen`、`fixed/random` 边权重对照（random swap 部分替代）、no-slow 已做（neutral）、no-swap 已做；soft_recall 饱和不作主指标。
6. **冥想自抬升**：幅度上仅弱抬升（med_I=.6 t60 +.080；1.5 +.223），不超编码峰值；整弦耦合下 slow_mod 的 gain/trigger 主导（med a 1.59 vs neutral .58），fast 冥想项贡献小（1.535→1.591）；quiet>med 换手成立。
7. **噪声/涨落**：OU 噪声每 tick 存在并用于重启 RNG 检验；未单独做“noise=0 vs noise>0”因果对照（PENDING）；未做“幅度=频率正相关”拟合（只有 swap 规则级低幅先掉方向）。
8. **输入关联**：真实 items 的占位 match 分箱非单调；OOV 全词表软投影仅覆盖已存 tok_emb（eval 无 OOV）；P2 用可学 MLP + embedding 投影改进。
9. **p_speak/触发**：raw 分布两极但**无真值校准（ECE/Brier）**；候选非实际发送；链内重复/发散、发送冷却、fast→slow 反馈、slow→fast 可学映射均 PENDING（P2/P3）。
10. **内容探针**：仅 top-8 幅度 Jaccard/pos 保留（.778/.778/.833–1.0）；无“同内容不同 slow 的生成保持”（需 Qwen，P2 后 direct 阶段）。
11. 数值边界：概率无 clip/硬阈值；`a` 有数值上限 `.clip(max=6.0)`、s `.clip(max=5.0)` 与 log/logit eps 防数值溢出，不参与决策阈值；软链预算/耐火均严格 >0。
12. 规模：受控场景 M=6–9、真实 items 仅 eval 集；自建年龄池 380 仅覆盖 age 类型；与 exp15/26 训练数据不同（旧数据已清），不作严格对照；n 小、无置信区间（除 P2 配对 bootstrap）。

## 5. 复现

```powershell
cd D:\SurgeMind\experiments\exp30_fast_field_recall
$py = D:\SurgeMind\.venv\Scripts\python.exe
$env:PYTHONIOENCODING='utf-8'; $env:TOKENIZERS_PARALLELISM='false'
& $py -X utf8 -u src\build_field_items.py             # ~25-50s; leak pair/current all 0
& $py -X utf8 -u src\run_p1_diagnostics.py            # ~180s CPU; results/p1_diagnostics.json
& $py -X utf8 -u src\run_p1_coupled_diagnostics.py    # ~24s CPU; results/p1_coupled_trigger.json
& $py -X utf8 src\p1_restart_crossproc.py --phase pre
& $py -X utf8 src\p1_restart_crossproc.py --phase post
```
P2 召回头：`P2_PLAN.md` / `P2_REPORT.md`（另附）；全程未加载 Qwen、未训练 Qwen、未改 product。
