# 涌现遗忘 v2 · 结论简报（边级再绑 + 旧新竞争；给 root / 2026-12-18 21:40）

> 完整报告：[experiments/exp22_emergent_forgetting/REPORT_V2.md](../../experiments/exp22_emergent_forgetting/REPORT_V2.md)；原始结果 `.../v2/results/*.json` + `REPORT_TABLES_V2.md`；代码 `v2/src/v2_lib.py`、`v2/tools/run_v2.py`、`analyze_v2.py`；清单 `.../v2/MANIFEST_V2.json`。
> 边界：**未改 product / v1 文件**；v2 只在 `v2/` 内做**实验性 subclass**。n=3 对（review/compete/longtail）或 6 对（filler）、**dev seed0、单 seed、无 held-out/CI**；最长 4800 tick（非天级）；**探索性机制验证，不是效应量定论**。无 FSRS/幂律/曲线公式；Ebbinghaus 仅事后定性；savings 仅为弱代理。

## 1. 一句话
**在 v1 的 `mid_A`（`swap_p0=.05, swap_gamma_deg=.35, swap_beta_s=1.5`）上，v2 用两个实验性边级机制补上了 v1 的两个缺口：① 复习时共激活 Hebbian 回写 `C[cue,partner]`（`RebindField`）能把弱/已丢的伙伴边从 .39/.715（或 0）重建/加强到 1.0，恢复 edge/peak/top5/soft/再激活延迟，并给出“晚 ISI ≥ 早 ISI”的间隔效应方向；co-drive-only（不再绑）无效。② 旧→新竞争 `CompeteField`：anti-Hebbian 压旧边（overwrite，C_old 1.0→.20）与侧抑制（inhibit，边保留但 old peak/rank 被压）都产生明确旧值下降/新值占优；RIF 回取时旧边 .20→.14（机制触发），但行为 RIF 弱/混合。③ 干扰代价（clean ≥70 tick）：quiet idle 最差、强新消息有结构+行为代价、不相似 filler 在 760/960 有行为代价（无额外边丢）。④ 长尾仍为负：单 `dur_eta` 调大（3.0）更快崩、调小（0.5）较慢但 4800 仍归 0，默认 1.5 平台+随机重建非单调 → 需多时间尺度/边级耐久；两档慢迹未实现。⑤ savings 代理不敏感（初始 3–4 tick 天花板），需真正再学范式。⑥ controls 复现 v1：partner_edge_frozen 基本恢复、random_swap 崩、hazard_by_a 仍随幅度递减。**

## 2. 关键数字（dev seed0；review/compete/longtail n=3，filler n=6）

### 2.1 复习/再绑（3 对均值；早 ISI .25T / 晚 .75T；review=重驱 cue+partner ext=3.0×12）
| T | none edge/peak/soft/lat | codrive@.25 | codrive@.75 | **rebind@.25** | **rebind@.75** |
|---|---|---|---|---|---|
| 480 | .67/.75/.34/68.0 | .67/.83/.35/67.7 | .67/.85/.35/66.3 | **1.00/1.04/.78/36.0** | **1.00/1.07/.84/5.3** |
| 960 | .67/.85/.39/67.0 | .67/.81/.35/67.7 | .67/.82/.35/67.7 | **1.00/.99/.75/36.0** | **1.00/1.05/.80/36.0** |
| 1920 | .33/.79/.32/68.7 | .67/.82/.41/68.3 | .67/.77/.37/67.7 | .67/.79/.35/68.3（弱对早复习边又丢） | **1.00/.99/.76/35.7** |

- 相对 none（晚 .75）：T480 Δpeak +.33 / Δsoft +.50 / Δlat −62.7；T960 +.19/+.40/−31.0；T1920 +.21/+.44/−33.0；edge .33–.67→1.0。
- **co-drive-only 几乎无效**：T960 Δpeak −.04 / Δsoft −.05；弱对边仍 0、soft .01–.05、延迟 99；强边 C=1.0 时 rebind=codrive（gain 0）。
- **逐对机制**：强 自己→我觉得 C=1.0 全程保留，rebind 无增量（gain 0），co-drive 靠 a/s 小幅提 peak/降延迟；中 情绪→和 C .715→1.0（gain .285），soft T480 .54/T960 .41/T1920 .30（codrive 仅 .02–.23、rank 11–42、延迟 99）；弱 焦虑→不知道 C .39→1.0（gain 1.0），edge 1.0、soft .99、延迟 3–4、peak 1.10–1.21（none/codrive 边 0、soft .01–.16、延迟 99）。
- **晚−早（rebind）**：T480 +.04 peak/+.06 soft/延迟 −30.7；T960 +.06/+.04/0；**T1920 +.21/+.41/−32.7、edge .67→1.0**（早复习重建边 480→1920 又被 swap 掉）→ 间隔效应方向成立；co-drive-only 的晚−早不一致（+.02/+.01、+.01/0、−.05/−.04）。
- **savings 代理弱/负**：T_init 3/4 tick；T960 none sav_t1.0 .556 vs rebind .333；area4_ratio none 1.16–1.27 vs rebind 1.23–1.32（略高但 n=3 噪声大）→ 不宣称 savings 增益。

### 2.2 旧→新竞争 / RIF（3 对：自己/情绪/焦虑，old=top1、new=top2；冻结两任务边；t_new=240；retrieval=600；L480/960/1920 均值）
| arm | C_old | old_peak | old_rank_med | new_rank_med | new_top3 | margin_rank |
|---|---|---|---|---|---|---|
| additive | 1.00 | .97/.97/.97 | 4/6/3 | 5/8/7 | 0 | −1.0/+0.3/−1.3 |
| **overwrite** | **.20** | **.73/.75/.67** | **12/22/40** | 4/5/6 | 0（top5 有） | **−5.7/−18.7/−30.7** |
| **inhibit** | 1.00 | **.57/.52/.51** | **114/124/125** | 5/7/6 | 0 | **−84/−112.7/−97.7** |
| additive_retrieval | 1.00 | 1.01@960/.93@1920 | 3/5 | 4/11 | .33/.33 | −2.0/+3.3 |
| **overwrite_retrieval** | **.14** | .71@960/.65@1920 | **31/43** | 4/4 | .33/0 | **−26.7/−34.7** |

- `overwrite`：cue+new 共驱 20 tick 把旧边 1.0→.20（old_c_loss .80/run）；old peak↓、rank 22–40、top3 0、新值占优 → **强旧→新覆盖/干扰代价**。
- `inhibit`：边仍 1.0，但 cue-only 时新值活跃→侧抑制旧幅（probe 每对 12 次）：old peak .97→.51–.57、rank→114–125、top3 0 → **读出层干扰**；additive old 保持、new 不进 top3。
- **RIF**：additive_retrieval ≡ additive（无 RIF，旧边 1.0）；overwrite_retrieval 回取使 C_old .20→**.14**（10.7 events/run、ΔC .06），行为 old peak .75→.71、rank 22→31、new rank 5→4；逐对 2/3 变差（自己 .79→.69/r22→31；焦虑 .70→.59/r31→79）、1/3 改善（情绪 .75→.85/r16→9）→ **机制级 RIF 触发，行为级弱/混合**。
- 注：首跑 `stage_compete` 漏传 `retrieval_t=600` 导致 RIF 臂无回取、`rif_events=0`；**已修并重跑 compete**（RIF=0 是调用 bug，不是机制负结果）。任务边冻结是干预控制（restores 2.7–7/run）；未冻结时新边会被随机 swap 换走（首版 smoke：C_new 1→0），故主竞争实验冻结任务边。

### 2.3 Filler/quiet/强新消息（6 对；**L480 filler_unrelated 距末脉冲仅 10 tick，已标*不作结论**；clean: L240/L760/L960）
| arm | L760 edge/peak/soft/lat | L960 edge/peak/soft/lat | swaps/run |
|---|---|---|---|
| idle_med | .50/.76/.32/68.3 | .50/.79/.36/67.8 | 687 |
| **idle_quiet（med=0）** | .17/.54/.01/99.0 | **.17/.56/.02/99.0** | **2290** |
| **filler_unrelated** | .50/.74/** .19**/**83.2** | .50/.73/**.19**/**83.2** | 524 |
| **filler_strong（240–259 单次 6 词）** | .50/.77/**.23**/**83.3** | **.33**/.73/**.20**/**83.5** | 599 |

- quiet idle：swaps 3.3×、960 edge .17 vs .50、soft .02 vs .36、延迟 99 → 静置非惰性（a/s 塌→β 保护弱+几何更近→swap 级联+低基线）。
- 不相似 filler（clean 760/960）：无额外边丢（edge 同 .50）但 soft .19 vs .32/.36、延迟 83 vs 68 → **行为干扰代价**；L240 edge .83/soft .58 略高（近期脉冲残留），干扰在中后期显现。
- filler_strong：960 edge **.33 vs .50**（多丢 1/3 目标边）、soft .20 vs .36、延迟 83.5 vs 67.8；480/760 延迟也更差 → **强新消息结构+行为双重干扰代价**。
- 纯“相似 vs 不相似 filler”在 clean timing 下未重跑（v1 的相似特异代价仍未证）；v2 用旧→新竞争来建模竞争。

### 2.4 长尾/耐久（3 对；lags 0/480/960/1920/4800；n=3）
- `mid_A`（dur_eta=1.5）：edge 1.00→.67→.67→.33→.67（**非单调**：中边 1920 被换走、4800 又被某次 bond swap 随机重建；强对 1/1/1/1、弱对 0/0/0/0），soft .44→.34→.39→.32→.31。
- `dur_eta=3.0`：edge 1.00→.33@480→**0@960** 后保持 0；soft .70→.35→**.02/.02/.03**；swaps 6114（1.9×）→ **更快崩**。
- `dur_eta=0.5`：edge 1.00→1.00→.67→.33→**0**；soft .37→.64→.34→.08→**.01**；swaps 2374 → 较慢但最终也归 0。
- **没有“早降+长尾”**；单 `dur_eta` 是单阈值/单时间尺度：调大→早崩，调小→晚一点崩；需多时间尺度慢迹/per-edge 耐久（两档慢迹 subclass 未实现，如实标未完成）。strong 对 4800 保留（peak .93）；中/弱 480–1920 内丢边。未跑天级。

### 2.5 核心因果对照（3 对，lags 0/480/960）
| arm | edge@960 | peak@960 | top5@960 | soft@960 | 延迟@960 | swaps | broken |
|---|---:|---:|---:|---:|---:|---:|---:|
| mid_A | .67 | .85 | .33 | .39 | 67.0 | 711 | 1/3 |
| no_swap | **1.00** | .83 | .33 | .35 | 67.3 | 0 | 0/3 |
| **partner_edge_frozen** | **1.00** | **.97** | **.67** | **.67** | **35.7** | 783 | 0/3（restore 3） |
| **random_swap** | **.00** | .61 | .00 | .01 | 99.0 | 940 | 3/3 |

- hazard_by_a：mid_A [.2–.4 .0073, .4–.6 .0037, .6–.8 .0028, .8–1 .0013]；random 平（.0084/.0042/.0040/.0043）；受保护边 11/8449=.0013 vs 全体 ~.003 → 与 v1 一致，因果链未被 v2 机制破坏。

## 3. 是否需要改产品场（核心回答）
- **只接“早期/中期遗忘 + 选择性保护”**：v1 的 config 候选 `mid_A`（`swap_p0=.05, swap_gamma_deg=.35, swap_beta_s=1.5`）仍可用，**无需改代码**（需把 γ/βs 通过 dynamics 传入；v2 未改 product）。
- **要复习/间隔效应**：**需要新增边级共激活可塑性/再绑**（`RebindField` 的 C 回写；η≈.12/tick、cap=1、review 窗口 12 tick 共驱；产品 `field_real` 当前只有 swap 改 C，无 Hebbian 写回）→ 需改产品场/加实验层；**不是曲线公式**。
- **要干扰/旧→新竞争/RIF**：**需要新增竞争规则**（anti-Hebbian 压旧边 comp_eta≈.08；或侧抑制 inhibit≈.75；RIF 回取弱化约 .06·gate）；产品当前无竞争/覆盖机制 → 需改场。
- **要小时–天级长尾**：**单 λs / 单 dur_eta 都不够**（v1 单 λs 拉长只是延后/拉散；v2 dur_eta 调大更快崩）；需多时间尺度慢迹或边级耐久分布 + 更慢有效换手率/tick_seconds 对齐；两档慢迹本轮未实现，下一步。
- **savings**：当前 proxy 不可用；需真正重学范式；不宣称。
- **产品接入前必须**：多 seed/held-out、512/sparse 场、优先级/自燃/主动搭话/持久化回归；当前只是 dev seed0 n=3–6 机制证据。

## 4. 未解决 / 下一步
1. 两档慢迹/per-edge durability subclass（实验性）+ 多 seed/held-out，检验能否“早降+长尾”；天级用外推/小样本，别 CPU 硬跑。
2. RIF 加强（更强/多时点回取、多个 retention、不同 comp 强度）与 per-pair 一致性；当前仅 2/3 对方向。
3. 真正 savings 范式（重学至标准/固定试次节省）替代 T_init=3 tick 代理。
4. 相似 vs 不相似 filler 在 clean timing（≥70 tick）下的特异性对照；旧→新覆盖与自然 bond swap 的交互（不冻结任务边时的竞争）。
5. 把 `RebindField`/`CompeteField` 的规则并入产品候选（需改场）前，先做配置/门控设计（只在 review/新消息窗口写，避免持续污染/灾难遗忘）并做产品回归。

## 5. 文件
- 报告：`experiments/exp22_emergent_forgetting/REPORT_V2.md`；本简报 `docs/design/EMERGENT_FORGETTING_FINDINGS_V2.md`；表：`v2/results/REPORT_TABLES_V2.md`、`summary_v2.json`；清单：`v2/MANIFEST_V2.json`。
- 代码：`v2/src/v2_lib.py`（RebindField / CompeteField / probe_single / probe_dual / run_review / run_compete）；`v2/tools/run_v2.py`、`analyze_v2.py`；日志 `v2/logs/run_v2.log`、`compete_rif_fix.log`。
- 结果：`v2/results/{review,compete,filler,longtail,controls}.json`；v1 原文件未动。
- 内存闸门记录：21:18:29（free virtual 5,985MB<6GB）与 21:24:09（6,039MB<7GB）两次因 slow-v2 训练 private 12.4GB 暂停并 kill；21:26:15 恢复后完成；v2 进程 <50MB；未占 GPU。
