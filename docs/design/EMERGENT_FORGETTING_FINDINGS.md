# 涌现遗忘 · exp22 结论简报（给 root / 2026-12-18 21:10）

> 完整报告：[experiments/exp22_emergent_forgetting/REPORT.md](../../experiments/exp22_emergent_forgetting/REPORT.md)；原始结果 `experiments/exp22_emergent_forgetting/results/*.json`；代码与复现见 `MANIFEST.json`。
> 口径：按用户 20:43 纠偏与 `HUMAN_FORGETTING_CURVE.md` v2——**没有 FSRS/幂律/曲线公式层**；只调机制旋钮（bond swap 概率、幅度/慢迹/度数保护、接近门、λs 等）；Ebbinghaus 仅事后定性形状参照，不七点拟合。CPU-only 单进程；未改 product / exp17/18/19/21 / 旧数据。所有结论限于 product `field_real` 128-token 场与 dev seed0 的 toy 协议；**不能宣称“类人遗忘已实现”或产品就绪**。

## 1. 一句话结论

**默认 product 场几乎不忘；把机制调到中间区 `swap_p0≈.05, swap_gamma_deg≈.35, swap_beta_s≈1.5`（其余默认）后，原伙伴边被 bond swap 换散，自然涌现“早期快降 + 后段变缓 + 弱边先掉 + 高幅/高慢迹/伙伴边受保护 + 无大反弹”的再激活下降曲线；因果对照显示目标边丢失是主中介（冻结目标边消除约 83% peak / 82% soft / 73% 延迟增幅的下降）。但：复习/间隔效应为负结果（bond swap 只换散边、无再绑/巩固，早复习只暂时保护、晚复习无增益）；相似干扰/RIF 未成立；最低幅“先掉”只在幅度梯度上部分成立；小时–天级长尾未达成（单 λs 拉长不能解决）。**

## 2. 关键数字（dev seed0，除非注明）

| 项 | 默认 p0=.004 | 中间区 mid_A：p0=.05, γdeg=.35, βs=1.5 |
|---|---|---|
| 21 分层对（强/中/弱各 7）×960 tick，swaps/run | 3.9 | **713.5**（.74/tick）；cue 参与 68、partner 72；目标边断 9/21 |
| 原伙伴边保留 @0/60/180/480/960 | **1.00 / 1.00 / 1.00 / 1.00 / 1.00** | **1.00 / .95 / .76 / .62 / .57** |
| peak_a @0→960 | 1.01→.89 | 1.00→.78 |
| top5_any @0→960 | .43→.52 | .62→.24（480→960 小回弹 +.05） |
| soft_peak @0→960（阈值化辅助，不作遗忘主指标） | .84→.55（**边全在，纯 a/s/阈值/背景**） | .79→.30 |
| 形状 | 无下降（伪下降） | 总下降 56% 在 180 tick、88% 在 480 tick 内，480→960 仅 12%；edge/peak/soft 4/4 步非增，无平台后塌 |
| 分层弱边 @60/180/480/960 | 1.00 全程 | **.86 / .57 / .43 / .43**（最早掉；中边 .71、强边 .57@960） |
| 受保护边（cue/partner top-3）删边 hazard | 0/104,640 = **0** | 63/72,353 = **.00087**（全体边约 .0031 → ~3.6× 保护） |
| 删边 hazard by 端点 a（9 对子集） | — | a[.4,.6)=.0038 > [.6,.8)=.0028 > [.8,1.0)=.0012 > [1.0,1.2)=0；a[.2,.4)=.0059 仅 508 暴露/3 事件；<.2 无暴露 |
| swap 事件按 mean_a / mean_s | 3.9 次，全在低 s（<.15 66/81）、a∈[.4,.8) | a .4–.6: 7570、.6–.8: 7359、≥.8: 50、<.4: 5；s<.15: 10,438、.15–.3: 3,695、.3–.5: 789、≥.5: 62 |
| 幅度–频率 | corr(mean a, mean Δφ)=.41 | corr=.29；Δφ/tick 随 a 单调升（.2–.4 .0088 → 1.0–1.2 .0278 rad/tick） |
| 9 对子集 @960：edge / peak / soft / recall_latency | 1.00 / .86 / .45 / 57.9 | .56 / .77 / .26 / **78.2** |

**因果对照（9 对，seed0，lag0→960；`stage2_controls.json`）**
- `no_swap`：edge 1.00、peak .97→.86、soft .69→.45、latency 35→58（仍有非 swap 的 a/s/背景下降）。
- **`partner_edge_frozen`**（其余 swap 照常 ~766/run，只恢复目标边）：edge 1.00、peak .95→**.92**、soft .65→**.58**、latency 35→**.46.8** → 相对 best 的下降，目标边丢失解释 **~83% peak / 82% soft / 73% 延迟增幅**；剩余与 no-swap 基线重合（n=9，粗估）。
- `fixed_swap`（去全部保护、仅留 p_close 几何；rate .93 vs .74）：edge **.11**、soft .13；`random_swap`（均匀配对、匹配率 .758）：lag0 已丢 22% 边，960 edge **.22**、soft .08、top5 0、latency 99 → **选择性保护是分级遗忘的必要条件；同率随机 swap 破坏大得多**。
- `no_slow`→swaps 2.1×、edge .11@960；`no_beta_a`→swaps 3.4×、edge .33@960，**但删边 hazard 仍随 a 递减**（.4–.6 .0116 > .6–.8 .0095 > .8–1.0 .0050）；`no_prox`→swaps 4.5×、edge .33，hazard 仍递减（.0145>.0128>.0125）→ 去掉显式 βa 或接近门，低幅仍更易被换（p_close 几何/s/deg 多重路径）。
- `no_attention` 是**混杂消融**：attention 关→a/s 塌→swaps 21,075/run（全部 a<.2，hazard .085）、edge 960=0、读出 peak≈.09；不能当干净读出消融。

**复习/间隔（6 对，seed0，`stage3`）——负结果**
- none / early@60 / mid@300 / late@600 在 960：edge 均 **.50**；peak .79/.74/.76/.72；soft .36/.22/.34/.31；latency 67.8/69.5/67.7/68.0。early@60 仅在 180/480 暂时保护边（1.00/.83 vs .67/.67；180 latency 37.5 vs 52.7），960 消失；mid/late 无增益，late 略差。**无间隔效应**。原因：bond swap 只改 C、无边级再绑/巩固；边丢后复习不能重建，只能抬 a/s 并扰动轨迹。→ 要复习/间隔成立，需加边级巩固/再绑（非曲线公式）。

**干扰/选择性（6 对）**
- `idle_med` 960：edge .50、soft .36、latency 67.8；`idle_quiet`（med=0）：swaps 2290（3.3×）、edge **.17**、soft .02、latency 99 → 静置非惰性：无冥想→a/s 塌→swap 级联 + 低基线。
- `filler_dissimilar`（每 120 tick 驱动 6 个不相似实词）：960 edge **.33**（480 时 .33 vs idle .67）→ 目标边被换更多（结构干扰代价）；但 lag960 因末脉冲在 940（距探测 8 tick）→ pre_a .84、peak .90、soft .66、latency 34.5（唤醒/近因污染；480 时 latency 67.5 vs idle 53.2 更差）。**行为读出受时点混杂；需 filler 末脉冲距探测 ≥40 tick 重跑**。
- `similar_competitor`（partner 的 embedding 最近邻 S=.19–.46）：960 edge .33、soft .29、latency 68.5、peak .79 → 与不相似 filler 同为 edge .33，**无“相似>不相似”特异代价**；old→new 覆盖/RIF **未做**（机制缺口）。
- `amp_low`（enc=1.0）：pre_s@0=.18（标准 .81）；edge 1.00→.67@60→.50@180→.50@960；`amp_high`（enc=8.0）：pre_s .82、latency@0=18.0（标准 35.7）、edge 1.00→1.00@60→.67@180/.67@480→.50@960；→ 高幅编码提升初速与早期保护，但 960 最终边都 .50。

**Held-out seed10（6 对，`stage4_holdout`）**：edge 1.00→.67@180→.67@480→.50@960→**.33@1920**；peak .97→.85→.88→.68→.69；soft .68→.39→.53→.13→.14；latency 35→67.8→51.5→84.5→84.5（n=6/单 seed，非平滑：180–480 平台、960 再降、1920 边再降但 peak/soft 平）→ 下降可复现、尾延续到 1920。
**时间尺度（2 对×seed0，`stage4_timescale`）**：λs=.008（τ≈4.2min@.2s）480 后 edge/peak 平台（.50→.50@4800、.78–.82、soft .49→.45）；λs=.0002（τ≈2.8h）**未冻结**（pre_s 480=.55 vs .19），edge 从 .50@1920→**.00@4800**、soft .50→.12→.20 非单调。→ 单 λs 拉长只把下降延后/拉散，不能给干净长尾。
**重启/续跑（`restart_consistency`）**：用产品 `RealFieldBackend.export_state()/load_state()`（hash+RNG state）在 180 tick 导出、载入新 backend、续 60 tick + 探测；两对 **ALL_IDENTICAL=True**，数组 max diff 0.0、probe diff {}。

## 3. 时间尺度/成本（详见 REPORT §9）
- 快层 τ_a=3.33 tick（0.67s@.2s/tick）；慢迹默认 τ_s=1250 tick=250s≈4.2min；`mid_A` 大部分下降在 60–480 tick（12–96s）——秒–分钟级，比人 20min–1h 早降快 1–2 个数量级。
- 目标 τ：1h⇔λs=5.56e-4；1day⇔λs=2.31e-5；2.8h⇔2e-4；@tick_seconds=.2 时 1min=300、20min=6000、1h=18000、1day=432000 tick。
- 实测 ~2.0–2.7 ms/tick/场：1h≈18k tick≈36–49s/场；1day≈432k tick≈14.4–19.4min/场；多对多 seed 日级实测不可行（9 对×2 seed×2 条件≈8.6–11.6h CPU）。未在 CPU 真跑天级，只有 4800-tick 探针与 λs 外推，明确标为未达成。
- 可承受：离线 lags ≤960–1920 tick、tick_seconds=.2–2.0s、λs .008–.0005；人类分钟级映射需把 tick_seconds 提到 ~1–2s 或把有效换手率降 10–60× 并重校准。

## 4. 推荐参数区（不改 product；`RealFieldConfig` 现有旋钮）
- **首选候选 `mid_A`**：`swap_p0=.05, swap_gamma_deg=.35, swap_beta_s=1.5`，其余默认（βa=2, assoc=.05, dur_eta=1.5, r_prox=.22, prox_w=.02, lam_s=.008, lam=3, omega_a=.2, med_I=.5）。`mid_B`（βs=1.0）更强，`mid_D`（p0=.03）更弱。
- 只需现有 swap/保护旋钮即可得到“早期快降+后段缓+弱边先掉+高幅/慢迹/伙伴保护”；**不需要为这一档改 swap 规则**。但产品 `default.json` 目前只显式列了少数 dynamics 字段，`swap_gamma_deg`/`swap_beta_s` 需通过 config dynamics 传入（`RealFieldConfig(**dynamics)` 接受；建议先 config 离线验证，不改默认/不改 product）。
- 换手率 `.74/tick`（≈3.7 次/s、~220 次/min @.2s）是重改写；**未测**对 p_speak/主动搭话/冥想稳定性/空 ping 的影响，需先做产品回归（exp5 已报强驱动会改变轨迹、idle 偶发共激活）。
- 要“复习/间隔 + 小时–天尾 + 低幅严格先掉 + 相似干扰/RIF”，现有 bond-swap-only 不够：需 ①边级共激活巩固/再绑（让复习有效、重建/保护原边）；②异质多时间尺度慢迹/耐久（每 token/边 τ 分布或数据驱动 durability，快通道+慢通道）；③干扰/旧新竞争机制；④在 512/sparse 场与更多 seed 上重验。

## 5. 文件
- 报告：`experiments/exp22_emergent_forgetting/REPORT.md`；临时结论：`.../logs/PRELIM_2052.md`；清单：`.../MANIFEST.json`。
- 代码：`.../src/exp22_lib.py`；`tools/run_stage1.py`（分层主曲线）、`run_stage2.py`（因果对照）、`run_stage3.py`（复习/干扰/幅度）、`run_stage4.py`（held-out/时间尺度）、`run_restart.py`；pilot/explore 脚本与 logs 保留。
- 结果：`results/stage1_curves.json`、`stage2_controls.json`、`stage3_review_filler.json`、`stage4_holdout.json`、`stage4_timescale.json`、`restart_consistency.json`。
- 状态：CPU 重扫描已按 lead 20:58/21:06 指示暂停；无后台 python 任务；未改 product/旧实验。

## 6. 下一步建议（按优先级）
1. 扩样本：seeds 0–4 + held-out 10–14，21 对→更多 cues，bootstrap CI；在 512/sparse 场验证 `mid_A` 的 swap 成本与分层。
2. 复习/间隔：加边级巩固/再绑（共激活回写/耐久升级，非曲线公式），再跑早/晚 ISI × 2–3 个 retention lag（Cepeda 设计）。
3. 干扰/RIF：filler 末脉冲距探测 ≥40 tick、加 old→new 覆盖/RIF 与相似/不相似对照。
4. 低幅选择性：构造更低 a 的静置/无冥想条件，按边端点 a 分组 + 拆解 p_close/βa/s/deg 贡献（no_beta_a/no_prox 已给初步）；`no_attention` 需做冻 C 的读出-only 消融。
5. 时间尺度：异质 τ/耐久 + 长时程；savings 用经典“再学至标准”范式而非直接双 token 重驱（后者 1 tick 饱和）。
