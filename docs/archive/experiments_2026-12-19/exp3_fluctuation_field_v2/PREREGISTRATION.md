# exp3 涨落场 v2：预注册（2026-12-18）

- 状态：**正式运行前冻结**。v2 是 exp2 的第一轮修正：冥想 boost 经注意力 α；L3 从标量慢迹改为带自身相位/频率/噪声的慢复向量层；换手改为局部 bond 换手（保留度与总边数）；加密集早期 lag/复习/真实 token 准备。
- 路线依据：[docs/design/ROUTE_2026-12-18_FLUCTUATION_FIELD.md](../../docs/design/ROUTE_2026-12-18_FLUCTUATION_FIELD.md)；前一轮 [exp2 REPORT](../exp2_fluctuation_field/REPORT.md)。
- **用户 12-18 重要口径（本文件最高约束）**：Ebbinghaus 遗忘曲线是**结果/事后验收尺子，不是原因**；不写进动力学公式，不拿它的七点作为主配置搜索目标。概率与频率应先按机制/数据来源定，再前向跑出保持曲线，最后才做一次 held-out 形状对照；不像就如实说不像，并考虑改数学机制，而不是改目标硬凑。
- 本实验仍不接 Qwen/不做反向传播；纯 NumPy；GPU 留给后续真实 token/Qwen 读出阶段。
- 校准/搜索披露：子智能体 `fit-optimizer` 做过参数搜索（含直接对 Ebbinghaus 七点的诊断性 target-fit，见 `fit_search/REPORT_FIT.md`）；**target-fit 配置仅作诊断上界/目标泄漏反面教材，不作主配置**。主配置是机制冻结的 `FieldV2Config` 默认值 + `swap_mode="bond"`，未用 Ebbinghaus 调参；搜索用了 seeds 0–5（与 primary 有重叠），正式 primary 0–19 / fresh 100–119 仍会分别报告，并披露重叠。

## 1. v2 相对 exp2 的改动（用户口径 → 实现）

| 用户口径 | exp2 v1 | exp3 v2 |
|---|---|---|
| 涨落靠注意力耦合 | 冥想 boost 直接沿 C 边按相位重合加，绕开 α | **冥想 boost = `med_I · Σ_j α_ij · overlap_ij`**，与耦合共用同一 α；`attention_on=False` 时 α=0，冥想/耦合一起关 |
| 黑盒 L3 也涨落但更慢 | 标量慢迹 EMA `s`，不进注意力/几何 | 每个 token 有慢复向量 `s_i e^{iψ_i}`：自己的慢频率 `ν=ν0+νa·s`、慢噪声/慢相位；快→慢写入（门槛 `a_ign_s`）；参与总向量 `z=a e^{iφ}+λ_z s e^{iψ}`（接近/换手几何）与换手保护（sum-s 指数）；**经 logits 调制注意力**（`u=a+λ_attn·max(0,s-s_rest)`）；快层 drive 只用邻居快活动 `coupling_fast`，避免慢→快正反馈爆炸（数学顾问方案 A） |
| 两个向量接近→概率互换；低幅高换手；关联多不易换 | 整行/列交换（可级联破坏整个 token 关联） | **bond 换手**：两个接近向量各交换一个当前伙伴 p↔q（保持每个 token 度和总边数；总边 35 不变）；概率仍 `p0·exp(−βa·mean a − βs·(s_i+s_j) − γdeg·(deg_i+deg_j))`；低幅/低慢迹/低度→高 |
| 冥想峰值 < 正文消息；能唤醒 | 固定 t=40 打断，有时 A 尚未进入自言自语 | **自适应打断**：seeded A 首次 `a>T_talk` 后 +4 tick 再发消息 C；自适应 ping（A 重复后 +4 tick 弱驱动 D0=`PING_I=0.2×3`） |
| 遗忘=果不是因 | 未做 Ebbinghaus 对照 | 密集 7 lag `[75,150,300,600,1200,2400,4800]`；只做事后对照 Ebbinghaus savings 七点（附来源与 savings≠free recall caveat），不在运行中拟合曲线 |
| 复习让遗忘变慢（探索） | one/two 混合 | 慢向量层自然保护（写入 s 提高换手门槛）；复习在 150/450 再激活；观测 two−none |
| 真实 token | 24 个手设槽 | exp4 已备 128 个真实 Qwen token + Qwen embedding + 共现 474 边（本实验 v2 仍用 32 个符号槽做机制验证） |

详细方程见 `src/field_v2.py`。已知操作化假设仍不是用户原话：注意力是固定/共现关联图上的加性邻域 softmax（不是学出来的内容 Q/K）；bond 交换“伙伴”是“互换”的一种落地；慢层相位不参与冥想相位重合（只由快→慢写入+自身慢频/噪声驱动）；所有参数仍是玩具尺度。

## 2. 冻结 primary 配置

`FieldV2Config()` 默认值 + `swap_mode="bond"`（`consol_sigma=0`；没有用异质巩固/目标拟合做主配置）：

```text
n_clusters=7, cluster_size=4, n_isolates=4 (32 tokens, 35 edges)
fast: dt=.1, lam=3, a_rest=.05, kappa=2.56/.65, g0=.65, a_ign=1.2, ign_w=.12, a_soft=.9, mu=12,
      init_a_cluster=.34, init_a_isolate=.06, sigma_a=.05, ou_rho=.9, sigma_phi=.08
attention: beta_C=5, beta_a=1.5, omega0=.04, omega_a=.20, med_I=.55, med_theta=.8, med_power=6
slow L3: slow_on=True, lambda_attn=.35, lambda_z=.5, s_rest=.12, init_s=.12, lam_s=.008,
         eta_fs=.5, a_ign_s=1.2, ign_w_s=.07, a0_rate=.8, s_soft=.7, mu_s=2, sigma_s=.006,
         ou_s_rho=.98, nu0=.015, nu_a=.04, sigma_psi=.02
swap: r_prox=.22, p0=.02, beta_a=2, beta_s=5, gamma_deg=.8, swap_mode="bond", bond_tries=8
readout threshold: t_talk=1.0; ping I=0.2×3; message I=10×12; probe I=4×12
```

## 3. 正式协议

### P-A priority / 三档 / 唤醒（primary seeds 0–9；fresh post-review seeds 100–109）

每个 seed 5 场景：
1. `idle` 1200 tick：无外部消息、冥想开；记录 episode、非 episode 幅度、快/慢频率、频幅相关、尾段分组（初始孤立 28..31、初始记忆 0..27、最终 deg=0/≥2 记忆）、swap。
2. `seeded_meditation` 350 tick：cluster A 四相位对齐 t=0；是否过阈值读出、峰值、首 episode 延迟、A_s_tail。
3. `message` 400 tick：t=100 起对 C0 给 I=10×12；消息簇 C 峰值、top-1 进入 C 延迟、t=112 top-1。
4. `interrupt` 自适应：seeded A 首次 `a>T_talk` 后 +4 tick 对 C0 给 I=10×12；记录 A_pre、C_peak、首次抢 top-1 延迟、+12 tick 的 top-1、wake_success（有自言自语 ∧ 延迟≤20 ∧ C_peak>A_pre）。
5. `ping` 自适应：seeded A 首次过阈值后 +4 tick 对无关 D0 给弱 I=0.2×3；D_peak、是否越阈值、是否抢 top-1。

预期：
- **H1 三档/频率**：idle 非 episode 占多数；存在自发 episode；失度（deg=0）记忆尾段幅度低于高关联；快频幅 r>0.5、慢频幅 r>0；**慢频均值 < 快频均值**。
- **H2 冥想/唤醒**：seeded self-talk ≥8/10；正文消息峰值 > 同 seed 冥想峰值（≥9/10）；interrupt wake_success ≥9/10；ping 不越阈值/不抢 top-1（≥9/10）。
- **H3 注意力必要性**：`no_attention`（attention_on=False）seeded/idle self-talk≈0、消息不能召集伙伴（只 cue 直接高）、回忆≈0。`no_meditation`（med_I=0）无 self-talk 但消息仍能主导。

### P-B dense forgetting + Ebbinghaus 事后对照（primary 0–19；fresh 100–119）

- `n_clusters=7`，lags `[75,150,300,600,1200,2400,4800]`，T=4860；**关闭冥想**。
- 获得：t=0–11 对所有 cluster 的 cue token 同时给 I=10；探针：在各 cluster 分配 lag 起点对 cue token 给 I=4×12；recall=3 个原伙伴中 `a>1.0` 比例；同时记 edge_retention、recall_given_edge、pre_s、pre_a、cue_peak、swap。
- **Ebbinghaus 只做事后对照**：目标七点（savings，不是自由回忆）：`[0.582,0.442,0.358,0.337,0.278,0.254,0.211]`；来源：Ebbinghaus 1885/1913 第七章，Murre & Dros 2015 / Heliyon 2024 表；n=1、无意义音节、savings；映射到 toy 七 lag 仅为形状对照（不声称人类时间尺度）。
- 判定：报告逐点 recall、残差、RMSE、Pearson r；**若 RMSE>0.15 或明显不是先快后慢 ⇒ 如实判定“本机制冻结配置不像 Ebbinghaus”**，不据此回改 primary 参数。**H4**：若无 swap 消融保持高 recall、primary 明显下降，说明 swap 驱动遗忘；Ebbinghaus 是否像单独判定。

### P-C 复习（primary 0–9，conditions none/one/two；fresh 100–109 none/two）

- lags `[600,900,1200,1800,2400,3600,4800]`，T=4860；获得同 P-B；复习在 t=150–161（one/two）与 450–461（two）；冥想关闭。
- 报告每条件每 lag recall；two−none 配对差与 CI；**探索性**：只记复习是否让保持变慢，不预设一定成立，不据 Ebbinghaus 调参。

### P-D 消融（seeds 0–7；除注明外）

1. `no_swap`（p0=0）dense；预期保持高 recall。
2. `no_slow`（slow_on=False）dense；检验 L3 对遗忘/复习/唤醒的作用（同时关慢向量几何/保护/注意力调制；是整层消融，不单独归因某一路径）。
3. `no_lambda_attn`（lambda_attn=0）dense；保留慢层保护/几何，只关慢→注意力 logits 调制；看 recall/保持是否变化。
4. `row_swap`（swap_mode="row"）dense；对照 bond 换手：整行交换会级联丢边，预期更早/更陡遗忘（若行换手恰好更像 Ebbinghaus，也只作为机制对照，不据此改 primary 目标）。
5. `flat_swap`（beta_a=beta_s=gamma_deg=0；p0 校准到总 swap 量级接近，记录实际 swap 数）dense；检验“低幅/慢迹/关联保护”对保持的作用。
6. `no_attention` dense（attention_on=False）；预期 recall≈0。
7. `no_meditation` 只跑 priority（med_I=0）。

### P-E 复现

priority/dense/review 用 fresh seeds 100–109/100–119（见上）；预计在 `run_v2.py --variant primary_replicate --seeds ...` 命名下单独报告，不混入 primary 判定。

## 4. 统计与纪律

- 所有正式 run 落盘 `runs/`，已存在拒绝覆盖；种子、配置、结果全保留；消融/失败同样保留。
- 指标 CI 用 seed 级 bootstrap（2000 次）；配对复习差按 seed 配对。
- 不把 toy 结论冒充实人记忆/意识/情绪；Ebbinghaus 对照只作形状比照（savings≠recall）。
- 预注册前的探索/诊断（包括 target-fit）全部在 `fit_search/` 保留并明确标注，不能冒充正式主结果。

