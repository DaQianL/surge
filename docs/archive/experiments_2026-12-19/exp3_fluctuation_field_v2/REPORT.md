# exp3 阶段报告：涨落场 v2（注意力介导冥想、慢向量 L3、bond 换手、Ebbinghaus 事后对照）

- 日期：2026-12-18（第二轮）。状态：**机制实现与正式运行完成；核心优先级/慢层/复习有支持；Ebbinghaus 事后对照明确不通过**。
- 路线依据：[ROUTE_2026-12-18_FLUCTUATION_FIELD.md](../../docs/design/ROUTE_2026-12-18_FLUCTUATION_FIELD.md)；预注册：[PREREGISTRATION.md](PREREGISTRATION.md)；自动汇总：[results/summary_v2.md](results/summary_v2.md)。
- 前一轮：[exp2 REPORT](../exp2_fluctuation_field/REPORT.md)。本轮针对 exp2 审查指出的问题：冥想 boost 绕开注意力、L3 只是标量慢迹、整行换手级联崩、固定 t=40 打断不干净、缺早期 lag 与真实 token。
- 拟合诊断附录：[fit_search/REPORT_FIT.md](fit_search/REPORT_FIT.md)。包含 target-fit 的“反面教材”（直接对 Ebbinghaus 七点调参 → 阈值伪影/破坏自言自语），以及机制冻结配置的事后对照。

## 1. 一句话结论

1. **运行机制更名实了**：冥想抬升现在真的经注意力 α；L3 是带自身慢相位/频率/噪声/快→慢写入的慢复向量层，参与总向量几何、换手保护与注意力 logits；换手改为局部 bond 伙伴交换（度与总边数守恒），避免整行换手的级联崩。优先级/唤醒/自言自语在 primary 与 fresh seeds 上都复现：seeded 10/10、消息峰值 2.18>冥想 1.20、自适应打断 wake 10/10、弱 ping 0/10。
2. **慢层确实在起作用**：快频 0.121 vs 慢频 0.023（约 5 倍慢）；去掉慢层后保持曲线明显提前下降（lag600 0.58 vs primary 0.97），说明 L3 保护不是摆设。慢层的注意力-logit 调制（`lambda_attn`）在保持任务上影响很小，主要作用目前是换手保护+几何。
3. **复习有中段正信号但还不稳健**：two−none 在 lag1200（primary +.23 [.07,.40]）与 lag2400（primary +.20 [.03,.37]；fresh +.20 [.03,.37]）为正；其他 lag 有正有负，不能说间隔效应已成立。
4. **Ebbinghaus 事后对照不通过**：mechanism-frozen primary 曲线是 `[1.00,1.00,1.00,.97,.90,.80,.55]`（fresh `[1.00,1.00,.97,.95,.88,.85,.45]`），早期几乎满额、后期才掉；对 savings 七点的直接 RMSE = **0.547 / 0.536**，不是先快后慢。**没有为了变像而改 primary 参数。**
5. **“类似对数曲线不难”在纯概率层成立，但在当前场里卡在均匀保护/规模**：若每个记忆的失稳概率/寿命服从宽跨度异质分布（幂律/双指数/跨 5 个数量级的 log-uniform rate），混合保持曲线可贴合 Ebbinghaus（纯生存模型 RMSE .023–.035）；当前场是近均匀慢迹保护 + 7 个簇，产生的是“平台后塌”，不是混合指数。探索性 gated durability 先验可把事后 RMSE 压到约 .13–.18，但 swaps 爆涨且不稳，未作主配置。下一步应把**异质关联强度/寿命从真实共现/频率数据定**，再前向跑、事后对照。

## 2. v2 实现（与 v1 的差异）

```text
快层 a (L2) + 慢层 s,ψ (L3) 同场：
  注意力 logits：仅沿当前关联图 C 的邻居
    u_j = a_j + λ_attn·max(0, s_j − s_rest)
    logits_ij = β_C·C_ij + β_a·u_j ; α = softmax
  快层 drive = κ·c_fast·[g0+(1−g0)H(a)]，c_fast=Σ α_ij a_j
    （慢层只在 logits 重分配注意力，不直接加进快层 drive → 避免 s↑→a↑→s↑ 基线漂移；
     数学顾问方案 A）
  冥想：med_i = med_I·Σ_j α_ij·ov_ij（ov 为快速相位重合）
    → 与耦合共用同一 α；attention_on=False 时 α=0，冥想/耦合一起关
  慢层：自己的慢频 ν=ν0+νa·s、慢噪声/慢相位；快→慢写入由 a_ign_s 门槛门控
  z_i = a_i e^{iφ_i} + λ_z s_i e^{iψ_i}  → 接近/换手几何用 z
  换手（bond）：两向量接近且非直接相连时，按
    p = p0·exp(−βa·mean(a) − βs·(s_i+s_j) − γdeg·(deg_i+deg_j))
    各交换一个当前伙伴 p↔q；保持每 token 度与总边数（35 条）
  读出：a>T_talk=1.0 → top tokens（toy；未接 Qwen）
```

**仍不是用户原话的落地**：注意力仍是固定关联图上的加性邻域 softmax（没有学出来的内容 Q/K）；bond 换手是“互换”的一种落地（交换伙伴，不是换位置/内容）；慢层相位不参与冥想重合；度在 bond 下守恒，所以 primary 里不再出现“失度 token 变低幅”的 v1 结果——遗忘表现为**原伙伴绑定被换走/召回不到**，不是 token 失去全部边、也不是内容擦除。参数仍是玩具尺度。

## 3. 正式结果

### 3.1 P-A 优先级 / 三档 / 慢层（primary 0–9；fresh 100–109）

| 指标 | primary | fresh 复现 |
|---|---|---|
| idle 最大幅度 | 1.08 [1.02, 1.13] | 1.03 [0.96, 1.09] |
| idle 开口 tick 占比 | 9.6% [4.6, 15.1]% | 3.9% [1.8, 6.2]% |
| idle 自发 self-talk | 8/10 | 7/10 |
| idle 非 episode 幅度 | 0.40 [0.39, 0.41] | 0.39 [0.39, 0.40] |
| 快频均值 / 快频-幅 r | 0.121 / 0.973 | 0.119 / 0.969 |
| 慢频均值 / 慢频-幅 r | 0.023 / 0.953 | 0.023 / 0.949 |
| 非 episode 幅度 CV / lag-1 自相关 | 0.349 / 0.994 | 0.347 / 0.994 |
| 尾段：初始孤立 / 初始记忆 幅度 | 0.05 / 0.48 | 0.05 / 0.46 |
| seeded 自言自语 / 峰值 / 首延迟 | 10/10 / 1.20 / 16.1 tick | 10/10 / 1.18 / 15.8 tick |
| message C_peak / top-1 进 C | 2.18 / 10/10 | 2.19 / 10/10 |
| interrupt：消息前自言自语 / A_pre / C_peak | 10/10 / 1.10 / 2.18 | 10/10 / 1.11 / 2.17 |
| interrupt：首次抢 top-1 延迟 / wake | 0 tick / 10/10 | 0 tick / 10/10 |
| ping D_peak / 越阈 / 抢 top-1 | 0.53 / 0/10 / 0/10 | 0.59 / 0/10 / 0/10 |
| 正文峰值 > 同 seed 冥想峰值 | 10/10 | 10/10 |

- 快频-幅与慢频-幅相关是公式内建关系的操纵检查，不是“发现”；慢频/快频≈0.19，支持“L3 也涨落、但更慢”。慢层并非无作用：`no_slow` 消融在遗忘协议里让 lag600 recall 从 .97 跌到 .58（见 §3.3）。
- seeded 是人工相位对齐（不是自然冥想）；自然静息自发 8/10、7/10。
- 与 v1 不同：bond 换手保留度，idle 里**没有** deg=0 的失度记忆 token；初始孤立始终低幅（0.05），记忆簇保持高幅（~0.48）。所以“关联少→低幅”在 primary 里只体现为初始隔离 token，不体现为遗忘后的 token 变低幅；这是 v2 的局限（见 §5）。

### 3.2 P-B 密集 lag 与 Ebbinghaus 事后对照（primary 0–19；fresh 100–119）

Ebbinghaus 参照是 **savings 七点**（20min 58.2%、1h 44.2%、8.8–9h 35.8%、1d 33.7%、2d 27.8%、6d 25.4%、31d 21.1%；Ebbinghaus 1885/1913；Murre & Dros 2015；Heliyon 2024；n=1、无意义音节、savings≠free recall），映射到 toy 的 7 个 lag 只作形状对照；**没有当作动力学公式或当前配置的拟合目标**。

| lag | Ebbinghaus 目标 | primary recall | fresh recall |
|---:|---:|---:|---:|
| 75 | .582 | 1.00 [1.00,1.00] | 1.00 [1.00,1.00] |
| 150 | .442 | 1.00 [1.00,1.00] | 1.00 [1.00,1.00] |
| 300 | .358 | 1.00 [1.00,1.00] | .97 [.92,1.00] |
| 600 | .337 | .97 [.92,1.00] | .95 [.87,1.00] |
| 1200 | .278 | .90 [.82,.97] | .88 [.82,.95] |
| 2400 | .254 | .80 [.70,.90] | .85 [.77,.93] |
| 4800 | .211 | .55 [.42,.68] | .45 [.33,.57] |
| **RMSE vs 七点** | — | **0.547** | **0.536** |

- 结论：**不像 Ebbinghaus**。早期 3 点几乎 100%，lag2400 仍 .80–.85，最后才掉到 .45–.55；是“高巩固慢衰减 + 晚段塌”的形状，不是先快后慢的对数/幂律状。边缘保留率与 recall 数值接近；`recall_given_edge` 高，说明仍是“原伙伴边被换走”为主。
- 主配置 swap 很少：约 10.8–12.1 次/run（共 35 条边）；bond 保持度守恒。因此慢层均匀保护足以让整个场很久不丢边。

### 3.3 消融（seeds 0–7，除注明外）

| 变体 | 关键结果 | 解读 |
|---|---|---|
| **no_swap**（p0=0） | recall [.96,1,1,1,1,1,1]；swaps 0 | 无换手则原伙伴基本全保留 → 遗忘由换手驱动 |
| **no_attention** | priority：idle/seeded self-talk 0/8，seeded 峰 .27；消息 C 峰 1.70（只 cue 直接高）；interrupt 无触发；dense：recall 全程 0，edge .96→.12 | 注意力/耦合是联想扩散、冥想点火、回忆的必要通道；直接 cue 本身仍能被消息驱动 |
| **no_meditation** | idle/seeded self-talk 0/8；message C 2.17、top-1 C 7/8；interrupt 无自言自语；ping 越阈 0 | 两种抬升来源可分：无冥想无自言自语，但正文仍能主导 |
| **no_slow**（slow_on=False） | dense recall [1,.96,.88,.58,.54,.21,.12]，swaps/run≈57.6；RMSE .348 | 去掉 L3 后遗忘明显提前、曲线更接近“早降慢尾”；说明 primary 的均匀慢迹保护过强，是 Ebbinghaus 不像的主要原因之一（不是证据支持删 L3，而是提示 L3 应异质/有选择） |
| **no_lambda_attn**（slow→logits 关） | recall [.96,.96,1,.96,.83,.83,.54]，RMSE .529；swaps 11.1 | 在这套 recall 协议里，慢层经注意力 logits 的调制影响很小；L3 主要贡献仍在换手保护/几何保护 |
| **flat_swap**（βa=βs=γdeg=0，p0=.00007；swaps≈12.4/run） | recall [1,.96,1,.88,.83,.79,.38]，RMSE .503 | 去掉低幅/慢迹/度依赖后晚段略快，但总体仍非 Ebbinghaus；保护项不是唯一原因 |
| **row_swap**（整行交换） | swaps≈41/run；recall [1,.96,.92,.88,.79,.17,.21]，RMSE .433 | 整行换手造成晚段级联塌+尾；比 bond 更接近“先平台后掉”，仍不是 Ebbinghaus；同时会破坏度数结构/唤醒稳定性，故主配置用 bond |
| **target-fit 诊断 A/B**（fit_search 附录） | 直接对七点调参：RMSE .072–.114；A 把 kappa 降到 3.60 → 探针在完整边的簇上也召不回（读出阈值伪影），且 priority idle 无自发、seeded 基本不点火 | **明确不采用**：目标泄漏+破坏运行时语义；留作“直接拟合曲线会骗人”的反面教材 |

### 3.4 P-C 复习（primary 0–9 none/one/two；fresh 100–109 none/two）

| lag | primary two−none | fresh two−none |
|---:|---:|---:|
| 600 | +.07 [.00,.17] | +.03 [.00,.10] |
| 900 | .00 [−.10,.10] | .00 [−.10,.10] |
| 1200 | **+.23 [.07,.40]** | −.07 [−.17,.00] |
| 1800 | .00 [−.17,.17] | +.07 [−.07,.23] |
| 2400 | **+.20 [.03,.37]** | **+.20 [.03,.37]** |
| 3600 | −.10 [−.33,.13] | +.23 [−.07,.53] |
| 4800 | +.03 [−.13,.23] | −.03 [−.23,.20] |

- 复习在 lag2400 两批都 +.20 且 CI 不含 0；lag1200 仅 primary 显著；其他 lag 混合/不显著。**有中段正信号（比 exp1 强），但不能说复习/间隔效应稳健成立；更不是 Ebbinghaus 拟合的一部分。**

## 4. Ebbinghaus 的“果不是因”：数学上难不难？

**用概率/频率拟合一条类似对数的曲线，数学上不难，但前提是概率/寿命必须是异质的（或风险率随时间递减）。**

纯生存模型（仅演示，不是主结果）：目标七点 `[.582,.442,.358,.337,.278,.254,.211]` 在几何 lag `[75..4800]` 上：

| 机制 | 7 点 RMSE |
|---|---:|
| 幂律保持 `R=(1+t/τ)^(−a)`（τ≈7.4, a≈0.248） | **0.023** |
| 双指数混合（70% 快 + 30% 慢） | **0.028** |
| 风险率 log-uniform 跨 5 个数量级 | **0.035** |
| Pareto 风险率（α=.2） | 0.060 |
| 单 lognormal 混合指数 | 0.095 |
| 单指数 `exp(−t/S)` | 0.200 |

- 这说明：只要让不同关联/记忆有不同的失稳概率（弱关联快、强关联慢，且强度分布范围宽），混合出来自然就是先快后慢、长尾的对数/幂律状；**不需要把 Ebbinghaus 公式写进动力学**。
- 可复现脚本：`src/hazard_mix_demo.py` → `results/hazard_mix_demo.json`；Ebbinghaus 数值来源见 `fit_search/REPORT_FIT.md`。
- 当前场之所以不像：所有簇被近似同样地慢迹保护，换手 hazard 被均匀压低；要等到所有 s 衰减后才一起掉，于是成了“平台后塌”。`no_slow` 消融、以及探索性 `dur_span` 先验（下方）都指向同一诊断。

**探索性 durability 先验（只作方向诊断，不进主结果）**：给 2/7 簇强核心、其余簇换手 hazard 乘 log-uniform 因子（跨度 10^5–10^8），并只在低幅安静态生效（避免打散思考）。20 seeds、span=5 的 dense recall ≈ `[.87,.63,.53,.33,.25,.12,.10]`，直接 RMSE ≈ **0.161**；span=8 10 seeds ≈ `[.73,.23,.27,.23,.20,.17,.10]`，RMSE ≈ .126；但 swaps/run 达 1–5 万，方差大，且参数是在看到 Ebbinghaus 后试的 → **只作“异质 hazard 方向可行”的证据，不作主配置/正式结论**。下一步必须把异质强度从**真实共现/频率数据**来定（exp4 已备 128 真实 token + 474 共现边 + Qwen embedding），而不是从 Ebbinghaus 残差调。

## 5. 限制与没做的事

- 注意力仍是固定/共现关联图上的邻域 softmax；没有学习的内容 Q/K；`β_C`/`β_a` 仍手设。
- L3 慢层有独立慢相位/频率/噪声、快慢耦合、注意力-logit 调制、几何/换手保护，但**不是独立可塑的慢关联矩阵**，也不参与冥想相位重合；`lambda_attn` 在保持任务上的可测影响小。
- bond 换手保持度：primary 不再有“失去关联→低幅低频→更易换”的反向正反馈；遗忘是伙伴绑定置换，不是 token 失去全部边/内容擦除。若要保留“低关联→低幅→更易忘”的完整闭环，需要让换手/解绑能降低关联数（例如 row 与 bond 的混合/带概率的边脱落），但要防 row 的级联阈值塌。
- Ebbinghaus 七点是 savings（重学节省），不是自由回忆；toy recall 是“探针激活原伙伴比例”，**口径不同，只作形状类比**；toy lag 映射是任意的，不代表真实分钟/天。
- 没有 Qwen、没有真实文本生成、没有真实交互数据拟合；参数是机制先验/手设；target-fit 搜索用 seeds 0–5（与 primary 重叠）已披露；fresh 100–119 是在审阅后新起。
- 真实 token 场（exp4）只完成数据/图准备，未跑动力学、未接 Qwen 读出。

## 6. 下一步（按优先级）

1. **异质关联强度/寿命从真实数据来**：在 exp4 128-token 共现图上，用共现权重/度/token 频率定各关联的耐久度/失稳概率（宽分布）；或加多时间尺度巩固（K=2–3，λ log-spaced），但参数由数据/机制定；前向跑，Ebbinghaus 只做一次 held-out 对照。
2. **L3 完整闭环**：让 L3 不只是均匀保护；做成“强关联慢、弱关联快”的慢关联层；保留“低关联/低幅→高换手→更低幅”的正反馈，同时避免 row 的级联阈值塌。
3. **真实 token + Qwen 读出**：把 exp4 的 128 token 场跑起来；用 GPU 接冻结 Qwen 的 soft-prefix/生成，评真实文本输出与语气，而不是只报 recall。
4. 换手语义（伙伴交换/位置/内容）继续做对照；补更多真实语料与跨域；把 Ebbinghaus 事后对照固定成一份不参与调参的验收脚本。

## 7. 复现与产物

```powershell
$py = "D:\SurgeMind\.venv_cpu\Scripts\python.exe"
cd D:\SurgeMind\experiments\exp3_fluctuation_field_v2
& $py src\run_v2.py --protocol priority --variant primary --name-prefix v2_primary --seeds 0-9
& $py src\run_v2.py --protocol dense --variant primary --name-prefix v2_primary --seeds 0-19
& $py src\run_v2.py --protocol review --variant primary --name-prefix v2_primary --seeds 0-9 --conditions none,one,two
& $py src\run_v2.py --protocol priority --variant primary_replicate --name-prefix v2_primary_replicate --seeds 100-109
& $py src\run_v2.py --protocol dense --variant primary_replicate --name-prefix v2_primary_replicate --seeds 100-119
& $py src\run_v2.py --protocol review --variant primary_replicate --name-prefix v2_primary_replicate --seeds 100-109 --conditions none,two
& $py src\summarize_v2.py
```

- 正式 runs 全部在 `runs/`（primary/fresh/消融按前缀分开）；`fit_search/` 保留校准/诊断/反面教材；`results/summary_v2.json/.md` 自动汇总。
