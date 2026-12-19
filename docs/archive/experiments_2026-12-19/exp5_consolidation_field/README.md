# exp5 边级多尺度巩固/遗忘（consolidation field）—— 研究实验

- 日期：2026-12-18。状态：**机制与主对比已跑完；结论以 [REPORT.md](REPORT.md) 为准（含负结果）**。
- 定位：在 exp4 真实 128-token 涨落场上，做一个**最小、可解释的边级多尺度巩固/遗忘**机制，与 exp4 同协议对比；它是**手工机制基线/消融**，不是神经版本（神经场另见 exp6）。
- 只读依赖：exp4 的 `data/real_tokens_v0.npz`（已复制到本目录 `data/`，运行时不读写 exp4）；未修改 exp4、docs/design 或任何已有文件。所有写入在本目录内。
- 预算：纯 CPU NumPy，无 GPU、无梯度/反传、无训练；所有失败/试跑保留在 `results/` 与 `tools/diag_*.py`。

## 先看结论（详见 REPORT.md）

1. **exp4 的 `edges` 字段是 `int(C)` 截断**，不是边存在性；按 `C>0` 重算，exp4 baseline 的 top-3 原伙伴边在探测时保留率 **0.988**（84 条仅 1 条被换走）。exp4 的软回忆非单调并非原伙伴边被换走造成。
2. **exp4 的「平台后塌」主要是 cue 组成混杂**：exp4 用 4 seeds 随机把 7 个 cue 分配给 7 个 lag，而单 cue 探测的 cue 间差异极大（均值 0.031–0.694）。14-seed 平衡拉丁方下，B0 baseline 曲线为 `[.526,.527,.465,.501,.410,.405,.345]`（rho=-0.93），是缓慢单调下降而不是「后塌/4800 反弹」。
3. **边级机制按设计生效于结构层**：F 的原始边损失强烈集中在低档边（L0 保留 .657 vs B0 .816；L3 保留 .995 vs B0 .983；L0−L3 差距 .338 vs .167），top-3 伙伴边探测时保留率 **100%** vs B0 97.3%，总原始边断裂 45.0 vs 51.4（swaps 30.8 vs 30.1 匹配）；但 **exp4 式软回忆没有变好**（F−B0 总体 −0.003，95% CI [−0.023,+0.017]）。
4. **review/tag 机制在状态层按设计生效，但行为回忆收益不能归因于巩固**：F 中 t=600 单次复习捕获初始 tag（平均 147.2 次升级/run），t=1200 单次/集中 36 tick 复习因 tag 过期不捕获（0），spaced_2/3 为 221.0/255.6；A_tag_inf 恢复 single_1200（142.0）/massed（208.5），A_no_tag_direct 中 single_1200（315.4）也能升级，A_no_consol 恒 0。行为上 F 只有 spaced_3 显著高于 none（.811 vs .774，+.037 [.014,.064]），但 **A_no_consol（零升级）几乎复现同一条曲线**（.808 vs .774，+.033；F−A_no_consol 各条件 ≤.007）；结构保留有小巩固特异性效应（F spaced_3 伙伴 presence 1.000 vs A_no_consol .988）。→ 「巩固更多」没有换来更高 recall；详见 REPORT §5.4。
5. **优先级/唤醒未被破坏**：F 与 B0 的 idle/seeded/message 峰值与消息>冥想次序一致；`在吗` 在 exp4 级驱动强度下 B0 本身就会抢 top-1（基线限制，非 exp5 引入），弱驱动下不抢。Ebbinghaus 七点事后对照：**不像**（详见 REPORT §6）。

## 机制（冻结配置，详见 PREREGISTRATION.md）

- 快场方程 / 软闸门 / 冥想 / slow L3 / swap pair 概率与 exp4 `field_real.py` **完全相同**（PRIMARY 参数）。新机制只改变「一次 swap 事件断哪条边」与边级状态。
- 每条现存边：`L_ij ∈ {0,1,2,3}`（K=4）、`tag_ij ∈ [0, W]`（W=900 tick）、事件 FSM。
- 初始档来自真实数据：`z_ij = 0.6·z(log C_ij) + 0.4·0.5·[z(log count_i)+z(log count_j)]`，阈值 `[-0.9, 0, +0.9]` → log-spaced 四档（强度比 e^0.9≈2.46）。474 条边分布 L0/L1/L2/L3 = 36/206/191/41；21 条 top-3 伙伴边 = L1×1、L2×8、L3×12。
- 强事件：`co_ij = σ((a_i−0.9)/0.06)·σ((a_j−0.9)/0.06) > 0.5` 且安静 ≥15 tick 触发 onset；`co<0.15` 连续 15 tick 事件结束。连续 36 tick 的 review 是 1 个事件，间隔 ≥600 tick 的 review 是不同事件。
- tag/capture（F）：onset 时若 `tag>0` → `L←min(3,L+1)` 并刷新 `tag=W`；否则只设 `tag=W`。初始编码只打 tag；W=900 使 t=600 的 review 可捕获初始 tag，而 t=1200 的单次 review 已过期。
- 断边选择：pair 事件与 exp4 相同；选定 `(i,j)` 后，从 i 的邻居选 p、j 的邻居选 q，联合概率 ∝ `exp(-γ_sel·(L_ip+L_jq))`，`γ_sel=1.0`（L0:L1:L2:L3 断裂 hazard ≈ 1:0.368:0.135:0.050）；新重连边从 L0 开始。无自发去巩固；高 L 边仍可被换走（非永久免疫）。
- 评估探测（ext=4×12）不算复习：探测窗口及结束后 40 tick 内 `allow_consolidation=False`；编码 ext=10×12、review ext=8×12 允许巩固。

## 条件（7 个）

| 条件 | 说明 |
|---|---|
| `B0_node_static` | exp4 基线原样（节点级静态 `dur_mult` + 均匀断边，ZERO edge state 影响动力学；仅记录断边） |
| `F_edge_multiscale` | 全机制：数据初始档 + tag/capture(W=900) + 低层优先断边(γ=1) + 新边 L0 |
| `A_no_consol` | 无巩固（无 tag/无升级；L 静态；新边仍 L0；低层优先断边保留） |
| `A_no_tag_direct` | 无 tag/时间窗：每个强事件 onset 直接 `L+1`（初始编码也升级）；连续事件仍算 1 次 |
| `A_tag_inf` | tag 永不过期（W=1e12），仍需两次事件 |
| `A_uniform_init` | 初始档均匀（所有初始边 L=2），其余同 F |
| `A_swap_uniform` | 断边选择均匀（γ=0，等同 exp4 随机邻居选择）；用于检验低层优先是否唯一有效成分；预期与 B0 数值等价 |

## 协议

- **P1（主）no-review 平衡 exp4 式软回忆**：14 seeds（0–13），两个 7×7 循环拉丁方 `lag_idx=(cue_idx+seed)%7`，每个 cue 在每个 lag 恰 2 次；7 cue × 3 共现伙伴；lags 75/150/300/600/1200/2400/4800；t=0–11 同时驱动 7 cue ext=10；每个 lag 单 cue 探测 ext=4×12，`soft_recall` = 3 伙伴在探测窗内 max `recall_prob` 的均值（exp4 口径）。同时记录原伙伴边 `C>0` 保留率/权重、全原始邻居 recall、全图 474 条原始边首次断裂生存曲线、swaps、升级数。→ `results/p1_raw.json`
- **P2（次）clean 全 cue 探测**：每个 (seed, lag) 独立新场；编码后静置到 lag，再同时探测全部 7 cue（无 prior probe）；8 seeds × 7 lags × 7 条件。分离「时间遗忘」与「单 cue 探测招募/探测历史」。→ `results/p2_raw.json`
- **P3 review**：新场编码 7 cue；review=同时驱动 7 cue ext=8×12（`massed_1200` 为 1200–1235 连续 36 tick = 1 个事件）；测试 lag=2400，同时探测 7 cue；条件 `none/single_600/single_1200/massed_1200/spaced_2/spaced_3`；8 seeds × 7 条件。→ `results/p3_raw.json`
- **P4 优先级/唤醒**：每条件 8 seeds；idle(900 tick, meditation on)、seeded（情绪+5 邻居相位对齐, 350）、message（情绪 ext=10×12@t=100, 300）、empty ping（「在吗」匹配 在/吗；`ping_weak` ext=0.5×20 与 `ping_prompt` ext=3.0×20 两强度）。→ `results/p4_raw.json`
- **P5（探索性，事后）**：高换手压力测试 `swap_p0=0.02`（5×默认）；见 REPORT §7 与 `results/P5_STRESS_TABLES.md`（如已跑）。

## 复现命令（PowerShell，CPU only）

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'; $env:MKL_NUM_THREADS='1'
$py = 'D:\SurgeMind\.venv\Scripts\python.exe'
$exp = 'D:\SurgeMind\experiments\exp5_consolidation_field'

# 0) 基线复现校验（B0 == exp4 JSON，28/28；A_swap_uniform == B0，4/4；约 16s）
& $py "$exp\tools\verify_baseline.py"

# 1) 全部主阶段（P1/P2/P3/P4）；worker 数按机器空闲调整（共享机器建议 3–6，勿开满）
& $py "$exp\tools\run_stage.py" --stage all --workers 6

# 1b) 若 P3 首跑出现「测试探测未注入 ext」的旧 bug 版本，用修正脚本重跑：
& $py "$exp\tools\run_p3_fixed.py"        # 6 conds x 8 seeds x 6 reviews = 288 runs, 6 workers, 写 p3_raw.json

# 2) 聚合 + 统计 + 事后 Ebbinghaus 描述 + 生成表格
& $py "$exp\tools\analyze_exp5.py"
& $py "$exp\tools\analyze_p3_nonrecall.py"   # 首跑全量 336 runs 的 promotion/level/retention（非 recall）表

# 3) 探索性高换手压力测试（可选，事后）
& $py "$exp\tools\run_stress_quick.py" --workers 6   # swap_p0=0.02; 默认 B0/F/A_no_tag_direct/A_uniform_init x 14 seeds
& $py "$exp\tools\analyze_stress_quick.py"
```

- 也可只跑单阶段：`--stage p1|p2|p3|p4`；`--workers` 默认 14（仅适合独占机器；共享机器请设 3–6）。
- 实测（本机 i7-14700HX，纯 CPU）：P1 98 runs ≈ 135 s@14 workers；P2 392 runs ≈ 165 s@14 workers；P3 首跑 336 runs ≈ 416 s@6 workers（测试探测未注入 ext 的 bug 版，仅 promotion/level/retention 可用，保留为 `p3_raw_noprobe_bug.json`）；P3 修正 288 runs ≈ 392 s@6 workers（`p3_raw.json`）；P4 56 runs ≈ 78 s@6 workers；单 run 约 2.3–3.1 ms/tick。共享机器请用 `--workers 3–6`，勿开 14。
- 仅需 `.venv` 的 numpy（+ 标准库）；不需要 GPU、transformers 或模型权重。empty ping 的 token 匹配（在/吗）已用 Qwen tokenizer 核对后硬编码，不再加载模型。
- 诊断脚本（`tools/diag_*.py`）只读数据/基线，输出 `results/diag_*.json`；可单独重跑，不参与主结果。

## 文件索引

```
exp5_consolidation_field/
├─ README.md / REPORT.md / PREREGISTRATION.md
├─ data/real_tokens_v0.{npz,json} + READ_ME_REAL_TOKENS.md   # exp4 数据只读副本
├─ src/
│  ├─ exp4_node_baseline.py     # exp4 field_real.py 逐字副本（独立基线参考）
│  ├─ field_edge.py             # 新：边级多尺度巩固/遗忘 + exp4 精确 baseline 路径
│  └─ exp5_common.py            # 冻结条件、协议 worker（P1–P4）、数据派生元信息辅助
├─ tools/
│  ├─ verify_baseline.py        # B0 复现 exp4；A_swap_uniform==B0；耗时
│  ├─ run_stage.py              # P1/P2/P3/P4 并行运行（可调 workers）
│  ├─ run_p3_fixed.py           # P3 修正重跑（测试探测已注入；6 conds x 8 seeds x 6 reviews）
│  ├─ run_reduced.py            # CPU 受限时的缩减 P3/P4（3 workers；中断的试跑，保留作记录）
│  ├─ run_stress.py / run_stress_quick.py / analyze_stress.py / analyze_stress_quick.py  # 探索性高换手压力测试（未跑）
│  ├─ analyze_exp5.py           # 统计、CSV、REPORT_TABLES.md、事后 Ebbinghaus 描述
│  ├─ analyze_p3_nonrecall.py   # 首跑全量 P3 的 promotion/levels/retention（非 recall）表
│  └─ diag_exp4_baseline.py / diag_baseline_regimes.py / diag_coactivation.py / diag_protocol.py
└─ results/
   ├─ p1_raw.json / p2_raw.json / p3_raw.json / p4_raw.json   # 原始逐 run 结果
   ├─ p3_raw_noprobe_bug.json    # P3 首跑（测试探测漏注入 ext；recall 无效，非 recall 字段有效，保留）
   ├─ p3_full_nonrecall.csv/.json # 首跑全量 7 条件 promotion/level/retention 汇总
   ├─ exp5_summary.json, p1_*.csv, p2_*.csv, p3_*.csv, p4_*.csv, ebbinghaus_descriptive.csv
   ├─ REPORT_TABLES.md          # 自动生成的数字表（REPORT.md 引用）
   ├─ verify_baseline.json
   ├─ diag_*.json               # 先验诊断（冻结前）
   └─ P5_STRESS_TABLES.md + p5_stress_summary.json（若跑）
```

## 口径与注意

- **Ebbinghaus 七点只做事后描述**：`[0.582,0.442,0.358,0.337,0.278,0.254,0.211]`（savings，n=1，无意义音节；不是自由回忆），映射到 toy lags 仅作形状类比；未用于调参/选模型。`analyze_exp5.py` 是唯一使用它的地方，且在配置冻结与主结果产出之后运行。
- **不把 toy 结果冒充实人记忆/意识**；lag 是 tick（dt=0.1），无真实时间标定；128 token 高频功能词偏多；共现≠语义关联。
- 原始 `results/p3_reduced_raw.json`/`p4_reduced_raw.json`（若存在）是 CPU 受限时中断的缩减试跑，保留不删；主分析优先使用完整 `p3_raw.json`/`p4_raw.json`。
