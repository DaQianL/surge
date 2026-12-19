# exp3 v2 遗忘曲线：机制冻结配置 + 事后 Ebbinghaus 对照

> **用户 2026-12-18 更正后的口径（本报告第一原则）**：Ebbinghaus 曲线是果不是因，不能拿七点当损失去“拟合出遗忘”。主结论必须是：**先用非 Ebbinghaus 的机制/参数来源冻结配置，再只做一次事后对照**。本报告中 “target-fit” 搜索只作为**诊断上界/曲线可调性附录**，不作为机制证据；真正推荐配置是 `mechanism_frozen`。

## 0. 结论先说

1. **机制冻结配置（推荐，未用 Ebbinghaus 调）+ 一次事后对照：不像 Ebbinghaus。**
   - 配置：v2 `FieldV2Config` 全部默认；只把 `swap_mode` 从整行 row 换手改为**局部 bond 换手**（`field_fit.py`，交换两个接近 token 的各一个伙伴，保持每个 token 的度与总边数 35 不变）。没有参数依据 Ebbinghaus 调整。
   - primary seeds 0–19 recall：`[0.983, 1.000, 1.000, 1.000, 0.933, 0.833, 0.583]`；fresh 100–119：`[1.000, 1.000, 0.917, 0.950, 0.817, 0.933, 0.483]`。
   - Ebbinghaus savings 七点：`[0.582, 0.442, 0.358, 0.337, 0.278, 0.254, 0.211]`。
   - **直接 7 点 RMSE = 0.564（primary）/ 0.535（fresh）**；Pearson r = 0.649 / 0.672。曲线早期几乎满额、lag 2400 仍 0.82–0.93，直到 4800 才明显下降；**不是“早期快降、后期长尾”**。
   - 即使允许事后仿射标定（无机制依据，仅诊断），最佳缩放后 RMSE≈0.087–0.089，但需要 ~0.5× 斜率 + 负截距；归一化形状 RMSE≈0.45–0.48，仍差。**结论：当前机制（默认快/慢层 + bond 换手）不会自然长出 Ebbinghaus 形状。**
   - 这个配置**保留了 priority 兼容性**：idle max 1.14/1.16，seeded meditation max 1.18/1.22（有 active ticks 260/240），message cluster peak 2.24/2.15、takeover 0 tick，interrupt C peak 2.22/2.18 vs A_pre 1.18/1.20、takeover 0 tick；换手均值 11.3/9.3 次/run（max 17/19）。
2. **“直接拿 Ebbinghaus 七点拟合”可以做到看起来更接近的曲线（诊断上界），但代价是破坏机制/优先级，不能当主结论。**
   - 最佳诊断 candidate B（`kappa=3.60, swap_p0=0.01`，其余见 `best_config.json`）：primary RMSE 0.114；fresh RMSE **0.072**；曲线 primary `[.600,.633,.567,.400,.317,.317,.233]`，fresh `[.600,.500,.517,.383,.333,.233,.167]`。
   - candidate A（`kappa=3.60, swap_p0=0.02`）：primary RMSE 0.099，fresh 0.100；曲线 `[.600,.617,.467,.433,.283,.233,.083]` / `[.550,.583,.483,.350,.200,.217,.050]`。
   - **这不是“找到了会遗忘的机制”**：它主要把 `kappa` 从 v2 默认 3.94 降到 3.60，让探针处在“完整关联也可能召不回伙伴”的阈值边缘，于是 20min 处天然掉到 ~0.6；换手只贡献后面一部分下降。并且实测 candidate A 的 idle/seeded 基本不越过 `T_talk`（idle max 0.70/0.64；seeded max 0.72/1.02；active ticks 0/0、0/9）→ **自言自语/优先级被破坏**；candidate B 用同一 `kappa=3.60`，priority 未单独验证，不能默认兼容。
   - 因此 target-fit 搜索只能说明“7 点曲线在这套 toy 里可被参数调到接近”，**不能说明机制成立，也不能作为推荐配置**。

## 1. 因果来源参数 vs 事后验收曲线（分开列）

### 1.1 机制冻结配置（主）——参数来源不是 Ebbinghaus

- `field_fit.py` 复制自 `src/field_v2.py`，只加 `swap_mode`：默认 `"row"` 保持原 v2；本配置用 `"bond"`：
  - 当两个非直接相连的向量 `z_i, z_j` 距离 `< r_prox` 且抽中概率时，各随机选一个当前伙伴 `p(i)`、`q(j)`，交换为 `i-q` 与 `j-p`；
  - 保持每个 token 的度与总边数（35）不变；避免 row 换手一次摧毁整行导致的级联崩塌（row 探索中常见 5k–124k 次 swap、曲线瞬间归零）。
- 参数取值：`FieldV2Config()` 全部默认，不调 `kappa`、`swap_p0`、`beta_*`、`lam_s`、`eta_fs`、`consol_sigma=0`；唯一 `swap_mode="bond"`。理由是机制性的（避免整行换手级联、保持局部伙伴交换），**没有参考 Ebbinghaus 七点**。
- 正式评估 seeds：primary `0..19`、fresh `100..119`；随机 cluster-lag 分配；meditation=False；T=4860；recall=3 个原伙伴在探针 12 tick 内 `a>1.0` 的比例；acquisition 为 t=0..11 所有 cue 同时 ext=10；probe 为 cue ext=4×12 tick。

### 1.2 事后 Ebbinghaus 对照（仅一次）

目标只作事后对照：Ebbinghaus 1885 savings 组均值七点 `[58.2,44.2,35.8,33.7,27.8,25.4,21.1]%`，映射 toy 几何 lag `[75,150,300,600,1200,2400,4800]`。注意 savings 不是自由回忆、原始 n=1；只比较形状，不声称拟合到人。

| lag | 机制冻结 primary | 机制冻结 fresh | Ebbinghaus 目标 |
|---:|---:|---:|---:|
| 75 | 0.983 ± 0.07 | 1.000 ± 0.00 | 0.582 |
| 150 | 1.000 ± 0.00 | 1.000 ± 0.00 | 0.442 |
| 300 | 1.000 ± 0.00 | 0.917 ± 0.18 | 0.358 |
| 600 | 1.000 ± 0.00 | 0.950 ± 0.12 | 0.337 |
| 1200 | 0.933 ± 0.14 | 0.817 ± 0.23 | 0.278 |
| 2400 | 0.833 ± 0.17 | 0.933 ± 0.14 | 0.254 |
| 4800 | 0.583 ± 0.24 | 0.483 ± 0.28 | 0.211 |

直接 RMSE 0.564 / 0.535。**判定：不像。** 当前机制缺少“20min 内大量弱记忆已经掉下去”的早期 hazard，也没有足够的多时间尺度长尾；只在大 lag 才开始下降。看起来更像“高巩固 + 慢衰减”，不是 Ebbinghaus。

## 2. 诊断附录：target-fit 搜索做了什么、说明了什么

> 以下搜索全部以 Ebbinghaus 七点 RMSE 为目标，发生在用户更正之前/期间；按用户最新口径，**只能当作诊断上界**，不是候选机制。

### 2.1 搜索规模与 seeds（披露重叠）

- 搜索 rows：`search_results.json` / `.csv` 共 **54 条**配置（row/bond 多组、异质性、target-fit 等）。
- 搜索 seeds：row/bond 探索用 `[0,1]`；异质性/部分 target-fit 用 `[0,1,2]` 或 `0..5`。**与正式 primary `0..19` 有重叠（0–5）**，所以 target-fit 的 primary RMSE 不是独立验证；fresh `100..119` 未用于搜索，是干净复验，但 target-fit 仍是 Ebbinghaus 目标选出的，不能用它宣称机制。
- 固定单 run T=4860、32 tokens，约 1.0–1.2 s/run（CPU NumPy）；大量 swap 的配置更慢。

### 2.2 直接 target-fit 结果（仅诊断）

| 候选 | 搜索 seeds 表现 | primary 0–19（RMSE） | fresh 100–119（RMSE） | swaps/run（max） | priority |
|---|---|---:|---:|---:|---|
| A `kappa=3.60, p0=.02, bs=5, gd=.8` | 6 seeds RMSE .112 | .600,.617,.467,.433,.283,.233,.083（.099） | .550,.583,.483,.350,.200,.217,.050（.100） | 25.6（38）/ 28.2（37） | **不兼容**：idle max .70/.64、active 0；seeded max .72/1.02、active 0/9 |
| B `kappa=3.60, p0=.01, bs=5, gd=.8` | 6 seeds RMSE .114 | .600,.633,.567,.400,.317,.317,.233（.114） | .600,.500,.517,.383,.333,.233,.167（**.072**） | 13.4（20）/ 13.7（21） | **未单测**；同 `kappa=3.60`，不可假设兼容 |

- 两者都把 `kappa` 从 3.94 降到 3.60；这个改动让探针/关联召回本身进入阈值边缘，**不是通过换手/慢层产生 Ebbinghaus**。A 的 priority 已被实测破坏；B 的 fresh 曲线更接近目标（RMSE .072），但同样不是机制证据。
- 搜索中其它路线：row 换手极易级联（`p0=.2–.5` 或低 β 保护时 5k–124k swaps，曲线 1–2 个 lag 内归零）；bond 换手在默认保护下曲线 [`1,1,1,1,1,.83,.67`] 太慢；增大 p0/减弱保护后变 `[.5,0,0,...]` 式崩塌；加 `consol_sigma=1.2–2.2` 只把 direct RMSE 降到约 .18–.28，且常伴 1k–4k swaps、早期仍 1.0 或全塌。

### 2.3 哪些参数/机制带来什么

- **早期快降**：主要来自把 `kappa` 降到 retrieval 阈值边缘（target-fit A/B）；不是来自换手机制。真实机制中，要早期快降需要低幅/弱关联 token 在 20min 内就有足够高 hazard，或探针/读出本身对弱记忆更苛刻（但后者是读出阈值，不是遗忘）。
- **长尾**：`consol_sigma` 异质性 + 强慢迹保护（βs 大、γdeg 大）可造出少量特别稳的 cluster，但 7 clusters 下方差大、易变成“少数满额 + 多数清零”，且常需大量 swaps；不是干净的指数混合机制。多时间尺度慢分量尚未实现，是下一步可做的机制方向。
- **不是“只靠异质性硬凑”**：target-fit 最终最佳并非靠 consol_sigma，而是靠 kappa 阈值；异质性单独并未给出稳定 direct fit。但反过来说，kappa 阈值路线也不是机制性遗忘——它只是把“回忆率”整体压低，属于目标泄漏。
- **过拟合/复验**：A primary .099 → fresh .100 持平；B primary .114 → fresh .072 反而更好（因为搜索仅 0–5 的选型噪声）。两候选 fresh 仍接近目标，说明 toy 确实有自由度；但不改变“target-fit 不能作因果结论”的判断。

## 3. 优先级兼容性 / 退化检查

- 机制冻结配置（推荐）：`priority_compat` 仅 2 seeds，但结果与 v2 默认行为一致——idle 自发, seeded 冥想可读出, message/interrupt 0 tick 接管；mean swaps 9–11/run，max 17–19，远低于“把冥想/消息打散”的水平。**可作后续优先级的起点。**
- target-fit A：priority 破坏明确（idle/seeded 不过阈值），只可作为“曲线可调性上界”。B 未测；同 kappa=3.60 风险高。
- 退化：row 与低保护 bond 组大量 swap（数百到十万级）；机制冻结组总边数恒 35、度不变（bond 模式）；无 NaN，max_s~1.0–1.2。

## 4. 诚实限制

1. **Ebbinghaus 是 savings、n=1，不是自由回忆**；toy 的 recall 是 3 个伙伴中 `a>1.0` 的比例，离散粗（0/1/3/2/3/1）且只有 7 个 cluster，跨 seed std 很大（0.1–0.38）；7 点 RMSE 对均值噪声敏感。
2. 搜索 seeds 与 primary 重叠（0–5）；fresh 100–119 是干净复验，但 target-fit 由 Ebbinghaus 选参，不能算独立机制检验。
3. 机制冻结配置只改了 bond swap；没有真实共现边权/度分布/token 频率拟合，没有多时间尺度慢分量、没有多级 hazard；它更像 v2 默认的“高巩固慢衰减”，所以不像 Ebbinghaus 是合理结果。
4. priority 兼容只测 2 seeds；没有完整 P-A 协议/statistical test；没有 Qwen/文本生成；纯 toy。
5. 结论不是“机制一定不行”：只能说**在目前这个机制默认配置下，不会自然得到 Ebbinghaus 形状**；若要从机制出发接近它，应引入基于真实数据/频率的非 Ebbinghaus 参数来源（如边权/度/token 频率定 hazard 与慢时间尺度、多慢分量），再做一次 held-out 对照。不能回头用七点残差直接调参洗成“机制成立”。

## 5. 文件与复现

```text
fit_search/
├─ field_v2.py                原 v2 副本（只读对照；fit_protocol.py 用它）
├─ field_fit.py               v2 + swap_mode="bond" 变体（fit_protocol_fit.py 用）
├─ fit_protocol.py            7-lag 协议（row 模式）
├─ fit_protocol_fit.py        7-lag 协议（bond 模式）
├─ search_results.json/.csv   54 条探索配置与记录（Ebbinghaus-target 仅诊断）
├─ formal_eval_mechanism.json 机制冻结配置 primary/fresh + priority 兼容小测
├─ formal_eval_candidates.json target-fit A/B primary/fresh
├─ best_config.json           推荐机制配置 + 仅诊断的 target-fit 候选与警告
└─ REPORT_FIT.md
```

```powershell
$py = "D:\SurgeMind\.venv_cpu\Scripts\python.exe"
cd D:\SurgeMind\experiments\exp3_fluctuation_field_v2\fit_search
& $py fit_protocol_fit.py   # 默认 bond 曲线（2 seeds 示例）
```

（正式 0–19 / 100–119 汇总在 `formal_eval_mechanism.json` 与 `formal_eval_candidates.json`；本目录不修改 `fit_search` 之外任何文件；未跑 Qwen/GPU。）
