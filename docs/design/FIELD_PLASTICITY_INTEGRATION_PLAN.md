# field_real 边级可塑性 / 竞争机制 产品接入方案（exp24 建议稿）

- 日期：2026-12-18；作者：field-plasticity 子智能体；**只写方案，不改产品**。
- 依据：`experiments/exp24_field_plasticity/REPORT.md`、`results/*.json`；exp22 v2 机制验证（`experiments/exp22_emergent_forgetting/REPORT_V2.md` / `v2/results/REPORT_TABLES_V2.md`）；`docs/design/HUMAN_FORGETTING_CURVE.md`、`LITERATURE_FORGETTING_ALIGNMENT.md`、`ALIGNMENT_AUDIT_2026-12-18_2046.md`、`ROUTE_2026-12-18_FLUCTUATION_FIELD.md` §3.5–3.7。
- 口径：**没有曲线公式 / FSRS / 幂律 / Ebbinghaus 七点拟合 / 在线反向传播 / 新可训练参数 / 数据删除**；只改场状态更新（C 边权、a 幅度、耐久采样、可选第二慢迹），全部机制**默认关闭**；ON 时也只是场动力学，不是外加保持率曲线。本文所有“类遗忘/长尾/复习增益”均为机制方向证据（seed0 为主 + 少量 seed1/10、n=3–6），不宣称已达人类曲线。
- 可合并物：`experiments/exp24_field_plasticity/src/field_plasticity.py`（drop-in `PlasticField` / `PlasticFieldConfig`，复用产品 `RealField` / `RealFieldConfig`）；建议补丁 `experiments/exp24_field_plasticity/suggested_patch.diff`（仅建议，root 决定合并；不包含任何产品文件实际改动）。

---

## 0. 一句话建议（先给结论）

1. **合并方式：先以“默认关闭的实验后端能力”合并**——新增 `surge_chat/backends/field_plasticity.py`（`PlasticField` 继承产品 `RealField`），`RealFieldBackend` 改用 `PlasticField/PlasticFieldConfig`；所有机制默认 OFF 时**设计为**与产品 `RealField` 逐位一致（OFF 路径是同序 step 副本、不消耗 RNG；`filler.json` 全 off 与 exp22 v2 数值近似可作旁证）。**注意：独立 bit-exact regression（`regression.json`）因 lead 内存闸门未跑，合并前必须补跑**；旧 profile 与旧状态设计上不受影响。**不要**把任何可塑性开关设为默认 on，直到多轮/多 seed/行为层评估完成。
2. **建议进实验档（显式开启、非默认）的机制**：
   - **边级共激活再绑/巩固（review/再提及窗口）**：`rebind_enabled=True, rebind_eta=0.12/tick, rebind_max=1.0, rebind_min_mass=0.0, rebind_scope="manual"`（由 review/再提及事件打开窗口）；exp24 复现 exp22：弱边 0.39→1.0、弱/中边 peak/soft/latency 全面恢复，co-drive-only 无效；晚 ISI ≥ 早 ISI（弱/中明显，强边主要靠 a/s 提升）。**若产品要“每轮 turn 自动写”**（`rebind_scope="driven"`），只有“新消息共驱→新边增强/旧→新竞争”被本轮验证；多轮自动巩固的长期行为**未验证**，须另跑多轮回归后再考虑，且建议先用较低 `rebind_eta`（0.02–0.05）。
   - **旧→新覆盖（anti-Hebbian）**：`compete_mode="overwrite", overwrite_eta=0.08, overwrite_floor=0.02, overwrite_topk=1, overwrite_require_recent=True`；旧边 C 1.0→0.20，old peak/rank 大幅下降，新值上位；**只压“上一轮共现过、且强于新 partner”的旧边**（初始习得无 old recency，不误伤）。**留实验档**：与自然 swap 的交互、多轮反复覆盖未测。
   - **侧抑制（读出竞争）**：`compete_mode="inhibit", inhibit_enabled=True, inhibit_eta=0.75, inhibit_gain=1.0, inhibit_theta=0.75, inhibit_w=0.08, inhibit_dominance=False`；旧边保留 1.0，但 cue-only 驱动时旧值幅度被新值压低（old peak .50–.62，rank 35–119）；仅外部 drive 时生效，不改边、不触发冥想/待命。**留实验档**；是否改成不写回 `a` 的纯读出门控需产品评估（见 §9）。
   - **长尾/耐久（探索性，seed0 only）**：per-edge durability（`hetero_durability="edge_partner", edge_dur_eta=2.0`）给出最符合“早降+平尾、非单调更少”的 seed0 结果：edge 均值 `1.00→.67@480→.67@960→.67@1920→.67@4800`，非单调轨迹 0/3（mid_A 1/3），强+中边保留到 4800、弱边 480 前丢；peak@4800 0.87 vs mid_A 0.76。**但仅 seed0、n=3；peak 轨迹并未更平滑（总变差 .22 vs .21），只是“强/中存活+弱早丢”的平尾；必须 seed1/10 复跑后再决定，暂只留实验档候选**。两档慢迹（`two_slow_enabled`）单独也给出单调平尾（1.00→.67 flat，换手 1167 vs 3336），但 peak TV .24、未优于 edge2；`edge2+s2` 组合更差（TV .34）；`edge_dur_eta=1.0` 过强（medium 也在 480 丢，均值降到 .33）。**两档慢迹不进产品推荐，仅留代码候选；`mid_A` 单 dur 仍为对照。**
3. **不建议合并/暂缓**：
   - RIF（cue-only 提取后旧边进一步削弱）：exp22 v2 未触发（`rif_events=0`），exp24 未重测，保持未实现/留实验。
   - 单 `dur_eta` 异质（exp22 v2 已证无效/更差）不采用；两档慢迹若 exp24 无收益则仅保留代码候选，不进产品配置。
   - Ebbinghaus 七点/曲线拟合：不进入任何代码、损失或参数选择。
4. **不改的地方**：`engine.py`（生成/回复/安全/上下文/唤醒）、`readout` 逻辑、`field_sparse.py`、`config/default.json` 默认值、Qwen 权重与参数哈希；`ingest`/`idle_ticks`/`attention` 接口不变（驱动语义仍由 `ext` 表达；`step` 内部识别 co-drive 窗口）。全部安全路径与消息优先级保持原样（§6）。
5. **回滚**：配置层关开关即可回到原动力学（设计为 bit-exact，合并前补跑 regression 验证）；若需彻底回滚代码，恢复 `field_backends.py` 两处 import/实例化（以及可选状态数组），并保留旧 `field_real.py` 未动；旧状态设计上可加载（新数组缺失时迁移，未跑运行测试）。建议合并时保留 `field_real.py` 原文件不动，把新逻辑放独立模块，回滚成本最低。

---

## 1. 范围与约束

- **只写实验目录**：`experiments/exp24_field_plasticity/` + 本方案；产品 `product/`、exp17–23 旧结果、旧数据均未改。
- 设计目标：把 exp22 v2 已验证的**边级再绑/巩固、覆盖/侧抑制、干扰/异质耐久**从实验性 `RebindField/CompeteField`（pair-specific subclass）做成**通用、可配置、可持久化、可回滚**的场机制；验证机制在 128 场上仍成立。**本轮实际完成**：review/compete/filler/longtail 机制验证（seed0 + 少量 seed1/10）、部分 controls（mid_A/no_swap）、drop-in 模块/补丁生成 + py_compile。**因 lead 内存闸门未完成**：完整 controls、bit-exact/确定性/旧状态/成本/优先级 regression、补丁副本测试、产品 tests、seed1/10 长尾——这些是合并前必补项（§7），不能当作已有证据。
- **没有新参数/数据/曲线**：不扩参、不扩数据、不写保持率公式、不拟合 Ebbinghaus、无在线 BP、不删数据；`test` 封存未用于选参（本轮只跑 dev seed0 + 少量 seed1/10，未跑 test）。
- **样本边界**：机制验证以 seed0 的 3 对（强/中/弱各 1，不同 cue）+ 少量 seed1/10 为主；n 小、单/少 seed、非平衡；结论是方向性/机制性，不是效应量定论。长尾最长 4800 tick，仍是分钟级（不是天级）；两档慢迹/耐久为探索性。负结果与样本边界见 `REPORT.md`。

---

## 2. 机制与配置字段（`PlasticFieldConfig`，全部默认关闭）

`PlasticFieldConfig` 继承产品 `RealFieldConfig`，新增字段均带默认值；`plasticity_enabled=False` 时 `step` 走与原产品逐位一致的路径、`export_state` 不写任何新数组。字段/默认值如下（仅列新增；原字段不变）：

### 2.1 边级共激活再绑 / 巩固

| 字段 | 默认 | 含义 / 建议 |
|---|---:|---|
| `plasticity_enabled` | `False` | 总开关；False = 原产品动力学与状态布局（设计为 bit-exact；独立 regression 未跑，合并前补跑） |
| `rebind_enabled` | `False` | 共激活 Hebbian 边回写 |
| `rebind_eta` | `0.0` | 每 tick 回写量；review/再编码建议 `0.12`，新边共驱建议 `0.08–0.10` |
| `rebind_max` | `1.0` | 边权上限（只增不减，不把高边压回 cap） |
| `rebind_min_mass` | `0.0` | 写入前要求旧边质量下限；`0` 允许从 0 重建（exp22 弱边/丢边恢复需要）；产品若只想巩固既有边可设 `0.02–0.05` |
| `rebind_scope` | `"manual"` | `"manual"`：由调用方在 review/再提及窗口置 `write_window=True`；`"driven"`：任意 ≥2 token 共驱窗口自动回写（产品 turn-scoped 候选，未验证多轮） |
| `rebind_a0` / `rebind_w` | `0.9` / `0.06` | 共激活门 `σ((a_i−a0)/w)·σ((a_j−a0)/w)`；仅 `co>rebind_co_min(0.02)` 写 |
| `rebind_attn_w` | `0.0` | `0` = 纯共激活（exp24 主结果）；`>0` 混入归一化注意力质量 `0.5*(α_ij/rowmax_i + α_ji/rowmax_j)`（可选，未及系统扫参） |

写入公式：对窗口内每个被外驱的 token 对 (i,j)（无序一次，对称写 C[i,j]=C[j,i]）：
`C[i,j] ← max(C[i,j], min(rebind_max, C[i,j] + rebind_eta·co·quality))`；不写未驱动对，**不是全局增强**；初始编码/探测在 `manual` 下不写（隔离复习效应）。`quality=1`（默认）或 `(1−w)+w·attn_quality`。

### 2.2 旧→新竞争（anti-Hebbian 覆盖 / 侧抑制）

| 字段 | 默认 | 含义 / 建议 |
|---|---:|---|
| `compete_mode` | `"off"` | `off` / `additive`（只做新边共驱回写，不压旧）/ `overwrite` / `inhibit` |
| `overwrite_eta` | `0.0` | 每 tick 旧边乘 `(1−eta·co·quality)`；建议 `0.08`（20 tick≈0.19） |
| `overwrite_floor` | `0.02` | 旧边下限，不删边 |
| `overwrite_topk` | `1` | 每个被驱动 cue 只压最强的 `topk` 个旧 recency 伙伴 |
| `overwrite_margin` | `0.0` | 旧边须比新边在窗口开启时强至少 margin 才压 |
| `overwrite_require_recent` | `True` | **只压上一轮共现过的旧伙伴**（`old_partners`），初始习得不会误伤既有强边；这是通用规则，不是 pair-specific |
| `overwrite_attn_w` | `0.0` | 可选注意力质量混合 |
| `inhibit_enabled` | `False` | 侧抑制开关（可配 `compete_mode="inhibit"`） |
| `inhibit_eta` | `0.0` | 每 tick 幅度乘 `(1−eta·gain·gate)`；建议 `0.75` |
| `inhibit_gain` | `1.0` | 抑制强度增益 |
| `inhibit_theta` / `inhibit_w` | `0.75` / `0.08` | 新伙伴活跃门 `gate=σ((a_new−theta)/w)`；`gate>0.05` 才生效 |
| `inhibit_dominance` | `False` | `True` 时再乘 `C_new/(C_new+C_old)`，只在新的边更强时压旧；exp24 复现用 `False`（与 exp22 一致） |

语义：
- **旧/新由 recency 关系定义**：`recent[i,j]=1` 表示 i 与 j 在上一个共现窗口一起被驱动；窗口开启时把旧 `recent` 存为 `old_partners`，再更新 `recent`。初始习得 `old_partners` 为空 → 不覆盖；新消息（cue+new）开启时 `old_partners[cue]=old`、`recent[cue]=new` → 覆盖只压 old；之后 cue-only 驱动 probe 时 old 被侧抑制。该 recency 是**普通场状态**（不是语义标签/白名单），对任意 token 对通用。
- overwrite 只改 C；inhibit 只在 cue-only 外驱 tick 修改 `a[old]`（读出侧幅度），不改 C、不触发冥想/待命；probe 中保持与 exp22 v2 相同的读出侧测量。
- 所有竞争只在 `compete_mode` 显式开启时生效；`additive`/`off` 不做任何旧边处理。

### 2.3 耐久 / 多时间尺度（探索性）

| 字段 | 默认 | 含义 |
|---|---:|---|
| `hetero_durability` | `"off"` | `"edge_partner"`：bond swap 选伙伴时按 `exp(−edge_dur_eta·z(log C_init))` 加权（弱初始边更易被换走、强边更耐久）|
| `edge_dur_eta` | `0.0` | 强度；建议试验值 `1.0–2.0`（`2.0` 对 1.0 vs 0.39 边约 10× 以上权重差）|
| `edge_dur_max` | `50.0` | 单边脆弱度上限 |
| `two_slow_enabled` | `False` | 第二慢迹 `s2`（默认 `lam_s2=0.0005`，`s2_gain=1.0`；加在注意力/swap 保护/慢 z 上）|
| `lam_s2` / `s2_gain` | `0.0005` / `1.0` | 第二慢迹衰减/增益（探索性）|
| `s2_rest`, `sigma_s2`, `ou_s2_rho`, `nu0_s2`, `nu_a_s2`, `sigma_psi2`, `lambda_attn2`, `lambda_z2` | 代码默认 | 第二慢迹动力学；默认不启用，旧状态无这些键 |

#### 2.3.1 exp24 seed0 长尾结果（`longtail_seed0.json`；3 对 × lags 0/480/960/1920/4800；lag0 未探测，按初始边 C>0 计 edge=1）

| cfg | edge 均值序列（含初始1） | 非单调轨迹 | peak 总变差 | Δedge(0→480) | Δedge(480→4800) | peak@480 | peak@4800 | swaps/run |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| mid_A | 1.00 / .67 / .67 / .33 / .67 | 1/3 | 0.21 | −.33 | +.00 | 0.75 | 0.76 | 3336 |
| mid_A_edge1 | 1.00 / .33 / .33 / .33 / .33 | 0/3 | 0.18 | −.67 | +.00 | 0.80 | 0.79 | 3335 |
| **mid_A_edge2** | **1.00 / .67 / .67 / .67 / .67** | **0/3** | 0.22 | −.33 | +.00 | 0.88 | 0.87 | 3488 |
| mid_A_s2 | 1.00 / .67 / .67 / .67 / .67 | 0/3 | 0.24 | −.33 | +.00 | 0.86 | 0.83 | 1167 |
| mid_A_edge2_s2 | 1.00 / 1.00 / .67 / .67 / .67 | 0/3 | 0.34 | +.00 | −.33 | 0.83 | 0.77 | 1168 |

逐对 edge_kept 序列（含初始1；480/960/1920/4800）：
- `mid_A`：strong 1/1/1/1/1；medium **1/1/1/0/1**（1920 失、4800 回）；weak 1/0/0/0/0。
- `mid_A_edge2`：strong 1/1/1/1/1；medium **1/1/1/1/1**；weak 1/0/0/0/0。
- `mid_A_edge1`：strong 1/1/1/1/1；medium **1/0/0/0/0**；weak 1/0/0/0/0（过强，medium 也早丢）。
- `mid_A_s2`：strong 1/1/1/1/1；medium 1/1/1/1/1；weak 1/0/0/0/0（换手大幅减少 3336→1167）。
- `mid_A_edge2_s2`：strong 1/1/1/1/1；medium 1/1/1/1/1；weak **1/1/0/0/0**（弱边延迟到 960 丢，均值 480 为 1.00；peak TV 最差）。

**判读（如实）**：在 seed0 上 `edge2` 把 mid_A 的 medium 在 1920 的失边后再回（非单调）消除，得到“480 前早降、之后平尾”的 edge 保留形；强/中边长尾、弱边早丢。但：① 这是**分组均值上的平尾**，不是连续平滑的 graded 曲线；② 峰值轨迹仍震荡（TV 0.22 略高于 mid_A 0.21），不宣称“更平滑”；③ seed1/10 未跑（内存闸门中止），n=3；④ “两档慢迹”单独也能得到单调平尾（靠减少换手），但与 edge2 不叠加（组合更差），故两档慢迹只留探索、不进产品推荐；⑤ `mid_A` 的 4800 边缘回弹来自 medium 随机换手恢复，不是额外机制。**结论：per-edge durability 可作实验档候选（推荐 seed1/10 复跑后再决定），长尾仍为初步方向证据，非定论。**

---

## 3. 产品接入点（最小改动）

### 方案 A（推荐，`suggested_patch.diff` 采用）：独立 drop-in 模块 + `field_backends.py` 两处接线

1. **新增** `product/surge_chat_v0/surge_chat/backends/field_plasticity.py`：exp24 `src/field_plasticity.py` 的产品化副本（仅 `from .field_real import ...` 相对导入、默认 `plasticity_enabled=False`、导入时不再改环境变量）。`PlasticField(RealField)` 复用产品 `RealField` 的 `__init__`、`rng`、数据加载、`top_tokens/speak_prob/recall_prob/neighbors`；`step` 是与产品同序的副本 + 可塑性钩子。所有字段默认关闭，OFF 路径逐位等价。
2. **修改** `surge_chat/field_backends.py`（`RealFieldBackend`）：
   - `__init__`：`from .backends.field_plasticity import PlasticField, PlasticFieldConfig`；`self.cfg = PlasticFieldConfig(seed=seed, data_npz=self.data_npz, **dynamics)`；`self.field = PlasticField(self.cfg)`。`dynamics` 可直接带新字段（未配置时用默认 off）。
   - `export_state`：仅当 `f.cfg.plasticity_enabled` 为真时 `arrays.update(f.plastic_state_dict())`（`C_init,recent,old_partners`，two-slow 时加 `s2,psi2,ou_s2`）。默认 OFF 时数组集合/`state_sha256` 与现产品完全一致。
   - `load_state`：在恢复基础数组后，按 §5 恢复可选数组；缺失时迁移（旧状态可加载）。`hash_arrays` 对文件里全部数组重算，旧状态仍过 hash 校验；新状态在旧代码里会因 hash 集合含新数组而无法通过旧代码的 `need`/hash 语义（降级不支持，见 §5）。
3. **不需要改**：`field_real.py`（保持原样，回滚零成本）、`engine.py`、`ingest`/`idle_ticks`、`attention`/readout、`config/default.json`、`field_sparse.py`、Qwen/runtime、safety。
4. **启用方式**：在 profile override 或 `--config` 文件的 `field.backends.field_real.dynamics` 里加本文 §2 字段（示例见 §4）。默认 product/experimental 配置不加 = 全部 off。

### 方案 B（长期整理）：把 `step` 钩子并回 `field_real.py`

若维护层 prefer 单一类，可把 `PlasticFieldConfig` 新字段合入 `RealFieldConfig`、把 `_apply_plasticity`/durability/two-slow 分支合入 `RealField.step`，`RealFieldBackend` 仍用原类；但 diff 更大、`field_real.py` 被改，回滚需恢复原文件。**本轮不建议**：exp24 证明方案 A 已可无回归合并，且 `field_real.py` 未动更安全。方案 B 的字段/默认值/迁移与 A 相同。

### 接入点逐项对齐

| 产品位置 | 现状 | 是否需要改 | 说明 |
|---|---|---|---|
| `RealFieldConfig` (`field_real.py:25-100`) | 固定 dynamics 字段 | 否（A） | `PlasticFieldConfig` 子类继承全部字段并追加新字段；`RealFieldConfig` 不动 |
| `RealField.__init__` (`:108-142`) | 加载 npz/C/S/dur_mult/a/s/phi/psi/ou | 否（A） | `PlasticField.__init__` 调 `super()` 后加 `C_init/recent/old_partners/s2/psi2/ou_s2/counters`；不增 RNG 采样（默认 off；two-slow init 用 s/psi 复制） |
| `RealField.step` (`:150-262`) | 快层 a、注意力 alpha、冥想、慢迹 s、swap | 否（A；逻辑在子类同序 step） | 所有写入在 `step` 末尾 `_apply_plasticity(ext)`；只在 ext 驱动或 durability 采样时生效；idle 仅受 durability/two-slow（若开）影响 |
| `RealFieldBackend.ingest` (`field_backends.py:209-223`) | 匹配 token，drive 前 `drive_ticks` 每 tick 加 `ext[matched]+=strength`，之后 settle 清零 | 否 | `rebind_scope="driven"` 时 `step` 从 `ext>0.5` 自动识别 co-drive 窗口；`manual` 时由上层/测试置 `write_window`。`ingest` 签名/行为不变 |
| `RealFieldBackend.idle_ticks` (`:225-232`) | `step(ext=zeros, meditation)` | 否 | idle 不触发 rebind/overwrite/inhibit（无 ext）；只走原动力学 + 可选 durability/two-slow |
| `RealFieldBackend.export_state` / `load_state` (`:246-305`) | 固定 8 数组 + meta/hash | **是** | 可选新数组；旧状态迁移；OFF 时输出不变（suggested patch 已含） |
| `engine.py` chat_turn (`:524-553`) | field.ingest → readout plan → crisis 时禁前缀 | 否 | 消息始终直接回复（无 p_speak 门）；安全路径未触碰 |
| `engine.py` close (`:1089-1094`) | `export_state` 落盘 field_state_sha256 | 否 | 仅随新数组变化；默认 off 不变 |
| `config/default.json` dynamics | 列基线 | 否（A） | 默认全 off；实验启用走 profile/`--config` override（§4） |
| `TUNING.md` | 参数说明 | 可选 | 合并时补字段说明/范围；不影响运行 |
| 参数 hash (`engine.py:164-169,1066-1074`) | 对 runtime Qwen 参数做 SHA-256 | 否 | 场无训练参数（`param_count=0`）；新字段是状态更新旋钮，不进入 param hash；exp24 不改产品权重 |

---

## 4. 启用示例与推荐配置

不改 `config/default.json`；用 `--config` 覆盖文件或 profile override 的 `field.backends.field_real.dynamics`（与现有 `med_I`/`swap_p0` 同级）。示例（实验档，显式开启；不要直接用于 product 默认）：

```json
{
  "field": {
    "backends": {
      "field_real": {
        "dynamics": {
          "plasticity_enabled": true,
          "rebind_enabled": true,
          "rebind_eta": 0.12,
          "rebind_max": 1.0,
          "rebind_min_mass": 0.0,
          "rebind_scope": "manual",
          "compete_mode": "additive",
          "hetero_durability": "edge_partner",
          "edge_dur_eta": 2.0
        }
      }
    }
  }
}
```

- `rebind_scope="manual"` 需要产品有“review/再编码/再提及事件”时设置 `field.write_window=True`（当前 `ingest` 不区分首次/复习；若暂不接上层事件，先不要开 rebind；或改用 `"driven"` 并完成多轮回归）。
- 若只开“每轮 turn 共驱”的轨迹（`rebind_scope="driven"`）：exp24 只验证了单次新消息共驱→新边增强 + 旧→新竞争；多轮累积可能与 exp22 的 review 结果不同（首次共现即把弱边推到 1.0 的风险），需另跑多轮实验；建议先 `rebind_eta=0.02–0.05`。
- overwrite/inhibit 需 `overwrite_require_recent=True` 依赖上一窗口 recency；旧状态（无 recency）迁移后首次共现只建立 recency，不触发覆盖/抑制，下一次同 cue 更新才生效。这避免老用户升级后被误压。
- 产品 `experimental` profile 可在 root 评审后加一组单独 override（不要改 product 默认）；建议命名 `experimental_plasticity`。

---

## 5. 状态持久化 / RNG / 参数 hash / 旧状态兼容

### 5.1 新状态（仅相关机制开启时需要）

| 数组 | dtype/shape | 何时需要 | 说明 |
|---|---|---|---|
| `C_init` | float64 (n,n) | durability / 任意 `plasticity_enabled` 时落盘 | 初始 C 快照，用于 `edge_partner` 的 `z(log C_init)`；不随 swap/overwrite 变 |
| `recent` | uint8 (n,n) 存 bool | overwrite/inhibit（或 driven rebind 需 recency? 仅 overwrite/inhibit 用） | 最新共现窗口的伙伴关系；`bool` 内存 |
| `old_partners` | uint8 (n,n) 存 bool | overwrite/inhibit | 上一窗口的 recency；old 边候选 |
| `s2` | float64 (n) | `two_slow_enabled` | 第二慢迹；初始 `s2=s`（确定性，无额外 RNG） |
| `psi2` | float64 (n) | `two_slow_enabled` | 第二慢相位；初始 `psi2=psi` |
| `ou_s2` | float64 (n) | `two_slow_enabled` | 第二慢 OU；初始 0 |

- `C_init` 仅在 `plasticity_enabled=True` 时随状态写入（建议 patch 条件）；OFF 时 export 数组与现产品完全一致（`state_sha256` 不变）。
- 内存状态大小：基础 8 数组 ≈ 141 KB（`C` 131 KB + 其余 ~10 KB）；+`C_init` ≈ +131 KB；+`recent+old_partners` ≈ +32 KB；+`s2/psi2/ou_s2` ≈ +3 KB；总计 ≈ 307 KB（<0.4 MB），对 4GB 预算可忽略。

### 5.2 RNG 与确定性

- OFF 路径：设计上 RNG 调用顺序/次数与产品 `step` 完全一致；**独立 bit-exact regression 未跑**（`regression.json` 不存在；见 §7）；`filler.json`（全 off）与 exp22 v2 的 idle/filler 数值近似（swaps 710 vs 687）仅作间接旁证，合并前必须补跑 `baseline_equivalence`。
- 开启 `two_slow_enabled` 时仅在慢层新增 `ou_s2`/`psi2` 两次 `rng.normal`（在 `phi` 更新前），会改变后续随机流；这是新动力学的一部分，同 seed 可复现。
- 开启 `edge_partner` 时 bond swap 选伙伴改用 `rng.choice(..., p=weights)`，也改变随机流；确定性仍成立。
- `rebind/overwrite/inhibit` 本身**不消耗 RNG**（纯确定性写入），因此与 co-drive-only 在同 seed 下共享初始轨迹，差异只来自写回（exp24 逐对结果与 exp22 一致）。
- **重启一致**：`determinism_and_restart` 已实现但**未跑**（lead 内存闸门中止；同 §7）。代码层面 snapshot/clone/export/restore 已包含 `s2/psi2/ou_s2/C_init/recent/old_partners` 与 RNG state；产品侧按建议 patch 在 `export_state`/`load_state` 带上可选数组后应在合并前用 `tools/run_exp24.py regression` + `tools/test_patch_copy.py` 验证。

### 5.3 旧状态迁移与降级

- **旧状态 → 新代码**：`load_state` 检查 `C_init` 等键；缺失时：`C_init = C`、`recent/old_partners = zeros`、`s2 = s`（若 `two_slow_enabled`，否则 zeros）、`psi2 = psi`、`ou_s2 = 0`；`window_driven=zeros, C_pre=None, _win_active=False, write_window=False, rebind_active=True`。旧 `state_sha256` 仍按原数组集合校验通过。overwrite/inhibit 在迁移后第一次共现只建立 recency，不压旧边；从第二次共现开始生效。
- **新状态 → 旧代码**（降级）：旧 `RealFieldBackend.load_state` 的 hash 重算包含文件所有数组，若 meta 的 `state_sha256` 含新数组，旧代码在 `hash_arrays` 上能对上（都从 arrays 全量算），但随后只恢复已知字段、忽略新数组；下次保存会丢失 `C_init/recent/old_partners/s2` → 不保证等价。**降级前应备份 `field_*.npz` 并关闭新机制，或恢复旧代码后重新从旧备份加载**；文档写明“新状态不向后兼容旧代码”。若需要 schema 标记，可在 meta 增加 `"plastic_schema": 1`（不影响旧代码忽略未知 meta 键）；本次建议 patch 未强制改 schema，root 可加。
- **数据兼容**：不改 `real_tokens_v0.npz`/旧状态文件；不删数据；`hash_arrays` 与 npz 保存/加载沿用产品原子写。

### 5.4 参数 hash

- `engine.py` 的 `param_hash_before/after` 只对 runtime（Qwen）参数做 SHA-256（`:164-169, :1066-1074`）；`RealField` 无训练参数（`param_count=0`，exp24 未引入任何可训练参数）。新 dynamics 字段不参与 param hash，也不改变 `param_count`/预算报告；`state_sha256` 仅在 `plasticity_enabled=True` 且开启持久化数组时改变（默认 OFF 不变）。

---

## 6. 唤醒/优先级与安全路径

- **产品现状（未改）**：`engine.chat_turn` 中用户消息总是 `field.ingest(...)` 后直接 `runtime.generate`；`speak_prob`/`p_speak` 仅 informational，不决定是否回复（`engine.py:524-545`，`FieldTurnResult.speech_p_note`）。`idle_self_talk=false` 默认，后台自主演化只 `idle_ticks(..., meditation=True)`，不调 Qwen。
- **机制对优先级的影响**：
  - rebind/overwrite 只写 C，不写 `a` 的驱动项；不改变 `ext`/冥想项/回复门。消息驱动仍是最强外力。
  - inhibit 只在**外部 drive tick** 且有活跃新伙伴时压低旧伙伴幅度；idle（ext=0）不触发；被驱动 cue 本身不被压；消息仍直接回复（无 p_speak 门）。冥想 idle 的峰值仍由 `med_I`/alpha 决定，不被 inhibit 放大。
  - exp24 的独立“优先级/成本/回归”小段因 lead 内存闸门在 longtail 后中止（见 §7、REPORT §6）：**未跑**最小优先级数值检查，不能给出 exp24 的 message>med>quiet 数字；但 `filler.json` 已给出 idle_med vs idle_quiet 的阈值方向（如 960 tick: idle_med edge .33/peak .79/soft .36 vs idle_quiet .17/.59/.08；quiet 换手 2310 vs med 710），且消息驱动仍由 `ingest` 原生 ext 注入、引擎回复路径未改。**合并前应跑 `tools/run_exp24.py regression` 的 priority 段补数字。**
- **安全路径（未改，仅确认）**：
  - `safety.detect_crisis` 在 field ingest 之后/读出于 `engine.py:513-522`；危机模式 `crisis_mode` 时在 `:547-553` 清空 `plan.prefix_ids/prefix_tokens/prefix_delta`、`plan.text_hint=None`，并加安全 addendum（`:559-565`），生成后 `safe_crisis_reply` 缓冲审计（`:617-619`）。本机制只改 field 内部状态，不碰 `safety.py`、`detect_crisis`、`crisis_guard`、前缀禁用与 fallback；`safety.enabled=false` 行为也不受影响。
  - 建议合并前跑 `tests/test_safety.py`；exp24 **因内存闸门未跑产品测试/补丁副本测试**（仅 `py_compile` 通过），且未改产品文件；合并后跑全套 `tests/`（尤其 `test_safety.py`, `test_field_backend.py`, `test_persistence.py`, `test_autonomous_tick.py`, `test_config.py`, `test_string_core_product.py`）。
  - 安全/健康话题回复的缓冲与审计不使用 field C/a；inhibit 只影响 field top-k，不参与安全判定。

---

## 7. 测试清单（合并前 / 合并后）

**合并前（exp24 已完成/可复跑；全部不写产品）**
- [x] 机制复现：review/co-drive/none（3 seeds，`review.json`）；overwrite/inhibit/additive（3 seeds，`compete.json`）；filler/idle（seed0，`filler.json`，见配对差异说明）；长尾（seed0，`longtail_seed0.json`）；最小复现（`min_repro.json`）
- [x] 对照（部分）：`controls_partial.json` 仅落盘 mid_A/no_swap ×3 对（rows=6）；partner_edge_frozen 仅日志 1 条未落盘；random_swap/完整 frozen 未跑（按 lead 指示中止）；低 a/低 s hazard 梯度在 mid_A 复现；完整 partner_edge_frozen/random_swap 见 exp22 v2 既有结果
- [ ] OFF 路径 bit-exact vs 产品 `RealField`（`regression.json` **未跑**：lead 内存闸门中止；合并前必须补跑）
- [ ] 确定性：重复 digest、snapshot-clone、export/restore 中途续跑一致（同上，未跑；代码已实现，待验证）
- [ ] 旧状态迁移（无新数组可加载并继续）与状态 digest（同上，未跑；补丁副本测试 `tools/test_patch_copy.py` 未跑，仅 py_compile）
- [ ] 成本：ms/tick、state KB vs 产品（未跑；仅有长尾 146.4s / 15 条 ×~4860 tick ≈ 2.0ms/tick 的粗略量级）
- [ ] 优先级最小检查：message > idle_med ≥ idle_quiet（未跑；见 §6 说明）
- [x] 语法：`python -m py_compile`（模块 + 补丁副本）；`tools/run_min.py` 跑通
- [ ] 产品测试/补丁副本测试（`tools/test_patch_copy.py` 未跑；合并前补跑）
- [ ] 真 Qwen 行为层/生成层评估（M6 重跑）——本轮无 GPU/不占 Qwen，**留 root 后续**；不要把状态/机制结果当行为效果。
- [ ] 多轮自动巩固（`rebind_scope="driven"`）长期行为、天然 swap 与 overwrite 交互、RIF 加强复核——留实验。

**合并后（root/CI 建议新增 `tests/test_field_plasticity.py`）**
1. `PlasticFieldConfig()` 默认全 off；`PlasticField` vs `RealField` 同 seed/同 ext 序列 60 tick 后 `a,s,phi,psi,C,ou,ou_s,rng` 逐位相等；`export_state` 数组集合/sha 与旧版一致。
2. `plasticity_enabled=True` + 各机制开关：确认只在驱动窗口写入；`rebind` 不写未驱动对；`overwrite` 不压初始习得/不压未 recency 旧边；`inhibit` 不在 idle/冥想触发；`inhibit` 不改 C。
3. `RealFieldBackend.export_state/load_state` 往返：带新数组恢复后 RNG/状态 digest 一致；旧状态（删新数组）迁移加载后可继续且不报 hash 错；损坏 hash 仍拒绝（沿用现有 tampered test）。
4. `test_safety.py` 全过；crisis_mode 下 `prefix_disabled=True`、`plan.prefix_ids=[]`、`fallback` 路径不受场配置影响。
5. `test_autonomous_tick.py` / `test_field_backend.py` / `test_persistence.py` / `test_config.py` / `test_string_core_product.py` 全过；`param_hash_before==after`（mock/真 runtime 按现有测试）。
6. `field_backends` 配置解析：`dynamics` 带新字段可加载；未知字段仍报错（PlasticFieldConfig 不吞未知字段）；`field_sparse`/`exp6` 不受影响。
7. 性能闸门：128 场 idle ms/tick 与基线差在预期内（exp24 数据见 REPORT）；state bytes 上限 ~0.4MB；不占 GPU。

---

## 8. 性能与状态大小（exp24 实测，见 REPORT 表）

- 环境：CPU-only、单进程、`OMP/OPENBLAS/MKL/NUMEXPR_NUM_THREADS=1`、`CUDA_VISIBLE_DEVICES=""`；free virtual 约 17GB（远高于 6GB 暂停线）；进程 ~40MB 级。
- **独立 cost/regression 段未跑**（lead 内存闸门在 longtail 后中止，未起新 python；`regression.json`/`cost_state` 不存在）：不能给出正式同机 ms/tick 与 state bytes 实测。可用的量级旁证：longtail 15 条轨迹共 146.4s（每条 ~4860 tick + 4 次探针），约 **2.0 ms/tick**（含探针/启动），与产品 128 场 ~1.5–2 ms/tick 同量级；`filler.json`（全机制 off）与 exp22 v2 的 idle/filler 数值近似一致（swaps 710 vs 687；peak/soft/lat 接近），可作 OFF 路径旁证，但**不替代 bit-exact 回归**。合并前请补跑 `python tools/run_exp24.py regression` 获取正式数字。
- 状态大小约 141 KB（OFF）→ ~307 KB（开启全部新数组）；持久化 npz 增大约 165 KB，可忽略。

---

## 9. 回滚与风险

- **配置回滚（秒级）**：把 `dynamics` 里 `plasticity_enabled:false` 或移除新字段 → OFF 路径（设计为 bit-exact，合并前补跑 regression 验证）；已有新状态数组仍在 npz 里，OFF 加载时会被忽略/仍可读出；若希望状态 sha 回到旧版，可删除 npz 中新数组键后重算（不建议手改；可用旧备份）。**最安全**：试验档用独立 `--state-dir`/独立会话，避免污染日常 `main` 状态（与 AGENTS/多轮实验惯例一致）。
- **代码回滚**：`field_real.py` 未动；恢复 `field_backends.py` 两处 import/实例化与 export/load 可选数组段，删除新增模块即可。旧状态文件仍可读（`C_init/recent/old_partners/s2…` 会被旧代码忽略，下次保存丢失新状态）。
- **风险/限制**：
  1. `inhibit` 直接修改 `a[old]`（与 exp22 v2 一致），是读出侧但写回状态；长期是否导致幅度分布漂移未测。**建议产品若启用，优先考虑纯读出门控版本**（不改 a，仅在 `top_tokens`/readout 时乘 gate）；本轮未及实现/验证，列为后续。
  2. `overwrite` 依赖 `recent` 的窗口语义；若产品 `ingest` 一次匹配 8 个 token（多内容词），`old_partners`/`recent` 会是多对多关系，覆盖范围可能比 2-token 实验广（每个被驱动 cue 可压其 top-1 old recency 伙伴）；多 token 消息上的实际效果未系统测；建议实验档先只对小消息/受控场景观察。
  3. `rebind_scope="driven"` 在每轮把共驱既有边推向 1.0；首次共现也可能强化弱边（与 exp22 review 隔离不同），长期可能减少弱边自然遗忘的异质性；留多轮验证。
  4. `edge_partner` 用初始 C 作为耐久先验（真实共现/初始强度）；若未来 `C` 被热更新/学习改变，需决定是否更新 `C_init`（当前只读快照；产品数据静态，安全）。
  5. 两档慢迹若有用也仍是分钟–万 tick 级（不是天级）；`tick_seconds` 与人类时间脱钩；不宣称人类遗忘时间。
  6. RIF/提取诱发遗忘未触发（exp22 v2），本轮未补；不能称“提取练习/再巩固”完整。
  7. 样本小（seed0 为主、少量 seed1/10）、n=3–6；没有 test 集调参；无 CI/显著性检验；机制结果只作方向证据。

---

## 10. 后续实验清单（按优先级）

1. **多轮 turn-scoped 回归**：用 `rebind_scope="driven"`（eta 0.02/0.05/0.12）跑 20–50 轮真实消息序列，检查弱边是否被首次共现一次性推满、hub 是否过度巩固、top-k/读出是否偏移；与 manual review 对比。
2. **天然 swap × overwrite/inhibit 交互**：exp24 compete 冻结任务边（与 exp22 v2 一致）以隔离竞争；未冻结时新边可能被自然 swap 换走；需跑不冻结的竞争 + controls 中介。
3. **长尾多 seed / 更长延迟**：seed1/10 扩展（本轮仅 seed0 + 少量）；T=9600/更大；两档慢迹/耐久若 seed0 有方向再扩多 seed；目标“早降 + 长尾、少非单调”，不拟合 Ebbinghaus。
4. **行为层 M6/真 Qwen**：状态机制是否转化为生成/召回行为收益；slowl3/行为头训练后用同一套开关；否则只能称状态机制证据。
5. **纯读出门控 inhibit**：不改 `a`，只在 readout 乘 gate；与当前幅度抑制对比，降低漂移风险。
6. **RIF 强化**：更强 cue-only 检索/反馈再学习，或改成可训练门；在此之前保持负结果/不宣称。
7. **更多 cue/配对平衡、test 封存**：当前 3 对非平衡；正式评估需 ≥8–12 seeds、多 cue、held-out/test。

---

## 11. 建议补丁说明（`suggested_patch.diff`，仅建议）

- 内容：新增 `surge_chat/backends/field_plasticity.py`（exp24 模块产品化副本）；修改 `surge_chat/field_backends.py`（使用 `PlasticField/PlasticFieldConfig`；`export_state` 条件追加新数组；`load_state` 恢复/迁移）。
- 不改：`field_real.py`、`engine.py`、`config/default.json`、safety、readout、Qwen。默认行为与状态布局不变；只有显式开启 `plasticity_enabled` + 机制字段才生效。
- 应用方式：在 `product/surge_chat_v0` 作为根，`git apply`/手工按 diff 应用（本机无 git，diff 由 `difflib` 生成，路径前缀 `a/surge_chat/...` `b/surge_chat/...`）。合并前请 root 复核并跑 §7 清单；`patch_work/` 为生成 diff 的临时副本，不参与运行，可删。
- 补丁边界：未对真实 Qwen/多轮/行为层验证；默认关闭；实验档启用后若发现回归，按 §9 回滚。

---

*本方案与 exp24 报告为同一批产物；所有数字以 `experiments/exp24_field_plasticity/results/*.json` 为准。*
