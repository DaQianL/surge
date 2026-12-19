# P2 fast 召回头 MLP — 计划与实现（2026-12-19）

> 依据：`TRAINING_OBJECTIVES_FAST_SLOW.yaml` → `P2_train_small_mlps.fast_recall_head`；`TRAINING_FRAMEWORK_FAST_SLOW_2026-12-18.md` §2.4–2.5；`ARCHITECTURE_ROLES.md`；`P1_COUPLING.md`（P1 已验收，P2 承接 raw 校准、D≫D_shuf、seeded raw 中段、高幅/高关联→高召回等缺口）。
>
> **边界**：fast 召回头只学“想起哪些 token + 相关包”；**不加载/不反传 Qwen、不跑 Qwen forward、不用 reply NLL/生成/风格**；`tok_emb.npz`（35,759×2048 冻结 Qwen 输入 embedding）只作输入特征；CPU 训练（不抢 slow 的 Qwen GPU 窗口）；product 不改；test 封存；fact_long 仅诊断。

## 1. 模型（`src/p2_head.py` → `P2RecallHead`，约 2.5M 可训练）

每节点输入：
- **场特征 12 维**（来自 P1 fast field，own 与 shuf 同一抽取器）：`a`（幅度）、`s`（慢迹）、`match`（输入 cue→节点软驱动/关联）、`assoc`（cue 经关联 C 的扩散）、`attn`（cue tick 平均注意力耦合）、`recency`（历史驱动迹）、`age`（距今年轮/16）、`role`（user 比例）、`count_log`（log1p 出现次数）、`med_gain`（冥想 tick 带来的幅度增量）、`first_pos`（历史位置 0–1）、`match_logit`（输入关联原始 logit；P2 初版与 match 同列占位，后续可换真实 logit）。
- **冻结 Qwen token embedding 2048** → 学习投影 `2048→512→256`（`emb1` 1.05M + `emb2` 131k；不新建大表，表随 `tok_emb.npz` 只读加载）。
- 拼接 `z=[x_std(12), e(256)]` → MLP `268→1024→768?`（实现：`268→1024→512→256→1` + slot 8×268）：
  - `fc1 268→1024` 275k、`fc2 1024→512` 525k、`fc3 512→256` 131k、`out 256→1` 257；`slot_w 8×268` 2k + slot_b + lambda_p → 合计 **约 2.12M**（含 emb 投影 1.18M + 场特征 MLP 0.93M；实际参数量见训练日志）。
  - 输入特征按训练集 per-feature mean/std 标准化并 clamp ±10（数值稳定，不是概率阈值）。
- 输出：
  - `logit`；**`raw_p=σ(logit)`**（保留用于 ECE/Brier/reliability 校准）；
  - **`effective_gate=σ(gain·logit)`**（gain=3.0 可配；软锐化，不 clip、不硬切）；
  - **召回包**：K=8 槽 `slot_logits = z·slot_w^T + b + λ_p·logit`（λ_p 可学，init 1.0）；`α_b=softmax(slot_logits)`（无硬 top-k）；`bm=mean_k α_b` 每节点软包权重；`bundle=Σ α_b·E`（K×2048，供后续 direct/integrator，P2 不喂 Qwen）；包熵/覆盖/精确率由 `bm` 计算。
- P2 不训场（场权重/动力学固定为 P1 配置：`P1Config(swap_p0=0, med_I=0.6)`；特征抽取 `history 10 tick + cue 8 tick`）；P3 才用召回头反调场参数。

## 2. 数据（`src/p2_features.py` → `data/p2_{train,dev,eval}.pkl`）

- 训练：3600 items = stage_a 1800（age 600 + entity/name/pref/plan 分层 + 其余）+ stage_b 1000（negation/multi_fact/pref/plan/entity/relation 分层）+ natural 800；**P1 已去泄漏：pair/current 与 probes/synth/natural/fact_long 全 0**（见 `logs/build_field_items.log`、`field_stats.json`）。
- dev：192（选 ckpt）；eval：probes35 / synth32 / natural96 / fact_long64（仅诊断）。
- 每个 item 抽 **own**（自身历史 + 自身 cue）与 **shuf**（错历史 j=(i−7)%n 的场状态，但用**本条 cue** 驱动；标签取错历史 j 的 fact/rel → 作为错历史负例）：训练用 `shuf` 做错历史对比；评估用 `shuf` 做 D vs D_shuf。
- 标签（节点级，来自 P1 数据构建）：`fact`（fact/aliases 严格正，2× BCE/覆盖）、`rel`（同句 ±6 窗口内容词 + gold 相关内容，1×）、`pos=fact|rel`；`old`（old_fact）/其余 = 负。正例率：stage_a 15.5%、stage_b 6.1%、natural 11.0%（3600 行混合约 11–13%）。

## 3. 损失（无 Qwen、无 NLL；总 `L` 由 `src/train_p2_head.py`）

```
L = 1.0·BCE_w(raw_p, pos)            # 权重: fact 2.0×, rel 1.0×, neg 1.0×
  + 0.5·Brier(raw_p, pos)             # 可微校准；报告用原始 p 的 ECE/Brier
  + 0.3·Cov(bm, pos)                  # -log(bm_i) 对正 token（fact 2×, rel 1×）加权平均
  + 0.1·(1 − precision)               # precision=Σ bm·pos（每行）
  + 0.6·WrongHistory                  # 同 cue 错历史场：raw_p(shuf) 对错历史正例→0（正例权重 2×）
  + 0.08·MidReg                       # 4·p·(1−p) 均值（软中段抑制；不 clip/硬切；报告其与校准权衡）
```
- 训练：AdamW lr 1e-3、wd 0.01、warmup 40、cosine 到 0.1×、grad clip 1.0、batch 32；`epochs=10`、时间盒 720s（12min）；每 epoch 做 dev 全量 own/shuf 评估（192 items，CPU ~4–8s）并保存 best/last；`results/train_p2_head_seed0.jsonl` 逐 epoch 指标。
- 选择：`score = Brier_raw + 0.5(1−fact_cov) + 0.2(1−precision) + 0.3(1−AUC_pos) + 0.35·mid_raw + 0.25·max(0,.85−high_conf_raw) + 0.25·max(0,.85−high_conf_eff)`（兼顾校准、覆盖、排序、raw 两极化；非 NLL）。
- 多 seed 若时间允许（`--seed` + `--tag`）；先 seed0。

## 4. 评估（`src/eval_p2_head.py` → `results/p2_eval.json`；CPU，无 Qwen）

主（fast 自身）：
1. **校准**：raw ECE/Brier + reliability bins、eff ECE/Brier；raw/eff 各自 high-conf（≤.1 或 ≥.9）、middle-band [.3,.7]、熵；目标：high-conf≥85%、mid<10%（raw/eff 都报）；**不靠 gain 冒充 raw**。
2. **幅度分箱→召回率**：a 8 分位 → 实际正例率、mean raw p、包纳入率；**关联分箱**：match 8 分位 → 实际正例率；Spearman(a,y)/Spearman(match,y)；AUC_pos/fact/rel。
3. **包**：fact_cov / rel_cov / pos_cov / precision / neg_mass；top-k(k=4/8/12/20) fact/rel/pos 召回、complete-fact/complete-pos；top1 fact/pos；包大小与熵。
4. **D vs D_shuf**：own vs 错历史（同 cue）的 eff_pos/raw_pos/high-conf-pos/precision 配对差 + bootstrap 95% CI；D_shuf 的 raw high-conf pos、AUC；预期 own ≫ shuf（修复旧场 D≈D_shuf 的主项）。
5. **冥想无输入抬升**：history 后 10 tick 冥想（无 cue）vs quiet（无 cue）的 p_raw_pos、AUC、fact_cov、raw_mean 差值；报 `lift_p_raw_pos/lift_auc/lift_fact_cov`。
6. **raw 校准缺口/PENDING**：P1 的启发式 raw 中段高；P2 用 Brier/MidReg 训练后报 ECE/Brier 与 high-conf/mid 的权衡；若未达 85%/<10%，如实列出并给 P3 方向（低温/中段正则/更多负例/对比 margin），不靠 gain 掩盖。
7. fact_long 仅诊断（与训练 row-level 0 重叠；known 模板/词重叠，不作主判定）；自然 96 仅参考（弱标签）。
8. 下游 direct/生成**不在 P2**（等 slow 单 Qwen 窗口释放后另排；fast 只报自身指标）。

## 5. 时间线（2026-12-19 12:26 起）

- 12:26–12:30 特征抽取（3600 train own+shuf、dev、eval；CPU ~1–3min，内存 <1.5GB）。
- 12:30–12:45 训练 seed0（CPU，10 epochs/≤12min，时间盒；不占 GPU）。
- 12:45–12:55 eval 全量（probes/synth/natural/fact_long + med-only）；bootstrap。
- 12:55–13:05 `P2_REPORT.md`、更新 P1_MECHANISMS/STATUS/MANIFEST；给 root 关键数字 + ckpt 路径。
- 若时间富余：seed1 复现；mid/high-conf 调参（不改 fast 结构）；P3 用召回头指标反调场参数方案另列。
