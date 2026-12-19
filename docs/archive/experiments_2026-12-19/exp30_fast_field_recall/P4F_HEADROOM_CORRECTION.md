# P4f Headroom 更正 + eval 常数/校准复核 + 开源交接（2026-12-19 16:50–17:05；纯 CPU；未起 Qwen；不读 test/不改 product/不扩参）

> **⚠ 更正声明（2026-12-19 16:50；lead 16:47 指出）**：`F1D_SLOW_INTEGRATION_REPORT.md` §3 与 `P4_PLAN.md §7.14`/`STATUS.md 2.17`/`README` 中 **“headroom≈0 / 最佳常数 trig+1”** 是**符号误读**。
> `score_from` 是 **F1d 内容优先 dev score（越低越好**：`brier + 0.5(1-fact_cov) + 0.3(1-rel_cov) + 0.2(1-precision) + 0.35(1-AUC) + 0.25*raw_mid + 0.15*max(0,.85-raw_hi) + 0.10*max(0,.85-eff_hi) + 0.50*max(0,.20-D_shuf)`）；**不是 F1 指标**（>1 是分数尺度/惩罚项所致；GLM 的“>1”质疑是误读，但报告必须写清“越低越好、非 F1”）。**以下为正确数值/方向；原错误表述全部撤回。**

## 1. 正确数值：dev-192 headroom（`results/p4f_headroom.json`；oracle/dev 上界，非可部署）
- **BASE F1d off：score .95320（基准）、D−Dshuf .42238、fact_cov .21054、precision .62716、raw_hi .63562、raw_mid .10531、ECE .03301、brier .08148**。
- **常数 mod（负 scoreΔ = 更好）**：
  - **trig−1：score .93766（Δ −.01554 = 更好，dev 最佳常数）**；D .41164（Δ −.01074 = 变差，**在 δ=.02 内**）；fact_cov .20302（−.00752，略差）；rel_cov .04068（+.00145）；precision .62782（+.00066）；raw_hi .68140（+.0458）；raw_mid .07834（−.0270）；ECE .02509（−.0079）；brier 更低。
  - **real_mean：score .94378（Δ −.00942 = 更好）**；D .41355（Δ −.00883 = 变差，δ 内）；fact_cov .20689（−.00365）；raw_hi .66149（+.0259）；raw_mid .08936（−.0160）；ECE .02746（−.0056）。
  - gain0.9：score **.90776（Δ −.04544 = 更好）**；D .33604（Δ **−.08634 = 变差，远超 δ**）；fact_cov .20405；raw_hi .80351（+.168）；raw_mid .04845（−.057）；ECE .04212（+.009）。
  - gain1.1：score .99440（Δ +.0412 = 更差）；D .44812（+.0257）；raw_hi .57116；ECE .06484。
  - med0.7：score .94484（Δ −.00836 = 更好）；D .40984（−.01254，变差但 δ 内）；raw_hi .65906；mid .09112。
  - med1.3：score .95888（Δ +.00568 = 更差）；D .42851（+.0061）；fact_cov .21248（+.0019）；raw_hi .62217。
  - attn0.8：score .95036（Δ −.00284 = 更好）；D .42011（−.00227）；attn1.2：score .95513（Δ +.00193 = 更差）；D .42262（+0.0002）。
  - **trig+1：score .96512（Δ +.01192 = 更差，不是最佳）**；D .42549（+.0031）；raw_hi .61164；mid .12710；ECE .04343。**原报告写“trig+1 最佳”方向相反，撤回。**
  - noise .7/1.0/1.3：score .95295/.95284/.95294（Δ −.00025/−.00036/−.00026，几乎无差）；D .42222/.42152/.42069（≈base）。
- **oracle 逐 item gate bias**：fact 目标 score .95320（Δ 0）；pos 目标 .95562（Δ +.00242 = **略差**；bias 均值 +2.15 近全局上移，eff_hi .912→.826）→ **单纯 item gate bias 无正 headroom**（此条仍成立）。
- **oracle 逐 item mod 选择**（12 配置按 own fact 目标选）：**score .90347（Δ −.04973 = 更好！不是更差）**；D .38892（Δ **−.03346 = 变差，超 δ**）；fact_cov .21123（+.00069）；rel_cov .04021（+.00098）；raw_hi .79937（+.164）；raw_mid .04961（−.056）；ECE .03853（+.0055）；brier .07741（更低）。选择分布：gain0.9 94 / gain1.1 45 / med1.3 21 / trig−1 10 / trig+1 8 / med0.7 6 / off 5 / real_mean 2 / attn1.2 1（192）。
- **正确结论（dev）**：**score/校准确有 headroom**（oracle −.0497、最佳常数 trig−1 −.0155、real_mean −.0094；oracle 主要靠 gain0.9/gain1.1 的校准上移），**但伴随 D_shuf tradeoff**：oracle D −.0335 超 δ；gain0.9 D −.086 远超 δ；trig−1/real_mean D −.0107/−.0088 在 δ 内、fact_cov 略降。**不是“headroom≈0”；是“headroom 主要在 score/校准且与 D_shuf 分离存在 tradeoff”**。且 **slow real 实测 D .41355（变差 .0088）、real<zero（S fail）→ slow 本身没对准这个 headroom**（常数/校准策略才是 headroom 来源，非 slow 信息）。

## 2. eval 复核（仅一次；冻结 F1d + 同管线；dev 选参）`results/p4f_eval_mods.json`
> 说明：eval 各 split 的 score 是**该 split 内**的 content score（与 dev 全体 .9532 不同尺度：probes 1.214、synth .854、fact_long .733、natural 1.206）；**scoreΔ<0 更好**；D_conf = 配对 per-item D 差（差<0 = D 变差；CI 下界 ≥ −.02 为 δ 容差）。config 与 dev 相同（slow_on：swap base .02、trigger 进 drive；off 无）。

| split | config | scoreΔ | D−Dshuf (off→) | D_conf [CI] | covΔ | hiΔ | midΔ | ECEΔ |
|---|---|---:|---|---|---:|---:|---:|---:|
| probes (.0893) | **trig−1** | −.00010 | .08808 | −.0012 [−.0047,+.0022] | −.0005 | −.0026 | −.0047 | −.0014 |
| | **real_mean** | −.00060 | .08632 | −.0030 [−.0075,+.0014] | +.0000 | +.0044 | −.0056 | +.0005 |
| | gain0.9 | −.0150 | .05390 | **−.0354 [−.0539,−.0161]** | +.0015 | +.1487 | −.0486 | +.0209 |
| synth (.5294) | **trig−1** | +.00082 | .53026 | +.0008 [−.0080,+.0111] | −.0063 | −.0044 | +.0044 | −.0002 |
| | **real_mean** | −.00160 | .53033 | +.0009 [−.0060,+.0094] | −.0030 | −.0011 | +.0022 | −.0003 |
| | gain0.9 | −.0073 | .46315 | **−.0663 [−.0842,−.0498]** | −.0046 | +.0154 | −.0033 | +.0150 |
| fact_long (.7053) | **trig−1** | +.00237 | .69633 | −.0090 [−.0207,+.0022] | −.0101 | −.0033 | −.0005 | +.0032 |
| | **real_mean** | +.00121 | .69922 | −.0061 [−.0157,+.0031] | −.0058 | −.0019 | −.0014 | +.0025 |
| | gain0.9 | −.00033 | .60909 | **−.0962 [−.1189,−.0753]** | −.0124 | +.0148 | −.0067 | +.0168 |
| natural (.1909) | **trig−1** | −.00117 | .15073 | **−.0402 [−.0452,−.0352]** ✗超δ | +.0000 | +.0519 | −.0370 | −.0129 |
| | **real_mean** | −.00062 | .16811 | **−.0228 [−.0264,−.0192]** ✗超δ | +.0000 | +.0288 | −.0217 | −.0074 |
| | gain0.9 | −.01120 | .09504 | **−.0958 [−.1071,−.0851]** ✗ | +.0000 | +.2025 | −.0811 | −.0040 |

- **eval 复核结论（不掩盖）**：
  1. **dev 的 score/校准 headroom 在 eval 上不稳定/基本不复现**：trig−1 在 probes −.0001、synth **+.0008（更差）**、fact_long **+.0024（更差）**、natural −.0012（微好）；real_mean −.0006/−.0016/+.0012/−.0006（正负混合、幅度 ≤.0016）→ **远小于 dev 的 −.0155/−.0094**；dev 选参有明显过拟合/分割差异。
  2. **D_shuf 在 natural 超 δ**：trig−1 natural **−.0402 CI [−.0452,−.0352]**、real_mean natural **−.0228 CI [−.0264,−.0192]**；fact_long trig−1 CI 下界 −.0207 略低于 −.02；gain0.9 四个 split 全超 δ（−.035…−.096）。→ **C（δ=.02）在 natural 不通过**。
  3. **因此：trig−1 / real_mean 常数不能记为“跨 split 稳定通过的 fast 校准启发式”**；不采纳；**F1d 默认不变**。仅记录：**dev 上 score/校准有空间（oracle −.0497；trig−1 −.0155；real_mean −.0094）但伴随 D tradeoff，且 eval 不复现/在 natural 超 δ**；gain0.9 的 score 改善以 D 大幅退化为代价。
  4. **F1d-slow 训练崩、F1d+slow-on 场 S fail、F1d 仍默认最优/不换、不 direct 结论不变**。
- **可解释含义**：headroom 主要在 **全局校准/raw gate（gain/trigger 等常数偏移）**，不是逐 item slow 信息；常数策略在 dev 上可调分，但 natural 的 D_shuf 分离被牺牲且 eval 增益不复制 → 不能作为机制完整候选，也不能在不伤 D 的前提下直接当校准补丁；如未来做校准，应在**多 split 预注册 δ、paired CI、且先证明不伤 D_shuf/natural**，并区分“校准策略（非 slow）”与“slow 机制”。

## 3. 预测力探针（bounded step 2；CPU；未训 selector）`results/p4f_eval_mods.json::predictability`
- 用 **slow6+hsum13（19 维，F1d-slow 头所见同款；非直接 h 768-d）** 预测 dev 逐 item D 增益（trig−1 vs off、real_mean vs off；5-fold CV ridge）：
  - `predict_D_gain_trig_from_slow19`: **CV R² .5357、Pearson r .7358**（n=186）；`predict_D_gain_realmean`: **CV R² .5839、r .7653**；`predict_D_off`: CV R² .3266、r .5825。
  - 逐 item 方向：trig−1 改善 D 的样本占 48.4%；real_mean 55.2%（接近随机）。
- **如何解读（不过度）**：h/slow19 对“某样本在常数调制下 D 会怎么变”**确有预测信号（R² .54–.58）**——但**该信号主要对齐的是 D 变化（且常数调制带来的 D 多为负/混合），并未对准 score/校准 headroom**；oracle 选择 94/192 是 gain0.9（校准上移）→ D 损失 −.086（超 δ）；而 **real slow 实测 D 变差、real<zero（S fail）**，说明 slow 特征中可预测的部分没有转化为“选对 mod 后 D/score 双赢”。
- **bounded step 2 判定**：探针显示“h 有预测力，但与 headroom 不对齐（score/校准 vs D 分离 tradeoff；常数 eval 在 natural 超 δ）”；按 lead 规则（对齐才训 selector）→ **不训 h→gate/mod selector；不再开 slow→fast 训练线**；保留为“可解释失败：不是无空间，是空间在 score/校准且带 D 代价、slow 未对准/无可用对齐信号”。（未测直接 h 768-d；未来可用 train-only 的低秩 h→残差/校准预测再验。）

## 4. 收口（DORMANT / NOT ENABLED；用户 17:02/17:05）
- **保留 slow→fast 接入路径但不启用**：保留 `src/slow_fast_features.py`、`src/p4f_*.py`、`data/p4f_*`、`checkpoints/p2_recall_head_p4f_slow_best.pt`、`p2_recall_head_p4f_base600_best.pt`、`results/p4f_*`、`F1D_SLOW_INTEGRATION_REPORT.md`、`SLOW_FAST_COUPLING_REPORT.md`、本文件；**不删除、不接产品、不默认开启**（状态：DORMANT / NOT ENABLED；研究接口）。
- **F1d = 默认性能最优/fallback；plain F1d = 单模型 direct 基线；hybrid-v4 = 实验档 direct protocol candidate（非产品/非全过/人评 PENDING）；无机制完整主候选（M+C+S 均未全过）；不宣称 slow 有效；不宣称校准启发式可用**。
- **最小复现接口**（给未来研究者；只读研究数据，禁用 test；不扩参）：
  - slow_mod 来源：`results/p2/run6_flatcos/p2_model.pt`（exp31；`SLOW_MOD_INTERFACE.md`）；输入 exp30 → z_ctx/z_cur（`src/p4f_qwen_extract.py`，prompt=system+own history≤8+current，cap 256，z_cur=h[P-1]、z_ctx=mean(h[:P-1])；无 target/gold）→ `p2_common.row_light/apply_input_prep` → `P2SlowNet` → `run_cur_only`/`run_states`（natural 持久）→ `slow_mod`（6 标量；75% P1+25% learned；低方差）。
  - fast 特征：`src/p4f_build.py::extract_p4f`（slow6+hsum13 条件；swap base .02×swap_rate；trigger→drive ×3.0×(1+0.20·t)；off 精确=原 p2 X）；F1d-slow 头 `src/p2_head.py`（`slow_dim>0` 时 FiLM+slow_gate）；训练/评测 `train_p2_head.py`/`eval_p2_head.py`（`--slow-dim 19`；P4f ckpt）；数据 `data/p4f_*.pkl`（600 train 分层 + 192 dev + 227 eval；5 变体）。
  - 对照：`p4f_eval_mods.py`（常数 mod eval 复核）；`p4f_headroom.py`（dev oracle）；`p4f_ab_summary.py`；`p4f_build.py`（slow 特征）；**开关**：slow on 用 `p4f_eval_{real,zero,shuf,med}` / F1d-slow ckpt；slow off 用 `p4f_eval_off`（=A0）或 F1d ckpt；**默认关闭**。
  - **不要用 test；不要用 eval gold 造 slow 特征/词表；不要扩参（F1d 2.31M 未欠拟合）；不要单看 dev score（eval 复核显示 dev 过拟合/分割差异）；不要用 p>0.05/CI 重叠当等价，用预注册 δ 的 paired CI 下界 + M/C/S**。
