# exp31_slow_blackbox — P2 PLAN（黑盒 slow：真实冻结 Qwen 特征 → 低秩/风格目标 + 内容对抗/正交 + slow_mod/gate 校准 + direct 语气测试）

> 状态（2026-12-19 12:20）：**P2 准备/计划，尚未训练、尚未加载 Qwen**。顺序：P1（机制）→ **P2（小 MLP；本计划）** → P3（用 MLP/direct 反调机制）→ P4（扩数据/参数/产品）。等 root 确认 fast P1 完成 + ping 单 Qwen GPU 窗口后，才可 `extract_qwen_features.py` 真跑与训练；当前仅 CPU 文档/脚本/dry-run（tokenizer only，无 Qwen 权重）。
> **执行结果（2026-12-19 12:25–12:55）：已上单 Qwen 跑 P2 尝试 1，未通过预注册门禁；负结果/ceiling/下一步见 [`P2_REPORT.md`](P2_REPORT.md)。** 实际：正确历史特征 train 4000/val 1200（peak 4.18GB）；G1 FAIL、G4 FAIL、G2 仅 raw-lowrank run1 PASS（残差 target 不可学）、G5 PASS；direct/test 未跑；不宣称泄漏已修。本计划保留为预注册方案；§3.3 门禁按原样执行（未通过）。
> 依据：`docs/design/TRAINING_OBJECTIVES_FAST_SLOW.yaml`（P2、`soft_gate_polarization`、`user_reminder_12_20_string_gaps`）、`SLOW_BLACKBOX_AND_ALIGNMENT.md`、`P1_COUPLING_AND_TRIGGER_SPEC.md`、`ARCHITECTURE_ROLES.md`。P1 报告 `P1_MECHANISMS.md`（含欠账矩阵 §6）。
> 红线：Qwen 冻结、只前向/缓存（无反传/无训练/无 LoRA）；单 Qwen 串行（与 fast 共用同一窗口，不双 Qwen）；显存峰值 <7.2GB、free virtual <6–7GB 暂停报 root；不训内容/不 reply NLL/fact/state-probe 内容目标；不用手写 tone/策略/11act 标签；不改 product；不删数据；不混 eval/probes/fact_long 进 slow 主训练；test 封存只最终一次；无硬阈值/clip 冒充；负结果如实。

## 0. P1 交接：P2 必须修的缺口（P1 验收已确认）
| 缺口（P1 负结果/未训练） | P2 必须做的修复 |
|---|---|
| **内容泄漏严重**：P1 固定随机状态 full-history topic 探针 acc **1.000** vs zero .125 / shuffled .196；orth top2 ridge .875、top4 .625、top6 .25 —— **但 12:25 CPU 补测 cosine kNN：orth top6 状态上 kNN 仍 .911（full kNN .875）→ 正交只去掉了线性可解方向，内容仍非线性可恢复；ridge-only 会假通过** | 真实数据 + 冻结 Qwen 特征上重建泄漏探针；训练内 **GRL 对抗 + 正交投影 + 低秩瓶颈 + 内容残差 target**；**多探针族（ridge + kNN + RBF/小 MLP）+ full/zero/current-only/shuffled 消融**；目标 full 不显著优于 shuffled/current-only 且 style 仍可预测；不把 fact 当 slow 目标；预注册门禁/失败分支见 §3.3 |
| **raw gate 未校准**：P1 raw tone high-conf 72.09% / raw content 16.28%（effective 100% 靠 gain=3 软锐化；P1 无标签，不能报真 ECE） | 用**黑盒自监督校准目标**（Δstyle/Δcontent-risk，见 §4）训练 gate 头；BCE + middle-band 正则 + 熵；**raw 与 effective 都报 high-conf/mid/熵/Brier/ECE（对自监督目标）**；目标 raw+effective 均 ≥85% high-conf、<10% middle（不靠 clip/硬切；gain 2–4 只做软锐化） |
| **输入是占位轻特征** | 换**真实冻结 Qwen 特征**（`z_ctx`/`z_cur` 只从 context+current 取；`z_reply` 仅作目标，不作为 slow 输入）；保留 light features 作辅助/对照；不加载 Qwen 训练 |
| **slow_mod 固定映射未验证** | P2 训练小学习头 `h_slow→6 软修饰量`（可与 soft-token 头共享 trunk），与 fast `string_coupled_p1.py` 联合验证：同 fast 输入/历史、不同 slow 状态 → fast 场幅度/冥想/换手/p_speak 分布可测不同（报差值/分布），内容不恶化；P1 的 quiet/med 方向（med_I↑、quiet swap/noise↑等）保留为初始/正则先验，可学习 |
| **soft-token 头是固定随机占位** | 训练 6–10M soft-token 头（+状态/特征编码），`h_slow→K×2048`；最近邻 Qwen 词/范数/熵只读检查；硬 token LM head 仅可选对照（不把 slow 训成语言模型） |
| **无 direct 语气效果证据** | P2 做 direct 生成测试（§6）：同 current 不同历史 slow prefix vs zero/shuffled/random；独立盲评 judge + 内容保持 + 人评 ≥12–16 条；若 prefix 被底座忽略→报边界，另案 integrator（不回头 NLL 训 slow） |
| **quiet/med 终点漂移相近（1.436 vs 1.376）** | 保留真实数字；差异在范数/步动/相位/噪声/门控/slow_mod；不硬造差异；P2 用 slow_mod 验证对 fast 场的影响 |
| **τ 未训练** | P1 只证梯度连通+初始不塌缩+时间尺度分层（corr(logτ,retention)=.976）；P2 训练后报 τ init→final、移动>5%/20%、重排/顺序、是否塌缩；不动则 P3 调 tau_lr_mult/init/noise/惯性 |

## 1. 数据切分（text only；不拿 exp28 手写标签作 slow 目标）
- 主数据：`exp28_behavior_scale/data/labeled_{train,val,test}.jsonl`（312,193 / 5,730 / 6,030；aux_counseltraj unfiltered；只读 `context/user/assistant` 文本、dialogue_id、turn_index；**不读 strategy/act 当 slow 目标**；risk_flags 仅统计，不做安全结论）。
- `pilot_train`：`dialogue` 级抽样，目标 **4k–20k 轮**（建议先 `--dialogue-mod 18 --max-rows-train 12000`，约 400 对话/12k 轮；若 GPU 抽取快可放到 20k）；**按 dialogue 切分**，不跨 train/val/test；train 内按 dialogue 有序（turn_index 排序）供时间/顺序/next-state。
- `pilot_val`：全量 5,730 或抽 2,000（`--max-rows-val 2000`；按对话选，不拆同一对话）；用于：隐状态预测/泄漏/顺序/校准/τ 选型（**不用手写标签**）。
- `pilot_test`：6,030 封存；仅最终配置冻结后 `--allow-test` 抽/全评一次；**不在 P2 训练/调参/泄漏探针里读**。
- **不混**：exp7 test 52（封存）、exp19/23 eval probes/synth32/fact_long（不作为 slow 训练/主评估；`fact_long` 仅可作内容保持/泄漏诊断并标注污染）、exp27 内容 ckpt/数据（已清理）。
- **direct 语气测试 prompts（固定、held-out，不用于 P2 训练）**：建议从 exp28 val 中再按 dialogue 留出 24 条（context 6–10 条消息 + current；不含慢训练对话）；可另加 **12 组同 current 不同历史反事实**（同 current + A 支持性/B 冲突历史，8–10 轮；这两个历史不用于训练）。
- **内容保持 guard 集（仅 eval）**：exp25 `synth_plus/dev.jsonl` 中 16 条 `fact_age≤7`（不同 fact_type；held-out；慢训练完全不用 exp25）用于 direct 中“换语气但事实/内容不丢”；另可加 8 条无事实闲聊（检查不胡说/不跑题）。
- 数据切分文件产物：`data/pilot/{train,val}_index.json`、`data/eval_prompts/direct_tone.jsonl`、`data/eval_prompts/fact_guard.jsonl`（P2 开始时生成并记 SHA/泄漏检查：train vs eval prompts current/pair 不重叠；test 不参与）。

## 2. 真实冻结 Qwen 特征抽取协议（`src/extract_qwen_features.py`，已写+dry-run；**未跑 Qwen**）
- 模型：Qwen3.5-2B frozen（`D:\models\qwen3.5-2b-official`），hidden **2048**，bf16（CUDA）；只前向 `torch.inference_mode()`；不反传、不训练、不 LoRA；通过 product runtime 加载一次（原 `create_runtime`），无第二份 Qwen。
- 输入：system（短中性 `SYS_HARNESS`，同 exp27/23/19）+ 最近 ≤8 轮 context + current user；用 `surge_chat.context.build_prompt`（与产品/旧实验一致）；**prompt cap 256**（budget 含模板；记录 kept/dropped history turns、user_truncated）；target = assistant gold + `IM_END`，**cap 64 tokens**（记录截断）；P1/exp27 经验：cap target64/prompt192/batch2 训练峰值 5.83GB；此处只前向、prompt 256/target 64、batch 8 预计峰值 <6.5GB（以实测为准；>7.2GB stop/降 batch 并报 root）。
- 前向：`full_ids = [prompt_ids; target_ids]`；`out = rt.model.model(input_ids=full_ids, attention_mask=ones, use_cache=False)`；取 `last_hidden_state`（末层输出，进 lm_head 前；不取 logits；不训练）。
- 缓存特征（fp16；`features_{split}.npz`；`extract_stats.json`）：
  - `z_ctx [2048]` = `mean(h[:P-1])`：context+history 表示（无回复；慢输入/内容基线）；
  - `z_cur [2048]` = `h[P-1]`：生成位 hidden（当前 user 在上下文中；慢输入/current-only 基线）；
  - `z_reply [2048]` = `mean(h[P-1:P-1+T])`：预测 reply token 的隐状态（**仅目标**，不喂 slow 输入）；
  - `z_reply_last [2048]` = `h[P-1+T-1]`；可选 `z_user`（current token 位置 mean，P2 可加）。
  - 注意位置对齐：causal LM 中 `h[P-1+j]` 预测 target token j；target token 本身不进入 slow 输入；不需要对 Qwen 反传。
- 单 Qwen 串行：与 fast 共用同一 GPU 窗口，同一时刻仅一个 Qwen 进程；**先 fast P1/P2 需要时优先**；slow 抽取放窗口内串行（不做双 Qwen；不并行占显存）。预计：12k train + 5.7k val = 17.7k 轮，batch8、seq~150–300、Qwen 2B bf16 前向：约 **3–8min**（含 load ~10–15s；以实测为准）；峰值 `<6.5–7GB`；`--max-peak-gb 7.2` + `--max-seconds` 可硬停并保存 partial；`--allow-test` 才读 test。
- 已 dry-run（仅 tokenizer，无 Qwen 权重）：val 前 6 条 prompt_len `[71,137,101,85,55,67]`、target_len `[29,42,20,30,10,25]`、kept_hist=0（因 dev 前几条 context 为空/短）；说明 pipeline 通；真实抽取前先 `--dry-run --dialogue-mod 18 --dry-limit 32` 抽查 cap/truncation（不加载 Qwen）。

## 3. P2 目标：黑盒风格残差 + 内容探针（不用手写标签、无 reply NLL/fact 主目标）
### 3.1 黑盒目标定义（在 `extract` 后的离线特征上计算；仅 train 拟合，val 选型，test 封存）
1. **风格目标 `z_style`（低秩/风格残差）**：
   - 先拟合 **内容可预测分量**：用 train 的 `[z_ctx, z_cur, 轻特征/current 文本特征]` → ridge 预测 `z_reply`（闭式；不涉及 slow/Qwen 反传）；残差 `r_reply = z_reply − content_pred`（“超出 content 可预测部分”的怎么说）。
   - 对 `r_reply` 做 PCA/截断 SVD：取 top-r（建议 r=64–128；以 val 解释方差/下游效果定）；`z_style = U_r^T (r_reply)`（r 维）或重建分量；报告方差解释、与 content 残差相关、top PC 的 token/样例可读性（只作诊断）。
   - 备选：不先残差，直接 `z_reply` 的 style 子空间（top-r 去除 content 子空间的正交补）；P2 对比 A/B，选 val 上“泄漏低且可预测”的版本；不把 gold 回复当 slow 输入。
2. **内容目标 `z_content` / 探针**：
   - `z_content_reply` = `z_reply` 中 content 可预测分量（`content_pred`）或 `z_ctx` 的内容方向；**哈希内容 bag**：对 `assistant` 文本做 signed char 3-gram 哈希（64/128 桶）作为内容占位目标；**真实 fact/实体**：用 exp25 `synth_plus/dev`（16 条 fact guard）或 exp19/23 `fact` 字段（仅作泄漏探针评测，不进训练目标）做 fact-token/alias 泄漏测试。
   - 内容探针 `g_content(h_slow)`（训练专用、不部署；小线性/MLP + GRL）：从 `h_slow` 预测 `z_ctx/z_content`/哈希内容 bag；**目标：泄漏探针不显著优于 shuffled/current-only 基线**；报告 R²/AUC/acc、差值、CI（bootstrap 500）。
3. **不用的**：reply NLL（整句/内容）、fact/state-probe 内容主目标、手写 tone/策略/11act、shuf-NLL 内容 margin、生成句子适配器；Qwen 永不反传；旧 exp19/23/27 内容目标不复活。

### 3.2 内容对抗 / 正交 / 瓶颈（P2 必做；P1 只在探针里验证方向）
- **输入侧**：slow 输入只用 `z_ctx`/`z_cur`/轻特征（**不含 `z_reply`/gold 内容**）；`z_reply` 只进目标与探针。
- **低秩瓶颈**：`h_slow`（768）→ 投影到 style 子空间/低秩（例如 64–128 维风格隐变量 + 6 soft tokens 头共享）；内容信息进不去/被压掉；对比 full state vs 低秩状态泄漏。
- **GRL 对抗**：训练专用 content probe `g_content(h)`（2 层小 MLP/线性）预测内容占位（哈希 bag/`z_content`）；slow 编码器收到反转梯度 `−λ_adv·∇L_probe`；λ_adv 按 val 泄漏/风格权衡选（0.1–1.0 网格）；probe 不部署、不导出。
- **正交投影**：从 train 估计内容子空间 `V_content`（对 `z_content`/哈希 bag 做 ridge/PLS；或从 `z_reply` 的 content 主方向）；对 `h_slow`/soft-token 输入加 `L_orth = ||(h_unit @ V^T)||²`（或直接在 h 后投影 `h − (h V^T)V`）；P1 正交化 top4/top6 降到 .625/.25 仅方向验证，P2 做训练内约束。
- **输出侧**：content-preservation gate（见 §4）与 direct 内容保持 guard（§6）作为第二道闸；不靠 gate 掩盖泄漏。
- 评估：每个 ckpt 必报 full/zero/shuffled/current-only 内容探针（真实数据 + 合成 fact guard 两套）；若 full 显著 > shuffled（如 >5–10pt）或 R² 高→调 λ_adv/瓶颈维度/正交；目标：**内容泄漏不显著 / 接近基线**，同时 style 预测优于 shuffled-history/current-only。

### 3.3 内容泄漏专项 CPU 预审（2026-12-19 12:20–12:35；`results/leak_mitigation_sim.json` + `content_leak_probe.json` 补测；不加载 Qwen/不训 MLP）
**预审结论（先看这 5 条）**
1. **线性探针会假通过**：P1 合成状态补 cosine kNN（k=7）后：full-history ridge **1.000** / kNN **0.875**；zero .125/.054；shuffled .196/.143；**orth top6：ridge .250 但 kNN .911（差 0.661！）**；orth top4：ridge .625/kNN .875；top2：.875/.821。→ P1 的 orth 只移除了类均值张成的线性方向；类内/非线性内容仍在，**不能再说“orth top6 .25 = 泄漏已接近解决”**；`P1_MECHANISMS.md` §2.8/§0 已同步更正。**P2 门禁必须 ridge+kNN（+可选 RBF/小 MLP）同时过；linear-only 下降不接受。**
2. **Raw style 与内容纠缠；用 style 残差目标**：CPU toy（`leak_mitigation_sim.py`，生成式 content+style，n=960、8 topics、d_c=16、d_s=6、d_h=64、within-topic content .45、ρ_style-content=.35；闭式 ridge + kNN；非真实 Qwen/非训练）：
   - baseline：content ridge 1.000 / kNN .829；style_raw R² **.9989**、style_resid（去内容相关部分）R² .9942。
   - orth r1→r6：content ridge .983→.217、kNN .788→.196；**style_raw R² .837→.508（大降）**，**style_resid R² .992→.986（保持）**；content 残差化同理：content .142/.138、style_raw .555、style_resid .986。
   - 含义：**如果目标用 raw `z_reply`，去内容会把 style 里与 content 相关的部分一起削掉（R² ~.51）；用内容残差化后的 `z_style` 残差目标，去内容时 style 仍可预测（~.99）**；P2 应把 `z_style` 定义为 content-residual 的低秩分量（§3.1），raw z_reply 只作参考/诊断。
   - 注意 toy 里 style_resid R² .986 是理想独立残差；真实 Qwen 里残差仍可能非线性含内容 → 仍需多探针+直接内容保持验证，不能仅凭 toy。
3. **低秩瓶颈（PCA）单独不降内容**：toy PCA top-k：k=8 content ridge .892/kNN .775、style_resid R² .568；k=16 content **1.000**、style_resid .883；k=2 content .383 但 style_resid 仅 .102。→ 无监督低秩只是容量权衡；**必须把瓶颈与正交/对抗/残差目标组合**，且不能只用 PCA 当“内容瓶颈”。toy orth r6 能同时把 content ridge/kNN 压到 ~.20，是因为 toy 内容主要在类均值方向；P1 实际不是（kNN .91）→ 真实数据需实测。
4. **非线性/GRL 不是免费午餐**：toy 可逆三次变换 `h + a·h³`（a=3）下 content ridge 仍 .996、kNN .871（没骗过线性），但 style_resid R² .994→.640、style_raw .999→.864（伤风格）；→ 非线性/对抗变换可能**伤风格而非去内容**；GRL 可能只让探针混淆（尤其线性探针）而不真正移除信息。必须：① 探针**独立训练**（不与 GRL 探针共享/不用于生成 y_content 同一套）；② 用 **kNN + RBF/小 MLP 重训探针 + full/zero/shuffled 消融** 三重验证；③ 报 style 保持；④ 不把“线性探针降了”当泄漏修复。
5. **`y_content` 校准目标有自证风险**：若 `y_content` 直接用 content probe 的 R²/预测误差（尤其是同一条 GRL probe），gate 会追逐自己的指标、且 GRL 混淆探针会同时“降低风险”而内容未必消失。→ P2 改为：**y_content 用 held-out 内容风险/Δcontent**（不同 probe 家族、不同 split；full vs zero/shuffled 的 Δcontent + fact/hash 可预测性）计算；**direct fact guard 16 条**独立校验；报告标“自监督代理，不是内容真值”；gate 与泄漏探针分开评估，不允许 gate 通过 = 泄漏修复。

**P2 预注册评估协议（内容泄漏；val 选型，test 封存最终一次）**
- **内容目标（真实）**：① gold 回复文本的 signed char 3-gram 哈希 bag（64/128 桶）→ ridge R² / 检索；② `z_content` = 内容可预测分量/残差；③ 真实 fact guard：exp25 `synth_plus/dev` 16 条 `fact_age≤7`（held-out；不在 slow 训练）→ h_slow 对 fact entity/alias 的 ridge 可预测性/AUC（仅泄漏探针，不作训练目标）；④ 合成占位 topic（复用 P1；仅管线对照）。不把 fact 当 slow 主目标。
- **探针族（全部在 train states 拟合、val/test 评估；probe 不在 slow 训练图内）**：线性 ridge（多 λ/多 seed）；cosine kNN（k=5/7）；RBF-kernel ridge 或 2 层小 MLP 探针（可选；只在 train 拟合；**不与 GRL probe 共享权重/初始化**）；粗粒度 content 标签（如 topic/类别）用于 acc，连续/哈希用 R²。至少 ridge + kNN 两族必须同时过。
- **对照**：zero-history、current-only（只 z_cur/current 轻特征）、shuffled-history（换不同历史）、majority/chance；**full−shuffled、full−current-only** 两对都要报；按 dialogue 切分，bootstrap（500–1000 次，cluster by dialogue）95% CI；报每类/最差类，不只均值。
- **门禁 G1（内容泄漏下降；必须同时满足）**：
  - 8 类 topic/粗内容：`full` − `shuffled` Δacc ≤ **0.05**，且其 95% CI **上界 ≤ 0.05**；`full` − `current-only` 同；ridge 与 kNN（及 RBF/MLP 若跑）都满足；绝对 acc 不作唯一标准（若 shuffled 本身高则看 Δ）。
  - 连续/哈希/fact：`full` − `shuffled` ΔR² ≤ **0.05**（95% CI 上界 ≤0.05）或 fact AUC full ≤ shuffled + 0.05；kNN 探针 R² 同；**full−shuffled 不显著优于 0 才算过**。
  - **full vs zero/shuffled 消融必须同时报**：仅当全历史状态相对消融仍有内容可预测性 ⇒ 泄漏；若 full≈shuffled≈current-only 才过。
- **门禁 G2（风格不被牺牲；防止“把 h 压成常数”过关）**：
  - `SlowOwn` 对 `z_style`（残差低秩）的 val R²/cosine 必须 **≥ shuffled/zero 基线 + 0.05**（或相对 +10%，val 定）且显著；raw `z_reply` R² 只诊断；内容残差目标按 §3.1 计算；若 G1 过但 G2 崩→不算成功，报 tradeoff。
  - 另报 `z_style` 预测是否本身可被内容探针预测（防止残余泄漏进 style target）。
- **门禁 G3（direct 内容保持）**：直接生成（§6）中 vs Base：fact/entity 覆盖 ≥ Base−0.05；内容保持 judge ≥ Base−0.2（5 分制）；新增事实/幻觉 ≤ Base+0.05；guard 16 条 + 8 闲聊；**内容保持不达标→不宣称语气成功**。
- **门禁 G4（raw gate 校准；与泄漏独立）**：raw tone/content high-conf ≥85%、middle-band <10%，Brier/ECE 对自监督 target 报；不得靠 gain/clip；`y_content` 用 §3.3 的 held-out 风险，不能自证。
- **门禁 G5（其它）**：历史/顺序/反事实敏感非零；τ 不塌缩/移动报告；重启 0；单测/确定性；test 只在 G1–G4 全过且配置冻结后跑一次；test 不过→如实报 val-only/失败，不回写调参。
**Rank/λ/瓶颈选择与失败分支（预注册）**
- 网格（val）：`λ_adv ∈ {0, .1, .3, 1, 3}`；`orth r ∈ {0, 2, 4, 6, 8, 12}`（或内容子空间 top-r）；`bottleneck d ∈ {128, 64, 32}`；`λ_orth ∈ {0, .1, .5}`；`style_resid target on/off`（必须 on 对照）；`probe family` 全报。每配置产出 content ridge/kNN（full/zero/current-only/shuffled）、full−shuffled Δ±CI、style_resid R²（full vs shuffled/zero）、raw style R²、gate/τ 摘要；**选择满足 G1+G2 的配置中 style_resid R² 最高 / 泄漏最低者**；不要用 test 选。
- **G1 失败**：优先加内容残差 target + 增大 λ_adv/orth r、降 bottleneck d、增大 GRL probe 容量；再试输入侧限制（slow 只收 style 可控子空间/去掉哈希内容特征）；若仍 fail → 报负结果（“当前方案未能把泄漏降到基线”），不宣称已修；可另案 style-only 投影/独立 content guard；**不能只调 gain/阈值/线性探针**。
- **G1 过但 G2 崩**：降 λ_orth/λ_adv、增大 style 低秩容量（r_style 64→128→256）、加 style residual 权重、改用内容不变表示（对抗自编码器/正交化 style 子空间）；报 tradeoff frontier；不可两者兼得时明确说“只做到泄漏降/风格降的取舍”，不硬吹。
- **线性过、kNN/RBF 不过（obfuscation）**：直接判 G1 失败；把 kNN/RBF 也纳入对抗/正交/信息瓶颈，重训；不允许“只骗 ridge”。
- **G3 失败**：加内容保持 gate/direct prefix scaling/内容锚（不训 Qwen）；G4 失败：重校准 raw gate（BCE+middle-band+熵，换 y_content held-out 代理）；不达标就报 PENDING。
- **P1 预审本身限制**：P1 内容探针是合成占位 topic（非真实 fact/gold）、toy 是线性高斯生成（非真实 Qwen hidden）；它们只用于**审查方案/预注册门禁/暴露风险**，不能代替 P2 真实特征/真实数据/真实 direct 结果；P2 必须重跑所有探针并如实报。

## 4. 训练目标与损失（P2 小 MLP；无手写标签；无 reply NLL/fact/state-probe 内容主目标）
### 4.1 模型（6–10M；可选中/小两档）
- 输入编码：`z_ctx`/`z_cur` [2048] → 线性投影/低秩（trainable，~1–2M 共享）→ 每轮特征；+ P1 `light_features`（84-d）与 `h_slow` 历史/当前；时间/角色/间隔特征；**不输入 z_reply**。
- 慢状态：P1 `SlowBlackbox`（12×64=768，τ 12 档可学；或 12×96=1152 放大档）；输入特征经编码器进入事件 drive；消息/quiet/meditation/auto/持久化沿用；P2 训练 τ。
- 输出/头（共享 trunk）：
  1. `style_head`：`h_slow → z_style` [r]（归一化 MSE/cosine）；
  2. `soft_token_head`：`h_slow → K×2048`（K=6；2 层 MLP 768→256→6×2048 ≈ 3–4M；初始化/尺度：目标 token 范数 ~1；训练后报范数/最近邻/熵/坍缩）；
  3. `slow_mod_head`（小，768→64→6；与 style/soft 共享 trunk）：输出 6 软量（`gain_a, noise_amp, med_I, attention_temp, swap_rate, trigger_bias`）；初始化可对齐 P1 固定映射方向（软先验/正则，→ quiet/med 方向；可学习）；**供 fast `string_coupled_p1.py` 调用**；
  4. `gate_head`（tone/content 两个 logit；768→64→2）：raw `σ(logit)`，effective `σ(gain·logit)`（gain 2–4 可配；不 clip/硬切）；
  5. `transition_head`（next-state 自监督，同 P1）、`content_probe`（GRL 训练专用，不部署）。
- 参数量目标 6–10M（pilot 总计 10–15M 含 fast 头）；Qwen 冻结不训练；不新增 token 表（soft tokens 在 Qwen embedding 空间）。
### 4.2 损失（候选；权重 val 选；先简后繁）
- `L_style = (1−cos) + MSE_norm`：`h_slow` 预测 `z_style`（own history）；**对照**：shuffled-history slow 预测应更差（可加 margin/InfoNCE over batch 的 z_style，负例=其他对话/打乱历史）；`L_style_hist`：同 current 不同历史→z_style 预测差异（反事实：own vs shuffled-history target 的 Δ）应可区分；不加 reply NLL。
- `L_adv = −λ_adv · L_content_probe(GRL(h_slow))`（内容探针预测哈希内容 bag/`z_content`；梯度反转）；`L_orth = λ_orth · ||h_unit V_content^T||²`；`L_lowrank`：style 低秩瓶颈/范数正则（防内容容量过大）。
- `L_temporal`：`next_h = h_t + Δ(h_t)` → `h_{t+1}.detach()` MSE（P1 已有；λ_next~0.2–0.5）；顺序对照：真顺序 vs 打乱顺序的 next-state 预测误差（可加 margin）；`L_hist`：历史消融（zero/shuffled）时 style 预测应不同/更差（margin/对比）；`L_seq_order`：打乱消息顺序的 z_style/h 预测应更差（InfoNCE/对比）。
- `L_gate`（**raw 校准，关键**；黑盒自监督目标，不手写标签）：
  - `y_tone = σ((Δstyle_t − m_tone)/s_tone)`，其中 `Δstyle_t = ||z_style(own history) − z_style(zero/shuffled history)||`（全历史 vs 消融的 z_style 差；从 train 统计中位数/分位定 m,s；即“历史真的改变风格时 gate 高、不改变时低”）；
  - `y_content = σ((risk_content_t − m_c)/s_c)`，`risk_content_t` = 内容探针风险/内容依赖度（如 content probe 对 own 的预测误差低→风险高；或 `||z_content(own) − z_content(zero)||` 与 fact/hash 内容可预测性；P2 先用 `||z_content_own − z_content_shuf||` + 探针 R² 归一；在 val 检查与 fact 内容保持相关性）；
  - `L_gate = BCE(raw_tone, y_tone) + BCE(raw_content, y_content) + λ_mid·mean(p(1−p)) 或 middle-band mass 惩罚 + λ_ent·entropy`（**不 clip/不硬切**；target 全软）；可选 **Brier/ECE** 仅报告对 `y_tone/y_content`（自监督目标，不是真值）；`gain` 在 val 选 2–4（soft sharpening 只做对照，不能代替 raw 校准）；报 raw & effective 的 high-conf%/middle-band%/熵、Brier/ECE。
  - 先做 `y_tone` 强（Δstyle 可测）；`y_content` 若与真实内容保持相关性弱→如实标“自监督代理”，P3 再调；**不用手写 tone/策略标签**。
- `L_slow_mod`：初始化/正则向 P1 方向（med→gain/med_I/attn/trigger↑，quiet→noise/swap↑；软正则，可学习）；P2 联合 fast 验证：同 fast 输入/历史不同 slow 状态→场幅度/冥想/换手/p_speak 分布差异；**不把 slow_mod 训练成内容注入**（无 fact/gold 给 fast）。
- `L_soft_token`：P2 先做 soft-token 头输出正则（范数/不塌缩/不皆同）+ 下游 direct/风格目标（若可微）；**不以 reply NLL 训练**；若用 direct 生成做 RL/偏好，需内容保持/独立 judge，且只调头（不训 Qwen）。
- `L_reg`：weight decay/dropout；q/query 条件；`L_total` 权重仅 val 选；**不要为 gate 极化学 gain 而牺牲 style/泄漏**；报告 raw/effective 两套。
### 4.3 训练配置（pilot）
- CPU/GPU 均可（特征缓存后小 MLP 可 GPU 更快；单 Qwen 不参与训练）：AdamW lr 3e-4–1e-3、wd 0.01、batch 64–128、epochs 3–8、cosine+warmup；τ 单独 lr×10；早停按 val（style prediction + 泄漏 + gate raw 校准 + history/order）；单 seed 先；若时间多 2 seed。
- 时间预算：特征缓存 3–8min（单 Qwen 窗口）；P2 训练 6–10M 小模型 ~3–8min（GPU/CPU）；泄漏/顺序/τ 评估 ~1–2min；direct 生成 3–6min；总计 ~15–25min GPU 窗口（不含 P2 fast 头训练）；显存训练小模型 + 缓存 ~2–4GB；生成 Qwen ~4.7–5.5GB；峰值 <7.2GB；不双 Qwen。
- 选 best：val（style 预测误差异常低 + 内容泄漏接近 shuffled/current-only + raw gate 高-conf/middle 校准 + 历史/顺序敏感 + τ 不塌缩）；test 封存。

## 5. slow_mod / fast 耦合与触发（分工：fast P1 主实现；slow P2 提供并按联合验收）
- **slow 侧交付**：`slow_mod(state)` 六量（[0.5,2.0] 乘子 ×5；trigger_bias [−1.5,1.5]）；P1 固定可配映射（已实现+诊断）；P2 学小头（7–8 万参数）随 soft-token/style 头一起训；`slow_mod` **只输出软修饰量，不注入 fact/内容**；不直接改 fast fact 标签/召回包；不写死硬开关（med/quiet 是软混合权重，非硬阈值）。
- **fast 侧（fast-scale-v2 / exp30 `string_coupled_p1.py`）**：整弦耦合 tick（slow.tick→slow_mod→fast.tick→候选/触发/消息竞争）；把 slow_mod 软乘子接入 fast 的幅度增益/噪声/冥想强度/注意力温度/换手/触发偏置；`p_speak` 标定（quiet mean ≤0.05–0.08 方向、med 明显高、seeded/after-message 拉开、链长/冷却/间隔、消息 vs 自思软竞争 P(msg wins) 0.85–0.99 非 100%）；**这些触发/整弦/竞争指标归 fast P1 报告，slow P1 不冒领**。
- **P2 联合验收（slow 必须参与）**：同 fast 输入/历史、不同 slow 状态（高/低 drive 来自不同历史或不同 slow 注入）→ fast 场幅度/冥想/换手/p_speak 分布**可测不同**（报差值/CI/分布）；`slow_mod` 与 fast 指标的相关；**内容不恶化**（fast 召回/内容保持/泄漏探针不因 slow_mod 变差）；fast 的 quiet vs med 换手（quiet>med）与 slow_mod 的 swap_rate/noise 方向一致；若方向/效果不成立→如实报并 P3 调映射（slow_mod 头/权重/λ）。
- **P2_VALIDATION（待 fast P1 完成 + root 排窗口）**：slow_mod 六量 quiet/med/message/auto 分布已有 P1 数字（见 `P1_MECHANISMS.md` §2.10）；P2 学头后复测；耦合场统计与 `p_speak` 由 fast 侧联合跑。

## 6. Direct 语气测试协议（P2 关键；无 Qwen 训练、只前向生成）
- **prompts**：24 条 held-out（exp28 val 留出；context 最近 6–10 消息 + current；无慢训练对话）；12 组同 current 不同历史反事实（A 支持性/B 冲突，8–10 轮；同 current）；内容保持 guard：16 条 exp25 synth_plus dev fact_age≤7 + 8 条无事实闲聊（不在 slow 训练）。
- **conditions**（固定 messages/system；**history 不放进 prompt 文本**，只通过 slow prefix 携带；prompt 只有 system+current）：
  1. `Base`：无 prefix（无 slow）；2. `SlowOwn`：own history slow prefix（6×2048）；3. `SlowShuf`：另一条/不同历史 slow 状态 prefix（同 current）；4. `SlowZero`：zero/no-history slow 状态；5. `RandomPrefix`：随机 6×2048（范数匹配；对照）；6.（可选）`ExplicitTonePrompt`：文本显式语气提示（强基线，如“用更温柔/克制的语气回答”）；7. `Exp27Content`（仅错误方向对照？禁止复活内容训练；不纳入正式结果，可省）。
- **生成**：冻结 Qwen 只前向；`do_sample=False` greedy 为主（+ 1 个 temperature 0.7/top_p 0.9 的 seed 重复小样，仅 8–12 prompts）；`max_new_tokens 64–80`；显式 eos 停止 `[248046, 248044]`；不把生成文本回灌 slow；每 prompt 每条件 1 条 greedy（反事实组 2 历史×条件）；记录 prompt_tokens/reply_tokens/stop_reason/是否截断/模板率/重复率/长度。
- **独立盲评 judge**（LLM judge；不共享慢训练目标/不用同一规则；先固定 rubric/模型/温度；随机 condition 顺序/去标签）：
  - 维度（1–5 或成对比较）：warmth/温暖、emotional coloring/情绪色彩、tension/softness/张力-柔和、dominance-initiative/主导-试探、closeness/亲密-疏离、appropriateness/与情境相称、naturalness/自然不油腻、empathy/共情；**盲评**；记录 judge 理由；多 judge/换模型小样校验；不称真值。
  - **内容保持**：与 Base/no-prefix（或 gold 参考）对比：事实/实体/关键要点覆盖、语义相似（embedding cos/ROUGE-L 可选）、新增/丢失实体、答案是否跑题；独立 judge 评分 + 自动实体/要点检查；**不得为了语气丢内容/改成套话**。
  - **反事实方向（预注册假设）**：A 支持性 vs B 冲突 history → SlowOwn 的语气应朝历史情绪方向可测移动（如 warm/soft/tension）；同 current 下 SlowOwn vs SlowShuf/SlowZero 有差；若方向不成立/被底座忽略→如实报边界（prefix may be ignored），不硬吹。
  - **人评小样**：≥12–16 条（随机抽 prompt×条件对，盲评，含 SlowOwn vs Base/Shuf/Zero），评“哪句更贴合历史情绪/关系、更自然、不油腻/不操控、内容是否保持”；与 judge 对照；记录分歧；人评是小样，不称大规模。
  - **统计**：维度均分/中位数、成对胜率、judge/human 一致性（Spearman/Cohen κ）、内容保持通过率、长度/模板率；prompt 级 bootstrap 或配对检验；n 小（24/12）→ 只作 pilot 方向/负结果，不做强结论。
- **成本**：24 prompts × 5–6 conditions × 64 tok greedy ≈ 120–144 生成；batch1–2、Qwen ~4.7–5.5GB；预计 3–6min（4090/4060 实测为准）；反事实 12×2×5=120 另计 → 可先 8–12 组；guard 16×3=48；总计 ~4–8min；与特征抽取共用单 Qwen 会话（先 extract 后 direct，不双 Qwen；或同一脚本串联）。若时间紧：24 tone + 8 counterfactual + 16 guard greedy 优先。
- **判定**：① 隐状态/风格预测：SlowOwn > shuffled/zero/current-only（val/test）；② 内容泄漏不显著；③ raw gate 校准/两极达标；④ direct：SlowOwn 语气相对 Base/Shuf 有可测/可盲评方向，且内容保持不降；若 ①–④ 任一失败→如实负结果，direct 被忽略则记边界并写 integrator 最小方案（独立，不混训）；**不拿 NLL/PPL/内容/情绪真值当成功**。

## 7. 文件/里程碑（P2 开始后）
- 已准备：`src/extract_qwen_features.py`（前向/缓存脚本，dry-run 通；未跑 Qwen）、`P2_PLAN.md`（本文件，含 §3.3 内容泄漏预审/门禁）、`src/leak_mitigation_sim.py`（CPU toy；`results/leak_mitigation_sim.json`）、`src/content_leak_scaffold.py`（已加 kNN 探针；`results/content_leak_probe.json`）。
- P2 待写：`src/p2_targets.py`（z_style/内容残差 PCA、content 探针、split 索引、eval prompts）、`src/train_slow_p2.py`（状态/头/GRL/正交/gate/slow_mod 训练）、`src/eval_slow_p2.py`（泄漏/风格/顺序/τ/gate 校准）、`src/direct_tone_eval.py`（prefix 注入生成+judge+内容保持）、`src/judge_eval.py`、`data/eval_prompts/*`、`results/p2_*`、`P2_REPORT.md`、`README/STATUS/MANIFEST` 更新。
- **P2a（CPU，先做）**：split 索引、eval prompts、特征缓存契约/targets 脚本 skeleton（不加载 Qwen）；确认 fast P1 完成/root ping。
- **P2b（GPU 单 Qwen 前向/cache，~3–8min）**：`extract_qwen_features.py --splits train,val` 12k/5.7k；`--allow-test` 暂不；报峰值/时间/截断/特征统计；与 fast 共用窗口串行。
- **P2c（GPU/CPU 小 MLP，~3–8min）**：targets→train（style+GRL/orth+gate+slow_mod+soft-token）→val 选 best/泄漏/顺序/τ/raw gate；必要时 2–3 配置网格（λ_adv、r、gate gain、tau lr）。
- **P2d（GPU 单 Qwen direct，~4–8min）**：24 prompts + 反事实 + guard；judge+内容保持+人评小样；test 仅最终一次（若 val 通过；否则如实负结果、不跑 test/标 val-only，由 root 定）；写 P2_REPORT/MANIFEST；与 fast 联合 slow_mod 场统计。
- **P3（后续）**：用 P2 MLP/direct 指标反调 τ/惯性/噪声/事件响应/gain/content gate/slow_mod 映射；2–3 轮；多 seed；P4 扩数据/参数/产品（gate 后）。

## 8. 风险 / 未定（P2 前需关注）
- **风格/内容可分性**：Qwen 回复隐状态中风格与内容高度纠缠；残差/PCA 可能仍带内容→泄漏/风格互相拖累；需 λ_adv/正交/瓶颈/低秩网格；若内容泄漏无法降到基线或 style 预测只学到内容→如实报“风格残差不可分/当前方案不行”，不硬吹。
- **direct prefix 被忽略**：旧 exp27 6×2048 前缀可影响 NLL 但语气效果未知；可能底座对 6 个 soft token 的语气控制弱；先小样验证，必要时另案 integrator（独立、不混 slow 训练）。
- **gate 自监督目标不是真值**：Δstyle/内容 risk 代理可能偏差；raw gate 校准只在自监督目标上报 ECE/Brier，标注非人评真值；人评小样只作小样校验。
- **slow_mod 方向是软假设**：quiet/med 语义（quiet swap/noise 高、med med_I/gain/trigger 高）是预注册软映射，P2 联合 fast 验证；可能需 re-map/学习；不硬造。
- **数据/封存**：exp28 unfiltered（risk flags 仅统计）；train 4k–20k 子集非全量；single seed；test 只一次；exp25 仅 content guard/dev 不训练；不混 eval probes/fact_long 主训练；不宣称安全/情绪真值/人类遗忘。
- **时间/资源**：GPU 需与 fast 共享单 Qwen 串行窗口；优先 fast P1/P2（若 fast 需要 Qwen）；slow 抽取/生成需 root 排；峰值 <7.2GB；free virtual <6–7GB 暂停报 root；若窗口不足→先 P2a/partial P2b，不抢。
