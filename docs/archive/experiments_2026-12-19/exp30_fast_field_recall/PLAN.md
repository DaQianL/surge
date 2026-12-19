# exp30 fast-field recall — PLAN（训练框架与目标，2026-12-18 22:42 暂停版）

> 目标：把 **fast 从“历史 token 编码器 + soft-prefix + NLL 适配器”改回“涨落场召回器”**，按 `docs/design/ARCHITECTURE_ROLES.md`（22:32 用户口径）：
> **fast 只负责收到消息或冥想时，按输入 token 关联度 + 涨落幅度 + 注意力，召回相应 token 及相关词组成完整召回包，喂给底座**；不学说话/组句/语气，不拿 reply NLL 作主目标；token 整合先测 direct，不行才另训 integrator（integrator 不属 fast）。
>
> 当前：框架/数据/评估代码已就绪，**未开训、未加载 Qwen、无结果**；22:41 用户暂停，明天继续。状态详见 `STATUS.md`。

## 1. 要回答的问题（最小闭环）

1. **幅度→召回是否学出来**：场幅度 `a_i` 高 → 实际召回率/包纳入率高；低 → 低（幅度分箱曲线单调/正相关）。
2. **输入关联→召回是否学出来**：cue token 与节点关联度（`cue_match`/`match_logit`/`assoc_C`）高 → 召回率高（关联分箱曲线）。
3. **召回概率是否校准**：ECE/Brier/reliability（p 分箱 mean p vs 实际正例率）；AUC_pos/fact/rel；旧值/干扰为负。
4. **是否召回完整相关包**：fact+aliases+属性/时间/地点/关系词/相关上下文覆盖率（fact_cov/rel_cov/pos_cov/precision/完整簇率）；不是只挑一个孤立事实 token。
5. **冥想是否自抬升**：无输入 tick 后正例节点 `a` 提升（`a_init→a_med`），med_only 条件下仍能召回相关 token。
6. **D vs D_shuf**：错历史场（同 cue 换别条历史）下 p/覆盖/包输出应显著下降（状态因果性）；这是 exp15/26 的核心失败点（D≈D_shuf）。
7. **direct integration 边界**：把召回 token/包直接喂冻结 Qwen（显式上下文 / soft prefix），底座能否整合；与 oracle 正例包、A 原文、C 无历史对照；若 oracle 好而实际包差→fast 召回瓶颈；若 oracle 也差→整合瓶颈，另训 integrator。

## 2. fast 的训练对象（只这些；无 Qwen）

| 模块 | 参数（可学） | 监督信号 |
|---|---|---|
| 输入 token→场节点关联 | `Wq,Wk(2048→64)`、`in_scale`、`in_proj_scale`、`exact_boost`、`age_bias`、`role_bias` | `BCE_in(sigmoid(match_logit), pos)`（输入关联应预测哪些节点属于事实簇） |
| 关联图 C | `Wc(2048→64)`、`β_ctx`、`β_sem`、`bil_c_scale` | `BCE_pair(C; 正-正=1, 正-负=0)` + 场扩散/覆盖梯度 |
| 场幅度/慢迹/相位/冥想 | `β_C, β_sem_F, β_a, med_I, init_gain, cue_strength, τ_age, λ, λ_p`（其余常数取产品 field 默认） | 通过 p/包覆盖/wrong-history 反传（无显式轨迹标签） |
| 召回头 p | MLP 11→64→32→1 | `BCE(p, pos)`（fact 1.25×、rel 1×）+ 校准（report ECE/Brier；无后处理） |
| 召回包注意力 | `slot_w[8×10]`、`slot_b[8]`、`λ_p` | 覆盖 `−log(bm_i)`（fact 2×、rel 1×）+ precision `(1−Σ bm·pos)` + wrong-history |

**明确不做**：不加载 Qwen、不算 reply NLL、不训生成/风格/语气、不训 integrator；不把 fast 的 `bundle` 端到端当 NLL 主目标（bundle 只由覆盖/校准训练；downstream NLL 仅在 direct/integrator 评估阶段作诊断）。

## 3. 标签定义（token 级，已落盘；详见 README §3）

- `fact`（严格正）：历史 token 的字符 span 与 `fact` / `aliases` / `fact_aliases` 任一出现重叠 → 权重 BCE 1.25×、覆盖 2.0×。
- `rel`（相关正）：事实所在 user 句 ±6 token 窗口内的内容词（`_is_content`：非停用词/模板词；单字仅关系词/数字）+ gold 回复中出现的内容词（含多事实第二值、属性、时间、地点、关系词）；排除 old_fact → 权重 1.0×。
- `pos = fact | rel`；`old`（old_fact 旧值）、distractor、其余历史 token = 负。
- 自然行：无 fact；`rel` = 历史与 gold 共同出现的内容 token（弱标签）。
- 评估额外用：`gold_content`（gold 的内容 token，用于 direct 的完整度/语义覆盖）、`aliases`、`attr_tokens`（gold 中 fact 之外的内容词）。

## 4. 损失与超参（`src/train_field.py` 默认）

```
L = 1.0·BCE(p,pos)[fact1.25×,rel1×]
  + 0.6·BCE_in(σ(match_logit), pos)
  + 0.3·BCE_pair(C; pos-pos=1, pos-neg=0, 最多16+16对/行)
  + 0.5·Cov(bm, pos)[fact2×,rel1×]
  + 0.25·(1 − precision)          # precision = Σ_i bm_i·pos_i（每行）
  + 0.6·WrongHistory             # roll 节点/标签/ctx，cue 保持本条；错历史正例权重3×，p→0
```
- WrongHistory 只跑场前向（10.86M→0.55M 级小场），**不跑 Qwen**；等价于 exp29 的 cheap p-contrast，但更快。
- 课程：stage A 1,200 步（`stage_a` 70% + `natural` 30%，短史单事实高重复，约 2400×16×0.7≈11k 次 ≈ 2.5 epoch）→ stage B（`stage_a` 35% + `stage_b` 35% + `natural` 30%，长史/冲突/否定/多事实/干扰）。
- 优化：AdamW lr 2.5e-3（标量/归一化参数 no-decay；矩阵 wd 0.01）、β=(0.9,0.95)、warmup 100、cosine 到 0.1×、grad clip 1.0；batch 16；`max_steps=2400`；`eval_every=300`、`save_every=150`、`dev_n=192`。
- 选择：`score = Brier + 0.5·(1−fact_cov) + 0.2·(1−precision) + 0.3·(1−AUC_pos)`（**不看 NLL**）；best→`checkpoints/fast_field_best.pt`；last/candidates/periodic 同存。
- 预算：场训练无 Qwen，预计每步 20–80ms（视 CPU/GPU）；2400 步约 1–4min；GPU 显存 <1.5GB（emb 表 35,759×2048 float32 ≈ 293MB + 小激活）；若 GPU 紧张可 `--device cpu`（field 小，CPU 可行但慢 3–10×）。

## 5. 场评估指标（`src/field_eval_lib.py`；`eval_field.py` 入口待补，可先直接调用）

对 probes35、synth32（主）与 natural96、fact_long64（副/诊断）分别跑 own / D_shuf(offset=7) / med_only：

- **校准**：ECE(10 bin)、Brier、reliability bins；AUC_pos / AUC_fact / AUC_rel；p_pos/p_fact/p_rel/p_neg/p_old。
- **幅度→召回**：`a` 8 分位分箱 → n、mean a、mean p、**实际正例率**、mean bm、**包纳入率 `(bm>1/M)`**；`a_med` 分箱；Spearman(a,y)；预期高幅高召回、低幅低。
- **关联→召回**：`cue_match`、`match_logit`、`assoc_C` 三个 8 分位分箱曲线 + Spearman；预期高关联高召回。
- **完整包**：`fact_cov=Σ bm·fact/Σ fact`、`rel_cov`、`pos_cov`、`precision=Σ bm·pos`、`neg_mass`、`mean_bm_pos/neg`；top-k(4/8/12/20) 与累计质量(0.6/0.8/0.9) 的 fact token 召回 / 完整簇率 / pos 召回；top1_p_fact、top1_bm_fact。
- **冥想**：`a_init_pos → a_med_pos → a_pos`、`med_lift_pos/neg`；med_only 的 p/AUC/覆盖 vs own。
- **D vs D_shuf**：own vs shuf 的 p_fact、fact_cov、precision、AUC、top1、fact_bm_sum；逐题配对 bootstrap（10k，95% CI）与输出相同率（direct 阶段）。
- **自然/fact_long**：自然弱标签仅参考；fact_long 与训练 0 重叠但 known 模板/词重叠，**仅诊断，不作主判定、不与旧污染口径比**。

## 6. direct integration 设计（明日写 `src/direct_integration.py`，冻结 Qwen，不训练）

- 加载：冻结 Qwen3.5-2B（`product/surge_chat_v0` 同 runtime/chat template/短中性 `SYS_HARNESS`）；`rt.do_sample=False`、`sentence_stop=False`、`repetition_penalty=1.0`；自写 greedy loop（`use_cache=True`，**显式 eos=[248046,248044]**；遇 eos 停；另报首句/首段截断；raw max_new=32）。
- 条件（每条件 probes35 + synth32）：
  1. `C`：无历史无召回（仅当前消息）；
  2. `A`：原文历史 + 当前消息（上限参照；exp15 同题 A 可对照）；
  3. `F_text`：fast 召回包 → 显式上下文。取节点按 `bm` 降序累计质量≥0.85（cap 24），按历史顺序拼成 `【记忆召回】…` 短注记放 system prompt；同时报 `F_text_top8`（按 p/bm top-8）作敏感性；
  4. `F_soft`：fast 召回包 → soft prefix：`prefix_k = gain·bundle_k`（K=8×2048；`gain` 用 token embedding 范数/小样本 NLL 定，仅推理超参，不训练 fast）；
  5. `F_shuf_text` / `F_shuf_soft`：错历史场（offset=7）的包/prefix（D≫D_shuf 生成对照）；
  6. `O_text` / `O_soft`：**oracle 正例包**（fact+rel 节点 token 文本 / 其 Qwen embeddings 作为前缀；token 多时按历史顺序循环/分槽）——直接测“底座能不能把召回 token 整合好”；
  7. 可选 `O_soft_gold`：gold content token embeddings 作 prefix，作强上界。
- 生成指标（raw / 首句 / 首段三口径；自动，非人工）：
  - `alias_recall`（任一 alias/fact 出现在文本）、`strict_recall`（完整 fact 串）；
  - `gold_content_coverage`（gold 内容 token 在生成文本中的覆盖率）、`attr_coverage`（fact 之外属性词覆盖率）；
  - `complete_cluster` = alias 命中 且 gold 属性词全覆盖（无属性词时 = alias 命中）；`semantic_complete` 同义并记录；
  - `hit_max`、`eos_stop_rate`、`gen_tokens_mean`、首句模板率/去重；
  - `D vs D_shuf` 输出完全相同率/首句相同率、recall 配对差（bootstrap）。
- 判读分支：
  - 场级（§5）成立 + `F_text/F_soft` 明显 > C 且接近/超过 exp15（probes 2/35、synth .156；exp15 A 26/35、.875）→ fast-field 最小闭环成立；
  - 场级成立但 `F` 差、`O_text/O_soft` 好 → 召回→整合的格式/选择损失，另立 **integrator** 最小实验（召回包+当前消息→cross-attn/gated projector→prefix，NLL/覆盖作损失；单独目录/实验，不并入 fast）；
  - `O_text` 也差于 A → 底座 direct 整合边界，integrator 必要性更明确；
  - 场级不成立（幅度/关联分箱不单调、ECE 差、D≈D_shuf）→ 查动力学/标签/C/课程，不吹。
- 预算：8 条件×67 题×~10–32 token ≈ 5–12k 解码步，冻结 Qwen batch1 greedy；预计 4–7min；显存 <6GB；与场训练错峰（先场训练，再加载 Qwen）。若时间紧：先 C/A/F_text/F_soft/O_text/O_soft（6 条件），`F_shuf_*` 至少补 `F_shuf_text`。

## 7. 明日步骤（按顺序；先 CPU 后 GPU；每步验收）

| # | 步骤 | 命令/入口 | 验收 | 预计 |
|---|---|---|---|---|
| 0 | 复核现场 | `Get-Content STATUS.md`；确认无残留进程/GPU 空闲 | — | 1min |
| 1 | 数据 rebuild（应用 current 去重补丁） | `python -u src\build_field_items.py` | `field_stats.json`：`pair_overlap_after={}`、`current_overlap_after={}`；行数略减；`tok_emb` 复用 | ~30s CPU |
| 2 | 场 bench | `train_field.py --device cuda --max-steps 30 --eval-every 30 --out checkpoints\bench.pt --tag bench` | 步速/显存记录；loss、bce、cov、p_pos/p_neg 有变化；无 NaN | 2–3min |
| 3 | 正式训练 | `train_field.py --device cuda --max-steps 2400 --stage-a-steps 1200 --batch 16 --eval-every 300 --save-every 150 --out checkpoints\fast_field_best.pt --tag v0` | dev 曲线：ECE/Brier/AUC/fact_cov/precision/幅度-关联分箱改善；best/last 落盘；train_s 记录 | 5–20min（视步速） |
| 4 | 写 `eval_field.py` 入口并跑全量场评估 | probes/synth/natural(+fact_long 诊断) × own/shuf/med_only；保存 `results/field_eval_*.json` + `field_preds_*.pkl`（供整合） | §5 全部指标；配对 bootstrap；幅度/关联分箱单调性；D vs D_shuf | 1–2min（GPU/CPU） |
| 5 | 写 `direct_integration.py` 并跑 | 冻结 Qwen；条件 C/A/F_text/F_soft/F_shuf_text/F_shuf_soft/O_text/O_soft；显式 eos；probes35+synth32 | 生成全量保存；raw/首句/首段 alias/strict/complete 指标；oracle vs F vs C vs A 差距 | 4–7min |
| 6 | 汇总/交付 | `REPORT.md`、`README.md`、`MANIFEST.json`、`release/`（fast runtime + selfcheck）、给 root 关键数字+ckpt+是否建议继续/integrator | 主判定：幅度/关联→召回校准 + 完整包 + D≫D_shuf + direct 是否可用；负结果如实 | 5–10min |

**决策门（避免重蹈 exp26）**：
- 训练中若 `p_pos≈p_neg` 或幅度/关联分箱不单调 → 先查标签/损失权重/场动力学（不是加大步数）；
- 若 fact_cov 升但 precision 很低（包全是停用词）→ 调 precision/负 mass/节点过滤；
- 若 D≈D_shuf（场对错历史不敏感）→ 加强 WrongHistory / 输入关联监督 / C 的 pair 损失，而不是只看 NLL；
- 任何情况下不把 reply NLL 加进 fast 主目标；direct 失败先报边界、另议 integrator。

## 8. 风险与已知限制（必须随结果一起报）

- **单 seed、单 run**；无超参搜索；场是简化可微版（非产品 C++/numpy 原场；无 bond swap/durability，只有关联/幅度/慢迹/相位冥想/软饱和），是“场机制最小验证”，非产品 field 等价替换。
- 节点=去重 token 类型：同 token 多次出现（如 old/new 同形）会合并；old_fact 若与 fact 同 token 以 fact 为准；关系/属性词标签含启发式窗口，可能有噪声。
- 自建年龄短史池 380 行仅覆盖 age 类型（为 probes 12 条 age / synth 少 age）；其余类型靠 exp25 synth_plus 短史；与 exp26 natstyle/exp13 数据不同（旧数据已删），因此与 exp15/26 的对照是“同 eval、不同训练数据/模型”的非严格对照。
- exp25 train_mix 的 new natural 去污染 PENDING；已做 row-level pair/current 过滤与报告，但近重复语义扫描未做；自然行只作弱标签 replay，不作主评估依据。
- 评估集小（probes35/synth32），bootstrap CI 需报；alias 关键词 recall 对模板/幻觉可能假阳性，辅以 gold-content/attr 完整度与人工抽读（报告只聚合/不贴敏感原文）。
- direct integration 的显式上下文注记模板、token 拼接顺序、prefix gain 是推理设计选择；需做敏感性（top-k/gain）并报告，不能把调参后的最佳当唯一结果。
- 未接入 product/exp17；未做安全评估/真实 App；未训 integrator；未跑 R 门控/曲线。
