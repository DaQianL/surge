# exp26 快读出参数+训练扩容 — PLAN

> 目标（用户 21:38 口径）：效果不好就扩充语料数据和参数，“大力出奇迹”，离 3B 上限还远。当前 fast（exp15 MS-Ctx 0.66M / 6 槽）只喂 4,800 行 / 0.17 epoch，自然 probes 2/35=D_shuf，synth recall 曾 .719→.156。
> 约束：只写 `experiments/exp26_fast_scale/`；不覆盖 exp13/15/17/旧数据；不改 product；Qwen 冻结、无 LoRA、运行时无 BP；test 封存；GPU 唯一重任务；30–35min 时间盒（训练 ~25min + eval 4–5min）；中途 15min 中报。

## 1. 架构：MS-Ctx Scale v3（10.86M 部署参数，8×2048 soft-prefix）

同一接口：当前消息（只作 query，mean-pooled frozen Qwen embedding）+ 历史记忆（frozen Qwen token embedding + age 轮数 + role；截最近 384 tokens）→ 8 个 2048 维 soft-prefix 槽喂冻结 Qwen；历史原文不进 Qwen。

- **容量/槽**：8×2048（exp15: 6×2048）；max_mem_tokens 384（exp15: 256）。
- **多时间尺度**：10 档可学 τ（init 0.5,0.8,1.3,2.0,3.2,5,8,12,20,32 轮；exp13/15: 6 档）。
- **内容直通路径**：8 槽各自 query 投影 + 共享 key 投影 + 每槽可学 recency/role bias，对原始 frozen token embedding 加权求和 → 直接内容拷贝（保留 exp13 合成 recall 的归纳偏置）。
- **深层路径**：token memory encoder（LayerNorm→256→GELU residual；role embedding + age features MLP；2 层 pre-LN self-attention，d_model 256 / 8 heads / d_ff 1024，最多 384 tokens）→ query encoder（2048→512→256）→ 10 通道 timescale bank（每通道 query + recency/role bias 跨注意 memory）→ gated MLP 融合 → 2 层 query-conditioned cross-attention readout（8 槽，recency/role bias）→ 每槽 gated output MLP（256→512→2048，零初始化）→ 加回内容直通路径。
- 参数量：**10,856,022**（内容路径 1.18M、token encoder ~1.99M、query 1.18M、timescale bank 0.85M、fusion 2.50M、readout 1.58M、output 1.31M、embeddings/biases 等余量）。部署 <30M；实际部署=10.86M 读出 + 冻结 Qwen 2.27B。
- 显存：bench peak torch 5.52GB；正式训练用 `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`、batch2、eval-batch2；nvidia-smi 约 6.6–7.0GB（目标 <7.2GB；实际峰值记录见 REPORT）。

## 2. 数据（74,420 行；合成 50,424=67.8% 池；采样 42% synth / 58% natural）

| 来源 | 行数 | 说明 |
|---|---:|---|
| exp15 自然 24k（exp_full unfiltered） | 23,996（prompt cap 后） | 同 exp15 自然训练池；不训练/不调参 natural96 |
| exp13 合成模板 | 14,424 | 原 16,000；移除与 exp19 fact_long 答案对重复 1,576 行 + eval 对；用于 synth32 / 长程 plan/entity/pref/name |
| 自建自然风格多轮事实 | 20,000 | age(42%) / name / city / activity / food / relative；多套自然陈述+追问+填轮；fact_age 0–3；专补 probes 的 age 12/35 与自然承接 |
| exp25 synth_plus | 16,000（从 48k 分层抽样） | 7 类 name/pref/plan/entity/relation/negation/multi_fact；长历史/冲突/干扰/极性；按 source 分层仅占 synth 22% |
| **合计 train** | **74,420** | 自然 23,996 + 合成 50,424；训练时按 42% synth 采样 + 各源权重 natstyle 0.50 / exp13 0.28 / exp25 0.22；natstyle 内 age 55% 加权 |

- dev（仅选 ckpt）：exp15 dev 64 自然 + exp13 val 64 合成（非 fact_long）+ 自建自然风格 64 = **192**；选择分数 = `dev_fact_nll + 0.15*dev_natural_nll`（内容优先，自然 NLL 作 guard/监控；**不按自然 NLL 单选**）。
- 评估：exp15 冻结 `eval_natural_val` 96（逐行同 exp15）、`eval_probes` 35、`eval_synth32` 32；exp19 `eval_fact_long` 64（fact_age≥2；**训练池已剔除其 64 个 answer pair，pair_overlap=0**；但 current 模板/事实词在训练中仍可见，属长程组合泛化而非未见事实；详见 REPORT 局限）。
- 防泄漏：所有 eval current/gold/history 精确行对自建/exp25 过滤；exp13 训练与 synth32 pair/current/history 0 重叠；fact_long pair 0；test 封存未读。
- 目标：teacher-forced reply NLL + **fact-span token 权重 2.0×** + **fact-token attention coverage aux 0.30**；不引入曲线公式。未做 history-shuffle margin（时间；以 D_shuf 评估验证内容特异）。

## 3. 训练

- 冻结 Qwen3.5-2B；只训 10.86M 读出；AdamW lr 8e-4（warmup 100 + cosine 到 0.08×），wd 0.01，grad clip 1.0，dropout 0.1，batch 2。
- 目标 **4,200 步或 max_train_seconds=1230s 先到**；每 250 步存 periodic ckpt（无 eval），每 600 步 dev eval + 候选 ckpt；best 按 content-first score。
- cap：target ≤128（exp15 160）、prompt ≤192（exp15 180）、mem ≤384；长样本溢显存防护；丢弃 4 行 prompt 过长、48 行 target 被 cap 的可统计。
- 单 seed 20261218；多 seed/容量-数据消融未跑（时间；如实列为局限）。

## 4. 评估（冻结 Qwen；同 exp15 协议，注明差异）

- NLL：`A / C / D / D_shuf` × `natural96 / probes35 / synth32 / fact_long64`；reply NLL、fact-span NLL、A 原文历史参考。
- 生成：`D / D_shuf` × `probes / synth`，greedy `max_new=32`（同 exp15 probe/synth 生成），recall（alias）/strict recall、fact type 分层、停止/续写统计、生成样例。
- 配对 bootstrap 10,000 次（95% CI）：D−C、D−D_shuf、D−A、D_shuf−C/A、C−A；同题 vs exp15 D/D_shuf（natural96/probes35/synth32 逐 id 配对）。
- **主判定**：probes / synth / fact_long 内容召回/语义是否显著超 exp15（2/35、.156），且 D 优于 D_shuf（不只自然 NLL）；自然 NLL 副指标；不拿 style/query 增益当成功。
- 统一：同一 frozen Qwen、同一短中性 harness system prompt、同 product `build_prompt`、同 `SYS_HARNESS`；D/D_shuf 无历史原文，A 有原文；cap 差异：ours mem384/target128 vs exp15 mem256/target160（eval target 不 cap，仅训练 cap）；自然96/probes35/synth32 为同一冻结行。

## 5. 交付

ckpt（config+state_dict，同容器格式；release 自包含 runtime/说明/shim/selfcheck）、REPORT.md、README.md、results/（JSON/MD/样例）、MANIFEST.json（SHA256/参数量/数据量/关键数字）、日志。**不改 product/exp17**；exp17 当前 6-slot 16-槽预算需 8+6+4=18 才能接（明确未做项）。
