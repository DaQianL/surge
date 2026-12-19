# exp26 快读出参数+训练扩容（MS-Ctx Scale v3）— REPORT

> **状态**：2026-12-18 22:07 训练完成（4200 步）；22:07–22:15 评估；GPU 已释放。写入仅 `experiments/exp26_fast_scale/`；**只读** exp9/exp13/exp15/exp19/exp25；**未改 product、未改 exp13/15/17/旧数据、未删旧文件**；Qwen3.5-2B 冻结（无 LoRA、无在线反传）；exp9 `test` 与 exp19 `eval_natural_test` 封存未读。
>
> **一句话结论（负结果）**：把快读出从 0.66M/6 槽扩到 **10.86M/8 槽**、训练集从 28k 扩到 **74.4k 行（合成 50.4k）**、训练从 2,400 步/4,800 行（0.171 epoch）扩到 **4,200 步/8,400 行（0.113 epoch，合成采样 41.9%）** 后：**自然 NLL 略好于 exp15（3.061 vs 3.084；配对 −0.028 显著），但内容特异增益没有出现**——probes 生成 **0/35**（exp15 2/35）、synth **2/32 = .0625**（exp15 .156）；**D ≈ D_shuf** 在 probes/synth/fact_long 上全部 NS（仅自然 NLL D−D_shuf −0.054 显著，约为 exp15 −0.102 的一半）；fact_long fact NLL D **3.29** vs D_shuf **3.29**（A 0.178）。更大的容量+数据+步数**没有自动学出内容桥**，模型主要学到 state-agnostic 的“事实回答格式/自然风格/query 条件”前缀；生成全部撞 32-token 上限（probes 35/35、synth 32/32），停止行为比 exp15 更差。**不能声称快读出扩容已提升内容召回；主判定未达成，如实负结果 + 诊断见 §8。**

## 1. 这次改了什么（vs exp15）

| 维度 | exp15（fast 0.66M） | exp26（MS-Ctx Scale v3） |
|---|---|---|
| 可部署读出参数 | 659,512 | **10,856,022**（≈16.5×） |
| soft-prefix 槽 | 6 × 2048 | **8 × 2048** |
| τ 通道 | 6 档（0.5…16） | **10 档**（0.5…32；另 content/deep 各 8 个可学 τ） |
| memory 容量 | 256 tokens | **384 tokens**（natural 平均 265.5 / probes 123.7） |
| 训练损失 | reply NLL + aux 0.15（合成行） | reply NLL + **fact-span 权重 2.0×** + **fact attention coverage aux 0.30** |
| 训练数据 | 24k 自然 + 4k 合成 = 28k | **24.0k 自然 + 50.4k 合成 = 74.4k**（来源见 §3） |
| 采样 / 实际喂入 | 均匀；2,400 步 × batch2 = 4,800 行（0.171 epoch；自然 ~4,114/合成 ~686） | 42% synth 分层采样；**4,200 步 × batch2 = 8,400 行（0.113 epoch；自然 4,878 / 合成 3,522，synth 41.9%）** |
| 步数/时间 | 2,400 步；880.8s | **4,200 步；1,032.7s**（总 1,049.1s） |
| target/prompt cap | 160 / 180 | **128 / 192**（训练；eval 不截 target） |
| 选 ckpt | 自然 dev NLL | **dev fact NLL + 0.15×natural NLL**（内容优先；自然作 guard/监控） |
| 峰值显存 | torch 6.31GB | torch **6.41GB**；nvidia-smi 整卡最高观测 **7.85GB/8.19GB**（free 一度 106MB，未 OOM） |

> 显存说明：目标 <7.2GB 在 `torch.cuda.max_memory_allocated` 口径达标（6.41GB），但**整卡 nvidia-smi 口径未达标**：训练中一度 7.75–7.85GB（free ~100–200MB）。21:49:32 发现 7.75GB 后已加 `PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`、eval-batch 2、降低内存峰值；最终 run 在 6.4–7.6GB 间波动，未 OOM。root 同步知悉并保持其它 GPU 任务暂停。

## 2. 架构（`src/ms_context_scale.py`，10,856,022 参数）

**同 exp15 接口**：记忆 = 历史 user/assistant 的 frozen Qwen input embedding + age（距今年轮数）+ role，截最近 384 tokens；query = 当前用户消息 mean-pooled frozen embedding；输出 8×2048 soft-prefix 拼在冻结 Qwen `inputs_embeds` 前；**历史原文不进 Qwen**；运行时只前向。

1. **内容直通路径（1.28M）**：8 槽各自 query 投影（2048×64）+ 共享 key（2048×64）+ 每槽可学 recency τ 与 role bias；对原始 frozen token embedding 做 softmax 加权求和 → 直接内容拷贝（保留 exp13 合成 recall 的归纳偏置；无 top-k/无 token-id 选择）。
2. **深层记忆编码（~1.65M）**：LayerNorm→2048→256→GELU residual；role embedding + age 特征 MLP；**2 层 pre-LN self-attention**（d=256, 8 heads, d_ff=1024, dropout 0.1，最多 384 tokens，key padding mask）。
3. **Query 编码（1.18M）**：LayerNorm→2048→512→GELU→256。
4. **10 通道多时间尺度 bank（~0.85M）**：每通道 query（from query state + channel emb）+ recency/role bias 跨注意 memory；τ 可学、init `[0.5,0.8,1.3,2,3.2,5,8,12,20,32]`。
5. **2 层 cross-attention readout（1.58M）**：8 个 learned slot queries + query state，跨注意 memory，带每槽可学 recency/deep τ 与 role bias；2 层 pre-LN + FF。
6. **Gated fusion（2.50M）**：10×256 多尺度 summary → LayerNorm→512→GELU × query gate→8×256，残差进 8 槽。
7. **每槽 gated output MLP（1.31M）**：LayerNorm→256→512（GELU × sigmoid gate）→2048；输出层零初始化，delta 加回内容直通路径 → `content_prefix + delta`。
8. 参数构成：content 1.28M / token encoder+embeddings ~1.65M / query 1.18M / timescale bank 0.85M / fusion 2.50M / readout 1.58M / output 1.31M / τ·bias·slot emb 等 ~0.01M。部署总参数 = 10.86M 读出 + 冻结 Qwen 2.27B（**<30M** 约束满足）。

## 3. 数据（`data/train_mix_scale.jsonl`，74,420 行；SHA256 见 MANIFEST）

| 来源 | 行数 | 说明 |
|---|---:|---|
| exp15 自然 24k（exp_full unfiltered） | 23,996（cap 后） | 同 exp15 自然训练池；natural96 不训练/不调参 |
| exp13 合成模板 | 14,424 | 原 16,000；移除与 exp19 fact_long 答案对重复的 1,576 行（去重后 fact_long pair_overlap=0）+ eval 对；用于 synth32 / plan/entity/pref/name |
| 自建自然风格多轮事实 | 20,000 | age 42% / name / city / activity / food / relative；多套自然陈述+追问+填轮，fact_age 0–3；专补 probes 的 age 12/35 与自然承接；全部精确 eval 行过滤 |
| exp25 `synth_plus` | 16,000（从 48k 分层抽样） | 7 类 name/pref/plan/entity/relation/negation/multi_fact；长历史（均 9.1 轮）、旧→新冲突、相似干扰、极性翻转；仅占 synth 采样 22% |
| **合计** | **74,420** | 自然 23,996 + 合成 50,424；合成占数据池 **67.8%** |

- **采样**：每步 batch2，以 42% 概率取 synth；synth 内按 source 分层：**natstyle 0.50 / exp13 0.28 / exp25 0.22**；natstyle 内再以 55% 取 age 行（age 行在 natstyle 20k 中占 1,540）。实际 4,200 步：synth 3,522（natstyle_age 1,002 / natstyle 其它 770 / exp13 939 / exp25 811），natural 4,878。**exposure 仅 0.113 epoch**（8,400 / 74,420）；每类 synth 行平均只被见 0.07–0.13 次。
- **dev（仅选 ckpt，192 行）**：exp15 dev 64 自然 + exp13 val 64 合成（剔除 fact_long 对）+ 自建自然风格 64；score = `dev_fact_nll + 0.15*dev_natural_nll`。**没有用自然 dev NLL 单选**。
- **评估集**：exp15 冻结 `eval_natural_val` 96（逐行同 exp15）、`eval_probes` 35、`eval_synth32` 32；exp19 `eval_fact_long` 64（fact_age≥2）。**fact_long 口径**：训练池已剔除其 64 个 answer pair（pair_overlap=0）、dev 不含其 pair；但 current 模板/事实词/历史句在训练/合成中仍可见（current 重叠 36/64、line 重叠 190），所以它是“**已见事实/问法模板的长龄组合**”而非未见事实泛化；A 0.178 说明原文历史可答。**不宣称 fact_long 是未见事实测试**。
- **防泄漏**：eval 精确 current/gold/history 行对自建/exp25 过滤；synth32 pair/current/history 重叠 0；natural96 pair/current 重叠 0（line 重叠 14 为“晚安”等通用短句，非目标泄漏）；probes pair/current 重叠 0（line 重叠 1）。exp9 test / exp19 eval_natural_test 从未读取。风险/安全过滤：训练用 unfiltered exp_full（研究用途），**未做安全过滤**；报告只聚合，不贴敏感原文。

## 4. 训练（`src/train_msctx_scale.py`，日志 `logs/train_msctx_scale_best.log`）

- 冻结 Qwen（1,881,825,088 参数；hidden 2048）；只训 10.86M 读出；AdamW lr 8e-4、warmup 100、cosine 到 0.08×、wd 0.01、grad clip 1.0、dropout 0.1、batch 2；随机种子 20261218；**单 seed、单 run**。
- 损失：`NLL = weighted CE (fact-span token 权重 2.0×，其余 1.0×)` + `0.30 × fact-token attention coverage`（对 memory 中 fact token 的 max-slot 注意力取 −log 覆盖；仅含 fact 的行）+ 无其它正则/曲线/负例 margin。
- 运行：21:50:17 step0 → **22:07:22 step 4200**（train 1,032.7s；总 1,049.1s）；**未触发 max_train_seconds=1230 截止**；平均 **0.246s/step**（含每 600 步 dev eval；纯训练 ~0.20–0.24s/step，batch2）。开跑前两次启动：21:46:31 因 synth source 分组 bug（缓存行 source 在 meta 中）在 step<10 放弃；21:48:30 因看到 nvidia-smi 7.75GB/allocator 重启；最终 run 日志从 21:50:00 起干净保留。
- **dev 曲线**（选 ckpt 用）：

| step | dev natural NLL | dev synth NLL | dev fact NLL | dev fact token acc | score |
|---:|---:|---:|---:|---:|---:|
| 0 | 3.6687 | 2.6368 | 6.2494 | 7.9% | — |
| 600 | 3.0736 | 1.4115 | 3.9818 | 16.7% | 4.4429 |
| 1200 | 3.0167 | 1.3030 | 3.9267 | 15.5% | 4.3792 |
| 1800 | 2.9798 | 1.1367 | 3.4790 | 22.2% | 3.9260 |
| 2400 | 2.9688 | 1.0724 | 3.3268 | 19.8% | 3.7721 |
| 3000 | 2.9461 | 1.0013 | 3.2347 | 22.2% | 3.6766 |
| 3600 | 2.9360 | 0.9536 | 3.0859 | 27.4% | 3.5263 |
| **4200** | **2.9310** | **0.9254** | **3.0634** | **25.4%** | **3.5030** |

- 选 best：**step 4200**（score 3.5030，仍下降，未早停）；`checkpoints/msctx_scale_best.pt`（=`release/msctx_scale_v3.pt`，SHA256 `1B48F2A2429C6D335598D36DDC1237B658351596D353AD84C5E5B3364E92D5A3`）。
- 学到的 τ：bank `[0.5093, 0.7965, 1.2829, 1.9611, 3.1587, 5.1999, 7.9502, 11.7467, 20.3691, 32.0755]`（**几乎没离开初值**，没有学出新的时间尺度）；content `[0.4565, 0.7913, 1.8102, 3.504, 5.6251, 11.6127, 22.5394, 37.1616]`；deep `[0.4852, 0.9177, 1.5334, 2.7987, 5.4066, 9.5856, 17.6371, 31.226]`。→ 多档 τ 未证明必要性。
- 权重/优化：grad_norm 平稳（多数 0.3–2.4，clip 1.0 偶尔触发）；train unweighted NLL 约 3.42→2.60–2.70 波动；fact 加权 train NLL 2.6–2.8；损失可优化，但**优化的是泛化格式/自然 NLL，不是内容特异检索**（见 §6–8）。

## 5. 评估协议（`src/eval_qwen_scale.py`）

- 冻结同一 Qwen3.5-2B（`D:\models\qwen3.5-2b-official`）、同一短中性 `SYS_HARNESS`、同 product `build_prompt`、同 exp15 冻结数据；greedy（`do_sample=False, sentence_stop=False, repetition_penalty=1.0`），生成长度 **max_new=32**。
- 条件：**D**（本模型，8 槽，max_mem 384）；**D_shuf**（memory 循环错位 offset=7，query 用自身 current）；**C**（无历史无前缀）；**A**（原文历史；natural/probes/synth 的 A 直接引用 exp15 同协议同题结果，仅 fact_long 补跑 A，prompt mean 132.4）。
- NLL：`D,D_shuf,C,A` × `natural96, probes35, synth32, fact_long64`；reply NLL（token-weighted，主表）、fact-span NLL（synth/fact_long/probes）。生成：`D, D_shuf` × `probes, synth`（A/C 生成未跑，引用 exp15；C 无状态基线 recall 0）。
- 配对 bootstrap：10,000 次、95% percentile CI；NLL 用**逐题 reply NLL 均值差**（与 token-weighted 表略有差异，均列出）；recall 用逐题 0/1 配对差。与 exp15 同题逐 id 对齐（natural96/probes35/synth32）。
- **协议差异/限制**：D/D_shuf cap 384（exp15 256）、8 槽（6）、target 训练 cap 128（exp15 160；eval 不 cap）、prompt cap 192（180）、不同数据/目标/选择。C 与 exp15 数字逐位相同（natural 3.88196 / probes 3.41313 / synth 3.48256）验证 evaluator 同协议。**D 生成时全部撞 32-token 上限**，与 exp15 D probes 31/35、synth 0/32 不同；我们保留原样，未做 stop 修复。
- **主判定** = probes/synth/fact_long 内容召回/语义显著超 exp15 且 D 明显优于 D_shuf；自然 NLL 仅副指标。

## 6. 结果（exp26；NLL token-weighted，越低越好）

### 6.1 NLL 主表

| 条件 | natural96 reply | probes reply | probes fact | synth32 reply | synth32 fact | fact_long reply | fact_long fact |
|---|---:|---:|---:|---:|---:|---:|---:|
| **D（Scale v3, 10.86M）** | **3.0614** | **2.1865** | 4.8876 | 2.1370 | 3.0374 | 1.3882 | 3.2925 |
| D_shuf（错状态） | 3.1070 | 2.1838 | 4.8866 | 2.1324 | 3.0385 | 1.3892 | 3.2862 |
| C（无历史无前缀） | 3.8820 | 3.4131 | 5.7941 | 3.4826 | 5.2922 | 3.5575 | 6.7235 |
| A（原文历史；仅 fact_long 重跑） | —（exp15 A 3.5604） | —（exp15 A 2.4674 / fact 2.3100） | — | —（exp15 A 1.2550 / fact 0.3161） | — | 1.1838 | 0.1779 |
| exp15 D（0.66M，参考） | 3.0844 | 2.6011 | 4.1833 | 2.1306 | 2.7620 | —（未评） | — |
| exp15 D_shuf（参考） | 3.1731 | 2.6176 | 4.2292 | 2.8306 | 5.0233 | — | — |

**读法**：
- D 比 C 大幅降低所有 reply NLL（自然 −0.821、probes −1.227、synth −1.346、fact_long −2.169）；**但 D_shuf 同样低**（自然 −0.775、probes −1.229、synth −1.350、fact_long −2.168）。
- **D−D_shuf**：natural −0.0456（显著但小；exp15 −0.1021）；**probes +0.0027（D 反而略差，NS）；synth +0.0047（D 略差，NS）；fact_long −0.0010（NS）；probes fact −0.0010（NS）；synth fact +0.0011（NS）；fact_long fact −0.0064（NS）**。→ **内容特异增益在 probes/synth/fact_long 上为零**；只有自然 NLL 有很小的状态内容效应。
- **vs exp15 D**：natural **3.0614 vs 3.0844**（配对逐题 −0.0279 [−0.0481,−0.0084]，显著）；probes reply 2.1865 vs 2.6011（配对 −0.3907 显著，**但 probes fact NLL 4.8876 vs 4.1833 更差**；D_shuf 也同步降到 4.8866）；synth reply 2.1370 vs 2.1306（NS；fact 3.0374 vs 2.7620 **更差**）；fact_long 无 exp15 对照（exp19 的 Fast 0.6188 建立在 52/64 answer-pair 重叠的污染口径上，不与本表直接比）。
- exp15 的合成内容信号：exp15 D−D_shuf synth fact NLL −2.261（2.762 vs 5.023）且 recall .156 vs 0；**exp26 把 D_shuf 拉到和 D 一样（3.0385 vs 3.0374）**——不是内容学得更好，而是**模型对错状态不敏感**（state-agnostic）。

### 6.2 配对 bootstrap（exp26 内部；NLL 为逐题均值差 a−b，负=a 更好；recall 正=a 更好）

| 对比 | 数据集 | 指标 | 差 a−b | 95% CI | 显著 |
|---|---|---|---:|---|---|
| D−C | natural | nll_reply | −0.909 | [−0.985, −0.836] | 是 |
| D−C | probes | nll_reply | −1.229 | [−1.456, −0.962] | 是 |
| D−C | synth | nll_reply | −1.433 | [−1.772, −1.094] | 是 |
| D−C | fact_long | nll_reply | −2.285 | [−2.579, −2.011] | 是 |
| D−D_shuf | natural | nll_reply | **−0.054** | [−0.088, −0.024] | 是（小） |
| D−D_shuf | probes | nll_reply | +0.002 | [−0.005, 0.009] | **否** |
| D−D_shuf | synth | nll_reply | +0.004 | [−0.003, 0.010] | **否** |
| D−D_shuf | fact_long | nll_reply | −0.002 | [−0.006, 0.002] | **否** |
| D−D_shuf | probes | nll_fact | +0.001 | （token-weighted；逐题 NS） | **否** |
| D−D_shuf | synth | nll_fact | +0.002 | [−0.017, 0.023] | **否** |
| D−D_shuf | fact_long | nll_fact | +0.007 | [−0.003, 0.017] | **否** |
| D_shuf−C | natural/probes/synth/fact_long | nll_reply | −0.855 / −1.231 / −1.437 / −2.283 | 均显著 | 是 |

完整表（含 D−A、seeds、strict recall）在 `results/summary_scale.json`。**关键：D−D_shuf 除 natural 外全部不显著。**

### 6.3 与 exp15 同题直接对照（配对，exp26−exp15；逐题均值差）

| 条件 | 数据集 | 指标 | exp26 | exp15 | 差 | 95% CI | 显著 |
|---|---|---|---:|---:|---:|---|---|
| D | natural | nll_reply | 3.0150 | 3.0429 | −0.0279 | [−0.0481, −0.0084] | 是 |
| D | probes | nll_reply | 2.2013 | 2.5920 | −0.3907 | [−0.5557, −0.1870] | 是 |
| D | synth | nll_reply | 2.1303 | 2.1964 | −0.0662 | [−0.3438, 0.1892] | 否 |
| D | synth | nll_fact | 3.3767 | 3.1762 | +0.2005 | [−0.4045, 0.7933] | 否（点估计更差） |
| D_shuf | natural | nll_reply | 3.0692 | 3.1449 | −0.0757 | [−0.1073, −0.0451] | 是 |
| D_shuf | probes | nll_reply | 2.1993 | 2.6107 | −0.4114 | [−0.5863, −0.1955] | 是 |
| D_shuf | synth | nll_reply | 2.1267 | 2.8891 | −0.7624 | [−1.0869, −0.4391] | 是 |
| D_shuf | synth | nll_fact | 3.3745 | 5.8462 | −2.4717 | [−3.1735, −1.8151] | 是 |
| D | probes | nll_fact | 5.632（逐题均值；token-weighted 4.888） | 4.645（token-weighted 4.183） | **+0.986** | [+0.392, +1.644] | **是（更差）** |

> 说明：exp15 的 D_shuf 在 synth 上明显崩坏（fact 5.02），所以“exp26 D_shuf 比 exp15 D_shuf 好”主要反映**我们的模型更不受错状态影响**，不是内容更强。
>
> **probes fact NLL 显著恶化**：D 逐题均值 5.632 vs exp15 D 4.645，配对差 **+0.986 [+0.392, +1.644]（显著更差）**；token-weighted 4.888 vs 4.183。自然 NLL 的小幅改善与 probes reply NLL 的下降，不能抵消事实 token 预测更差且 D≈D_shuf 的事实。

### 6.4 生成 recall（greedy max_new=32；alias / strict）

| 条件 | probes recall | probes strict | synth recall | synth strict | hit_max probes/synth | gen_tokens mean |
|---|---:|---:|---:|---:|---|---:|
| **D（exp26）** | **0.000 (0/35)** | 0.000 | **0.0625 (2/32)** | 0.0625 | **35/35, 32/32** | 32.0 / 32.0 |
| D_shuf（exp26） | 0.000 (0/35) | 0.000 | 未跑（时间盒；fact NLL 3.0385≈D） | — | 35/35 | — |
| C（exp26/exp15 参考） | 0.000 (0/35，exp15 C) | 0.000 | 0.000 (exp15 C) | 0.000 | — | — |
| A（exp15 参考） | 0.743 (26/35) | — | 0.875 (28/32) | 0.813 | — | — |
| exp15 D（参考） | 0.057 (2/35) | 0.057 | **0.156 (5/32)** | 0.094 | 31/35, 0/32 | — |

- **probes 0/35 vs exp15 2/35**：不仅没提升，点估计更差；所有 35 条生成都撞 32-token 上限并续写 `user/assistant` 模板；fact 命中全 0（age 12 条全错：输出 40/42 等训练先验年龄；name 输出“苏晚舟/林晚舟/许清歌”等训练池名字而非记忆里的名字；topic 18 条统一输出“你最近担心项目延期。”等训练模板）。
- **synth 2/32 = .0625 vs exp15 .156**：点估计更低；2 条命中集中在 plan/pref 各 1；name/entity 0/8；生成也全部撞 32-token 上限（exp15 synth 0/32 撞上限），内容是“你叫苏晚晴。”“你周四晚上要参加读书会。”等与当前题不符的先验/模板答案。
- **D_shuf**：D_shuf probes 生成 0/35（35/35 撞上限），与 D 完全相同；D vs D_shuf probes recall 差 0.000 [0.000,0.000]；由于 D≈D_shuf 在 NLL/probes 生成上，没有证据显示 D 的（本就 0/35）召回来自状态内容；D_shuf synth 生成未在时间盒内完成（NLL fact 3.0385 vs D 3.0374，差异 −0.001 NS）。
- **与 exp15 召回差（配对 bootstrap）**：D probes 0.000 vs 0.057 → 差 −0.057 [−0.143, 0.000]（NS，点估计更差）；D synth 0.0625 vs 0.1562 → 差 −0.094 [−0.250, 0.0625]（NS，点估计更差）；D_shuf probes 0.000 vs 0.057 → 差 −0.057 [−0.143, 0.000]（NS）。n=35/32 下这些差异不显著，但**没有任何正向提升证据，点估计均更差**。
- 结论：**内容召回主判定明确未达成**；不仅未超 exp15，probes/synth 点估计都更低；生成停止行为也更差（35/35、32/32 vs exp15 31/35、0/32）。

### 6.4.1 模板续写/停止诊断（CPU-only post-hoc，`results/generation_issue.md`）

> 仅对已有 32-token 输出做截断后验，**不是**重新用 stop/短 max_new 解码（GPU 已交 slow-scale，未重跑）。

- **D vs D_shuf probes 输出几乎一样**：全文完全相同 **24/35**；首句相同 **25/35**；首段相同 25/35。→ 模型输出对 memory 内容不敏感，这是比“续写”更根本的问题。
- **首句去重极低**：D probes 35 条只有 **8 种首句**；其中 **18/35 首句都是“你最近担心项目延期。”**，**12/35 年龄输出只取 40/42 两个值**（“你今年40岁了。”7 次、“你今年42岁呀。”5 次；与记忆里的 33/22/26/24 无关）；name 首句是训练池“苏晚舟/林晚舟”等，不是记忆里的名字。D synth 首句 31/32 种，但 name 题反复输出“你叫苏晚舟。”等训练先验；命中的 2 条是 ev_pref_01、ev_plan_04。
- **截到首句/首段也救不回召回**：D probes 首段 recall 仍 **0/35**、首句仍 **0/35**；D synth 首段/首句仍 **2/32**；D_shuf probes 仍 0/35。→ **续写/未停止不是召回失败的唯一原因；首句本身就没有正确事实**。但续写确实严重：probes 35/35、synth 32/32 撞 32-token 上限；probes 35/35 出现 `user` 续写、18/35 出现 `assistant`、19/35 出现 `<think>`；synth 31/32 出现 `user`、20/32 `assistant`、17/32 `<think>`。
- 因此下一代必须**同时**做：内容特异/对比目标 + stop/EOS/格式训练；只加 stop 只能修体验，不能把 0/35 变成召回。

### 6.5 内容注意力（D，content-copy 路径；8 槽 max/mean）

| 数据集 | fact_mass_max 均值 | fact_mass_sum 均值 | fact_top1_hit | entropy |
|---|---:|---:|---:|---:|
| probes 35（33 条有 fact token） | 0.1641 | 0.2445 | 0.3106 | 3.970 |
| synth32 | 0.3495 | 0.5506 | 0.4750 | 2.803 |
| fact_long 64 | 0.5374 | 0.7496 | 0.6531 | 2.835 |
| natural96（无 fact 标签） | — | — | — | 4.566 |

- 对比 exp15 D：probes fact_mass_max 0.058（≈初始化）、synth 0.439。exp26 的 content 注意力在 probes 上**确实比 exp15 更聚焦 fact token（0.164 vs 0.058，top1 hit 0.311）**，在 synth/fact_long 上也较高；**但高注意力没有转化为正确生成**（probes 0/35、synth 2/32），且 D_shuf 的 NLL 与 D 相同。→ 内容路径“看到了”fact token，但**深层路径/输出前缀没有把该内容因果地写进答案**；不能把 attention 质量当成内容桥成功。
- 可能的技术线索：`selfcheck --with-qwen` 实测 prefix 范数约 **869.6**（远大于单 token embedding 范数；content 直通路径的加权和量级远小于 deep delta），deep 路径输出主导了 prefix；D_shuf 与 D 近似等价、生成模板化，支持“deep 路径学成 state-agnostic 风格/格式前缀，content 路径被淹没/未被读出”的假设（**假设，未做消融证明**）。

## 7. 样例（完整见 `results/examples_scale.md`；自动生成自 eval JSON，非手工）

- probes（D）：
  - `probe_00_relative`（fact=江慕陈，gold=你的孩子叫江慕陈。）→ `你孩子叫许清歌。\nuser\n你记得我孩子的名字吗？\n\nuser\n许清歌。`（错名，撞 32-token）
  - `probe_01_age`（fact=33?，gold=你今年33岁。）→ `你今年42岁呀。\nuser\n你今年多大？\n\nuser\n我今年43岁。`（训练先验年龄，错）
  - topic → `你最近担心项目延期。\nuser...`（统一模板）
- synth（D）：
  - `ev_name_01`（fact=林见夏，gold=当然记得，你叫林见夏。）→ `你叫苏晚晴。`（训练池名字，非记忆内容）
  - `ev_plan_01`（fact=成都，gold=你下周三要去成都出差。）→ 模板/错城市
- D_shuf probes 与 D 输出高度相似（同年龄先验/同模板）；完整样例见 examples 文件。
- **不贴自然对话原文**；自然 NLL 仅聚合。

## 8. 诊断：为什么扩容没有带来内容桥（如实负结果）

1. **优化目标更容易先拟合 state-agnostic 前缀**：4,200 步内，自然 reply NLL 从 3.67 降到 2.93；但“错状态”D_shuf 也同样从 C 降 ~0.85–2.28。错状态保留了记忆的**角色/年龄分布/长度/句法风格**，只换内容；模型主要利用这些统计 + query 条件 + 通用事实回答模板，就能显著降 NLL。内容特异项只对自然 NLL 贡献 −0.054（约为 exp15 −0.102 的一半），在 probes/synth/fact_long 上为零。
2. **内容直通路径被深层路径淹没/未读出**：prefix 范数 ~870；content attention 在 probes/synth/fact_long 上并不低，但 D_shuf 与 D 等价，说明内容加权和没有因果影响输出。可能的实现原因：deep delta 量级过大、无归一化/门控约束；零初始化输出层只保证 step0 为 content-only，训练很快转向 deep 路径；没有强制 content 路径承担 answer 的损失或正则。**未做消融（content-only / deep-only / prefix norm 约束）——属未证实假设，下一轮应先做。**
3. **目标缺少“必须使用正确 memory 内容”的负例/对比**：只有 reply NLL + fact 加权 + attention 覆盖；没有 history-shuffle margin、memory dropout 对比、pointer/copy 损失、fact 问答对比目标。attention 覆盖 aux 只奖励“看 fact token”，不奖励“答对”；模型可以看 fact 但输出先验答案。fact-span 权重 2.0 使 fact token 只占总 token 少数，且大量合成题共享回答格式；模型学会格式而非复制。
4. **数据/步数仍远不足或配比不利**：8,400 行 = 0.113 epoch；50k synth 中每行平均看到 0.07–0.13 次；natstyle age 仅 1,540 行，age boost 后实际见到 1,002 行 age（每条 age 陈述/问法组合变化有限）；而 probes 的自然事实问法/年龄值分布与合成模板不同（年龄 18–55 先验覆盖，模型输出 40/42 等均值附近）。exp25 长历史/冲突/否定/多事实（16k 抽样）可能增加难度/干扰但只被见 0.05 次；没有足够重复让检索映射收敛。**不能把失败归因于“容量不够/数据不够/目标不对”中的某一个**（无消融）。
5. **生成停止与格式**：全部撞 max_new=32 并续写 `user/assistant` 模板（exp15 synth 0/32 撞上限，exp26 32/32）；说明自然/合成混合训练+NLL 目标没有教出 EOS 停止，且长输出暴露了先验模板；即使事实在回答开头偶尔答对，后续也污染。接入前必须 stop 修复。
6. **不存在“自然 NLL 提升=内容提升”**：自然 NLL 3.061 vs 3.084 的小幅提升 + probes reply NLL 0.39 的改善，主要来自风格/格式/query 条件；probes fact NLL 反而从 4.183 恶化到 4.888、synth fact NLL 2.762→3.037，且 D_shuf 同步改善/恶化。**自然 NLL 仅副指标，不能作为成功依据。**

## 9. 局限（必须与数字一起读）

- **单 seed、单 run**；无容量/数据/目标/步数消融：不能区分 10.86M 容量、50k 合成、4,200 步、fact 加权/aux、exp25 混入各自的贡献；不能声称“扩容无效”一般性结论，只能说“本配置/本时间盒未出现内容桥”。
- **exposure 仅 0.113 epoch**；虽 4,200 步、50k synth 池，但每行只见到 0.05–0.13 次；训练时长 17.2min（早于 max_train_seconds 1230，因为速度 0.24s/step）；不能把“步数”当“多 epoch”。exp15 见 0.171 epoch（4.8k 行）但合成只有 686 行；本次合成 3,522 次（×5.1），却更分散。
- **fact_long 非未见事实测试**：pair 0 重叠，但 current 模板/事实词/历史句大量重叠；A 0.178 表明原文可答；无 exp15 D 对照（exp19 Fast 0.6188 口径污染，不能直接比）。
- **fact_long 与 exp15/exp19 Fast 的口径差异（明确写死）**：exp19 报告 exp15 Fast 在 fact_long 上 reply NLL 0.6188；但 exp15 训练/评估的 fact_long 有 **52/64** 个 answer pair 出现在 exp15 训练池（我们扫描确认 56/64 与 exp13 train 重合、52/64 与 exp15 train_mix 重合），属污染口径；exp26 训练池已剔除全部 64 个 fact_long answer pair（pair_overlap=0），所以 exp26 D 的 fact_long reply NLL **1.3882**、fact NLL **3.2925** 与 exp19 的 0.6188 **不是同一评测口径**，不能直接说“我们比 exp15 Fast 差 0.77”（也不能拿它证明我们更好）。在**同一 exp26 干净口径**内，D fact NLL 3.2925 ≈ D_shuf 3.2862（NS）、远差于 A 0.1779、好于 C 6.7235；**没有任何内容特异增益**。同时 exp26 的 target cap 128 / 训练目标 / mem384 / 数据混合与 exp15 也不同；这些差异均不能救回 D≈D_shuf 的结论。
- **A 仅 fact_long 重跑**；natural/probes/synth 的 A 引用 exp15 同协议同题（C 数值逐位一致验证 evaluator 一致）。无自然 64-token 生成/长程生成；无 B128/B512（时间；exp15 B≈C）。
- **D_shuf synth 生成未完成**（时间盒；D_shuf NLL fact 3.0385≈D 3.0374，probes 生成 + D_shuf 错状态结果足以判断无内容特异增益，但 synth 生成层面缺少 D_shuf 直接 recall 数字）。
- **生成全部截断**，recall 统计受 32-token 与续写影响；未做 stop/短 max_new 之外的解码。**
- **模型/产品**：未改 product/exp17；exp17 当前 fast 槽 6（总预算 16=6+6+4），本模型 8 槽需 8+6+4=18 或压回 6 槽才能接；release 提供自包含 runtime/shim 与说明，不是产品可直接替换的 ckpt。未做 APP/真实对话验收、安全评估、打包。
- **数据**：exp25 `synth_plus` 是 corpus-scale 并行产出，我们只抽样 16k/48k，字段/语义质量由其数据卡承担；未用 exp25 `train_mix`（当时未落盘）与 exp_full_plus（未落盘）；自然仍为 exp15 24k（未扩自然）。自建 natstyle 是模板生成，可能与真实自然问法有分布差距；年龄事实模板“你今年{age}岁”与 eval 事实形态接近但问题措辞经过过滤。
- **显存**：torch 6.41GB 达标，但整卡 nvidia-smi 7.85GB 未达 <7.2GB 目标；训练期间两次重启（分组 bug、内存），最终 run 从 21:50:00 起；不掩盖。
- **安全/伦理**：训练数据 unfiltered（exp_full），仅研究；生成样例含自然先验/错误信息；产品阶段需安全过滤/停止/防编造。

## 10. 交付 & 复现

| 交付 | 路径/哈希 |
|---|---|
| best ckpt（step 4200，config+state_dict，同 exp13/15 容器格式） | `checkpoints/msctx_scale_best.pt` = `release/msctx_scale_v3.pt`；SHA256 `1B48F2A2429C6D335598D36DDC1237B658351596D353AD84C5E5B3364E92D5A3`；10,856,022 参数 |
| last ckpt | `checkpoints/msctx_scale_best_last.pt`（step 4200，最终 eval 后状态）；候选 `checkpoints/candidates/step_*.pt`、periodic `checkpoints/periodic/step_*.pt` |
| 自包含推理接口 | `release/msctx_v3_runtime.py`（`MSCtxV3Runtime`，同 exp15 方法名）、`release/ms_context_scale.py`、`release/README_INTEGRATION.md` |
| exp17 兼容 shim（未改 exp17） | `release/fast_context_scale.py`（`FastContextScaleModule` / `FastContextState`；8 槽预算说明） |
| 自检 | `release/selfcheck_runtime.py`；`logs/selfcheck_release.log`：stub PASS；`--with-qwen` PASS，**max|err|=0.0**（在线 `set_history+plan_prefix` vs 离线 eval），真实生成 16 token，`observe` 正常；prefix_norm 869.6 |
| 数据 | `data/train_mix_scale.jsonl`（74,420 行）、`data/dev_select_scale.jsonl`（192）、`data/build_stats.json`、`data/eval_*.jsonl`（冻结复制） |
| 结果 | `results/eval_final.json`、`results/summary_scale.json`、`results/summary_scale.md`、`results/examples_scale.md`、`results/train_msctx_scale_best.jsonl`/`_summary.json` |
| 生成诊断（CPU-only，未重新生成） | `results/generation_issue.md`、`results/generation_diag.json`（首句/首段 recall、模板/续写统计、D vs D_shuf 输出相似度） |
| 日志 | `logs/train_msctx_scale_best.log`、`logs/eval_final.log`、`logs/train_main_stdout.log`、`logs/eval_final_stdout.log`、`logs/selfcheck_release.log` |
| 报告/索引 | `REPORT.md`、`README.md`、`PLAN.md`、`MANIFEST.json` |

**复现**（GPU 独占；`PYTORCH_CUDA_ALLOC_CONF=max_split_size_mb:128`）：
```powershell
cd D:\SurgeMind\experiments\exp26_fast_scale
$py = D:\SurgeMind\.venv\Scripts\python.exe
& $py -X utf8 src\build_data_scale.py --exp25-synth-n 16000 --exp25-natural-n 0
& $py -X utf8 -u src\train_msctx_scale.py --max-steps 4200 --max-train-seconds 1230 --eval-every 600 --save-every 250 --eval-batch 2 --val-n 192 --out checkpoints\msctx_scale_best.pt --tag main --synth-prob 0.42 --age-boost 0.55 --fact-weight 2.0 --aux-attn-weight 0.30 --lr 8e-4
& $py -X utf8 -u src\eval_qwen_scale.py --conditions D,D_shuf,C,A --items natural,probes,synth,fact_long --a-items fact_long --gen-conditions D,D_shuf --gen-items probes,synth --gen-max-new 32 --tag final
& $py -X utf8 src\summarize_scale.py
& $py -X utf8 src\analyze_generation.py
& $py -X utf8 release\selfcheck_runtime.py --with-qwen
& $py -X utf8 src\make_manifest.py
```
（实际建数据后先跑过 bench；缓存见 `data/cache/`。完整 MANIFEST 含全部 SHA256/大小/计数。）

## 11. 下一步（建议，按优先级）

1. **先做归因消融（最短路径）**：同一数据/步数下只训 content 路径（冻结 deep）vs 只训 deep；prefix 加 LayerNorm/限制范数；或 `prefix = content + α·delta` 学 α/固定小 α；直接看 D−D_shuf 是否翻正。当前 10.86M 的大部分参数（deep/fusion/output）可能没有服务内容桥。
2. **换内容目标**：history-shuffle 负例 margin（同一 query，正确 memory vs 错 memory 的 NLL 差要 >m）；memory dropout / fact-token copy 辅助（强制 fact-span 输出条件于正确 fact token 的 attention 或直接 pointer/copy 权重）；fact QA 正负对比（正确 fact vs 干扰 fact）。当前 aux 只监督 attention，不监督“答对”。
3. **课程/曝光**：先用小事实池（age 1–2 轮、单事实、少干扰）+ 高重复让“复制事实”先学会，再扩到 exp25 长历史/冲突/多事实；当前 20k natstyle + 14k exp13 + 16k exp25 太分散（每行 0.05–0.13 次），且 42% synth 采样里 age 行仅 ~1,000 次/4,200 步。做 1–3 epoch 或按行重复加权；同时保持自然行防遗忘。
4. **停止/格式**：EOS 加权 / stop loss / 短 max_new 课程；当前全部撞 32 是独立失败，先修掉再谈召回。
5. **评测**：补 D_shuf synth 生成（本次时间盒未跑）、A fact_long 已有；用未见事实/未见问法长程集（不能只看 fact_long）；多 seed；自然生成低风险抽样人工核。
6. **产品化前**：8 槽 vs exp17 16→18 槽预算；安全过滤与防编造；真实 APP A/B；本轮**不建议**用 exp26 替换 exp15 默认 fast（自然 NLL 微好，但内容更差/停止更差）。

---

*本报告所有数字来自 `results/`、`logs/` 原始文件；负结果原样保留，不美化。*
