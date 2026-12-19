# exp27 REPORT — 慢 L3 参数+数据+步数扩容（2026-12-18）

> 新建 `experiments/exp27_slow_scale/`；不覆盖 exp19/exp23；只读 exp15/exp19/exp23/exp25/product/docs；**不改 product**；不跑生成；**不读封存 `eval_natural_test`**；无 R 门控 / FSRS / 曲线公式；Qwen 冻结、运行时无 BP；单 seed。
> 目标：回答“慢 L3 效果不好就扩参+扩数据+加步数，Slow−SlowShuf 能否从 exp23 的 −0.0019 边缘效应变成稳定、实质的负效应；Slow 与 Fast 差距能否缩小；FastSlow 是否不再拖累；τ 是否学动”。
>
> ## ⚠️ 停训声明（2026-12-18 22:30–22:32，用户角色纠偏）
> 用户 22:32 明确：“**说话造词组句是底座该干的事；语气、底层欲望、情绪是 slow 该干的事**”。exp27 仍以 reply NLL / gold reply embedding probe / shuf-NLL / 事实内容训练 slow 读出 = 把 slow 当“内容/回答适配器”，方向错误；root 22:30:12 终止训练。**训练止于 step ~1425（约 22:30:08），content-first best ckpt = step 1350（22:29:45），未跑 eval，无 Slow−SlowShuf 评测结果，不作主判定；未重启、不再上 GPU、不再训 content、未动 product/exp19/exp23/封存 test。** 本报告保留为工程/负结果存档 + 停训现场；角色纠偏后的新设计见 [`ROLE_REALIGNMENT_DRAFT.md`](ROLE_REALIGNMENT_DRAFT.md)（仅草案，未实现/未训练）。
>
> **清理记录（用户指示，root 执行）**：`data/train_mix.jsonl`（~256MB）与多余 ckpt（`_step600`/`_step1200`/`_last`/`_best_gap`/`_fake_scale*`）已删除；保留 **`checkpoints/slow_scale_seed20261218.pt`**（55MB，错误方向文物）+ 全部 `logs/`、`results/`、本报告、`README.md`、`ROLE_REALIGNMENT_DRAFT.md`、`data_stats.json`/`DATA_CARD.md` 与 dev/eval 小副本。**已删的 train_mix 不再作为可用数据/复现输入引用；不再跑 content 训练或 content eval。**

## 0. 一句话结论
<!-- CONCLUSION -->
**停训、未评估、无 Slow−SlowShuf 结论。** exp27 的 content 方向在 22:30 被用户角色纠偏叫停（slow 应学语气/底层欲望/情绪/长期关系，不是内容/事实/NLL）。停训前已完成的工程验证：14.05M（12×128=1536 state、12 档 τ）慢 L3 在 batch 2 下 0.37s/step、peak_alloc 5.83GB；数据重建 36,013 行（synth 30.9%，age≤7 慢窗口筛选 + 603 行 exact-pair 去泄漏，train 与 eval/dev pair 重叠 0）；τ 在 1350 步内明显学动（0.25–128 → 0.34–52 轮并重排）；dev content NLL 2.2911（nat 2.7783 / synth 2.1031 / fact 1.9918）、dev mean gap（Shuf−Own）**+0.0136**（nat +0.0426 / synth −0.0060 / fact +0.0041；正=own 更好）——但这只是“学内容/回答适配”的中间信号，不是本轮目标，**未做评测、不能据此宣称 Slow−SlowShuf 翻负**。旧 ckpt 不用于 content 结论、不建议替换产品；新方向见草案。

## 1. 目标与约束
- 用户 21:38 新口径：“效果不好就扩充语料数据和参数，大力出奇迹，离 3B 上限还远着呢”。exp23 slow v2 的结论是：Slow−SlowZero −0.40~−0.63（状态开始承重），但 Slow−SlowShuf 仅自然 −0.0019 [−0.0036,−0.0001] 边缘、long_dep/synth/fact NS、Slow 仍差于 Fast、fusion 无增益、τ 未学开、仅 240 步 × 480 样本 / 单 seed。
- 本轮只做**慢 L3 扩容**：参数 2.45M → 10–20M；数据/步数显著增加；评估精简。
- 约束：新目录、不覆盖 exp19/exp23、不改 product、不跑生成/test、无 R 门控/FSRS/曲线公式、Qwen 冻结、运行时无在线反传；总外挂 <100M、部署参数 <30M；`eval_natural_test` 封存未读；单 GPU 任务、训练 20–25min 上限、eval 3–4min；若 free virtual <6GB 或 OOM/peak>7.2GB 降 batch/停并报 root。

## 2. 参数扩容：14.05M / state 1536 / 12 档 τ
可部署 **14,049,068** 参数（10–20M 目标内；<30M；外挂合计 = slow 14.05M + exp15 fast 0.66M ≈ 14.71M，远 <100M；Qwen 冻结不训练）：

| 组件 | 参数 | 说明 |
|---|---:|---|
| token attention pooling | 262,400 | 2048→128 + 128→1 |
| message encoder | 528,672 | [2048+16]→256 + role emb |
| gated multi-timescale recurrence | 1,185,792 | K=12×d_c=128；W_x/W_z 256→1536、U_h/U_z 12×128×128；与 exp19/23 同结构、更宽 |
| query projection | 1,049,088 | 2048→512 |
| query-conditioned low-rank readout | 11,023,104 | W_up [1536+512]→768；W_slots 768→6×2048（9.44M） |
| τ | 12 | log_tau（单独 param group） |
| **合计** | **14,049,068** | exp23: 2,445,352（5.75×） |

- 状态：`h [K=12, d_c=128] = 1536`（exp23 384，4×）；持久化 state ~6KB/dialogue（float32）。
- τ：**12 档 log-spaced**，init **0.25, 0.441, 0.777, 1.37, 2.416, 4.26, 7.51, 13.24, 23.35, 41.17, 72.6, 128.0 轮**（messages 0.5–256；ratio≈1.76；clamp 0.25–1024 messages）；覆盖 0.25–128 轮（~2.7 个数量级，最慢 τ 覆盖最长 eval horizon 16 轮以上）。可学：`log_tau` 单独 Adam group，`lr=10×base`（1.5e-2）、`eps=1e-10`、no weight decay；报告 init→final、移动幅度/方向/是否塌缩。
- 读出：仍是 exp19/23 的 query-conditioned 低秩 MLP：`q = W_q(q_emb)`；`z = GELU(W_up([h; q]))`；`prefix = W_slots(z) → [6, 2048]`；**接口/输出形状/save-load/state_vec/exp17 SlowL3Module 全部不变**。旧 exp19/exp23 ckpt 可被本模块加载（`src/test_compat.py`）。
- 辅助 state-probe（**仅训练、不部署**）：`1536→128→2048` = **460,928** 参数；ckpt 存 `aux_probe`；`SlowL3Runtime` / `Local` 评估不加载；部署参数账不含它。
- 可选 `readout_style=film` 仅代码保留（query 只作门控）；**主实验用 `concat`（与 exp23 同族，只扩宽）**，以便归因于扩容而非换架构。
- 128-field 无关：模型输入为 frozen Qwen 2048-d 嵌入，不依赖 exp17 的 128-d field / hybrid 场；无 field 参数。

## 3. 数据扩容与训练目标
### 3.1 数据（**准备记录**；`data/train_mix.jsonl` 已按用户指示清理，仅保留统计/日志/dev/eval 小副本；`src/prepare_data.py` 22:16 重建 + `src/filter_train_pairs.py` 22:18 去泄漏）
- **train_mix 36,013 行**（exp23 10,600 的 3.40×；~280MB）：natural **24,899** + synthetic **11,114**（**synth 30.86%**，25–40% 目标内）。
  - natural：exp23 `train_natural` 9,000（全部，history≥3 轮）+ exp15 `train_natural` 24,000 中 history≥3 轮 15,899（去重后），合 24,899；median history 5 轮。
  - synth：exp23 `train_synth` 1,600（与 eval 同模板族，fact_age 0–3）+ exp25 `synth_plus` 中 **fact_age≤7** 抽 10,117（源 48,000；filter 后池 27,611；含冲突/多事实/多轮/改写问法）；再剔除与 dev/eval 的 exact-pair 重合（exp13 168+151 行、exp25 284 行）→ **11,114 行**（exp13 1,281 + exp25 9,833）。
  - **age 窗口筛选**：慢历史窗口 = 最近 16 消息 = 8 轮；exp25 `synth_plus` fact_age 1–16（9–16 占 37%）中 age≥8 的 fact 在慢窗口之外，训练/ dev_fact 只保留 **fact_age≤7**（fact 位于最近 8 轮内）；否则约 4 成合成样本对慢状态不可学，只会稀释 state-specific 信号。exp23 synth（age 0–3）与 eval_fact_long（age 2–3）均在窗口内。
- dev：`dev_natural`(64) + `dev_synth`(64) 同 exp23；`dev_fact`(64) 取自 exp25 `synth_plus/dev.jsonl`（held-out，按 fact_type 分层，age≤7，未训练）。**content-first 选 best**：`score_content = mean(nat, synth, fact 的 reply NLL)`；tie-break `mean_gap`；另存 `_best_gap.pt` 仅诊断。
- eval：`eval_natural_val`(160)、`eval_natural_long`(88 = long_dep)、`eval_synth32`(32)、`eval_fact_long`(64)，**原样复制自 exp23**（sha 见 `data/data_stats.json`）；`eval_natural_test` 未读。
- 协议与 exp23 完全一致：**target cap 64 / prompt budget 192（reserve 48）/ 慢历史最近 16 消息 × 64 token**；train 时 history 超 16 消息仅取最近 16 条。与 exp23 同轮可比；与未 cap 的 exp19 不可直接比绝对值。
- exp25 状态：准备时 `synth_plus`（48k/1.2k）已落盘并使用；`exp_full_plus` 构建 21:46:59 KeyError、`train_mix` 未落盘 → natural 用 exp15/exp23 回退；之后 exp25 `exp_full_plus`/`train_mix`（120k）22:18 才落盘（晚于本实验 22:16 重建），**未重跑/未混入**。数据为准备时快照（详见 `data/DATA_CARD.md`）。
- 泄漏检查：`src/check_overlap.py` → `results/data_overlap_check.json`；过滤前 exp23 `train_synth` 168 行 exact-pair 命中 `eval_fact_long`、151 行命中 `dev_synth`，exp25 synth_plus 抽中 284 行命中 `dev_fact`；共剔除 603 行。剔除后 **train 与 4 eval + 3 dev 的 (current,gold) pair 重叠全 0**；仅 current 弱重合（natural 61/26 条，synth 0）保留。Slow 家族 fact_long 干净；**Fast=exp15 的 fact_long 污染**：exp15 `train_synth4k` 415 行 exact pair 命中 eval_fact_long（52/64 eval 行；exp15 natural 0 命中），exp15 在 natural/long/synth32 均 0；Fast/FastSlow 的 fact_long 不作主结论；exp23 fact_long 数字（exp23 train_synth 168 行重合）与 exp27 不可直接比。

### 3.2 目标（相对 exp23 加强；state-specific）
`L = NLL_own + λ_state·L_state + [每 shuf_every 步] λ_shuf·relu(margin_shuf − (NLL_shuf − NLL_own.detach()))`
- `NLL_own`：冻结 Qwen 上 own 慢状态 6×2048 prefix 的 teacher-forced reply NLL（唯一经 Qwen 的主项）。
- `L_state`（训练专用 probe，不部署）：`(1 − cos(probe(h_own), g_own)) + relu(margin_state − (cos_own − cos_shuf))` + **`nce_weight·InfoNCE(probe(h_own) vs 同 batch 各 gold 嵌入, temp)`**。exp23 只有 cosine+shuf margin；本轮加 batch 内 negatives（B=4 时 3 个额外 gold 负例），并加宽 state/probe。
- 真实 shuffled-NLL margin：exp23 每 4 步 1 次、margin 0.2；本轮 **每 2 步 1 次、margin 0.25、λ=1.0**，offset 在 `1,2` 间轮换（B≥3）；own 图先 backward 释放，再做 shuf 图（显存不叠加）。
- q-dropout：exp23 0.20 → **0.30**（仅训练；own/shuf 同一 dropped q；q=0 时读出只剩状态路径 + W_q bias，直接训练 state-only 能力）。
- `λ_state` 0.6（exp23 0.5）、`margin_state` 0.10、`nce_weight` 0.5、`nce_temp` 0.10。
- 不做：λ_fo（一阶 prefix margin，exp23 已证太慢）；不新增 Qwen 前向次数（own 1 次；shuf 每 2 步多 1 次）。
- 显存策略：保持 exp23 的 cap（target 64 / prompt 192）+ batch 2–4；先 bench 再定；peak guard 7.2GB（超限自动停、保存 last/best）。

### 3.3 训练预算（实际见 §5）
- 硬上限：训练（含 dev）20–25min；eval 3–4min；单 GPU 独占窗口（等 root ping，fast-scale 释放后）。
- 计划：bench batch 2/4 后定 batch 和步数；目标 **1500–2000 步 × batch 4 = 6000–8000 样本**（exp23 480 的 12.5–16.7×），或若显存受限 batch 2 × 2000–2500。deadline 硬停；保存 best / last / 每 600 步中间 ckpt / best_gap 诊断。
- 选择：content-first（见 §3.1）；`tau_report` 记录 init/final/moved。

## 4. 评估协议
- 条件（7 个）：**C**（无历史无 prefix）、**Fast**（exp15 `msctx_natural_best.pt`，6×2048、256-token memory、step 2400，与 exp23 同协议）、**Slow**（exp27 content-best ckpt，own state + own query）、**SlowShuf**（慢状态取另一行，own query；eval perm offset 7，与 exp23 同）、**SlowZero**（零状态 + own query；query/静态 bias 控制）、**SlowStateOnly**（own state + 零 query；状态-only 读出头消融；W_q 只剩 bias）、**FastSlow**（fusion-only：exp15 fast prefix + exp27 slow prefix，**逐元素相加 6 槽**，未联合训练）。可选 **SlowGap**（dev mean-gap 选出的诊断 ckpt；非主 ckpt）。
- 数据集：`eval_natural_val`(160)、`eval_natural_long`(88=long_dep)、`eval_synth32`(32)、`eval_fact_long`(64)；no-gen、无 A、无 BothSlowShuf、无封存 test。
- 指标：reply-token NLL（主）、all-token NLL、fact-span NLL；**paired token-weighted bootstrap 500**（a−b，负=a 更好；95% CI；不显著=NS）。
- 主判定：Slow−SlowShuf 是否在自然/长程/synth/fact 稳定为负且效应不只 −0.0019 量级（至少自然/long_dep 或 fact 有实质+CI）；Slow−SlowZero 是否保持/扩大；Slow−Fast 差距是否缩小；FastSlow 是否不再拖累；τ 是否学动。
- **Fast 选择说明**：exp26 fast-scale 是 **8 槽 / 384-mem / target cap 128** 的新协议（`ms_context_scale.py` 10.86M，数据布局与 exp23/exp27 不同），不是“接口同”；若用它作 Fast，会改变 6 槽/256-mem/target64 的同轮可比性。因此主评估用 **exp15**（与 exp23 相同 6 槽/256-mem、同协议）；exp26 自身结果仅作参考（其 best val：natural 2.9310 / synth 0.9254 / fact 3.0634 on its own 192-row dev; 见 exp26 log；协议/数据不同，不可与 exp27 数字混合对比）。
- **fact_long 污染警示**：Fast=exp15 与 FastSlow 在 fact_long 上受 exp15 训练 pair 泄漏污染（52/64 eval 行）；exp27 Slow 家族训练已剔除 168 行泄漏 → Slow/SlowShuf/SlowZero/SlowStateOnly 在 fact_long 上内部比较干净。**主判定用 natural_val(160) + natural_long(88) + synth32**；fact_long 仅报 Slow 家族并标注，不作主结论、不拿 Fast fact_long 比；exp23 fact_long 数字也不可比。
- 可加：`SlowGap` 诊断（若 best_gap 步≠content-best 步）；state-only / query-only 消融即 SlowStateOnly / SlowZero。

## 5. 训练结果
<!-- TRAIN_RESULTS -->
### 5.1 状态：22:30 被用户角色纠偏终止（非自然完成）
- 训练于 **22:20:30** 启动（batch 2 × 计划 2500 步，eval-every 150，deadline 22:43）；Qwen 加载 10.8s，tokenize 36,013 行 + 192 dev 用时 26.8s（mismatch 1595，主要 cap64 截断/模板尾差异）；训练循环从 22:21:24 起，**0.37 s/step**；最后日志 step **1425 @ 22:30:08**；进程于 **22:30:12** 被 root 终止（角色纠偏）。**实际约 1425–1430 步 × batch 2 ≈ 2850–2860 样本**（exp23 480 的 ~6.0×），未到计划的 2500 步；无 train summary JSON（被杀前未写）、无最终 dev、无 eval。
- 停训原因：用户 22:32 口径“说话造词组句是底座该干的事；语气、底层欲望、情绪是 slow 该干的事” → 本实验的 reply NLL / gold reply embedding probe / shuf-NLL / fact 训练目标是“内容/回答适配器”，方向错；**不把停训前指标当成功证据**。

### 5.2 Bench（GPU，单卡 RTX 4060 Laptop 8GB，`results/bench_scale*.json`）
| batch | 配置 | 单步耗时（含 shuf 步 / 其余步） | peak_alloc / reserved | used_total / free（CUDA mem_get_info） | 结论 |
|---|---|---|---|---|---|
| 2 | shuf every 2, q-drop .3 | **0.647s**；其余 0.252 / 0.408 / 0.212s；均 ~0.4s | **5.21 / 5.36GB** | 6.98 / 1.01GB | **采用**：稳、快 |
| 3 | 同上 | 0.805；其余 0.275 / 0.558 / 0.350s（均 ~0.50s） | 6.71 / 6.93GB | 8.00 / **0.00GB**（贴满） | 风险高，不用 |
| 4 | 同上 | 5.45；其余 8.69 / 9.84 / 1.79s（WDDM 抖动） | **7.43 / 7.73GB** | 8.00 / 0.00GB | **不可行**（超 7.2GB、free 0、thrash） |
- B=2 组件：embed 1.6ms、slow_fwd 13.3ms、qwen_fwd+ce 89.0ms、own_backward 213.5ms、shuf_pass 237.7ms、clip+opt 31.9ms；训练循环实测 0.36–0.37s/step 与 bench 一致。
- Runtime 前向延迟（bench 同时测，GPU）：update_message ~0.94ms、readout ~0.36ms（batch1，20-token message）；B=3/4 时 0.62–1.03ms / 0.32ms。
- 训练全程显存：vram_alloc ~3.8–3.96GB、**peak_alloc 5.83GB**（远 <7.2GB 上限）；nvidia-smi 约 6.7–7.0GB used / free ~1.0–1.25GB；CUDA `mem_get_info` 在 batch2 时 free 0.46–0.72GB（WDDM 口径与 nvidia-smi 不一致，记录两者；未 OOM、未触发 peak guard、未 thrash：步时稳定 0.36–0.37s）。

### 5.3 Dev 曲线（content-first；`results/train_slow_scale_seed20261218_dev.jsonl`；`gap = Shuf − Own`，**正 = own 更好 / Slow−SlowShuf 更负**）
| step | content(=mean nat/synth/fact reply NLL↓) | nat own / gap | synth own / gap | fact own / gap | mean gap |
|---:|---:|---|---|---|---:|
| 0 | 4.0445 | 3.7494 / +0.0053 | 3.7909 / −0.0243 | 4.5934 / −0.0581 | −0.0257 |
| 150 | 3.1531 | 3.3326 / +0.0024 | 2.8498 / +0.0010 | 3.2769 / −0.0011 | +0.0007 |
| 300 | 2.7493 | 2.9239 / +0.0342 | 2.4375 / +0.0015 | 2.8865 / −0.0030 | +0.0109 |
| 450 | 2.6921 | 2.8814 / +0.0117 | 2.4649 / +0.0005 | 2.7299 / −0.0043 | +0.0027 |
| 600 | 2.5384 | 2.8164 / +0.0275 | 2.2505 / −0.0001 | 2.5482 / +0.0059 | +0.0111 |
| 750 | 2.4649 | 2.7867 / +0.0430 | 2.2169 / −0.0008 | 2.3911 / −0.0025 | +0.0132 |
| 900 | 2.3955 | 2.8152 / +0.0633 | 2.0714 / −0.0017 | 2.2998 / −0.0051 | +0.0188 |
| 1050 | 2.3503 | 2.8221 / +0.0140 | 2.1397 / +0.0454 | 2.0890 / −0.0068 | +0.0176 |
| 1200 | 2.3363 | 2.7824 / +0.0547 | 2.1721 / +0.0030 | 2.0544 / −0.0003 | +0.0191 |
| **1350（content-best ckpt）** | **2.2911** | **2.7783 / +0.0426** | **2.1031 / −0.0060** | **1.9918 / +0.0041** | **+0.0136** |
- 读法：**content NLL 大幅下降**（4.04→2.29；nat 3.75→2.78、synth 3.79→2.10、fact 4.59→1.99）；dev mean gap 由 −0.026 转正，nat gap 0.005→+0.043；但这是“内容/回答适配”的中间信号，**不是本轮新目标**；且 **synth gap 在 1350 仍 −0.006**、fact gap 仅 +0.004（无评测，不能外推 Slow−SlowShuf 结论）。训练 batch 的真实 shuf gap 在 step300 后常 +0.3–+0.9（`results/train_slow_scale_seed20261218_steps.jsonl`），远大于 dev gap → 状态特异性在训练集强、dev 弱，本身也呼应“可能更像内容/样本特异适配”。
- content-best 选 best：step 600/1200/1350 逐步改进；best=1350。停训时 `_last.pt`/`_step600.pt`/`_step1200.pt`/`_best_gap.pt` 均存在，现已按用户指示清理删除；仅保留 **`checkpoints/slow_scale_seed20261218.pt`**（best @ step1350，带完整 dev 指标与 `aux_probe`）。

### 5.4 τ 学习（已实测量）
- init（轮）：`[0.25, 0.441, 0.777, 1.371, 2.416, 4.26, 7.512, 13.244, 23.351, 41.174, 72.596, 128.0]`
- step 1350（best ckpt）：`[0.3435, 0.3608, 1.1834, 2.671, 3.9049, 6.1147, 5.1075, 7.0621, 11.5252, 14.9851, 28.5628, 52.1247]` 轮
- 结论：**τ 确实学动**（单独 group lr=10×base、eps 1e-10）；慢端 128→52、72.6→28.6、41.2→15.0、23.4→11.5 轮（约 −60%）；通道 6/7 出现**重排**（6.11 vs 5.11；init 7.51<13.24）；最快两档 0.25→0.34、0.44→0.36；max/min 从 512 缩到 ~152；未塌缩到单值，但整体向短时程收缩（长程 128 轮档变 52 轮，覆盖 horizon 仍 >16 轮）。无 eval，τ 对生成语气的影响未测。

### 5.5 数据/泄漏检查结果
- `results/data_overlap_check.json`：过滤后 train 与 4 eval + 3 dev 的 exact pair 重叠 **全 0**；`current_overlap`：eval_natural_val 61、eval_natural_long 26、eval_synth32 0、eval_fact_long 0（natural 弱重合为通用短问句；无 pair 泄漏）；`dev_fact_in_train=0`；`test_copied=false`。
- 过滤前 603 行：exp13 synth 168 命中 eval_fact_long + 151 命中 dev_synth；exp25 synth_plus 284 命中 dev_fact。`data/data_stats.json` 保留 `train_pre_filter` 与 `pair_filter` 明细。
- Fast=exp15 的 fact_long 污染：exp15 `train_synth4k` 415 行命中 eval_fact_long（52/64 eval 行）；exp15 natural 0 命中；故 fact_long 的 Fast/FastSlow 不干净。

## 6. 评估结果
<!-- EVAL_RESULTS -->
**未评估（停训）。** 22:30 训练被终止后未运行 `eval_slow_l3_scale.py`（真实 ckpt）；`results/eval_scale_seed20261218.json`、`summary_scale.*` **不存在**；没有 C/Fast/Slow/SlowShuf/SlowZero/SlowStateOnly/FastSlow 的 NLL、CI 或事实对比结果，**没有 Slow−SlowShuf 评测数字**（§5.3 只是训练期间 64+64+64 dev 的中间监控，非正式评估，且 content 方向已作废）。
- 仅做过 fake 管线 smoke：`src/eval_slow_l3_scale.py --fake ...` 在 `results/_fake_eval/`（fake 模型输出全同，仅验证脚本可跑，不是结果）。
- 评估脚本/协议已备好（`src/eval_slow_l3_scale.py`：7 条件 × 4 数据集，bootstrap 500，no-gen，去 A；数据 `data/eval_*.jsonl` 已复制；Fast=exp15；fact_long 污染标注逻辑已在 §3/§4/§5.5 说明），但**未对真实 ckpt 运行**；按角色纠偏不再运行内容评估。
- 若未来有人仅出于存档目的重跑 content 评估，须先读本报告：旧 content 目标的 Slow−SlowShuf 负值**不再视为成功**，反而应作为“slow 仍在学内容”的反向警报；Fast/FastSlow 的 fact_long 受 exp15 训练 pair 泄漏污染（52/64），不作主结论。

## 7. 与 exp23 对比与主判定
<!-- VERDICT -->
**不作主判定（停训、未评估、方向已作废）。**
- Slow−SlowShuf 是否实质翻负：**无评测结论**。停训前 dev（n=64 each）content mean gap（Shuf−Own）在 step1350 为 +0.0136（nat +0.0426 / synth −0.0060 / fact +0.0041），训练 batch 的 shuf gap +0.3–+0.9；这些是 content 目标下的中间监控，不能当作 Slow−SlowShuf 评测结果，也不能外推到 natural_val(160)/long_dep(88)/synth32(32)/fact_long(64)。
- Slow−SlowZero / Slow−Fast / FastSlow：**未评估**。
- τ：训练中**确实学动**（§5.4）；τ 对语气/行为/生成的影响未测。
- 与 exp23 的关系：exp27 只完成了工程扩容与部分 content 训练（step ~1425，best 1350）；content NLL 下降与 dev 正 gap 显示“慢状态可承载内容适配”，但这正是用户纠偏所指的错误对象；exp23/exp27 的 content 结论均**不适用于**新定义下 slow 的角色（语气/欲望/情绪/长期关系）。
- 角色纠偏后的正确目标、标签、训练与评估见 [`ROLE_REALIGNMENT_DRAFT.md`](ROLE_REALIGNMENT_DRAFT.md)；在新设计/新实验完成前，**不建议替换产品 slow ckpt**（产品当前仍 exp19 step150；本次未动 product）。

## 8. 失败 / 局限 / 诚实边界
<!-- LIMITS -->
- **训练未完成**：计划 2500 步 × batch 2，实际止于 ~1425 步（约 57%；22:30:12 被杀），无最终 dev/summary、无多 seed、无第二 seed、无 20–25min 完整预算验证（已用 ~8.7min 训练循环）。
- **无评估**：无 Slow−SlowShuf/Slow−SlowZero/Slow−Fast/FastSlow/SlowStateOnly 的评测数字与 CI；不能对“缩放是否解决慢状态内容问题”下结论；§5 的 dev 仅是 content-first 监控。
- **方向错误（根因）**：reply NLL、gold reply embedding probe、shuf-NLL margin、fact/内容 dev 选择都在训“内容/回答适配器”，与用户“语气/底层欲望/情绪/长期关系归 slow”角色纠偏相反；已停训，旧 content ckpt 不作新 slow 候选。
- **数据**：`data/train_mix.jsonl` 已按用户指示删除，不再作为可用数据；下列数字来自保留的 `data_stats.json`/日志记录。未用 exp25 22:18 才落盘的 `train_mix`(120k)/`exp_full_plus`；natural 用 exp23 9k + exp15 15,899（过滤≥3轮）；synth 30.9%，exp25 synth_plus 仅 age≤7（慢窗口 8 轮）；exact-pair 过滤 603 行后 train 与 eval/dev pair 重叠 0，但 **current 弱重合**保留（natural 61/26 条）；无内容/安全过滤（实验口径），不做安全结论。
- **fact_long 污染**：Fast=exp15 的 fact_long 受 exp15 训练 pair 泄漏（415 行命中、52/64 eval 行）；exp23 fact_long 数字也含 168 行训练 pair 重合；exp27 Slow 家族已去泄漏（0 重合），但 Fast/FastSlow 不可作 fact_long 主对照；主判定本应看 natural_val/long/synth32。
- **显存/吞吐**：batch 4 不可行（peak_alloc 7.43GB、used_total 8.0GB、free 0、步时 5–10s 抖动）；batch 3 贴满（peak 6.71、used_total 8.0、free 0）；batch 2 稳（peak 5.83、0.37s/step）。因此样本量只到 ~2850（非 6000–8000）；若续 content 方向应做梯度累积/序列课程/更大显存，但方向已废。
- **τ**：学动但整体向短时程收缩（128→52 轮），最长 eval horizon 16–19 轮；未见塌缩；对语气动态的影响未知。
- **诊断 ckpt**：`_best_gap.pt` 以最小 mean_gap 选（符号定义反了，实为弱 gap ckpt），仅存档、未用；`_last.pt`/中间 ckpt 部分指标为 None；这些与 `_fake_scale*` 均已在清理中删除。
- **接口/测试**：停训后未额外跑 `test_slow_l3_state.py`/`test_compat.py`/`test_engine_compat.py`（仅 fake smoke 跑过训练/评估管线；`state_interface_test_scale.json`/`compat_test.json`/`engine_compat_test.json` 未生成）；ckpt 由训练脚本按 exp27 schema 保存（config/state_dict/aux_probe），未在停训后重新加载验证。
- **不宣称**：不宣称“慢 L3 已实现语气/情绪/欲望/关系”；不宣称“Slow−SlowShuf 翻负/容量缩放有效/遗忘曲线/已实现人类情绪”；不把 dev 中间值当评测；不把旧 content ckpt 当新 slow。

## 9. 产品 / exp17 兼容与是否建议替换
<!-- COMPAT -->
- 产品未改（`product/` 只读；`config/default.json` 的 string_core 仍指向 exp19 `slow_l3_seed20261218.pt`）；exp19/exp23 未改；封存 `eval_natural_test` 未读；无生成。
- 接口设计：exp27 `SlowL3Runtime` 保留 `update_message/update_turn/readout→[6,2048]`、`state_vec`、state save/load、ckpt 自带 config；`SlowL3Config` 旧字段兼容 exp19/exp23（理论/代码路径；停训后未跑 `test_compat.py` 实测）；exp17/product `SlowL3Module` 需通过 `slow_impl=<exp27>/src/slow_l3.py` + `slow_checkpoint=<ckpt>` 加载（vendored exp19 不支持 12×128/1536），完整 `StringEngine`/产品未联调。
- **是否建议替换产品 slow ckpt：否。** ① content 方向被角色纠偏否定；② 未评估、未完成训练；③ 14M/1536 状态对“语气/情绪/欲望”新目标可能过重且方向不对；④ 产品当前 exp19 step150 保持不动。旧 exp27 ckpt 仅作工程/负结果存档。
- 新设计（草案）仍建议保留 `readout→6×2048` 接口与 state save/load，以便 exp17/product 后续通过 `slow_impl` 切换；是否允许更轻的语气控制（prompt/行为头向量）待 root/用户拍板。

## 10. 下一步
<!-- NEXT -->
- **立即**：按用户角色纠偏，slow 改为“语气 / 底层欲望 / 情绪 / 长期关系”的慢变量；不再训 content。先写设计草案（已完成：`ROLE_REALIGNMENT_DRAFT.md`，仅草案、未实现/未训练）；等 root 新任务。
- **建议最小路线**（详见草案 §8）：D0 CPU 标签 rubric/弱标器 + 人工校准（128–200 轮）+ 内容泄漏探针基线；D1 慢状态动力学 pilot（≤640 维、τ 0.25–128、事件/affect 输入；next-turn 预测 + 连续性 + 事件响应，对比 persistence/current-text/fast/shuf/zero；内容泄漏反向检查）；D2 语气读出（先 teacher-forced tone probe 路线，复用 exp27 batch2/cap64/peak5.8GB 工程；生成小样用独立 judge+人工盲评；显式语气 prompt 作强基线；内容 guard 只作约束）；D3 长程/欲望-行为耦合/安全/多 seed。
- **需要 root/用户拍板**：目标底色（通用 vs 洄游/智心角色）；底层欲望轴清单；弱标 teacher 与人工校准资源；是否允许生成评估/人工盲评预算；是否允许合成长程；接口是否必须 6×2048 prefix；新 GPU 窗口。见草案 §9。
- **旧 exp27**：不再启动 content 训练/评估；旧 ckpt/日志/数据保留；若 root 需要，可把 `ROLE_REALIGNMENT_DRAFT.md` 移入 `docs/design/` 或另建 exp28。

## 11. 文件与复现
<!-- FILES -->
- 训练现场：`logs/train_slow_scale_seed20261218.log`（完整，止于 step 1425）、`logs/train_scale_stdout.log`；`results/train_slow_scale_seed20261218_steps.jsonl`（逐步 loss/token）、`results/train_slow_scale_seed20261218_dev.jsonl`（dev 曲线/τ）；`results/bench_scale.json`（B=2 + runtime latency）、`bench_scale_b3.json`、`bench_scale_b4.json`；`results/data_overlap_check.json`；`data/data_stats.json`、`data/DATA_CARD.md`。
- ckpt（清理后仅保留）：**`checkpoints/slow_scale_seed20261218.pt`**（content-best, step 1350，55MB，错误方向文物，未评估/未用于产品）。已删：`_last.pt`、`_step600.pt`、`_step1200.pt`、`_best_gap.pt`、`_fake_scale*.pt`。
- 数据（清理后）：`data/train_mix.jsonl` **已删**（36,013 行仅存于 `data_stats.json`/日志记录）；保留 dev/eval 小副本、`data/data_stats.json`、`data/DATA_CARD.md`。`src/prepare_data.py`（age≤7 + 重建）、`src/filter_train_pairs.py`（603 行 exact-pair 去泄漏）、`src/check_overlap.py`。
- 代码（保留，供新设计复用工程）：`src/slow_l3.py`、`src/train_slow_l3_scale.py`、`src/eval_slow_l3_scale.py`、`src/microbench_scale.py`、`src/summarize.py`、`src/make_manifest.py`、`src/test_slow_l3_state.py`、`src/test_compat.py`、`src/test_engine_compat.py`、`src/prepare_data.py`、`src/filter_train_pairs.py`、`src/check_overlap.py`、`src/analyze_eval.py`、`src/fast_msctx.py`、`src/fake_runtime.py`、`src/common.py`。
- 新方向：**[`ROLE_REALIGNMENT_DRAFT.md`](ROLE_REALIGNMENT_DRAFT.md)**（角色纠偏后 slow 设计草案；未实现/未训练）。
- 原始任务描述中的复现命令（`run_gpu.ps1`）已不再执行 content 训练；历史记录保留：bench B=2 命令、train 实际命令见 §5.1 与 `run_gpu.ps1`。
- 旧文档：`README.md`、`REPORT.md`（顶部停训声明）；`MANIFEST.json` 记录停训现场（状态 `aborted_role_correction_partial`）。
