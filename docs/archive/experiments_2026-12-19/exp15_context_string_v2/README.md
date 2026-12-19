# exp15 弦即上下文 v2：真实多轮对话上的 MS-Ctx（自然版 D）— 最终版

> **状态：2026-12-18 20:44 完成；GPU 已释放（20:43:48 selfcheck 结束，随后 exp17 上卡）。** 写入仅 `experiments/exp15_context_string_v2/`；只读 product/exp9/exp13；未改产品/旧实验/旧数据；未删文件；**未训练/微调 Qwen、未 LoRA、运行时无在线反传**；exp9/exp_full `test` **封存未读**。
>
> **一句话**：自然多轮训练把 MS-Ctx 的 0.66M 读出做成了**可加载、可在线更新、能大幅降低自然对话 NLL 的软前缀适配器**（自然 96：D 3.084 vs C 3.882 / A 3.560；D−C −0.881 [−0.954,−0.810]），**但 D_shuf 3.173 也远好于 C/A（D−D_shuf 仅 −0.102；约 88% 增益用错状态也能拿到）**，自然承接 probes **D 2/35（=D_shuf，远低于 A 26/35）**，合成事实 recall 从 exp13 的 0.719 跌到 **0.156**。→ **自然 NLL/风格迁移成立；自然上文事实承接未成立；不能称“弦即上下文已实现”，不能替代原文历史 A；当前交付为“自然版 ckpt + 推理接口 + 实验模式候选”。**

## 核心数字（同一冻结 Qwen3.5-2B；同一短中性 harness prompt；greedy）

| 条件 | 自然 96 NLL(reply)↓ | probes 35 recall↑ | 合成 32 recall↑ | 合成 32 NLL↓ | legacy8 NLL↓ |
|---|---:|---:|---:|---:|---:|
| **D（自然版 MS-Ctx，0.66M）** | **3.0844** | **0.057 (2/35)** | **0.156 (5/32)** | **2.1306** | **2.4462** |
| C（无历史无场） | 3.8820 | 0.000 | 0.000 | 3.4826 | 3.2123 |
| D_shuf（错状态，own query） | 3.1731 | 0.057 (2/35) | 0.000 | 2.8306 | 2.4558 |
| A（原文历史，上限） | 3.5604 | **0.743 (26/35)** | **0.875 (28/32)** | **1.2550** | 2.8010 |
| B128（场 128 top-8） | 3.8547 | —（未生成） | —（未生成；exp13 同协议 1/32） | 3.5069 | 3.2536 |
| B512（稀疏 512 top-8） | 3.8536 | —（未生成） | —（未生成；exp13 同协议 0/32） | 3.5144 | 3.2208 |

**关键对照（配对 bootstrap 95% CI；NLL 差 a−b，负=a 更好）**
- 自然 NLL：**D−C −0.8811 [−0.9541, −0.8101]**；D−A −0.5318 [−0.6165, −0.4483]；**D−D_shuf −0.1021 [−0.1548, −0.0559]**（62/96 D 更好、34/96 更差）；**C−D_shuf +0.7790 [0.6899, 0.8717]**、A−D_shuf +0.4297 [0.3256, 0.5274]；A−C −0.3493 [−0.4088, −0.2908]；D−B128/B512 −0.845/−0.843；C−B128/B512 +0.036/+0.038（B 仅微好于 C）。
- 自然 probes：D−C +0.057 [0.000, 0.143]；**D−D_shuf 0.000 [−0.086, 0.086]**；D−A −0.686 [−0.829, −0.514]；A−C +0.743 [0.600, 0.886]。
- 合成 32：D−C recall +0.156 [0.031, 0.281]；D−D_shuf recall +0.156 [0.031, 0.281]；D−A −0.719 [−0.875, −0.562]；NLL D−C −1.367 [−1.673, −1.079]；D−D_shuf −0.693 [−0.944, −0.417]；D−A +0.970 [0.644, 1.388]（A 更好）。
- 分层（自然 NLL）：soulchat 80：D 2.954 / D_shuf 3.013 / A 3.571；aux 16：D 3.486 / D_shuf 3.804 / A 3.593；20+ msgs（10）：D 3.557 / D_shuf 3.861 / A 3.729；>512 tokens（11）：D 3.534 / D_shuf 3.873 / A 3.683。→ D 相对 D_shuf 的“状态内容”差主要在长历史/aux（−0.30~−0.34），短 soulchat 仅 −0.06；但 probes 未验证事实级承接（仅弱信号，不可夸大）。
- 注意力：D 对 probes 事实 token `fact_mass_max` **0.058**（≈初始化；top1 0.109）vs 合成 32 **0.439**（top1 0.614）；dev 合成 0.698/0.911。→ 自然训练没教出自然事实检索；只保留合成模板检索。
- 合成 32 与 exp13 D 对照：exp13 D recall **0.719**、NLL 1.859、fact 1.128；exp15 D **0.156**、2.131、2.762 → **自然混合造成明显遗忘/干扰**（仍 > D_shuf/C 的 0/32，有弱内容因果性）。
- 生成停止：自然版 D 在 probes 上 31/35 达 32-token 上限并续写“user…assistant…”模板（C 21/35、A 21/35；exp13 合成 D 32/32 正常 eos）。**接入前必须加 stop/短 max_new**。自然 96 的 64-token 生成与 B 的 probes/synth 生成**未跑**（时间；见 REPORT §5.7）。

## 数据（exp_full unfiltered；无安全过滤；test 封存）

- train：`exp_full/pairs_train`（1,518,173 eligible；risk 任一 17.11%）蓄水池抽 **24,000** 自然行（22,108 对话；soulchat 19,219 / aux 4,781；risk 任一 **4,088=17.03%**：self_harm 2,581/violence 1,283/sexual 692/sensitive_sexual 44/pii 2）；**+4,000** exp13 合成事实（14.3% 混合）→ 27,994 行（结构 prompt 上限丢 6 行；target cap 160 影响 12 行；训练 history 截 12 turns、记忆 ≤256 tokens）。设计数据-参数 0.0425 行/参数；**实际喂入 4,800 行（0.0073 行/参数，0.17 epoch；自然~4,114/合成~686）**。
- dev 128（64 自然+64 合成）只选 ckpt；自然 held-out **96**（80 soulchat+16 aux；risk 14/96）；probes **35**（17 显式事实：age12/name1/city1/activity1/food1/relative1 + 18 topic；冻结于 D 前、无 A 过滤；A 上限 26/35）；合成 32（exp13 原题）；legacy8；**test 未读**。
- 防泄漏：train/eval id 交集 0、对话交集 0；current user/target 不入记忆；4/24,000 训练行 gold 与更早 assistant 文本重复（自然重复话术，非当前轮泄露；eval 0/96）。
- 风险：报告仅聚合、不贴原文；probes 仅从 risk_flags=[] 对话构建（评测题筛选，非训练过滤）；数据/ckpt 只本地研究、不公开。

## 训练（`src/train_ms_context.py`、`logs/train_msctx_natural_best.log`）

- 成功 run：20:19:02–20:33:44（train_seconds 880.8s；20:10 batch4 与 20:13 batch3 两次因 8GB 显存抖动/与 exp17 smoke 冲突中止，日志保留 run1/run2，不用于报告）。最终：batch 2、eval-batch 2、**2400 step**、lr 1.5e-3 cosine+50 warmup、aux 0.15（仅合成行）、max_mem 256、max_target 160、max_prompt 180、seed 20261218；按自然 dev NLL 选 best；峰值显存 6.31GB；0.36–0.42s/step（独占后）。
- dev：自然 3.6766→2.9612；合成 2.5996→0.4862；fact-span 6.457→0.935；τ [0.666, 1.287, 2.423, 4.698, 9.284, 17.587]（初值 0.5/1/2/4/8/16；最慢 ≈17.6 轮）；步数到 2400 自然 dev 仍微降（非早停）。
- 单 seed；多 seed、无 aux/τ 档数/max_mem/GRU/自然-only 等**消融均未跑**（明确未跑项，见 REPORT §6）。

## 交付（产品可加载）

| 交付 | 路径 |
|---|---|
| 自然版 best ckpt | `checkpoints/msctx_natural_best.pt` = `release/msctx_v2_natural.pt`（同哈希 `950F542B…`；2.6MB；step 2400；格式同 exp13：`config`(max_mem 256)+`state_dict`） |
| last ckpt | `checkpoints/msctx_natural_best_last.pt` = `release/msctx_v2_natural_last.pt` |
| 自包含推理接口 | `release/msctx_v2_runtime.py` + `release/ms_context.py`（`MSCtxV2Runtime`：`from_product_runtime` / `set_history` / `observe` 在线更新 / `plan_prefix` / `product_prefix_args` / `state/save/load` / `generate_reply` / `reply`） |
| 接入说明 | `release/README_INTEGRATION.md` |
| 自检 | `release/selfcheck_runtime.py`（stub PASS；`--with-qwen` PASS：prefix 与离线 eval 对齐 max|err|=1.49e-8、真实 `rt.generate(prefix_ids,prefix_delta)` 生成、`observe` 更新；`logs/selfcheck_release.log`） |
| 报告 | `REPORT.md`（完整中文：问题/数据/架构/训练/评估/CI/分层/失败/限制/下一步） |
| 汇总 | `results/summary.md`、`summary.json`、`eval_main.json`、`eval_nll.json`、`eval_gen_core.json`、`eval_probeA.json`、`probe_freeze.json`、`examples_probes_synth.md` |
| 代码 | `src/`：`build_data.py`、`finalize_probes.py`、`ms_context.py`、`msctx_data.py`、`train_ms_context.py`、`eval_qwen.py`、`precompute_field_prefix.py`、`merge_eval.py`、`summarize_eval.py`、`make_examples.py` |
| 日志 | `logs/`：训练/评估/字段前缀/自检/失败记录 + `gpu_released.txt` |

**接入要点**：`ctx = MSCtxV2Runtime.from_product_runtime(rt, "release/msctx_v2_natural.pt")`；每轮 `set_history` 或 `observe` 后 `prefix = ctx.plan_prefix(current)` → `ids, delta = ctx.product_prefix_args(prefix)` → `build_prompt([], current, sys, tokenizer=rt, ..., prefix_len=6)` → `rt.generate(prompt.text, prefix_ids=ids, prefix_delta=delta, ...)` → `ctx.observe(current, reply)`；详见 `release/README_INTEGRATION.md`。**exp15 未改产品文件；root 可整目录复制/import 接入实验模式。**

## 结论 & 建议

- **能说**：自然多轮 MS-Ctx 可训练/可加载/可在线更新；自然 held-out NLL 显著低于 C/B/A（但 D_shuf 同样低 → 内容特异仅 ~0.10 nats）；合成事实保留弱检索（5/32 vs D_shuf 0/32）；legacy8 修掉 exp13 OOD 伤害；B128/B512 仍≈C。
- **不能说/不能做**：不能称“弦即上下文已实现”；不能替代原文历史 A（probes 0.057 vs 0.743；合成 0.156 vs 0.875）；不能宣称自然内容层迁移或防遗忘达成（合成 0.719→0.156）；**不建议默认开启 D**——仅作实验模式/降级候选，先解决生成停止、错状态与自然事实检索。
- **下一步**：自然事实检索目标（自然行 self-supervised fact/entity aux 或 probe-style 训练）；停止行为修复；实际喂入提到 1–2 epoch + 自然-only vs synth 比例消融 + 3 seeds；长历史/GRU-L3；product 长 prompt/真实 APP A/B；安全处理（产品阶段）。

## 复现

见 `REPORT.md` §9（`build_data.py` → `eval probeA` → `finalize_probes.py` → `precompute_field_prefix.py` → `train_ms_context.py` → `eval_qwen.py --tag nll` → `eval_qwen.py --tag gen_core` → `merge_eval.py` → `summarize_eval.py` → `make_examples.py` → `release/selfcheck_runtime.py --with-qwen`）。
