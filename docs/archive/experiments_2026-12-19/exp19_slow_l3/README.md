# exp19 — 黑盒慢弦 L3 / 多时间尺度（SurgeMind）

> 2026-12-18；写入仅 `experiments/exp19_slow_l3/`；只读 product/exp9/exp13/exp15/exp17/docs；不改产品/APP/旧实验/旧数据；不训练/微调 Qwen 或 LoRA；运行时无在线反传。
> 数据：exp9 `exp_full` **unfiltered**（不做安全/内容过滤，仅结构清理/去重/防泄漏；test 只最终评估）。
> 详细实验报告：`REPORT.md`；接口契约：`INTERFACE.md`；数据卡：`data/DATA_CARD.md`。

## 0. 30 秒版

**exp19 做了什么**：给 SurgeMind 做出**第二条弦——独立的黑盒慢状态 L3**。它不靠快弦的 token 注意力/原文记忆，而是把每轮 user/assistant 消息的冻结 Qwen token embeddings 压进一个 **384 维、8 档可学连续 τ 的递归慢状态**；状态跨轮持久化（save/load/reset），每轮只前向更新、运行时不反传；读出为 `6×2048` soft-prefix，可直接加进快弦 prefix 或作为 exp17/产品的慢状态槽。

**它不是什么**：
- 不是 exp13 D 那种“对最近 ≤256 token 记忆的读出端衰减核”（那种每次从 token 记忆现算，没有独立跨轮状态）；exp19 的慢状态是**独立递归状态**，不存 token 副本。
- 不是外挂下一句预测器，不是只展示的指标；它的读出经冻结 Qwen 的 assistant NLL 端到端训练，直接改变生成条件。
- 不是“长记忆已解决”：容量只有 384 维 / 2.45M 参数，是机制验证级 pilot；扩参数/语料留到机制验证后（用户 20:05 口径）。

**规模**：Slow L3 **2,445,352** 参数（2.45M）；Fast-only 基线 659,512；Fast+Slow ≈ 3.10M。Qwen3.5-2B 官方 2.274B 冻结；外挂 ≪3B；不训练/不微调 Qwen、无 LoRA。
**运行时**：`SlowL3Runtime` 全部 `torch.no_grad()`，无参数更新；状态仅 384 float + 计数（~2KB），可落盘/恢复/续跑。

**当前状态（2026-12-18 21:10 更新，训练/评估后）**：
- ✅ 机制/模型/接口/数据/CPU proxy/接口自测（**trained ckpt 29/29 PASS**）/NLL 评估已完成。
- ✅ **Slow-only 训练版**：`checkpoints/slow_l3_seed20261218.pt`（trained=true, **step=150** 短训，dev 3.6589→**2.8341**；因 CPU 争用/8GB 峰值，原 600 步被压缩到 150 步；慢编码截为最近 16 消息×64 token）。τ_turns（learned）=[0.384, 0.778, 1.522, 3.085, 6.103, 12.172, 24.445, 48.720]（未塌缩，150 步下几乎未动）。
- ✅ **Fast 基线 = exp15 `checkpoints/msctx_natural_best.pt`**（step 2400，兼容加载）；**Fast+Slow = fusion-only** `checkpoints/fast_slow_l3_seed20261218.pt`（=`slow_l3_both_seed20261218.pt`；exp15 fast + 本次 slow 直接相加，**未联合训练**；Both/Fast-only 未另训）。
- ✅ NLL 评估完成（21:07:52；`results/eval_main_seed20261218.json`、`summary_main_seed20261218.md`）；**未跑**：生成小样、封存 `eval_natural_test`、多 seed、GPU 延迟（窗口/CPU 争用）。
- ⚠ **核心负结果**：Slow 明显优于 C（自然 3.852→2.984；synth 3.486→2.707；fact_long 3.557→2.423），但 **Slow≈SlowShuf**（全部 NS）、SlowZero 仅差 0.04–0.11、Fast+Slow fusion 比 exp15 Fast 差 → 150 步短训下慢状态内容尚未学到样本特异信息（增益主要来自 query 条件读出+非零状态泛化偏置）。Slow 略差于 exp15 Fast（自然 +0.022 显著但小；synth/fact 差距大）。
- ⚠ **人类遗忘曲线本轮未达成/未验证**：未加 R 门控；CPU 探针 age0–8 保留 0.958–0.960（基本不忘，保留过强，非人类形状）；`forgetting.py`/`FORGETTING.md` 仅事后诊断/对照，非机制层、未接入、不按 Ebbinghaus 拟合。下一轮按 ROUTE §3.5–3.7 涌现机制 + 更长训练/state-only 读出/干扰与复习再编码做。
- 元数据：`checkpoints/slow_l3_meta.json`；完整数字/CI/诊断见 `REPORT.md` 与 `results/interpretation_main_seed20261218.md`。

## 1. 怎么接（给 exp17 / root / 产品）

**契约全文与 ckpt 字段见 [`INTERFACE.md`](INTERFACE.md)**。最小示例：

```python
import sys; sys.path.insert(0, r"D:\SurgeMind\experiments\exp19_slow_l3\src")
from slow_l3 import SlowL3Runtime
rt_slow = SlowL3Runtime.from_checkpoint(
    r"D:\SurgeMind\experiments\exp19_slow_l3\checkpoints\slow_l3_seed20261218.pt",  # 训练版；现在可先用 slow_l3_untrained.pt 接线
    device="cuda")  # 或 "cpu"

st = rt_slow.new_state(dialogue_id="conv_1")       # 新会话/reset：h=0, 计数=0
# 每收到一条消息：传冻结 Qwen token embeddings [L,2048]（product rt._embed(ids) 的输出直接可用）
st = rt_slow.update_message(st, "user", E_user)
st = rt_slow.update_message(st, "assistant", E_asst)
# 回复前读出（query=当前用户消息 token embeddings）→ CPU float32 [6,2048]
slow_prefix = rt_slow.readout(st, E_query)
# 与产品 generate 对接（generate 只吃 prefix_ids + prefix_delta）：6 个 dummy id 作底座
import torch
dummy = [rt.tokenizer.eos_token_id] * 6
base = rt._embed(torch.tensor(dummy, dtype=torch.long, device=rt.device)).float()
delta = (slow_prefix.to(rt.device, torch.float32) - base).unsqueeze(0)          # [1,6,2048]
res = rt.generate(prompt_text, prefix_ids=dummy, prefix_delta=delta, max_new_tokens=...)
# Fast+Slow：prefix = fast_prefix + slow_prefix（都是 6×2048；快弦部分见 fast_msctx.py / ckpt["fast"]）
# 持久化/恢复/重置：
rt_slow.save_state(st, "state/conv_1.slow.pt"); st = rt_slow.load_state("state/conv_1.slow.pt"); st = rt_slow.reset(st)
vec = rt_slow.state_vec(st)   # numpy float32 [384] —— exp17 StringCore 慢状态槽
```

集成要点（详见 INTERFACE.md）：
- 每条消息更新一次，按时间顺序 user→assistant；**当前待回复 user 不进状态**（它是 prompt 文本 + readout 的 query）；回复生成后把本轮 user+assistant 补进状态。
- 旧会话/重启：`reset` 后按历史消息 `update_turn` 重放；实测 24 轮中途 save→load→续跑与不间断一致（maxdiff 0）。
- 慢状态输入是 **token embeddings**（内部做 token 注意力池化）；若只有 2048 维摘要，可用 `update_pooled`（效果略弱，建议 token embeddings）。训练/评估用 ≤128 token/消息（8GB 安全）；推理可任意 L。
- exp17 已 vendor `surge_string/vendor/slow_l3_exp19.py` 并接入 `SlowL3Runtime`：训练版 `slow_l3_seed20261218.pt` 落盘后（`trained: true`）即可直接加载；如要用联合版，可把 ckpt 指向 `fast_slow_l3_seed20261218.pt`（慢部分由 `SlowL3Runtime` 加载；快弦由 `ckpt["fast"]` + `fast_msctx.MSContextModel` 加载）。

## 2. 机制（慢 L3 是什么）

```
每条消息 m（role, 冻结 Qwen token embeddings E∈R^{L×2048}）:
  a_l = softmax(w_pool · tanh(W_pool e_l))         # 小注意力池化；初始≈均匀均值
  pooled = Σ_l a_l e_l ∈ R^2048
  x = tanh(W_in [pooled ; role_emb_r]) ∈ R^128
对通道 c=1..8（8 档时间尺度）:
  τ_c = exp(log_tau_c) ∈ [0.25, 512] 条消息（可学连续；初值 log-spaced 0.75,1.5,3,6,12,24,48,96）
  α_c = 1 − exp(−1/τ_c)
  g_c = σ(W_z,c x + U_z,c h_c + b_z,c)              # 写门
  cand_c = tanh(W_x,c x + U_h,c h_c + b_c)
  h_c ← (1 − α_c g_c) h_c + α_c g_c cand_c          # 慢更新
读出（当前用户 query token embeddings → q = mean pool）:
  z = GELU(W_up [flatten(h) ; W_q q]) ∈ R^128
  prefix = W_slots z ∈ R^{6×2048}                   # soft-prefix 残差
```

- **独立慢状态**：跨轮唯一载体是 384 维 `h`；不读注意力、不存 token 副本、不访问原文历史。
- **多档/连续 τ**：8 个通道各有一个可学连续时间常数（不是硬切快/慢两档）；状态更新是门控非线性递归（黑盒），不是手写 s/ψ。
- **读出**：低秩 query 条件 MLP → 6 个 2048 维 soft-prefix 槽；固定底座上用 `prefix_delta` 注入冻结 Qwen（不需要改 Qwen 权重）。
- **训练**：只训慢模块（+可选快弦），损失 = 冻结 Qwen 的 teacher-forced assistant token NLL（gold+`<|im_end|>\n`），梯度经 Qwen 输入嵌入回传；Qwen 全冻结。**推理只前向、无在线 BP**。
- **持久化**：`SlowL3State(h[1,8,48], n_messages, n_turns, dialogue_id, meta)`；save/load 往返精确；reset 归零。

参数构成（Slow-only 2,445,352）：token 池化 131k；消息编码 ~264k；8 通道递归 ~140k；query 投影 262k；读出 MLP+槽 ~1.65M；其余 bias/role ~2k。

## 3. 数据（`src/build_data.py` → `data/`）

- 自然：`exp9/data/exp_full/dialogues_{train,val,test}.jsonl`（**unfiltered**）；**只做结构清理**（非空、user/assistant 成对、历史 ≤16 轮、慢编码消息 ≤192 tokens（训练/评估再截 128）、fast 记忆 ≤256 tokens、query ≤256 tokens），**不按 risk_flags/topic/文本过滤**。
- 训练自然 9,000 段对话（`n_pairs≥4`，取最后一轮为 target；历史中位 5 轮 / 333 tokens）；混入 exp13 合成事实 1,600 条（15.1%，优先 fact_age≥2）。
- dev（选 ckpt）：64 自然 + 64 合成；eval：`eval_natural_val` 160（按 n_pairs 分层）、`eval_natural_long` 88（long_dep：n_pairs≥6 且 gold 与 ≥3 轮前旧轮共享内容 2-gram）、`eval_synth32`（exp13 eval_context_needs 32 条）、`eval_fact_long` 64（fact_age≥2）。`eval_natural_test` 128 条**封存**（仅最终一次）。
- 关键观察：自然 train 历史 tokens 中位 333、eval 中位 351；fast 256 token 窗口在 **76.6% 训练行 / 84.4% eval 行**会截断旧历史——慢状态有结构性的“旧信息”机会；合成事实 32/64 条的 fast 窗口都能覆盖，慢状态必须靠压缩状态保留。
- 数据卡/聚合统计（risk_flags 比例、n_pairs/topic 分布、tokens）见 `data/DATA_CARD.md` 与 `data/manifest.json`；本报告不贴敏感原文。

## 4. 实验设计（关键对照）

| 条件 | 给原文历史 | 状态/记忆 | 说明 |
|---|---|---|---|
| **C** | 无 | 无 | 仅当前消息（冻结 Qwen 下界） |
| **A** | 完整历史 ≤16 轮 | 无 prefix | 上限参照（不是慢弦，给原文） |
| **Fast** | 无 | 最近 ≤256 token 记忆的 6 档注意力+EMA 读出（exp13 MS-Ctx 架构，659k，同数据从零训） | 快弦基线 |
| **Slow** | 无 | 独立 384 维慢状态（本实验主模型） | 慢弦 only |
| **FastSlow** | 无 | 快弦 prefix + 慢弦 prefix 相加（联合训练） | 融合 |
| **SlowShuf / FastShuf** | 无 | 换成另一条样本的状态/记忆（循环错位） | 状态内容对照 |
| **SlowZero** | 无 | 零状态 + own query | 隔离 query 条件/静态偏置 |
| **BothSlowShuf** | 无 | 联合模型里快弦 own + 慢状态换别人的 | 联合模型中慢状态贡献 |

指标：自然 held-out **reply-token NLL/PPL**（主）、all-token NLL、fact-span NLL；长程子集（long_dep、n_pairs≥6）；合成事实 greedy recall（alias/strict）；自然低风险子集生成（人工可读 + 自动重叠统计）；配对 bootstrap 95% CI（按行 2,000 次、token 加权）；多 seed 视 GPU 窗口（主 seed 20261218；未跑会如实标注）。

## 5. 已有结果（CPU 阶段；GPU 结果跑完后更新到 `REPORT.md`）

### 5.1 接口/持久化/延迟（CPU；`results/state_interface_test.json`）
**29/29 PASS**（untrained ckpt）：加载、参数 2,445,352、状态 384、prefix (6,2048)、`update_turn==user+assistant`、确定性、pad mask 不变性、bf16 输入、save/load 精确一致、load 后继续 4 轮一致、**24 轮长对话中途 save→load→续跑一致（maxdiff 0，n_messages=48）**、reset、新进程重新加载、无参数更新、无 grad、错误 schema 拒绝。
CPU 延迟（20-token 消息，单进程）：update_message **0.33–0.42 ms/条**、update_turn ~0.62–0.76 ms、readout ~0.19–0.24 ms、save_state ~0.7 ms、load_state ~0.5–1.0 ms。GPU 延迟/显存见 `results/gpu_latency.json`（卡空后补测）。

### 5.2 CPU proxy：慢状态能否保留旧事实（无 Qwen 权重；`results/cpu_proxy_slow_long.md`）
协议：合成事实对话；训练 12,000 条（fact turn + 随机 0/1/2/3/4/6/8 轮 filler）；验证 600 条 × age {0,1,2,4,6,8}；hash token embedding (128-d) → SlowL3Model（8×48 状态）→ 分类头预测 fact 标签（4 类头；chance≈0.024）。

| 条件 | age0 | age1 | age2 | age4 | age6 | age8 |
|---|---|---|---|---|---|---|
| slow_l3（8 档可学 τ） | 0.958 | 0.963 | 0.963 | 0.965 | 0.958 | 0.960 |
| multi_fixed（8 档 τ 冻结） | 0.962 | 0.958 | 0.958 | 0.960 | 0.962 | 0.962 |
| single_tau（8 通道 τ=8 消息冻结） | 0.963 | 0.953 | 0.955 | 0.957 | 0.957 | 0.952 |
| last_turn（只喂最后一轮） | 0.958 | 0.018 | 0.013 | 0.028 | 0.023 | 0.027 |
| shuffled（换另一条状态） | 0.027 | 0.025 | 0.027 | 0.028 | 0.027 | 0.028 |
| chance | 0.024 | 0.024 | 0.024 | 0.024 | 0.024 | 0.024 |

**读法**：慢状态能把事实保留到 8 轮后（95–96%），不是 first/last-turn 可替代（last_turn 在 age≥1 即掉到 chance）；shuffled 接近 chance → 信息在状态内容里。**诚实提醒**：该 ≤8 轮探针里 multi_fixed/single_tau 也有 95–96%，说明它**不能证明多档 τ 的必要性**（单 τ=8 消息在 16 条消息后仍有约 e^-2 残留，分类头可解码）；多档 τ 的价值必须看真实 Qwen 的长程 NLL/生成召回（见 REPORT）。这是保留探针，不是 Qwen 生成效果。

### 5.3 GPU 主结果（reply-token NLL ↓；n=160 自然 val / 88 long_dep / 32 synth32 / 64 fact_long）
| 条件 | 自然 val | long_dep | synth32 | fact_long |
|---|---|---|---|---|
| C | 3.8516 | — | 3.4857 | 3.5568 |
| Fast（exp15, 2400 步） | **2.9617** | **3.0453** | **2.1319** | **0.6188** |
| Slow（exp19, 150 步） | 2.9839 | 3.0644 | 2.7065 | 2.4227 |
| SlowShuf（错慢状态） | 2.9836 | 3.0646 | 2.7104 | 2.4195 |
| SlowZero（零状态+own query） | 3.0224 | 3.1088 | 2.7786 | 2.5340 |
| FastSlow（fusion-only） | 3.0315 | 3.1145 | 2.8291 | 2.5057 |
| BothSlowShuf | 3.0319 | 3.1150 | 2.8294 | 2.5079 |
| A（完整原文历史） | 3.4787 | 3.5389 | 1.2534 | 1.1836 |

关键 CI：Slow−Fast 自然 +0.0222 [+0.0033,+0.0418]、synth +0.5746 [+0.343,+0.815]、fact_long +1.8039 [+1.649,+1.975]；**Slow−SlowShuf 自然 +0.0003 [−0.0012,+0.0015] NS / synth −0.0038 NS / fact_long +0.0032 NS**；Slow−SlowZero 自然 −0.0385 [−0.0469,−0.0307] / synth −0.0720 / fact_long −0.1113；FastSlow−Fast 自然 +0.0698 [+0.0490,+0.0919] / synth +0.6972 / fact_long +1.8869；FastSlow−BothSlowShuf 全部 NS；A−Slow 自然 +0.4948（A 更差）、synth −1.4531（A 更好）、fact_long −1.2391（A 好于 Slow 但差于 Fast 0.6188）。
完整表（含 all-token/fact-span NLL、n_pairs≥6/≥7 子集、bootstrap 全表、诊断）见 `REPORT.md`；一句话读法：**Slow 大幅优于 C，但增益不是样本特异慢状态带来的（Slow≈SlowShuf；SlowZero 只差一点）；Slow 不如 exp15 Fast；fusion 不叠加；A 在自然/fact_long 上不是干净上限；人类曲线未达成。**

## 6. 失败 / 限制 / 下一步

- **机制完整优先、规模小**：2.45M 慢状态 + 384 维瓶颈；自然对话历史中位 333 tokens、long_dep 88 条、synth32 32 条，统计功效有限；单 seed 主结果。
- **若 Slow 无增量/负**：如实报告并诊断——(a) τ 初值偏慢/早期写入弱（慢通道 τ=96 消息在两轮内几乎不写）；(b) 读出 query 条件可能让 Shuffled 也有收益（用 SlowZero/SlowShuf 拆分）；(c) 自然对话本身长程依赖密度低（long_dep 仅 88/160）；(d) 训练步数少/数据分布（自然 85% + 合成 15%）；(e) 慢状态输入是 token embedding 的注意力池化，可能丢信息。下一步：扩参数/语料（已获用户放行：机制完整后可扩充）、K=8×128/12 档、慢输入改 Qwen 末层摘要、课程学习、辅助重构损失、与 exp15 快读出联合。
- **不改产品**：root 负责接产品/APP；本目录只提供 ckpt + 运行时 + 集成说明。
- 最终封存 test 仅在配置冻结后跑一次；若 GPU 窗口不足未跑会明确写“未跑”。

## 7. 目录与复现

```
experiments/exp19_slow_l3/
├─ README.md / REPORT.md / INTERFACE.md / PLAN.md
├─ src/
│  ├─ slow_l3.py             # ★ 慢 L3 模型 + SlowL3Runtime + 状态持久化（自包含，仅 torch）
│  ├─ fast_msctx.py          # Fast 基线（exp13 MS-Ctx 原样复制）
│  ├─ common.py              # prompt/target/collate/frozen-Qwen NLL
│  ├─ build_data.py          # exp_full unfiltered + 合成事实数据构建
│  ├─ train_slow_l3.py       # --mode slow|fast|both
│  ├─ eval_slow_l3.py        # NLL/长程/合成/生成/对照/bootstrap
│  ├─ cpu_proxy_slow.py      # CPU 保留探针（无 Qwen）
│  ├─ test_slow_l3_state.py  # 29 项接口/持久化/续跑/延迟自测
│  ├─ summarize.py / make_report.py / bench_gpu_latency.py / fake_runtime.py
├─ data/                     # 训练/评估 jsonl + manifest + DATA_CARD
├─ checkpoints/              # slow_l3_untrained.pt（占位）、slow_l3_seed20261218.pt、fast_slow_l3_seed20261218.pt、fast_msctx_seed20261218.pt、slow_l3_meta.json
├─ results/                  # eval_*.json、summary_*.md/csv、eval_gen_*.md、cpu_proxy_slow_long.*、state_interface_test.json、train_*_summary.json
├─ logs/                     # 训练/评估/数据构建日志
└─ run_gpu.ps1               # GPU 窗口串行执行脚本（train → eval → gen → summarize）
```

复现：
```powershell
cd D:\SurgeMind\experiments\exp19_slow_l3
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 src\build_data.py
.\run_gpu.ps1 -SlowSteps 650 -FastSteps 450 -BothSteps 750 -Tag main_seed20261218
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 src\make_report.py --tag main_seed20261218
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 src\test_slow_l3_state.py --ckpt checkpoints\slow_l3_seed20261218.pt
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 src\bench_gpu_latency.py --ckpt checkpoints\slow_l3_seed20261218.pt --device cuda
```
（CPU proxy：`python src\cpu_proxy_slow.py --steps 1500 --batch 48 --n-train 12000 --lr 2.5e-3 --threads 3 --tag cpu_proxy_slow_long`；注意 GPU 训练期间不要跑重 CPU 作业，避免拖慢 exp15。）
