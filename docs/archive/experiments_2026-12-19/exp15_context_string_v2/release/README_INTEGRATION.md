# exp15 自然版 MS-Ctx v2：产品可加载 ckpt + 自包含推理接口

> 交付目录：`D:\SurgeMind\experiments\exp15_context_string_v2\release\`
> 写入范围仅 exp15 自己目录；**exp15 没有改任何产品文件**。root 可把本目录直接复制/import 到 `product/surge_chat_v0` 的“弦上下文”实验模式并接 APP。
> 数据：`exp9/data/exp_full` unfiltered（无安全/内容过滤；只结构清理+去重+防泄漏）；**只本地研究、不公开/不再分发**；产品阶段需按既定口径另做安全处理。exp9 test 未读/封存。

## 1. 交付文件

| 文件 | 说明 |
|---|---|
| `msctx_v2_natural.pt` | **自然版 D ckpt**（= `checkpoints/msctx_natural_best.pt` 的副本；2.6MB；**不含 Qwen 权重**；只含 0.66M 读出参数 + config） |
| `msctx_v2_runtime.py` | **自包含推理接口**（`MSCtxV2Runtime`：状态更新 / soft-prefix 读出 / `prefix_ids`+`prefix_delta` 接入 / 状态持久化 / 诊断信息） |
| `ms_context.py` | 模型结构定义（与 exp13/exp15 `src/ms_context.py` 完全一致；`MSContextConfig`/`MSContextModel`/`load_model`） |
| `selfcheck_runtime.py` | 自检：stub 结构检查 + `--with-qwen` 真实 product runtime smoke |
| `README_INTEGRATION.md` | 本文档 |

同目录外的完整实验记录：`../checkpoints/`（best + last）、`../src/`、`../results/`、`../logs/`、`../REPORT.md`、`../README.md`。

## 2. ckpt 格式与配置

```python
ck = torch.load("msctx_v2_natural.pt", map_location="cpu", weights_only=False)
# keys: config, state_dict, step, val_nll, val_natural_nll, val_synth_nll, val_fact_nll, tau, args,
#       trained=True, trained_params=659512, model_type="msctx_v2_natural", note
ck["config"]  # MSContextConfig.as_dict()
# {'hidden_size': 2048, 'd_attn': 32, 'n_scales': 6, 'tau_init': (0.5,1.0,2.0,4.0,8.0,16.0),
#  'summary_dim': 32, 'use_summary': True, 'use_attn': True, 'max_mem_tokens': 256}
```

- 与 exp13 `msctx_d.pt` **完全同格式、同 state_dict 键名、同 forward 签名**（exp17 的 fast 路径可原样加载；`max_mem_tokens` 从 `ck["config"]` 读）。
- 可训练参数：**659,512**（`W_Q` 6×32×2048 + `W_K` 32×2048 + `W_in` + `W_qs` + `W_cat` + `W_out` + `log_tau` 6 + `role_bias` 12 + `logit_scale` 6）。
- 总参数：冻结 Qwen 文本解码器 1,881,825,088 + 659,512 = **1,882,484,600 ≈ 1.882B < 3B**（ckpt 不含 Qwen）。
- 训练后的 6 档连续 τ 见 `checkpoints/msctx_natural_best.pt` 的 `tau` / `runtime.info()["tau"]`（初值 0.5/1/2/4/8/16 轮；实际值见 REPORT）。
- torch：2.14.1+cu130 保存；`weights_only=False` 可加载（与 exp13 一致）。readout 全 **float32**；Qwen embedding 为 bf16，进 readout 前 `.float()`；prefix 进 `rt.generate` 时由 product 转回 bf16。无其他依赖（仅 torch + `ms_context.py`；tokenizer/embedding 由 product runtime 提供）。
- `max_mem_tokens=256` 只影响 state 截断（最近 256 个历史 token），不影响权重形状。

## 3. 它做什么（与训练/评估一致）

- 输入：**仅此前对话轮**（`user` + `assistant` 文本）作为记忆；当前 user 消息只作为读出 query（均值池化冻结 Qwen embedding），**不进入记忆**；**历史原文不进 Qwen**。
- 状态：token 级冻结 Qwen embedding 记忆（≤256 tokens；每个 token 带 `age`=距当前轮数 与 `is_user`）+ 6 档连续 EMA 摘要；每轮在线更新 = 旧 token `age+1`、新轮 user/assistant token `age=0` 追加、保留最近 256 token。**固定公式、无梯度、无在线反传、无参数更新**。
- 读出：6 档可学连续 τ 的 recency 核 + 注意力软读出 + 连续 EMA 摘要 delta → **`[6, 2048]` 连续 soft-prefix**（不是 top-k token ID 选择）。仅前向。
- 产品接入：`build_prompt(history=[], current_user, system_prompt, ..., prefix_len=6)` + `rt.generate(prompt_text, prefix_ids=dummy_eos_ids, prefix_delta=delta)`；`prefix_delta` 满足 `emb(dummy) + delta == prefix`，与 exp13/exp15 评估脚本用的是**同一条路径**。
- 空记忆（首轮/无历史）：`plan_prefix` 返回全 0 prefix（等价于 C，不凭空注入内容）。

## 4. 最小接入代码（product `surge_chat_v0`）

```python
import sys
sys.path.insert(0, r"D:\SurgeMind\experiments\exp15_context_string_v2\release")
from msctx_v2_runtime import MSCtxV2Runtime
from surge_chat.context import build_prompt

# 1) product runtime 已加载后（只读使用 rt.tokenizer / rt._embed / rt.device）
ctx = MSCtxV2Runtime.from_product_runtime(
    rt, r"D:\SurgeMind\experiments\exp15_context_string_v2\release\msctx_v2_natural.pt")

# 2) 会话开始 / 恢复：二选一
ctx.reset()
# ctx.set_history(prior_turns)            # prior_turns = [{"user": ..., "assistant": ...}, ...]
# ctx.load_state_file("session_msctx_state.json")   # 或恢复上次保存的在线状态

# 3) 每轮回复前：当前 user 消息 + 既有状态 -> prefix -> (dummy_ids, delta)
current = "……当前用户消息……"
prefix = ctx.plan_prefix(current)           # torch.float32 [6, 2048] on ctx.device
prefix_ids, prefix_delta = ctx.product_prefix_args(prefix)   # list[int] len 6, tensor [1,6,2048]

# 4) 用 product 的 prompt builder，但 history=[] 且 prefix_len=6（6 个 soft slots 计入预算）
pb = build_prompt([], current, system_prompt, tokenizer=rt,
                  max_context_tokens=8192, reserve_output_tokens=256,
                  max_history_turns=40, prefix_len=ctx.n_scales)

# 5) 生成（必须 no_grad；rt.generate 内部也会检查）
with torch.no_grad():
    res = rt.generate(pb.text, prefix_ids=prefix_ids, prefix_delta=prefix_delta,
                      max_new_tokens=64, seed=None)

# 6) 完成后把这一轮写回在线状态（下一轮自动用上；无 BP）
ctx.observe(current, res.text)

# 7) 可选：会话结束/定时保存状态，供重启恢复
ctx.save_state("session_msctx_state.json")
```

一步版（等价，自动 `observe` 并把 `torch.no_grad()` 包好）：

```python
res = ctx.reply(rt, pb.text, current, max_new_tokens=64, seed=None, update=True)
```

> ⚠️ 用 `ctx.reply` / `ctx.generate_reply` 时，**不要再手动调用一次 `observe`**（`reply` 已更新；`generate_reply` 不更新）。
> 也可以不走 `MSCtxV2Runtime`，直接用 `ms_context.MSContextModel`：`mem_emb` float32 `[B,M,2048]`、`mem_age` float32 `[B,M]`、`mem_is_user` float32 `[B,M]`、`mem_mask` bool `[B,M]`、`q_emb` float32 `[B,2048]` → `prefix = model(...)` `[B,6,2048]`；exp17 的 fast 路径即按此实现。

### 与 product 现有 `A`（原文历史）模式并存的建议

- 实验模式可把 `A`（`build_prompt(history=..., prefix_len=0)`，现有 v0 行为）作为默认/回退；`D` 仅在开关打开时替换 prompt 的历史部分（`history=[]` + 6 槽 prefix）。不要同时把原文历史与 D prefix 混用（D 训练时未见历史原文，混用分布不一致）。
- 会话隔离：每个会话一个 `ctx`（或 `state()` 存取）；切会话/清空历史时 `reset()`，否则会把旧会话事实当上下文注入（`D_shuf` 已显示错状态会被自信放大）。
- 现有历史存档可直接 `ctx.set_history(last_turns)` 预热（只保留最近 256 token；传入全部 turns 也安全，只截断到最近窗口）。每条 turn 需含非空 `user`/`assistant`（与 `build_prompt` 对 history 的要求一致）。
- **状态容量**：256 token 约 150–200 汉字；更早历史会丢。当前实现是“有界 token embedding 记忆 + 6 档 EMA 摘要”，不是定长递归状态/独立 L3 GRU。
- **system prompt 口径**：exp15 训练/评估用短中性 harness system prompt（约 50 字，见 REPORT）；产品默认 2k 长 system prompt 下 D 未验证。建议接入时先以同一短中性 prompt 做 A/B 对照，或把 product prompt 当实验变量另测，不要直接把 exp15 的数字当产品长 prompt 下的效果。
- **`prefix_gain`**：product `rt.generate` 支持 `prefix_gain`；exp15 评估用默认 `1.0`，未调。若产品想弱化 prefix，可调小，但需自行 A/B。
- **何时不该用**：无历史（首轮）→ `plan_prefix` 全 0；历史与当前会话不匹配/被截断/Memory 为空 → 退化为 C。建议保留 A 或 C 回退开关。

## 5. 自检

```powershell
cd D:\SurgeMind\experiments\exp15_context_string_v2\release
$env:PYTHONDONTWRITEBYTECODE='1'
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 selfcheck_runtime.py            # CPU stub：状态/形状/delta 还原/截断
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 selfcheck_runtime.py --with-qwen  # 真实 Qwen + product generate smoke
```

`selfcheck_runtime.py --with-qwen` 会：
1. 用 `from_product_runtime(rt)` 加载本 ckpt，对 exp13 合成样本 `ev_name_01` 计算 prefix，并和离线的 `msctx_data.prepare_rows` 结果逐元素对比（要求 max|diff|<1e-4）；
2. 校验“换历史 → prefix 变化”；
3. 用 `build_prompt(history=[], prefix_len=6)` + `rt.generate(prefix_ids, prefix_delta)` 真实生成一次；
4. `observe` 后验证状态轮数/记忆 token 数增长、下一轮 prefix 有限。

## 6. 实验结论 & 使用建议（详见 ../REPORT.md / ../results/summary.md）

- 训练数据：`exp_full` unfiltered 自然多轮 **24,000** 行（train；无安全过滤；含 risk flags 17.0%）+ exp13 合成事实 **4,000** 行（14.3% 混合）；dev 128（64 自然 + 64 合成）；自然 held-out **96**（exp_full val，80 soulchat + 16 aux，风险旗标 14/96，仅聚合上报）；自然承接 probes **35**（exp_full val 其余对话，预先冻结）；合成 32 复测；legacy8 与 exp13 对照。**exp9 test 未读**。
- 训练：0.66M 读出、Qwen 冻结；batch 2、2400 step = 4,800 行（0.17 epoch）；单 seed；best=step 2400（dev 自然 NLL 3.6766→2.9612；合成 2.5996→0.4862；τ=[0.666,1.287,2.423,4.698,9.284,17.587]）。实际数据-参数：设计 0.0425 行/参数，实际喂入 0.0073 行/参数。
- **核心评测（同一冻结 Qwen；自然 held-out 96 NLL / probes 35 recall / 合成 32 recall）**：

| 条件 | 自然 NLL↓ | probes recall↑ | 合成 recall↑ | 合成 NLL↓ | legacy8 NLL↓ |
|---|---:|---:|---:|---:|---:|
| **D（本 ckpt）** | **3.0844** | **0.057 (2/35)** | **0.156 (5/32)** | **2.1306** | **2.4462** |
| C（无历史无场） | 3.8820 | 0.000 (0/35) | 0.000 | 3.4826 | 3.2123 |
| D_shuf（错状态） | 3.1731 | 0.057 (2/35) | 0.000 | 2.8306 | 2.4558 |
| A（原文历史，上限） | 3.5604 | **0.743 (26/35)** | **0.875 (28/32)** | **1.2550** | 2.8010 |
| B128 / B512（手写场） | 3.8547 / 3.8536 | —（未生成） | —（未生成；exp13 同协议 1/32、0/32） | 3.5069 / 3.5144 | 3.2536 / 3.2208 |

  - 自然 NLL：D−C **−0.881** [−0.954, −0.810]；D−A −0.532 [−0.617, −0.448]；**D−D_shuf 仅 −0.102 [−0.155, −0.056]**；D_shuf 也远好于 C/A（C−D_shuf +0.779 [0.690, 0.872]；A−D_shuf +0.430 [0.326, 0.527]）。→ **自然 NLL 增益的约 88% 用错状态也能拿到，是 query/风格性软前缀，不是历史内容承接**；A 的 NLL 反而比 D/D_shuf 差（原文历史把生成推向真实长回复，与 gold 的咨询短回复风格不符），说明自然 NLL 不是“承接上文”的干净指标。
  - 自然 probes：D 2/35、D_shuf 2/35（D−D_shuf=0.000 [−0.086, 0.086]）、C 0/35、A 26/35（D−A −0.686 [−0.829, −0.514]）；D 对 probe 事实 token 的注意力仅 0.058（≈初始化），合成 32 上为 0.439 → **自然事实检索未学会**。D 的 2 条命中是默认值（20 岁）与泛化“工作”，与 D_shuf 共有。
  - 合成 32：D 5/32（0.156，strict 3/32）显著 > C/D_shuf（0/32；D−D_shuf recall +0.156 [0.031, 0.281]；NLL D−D_shuf −0.693 [−0.944, −0.417]），但**比 exp13 D 的 0.719 大幅退化**（自然行主导 + 仅 4k 合成 + 只喂 4,800 行；同时 4k 合成 aux 使读出仍保留合成事实注意力 0.439）；A 0.875/1.255 仍远好于 D。
  - legacy8：D 2.446 ≈ D_shuf 2.456（修掉 exp13 D 的 OOD 伤害 3.774→2.446，但同样是通用前缀/风格，不是内容）。
  - B128/B512：自然 NLL 仅比 C 好 0.036/0.038 nats，probes/synth/legacy8 略差于 C；field128 前缀在 probes/synth 含 fact 别名 0/35、0/32 → **手写场 top-8 仍≈C，不是上下文**。

- **使用建议（重要）**：
  - **不要默认替代 A（原文历史）**：自然 probes D 0.057 vs A 0.743；合成 D 0.156 vs A 0.875；D 的内容特异自然 NLL 收益仅 ~0.10 nats。当前 ckpt 是“**自然域风格/query 软前缀适配器 + 弱合成事实检索**”，适合接到产品作为**实验模式 / 降级候选 / 后续研究基线**；默认上下文仍用 A。
  - 接入实验模式时：建议 A/D 同 prompt 做 A/B 小测；用 `prefix_len=6` + `history=[]`；**加 stop/较短 max_new**（自然版 D 在 probes 上 31/35 会续写 “user…assistant…” 模板，不自动 eos；exp13 合成 D 正常 eos）；每会话独立 state，避免错状态（D_shuf 会把别条话题/事实当上下文；D_shuf 自然 NLL 仍好但内容错）；状态不一致/为空时回退 A 或 C。
  - 自然 64-token 生成承接代理与多 seed/消融**未跑**（时间/GPU 窗口；详见 ../REPORT.md §5.7、§6）；不要引用不存在的自然生成数字。
  - 数据/ckpt 未做安全过滤，只本地研究；产品阶段需另做安全处理与评估。

## 7. 已知限制（务必随接入一起读）

1. **未做安全过滤**：训练/评估数据来自 exp_full unfiltered（含自伤/性/暴力/PII 等风险内容；聚合统计见 REPORT）。按用户 20:05 口径，实验阶段不做安全处理；**产品阶段必须另做安全处理**；本 ckpt 不是产品安全训练版。
2. **单 seed、步数受限、自然数据仅 4.8k 行实际喂入**（若停训于 2400 step）；未做多 seed、无 aux/τ/GRU 消融（时间不足，REPORT 明列未跑项）。
3. **短中性 system prompt** 下训练/评估；产品默认长 prompt 未验证。
4. **D_shuf 风险**：错误状态会被当上下文放大（exp13 合成上 0/32 且 NLL 比 C 差）；接入必须有状态与会话一致性校验/回退。
5. **自动指标局限**：自然对话无唯一 gold；NLL 对风格敏感；生成承接用启发式 token 重叠 + 构造 probes，不等同人工质量评估；probes 含 18 条 topic-recall（关键词匹配，A 本身 0.771），详见 REPORT。
6. **容量**：记忆 ≤256 token；长历史（eval 自然 96 中 history_tokens p90≈592）大部分被截断；A 用全文历史，是上限参照。
7. **只本地研究**：不得再分发数据/原文；ckpt 可本地加载实验，开源已取消。
