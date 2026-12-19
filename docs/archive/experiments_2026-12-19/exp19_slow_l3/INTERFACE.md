# exp19 慢 L3 接口契约（给 exp17 / root / 产品集成）

> 更新：2026-12-18 21:10（**训练版 ckpt 已就绪**）：`checkpoints/slow_l3_seed20261218.pt`（trained=true, step=150, 29/29 接口自测通过）；`checkpoints/fast_slow_l3_seed20261218.pt`（=`slow_l3_both_seed20261218.pt`，**fusion-only**：exp15 fast + 本次 slow 直接相加，**未联合训练**；慢部分可被 `SlowL3Runtime` 直接加载，另有 `fast` 子 dict 为 exp15 `msctx_natural_best.pt`）。**重要结果提醒**：本轮 150 步短训下 Slow≈SlowShuf（慢状态内容无样本特异增量）、Slow 略差于 exp15 Fast、fusion 不叠加；接入后请如实标注，详见 `REPORT.md`。`forgetting.py`/`ForgettingL3` 仅事后诊断，**不属于本接口、不要接进慢读出/产品**。
> 我不改产品/APP/exp17；本文只说明如何只读加载 exp19 产物。全部代码在 `experiments/exp19_slow_l3/`。

## 1. 是什么 / 不是什么

- **是**：独立于快 token 记忆/注意力的**慢状态**模块——按消息顺序把冻结 Qwen token embeddings 注意力池化后，写入 8 档 log-spaced、**每档可学连续 τ** 的泄漏门控递归状态 `h∈R^{8×48}=R^{384}`；跨轮持久化（save/load/reset）；读出是 query 条件的 `6×2048` soft-prefix（soft-prefix 残差），可与快弦 prefix 相加。训练时经冻结 Qwen 反传（只训这个小模块），**运行时只前向、无在线 BP、无参数更新**。
- **不是**：不是 exp13 D 那种“对最近 token 记忆的读出端衰减核”（那个每次从 ≤192/256 token 现算、无独立跨轮状态）；不是外挂预测器、不是展示指标；不存原文副本（跨轮只通过 384 维状态）。
- 总参数：**slow 2,445,352**（2.45M）；Fast-only 659,512；Fast+Slow ≈ 3.10M。Qwen 2.274B 冻结（不计入可训练外挂）；**外挂 ≪3B**；不训练/不微调 Qwen、无 LoRA。

## 2. 文件与 ckpt 路径

| 角色 | 文件 | 说明 |
|---|---|---|
| 模型/运行时（自包含，仅依赖 torch） | `src/slow_l3.py` | `SlowL3Config`, `SlowL3Model`, `SlowL3Runtime`, `SlowL3State`, `save_checkpoint`, `load_model` |
| Fast 基线（exp13 MS-Ctx，原样复制） | `src/fast_msctx.py` | 仅用于 Fast-only 对照 / Fast+Slow 的快弦部分 |
| 训练 | `src/train_slow_l3.py` | `--mode slow|fast|both` |
| 评估 | `src/eval_slow_l3.py` | 条件 C/A/Fast/Slow/FastSlow/Shuffled/Zero；bootstrap；生成 |
| 接口自测 | `src/test_slow_l3_state.py` | 29 项（CPU；无需 Qwen）；结果 `results/state_interface_test.json` |
| 未训练占位（仅接线/冒烟） | `checkpoints/slow_l3_untrained.pt` | 同格式，`trained: false`；**不要当效果版** |
| **慢 L3 训练版（Slow-only）** | `checkpoints/slow_l3_seed20261218.pt` | 训练完成后生成；`SlowL3Runtime.from_checkpoint` 直接加载 |
| **Fast+Slow 联合版** | `checkpoints/fast_slow_l3_seed20261218.pt` | 顶层仍是 slow 字段（`SlowL3Runtime` 可直接加载慢部分）；另含 `fast` 子 dict（快弦 `MSContextModel`）；两者 prefix 相加 |
| Fast-only 基线 | `checkpoints/fast_msctx_seed20261218.pt` | 仅 `MSContextModel`（`src/fast_msctx.py`） |
| 元数据 | `checkpoints/slow_l3_meta.json` | 字段/参数量/τ/训练指标摘要/加载示例 |
| 指标与报告 | `REPORT.md`, `results/`, `data/` | 最终数字见 REPORT |

### ckpt 字段（`torch.load(..., map_location="cpu", weights_only=False)`）

`checkpoints/slow_l3_seed20261218.pt`（Slow-only；`fast_slow_l3_seed20261218.pt` 额外有 `fast`、`fast_params`、`total_trainable_params`、`mode:"both"`）：
```python
{
  "schema": "exp19_slow_l3_ckpt_v1",
  "config": {  # SlowL3Config
    "hidden_size": 2048, "n_channels": 8, "channel_dim": 48,
    "tau_init": [0.75,1.5,3.0,6.0,12.0,24.0,48.0,96.0], "tau_min": 0.25, "tau_max": 512.0,
    "pool_dim": 64, "in_dim": 128, "role_dim": 16, "q_dim": 128, "readout_dim": 128,
    "n_prefix": 6, "prefix_dim": 2048, "max_msg_tokens": 128, "max_hist_turns": 16
  },
  "state_dict": {...},             # SlowL3Model weights
  "step": int, "trained": true, "trained_params": 2445352,
  "tau_messages": [8 个 float], "tau_turns": [8 个 float],   # 学习后的连续 τ（消息/轮）
  "state_dim": 384, "prefix_shape": [6, 2048],
  "mode": "slow", "seed": 20261218,
  "val_nll": ..., "val_nat_nll": ..., "val_synth_nll": ..., "val_fact_nll": ...,
  "args": {...}, "data": {train_natural, train_synth, synth_fraction, steps, samples_seen, epochs},
  "note": ...
}
```
`fast_slow_l3_seed20261218.pt["fast"] = {"config": MSContextConfig dict, "state_dict": {...}, "params": 659512, "tau_turns": [...], "note": ...}`
（`fast_msctx.MSContextConfig(**config); MSContextModel(cfg).load_state_dict(state_dict)` 即可加载快弦部分。）

`checkpoints/slow_l3_meta.json`：上述摘要 + 路径 + 加载伪代码；训练完成后自动更新。

## 3. 运行时 API（`SlowL3Runtime`；全部 `torch.no_grad()`）

```python
from slow_l3 import SlowL3Runtime
rt_slow = SlowL3Runtime.from_checkpoint(r"D:\SurgeMind\experiments\exp19_slow_l3\checkpoints\slow_l3_seed20261218.pt", device="cuda")  # 或 "cpu"
st = rt_slow.new_state(dialogue_id="conv_123")          # reset / 新会话：h=0, n_messages=0, n_turns=0
# 每条消息：传冻结 Qwen token embeddings [L, 2048]（product rt._embed(ids) 的 bf16/fp32 输出直接可用）
st = rt_slow.update_message(st, "user", E_user)          # E_user: [L_u,2048] torch/np
st = rt_slow.update_message(st, "assistant", E_asst)
# 或一轮两步：
st = rt_slow.update_turn(st, E_user, E_asst)
# 读出（当轮回复前；query=当前用户消息 token embeddings）
prefix = rt_slow.readout(st, E_query)                   # CPU float32 torch.Tensor [6, 2048]
vec    = rt_slow.state_vec(st)                          # numpy float32 [384]（exp17 StringCore 慢状态槽）
# 持久化 / 恢复 / 重置
rt_slow.save_state(st, "state/conv_123.slow.pt")        # {schema,h,n_messages,n_turns,dialogue_id,meta,config}
st = rt_slow.load_state("state/conv_123.slow.pt")       # -> SlowL3State（校验 schema/shape）
st = rt_slow.reset(st)                                  # 归零并清计数（保留 dialogue_id）
```
其它：`update_pooled(st, role, pooled_2048)`（若调用方已有消息摘要向量）、`readout_from_pooled(st, q_pooled)`、`readout_batch(st_batch, q_emb_batch)`、`update_history(st, [{"role","embeddings"}...])`、`state_summary(st)`（`state_norm/per_channel_norm/n_messages/n_turns`）。

**输入约定**
- 每条消息：该消息文本经 Qwen tokenizer（`add_special_tokens=False`）得到的 token ids → `rt._embed(ids)` → `[L, 2048]`。训练/评估时结构截断到 **≤128 token**（数据构建保留到 192；8GB 显存安全）；推理时可按调用方需要截断（建议 ≤128 以匹配训练分布；模块的注意力池化对任意 L 都可运行）。
- 顺序：按时间顺序 user → assistant → user → assistant…；**当前待回复的 user 消息**不进 `update_message`（它作为 prompt 文本 + readout 的 query）；回复生成后，再把这条 user + 生成的 assistant 依次 update。
- 上电/加载历史会话时：`st = reset(); for turn in history: update_turn(st, E_user, E_assistant)`（重放得到与在线流式一致的状态；已做 24 轮 save/load/续跑一致性测试）。
- shuf 对照：换另一条对话的 `SlowL3State` 喂 `readout` 即可（评估里用循环错位另一行）；`reset` 即 no-slow-zero。

**与产品 `QwenRuntime.generate` 对接（prefix_delta）**
`generate` 只接受 `prefix_ids` + `prefix_delta`；slow 的 prefix 是连续残差，用 6 个 dummy id（如 eos）作底座：
```python
import torch
S = 6; dummy = [rt.tokenizer.eos_token_id] * S
base_dummy = rt._embed(torch.tensor(dummy, dtype=torch.long, device=rt.device)).float()   # [S,2048]
slow_prefix = rt_slow.readout(st, E_query).to(rt.device, torch.float32)                   # [6,2048]
delta = (slow_prefix - base_dummy).unsqueeze(0)                                          # [1,6,2048]
res = rt.generate(prompt_text, prefix_ids=dummy, prefix_delta=delta, max_new_tokens=...)
```
Fast+Slow：`prefix = fast_prefix + slow_prefix`（二者都 6×2048，同底座）。Fast prefix 取 `MSContextModel(mem_emb, mem_age, mem_user, mem_mask, q_emb)`（见 `src/eval_slow_l3.py` 的 `fast_prefix_one`）；或直接由 exp17 StringCore 用 `state_vec` 做自己的读出（慢状态向量已协议化）。

**嵌入/摘要二选一**：模块内部做每消息 token 注意力池化（`W_pool 2048→64` + `w_pool`，初始均匀池化），因此标准输入是 token embeddings；若调用方只有 2048 维摘要可用 `update_pooled`（效果可能略弱于 token 级池化，推荐 token embeddings）。

## 4. 接入产品弦循环的推荐步骤（root 实施，我不改产品）

1. **加载**：实验模式下 `slow = SlowL3Runtime.from_checkpoint(<ckpt>, device=rt.device)`；会话开始时从 `state/<conversation>.slow.pt` `load_state`，不存在则 `new_state(conv_id)`（旧会话无慢状态 → 从头重放或冷启动均可）。
2. **每轮收到 user 消息**：
   - 现状仍把原文历史放 prompt（产品探索期）或按实验开关决定是否给 A；慢弦本身不需要原文历史。
   - `E_user = rt._embed(user_ids)`；`st = slow.update_message(st, "user", E_user)`（若产品将当前消息送入 update，则 readout 仍以同一 `E_user` 为 query；exp19 训练时状态只含**之前**轮，建议与训练一致：先在 readout 前更新用户消息或不更新均可，**建议**：生成前状态只含历史；生成后把本轮 user+assistant 补进状态。这样与 exp19 评估协议一致）。
   - `slow_prefix = slow.readout(st, E_user)` → 按上节 dummy 转 `prefix_delta`；若 Fast+Slow，加 fast prefix。
   - 生成回复；期间无梯度、无参数更新。
3. **生成后**：`E_asst = rt._embed(reply_ids)`；`st = slow.update_turn` 或 `update_message("assistant", E_asst)`；`slow.save_state(st, state_path)`（可每轮/每 N 轮）。
4. **新会话/清空记忆**：`st = slow.reset(st)` + 覆盖保存；**切换会话**：load 对应 dialogue 的 state。
5. **诊断**：状态文件仅 384 float + 计数（~2KB）；可把 `state_vec(st)` 与 `state_summary(st)` 写入实验日志；`old/new` 对照用另一会话 state 替换读一次即可（shuffle 控制）。

> 注意：产品集成时 **不要** 把 `SlowL3Runtime` 的 `readout` 结果再送进 Qwen 训练；它只是前向推理。exp17 若需要“统一 StringCore”，可直接消费 `state_vec`（384）或 `prefix`（6×2048）——两者都在同一对象上。

## 5. 验证与资源（详见 `results/state_interface_test.json`）

`src/test_slow_l3_state.py --ckpt checkpoints/slow_l3_untrained.pt` → **29/29 PASS**：
- 加载/参数 2,445,352/状态 384/prefix (6,2048)；`update_message`/`update_turn` 确定性、原状态不被 mutate、pad mask 不变性、bf16 输入容差（maxdiff 1.5e-4）；
- `update_turn == update_message(user)+update_message(assistant)`；state 在轮间变化；错误/不同 state 改变 readout（maxdiff 4.4e-3 on untrained）；
- save/load 精确一致；load 后继续 4 轮与不间断一致（maxdiff 0.0）；**24 轮长对话中途 save→load→续跑**与不间断一致（maxdiff 0.0，n_messages=48）；reset 归零；fresh process 重新加载 OK；
- 运行时无参数更新（state_dict 逐项相等）、输出无 grad；
- CPU 延迟（20-token 消息，CPU 单进程，10 次均值）：**update_message 0.33 ms、update_turn 0.62 ms、readout 0.19 ms、save_state 0.74 ms、load_state 0.51 ms**（GPU 延迟在卡空后补测；参数/状态很小，预计更低）。
- GPU 显存：慢模块 ~2.45M 参数（~10MB fp32），推理显存可忽略；训练期显存见 REPORT（exp13 同卡 batch4 peak ~5.4GB；实际见训练日志）。

## 6. 训练状态（重要，2026-12-18 21:10 更新）
- ✅ **训练版已就绪**：`slow_l3_seed20261218.pt`（`trained: true`, `step: 150`, `step=150` 为 best；dev 3.6589→2.8341）。`SlowL3Runtime.from_checkpoint` 直接加载；`test_slow_l3_state.py` 在 trained ckpt 上 **29/29 PASS**。exp17 的 `default_slow_checkpoints()` 会优先选中它（trained=true → prefix 不再 gate 0）。
- ✅ **Fast 基线** = exp15 `D:\SurgeMind\experiments\exp15_context_string_v2\checkpoints\msctx_natural_best.pt`（step 2400，659,512 参数；同 `MSContextConfig`，可用 `load_fast`/`MSContextModel` 加载）。exp19 **没有**另训 Fast-only（原 `fast_msctx_seed20261218.pt` 不存在，请勿引用）。
- ✅ **Fast+Slow = fusion-only**：`fast_slow_l3_seed20261218.pt`（= `slow_l3_both_seed20261218.pt`）：顶层 slow 字段（可被 `SlowL3Runtime` 加载）+ `fast` 子 dict（exp15 ckpt 原样）；`prefix = fast_prefix + slow_prefix`。**未联合训练**；`ckpt["fusion_only"]=True`。仅作“慢 prefix 加在强快弦上会怎样”的对照，不是联合模型。
- ⚠ **诚实边界**：Slow≈SlowShuf（自然 +0.0003 NS；synth −0.0038 NS；fact_long +0.0032 NS）、Slow-Zero 差 0.04–0.11、FastSlow 比 Fast 差（+0.07/+0.70/+1.89）→ 当前慢状态内容未提供样本特异增量；exp17/产品接入后不要把它读作“慢弦已能记住上下文”。`tau_messages` 几乎等于初值（150 步 τ 未学开）。
- `slow_l3_untrained.pt` 仍保留为占位（trained=false）；`ForgettingL3`/`forgetting.py` 仅事后诊断，**未接入任何运行时/产品接口**。
- 慢编码截断：本次训练/评估只看最近 16 条消息 × 每消息 ≤64 token（推理时仍可传更长；建议 ≤64/消息 以匹配训练分布；若后续用完整 128/192 token 重训，再更新此说明）。
