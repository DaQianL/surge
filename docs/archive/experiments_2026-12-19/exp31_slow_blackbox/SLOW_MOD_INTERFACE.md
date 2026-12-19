# SLOW_MOD_INTERFACE — run6（`results/p2/run6_flatcos/p2_model.pt`）给 fast/P4f F1d+slow 接入

> 来源：`src/p2_train_eval.py::P2SlowNet`（run6 args：hist_cond=True, token_center=True, bottleneck=64, r_style=16, style_mode=raw_lowrank, input_dim=4224, hist_dim=64）；`src/extract_qwen_features.py`；`src/p2_common.py`；`src/p4_own_shuf_diag.py`（可作加载/前向范本）。只读/不更新 Qwen；slow 模型权重不训练（若要微调 slow_mod 头另说，不属于本接口）。

## 1. exp30 item（只有 history/current 文本）→ z_ctx / z_cur（Qwen forward；**单 Qwen 串行**）
- Prompt 构造（与 cached features 完全一致）：`prompt = system + 最近≤8 轮 context + current user`；product `build_prompt`/`build_prompt_and_ids(tok, adapter, history, current, max_prompt_tokens=256, max_history_turns=8)`（`extract_qwen_features.py::build_prompt_and_ids`；`context_to_pairs(history)` 把 role/content 或 user/assistant 转成对；`apply_chat_template(..., add_generation_prompt=True, enable_thinking=False)`；prompt token cap **256**；超出从左侧丢历史轮，保留当前 user）。
- Qwen forward：`out = model(input_ids=..., attention_mask=..., use_cache=False)`（batch 可 8；**last_hidden_state** = 最终层输出、lm_head 之前；不是 L16）。
- `P = attention_mask.sum()-1`（最后一个 prompt token 的位置；无 padding 时 `P=len(prompt_ids)`）。
  * **`z_cur = last_hidden_state[P-1]`**（generation-position hidden；current user 在 context 中的最终层 hidden）。
  * **`z_ctx = mean(last_hidden_state[:P-1])`**（除最后一个 prompt token 以外的 prompt 前缀 = system+history 的均值；cached extractor 里 `ctx_end = prompt_len - 1`，即 `hh[:P-1].mean(0)`）。
  * 保存 float16；形状 [N,2048]；`z_ctx`、`z_cur` 各 2048 → 与 light 64+64 拼成 4224。
  * **绝不能用 z_reply 作为 slow 输入**（reply 是 target；避免 gold 泄漏）。
- 对 exp30：train 600 / eval 419 条 item，各自 `history=item["context"]`、`current=item["user"]`；若有 row id 请保留顺序对齐；**不读 test**。
- 校验：抽 5 条与 cached `features_train.npz`/`features_val.npz` 同 prompt 比对 `z_cur` cos≈1（若 exp30 prompts 与 exp28 cached 重叠）；若 prompt 拼法不同会 OOD（重要：F 验证里我们用简化 prompt 近似，slow 信号衰减，exp30 请务必用 `build_prompt_and_ids` 原版）。

## 2. 文本 light features（与 cached 一致）
- `from slow_blackbox import light_features`；`from p2_common import row_light, build_raw_features_from_prompt`。
- `lc = light_features(current, role="user", dim=64)`（当前 user 文本 64-d 哈希/统计特征）。
- `lh = mean over history turns`：user 与 assistant 每条的 `light_features(content, role=role, dim=64)` 取均值；无历史 → zeros(64)。可直接 `z_ctx,z_cur,lc,lh = build_raw_features_from_prompt(z_ctx,z_cur,history,current)`（`p2_common.py` 已实现）。
- 4224 输入：`X = apply_input_prep(prep, z_ctx, z_cur, lc, lh)`，其中 `prep = ck["prep"]`（无 `blocks` 时 `{"orth_r":0,"blocks":prep}`）；顺序 `z_cur(2048)+z_ctx(2048)+light_cur(64)+light_hist(64)`；各块 train mu/sd 标准化 + 可选 content-orth（run6 orth_r=0 → U 为空）；返回 [N,4224] float32。
- `hist_cond` 额外输入：`H = ((lh - hist_prep["mu"]) / hist_prep["sd"]).astype(float32)`（[N,64]；`ck["hist_prep"]`）；`run_cur_only` 直接用它喂 `model.soft_tokens(h, H)`；`slow_mod`/`style_pred` 只用 h，不需要 H。

## 3. 加载 run6 + 取 h_slow / style_pred / slow_mod / gates
```python
ck = torch.load("results/p2/run6_flatcos/p2_model.pt", map_location="cpu", weights_only=False)
ca = ck["args"]
from p2_train_eval import P2SlowNet, run_cur_only
model = P2SlowNet(input_dim=int(ck["input_dim"]), bottleneck=int(ca["bottleneck"]), r_style=int(ck["V_style"].shape[0]),
                  gate_gain=float(ca["gate_gain"]), hist_cond=True, token_center=bool(ca["token_center"]),
                  hist_dim=int(len(ck["hist_prep"]["mu"])))
cur = model.state_dict(); model.load_state_dict({k:v for k,v in ck["model"].items() if k in cur and tuple(cur[k].shape)==tuple(v.shape)}, strict=False); model.eval()
```
- **`h_slow = run_cur_only(model, X, device="cpu")`** → [N,768]（run6 direct 同款 one-step from zero；也即 `model.h_unit(model.step(X, h0=0, ph0=0)[0])`）。多轮序列状态可用 `run_states(model, X, groups, device="cpu")`（`p2_train_eval.py`）返回每行 h（对话内顺序推进）。
- **`style_pred = model.style_pred(h_slow)`** → [N,16] z_style 预测（`style_head(h_ln(h_unit(h)))`）；到 Qwen 2048 方向：`tvec = style_pred * ck["style_std"] @ ck["T_style"]`（`p4_own_shuf_diag.py::tvec_of`；`T_style = V_style * style_std`；注意 `T_style` 是规范化后的回复残差方向；用 `V_style`/`style_std` 亦等价）。
- **`sm = model.slow_mod(h_slow, p_med=0.047426)`** → dict/6 维（`slow_mod` 返回 0.75*P1 固定式 + 0.25*learned 头；`_map_sm_raw` 映射为 6 个 soft 量；**键名**：`gain_a, noise_amp, med_I, attention_temp, swap_rate, trigger_bias`；run6 message 均值 ≈1.015/1.505/0.977/1.054/1.469/−0.552，med 时 ≈1.589/0.934/1.603/1.532/0.960/0.738；见 `p2_eval.json::slow_mod_learned`）。`slow_mod_p1_formula` 是 P1 固定式（蒸馏目标），`slow_mod_head` 是 learned 小头（linear 768→64→GELU→6），`gate_head` 出 `gate_raw(h)` [B,2]（tone/content logits；gain=3.0 sigmoid）；`soft_tokens(h, H)` 出 6×2048（run6 hist_cond 需 H）。
- 依赖文件：`results/p2/run6_flatcos/p2_model.pt`（含 V_style, style_std, T_style, prep, hist_prep, args）、`src/p2_train_eval.py`、`src/p2_common.py`、`src/slow_blackbox.py`、`src/extract_qwen_features.py`。run5 同接口：`results/p2/run5_histfilm/p2_model.pt`（但 run6=flatcos/per-slot hinge + hard donor + hist_enc 为最新，首选 run6）。
- **本 F pilot 的 slow 近似（重要区分）**：F 里 teacher pairs/16 tone prompts 不在 cached features 中，我们临时用简化 prompt 的 final hidden（z_cur=最后 prompt token；z_ctx=前缀前 40% 均值）+ light 近似得到 h_slow/c_slow → OOD；probe 在 **cached train/val** 上是 r=.63/R²=.387（style_pred）、ridge h→warmth r=.648/R²=.413 → slow 状态携带 warmth 信号成立。**exp30/P4f 必须用上面第 1 节原版 `build_prompt_and_ids` 抽取（与 cached 同分布）**，不要沿用 F 的简化近似。
- 备注：run6 `p2_eval.json` 的 G2/G5/direct 结果及 `slow_mod_learned` 可作 fast 对照；`slow_mod` 6 维在 run6 上已有 message/med 行为（`p2_eval.json`）；fast 可先用 `gate_raw` 做 tone/content 门控、`style_pred` 做 style 条件，再决定用 6 维 slow_mod 哪几维接 F1d。
