# exp26 MS-Ctx Scale v3 — release 自包含推理接口与接入说明

> 状态：实验交付；**未改 product，未改 exp13/15/17/旧数据**；Qwen3.5-2B 冻结、无 LoRA、运行时无 BP；exp9 test / exp19 eval_natural_test 封存未读。
> 本目录可独立复制；模型 ckpt 为 `msctx_scale_v3.pt`（= `checkpoints/msctx_scale_best.pt` 同哈希）。

## 1. 文件

| 文件 | 作用 |
|---|---|
| `msctx_scale_v3.pt` | 训练好的 8×2048 快读出 ckpt；顶层 `config` + `state_dict`（同 exp15/exp13 的 ckpt 容器格式）；`model_type="msctx_scale_v3"` |
| `msctx_v3_runtime.py` | 自包含运行时 `MSCtxV3Runtime`（同 exp15 `MSCtxV2Runtime` 方法名：`from_product_runtime` / `set_history` / `observe` / `plan_prefix` / `product_prefix_args` / `generate_reply` / `reply` / `state/save_state/load_state_file` / `info`） |
| `ms_context_scale.py` | 模型定义 `MSContextScaleConfig` / `MSContextScaleModel` + `token_layout` / `fact_token_positions` / `load_model`（自包含） |
| `fast_context_scale.py` | 可选 exp17 风格 shim：`FastContextState` + `FastContextScaleModule`（`readout(state, q_emb)` / `info` / `fingerprint`），供 exp17 未来接入；exp26 未改 exp17 |
| `selfcheck_runtime.py` | 自检：默认 stub（不加载 Qwen，形状/状态/delta 重建）；`--with-qwen` 加载真实 Qwen，核对在线 prefix 与离线 eval 对齐并真实生成 |
| `requirements.txt` | torch/transformers（复用 `D:\SurgeMind\.venv`） |

## 2. 接口（与 exp15 相同，只有槽数/容量变化）

- **输入**：当前用户消息（只作为 query，mean-pooled frozen Qwen embedding）+ 历史记忆（逐 token 的 frozen Qwen input embedding + `age` 轮数 + role user/assistant；最多 `max_mem_tokens=384` 个 token）。
- **输出**：`8 × 2048` float32 soft-prefix；写入冻结 Qwen 的 `inputs_embeds` 前面（8 个 soft slots），Qwen 不看历史原文。
- **在线更新**：`observe(user, assistant)`：旧 token `age += 1`；新轮 user+assistant token 以 age=0 追加；保留最近 384 tokens。`set_history(history)` 重放同一规则。`plan_prefix(current)` 不改状态，`observe` 在生成后调用。
- **ckpt 格式**：
  ```python
  ck = torch.load("msctx_scale_v3.pt", map_location="cpu", weights_only=False)
  ck["config"]     # MSContextScaleConfig 字段（hidden_size, d_model=256, d_ff=1024, n_heads=8,
                   # n_tau=10, n_prefix=8, n_enc_layers=2, n_dec_layers=2, tau_init, content_d=64,
                   # fusion_hidden=512, out_hidden=512, dropout=0.1, max_mem_tokens=384)
  ck["state_dict"] # MSContextScaleModel.state_dict()
  ck["step"], ck["trained_params"], ck["trained"], ck["model_type"], ck["taus"], ck["val_*"]
  ```
  **注意**：exp13/exp15 的 `MSContextModel` 与 exp17 当前 vendored `FastContextModule` 只认 6-slot / `MSContextConfig`，**不能 strict-load 本 ckpt**；请用本目录 `MSCtxV3Runtime` 或 `FastContextScaleModule`。若接产品：当前产品 `surge_string` 的 fast 槽预算写死 6（总 16=fast6+slow6+behavior4）。本模型 8 槽 → 总 18 槽；**exp26 未改 product/exp17**，接入时需要把槽位布局/预算改成 8+6+4（或后续把 fast 压回 6 槽）。这是明确未做项，不是“可直接覆盖旧 ckpt”。

## 3. 最小接入示例（产品 runtime，只读使用其 tokenizer/_embed）

```python
import sys
sys.path.insert(0, r"D:\SurgeMind\experiments\exp26_fast_scale\release")
from msctx_v3_runtime import MSCtxV3Runtime
from surge_chat.text_backends import create_runtime
from surge_chat.config import load_config
from surge_chat.context import build_prompt

rt = create_runtime(load_config(None), mock=False)
rt.do_sample = False; rt.sentence_stop = False; rt.repetition_penalty = 1.0
ctx = MSCtxV3Runtime.from_product_runtime(rt, r"D:\SurgeMind\experiments\exp26_fast_scale\release\msctx_scale_v3.pt")
ctx.set_history(prior_turns)                       # 只放历史；不要放本轮 current
prompt = build_prompt([], current_text, SYS_HARNESS, tokenizer=rt,
                      max_context_tokens=8192, reserve_output_tokens=256,
                      max_history_turns=40, prefix_len=ctx.n_scales)  # n_scales == 8
res = ctx.reply(rt, prompt.text, current_text, max_new_tokens=64, seed=20261218, update=True)
# reply(update=True) 生成后自动 ctx.observe(current_text, res.text)
```

说明：`ctx.n_scales` 为 exp15 兼容别名 = 前缀槽数 8（不是 τ 通道数；τ 通道数 `ctx.n_tau=10`）。`product_prefix_args` 用 8 个 dummy eos embedding + delta 精确重建 prefix（selfcheck 已核对 max|err| < 1e-5）。

## 4. 自检

```powershell
cd D:\SurgeMind\experiments\exp26_fast_scale\release
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 selfcheck_runtime.py
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 selfcheck_runtime.py --with-qwen
```

结果见 `../logs/selfcheck_release.log`。`--with-qwen` 会核对：在线 `set_history + plan_prefix` 与离线 eval 的 `prepare_rows + model(...)` 输出对齐；真实 `rt.generate(prefix_ids=8, prefix_delta=Delta)` 可生成；`observe` 后状态历史 +1。

## 5. 接入注意（实验口径）

- **只作实验模式候选**：主评估见 `../REPORT.md`；是否替换 exp15 默认 fast 由 root/lead 按内容召回、D vs D_shuf、自然 NLL 与槽位预算综合决定。
- **生成停止**：沿用 exp15 发现——greedy 自然对话在长 `max_new` 下可能续写模板；接入前保留 stop/短 `max_new`（probes/synth 评估用 max_new=32；自然 NLL 为主，不做自然长生成质量声明）。
- **数据/安全**：训练用 exp15 自然 24k（exp_full unfiltered；仅本地研究）+ 44.4k 合成（exp13 模板 14.4k + 自建自然风格 20k + exp25 synth_plus 16k）；**未做安全过滤**，产品阶段需另行处理。数据/ckpt 不公开、不随产品分发。
- **不声称**：不声称“弦即上下文已实现/可替代原文历史 A”；不声称在线 BP/参数高效微调；不声称 Qwen 被训练；不声称测试集泛化（test 封存）。
