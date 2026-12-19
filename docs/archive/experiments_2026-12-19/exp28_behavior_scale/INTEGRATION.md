# exp28 行为头扩容版接入说明（给 root / product / exp17）

> 状态：**实验原型，未改产品**；由 root 决定是否替换产品 behavior ckpt（当前 `bh_ngram_v1.pt`，3.16M）。
> 行为头只做“本轮回复该用哪种行为方式”的**功能性策略**预测 + 短 system 指令注入 / 行为 4 槽 soft-prefix；**不是情绪真值、不是白盒情绪槽、不宣称意识/真实感受**；标签为 aux（CounselTrajD 合成）弱标签。
> 运行时仅前向、无在线反传；不训练/微调 Qwen、无 LoRA。参数总量：本头约 **18.0M**（ckpt 仅含小模块；Qwen 冻结，不计入本 ckpt）。

## 1. 交付 ckpt 与代码（最终以 MANIFEST.json / 本文件末尾表为准）

| 文件 | 说明 |
|---|---|
| `src/behavior_head.py` | **自包含**推理/驱动模块（纯 torch+numpy，无 sklearn/Qwen/产品依赖）：`ScaleBehaviorHead`、`BehaviorHead`、驱动指令、保守安全旁路、`behavior_feature16`、CLI。与 exp18 的 `BehaviorHead` API 兼容（`from_pretrained` / `predict` / `predict_batch` / `drive_plan` / `apply_to_system_prompt` / `select_candidate` / `param_count` / `describe`）。 |
| `checkpoints/bh_scale_*.pt` | 主 ckpt（多 seed 之一，按 val 选）；`*.config.json` 同内容可读配置。 |
| `checkpoints/bh_scale_ngram_*.pt` | 消融：仅哈希 n-gram + 手工/状态 + 段注意力（无字符 CNN 序列编码器）。 |
| `checkpoints/bh_scale_qwen_hidden_*.pt` | 可选：冻结 Qwen **末层 hidden 均值**（fp16 2048-d）混合头（48k 子集对照；若 GPU 窗口允许）。 |
| `checkpoints/bh_behavior_projector_v1.pt` | 可选：**行为 4 槽投影** `BehaviorSlotProjector`（16-d → 4×2048；262,176 参数；`trained` 字段见 ckpt）。 |
| `samples/`、`results/`、`logs/` | 证据与并排样例；负结果保留。 |

ckpt 字段（`torch.load(path, map_location="cpu", weights_only=False)`）：
```
format_version = "exp28_bh_v2"; model_class = "ScaleBehaviorHead"
config: {hash_dim=262144, emb_dim=64, ngram_orders=[1,2,3,4], ngram_weights=[0.5,1.0,1.0,0.8],
         use_ngram, use_context, use_state, state_keys[12], seq_encoder="conv", seq_bags=["cur","prev_asst"],
         char_dim=64, vocab_size=8192, conv_channels=128, conv_kernels=[3,5], attn_dim=128,
         hidden_dim=384, hidden_dim2=256, dropout, emb_dropout, feat_dropout, user_act_aux,
         qwen_dim, qwen_bags, qwen_proj_dim, train_size, seed, drive{min_top_prob,min_margin,mode,...}}
char_vocab: list[str]（训练集 top-3595 字符；0=pad, 1=unk, 2..=char id）
label_space: {acts[11], strategies[5], act_to_strategy, strategy_zh, strategy_def, tendency_*, user_acts[11]}
state_keys[12]; state_feature_note; drive{enabled,min_top_prob,min_margin,mode}; drive_selection{...}
state_dict; training{...}; metrics{val{act11,strategy5,strategy5_from_acts}, val_all_seeds}
```
参数读取：`head.param_count()` / `head.describe()["param_breakdown"]`（`ngram_emb` 16.78M 为主；`char_emb` 0.52M；`conv`+`seq_*`+`seg_*`+`trunk`+heads 约 0.7M；总计约 18.0M；Qwen 分支另 +0.33M）。**参数量与预算见 §4。**

## 2. 输入/输出（与 exp18 相同契约，少量扩展）

```python
import sys
sys.path.insert(0, r"D:\SurgeMind\experiments\exp28_behavior_scale\src")
from behavior_head import BehaviorHead

HEAD = BehaviorHead.from_pretrained(r"D:\SurgeMind\experiments\exp28_behavior_scale\checkpoints\bh_scale_hybrid_v2.pt")

pred = HEAD.predict(context, user_text, state_summary=None)   # context: [{"role":"user"/"assistant","content":...}]
plan = HEAD.drive_plan(pred, mode="system_hint", crisis=False)
new_prompt, meta = HEAD.apply_to_system_prompt(base_prompt, pred, crisis=False)
```
- `predict(context, user_message, state_summary=None)`：`state_summary` 可为 exp17/产品 12 键 dict；`None` 用代理状态（由 context+当前消息确定性计算）。返回字段同 exp18：
  `top_strategy`、`strategy_probs`(5)、`act_probs`(11)、`tendencies`（4 个可读：approach/proactive/quiet/close；avoid/alert=None）、`confidence`、`margin`、`gate_pass`、`gate`、`state_used/state_source`、`safety_suspect/reasons`、`note`。
- `predict_batch(rows)`：rows 为 `{"context","user","state_summary"(可选),"qwen"(仅 hidden 头)}`。
- `apply_to_system_prompt(base, pred, crisis=False)`：仅在 `gate_pass`（`confidence≥min_top_prob` 且 `margin≥min_margin`）且 `crisis=False` 且 `safety_suspect=False` 时追加 `【本轮回应方式】…`；否则**原样返回**（`meta.applied=False`，`reason` ∈ `crisis_guard` / `safety_suspect_guard` / `low_confidence` / `disabled`）。
- **安全旁路**与 exp18 逐字一致（`_SAFETY_*` 线索、F17 4/4 回归）；`safety_suspect` 只决定不注入，不是安全分类器，不替代产品 `safety.py`。危机时行为头不注入、不覆盖安全 addendum；行为 4 槽投影/`fast_gain` 也必须旁路（见 §3）。
- **exp17 / 产品 adapter 注意**：`product/surge_chat_v0/surge_string/behavior_head.py` 的 `Exp18BehaviorHead.predict` 以 `context=[]` 调 `head.predict(...)`（只读当前句 + 字符串状态）。本头训练时用了 6 轮原文上下文；**直接把 `context=[]` 送进来会丢上下文特征**（`prev_user/prev_asst/ctx` 为空、CNN 只看当前句）。`results/product_style_*.json` 量化了该形态的 val 掉点。建议二选一：
  (a) adapter 把最近 3–6 轮 history 转成 `context=[{"role","content"},...]` 传给 `predict`（一行改动，最推荐；exp28 训练分布匹配）；
  (b) 若 adapter 暂不能传 context，可用我们提供的 `bh_scale_curstate`（cur+state 训练）或接受 `product_style` 中的 drop（如实记录）。

## 3. 接入产品（root 执行；本实验未改 product）

当前产品默认：`config/default.json` → `string_core.behavior_mode="ckpt"`, `behavior_checkpoint="checkpoints/bh_ngram_v1.pt"`, `behavior_slot_ckpt=""`。exp28 **不自动替换**；建议步骤：
1. 复制 ckpt 到产品 `checkpoints/`（如 `bh_scale_hybrid_v2.pt` + config）；模块 `behavior_head.py` 两种方式：
   - **推荐（不 vendor）**：产品 `surge_string/config.py` 已有 `behavior_impl: str | None` 字段、`vendor` 路径默认加载 exp18 模块；但 `product_adapter.build_string_config()` 目前**没把 `sc.get("behavior_impl")` 传给 `StringConfig`**（只映射了 slow/fast/behavior ckpt）。root 需在 `product_adapter.py` 加一行 `behavior_impl=_resolve(root, sc.get("behavior_impl"))`，并在 `config/default.json` 的 `string_core` 设 `"behavior_impl": "experiments/exp28_behavior_scale/src/behavior_head.py"`（或产品内副本路径）。`Exp18BehaviorHead` 的 `_import_exp18(impl_path)` 会加载外部模块；API 兼容。
   - 备选：把 `src/behavior_head.py` 放进 `product/surge_string/vendor/behavior_head_exp28.py` 并让 `_import_exp18` 按 ckpt format 选择；改动更大，不建议。
2. 配置：`string_core.behavior_checkpoint` 指向新 ckpt；保留 `bh_ngram_v1.pt` 回退；`behavior_mode="ckpt"`。
3. **4 槽投影**：`string_core.behavior_slot_ckpt="checkpoints/bh_behavior_projector_v1.pt"`（`product_adapter` 已映射 `behavior_slot_ckpt`；`FusedReadout.load_behavior_proj` 接受本 ckpt 格式：`{"state_dict","trained","config","step","val_nll","trained_params"}`）。仅当 ckpt `trained=true` 时 `FusedReadout` 标 trained 并注入 4 槽；`trained=false` 仍可加载做管线诊断但不算训练有效。`readout_mode`：`full`=fast 6+slow 6+behavior 4（共 16）；`no_behavior` 关闭 behavior 槽（行为 hint/gain 仍可单独开关）；`behavior_only` 只注 behavior 槽。**默认建议先 `""`（不启用投影）**，除非 root 愿意按 `results/projector_*.json` 的 on/off 结果开启；投影训练时的 system prompt 是 exp15 `SYS_HARNESS`，与产品默认 prompt 不同，跨 prompt 效果未验证。
4. 危机/安全：`crisis` 时 `drive_plan` 不注入；`behavior_slot_ckpt` 的 4 槽也应在危机时被引擎置零/旁路（exp17/产品现有 readout 逻辑：crisis 时 prefix 旁路；请确认 `engine.py` 在 hazard 路径不把 behavior 槽拼进 prompt）。行为头不替代安全层。
5. 验收回归（建议）：产品单测 62/62、`verify_param_hash`、F17 4/4（安全 addendum + fallback + hint 不注入 + prompt_equal）、低置信不注入、`raw turn` 记录 `top_strategy/probs/conf/margin/hint`；真实 Qwen 小样对比 base/driven（同 `samples/` 设置）。

## 4. 参数预算口径
- Qwen 官方完整 checkpoint 保守计 **2,274,069,824**（产品既有口径）；外挂预算上限约 725.9M。
- 本头 **~18.0M**（vs exp18 `bh_ngram_v1` 3.16M，+~14.8M）；仍在 3B 总预算内（2.274B+~21.6M 外挂 ≪ 3B；具体以产品 `param_budget`/快照为准）。
- **不训练 Qwen/LoRA**；hidden-state 特征由冻结 Qwen 前向抽取（`qwen_hidden_features.py`），仅训练小投影分支；软前缀投影仅训练 262k 参数。

## 5. 数据与安全边界（必须随 ckpt 一起记住）
- 训练数据：exp9 `exp_full` 的 **aux_counseltraj 全量 unfiltered**（train 312,193 / val 5,730 / test 6,030；按对话切分）；**不做安全/主题过滤**；train 37.7% 带 risk flags（仅统计）。
- 标签：CounselTrajD 合成 `assistant_dialogue_act` 11 类 → 5 功能策略（启发式映射）；**合成弱标签、非情绪真值、非临床/心理诊断**；OOD exp7 家族映射也是启发式（covered/partial/oov 分开报）。
- exp7 dev 68 条仅零样本验收；exp7 test 52 条封存未用；aux test 仅在最终配置确定后评一次。
- 行为头输出只是“下一句更像哪种功能策略”的统计预测；**不能**宣称理解用户情绪/意图、不能替代安全护栏、不能保证用户感受更好（需盲评/用户研究）。
- 生成小样为小样本、非盲评；eval-only 回复 act 分类器本身也是弱标签模型。

## 6. 快速自检与产品形态评估
```powershell
$py = "D:\SurgeMind\.venv\Scripts\python.exe"; $env:PYTHONUTF8 = "1"
cd D:\SurgeMind\experiments\exp28_behavior_scale
& $py src\behavior_head.py --ckpt checkpoints\bh_scale_hybrid_v2.pt --selftest
& $py src\eval_aux.py --ckpt checkpoints\bh_scale_hybrid_v2.pt --tag bh_scale_hybrid_v2 --splits val --threads 2
& $py src\eval_product_style.py --ckpt checkpoints\bh_scale_hybrid_v2.pt --tag bh_scale_hybrid_v2 --split val --threads 2
& $py src\eval_exp7.py --ckpt checkpoints\bh_scale_hybrid_v2.pt --tag bh_scale_hybrid_v2 --threads 2
```
（test 仅在 root 确认最终配置后：`eval_aux.py ... --splits test --allow-test` 一次。）
