# exp18 行为头接入说明（给 root / product / exp17）

> 状态：**原型**；不改产品代码；由 root 决定在 `product/surge_chat_v0` 的实验模式/APP 中接入。
> 行为头只做“本轮回复该用哪种行为方式”的**功能性策略**预测与短 system 指令注入；**不是情绪真值、不是白盒情绪槽、不宣称意识/真实感受**；标签是 aux（CounselTrajD 合成）弱标签。
> 行为头运行时**只做前向、无在线反传**；不训练/不微调 Qwen、不加载 LoRA。

## 1. 交付的 ckpt 与代码

| 文件 | 说明 |
|---|---|
| `src/behavior_head.py` | **自包含**推理/驱动模块（纯 torch+numpy；无 sklearn/Qwen/产品依赖）。含 `NgramBehaviorHead`、`BehaviorHead`、驱动指令、保守安全旁路、CLI。产品可直接 `sys.path.insert(0, r"D:\SurgeMind\experiments\exp18_behavior_head\src")` 后 import，或整份拷贝。 |
| `checkpoints/bh_ngram_v1.pt` | **主 ckpt**（CPU 基线；NgramBehaviorHead；约 3.16M 参数；纯文本 n-gram + 手工特征 + 代理状态）。 |
| `checkpoints/bh_ngram_v1.config.json` | 同内容可读配置 + 训练/验证指标 + 参数量。 |
| `checkpoints/bh_state_v1.pt` | 状态头（= 消融 B；`cur+state`，**无原始上下文文本 bag**；val 5 策略 macro-F1 0.3092 / acc 0.385；gate 0.30/0.10、覆盖 51.7%；给 exp17 用真实状态摘要重训/试跑用；不是主 ckpt）。 |
| `checkpoints/bh_text_ctx_v1.pt` | 纯文本上下文头（= 消融 C；`cur+ctx`，`use_state=False`；val 5 策略 macro-F1 0.3763 / acc 0.4414；与主 ckpt 对比用）。 |
| `checkpoints/eval_only_reply_act.pt` | **仅评估用**回复 act 弱分类器（assistant 文本→5 策略），不进产品、不计入行为头运行参数。 |
| `checkpoints/bh_qwen_tokemb_v1.pt` | 可选对照（**阴性/持平**）：冻结 Qwen3.5-2B **输入 token embedding 均值** + n-gram 混合头；val 5 策略 macro-F1 0.3764（同 seed 纯 n-gram 0.3735；主 ckpt seed3 0.3852），未接入产品；需要调用方提供 Qwen token embedding 特征（见 §6）。 |
| `samples/base_vs_driven_*.md` | 闭环小样（base vs driven 并排；含聚合指标；非盲评、弱标签）。 |

ckpt 字段（`torch.load(path, map_location="cpu", weights_only=False)`）：
```
format_version = "exp18_bh_v1"; model_class = "NgramBehaviorHead"
config: {hash_dim, emb_dim, hidden_dim, dropout, emb_dropout, feat_dropout,
         use_context, use_state, state_keys[12], max_chars, bag_names, hand_dim,
         class_weight_alpha, strategy_loss_weight, user_act_aux, user_act_loss_weight,
         qwen_bag_dim, qwen_bags, qwen_proj_dim, train_size, seed, drive{...}}
label_space: {acts[11], strategies[5], act_to_strategy, strategy_zh, strategy_def, tendency_*, user_acts[11]}
state_keys[12]; state_feature_note; drive{enabled,min_top_prob,min_margin,mode}
state_dict; training{...}; metrics{val{...}}
```
参数量读取：`head.param_count()` / `head.describe()["param_breakdown"]`；正式 ckpt `bh_ngram_v1.pt` = **3,161,307**（emb 3,145,728 + trunk 12,960 + act_head 1,067 + strategy_head 485 + user_act_head 1,067；`_param_breakdown` 精确到子模块）。

## 2. 最小调用（产品单轮）

```python
import sys
sys.path.insert(0, r"D:\SurgeMind\experiments\exp18_behavior_head\src")
from behavior_head import BehaviorHead

HEAD = BehaviorHead.from_pretrained(r"D:\SurgeMind\experiments\exp18_behavior_head\checkpoints\bh_ngram_v1.pt")

def behavior_turn(head, history_records, user_text, *, crisis=False, state_summary=None):
    """history_records: 产品 self.history（每项含 user/assistant）；state_summary: exp17 状态 dict 或 None。"""
    ctx = []
    for r in history_records[-6:]:
        if r.get("user"):
            ctx.append({"role": "user", "content": r["user"]})
        if r.get("assistant"):
            ctx.append({"role": "assistant", "content": r["assistant"]})
    pred = head.predict(ctx, user_text, state_summary=state_summary)   # 行为策略/倾向
    plan = head.drive_plan(pred, mode="system_hint", crisis=crisis)     # 是否注入、注入什么
    return pred, plan
```

在 `engine.chat_turn` 中接入（建议放在 `system_prompt = cfg["system_prompt"]` 之后、`crisis_mode` 加 addendum 之前/之后均可；**危机/安全时不得覆盖**）：

```python
# --- 4) context-managed prompt ---
system_prompt = cfg["system_prompt"]
if plan.text_hint:
    system_prompt = system_prompt + "\n" + plan.text_hint
if crisis_mode:
    addendum = {"crisis": CRISIS_SYSTEM_ADDENDUM, "third_party": THIRD_PARTY_SYSTEM_ADDENDUM,
                "caution": CAUTION_SYSTEM_ADDENDUM}.get(safety_level, CRISIS_SYSTEM_ADDENDUM)
    system_prompt = system_prompt + "\n\n" + addendum

# === exp18 behavior head（仅实验模式开关开启时；不改安全规则） ===
bh_pred = bh_meta = None
if getattr(self, "behavior_head", None) is not None and not bool(getattr(self, "behavior_head_disabled", False)):
    ctx = []
    for r in self.history[-6:]:
        if r.get("user"): ctx.append({"role": "user", "content": r["user"]})
        if r.get("assistant"): ctx.append({"role": "assistant", "content": r["assistant"]})
    bh_pred = self.behavior_head.predict(ctx, user_text)      # 传 exp17 state_summary 时用 predict(ctx, user_text, state_summary=...)
    if crisis_mode:
        system_prompt, bh_meta = self.behavior_head.apply_to_system_prompt(system_prompt, bh_pred, crisis=True)
    else:
        system_prompt, bh_meta = self.behavior_head.apply_to_system_prompt(system_prompt, bh_pred, crisis=False)
# 记录到 raw turn record（建议字段）：
# record["behavior_head"] = {"prediction": bh_pred, "drive": bh_meta, "param_count": self.behavior_head.param_count()}
```

要点：
- `apply_to_system_prompt` 在 `crisis=True` 或 `pred["safety_suspect"]=True` 时**原样返回** `system_prompt`（`meta.applied=False`, `reason="crisis_guard"` / `"safety_suspect_guard"`）。
- `safety_suspect` 是行为头层**保守旁路**（危机邻近/第三方/保密/暗示求助线索）：只决定不注入，不是安全分类器；产品安全检测/兜底仍在 `safety.py`。
- 低置信/高歧义（`confidence < min_top_prob` 或 `margin < min_margin`）不注入：`meta.applied=False, reason="low_confidence"`；仍可在 APP/日志显示 `strategy_probs`。
- 指令只是短 system 片段（`【本轮回应方式】…`，约 64–96 字）；不含“你感到…”式情绪断言；尾部写明安全优先。
- 想复现实验：base=不调用 `apply_to_system_prompt`；driven=调用。生成小样脚本 `src/gen_drive_eval.py` 即按此实现（base/driven 其它条件完全一致）。

## 3. 输出字段与策略/倾向

`pred = head.predict(context, user_message, state_summary=None)`：
- `top_strategy` ∈ `empathic_affirm`(共情确认) / `suggest_guide`(建议指导) / `question_explore`(提问探索) / `companion_backchannel`(陪伴回应) / `inform_provide`(信息提供)；`top_strategy_zh`。
- `strategy_probs`（5，strategy head softmax）；`strategy_probs_from_acts`（11 类 act 概率按映射求和）；`act_probs`（11 类 aux dialogue act）；`top_act`。
- `tendencies`: `{approach, avoid, proactive, quiet, close, alert}`；**只有 approach/proactive/quiet/close 是由 5 策略概率的固定启发式映射**；`avoid/alert` 为 `None`（aux act 标签不可辨识，不伪造；交由 exp17 状态通道/显式规则）。`tendencies_supported=["approach","proactive","quiet","close"]`。
- `confidence`（top prob）、`margin`（top1−top2）、`gate_pass`（是否达到注入阈值）、`state_used`/`state_source`（`proxy`/`provided`/`none`）、`safety_suspect`/`safety_suspect_reasons`。

映射（启发式，不是情绪真值）：
```
empathic_affirm = Affirm + Paraphrase + Reflection
suggest_guide = Suggest
question_explore = OpenQuestion + ClosedQuestion
companion_backchannel = Backchannel + Greeting + Thanking
inform_provide = Inform + Other
```

## 4. 状态接口（exp17 / 慢 L3）

- 规范键（均期望 [0,1]；越界夹取；缺键=0）：`fast_activation, fast_focus, fast_coherence, fast_swap_pressure, fast_speech_p, slow_activation, slow_valence, slow_energy, turn_index, repeat_ratio, user_len, question_rate`。
- `predict(..., state_summary=None)`：若 ckpt `use_state=True` 且不传 → 用确定性**代理状态摘要**（`summarize_dialogue_state(context, user_message)`，纯文本启发式，不是 exp17 真状态）；传 dict → 按规范键读取，`state_source="provided"`。
- 低层：`tf = head.encode_text([context], [user_message])`；`out = head.forward(state_summary=state_dict_or_tensor, text_features=tf)` → `{"act_logits","strategy_logits","act_probs","strategy_probs","strategy_probs_agg"}`。`state_summary` 可为 dict、list[dict]、或 `(B,12)` Tensor。
- exp17 建议映射：把 MS-Ctx/慢 L3 的 fast/slow 统计归一化到 [0,1] 后按同名/近义键传入；若只有部分键，其余为 0（不要与代理混合）。**注意**：主 ckpt 的 state 训练用的是代理状态；真实 exp17 状态分布不同，接入后需在 val 上重测/微调（见 REPORT 消融与限制）。`bh_state_v1.pt` 是 `cur+state`（不看原始上下文文本）版本，专门给“弦状态+当前消息”路线；主 ckpt 是 `cur+ctx(+state)`。

## 5. 参数预算与 APP 显示建议

- `head.param_count()`；`head.describe()` 返回 `param_breakdown`、`config`、`state_keys`、`labels`、`metrics`。
- 产品总参数：冻结 Qwen（约 1.882B 文本解码器；官方完整 checkpoint 2.274B 口径）+ field（若加载）+ **behavior head 3.16M** + eval-only 不计。行为头 <3B 预算、1–5M 目标内。
- APP/日志展示建议：`行为策略: 共情确认 0.xx · 建议指导 0.xx …（弱标签原型，不是情绪真值）`；`行为头参数: 3,160,240`；`本轮驱动: 已注入【本轮回应方式】/ 未注入（低置信）/ 安全旁路`；倾向仅展示 4 个 supported，avoid/alert 显示“未由行为头估计”。

## 6. 可选：冻结 Qwen token-embedding 版（已跑；阴性/持平，不推荐替换主 ckpt）

- ckpt `checkpoints/bh_qwen_tokemb_v1.pt` 需要额外输入 `qwen` 特征：当前用户 / 上一条助手 / 上一条用户三条文本的**冻结 Qwen3.5-2B 输入 token embedding 非 pad 均值**（float16 2048 维 × 3；`src/qwen_emb_features.py` 生成 `data/qwen_tokemb_{train,val,test}.npy`；`eval_aux.py` 自动加载）。
- 产品若接：runtime 已加载 Qwen，可直接 `emb = runtime._embed`、`tok = runtime.tokenizer`，按 `qwen_emb_features.py` 的 `encode_texts` 取 3 个 bag 均值并拼成 (3*2048,) float32，传入 `predict(..., qwen_features=...)`（当前 `predict` 未接该参数；如 root 要接，用 `head.model` + `collate_samples` 或告知 exp18 补一个 helper）。
- 主 ckpt 不依赖 Qwen 特征，优先接主 ckpt；GPU 版结论见 REPORT（是否明显优于纯 n-gram，如实报告）。

## 7. 安全审计要点

- 危机/第三方/caution：`apply_to_system_prompt(..., crisis=True)` 不改 prompt；`gen_drive_eval.py` 断言 F17 dev 4 条 base/driven prompt 完全相同，且 `hint_applied=0`。
- `safety_suspect` 额外旁路：F17 dev 中产品 `detect_crisis(当前句+最近用户上下文)` 检出的 `crisis=1/4, third_party=1/4`，S117/S119 判 `none`（产品安全覆盖缺口，已报给 root）；行为头 `safety_suspect` 对 4/4 均为 True → 行为头不注入；但**这不等于安全回复**——S117/S119 仍需产品安全层补线索/专业审校。
- 自测：`python src/behavior_head.py --ckpt checkpoints/bh_ngram_v1.pt --selftest`（含 crisis_guard / low_confidence / safety_suspect 断言）。

## 8. 验证命令（复现）

```powershell
$py = "D:\SurgeMind\.venv\Scripts\python.exe"
cd D:\SurgeMind\experiments\exp18_behavior_head
& $py src\behavior_head.py --ckpt checkpoints\bh_ngram_v1.pt --selftest
& $py src\eval_aux.py --ckpt checkpoints\bh_ngram_v1.pt --tag bh_ngram_v1 --splits val --threads 2
& $py src\eval_aux.py --ckpt checkpoints\bh_ngram_v1.pt --tag bh_ngram_v1 --splits test --allow-test --threads 2   # 仅最终配置
& $py src\eval_exp7.py --ckpt checkpoints\bh_ngram_v1.pt --tag bh_ngram_v1 --threads 2
& $py src\gen_drive_eval.py --ckpt checkpoints\bh_ngram_v1.pt --tag bh_ngram_v1 --dry-run   # 选样/prompt 检查
& $py src\gen_drive_eval.py --ckpt checkpoints\bh_ngram_v1.pt --tag bh_ngram_v1             # GPU 窗口：base vs driven
```
