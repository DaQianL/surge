# exp31 — SlowAffect：slow 慢变量学语气/底层驱力/情绪/关系（训练框架与目标；**尚未训练**）

> ## ⚠️ SUPERSEDED（2026-12-18 22:47 用户新口径：slow 也黑盒、不用显式手写标签；输出 token 与底座对齐）
> 用户 22:47：“slow 最好也用黑盒，别用显式手写标签了，而且产出的 token 能和底座对齐吗？” → **本目录的手写 10 维 tone + 5 策略/11 act 训练方案作废/仅留草稿（superseded），不开训、不写更多手写标签代码、不生成 data/ckpt/results。** 新方案见 **`docs/design/SLOW_BLACKBOX_AND_ALIGNMENT.md`**（覆盖 `TRAINING_FRAMEWORK_FAST_SLOW_2026-12-18.md` §3 与本目录旧方案）；摘要与现场见本目录 **[`SUPERSEDED.md`](SUPERSEDED.md)**。明天新建 **`experiments/exp31_slow_blackbox/`** 最小 pilot（slow 黑盒状态→K×2048 soft tokens 直接对齐 Qwen 输入 embedding；冻结 Qwen 回复隐状态低秩/风格分量 + 内容泄漏对抗/正交 + 时间连续/顺序敏感 + 同 current 不同历史；direct 生成语气测试 + 独立 judge + 内容保持；无 reply NLL/fact/state-probe 内容/手写标签）。**本目录以下内容全部为旧稿/草稿记录，不得据此开训；今日继续暂停，无进程/无 GPU 占用；exp27 记录、product、封存 test 均未动。**

> 2026-12-18 22:41 用户：“今天先到这里，暂停训练；先搭建好训练框架和目标”。本目录 **只落盘框架/目标/代码骨架**，**未跑数据构建、未训练、未评估、未生成 ckpt、未占 GPU/未启动训练进程**。等 root 明确恢复后再按 `PLAN.md` §7 执行。
> 角色依据：`docs/design/ARCHITECTURE_ROLES.md`（用户 22:32：“说话造词组句是底座该干的事；语气、底层欲望、情绪是 slow 该干的事”）。旧 exp27 content 方向保持停训/历史记录，不覆盖、不引用其已删数据；不改 product；不读封存 test（exp28 aux test / exp7 test 均封存）；无 reply NLL / fact / 内容读出 / shuf-NLL / Qwen 反传 / 生成。

## 这是什么
`slow` 本体只输出**低维可解释 tone/drive 状态**（10 维弱代理：效价、唤醒/张力、温暖、共情、引导/主导、探索/追问、克制/简洁、能量/活力、直接/委婉、自述/感受）+ **行为/tone heads**（5 策略、11 act、10 tone）+ **next-state transition**；用 exp28 aux 弱标签 + 启发式弱 tone 标签训练；评估看弱标签 macro-F1/acc/MAE、慢状态惯性/连续性/历史敏感度、内容泄漏反向探针、exp7 dev 外部验收。**不背事实、不做内容召回、不生成、不训 Qwen。**

- 详细训练框架/目标/数据/损失/评估/明日步骤：**[`PLAN.md`](PLAN.md)**
- 当前状态/已完成/待做/恢复命令：**[`STATUS.md`](STATUS.md)**（给 root 的 3–5 行状态在顶部）
- 弱标签/特征/模型/runtime：`src/slow_affect.py`；数据构建：`src/build_features.py`；训练：`src/train_slow_affect.py`；评估：`src/eval_slow_affect.py`。

## 数据与弱标签（详见 PLAN §2–§3）
- 主数据：`exp28_behavior_scale/data/labeled_{train,val,test}.jsonl`（312,193 / 5,730 / 6,030；aux_counseltraj unfiltered；5 策略/11 act 合成弱标签）。**train 按 dialogue 哈希 1/5 抽样（约 62k；报告注明，不冒充全量）**；val 全量 5,730；test 6,030 封存只最终一次；exp7 dev 68 仅外部评估（test 52 永不读）。
- 弱 tone 10 维（启发式，从 assistant 回复文本规则/词表计算；**弱代理，不是情绪真值**）：`valence, arousal, warmth, empathy, guidance, exploration, restraint, energy, directness, self_disclosure`（定义/词表见 `src/slow_affect.py: tone_labels`、PLAN §3.2）。
- 输入特征：每条消息 84 维 = 20 维表面/affect 线索（长度/问号/感叹/人称/正负情绪/共情/安抚/建议/疑问/语气词/委婉/直接/省略号/role/强度/数字/社交/疲惫）+ 64 桶 signed char 2/3-gram 哈希；最近 10 条消息（context 9 + 当前 user）按文本缓存，不存原文字符张量；纯 CPU，无 Qwen。

## 模型 `SlowAffectNet`（`src/slow_affect.py`）
- 输入 84→128；**多时间尺度 gated 慢状态 12 通道 × 48 = 576**；τ 12 档 log-spaced **0.25–128 轮**可学（`log_tau` 单独 Adam group lr×10、eps 1e-10）；trunk 576→256；`tone_logits→sigmoid` 即 **10-d slow state 向量**；strategy 5 / act 11 heads 读 `[trunk,state]`；`next_h = h + Δ(h)` 用于 next-state 自监督。
- **668,422 参数**（实测；`model.describe()` 写入 ckpt；可在 `SlowAffectConfig` 放大）；CPU 2 线程可训；<1.5GB 内存；不需 GPU。
- 无 content decoder / fact head / Qwen 读出 / reply NLL / shuf-NLL / state-probe 内容目标。

## 接口（供后续 Qwen 语气条件/direct 测试）
```python
from slow_affect import SlowAffectRuntime, condition_text, TONE_DIMS
rt = SlowAffectRuntime.from_checkpoint("checkpoints/slow_affect_best.pt", device="cpu")
out = rt.predict([{"context": [{"role":"assistant","content":"..."}], "user": "..."}])
# out["state"] [N,10]; out["strategy_probs"] [N,5]; out["act_probs"] [N,11]; out["tone_probs"] [N,10]; out["h_flat"] [N,576]
print(condition_text(out["state"][0]))   # hand-written short tone hint (NOT validated on Qwen yet)
```
- `state` 10 维对应 `TONE_DIMS`，范围 [0,1]，是弱代理；可直接作后续 Qwen soft-condition/行为头输入候选；`condition_text` 为 hand-written 读出，**尚未在 Qwen 上验证**；exp31 不训练 Qwen、不做生成/语气 direct 结论。ckpt 自带 config/state_dict/heads/tau_report/弱标签说明。

## 评估（val；test 一次；详见 PLAN §6）
- 主指标：5 策略 acc/macro-F1、11 act acc/macro-F1、10 维弱 tone MAE/Pearson/F1@0.5、状态-弱标签相关/按策略均值/样例表。
- 对照/消融：多数类、**cur-only-trained**、SlowZero（推理 context 置零）、SlowShuf（context 跨行打乱）、+history；历史基线引 exp18（val 5 策略 macro-F1 .3852/acc .4382；test .3830/.4401）/exp28（不重跑）；exp7 dev 68（FAMILY_RULES；F17 安全门不计命中）。
- 连续性/惯性/漂移：相邻合法轮 h_cos/state_cos/drift、tone drift vs target、next-state 自监督、τ 学动/重排/塌缩；随机配对基线。
- 历史敏感度：同 `user_sha1` 不同 history 组的 state/tone/strategy 散度；+history vs SlowZero/SlowShuf/cur-only。
- 内容泄漏反向探针：slow state/hidden 预测 assistant 回复 hashed 内容包 R² / topic acc vs 多数（弱检查；无 fact-QA gold；不宣称零泄漏）。
- test 封存：val 定稿后 `--splits test --allow-test` 只跑一次；除非 root 另行决定，val 无增量则如实报负结果、不跑 test。

## 恢复命令（今天不执行）
```powershell
cd D:\SurgeMind\experiments\exp31_slow_affect
$py="D:\SurgeMind\.venv\Scripts\python.exe"; $env:PYTHONUTF8="1"; $env:PYTHONIOENCODING="utf-8"
& $py src\build_features.py --train-mod 5 --out-dir data
& $py src\train_slow_affect.py --tag main --out checkpoints\slow_affect_best.pt --epochs 4 --batch-anchors 128 --threads 2 --max-train-seconds 600
& $py src\train_slow_affect.py --tag curonly --out checkpoints\slow_affect_curonly.pt --cur-only --epochs 4 --batch-anchors 128 --threads 2 --max-train-seconds 600
& $py src\eval_slow_affect.py --ckpt checkpoints\slow_affect_best.pt --cur-only-ckpt checkpoints\slow_affect_curonly.pt --tag v1 --splits val --threads 2
& $py src\eval_slow_affect.py --ckpt checkpoints\slow_affect_best.pt --cur-only-ckpt checkpoints\slow_affect_curonly.pt --tag v1 --splits exp7dev --threads 2
# 仅 val 定稿后一次：
& $py src\eval_slow_affect.py --ckpt checkpoints\slow_affect_best.pt --cur-only-ckpt checkpoints\slow_affect_curonly.pt --tag v1 --splits test --allow-test --threads 2
```
> 当前 `data/`、`checkpoints/`、`results/`、`logs/` 尚未生成（今天只落盘框架/代码）；`REPORT.md`/`MANIFEST.json` 待实际训练/评估后写。样例/报告必须标注：弱标签噪声、train 1/5 子集、单 seed、无 Qwen direct 验证；不宣称真实情绪/欲望真值，不改 product，不读封存 test。
