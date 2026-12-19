# exp31_slow_blackbox — PLAN（P1 完成；P2 交接）

## 0. 当前状态
- **P1（2026-12-19 12:06–12:20）已完成 + 12:20 欠账/整弦耦合增补**：黑盒慢状态机制 + 慢涨落/自主 tick + soft gates + soft-token 对齐接口 + **slow_mod 六量（fast 整弦耦合接口）** + 历史/顺序/重启/τ/泄漏脚手架 + 诊断（含事件强度/多 τ 惯性/slow_mod）与单测 31/31；CPU-only，无训练、无 Qwen、无手写标签。结果见 `P1_MECHANISMS.md`（含 §6 欠账矩阵）、`README.md`、`results/`、`STATUS.md`。
- **P2 准备**：`P2_PLAN.md` 已写；`src/extract_qwen_features.py` 已写 + tokenizer-only dry-run 通过（**未加载 Qwen**）；等 fast P1 完成 + root ping 才上单 Qwen GPU（只前向/cache、<7.2GB）。
- 用户 23:02 顺序：**P1 完善快慢两根弦的涨落机制 → P2 训 2–3 个小 MLP → P3 用 MLP 反调机制 → P4 扩数据/参数/产品**。本目录只做 slow P1；fast P1 由 fast-scale-v2 并行；P2 需 GPU（Qwen 只前向/缓存，不反传/不训练）。
- 约束：不改 product、不删数据、不读封存 test、无手写 tone/策略/11act 标签作为 slow 目标、无 reply NLL/fact/state-probe 内容目标、无硬阈值/硬抢占（安全/预算/审计为外部锚）；soft gate 需两极化但不得靠 clip/硬切伪造。

## 1. P1 设计（已实现/已测）
### 1.1 状态与动力学（`src/slow_blackbox.py`）
- `h ∈ R^{12×64}=768`；τ 12 档 log-spaced 0.25–128 轮（`log_tau` 可学/可配；P1 未训练，仅梯度检查）。
- 消息事件 drive（占位 64-d 轻特征；接口支持 2048-d 冻结 Qwen 特征→固定 2048→64 投影）；惯性/衰减 + OU 慢涨落 + 软 L2 饱和（R=3，光滑 h·R/sqrt(R²+||h||²)，非 clip）。
- 无消息自主 tick：`quiet_idle`（衰减+小噪声+相位慢）、`meditation`（sin 相位自驱动 + 状态回馈 + 大噪声/快相位）、`auto`（由状态 energy/phase 自生成 `p_med`，软混合）；消息/安静/冥想/auto 全部 sigmoid 软权重（无硬 0/1 分支）；`n_messages` 仅消息事件增加。
- 持久化：state + `torch.Generator` 状态 + counters + last gate/mode 一起 save/load；同进程/新进程续跑完全一致（0.0）。

### 1.2 输出/对齐接口
- `state_vector` → 768-d L2 单位 `h_slow`；`state_summary` 暴露范数/energy/Δ/phase/模式权重/gate/τ。
- `soft_tokens` → `[K=6, 2048]` float32（Qwen 输入 embedding 空间；固定随机占位头，未训练；slot 范数 1、不塌缩、确定性）；`build_inputs_embeds` 2D/3D 注入协议（`[soft; text_embeds]` → `[K+L,2048]`，mask 全 1）；硬 token LM head 仅预留未实现。
- `soft gates`：tone 条件 gate + content 保持 gate；raw/effective（`σ(gain·logit)`，gain 默认 3、可配 2/3/4）；无 clip/硬切；`inject_scale=eff_tone·(1−0.5·eff_content)` 仅为候选软权重；gate 输入是状态量（event/energy/change/p_med）的未训练启发式，不是标签。

### 1.3 P1 诊断协议（`src/diagnose_p1.py`、`src/content_leak_scaffold.py`、`src/test_slow_blackbox.py`）
- 消息 8 事件轨迹；quiet/med/auto 各 24 ticks 自同一起点；同 current 不同历史 A/B/C、A 打乱、A 重复、零历史；重启（同进程+subprocess）；τ 梯度（dummy backward only，无 optimizer）；soft tokens/注入自检；gate raw/effective gain 2/3/4 + high-conf%/middle-band%/熵；合成占位内容话题泄漏探针（ridge + 正交化）。
- 验收对照 P1 acceptance（yaml）：无 Qwen 下自主演化/冥想/安静差异可测；τ 不塌缩；历史/打乱顺序有差；soft tokens 形状可注入；内容泄漏探针可跑；无训练/无 Qwen 反传；负结果记录。→ 均已满足，细节见 `P1_MECHANISMS.md`。

## 2. P2 交接（下一步；等 root GPU 窗口/指令）
### 2.1 P2 slow_soft_token_head（6–10M 可训练；pilot 总计 10–15M）
- 输入：对话历史/当前轮的**冻结 Qwen 特征**（Qwen 只前向/缓存，不反传）或轻特征；`h_slow` 黑盒慢状态；**不用手写 tone/策略标签**。
- 目标（按 yaml P2）：冻结 Qwen 回复隐状态（末层/末 token 或池化）低秩/风格分量；内容泄漏对抗/正交（GRL/正交投影/惩罚）；时间连续/惯性/next-state；顺序/历史对照；可选 LLM 教师/judge 黑盒偏好（内容锚）；**无 reply NLL/fact/state-probe 内容/手写标签**。
- 输出：`K×2048` soft tokens（K=4–8；Qwen input embedding 空间直接拼前缀）；可选 LM head→Qwen 词表硬 token 仅读出/对照；`h_slow` 内部状态。
- 指标：隐状态预测 vs 零/当前文本/打乱/cur-only；顺序/历史敏感；内容泄漏反向探针（不显著优于 shuffled/current-only）；direct 生成语气（同 current 不同历史 slow prefix vs zero/shuffled；独立 judge 盲评 + 内容保持 + 人评小样；模板率/长度/重复）；soft token 范数/最近邻/坍缩。
- 资源：Qwen 只前向（单进程串行/复用同一 Qwen 会话，不能双 Qwen 实例）；显存 <7.2GB；free virtual <6–7GB 暂停；先小数据 4k–20k 轮 pilot；test 封存。
- P1→P2 直接复用：`SlowBlackboxConfig`/`SlowBlackbox`（τ/惯性/噪声/事件/自主 tick/软界/持久化）、`light_features`/2048-d 投影接口、`build_inputs_embeds`、`content_leak_scaffold` 的 ridge/正交化、诊断脚本框架。
- P1 的已知问题（P2 必须处理）：① 内容泄漏严重（full-history 1.0）→ 加内容对抗/正交/低秩瓶颈，或输入先投影到风格子空间；② soft-token 头现在是固定随机占位→ P2 训练 6–10M 头（或状态编码+头）；③ gate 未训练、raw 未校准→ P2/P3 学习/校准 gate，并保持 soft（不靠 clip/硬切）；④ 输入目前是轻特征→ 真实 Qwen 2048-d 冻结特征需 GPU 缓存；⑤ 无 direct 语气效果证据。

### 2.2 P2 前先做（CPU/轻，若 root 允许）
- 真实对话文本（exp28/exp25 的对话，**不用其手写标签作 slow 目标**）上跑内容泄漏探针（合成 placeholder→真实文本；可先用 light features）；检查不同 τ/噪声/自驱动参数对泄漏/历史敏感/连续性的敏感性（P3 预调）；长轨迹（数百 tick）稳定性与漂移；多 seed；soft gate 权重网格（只在不看 test 的 val 上）。
- 与 fast-scale-v2 的接口对齐：fast 召回包/字段与 slow soft tokens 拼接顺序、占位、位置编码；direct 注入评测协议（固定 Qwen 采样/seed、显式 eos、内容保持/独立 judge/人评小样）待 root 统一。

## 3. 不在本轮（P1）范围
- 不训练任何 MLP/soft-token head/gate；不加载 Qwen；不生成；不改 product；不删数据/exp27 记录；不读封存 test；不写手写 tone/策略/11act 标签训练/评估；不宣称真实情绪/语气/意识/人类时间；不做 R 门控/FSRS/曲线。
