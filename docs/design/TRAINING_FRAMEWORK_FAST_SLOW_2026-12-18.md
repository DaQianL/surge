# SurgeMind 训练框架与目标（fast 召回 / slow 语气·驱力·情绪）— 2026-12-18 22:42 暂停版

> 用户 22:41：“先搭建好训练框架和目标吧，暂停一下，今天先到这里吧明天继续。”
> 状态：**今日已暂停，无训练/评估/重 CPU 进程在跑；GPU 空闲（~0.4GB），free virtual ~16.6GB**。本文是明天开工的唯一总纲；角色边界以 `ARCHITECTURE_ROLES.md` 为准，冲突处以角色文档 + 用户 22:26/22:32 口径为准。错误记录/清理见 `CLEANUP_2026-12-18_WRONG_DIRECTION.md`、`CURRENT.md`。

> **23:02 用户最终顺序（最高优先，覆盖本文后面的明日步骤）**：**先完善快慢两根弦的涨落机制 → 训练两个或三个小 MLP → 用训练好的 MLP 反过来微调涨落机制 → 快速实现完整机制 → 再扩数据/参数 → 落地产品**。机器可读目标清单：**`TRAINING_OBJECTIVES_FAST_SLOW.yaml`**（P1/P2/P3/P4，含 MLP 接口/损失/禁用项/验收）；本节下方 §2/§3 作为各模块细节保留，执行顺序按 YAML：**先 P1 完善机制（不训 MLP），再 P2 训 2–3 个小 MLP（fast 召回头、slow soft-token 头、条件 integrator），再用 MLP 反调机制（P3），最后才扩数据/参数/产品（P4）**。不要把顺序做成“先训 MLP/先堆数据，再补机制”。

### 0.1 P1–P4 一页总览（详见 YAML）
- **P1 完善涨落机制（不训 MLP、不反传 Qwen）**：fast 场（消息驱动/输入 token 关联/幅度+慢迹+相位/冥想重合/再绑/覆盖/干扰/耐久/自主 tick/持久化）与 slow 黑盒（多 τ 慢状态/无消息自主慢涨落/惯性/事件响应/h_slow→K×2048 soft-token 接口/历史顺序敏感）；要把“无消息也演化、概率软约束、可重启、可观测”补齐。
- **P2 训练 2–3 个小 MLP（pilot 合计 10–15M）**：① fast 召回头（2–5M；a/assoc/s/age/attn→校准召回 p + 相关 token 包；BCE+ECE/Brier+覆盖+错历史；无 NLL）；② slow soft-token 输出头（6–10M；h_slow→K×2048；黑盒 Qwen 回复隐状态低秩/风格 + 内容泄漏对抗/正交 + 时间/历史；无手写标签/NLL）；③ 条件 integrator（direct 不够才立；5–20M，独立损失，不混入 fast/slow）。
- **P3 用训好的 MLP 反调涨落机制**：离线用召回校准/覆盖/D≫D_shuf 与 slow direct 语气/内容保持/泄漏探针做目标，小步调场参数（衰减/噪声/耦合/再绑/覆盖/侧抑制/swap/耐久；slow τ/惯性/噪声/映射）；2–3 轮机制↔MLP 闭环；运行时仍无 BP；不无限调参。
- **P4 扩数据/参数→落地**：机制闭环通过后再扩 fast 10–20M/上限30M、slow 12–20M、多 seed/长训、更多数据（+外部需拍板）；direct/ integrator 对照；产品旁路集成/回归/真机 smoke；不打包/开源、不换默认直到验证。

### 0.2 软闸门两极化规则（用户 23:04 补充；写入 YAML `soft_gate_polarization`）
- **仍然是软闸门，不设硬阈值/硬截断/硬抢占**；但概率要**两极拉开**：该想起来的接近 1、不该想起来的接近 0，减少中概率“碰巧”被召回/串台；消息优先级也是高概率偏置而非 100% 硬保证。
- 做法：保留 **raw_p**（用于 ECE/Brier/reliability 校准报告）+ **effective_gate = σ(gain·logit(raw_p))** 或低温 softmax（gain 2–4/τ 0.3–0.6 起，P3 可调）；**锐化只改分布不改排序**，真正分开靠对比/margin 负例（错历史、old_fact、干扰、无关 token）+ 轻量中段抑制/熵正则；soft top-k/soft 采样；不 clip、不硬切。
- 验收方向：high-conf（p≤.1 或 ≥.9）占比 ≥85%、中间带 [.3,.7] <10%（pilot 先看降幅；不是靠裁剪制造）；**raw 校准不得变差**；wrong/old_fact 高置信率↓、bundle precision↑、D vs D_shuf 差↑/输出相同率↓；中段错误 token 不进包；slow gate 在“该影响语气→1 / 不该改内容→0”两极；不因锐化隐藏泄漏。
- 指标加：p/gate 直方图、high-conf%/mid-band%/熵（raw/effective）、幅度/关联分箱召回率（全量与 high-conf 分开）、校准、false-positive/crosstalk、消息 vs 冥想竞争分布。

## 0. 一天复盘：为什么重来
- 旧 fast（exp15/26）：训成“历史编码器→cross-attn→soft prefix→reply NLL”的适配器，D≈D_shuf、probes 0/35、首句答错 → **学的是接话风格，不是召回**；exp26 扩到 10.86M 也负结果。
- 旧 slow（exp19/23/27）：reply NLL+fact/state-probe/shuf-NLL → 变成“内容/回答前缀适配器”，不是语气/驱力/情绪；exp27 已停训（仅留错误文物 ckpt/日志）。
- 旧 behavior（exp18/28）：当前文本→策略分类，应改为 slow 状态/驱力→行为读出；exp28 暂定、数据保留。
- 手写场（field_real/sparse）、exp22/24 的换手/再绑/覆盖/抑制/耐久是**关联与遗忘的机制素材**，不是完整 fast/slow；保留。
- 旧数据/负结果不删，产品默认不换；不拿旧 NLL/内容结果当新角色达标。

## 1. 角色与总原则（全架构内部无硬约束，只有概率/权重高低）
| 模块 | 职责 | 输入 → 输出 | 训练主目标（不允许串） |
|---|---|---|---|
| 底座 Qwen3.5-2B（冻结） | 说话、造词、组句、推理 | 当前消息 + fast 召回包 + slow 语气/驱力条件（+行为读出） → 回复 | 不训练；不背记忆/情绪；不参与 fast/slow 反传 |
| **fast（快场/召回器）** | 消息或冥想时按输入 token 关联度+幅度+注意力召回 token 及相关词包 | 消息/历史条目/冥想 → 场节点幅度 a、慢迹 s、关联 assoc、召回概率 p、召回包权重/embedding | **只训召回**：BCE/校准/覆盖/错历史对比/关联与幅度关系；**不训 reply NLL、不生成语气/句子** |
| **slow（慢状态/驱力）** | 语气、底层欲望/驱力、情绪、关系/张力慢变量 | 逐轮交互/弱特征 → 低维 tone/drive state（10d）+ 行为/tone 头 + 转移预测 | 弱 tone/affect/behavior 标签 + 时间连续性/惯性 + 历史敏感；**不训 reply NLL/fact/内容** |
| **behavior/本能读出** | 由 slow 状态 + 情境读行为策略/回应方式 | slow state + context → 5 策略/11 act/门控 | 放 slow 侧后训；不是独立内容头 |
| **integrator（按需）** | 把 fast 召回包 + slow 条件整合成 Qwen 能用的输入 | 召回包+slow+当前 → token 上下文/soft prefix/调制 | **先 direct**；direct 不够才训；用下游利用损失；独立于 fast/slow |

**总原则**
1. 内部动力学全是软概率/权重，无硬阈值/必打断/100% 优先；用户消息只是高概率偏置；安全护栏、参数预算、外部审计是外部锚。
2. 说话/词句归底座；fast 只决定“想起哪些 token/相关包”；slow 只决定“此刻什么语气/驱力/情绪”；整合先让底座自己来。
3. 运行时无在线 BP、不训 Qwen/LoRA；实验 unfiltered（不做安全过滤）；test 封存；不写曲线公式；不打包/开源；不换产品默认直到验证。
4. 负结果保留；每项指标分“主/副”；校准/完整覆盖优先于 NLL；不拿 NLL/风格当内容成功。
5. 资源：GPU 单任务、CPU 单进程 O(1–2 线程)、内存闸门（free virtual <6–7GB 暂停重任务）；一次只跑一个重训练；不做并发大 CPU 数据任务。

## 2. FAST 训练框架：fast-field recall（exp30_fast_field_recall）
### 2.1 目的（唯一）
收到用户消息**或冥想时**，由场决定“哪些 token/相关词会被想起”，以概率召回并组成完整召回包，**喂给底座**；不负责组句/语气/整合。

### 2.2 模型/动力学（最小可验证版，CPU/GPU 均可）
- 场节点：对话内历史 token 类型/open 词表（当前构建 ~35.7k 行 tok_emb，N 节点 per item；以后可扩 512–2048/更大词表）；节点状态：快幅度 a、慢迹 s、相位 φ、recency/age；关联 C = 训练共现 C0 + 可学残差 ΔC；token embedding 表（Qwen 子词）用于输入匹配/输出包。
- 输入驱动：消息 token 匹配→drive ext；输入 token ↔ 节点关联度（cue_match/assoc）；关联/注意力耦合扩散；历史逐 turn drive；冥想 idle：无输入时靠关联重合/相位抬升（med）；幅度更新含衰减/软饱和/噪声；慢迹慢积分。**全部软概率，无硬阈值/top-k 硬切；软 top-k/采样按概率。**
- 召回头：`p_i = σ(MLP([a_i, assoc_i, s_i, match_i, age_i, attention_i]))`；关联/包注意力 `α_g ∝ α_cue · p`；输出：每 token p/a/assoc/attention、召回包权重/embedding、fact/alias/related 聚合。高幅/高输入关联→高召回，低幅→低召回。

### 2.3 数据与标签（当前 exp30 已建初版，需修泄漏后重跑）
- 来源：`exp25_corpus_plus/data/train_mix.jsonl`（120k 行；自然 72k+合成 48k）+ `synth_plus/train.jsonl`（48k）；field items：Stage A 短史单事实（~4.3k，含 age/name/pref/entity 等自建短史池 + synth_plus 短史），Stage B 长史/冲突/负例/干扰（~3.2k），natural（6k 采样）；dev 192；eval 冻结：probes35 / synth32 / natural96 / fact_long64（仅诊断）。
- 标签：fact+全部 aliases = 严格正（2×）；同句窗口/属性/时间/地点/关系词/gold 相关内容 = 相关正（1×）；old_fact/冲突旧值/干扰/其余 = 负；每行节点去重并保留 role/age。
- **泄漏修正（未完成，明天先做）**：初版 build 发现 **stage_a 与 probes 有 4 个 (current,gold) 完全同对、76 条共享 current 问法**；fact_long 与训练池 0 重叠；已重跑 build 剔除 pair/current 重复并进一步去同问法（stage_a 4380→~4300），但 rebuild 被暂停打断。**明天：重跑 build_field_items 并核 `pair_overlap_after={}`、`current_overlap_after={}` 对所有 eval（probes/synth/natural/fact_long）；有重叠的 eval 不进主判定。**
- 严禁：把 eval 的 current/fact/gold 用于训练；把 natural eval 当训练；不把 fact_long 污染口径与 exp15 Fast .619 比（历史污染已纠正）。

### 2.4 损失（只训召回；无 Qwen NLL）
- 主：per-token BCE（fact/alias 2×、related 1×、负类；pos_weight 适度、报告用原始概率）；**校准**（Brier/ECE；可加软标签/温度但报告原始）；**召回包覆盖** `-log(Σ_k α_g[k,i])` 对正 token（fact 2×/related 1×）+ 小权重负 mass 精确率；**错历史对比**（同 cue 换错 item 的场前向→p→0；不跑 Qwen）；可选轻量：幅度/关联分箱单调性惩罚（只作辅助，不能替代校准）。
- 不做的：reply NLL、Qwen NLL 主损、生成风格/语气、内容 fact-span、卡死 6×2048 tone/内容前缀训练。
- 训练：场+头（很小；~32k×2048 emb 表 ~270MB）；batch16，2500–3000 步（目标 ≤10min；CPU 若够快也可）；GPU 只用于 direct 阶段加载 Qwen；ckpt 存场/头+emb 映射。

### 2.5 评估（主/副）
- 主（场级，不跑 Qwen）：
  1. **幅度 a 分箱 → 实际召回率/被包纳入率**（单调：高幅高、低幅低；报分箱样本数/CI）；
  2. **输入关联 assoc/cue_match 分箱 → 召回率**；
  3. **召回概率校准**：ECE/Brier、reliability 曲线（p 分箱→实际正例率）、AUC/top1；
  4. **召回包完整度**：fact 命中、alias、related 覆盖、complete-cluster 率、包 precision/熵、包大小；
  5. **D vs D_shuf（错历史/错 item）**：p/关联/包配对差、输出相同率（应明显低于 own）；
  6. 冥想无输入自抬升：相关 token 幅度/召回率 vs 无关、随 idle tick 变化（软概率，无硬阈值）。
- 副/下游（direct integration，必须与 fast 指标分开报）：冻结 Qwen，显式 `eos_token_id=[248046,248044]`，probes35/synth32/natural96；对比 (a) 显式召回 token 上下文、(b) 召回包 soft prefix、oracle 正例包、C（无召回）、A（原文历史参考）；报 raw/首句/语义完整三口径 recall、fact 使用率、模板率、hit_max；**若 direct 差，只报“召回场指标 vs 底座直接整合边界”，不回头把 fast 改成 NLL 前缀适配器**。
- 判定：至少 probes/synth 的 **完整事实/相关覆盖与生成召回**明显优于旧 exp15（2/35、.156）且 D≫D_shuf；若场级好但 direct 差→问题在整合，进入 integrator 评估；若场级也不好→回退目标/标签/场设计。所有结果如实。

### 2.6 今日暂停时状态 & 明天步骤（fast-scale-v2）
- 已有：`exp30_fast_field_recall/{src/field_recall.py, field_eval_lib.py, build_field_items.py, train_field.py, data/tok_emb.npz, field_stage_a/b/natural/eval/dev.pkl, logs/}`；**未训练、未上卡、无 ckpt**；build 因泄漏修正正在重跑时被 pause kill。
- 明天顺序（约 30–40min）：
  1. 5min：重跑 build 去泄漏；核所有 eval overlap=0；`STATUS.md` 同步；
  2. 3–5min：bench 场训练步速/内存；
  3. 8–12min：train_field（2500–3000 步；batch16；保存场 ckpt/指标 JSONL）；
  4. 2–3min：场级评估（幅度/关联分箱、ECE/Brier、覆盖、D vs D_shuf、冥想抬升）；
  5. 6–8min：direct integration（显式上下文 / soft prefix / oracle/C/A，Qwen 冻结前向，probes+synth；先不做生成除非时间够；eos 显式）；
  6. 5min：REPORT/MANIFEST/STATUS；若 direct 差，写 integrator 最小方案（不直接训）。
- 停止条件：泄漏未清不训练；GPU peak >7.2GB/OOM 降载；free virtual <7GB 暂停；不跑 NLL。

## 3. SLOW 训练框架：slow-tone / drive / affect（exp31_slow_affect）

> **22:47 用户最新口径（覆盖本节 3.2–3.5 的手写标签方案）**：“slow 最好也用黑盒，别用显式手写标签了，而且产出的 token 能和底座对齐吗？” → **不再用 10 维手写 tone 词典/5 策略/11 act 弱标签作为 slow 训练目标或主评估**；改为黑盒 slow：冻结 Qwen 回复隐状态低秩/风格目标 + 内容泄漏对抗/正交瓶颈 + 时间连续性/顺序敏感 + LLM 教师/judge（可选）；输出 **K×2048 soft tokens（Qwen 输入 embedding 空间，直接拼前缀，天然对齐；可选 LM head→Qwen 词表硬 token 仅读出/对照）**；先 direct 注入测试，不行再独立 integrator。完整方案见 **`SLOW_BLACKBOX_AND_ALIGNMENT.md`**；本节保留作为旧手写版记录，明天按新文件做（`exp31_slow_affect` 手写标签草稿标 superseded，不开训）。以下 3.1 目的仍有效，3.2–3.5 的标签/损失/评估作废。
### 3.1 目的（唯一）
slow 只承载**语气、底层欲望/驱力、情绪、长期关系/张力**的慢变量；输出低维状态给底座/行为读出；**不背事实、不做内容召回、不生成回复**。

### 3.2 数据/弱标签（全部是弱代理，不是情绪真值）
- 主数据：`exp28_behavior_scale/data/labeled_{train,val,test}.jsonl`（312,193 / 5,730 / 6,030；aux_counseltraj unfiltered 5 策略/11 act 弱标签；val/test 与 exp18 逐行一致）；train 按 dialogue 分层 1/5 ≈60k（保留完整对话），val 全量；**test 封存，配置定后只评一次**；exp7 dev 68 仅零样本评估。
- 10 维弱 tone 标签（规则/词典启发式，从 assistant 回复文本生成；明确 weak proxy）：效价 valence、唤醒/张力 arousal、温暖 warmth、共情 empathy、引导/主导 guidance、探索/追问 exploration、克制/简洁 restraint、能量/活力 energy、直接/委婉 directness、自述/感受 self-disclosure。定义、词典/规则、标注噪声写入 DATA_CARD；后续可人工抽检校准。
- 不伪造“真实情绪标签”；不把弱标签当人类情绪读数；模型/报告注明。

### 3.3 模型（当前方案：CPU 可训，不依赖 Qwen 反传）
- `SlowAffectNet`：每消息 84 维轻特征（20 维长度/问号/人称/情绪/共情/建议/语气词等 + 64 桶 signed char-ngram 哈希；文本缓存，不存原文大张量）→ 编码 96；多时间尺度 gated 慢状态 K=10×32=320（τ 10 档 log-spaced 0.25–128 轮可学，τ 单独 lr×10）；输出 **10 维 tone/drive state** + 5 策略/11 act/10 tone 弱标签头 + next-state transition head；可部署约 0.6–1M；**无 reply NLL/content/fact/state-probe 内容目标**。以后可接冻结 Qwen 特征/6×2048 条件前缀（属 direct/integrator 阶段，不在本轮）。
- 训练数据组织：相邻轮 pair；train ~60k 行 ×3–4 epochs，batch 128–256 pairs/step；AdamW lr 1e-3 cosine；CPU 2 线程，内存 <1.5GB；目标 25–30min 包括特征/训练/评估。

### 3.4 损失（无内容/NLL）
- 策略 CE + act CE + 10 维 tone 弱标签 BCE/软回归（可加 weight/uncertainty）；
- **next-slow-state 自监督**（用下一轮特征/弱标签/状态预测）+ 状态惯性/平滑（相邻轮 Δ 小、事件时允许跳）+ 历史敏感（同 current 不同 history 应产生不同状态/预测；shuffled/zero 对照）；
- 轻正则；不做 fact/内容/生成/金回复 embedding；可加反向内容泄漏惩罚/瓶颈（见下）。

### 3.5 评估（主/副）
- 主：val（选 best）→ test 一次：5 策略/11 act 的 acc/macro-F1（per-class）+ 10 维 tone 弱标签 MAE/Pearson；**baselines**：多数类、cur-only 训练基线、无 slow/SlowZero（context 置零）、SlowShuf（跨行打乱 history）、+history；旧 exp18/exp28 数字仅作历史参考（口径注明）。
- 慢变量：状态 10 维与弱标签相关性；连续性/惯性/漂移；τ 是否学动/重排/塌缩；同 current 不同 history 的预测差；事件响应；长程（16–19 轮起；32–128 轮后续）。
- **内容泄漏反向探针（必须）**：slow state / 隐藏层不应显著预测 fact/gold 内容（优于 shuffled/current-text 的幅度要小）；若泄漏→加瓶颈/降维/对抗惩罚；确认 slow 只编码语气/驱力而非事实。
- exp7 dev 68 零样本；12–16 条样例表供人工复核（弱标签+状态维+预测）。
- 接口给后续 direct 语气测试：`slow_state` 10-d（维名/范围/定义）、`state_to_condition_text`（10 维→语气提示，未验证 Qwen 效果）、行为/tone 头；不改 product。
- 判定：若 slow 状态/头不优于 cur-only/无 slow 基线，或泄漏内容→如实负结果；不拿 NLL/PPL/内容当 slow 主指标。

### 3.6 今日暂停时状态 & 明天步骤（slow-scale）
- 已有：`exp27_slow_scale/ROLE_REALIGNMENT_DRAFT.md`（24KB 角色/标签/结构/评估草案）；exp31 目录尚未落盘；**未训练、无 ckpt**。
- 明天顺序（约 30min，CPU；与 fast GPU 并行但内存<1.5–2GB）：
  1. 5min：建 `exp31_slow_affect/`：PLAN/STATUS/DATA_CARD（10 维弱标签 rubrics + 规则/词典）；特征抽取脚本（60k train + full val；先不 test）；
  2. 5–8min：Small SlowAffectNet + training（3–4 epochs；CPU 2 线程）；保存中间/val 指标；
  3. 5min：val 评估 + baselines/消融（cur-only/no-slow/SlowZero/SlowShuf/+history）；内容泄漏反向探针；连续性/惯性/τ；
  4. 5min：test 一次 final（若时间/配置稳定）；exp7 dev 零样本；样例表；
  5. 5min：REPORT/MANIFEST/STATUS/接口（slow_state 10d + condition text 草案）；不改 product。
- 停止条件：内存 >1.5GB 降载；不加载/反传 Qwen（本轮）；如时间不足先交 val 结果 + 增量方案，不硬凑 test；不做内容/NLL 补救。

## 4. 整合（direct 先、integrator 后）— 明天不先做，等 fast 场/direct 结果
- **direct 测试（fast 侧）**：已包含在 §2.5 副：显式召回 token 上下文 / 召回包 soft prefix（+oracle 正例包/C/A），冻结 Qwen；看底座能否把召回用上（事实使用率、完整覆盖、D vs shuffled、模板/停止）。
- **slow 语气 direct（后续）**：把 10-d state/条件文本/小软条件直接给 Qwen；控制内容相同、只换 slow 状态，看语气/策略是否按预期变化（独立 judge + 人评小样）；若连 direct 都用不上→再考虑小条件映射；这属于整合，不污染 slow 训练目标。
- **integrator（按需独立实验 `exp32_integrator`）**：输入=召回包+slow 状态+当前消息；输出=底座可用前缀/调制（cross-attn/gated projector）；损失=下游利用/生成（NLL/事实覆盖/语气匹配）；评估增量 vs direct；**只有 direct 不够才训**；不把整合写回 fast/slow 的损失；不许用 integrator 的生成能力冒充 fast 召回。
- 判定：direct 已够→不加模块；direct 差→先归因（召回包质量、接口格式、底座忽略）；确实需要才训 integrator。

## 5. 行为/本能读出（后续，等 slow 有状态后）
- 由 slow 10-d/状态 + 情境 → 5 策略/11 act/门控；用 exp28 labeled 数据；当前 exp28 模型/数据保留但已暂定；不要再训“纯当前文本 n-gram 312k 扩容”当独立行为头。
- 评估：行为弱标签 + slow 状态耦合（同一 current 不同 slow→不同策略）+ 生成 tone/行为小样；F17 旁路/安全仍外部锚。

## 6. 明确“不做”的旧方向（避免明天又跑偏）
- 不训 fast 的历史编码器→prefix→reply NLL/风格适配器（exp15/26 老路）；不把 Qwen NLL 当 fast 主目标。
- 不训 slow 的 reply NLL/fact/内容前缀/state-probe 事实（exp19/23/27 老路）；slow 不背事实。
- 不让 slow/fast 代替底座组句/语气生成；不把 integrator 的 NLL 塞进 fast/slow。
- 不做硬阈值/硬抢占/“100% 消息优先”；内部全概率/软权重；安全/预算外部锚。
- 不在产品默认/APP 更换 ckpt；不打包/不开源；不写遗忘曲线公式；不拟合 Ebbinghaus；test 封存。
- 不删除错误记录；引用数据先查 MANIFEST/STATUS（exp25 exp_full_plus 大文件已清，使用 train_mix/synth_plus；exp26/27 训练集已清，重构见 CLEANUP）。

## 7. 明日开工清单（按顺序，先 fast 后 slow/整合）
1. **root**：确认资源（GPU 空、free virtual ≥8GB）；检查 `STATUS.md`；按本文启动。
2. **fast-scale-v2**（GPU 优先）：exp30 重跑去泄漏 → field 训练 → 场级指标 → direct integration（冻结 Qwen）→ REPORT/ckpt/STATUS；GPU 单任务；预计 30–40min。
3. **slow-scale**（CPU 并行，<1.5GB）：exp31 弱标签/特征 → SlowAffectNet 训练 → val/test/消融/泄漏探针 → REPORT/ckpt/接口；预计 25–30min。
4. **behavior-scale**（待命/轻量）：等 slow 状态接口出来后接行为读出；不抢 GPU/CPU。
5. **root**：收 fast 场指标 + direct 边界 + slow 结果；决定下一轮：a) 若 fast 场好/direct 好→扩数据/词表/长程；b) 若场好 direct 差→integrator 最小实验；c) 若 slow 弱/内容泄漏→调标签/状态；d) 更新 CURRENT/README；未达标准不接产品。
6. 可选（需用户拍板）：外部/通用语料扩容（fineweb 或更多外部对话）；人工盲评预算；drive 轴是否按产品/APP 角色定制；数据去污染全量扫描（exp25 PENDING）。

## 8. 关键路径/交付（明天用）
- fast：`experiments/exp30_fast_field_recall/`（`src/`、`data/`、`logs/`、待 ckpt/results/REPORT/STATUS）；本文 §2；角色 `ARCHITECTURE_ROLES.md`。
- slow：`experiments/exp31_slow_affect/`（待建；参考 exp27 `ROLE_REALIGNMENT_DRAFT.md` 与 exp28 `labeled_*`）；本文 §3。
- 数据：`exp25_corpus_plus/data/{train_mix.jsonl, synth_plus/train.jsonl}`（保留）；`exp28_behavior_scale/data/labeled_*.jsonl`（保留）；`exp29.../data/eval_*.jsonl`（小评估集）；exp7 dev 68；eval 冻结 probes35/synth32/natural96/fact_long64。
- 记录：`CURRENT.md`、`ARCHITECTURE_ROLES.md`、`CLEANUP_2026-12-18_WRONG_DIRECTION.md`、`ALIGNMENT_AUDIT_2026-12-18_2046.md`、`exp26/REPORT.md`、`exp27/ROLE_REALIGNMENT_DRAFT.md`。
