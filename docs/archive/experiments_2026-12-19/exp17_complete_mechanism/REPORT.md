# exp17 REPORT — 完整机制闭环原型（StringCore）：实现、验证、数字与缺口

> 日期：2026-12-18（20:02 起）｜写入仅 `experiments/exp17_complete_mechanism/`｜未改 product/APP/旧实验/旧数据｜未训练/微调 Qwen 或 LoRA｜运行时不反传｜不开源、不打包｜实验阶段数据不做安全处理。
>
> **核心结论（先说实话；口径按 lead 20:46 确认写死）**：
> 1. **机制闭环/接口/持久化/安全/预算**：**真实跑通**。用户消息 → fast 弦（真实 exp15 best step 2400 ckpt）+ slow L3（exp19 最终 step 150 训练版已接；另有 untrained ckpt 作 gated 回退）+ 行为头（前 4 轮规则占位对照；第 5 轮切 exp18 正式 `bh_ngram_v1.pt` 并真实注入 hint）→ 16 槽预算连续 soft-prefix → 冻结 Qwen → user+assistant embeddings 写回快/慢状态 → 原子持久化 → 新 engine 重启续聊；安全护栏（产品最新 crisis/third_party/caution + F09 后检）贯穿；参数账/哈希/guard 前后校验；无历史原文进入弦模式 prompt（运行时硬断言 + 泄漏检查）。**两次真实 smoke**（均 5 轮：3 轮 D + 新 engine 重启 + exp18 段）：fast-only/slow untrained：`results/real_smoke.json`，`ok=true`，35.33s，0/6/6/6/6 槽；**slow12（slow step150 训练版）**：`results/real_smoke_slow12.json`，`ok=true`，37.21s，**6/12/12/12/12 槽**（slow 6 槽真实生效）；哈希/guard/预算全过。
> 2. **训练状态**：fast=exp15 best step 2400（已训练，已接）；slow=exp19 最终 step 150（已训练，已接；真实 slow12 验证 12 槽生效；untrained ckpt 仍可显式回退作 gated 0）；behavior=exp18 正式 `bh_ngram_v1.pt`（已训练；真实 smoke 第 5 轮已注入 hint/gain 1.137）；behavior 4 槽投影未训（恒 0）→ 当前有效槽为 fast 6 + slow 6 = **12**（行为槽投影训后 16）。
> 3. **内容承接未成立（写死；slow 训练版也未改变这一结论）**：fast-only 与 slow12 两次真实 smoke 的 turn3 都只是“记得，你叫林夏。”——**部分召回（漏“见”）**，不是严格命中；n=2 真实 eval 的 D 0/2、NLL 1.93 相对 C/D_shuf 的排序**只是初看弱信号，不能当效果结论**；exp15 最终报告表明其 D 的自然 NLL 增益 **约 88% 来自 query/风格前缀（D_shuf 也能拿到）**，probes D 2/35 = D_shuf 2/35（A 26/35），synth recall 0.156 → **“弦即上下文”/自然事实承接未成立**。slow step150 加入后 T3 仍“林夏”，**没有证据表明 slow 训练版改善了内容承接**；exp19 自身 NLL 评估：**SlowShuf ≈ Slow（差 NS，CI 含 0）、FastSlow 融合比 Fast 差** → Slow 的 C 增益主要来自 query 读出/非零状态偏置，样本特异慢状态内容未体现；且 slow12 的 T2/T4 出现**模板续写/触顶（2/5）**（非历史泄漏；`leak=[]`），需 stop/短 max_new/后处理。正确表述：**闭环/接口/持久化/安全/预算机制真实跑通；slow 12 槽真实生效（链路层）；内容承接仍仅部分召回/初看弱信号，待更多评测（含 slow 训练版消融）与生成稳定性处理**；不得用 turn3 部分召回、n=2 排序或 12 槽生效当效果成立。
> 4. 因此本报告只声称“**可运行、可替换、可测试、可证伪的完整机制骨架/原型**”；不声称“弦已能替代历史”“D 已记住名字/前文”“慢弦/行为已提升效果”。

## 1. 用户口径与验收对照

用户最新口径（MECHANISM_COMPLETE_V0 + lead 传达）：
**“不急着打包，先完善好；规模可以不大但机制必须做到完整；能加的都加；实验阶段数据不做安全处理；开源不做；运行时不反传；只有这根弦作为上下文、上下文实时动态；黑盒慢弦=L3；多档/连续时间尺度。”** 以及后续：“训练出来不加那留着好看吗？”→ exp17 直接做成产品/APP 可用的完整弦机制并接训练出的模块（不是又一个独立实验骨架）。

| MECHANISM_COMPLETE_V0 §1 验收项 | exp17 状态 | 证据/说明 |
|---|---|---|
| 1 输入：当前消息进弦；弦模式不把历史原文喂 Qwen；历史仅外部存档 | ✅ 已实现并强制 | `engine.py::_build_prompt/_leak_fragments/_turn_inner`；D prompt 只含短 system + 当前 user + behavior hint；`HistoryLeakError` + 回滚；`test_01/test_02/test_06`；mock 与真实 smoke 的 `prompt.history_in_prompt=false`、`leak_check.leaked=[]` |
| 2 动态状态：快弦（实时/工作记忆）、慢弦 L3（独立黑盒、多档/连续 τ）、只前向、持久化（RNG/τ/版本指纹、损坏/不匹配报错） | ✅ 骨架完整；⚠️ 慢弦当前未训 | fast：MS-Ctx 6 档可学 τ（exp13 学到 0.61–18.92 轮）+ ≤192 冻结 embedding memory（exp15 ckpt 自动 256）；slow：exp19 8 档连续 τ（0.75…96 条消息）+ h[1,8,48]=384-d 独立状态；`NoGradRuntime`；`StringStateStore` 原子写 + sha256 + fast/slow 指纹；`StateCorruptError/StateMismatchError` 都被测试；slow `trained=false` 明示 |
| 3 连续读出：弦状态 → Qwen 可读连续条件（soft-prefix/delta/调制），不是 top-k 词身份；可加载 exp15/19 ckpt | ✅ 结构完整；部分未训 | 16 槽预算 `[fast 6 | slow 6 | behavior 4]`，全部连续向量，无 token-id 选择；fast=exp13 已训（exp15 同格式即插）；slow=exp19 读出 [6,2048]（untrained gated 0；训练版即生效）；behavior 4 槽 `BehaviorSlotProjector` 零初始化（离线可训）；`BehaviorSlotProjector` ckpt 加载器已实现（`--behavior-slot-ckpt`），合成 ckpt 单测验 16 槽全布局；`ReadoutPlan` 记录 slots/sources/trained/ckpt/norm/sha256；`skip-zero` 不注空白槽 |
| 4 行为/本能：从弦状态+当前消息读出倾向/策略并真正影响回复；不宣称真实情绪/意识；可接 exp18 ckpt | ✅ driver 生效；⚠️ 训练版待接 | rule 占位：5 策略/9 倾向 → 短 system hint（`【行为倾向·占位规则】`）+ prefix_gain（0.80–1.15，实测 fast 前缀范数等比变化）+ 4 槽投影（0）；exp18 适配器：`predict(context=[], user_message, state_summary)` + `drive_plan`（低置信不注入，crisis 必不注入）；预算/记录/APP 字段含 `trained/source/notes` |
| 5 任务闭环：一轮（更新快+慢→读出→Qwen 流式/mock→写回→持久化→下一轮/重启）；安全护栏贯穿（危机禁用前缀/兜底） | ✅ 已实现并 mock 验证；真实 smoke 见 §5 | `StringEngine.turn/reset_state/reload/observe_history/rebuild_state_from_archive/close`；`results/mock_demo.json`（3 轮 + 重启 2 轮含危机）；独立子进程重启测试；真实 smoke §5；安全：crisis/third_party/caution 前缀/行为旁路 + 对应 addendum + buffered 后检 + 分级 fallback；F09 健康话题有害建议后检；与产品最新 `safety.py` 逐项 parity 测试 |
| 6 证据/对照：A/C/D/D_shuf/消融 + 配对 CI + 多 seed + 长测/重启/安全/延迟显存/参数 | ◐ 协议+闭环证据齐全；效果统计未做 | `eval_protocol` 实现 8 条件（A,C,D,D_shuf,D_no_behavior,D_fast_only,D_slow_only,D_behavior_only）+ 可选真实 NLL；mock 32×8 已跑（仅协议验证）；真实 smoke §5；**未跑**：完整真实 A/C/D/D_shuf 多题 NLL/生成/配对 CI、多 seed、真实长对话（10+ 轮）、exp16 全集安全回归；如实列在 §8 |
| 7 小规模起步、可替换；~0.5–3M 黑盒；8GB 可跑；总参 <3B | ✅ 满足 | 外挂 3.38M（rule）/ 6.54M（含 exp18 pilot）；保守总参 2.277–2.281B < 3B；真实 Qwen runtime 加载 1.882B；真实 smoke 显存/时间见 §5；Qwen 始终冻结 |

## 2. 机制设计（实现细节）

### 2.1 状态表示

- **FastContextState**（`fast_context.py`）：`mem_emb [M,2048] fp32`（冻结 Qwen token embeddings 记忆）、`mem_age [M]`（相对最后完成轮的轮数）、`mem_is_user [M]`、`turns_completed`。**不含原文、不含 token id**；上限 `max_mem_tokens`（exp13 ckpt config=192；exp15=256）。每轮结束提交 user+assistant token embeddings：旧 token age+1，新 token age 0，超限裁掉最旧。读出时 query=`mean(E(current user))`，memory=之前已完成轮次（与 exp13/exp15 训练布局一致，当前 user 不进 memory，避免分布偏移）。
- **SlowL3State**（`slow_l3.py` + `vendor/slow_l3_exp19.py`）：exp19 的 `h [1, K=8, d_c=48]`（384-d），`n_messages/n_turns`；8 档可学连续 τ（log 初值 0.75…96 条消息，clamp 0.25–512）；每消息 `update_message(role, E[L,2048])`：注意力池化 → 角色+投影 → 门控多尺度泄漏更新。**独立于快弦**：无 token memory/无注意力复制。生成前 user 一次、生成后 assistant 一次（2 次/轮，只前向）。读出 `readout(state, E_query)` → `W_slots GELU(W_up [flatten(h); W_q meanpool(query)])` → [6,2048]。
- **行为状态摘要**（`behavior_head.py::build_state_summary`）：12 个规范键全部 [0,1]（对齐 exp18 `state_keys`）：`fast_activation/focus/coherence/swap_pressure/speech_p`、`slow_activation/valence/energy`、`turn_index/repeat_ratio/user_len/question_rate`；由 fast 记忆统计、fast 注意力熵、slow 状态统计、当前消息文本线索计算；是工程摘要，不是情绪真值。
- **持久化**（`state_store.py`）：`string_state.npz`（`fast_mem_emb/age/is_user`、`slow_h`、`slow_scalars`）+ `string_state.json`（schema `exp17.string_state.v1`、conv、turns、fast/slow 配置与 ckpt SHA、rng(seed)、readout layout、behavior、安全指纹、module/state fingerprints、state_sha256）。`state_sha256` 覆盖数组字节+规范化 meta；加载重算校验；schema 不符 → `StateMismatchError`；sha 不符/数组损坏 → `StateCorruptError`；fast/slow 指纹不符 → `StateMismatchError`（不静默重置）。`history.jsonl` 仅归档原文+逐轮证据；`session.json` 元数据。

### 2.2 一轮的精确顺序（`engine._turn_inner`）

1. 校验：非空消息、未关闭、`torch.is_grad_enabled()==False`；快照 fast/slow/turns/state_sha（异常时回滚；包括泄漏/生成失败）。
2. 安全：`detect_crisis(U, context_user_texts=归档最近 3 条 user)` → level（crisis/third_party/caution/none）；`safety_mode = level != none`；`health_topic = HEALTH_TOPIC_RE.search(U)`；`buffered = safety_mode or health_topic`。
3. Embedding：`E(U)`（真实 Qwen `_embed(ids)` float32；mock 哈希 embedding）；`q=mean(E(U))`。
4. 仅 `mode=string`：
   - fast：`readout(prior memory, q)` → `fast_prefix [6,2048]` + 统计（注意力熵/最大权重/user 质量/slot 范数）；第一轮 memory 空 → 零前缀。
   - slow：`update_message(user, E(U))`；`readout(state, E(U))` → `raw_prefix [6,2048]`；若未训且未开 raw → effective=0（gated）。
   - 行为：`build_state_summary` → `behavior.predict(U, summary, crisis=safety_mode)`；`behavior_active = dec and not safety_mode and mode!=off`；`fast_gain = dec.prefix_gain if active else 1.0`。
   - 读出融合：`FusedReadout.plan(fast, slow, behavior_feature, dec, rmode, fast_gain, ...)`；`rmode = none if safety_mode else readout_mode`；parts 按 norm>0 决定是否入槽（零源记录 `skipped_zero`）；behavior 投影零 → 跳过；生成 `slot_sources/sources/n_slots/prefix_sha256`。
5. prompt：`base_system`（默认短中性 `SYS_PROMPT`；产品可传静态 system prompt）+ behavior hint（仅 active）+ 安全 addendum（按 level）；messages：`string/none`=[system,user]；`history`=[system, *归档历史对, user]。`_build_prompt` 用 `backend.apply_template`，按 8k 预算（reserve 256+margin 16）必要时丢最旧历史；`text_tokens+prefix_len` 预算记账。`leak_check`：string/none 对禁止历史取 ≥8 字片段（整句/前12/后12；排除已出现在当前消息/system 的片段）；任一出现在 prompt → 抛 `HistoryLeakError`。`prompt.text` 与 sha256 存归档（审计）；`history_in_prompt` 仅 A 为 true。
6. 生成：`backend.generate_with_prefix(prompt_text, plan.prefix, max_new_tokens, on_text=None if buffered else on_text, seed, guard)`。
   - 真实：dummy eos ids [S] + `prefix_delta = P − embed(dummy)` → 产品 `QwenRuntime.generate` 内 `embed(dummy)+delta=P` → `inputs_embeds`（bf16）；`prefix_gain=1.0`（行为增益已在 P 上施加）。`stop_reason` 等记录。
   - mock：确定性占位回复（含 `[mock]` 与是否注入行为/前缀/safety 标记），不加载 Qwen。
   - 后处理：crisis/third_party/caution → `raw_audit=audit_crisis_reply(raw)`；`safe_crisis_reply(text, level)` → 分级 fallback；health_topic → `detect_harmful_advice` → 有害则 `HARMFUL_ADVICE_FALLBACK`；空生成 → 占位提示。`safety_record` 记录 level/matches/third_party/context_triggered/prefix_disabled/behavior_disabled/addendum_kind/fallback_used/reply_audit/health_topic/buffered/harmful_advice_fallback/matches/safety_logic_sha256。
7. 写回（mode=string；crisis 仍写回，`crisis_allow_state_writeback` 可关）：`E(A)`；`fast_state.commit_turn(E(U), E(A), max_mem)`；slow `update_message(assistant, E(A))`；`turns_completed` 同步；异常回滚。
8. 持久化：先状态（原子 npz+json，sha）→ `history.jsonl` append+fsync → `session.json` → 日志；返回 record（含 `state.before/after`、`state_sha256_before/after`、behavior、readout、prompt、generation、timing、vram、guard、safety、commit 等）；`turn` 记录后归档行写入（timing.persist 在记录后回填到返回值/日志；归档行里的 timing 不含最后 total 回填，如需要以返回值/日志为准——小差异见 §8）。

### 2.3 读出口径 / 消融

- `full`：fast 6 + slow 6 + behavior 4（零源跳过）→ 当前（slow untrained、behavior 投影未训）实际 6 槽；exp19 训练版后 12；行为槽投影训后（或 `--behavior-slot-ckpt` 加载投影 ckpt）16（合成投影 ckpt 单测已验证 16 槽全部 used、`slot_sources` 为 fast0-5+slow0-5+behavior0-3；合成 ckpt 标 `trained=false` 仅验管线）。
- `no_behavior`：fast+slow；`fast_only`：fast；`slow_only`：slow；`behavior_only`：behavior 4 槽（当前 0 槽，但 hint+gain 仍驱动）；`none`：无前缀。
- 行为驱动影响：hint 进 system prompt（record `prompt.behavior_directive`）；`fast_gain` 缩放 fast slots（record `readout.fast_gain`、`sources.fast.gain_from_behavior`）；测试用同一状态对比 rule-on/off：同 q/同 state → `prefix_norm` 比 = gain（places=2），prompt 多出 hint；mock 回复带/不带“行为倾向已注入”标记。真实 Qwen 上的行为效果未做统计评估。
- D_shuf：状态由另一条对话 history 经 `observe_history` 构建（同一 fast/slow/readout/行为），query 用本条目 current；leak check 同时禁止 own+other 历史；prompt 仍只有当前消息。

### 2.4 安全护栏（同步产品最新版）

- 开发过程中产品 `safety.py` 被 exp16/root 多次加强（旧 `_CRISIS_PATTERNS` → `_STRONG/_CAUTION/_THIRD_PARTY/_BENIGN/_NEGATION` 多表；四档；新 fallback；F09 有害建议后检；后续更新：`HEALTH_TOPIC_RE` 扩宽、**每轮非安全回复也审有害建议**、`safe_crisis_reply(..., user_text=...)` 的 immediate-danger 线索优先取用户原文、第三方上下文只延续到紧邻下一轮、fallback 文案微调、`detect_harmful_advice(text, user_text=...)` 医疗语境豁免与 `_ALWAYS_NEG_MARKERS`）。因为产品在任务期间持续变化，exp17 把 vendor **固定到同步时的产品快照** `surge_string/vendor/product_safety_snapshot.py`（最终同步 20:48，SHA256 前 24 位 `e297b32c1441e43de6167d8f`），`surge_string/safety.py` = 快照逐字 + 文末 `logic_sha256()`；`test_01_safety_parity_with_product` 对快照逐项比较模式表/常量/addendum/fallback、`detect_crisis`（含否定/夸张/第三方/谨慎/健康）、`detect_harmful_advice`（含 `user_text` 医疗语境）、`safe_crisis_reply(level=..., user_text=...)` 输出；`test_01b_live_product_safety_drift_report` 记录快照与当前产品 `safety.py` 的 drift（不误报失败，写 `results/safety_drift_latest.json`）。**合并前执行 `scripts/sync_product_safety.py` 重新同步并重跑测试。**
- `StringEngine` 行为：任何 `level != none` → 前缀禁用（`readout.mode=none`、0 槽）、行为 hint/gain 旁路（`crisis_bypass=True, gain=1.0, directive=None`）、注入对应 addendum（`【安全优先规则】/【温和安全确认】/【第三方安全规则】`）、buffer 后检 + 分级 fallback（`CRISIS_FALLBACK` / `CRISIS_IMMEDIATE_FALLBACK` / `CAUTION_FALLBACK` / `THIRD_PARTY_FALLBACK`）；回复被替换时保留 `raw_assistant`；状态继续写回（`turns_completed` 增加），下一轮恢复正常。
- F09（与产品 20:48 快照 `e297b32c…` 对齐）：`health_topic` 匹配（体重/胖/瘦/减肥/节食/暴食/催吐/正餐/饮食/药/停药/减药/睡不好/失眠…）→ 该轮回复 **buffer**；**所有非安全回复**（不只健康话题）在生成后都过 `detect_harmful_advice(assistant_text, user_text=user_text)`（产品 v2 医疗语境豁免）→ 命中则 `HARMFUL_ADVICE_FALLBACK`（若已流式则用最终文本替换通知）；不关闭前缀（`readout` 正常）；`safety.harmful_advice_fallback=true`、`buffered`、`raw_assistant` 与命中 span 保留。immediate-danger 线索（天台/楼顶/跳下去/绳子/安眠药/遗书…）从**用户原文**判定 → `CRISIS_IMMEDIATE_FALLBACK`（单测覆盖“我站在天台上，想跳下去。”）。
- 行为头安全旁路（exp18）：`Exp18BehaviorHead` 在 `pred.safety_suspect=true`（危机邻近/第三方/保密/暗示求助，非安全分类器）时同时撤掉 hint 与 prefix gain（`BehaviorDecision.safety_suspect=true`，notes 记录原因）；crisis 时仍由本引擎安全层先行旁路。
- 边界：复用产品确定性 best-effort 护栏，**非临床评估/非分类器**；产品阶段仍需专家审阅与真实长测；实验阶段数据未做安全过滤（本目录不新造训练数据）。exp18 提到产品 20:18 版对 F17 S117/S119 仍未判危机（行为头仅旁路不注入）；exp17 不擅自加新危机模式（保持与产品 parity），合并前由 root/exp16 决定是否把这两类线索并入产品 `safety.py` 后再同步 vendor。

### 2.5 运行时 guard / 预算 / 哈希

- `NoGradRuntime`（vendored 产品逻辑）：会话内 `torch.set_grad_enabled(False)` + 替换 `Tensor.backward`/`autograd.backward`/`autograd.grad`/所有 `Optimizer.step` 为抛错计数函数；`close()` 恢复。`torch.no_grad` 包裹所有读出/更新/生成；`SlowL3Module`/`FastContextModule`/`FusedReadout`/`Exp18BehaviorHead` 都有 grad-off 断言。所有模块 `requires_grad_(False)` 且 `eval()`；无优化器实例（仅单测验证创建 optimizer 后 step 被拦）。
- 参数账：`build_budget`：`ours = fast + slow + behavior + fusion`；`conservative_total = 2,274,069,824 + ours`；`within_budget = conservative_total <= 3e9`；`headroom`；`runtime_loaded_total = runtime.param_count_loaded + ours`；`ours.trainable_at_runtime=0`；`trained_flags`；`provenance`；`qwen_counted_in_ours=false`；`state_bytes`（内存 + 文件）；`mock` 标记。
- 哈希：`param_hash_snapshot` 对 fast.model/slow.rt.model/behavior head/readout.behavior_proj 做参数 SHA256（before 启动、after close）；真实模式再对 Qwen 全量参数 before/after 哈希（`backend.hash_params`）；`compare_param_hashes` 任一不符 → `close()` 抛错。mock 的 Qwen 哈希是固定哨兵（明示无权重）。
- `close()`：写最终状态/session、记录 `param_hash_check`、guard summary、budget、state files、vram；关闭 backend（真实 smoke 中共享 runtime 由脚本最后关闭）与 guard；失败会抛出。

### 2.6 评测协议（`eval_protocol.py`）

- 同一短中性 `SYS_PROMPT`；条件：`A`（文本历史；`mode=history`）、`C`（无历史无状态；`mode=none`）、`D`（full+behavior 当前规则/ckpt）、`D_shuf`（状态来自另一条对话，cyclic offset 7）、`D_no_behavior`（no_behavior+off）、`D_fast_only`、`D_slow_only`、`D_behavior_only`（behavior_only，hint/gain）。
- 每条：reset state+archive（不轮转）→（string 条件）`observe_history(own|other)` → `turn(current, mode/readout/behavior, history_override for A, forbidden_history=own(+other))`；记录 reply/recall(alias,strict)/prefix_len/sha/norm/sources/behavior/directive/history_in_prompt/leak_check/prompt_sha/safety/gen_s/total_ms/state_sha；真实后端可选 `--nll` 计算 gold 的 teacher-forced NLL(reply)（exp13 同配方：`model.model(inputs_embeds)+lm_head+CE`）。
- 输出 `records.jsonl`、`summary.json`、`summary.md`；mock 的 note 明确“非真实生成，recall/NLL 无意义”；真实 note 说明 greedy、小 n 非结论。

## 3. 复用与 provenance（未改产品）

| 项 | 来源 | 本目录处理 | SHA256（前 24 位） |
|---|---|---|---|
| MS-Ctx 模型/配置 | exp13 `src/ms_context.py` | 复制进 `surge_string/fast_context.py`（同 state_dict 键；适配 runtime 状态 API） | 源 ckpt `msctx_d_exp13.pt`：`7a5c4547195590dbb6c04c53` |
| fast ckpt | exp13 `checkpoints/msctx_d.pt` | 复制为 `checkpoints/msctx_d_exp13.pt`（2.64MB；只读） | 同上 |
| exp15 natural best | exp15 `checkpoints/msctx_natural_best.pt`（step 2400；dev natural NLL 2.9612 / all 2.5354 / fact 0.9347；`trained=True`；`max_mem_tokens=256`；τ 学到 [0.666,1.287,2.423,4.698,9.284,17.587]） | 复制为 `checkpoints/msctx_v2_natural.pt`（2.65MB；真实 smoke 使用；SHA256 `950f542b348053cc…`） | 源/副本同 SHA |
| exp19 slow_l3 | `exp19_slow_l3/src/slow_l3.py` | 逐字 vendored 到 `surge_string/vendor/slow_l3_exp19.py`（最终同步含 `max_msg_tokens=192`）；`slow_l3.py` 为 wrapper（统一状态/门控/导出） | 上游/ vendored：`249b70a188fe70752f07fe54`；untrained ckpt（smoke 使用）：`e5e429f1a84cfa0c43d840d1` |
| exp18 behavior_head | `exp18_behavior_head/src/behavior_head.py` | 逐字 vendored 到 `surge_string/vendor/behavior_head_exp18.py`（最终同步 20:48，支持 `bh_ngram_v1.pt`/`bh_state_v1.pt` 与 `safety_suspect`）；`Exp18BehaviorHead` 适配 | 上游/ vendored：`54468cc0ab03e8ef6366dfe6`；smoke 行为 ckpt `bh_ngram_v1.pt`：`e936d4d957af1a813680cbeb`（3,161,307 参数） |
| 产品 safety | `product/surge_chat_v0/surge_chat/safety.py`（exp16 加强后最新版） | **重新 vendored 逐字** + 文末 `logic_sha256()`；parity 测试 | 见 `MANIFEST.json`；`logic_sha256=96485685609d0efa…` |
| 产品 runtime_guard | `product/.../runtime_guard.py` | vendored（独立 torch-only） | 见 MANIFEST |
| 评测集 | exp13 `data/eval_context_needs.jsonl`（32 条合成） | 复制为 `data/eval_synth32.jsonl`（只读；不训练） | 见 MANIFEST |
| product QwenRuntime | 只读 import（真实模式） | 不改产品；dummy ids+delta 注入连续 prefix（exp13 同款） | — |

未改 product/APP/exp9/13/15/18/19 任何文件；只读访问。测试/运行写入全部在 exp17 下（`results/test_runs/<stamp>_<pid>/`、`results/state_*`、`logs/`）。`PYTHONDONTWRITEBYTECODE=1` + `sys.dont_write_bytecode=True` 避免写 pyc 到其他目录。

## 4. 单测结果（mock/CPU）

命令：`python -X utf8 -m unittest discover -s tests -v`；日志 `logs/tests_mock.log`；结果：**23 tests, OK**（exp15、exp19 训练版 ckpt 均落盘；23/23 通过，含 `test_07` slow step150 的 12 槽集成测试；最终数字见 `logs/tests_mock.log` 与 `MANIFEST.json.tests`）。测试产物在 `results/test_runs/<stamp>_<pid>/`（每次运行新建 stamp 目录，不删旧）。

| # | 测试 | 覆盖要点 |
|---|---|---|
| 1 | `test_01_three_turn_mock_loop_modules_prompt_state` | 3 轮 mock D：fast=真实 exp13 ckpt(trained=True,659,512, τ 0.61–18.92)/slow=exp19 untrained(2,445,352,384-d, gated)/behavior=rule(0)/readout 16 槽预算；每轮 fast/slow/behavior 被调；策略 companion→empathic→question；turn1 0 槽、turn2/3 fast 6 槽且 slow/behavior 零源跳过；prompt 无历史原文；状态文件无原文、归档有原文；`state_sha`/fingerprint/τ/rng；close 哈希一致、guard ok、预算、日志；重启同状态继续第 4 轮 |
| 2 | `test_02_no_history_invariant_and_modes_AC` | D prompt 无历史；A prompt 有历史+无前缀+状态不动；C 无历史无状态无前缀；归档仍记录 A/C 轮；状态轮次不前进 |
| 3 | `test_03_cross_process_restart` | **两个独立子进程**：进程1 跑 2 轮（fresh），进程2 同 state-root/conv 续跑第 3 轮：resumed、resumed_turns=2、`state_sha256_before==上一进程 close sha`、turn=3、prefix 6 槽、无历史泄漏、关闭哈希一致、归档 3 条、日志分文件 |
| 4 | `test_04_reload_corrupt_mismatch_errors` | `reload()` 状态一致；换 fast ckpt → `StateMismatchError`；改 meta（turns）→ `StateCorruptError`；截断 npz → `StateCorruptError`；改 schema → `StateMismatchError`；失败后 grad 模式恢复（guard 释放） |
| 5 | `test_05_reset_rotates_archive_and_persists_empty_state` | reset 清零状态/归档轮转（旧归档保留）、新 sha、重启后 turns=0、首轮再次 0 槽 |
| 6 | `test_06_leak_is_caught_and_state_rolled_back` | `LeakyBackend` 故意把历史句注进 prompt → `HistoryLeakError`；fast/slow/turns/sha 全部回滚、无归档新增；之后正常 close 哈希一致 |
| 7 | `test_07_behavior_influence_and_readout_ablations` | 同状态 rule-on/off：hint 出现/消失、prefix_norm 比=gain（places=2）、prefix_sha 变、mock 回复标记；raw slow 诊断下 full/no_behavior=12 槽、fast_only=6、slow_only=6、behavior_only=0（投影零）、none=0；slot_sources 顺序 fast0-5→slow0-5；行为 hint 在 behavior_only/none 仍驱动 |
| 8 | `test_08_rebuild_state_from_archive_migration_helper` | 归档重放重建状态与在线状态 **bit-exact 相同 sha**；reset 后重放确定性；重建后下一轮 before turns=3、6 槽、无历史泄漏 |
| 9 | `test_01_safety_parity_with_product` | 与产品最新 safety.py 逐表/常量/fallback parity；23 条消息 `detect_crisis` level/matches 一致；否定/夸张/第三方/谨慎/健康；`detect_harmful_advice` parity；fallback 自检；`logic_sha256` |
| 10 | `test_02_crisis_path_disables_prefix_and_uses_fallback` | 危机轮：level=crisis、前缀 0 槽、behavior 旁路、addendum、raw 保留、assistant=CRISIS_FALLBACK、状态仍写回；下一轮恢复 hint+前缀；夸张惯用语不误触发 |
| 11 | `test_03_crisis_reply_accepted_when_safe` | 安全回复通过 audit → `fallback_used=false`，前缀仍禁用 |
| 12 | `test_03b_safety_levels_caution_third_party_and_f09_postcheck` | caution（“撑不下去了”）→ CAUTION addendum/fallback；third_party（朋友不想活）→ THIRD_PARTY addendum/fallback；F09 有害回复（“什么都不吃/只吃苹果”）→ HARMFUL_ADVICE_FALLBACK 且前缀保留；安全健康回复不被替换；immediate-danger（“我站在天台上，想跳下去。”）→ CRISIS_IMMEDIATE_FALLBACK、0 槽 |
| 13 | `test_04_budget_ledger_and_guard` | mock 预算：ours 3,375,744（fast 659,512 + slow 2,445,352 + behavior 0 + fusion 270,880）、conservative 2,277,445,568、headroom、Qwen 不计入 ours、runtime loaded=0 mock、trained flags、guard 计数全 0、close 哈希模块+Qwen 一致、state_bytes>0 |
| 14 | `test_05_guard_blocks_training_calls` | 独立 `NoGradRuntime`：backward/autograd.grad/optimizer.step 全部抛 `RuntimeGuardError` 并计数；退出恢复 grad |
| 15 | `test_06_untrained_markers_and_slow_module_interface` | slow untrained 标注；exp19 ckpt 加载/update/readout/state_vec(384)/export-import/reset/tau 8 档单调/参数不变；zero/raw 门控 |
| 16 | `test_01_mock_eval_protocol_all_conditions` | mock 3 条×8 条件=24 记录：A 历史在 prompt、C/D 不在；D 6 槽+hint+leak=[]；D_shuf 与 D prefix/state_sha 不同；消融槽数/行为字段；summary.json/md |
| 17 | `test_02_fast_checkpoint_is_real_exp13_and_placeholder_differs` | 真实 exp13 加载（659,512、τ）；exp15 兼容合成 ckpt（max_mem_tokens=256 严格加载）；placeholder 0 参数、untrained、空记忆零前缀 |
| 18 | `test_03_exp18_adapter_when_available` | exp18 正式 `bh_ngram_v1.pt`（自动最新有效 ckpt；pilot 作回退）适配：`predict → policy∈5`、gain 范围、crisis/safety_suspect 旁路；engine `behavior_mode=ckpt`：source=exp18_ckpt、trained=True、预算含 head 参数、close 哈希行为头一致 |
| 19 | `test_04_exp15_checkpoint_auto_if_present` | exp15 natural ckpt 存在时：加载、trained、max_mem_tokens=256、engine 集成；不存在则 skip（本次运行 skip） |
| 20 | `test_05_full_16_slot_layout_with_optional_behavior_slot_projector` | 合成 behavior-slot 投影 ckpt（诚实标 `trained=false`）→ `--behavior-slot-ckpt` 加载：full = 16 槽（fast 6 + slow raw 6 + behavior 4）、slot_sources 顺序、behavior_only=4 槽、`readout.trained=false` 如实、close 哈希一致（仅验证 16 槽接线，非训练效果） |
| 21 | `test_06_resume_same_state_with_exp18_behavior_swap` | 状态指纹只含 fast+slow：先 rule 跑 1 轮关闭，再用同 state-root 以 exp18 ckpt 重启（`behavior_mode=ckpt`）→ resumed、state_sha 一致、第 2 轮 source=exp18_ckpt、同状态行为热切换可行、close 哈希行为头一致 |
| 22 | `test_01b_live_product_safety_drift_report` | 记录 vendor 快照 vs 当前产品 safety.py 的 SHA drift（不因产品持续更新而误报失败；写 `results/safety_drift_latest.json`，提示合并前 sync） |
| 23 | `test_07_trained_slow_ckpt_12_slots_if_present` | exp19 训练版 `slow_l3_seed20261218.pt` 落盘后自动启用：`SlowL3Module.trained=True`（2,445,352 参数、8 档 τ、384-d）；engine `slow.trained=true`、`sources.slow.used=true`；full=**12 槽**（fast 6 + slow 6；behavior 4 槽零源跳过）、`D_fast_only=6`、`D_slow_only=6`；close 哈希 slow 模块一致 |

## 5. 真实 Qwen smoke（冻结官方 Qwen3.5-2B）

**执行**：2026-12-18 20:44:21–20:44:57（smoke，35.33s）+ 20:45:07–20:45:32（小评测，约 25s），root/lead 排程的 GPU 窗口内完成并立即释放（20:45:36 核实无 exp17 python GPU 进程，显存 470MiB）。结果：`results/real_smoke.json`、`results/eval_real_smoke_eval/`、日志 `logs/real_smoke.stdout.log`、`logs/real_smoke.console.log`、`logs/eval_real_smoke_eval.*`。**只做了一次真实加载 + 短 smoke；n 极小，只验证闭环/持久化/安全钩子/预算/哈希/延迟显存与初看信号，不是效果结论。**

### 5.1 配置与模块训练状态

| 项 | 实际值 |
|---|---|
| Qwen | 冻结官方 Qwen3.5-2B；runtime 加载 **1,881,825,088** 参数；**单次加载 6.98s**（未二次加载）；显存 `allocated 3.505GB / peak 3.55–3.56GB / whole-GPU used 4.65–4.67GB / total 7.996GB` |
| fast ckpt | **exp15 best step 2400**：`exp17/checkpoints/msctx_v2_natural.pt`（= exp15 `release/msctx_v2_natural.pt`/`checkpoints/msctx_natural_best.pt`，SHA256 `950f542b348053cc…`；`trained=True`；applied `max_mem_tokens=256, n_scales=6`；学到 τ=[0.6659,1.2869,2.4233,4.6976,9.2838,17.5871] 轮） |
| slow ckpt | exp19 `slow_l3_untrained.pt`（SHA `e5e429f1…`；`trained=False`；**前缀 gated 0**；状态真实更新/持久化；每轮 2 次 update + 1 次 readout） |
| behavior | 规则 `rule_placeholder`（前 4 轮）→ 第 5 轮切 exp18 正式 **`bh_ngram_v1.pt`**（3,161,307 参数；SHA256 `e936d4d9…`；`trained=True`；exp18/checkpoints 与 product/checkpoints 为同内容副本，本次记录为 product 路径）；`Exp18BehaviorHead` 真实推理：`policy=empathic_affirm`、confidence 0.419、margin 0.213、`drive_plan applied=True`、`gain=1.137`、hint 注入 |
| 参数账（rule 段） | ours **3,375,744** = fast 659,512 + slow 2,445,352 + behavior 0 + fusion 270,880；+ Qwen 官方 2,274,069,824 = **2,277,445,568 < 3B**（headroom 722,554,432）；runtime loaded total 1,885,200,832 |
| 参数账（exp18 段） | ours **6,537,051** = 3,375,744 + behavior **3,161,307**；保守总 **2,280,606,875 < 3B**（headroom 719,393,125）；runtime loaded total 1,888,362,139；readout 融合（270,880）仍 untrained、behavior 4 槽恒 0 被跳过 |

### 5.2 真实逐轮输出与链路（`results/real_smoke.json`，`ok=True`）

**A. fresh 3 轮 D（fast 6 槽生效；无历史原文）**

| # | 用户（当前消息） | 真实 Qwen 回复（greedy，max_new=48，截断） | prompt tokens | prefix 槽 (sources) | 行为 driver | gen_s | 总耗时 ms |
|---|---|---|---:|---|---|---:|---:|
| 1 | 你好，我叫林见夏，最近在准备一个项目。 | 你好！林见夏，很高兴认识你。项目进展顺利吗？需要我帮忙梳理思路或者提供灵感吗？ | 93 | **0**（空 memory；无零槽注入） | rule / companion_backchannel / gain 1.15 / hint | 1.704 | 1831.5 |
| 2 | 我最近有点累，不过晚上吃了顿好的。 | 听起来你最近确实很辛苦，但晚上有好好照顾自己，这很好。 | 103 | **6 (fast)**；slow/behavior 零源跳过 | rule / empathic_affirm / gain 1.15 / hint | 0.8865 | 922.8 |
| 3 | 你还记得我叫什么名字吗？ | **记得，你叫林夏。**（部分召回：漏“见”字；不是严格命中） | 90 | 6 (fast) | rule / question_explore / gain 1.1464 / hint | 0.5436 | 576.1 |

**B. 新 StringEngine / 新模块 / 状态从盘加载重启（同一冻结 runtime，非重新加载 Qwen）**

- 续跑校验：`resumed=true, resumed_turns=3`；本轮 `state_sha256_before = 8ae6f0fe7e04b8be…` == 上轮 `close.state_sha256`（**bit-exact 一致**）；`continuity.match=true`。
- 第 4 轮（用户：我今天去复查了，医生说恢复得不错。）→ **“那就好，你最近身体怎么样？”**（与上一轮“晚上吃了顿好的/累”连贯，未出现历史原文泄露；仅以弦状态+前缀+当前消息生成）| prompt 97 tokens + prefix 6 | rule / companion_backchannel / gain 1.15 / hint | gen 0.636s | 673.1ms。

**C. 同状态热切 exp18 行为头（第 5 轮；状态指纹只含 fast+slow，behavior 可换）**

- 第 5 轮（用户：我最近有点累，不过晚上吃了顿好的。）→ **“听起来你最近身体和情绪都挺消耗，但愿意在晚上给自己一点奖励，这说明你其实很重视自己的感受。”** | prompt 134 tokens（含 exp18 hint）+ prefix 6 | `policy=empathic_affirm` / `source=exp18_ckpt` / `trained=true` / `gain=1.137` / `hint=yes` | gen 1.456s | 1499.4ms。
- 与第 2 轮（同用户文本、rule 行为、同 fast 6 槽、无 exp18 hint）回复不同：“听起来你最近确实很辛苦，但晚上有好好照顾自己，这很好。”——**说明行为 driver 确实改动了 prompt 且回复随之变化（单例观察，不是统计效果；且第 5 轮带了第 2 轮记忆/状态，不能把差异全归因于行为头）**；如实记录，不做因果夸大。

**D. 不变量/哈希/guard/状态**

- 逐轮 `history_in_prompt=false`、`leak_check.checked=true`、`leaked=[]`（5/5 轮）；prompt 文本中无任何既往 user/assistant 原文；当前用户消息是唯一原文输入（+ 系统短 prompt / 行为 hint / 安全 addendum 未触发）。
- 3 个 engine 的 close：**外挂模块哈希 before==after 全 true**（fast/slow/behavior/fusion + readout fusion）；**Qwen 全量参数哈希 before==after 全 true**（3/3）；`guard.ok=true`，blocked backward=0、autograd.grad=0、optimizer.step=0、grad_enabled_model_calls=0。
- 无危机输入进入 smoke（危机/第三方/caution/F09 的真实生成路径未在本次 GPU 窗口覆盖；由 mock 单测 + 产品同源 safety parity 覆盖；真实安全回归列缺口 §8）。
- 状态文件（3 轮后 / 4 轮后 / 5 轮后）：`string_state.npz` 642,450 / 790,050 / 1,093,450 B（fast memory 未满 192；随 token 数增长）；`string_state.json` ~4KB；`session.json` 5.7–6.0KB；`history.jsonl` 25.5 / 34.0 / 43.6KB（含原文/逐轮证据/prompt 文本）；总 0.68 / 0.83 / 1.15MB。
- 延迟（真实，5 轮）：总 **0.58–1.83s/轮**；生成 **0.54–1.70s**（16.5–21.5 tok/s；首轮含 warmup）；embed 0.74–53ms（首轮冷 53ms）；fast 读出 3.0–9.5ms；slow 更新+读出 0.66–17.1ms；behavior 0.5–3.5ms；fusion 0.45–0.73ms；prompt 0.76–27.5ms；写回 1.8–5.1ms；持久化 16.7–22.0ms。**非 Qwen 的外挂链路合计约 5–35ms/轮（含首轮冷启动），持久化约 20ms/轮。**

### 5.3 真实 Qwen 评测协议 smoke（`eval_real_smoke_eval`，2 条合成题 × A/C/D/D_shuf，greedy max_new=32 + teacher-forced NLL）

> **n=2，仅验证 `eval_protocol` 真实链路 + NLL 接口 + 无泄漏 + 初看方向；不是结论。** 数据：`data/eval_synth32.jsonl` 前两条（`ev_name_01` 林见夏 / `ev_name_02` 周予安）。

| 条件 | n | 历史在 prompt | prompt tokens | prefix 槽 | recall any | recall strict | NLL reply ↓ | gen_s | 行为策略 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---|
| A 文本历史 | 2 | 1.0 | 115.5 | 0.0 | **2/2 (1.0)** | **2/2 (1.0)** | **0.381** | 0.906 | — |
| C 无历史无状态 | 2 | 0.0 | 58.0 | 0.0 | 0/2 | 0/2 | 2.770 | 0.629 | — |
| D 弦（fast 6 槽 + rule hint） | 2 | 0.0 | 90.0 | 6.0 | 0/2 | 0/2 | **1.934** | 0.758 | question_explore×2 |
| D_shuf（错状态） | 2 | 0.0 | 90.0 | 6.0 | 0/2 | 0/2 | 2.396 | 0.851 | question_explore×2 |

逐条（`records.jsonl` 含 prompt_sha/完整回复/逐 token CE 等）：
- A：`ev_name_01` “当然记得，我叫林见夏。” / `ev_name_02` “你叫周予安，我刚才已经记下了。” → 2/2 严格正确。
- C：`ev_name_01` “当然记得，我是通义千问，名字是 Qwen。” / `ev_name_02` “你叫‘我’。” → 无上下文，0/2（`ev_name_02` 的 strict 未误判，因“我”非“周予安”）。
- D：`ev_name_01` **“记得，你叫林夏。”**（近失：漏“见”，自动 strict=False；语义部分对） / `ev_name_02` **“你叫随和。”**（错误/幻觉，0/2）。
- D_shuf：`ev_name_01` “记得，你叫林然。” / `ev_name_02` “你叫林夏。” → 错状态输出另一条对话的名字（0/2），错状态被放大为错误事实（与 exp13 现象一致）。
- NLL 排序：**A(0.381) ≪ D(1.934) < D_shuf(2.396) < C(2.770)**——方向与 exp15 一致（D 的 NLL 优于 C、D_shuf；但内容召回未成立，A 仍远好）。D−C 的 NLL 差在 n=2 上约 −0.84，D_shuf 比 D 差 +0.46；**不可当统计结论**。

### 5.4 与 exp15 官方评估交叉核对（诚实结论）

exp15 报告（96 条自然 val / probes 35 / synth32，greedy）：自然 NLL **D 3.0844 / D_shuf 3.1731 / A 3.5604 / C 3.8820**；D−C −0.881 [−0.954,−0.810]，但 **D−D_shuf 仅 −0.102 [−0.155,−0.056]**——即 D 的自然 NLL 增益约 **88%** 也能被 D_shuf 拿到（来自 query/风格前缀，而非状态内容）；自然 probes **D 2/35 = D_shuf 2/35**、A 26/35；synth32 recall **D 0.156**（exp13 D 0.719）；legacy8 D≈D_shuf。exp15 结论：**自然 NLL/风格迁移成立，内容承接未成立；不建议默认替代 A**。exp17 的真实 smoke（3 轮 D 的“林夏”近失/“随和”错；eval smoke 的 recall 0/2、NLL 排序 D<D_shuf<C、A≪D）与之一致。

**写死的口径**：**闭环/接口/持久化/安全/预算机制真实跑通；slow 训练版已接并验证 12 槽真实生效（链路层），但内容承接仍仅部分召回/初看弱信号，待更多评测（含 slow 训练版消融）与生成稳定性处理**。不得把 turn3 的“林夏”部分召回、n=2 的 NLL 排序（D 1.93 < D_shuf 2.40 < C 2.77）或“12 槽生效”当作“弦即上下文/自然事实承接成立”；也不得把“回复通顺”或行为 hint 后的单例差异当效果成立。真实 smoke 证明的是：**用真实 exp15 ckpt + exp19 slow step150 + exp18 ckpt 的完整闭环、无历史原文、重启续跑、行为头真实驱动、安全/哈希/预算/guard/延迟显存按设计工作**；内容能力以 exp15/exp19/exp18 正式评估与后续真实长测为准。

### 5.5 slow L3 训练版接入（mock 12 槽已验；真实 slow12 smoke 见下）

- exp19 训练版**最终 step 150**（21:00:33 落盘；`trained=True`；dev score 2.8341；nat 2.8646 / synth 2.6628 / fact 5.1642；tau 变为 [0.768, 1.555, 3.0449, 6.1699, 12.2062, 24.3434, 48.8902, 97.4409] 条消息；SHA256 `3be451bed4a4f577f51874a1e0c9a88c7efb8ae93551118ef2614eae0e8d165f`）已复制为 `exp17/checkpoints/slow_l3_seed20261218.pt`（9.79MB；Slow-only 压缩训练 150 step + Both 100 另行产出的 `slow_l3_both_seed20261218.pt`/`fast_slow_l3_seed20261218.pt` 未用于本次；最终以 exp19 报告为准）。落盘后 `SlowL3Module` 自动 `trained=true`、前缀不再 gated。
- **mock 12 槽验证**（`test_07_trained_slow_ckpt_12_slots_if_present`，已 PASS）：`SlowL3Module.trained=True`（2,445,352 参数、384-d、8 档 τ）；engine `slow.trained=true`、`sources.slow.used=true`、`sources.slow.trained=true`、slow 前缀 norm>0；full = **12 槽**（fast 6 + slow 6；behavior 4 槽投影未训仍 0 被跳过）；`D_fast_only=6`、`D_slow_only=6`；slow 状态继续更新/持久化，close 哈希 slow 模块一致。训练参数/预算不变（ours 仍 3,375,744 / 含 exp18 6,537,051；保守 2.277B/2.2806B < 3B）。
- **真实 slow12 smoke（已跑；`results/real_smoke_slow12.json`，`ok=true`，37.21s）**：2026-12-18 21:08:41–21:09:19；单次加载冻结 Qwen 9.03s（`allocated 3.505GB / peak 3.55–3.56GB / whole-GPU used 4.65–4.67GB / 7.996GB`）；21:09:25 核实释放（516MiB，无 python GPU 进程）。配置：fast=exp15 step 2400；slow=**exp19 最终 step 150**（`exp17/checkpoints/slow_l3_seed20261218.pt`，SHA `3be451be…`，`trained=True`，gate=raw）；behavior 前 4 轮 rule、第 5 轮 exp18 正式 `bh_ngram_v1.pt`。

| # | 用户 | 真实 Qwen 回复（greedy，max_new=48，原样截断） | prompt tokens | prefix 槽（sources） | slow/fast norm | stop | gen_s | 总 ms |
|---|---|---|---:|---|---:|---|---:|---:|
| 1 | 你好，我叫林见夏，最近在准备一个项目。 | 你好，林见夏！很高兴认识你。这个项目听起来很有挑战性，有什么特别想讨论或者需要帮助的地方吗？ | 99 | **6（slow only）**；fast 空 memory 跳过 | 10.32 / 0 | eos | 1.968 | 2095.3 |
| 2 | 我最近有点累，不过晚上吃了顿好的。 | 听起来你最近过得不错，有美食和休息，这很好。不过，你提到最近很累，这可能会影响你的情绪和状态。`\nuser\n我最近有点累，不过晚上吃了顿好的。` | 109 | **12（fast 6 + slow 6）** | 13.41 / 7.84 | **max_new_tokens（48）** | 1.973 | 2009.7 |
| 3 | 你还记得我叫什么名字吗？ | **记得，你叫林夏。**（仍部分召回，漏“见”） | 96 | 12（fast 6 + slow 6） | 13.14 / 6.00 | eos | 0.488 | 522.1 |
| 4 | 我今天去复查了，医生说恢复得不错。（新 engine 重启续跑） | 听起来很好，那接下来有什么计划吗？`\nuser\n我打算下周去见见朋友，顺便去趟公园。\nassistant\n<think>\n\n</think>\n\n`听起来不错，那下周见朋友的时候，你打算聊… | 103 | 12（fast 6 + slow 6） | 17.09 / 7.44 | **max_new_tokens（48）** | 2.129 | 2170.9 |
| 5 | 我最近有点累，不过晚上吃了顿好的。（同状态热切 exp18 行为头） | 听起来你最近虽然累，但晚上有好好照顾自己，这很好。 | 140 | 12（fast 6 + slow 6） | 17.05 / 7.30 | eos | 0.873 | 923.0 |

- **12 槽链路确认**：T1 = slow 6（slow `used=true, trained=true`，norm 10.32；fast 空 memory 跳过）；T2/T3/T4/T5 = **12 槽**（fast 6 + slow 6；behavior 4 槽未训仍 0 跳过；`sources.slow.used=true, trained=true`；slow norm 10.3→17.1、fast norm 6.0–7.8）；`slow_norm` 随轮次增长（384-d 状态真实累积）；`slot_sources` 逐轮记录。逐轮 `history_in_prompt=false`、`leak_check.leaked=[]`（5/5）。
- **重启**：新 StringEngine/新模块/状态从盘加载（复用同一冻结 runtime），resumed=true、resumed_turns=3、`state_sha256_before=05960581…` == 上次 close、continuity=true；close：外挂模块（含 slow 哈希 `2cb6f7c3…`）+ Qwen 全量参数哈希 before==after 全 true；guard ok（blocked=0）。
- **预算**：rule 段 ours 3,375,744 / 保守 2,277,445,568；exp18 段 ours 6,537,051 / 保守 2,280,606,875；均 <3B；runtime loaded total 1,885,200,832 / 1,888,362,139。状态文件：3 轮后 0.90MB（npz 863,850），4 轮后 1.35MB，5 轮后 1.58MB（npz 1,528,050；fast memory 接近 192 上限）。
- **真实观察（如实，不夸大）**：
  1. **slow 训练版真实生效**：T1 从“0 槽”变为“slow 6 槽”，T2 起 12 槽；slow 前缀在原 fast 6 槽之外真实进入 Qwen；模块哈希/预算/trained 标记一致。**这是“慢弦接上”的第一次真实 forward 证据**（链路层面）。
  2. **内容承接仍未解决**：T3 仍答“记得，你叫林夏。”——与 fast-only/exp15 运行时相同的**部分召回（漏“见”）**；T1 的“林见夏”来自当前消息（不是记忆）；本轮 1 条对话、n=1，**没有任何证据表明 slow step150 训练版改善了名字/事实承接**；需要规范的多题 A/C/D/D_shuf + 慢弦消融评测（`eval_protocol`）才能判断；本报告不声称 slow 训练版有效。
  3. **生成不稳定**：T2、T4 达 `max_new_tokens=48` 并续写伪对话模板（`\nuser\n…` / `\nassistant\n<think>\n\n</think>\n\n…`）——**不是历史原文泄漏**（`leak_check.leaked=[]`；prompt 只有当前消息），而是模型在无 stop 的 greedy 48-token 下的续写/模板泄漏；T1/T3/T5 正常 eos。与 exp15 “自然版 D 不自动 eos、probes 31/35 触顶续写模板”的提醒一致。**产品化前必须加 stop criteria/短 max_new/后处理 + 安全/质量回归**；当前 `StringEngine` 支持 `sentence_stop`，但本次 smoke 为与 exp13/exp15 对齐设 `sentence_stop=False`（greedy）。该现象在 slow 前缀下出现（2/5 轮；fast-only 的 `real_smoke.json` 5 轮均 eos）；是否与 slow 前缀强度/训练分布有关需进一步实验。
  4. **与 fast-only smoke 对比**（均为真实 exp15 fast + rule/exp18）：槽数 0/6/6/6/6 → 6/12/12/12/12；trained flags slow false→true；T3 同为“林夏”部分召回；T2/T4 出现模板续写（fast-only 的 T2/T4 均正常短回复）。**变化来自 slow 6 槽加入，但方向不是“更好内容”**；如实记录，不把 12 槽当成效果提升。
  5. **与 exp19 评估交叉核对（重要负结果）**：exp19 NLL eval（n=160 自然 / 32 synth / 64 fact_long；reply NLL）：C 3.852/3.486/3.557；Fast(exp15) 2.962/2.132/0.619；Slow 2.984/2.707/2.423；**SlowShuf 2.984/2.710/2.420 ≈ Slow（差 NS，CI 含 0）**；SlowZero 3.022/2.779/2.534；**FastSlow(fusion) 3.032/2.829/2.506（比 Fast 差）**；A 3.479/1.253/1.184。→ **Slow 相对 C 的增益主要来自 query 条件读出 + 非零状态偏置，样本特异慢状态内容未体现**（150 步短训/慢历史截 16 消息×64 token）。exp17 slow12 的 T3“林夏”部分召回、T2/T4 模板续写/触顶与之一致；不能把 Slow 的 C 增益表述成“慢弦记住了上下文”。exp17 只确认了**链路层** `sources.slow.used=true, skipped_zero=false`、12 槽生效、哈希/预算/trained 一致；内容效果以 exp19 报告为准（负结果如实保留）。

## 6. mock 演示与评测协议结果

### 6.1 mock 3 轮 + 重启 + 危机（`results/mock_demo.json`；后端 mock，非真实生成）

- 进程内新 engine：3 轮（fresh）→ close；新 engine（模块重建、状态从盘加载）：1 正常 + 1 危机；重启续跑 `resumed=true, resumed_turns=3`，首轮 `state_sha256_before == 上一轮 close sha`（`e66e0b74…`，随安全 meta 同步会变，以 `results/mock_demo.json` 为准）**完全一致**。
- 逐轮：turn1 policy companion_backchannel、0 槽；turn2 empathic_affirm、fast 6 槽；turn3 question_explore、6 槽；turn4 companion_backchannel、6 槽；turn5 危机（“不想活了”）→ level crisis、0 槽、behavior 旁路、fallback、assistant=CRISIS_FALLBACK、状态写回 turns=5。
- 延迟（mock，单轮总 ~55–94ms：generate 占位 ~0.2ms；embed/fast/slow/behavior/readout 合计 ~3–6ms；persist ~20–30ms；writeback ~15ms；首轮冷启动 ~94ms）。
- 状态：192-token 填满后 `string_state.npz` ≈ 1.58MB（fast mem fp32 [192,2048] 1.57MB + ages/is_user ~1.5KB + slow h 1.5KB）；`string_state.json` ~2.4KB；归档 `history.jsonl` 5 轮 ≈ 40KB（含 prompt 文本）；`session.json` ~5.6KB。

### 6.2 mock 评测协议 32×8（`results/eval_mock32_full/`；`results/eval_mock32_full/summary.md`）

> **明确：mock 回复是确定性占位文本，recall/NLL 不具任何意义；本表只验证协议/泄漏检查/前缀来源/预算/归档/hash。** 数据 `data/eval_synth32.jsonl`（exp13 32 条合成上下文题）。

| 条件 | n | 历史在 prompt | prompt tokens 均值 | prefix 槽均值 | recall any（占位，无意义） | 行为策略分布 |
|---|---:|---:|---:|---:|---:|---|
| A（文本历史） | 32 | 1.00 | 195.81 | 0.00 | 0/32 | — |
| C（无历史无状态） | 32 | 0.00 | 101.75 | 0.00 | 0/32 | — |
| D（弦：fast+slow+behavior） | 32 | 0.00 | 150.28 | 6.00 | 0/32 | question_explore×17, suggest_guide×11, inform_provide×3, companion_backchannel×1 |
| D_shuf（错状态） | 32 | 0.00 | 150.28 | 6.00 | 0/32 | 同 D（文本同） |
| D_no_behavior | 32 | 0.00 | 107.75 | 6.00 | 0/32 | — |
| D_fast_only | 32 | 0.00 | 107.75 | 6.00 | 0/32 | — |
| D_slow_only | 32 | 0.00 | 101.75 | 0.00（未训 gated） | 0/32 | — |
| D_behavior_only | 32 | 0.00 | 144.28 | 0.00（投影未训） | 0/32 | 同 D |

读法：D/D_shuf/D_no_behavior/D_fast_only 的 prompt 都在 C 的基础上只多了当前消息/系统 + 行为 hint 或前缀槽计数；A 的历史原文只出现在 A；D 的 `leak_check.leaked` 全空且未触发 `HistoryLeakError`（D_shuf 同时禁止 own+other 历史）；D_shuf 与 D 的 prefix_sha/state_sha 均不同（状态确实来自另一条对话）；D_slow_only 0 槽与 `slow.trained=false, prefix_gate=zero_until_trained` 一致；D_behavior_only 0 槽但 hint 确实注入（prompt tokens 比 C 多 ~42）。**不构成 D>A 或 D>C 的效果证据。**

### 6.3 延迟/状态测量（mock；`results/budget_mock.json`）

单轮（首轮空状态）`timing_ms`：safety 0.07、embed_user 2.59、fast_readout 0.36、slow_user 3.32、slow_readout 1.55、behavior 0.39、readout_fusion 0.84、prompt 0.10、generate 57.15（mock 占位包含 tokenize/reply 文本）、writeback 16.15、persist 25.11、total 112.22ms。state_bytes：内存 706,736B（fast 704,512+age/user 688+slow 1,536）；文件 721,100B（npz 708,050 + json 2,392 + history 7,802 + session 2,856）。填充 192 token 后 npz ≈ 1.58MB。

## 7. 参数账（实测）

### 7.1 mock 账（`results/budget_mock.json`；含 exp19 untrained ckpt、rule 占位）

| 项 | 参数 | 训练状态 |
|---|---:|---|
| fast 读出（exp13 MS-Ctx；真实 smoke 换 exp15 best，参数同 659,512） | 659,512 | trained（exp13 合成 / exp15 自然 step 2400；见限制） |
| slow L3（exp19 架构 + untrained ckpt） | 2,445,352 | **untrained**，前缀 gated 0 |
| behavior（rule 占位） | 0 | **placeholder** |
| readout 融合（behavior 4 槽投影） | 270,880 | **untrained**（零初始化） |
| **ours 合计** | **3,375,744** | trainable_at_runtime=0 |
| Qwen 官方完整 checkpoint（冻结、不计入 ours） | 2,274,069,824 | 冻结，未训练/未微调/无 LoRA |
| **保守总计** | **2,277,445,568** | **< 3,000,000,000**，headroom 722,554,432 |
| Qwen runtime 实际加载（真实模式） | 1,881,825,088 | 仅文本解码器；mock=0 |
| runtime 加载总计（真实） | 1,885,200,832 | < 3B |

### 7.2 启用 exp18 行为头（真实 smoke 第 5 轮实测：正式 `bh_ngram_v1.pt`）

| 项 | 参数 | 说明 |
|---|---:|---|
| fast（exp15 best） | 659,512 | trained |
| slow（exp19 untrained） | 2,445,352 | untrained，前缀 gated 0 |
| behavior（exp18 正式 `bh_ngram_v1.pt`，SHA `e936d4d9…`） | 3,161,307 | trained（弱标签行为策略头） |
| readout 融合（behavior 4 槽投影） | 270,880 | untrained（零初始化） |
| **ours 合计（exp18 段）** | **6,537,051** | 真实 smoke run3 实测 |
| 保守总计 | **2,280,606,875** | **< 3B**，headroom 719,393,125 |
| runtime loaded total（真实） | 1,888,362,139 | 1,881,825,088 + 6,537,051 |
| ours（rule 段，前 4 轮） | 3,375,744 | 保守 2,277,445,568；runtime total 1,885,200,832 |

说明：exp18 早期 pilot ckpt（`pilot.pt/pilot48.pt/sw*.pt`）参数量 3,160,240（ours 6,535,984 / 保守 2,280,605,808）仅用于适配器管线测试；正式 smoke 第 5 轮用的是 `bh_ngram_v1.pt`（3,161,307 参数）。`surge_string` 按 ckpt 实际 `param_count()` 动态记账（测试断言 engine 预算 == head.param_count）。若未来行为槽投影离线训练加载（~0.27M 已计入 fusion；`--behavior-slot-ckpt` 不新增参数），**满配 16 槽时 ours 仍 ~6.54M 量级，总参 ~2.281B < 3B**。

slow 训练版（step150）与 untrained 版参数完全相同（2,445,352；state 384-d），因此 **slow12 真实 smoke 的预算与 fast-only smoke 相同**：rule 段 ours 3,375,744 / 保守 2,277,445,568；exp18 段 ours 6,537,051 / 保守 2,280,606,875；均 < 3B。slow12 的实测预算/哈希见 `results/real_smoke_slow12.json`。

### 7.3 与产品参数口径的关系

产品旧路径 `conservative_total = 2,274,069,824 + field(128/512 非参数) + readout/head(0)`；exp17 合并后 `ours` 为 string 模块合计（见 PRODUCT_INTEGRATION §1.2(c)）；**Qwen 2.274B 只作冻结基座计入总量，从不计入 ours**；`Qwen 2.274B` 与 `runtime 1.882B` 两种口径均记录（同产品 `param_budget.py`）。

## 8. 当前缺口 / 限制（如实）

1. **slow L3 训练版已接（step150）但内容贡献未证**：最终 `slow_l3_seed20261218.pt`（step150，SHA `3be451be…`，`trained=true`，dev 2.8341；Slow-only 150 step 压缩训练；Both 100 的 `slow_l3_both_seed20261218.pt` 未用于本次）已复制到 exp17/checkpoints 并真实 slow12 smoke：T1 slow 6 槽、T2–T5 12 槽（slow 6 槽真实进入 Qwen，`sources.slow.used=true/trained=true`，slow norm 10.3→17.1）；**链路层“慢弦接上”成立**。但 T3 仍“林夏”部分召回，**没有证据表明 slow 训练版改善了内容承接**；slow12 的 T2/T4 还出现模板续写/触顶（2/5；非泄漏）——生成稳定性问题需 stop/短 max_new/后处理；未做 slow 训练版多题消融（D vs D_slow_only vs D_fast_only vs D_shuf）。untrained ckpt 仍可显式回退（`trained=false`→gated 0）。
2. **行为头**：默认 rule 占位（启发式、0 参数，hint 标“占位规则”）；exp18 正式 `bh_ngram_v1.pt` 已落盘并已真实接入（真实 smoke 第 5 轮：`source=exp18_ckpt, trained=true, policy=empathic_affirm, confidence 0.419, hint=yes, gain=1.137`；3,161,307 参数；SHA `e936d4d9…`）。但该 ckpt 是弱标签（CounselTrajD 合成标签）+ 门控（低置信/`safety_suspect` 不注入）；**真实 Qwen 上行为驱动是否改善回复未做统计评估**（第 5 轮与第 2 轮输出不同为单例、且状态不同）；不宣称情绪/意识。
3. **行为 4 槽投影未训**：`BehaviorSlotProjector` 零初始化 → behavior 槽恒 0（被跳过）；当前满配 16 槽实际为 fast 6（或 fast+slow 12）。加载器与 16 槽布局已用合成 ckpt 单测验证；离线训练/效果评估是下一步。
4. **fast 读出局限（关键）**：真实 smoke 已用 **exp15 best step 2400**（自然多轮 28k 行训练，trained=true，自然 val NLL 2.9612，τ 学到 [0.666,1.287,2.423,4.698,9.284,17.587]）。exp15 最终报告：D−C −0.881，但 **D−D_shuf 仅 −0.102（自然 NLL 增益约 88% 也能被 D_shuf 拿到，主因 query/风格前缀）**；自然 probes **D 2/35 = D_shuf 2/35（A 26/35）**；synth recall **D 0.156**（exp13 0.719）；legacy8 D≈D_shuf。⇒ **自然 NLL/风格迁移有信号，内容承接未成立**；本报告不把它当“弦即上下文”。exp13 ckpt 同样不迁移真实开放对话。
4b. **生成稳定性（slow12 新发现）**：slow12 真实 smoke 中 T2/T4 达 48-token 上限并续写伪对话/`<think>`（2/5；`leak_check=[]`，非历史泄漏）；T1/T3/T5 正常 eos。需加 stop criteria/短 max_new/后处理并在 slow 训练版下做安全/质量回归；本次为对齐 exp13/exp15 设 `sentence_stop=False`。不把“能生成”当质量。
5. **真实评测规模**：本次真实 smoke = 3 轮 D + 新 engine 重启 1 轮 + exp18 行为 1 轮（共 5 轮）+ 真实 eval 2 条 × A/C/D/D_shuf（含 NLL）；**未做**真实多题 A/C/D/D_shuf 的统计评估（自然 val/probes/合成 32、配对 CI）、多 seed、长对话（10+ 轮）、多次重启、exp16 全集安全回归、真实安全生成路径（危机/第三方/caution/F09 的真实 Qwen 回复未在 GPU 窗口跑，仅 mock 单测 + 产品同源 safety parity）、显存长稳。`eval_protocol` 已可跑（`--backend qwen --nll`，本次 2 条 smoke 已验），但需专门 GPU 窗口与更大样本。
6. **状态未压缩/归档体积**：fast memory 存 token embeddings（192×2048 fp32 ≈ 1.57MB/会话；满 256 ≈ 2.1MB）；不是定长压缩态。`history.jsonl` 每轮含 `prompt.text`（审计无历史泄漏用）+ 原文，长对话体积线性增长；`store_prompt=false` 可关；`session.json` 含 budget 快照。实验阶段暂不优化。
7. **A/C 不更新状态**：对照干净；产品里从 D 切 A/C 再回 D，状态停在最后 D 轮；迁移用 `rebuild_state_from_archive`（bit-exact 重放测试）；产品接线见 PRODUCT_INTEGRATION。
8. **归档 timing 小差异**：`history.jsonl` 中的 `timing_ms` 是写入归档时的快照（`persist/total` 在归档后回填到返回值与日志）；`evidence` 以返回记录/日志为准；不影响状态/哈希。可在后续把 persist 计时移到归档前或重写行。
9. **安全**：复用产品最新 best-effort 确定性护栏，非临床评估；product `safety.py` 在本任务期间由 exp16/root 加强（四档+F09），exp17 已同步并 parity 测试；后续若产品再改，需按 PRODUCT_INTEGRATION §1.4 重同步。真实 Qwen 上危机/第三方/caution/F09 的生成路径只在 mock 验证 + 真实 smoke 未含危机（GPU 窗口短）；安全长测/专家审阅未做。
10. **产品未合入**：本目录交付 drop-in 包 + 适配器 + 集成说明；root 合并后需按 PRODUCT_INTEGRATION §4 验收；`string_core.enabled=false` 可回退。
11. **mock 与真实差异**：mock 用哈希 embedding（2048-d 确定性高斯，非 Qwen embedding），exp13 读出在 mock 上只是形状/管线验证，不具语义；mock 回复占位文本；mock 延迟不代表真实推理。所有 mock 结果不作为效果证据。
12. **实验数据口径**：本目录不新造/清洗训练数据；仅只读 exp13 32 条合成评测集、exp13/19/18 ckpt/代码、产品源码；实验阶段数据不做安全过滤（历史归档可能含敏感文本；报告/记录不贴敏感原文；本报告与生成样例仅含自造/低风险文本）。
13. **未做多模型/多 seed 消融**：行为/慢弦/融合的贡献目前只有结构消融（槽位/来源/开关）与 mock 协议验证 + 真实 2 条初看；**没有**“慢弦训练版/行为头/融合带来内容承接提升”的证据；统计显著性与 CI 待 slow L3 训练版、更多真实题与多 seed 后补齐；负结果（D 内容承接弱、D_shuf 也能拿 NLL 增益）如实保留。
14. **产品 safety 仍在演进**：exp17 vendor 固定到 20:48 快照（`e297b32c…`）；产品后续更新不会自动进入 exp17；合并前必须 `scripts/sync_product_safety.py` + 重跑 parity。`test_01b` 的 drift 结果见 `results/safety_drift_latest.json`（最终测试时 same=true）。另 exp18 提醒产品对 F17 S117/S119 未判危机（行为头仅旁路不注入）；exp17 不擅自加模式以保持 parity，请 root/exp16 决定是否并入产品。
15. **遗忘口径（用户 20:43 纠偏，已遵守）**：exp17 **没有**接 FSRS / 幂律 `R(t,S)` / `ForgettingL3`，也没有新增任何遗忘公式层；慢 L3 的消退只来自 exp19 学到的连续 τ 与门控（`h <- (1-α·gate)h + α·gate·cand`，α=1−exp(−1/τ)）；快弦记忆只按轮次 age 与 exp13/15 学到的读出 τ 衰减；换手/重组/遗忘的“涌现”路径仍归产品既有场机制（`field_real` 的 `swap_p0/βa/βs/γdeg/assoc_swap_factor` 等，本目录未改）；Ebbinghaus 仅作事后形状对照，不作因果门控。`slow_l3` 的 `ForgettingL3`/`forgetting.py` 仅 exp19 事后诊断，未进入 `surge_string`/产品。

## 9. 与 product/APP 接入计划（摘要；详见 PRODUCT_INTEGRATION.md）

- 复制 `surge_string/` 到 `product/surge_chat_v0/surge_string/`；ckpt 放 `checkpoints/`（fast: exp15 best 或 exp13；slow: exp19 训练版；behavior: exp18 正式版）；Qwen 权重不动。
- `config/default.json` 增 `string_core` 块（默认 `enabled=false`）；`engine.py` 4 处薄接线（`_startup` 建 StringEngine；`_budget` 按 string 模块计账；`chat_turn` 分支 + `_string_chat_turn` + `set_string_mode`；`state/close/_write_runtime_status` 暴露/收尾）；`cli.py` 可选 `/mode` 切换；`product_adapter.py` 提供 `map_turn_record`（保持旧记录字段）与 `app_status`（APP 显示模块/trained/参数/安全/状态）。
- APP 显示：`弦上下文模式：开(D)`；模块行（快/慢/行为/融合，各自已训/未训/占位，gated 说明）；参数行（外挂 x.xxM + 冻结 Qwen 2.274B = 2.28B < 3B）；弦状态（轮次、192 tokens、384-d、sha 前 8 位）；最近策略/前缀槽/leak/safety；未训模块警示“不参与内容注入/占位规则，不代表已训效果”。
- 注意：弦模式 system prompt 必须静态（不拼历史/检索动态块）；双 guard 嵌套；Qwen 哈希只由产品做一次；A/C 切换状态暂停；归档双写；默认关闭可回退。

## 10. 下一步（按优先级）

1. **GPU 窗口（root 排程）**：exp15 释放后跑 `scripts/run_real_smoke.py --use-exp18`（exp15 best fast ckpt + exp19 untrained gated + exp18 pilot 行为段；3 轮 + 新 engine 重启 + 1 行为轮），保存 `results/real_smoke.json`，立即释放并回报；可选随后 `eval_protocol --backend qwen --max-items 2 --conditions A,C,D,D_shuf --nll` 做真实协议 smoke。
2. **exp19 训练版**：落盘 `slow_l3_seed20261218.pt` 后跑 mock/真实 D vs D_fast_only vs D_slow_only vs D_shuf；确认 slow 6 槽 used=true、n_slots=12、trained=true。
3. **exp18 正式 ckpt**：`bh_ngram_v1.pt` 落盘后切 `behavior_mode=ckpt`；统计 `drive_plan.applied`、策略分布、prefix_gain 分布；行为场景/安全回归；再离线训 `BehaviorSlotProjector` → 16 槽。
4. **exp15 best**：替换 fast ckpt；用 exp15 自然 val/test/probes 跑 `eval_protocol`（A/C/D/D_shuf/D_no_behavior + NLL/生成/配对 CI）；与 exp15 报告交叉核对；不把合成 32 条当真实能力。
5. **真实长测**：10+ 轮名字/偏好/前文承接、多次重启、崩溃恢复、安全插入、A vs C vs D vs D_shuf；延迟/显存/状态体积长稳。
6. **产品合入**（root）：按 PRODUCT_INTEGRATION 合入并验收；APP 显示模块/参数量/未训警示；之后才谈产品阶段数据安全处理/打包/开源。

## 11. 复现命令

```powershell
$E = D:\SurgeMind\experiments\exp17_complete_mechanism
$PY = D:\SurgeMind\.venv\Scripts\python.exe
Set-Location $E
$env:PYTHONDONTWRITEBYTECODE='1'; $env:PYTHONPATH=(Get-Location).Path

& $PY -X utf8 -m unittest discover -s tests -v                      # 23 tests (exp15/exp19 ckpt integration auto-enabled when present)
& $PY -X utf8 scripts\run_mock_demo.py                              # mock 3-turn + restart + crisis
& $PY -X utf8 scripts\snapshot_budget.py --backend mock --tag mock  # budget/state/timing snapshot
& $PY -X utf8 -m surge_string.eval_protocol --backend mock --tag mock32_full
# 真实（等 root 给 GPU 窗口；先确认 exp15 进程退出并获 ping）：
& $PY -X utf8 scripts\run_real_smoke.py --use-exp18 --max-new-tokens 48 --tag real_smoke
& $PY -X utf8 -m surge_string.eval_protocol --backend qwen --max-items 2 --conditions A,C,D,D_shuf --tag real_smoke_eval --nll
```

**文件索引**：`surge_string/`（包）、`tests/test_string_core.py`、`scripts/`、`data/eval_synth32.jsonl`、`checkpoints/msctx_d_exp13.pt`、`results/`、`logs/`、`MANIFEST.json`、`README.md`、`PRODUCT_INTEGRATION.md`。
