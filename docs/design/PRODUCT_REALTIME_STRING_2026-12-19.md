# SurgeChat 拟人弦 v2 · 实时纯弦模式（`--humanlike-realtime`）交付记录 — 2026-12-19

> 用户 18:35：“快慢两根弦涨落都打开（直接2），并且纯弦当上下文。”
> 用户 18:44：“APP 优先级最高是机制完整，其次才是参数调节；我的目的是持续思考（涨落）和闭环自我调节；都做了但没接上就白做了。”
> 用户 18:55：“把做好的都接上；看看还有没有做了没接的（除明确暂时不接的如 slow 不接 fast）。”
> 执行：product-integrator（产品引擎/配置/CLI/测试/真实 CLI smoke/文档/审计）｜fast-scale-v2（`coupled_string.py`+`assets/coupled/**`+16 tests；18:52 最终含快→慢反馈/self 回写/候选/持久化）｜slow-scale（`tone_film.py` 运行时可变 β `begin(beta=)/set_beta` + 纯弦兼容；24 tests）｜app-builder（APP flags/worker/独白区/气泡/启动器/真实 GUI smoke）｜root（协调/验收）。
> 旧版 hybrid（`--humanlike` 不带 realtime）与旧 `--string`/classic 全部保留；本文只记 realtime 纯弦 + self-talk 增量。审计见 `PRODUCT_INTEGRATION_AUDIT_2026-12-19.md`；hybrid 记录见 `PRODUCT_HUMANLIKE_V2_2026-12-19.md`。

## 0. 一句话（现状）

`--humanlike-realtime`（隐含 `--humanlike`）已把 **持久快慢弦（P1 FastFieldP1 + P1 SlowBlackbox + slow_mod 6 量→fast + fast→slow 反馈）+ 场门控 F1d 召回 + 纯弦上下文（prompt 只含静态 behavior3 system + 门控【记忆】块 + 当前消息，无 raw recent history）+ slow+FiLM v3a（run6 c 方向 + 持久慢弦→β_eff 强度）+ 用户/助手/独白回写 + idle tick 持续涨落 + self-talk 候选→独白/主动气泡→回写→持久化** 真正接进产品引擎/生成/状态（APP 已接 UI/worker，app-builder 真实 GUI 3 轮 + 静置 11s 验证，见 §8.2）。旧 hybrid/`--string`/classic 不动；缺 coupled 资产 fallback 到静态 FastRecall 并明示 `realtime_fallback`。
**结论口径**：机制闭环真实跑通并有真实证据；2B 回复质量/人称仍不稳定（CLI T3 未直答名字、T4“我今年33岁”主语错、T5“33 岁。你今年多大？”；APP GUI T3 说对“你叫林见夏，今年33岁”但多奇怪尾句）；self-talk 真实 2 条（APP）/1 条（CLI probe）；**不宣称“已拟人成功/稳定记住/人评通过”**。

## 1. 模式/启停/互斥

| 模式 | 启用 | 行为 |
|---|---|---|
| classic | 无 `--humanlike*` 且 config 关 | 旧 `history+field`（不动） |
| 旧 `--string` | `--string` | exp17 soft-prefix 12 槽（不动；与 humanlike 互斥） |
| hybrid 拟人 | `--humanlike`（不带 realtime）或 `--humanlike-hybrid` | 上一版：静态 behavior3 + 静态 FastRecall 记忆块 + 最近 2–4 轮原文 + FiLM；**无 coupled、无 self-talk、autonomous_tick no-op** |
| **实时纯弦** | `--humanlike-realtime`（可同时 `--humanlike`；隐含 humanlike；config `humanlike.realtime.enabled=true` 等价） | 本文档 |

- 互斥：`--humanlike*` 与 `--string`/`string_core.enabled=true` 同时 → `SystemExit`；`--humanlike-realtime` 与 `--humanlike-hybrid` 同时 → `SystemExit`；`--realtime-*`/`--self-talk-*` 未开 realtime → `SystemExit`；`--humanlike-hybrid` 覆盖 config realtime 为 false。
- APP：`start_surgechat.bat`/桌面快捷方式默认 `--humanlike --humanlike-realtime`；旧 hybrid 入口 `start_surgechat_hybrid.bat`、classic/string 保留（app-builder）。
- 回退：不加 realtime → hybrid；`--humanlike-hybrid` 强制 hybrid；realtime 内 `self_talk.mode=off` 关自言自语；`--realtime-slow-tone-gain 0` 关慢→FiLM β；`--realtime-slow-mod-scale 0` 关慢→快调制；`--realtime-top-k/--realtime-field-weight` 调门控；缺 coupled → fallback 静态 FastRecall（见 §6）。

## 2. 一轮闭环（真实顺序）

```
用户消息 user_text
  → [既有安全检测 detect_crisis]（crisis/third_party/caution → 跳过耦合弦推进/记忆/FiLM；addendum+缓冲+兜底）
  → 纯弦 prompt 构造（见 §3）
  → 持久耦合弦 recall（CoupledStringRuntime.recall）：
       · 当前 user 恰好驱动 1 次 message tick（产品适配器显式 on_message("user") 后 recall 幂等去重；
         修复“用户重复同一问题”时 fast recall 的 already 检查漏驱动）
       · 快弦 P1 场涨落 + 慢弦 SlowBlackbox；slow_mod(6) 调制快弦；fast→slow feedback 注入慢弦
       · 场门控 F1d 召回：F1d candidates（窗口 recall_recent_turns=8）→ field/slow gate 重加权 → top-k/阈值 → 【记忆】块
  → slow+FiLM prepare：tone.prepare(history=完整历史, current=user_text, system_prompt="")
       · 持久慢弦状态 → slow_tone_signal → beta_eff（§5）
  → Qwen 生成（单冻结实例；FiLM hooks L12+L16 仅 generate 期间；begin(beta=β_eff)）
  → 既有安全后检（F09 健康话题缓冲/审后；non-crisis 也 detect_harmful_advice；on_text 不重复 flush）
  → assistant 回写：runtime.on_message("assistant", reply) + quiet ticks(1) + med ticks(0) → save coupled_state.json
  → 写产品 history.jsonl/session.json/RunLogger；返回 record（humanlike.realtime.loop/feedback/慢弦/快弦/gate）
  → （APP worker 独立）autonomous_tick(1) → tick_idle(1, quiet|med) 每 tick_interval_ms=500ms；无 Qwen/不写 history
  → 候选命中 & 冷却/配额允许 → autonomous_tick 返回 self_talk.due=true → worker 调 generate_self_talk()
       → 纯弦独白 prompt（无 raw history）→ Qwen + FiLM beta_eff → 清洗/限长 → on_message("self", text) 回写
       → self_talk.jsonl（inner 记录）；both/chat 按 proactive_prob 抽中 → assistant-only 气泡 append history.jsonl
  → 下一轮/重启：coupled_state.json 恢复 fast/slow/RNG/ticks/loop/self_talk counters；继续 tick/召回
```

**计数口径（真实 CLI 4 轮）**：每轮 ticks = user message (1) + assistant message (1) + quiet (1) = 3；`ticks.cue = message ticks (user+assistant)`；`quiet=1/轮`；`loop.user_msgs_fed=assistant_msgs_fed=轮数`；`feedback_events = 3×轮数`（user/assistant/quiet 各 1）；`f2s_applied = feedback_events`；`s2f_applied = tick count`。**不再双喂**：`on_message("user")` 仅由适配器在 recall 前驱动一次，fast `recall` 幂等；assistant 恰好 +1。真实验证：T1–T4 ticks 3/6/9/12、user 1–4/assistant 1–4、feedback 3/6/9/12。

## 3. 纯弦上下文（无 raw recent history）

- **realtime prompt = 静态 behavior3 system（+可选门控 `【记忆】- …` 块；安全 turn 另加现有 addendum）+ 当前用户消息**；`build_prompt([], user_text, system, max_history_turns=0)`。
- **不放**最近 2–4 轮原文；历史只用于：耦合弦 `_msgs`/快慢弦状态、F1d 候选（窗口 8）、场门控、`tone.prepare`（完整历史，run6 c 方向）。
- 记录/状态：`humanlike.variant="realtime_pure_string"`、`context_mode="pure_string"`、`raw_history_in_prompt=false`、`recent_turns_used=0`、`context.kept_history_turns=0`、`recent_turns_requested=0`、`history_in_prompt=false`、`context.leak_check.checked=true`；`context.history_turns_on_disk` 记录磁盘历史轮数；`humanlike.realtime.raw_history_in_prompt=false`。
- 真实检查（CLI 4 轮 + probe）：prompt 233/232/240/238/238 tok；T2 prompt 无 T1 原文；T3/T4/T5 prompt 无 T1/T2/T4 原文、无 self-talk 原文；T3/T4/T5 含对应 `【记忆】` 事实块；static behavior3 system 始终在。
- **重复问题特例**：若当前用户句与历史某句相同（T5 再次问“我今年多大了？”），prompt 里的那句是**当前消息**（不是历史泄漏）；历史原文仍不在 prompt。修复前 fast `already` 检查会跳过重复问题的 message tick 且 F1d 窗口 4+self 占位导致年龄事实掉出候选（真实首轮 probe T5 回复“我没法知道你的年龄”）；已修：① 产品适配器显式 `on_message("user", current)` 后 recall 幂等；② coupled `recall.recent_turns=8`（`humanlike.realtime.recall_recent_turns`，hybrid 仍 4）；修复后真实 probe T5 `facts=["用户今年33岁。"]`，prompt 238 tok，无 raw；mock 重复问题 T5 亦命中。
- **边界**：仍只召回最近 8 轮内可由 F1d 模板/正则提取的事实；更早/复杂 topic 仍可能丢；纯弦会比 hybrid 更易忘最近闲聊（用户已知情）；不接向量库/长期事实账本（见审计）。

## 4. 持续思考 + 回写 + 反馈（闭环细节）

1. **idle tick**：`--humanlike-realtime` 下 `engine.autonomous_tick(n, mode=None)` 不再 no-op → `HumanlikeEngine.tick_idle` → `CoupledStringRuntime.tick_idle(n, mode)`（`idle_mode=alternate` 默认 quiet/med 交替；可配 quiet_idle/meditation；`mode` 可选覆盖）。纯 CPU；**不调 Qwen、不写 history、不自言自说**；返回 `performed/ticks/tick_mode/ticks_total/qwen_called:false/history_written:false/self_talk:false/elapsed_ms/fast/slow/slow_tone/loop/self_talk/coupled_state_saved/state_path`。fresh 无消息也 bootstrap（fast 18:52 修）；`autonomous_tick` 每 `persist_every_ticks=5` 自动写盘。
2. **回复回写**：每轮生成后 `runtime.on_message("assistant", reply)` + quiet/med + `save(force=True)`；真实 CLI T1–T4 `assistant_msgs_fed=4`、`last_writeback_at` 更新、`coupled_state.json` 675KB。
3. **快→慢反馈**：fast 最终 `_feedback_step`：每 message/idle tick 的 fast trigger/eff/energy/a_mean/a_top/attn/swaps_delta/phase/med/p_msg/cue_match/role + top-node 签名 → 64-d → `SlowBlackbox._step(kind='message', features=fb)`；`feedback.weight=.85`（role user 1.0 / assistant .85 / self .70 / idle .55）；`feedback_events/f2s_applied` 递增；`last_feedback.slow_delta` 可观测。真实：4 轮 feedback 12、`fast→slow=active`；self 回写后 feedback 19（+1 tick/feedback）、`last_feedback.role="self"`；`closed_loop=true` 判据 `f2s_applied>0 & assistant_msgs_fed>0 & coupled active`。
4. **慢→快**：P1 SlowBlackbox `slow_mod`（gain_a/noise_amp/med_I/attention_temp/swap_rate/trigger_bias）每 tick 调制 fast 场（`StringCoupledP1._apply_mods`）；`slow_mod_scale` 可调；真实 slow_mod 随轮/随 tick 变化（如 trigger_bias 1.79~1.83 含 `self_talk.trigger_boost` 附加；见 §7 注）。**注意：`slow_mod.trigger_bias` 含 self_talk.boost 附加**；native 部分约 -0.2；`--self-talk-trigger-boost 0` 可看 native。
5. **慢→FiLM β_eff**（新增）：见 §5。
6. **重启**：真实 `loaded_from_disk=true, ticks_restored=12`，fast/slow/RNG/loop/self_talk counters/last_text 恢复；重启后继续 idle/tick 与 T5；资产/哈希一致。
7. **self-talk 回写**：`on_message("self", text)` → 1 message tick + feedback（role self）+ `self_msgs_fed+1`；真实 probe：`ticks_delta=1, self_msgs_fed=1, feedback_events 18→19, n_ticks 19`；随后 6 idle tick energy .54→1.53、slow_norm 1.54→1.60、β_eff .2766→.2781。
8. **消息对齐**：proactive 气泡（`proactive=true/kind="self_talk"`，user=""）与独白已通过 `on_message("self")` 喂过；耦合历史同步用**常规记录**（过滤 proactive）并依赖 fast trailing-extra 丢弃；若独白发生在**首条用户消息之前**（fresh idle），适配器在首次常规 recall 前从内部 `_msgs` 去掉 leading self 条目（**仅 ledger 对齐；field/slow/tick/feedback/self_msgs 全保留**），避免 fast 重建/reset。真实 probe 验证：先 self-talk 再用户 turn 不丢失 tick（真实：19→…→28；mock 测试显式验证无 reset）。见 `RealtimeStringAdapter.align_before_recall`。
9. **`state()` 轻量**：live 快照只读缓存/`info()`，不做 tick/模型；`autonomous_tick(1)` mock ~3–15ms、真实 ~13–31ms（含快照/元数据；偶发 20–40ms）；可 worker 线程调用；引擎 `_humanlike_op_lock` 序列化 chat_turn/generate_self_talk；适配器 RLock 保护 tick/recall；APP worker 对话中暂停 tick（app-builder）。

## 5. 慢→FiLM β_eff 公式（实验性）

```
slow_tone_signal = clip(2 * (0.28*z_norm + 0.20*z_energy + 0.14*z_attn + 0.12*z_med
                           + 0.10*z_trigger + 0.06*z_swap + 0.06*z_gain - 0.04*z_noise), -1, 1)
  z_norm    = clip((state_norm - 1.5) / 0.6)
  z_energy  = clip((energy - 0.35) / 0.20)
  z_attn    = clip((attention_temp - 1.0) / 0.15)
  z_med     = clip((med_I - 1.0) / 0.10)
  z_trigger = clip(trigger_bias / 0.30)       # 含 self_talk.boost 时随 boost 偏置
  z_swap    = clip((swap_rate - 1.0) / 0.60)
  z_gain    = clip((gain_a - 1.0) / 0.10)
  z_noise   = clip((noise_amp - 1.0) / 0.60)
factor_raw = 1 + slow_tone_gain * slow_tone_signal
factor     = clip(factor_raw, slow_tone_beta_min=0.75, slow_tone_beta_max=1.25)
beta_eff   = beta_base(0.25) * factor            # slow 不可用/信号缺失 → beta_base
```

- `tone.begin(beta=beta_eff)`（slow 18:44 支持；`begin()`/`set_beta` 向后兼容）；hooks/残差用 `beta_eff`；**不改 run6 c/z 方向/校准**；`slow_tone_gain=0` → 严格原 v3a β=.25；不混称 P1 SlowBlackbox 与 run6 c 为同一 slow 读出。
- 字段：`slow_film.beta`（base=.25）、`slow_film.beta_eff`（本轮目标/实际）、`slow_film.beta_eff_applied`（真实挂上 hooks 时 = beta_eff；mock/未生效=None）、`slow_film.beta_eff_coupling`（signal/分量/公式）、`slow_film.slow_tone_gain/signal/beta_eff_rule`、`slow_film.generation_prompt_independent/pure_string_prompt_compatible`；`realtime.slow_tone{beta_base,beta_eff,slow_tone_gain,slow_tone_signal,components,formula}`；`realtime.slow{...,tone_gain,tone_signal,beta_base,beta_eff}`。
- 真实观测（CLI 4 轮）：β_eff .271/.28269/.2864/.28494（signal .4199/.6538/.7281/.6988，gain .2）；probe self-talk β_eff .28396（signal .6792；applied=true）；T5 β_eff .28004（signal .60081）；真实短测/`slow` 测试证 β 生效（base 38字/1.48s vs β=.25 59字/1.84s vs β=.30 33字/1.25s vs β=.45 36字/1.38s；单题单 seed 仅证生效）。
- 诚实：持久慢弦→β 是**实验性小耦合**（未人评/未长测）；只缩放残差强度，可能影响措辞/记忆问答稳健性（slow 提示记忆类轮次宜监控/可走 base/fallback）；不宣称“慢弦调语气提升质量”。

## 6. Self-talk（自言自语/主动开口）

- **候选**：P1 `p_speak` 逐 tick `_sample_candidate`（raw/eff/cand_prob/draw/refractory/chain_budget/chain_len/phase）来自 `tick_idle` 的 `events[]/candidates[]/last_event`；`self_talk.trigger_boost` 默认 **1.5**（fast 建议 1.5–2.0；仅加 `trigger_bias`，不改 P1 采样/不应期/链预算；0=native；smoke 用 2.0 非默认）；空会话/有历史都能出候选；真实 probe 在 6 个 idle tick（总 18）出 candidate；app GUI 静置 11s 出 2 条。
- **`autonomous_tick` 只报不生成**：返回 `self_talk{enabled,mode,proactive_prob,min_interval_s,max_per_minute,trigger_boost,candidate,candidates,events,last_event,last_candidate,p_speak_raw,p_speak_eff,candidates_count,events_count,due,cooldown_remaining,quota_remaining,next_allowed_at,last_text,last_at,count,inner_count,chat_count,self_msgs_fed,last_record,...}`；`due = enabled && current tick candidate && cooldown<=0 && quota>0`（候选只认本批 tick 的事件，不沿用旧候选；状态轮询用最新 tick event）；**不调 Qwen**。
- **`engine.generate_self_talk(trigger=None)`**（APP worker 在 due 时调；`trigger` 可传 `self_talk.last_event`；不传用最新事件）：序列化（`_humanlike_op_lock`）；冷却/配额内二次调用返回 `skipped:true, skip_reason:"cooldown"/"quota_exhausted"`；模式：
  - `both`（默认）：**独白一定生成并记录 inner**；`roll < proactive_prob` → 同时 `chat=true` 追加 assistant-only 气泡；否则只 inner。
  - `inner`：只生成/记录独白，不 append history。
  - `chat`：先 roll；未抽中 → `skipped not_selected`（不调 Qwen、不写盘）；抽中才生成/气泡（inner=false）。
  - `off`：`self_talk.enabled=false`，due=false，generate skipped `self_talk_disabled`。
- **纯弦独白 prompt**：`SELF_TALK_SYSTEM_PROMPT`（“内心独白”；第一人称、1–2 句 ≤25 字、不提问/不称呼用户/不列清单/不用套话/不自称 AI/不提弦等技术词）+ `【此刻】`（由 P1 fast energy/trigger/swaps + slow state_norm/energy/slow_mod 转成自然语言 1–2 句，如“脑子有点活跃，念头一个接一个；有个小念头刚好冒到嘴边；情绪平稳，心里是踏实的；想法换得比较快。”）+ 可选 `【记忆】`（当前弦最近一次门控块，无则空）+ 固定 user 指令；**无 raw history**；代码级 leak 自检（历史 raw 串不得出现在 prompt，否则 `raw_history_leak_detected`）；记录 `raw_history_in_prompt=false, context_mode="pure_string_selftalk", leak_checked=true`。
- **生成**：真实单 Qwen（临时采样 attr：temp .85/top_p .90/rep 1.08/max_new 48/句界软停 16+12，后恢复）；`use_film=true` 时 `tone.prepare(完整历史, current=上次用户句或 "", system_prompt="")` + `begin(beta=β_eff)`；失败/空 → `skipped generation_error/empty_generation`，不冒充生成；**mock** 不调 Qwen，返回 `[独白 mock] …`，`mock=true/model_mock=true`，film `reason=mock_no_qwen`。
- **清洗/限长**：去引号/前缀/换行；`max_chars=48` 超限按句界截断加 `…`；`max_new_tokens=48`。
- **安全**：仅复用现有 `detect_harmful_advice`（user_text=上次用户句；命中则 `chat=false`、文本换中性“（这个念头先放一放。）”、记 `safety.suppressed`）；危机/第三方/谨慎的上一轮 → 跳过 `safety_context`；不新增安全策略/文案/阈值。
- **回写/持久化**：`on_message("self", text)` → message tick+feedback（role self weight .70）+ `self_msgs_fed+1`；`self_talk.jsonl`（id/ts/text/mode/inner/chat/proactive/trigger p_speak/roll/film/slow_tone/prompt/gen tokens/stop/elapsed/writeback/loop/raw_history_in_prompt:false/safety）；`both/chat` 抽中：assistant-only record（`user=""`, `assistant=text`, `proactive=true`, `kind="self_talk"`, `self_talk_id`, `self_talk` 记录, `safety` 复用后检结果）append `history.jsonl` + `session.json`；`self_talk_state.json` 存 counts/last_ts/last_text/cooldown（重启恢复）。
- **真实证据**：
  - CLI probe（固定 conv `realtime_real_smoke_1`，smoke `boost=2.0/prob=.9/min_interval=4/max=12` 非默认）：tick 18 candidate `p_raw=.99974,p_eff=1.0,cand_prob=.30214,draw=.15579,refractory=.3593,chain_budget=.8411,chain_len=1`；生成“**没什么大不了的，心里很踏实。**”（11 tok，2.06s，prompt 228 tok；mock=false；`chat=true`）+ FiLM applied `c=2.7805,z=-1.5263,β=.25,β_eff=.28396,prepare 841ms`；回写 `ticks_delta=1, self_msgs_fed=1, feedback_events 18→19`；`self_talk.jsonl` 1 条；气泡 history turn5（user=""）；`close.turn_count=6`（4 对话+1 独白气泡+1 后续对话）。
  - app-builder 真实 GUI（19:09–19:10，默认入口，smoke `min_interval=5/prob=1.0/boost=2.0/tick_ms=500/hold=11000` 非默认）：静置 11s ticks 13→32、feedback 15→32、`closed_loop=true`；**2 条真实独白均 proactive 气泡+写历史**：① 19:09:36 “脑子像被轻轻吹过，静得只听见自己的呼吸声。”（p_eff=.14575，cand=1，首条用户前）② 19:09:49 “有点想忙，但又觉得还能歇会儿。”（p_eff=1.0，cand=19，静置中）；`self_talk count=2 inner=2 chat=2 self_msgs_fed=2`，`close.turn_count=5`；`raw_history_in_prompt=false` 3/3；`β_eff=.28397/.27849/.28086`；T3 fast facts `["用户今年33岁。","用户叫林见夏。"]` + 回复“记住了，你叫林见夏，今年 33 岁。刚才没听清吗？这次说清楚点。”——主语/事实正确但尾句奇怪/略带责备（2B，如实记录）。
  - **默认频率不宣称 11s 必有独白**：默认 `mode=both, trigger_boost=1.5, proactive_prob=.35, min_interval_s=20, max_per_minute=2`，防刷屏；smoke 用短冷却/高概率/boost2.0。
  - mock 证据：fresh 空会话 alternate boost2.0 第 1 tick 即 candidate；`generate_self_talk` 返回 `[独白 mock]`；inner/chat/not_selected/cooldown/off 全测试；`self_msgs_fed` 回写、气泡、重启恢复。

## 7. 参数/命令（默认与运行期）

**CLI**：
```
# 实时纯弦（APP 默认入口等价）：
python -X utf8 -m surge_chat --humanlike-realtime [--humanlike]
# 旧 hybrid / 旧弦 / classic：
python -X utf8 -m surge_chat --humanlike            # hybrid
python -X utf8 -m surge_chat --humanlike-hybrid     # 强制 hybrid（覆盖 config realtime）
python -X utf8 -m surge_chat --string ...           # 旧弦（不动）
# realtime 旋钮：
--realtime-tick-ms 500 --realtime-top-k 2 --realtime-field-weight 3.0 \
--realtime-slow-mod-scale 1.0 --realtime-slow-tone-gain 0.2
# self-talk 旋钮（真实 smoke 可缩短冷却/提高概率）：
--self-talk-mode both|inner|chat|off --self-talk-min-interval 20 \
--self-talk-proactive-prob 0.35 --self-talk-max-per-minute 2 --self-talk-trigger-boost 1.5
```
**关键默认（realtime）**：`idle_mode=alternate`、`tick_interval_ms=500`、`cue_ticks=1`、`assistant_quiet_ticks=1`、`turn_med_ticks=0`、`persist_every_ticks=5`；`slow_mod_scale=1.0`；`slow_tone_gain=0.2`、clip .75/1.25；gate：`field_weight=3.0, top_k=2, adaptive_topk=true, gate_center=.42, gate_temp=.22, fact_threshold=.12, min_gate=.20`；`recall_recent_turns=8`（F1d 候选窗口；hybrid 仍 `fast.recent_turns=4`）；`self_talk{enabled:true, mode:both, proactive_prob:.35, min_interval_s:20, max_per_minute:2, max_new_tokens:48, max_chars:48, temperature:.85, top_p:.90, repetition_penalty:1.08, writeback:true, use_film:true, trigger_boost:1.5}`。拟人生成参数沿用 balanced（temp .75/top_p .90/rep 1.08/max_new 160/软停 64+48）或 calm/warm profile；tone β base .25。
**运行期可调（config/CLI）**：以上 + `realtime.fast_p1.*`（P1 快弦 base，运行期传给 CoupledStringRuntime；`--realtime-*`/config；`_coupled_config`）；`slow_mod_scale`、`slow_tone_gain`、门控、自旋钮、profile、tone β、assets 路径。
**烘焙/非运行期旋钮**：`humanlike.field.p1`（F1d 烘焙特征审计）；F1d 头权重/token 表（数据）；FiLM v3a 权重/run6 c（训练）；P1 `fast_*` 默认值虽可传但稳定性未验证（改后仅审计/小步）；`self_talk.boost` 非训练，仅加 trigger_bias。`slow_mod.trigger_bias` 显示含 boost 附加；`--self-talk-trigger-boost 0` 可看 native。
完整表：`TUNING.md §7`；`config/default.json` `humanlike.realtime.*` + `tuning_knobs`（realtime/self_talk 项）。

## 8. 真实 smoke 记录（单 Qwen，RTX 4060 Laptop 8GB；未训练/未读 test）

环境：真实 smoke 期间 GPU 空闲（1.44GB 基线）；`logs/humanlike_real/realtime_state/` 隔离 state（`measured_runtime_file:""`）；Qwen 哈希前后 `d88e7e3f…` 一致；guard tracked 真实：CLI 4 / probe 2、backward/optimizer/grad-enabled 0；外部资产哈希（fast/tone/coupled）一致；**预算 13,525,013 + Qwen 2,274,069,824 = 2,287,594,837 <3B**（余量 712,405,163）。

### 8.1 真实 CLI 4 轮（`realtime_cli_stdout.txt`，39.5s 含加载/关闭；`realtime_real_smoke_1`）

| 轮 | 用户 | fast facts（gate） | FiLM c / z / β / β_eff | prompt tok | 首字 / 总 / gen tok | 回复（原文） |
|---|---|---|---|---|---|---|
| 1 | 你好，我叫林见夏，今年33岁。 | 无（gate .9995） | 3.733 / -0.30 / .25 / .271 | 233 | .37s / 3.49s / 41 | “你好，林见夏。33 岁，正好是职业和生活的分水岭。今天有什么想聊聊的？比如最近工作上有新挑战，还是对某个话题好奇？”（略生硬/偏长） |
| 2 | 我平时喜欢喝手冲耶加雪菲。 | 无（gate .9986） | 2.962 / -1.29 / .25 / .28269 | 232 | .12s / 3.59s / 43 | “喜欢手冲耶加雪菲？说明你愿意慢慢品味每一滴风味。  \n那这次杯子里的奶香和花果感会特别明显，酸度也刚好不抢主角。”（偏长/模板） |
| 3 | 你还记得我叫什么名字吗？ | `用户叫林见夏。`（gate .99899） | 3.196 / -0.99 / .25 / .2864 | 240 | .13s / 5.14s / 62 | “林见夏，就是那个爱在窗边看云、喜欢把烦恼说给风听的女孩。我是 SurgeChat，只和你聊天，不会泄露任何信息。\n\n那你还记得自己最在意的一件小事吗？比如下雨天总带伞，或者晚上喜欢数星星？”（**没有直接回答“你叫林见夏”**；编造诗意人设+隐私自述；过长） |
| 4 | 我今年多大了？ | `用户今年33岁。`（gate .99938） | 2.893 / -1.38 / .25 / .28494 | 238 | .13s / 2.09s / 21 | “我今年 33 岁。你最近也在思考自己的年龄和状态吗？”（**主语错误**：把用户年龄说成“我今年33岁”） |

- 4/4 `film_applied=true`、`fallback=false`、`raw_history_in_prompt=false`、纯弦 prompt 无 T1/T2 历史原文；T3/T4 记忆块命中；ticks 12（cue 8/quiet 4/med 0）、user 4/assistant 4/self 0、feedback 12、f2s active、closed_loop=true；全卡显存 4.689→4.949GB/7.996GB；`coupled_state.json` 675,483B；`prepare` 793/67/116/134ms（首轮冷启动）。
- **质量如实**：fast 召回 2/2 命中、FiLM 4/4 生效、纯弦 prompt 无 raw 是机制事实；但 2B 对事实的**人称/整合不稳定**：T3 不直答名字、T4 主语错误；T1/T2 偏长。**不能宣称稳定记住或拟人效果成立。**

### 8.2 APP 真实 GUI 3 轮 + 静置 11s（app-builder，19:09:16–19:10:01；默认入口；smoke 配置非默认）

- 入口 `start_surgechat.bat` → `--humanlike --humanlike-realtime`（单 Qwen，隔离 data）；smoke 配置：`--self-talk-mode both --self-talk-min-interval 5 --self-talk-proactive-prob 1.0 --self-talk-trigger-boost 2.0 --auto-start-delay-ms 4500 --auto-hold-ms 11000 --realtime-tick-ms 500`；`load_s≈17s`；exit 0。
- 纯弦：3/3 `raw_history_in_prompt=false`、`kept_history_turns=0`、`history_in_prompt=false`；T1/T2 prompt 231/230 tok、T3 251 tok；T3 fast `facts=["用户今年33岁。","用户叫林见夏。"]`、`gate passed=true used=true selected=["age","name"] block_present=true`；T1/T2 `no_facts`；回复 T3：“**记住了，你叫林见夏，今年 33 岁。**刚才没听清吗？这次说清楚点。”——名字/年龄/主语正确，但多出**“刚才没听清吗？这次说清楚点”奇怪/略带责备尾句**（2B，如实记录）。
- FiLM：3/3 applied；c=3.922/5.165/3.592，z=-.059/1.539/-.483，β=.25，**β_eff=.28397/.27849/.28086**；fallback=false 3/3。
- tick/闭环：`ticks total=32 (cue 8/quiet 14/med 10)`（含静置 11s 由 13→32）；energy 2.065、a_mean/std 1.437/.030、trigger 1.0→eff 1.0、swaps 255、tick_n 32；slow state_norm 1.6455、energy .422、change .834、p_med .047、tone_signal .730、slow_mod=[1.050,1.503,1.030,1.048,1.469,1.807]；loop `closed_loop=true,user_msgs_fed=3,assistant_msgs_fed=3,self_msgs_fed=2,feedback_events=32,f2s_applied=32,s2f_applied=32,turns_fed=3,ticks_since_last_msg=12`；coupled loaded/persisted/n_ticks 32；app_ticks=21；**静置 11s tick 13→32、feedback 15→32、状态持续变化**。
- self-talk 真实 2 条（均 mock=false，proactive 气泡+写历史）：① 19:09:36 “脑子像被轻轻吹过，静得只听见自己的呼吸声。”（p_eff=.14575，cand=1，首条用户消息前）；② 19:09:49 “有点想忙，但又觉得还能歇会儿。”（p_eff=1.0，cand=19，静置中）。`state.self_talk count=2 inner=2 chat=2 self_msgs_fed=2`；`close.turn_count=5`（2 独白+3 对话）；hash 一致、guard tracked 5/back 0/grad 0；全卡显存 4.714/4.767/4.843GB（总量 7.996）、peak alloc 3.579GB。
- 证据：`app/SurgeChat/logs/auto/auto_real_20261219-191001.json`、`app/SurgeChat/logs/selftalk/selftalk_real.json`、`app/SurgeChat/screenshots/07_realtime_real.png`、`08_selftalk_real.png`。
- 备注：GUI 的 2 条独白与 CLI probe 的 1 条独白均来自**非默认 smoke 配置**（短冷却/高概率/boost2.0），不代表默认 11s 内必出；默认默认值防刷屏（min 20s/prob .35/boost 1.5/max 2/min）。

### 8.3 真实重启 + 静置 + self-talk + 重复问题 probe（`realtime_probe_stdout.txt`，28.7s 含加载/关闭，同一 conv）

- 重启：`history=4`、`ticks=12`、`ticks_restored=12`、`loaded_from_disk=true`、loop user4/assistant4/self0/feedback12/closed_loop=true；slow_norm 1.57671、energy .18052、β_eff .27922。
- 静置 idle（alternate，boost2.0）：ticks 13→18；energy .181→.581、slow_norm 1.630→1.633、slow_mod 6 值每 tick 变化、β_eff .2832→.2840；**tick 18 candidate** `p_raw .99974,p_eff 1.0,cand_prob .30214,draw .15579,refractory .3593,chain_budget .8411,chain_len 1`；`qwen_called=false/history_written=false/self_talk=false`；每 tick 13–31ms（含快照/保存）。
- self-talk：**“没什么大不了的，心里很踏实。”**（11 tok，2.06s，prompt 228 tok，`chat=true`，mock=false）；FiLM applied `c=2.7805,z=-1.5263,β=.25,β_eff=.28396,prepare 841ms`；写回 `ticks 19,self_msgs_fed 1,feedback 19,last_feedback.role="self"`；无 raw history 泄漏（`has_prev_user/assistant/selftalk=False`）；`self_talk.jsonl` 1 条；气泡 history turn5；`close.turn_count=6`。
- self-talk 后 6 idle tick：energy .543→1.528、slow_norm 1.542→1.597、β_eff .2766→.2781；ticks 19→25；`ticks_since_last_msg` 1→6。
- 下一轮（重复问题 T5“我今年多大了？”）：`facts=["用户今年33岁。"]`（修复后命中；gate 1.0）、prompt 238 tok、无 T1/T2/T4 raw/无 self-talk raw、有 `【记忆】` 年龄事实；FiLM applied c=2.782/z=-1.52/β=.25/β_eff=.28004；loop user5/assistant5/self1/feedback28/closed_loop=true；ticks 28；**回复：“33 岁。你今年多大？”**——事实已注入但 2B 输出残句+反问，质量差/人称不稳（如实记录；不可宣称稳定）。
- 关闭：asset hash match（fast/tone/coupled）、Qwen hash match、guard ok、coupled_state 786,360B、self_talk count1/inner1/chat1/self_msgs1；GPU 释放至 ~1.45GB。

## 9. 测试

- **全量**：`unittest discover -s tests`（`CUDA_VISIBLE_DEVICES=-1`，mock）→ **Ran 135 tests in 141.371s — OK (skipped=2)**；日志 `logs/humanlike_real/unittest_all_realtime_final.txt`（meta：`unittest_all_realtime_final_meta.txt`）。构成：旧 62（legacy 42+autonomous 7+old string 13）+ `test_humanlike_v2.py` 11 + `test_humanlike_realtime.py` 8 + fast 14 + coupled 16 + tone 24（skipped 2 = 真实 Qwen 可选）；旧 62 全过；hybrid 11/11；realtime 8/8（`test_realtime_final.txt`，44.6s）。
- `tests/test_humanlike_realtime.py` 8 项：① config/CLI flags/默认/互斥/旧 Namespace；② 纯弦 prompt 无 raw + 4 轮 facts/回写计数/β_eff 公式/loop/预算 13,525,013/资产哈希；③ fresh 空会话 idle→candidate→self-talk 真实闭环（inner+chat、self_talk.jsonl、气泡、回写 tick/self_msgs/feedback、cooldown）+ 3 轮对话无 reset + 重启恢复 + 重复问题 T5 事实命中；④ inner/chat(prob0)/off 三模式；⑤ 缺 coupled 资产 fallback（静态 FastRecall+realtime_fallback、tick skipped、self-talk disabled、纯弦仍无 raw）；⑥ hybrid 保留（raw recent、β_eff=.25、autonomous no-op、self-talk skipped）；⑦ CLI mock realtime 3 轮 + /state（纯弦输出、ticks/loop/self_talk、coupled_state.json、无 raw、关闭摘要）。
- fast/coupled 各自：`tests/test_fast_recall_v2.py` 14/14；`tests/test_coupled_string_v2.py` 16/16（fast：含 feedback/f2s/self 回写/重启一致/场门控 quiet vs med）；slow：`tests/test_tone_film_v2.py` 24（skip 2；β 可变/begin(beta=)/纯弦兼容；opt-in real 2 tests 21.4s OK）。
- 真实安全：沿用旧护栏；真实 smoke 未触发危机/F09；mock 安全测试（旧+humanlike）全过；不做新安全策略。

## 10. 已知限制（必须如实）

1. **2B 生成/人称不稳定**：真实 CLI T3 未直答名字（诗意第三人称+隐私自述）、T2 模板续写、T4 “我今年33岁”主语错、T5 “33 岁。你今年多大？”残句反问；APP GUI T3 说对名字/年龄但多奇怪责备尾句；自-talk 真实独白自然但泛（“没什么大不了的，心里很踏实。”/“脑子像被轻轻吹过…”）。**机制（facts/gate/FiLM/loop）生效 ≠ 回复质量稳定；不能宣称稳定记住/拟人成功。**
2. **纯弦记忆边界**：F1d 候选窗口 8 轮（`recall_recent_turns=8`）；更早事实/复杂 topic/自然表达不保证；纯弦无 raw 原文，近期闲聊上下文只经弦状态/记忆块间接保留，比 hybrid 更易忘闲聊（用户已知情）；重复问题/self 占位曾导致 T5 失败，已用“显式驱动当前 user+窗口8+leading-self 对齐”修复并 mock/真实 probe 验证，但仍是脆弱的工程折中，非通用长期记忆。
3. **F1d 只有召回/摘要**：F1d+gold-free 模板/正则；非完整 v5 hybrid / F2a；v5 外部选择器 guard 失败不接；不是语义记忆；`facts` 仅显式实体/偏好/计划等。
4. **slow 两路不混称**：P1 SlowBlackbox→slow_mod→fast（无训练 head，固定映射）；run6 c→FiLM（v3a 16 题双 LLM judge 边界信号，非人评/非情绪真值/非严格 CI>0）；**run6/FiLM slow 不接 fast（按用户 DORMANT）**；P1 slow 不喂 c 给 FiLM；`slow_tone_gain` 是实验性小耦合（未人评/未长测；只缩放 β，可能影响措辞/事实问答稳健性）。
5. **self-talk**：P1 p_speak 是启发式候选（非训练触发器）；`boost` 默认 1.5 仅加 trigger_bias；默认频率下不保证短时间出独白；真实 smoke 用短冷却/高概率/boost2.0（非默认）；候选→独白质量/长度/是否 proactive 仅单机少量样本；真实 2 条（APP）+1 条（CLI probe）不是质量评估；`inner` 只进独白区+self_talk.jsonl，`chat` 才进 history；独白不保证每次自然/相关；高频仍可能分散注意/刷屏（默认 min20s/max2/min 保守，可调）。
6. **场门控长静置**：fast 自测 60 quiet → gate↓ block 空、40 med 恢复；本产品真实静置 11s/6 tick 未见失忆；更久静置后是否稳定未长测；默认 alternate+用户消息 cue+self-talk boost 缓解；必要时调门控/boost 或回 hybrid。
7. **安全**：仅复用旧规则（危机/第三方/谨慎旁路记忆+FiLM+耦合推进；F09 后检；proactive 复用 detect_harmful_advice 抑制气泡）；真实危机/F09 未在本次真实 smoke 触发；不是安全保证/临床评估。
8. **旧 --string exp15 边界**仍适用；旧 12 槽 soft-prefix、旧行为头、旧 slow_l3、旧 128 场只在 classic/--string；不混入 realtime。
9. **资源/部署**：单 Qwen 8GB；真实全卡 4.7–4.95GB（CLI/probe）、APP 4.84GB；启动 ~17–35s（含 Qwen+hash）；每次 self-talk 生成 ~1.4–2.1s + FiLM prepare ~0.6–0.8s 冷/0.06–0.1s 暖；tick 纯 CPU ~13–31ms（含快照/保存；偶发 20–40ms）；APP worker 建议 500ms；coupled_state.json ~675KB（4 轮）→786KB（28 tick+self）；写盘每 5 tick+轮末+写回+close；无多用户/并发/打包/开源。
10. **审计未接**：见 `PRODUCT_INTEGRATION_AUDIT_2026-12-19.md` §2（F2a、v5、旧行为头/soft-prefix/slow_l3/旧场、旧 slow→fast headroom、FiLM 负变体、未训 integrator、向量库、TTS/多模态、新安全策略等）；不把明确失败/负结果的模块接进来。
11. **未验证**：长时稳定性（>数十轮/小时）、真实危机/F09 安全长测、多人评/盲评、calm/warm 真实对比、不同 seed 稳定性、`extractor_system=humanlike` OOD、多用户并发、打包/开源；真实 GUI 全流程由 app-builder 验证（本文件 §8.2 引用其数据，未独立复跑 GUI）。

## 11. 回退/维护

- **回退 hybrid**：不带 `--humanlike-realtime`（或 `--humanlike-hybrid`）；旧 `--string` 用 `--string`；classic 不加 `--humanlike*`。旧 62 测试/旧已交付文档保持。
- **realtime 内降级**：coupled 缺资产/导入失败 → 静态 FastRecall + `realtime.fallback=true, fallback_reason="realtime_fallback: ..."`，`autonomous_tick` `performed:false, skipped:true, skip_reason:"realtime_fallback"`，self_talk disabled，纯弦 prompt 仍无 raw；`--realtime-slow-tone-gain 0` 关 β_eff；`--self-talk-mode off` 关自言自语；`--realtime-slow-mod-scale 0` 关慢→快；fiLM 失败/缺资产 → base（`film_applied=false, reason`）。
- **资产/依赖**：`surge_string_v2/assets/coupled/{vendor/string_coupled_p1.py,slow_blackbox.py,MANIFEST.json}` + 复用 `assets/fast/**`；更新任何资产→更新 `HUMANLIKE_V2_MANIFEST.json` SHA、跑 `test_humanlike_realtime.py`+fast/coupled/tone 测试+真实短 smoke；`coupled_string.py`/`tone_film.py` 属 fast/slow，产品不擅改（本轮产品改动只在 `realtime_adapter.py`、`engine.py`、`config.py`、`cli.py`、`config/default.json`、测试、文档）。
- **不删**：`logs/humanlike_real/realtime_*`、`logs/humanlike_real/state`、旧 hybrid 证据、旧 string 证据；`measured_runtime.json` 未手改。

## 12. 交接

- **app-builder**：默认入口 `--humanlike --humanlike-realtime`；worker 500ms 调 `autonomous_tick(1)`（对话中暂停）；`self_talk.due` 时 worker 调 `engine.generate_self_talk(trigger=self_talk.last_event)`；读 `state.humanlike.realtime`（快/慢/slow_mod/β_eff/gate/ticks/loop/feedback/self_talk）、`state.self_talk`、`record["self_talk"]`/`record["humanlike"]`；真实 GUI 证据 `07_realtime_real.png`/`08_selftalk_real.png` + `auto_real_20261219-191001.json`/`selftalk_real.json`（已产）。
- **root**：用户试用说明（默认入口实时纯弦；旧 hybrid/classic/string 入口；参数在 `config/default.json`/CLI；默认防刷屏、真实 smoke 用短冷却；能力边界/质量如实）；是否把 APP 真实证据并入最终报告；`docs/design/CURRENT.md`/`OPEN_SOURCE_HANDOFF` 更新；是否打包/开源另定；GPU 已释放（~1.45GB）。
- **不能声称**：真实“拟人成功/稳定记住/情绪真实/闭环提升质量/人评通过/安全已解决/打包发布”；**可以说**：上述闭环各环节真实接上并有真实单 Qwen CLI+probe+APP GUI 证据；旧路径保留；135 tests OK；预算/哈希/guard/资产一致；边界如实。
