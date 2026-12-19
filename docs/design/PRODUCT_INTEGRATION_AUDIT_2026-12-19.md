# 产品接线审计：做了但没接的 → 现在接在哪 / 为什么暂不接（2026-12-19 19:10）

> 用户 18:55：“把做好的都接上；看看还有没有做了没接的（除明确暂时不接的如 slow 不接 fast）。”
> 范围：SurgeChat 拟人弦 v2（`--humanlike` hybrid）→ **实时纯弦**（`--humanlike-realtime`）+ **self-talk 自言自语闭环**。仅审计“机制是否接进产品引擎/生成/状态/APP”，不改训练、不读 test、不做新安全规划、不扩参、不打包。
> 证据：`product/surge_chat_v0/surge_string_v2/{coupled_string,fast_recall,tone_film,realtime_adapter,engine,config}.py`、`surge_chat/{engine,cli}.py`、`config/default.json`、`tests/test_humanlike_realtime.py`、`logs/humanlike_real/realtime_*`、`logs/string_integration/realtime_real_probe.py`。

## 1. 本轮新接上的（之前“做了但没接/只内部涨落”）

| # | 之前做过的东西 | 之前状态 | 现在接在哪（真实路径） | 验收/证据 |
|---|---|---|---|---|
| 1 | P1 持久快弦 `FastFieldP1` | exp30 诊断脚本内部 | `CoupledStringRuntime`（`assets/coupled/vendor/string_coupled_p1.py`）；`HumanlikeEngine` 每会话持久 runtime；`recall`/`on_message`/`tick_idle` | 真实 CLI 4 轮：energy .15→.18、swaps 19→229；mock fresh bootstrap tick 1 起 energy/amplitude 可见；`state.local.realtime.fast` |
| 2 | P1 慢弦 `SlowBlackbox` + `slow_mod` 6 量 → 快弦 | exp30 P1 内部 | `slow_mod`：gain_a/noise_amp/med_I/attention_temp/swap_rate/trigger_bias 每 tick 调制 fast（`StringCoupledP1._apply_mods`）；`slow_mod_scale` 可调（默认 1.0） | 真实：slow_mod 6 值随轮/随 tick 变化；`realtime.loop.slow_to_fast.status=active`；`slow_mod_scale=0` 可关（`tests` 配置路径） |
| 3 | 快→慢反馈（salience/trigger/swap/event → 64-d → SlowBlackbox） | fast 18:43 旧版没有；fast 18:52 补齐 | `_feedback_step`：每 message/idle tick 后 fast trigger/energy/a/attn/swaps/top-node 签名 → 64-d → `SlowBlackbox._step(kind='message', features=fb)`；`feedback.weight=.85`；role weight user/assistant/self/idle | 真实：`feedback_events=12`（4 轮，每轮 user+assistant+quiet=3）、`f2s_applied=12`、`fast→slow=active`、`closed_loop=true`；`feedback.last_feedback.slow_delta` 可读；mock `feedback_events` 同步增长 |
| 4 | P1 `p_speak` / 候选 / 不应期 / 链长 / 候选日志 | exp30 P1 内部；tick_idle 只返回 field/slow | fast 最终 `tick_idle` 返回 `events[]/candidates[]/last_event/self_talk{}`（逐 tick：candidate、p_speak_raw/eff、cand_prob、draw、refractory、chain_budget、chain_len、phase）；product `autonomous_tick` 透出 `self_talk{candidate,events,due,p_speak_*,cooldown,quota,...}` | `tests/test_humanlike_realtime.py::test_fresh_idle_ticks_self_talk_closed_loop_and_restart`、真实 probe：tick 18 candidate（p_raw .99974/p_eff 1.0/cand_prob .302/draw .156/refractory .359/chain_len 1） |
| 5 | 自言自语/主动开口 | **之前完全没接**（P1 只内部采样） | `engine.generate_self_talk(trigger=None)`：纯弦独白 prompt（静态独白 system + `【此刻】` 状态提示 + 可选 `【记忆】` + 固定指令；**无 raw history**）；单 Qwen + FiLM（`prepare(完整历史, current=上次用户句或 "", system_prompt="")`；`begin(beta=β_eff)`）；mock `[独白 mock]`；输出清理/长度限制；写回 `runtime.on_message("self", text)` + `self_talk.jsonl`；`inner` 仅独白区、`chat/proactive` 追加 assistant-only 气泡（`proactive=true/kind="self_talk"`，user="" 不污染用户消息）；现有 `detect_harmful_advice` 复用（命中抑制气泡，不新增策略） | 真实 probe：候选→`generate_self_talk` → “没什么大不了的，心里很踏实。”（11 tok，1.38s，prompt 228 tok，无 raw 泄漏）；FiLM applied β_eff .28396（c=2.7805/z=-1.5263）；回写 `ticks_delta=1/self_msgs_fed=1/feedback_events+1`；气泡进 history turn5；`self_talk.jsonl` 1 条；mock inner/chat/not_selected/off/cooldown 测试全过 |
| 6 | assistant 回复回写耦合弦 | 之前 hybrid 只写产品 history | `on_assistant`：`runtime.on_message("assistant", reply)` + `assistant_quiet_ticks=1` quiet + `turn_med_ticks=0` + `save(force=True)` → `coupled_state.json`；`loop.assistant_msgs_fed`/`writeback.last_writeback_at` | 真实 CLI：user 4/assistant 4，ticks 12（每轮 user+assistant+quiet），feedback 12；`closed_loop=true`；重启后 `ticks_restored=12`、state 文件 675KB |
| 7 | 持久 runtime / 跨轮 / 重启恢复 | 之前 hybrid 无持久慢状态（每轮重算）；P1 只在诊断里 pickle | `state/<conv>/coupled_state.json`（JSON 容器 + base64 pickle `state_dict`，保真；另 `coupled_state.meta.json`）+ `self_talk_state.json`；`load_state_dict` 恢复 history/vocab/fast 数组/slow state/RNG/tick/feedback/self_talk counters；tick 每 `persist_every_ticks=5` + 轮末 + 自写回 + close 落盘 | 真实 probe：`loaded_from_disk=True, ticks_restored=12`，随后 idle 13→18、self-talk、T5 后 ticks 27；`close` asset hash match |
| 8 | 场门控 fast 召回（facts/顺序/是否注入由场/慢弦决定） | F1d 静态 FastRecall（hybrid） | `CoupledStringRuntime.recall`：`FastRecall` candidates → `gate = sigmoid(field_weight*(field_signal*slow_factor - gate_center)/gate_temp)`；`adaptive_topk`；`fact_threshold`；`field_rel`/`f1d_salience`/`field_bonus`；`min_gate`；`top_k=2`；无候选/门控抑制→空 block | 真实 CLI：T3 命中“用户叫林见夏。”、T4 命中“用户今年33岁。”；T1/T2 无；mock 测试 gate/selected/dropped；fast 诊断记录：quiet 60 tick 后 gate↓→block 空，med 40 tick 后恢复 2 facts（fast 自测；本产品 60+40 tick 未做真实长测，列限制） |
| 9 | 慢弦 → FiLM β（新增小耦合） | 之前 FiLM β 固定 0.25 | `slow_tone_signal`：持久 P1 slow 状态（state_norm/energy + slow_mod 6 量归一组合，[-1,1]）；`beta_eff = beta_base * clip(1 + slow_tone_gain*slow_tone_signal, 0.75, 1.25)`；默认 `slow_tone_gain=0.2`，`--realtime-slow-tone-gain` 可调，0=严格原 v3a；`tone.begin(beta=β_eff)`（slow 18:44 提供）；只调残差强度，不改 run6 c/z 方向 | 真实 CLI：β_eff .271/.28269/.2864/.28494 随 slow signal .4199/.6538/.7281/.6988；真实 probe：self-talk β_eff .28396；T5 β_eff .2781；`slow_film.beta_eff_applied == beta_eff`；mock 测试公式逐轮校验；`beta_eff_applied=None`（mock 未挂 hooks） |
| 10 | slow+FiLM v3a（run6 c → L12+L16） | hybrid 已接（最近原文 prompt） | realtime 仍接；`tone.prepare(history=完整历史, current=user, system_prompt="")`（不传纯弦 prompt/最近 2–4 轮；slow 18:42 确认纯弦兼容）；`begin/end` 只包生成；`extractor_system=""` v3a 校准默认；`generation_prompt_independent/pure_string_prompt_compatible` 入记录 | 真实 CLI 4/4 applied；probe self-talk + T5 applied；c/z 记录；真实 5 轮 hybrid 早前亦 5/5；slow 真实短测 c=3.6239/z=-.4423 复现 |
| 11 | 纯弦当上下文（prompt 无 raw recent） | 上一版 hybrid prompt 含最近 2–4 轮原文 | realtime：`build_prompt([], current, system)`；system = 静态 behavior3 + 可选门控【记忆】块（+安全 addendum）；**无最近原文**；`raw_history_in_prompt=false`、`recent_turns_used=0`、`kept_history_turns=0`、`leak_check.checked=true`；历史只喂弦/召回/tone.prepare | 真实 CLI/probe：prompt 长度 226–302 tok；`has_T1_raw=False/has_coffee_raw=False`；T3/T4/T5 facts 正常；mock 测试断言 T3 prompt 不含 T1/T2 原文、含当前+记忆块 |
| 12 | `autonomous_tick(n)` 真实闲时涨落 | humanlike hybrid 下是 no-op | realtime：`autonomous_tick(n, mode=None)` → `HumanlikeEngine.tick_idle` → `CoupledStringRuntime.tick_idle(n, quiet_idle|meditation)`（`idle_mode=alternate` 默认）；无 Qwen/不写 history/不自言自说；`performed=true`；session `autonomous_ticks`/`realtime_ticks`；fresh 无消息也可 bootstrap tick；每 `persist_every_ticks` 写盘 | 真实 probe：重启后 13→18 tick（energy .18→.58、slow_norm 1.57→1.63、β_eff .279→.284、swaps 258→341），tick 18 candidate；self-talk 后 6 tick energy .54→1.53、slow_norm 1.54→1.60、β_eff .2766→.2781；`qwen_called=false/history_written=false/self_talk=false`；mock 测试 fresh 空会话 tick + 冷却/配额 |
| 13 | 快弦/慢弦状态进 UI/状态 | 之前 hybrid 只显示 fast facts/c/z | `state()["humanlike"]["realtime"]`（live 快照，无 tick/无模型，<1ms 级）含 fast{energy,a_mean,a_std,a_top,attn_peak,trigger,trigger_raw,trigger_eff,trigger_bias,swaps,n_ticks,tick_n,top_tokens}、slow{state_norm,energy,change,p_med,slow_mod[6],slow_mod_named,tone_gain,tone_signal,beta_base,beta_eff}、slow_tone、gate、ticks、loop、feedback、self_talk、coupled、tick_plan；`state()["self_talk"]` 顶层；`record["humanlike"]["realtime"]/["self_talk"]`；`humanlike_full["realtime"]`；APP 卡/独白区/worker 由 app-builder 读这些键 | `state` 示例见 `logs/humanlike_real/`；`tests` 断言键；app-builder `tools/verify_all.py` 19:06 mock 全 PASS（含 realtime UI 66/66、selftalk UI 23/23） |
| 14 | 既有安全护栏（危机/第三方/谨慎/F09/有害建议后检） | hybrid 已复用 | realtime 同样复用 `surge_chat/safety.py` 原规则：crisis/third_party/caution → 记忆块+FiLM+耦合弦推进全部旁路、addendum、缓冲/兜底、on_text 只出兜底；F09 健康话题缓冲+审后；proactive 独白/气泡复用 `detect_harmful_advice`（命中抑制气泡，替换中性独白）；未改阈值/文案/规则，未新增安全规划 | 旧安全回归 + humanlike 安全测试全过（full suite）；realtime 安全旁路路径代码复用同一逻辑；真实 smoke 未含危机/F09（限制） |
| 15 | 旧 hybrid / 旧 `--string` / classic | 上一版已交付 | **保留**：`--humanlike`（不带 realtime）= hybrid（最近原文+静态 FastRecall+FiLM）；`--humanlike-hybrid` 可强制覆盖 config；`--string`/旧 `surge_string` 完全未动；classic `history+field` 未动；`--humanlike-realtime` 与 `--string` 互斥 | `test_humanlike_v2.py` 11/11；`test_humanlike_realtime.py` hybrid 测试；旧 62 tests；full suite 135 OK (skipped=2) |
| 16 | 产品持久化/日志/会话 | hybrid 已有 | realtime record 写 `history.jsonl`、`session.json`（realtime_ticks/loop/self_talk 字段）、RunLogger、`coupled_state.json`、`self_talk.jsonl`；proactive 气泡单独记录（user=""，不污染 user 消息）；`self_talk_state.json` 记录 cooldown/count | 真实 CLI/probe state 文件核查；重启后 counts/last_text/ticks 恢复；`close()` 外部资产哈希（fast/tone/coupled）一致 |

## 2. 明确暂不接（以及为什么）——不要乱接

| 项 | 原产物 | 现状/原因 | 后续触发条件 |
|---|---|---|---|
| F2a 第二召回头 | exp30 F2a assert/checkpoint | 未打包/未接（F1d only）；没有证据需要第二头；F1d 已满足 name/age/pref；避免 eval-gold/额外参数 | 若要提升复杂 topic 召回，先离线验证 F2a/F1d 对比与无 gold 冲突 |
| v5 外部豆包选择器 | exp30 v5 hybrid | **不接**：外部 LLM 选择器 guard 失败/评测不符合（fast 报告）；本机 runtime 不依赖外部 API | 仅在 guard 修好且离线复现通过后另议 |
| 旧 exp17 16 槽 soft-prefix（fast 6+slow 6+behavior 4） | `surge_string` + old checkpoints | 仍在旧 `--string` 可试；不混入 humanlike/realtime（用户要“纯弦当上下文”，内容走 F1d 记忆块、语气走 FiLM）；旧 soft-prefix 12 槽与新 FiLM 同时注入会双重语气/难归因；旧 exp15 边界仍适用 | 作为单独对照模式另行评估（不默认） |
| 旧 128-token 手写场 + 旧 readout + 旧 idle tick | `field_real`/`readout` | classic 路径保留；humanlike/realtime 不加载旧场/旧 idle；realtime 用 P1 持久快弦；hybrid 不跑场 | 不回接；旧路径只作对照/回退 |
| 旧 exp18 行为头（bh_state_v1 3.15M 等） | old `--string` 已接 | 旧 `--string` 仍可用；新 coupled 不直接搬（行为头输入是旧 field/soft-prefix 训练分布；humanlike 用 behavior3 静态 prompt + FiLM；避免未经验证的迁移/扩参） | 若离线迁移验证+预算/评测通过再议 |
| 旧 exp19 slow_l3（训练版 soft-prefix） | old `--string` | 同上，仅旧 `--string`；realtime 的 slow 是两个独立读出：P1 SlowBlackbox→slow_mod→fast；run6 c→FiLM；不加载 slow_l3 | 不混用 |
| 旧 slow→fast headroom（exp31 “slow 接 fast 场”的 DORMANT 设计） | exp31 FiLM/FastField 研究 | **按用户明确口径暂不接**：run6/FiLM slow 不向 fast 注入（避免单模型两套慢弦互扰）；realtime 已有 P1 SlowBlackbox→slow_mod→fast 这条慢→快 | 保持 DORMANT；不把 run6 c 接到 fast |
| FiLM v3b / CFG / c-dropout / slow→α 等 | exp31 负结果/未采纳 | **不接**：证据负/未验证；只用 v3a β=.25 base + 新 β_eff 小耦合（实验性、非人评） | 不默认；需新证据 |
| soft-prefix / teacher steering / hard token / α 调制 | exp17/E1 等 | **不接**：旧实验负/未成立/非本路线；humanlike 是文本记忆块+FiLM，不做连续前缀或 teacher 注入 | 不默认 |
| E1 behavior1 / behavior2 文案 | exp31 E1 | 淘汰；当前 behavior3 静态 prompt；`explicit_warm` 只作为暖度上界参考，不是产品模式（warm profile 只加 prompt 语气句） | 不默认 |
| integrator / idea fusion / 其他未训小头 | 研究草稿/按需 | 未训/未接；不扩参（预算外挂当前 13,525,013；余量 712M 但不为接而接） | 有独立验证再说 |
| 旧 exp6 neural field / exp11/12 sparse field | classic `--backend` 实验 | 仍只在 classic 实验；不接 humanlike | 不接 |
| 多用户/并发会话/跨设备同步 | — | 单会话 state/<conv>；单 Qwen；APP 单机；不做并发多用户 | 产品化另立 |
| 向量库/长期记忆（超 F1d 窗口） | — | 未做；realtime recall 窗口 8 轮（`recall_recent_turns=8`）；更早事实可能掉出候选（真实 probe 曾因窗口 4 + 重复问题失效，已修：窗口 8 + 显式驱动当前 user；仍有限） | 可加事实账本/检索，但需避免“不是 F1d”与额外复杂度 |
| TTS/语音/图像/视频/3D/GUI 自动操作 | — | 不在本引擎范围；用户未要求；无生成模型接入 | 由独立能力位处理 |
| 新安全规划/策略/评审/额外安全文档 | — | **不做**（用户 18:12/18:35 口径）：仅复用既有确定性护栏/后检；真实 crisis/F09 长测未做 | 用户明确要求再做 |
| 开源/打包/提交 | — | 未做（本轮不做；只本机可试） | 用户/root 决定 |
| 训练/微调 Qwen、LoRA、读 test、eval-gold | — | 未做；Qwen 前后哈希一致、guard 违规 0；无 test 读取；fast/slow/coupled 各自 gold-free | 保持不做 |

## 3. 已知“接上但仍不完美/需如实说明”的闭环缺口

1. **fast→slow 反馈是真实非文本事件**（fast 最终：trigger/energy/a/attn/swaps/top-node → 64-d → SlowBlackbox `_step(kind='message')`），`closed_loop=true` 判据：`f2s_applied>0 AND assistant_msgs_fed>0 AND coupled active`；`last_feedback.slow_delta` 可验证；但慢弦影响强度未做长期人评/统计，仍是实验性。
2. **self-talk 质量与频率**：真实 probe 独白 “没什么大不了的，心里很踏实。” 自然但泛；`boost=2.0`/`proactive_prob=0.9`/`min_interval=4s` 是 smoke 配置，非默认（默认 boost 1.5/prob .35/min_interval 20s/max 2/min），默认不会刷屏；独白 prompt 长度 ~228 tok、生成 11–16 tok、~1.4–2.1s（真实 4060 8GB）。
3. **纯弦记忆**：窗口 8 轮内事实+场门控可命中；实测 CLI T3/T4 名字/年龄成功；probe 在修复前 T5 因“同一问题重复 + 窗口 4 + self 占位”失败（回复“我没法知道你的年龄”），修复后 mock 重复问题 T5 命中 `用户今年33岁。`、显式驱动 user5；真实需重跑确认（见 `PRODUCT_REALTIME_STRING_2026-12-19.md` §真实 smoke 更新）。更早事实>8 轮/复杂 topic 仍可能丢；纯弦比 hybrid 更易忘最近闲聊（用户已知情）。
4. **2B 人称/整合不稳定**：hybrid 真实 GUI T3 曾“我叫林见夏”；realtime 真实 probe 在无事实时曾“我今年没有具体年龄/你多大了”及“我没法知道你的年龄…”；即使 facts 命中也可能措辞/人称不稳；不能宣称稳定记住。
5. **场门控/长 quiet**：fast 自测 60 quiet 后 gate↓ block 空、40 med 恢复；真实长静置后事实召回是否稳定未长测；默认 `idle_mode=alternate`、self-talk/用户消息 cue 可恢复；若长 quiet 把门控压太低需调 `gate_center/fact_threshold/boost` 或用户消息恢复。
6. **安全**：只复用（危机/第三方/谨慎旁路记忆+FiLM+耦合推进；F09 后检；proactive 复用 `detect_harmful_advice` 抑制）；真实 smoke 未含危机/F09；不是安全保证。
7. **APP 真实 GUI realtime/self-talk**：app-builder 19:09 起跑唯一真实 GUI 3 轮 + 静置 11s + 自截图（07/08）；结果见其 `app/SurgeChat/logs/humanlike_real/` 与 root 文档；产品侧不代述未核实的 UI 细节。
8. **旧 `--string` exp15 边界**仍适用（自然 NLL/风格信号有，自然事实承接未成立），与 humanlike/realtime 不混谈。

## 4. 一句话

“持续思考（idle tick）+ 回复/独白回写 + 快→慢反馈 + 慢→快 slow_mod + 慢→FiLM β_eff + 场门控召回 + 纯弦无 raw + self-talk 候选→独白/气泡→回写→持久化”已在**真实单 Qwen CLI + probe**里跑通并有状态证据；旧 hybrid/--string/classic 保留；F2a/v5/旧行为头/旧 soft-prefix/旧 slow→fast headroom/FiLM 负变体/未训头明确不接；安全仅复用；质量/人称/长时/人评边界如实记录，不宣称“已拟人成功”。
