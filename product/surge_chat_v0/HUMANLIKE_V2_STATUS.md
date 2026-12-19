# 拟人弦 v2（humanlike）产品侧状态 — 2026-12-19 18:20

> 实验成品档；**不是开源/打包版本，不是“已像人/已成立”的结论**。完整记录：`docs/design/PRODUCT_HUMANLIKE_V2_2026-12-19.md`；资产/文件清单与 SHA：`HUMANLIKE_V2_MANIFEST.json`；参数：`TUNING.md §6`；用户说明：`README.md §8.10/§10.7`。

## 1. 当前状态（一句话）

`--humanlike`（`humanlike.enabled`）已打通：产品 `ChatEngine` 创建 `surge_string_v2.HumanlikeEngine`，接上 **fast 召回（F1d）`【记忆】` 块 + 最近 2–4 轮原文 + behavior3 系静态 system + slow+FiLM v3a（L12+L16, β=.25）hooks**，单冻结 Qwen；旧 `history+field` 与旧 `--string` 保持；APP 桌面/开始启动器默认带 `--humanlike`（app-builder）。**mock 106 tests OK（skipped=1）+ 真实 CLI 5 轮 smoke + APP 真实 GUI 3 轮 smoke 均已跑**（真实 GUI 由 app-builder 完成）；GPU 已释放（`nvidia-smi` 1362MiB/8188MiB）。

## 2. 启用 / 回退

- 产品 CLI：`python -X utf8 -m surge_chat --humanlike`（`--mock` 可离线；`--humanlike-profile balanced|calm|warm`；`--humanlike-beta/--humanlike-recent-turns/--humanlike-temperature/--humanlike-max-new-tokens`）。**产品默认/旧 `--string` 不动**。
- APP：桌面/开始 `SurgeChat.lnk` 默认 `pythonw main.py --humanlike`；旧档入口 `start_surgechat_classic.bat`、旧弦 `start_surgechat_string.bat`（app-builder）。
- **互斥**：`--humanlike` 与 `--string` 同时给会 SystemExit；config 同时 `humanlike.enabled=true` 与 `string_core.enabled=true` 也报错。
- 回退：不加 `--humanlike` 且 config `humanlike.enabled=false` → 旧 `history+field`；旧 `--string` 用 `--string`；`--humanlike` 内关 fast：`humanlike.fast.enabled=false`；关 FiLM：`humanlike.tone.enabled=false`（或 beta=0）；缺资产/失败自动 base + `fallback/fallback_reason` 如实标注。
- `autonomous_tick` 在 humanlike 下显式 no-op（`skip_reason="humanlike_mode"`）；GUI 不启 idle tick；旧手写场/idle 不在 v2 使用。

## 3. 参数与预算（当前实测）

- **外挂**：fast 2,313,469 + FiLM 942,464 + run6 slow 8,400,640（保守按完整 state；运行时只实例化 604,940 子集）= **11,656,573**；+ Qwen 2,274,069,824 = **2,285,726,397 < 3B**（余量 714,273,603）。
- **默认拟人参数**：profile balanced；behavior3 系静态 system；`recent_turns=4`；`temperature=.75`、`top_p=.90`、`repetition_penalty=1.08`、`max_new_tokens=160`、`sentence_stop=true`、软停 64 tok/48 chars；FiLM `beta=.25`、L12+L16；fast `recent_turns=4`；`extractor_system=""`（v3a 校准默认 SYS_HARNESS）。
- 档位：calm（temp .65/top_p .86/max_new 128/recent 3/软停 56+44）；warm（.82/.92/176/recent 4，仍禁套话）。完整表见 `TUNING.md §6`。
- F1d 场参数（cue_strength=3.0、hist_strength=3.0、hist_ticks=10、med_I=0.6、sigma_a=0.05、swap_p0=0.0）已离线烘焙进特征/头，**不是运行期旋钮**。

## 4. 真实 CLI 5 轮 smoke（2026-12-19 18:15；单 Qwen，balanced，`humanlike_real_smoke_1`）

- 输入：①你好，我叫林见夏，今年33岁。②我平时喜欢喝手冲耶加雪菲。③你还记得我叫什么名字吗？④我今年多大了？⑤给我讲个笑话吧。
- **fast 召回**：T3 → `用户叫林见夏。`（1 条）；T4 → `用户今年33岁。`（1 条）；T5 讲笑话无记忆块（符合“非记忆问题不注入”）；T1/T2 无。
- **slow+FiLM**：5/5 `film_applied=true, reason="applied"`；c=3.733/2.962/3.264/3.117/4.221；z=-0.30/-1.29/-0.91/-1.09/+0.32；β=.25；prepare 首轮 627ms、后续 64–78ms。
- **性能**：首字 0.10–0.32s；每轮总 1.39–2.70s（含生成）；`stop_reason=eos` 5/5；全卡显存 4.689→5.035GB / 7.996GB（allocated 3.525GB，peak 3.601GB）。
- **完整性**：Qwen 哈希前=后 `d88e7e3f…`；外部资产哈希一致；guard 跟踪 5 次/backward 0/optimizer 0/grad-enabled 0；fallback 0 轮；无第二 Qwen；无训练/在线反传。
- **回复（如实）**：
  1. “你好，林见夏。33 岁，正好是职业和生活的分水岭。今天有什么想聊聊的？比如最近工作上有新挑战，还是对某个话题好奇？”（略生硬/偏长）
  2. “手冲耶加雪菲，豆子很讲究。你平时喜欢什么方法？直接滴滤、快洗还是其他？”（自然追问）
  3. “记得。你叫林见夏，今年 33 岁。最近有什么想聊的吗？”（名字/年龄正确）
  4. “我刚才说了，你今年 33 岁。如果不确定，可以确认一下你的生日月份或日期。需要我帮你推算吗？”（年龄正确；措辞略怪/过度延伸）
  5. “笑话有点冷，是那种让人会心一笑的。 我有时候也会觉得，如果时间能倒流，或许就能早点学会怎么跟陌生人打招呼。你觉得这个笑话好笑吗？”（不像笑话/空泛）
- **结论**：fast 命中与 FiLM 生效是机制事实；**回复质量不稳定（2B + prompt 限制，T1/T5 偏长/模板化），不等于“拟人效果已成立”**。真实 smoke 未含 crisis/F09；安全为 mock 测试 + 既有回归覆盖，不是安全保证。
- 证据：`logs/humanlike_real/real_smoke_stdout.txt`、`logs/humanlike_real/state/humanlike_real_smoke_1/{history.jsonl,session.json}`、`logs/humanlike_real/logs/sessions/`、`logs/humanlike_real/unittest_all_final.txt`。

### 4.1 APP 真实 GUI 3 轮 smoke（app-builder，18:16:47–18:17:30；`start_surgechat.bat` 默认 `--humanlike`，pythonw，单 Qwen，隔离 `data/hl_real_*`）

- load_s=10.982；3/3 eos、`fallback=false`；T1 2.34s/首字 0.99/32tok；T2 1.29s/0.179/27tok；T3 1.96s/0.186/42tok；slow_film 3/3 `film_applied=true, hooks_active_during_generate=true`；prepare 630/61/67.5ms；c=3.928/5.225/3.920，z=-0.051/1.616/-0.062；T3 fast `used=true, n=2, block_present=true, facts=["用户今年33岁。","用户叫林见夏。"]`；T1/T2 fast empty_history/no_facts；全卡显存 4.689/4.740/4.812GB（total 7.996），peak alloc 3.594；预算 2,285,726,397；哈希一致 d88e7e3f…；guard tracked 3/back 0；hold 14s 自动关闭正常（18:17:26 close）→ exit 0。
- **重要如实记录（主语错误）**：T3 回复“记得。**我叫林见夏，今年 33 岁。**你最近有没有特别想问我的事？…”——fast 事实与 `【记忆】` 注入正确，但 2B 把“你叫”说成“我叫”；CLI 5 轮同题 T3 说对过“你叫林见夏”→ **2B 生成/整合不稳定，不是 fast 漏召回；不能宣称稳定记住**。
- **截图侧栏耗时口径**：`app/SurgeChat/screenshots/06_humanlike_real.png` 侧栏“tone 准备 1950ms”是抓图时 app 旧映射把 `slow_film.elapsed_ms`（整轮 prepare→生成结束；T3=1950ms）误当 prepare；真实 `prepare_ms=67.5ms`。app 已改用 `prepare_ms/tone_prepare_ms`，并以 mock 重拍 `06_humanlike_mock.png` 验证；遵守“真实只跑一次”，真实图未重拍，已在 app 报告注明。
- 证据：`app/SurgeChat/logs/humanlike_real/REAL_SMOKE_RESULT.md`、`app/SurgeChat/logs/auto/auto_real_20261219-181730.json`、`app/SurgeChat/screenshots/06_humanlike_real.png`（app-builder 产出）。

## 5. 测试

- 全量：`python -X utf8 -m unittest discover -s tests` → **106 tests OK（skipped=1，59.2s；`CUDA_VISIBLE_DEVICES=-1`）**；日志 `logs/humanlike_real/unittest_all_final.txt`。构成：旧 62 + `test_humanlike_v2.py` 11 + fast 14 + tone 19（默认 skip 真实 Qwen 1 项）。
- `tests/test_humanlike_v2.py` **11/11**：默认关旧路径；CLI flag/profile/互斥/旧 Namespace；3 轮+重启+预算+资产哈希+close；recent_turns 上限（fast 仍读全历史）；fast/tone 缺资产 fallback；autonomous no-op；crisis/third_party 上下文/caution 旁路记忆+FiLM；F09 有害建议/医疗豁免；CLI mock 3 轮+重启。
- 旧 62 项（legacy + string_core + autonomous）全部保持通过；`surge_chat/safety.py` 未改；`app/` 未改（app-builder 负责，真实 GUI smoke/截图由其跑）。

## 6. 已知限制（必须如实）

1. **fast=F1d only**（F2a 未打包；不是完整 v5 hybrid）；gold-free 模板/正则 + F1d 显著性；复杂 topic/自然表达不保证；非记忆问题不注入；自测 14 项不是泛化保证；命中样例仅限本次自造对话。
2. **slow+FiLM v3a** 证据仅 16 题双 LLM judge（非人评）：B 无明显负面；slow 参与是边界信号（非严格 CI>0；slow≈high；非情绪真值/非“像人”成功）；人评 PENDING；v3b/CFG 未采纳；`c` 不是情绪真值；`film_applied=true` 不代表更拟人。
3. **对话质量**：真实 5 轮 CLI 里名字/年龄正确、咖啡能接；但 T1/T5 偏长/模板化/笑话失败，偶尔超出“2–4 句/≤100 字”；**APP GUI T3 出现主语错误（“我叫林见夏”）**，fast 注入正确但 2B 整合/人称不稳定，不能宣称稳定记住；行为3“不主动给建议”与用户明确问办法有张力（prompt 允许明确问办法时给简短建议）。
4. **模型/资源**：单 Qwen 3.5-2B 冻结；8GB 实测全卡 5.04GB；slow prepare 首轮 ~0.6s；未打包/未开源；未读 test；未训练/微调 Qwen；无 LoRA/在线反传。
5. **安全**：既有确定性护栏原样复用（未新增/不调优）；真实危机/F09 未在本次真实 smoke 触发；mock 单测覆盖，长测/专家审阅未做；best-effort，非临床评估。
6. **旧 `--string`** 的 exp15 最终边界（自然 NLL/风格有信号，但自然事实承接未成立；见 README §10.6）仍然有效，不与 humanlike v2 混谈。
7. 未验证：长时间稳定性、盲评/人评、多用户/并发、`calm/warm` 真实生成对比、`tone.extractor_system=humanlike` OOD 效果。APP 真实 GUI 3 轮已由 app-builder 完成（证据见 §4.1；主语错误已如实记录）。

## 7. 交接/待办

- **app-builder**：真实 GUI 3 轮 + 截图 `06_humanlike_real.png` 已完成（18:16:47–18:17:30；证据见 §4.1）；`meta["humanlike"]`/UI 多键容错已做；旧档/旧弦入口回归已过；真实截图的“tone 准备 1950ms”旧口径已在 app 报告注明。
- **root**：协调最终用户试用手册（双击哪里、切回旧档、参数在哪改）、`docs/design/CURRENT.md`/`OPEN_SOURCE_HANDOFF` 更新、是否打包/开源后续另定；`config/measured_runtime.json` 未手改（真实 smoke 用隔离配置 `measured_runtime_file:""`）。
- **维护**：换 fast/tone 资产后重算 `HUMANLIKE_V2_MANIFEST.json` 的 SHA；改 `surge_chat/safety.py` 不影响 humanlike（它直接 import 产品安全函数，无 vendor 副本）；改 `surge_string_v2/fast_recall.py`/`tone_film.py` 属 fast/slow 负责人，改后跑 `tests/test_humanlike_v2.py` + 各自测试。

---

# 增补：实时纯弦 + self-talk 状态（2026-12-19 19:20；APP 默认入口）

> 完整记录：`docs/design/PRODUCT_REALTIME_STRING_2026-12-19.md`；接线审计（做了没接/暂不接）：`docs/design/PRODUCT_INTEGRATION_AUDIT_2026-12-19.md`；参数：`TUNING.md §7`；README §8.11/§10.8。hybrid 状态见上文 §1–§7（仍保留）。

## R1. 当前状态

- `--humanlike-realtime`（隐含 humanlike；APP 默认入口 `--humanlike --humanlike-realtime`）已接：持久 **P1 快弦 + P1 SlowBlackbox**（`CoupledStringRuntime`，纯 CPU）→ `slow_mod 6→fast` + **fast→slow feedback** → **场门控 F1d 召回** → **纯弦 prompt（静态 behavior3 system + 门控【记忆】块 + 当前消息；无 raw recent history）** → 单 Qwen + slow+FiLM v3a（run6 c 方向 + **持久慢弦→β_eff**）→ **user/assistant/self 回写** → **idle `autonomous_tick→tick_idle`** → **self-talk 候选→独白/主动气泡→回写→持久化**。持久化 `state/<conv>/coupled_state.json`（JSON+base64 pickle state_dict，保真）+ `self_talk_state.json`；重启恢复 ticks/fast/slow/loop/self_talk；缺 coupled → 静态 FastRecall + `realtime_fallback` 明示。
- 旧 hybrid（`--humanlike` 或 `--humanlike-hybrid`）、旧 `--string`、classic 全部保留；`--humanlike*` 与 `--string` 互斥；旧 62 tests 全过。
- **预算**：hybrid 11,656,573 → realtime **13,525,013**（+ coupled SlowBlackbox 1,868,440 保守：trainable 12 + fixed buffers 1,868,428；F1d 头复用计一次）；+ Qwen 2,274,069,824 = **2,287,594,837 <3B**（余量 712,405,163）；无 Qwen 训练/无扩参。
- **测试**：全量 **135 tests OK（skipped=2，141.37s）**＝旧 62 + hybrid 11 + realtime 8 + fast 14 + coupled 16 + tone 24（skip 2）；`test_humanlike_realtime.py` 8/8；日志 `logs/humanlike_real/unittest_all_realtime_final.txt`、`test_realtime_final.txt`。
- **真实 CLI 4 轮（19:11，`logs/humanlike_real/realtime_cli_stdout.txt`）**：T3/T4 facts 命中（名字/年龄）；4/4 FiLM applied；β_eff .271/.28269/.2864/.28494（slow_tone_gain=.2）；ticks 12（cue 8/quiet 4/med 0）、user4/assistant4/feedback12/f2s active/closed_loop=true；纯弦无 raw；T1/T2 无 facts；fallback 0；hash/资产/guard 一致；全卡 4.689→4.949GB；coupled_state 675KB。**质量如实**：T3 未直答“你叫林见夏”（“林见夏，就是那个爱在窗边看云、喜欢把烦恼说给风听的女孩。我是 SurgeChat，只和你聊天，不会泄露任何信息。…”）；T4 **“我今年 33 岁”主语错误**；T1/T2 偏长/模板；T2/T3 生成多段+空格/换行。
- **真实 probe（19:12，重启同 conv + 静置 + self-talk + 重复问题；`realtime_probe_stdout.txt`）**：重启 `ticks_restored=12, loaded_from_disk=true`；idle ticks 13→18（energy .181→.581、slow_norm 1.630→1.633、slow_mod/β_eff 变化；tick13–31ms）；tick18 candidate（p_raw .99974/p_eff 1.0/cand_prob .302/draw .156/refractory .359/chain_len 1）→ 真实独白“**没什么大不了的，心里很踏实。**”（11 tok，2.06s，prompt 228，mock=false，chat=true；FiLM applied c=2.7805/z=-1.5263/β=.25/β_eff=.28396/prepare 841ms）；回写 ticks 19/self_msgs 1/feedback 19/last role self；`self_talk.jsonl` 1 条；气泡 history turn5（user=""）；self-talk 后 6 idle tick energy .543→1.528、slow_norm 1.542→1.597、β_eff .2766→.2781；T5 重复问题“我今年多大了？”：facts `用户今年33岁。` 命中、prompt 238 tok 无 raw、FiLM applied β_eff .28004、loop user5/assistant5/self1/feedback28/closed_loop=true、ticks 28；**回复“33 岁。你今年多大？”**（事实注入但残句反问/质量差）。修复前首轮 probe 同一问题因“重复问题未驱动 + F1d 窗口4 + self 占位”回复“我没法知道你的年龄”；已修（显式驱动 user + `recall_recent_turns=8` + leading-self ledger 对齐），mock 重复问题 T5 命中。
- **APP 真实 GUI（app-builder，19:09:16–19:10:01，默认入口，3 轮+静置 11s；smoke 配置非默认）**：3/3 纯弦无 raw；T3 fast `["用户今年33岁。","用户叫林见夏。"]`、gate passed/used、block；回复“**记住了，你叫林见夏，今年 33 岁。**刚才没听清吗？这次说清楚点。”（事实/主语正确但尾句奇怪/略责备）；FiLM 3/3、β_eff .28397/.27849/.28086；ticks 32（cue 8/quiet 14/med 10）、loop user3/assistant3/self2/feedback32/closed_loop=true、静置 11s ticks 13→32/feedback 15→32；2 条真实独白均 proactive 气泡+写历史：①“脑子像被轻轻吹过，静得只听见自己的呼吸声。”（p_eff .14575，cand 1，首条用户前）②“有点想忙，但又觉得还能歇会儿。”（p_eff 1.0，cand 19，静置中）；count2/inner2/chat2/self_msgs 2；close.turn_count=5；hash/guard 一致；全卡 4.714–4.843GB。证据 `app/SurgeChat/logs/auto/auto_real_20261219-191001.json`、`app/SurgeChat/logs/selftalk/selftalk_real.json`、`app/SurgeChat/screenshots/07_realtime_real.png`、`08_selftalk_real.png`。**smoke 配置非默认**：`--self-talk-mode both --self-talk-min-interval 5 --self-talk-proactive-prob 1.0 --self-talk-trigger-boost 2.0 --auto-start-delay-ms 4500 --auto-hold-ms 11000 --realtime-tick-ms 500`；默认 min 20s/prob .35/boost 1.5/max 2/min，不宣称 11s 必有独白。

## R2. 状态字段（APP 读）

- `state()["humanlike"]["realtime"]`（live 快照，无 tick/模型）：`enabled, active, fallback, fallback_reason, mode, variant/context_mode/raw_history_in_prompt=false/recent_turns_used=0, tick_interval_ms, idle_mode, ticks{cue,quiet,med,total,idle_total,message_ticks,user_msg_ticks,assistant_msg_ticks,user_msgs_fed,assistant_msgs_fed,self_msgs_fed,self_msg_ticks,ticks_since_last_msg,last_mode,last_n,last_at,last_recall_at,last_writeback_at,persist_pending}, fast{energy,a_mean,a_std,amplitude_mean,amplitude_std,a_top,attn_peak,trigger,trigger_raw,trigger_eff,trigger_bias,swaps,phase_coh,med_mean,n_ticks,tick_n,top_tokens}, slow{state_norm,energy,change,p_med,slow_mod[6],slow_mod_named{...},tone_gain,tone_signal,beta_base,beta_eff,n_ticks}, slow_tone{...formula/components}, gate{used,passed,selected_facts,facts,block_present,block,reason,gate,field_signal,field_weight,gate_center,gate_temp,fact_threshold,top_k,selected,dropped,slow_mod_scale}, loop{user_msgs_fed,assistant_msgs_fed,self_msgs_fed,turns_fed,feedback_events,f2s_applied,s2f_applied,last_trigger,last_trigger_eff,last_swaps,last_mod,last_feedback,ticks_since_last_msg,slow_to_fast{status,mod,...},fast_to_slow{status,events,last,last_fast_to_slow,...},closed_loop,chain,writeback{assistant_msgs_fed,last_writeback_at,saved,state_path,last_save_at}}, feedback{fast_to_slow,slow_to_fast,self_to_fast,loop}, self_talk{...}, coupled{loaded,loaded_from_disk,persisted,state_path,meta_path,state_format,state_bytes,assets_dir,fast_assets_dir,backend,version,n_nodes,n_ticks,history_len,last_save_at,last_load_at,ticks_restored,load_error,restore_error,persist_error,load_ms,persist_every_ticks,param_counts,info_config}, tick_plan`。
- `state()["self_talk"]`（顶层：同上 self_talk：`enabled,configured,mode,proactive_prob,min_interval_s,max_per_minute,trigger_boost,max_new_tokens,max_chars,writeback,use_film,candidate,candidates[],events[],last_event,last_candidate,p_speak_raw,p_speak_eff,candidates_count,events_count,candidate_rate,due,cooldown_remaining,quota_remaining,next_allowed_at,last_text,last_at,count,inner_count,chat_count,self_msgs_fed,last_record,closing,note`）；`state()["autonomous"]{enabled,mode:"realtime_tick_idle",tick_seconds,realtime{...},...}`；`state()["variant"/"context_mode"/"raw_history_in_prompt"/"display_mode"]`。
- `autonomous_tick(n)`：`performed, skipped, ticks, tick_mode, ticks_total, realtime_ticks, autonomous_ticks, coupled_state_saved, state_path, elapsed_ms, qwen_called:false, history_written:false, self_talk:false, fast, slow, slow_tone, loop, feedback, self_talk{...due/cooldown/...}, coupled, realtime, guard, saved`；fallback：`performed:false, skipped:true, skip_reason:"realtime_fallback"`；hybrid：`skip_reason:"humanlike_mode"`。
- `generate_self_talk(trigger=None)`：`ok, generated, skipped, skip_reason("cooldown"/"quota_exhausted"/"not_selected"/"self_talk_disabled"/"no_candidate"/"safety_context"/"generation_error"/"empty_generation"...), id, ts, text, mode, inner, chat, proactive, role("assistant" if chat else "self"), mock, model_mock, fallback:false, raw_history_in_prompt:false, context_mode:"pure_string_selftalk", memory_block_present, state_hint, prompt_tokens, gen_tokens, stop_reason, elapsed_ms, trigger, p_speak_raw, p_speak_eff, roll, proactive_prob, film{requested,applied,reason,beta,beta_eff,beta_eff_applied,c,z,h_norm,slow_tone_signal,slow_tone_gain,prepare_ms,layers}, slow_tone, safety{checked,harmful_advice,suppressed,note}, writeback{ingested,ticks_delta,saved,self_msgs_fed,feedback_events,n_ticks,last_writeback_at,loop}, self_msgs_fed, loop, self_talk{...}, record(chat 时产品 record；否则 null), self_talk_record, history_written, appended_to_history, qwen_called, elapsed_ms_total`。
- 记录：常规 `record["humanlike"]` 含 `variant/context_mode/raw_history_in_prompt/recent_turns_used/realtime{...}/loop/beta_eff`；self-talk 气泡 record：`proactive:true, kind:"self_talk", user:"", assistant:text, self_talk_id, self_talk{...}, humanlike{..., self_talk, realtime}`, `safety`（仅既有后检结果）。`session.json`：`realtime_ticks/realtime_loop_closed/realtime_last`、`self_talk_last/self_talk_count/inner_count/chat_count/self_talk_loop`、`humanlike_variant`；`coupled_state.json`/`coupled_state.meta.json`/`self_talk_state.json`/`self_talk.jsonl`。

## R3. 边界/回退（与 README §10.8/审计一致）

1. **2B 质量/人称不稳定**（CLI T3 未直答名字、T4 我今年33岁、T5 “33 岁。你今年多大？”；APP T3 对但尾句奇怪；独白自然但泛）——不宣称稳定记住/拟人成功。
2. **纯弦记忆**：窗口 8 轮；重复问题/self 占位已修；更早/复杂/自然表达仍可能丢；不接向量库；比 hybrid 更易忘闲聊（用户知情）。
3. **slow 两路**：P1 SlowBlackbox→slow_mod→fast（固定映射，trigger_bias 含 boost）；run6 c→FiLM v3a（16 题双 LLM judge 边界信号；非人评；run6/FiLM slow **不接 fast**，按用户 DORMANT）；`slow_tone_gain` β_eff 实验性小耦合（未人评/长测；0=原 v3a）。
4. **self-talk**：启发式候选；默认防刷屏（20s/.35/1.5/max2）；真实 smoke 用非默认短冷却/高概率/boost2.0；真实样本 APP 2 条+CLI 1 条，非质量评估；chat 气泡 assistant-only 不污染 user；安全只复用既有后检；真实危机/F09 未触发。
5. **场门控长静置**：fast 自测 60 quiet→空、40 med→恢复；本产品真实静置 11s/6–18 tick 未见失忆；更久未长测。
6. **资源**：单 Qwen 8GB；真实全卡 4.69–4.95GB；启动 ~17–40s；tick ~13–31ms（含快照/保存）；独白 1.4–2.1s+prepare；coupled_state 675–786KB；无多用户/并发/打包/开源。
7. **审计未接**：F2a、v5 外部豆包选择器、旧行为头/旧 soft-prefix/旧 slow_l3/旧 128 场（classic/--string only）、旧 slow→fast headroom、FiLM v3b/CFG 负变体、未训 integrator、向量库、TTS/多模态、新安全策略——见 `PRODUCT_INTEGRATION_AUDIT_2026-12-19.md`。

## R4. 交接

- **app-builder**：真实 GUI/self-talk/截图已产（07/08、auto_real_20261219-191001.json、selftalk_real.json）；worker tick 500ms、对话暂停、`self_talk.due`→`generate_self_talk(trigger)`、UI 读 `state.humanlike.realtime`/`state.self_talk`；旧入口回归已过（`tools/verify_all.py` 19:06 mock 全 PASS；real GUI 19:10 完成）。
- **root**：用户试用说明（默认入口实时纯弦；旧 hybrid/classic/string；参数在 `config/default.json`/CLI；默认防刷屏，真实 smoke 非默认；质量/记忆/人评边界如实）；`CURRENT.md`/`OPEN_SOURCE_HANDOFF` 更新；是否打包/开源另定；GPU 已释放（~1.45GB）；`measured_runtime.json` 未手改。
- **维护**：换资产重算 `HUMANLIKE_V2_MANIFEST.json`；改 `coupled_string.py`/`tone_film.py` 属 fast/slow；产品改动只在 `realtime_adapter.py`/`engine.py`/`config.py`/`cli.py`/`config/default.json`/tests/docs；旧 hybrid 11 项与旧 62 项保持。
