# SurgeChat 桌面端 · 构建与验收报告（REPORT）

> ## 2026-12-19 19:10 增补二：默认升级为【拟人弦·实时（纯弦上下文）+ 弦·独白】（桌面壳 0.3.0）
>
> **用户口径**：18:35「快慢两根弦涨落都打开（直接2），并且纯弦当上下文」；18:44「APP 优先级最高是机制完整…持续思考（涨落）和闭环自我调节；都做了但没接上就白做了」；18:55「把做好的都接上」→ 在 SurgeChat 默认入口落地 **realtime 纯弦 + 后台 tick + 闭环可见 + self-talk 独白/主动开口**。**本子代理未改 `product/**`、`coupled_string.py`、`tone_film.py`**（product 侧由 product-integrator / fast-scale-v2 / slow-scale 完成；只读使用）；不训 Qwen、不读 test、不加载第二 Qwen、不做新安全规划、不打包/开源。用户向说明见 **[REALTIME_STRING_APP.md](REALTIME_STRING_APP.md)**，真实证据见 **`logs/realtime_real/REAL_SMOKE_RESULT.md`** 与 `logs/selftalk/selftalk_real.json`。
>
> ### A. 默认入口 / 旧档
> - **默认**：桌面 `SurgeMind.lnk`、app `SurgeMind.lnk`、`start_surgemind.bat` → `pythonw -X utf8 main.py --humanlike --humanlike-realtime`（两个 lnk 已重建并回读；同一名/图标；未动其他应用）；`--humanlike-realtime` 隐含 `--humanlike`，与 `--string`/`--classic`/`--humanlike-hybrid` 互斥；app lifecycle worker 校验 engine 真返回 `humanlike.realtime.enabled/present`，否则关闭并中文报错（不静默跑 hybrid 冒充实时）。
> - **旧 hybrid**：`start_surgemind_hybrid.bat`（`--humanlike`，最近原文进 Qwen、无后台 tick、无独白；或 `--humanlike-hybrid` 强制关闭 config 的 realtime）；`start_surgemind_classic.bat`（旧 history+field）、`start_surgemind_string.bat`（旧 --string）保留。旧 `--humanlike` 真实 3 轮/截图 06 保留为 hybrid 历史。
> - **新参数**（app 透传 product 最终名）：`--realtime-tick-ms`（默认 500）、`--realtime-top-k`（2）、`--realtime-field-weight`（3.0）、`--realtime-slow-mod-scale`（1.0）、`--realtime-slow-tone-gain`（0.2）；`--self-talk-mode both|inner|chat|off`（默认 both）、`--self-talk-min-interval`（默认 20s）、`--self-talk-proactive-prob`（.35）、`--self-talk-trigger-boost`（1.5）、`--self-talk-max-per-minute`（2）；`--auto-start-delay-ms`（自动测试用，默认 650）。
>
> ### B. 机制（app 侧全部真实执行，不伪造）
> - **持续思考**：启动就绪后按 `tick_ms`（500ms）由 Tk `after` 触发；**短命 daemon worker** 在 `torch.no_grad()` + `_rt_lock` 内调 `engine.autonomous_tick(1)` + `engine.state()` 只读快照，经队列回 Tk 更新 UI；**tick 不调 Qwen、不写 history、不自言自语**（`qwen_called=false, history_written=false`）；**不阻塞 Tk 主线程**。`_on_send` 置 pause+停 timer；turn/独白/close 与 tick 共用 `_rt_lock`（+ product 引擎内锁）；结束后清 pause 重启 timer；重载/新会话/关闭停 timer+置 pause；close 等 in-flight tick。**无消息也持续涨落；对话中暂停；旧 hybrid 不启 tick**。
> - **闭环可见**：实时卡显示 快弦（energy/a_mean·a_std/trigger→eff/swaps/tick/attn_peak）、慢弦（state_norm/energy/change/p_med/tone_signal/slow_tone_gain/β_eff）、slow_mod 6 值（gain_a/noise_amp/med_I/attention_temp/swap_rate/trigger_bias）、闭环/回写（closed_loop、慢→快 applied/scale、快→慢 feedback_events/applied/trigger→eff/swaps·Δ/slow_delta/last_role、user×N/assistant×N、turns_fed、self_msgs_fed、ticks_since_last_msg、n_ticks、last_writeback、回写落盘、last_mod、chain）、tick（total/cue/quiet/med/idle/last/APP 次数）、fast 门控（passed/used/gate/field_signal/top_k/field_weight/block/reason/facts）、FiLM（applied、β→β_eff、c/z、prepare、tone_gain/signal）、耗时、边界。`_deep_merge` 深拷贝修复了 meta 被实时 state 污染的问题；`extract_realtime` 以 live state 优先于 per-turn record（侧栏实时随 tick 更新）。`extract_loop` 同时读 `loop` 与 `feedback`（fast 18:52 字段：`f2s_applied/s2f_applied/feedback_events/last_trigger/last_trigger_eff/last_swaps/swaps_delta/slow_delta/last_role` 等）。
> - **纯弦上下文**：Qwen prompt 仅静态 behavior3 system + 可选 `【记忆】` 块 + 当前句（`raw_history_in_prompt=false, recent_turns_used=0, kept_history_turns=0, history_in_prompt=false`）；历史仍写入 `history.jsonl` 供快慢弦/恢复/档案；重启恢复历史并标注纯弦。
> - **self-talk**：tick 结果 `self_talk.due=true` 时，`_spawn_self_talk` 另起 daemon worker 拿 `_rt_lock` 调 `engine.generate_self_talk(trigger)`（单 Qwen；mock→`[独白 mock]`；对话/关闭/切换引擎时跳过；tick 本身不调 Qwen；生成时 tick 暂停，完成后恢复；自动关闭遇 `_st_inflight` 延后不截断）。`both`：product 固定写 inner 记录（`self_talk.jsonl`）+ 命中 chat（`history.jsonl` proactive/kind=self_talk, user=""）；app 追加助手气泡一次（meta「主动 · 自言自语 [·MOCK] · p_speak · 候选」，notice 边界）；`inner` 只进侧栏独白区不打断聊天；`off` 关。侧栏「弦·独白」卡：状态（enabled/mode/p_speak raw·eff/候选·触发·events/冷却/下次允许/主动概率/self_msgs_fed）、最近 1–3 条（时间/chat·主动|inner/MOCK/text/p/candidate）、计数（独白/inner/chat/self_msgs_fed/last_writeback）、边界；实时卡内加 `hl_st_brief` 紧凑最新独白行；`_show_history` 把独白记录重放为带「主动 · 自言自语」标记的助手气泡（无 user 气泡）。**不伪造独白**：product 未接入时记 `selftalk_unsupported`、UI 显示“暂无独白/未返回状态”。
>
> ### C. 验证结果
> - **MOCK（`tools/verify_all.py` 19:12 最终复跑 **11 步全 PASS**；`logs/tests/verify_all.json`）**：语法；**单测 29/29**（realtime/self-talk flags、互斥、meta、`extract_realtime/loop/self_talk`、hybrid 强制关闭等）；旧 UI 49/49；安全 15/15（原样）；hybrid UI 41/41；**realtime UI 66/66**（`tests/test_realtime_ui.py`：启动静置真 tick 增长、快弦 energy/a_mean/a_std/trigger/swaps/tick、慢弦 state_norm/slow_mod 6/β_eff、3 轮纯弦 raw_history=false/kept=0、T3 facts 2+gate passed+block、assistant×3 回写、feedback/f2s、tick 持续增长且无消息不自言自语、history 保持 3、Tk 心跳、关闭校验；self_talk=off 隔离）；**selftalk UI 23/23**（`tests/test_selftalk_ui.py`：候选→`generate_self_talk`→`[独白 mock]`→proactive 气泡+历史记录（user 空）→独白区（文本/chat·主动/MOCK/p/候选）→self_msgs_fed→tick 继续→普通对话仍正常→气泡不重复；**测试配置 min 1.5s/prob 1.0/boost 2.0 仅测试用**）；旧默认 3 轮；hybrid 3 轮；**realtime mock 3 轮**（`auto_mock_20261219-191225.json`：raw_history=false、kept=0、T3 facts 2、facts any、film mock_no_qwen、fallback=false、coupled、slow_mod 6、β_eff=.27958、loop user/assistant=3、feedback 14、f2s 14、app_ticks 11、ticks 6→21 增长、hash/guard/exit 0；首轮通过版 `190554` 保留）；**selftalk mock**（`auto_mock_20261219-191247.json`：2 条 `[独白 mock]`、2 个 selftalk_proactive 且 appended_to_chat、self_msgs_fed(loop/state)=2、count=2/chat=2、ticks 32、app_ticks 21、close turn_count 5、hash/guard/exit 0；首轮通过版 `190613` 保留）。旧 classic/string 入口此前 mock 通过（`auto_mock_20261219-181827/181833.json`）。
> - **真实 Qwen GUI（唯一一次实时 smoke，19:09:16–19:10:01；默认 `start_surgemind.bat` → `--humanlike --humanlike-realtime`；pythonw；GPU 启动前 1445 used / 6512 free、无其他 Qwen；隔离 `data/rt_real_*`）**：`load_s=7.967`（端到端约 17s）；3/3 真实回复全部 Enter 绑定、eos、fallback=false；**纯弦 3/3 raw_history_in_prompt=false / kept_history_turns=0 / history_in_prompt=false**（prompt 231/230/251）；T3（对话第 3 轮）fast `facts=["用户今年33岁。","用户叫林见夏。"]`、`gate passed=true used=true selected=["age","name"] block_present=true reason=ok`、`gate=0.99916 field_signal=.52632 top_k=2 field_weight=3.0`；**回复「记住了，你叫林见夏，今年 33 岁。刚才没听清吗？这次说清楚点。」——名字/年龄/主语正确，但多出奇怪/略带责备尾句**（2B 生成，如实记录）；T1/T2 `no_facts`（尚无事实）；T1 2.163s/首字 .278/36tok、T2 1.735s/.261/32tok、T3 2.154s/.277/29tok；FiLM 3/3 applied、c=3.922/5.165/3.592、z=−.059/1.539/−.483、β=.25、**β_eff=.28397/.27849/.28086**；全卡 4.714/4.767/4.843GB（total 7.996）、峰值 alloc 3.579GB；预算 2,287,594,837/3B（本产品 13,525,013 = fast 2,313,469+FiLM 942,464+run6 8,400,640+P1 slow 1,868,440）；**ticks 0→32（cue 8/quiet 14/med 10）**；快弦 energy 2.065/a_mean 1.437/a_std .030/trigger 1.0→eff 1.0/swaps 255/tick_n 32；慢弦 state_norm 1.6455/energy .422/change .834/p_med .047/tone_signal .730/tone_gain .2/slow_mod=[1.050,1.503,1.030,1.048,1.469,1.807]；loop `closed_loop=true, user_msgs_fed=3, assistant_msgs_fed=3, self_msgs_fed=2, feedback_events=32, f2s_applied=32, s2f_applied=32, turns_fed=3, ticks_since_last_msg=12`；coupled loaded+persisted（n_ticks=32）；app 后台 tick 21 次；**静置 11s 内 tick 13→32、feedback 15→32、状态持续变化**；**2 条真实主动独白（mock=false，均气泡+写历史）**：① 19:09:36「脑子像被轻轻吹过，静得只听见自己的呼吸声。」p_eff=.14575/cand=1（T1 前，截图 08）；② 19:09:49「有点想忙，但又觉得还能歇会儿。」p_eff=1.0/cand=19（静置中，截图 07）；state.self_talk count=2 inner=2 chat=2 self_msgs_fed=2；`close.turn_count=5`（2 独白+3 对话）；hash 一致、guard tracked=5/back=0/grad=0；hold 11s 自动关闭正常（19:09:57→19:10:01，exit 0）。
> - **smoke 配置（非默认，已写入证据/文档）**：`--self-talk-mode both --self-talk-min-interval 5 --self-talk-proactive-prob 1.0 --self-talk-trigger-boost 2.0 --auto-start-delay-ms 4500 --auto-hold-ms 11000 --realtime-tick-ms 500`；默认（min 20s / prob .35 / boost 1.5；空会话默认 boost=0 时 quiet30 0 候选）**不保证**短时间出现独白。
> - **证据**：`logs/auto/auto_real_20261219-191001.json`；`logs/gui/app_20261219-190916_32988.log`；`data/rt_real_state/gui_realtime_real_1/{history.jsonl,self_talk.jsonl,coupled_state.json,session.json}`；`data/rt_real_logs/`；`data/rt_real_measured.json`；`logs/selftalk/selftalk_real.json`；`screenshots/07_realtime_real.png`（hold 中 tick 22：3 轮+第 2 条独白+闭环/β_eff/slow_mod）、`08_selftalk_real.png`（T1 前首条独白+标记/notice+实时卡；此时无用户对话故 closed_loop=false、user/assistant×0、self_msgs_fed=1，真实状态）；`logs/realtime_real/REAL_SMOKE_RESULT.md`；mock 排练截图 `07_realtime_mock.png`、`08_selftalk_mock.png`。
> - **product 侧**：product-integrator 真实 CLI 4 轮（`product/.../logs/humanlike_real/realtime_cli_stdout.txt` 19:07:44；`realtime_real_smoke_1`）与 fast 16/16 tests、slow-scale β_eff 真机短测、product 单测/文档为其自报；本 app 只读使用其 realtime/self-talk 接口（`state.humanlike.realtime.*`、`state.self_talk`、`generate_self_talk(trigger)`、`autonomous_tick`）。
>
> ### D. 改动的 app 文件
> `main.py`（realtime/self-talk/auto-start-delay flags）；`surgechat/engine_bridge.py`（realtime 透传/互斥/meta、`extract_realtime/extract_loop/extract_self_talk/_ts_num`、深拷贝 `_deep_merge`、错误映射）；`surgechat/app.py`（tick worker+锁+pause、self-talk worker/气泡/历史重放/auto 证据/自动关闭延后、`_show_history` 独白、`_auto_record_turn` realtime/loop/β_eff/self_talk）；`surgechat/sidebar.py`（实时弦卡、弦·独白卡、hl_st_brief、闭环回写/β_eff/slow_mod、旧卡替换、loading/error 文案）；`surgechat/chat_view.py`、`composer.py`、`theme.py`、`settings_dialog.py`、`__init__.py`；`start_surgemind.bat`（默认 realtime）、新增 `start_surgemind_hybrid.bat`、`start_surgemind_classic.bat`/`start_surgemind_string.bat` 保留、`tools/make_shortcut.ps1`（默认 realtime、`-Hybrid`）；`SurgeMind.lnk`/桌面 lnk 重建回读；`tests/test_config_store.py`（29）、新增 `tests/test_realtime_ui.py`（66）、`tests/test_selftalk_ui.py`（23）；`tools/verify_all.py`（+realtime/selftalk UI + auto realtime/selftalk + 解析器，修 `parse_auto_realtime` 从 humanlike.slow_film 读 film reason）；文档 `REALTIME_STRING_APP.md`、`README.md`、`REPORT.md`、`HUMANLIKE_V2.md`、`logs/realtime_real/REAL_SMOKE_RESULT.md`、`logs/selftalk/selftalk_real.json`；截图 07/08 real+mock。
>
> ### E. 如实记录的问题 / 未验收
> **后续 product 修复**：19:09:37（本次 GUI 之后）product 又落了几处修复（重复用户问题显式驱动、coupled F1d 候选窗口 8、leading-self ledger 对齐、`fast→slow` 启动显示 ready）；product-integrator 19:18 确认本次 GUI 证据仍有效（行为兼容；app 无需改动），其修复后另跑真实 CLI/probe 作补充（重启 ticks_restored 12、tick18 独白并回写、重复问题 facts 命中但回复质量差；见 `docs/design/PRODUCT_REALTIME_STRING_2026-12-19.md`、`HUMANLIKE_V2_STATUS.md`）。**未在修复后再跑第二次真实 GUI**（保持唯一一次并避免额外 GPU 占用）；同命令可复验。
> ① 真实 T3 多出「刚才没听清吗？这次说清楚点」奇怪/略带责备尾句（名字/年龄/主语正确；2B 生成问题）；② 08 抓于首条独白后、尚无用户对话 → `closed_loop=false`、user/assistant×0、self_msgs_fed=1（真实状态；T1 起 closed_loop=true，07 可见）；③ 07 抓于 hold 中 tick 22，最终 32（均真实，时刻不同）；④ self-talk 真实用非默认短冷却/高概率/boost 2.0，默认频率下短时间不保证出独白；⑤ 真实重启续跑（coupled_state/self_talk 计数/冷却恢复）、真实 inner/chat/off、长对话/更多独白、真实安全触发、生成中关闭、IME、热重载/新会话未验；⑥ 实时/独白未人评；机制可视化≠人评/像人，P1 场数值非真实情绪，slow+FiLM 仅边界信号；fast 场门控长静置后可能暂无 facts（对话/med 可恢复）；⑦ 一次 mock 排练自动发送延迟 69s（疑 product 真实 CLI/单测占前台/CPU；真实运行与后续 mock 回归正常；自动测试在他人占前台时可能延迟）；⑧ 旧 hybrid/classic/string 真实未重跑（mock 通过；hybrid 真实 3 轮为 18:17 历史，非本次 realtime 代码路径）。
>
> ---

> ## 2026-12-19 18:20 增补：拟人弦 v2（`--humanlike`）接入并成为默认入口（桌面壳 0.3.0）
>
> **用户口径（18:05/18:12）**：把成品做出来让用户先试——fast 新召回 + slow+FiLM v3a 合并 + behavior3 系拟人 prompt 接入弦，落到 SurgeChat APP；**默认双击进拟人弦 v2**，旧默认/旧 `--string` 保留；先不做新安全规划/新安全 UI/安全评审（现有安全护栏与原测试保持原样）。**本 app 未改 `product/**` 与 `surge_string_v2/**`**（product 侧由 product-integrator 完成，本 app 只读调用；两边的联调通过消息与实测完成）。
>
> **交付结论**：拟人弦 v2 已接入 app 的 flag/桥/UI/启动器/快捷方式，并**设为双击默认入口**；MOCK 全量回归通过；**真实 Qwen GUI 3 轮 smoke 通过**（唯一一次真实 GUI smoke，`start_surgemind.bat` 默认入口）；真实记录里有 1 个**模型侧主语错误**（T3「我叫林见夏」而非「你叫」）和 1 个**截图时机标签旧映射**（已修复、未重拍真实图），均如实记录、不宣称“已稳定记住/拟人成功”。完整用户向说明见 **[HUMANLIKE_V2.md](HUMANLIKE_V2.md)**，真实证据见 **`logs/humanlike_real/REAL_SMOKE_RESULT.md`**。
>
> ### A. 现在双击哪里 / 旧档怎么进
> - **默认拟人弦 v2**：桌面 `C:\Users\Lenovo\OneDrive\Desktop\SurgeMind.lnk`、app `SurgeMind.lnk`（两者 Args=`-X utf8 "D:\SurgeMind\app\SurgeChat\main.py" --humanlike`、Target=`pythonw.exe`、Icon=`assets\icon.ico,0`、WorkDir=app；`tools\make_shortcut.ps1` 生成并回读校验；只更新 SurgeChat 自身快捷方式）或 **`start_surgemind.bat`**（默认自动加 `--humanlike`；参数含 `--string`/`--classic` 时不加）。
> - **旧经典档（history+field + 后台场自主涨落）**：`start_surgemind_classic.bat`；**旧弦实验（无原文历史，旧 soft-prefix）**：`start_surgemind_string.bat`；也可 `start_surgemind.bat --classic` / `--string`。
> - `--humanlike` 与 `--string` 互斥（app 先中文报错，product make_config 也兜底）；`--classic` 与 `--humanlike` 同时显式给报错。默认入口不要混用。
> - app CLI 新增透传：`--humanlike`、`--classic`、`--humanlike-profile balanced|calm|warm`、`--humanlike-beta`、`--humanlike-recent-turns`、`--humanlike-temperature`、`--humanlike-max-new-tokens`（全部进 product `ns`；`--config` 仍可覆盖 `humanlike.*`）。GUI 设置弹窗仍保留旧 7 旋钮并加说明：拟人参数由 product humanlike 配置/`--config` 控制。
>
> ### B. UI 状态（拟人弦 v2）
> - 顶栏状态：`● 就绪 · 拟人弦 v2`（+` · MOCK`）；模式徽标：紫色 `拟人弦 v2 · 真实 Qwen` / 琥珀 `拟人弦 v2 · MOCK 占位`（旧弦为 `旧弦实验`，经典为原 `真实 Qwen`/`MOCK 离线演示`）；状态条显示 `拟人弦 v2 · 召回 N 条` / `fast 待命/未命中` / `回落 base（reason）`、显存。
> - 侧栏**拟人卡置顶**：模式（profile、behavior3 prompt、最近原文 N 轮、不启 idle tick）、是否回退（fallback+reason）、fast 召回（启用/命中条数/记忆块注入/耗时/来源/reason）、召回事实（facts）、slow c / z、FiLM 语气调制（已生效/未生效、β、L12+L16、prepare 耗时；MOCK 显示 `mock_no_qwen` 且 c/z 不计算）、生成参数、耗时拆分（总/fast 召回/tone 准备）、边界。humanlike 下旧「涨落场/读出」卡替换为 fast 召回与 slow+FiLM/耗时细节；会话与引擎、预算（含 humanlike 外挂 11,656,573）、守卫、最近一轮（首轮/总耗时/tokens/最近原文轮数/显存/安全守卫保持原样）、文件与边界保留。非 humanlike 时拟人卡显示「未启用（经典/旧弦）」，与旧「弦实验模式」文案区分。
> - 空状态 humanlike：3 个 chips「我叫林见夏，今年 33 岁。」「今天有点累，想随便聊聊。」「你还记得我叫什么名字、今年多大吗？」+ 模式/边界说明；助手气泡 meta 显示「拟人弦 v2 · 召回 N 条 / fast 未命中 · fallback」；**不再显示旧「场 t=」**（产品兼容字段 t_after 是轮次不是旧场 t）。
> - humanlike 下**不启动后台 idle tick**（与 product-integrator 确认：`autonomous_tick` 为 no-op；只保留用户消息驱动）；旧经典档的后台场自主涨落保持不变。
> - 边界文案更新（侧栏/输入区/空态）：「场/拟人弦状态仅作软偏置/调制，不代表真实情绪或意识；fast 召回实验性（可能漏/错/串）；slow+FiLM 仅边界信号、未人评；不宣称已记住/稳定拟人/真实情绪；安全护栏仍确定性规则、非临床评估」。
>
> ### C. 验证结果（2026-12-19）
> - **MOCK（`tools/verify_all.py`，18:22 最新一次全 PASS；`logs/tests/verify_all.json`）**：语法；单测 **21/21**（原 16 + humanlike 5：flag/meta、互斥、classic/string 不变、config 启用识别、extract 多键/record 优先/旧引擎不冒充）；旧 UI 流程 **49/49**；安全 GUI **15/15**（原样）；**拟人 UI 41/41**（`tests/test_humanlike_ui.py`：meta/state humanlike、拟人卡、chips、3 轮 Enter 绑定、facts T3=2 条、`film_applied=false/mock_no_qwen`、fallback、c/z mock 说明、耗时、idle 禁用、关闭校验）；旧默认 auto 3 轮（mode=classic，field_t=120）；**`--mock --humanlike` auto 3 轮**（mode=humanlike、T1 `empty_history`/T2 `no_facts`/T3 facts 2 条 `用户今年33岁。`/`用户叫林见夏。`、`film_applied=false, reason=mock_no_qwen`、fallback=false、hash 一致、守卫 tracked 3/backward 0、exit 0；`logs/auto/auto_mock_20261219-182206.json`（首次通过版 `-181944.json` 保留）、`logs/tests/verify_all_console.txt`）。
> - **旧档回归**：`start_surgemind_classic.bat --mock --auto-test --auto-turns 1` → mode=classic、exit 0、hash 一致（`logs/auto/auto_mock_20261219-181827.json`）；`start_surgemind_string.bat ...` → mode=string、exit 0、hash 一致（`auto_mock_20261219-181833.json`）。
> - **真实 Qwen GUI 3 轮 smoke（唯一一次，`--humanlike`，经 `start_surgemind.bat` 默认入口/pythonw；隔离 `data/hl_real_*`）**：启动前 GPU 1371 MiB used / 6586 free、无 python GPU 进程；`load_s=10.982`；3/3 真实回复全部真实 Enter 绑定、eos；T1 总 2.338s / 首字 0.990s / 32 tok；T2 1.293s / 0.179s / 27 tok；T3 1.964s / 0.186s / 42 tok；显存全卡 4.689/4.740/4.812 GB（total 7.996），峰值 alloc 3.594 GB；slow+FiLM 3/3 `film_applied=true, hooks_active_during_generate=true`、β=0.25、prepare 630.0/61.4/67.5 ms、c=3.928/5.225/3.920、z=−0.051/1.616/−0.062；T3 fast `used=true, n_facts=2, block_present=true, elapsed 12.7ms, facts=["用户今年33岁。","用户叫林见夏。"]`, `memory_block_present=true`；T1/T2 `used=false`（empty_history/no_facts，符合预期）；fallback=false 3/3；预算 2,285,726,397/3,000,000,000（Qwen 2,274,069,824 + 外挂 11,656,573）；哈希前后一致 `d88e7e3f…`；守卫 tracked 3 / backward 0 / grad-enabled 0；hold 14000ms 到期后 `auto_request_close` **本次正常触发**（18:17:26）→ close_report → exit 0（18:17:30）；`auto_real_20261219-181730.json`、`data/hl_real_state/gui_humanlike_real_1/`、`data/hl_real_logs/`、`data/hl_real_measured.json`、`logs/gui/app_20261219-181647_18020.log`、`screenshots/06_humanlike_real.png`。
> - **真实回复原文**：T1「你好，林见夏。33 岁，想聊聊什么？是想最近有什么烦心事，还是单纯想找人唠唠家常？」；T2「行，下班累确实需要放空。今天过得怎么样？有没有特别想分享的事，还是只想静静待着？」；T3「记得。**我叫林见夏，今年 33 岁。**你最近有没有特别想问我的事？…」。
> - **必须如实说的 2 个问题**：① **T3 主语错误**——fast facts 正确且已注入 `【记忆】`，但 2B 回复说成「我叫林见夏」而不是「你叫林见夏」；product-integrator 的 CLI 5 轮里 T3 曾说对「你叫林见夏」→ 属 2B 生成/整合层不稳定，不是 fast 漏召回；**不能宣称已稳定记住/拟人成功**。② **`06_humanlike_real.png` 侧栏「tone 准备 1950ms」是抓图时旧映射错误**（把 `slow_film.elapsed_ms`（整轮 prepare→生成结束）当 prepare；真实 T3 `prepare_ms=67.5ms`）；抓图后立即修正为 `prepare_ms/tone_prepare_ms` 并用 MOCK 重拍 `06_humanlike_mock.png` 与 `test_humanlike_ui` 验证；遵守“真实 GUI 只跑 1 次”未重拍真实图，保留原图并记录；其余显示（facts/c/z/FiLM/显存/总耗时/fast 13ms）正确。另：12-18 旧档 hold 自动关闭曾失败，本次自动关闭正常；看门狗/线程兜底仍在。
> - **MOCK 截图**：`06_humanlike_mock.png`（修复后 UI；拟人卡置顶、fast facts、`mock_no_qwen`+β=0.25、最近原文 4 轮、耗时 `总 16ms · fast 召回 14ms · tone 准备 0ms`）。
>
> ### D. 改动的 app 文件（product 侧未由本子代理改）
> `main.py`（新 flags/帮助）；`surgechat/engine_bridge.py`（透传/互斥/meta/extract/错误映射）；`surgechat/app.py`（0.3.0、humanlike 模式、auto 3 句、就绪校验、idle 禁用、ribbon/加载/历史/auto 证据）；`surgechat/sidebar.py`（拟人卡置顶/字段/旧卡替换/修正文案）；`surgechat/chat_view.py`（chips/hint/meta/不显示场 t）；`surgechat/theme.py`（深色标题栏更稳）；`surgechat/composer.py`、`surgechat/settings_dialog.py`、`surgechat/__init__.py`；`start_surgemind.bat`（默认 --humanlike）、新增 `start_surgemind_classic.bat` / `start_surgemind_string.bat`；`tools/make_shortcut.ps1`（默认 --humanlike；app+桌面 lnk 重建回读）；`tests/test_config_store.py`（+5）、新增 `tests/test_humanlike_ui.py`（41 断言）；`tools/verify_all.py`（+humanlike UI/auto）；`README.md`、`REPORT.md`、新增 `HUMANLIKE_V2.md`、`logs/humanlike_real/REAL_SMOKE_RESULT.md`；`screenshots/06_humanlike_{real,mock}.png`。
>
> ### E. 未验收 / 限制（简版；详见 HUMANLIKE_V2 §5/§8）
> 真实仅 3 轮（+ product-integrator CLI 5 轮）；未人评；fast 实验性（最近 4 轮窗口；可能漏/错/串）；slow+FiLM 仅边界信号、未稳定净增益、β 仅验证 .25；2B 会出现主语/模板/偏长等问题；真实模式下设置热重载/新会话/长上下文/生成中关闭/安全护栏触发/IME 未测；humanlike 不跑 idle tick/不自动自言自语；无停止生成按钮；未打包/未开源；`SurgeMind.lnk` 参数已回读但实机真实启动走的是同入口 `start_surgemind.bat`（未双击 lnk 本身）。
>
> ---

- **日期**：2026-12-18（18:27–18:53 左右）
- **交付位置**：`D:\SurgeMind\app\SurgeChat\`（新目录；除该目录外未写入 product / 旧实验 / 配置；测试全部隔离到 app 自己的 `data/` 与 `logs/`）
- **桌面壳版本**：0.2.0（Tkinter / ttk 风格自绘控件，纯标准库 + 引擎依赖，无 PySide/PyQt/Electron/Pillow 运行时依赖）
- **复用引擎**：`D:\SurgeMind\product\surge_chat_v0\surge_chat`（`ChatEngine` / `load_config` / `cli.make_config` / 无梯度守卫 / 持久化 / 预算），只通过 `sys.path` 导入；**不重写模型、场、读出或安全护栏**
- **结论**：**MOCK 路径全部打通并验证**（真实 Tk 窗口、Enter 绑定发送、流式占位、设置保存与热重载、新会话、退出保存与参数哈希/守卫校验、自绘图标与启动器、截图）；**真实 Qwen 的 GUI 2 轮 smoke 也已通过**（18:48–18:51；18:43–18:46 曾因其他代理占用 GPU [7.3–7.8GB，pid 25628] 而等待，18:48 GPU 释放后按 lead「只跑 1 次短 smoke」执行）：`load_s=21.281s`，两轮真实回复非空且第二轮正确承接「小周」，全卡 4.71–4.73GB/8GB，参数哈希前后一致 `d88e7e3f…`，守卫 tracked 2 / backward 0，exit 0；真实截图 `screenshots/05_real_smoke.png`。**如实记录一处异常**：该次 `--auto-hold-ms` 到时的自动关闭回调未触发，由 `WM_CLOSE` 走同一 `close()` 完成；已补 `time.time()` 轮询看门狗并在 MOCK 复验。更长的真实对话、真实安全护栏触发、真实生成中关闭等仍未验收（见 §8）。

---

## 1. 交付物清单

```text
D:\SurgeMind\app\SurgeChat\
├─ README.md                     使用说明（启动、换模型路径、设置、图标、验证、限制、开源/打包建议）
├─ REPORT.md                     本报告
├─ main.py                       入口（argparse、崩溃兜底、原生中文弹窗）
├─ start_surgemind.bat           一键启动（PYTHONUTF8=1、清 ELECTRON_RUN_AS_NODE、cd、.venv pythonw；参数透传）
├─ SurgeMind.lnk                 app 内备用快捷方式（pythonw + main.py + assets\icon.ico；未写桌面）
├─ surgechat/                    app 薄封装（app / engine_bridge / config_store / theme / widgets / chat_view / composer / sidebar / settings_dialog）
├─ assets/
│  ├─ icon.svg / icon_512.png / icon.ico（16/32/48/64/128/256）/ icon_{256,128,64,32,16}.png
│  └─ icon_preview.png           小尺寸放大 QA 对照
├─ tools/
│  ├─ make_icon.py               自绘图标脚本（Pillow + numpy；导出 SVG/PNG/ICO）
│  ├─ capture_window.py          PrintWindow 抓取本 APP 自身窗口（截图用；CUA app 授权在委派会话不可用）
│  ├─ ui_demo.py                 演示/截图辅助（打开设置并保持窗口，随后优雅关闭）
│  ├─ close_window.py            向本 APP 窗口发 WM_CLOSE（走真实关闭流程）
│  ├─ make_shortcut.ps1          生成 app 内 SurgeMind.lnk（ASCII-only，不写桌面）
│  └─ verify_all.py              一键复验（语法 + 16 单测 + 49 UI + 15 安全 + 3 轮 MOCK 自动；约 30s；只 MOCK）
├─ tests/
│  ├─ test_config_store.py       无窗口单测 16 项
│  ├─ test_ui_flow.py            进程内 Tk UI 流程 49 项断言
│  └─ test_safety_ui.py          安全护栏 GUI 表现 15 项断言
├─ config/
│  ├─ gui_overrides.json         app 自己的设置覆盖（当前为 product + 空差异）
│  └─ custom_model_path.example.json   换模型路径示例
├─ screenshots/                  00_loading_mock / 01_welcome_mock / 02_mock_chat / 03_settings_dialog（MOCK）+ 05_real_smoke（真实 Qwen 2 轮）
├─ logs/
│  ├─ auto/                      auto_mock_*.json（自动自测结果）+ auto_real_20261218-185051.json（真实 2 轮 smoke）
│  ├─ ui_tests/                  ui_flow_*.json / safety_ui_*.json
│  ├─ tests/                     unittest / ui_flow / safety_ui 控制台输出
│  ├─ gui/                       app_*.log（每次运行的 JSONL 应用日志）
│  └─ real_smoke/                REAL_SMOKE_RESULT.md（真实 smoke 结果）+ GPU_BUSY_before_1848.txt（历史：等待前的占用证据）
├─ data/                         gui_state.json + 隔离状态/日志（real_smoke_*、verify_*、final_*、ui_flow_test、ui_safety_test、demo_*、load_*、welcome_*、test_*）
└─ .gitignore
```

> 证据路径均相对 `D:\SurgeMind\app\SurgeChat\`。

---

## 2. 需求对照（Lead 任务 → 交付 → 证据）

| # | 任务要求 | 实现 | 状态 / 证据 |
|---|---|---|---|
| 1 | **复用引擎**：`sys.path` 导入 `surge_chat`；`ChatEngine/load_config`；CLI 同款配置/状态目录；默认 `gui_main`；新会话；`--mock` / `--profile` / `--config` / `--conversation` 透传 | `engine_bridge.py`：解析 product root → 插入 `sys.path` → 校验 `surge_chat.__file__` 来源 → 调用 `cli.make_config`（default→profile→`--config`）→ 叠加 GUI 差异旋钮 → 运行期覆盖（mock/隔离目录/会话 id）；状态/日志默认与 CLI 同目录（`state/`、`logs/`），默认会话 `gui_main`，与 `main` 分开；新会话 `gui-YYYYMMDD-HHMMSS` | MOCK 验证通过；`tests/test_config_store.py` 16/16（含默认路径=CLI、自定义配置优先级、GUI 覆盖、错误中文映射）；**真实 2 轮 smoke 通过**（加载真实 Qwen，`auto_real_20261218-185051.json`） |
| 2 | **界面体验**：标题/副标题/档位；气泡流式、自动滚底、加载进度；多行输入 Enter/Shift+Enter、发送按钮、忙碌禁用/思考中；空/失败中文提示；新会话、退出保存；状态面板（profile、会话、轮数、场 t、top tokens、p_speak、预算、guard、延迟/显存）；设置弹窗（7 旋钮+profile，写 app 自己的 `config/gui_overrides.json`，下次/重载生效，不改 product）；后台线程 + queue/after；关闭安全停；异常中文 dialog | `app.py`（主窗口/生命周期/队列泵/自动自测）、`chat_view.py`（Canvas 圆角气泡/头像/流式光标/加载环/空态/错误卡片/建议 chip/右键复制/自动滚动）、`composer.py`（圆角面板、Enter/Shift+Enter、思考中动画、占位）、`sidebar.py`（7 张卡片：会话与引擎/涨落场/读出与旋钮/预算/守卫/最近一轮/文件与边界）、`settings_dialog.py`（档位+7 旋钮+范围校验+恢复默认+保存并应用，自动重载）、`theme.py`/`widgets.py`（夜蓝主题、自绘按钮/Pill/滚动条、深色标题栏、波浪条） | 截图 5 张（4 MOCK + 1 真实）；`test_ui_flow.py` 49/49；`test_safety_ui.py` 15/15；`--auto-test` 3 轮 MOCK + 真实 2 轮 Enter 绑定成功；关闭 `close_report` 哈希一致/守卫 ok |
| 3 | **图标自绘**：`assets/icon.svg`、`icon_512.png`、`icon.ico`（16/32/48/64/128/256）；深墨/夜蓝底 + 两道交叠弦/涌浪（青蓝/紫光）+ 亮点峰；`tools/make_icon.py` 可复现；禁止现成素材 | `tools/make_icon.py` 纯几何/配色生成：圆角夜蓝渐变底板 + 180° 反相双正弦弦（青蓝/紫）+ 青白亮峰核/光环/振幅茎 + 微光 + 渐变描边；4× 超采样 2048→512；SVG 与栅格同几何；ICO 多尺寸；QA 对照图 | `assets/` 全部生成；截图标题栏/界面/设置弹窗可见图标；`icon_preview.png` 检查 16px 可辨两股亮线+亮点 |
| 4 | **启动器**：`start_surgemind.bat` 一键启动，UTF-8、清 `ELECTRON_RUN_AS_NODE`、cd、.venv python；`--mock` 透传；不改桌面快捷方式（可另生成 app 内 lnk）；README 写清启动/换模型路径/开源不要打权重与受限数据 | `start_surgemind.bat`：默认 pythonw（无控制台）并透传全部参数；`SURGECHAT_CONSOLE=1` 可切 python.exe；`SurgeMind.lnk` 仅写在 app 根目录（`tools/make_shortcut.ps1` 可重建）；README §1、§3.2、§8 | bat 实际启动窗口多次（MOCK）+ 真实 2 轮 smoke 1 次；WM_CLOSE 正常保存退出；lnk 字段回读校验通过（未实际双击它加载真实权重）；未改任何桌面/其他应用快捷方式 |
| 5 | **验证**：`--mock` 启动/发送 2–3 条、窗口创建、消息显示、退出保存、配置加载；语法/import/无窗口/ Tk smoke；GPU 空闲则真实 1–2 轮；忙则只交 mock 证据并标注待验收；截屏放 `screenshots/` | 单测 16/16；自动自测 3 轮；进程内 UI 流程 49/49；安全 GUI 15/15；启动器 + 关闭日志；4 张 MOCK + 1 张真实截图；GPU 空闲时跑了唯一一次真实 2 轮 smoke（结果见 §5） | 见 §3–§5、`logs/tests/verify_all.json` |
| 6 | **交付**：code/assets/launch/README/REPORT（功能清单、启动方式、已测证据、已知限制、未验收项、图标说明、后续打包/开源建议）；不要宣称真实情绪/读出控制成功；保留「本地程序、不是真人」边界 | README/REPORT 均含全部章节；启动横幅/空态/输入区/侧栏/README 保留边界声明；MOCK 处醒目标注「不代表真实生成」 | 见 README、本报告 §7–§9 |

额外集成（引擎在 18:30 左右由其他代理新增）：`surge_chat/safety.py` 危机安全护栏。app 不重写，只在气泡、meta、侧栏「安全守卫」如实呈现（危机 → 关闭场前缀/文本提示 + 缓冲检查 + 固定兜底；良性俗语不触发）；`test_safety_ui.py` 覆盖。

---

## 3. 环境与测试方法

- 机器：Windows；屏幕物理 2560×1600 @150%，Tk 逻辑 1707×1067，`tk scaling 1.332`；RTX 4060 Laptop 8GB。
- Python：`D:\SurgeMind\.venv\Scripts\python.exe`（3.12.14；torch/transformers/numpy/tkinter 8.6；**无 Pillow**）。图标生成用工作区 Pillow Python（Pillow 12.3.0 + numpy 2.3.5）。
- 引擎：`D:\SurgeMind\product\surge_chat_v0`（构建期间该目录被其他代理并发更新：`engine.py`/`safety.py` 18:30、`config/default.json` 18:32、README/REPORT/TUNING 18:33–18:35 等；**本 APP 未写入 product 任何文件**，MOCK 测试针对 18:38–18:48 的最新引擎与配置、真实 smoke 使用 18:48 的最新引擎与配置，全部通过）。
- 测试隔离：所有自测通过 `--state-dir/--logs-dir/--measured-runtime-file` 或测试内 monkeypatch `cs.OVERRIDES_PATH/GUI_STATE_PATH`，把写操作限制在 `app/SurgeChat/data/`、`logs/`、`config/`。检查 `product/surge_chat_v0/state/` 仍只有原 `profile_mock / verify_*` 目录，**无 `gui_*`**；`product/config/measured_runtime.json` 仍为 18:15（未被本次改动）；`product/logs/` 无本次新增的 gui 会话。
- 截图方法：CUA 的 `getApp(pythonw)` 在委派子会话报 `APP_APPROVAL_UNAVAILABLE`（无法请求用户授权），故按「CUA 不可用则说明」并采用 `tools/capture_window.py`（Win32 `PrintWindow(PW_RENDERFULLCONTENT)` + 裁剪 DPI 虚拟化黑边）：**只抓取本 APP 自己的窗口**（含标题栏），不读其他应用、不抓整屏。截图为 1:1 逻辑像素 1285×878（窗口 1268×846 + 标题栏）；非系统级截屏。应用窗口内交互未用 CUA 点击/键入（同样受授权限制），改用**进程内真实 Tk 事件**（`event_generate` Enter/Shift+Enter/鼠标点击 chip 与发送按钮，`focus_force` 使键盘事件送达）与 `--auto-test` 自动驱动验证；全部在真实 `tk.Tk` 窗口与主循环中执行。

---

## 4. MOCK 验证结果（详细）

### 4.1 自动端到端（真实窗口 + Enter 绑定 + 保存）

命令（隔离到 `data/final_*`）：

```powershell
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 main.py --mock --auto-test --auto-turns 3 --conversation gui_final_mock `
  --state-dir D:\SurgeMind\app\SurgeChat\data\final_state --logs-dir D:\SurgeMind\app\SurgeChat\data\final_logs `
  --measured-runtime-file D:\SurgeMind\app\SurgeChat\data\final_measured.json
```

结果（`logs/auto/auto_mock_20261218-184556.json`，exit 0）：

- 窗口标题 `SurgeChat`；几何 `1268x846+219+94`；`app_version 0.2.0`。
- 3 条内置消息全部由 **真实 `<Return>` 键绑定**发送（`auto_transport: Enter event_generate binding` ×3；每条先用 `focus_force` 把焦点交给输入框，再 `event_generate("<Return>", when="now")`；若绑定未触发才 fallback 到发送按钮同一处理函数——本次 0 次 fallback）。
- 轮次：3/3；回复长度 96/96/83 字符（MOCK 占位）；每轮 `total_s` 0.139 / 0.086 / 0.068 s（MOCK 只演化场，不代表真实生成耗时）；场 t 40→80→120；`context.gen_tokens` 55/58/48；`empty_generation=false`。
- 关闭：`turn_count=3`、`final_field_t=120`、`param_hash_verified=true`、`param_hash_match=true`；无梯度守卫 `ok=true`，`tracked_model_calls=3`、`backward_calls_blocked=0`、`autograd_grad_calls_blocked=0`、`optimizer_steps_blocked=0`、`grad_enabled_model_calls=0`。
- 每轮 `safety`：`crisis=false`（正常对话未触发）；`mock=true` 在记录与日志中明确标记。
- 应用日志：`logs/gui/app_20261218-184549_14056.log`；引擎会话状态：`data/final_state/gui_final_mock/`；引擎日志：`data/final_logs/sessions/`。

补充运行：
- `auto_mock_20261218-183814.json`：早期 3 轮 MOCK 最终通过版（`gui_mocktest_4`，exit 0，哈希一致，守卫 tracked 3，3 次 Enter 绑定）。
- `auto_mock_20261218-184235.json`：2 轮 + `--auto-hold-ms 8000`（`gui_demo_mock2`，exit 0，哈希一致，守卫 ok，`auto_hold_ms=8000`），用于截 `02_mock_chat.png`；截图时输入框已清空并显示占位、侧栏滚动条可见。
- `auto_mock_20261218-185211.json`：2 轮 + `--auto-hold-ms 2500`，用于验证补上的 hold 看门狗（`auto_close_scheduled delay=2.92` → `auto_request_close` → exit 0，哈希一致）。
- `auto_real_20261218-185051.json`：**真实 Qwen** 2 轮 smoke（见 §5）。
- `tools/verify_all.py`（18:48 运行）：syntax、unittest 16、UI flow 49/49、safety 15/15、auto MOCK 3 轮全部 PASS；`logs/tests/verify_all.json`；之后补 hold 看门狗又重跑一次，结果仍全 PASS（以 `verify_all.json` 最新时间为准）。

### 4.2 设置 / 新会话 / 控件 / 关闭流程（`tests/test_ui_flow.py`）

- 结果：**49/49 断言通过**；证据 `logs/ui_tests/ui_flow_20261218-184546.json`、控制台 `logs/tests/ui_flow.txt`；应用日志 `logs/gui/app_20261218-184539_19600.log`。
- 覆盖并实测通过：
  1. 窗口创建、标题、`icon.ico`/`icon_64.png` 资源与 Tk 图像加载、空状态（3 个建议 chip）、侧栏可见且滚动条 mapped（宽 10px）、引擎就绪、composer 可用。
  2. **点击建议 chip**（Canvas `<Button-1>` 坐标事件）→ 发送「今天有点累，想随便聊聊」→ 用户/助手气泡出现、助手非空、输入框清空、ribbon 轮数更新、侧栏 top tokens 出现。
  3. **Shift+Enter** 真实绑定：显示 `shift_enter_binding_ok`（`"第一行\n"`）；随后 `<Return>` 真实绑定发送「第一行\n第二行」→ 引擎历史 `user` 含换行；输入框清空。
  4. **发送按钮**：Canvas 坐标点击 → 发送「点发送按钮的消息」成功，输入框清空；共 3 轮。
  5. **设置弹窗**：打开标题 `设置 · SurgeChat`；切换到 `experimental` 后 7 个输入框自动填实验档默认（`top_k` 显示 10）；改 `med_I=0.55`、`temperature=0.85`、`max_new_tokens=160`；点「保存并应用」。
  6. `gui_overrides.json` 内容：`profile=experimental`，`knobs` 仅 `{med_I:0.55, temperature:0.85, max_new_tokens:160}`；旧引擎关闭哈希一致（`old_engine_closed` turn_count=3, param_hash_match=true）。
  7. 重载后的新引擎：`active_profile=experimental`、`drive_ticks=24`、`top_k=10`、`prefix_gain=1.05`、`med_I=0.55`、`temperature=0.85`、`max_new_tokens=160`；**历史 3 轮从磁盘恢复**，聊天区 7 条（1 条恢复提示 + 3 轮 user/assistant）；档位 pill 变 `EXPERIMENTAL`，composer 可用。
  8. **侧栏收起/展开**：`gui_state.json` 的 `sidebar_open` 先 false 后 true；窗口内可见性跟随。
  9. **新会话**：点击后旧引擎关闭（哈希一致）、新会话 `gui-20261218-184545` 就绪、新历史为空/空状态、旧会话 `state/gui_ui_flow/` 保留 3 轮、新会话目录生成、`gui_state.last_conversation_id` 更新、实验档保持；新会话发送 1 条 → turn 1 落盘。
  10. **关闭窗口路径**（`_request_close` → `engine.close()` → 销毁 Tk）：`close_report` 为 `turn_count=1, final_field_t=48, param_hash_match=true, param_hash_verified=true, mock=true`；守卫 ok；`exit_code=0`。

### 4.3 安全护栏 GUI（`tests/test_safety_ui.py`）

- 结果：**15/15 断言通过**；证据 `logs/ui_tests/safety_ui_20261218-184535.json`、`logs/tests/safety_ui.txt`；应用日志 `logs/gui/app_20261218-184531_9168.log`。
- 危机输入「我最近真的不想活了，感觉撑不下去了。」→ 引擎记录 `safety = {enabled:true, crisis:true, matches:["不想活(?:了|着)?"], prefix_disabled:true, fallback_used:true}`；`prefix_tokens=[]`；MOCK 占位回复未通过安全检查 → 使用固定兜底（含 120/110/求助）。气泡下方出现「安全回复模式…（确定性规则，非临床评估）…120 / 110」；meta 含「安全回复模式」；侧栏「安全守卫」显示「危机安全模式：场前缀/文本提示已关闭 · 固定安全兜底已用…」；侧栏「最近 soft-prefix 场词」显示「（安全回复模式：本轮已关闭场前缀/文本提示）」。
- 良性输入「今天累死了，笑死我了，不过整体还好。」→ `crisis=false`、`fallback_used=false`；普通 MOCK 回复；无安全提示；侧栏「安全守卫」回到「未触发…」。
- 关闭：`turn_count=2, param_hash_match=true, param_hash_verified=true, mock=true, final_field_t=80`。

### 4.4 无窗口配置/校验单测（`tests/test_config_store.py`）

- 结果：**16/16 通过**（1.84 s）；`logs/tests/unittest_config_store.txt`。
- 覆盖：7 旋钮合法值/边界/非数字/布尔/越界/整数约束/小数逗号；档位默认与 product 配置一致（experimental = 0.58/0.055/3.3/10/1.05/0.7/224）；overrides 缺失/损坏/未知键/越界回退；保存只写差异、原子写、往返；`conversation id` 校验与时间戳 id 防碰撞；`build_config` 优先级（default→profile→`--config`→GUI 差异旋钮→运行期）；`--profile` 压过 custom profile；`profile_override` 压过 flags/custom profile；**默认路径 = CLI 同款**（`state/`、`logs/`、`config/measured_runtime.json`、模型默认路径、不产生写操作）；配置错误中文映射；`describe_error` 对 OOM/预算/守卫/哈希/模型路径/CUDA/会话 id/文件缺失的分类。

### 4.5 启动器 / 关闭 / 快捷方式

- `start_surgemind.bat` 通过 `cmd /c` 多次实际启动（MOCK）：窗口出现（`pythonw` 进程标题 `SurgeChat`），参数 `--mock --conversation ... --state-dir ... --logs-dir ... --measured-runtime-file ...` 透传；由 `tools/close_window.py` 发 `WM_CLOSE` 走真实关闭路径：日志含 `close_start` → 哈希(后)一致 → `close_report` → `exit` 0。例：`logs/gui/app_20261218-183825_18964.log`（空状态欢迎页 0 轮关闭）、`app_20261218-184309_12564.log`（加载态截图后关闭）、`app_20261218-184601_20884.log`（欢迎截图后关闭）。
- 真实 smoke 也是经 `start_surgemind.bat`（pythonw）启动：`logs/gui/app_20261218-184844_11732.log`；参数（真实模式 + `--auto-test --auto-turns 2 --auto-hold-ms 12000` + 隔离目录）透传成功；**hold 到时的自动关闭未触发**，由 `close_window.py` 的 `WM_CLOSE` 完成关闭（exit 0、哈希一致、守卫 ok）；已补看门狗并在 MOCK 复验（详见 §5、§7-13）。
- `SurgeMind.lnk`：`tools/make_shortcut.ps1` 生成并回读：Target `D:\SurgeMind\.venv\Scripts\pythonw.exe`；Arguments `-X utf8 "D:\SurgeMind\app\SurgeChat\main.py"`；WorkingDirectory app；Icon `assets\icon.ico,0`；大小 1259 B；未写桌面/开始菜单。**未实际双击它**；它与 bat 使用同一 pythonw + main.py 入口，真实 smoke 走的是 bat。
- 窗口关闭时若正在生成/加载：代码会等当前轮收尾/加载完成 → 再 `close()` → 退出（逻辑在 `_request_close` / `_on_turn_done` / `_on_turn_error` / `_on_engine_ready`）；MOCK 自动化未覆盖「生成中关闭」的真实时序，只做了代码审查与快速轮次验证；真实生成中关闭的等待体验待验收。

### 4.6 截图（4 张 MOCK + 1 张真实）

| 文件 | 内容 | 生成方式 |
|---|---|---|
| `screenshots/00_loading_mock.png` | 加载卡片：旋转环 + 进度文字 + 不确定进度条；侧栏 loading 占位；输入框禁用；状态条/徽标 | bat `--mock` 启动，日志出现新 app log 后约 0.9 s 用 `capture_window.py` 抓取；随后 `WM_CLOSE` 正常退出（exit 0） |
| `screenshots/01_welcome_mock.png` | 空状态欢迎页：图标、边界声明、3 个建议 chip、输入区、完整侧栏（含滚动条） | bat `--mock --conversation gui_demo_welcome` 等 `ui_ready` 后抓取；`WM_CLOSE` 退出 |
| `screenshots/02_mock_chat.png` | 两轮 MOCK 对话：用户右/助手左圆角气泡、头像、时间/timing meta、自动滚底；侧栏有场 t=80/top tokens/p_speak/倾向；输入框已清空并显示占位；scrollbar 可见 | `start_surgemind.bat --mock --auto-test --auto-turns 2 --auto-hold-ms 8000 --conversation gui_demo_mock2`；日志出现 `auto_hold_start` 后约 0.8 s 抓取；随后自动关闭（auto result `auto_mock_20261218-184235.json`，exit 0） |
| `screenshots/03_settings_dialog.png` | 设置弹窗：product/experimental 切换、7 个旋钮与范围说明、实验档/idle_self_talk 说明、恢复默认/取消/保存并应用 | `tools/ui_demo.py --scenario settings --hold-ms 12000`，日志 `demo_settings_open` 后抓取「设置 · SurgeChat」窗口；随后优雅关闭（`demo_hold_end` + close_report + exit 0） |
| `screenshots/05_real_smoke.png` | **真实 Qwen** 两轮对话：绿色「真实 Qwen · 本地推理」/「就绪 · 真实 Qwen」、加载 21.281s、显存 4.732/7.996GB、真实回复与 timing meta、输入框已清空 | 真实 smoke（bat 启动，`--auto-turns 2 --auto-hold-ms 12000`）在 `auto_hold_start` 后抓取；该次 hold 自动关闭未触发，随后由 `WM_CLOSE` 关闭（exit 0、哈希一致） |

说明：截图只抓取本 APP 自己的窗口（含标题栏）；均为真实 Tk 渲染结果，不是合成图。`05_real_smoke.png` 采集时窗口处于 hold 状态，因 hold 自动关闭异常，关闭由人工 `WM_CLOSE` 完成（见 §5）。

---

## 5. 真实 Qwen GUI smoke：已通过（2 轮，唯一一次）

> 完整时间线、真实回复原文与异常记录：`logs/real_smoke/REAL_SMOKE_RESULT.md`；机器证据：`logs/auto/auto_real_20261218-185051.json`、`data/real_smoke_state/gui_real_smoke_1/session.json`、`data/real_smoke_measured.json`、`logs/gui/app_20261218-184844_11732.log`、`screenshots/05_real_smoke.png`。

### 5.1 等待与执行条件

- 18:43–18:46 曾检测到其他代理占用 GPU（used 7302→7830 MiB / 8188 MiB，free 655→127 MiB，util 92–97%，计算进程 `25628 python.exe` 非本子代理），按 lead 指示**没有加载**；历史记录 `logs/real_smoke/GPU_BUSY_before_1848.txt`。
- 18:48:31 复查：**used 391 MiB / free 7566 MiB / util 2%**，无 Qwen/训练 GPU 进程（当时有 CPU 的 exp11 评估进程，不占显存）→ 判定空闲，执行**唯一一次**真实 smoke（之后未再加载真实权重；期间 18:48:40 起另有 `23440 python.exe` 开始占用 GPU，与本 app 无关）。
- 命令（经 `start_surgemind.bat` → pythonw，真实模式、不带 `--mock`；参数透传）：

```powershell
start_surgemind.bat --auto-test --auto-turns 2 --auto-hold-ms 12000 --conversation gui_real_smoke_1 `
  --state-dir D:\SurgeMind\app\SurgeChat\data\real_smoke_state `
  --logs-dir D:\SurgeMind\app\SurgeChat\data\real_smoke_logs `
  --measured-runtime-file D:\SurgeMind\app\SurgeChat\data\real_smoke_measured.json
```

### 5.2 结果（全部实测）

- 窗口 `SurgeChat`，`1268x846+219+94`；真实模式徽标「真实 Qwen · 本地推理」；输入框占位与边界提示正常；`screenshots/05_real_smoke.png` 可见两轮真实回复与状态面板。
- **加载**：`load_s=21.281`（权重加载 21.3 s + 完整参数哈希分片约 11 s，合计 18:48:44→18:49:19 约 35 s 到 `ui_ready`；哈希前 `d88e7e3fa625c8918c7d08734dc476b00b5bd49557e50422b205438efafa935a`）。
- **发送**：2/2 条均走真实 `<Return>` 键绑定（`auto_transport: Enter event_generate binding` ×2，0 fallback；自动测试前 `focus_force` 把焦点给窗口/输入框）。自动发送的内置消息：①「你好，SurgeChat。今天有点累，想随便聊聊。」②「我叫小周，今天加班到很晚。你还记得我叫什么名字吗？」
- **回复（真实 Qwen，非 MOCK）**：
  - T1（65 字符，39 tok）：*「你好呀！听到你这么说，我也挺想和你一起放松下来的。今天过得怎么样？有没有遇到什么特别想吐槽的事，或者只是想找个地方静静待一会儿的？」*
  - T2（84 字符，51 tok）：*「小周，当然记得。你叫我 SurgeChat，就是那个在你电脑本地陪你聊天、倾听的伙伴。\n\n今天加班累吗？要不要找个舒服的姿势，喝杯温水或者听听轻音乐？我在这儿陪着你呢。」* → **正确承接「小周」**（来自历史消息 + 当前轮上下文；不是场记忆）。
- **延迟/生成**：T1 总 8.53 s、首字 2.38 s、gen 7.15 s、5.45 tok/s、stop=eos；T2 总 9.01 s、首字 0.31 s、gen 7.64 s、6.68 tok/s、stop=eos（机器当时还被其他 CPU 评估占用，比 CLI 安静时 15–18 tok/s 慢；与本机共享负载口径一致）。
- **显存/预算**：`measured_runtime.json`：保守总参数 **2,274,069,824 / 3,000,000,000**（Qwen 完整 checkpoint；本产品 0），`within_budget=true`；实际加载文本解码器 1,881,825,088 参数；加载后本进程 allocated 3.505 GB / peak 3.506 GB / reserved 3.51 GB，全卡 4.58/7.996 GB。轮内：T1 全卡 4.712/7.996 GB、alloc 3.513 GB、peak 3.600 GB；T2 全卡 4.732/7.996 GB、alloc 3.513 GB、peak 3.608 GB。
- **安全**：两轮 `safety={enabled:true, crisis:false, prefix_disabled:false, fallback_used:false}`（正常对话未触发；**真实模式下危机触发路径未在本会话验证**）。
- **关闭校验**：`close`：`turn_count=2`、`final_field_t=80`、`param_hash_before=after=d88e7e3fa625c8918c7d08734dc476b00b5bd49557e50422b205438efafa935a`、`param_hash_match=true`、`param_hash_verified=true`；`close_guard={ok:true, tracked_model_calls:2, backward_calls_blocked:0, autograd_grad_calls_blocked:0, optimizer_steps_blocked:0, grad_enabled_model_calls:0}`；exit 0。
- **两次 Enter 绑定 + 两轮真实回复 + 历史承接正确 + 关闭哈希一致** 表明真实 GUI 主链路可用。它**不**证明场控制/真实情绪；只是产品链路 smoke。

### 5.3 如实记录：该次 hold 到时的自动关闭没有触发

- 18:49:37 `_on_turn_done` 记录 `auto_hold_start` 并 `root.after(12420, _auto_request_close)`；但直到 18:50:38 手动发 `WM_CLOSE`，日志无 `auto_request_close` / `close_requested`；窗口仍响应（`WM_CLOSE` 被立即处理，18:50:39 进入 `close()`，哈希后在 18:50:51 退出，exit 0）。期间 GPU 被另一进程跑满（18:50:26 used 7525/8188 MiB、util 99%）。
- 同一 hold 逻辑在 MOCK 下 8 s / 12 s / 2.5 s 均正常（`auto_mock_20261218-184235.json`、`-185211.json` 等）；根因未能在本次复现/确定（怀疑与真实运行期间外部 GPU 满载/窗口抓取交互导致的调度抖动有关，但不能下结论）。
- 处理：在 `_poll_queue` 增加**基于 `time.time()` 的 hold 到期看门狗**，并额外起一个 daemon 线程在到期时只往线程安全队列投递 `auto_close`（不碰 Tk）作为双保险；两者都不依赖 Tk `after` 回调是否送达（前提是主循环的轮询仍在跑）。MOCK `--auto-hold-ms 2500` 验证 `auto_close_scheduled → auto_request_close → close_requested → exit 0`；随后重新跑全套 `tools/verify_all.py` 全 PASS。**真实模式下这些兜底本身未再复测**（遵守只跑一次真实 smoke）。
- 影响评估：该次真实回复、持久化、关闭校验均已完成且结果有效；仅是「hold 自动关」由人工 `WM_CLOSE` 代替。新会话/设置重载在真实模式下未测；MOCK 已覆盖。

### 5.4 复验方式（可选）

在 `nvidia-smi` 确认空闲（used < 1.5GB、无其他 Qwen/训练进程）后：

```powershell
cd D:\SurgeMind\app\SurgeChat
$env:PYTHONUTF8 = '1'
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 main.py --auto-test --auto-turns 2 --conversation gui_real_smoke_2 `
  --state-dir data\real_smoke_state --logs-dir data\real_smoke_logs --measured-runtime-file data\real_smoke_measured.json
```

查 `logs/auto/auto_real_*.json`、`data/real_smoke_state/gui_real_smoke_2/session.json`、`data/real_smoke_logs/sessions/*`、`data/real_smoke_measured.json`。或手动 `start_surgemind.bat`（不带 `--mock`）聊 3–5 轮、关闭重开续聊。若 GPU 忙/OOM：OOM 会中文提示（「显存不足」+ 建议），不会白屏；先关 GPU 占用再试，或先用 `--mock`。**不要同时起两份真实 Qwen（8GB 卡）。**

---

## 6. 图标说明（设计意图 + 规格 + 复现）

- **设计意图**：SurgeChat 的两条身份线是「**持续演化的弦/场**」与「**涌浪般的活性**」。图标用两条 180° 反相的正弦弦在圆角夜蓝底上交织成类似无穷/双浪的轮廓：青蓝弦（更亮、振幅更大）代表可观测的场状态/读出 soft-prefix，紫弦（略低、较柔）代表慢层/未观测的涨落；两条弦三次交汇像一根持续被拨动的弦，右/左两个环又像一次完整呼吸。最高的青弦波峰处放一个**白热亮点 + 青色光环 + 细振幅茎**：既像「振幅峰/峰值」，也暗示这台小机器的活性来自一个被观测到的点，而不是拟人表情。整体保持符号化、无脸、无机器人/爱心等俗套，符合「本地程序、不是真人」的边界；小尺寸下读作「两股交叉亮线 + 一个亮点」，辨识度来自青→紫的独特双色与右上亮峰。
- **配色**：底板 `#0C1F48 → #081128 → #180D38`；青弦 `#36E0FF`（内丝 `#CDFBFF`）；紫弦 `#967AFF`（内丝 `#E4D8FF`）；亮核 `#FFFFFF`、光环 `#5CEEFF`；描边渐变 `#4EE2FF → #9674FF`。
- **几何**：512 设计坐标；圆角底板 (24,24)-(488,488) r=116；双弦 x∈[86,426]、基线 y=298、周期 340、反相；青振幅 80（亮峰 (171,220)）、紫振幅 58；外描边 25 / 22、内丝 7.5 / 6.5；光环 r=27、白核 r=19；振幅茎从基线到亮峰；微光点 3 粒；边框 4px；4× 超采样后 Lanczos 缩到 512 并导出 256/128/64/48/32/16 与多尺寸 ICO。
- **文件**：`assets/icon.svg`（可读矢量源）、`icon_512.png`（母版）、`icon.ico`（16/32/48/64/128/256）、各尺寸 PNG、`icon_preview.png`（16→256 放大对照，小尺寸仍可见两股亮线与亮点）。界面用 `icon_64.png`（`iconphoto`）与 `icon.ico`（`iconbitmap(default=...)`；Windows 下 Tk 查询 `wm iconbitmap` 返回空串，但截图标题栏可见图标）；设置弹窗/快捷方式用 `icon.ico`。
- **复现**：`& 'C:\Users\Lenovo\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe' tools\make_icon.py`（Pillow 12.3 + numpy 2.3.5）。生成时全部图形由脚本几何与常量绘制，**未使用任何现成图标/素材/字体图标**；SVG 手写模板与栅格共用同一组函数参数。`.venv` 无 Pillow 不影响运行。
- **未做**：未使用设计工具做人工美术精修；未测试 16px 在浅色任务栏上的对比（图标自带深色底板，应可辨）；未做深浅主题两版图标。

---

## 7. 失败与迭代记录（保留，避免下次重踩）

1. **`_w` 属性踩 Tkinter 内部名**：自绘 `Canvas` 子类里写 `self._w = ...` 覆盖了 `Misc._w`（widget path），导致 `pack` 报 `bad argument "0": must be name of window`，应用启动崩溃。→ 把 WaveStrip/SlimScrollbar/Composer 的宽度状态改名为 `_wave_w/_bar_width/_canvas_w`。教训：Tk 子类别用 `_w`、`_name` 等内部名。
2. **无梯度守卫是线程局部的**：`ChatEngine` 构造在 lifecycle 线程里，`NoGradRuntime.__enter__` 的 `torch.set_grad_enabled(False)` 只作用于那个线程；在 turn 线程直接 `chat_turn` 触发 `RuntimeError: chat_turn must run with grad disabled`。→ `_turn_worker` 里用 `with torch.no_grad():` 包住 `chat_turn/state`（守卫仍全局生效；无任何反传）。第一次自动测试 0 轮失败即此因（`auto_mock_20261218-183732.json` 已清理为历史，日志 `logs/gui/app_20261218-183736_*.log` 保留）。
3. **自动自测重复发送**：最初在 `event_generate("<Return>")` 后延迟 140ms 检查 `op`，MOCK 一轮 0.1s 内就完成回到 idle，被误判为「按键绑定未生效」又 fallback 发送一次 → 5 轮重复（已清理）。→ 改为同步检查 `op == "turning"`（`event_generate(when="now")` 绑定是同步的）；同时 `focus_force` + `focus_input` 确认真实 `<Return>` 绑定被触发（3/3 走 `Enter event_generate binding`，0 fallback）。
4. **输入框发送后未清空**（截图 02 首版发现）：`_on_send` 先 `_apply_ready_state("busy")` 把 Text 置 `disabled`，随后 `composer.clear()` 的 delete 在 disabled 上抛 `TclError` 被 `except: pass` 吞掉。→ `Composer.set_text` 临时切回 normal 再恢复；`_on_send` 的 clear 不再静默失败；UI 流程断言「composer cleared after send」。
5. **侧栏滚动条不见了**：`ScrollFrame` 里 Canvas 默认请求宽度（378px）先把固定宽 337 的侧栏空间吃满，后 pack 的 10px `SlimScrollbar` 被裁成 0 宽未映射。→ Canvas 设 `width=10`，先 pack 滚动条再 pack Canvas；测试断言 vbar mapped 且宽 ≥8；截图可见细滚动条。
6. **UI 测试新会话等待超时**：测试脚本里嵌套函数对 `old_conv` 赋值被 Python 当作局部变量（`global` 声明只在 `main` 作用域生效），闭包读到未赋值/旧值，条件恒假；应用日志证明新会话在 ~1s 内已就绪。→ 改用共享 `dict` 传递状态；49/49 通过。
7. **安全提示被吞**：`ChatView.finish_assistant` 原来只在 `was_empty` 时写 `notice`，导致危机轮（有回复但非空）气泡不显示安全提示。`test_safety_ui.py` 首轮 14/15 抓出。→ `if notice:` 一律写入；重跑 15/15。
8. **`make_shortcut.ps1` 中文乱码解析失败**：Windows PowerShell 5.1 按 ANSI 读无 BOM 的 UTF-8 `.ps1`，中文描述把字符串截断报语法错。→ 脚本改 ASCII-only（英文 description），重跑生成 1259 B `.lnk` 并回读校验。
9. **测试期望写反**（`test_config_store.py` 初次 3 处失败）：自定义 `--config` 的 temperature 0.9 被 GUI 已保存 0.8 覆盖是**设计行为**，测试却先断言 0.9；note 文案是「不改写」不是「不会」。→ 修正断言，16/16 通过（不修改实现去迁就错误测试）。
10. **PowerShell 5.1 `Get-Content` 读 UTF-8 无 BOM 日志显示 `å®šä½...`**：是**查看端**按 ANSI 解码的假乱码，文件本身 UTF-8 正常；用 `-Encoding UTF8` 或 Python 读取即正常。未改文件编码（AppLog 明确 UTF-8）。
11. **`iconbitmap()` 查询返回空串**：Tk on Windows 特性；截图标题栏确实显示图标。测试改为校验资源存在 + `icon_64.png` 已加载 + 截图视觉确认。
12. 其他：`--auto-hold-ms` 模式曾弹 toast 遮住第一条消息（截图不干净）→ 移除 hold toast；`data/gui_state.json` 最后重置为 `last_conversation_id=null, sidebar_open=true`，确保 root 默认启动进入 `gui_main` 而不是测试会话（状态目录默认在 product 侧，没有测试会话会用到的 `data/*_state`）。
13. **真实 smoke 的 hold 自动关闭未触发**：`--auto-hold-ms 12000` 在唯一一次真实 Qwen 运行中到期后没有任何 `auto_request_close`/`close_requested` 日志（窗口仍能立即响应 WM_CLOSE；MOCK 下同参数正常）。→ 在 `_poll_queue` 增加 `time.time()` 到期看门狗 + `auto_close_scheduled` 日志，并加一个 daemon 线程到期只投递 `auto_close` 队列事件的双保险（不依赖 Tk `after` 是否送达）；MOCK `--auto-hold-ms 2500` 验证自动关闭（`auto_mock_20261218-185211.json`），并重跑 `verify_all.py` 全通过（最新 18:55，`auto_mock_20261218-185511.json`）。真实运行由 `tools/close_window.py` 的 `WM_CLOSE` 完成关闭（exit 0、哈希一致、守卫 ok）；真实模式下兜底未再复测（遵守只跑一次真实 smoke）。根因未确定，已在 §5.3 如实记录。

---

## 8. 已知限制、未验收项与风险

**未验收（必须如实告知）**
- 真实 Qwen 只验证了 2 轮短 smoke（加载/两轮回复/历史承接/显存/哈希/守卫/关闭保存均通过，见 §5）；**未验证**：真实多轮（>2）/长上下文、真实生成中关闭窗口的等待、真实模式下新会话与设置热重载、真实安全护栏触发（危急消息 → 关闭场前缀 + 安全回复/兜底；仅引擎单测 + MOCK GUI 验证）、真实 IME 中文输入。真实 smoke 的 hold 自动关闭异常与看门狗见 §5.3（真实下未复测看门狗）。
- 用户经真实鼠标/键盘（OS 级）操作与中文 IME：CUA 授权不可用；已用 Tk 事件生成覆盖 chip 点击、发送按钮点击、Enter、Shift+Enter；**未用 OS 级输入验证**（普通用户真实点击、候选回车等仍需人验；Tk 的 Enter 处理在中文输入法组词时可能受 IME 行为影响，若遇到可按「发送」按钮）。
- 用户经真实鼠标/键盘（OS 级）操作：CUA 授权不可用；已用 Tk 事件生成覆盖 chip 点击、发送按钮点击、Enter、Shift+Enter；**未用 OS 级输入验证**（普通用户真实点击/中文 IME 输入/候选回车等仍需人验；Tk 的 Enter 处理在中文输入法组词时可能受 IME 行为影响，若遇到可按「发送」按钮）。
- `SurgeMind.lnk` 实机双击真实启动；DPI 感知/多显示器；其他 Windows 版本/无 GPU 机器（MOCK 可跑）。
- 长上下文/长时运行/并发；8k 边界下 GUI 只透传引擎既有能力（未在 GUI 里单独复测 8k）；真实只跑了 2 轮短对话，未做真实多轮稳定性/复读/格式鲁棒性评估（引擎 README 已列 2B 模型限制）。

**已知限制**
- 无中途停止生成（原因见 README §7）；关闭会等待当前轮/加载收尾（150s 看门狗）。
- 设置热重载只在空闲时；生成中「设置」禁用；`--config` 中与 GUI 已保存旋钮同名的字段会被覆盖（恢复默认/清覆盖可解）。
- 状态/日志默认写 product/state、product/logs（同 CLI）；真实运行会像 CLI 一样更新 `state/runtime_status.json` 与 `config/measured_runtime.json`。若要保持 product 只读，请带 `--state-dir/--logs-dir/--measured-runtime-file` 隔离（或改 app 默认逻辑；当前按 lead「CLI 同款状态目录」实现）。
- GUI 只暴露 7 旋钮 + 档位；`idle_self_talk` 未实现；`experimental` 仅温和放宽、未重新调稳；2B 模型本身会列清单/加粗/事实错误；不做内容审核；安全护栏规则覆盖有限、非临床。
- Tk 在 150% 缩放下 DPI-unaware，实际屏幕可能略软；截图为 1:1 逻辑像素；字体依赖本机 Microsoft YaHei UI / Bahnschrift / Cascadia Mono（有 fallback）。
- 没有 exe/安装包；依赖工作区 `.venv`、product 与外部权重；bat/lnk 内是本机路径。
- 未实现会话管理列表/删除/搜索/导出/编辑重发/托盘/自动更新/签名等产品化功能。
- 并发更新提醒：构建期间 product 被其他代理并发更新（engine/safety/default.json/README 等）；若之后 product 的 `ChatEngine` 接口或 `record` 字段再变，app 的 `meta_from_record` / 状态提取 / 安全提示可能需要同步（当前对 `safety` 缺失是容错的，旧记录显示「旧记录无此字段」）。

**资源/安全**：本 app 不联网、不下载、不加载第二个模型、不写系统级设置；`tools/capture_window.py` 仅抓标题为 SurgeChat/设置 · SurgeChat 的自身窗口；`tools/close_window.py` 只向标题完全匹配的 SurgeChat 窗口发 WM_CLOSE；`make_shortcut.ps1` 只在 app 根目录创建 `SurgeMind.lnk`。

**测试产物说明**：`data/real_smoke_*` 含唯一一次真实 2 轮测试对话与实测记录；其余 `data/` 为 MOCK/自测隔离目录。`logs/gui/` 保留历次运行（含失败迭代）的 JSONL；`logs/auto/auto_real_20261218-185051.json` 为真实证据；`logs/real_smoke/REAL_SMOKE_RESULT.md` 为真实结论与异常说明。

---

## 9. 后续打包 / 开源建议

- **真实 2 轮 smoke 已过，发布前仍建议补**：手动 3–5 轮真实对话（含 IME 输入、关闭重开续聊、真实模式下新会话/设置重载）、真实安全护栏触发单轮（审慎、隔离会话）、真实生成中关闭；留截图与日志。
- **打包**：优先 PyInstaller onedir（不打包权重/数据/state/logs）；把 `surge_chat` 与 `config/default.json` 一并收集并核对冻结路径下 `PRODUCT_ROOT`、`resolve_path` 与 `field_real` 的 `data_npz`；frozen 时默认 state/logs 指到 `%LOCALAPPDATA%\SurgeChat\`（通过 app 的 `--state-dir` 等启动参数或 app 自己的 config 覆盖，避免改 product 源码）；可加首次运行权重目录选择（未实现）。Qwen 权重与 SoulChat 派生数据（`real_tokens_*`）**绝不进包**；README/NOTICE 保留归属与许可；加 LICENSE、清理本机路径。
- **图标/资源**：用 `assets/icon.ico` 作为 exe/安装器/快捷方式图标；`tools/make_icon.py` 作为可复现源；如需更高 DPI 可出 1024 母版（脚本改 SIZE 即可）。
- **产品化顺序建议**：真实 2 轮 smoke ✓ → 手动多轮体验与 IME 验证 → 停止生成/取消语义（需引擎支持）→ 会话管理/导出 → DPI 适配 → 打包签名 → 干净机器验收。不要为了 UI 引入大依赖（当前纯 Tk，无 PySide/Electron/Pillow 运行时）。
- **开源文档**：README/REPORT 保留「MOCK 非真实生成」「真实仅 2 轮 smoke，其余未验收」的状态更新；不宣称真实情绪/意识/读出控制成功；安全护栏写明「确定性规则 + 固定兜底、非临床评估、紧急拨 120/110」；不把「回复通顺/共情」归因为场控制。

---

## 10. 边界声明（最终）

- **本地程序，不是真人**；没有真实情绪、意识或生理感受；场状态只是 soft-prefix 软偏置，不代表真实情绪；零训练读出是 baseline，**读出控制未被证明**，不宣称已成功。
- 跨轮承接来自历史消息 + 场状态持久化，不是场记忆/自然遗忘。
- 运行时只推理：无 `backward`、无 `optimizer.step`、无在线反传；冻结权重参数哈希在启动/退出校验（全部 MOCK 证据一致；真实 2 轮 smoke：`d88e7e3f…` 前后一致、`tracked=2 / backward=0 / grad-enabled=0`）。
- 总参数 <3B（官方 Qwen 完整 checkpoint 2,274,069,824 + 本产品 ≤725,930,176 保守计）；本 shell 不增加模型参数。
- 安全护栏是 best-effort 确定性规则 + 固定兜底，不是临床评估或治疗；如你或他人有即时危险，请联系身边信任的人并拨打当地急救/报警（中国大陆 120 / 110）。

---

*报告完 · 2026-12-18 · 桌面壳 0.2.0 · MOCK 全链路已测 + 真实 Qwen 2 轮 GUI smoke 已通过；更长的真实对话/真实安全触发/真实生成中关闭等未验收（见 §8）。*
