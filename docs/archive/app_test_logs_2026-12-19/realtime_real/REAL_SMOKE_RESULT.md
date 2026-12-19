# 拟人弦·实时（--humanlike --humanlike-realtime）+ 弦·独白 真实 GUI smoke · 结果

- 时间：2026-12-19 19:09:16 – 19:10:01（+08:00）
- 入口：**默认入口等价命令** `start_surgechat.bat --auto-test --auto-turns 3 --auto-start-delay-ms 4500 --auto-hold-ms 11000 --realtime-tick-ms 500 --self-talk-mode both --self-talk-min-interval 5 --self-talk-proactive-prob 1.0 --self-talk-trigger-boost 2.0 --conversation gui_realtime_real_1 --state-dir data\rt_real_state --logs-dir data\rt_real_logs --measured-runtime-file data\rt_real_measured.json`（`start_surgechat.bat` 自动加 `--humanlike --humanlike-realtime`；pythonw；单 Qwen；隔离目录；未写 product 的 state/logs/config）
- 版本：桌面壳 0.3.0；product 为 2026-12-19 19:00–19:05 的 realtime/self-talk 集成版（fast coupled 2,313,469 + FiLM 942,464 + run6 8,400,640；coupled P1 slow 1,868,440 固定 buffers 等；product 预算口径见 `data/rt_real_measured.json`）
- GPU：启动前 `nvidia-smi` 8188 MiB total / used 1445 MiB / free 6512 MiB，无 python GPU 进程（product-integrator 的真实 CLI 4 轮已于 19:07:44 完成并释放）；运行期间为本 app 单 Qwen。退出后采样曾见短暂 5200MiB，随后回到 1442 used / 6515 free。
- 结果：**通过**（exit 0；3/3 对话轮 + 2 条真实主动独白；哈希一致；守卫 ok；hold 自动关闭正常）。含 1 个模型措辞问题与 1 个截图时机说明，如实记录。

## 0. 本次 smoke 的 self-talk 配置（非默认；必须如实标注）

| 参数 | 本次值 | product 默认 |
|---|---|---|
| `--self-talk-mode` | `both`（独白记录 + 按概率主动气泡） | `both` |
| `--self-talk-min-interval` | **5 s** | 20 s |
| `--self-talk-proactive-prob` | **1.0** | 0.35 |
| `--self-talk-trigger-boost` | **2.0** | 1.5 |
| `--self-talk-max-per-minute` | 默认（2） | 2 |
| `--realtime-tick-ms` | 500（默认） | 500 |
| `--auto-start-delay-ms` | 4500（仅自动测试：首条用户消息前先让后台 tick/独白发生） | 650 |
| `--auto-hold-ms` | 11000（仅自动测试：发完后静置观察 tick/闭环/独白） | 0 |

> **这些不是默认频率/默认触发率。** fast 实测：空会话默认 boost=0 时 quiet30 **0/30** 候选；boost 1.5–2.0 时空会话 30 tick 约 1–2 个；有 4 条历史 boost=0 时 quiet10 1/10、quiet30 2/30、med30 3/30。product 默认 boost=1.5、min_interval=20s、proactive_prob=0.35。**默认配置下 11 秒内不保证出现独白**；本次为验证机制而调短冷却/提高概率/boost，并记录在此。

## 1. 机器证据

| 项 | 值 | 来源 |
|---|---|---|
| 加载 | 引擎 `load_s=7.967`（Qwen 加载 + 参数哈希 + fast/FiLM/实时弦模块初始化）；app_start 19:09:16 → engine_ready 19:09:33 端到端约 17 s（含进程启动/导入/lifecycle 准备） | 应用日志 `engine_ready`、`data/rt_real_measured.json` |
| 窗口 | `SurgeChat`，`1268x846+219+94`；`app_version=0.3.0`；徽标「拟人弦·实时 · 真实 Qwen」；状态条「● 就绪 · 拟人弦·实时 · 实时涨落」 | 截图 07/08、auto JSON |
| 哈希 | `param_hash_match=true`、`param_hash_verified=true`（前后 `d88e7e3f…`） | auto JSON `close`、`data/rt_real_state/gui_realtime_real_1/session.json` |
| 无梯度守卫 | `ok=true`：tracked 5（3 对话 + 2 独白）、backward 0、autograd.grad 0、optimizer.step 0、grad-enabled 0 | auto JSON `close_guard` |
| 关闭 | `auto_hold_start 19:09:45` → 静置 11s → `auto_request_close 19:09:57` → `close_report 19:10:01` → `exit 0`（本次 hold 自动关闭正常，未用 WM_CLOSE）；`close.turn_count=5`（2 独白 proactive + 3 对话；独白记录 `user=""`） | 应用日志、auto JSON |
| 显存 | 3 轮 `vram.used_gb`：T1 4.714 / T2 4.767 / T3 4.843 GB（total 7.996）；峰值 `peak_allocated_gb` 3.578–3.579 GB | auto JSON `turns[].vram` |
| 参数预算 | 官方 Qwen 完整 checkpoint 2,274,069,824 + 本产品 **13,525,013**（= fast 2,313,469 + FiLM 942,464 + run6 8,400,640 + 持久 P1 slow 1,868,440；`ours.extra.humanlike`）= **2,287,594,837 / 3,000,000,000**，`within_budget=true` | `data/rt_real_measured.json` |
| 发送 | 3/3 真实 `<Return>` 键绑定（`sent_via_enter_binding` ×3，0 fallback） | auto JSON `events` |
| 单 Qwen/无第二实例 | 仅 app 进程加载；`runtime.single_qwen=true`；独白与对话共用同一 `_rt_lock` 串行（app 侧），product `_humanlike_op_lock` 引擎内兜底 | 应用日志/代码、product 记录 |
| 证据文件 | `logs/auto/auto_real_20261219-191001.json`；`logs/gui/app_20261219-190916_32988.log`；`data/rt_real_state/gui_realtime_real_1/{history.jsonl,self_talk.jsonl,coupled_state.json,session.json}`；`data/rt_real_logs/sessions/gui_realtime_real_1_chat_*.{log,jsonl}`；`data/rt_real_measured.json`；`logs/selftalk/selftalk_real.json`；`screenshots/07_realtime_real.png`、`screenshots/08_selftalk_real.png` | — |

## 2. 持续思考（后台 tick）与实时纯弦

- 启动（无用户消息）后后台 tick 立即开始：app 每 **500ms** 由 Tk 定时器触发，**专用 daemon worker** 在 `_rt_lock` 内调 `engine.autonomous_tick(1)` 并取只读 `engine.state()` 快照；Tk 主线程只消费队列更新标签。**tick 不调 Qwen、不写 history、不自言自语**（tick 结果 flags `qwen_called=false, history_written=false`；`self_talk` 仅候选/事件；独白由另一 worker 调 `generate_self_talk`）。对话中 tick 暂停（`_on_send` 置 pause + 停定时器，turn worker 与 tick 共用 `_rt_lock`），结束后恢复；关闭时停 timer、置 pause，close 等 in-flight tick（同一 `_rt_lock`）。
- 本轮真实运行：**app 后台 tick 21 次**；引擎 `realtime.ticks.total` 从 0 → **32**（cue 8 / quiet 14 / med 10；含消息 tick 与静置 idle tick）。静置 11s 期间：T3 结束时 tick≈13 → 结束 32；`loop.feedback_events` 15 → 32；`ticks_since_last_msg=12`；快弦/慢弦持续变化（截图 07 抓于 hold 中：ribbon tick 22、能量 0.55；结束 32/energy 2.065）。
- **快弦**（`realtime.fast` 结束值）：energy 2.06549、a_mean 1.43687、a_std 0.02998、a_top、attn_peak、trigger 1.0、trigger_raw、trigger_eff 1.0、trigger_bias、swaps 255、n_ticks/tick_n 32、top_tokens。消息轮次内：T1 后 fast 值随 tick/主题变化（T2 snapshot 可见 energy 0.547→0.947 等，截图 07 与 auto turns 记录）。
- **慢弦**（`realtime.slow` 结束值）：state_norm 1.64553、energy 0.42219、change 0.83409、p_med 0.04743、tone_signal 0.72971、tone_gain 0.20、beta_base 0.25、**beta_eff 0.28649**、slow_mod `[1.050, 1.503, 1.030, 1.048, 1.469, 1.807]`（slow_mod_named：gain_a/noise_amp/med_I/attention_temp/swap_rate/trigger_bias）。**注意**：`slow` 是 P1 持久慢弦的黑盒 slow 状态（state_norm/slow_mod/energy/change/p_med/tone_signal），**不是** FiLM 的 run6 c/z；c/z 在 `slow_film`，方向由 run6 c 定，β_eff 只调 FiLM 强度（`beta_eff = base_beta * clip(1 + slow_tone_gain*slow_tone_signal, 0.75, 1.25)`）。
- **纯弦上下文**：3/3 轮 `raw_history_in_prompt=false`、`context.kept_history_turns=0`、`history_in_prompt=false`、`context_mode="pure_string"`；prompt tokens 231/230/251（只静态 behavior3 system + 可选 `【记忆】` + 当前句；T3 有 facts 时 251）。历史仍照常写入 `history.jsonl`、重启可恢复（恢复仅用于快慢弦/档案，不进 Qwen 原文）。
- **持久化**：`coupled.loaded=true, persisted=true, state_path=.../gui_realtime_real_1/coupled_state.json, n_ticks=32`；`self_talk.jsonl` 2 条；`session.json` 记录 `realtime_ticks/realtime_loop` 等。本次为全新会话（`ticks_restored=0`）；未做真实重启续跑测试（mock 单测与 product tests 覆盖恢复逻辑，app 真实未验，见 §6）。

## 3. 三轮真实对话（纯弦上下文；T1/T2 `no_facts`；T3 命中名字+年龄且主语正确）

| 轮（history turn） | 用户输入 | 真实回复（原文） | 耗时/生成 | fast / gate | FiLM（applied, c/z/β_eff） | loop（该轮记录） |
|---|---|---|---|---|---|---|
| T2（对话第 1 轮；turn 1 是首条独白） | 我叫林见夏，今年33岁。 | 你好，林见夏。33 岁，听起来像是一个很有想法、也很稳定的年纪。想聊聊最近的事吗？还是有什么困惑需要处理？ | 2.163s；首字 0.278s；36 tok；eos；prompt 231 | `used=false, passed=false, reason=no_facts`（尚无事实） | applied=true；c=3.92175，z=−0.05945；β=.25→**β_eff=.28397** | closed_loop=true；user/assistant=1/1；self=1；feedback=9；turns_fed=1；ticks_since_msg=1 |
| T3（第 2 轮） | 今天下班有点累，想随便聊聊。 | 今天辛苦啦，下班累点很正常。\n你最近工作上有特别想聊的事吗？还是只想要找个地方静静待一会儿？ | 1.735s；首字 0.261s；32 tok；eos；prompt 230 | `used=false, passed=false, reason=no_facts` | applied=true；c=5.16502，z=1.53858；β=.25→**β_eff=.27849** | closed_loop=true；user/assistant=2/2；self=1；feedback=12；turns_fed=2 |
| T4（第 3 轮） | 你还记得我叫什么名字、今年多大吗？ | **记住了，你叫林见夏，今年 33 岁。刚才没听清吗？这次说清楚点。** | 2.154s；首字 0.277s；29 tok；eos；prompt 251 | **facts=["用户今年33岁。","用户叫林见夏。"]；passed=true, used=true, selected=["age","name"], block_present=true, reason=ok**；gate=0.99916、field_signal=0.52632、top_k=2、field_weight=3.0 | applied=true；c=3.59199，z=−0.48330；β=.25→**β_eff=.28086** | closed_loop=true；user/assistant=3/3；self=1；feedback=15；turns_fed=3 |

- **T3（第 3 轮）评价（如实）**：fast facts 正确且 gate 通过/注入；**回复的主语/名字/年龄都正确**（「你叫林见夏，今年 33 岁」）——这是相对 hybrid 那次「我叫林见夏」的进步；但**多出一句「刚才没听清吗？这次说清楚点」**，既不合语境（用户只问了一次）又略带责备/奇怪。属 2B 生成质量问题，不能据此宣称「稳定记住/拟人成功」。T1 的「听起来像是一个很有想法、也很稳定的年纪」也偏模板/空泛；T2 正常。总体：纯弦链路通、facts 正确、主语正确；生成质量仍不稳定。
- `fallback=false` 3/3；`film_applied=true` 3/3；`stop=eos` 3/3；`safety.crisis=false` 3/3（现有确定性护栏未触发；本次未改/未新增安全逻辑）。
- `record.mode/backend=humanlike`；`variant=realtime_pure_string`；`raw_history_in_prompt=false`；`recent_turns_used=0`。

## 4. 真实 self-talk（2 条真实独白；均主动气泡 + 写历史；mock=false）

| # | 时间 | 触发 | 真实文本 | p_speak_eff / candidate | 记录 |
|---|---|---|---|---|---|
| 1 | 19:09:36（首条用户消息前；background tick 1） | P1 candidate（boost=2.0 smoke 配置） | **脑子像被轻轻吹过，静得只听见自己的呼吸声。** | p_eff=0.14575；cand tick=1 | proactive=chat；`history_written=true`；`self_talk.jsonl` + `history.jsonl`（turn 1, user="", proactive=true, kind="self_talk"）；app 追加助手气泡（标「主动 · 自言自语」，notice 边界）；`screenshots/08_selftalk_real.png` |
| 2 | 19:09:49（T3 后静置中；candidate tick=19） | P1 candidate（静置 tick；min_interval 5s 后） | **有点想忙，但又觉得还能歇会儿。** | p_eff=1.0；cand tick=19 | proactive=chat；写历史（turn 5）；app 追加气泡（07 截图底部）；`self_msgs_fed` +1 |

- `state.self_talk` 结束：`enabled=true, mode=both, total_count=2, inner_count=2, proactive_count=2, self_msgs_fed=2, p_speak_raw=0.99808, p_speak_eff=1.0, min_interval_s=5.0, proactive_prob=1.0, trigger_boost=2.0`（smoke 配置）。
- 回写：`loop.self_msgs_fed=2, self_msgs=2`；结束 `loop`: `closed_loop=true, user_msgs_fed=3, assistant_msgs_fed=3, self_msgs_fed=2, feedback_events=32, f2s_applied=32, s2f_applied=32, turns_fed=3, ticks_since_last_msg=12`；`close.turn_count=5`。
- **机制**：tick worker 只返回 `self_talk.due/events`（不调 Qwen）；app 的 `_spawn_self_talk` 另起 daemon worker 拿 `_rt_lock` 调 `engine.generate_self_talk(trigger)`；`both` 模式固定 `inner` 记录（独白区）并命中 `chat`（proactive 气泡 + 写历史）；`--self-talk-min-interval 5`（smoke）使首条后 5s 内不重复；两条均为真实 Qwen 生成（`mock=false`），非模板。
- **边界**：自言自语/主动开口是机制演示与实验，不代表真实意识/情绪/真人；可能不贴题/重复；本次文本偏短、略空泛（「脑子像被轻轻吹过…」「有点想忙，但又觉得还能歇会儿」），符合其 2B 能力限制；不宣称稳定拟人/真实情绪。

## 5. 截图说明（如实）

- `screenshots/08_selftalk_real.png`（19:09:36–38 抓取，首条用户消息前）：真实首条主动独白气泡 + 黄色 notice「主动开口/自言自语：由后台弦状态触发（机制演示/实验），不代表真实意识或情绪；可能不贴题。」+ meta「19:09 · 主动 · 自言自语 · p_speak=0.15 · 候选 1」；侧栏实时弦卡：快弦（tick 5/energy 0.330/mean .574/std .029/trigger 1.0→1.0/swaps 0）、慢弦（state_norm 1.642/energy .422/change .8659/p_med .047/tone_signal .693/slow_tone_gain .20/β_eff .285 base .25）、slow_mod 6 值、闭环/回写（此时**尚无用户对话**，故 `closed_loop=false`、user×0/assistant×0、`self_msgs_fed=1`、ticks_since_msg=3、回写落盘=是——这是真实状态，不伪称闭环）。
- `screenshots/07_realtime_real.png`（19:09:50 左右抓取，hold 中）：真实 3 轮对话（顶部 T1 回复被滚出部分；T2/T3 完整）+ 第 2 条真实主动独白气泡（左下）；ribbon「拟人弦·实时 · 实时涨落 · 5 轮 · tick 22 · 能量 0.55 · 显存 4.941/7.996GB」；侧栏：快弦（tick 22/energy .547/mean .737/std .064/trigger 1.0→1.0/swaps 219）、慢弦（state_norm 1.541/energy .402/change .8468/p_med .047/tone_signal .567/slow_tone_gain .20/β_eff=.278 base .25）、slow_mod 6 值、**闭环/回写 closed_loop=true · 慢→快 active（scale 1.00）· 快→慢 active（feedback_events 22）· applied=22 · trigger .995→eff 1.000 · swaps=219 · 回写 user×3/assistant×3 · turns_fed=3 · ticks_since_msg=2 · n_ticks=22 · self_msgs_fed=2 · last_writeback=… 回写落盘=是 · last_mod=… · chain**。
  - **注意**：截图抓于 hold 中（tick 22 / T3 当时记录 feedback 15–22），**最终结束值**为 tick 32 / feedback 32 / self_msgs_fed 2（见 §2–§4、auto JSON）；两处均为真实，只是抓图时刻不同。截图视角下侧栏「独白 / 主动开口」与「弦·独白」完整卡在折叠下方（侧栏可滚动；`hl_st_brief` 加在实时卡靠下位置），08/07 中不可见；完整独白状态/计数以 `logs/selftalk/selftalk_real.json`、auto JSON 与气泡/notice 为准。
- 另：`screenshots/07_realtime_mock.png`、`08_selftalk_mock.png` 为 mock 排练截图（非真实）。

## 6. 如实记录的问题 / 未验收

- **本次 GUI 抓取（19:09:16–19:10:01）之后，product 侧在 19:09:37 又落了几处修复**（product-integrator 19:18 同步）：① 重复用户问题显式驱动（修 fast `already` 漏驱动）；② coupled F1d 候选窗口 `recall_recent_turns=8`（hybrid 仍 4）；③ leading-self ledger 对齐（首条用户消息前独白不导致后续 reset）；④ `fast→slow` 启动显示 `ready`（不再误报 awaiting）。product-integrator 明确表示 **本 GUI 证据仍有效（行为兼容；facts/β_eff/ticks/loop 都正常）**；其修复后另跑了真实 CLI/probe（4/4 FiLM、纯弦无 raw、重启 ticks_restored 12→idle 13→18、tick18 独白「没什么大不了的，心里很踏实。」并回写、T5 重复问题 facts 命中但回复质量差）作为补充证据（见 `docs/design/PRODUCT_REALTIME_STRING_2026-12-19.md`、`HUMANLIKE_V2_STATUS.md`、`product/logs/humanlike_real/realtime_cli_stdout.txt`）。**app 侧无需改动；本次未在 19:09:37 修复后再跑第二次真实 GUI**（保持“唯一一次 GUI smoke”并避免额外 GPU 占用）；若需在最终 product 代码上复验，可直接用 §1 同命令（默认入口已带 `--humanlike --humanlike-realtime`，app 无改动），预期行为与本次一致。
- **T3 回复多余尾句**「刚才没听清吗？这次说清楚点」——内容正确但语气不合语境/略责备；2B 生成质量问题，不修饰、不宣称稳定。
- **08 截图时 `closed_loop=false`** 是因尚未发生用户对话（无 user/assistant 回写，仅 self 回写），不是 bug；对话后（T1 起）`closed_loop=true`（见 auto turns T1/T2/T3 与 07）。
- **截图时刻 vs 最终值差异**：07 抓于 hold 中 tick 22，最终 32；07 中 T3 meta/loop 与最终 auto JSON 数值不同属正常（tick 继续涨）。
- **默认 self-talk 频率未在真实中验证**：本次用 smoke 配置（min 5s/prob 1.0/boost 2.0）确保机制触发；product/fast 的默认率（min 20s/prob .35/boost 1.5；空会话默认 boost=0 时 30 tick 0 候选）只在 fast 测试/文档中，真实 11s 内不保证出现独白。
- **真实重启续跑**（`coupled_state.json` 恢复后继续 tick、self_talk 计数/冷却恢复）未在真实 GUI 验证；mock 单测与 product tests 覆盖持久化，app 的真实恢复未验。
- **一次 mock 排练中的自动发送延迟**：19:06 用 `start_surgechat.bat --mock` 排练时，`--auto-start-delay-ms 4500` 的自动发送在 `selftalk_done` 后约 69s 才发生（当时 product-integrator 正在/刚跑真实 CLI 与单测，可能抢占前台/CPU；`auto` 的 `focus_force`/`event_generate` 可能受影响）；真实 GUI 运行与后续 mock 回归均无此延迟。列为已知偶发风险（自动测试在他人占用前台时可能延迟），不影响手动使用；如复现可先让自动测试用 `--auto-start-delay-ms` 或避开并发前台程序。
- 真实仅这一次 3 轮 + 11s 静置 + 2 条独白；未做更长对话、更多独白、inner-only/chat-only/off 真实模式、安全护栏真实触发、真实生成中关闭、真实 IME、设置热重载/新会话真实运行。
- 不宣称：稳定记住/拟人成功/真实情绪/意识/场控制成功；self-talk 不代表真实意识或情绪；slow+FiLM 仅边界信号、未人评；fast 召回实验性（场门控会影响 facts：长静置/无消息 tick 后可能暂时 gate 不过，实测 quiet 多 tick 后 block 空、med 可恢复）。
