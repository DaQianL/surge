# 拟人弦·实时（纯弦上下文）+ 弦·独白 · 使用与交付说明

> **2026-12-19 更名/换标**：软件中文名 **涌澜之心**，界面/快捷方式显示名 **SurgeMind**；图标换为极简波浪。旧名 SurgeChat 仅见于历史记录/内部路径。


> 2026-12-19 19:10 更新 · 桌面壳 **0.3.0** · **默认入口已升级为实时纯弦模式**。
>
> **一句话**：现在双击桌面 `SurgeMind.lnk`（或 `start_surgemind.bat`）就是 **拟人弦·实时**——快慢两根弦在后台持续涨落（`engine.autonomous_tick`，约 500ms 一次），**纯弦当上下文**（Qwen 只看静态 system + `【记忆】` 召回块 + 当前句，**不放最近原文**），slow+FiLM 语气调制 + fast 门控召回；同时新增 **弦·独白/主动开口**（self-talk）：P1 候选命中时由单 Qwen 生成一句独白，显示在侧栏独白区，`both` 模式下还会作为「主动 · 自言自语」助手气泡进入聊天并写历史。旧 hybrid（`--humanlike` 不带 realtime）用 **`start_surgemind_hybrid.bat`**；旧经典/旧弦入口保留。
>
> **边界先说清**：本地程序，不是真人；实时涨落/机制可视化 **≠ 人评/像人**；快弦能量/触发/换手、慢弦 norm/slow_mod 是内部机制状态（**P1 场数值不是真实情绪**）；slow+FiLM 仅边界信号、**未人评**；fast 召回是**实验性**（场门控会影响召回：长静置后可能暂时无 facts）；**自言自语音是机制演示与实验，不代表真实意识/情绪/真人**，可能不贴题/重复；**不宣称已稳定记住/稳定拟人/真实情绪/意识**。运行时只推理：无 backward / optimizer.step / 在线反传；单 Qwen 冻结、哈希校验；现有安全护栏保持原样（确定性规则，非临床评估）。

---

## 1. 双击哪里 / 模式一览

| 想做什么 | 双击 / 运行 | 实际参数 |
|---|---|---|
| **试拟人弦·实时（默认）** | 桌面 `C:\Users\Lenovo\OneDrive\Desktop\SurgeMind.lnk`、app `SurgeMind.lnk`、`start_surgemind.bat` | `pythonw -X utf8 main.py --humanlike --humanlike-realtime`（bat 自动加两者；已回读 lnk） |
| 旧 **hybrid**（fast 召回 + 最近原文进 Qwen + slow+FiLM；不跑后台 tick） | `start_surgemind_hybrid.bat` | `--humanlike`（不带 realtime）；也可 `start_surgemind.bat --humanlike` 但默认 bat 会补 realtime，建议直接用 hybrid bat |
| 旧 **经典档**（history+field + 后台手写场自主涨落） | `start_surgemind_classic.bat` | 无 humanlike/string |
| 旧 **弦实验**（旧 --string soft-prefix） | `start_surgemind_string.bat` | `--string` |
| MOCK 试实时（不加载 Qwen） | `start_surgemind.bat --mock` | 后台 tick 真实演进快慢弦；FiLM 不生效（`mock_no_qwen`）；self-talk 生成 `[独白 mock]`；回复 `[mock]` |
| 控制台 / 调参 | `set SURGECHAT_CONSOLE=1` + bat，或 `D:\SurgeMind\.venv\Scripts\python.exe -X utf8 main.py --humanlike --humanlike-realtime …` | 见 §5 |

- `--humanlike-realtime` **隐含** `--humanlike`；与 `--string`、`--classic`、`--humanlike-hybrid` 互斥（中文报错）。`--humanlike-hybrid` 可在 `--config` 打开了 realtime 时强制切回 hybrid。
- 默认会话 `gui_main`（`data/gui_state.json` 已重置为 `null`）；「＋ 新会话」/`--new`/`--conversation` 同旧。**重启续聊**：`coupled_state.json` + `self_talk.jsonl` + `history.jsonl` 由 product 持久化，app 恢复历史（独白记录显示为带「主动 · 自言自语」标记的助手气泡，不显示 user 气泡）；**真实重启续跑本次未验**（mock/product 测试覆盖持久化；见 §8）。
- 真实首次加载：引擎 `load_s=7.967`（含 Qwen + 哈希 + fast/FiLM/实时弦初始化）；**app_start→engine_ready 端到端约 17 s**（19:09:16→19:09:33，含进程启动/导入/lifecycle 准备）；每轮真实约 **1.7–2.2 s**（本次 2.163/1.735/2.154s，首字 0.26–0.28s）；真实独白生成约 1–2 s/条。
- 建议试法：先静置几秒看侧栏 tick/快弦/慢弦变化 → 说「我叫林见夏，今年33岁。」→ 闲聊一句 → 问「你还记得我叫什么名字、今年多大吗？」→ 再静置看 tick/闭环/独白。空状态 3 个 chips 保留。
- 关闭窗口：等当前轮/在途独白收尾 → `engine.close()`（保存 + 哈希前后校验 + 守卫）；**真实本次 hold 自动关闭正常、exit 0**。
- 安全护栏保持原样（product `safety.py` 确定性规则 + 兜底；本次未改、未新增安全规划/UI；真实 3 轮 `crisis=false` 未触发；非临床评估）。

---

## 2. 界面怎么读：实时弦卡 + 弦·独白

顶栏：`● 就绪 · 拟人弦·实时`（+`· MOCK` / `· 后台涨落中` / `· 实时涨落`）；中间：`拟人弦·实时 · tick N · 能量 x.xx`（MOCK 显存 `—`）；右侧徽标：`拟人弦·实时 · 真实 Qwen`（紫）/ `拟人弦·实时 · MOCK 占位`（琥珀）。

右侧「运行状态」面板（实时模式置顶；截图 07/08 可见）：

| 行 | 含义 |
|---|---|
| 模式 / 纯弦上下文 | `拟人弦·实时（纯弦上下文） · profile balanced · behavior3 prompt · raw_history_in_prompt=false · 最近原文进 prompt 0 轮 · 纯弦上下文：只静态 system + 【记忆】+ 当前句（不放最近原文）` + 生成参数（temp .75 / top_p .90 / rep 1.08 / max_new 160） |
| 是否回退 | `否（快慢弦实时正常） · coupled 已加载 · 恢复 tick n · 持久化 是`；若缺 coupled 资产/导入失败：`是 · 实时回落静态 FastRecall（realtime_fallback:…）`，**不冒充实时**（UI/auto JSON 标 `fallback=true`） |
| **快弦（P1 涨落）** | `energy=` 快弦场能量；`幅度 mean/std=`（a_mean/a_std）；`trigger=… → eff …`（P1 原始触发 → 慢弦调制后有效触发）；`换手 swaps=`；`快弦 tick=`（n_ticks）；`attn_peak=`（如引擎给） |
| **慢弦（slow 状态 / β_eff）** | `state_norm=` 持久慢弦状态范数；`energy=`、`change=`（本 tick 变化）、`p_med=`；`tone_signal=`（慢→语气信号 ∈[-1,1]）、`slow_tone_gain=`（默认 0.2）、**`β_eff=`**（本轮实际 FiLM 强度，括号内 base β=.25）。**注意**：这里的慢弦是 P1 持久 SlowBlackbox 状态（state_norm/slow_mod），**不是 FiLM 的 run6 c/z**；c/z 在 FiLM 行 |
| **slow_mod（6 值）** | `gain_a`、`noise_amp`、`med_I`、`attention_temp`、`swap_rate`、`trigger_bias`——持久慢弦→快弦的调制器（慢→快） |
| **闭环 / 回写** | `closed_loop=true/false`（fast→slow 反馈可用 + 回写/持久化生效；空会话未对话/回写前可为 false，如截图 08）；`慢→快 active（applied N / every_tick）· scale`；`快→慢 active（feedback_events N）· applied=N · trigger=…→eff … · swaps=…（Δ…）· Δslow=… · last_role=…`；`回写 user×N / assistant×N`；`turns_fed`；`ticks_since_msg`；`n_ticks`；**`self_msgs_fed=`**；`last_writeback=HH:MM:SS`；`回写落盘=是/否`；`last_mod=gain_a=…/…`（最近一次反馈 6 值）；`chain: user_msg → on_message(user) → coupled message tick → assistant_reply → on_message(assistant, reply) → …` |
| **实时 tick** | `total N`；`cue x / quiet y / med z`；`idle_total`；`last=quiet_idle×1`；`last_recall=HH:MM:SS`；`APP 后台 tick 次数 N`（app 调度次数，含被跳过的尝试）；`调度 ~500ms` |
| **fast 召回 / 门控** | `passed=true/false · used=… · gate=… · field_signal=… · top_k=2 · field_weight=3.0 · block=已注入/未注入 · reason=ok/cooldown/…` + `facts: …`；纯弦下 fast 由持久快慢弦（快弦场 + 慢弦 slow_mod + 场门控）决定是否注入；**长静置/无消息 tick 后 gate 可能不过（block 空），对话/冥想 tick 可恢复**（fast 实测 quiet 60 tick 后 block 空、med 40 tick 恢复 2 facts） |
| **FiLM 语气 / c·z** | `已生效 · β=0.25 → β_eff=0.28397 · L12+L16 · c=… · z=… · 准备 x ms · tone_gain=0.20 · signal=…`；MOCK 下 `未生效 · MOCK 不加载 Qwen（mock_no_qwen）`；β_eff = base β × clip(1 + slow_tone_gain×signal, 0.75, 1.25)，**只调 FiLM 强度**（方向仍 run6 c；不喂慢弦给 FiLM；未训练/OOD） |
| 耗时拆分 | 总 / fast 召回 / tone 准备 / 生成 ms |
| 独白 / 主动开口 | 紧凑显示最新独白（`已生成 N 条 · 最近 [chat·主动] 「…」`）；完整 1–3 条 + 计数/边界在下方 **弦·独白** 卡（侧栏可滚动） |
| 边界 | 实时涨落/机制可视化 ≠ 人评/像人；快弦/慢弦/P1 场数值不是真实情绪；slow+FiLM 仅边界信号、未人评；fast 实验性；self-talk 机制演示/实验；安全护栏确定性规则（非临床） |

**弦·独白（自言自语 / 主动开口）卡**（实时模式构建；位于实时卡下方，侧栏可滚动）：
| 行 | 含义 |
|---|---|
| `self_talk 状态` | `已启用 · mode both · p_speak raw=… → eff=… · 候选 N / 触发 M / events N · 本轮 due? · min_interval 5.0s · 冷却 … · 下次允许 HH:MM:SS · 主动概率 1.0 · self_msgs_fed=N`；未启用显示 `未启用（mode=off…）`；product 未接入显示 `引擎未返回 self_talk 状态` |
| 最近独白（1–3 条） | 每条：`HH:MM:SS [chat·主动·MOCK 或 inner] 「文本」 · p=eff · 候选N`（`inner` 只进此区；`chat` 命中时同时作为助手气泡） |
| 独白计数 / 回写 | `独白 N 条 · inner a · chat/主动 b · 近 n 条已显示 · self_msgs_fed=N · last_writeback=…` |
| 边界 | 机制演示/实验；后台弦→候选→单 Qwen 生成（tick 本身不调 Qwen）；不代表真实意识/情绪/真人；可能不贴题/重复；默认 both；`--self-talk-mode off` 可关；安全护栏仍确定性规则 |

**聊天区**：
- `chat`/`both` 命中 proactive 时，独白作为**助手气泡**追加，meta 标 `HH:MM · 主动 · 自言自语 [· MOCK] · p_speak=… · 候选 N`，下方黄色 notice：`主动开口/自言自语：由后台弦状态触发（机制演示/实验），不代表真实意识或情绪；可能不贴题。` 同时 product 写 `history.jsonl`（`proactive=true, kind="self_talk"`, `user=""`）与 `self_talk.jsonl`；app 刷新侧栏/快照；不重复追加。
- `inner` 模式只进侧栏独白区，**不打断聊天**；`off` 关闭。
- 普通对话轮仍按用户输入回复；独白记录不会让 app 把它当作用户消息（不会触发自动回复）；重启/重新加载时 `_show_history` 把 `proactive/kind=self_talk` 记录显示为带「主动 · 自言自语」标记的助手气泡（无 user 气泡），恢复提示会注明「含 N 条独白/主动开口」。

---

## 3. 后台机制（app 侧实现，全部真实执行，不伪造）

- **持续思考（实时 tick）**：启动就绪后，Tk 定时器按 `tick_ms`（默认/本次 500ms，可 `--realtime-tick-ms` 250–500 等，product 允许范围内）调度；每次触发一个短命 daemon worker：`torch.no_grad()` 下 `engine.autonomous_tick(1)` → `engine.state()` 只读快照 → 结果经队列回 Tk 更新 UI（`APP 后台 tick 次数`、快弦/慢弦/loop/ribbon）。**tick 不调 Qwen、不写 history、不自言自语**（结果 `qwen_called=false, history_written=false`；`self_talk` 只是候选/事件）。**不阻塞 Tk 主线程**（引擎调用/状态读取都在 worker；Tk 只读队列）。
- **互斥/暂停**：`_rt_lock` 串行化 tick worker、`chat_turn` worker（`_turn_worker`）、独白 worker（`_spawn_self_talk`）、`engine.close()`。`_on_send` 置 `_rt_pause_event` + 停定时器；tick worker 在锁内检查 `op=="idle"` 且未暂停，否则跳过；`_on_turn_done`/`_on_turn_error` 清 pause 并重启定时器；重载/新会话/关闭停 timer + 置 pause；close 等 in-flight tick（同一锁）。**tick 不会与 chat_turn 并发**（app 层 + product 引擎内锁双保险）。
- **self-talk worker**：tick 结果 `self_talk.due=true` 时，Tk 只做判定/spawn；`_spawn_self_talk` 另起 daemon worker 在 `_rt_lock` 内调 `engine.generate_self_talk(trigger)`（单 Qwen；mock 下 `[独白 mock]`）；对话中/关闭/切换引擎时跳过（busy → 延后/跳过，不会与 `chat_turn` 并发）；生成期间 tick 暂停，完成后恢复。**tick 本身不调 Qwen**。生成结果：text/proactive/chat/p_speak/candidate/mock/history_written 等；`both` 下 product 固定写 inner 记录并命中 chat（proactive 气泡+历史）；app 追加气泡一次，更新独白区/侧栏/日志/auto 证据；`_st_inflight` 时自动关闭自动测试会延后（不截断在途独白）。
- **持久化**：`data/<state_dir>/<conversation>/coupled_state.json`（快慢弦）；`history.jsonl`（对话 + proactive 独白记录）；`self_talk.jsonl`（全部独白）；`session.json`/`runtime_status` 等 product 管理。纯弦上下文只影响 **Qwen prompt**（system + 记忆 + 当前句），历史仍完整保存、供快慢弦/恢复/档案。
- **fast 门控召回**：纯弦下 fast 由持久快慢弦（快弦场 + slow_mod + gate）决定是否注入；`gate.passed/used/selected` 可见。长静置/无消息 tick 可能让场门控不过（block 空）；对话/冥想 tick 可恢复。这是机制行为，不是“坏了”；如实显示 `no_facts/cooldown` 等 `reason`。
- **重启恢复**：app 重新加载时 `state()` 读取 `coupled.loaded/loaded_from_disk/ticks_restored/n_ticks`、loop 计数、self_talk 计数/最近独白；历史中 proactive 记录重放为带标记助手气泡；真实重启续跑本次未验（见 §8）。

---

## 4. 本次真实 smoke 实测摘要（2026-12-19 19:09:16–19:10:01，唯一一次真实 GUI smoke）

完整表、原文与注意点见 **`logs/realtime_real/REAL_SMOKE_RESULT.md`**；证据 `logs/auto/auto_real_20261219-191001.json`、`logs/selftalk/selftalk_real.json`、`logs/gui/app_20261219-190916_32988.log`、`data/rt_real_state/gui_realtime_real_1/`、`data/rt_real_measured.json`、`screenshots/07_realtime_real.png`、`08_selftalk_real.png`。

- **入口**：`start_surgemind.bat`（默认 `--humanlike --humanlike-realtime`，pythonw）→ 真实 3 轮 + 静置 11s；**smoke 配置（非默认，已记录）**：`--self-talk-mode both --self-talk-min-interval 5 --self-talk-proactive-prob 1.0 --self-talk-trigger-boost 2.0 --auto-start-delay-ms 4500 --auto-hold-ms 11000 --realtime-tick-ms 500`。默认（min 20s / prob .35 / boost 1.5）**不保证** 11s 内出独白。
- **机器**：`load_s=7.967`（端到端约 17s）；exit 0；hash 前后一致 `d88e7e3f…`；guard ok：tracked **5**（3 对话 + 2 独白）/backward 0/grad-enabled 0；全卡 4.714/4.767/4.843GB（total 7.996），峰值 alloc 3.579GB；预算 Qwen 2,274,069,824 + 本产品 13,525,013（fast 2,313,469 + FiLM 942,464 + run6 8,400,640 + P1 slow 1,868,440）= **2,287,594,837 / 3,000,000,000**（`data/rt_real_measured.json`，within=true）；hold 11s 自动关闭正常（19:09:57→19:10:01）；`close.turn_count=5`。
- **纯弦**：3/3 `raw_history_in_prompt=false, kept_history_turns=0, history_in_prompt=false`（prompt 231/230/251 tok）；T3 `facts=["用户今年33岁。","用户叫林见夏。"]`、`gate passed=true used=true selected=[age,name] block_present=true`；T1/T2 `no_facts`（尚无事实）。**T3 回复**：「**记住了，你叫林见夏，今年 33 岁。**刚才没听清吗？这次说清楚点。」——**名字/年龄/主语正确**；但多出「刚才没听清吗？这次说清楚点」的奇怪/略带责备尾句（2B 生成问题，如实记录、不宣称稳定）。
- **FiLM**：3/3 `film_applied=true, reason=applied`；c=3.922/5.165/3.592、z=−.059/1.539/−.483、β=.25、**β_eff=.28397/.27849/.28086**（slow_tone_gain=.2 + tone_signal 生效）；fallback=false 3/3。
- **tick/闭环**：最终 `ticks total=32 (cue 8/quiet 14/med 10)`；快弦 energy 2.065、a_mean/std 1.437/.030、trigger 1.0→eff 1.0、swaps 255、tick_n 32；慢弦 state_norm 1.6455、energy .422、change .834、p_med .047、tone_signal .730、slow_mod=[1.050,1.503,1.030,1.048,1.469,1.807]；loop `closed_loop=true, user×3/assistant×3, self_msgs_fed=2, feedback_events=32, f2s_applied=32, s2f_applied=32, turns_fed=3, ticks_since_last_msg=12`；coupled loaded+persisted（n_ticks=32）；app 后台 tick 21 次；**静置 11s 内 tick 13→32、feedback 15→32、状态持续变化**（07 抓于 hold 中 tick 22）。
- **真实 self-talk**：2 条真实独白均 proactive 气泡+写历史（mock=false）：① 19:09:36「脑子像被轻轻吹过，静得只听见自己的呼吸声。」p_eff=.146/cand=1（T1 前，08 截图）；② 19:09:49「有点想忙，但又觉得还能歇会儿。」p_eff=1.0/cand=19（静置中，07 截图）；`state.self_talk` count=2 inner=2 chat=2 self_msgs_fed=2。两条文本偏短/略空泛，符合 2B 能力限制；不宣称真实意识/情绪。
- **08 截图时 `closed_loop=false`** 是因为尚无用户对话（仅 self 回写）；T1 起 closed_loop=true（07 可见、auto turns 记录）。**07 中 tick 22 与最终 32 的差异**是抓图时刻不同，均真实。
- **product-integrator 的真实 CLI 4 轮**（`product/.../logs/humanlike_real/realtime_cli_stdout.txt`，19:07:44；`realtime_real_smoke_1`）与本 GUI 3 轮相互印证：纯弦、fast 召回/门控、FiLM β_eff、tick/闭环、self-talk 候选/回写；预算口径 product 0.?? 见其报告（本 app 真实 `data/rt_real_measured.json`）。

### MOCK 验证（`tools/verify_all.py`，19:06 首跑通过 + 19:12 最终复跑全 PASS；`logs/tests/verify_all.json`）
- 语法；**单测 29/29**（含 realtime/self-talk flags、互斥、meta、extract_realtime/loop/self_talk、hybrid 强制关闭）；旧 UI 49/49；安全 15/15；humanlike hybrid UI 41/41；**realtime UI 66/66**（`tests/test_realtime_ui.py`：启动静置真 tick 上升、快弦 energy/a_mean/a_std/trigger/swaps、慢弦 state_norm/slow_mod 6/β_eff、3 轮纯弦、kept=0、T3 facts+gate、loop assistant×3、feedback/f2s、tick 持续上涨、无 Qwen/无 history、Tk 心跳、关闭校验；本次 self_talk=off 单测核心）；**selftalk UI 23/23**（`tests/test_selftalk_ui.py`：候选→`generate_self_talk`→`[独白 mock]`→气泡/历史→独白区→self_msgs_fed→继续 tick→普通对话仍正常；smoke 配置 min 1.5s/prob 1.0/boost 2.0 仅测试用）；旧默认 3 轮；humanlike hybrid 3 轮；**realtime mock 3 轮**（`auto_mock_20261219-191225.json`：T3 facts 2、raw_history=false、kept=0、tick 6→21、loop am/um=3、feedback 14、slow_mod/β_eff .27958、coupled、film mock_no_qwen）；**selftalk mock**（`auto_mock_20261219-191247.json`：2 条 `[独白 mock]`、2 个 proactive 气泡事件、self_msgs_fed=2、app ticks 21、ticks 32、close turn_count 5；首轮通过版 `190613` 保留）。
- 旧档回归：`start_surgemind_classic.bat` → mode classic、exit 0、hash 一致；`start_surgemind_string.bat` → mode string、exit 0、hash 一致（此前 18:18 验证，入口脚本保留）。
- 快捷方式回读：桌面 `C:\Users\Lenovo\OneDrive\Desktop\SurgeMind.lnk` 与 app `SurgeMind.lnk`：Target=`pythonw.exe`、Args=`-X utf8 "D:\SurgeMind\app\SurgeChat\main.py" --humanlike --humanlike-realtime`、WorkDir=app、Icon=`assets\icon_wave.ico,0`（`tools/make_shortcut.ps1`；`-Hybrid` 可重建旧 hybrid 参数；未动其他应用）。

---

## 5. 参数在哪改

优先级：product `default.json` 的 `humanlike.realtime.*` / `humanlike.realtime.self_talk.*` → `--humanlike-*` / `--realtime-*` / `--self-talk-*` 命令行覆盖 → `--config` 自定义 JSON → **旧 7 旋钮（GUI 设置）只作用旧 history+field/旧弦，不控制 realtime**。

| 想调什么 | 启动参数（默认入口已自动加 `--humanlike --humanlike-realtime`；直接追加即可） | 默认 / 说明 |
|---|---|---|
| 实时 tick 调度间隔 | `--realtime-tick-ms 500`（建议 250–500） | product 默认 500；app 定时器与 worker 按此调度；太小会增加 CPU/日志，太大“持续思考”感变弱 |
| fast 门控 top-k / 场权重 / slow_mod 强度 | `--realtime-top-k 2`、`--realtime-field-weight 3.0`、`--realtime-slow-mod-scale 1.0` | product 默认 2 / 3.0 / 1.0 |
| 慢→语气增益（β_eff 调制） | `--realtime-slow-tone-gain 0.2` | 默认 .2；**0 = 严格 β=.25**；β_eff=base×clip(1+gain×signal,.75,1.25)，base .25 时范围 [.1875,.3125] |
| 独白/主动开口模式 | `--self-talk-mode both`（`inner` / `chat` / `off`） | 默认 both：独白必记（inner）+ 按概率 chat 气泡/写历史；inner 只进独白区；chat 只主动气泡；off 关闭 |
| 独白最短间隔 | `--self-talk-min-interval 20`（秒） | 默认 20s；冷却内 `due=false`；**smoke 可用 4–6s，但需记录为非默认** |
| 主动气泡概率 | `--self-talk-proactive-prob 0.35` | 默认 .35；候选命中时 chat 概率；1.0=必主动开口（smoke 用，非默认） |
| 触发 boost | `--self-talk-trigger-boost 1.5`（0=native P1；范围 -1–2） | 默认 1.5（product）；空会话默认 boost=0 时 quiet30 0 候选；boost 2.0 空会话约 1–2/30 tick；**只加 trigger_bias，不改 P1 采样/不应期/链预算** |
| 每分钟上限 | `--self-talk-max-per-minute 2` | 默认 2 |
| 拟人档/生成参数 | `--humanlike-profile balanced|calm|warm`、`--humanlike-beta`、`--humanlike-recent-turns`、`--humanlike-temperature`、`--humanlike-max-new-tokens` | 同 hybrid；realtime 下 `recent_turns` 不进 Qwen（纯弦固定不放原文），仅档位/prompt/生成参数等生效 |
| 切回旧 hybrid | `start_surgemind_hybrid.bat` 或 `--humanlike-hybrid` | 强制 `humanlike.enabled=true, realtime=false`；旧 hybrid 行为：最近原文进 Qwen、无后台 tick、无 self-talk |
| 高级配置 | `--config config\my.json` 写 `humanlike.realtime.*`（`tick_interval_ms`、`cue_ticks`、`assistant_quiet_ticks`、`turn_med_ticks`、`idle_ticks`、`quiet_ticks`、`med_ticks`、`persist_every_ticks`、`self_talk.*`） | 键见 `product/surge_chat_v0/config/default.json`；`--config` 不覆盖已保存的旧 GUI 7 旋钮（旧路径） |

示例：
```powershell
# 默认入口 = 实时纯弦 + self-talk both（默认冷却 20s/prob .35/boost 1.5）
start_surgemind.bat

# 更活跃的实时调度 + 更快独白（探索用；非默认；记录配置）
start_surgemind.bat --realtime-tick-ms 300 --self-talk-min-interval 10 --self-talk-proactive-prob 0.6 --self-talk-trigger-boost 1.8

# 只记独白、不主动发聊天（inner 模式）
start_surgemind.bat --self-talk-mode inner

# 关掉自言自语
start_surgemind.bat --self-talk-mode off

# 关掉慢→语气调制（β_eff 恒 .25）
start_surgemind.bat --realtime-slow-tone-gain 0

# 切回旧 hybrid（fast 召回 + 最近原文 + slow+FiLM；无实时 tick/无独白）
start_surgemind_hybrid.bat
```

- **纯弦/self-talk 需要 product 返回对应状态**：app 的 lifecycle worker 校验 `humanlike.realtime` 实际 enabled/present（不静默跑 hybrid 冒充实时）；self-talk 若 product 未提供 `generate_self_talk` 会记 `selftalk_unsupported`，独白区显示“引擎未返回 self_talk 状态/暂无独白”，**不伪造独白**；`--mock` 下也真实 tick/生成（`[独白 mock]`），但 FiLM `mock_no_qwen`。
- 设置弹窗（旧 7 旋钮/档位）仍保留给旧档；不控制实时参数；`--self-talk-*` 仅在 realtime 启用时有效（product 会校验；旧 hybrid/classic 忽略/报错见 product CLI）。

---

## 6. 能力边界（请与用户一起看）

- **机制可视化 ≠ 人评/像人**：快弦能量/触发/换手、慢弦 state_norm/slow_mod、闭环计数都是内部机制状态；**P1 场数值不是真实情绪**；`closed_loop=true` 只表示 fast→slow 反馈/回写/持久化生效，不代表“意识/自我调节成功/像人”。
- **生成质量**：2B 仍会模板/空泛（T1「很有想法、也很稳定的年纪」）、多嘴/不合语境（T3「刚才没听清吗？这次说清楚点」）；纯弦 T3 主语正确（区别于 hybrid 那次「我叫林见夏」）但不能外推为稳定记住。更早细节/长对话不保证；fast 实验性；场门控可能让 facts 暂时为空（长静置/无消息 tick 后），对话/冥想 tick 可恢复。
- **slow+FiLM**：v3a 仅边界信号、未人评、不宣称稳定净增益；β_eff 调制是 experimental、可 `--realtime-slow-tone-gain 0` 关；c/z 方向仍 run6，不把慢弦/β_eff 混称同一 c；未训练/OOD。
- **self-talk**：机制演示/实验；文案可能空泛/重复/不贴题；**默认频率下不保证短时间内出现**（空会话默认 boost=0 时 quiet30 0 候选）；本次真实用短冷却/高概率/boost 2.0（非默认）验证机制；不能据此宣称默认就常主动说话，更不能说代表真实意识/情绪/真人。
- **安全护栏**：仍为原有确定性规则 + 固定兜底，非临床评估；本次未改、未新增安全策略/UI；独白与主动气泡也走现有 harmful-advice 后检（product）；如出现危机表达仍按既有安全流程；紧急情况请拨 120/110 并联系信任的人。
- **运行**：单 Qwen（不加载第二 Qwen）；无训练/LoRA/在线反传；humanlike hybrid/旧弦仍不跑实时 tick；self-talk Qwen 生成仅在 realtime + 启用 + due 时发生（tick 本身不调 Qwen）；无「停止生成/停止独白」按钮；`--mock` 不加载 Qwen、FiLM 不生效、独白为 `[独白 mock]`；未打包/未开源。

---

## 7. 本次改了什么（app 侧；未改 `product/**` / `coupled_string.py` / `tone_film.py`）

- `main.py`：`--humanlike-realtime`、`--humanlike-hybrid`、`--realtime-tick-ms/-top-k/-field-weight/-slow-mod-scale/-slow-tone-gain`、`--self-talk-mode/-min-interval/-proactive-prob/-trigger-boost/-max-per-minute`、`--auto-start-delay-ms`；帮助/边界文案。
- `surgechat/engine_bridge.py`：`--humanlike-realtime` 透传 + cfg 兼容（`humanlike.realtime.enabled`）、`--humanlike-hybrid` 强制关 realtime、与 string/classic/hybrid 互斥中文报错；`meta.realtime/self_talk/humanlike`；`extract_realtime`（live state 优先于 per-turn record；ticks/fast/slow/gate/loop/feedback/coupled/tick）、`extract_loop`（slow→fast / fast→slow / assistant_msgs_fed / self_msgs_fed / β_eff / tone_gain/tone_signal / 回写落盘）、`extract_self_talk`（tick due/last_event/candidates/计数/last_text/last_record/recent）；`_deep_merge` 深拷贝防止 meta 被实时 state 污染；`_ts_num` ISO/数值时间归一；错误映射（realtime/self-talk/hybrid）。
- `surgechat/app.py`：realtime 启动/校验（不静默 hybrid）、**后台 tick worker（daemon + `_rt_lock` + pause/恢复 + close 等锁）**、实时快照/日志/auto 证据（`realtime`、`self_talk`、`self_talk_items/events`、`app_idle_ticks`）；**self-talk 触发/独立 worker/`generate_self_talk`/proactive 气泡（标主动·自言自语+notice）/inner 仅独白区/自动关闭延后**；`_show_history` 独白记录重放；`_on_turn_done`/`_auto_record_turn` 记录 loop/β_eff/写回；`--auto-start-delay-ms`；`_selftalk_items` 合并。
- `surgechat/sidebar.py`：实时弦卡（模式/纯弦/回退/快弦/慢弦/slow_mod/闭环回写/tick/fast 门控/FiLM c·z·β_eff/耗时/独白 brief/边界；替代旧 hybrid 卡）；**弦·独白卡**（状态/最近 1–3 条/计数/边界）；旧场/读出卡在实时下改为快弦与慢弦/闭环说明；`startup` 行、`lat_context` 纯弦说明；`show_loading/error` 实时文案；旧 hybrid 卡保留。
- `surgechat/chat_view.py`：纯弦/实时空态文案与 chips（保留「我叫林见夏，今年 33 岁」等）；meta 显示拟人弦/召回/fallback（不显示旧场 t）。
- `surgechat/composer.py` 边界文案；`surgechat/theme.py` 深色标题栏；`surgechat/settings_dialog.py` 拟人/实时参数说明；`surgechat/__init__.py` 0.3.0。
- 启动器：`start_surgemind.bat` 默认 `--humanlike --humanlike-realtime`；**新增 `start_surgemind_hybrid.bat`**（旧 hybrid `--humanlike`）；`start_surgemind_classic.bat`/`start_surgemind_string.bat` 保留；`tools/make_shortcut.ps1` 默认 realtime 参数 + `-Hybrid`/`-Classic`/`-AppOnly`；app+桌面 `SurgeMind.lnk` 已重建回读（`--humanlike --humanlike-realtime`；同一名称/图标；未动其他应用）。
- 测试：`tests/test_config_store.py`（+realtime/self-talk → **29**）；新增 `tests/test_realtime_ui.py`（66 断言）、`tests/test_selftalk_ui.py`（23 断言）；`tools/verify_all.py`（+realtime UI/self-talk UI/auto realtime/auto self-talk/解析器）；`tests/test_humanlike_ui.py`（旧 hybrid 41）保留。
- 文档/证据：本文件；`logs/realtime_real/REAL_SMOKE_RESULT.md`；`logs/selftalk/selftalk_real.json`；截图为 `screenshots/07_realtime_real.png`、`08_selftalk_real.png`、`07_realtime_mock.png`、`08_selftalk_mock.png`；`README.md`/`REPORT.md`/`HUMANLIKE_V2.md` 顶部更新；auto 结果 `logs/auto/auto_real_20261219-191001.json`、`auto_mock_20261219-190554.json`、`auto_mock_20261219-190613.json` 等；`logs/ui_tests/{realtime,selftalk}_ui_*.json`；`logs/tests/verify_all.json`。

product 侧（product-integrator / fast-scale-v2 完成，只读使用）：`surge_chat/{cli,engine}.py` realtime/self-talk flags + `generate_self_talk`；`surge_string_v2/{realtime_adapter,coupled_string,engine,config}.py` + `assets/coupled/**`；`slow_film.beta_eff`；`state.humanlike.realtime.*`/`state.self_talk`。

---

## 8. 复现命令

```powershell
$py = 'D:\SurgeMind\.venv\Scripts\python.exe'; cd D:\SurgeMind\app\SurgeChat; $env:PYTHONUTF8='1'

# 一键 MOCK 回归（语法 + 29 单测 + 旧 UI + 安全 + hybrid UI + realtime UI + selftalk UI + 旧默认/hybrid/realtime/selftalk auto；约 100s；不加载 Qwen）
& $py -X utf8 tools\verify_all.py

# 单独 realtime UI（真实 Tk + mock；静置 tick、3 轮、纯弦、loop、关闭校验）
& $py -X utf8 tests\test_realtime_ui.py

# 单独 self-talk UI（mock；候选→[独白 mock]→气泡/历史→回写；测试配置 min 1.5s/prob 1.0/boost 2.0，非默认）
& $py -X utf8 tests\test_selftalk_ui.py

# MOCK 实时 + self-talk 3 轮 + 静置（与真实 smoke 同构，不加载 Qwen）
& $py -X utf8 main.py --mock --humanlike --humanlike-realtime --auto-test --auto-turns 3 `
  --auto-start-delay-ms 4500 --auto-hold-ms 9000 --realtime-tick-ms 500 `
  --self-talk-mode both --self-talk-min-interval 5 --self-talk-proactive-prob 1.0 --self-talk-trigger-boost 2.0 `
  --conversation gui_rt_mock_demo --state-dir data\rt_mock_demo_state --logs-dir data\rt_mock_demo_logs --measured-runtime-file data\rt_mock_demo_measured.json

# 真实 GUI（唯一一次已跑；再跑前先 nvidia-smi 确认 GPU 空闲、无其他 Qwen；单 Qwen；约 45–60s）
& $py -X utf8 main.py --humanlike --humanlike-realtime --auto-test --auto-turns 3 `
  --auto-start-delay-ms 4500 --auto-hold-ms 11000 --realtime-tick-ms 500 `
  --self-talk-mode both --self-talk-min-interval 5 --self-talk-proactive-prob 1.0 --self-talk-trigger-boost 2.0 `
  --conversation gui_realtime_real_2 --state-dir data\rt_real2_state --logs-dir data\rt_real2_logs --measured-runtime-file data\rt_real2_measured.json
```

（真实 smoke 建议先让 product CLI smoke 跑完/等 GPU 释放，且避免其他前台窗口抢占导致自动测试 `focus_force` 延迟。）

---

## 9. 未验收 / 后续

- **product 在本次 GUI（19:09:16–19:10:01）之后于 19:09:37 又落了几处兼容性修复**（重复用户问题显式驱动、coupled F1d 候选窗口 8、leading-self ledger 对齐、`fast→slow` 启动显示 ready；详见 product `docs/design/PRODUCT_REALTIME_STRING_2026-12-19.md` / `HUMANLIKE_V2_STATUS.md`）。product-integrator 确认本次 GUI 证据仍有效（行为兼容）；其修复后另跑真实 CLI/probe（4/4 FiLM、纯弦无 raw、重启恢复 ticks 12、tick18 独白并回写、重复问题 facts 命中但回复质量差）。**app 侧无需改动，本次未再跑第二次真实 GUI**；需要时可复用 §8 同命令。
- 更长真实对话（>3 轮）、更多独白（默认频率下自然触发）、真实 inner-only/chat-only/off、真实重启续跑（`coupled_state.json`/self_talk 计数/冷却恢复）、真实模式安全护栏触发、生成中关闭、真实 IME、设置热重载/新会话真实运行。
- 人评：slow+FiLM β_eff 调制效果、纯弦上下文（vs hybrid）对事实/主语/遗忘的影响、self-talk 文案质量与干扰度；当前仅 3 轮 + 2 条独白 + fast 8 条基线观察，**未人评**。
- 默认 self-talk 频率与候选率在真实中的表现（本次用短冷却/高概率/boost 2.0 验证机制；默认频率下空会话可能数十分钟无候选；有历史会话才偶发）。
- fast 门控在长静置/不同主题下的召回稳定性（场涨落→gate→facts），以及手动冥想 tick 的 UI 入口（未加新功能；product 有 med tick 能力）。
- 真实截图 08 中 `closed_loop=false`（尚无对话）与 07 中 tick 22≠最终 32 已解释；独白完整卡在侧栏折叠下方（可滚动；实时卡内有 hl_st_brief 紧凑行，但 08/07 截图未包含完整独白卡）。
- 自动测试偶发延迟（mock 排练一次 69s，疑他人占用前台/CPU；真实运行正常）；若需稳定自动验收可在无人占用时跑或减小 `--auto-start-delay-ms`。
- 旧 hybrid/classic/string 的**真实**回归本次未重跑（mock 回归通过；hybrid 真实 3 轮见 18:17 记录，但那是旧 hybrid 代码路径、非本次 realtime 版）；`--humanlike-hybrid` 强制切回 hybrid 仅单测/mock 验证。
- 仍不打包/不开源（开源前按 README §8 清理权重/路径/日志）；不动 `product/**`、`coupled_string.py`、`tone_film.py`；不训 Qwen、不加载第二 Qwen、不读 test、不做新安全规划。


## 系统托盘（右下角）
- 正常启动（非 `--auto-test`）会创建原生 Windows 托盘图标（`surgechat/tray.py`，无第三方依赖）：图标=极简波浪，tooltip `SurgeMind · 运行中（双击显示，右键菜单）`。
- **点窗口右上角 × = 隐藏到托盘**（不退出）；弦继续在后台涨落/独白/主动开口，进程保留；首次隐藏会有一条托盘提示（若系统通知开启）。
- **双击托盘图标** = 恢复窗口；**右键菜单**：`显示 SurgeMind` / `新建会话` / `退出 SurgeMind`。退出走正常关闭流程（保存会话、校验哈希、停托盘）。
- Windows 11 新托盘图标可能默认收在右下角 `^` 溢出区，可拖出来/在任务栏设置里固定。
- `--no-tray`：不创建托盘（关闭窗口=直接退出）；`--auto-test` 自动不创建托盘，避免自动测试挂起。
- 已验证（mock）：启动托盘成功；关闭窗口→窗口隐藏、进程存活、托盘窗口存在；托盘“显示”→窗口恢复；再次关闭→隐藏；托盘“退出”→exit 0、托盘图标移除。证据：`docs/archive/rebrand_logs_2026-12-19/`（应用日志含 tray_started/hide_to_tray/tray_show/tray_action/exit）与 `screenshots/09_surgeMind_mock.png`（新品牌/新图标界面）。


> **19:45 默认调整（用户：想说就说，仅第一句话前不独白）**：`self_talk.require_user_message=true` 保留；`warmup_s=0`、`min_interval_s=0`、`max_per_minute=0`(不限)、`proactive_prob=1.0`、`trigger_boost=1.5`；P1 不应期/链预算仍自然决定候选。详见 `docs/design/SELFTALK_COLD_START_FIX_2026-12-19.md`。
