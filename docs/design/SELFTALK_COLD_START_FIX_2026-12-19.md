# 两个问题的定位与修复（2026-12-19 19:42）

用户反馈：① 桌面快捷方式图标还没改；② 每次清空数据后一打开就自言自语一句话。

## ① 快捷方式图标没变
- 原因：新波浪图标仍写进旧文件名 `assets\icon.ico`；Windows 资源管理器/快捷方式图标缓存按“路径”缓存，旧 `icon.ico` 的缓存被继续显示。
- 修复：图标产物改用**全新文件名** `assets/icon_wave.ico`（以及 `icon_wave_512/256/128/64/32/24/16.png`、`icon_wave.svg`、`icon_wave_preview.png`），删除旧 `icon.*`；APP 全部改为引用新文件名；快捷方式 `SurgeMind.lnk`（桌面+app 内）**删除后重建**，图标指向 `D:\SurgeMind\app\SurgeChat\assets\icon_wave.ico,0`；调用 `SHChangeNotify(SHCNE_ASSOCCHANGED)` + `ie4uinit.exe -show` 刷新外壳缓存。桌面/应用 lnk 回读 IconLocation 指向新文件且存在。
- 如果仍看到旧图标：桌面按 F5 刷新，或退出重登 Windows；不要用之前固定在任务栏/旧 `SurgeChat` 快捷方式（旧入口已删）。当前桌面只有 `SurgeMind.lnk`。

## ② 清空后一打开就自言自语
- 定位（真实用户旧进程日志）：用户 19:36:32 启动的进程加载的是**修复前**代码（冷启动门控代码 19:39:00 才落盘），在没有任何用户消息的情况下，P1 bootstrap 空弦 + 默认 `trigger_boost=1.5` 产生候选；`mode=both` 时 inner 独白一定记录、按 `proactive_prob=.35` 甚至主动发气泡；固定 seed 让每次清空后节奏/句子重复；`min_interval=20s` 只是下限，于是约 19:38:24、19:38:48、19:39:39、19:40:16 连发独白。该会话 history 里只有 3 条 `self_talk`、**没有任何用户消息**。清空数据=重置弦/种子/冷却→重演同一套，所以“每次清空后一打开就一句”。
- 修复（默认生效）：
  1. **冷启动门控** `self_talk.require_user_message=true`：用户至少说过一句话之前，不生成独白、不主动开口；空会话启动保持安静，但弦后台照常 tick。
  2. **对话后静默门控** `self_talk.warmup_s=8.0`：最近一轮 user/assistant 之后至少安静 8 秒，才允许候选触发；你正在聊天时不会插嘴。
  3. **降低默认触发偏向** `trigger_boost: 1.5 → 1.0`（仍只是 trigger_bias 软偏置，不改 P1 采样/不应期/链预算）。
  4. **随机化独白生成 seed** `randomize_seed=true`（混入时间熵），不再每次清空后同一句；候选仍由弦涨落采样，不是定时。
  5. 保留 `min_interval_s=20`、`max_per_minute=2`、`proactive_prob=.35`、`mode=both`；想调整可改 `product/surge_chat_v0/config/default.json` 的 `humanlike.realtime.self_talk`，或启动加 `--self-talk-mode off|inner|chat|both` 等。
- 验证（隔离 mock，未用真实 Qwen）：
  - 冷启动静置 13s：state 有候选事件但 `self_talk_due=false`、无 `self_talk.jsonl`、无独白/主动气泡（修复前同条件会触发）。
  - 自动发送 2 条用户消息后静置 16.5s（默认 warmup 8s / boost 1.0 / cooldown 20s）：生成 1 条 `[独白 mock]`（`self_talk.count=1, user_turns_seen=2, idle_since_turn_s=16.52, warmup_remaining_s=0`）——说明**聊过之后、安静够久，仍会由弦涨落触发**。
  - 真实 Qwen 下新门控未重跑（逻辑与 mock 同一 `self_talk_snapshot.due`，但真实回复质量另说）；用户重新打开后应先验证：不聊天静置 → 不应有独白；聊几句后静置 ~10–20s → 可能有意念/主动开口。
- 处理现场：用户旧进程（19:36 启动、旧代码、窗口曾被测试误触收进托盘）已通过托盘“退出 SurgeMind”在 19:41:25 正常关闭（exit 0）；随后 APP/产品 state/logs/data 再次清空（`gui_state` 复位）。文档：`docs/design/CLEANUP_APP_DATA_2026-12-19.md`、`REBRAND_VERIFY_2026-12-19.md`、本文件；日志文本在 `docs/archive/selftalk_fix_logs_2026-12-19/`。


## 19:45 追加：按用户要求“把限制解除，想说就说，但第一句话前不要自言自语”
唯一保留：`require_user_message=true`（新会话/清空后，用户还没说第一句话前不独白、不主动开口）。
其余默认限制已解除（`config/default.json` → `humanlike.realtime.self_talk`）：
- `warmup_s: 8.0 → 0.0`（对话后不再要求安静 8 秒）；
- `min_interval_s: 20.0 → 0.0`（无额外冷却）；
- `max_per_minute: 2 → 0`（0=不限次数；loader 已允许 0，不再钳到 1）；
- `proactive_prob: 0.35 → 1.0`（候选命中即主动气泡+独白，不再只 35%）；
- `trigger_boost: 1.0 → 1.5`（恢复原默认偏向；仍只是 trigger_bias 软偏置）；
- `randomize_seed=true` 保留（每次生成不重复同一句）；`mode=both`。
**仍存在的自然节流**：P1 自身的 `refractory` 不应期、`chain_budget` 链预算与候选采样（这是弦的机制，不是外层限制）；因此不是“每个 tick 都说”，而是“场想说了就采样命中并开口”。
验证（隔离 mock）：
- 冷启动无消息 9s：`self_talk.jsonl` 不存在、无独白（门控生效）；正常关闭 exit 0。
- 自动发 2 条用户消息后 12s（max_per_minute=0 已生效）：1 条 `[独白 mock]`，proactive/chat=true；state `max_per_minute=0, min_interval_s=0.0, warmup_s=0.0, proactive_prob=1.0, trigger_boost=1.5, require_user_message=true`；errors=[]。
- 说明：本轮只做 mock 验证；真实 Qwen 下需用户重启后试；默认候选节奏由弦决定，可能很快冒出、也可能等一会儿；若觉得太密/太稀，可改 `self_talk` 数值或启动 `--self-talk-mode off|inner|chat`。
测试数据已再次清空：APP data 仅干净 gui_state；APP logs、product state/logs 为空；无进程。
