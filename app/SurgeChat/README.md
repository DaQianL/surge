# SurgeMind（涌澜之心）桌面端（Tkinter APP 壳）

> **2026-12-19 更名/换标**：软件中文名 **涌澜之心**，英文名/界面显示名 **SurgeMind**。桌面快捷方式、窗口标题、页头、欢迎语显示 **SurgeMind**（中文名仅作副标题/文档名）；图标换为「夜海 + 流动波浪 + 暖珠」极简波浪图标。旧名 SurgeChat 只保留在历史记录和内部路径（`app/SurgeChat/`、`surgechat` 包名、`SURGECHAT_*` 环境变量）以保持兼容。入口：双击桌面 **SurgeMind**。
>

## 系统托盘（右下角）
- 正常启动（非 `--auto-test`）会创建原生 Windows 托盘图标（`surgechat/tray.py`，无第三方依赖）：图标=极简波浪，tooltip `SurgeMind · 运行中（双击显示，右键菜单）`。
- **点窗口右上角 × = 隐藏到托盘**（不退出）；弦继续在后台涨落/独白/主动开口，进程保留；首次隐藏会有一条托盘提示（若系统通知开启）。
- **双击托盘图标** = 恢复窗口；**右键菜单**：`显示 SurgeMind` / `新建会话` / `退出 SurgeMind`。退出走正常关闭流程（保存会话、校验哈希、停托盘）。
- Windows 11 新托盘图标可能默认收在右下角 `^` 溢出区，可拖出来/在任务栏设置里固定。
- `--no-tray`：不创建托盘（关闭窗口=直接退出）；`--auto-test` 自动不创建托盘，避免自动测试挂起。
- 已验证（mock）：启动托盘成功；关闭窗口→窗口隐藏、进程存活、托盘窗口存在；托盘“显示”→窗口恢复；再次关闭→隐藏；托盘“退出”→exit 0、托盘图标移除。证据：`docs/archive/rebrand_logs_2026-12-19/`（应用日志含 tray_started/hide_to_tray/tray_show/tray_action/exit）与 `screenshots/09_surgeMind_mock.png`（新品牌/新图标界面）。

> **本地小型对话伙伴 · 总参数 <3B · 运行时无梯度**
>
> **边界先说清**：这是本地程序，不是真人；场状态只作为 soft-prefix 软偏置影响措辞，**不代表真实情绪或意识**；零训练读出只是 baseline，**不宣称「场控制生成」已成功**。运行时只推理：没有 `backward`、没有 `optimizer.step`、没有在线反传，模型权重冻结并在启动/退出时校验参数哈希。

> **19:10 更新（默认升级为【拟人弦·实时（纯弦上下文）+ 弦·独白】；桌面壳 0.3.0；详见 [REALTIME_STRING_APP.md](REALTIME_STRING_APP.md)）**
>
> 现在**双击桌面 `SurgeMind.lnk` 或 `start_surgemind.bat` 默认进入 `--humanlike --humanlike-realtime`**：① **持续思考**——启动后后台每 ~500ms 调 `engine.autonomous_tick(1)` 真实推进快慢两根弦（专用 daemon worker + 锁；不调 Qwen、不写 history、不自言自语；对话中暂停、结束恢复；无消息也持续涨落）；② **闭环可见**——侧栏实时弦卡显示快弦（energy/a_mean·a_std/trigger→eff/swaps/tick）、慢弦（state_norm/energy/change/p_med/tone_signal/slow_tone_gain/β_eff）、slow_mod 6 值、闭环/回写（closed_loop、慢→快 applied/scale、快→慢 feedback_events/applied/trigger→eff/swaps/Δslow、`user×N/assistant×N`、turns_fed、`self_msgs_fed`、回写落盘、last_mod、chain）、实时 tick（cue/quiet/med/total）、fast 门控/召回 facts、FiLM c·z·β_eff；③ **纯弦上下文**——Qwen prompt 只含静态 behavior3 system + `【记忆】` 召回块 + 当前句，**不放最近原文**（`raw_history_in_prompt=false, kept_history_turns=0`），历史照常保存/恢复；④ **弦·独白/主动开口（self-talk）**——P1 候选命中→`engine.generate_self_talk(trigger)`（单 Qwen，独立 daemon worker 与 chat_turn 互斥；tick 本身不调 Qwen）→独白区显示最近 1–3 条 + 状态/候选/p_speak/计数；`both` 模式命中时作为「主动 · 自言自语」助手气泡追加并写历史；`inner` 只进独白区；`off` 关闭。
>
> **真实 GUI 3 轮 + 静置 11s smoke 已通过**（2026-12-19 19:09:16–19:10:01；默认入口 `start_surgemind.bat`；单 Qwen；`load_s=7.967`、端到端约 17s；exit 0；哈希一致 `d88e7e3f…`；守卫 tracked 5 / backward 0 / grad 0；全卡 4.714–4.843GB；峰值 alloc 3.579GB；预算 2,287,594,837/3B（本产品 13,525,013）；hold 11s 自动关闭正常）：**纯弦 3/3 `raw_history_in_prompt=false, kept_history_turns=0`**；T3 fast `facts=["用户今年33岁。","用户叫林见夏。"]`、`gate passed=true used=true selected=[age,name]`，回复「**记住了，你叫林见夏，今年 33 岁。**刚才没听清吗？这次说清楚点。」（**名字/年龄/主语正确**；但多出「刚才没听清吗？这次说清楚点」的奇怪/略带责备尾句——2B 生成问题，如实记录）；FiLM 3/3 applied、β=.25、**β_eff=.28397/.27849/.28086**、c=3.922/5.165/3.592、z=−.059/1.539/−.483；fallback=false；**ticks 0→32（静置 11s 内 13→32）**、快弦 energy 2.065/trigger 1.0→eff 1.0/swaps 255、慢弦 state_norm 1.6455/tone_signal .730/slow_mod=[1.050,1.503,1.030,1.048,1.469,1.807]、loop `closed_loop=true, user×3/assistant×3, self_msgs_fed=2, feedback_events=32, f2s_applied=32, s2f_applied=32, turns_fed=3`；**2 条真实主动独白**（`mock=false`，均 proactive 气泡+写历史）：「脑子像被轻轻吹过，静得只听见自己的呼吸声。」（p_eff=.146，cand=1，T1 前）、「有点想忙，但又觉得还能歇会儿。」（p_eff=1.0，cand=19，静置中）；state.self_talk count=2 inner=2 chat=2 self_msgs_fed=2；`close.turn_count=5`。
>
> **如实标注**：本次 self-talk 用 **smoke 配置**（`--self-talk-min-interval 5 --self-talk-proactive-prob 1.0 --self-talk-trigger-boost 2.0 --auto-start-delay-ms 4500 --auto-hold-ms 11000 --realtime-tick-ms 500`；**非默认**；默认 min 20s / prob .35 / boost 1.5，空会话默认 boost=0 时 quiet30 0 候选，不保证短时间出现独白）。`08_selftalk_real.png` 抓于首条独白后（尚无用户对话，故卡内 `closed_loop=false`、user/assistant×0、`self_msgs_fed=1`，真实状态不伪称闭环）；`07_realtime_real.png` 抓于 hold 中（tick 22），最终 32，均真实。**不宣称稳定记住/拟人成功/真实情绪/意识**；实时涨落/机制可视化≠人评/像人；P1 场数值不是真实情绪；slow+FiLM 仅边界信号未人评；fast 实验性（场门控可能暂时无 facts）；self-talk 是机制演示/实验，可能不贴题/空泛。完整证据 `logs/realtime_real/REAL_SMOKE_RESULT.md`、`logs/selftalk/selftalk_real.json`、`logs/auto/auto_real_20261219-191001.json`、`data/rt_real_state/gui_realtime_real_1/`、`screenshots/07_realtime_real.png`、`08_selftalk_real.png`。
>
> **MOCK 回归**：`tools/verify_all.py` **11 步全 PASS**（29 单测、旧 UI 49/49、安全 15/15、hybrid UI 41/41、**realtime UI 66/66**、**selftalk UI 23/23**、旧默认/hybrid/realtime/selftalk auto；`logs/tests/verify_all.json`）；旧 `classic`/`string` 入口此前 mock 回归 exit 0。**旧 hybrid**（`--humanlike` 不带 realtime：fast 召回 + 最近原文 + slow+FiLM，无后台 tick/无独白）入口为 **`start_surgemind_hybrid.bat`**（或 `--humanlike-hybrid`）；`start_surgemind_classic.bat` / `start_surgemind_string.bat` 保留。**使用/参数/闭环读法/边界/未验收见 [REALTIME_STRING_APP.md](REALTIME_STRING_APP.md)**；hybrid 历史说明见 [HUMANLIKE_V2.md](HUMANLIKE_V2.md)。
>
> **19:20 更新（拟人弦 v2 默认入口；桌面壳 0.3.0；详见 [HUMANLIKE_V2.md](HUMANLIKE_V2.md)）**
> （历史：18:20–19:09 的默认是 hybrid `--humanlike`；现已升级为上面的实时纯弦 + 独白。以下 hybrid 说明与 18:17 真实截图 06 保留为历史/对照。）
>
> 现在**双击桌面 `SurgeMind.lnk` 或 `start_surgemind.bat` 默认进入 `--humanlike`（拟人弦 v2）**：fast 事实召回（`【记忆】` 块）+ 最近 2–4 轮原文 + slow+FiLM v3a 语气调制（L12+L16，β=0.25）+ behavior3 系拟人 prompt；单实例冻结 Qwen3.5-2B，不训练/不微调/无在线反传；humanlike 下不跑旧手写场、不启动后台 idle tick。旧 `history+field` 用 **`start_surgemind_classic.bat`**，旧 `--string` 用 **`start_surgemind_string.bat`**（`--humanlike` 与 `--string` 互斥，混用会中文报错）；`start_surgemind.bat --string` 会自动不加 `--humanlike`。
>
> **真实 GUI 3 轮 smoke 已通过**（2026-12-19 18:16:47–18:17:30；`start_surgemind.bat` 默认入口；`load_s=10.982`；3/3 真实回复、全部 Enter 绑定；T3 fast 命中 `用户今年33岁。`/`用户叫林见夏。` 并注入 `【记忆】`；slow+FiLM 3/3 `film_applied=true`、β=0.25、c=3.928/5.225/3.920、z=−0.051/1.616/−0.062；fallback=false；全卡 4.689–4.812 GB；峰值 alloc 3.594 GB；预算 2,285,726,397/3,000,000,000；哈希前后一致 `d88e7e3f…`；守卫 tracked 3 / backward 0；exit 0）。**如实记录**：T3 的 2B 回复写成「**我叫**林见夏，今年 33 岁」而非「你叫林见夏」——fast 事实正确、`【记忆】` 已注入，但 **2B 生成把主语说错**（product-integrator 的 CLI 5 轮里 T3 曾说对）；slow+FiLM 仅边界信号、未人评，**不宣称已稳定记住/拟人成功**。完整证据 `logs/humanlike_real/REAL_SMOKE_RESULT.md`；截图 `screenshots/06_humanlike_real.png`（真实）、`06_humanlike_mock.png`（MOCK，修复后 UI）。**截图里「tone 准备 1950ms」是抓图时旧映射把整轮 elapsed 当 prepare（真实 prepare=67.5ms），随后已修复，未重拍真实图**（遵守真实只跑 1 次；详见 REAL_SMOKE_RESULT §4）。
>
> **MOCK 回归**：`tools/verify_all.py` 全 PASS（语法 + 单测 **21/21** + 旧 UI 49/49 + 安全 15/15 + **拟人 UI 41/41** + 旧默认 3 轮 + **`--mock --humanlike` 3 轮**；`logs/tests/verify_all.json`）；旧入口 `classic`/`string` 的 `--mock --auto-test` 也各自 exit 0（`auto_mock_20261219-181827.json` / `-181833.json`）。**参数怎么调、状态怎么读、边界与未验收项全部写进 [HUMANLIKE_V2.md](HUMANLIKE_V2.md)**。
>
> **21:15 更新（弦实验模式 / 自主涨落）**：默认仍是旧 `history+field` 路径；新增 `--string` 实验入口（fast 6 + slow 6 + behavior 策略，**无原文历史进 Qwen**；12 槽），默认关闭。root 真机 2 轮 + 重启实测通过链路（T1 6/16 → T2/T3 12/16、leak=[]、hash/guard/预算、重启续聊），但**问名字两次都答“我不知道”——内容承接未成立**；默认不要用 string 当“已记住”。手写场无消息自主涨落已接（固定 0.2s 基准 + 自适应 0.05–1.0s，后台 tick；`--no-adaptive` 可关自适应；`SURGECHAT_AUTO_IDLE=1` 才在 auto-test 中启）；**弦模式 autonomous_tick 仍 no-op**。详见 `docs/design/APP_STRING_MODE.md`、`APP_IDLE_EVOLUTION.md`、`PRODUCT_REAL_SMOKE_2026-12-18.md`；遗忘/文献见 `ALIGNMENT_AUDIT_2026-12-18_2046.md`。
>
> 桌面壳 **0.3.0**（2026-12-19；上一版 0.2.0 于 12-18）叠在 `product/surge_chat_v0` 引擎之上：只通过 `sys.path` 导入 `surge_chat`、驱动 `ChatEngine`，**不重写模型/场/读出/无梯度守卫/安全护栏**，不复制大块产品代码，也不改写 `product/` 下的文件（测试全部走 app 自己的隔离目录）。
>
> 下面 12-18 的说明保留为历史记录（当时默认是旧 `history+field`；现在默认已是 humanlike v2，旧档入口见上）。

![MOCK 对话截图](screenshots/02_mock_chat.png)

> 上图是 **`--mock` 离线模式**（不加载 Qwen，回复是占位文本，*不代表真实生成*）。
>
> **真实 Qwen 的 GUI smoke 已通过（2026-12-18 18:48–18:51，2 轮）**：GPU 在 18:43–18:46 曾被其他代理占用，18:48 释放后按 lead 要求只跑了 1 次短 smoke（`load_s=21.281`；两轮回复非空、第二轮正确承接「小周」；全卡 4.71–4.73GB / 8GB；参数哈希前后一致 `d88e7e3f…`；守卫 tracked 2 / backward 0；exit 0）。真实截图见 [screenshots/05_real_smoke.png](screenshots/05_real_smoke.png)，证据与一次 hold 自动关闭异常的如实记录见 [REPORT.md](REPORT.md) §5 与 [logs/real_smoke/REAL_SMOKE_RESULT.md](logs/real_smoke/REAL_SMOKE_RESULT.md)。真实只覆盖 2 轮 smoke；更长的真实对话/真实安全护栏触发/真实生成中关闭仍未验收。

---

## 1. 最快启动

在 `D:\SurgeMind\app\SurgeChat\` 下：

| 方式 | 说明 |
|---|---|
| **双击 `start_surgemind.bat`**（推荐；默认拟人弦·实时 + 独白） | 设 `PYTHONUTF8=1`、清 `ELECTRON_RUN_AS_NODE`、`cd` 到 app 目录、用 `D:\SurgeMind\.venv\Scripts\pythonw.exe` 启动（无控制台窗口）；**默认自动加 `--humanlike --humanlike-realtime`**；参数全部透传（`--string`/`--classic` 时不加；`--humanlike` 单独给仍会被 bat 补 realtime，旧 hybrid 请用 `start_surgemind_hybrid.bat`） |
| 双击 `SurgeMind.lnk`（app 内）或桌面 `SurgeMind.lnk` | 已更新为默认实时纯弦：Args=`-X utf8 "D:\SurgeMind\app\SurgeChat\main.py" --humanlike --humanlike-realtime`、图标 `assets\icon_wave.ico`、工作目录 app（`tools\make_shortcut.ps1` 生成并回读；`-Hybrid` 重建旧 hybrid 参数，`-Classic` 旧默认）；只更新 SurgeChat 自身快捷方式，不动别的应用 |
| **切回旧 hybrid / 旧档** | `start_surgemind_hybrid.bat`（旧 hybrid：`--humanlike` 无 realtime，最近原文进 Qwen、无后台 tick、无独白）/ `start_surgemind_classic.bat`（旧 `history+field` + 后台场自主涨落）/ `start_surgemind_string.bat`（旧 `--string` 实验）；或 `start_surgemind.bat --classic` / `--string`（`--humanlike-hybrid` 强制 hybrid） |
| 控制台模式 | `set SURGECHAT_CONSOLE=1` 后运行 `start_surgemind.bat`（仍默认 realtime），或直接 `D:\SurgeMind\.venv\Scripts\python.exe -X utf8 main.py [--humanlike --humanlike-realtime | --humanlike | --classic | --string]` |

```powershell
# 离线 MOCK（不加载 Qwen；实时纯弦+独白：后台 tick 真演进快慢弦、FiLM mock_no_qwen、独白 [独白 mock]、回复 [mock] 占位）
start_surgemind.bat --mock

# 旧 hybrid / 旧经典档 / 旧弦实验
start_surgemind_hybrid.bat --mock
start_surgemind_classic.bat --mock
start_surgemind_string.bat --mock

# 实时纯弦 / 独白常用旋钮（详见 REALTIME_STRING_APP.md §5；默认值就是 product 默认）
start_surgemind.bat --realtime-tick-ms 500 --self-talk-mode both
start_surgemind.bat --self-talk-mode inner      # 只记独白，不主动发聊天
start_surgemind.bat --self-talk-mode off        # 关闭自言自语
start_surgemind.bat --realtime-slow-tone-gain 0 # β_eff 恒 .25（关慢→语气调制）

# 拟人档预设 / 常用旋钮（详见 HUMANLIKE_V2.md §4）
start_surgemind.bat --humanlike-profile calm
start_surgemind.bat --humanlike-beta 0.25 --humanlike-recent-turns 4

# 实验档（场更活跃；仅探索观察；不会自动自言自语）
start_surgemind.bat --profile experimental

# 新开一个 GUI 会话（gui-YYYYMMDD-HHMMSS）
start_surgemind.bat --new

# 指定会话
start_surgemind.bat --conversation gui_main

# 换模型路径（复制示例后改 model.path）
start_surgemind.bat --config config\my_config.json
```

- **日常操作**：`Enter` 发送，`Shift+Enter` 换行（`Ctrl+Enter` 也可发送），或点右侧「发送」；生成中按钮显示「思考中…」，输入框禁用；`Ctrl+N` 新会话、`Ctrl+,` 设置。
- **空回复 / 失败**：空输入会在底部提示；引擎失败会显示中文错误气泡 + 中文错误对话框（显存不足、模型路径、CUDA、守卫拦截、配置错误等有对应提示与建议），本轮不写入历史档案。
- **等待加载**：首次真实加载 Qwen + 参数哈希约 15–35 秒（本 APP 真实 smoke 实测 `load_s=21.281` 秒，含权重加载 21.3 s + 哈希；安静时 CLI 口径约 9–12 秒）；MOCK 约 3–8 秒。加载在后台线程进行，窗口立即可见，进度逐条显示在加载卡片与侧栏里，界面不卡。
- **关闭窗口**：如果正在生成，会先等本轮回复收尾，再调用 `engine.close()`：保存场状态/会话、计算参数哈希（后）并比对、关闭无梯度守卫；随后退出。`close()` 失败（例如哈希不一致）会中文弹窗并写日志。
- **默认会话**：`gui_main`，与 CLI 的 `main` 分开。上次使用过的 GUI 会话记在 `data/gui_state.json`；首次启动/无记录时用 `gui_main`。「＋ 新会话」生成 `gui-YYYYMMDD-HHMMSS`，旧会话仍保留在状态目录里。
- **状态与日志**：默认与 CLI **同一套目录与配置**——`product/surge_chat_v0/state/<会话id>/` 与 `product/surge_chat_v0/logs/`（只新增 `gui_*` 会话，不改 CLI 的 `main` 历史；真实运行会像 CLI 一样自动更新 `state/runtime_status.json` 与 `config/measured_runtime.json`）。app 自己的日志在 `app/SurgeChat/logs/gui/`，设置/界面状态在 `app/SurgeChat/config/gui_overrides.json`、`data/gui_state.json`。
- **环境**：`D:\SurgeMind\.venv\Scripts\python.exe`（torch / transformers / numpy / tkinter；运行时**不需要 Pillow**；Pillow 只在重新生成图标时用工作区自带的 Pillow Python）。
- **引擎位置**：默认按 app 相对位置解析为 `..\..\product\surge_chat_v0`；也可 `--product-root <path>` 或环境变量 `SURGECHAT_PRODUCT_ROOT`。

> 本仓库/目录里的 `data/` 与 `logs/` 是本次自测的隔离数据与证据（MOCK 会话、构建日志），不是产品运行必需；保留或清掉都不影响启动（清掉后自动重建）。

---

## 2. 界面一览

| 区域 | 内容 |
|---|---|
| 顶部 | 自绘图标 + **Surge**Chat 标题 + 副标题「本地小型对话伙伴 · 总参数 <3B · 运行时无梯度」；右侧「＋ 新会话 / 设置 / 隐藏状态」；下方双弦浪形分隔线 |
| 状态条 | 状态（就绪/加载/生成中/失败/MOCK）、会话 id、轮数、模式摘要（拟人弦 v2 下显示「拟人弦 v2 · 召回 N 条 / fast 待命 / 回落 base」；旧默认显示场 t）、显存；右侧档位徽标（PRODUCT / EXPERIMENTAL）与模式徽标（**拟人弦 v2 · 真实 Qwen** 紫色 / **拟人弦 v2 · MOCK 占位** 琥珀；旧档显示真实 Qwen / MOCK / 旧弦实验） |
| 聊天区 | 自绘圆角气泡：用户右/助手左（带 S 头像）；流式逐字更新 + 光标；自动滚到底（用户上翻查看历史时不抢滚动）；首次加载/新会话显示加载卡片（旋转环 + 进度 + 不确定进度条）；空状态欢迎语 + 3 个可点击的开场建议；失败时为中文错误卡片 + 「重试加载」；恢复历史时顶部有「已恢复 N 轮历史」提示；支持右键复制单条/全部对话 |
| 输入区 | 圆角深色输入面板、占位提示、多行输入（3 行可视，内部滚动）、自绘发送按钮；忙碌时显示「思考中…」并禁用；底部保留边界说明「本地程序，不是真人 · 场状态仅作 soft-prefix · 不宣称真实情绪/读出控制」 |
| 右侧「运行状态」面板（可收起） | **拟人弦 v2 下拟人卡置顶**：模式（profile / behavior3 prompt / 最近原文 N 轮 / 不启 idle tick）、是否回退（fallback + reason）、fast 召回（是否命中/命中条数/记忆块注入/耗时/来源/reason）、召回事实、slow c / z、FiLM 语气调制（已生效/未生效 · β · L12+L16 · 准备耗时）、生成参数、耗时拆分、边界；随后会话与引擎、fast 召回细节、slow+FiLM 与耗时、参数预算（含 humanlike 外挂 11,656,573）、无梯度守卫、最近一轮（首字/总耗时/tokens/上下文/显存/安全守卫）、文件与边界。旧档仍显示：会话与引擎 / 涨落场 / 读出与旋钮 / 预算 / 守卫 / 最近一轮 / 文件（拟人卡显示「未启用（经典/旧弦）」）。 |
| 设置弹窗 | 档位切换（product / experimental）+ 7 个常用旋钮 + 说明 + 恢复该档位默认值 + 保存并应用 |

截图（`00–03` 为 2026-12-18 MOCK；`05_real_smoke.png` 为 2026-12-18 真实；`06_humanlike_{real,mock}.png` 为 19:10 之前的 hybrid 版本；**`07_realtime_real.png` / `08_selftalk_real.png` 为 19:10 实时纯弦 + 真实独白（当前默认）**；`07_realtime_mock.png` / `08_selftalk_mock.png` 为实时/独白 MOCK 排练）：
- [加载态](screenshots/00_loading_mock.png)（旋转环 + 进度 + 不确定进度条）
- [空状态欢迎页](screenshots/01_welcome_mock.png)（建议开场可点击）
- [两轮 MOCK 对话 + 状态面板](screenshots/02_mock_chat.png)（输入框已清空；侧栏滚动条可见）
- [设置弹窗](screenshots/03_settings_dialog.png)
- [**真实 Qwen 两轮 smoke**](screenshots/05_real_smoke.png)（真实模式徽标、加载 21.281s、显存 4.732/7.996GB、真实回复；截图时窗口处于 hold 状态，由 `WM_CLOSE` 完成关闭，见 REPORT §5）
- [**拟人弦 v2 真实 3 轮 smoke**](screenshots/06_humanlike_real.png)（默认入口；拟人卡置顶：fast 命中 2 条 + facts + c/z + FiLM 已生效 β=0.25；T3 回复「我叫林见夏」为主语错误，如实保留；截图「tone 准备 1950ms」旧映射见 HUMANLIKE_V2 §3）
- [拟人弦 v2 MOCK 3 轮](screenshots/06_humanlike_mock.png)（MOCK 拟人卡：fast 命中 facts、FiLM `mock_no_qwen` β=0.25、最近原文 4 轮；修复后 UI）
- [**拟人弦·实时 真实 3 轮 + 静置**](screenshots/07_realtime_real.png)（默认入口；纯弦上下文 + 快弦/慢弦/slow_mod/闭环回写/β_eff；T3「你叫林见夏，今年 33 岁」+ 奇怪尾句；第 2 条真实主动独白；抓于 hold 中 tick 22，最终 32）
- [**弦·独白 真实首条主动气泡**](screenshots/08_selftalk_real.png)（T1 前真实独白「脑子像被轻轻吹过…」+「主动 · 自言自语」标记/notice；此时尚无用户对话，卡内 `closed_loop=false`、user/assistant×0、self_msgs_fed=1，真实状态）
- [实时纯弦 MOCK 排练](screenshots/07_realtime_mock.png) / [独白 MOCK 排练](screenshots/08_selftalk_mock.png)（`[独白 mock]`；smoke 短冷却/高概率配置）

> 截图由 `tools/capture_window.py` 用 Win32 `PrintWindow` 只抓取 **本 APP 自己的窗口** 得到（委派会话里 CUA 的 app 授权不可用；没有抓取其他应用或整屏）。标题栏与自绘图标包含在截图里。`05_real_smoke.png` 与 `06_humanlike_real.png` 是真实 Qwen 生成，其余为 MOCK。

### 引擎自带的安全护栏（app 的展示方式）

`product/surge_chat_v0` 在本会话期间新增了确定性的危机安全层（`surge_chat/safety.py`：`safety.enabled` 默认 true；正则识别较明确的自伤/轻生表达，普通「笑死/累死/想死你了」不触发）。GUI 不重写它，只如实呈现：

- 触发时引擎会**关闭场前缀/文本提示、缓冲生成并做安全检查**；不通过则替换为固定安全回复（附 120 / 110 与求助建议）。因此该轮不会逐字流式，而是收尾时一次显示。
- 助手气泡下方会出现琥珀色「安全回复模式…（确定性规则，非临床评估）」提示；侧栏「最近一轮 → 安全守卫」变琥珀色并写明「场前缀已关闭 / 固定兜底已用」；气泡 meta 追加「安全回复模式」。未触发时显示「未触发（确定性规则检查通过；非临床评估）」。
- 这是 best-effort 产品护栏，**不是临床评估、不是心理治疗**；严重情绪困扰请寻求专业帮助或拨打当地急救/心理援助热线（中国大陆急救 120、报警 110）。`--config` 可设 `safety.enabled=false`（不建议产品默认关闭），GUI 设置页不暴露该开关。

---

## 3. 启动参数与配置

### 3.1 命令行参数

| 参数 | 作用 |
|---|---|
| `--mock` | 离线集成：不加载 Qwen，回复带 `[mock]` 占位（**不是真实生成**）；用于无 GPU/UI 验证 |
| `--humanlike` | **启用拟人弦 v2（默认入口自动加）**：fast 事实召回 + slow+FiLM v3a 语气 + behavior3 prompt + 最近 2–4 轮原文；等价 `humanlike.enabled=true`；与 `--string` 互斥 |
| `--classic` | 强制经典模式（旧 `history+field`）；`start_surgemind.bat` 检测到它时不再自动加 `--humanlike`；与 `--humanlike` 不能同时显式给 |
| `--humanlike-profile balanced\|calm\|warm` | 拟人档预设（默认 balanced；calm 更平静短句；warm 更温和） |
| `--humanlike-beta` / `--humanlike-recent-turns` / `--humanlike-temperature` / `--humanlike-max-new-tokens` | 覆盖 slow+FiLM β（默认 .25）/ 最近原文轮数（默认 4）/ 温度（.75）/ 单轮上限（160）；仅 humanlike 生效；详见 HUMANLIKE_V2 §4 |
| **`--humanlike-realtime`** | **实时纯弦（默认入口自动加；隐含 --humanlike）**：快慢弦后台 tick + 纯弦上下文（Qwen 只 system+【记忆】+当前句，不放最近原文）+ fast 门控召回 + slow+FiLM β_eff；与 `--string`/`--classic`/`--humanlike-hybrid` 互斥 |
| `--humanlike-hybrid` | 强制旧 hybrid（`--humanlike` 且 realtime=false；用于 `--config` 打开了 realtime 时切回）；也可直接用 `start_surgemind_hybrid.bat` |
| `--realtime-tick-ms` / `--realtime-top-k` / `--realtime-field-weight` / `--realtime-slow-mod-scale` / `--realtime-slow-tone-gain` | 实时 tick 调度（默认 500ms）/ fast 门控 top-k（2）/ field_weight（3.0）/ slow_mod 强度（1.0）/ 慢→FiLM 强度增益（0.2；0=β 恒 .25）；见 REALTIME_STRING_APP §5 |
| `--self-talk-mode both\|inner\|chat\|off` / `--self-talk-min-interval` / `--self-talk-proactive-prob` / `--self-talk-trigger-boost` / `--self-talk-max-per-minute` | 弦·独白/主动开口：默认 both（独白必记+按概率主动气泡并写历史）/ inner 只记独白/chat 只主动气泡/off 关；默认最短间隔 20s、主动概率 .35、boost 1.5、每分钟上限 2；**真实 smoke 用过 min 5s/prob 1.0/boost 2.0（非默认，见证据）** |
| `--auto-start-delay-ms N` | 自动测试：就绪后等 N ms 再发第一条（默认 650；实时+独白 smoke 用 4500 让首条独白/后台 tick 先发生） |
| `--string` | 旧弦实验模式（fast exp15 + slow exp19 trained + behavior exp18；无历史原文进 Qwen；与 `--humanlike` 互斥；旧档入口 `start_surgemind_string.bat`） |
| `--string-mode string\|history\|none` | D 弦 / A 历史回退 / C 无状态对照（仅 `--string` 生效） |
| `--fast-ckpt` / `--slow-ckpt` / `--behavior-ckpt` / `--behavior-mode` | 覆盖弦模块 ckpt/行为模式（默认产品 `checkpoints/`；`--slow-ckpt checkpoints/slow_l3_untrained.pt` 可回退 gated 0） |
| `--no-adaptive` | 关闭后台场自主演化的自适应步长（退回固定 `field.tick_seconds=0.2`） |
| `--profile product\|experimental` | 启动档位；不传时按 `--config` 的 profile → 已保存的 GUI 档位 → `product` 解析（首次启动） |
| `--conversation ID` | 会话 id（`^[A-Za-z0-9_.-]{1,80}$`）；默认 `gui_main` 或上次使用的 GUI 会话 |
| `--new` | 本次启动新开 `gui-YYYYMMDD-HHMMSS` 会话（忽略 `--conversation` 作为新 id 基名） |
| `--config PATH` | 额外引擎配置 JSON，与 CLI `--config` 同义（优先级见 3.3） |
| `--product-root PATH` | 覆盖 `product/surge_chat_v0` 位置（默认相对 app 解析，或环境变量 `SURGECHAT_PRODUCT_ROOT`） |
| `--state-dir PATH` / `--logs-dir PATH` / `--measured-runtime-file PATH` | 把引擎状态/日志/实测记录改写到指定路径；**自测/隔离用**（见 §6），默认不传 = 与 CLI 同款 product 目录 |
| `--auto-test` / `--auto-turns 1..3` / `--auto-hold-ms N` | 验收/自测：就绪后自动按真实 `Enter` 键绑定发送 1–3 条内置消息，保存关闭，结果写 `logs/auto/`；humanlike 档的内置消息为「我叫林见夏，今年33岁。」→「今天下班有点累，想随便聊聊。」→「你还记得我叫什么名字、今年多大吗？」（旧档仍用原 3 句）；`--auto-hold-ms` 在发完后保持窗口打开供外部截图 |
| `--version` | 版本信息 |

### 3.2 换模型路径

1. 复制 `config\custom_model_path.example.json` 为 `config\my_config.json`；
2. 把 `model.path` 改成你机器上的官方 Qwen3.5-2B 权重目录（默认 `D:\models\qwen3.5-2b-official`；权重**不随 app 分发**）；
3. `start_surgemind.bat --config config\my_config.json`。

也可以（用户自行决定）改 `product/surge_chat_v0/config/default.json` 的 `model.path`，但本 APP 的构建/测试**没有**改它。`--device`、`--max-context-tokens` 等引擎 CLI 专属开关没有在本壳里逐个暴露；需要时写进 `--config` JSON 的对应字段（如 `model.device`、`context.max_context_tokens`）。

### 3.3 优先级（后者覆盖前者）

```text
product/config/default.json
  → profiles[profile].overrides
  → --config 自定义 JSON
  → app/SurgeChat/config/gui_overrides.json 里保存的“与档位默认值不同”的旋钮
  → app 运行期参数（--mock / --state-dir / --logs-dir / --measured-runtime-file / 会话 id）
```

- **首次启动的档位选择**：`--profile` > `--config` 里的 `profile` > `gui_overrides.json` 的 `profile` > `product`。
- 在设置弹窗点「保存并应用」后：`gui_overrides.json` 写入 `profile` 与差异旋钮；若引擎空闲，app 会**自动关闭旧引擎（保存+校验参数哈希）并重载新配置**，历史重新从磁盘恢复；若配置没有变化则只提示、不重载。生成中「设置」按钮禁用，避免边生成边换场/换模型。
- 「新会话」保持当前生效档位与已保存旋钮；重开应用后沿用 `gui_overrides.json`（除非又用 `--profile` 或带 `profile` 的 `--config` 显式覆盖）。
- 不想让 GUI 保存的旋钮覆盖 `--config` 的同名字段：在设置里点「恢复该档位默认值」再保存（差异为空），或删除 `config/gui_overrides.json` 里的对应项。
- `gui_overrides.json` 只保存与所选档位默认值**不同**的旋钮（例如产品档默认 `{}`；实验档改了温度 0.85 则只写 `temperature`），因此不会无故压掉 `--config` 里未改动的字段。

### 3.4 设置弹窗里的 7 个旋钮

| 旋钮（JSON 路径） | 产品默认 | 实验默认 | 范围 | 说明 |
|---|---:|---:|---|---|
| `med_I`（`field.backends.field_real.dynamics.med_I`） | 0.50 | 0.58 | 0–1.2 | 冥想念力；越高越易冥想点火/空闲自燃（实验档仅温和放宽） |
| `sigma_a`（`...dynamics.sigma_a`） | 0.050 | 0.055 | 0–0.10 | 幅度噪声 |
| `drive_strength`（`field.drive_strength`） | 3.0 | 3.3 | 0.5–6.0 | 用户消息推场力度 |
| `top_k`（`readout.top_k`） | 8 | 10 | 4–16（整数） | soft-prefix 取场 top-k |
| `prefix_gain`（`readout.prefix_gain`） | 1.00 | 1.05 | 0–2.0 | soft-prefix 幅度增益 |
| `temperature`（`model.temperature`） | 0.70 | 0.70 | 0.1–1.2 | 采样温度 |
| `max_new_tokens`（`model.max_new_tokens`） | 224 | 224 | 64–512（整数） | 单轮生成硬上限（另有约 96 token 后的句界软停） |

- 界面还显示当前生效的 `drive_ticks/settle_ticks` 等档位差异（实验档为 24/24）。
- **关于 experimental**：它是「温和探索档」——冥想/噪声/软门略放宽，预期场更活跃、更易冥想点火，**仅用于实验/观察，不保证日常稳定**（TUNING.md 有实测口径）。**`idle_self_talk` 在 v0 未实现**：无论哪个档位，都不会自动自言自语、不会在空闲时调用 Qwen；用户每条消息仍直接回复，`p_speak` 只记录/展示、不门控回复。
- 保存格式示例（`config/gui_overrides.json`）：

```json
{
  "schema": 1,
  "profile": "experimental",
  "knobs": {"med_I": 0.55, "temperature": 0.85, "max_new_tokens": 160},
  "note": "...",
  "updated_at": "2026-12-18T18:42:04+08:00"
}
```

- 旋钮的权威范围/手感说明仍以 `product/surge_chat_v0/TUNING.md` 为准；GUI 只暴露 7 个常用项，其余仍走 `--config` / product 配置（本 app 不修改 product 配置）。
- `safety.enabled`、`readout.mode`、`readout.text_hint_enabled`、`field.backends.field_real_v1_512`、`exp6_neural` 等未在 GUI 暴露；需要时用 `--config`（注意 `--readout head` 需要已训练读出头，v0 不附带；默认 `soft_prefix_topk` 零训练 baseline）。

---

## 4. 图标（自绘）

> 主题：深墨/夜蓝圆角方底 + **两道 180° 反相交叠的弦/涌浪**（青蓝 + 紫光）+ **一点亮峰**（青白高光核 + 光环 + 从基线升起的细振幅茎）+ 几粒微光。整条两条弦在方形中交织成类似无穷/双浪的轮廓；16px 下仍能辨认「两股亮线 + 一个亮点」。**没有任何现成图标素材**，全部由 `tools/make_icon.py` 的几何与配色常量生成。

| 文件 | 内容 |
|---|---|
| `assets/icon_wave.svg` | 可读矢量源（与栅格同一套几何/配色；含渐变、模糊滤镜、圆角裁剪、描边与高光层；512×512 viewBox） |
| `assets/icon_wave_512.png` | 512×512 RGBA 栅格母版（4× 超采样 2048→Lanczos 512） |
| `assets/icon_wave.ico` | Windows 多尺寸图标：16/32/48/64/128/256 |
| `assets/icon_{256,128,64,32,16}.png` | 各尺寸 PNG；标题栏/界面用 `icon_64.png`（`iconphoto`），`icon_wave.ico` 用于 `iconbitmap` 与快捷方式 |
| `assets/icon_wave_preview.png` | 16/32/48/64/128/256 放大 QA 对照图 |
| `tools/make_icon.py` | 唯一绘制脚本（Pillow + numpy；含设计常量、注释与 SVG 生成） |

- 关键几何（512 设计坐标）：圆角底板 `(24,24)-(488,488)`、半径 116；底色三段渐变 `#0C1F48 → #081128 → #180D38`；双弦基线 y=298、x∈[86,426]、周期 340、反相；青弦振幅 80（波峰 (171,220) 即亮峰位置；外描边 25、内高光 7.5），紫弦振幅 58（外 22 / 内 6.5）；光环半径 27、白核 19；描边环 4px 青→紫渐变；4× 超采样。
- 重新生成（用带 Pillow 12.3 + numpy 的工作区 Python；不影响 `.venv`）：

```powershell
cd D:\SurgeMind\app\SurgeChat
& 'C:\Users\Lenovo\.dsh\dsh-runtimes\dsh-primary-runtime\dependencies\python\python.exe' tools\make_icon.py
```

- 运行时只用 Tk 内置 PNG/ICO 加载，不依赖 Pillow；`icon_wave.ico` 已嵌入 `start_surgemind.bat` 启动的窗口（标题栏/任务栏）、设置弹窗与 `SurgeMind.lnk`。

---

## 5. 架构（薄封装）

```text
app/SurgeChat/
├─ main.py                    入口：argparse、崩溃兜底（日志 + 原生中文弹窗）、启动 Tk
├─ start_surgemind.bat        一键启动（UTF-8、清 ELECTRON_RUN_AS_NODE、cd、.venv pythonw/console）
├─ SurgeMind.lnk              app 内备用快捷方式（不写桌面）
├─ surgechat/
│  ├─ app.py                  主窗口、队列泵、引擎生命周期（加载/重载/新会话/关闭）、自动自测驱动
│  ├─ engine_bridge.py        定位并导入 product/surge_chat_v0、CLI 同款 make_config、旋钮叠加、中文错误映射
│  ├─ config_store.py         gui_overrides.json / gui_state.json、旋钮规范与校验、档位默认、会话 id
│  ├─ theme.py                夜蓝配色、字体、圆角/阴影绘制、深色标题栏、波浪分隔条
│  ├─ widgets.py              自绘圆角按钮、Pill、细滚动条、ScrollFrame
│  ├─ chat_view.py            Canvas 消息流（气泡/头像/流式光标/空态/加载/错误/复制/自动滚动）
│  ├─ composer.py             圆角输入面板、Enter/Shift+Enter、发送按钮状态、思考中动画
│  ├─ sidebar.py              可折叠运行状态面板（预算条、守卫、场/读出/延迟/显存/安全）
│  └─ settings_dialog.py      模态设置弹窗（档位 + 7 旋钮 + 校验 + 保存）
├─ assets/                    自绘图标 SVG/PNG/ICO + QA 预览
├─ tools/                     make_icon.py、capture_window.py、ui_demo.py、close_window.py、make_shortcut.ps1
├─ tests/                     test_config_store.py、test_ui_flow.py、test_safety_ui.py
├─ config/                    gui_overrides.json（唯一 app 手改设置）、custom_model_path.example.json
├─ data/                      gui_state.json + 自测隔离状态（可删）
├─ logs/                      app 日志、自动自测结果、UI 测试结果、截图/真实验收占位（可删）
├─ screenshots/               4 张 MOCK 截图
├─ README.md / REPORT.md
└─ .gitignore
```

**线程与安全**：Tk 只在主线程访问；`ChatEngine` 的创建、`chat_turn`、`engine.close()` 都在后台线程，主线程用 `queue.Queue` + `after(30ms)` 泵更新。同一时刻只有一个后台操作触碰引擎（`idle / loading / turning / reloading / new_session / closing`）；流式 token 在每次泵里合并后一次重绘。`chat_turn` 在工作线程里额外套 `torch.no_grad()`（无梯度守卫的 `torch.set_grad_enabled(False)` 是线程局部的，引擎仍负责进程级守卫与断言）；无任何反向传播/优化器调用。关闭窗口时若在生成/加载，会等其收尾后再 `close()`，不会硬杀模型。

---

## 6. 自测与验收（本会话实测摘要）

详细数字、失败迭代与证据路径见 [REPORT.md](REPORT.md)。复现命令：

```powershell
$py = 'D:\SurgeMind\.venv\Scripts\python.exe'
cd D:\SurgeMind\app\SurgeChat
$env:PYTHONUTF8 = '1'

# 1) 无窗口配置/校验单测（16 项）
& $py -X utf8 -m unittest discover -s tests -p 'test_config_store.py' -v

# 2) 真实 Tk 窗口 + 自动发送 3 条 MOCK 消息（走 Enter 绑定；隔离到 app/data）
& $py -X utf8 main.py --mock --auto-test --auto-turns 3 --conversation gui_final_mock `
  --state-dir data\final_state --logs-dir data\final_logs --measured-runtime-file data\final_measured.json

# 3) 进程内 UI 流程测试（49 项断言：chip 点击、Shift+Enter、发送按钮、设置保存+重载、侧栏、新会话、关闭）
& $py -X utf8 tests\test_ui_flow.py

# 4) 安全护栏 GUI 测试（15 项断言：危机触发 → 关闭前缀 + 固定兜底 + 气泡/侧栏提示；良性俗语不触发）
& $py -X utf8 tests\test_safety_ui.py

# 5) 一键跑完以上全部 + 语法检查 + 自动 3 轮 MOCK（约 30 s；只 MOCK、不加载 Qwen、不写 product）
& $py -X utf8 tools\verify_all.py
```

本会话结果（汇总见 `logs/tests/verify_all.json`）：

| 测试 | 结果 | 证据 |
|---|---|---|
| 无窗口配置/单元测试 | **21/21 通过**（旧 16 项 + 拟人弦 5 项；`verify_all` 最新 1.7 s） | `logs/tests/verify_all.json` / `logs/tests/verify_*.txt`、`logs/tests/unittest_config_store.txt` |
| `--mock --auto-test --auto-turns 3`（真实 Tk 窗口，Enter 绑定） | **3/3 轮**，exit 0；参数哈希前后一致；守卫 ok：tracked 3 / backward 0 / autograd 0 / optimizer 0 / grad-enabled 0；`gui_final_mock`，场 t=120 | `logs/auto/auto_mock_20261218-184556.json` |
| 2 轮 MOCK + `--auto-hold-ms 8000`（截图用） | exit 0，2/2 轮，哈希一致，守卫 ok；`gui_demo_mock2` | `logs/auto/auto_mock_20261218-184235.json`、`screenshots/02_mock_chat.png` |
| 2 轮 MOCK + `--auto-hold-ms 2500`（hold 看门狗，真实 smoke 异常后补的验证） | `auto_close_scheduled` → `auto_request_close`（2.92 s 后）→ exit 0，2/2 轮，哈希一致 | `logs/auto/auto_mock_20261218-185211.json` |
| 进程内 UI 流程（`tests/test_ui_flow.py`） | **49/49 断言通过**；设置切 experimental + 3 个旋钮 → `gui_overrides.json` 只写差异；重载后历史 3 轮恢复；新会话 `gui-20261218-184545` 1 轮；关闭校验哈希一致、守卫 ok | `logs/ui_tests/ui_flow_20261218-184546.json`、`logs/tests/ui_flow.txt` |
| 安全护栏 GUI（`tests/test_safety_ui.py`） | **15/15 断言通过**；危机消息 → `crisis=true / prefix_disabled=true / fallback_used=true`，回复含 120/110；气泡与侧栏提示出现；良性「累死了/笑死我了」不触发；关闭哈希一致 | `logs/ui_tests/safety_ui_20261218-184535.json`、`logs/tests/safety_ui.txt` |
| 启动器 `start_surgemind.bat`（pythonw，无控制台） | 多次实际启动出窗（MOCK），参数（`--mock --conversation --state-dir ...`）透传成功；`WM_CLOSE` 正常走 `close()` → 日志 `close_report` + `exit` 0 | `logs/gui/app_20261218-183825_18964.log`、`app_20261218-184309_12564.log`、`app_20261218-184601_20884.log` |
| 图标 | 自绘 SVG + 512 PNG + ICO 16→256 + 预览；窗口标题栏/界面/设置弹窗截图可见 | `assets/*`、`screenshots/*` |
| **真实 Qwen GUI smoke**（唯一一次；真实权重） | **通过（2 轮）**：启动前 GPU 391 MB used / 7566 free；`load_s=21.281`；回复非空且第二轮正确叫出「小周」；T1 总 8.53 s / 首字 2.38 s / 39 tok / 5.45 tok/s / 全卡 4.712 GB；T2 总 9.01 s / 首字 0.31 s / 51 tok / 6.68 tok/s / 全卡 4.732 GB；峰值 alloc 3.608 GB；参数哈希前后一致 `d88e7e3f…`；守卫 tracked 2 / backward 0 / grad-enabled 0；exit 0。**注意**：hold 到时的自动关闭在该次未触发，由 `WM_CLOSE` 完成关闭（已补 poll 看门狗并在 MOCK 复验；详见 REPORT §5/§7） | `logs/auto/auto_real_20261218-185051.json`、`data/real_smoke_state/gui_real_smoke_1/session.json`、`data/real_smoke_measured.json`、`screenshots/05_real_smoke.png`、`logs/real_smoke/REAL_SMOKE_RESULT.md` |

**真实 smoke 已跑过两次**：代理 2 轮（`REAL_SMOKE_RESULT.md`，唯一一次早期真机）与 **root 最终 3 轮真机复验**（2026-12-18 19:35–19:36，`logs/real_smoke/ROOT_FINAL_REAL_SMOKE.md`：3/3 eos、正确叫出“小周”、auto-close 看门狗成功、hash 一致、guard tracked=3/backward=0、used 4.71–4.73GB、exit 0）。但仍是短 smoke：更长的真实对话、真实安全护栏触发、真实生成中关闭窗口、真实模式下设置热重载/新会话尚未验收。若想独立复验，请在 `nvidia-smi` 确认 8GB 卡空闲后运行（约 30–60 秒；只加载一个 Qwen，跑完即关）：

```powershell
cd D:\SurgeMind\app\SurgeChat
$env:PYTHONUTF8 = '1'
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 main.py --auto-test --auto-turns 2 --conversation gui_real_smoke_2 `
  --state-dir data\real_smoke_state --logs-dir data\real_smoke_logs --measured-runtime-file data\real_smoke_measured.json
```

检查：`logs/auto/auto_real_*.json`（每轮回复、首字/总耗时、tokens、VRAM、`safety`、`close.param_hash_match`、`close_guard.ok`、`close_guard.tracked_model_calls`）、`data/real_smoke_state/<会话id>/session.json`、`data/real_smoke_logs/sessions/*`、`data/real_smoke_measured.json`。注意复用同一 `--state-dir` 时不同会话 id 互不影响；若沿用 `gui_real_smoke_1` 会续聊并追加轮数。若要通过 GUI 手动验收：`start_surgemind.bat`（不带 `--mock`），看加载卡片→空状态→输入中文→流式回复→状态面板显存/预算/守卫→关闭重开续聊。

### 拟人弦·实时（--humanlike --humanlike-realtime）+ 弦·独白 验证 — 2026-12-19 19:12（最终复跑）

- **MOCK**（`tools/verify_all.py` 19:12 最终复跑 **11 步全 PASS**；`logs/tests/verify_all.json`）：语法；**单测 29/29**；旧 UI 49/49；安全 15/15；hybrid UI 41/41；**realtime UI 66/66**（`tests/test_realtime_ui.py`：启动静置真 tick 增长、快弦 energy/mean·std/trigger/swaps、慢弦 state_norm/slow_mod 6/β_eff、3 轮纯弦 raw_history=false/kept=0、T3 facts+gate、loop assistant×3、feedback/f2s、tick 持续、无 Qwen/history、Tk 心跳、关闭校验）；**selftalk UI 23/23**（`tests/test_selftalk_ui.py`：候选→`generate_self_talk`→`[独白 mock]`→气泡+历史→独白区→self_msgs_fed→继续 tick→普通对话正常；测试配置 min 1.5s/prob 1.0/boost 2.0）；旧默认 3 轮；hybrid 3 轮；**realtime mock 3 轮**（`auto_mock_20261219-191225.json`：raw_history=false、T3 facts 2、loop user/assistant 3、feedback 14、slow_mod/β_eff .27958、tick 6→21、coupled、film mock_no_qwen；首轮通过版 `190554` 保留）；**selftalk mock**（`auto_mock_20261219-191247.json`：2 条 `[独白 mock]`、2 proactive 气泡、self_msgs_fed 2、app ticks 21、tick 32、close turn_count 5；首轮通过版 `190613` 保留）；`logs/auto/`、`logs/ui_tests/{realtime,selftalk}_ui_*.json`。
- **真实**（唯一一次实时 GUI smoke，19:09:16–19:10:01，`start_surgemind.bat` 默认入口 → `--humanlike --humanlike-realtime`，单 Qwen）：`load_s=7.967`（端到端约 17s）；exit 0；hash 一致；guard tracked 5/back 0/grad 0；全卡 4.714–4.843GB、峰值 alloc 3.579GB；预算 2,287,594,837/3B（本产品 13,525,013）；hold 11s 自动关闭；**纯弦 3/3 raw_history=false、kept=0**；T3 facts 2 + gate passed + 主语正确（「你叫林见夏，今年 33 岁」），但多出「刚才没听清吗？这次说清楚点」奇怪尾句；FiLM 3/3 applied、β_eff=.28397/.27849/.28086；**ticks 0→32（静置 13→32）**、快弦 energy 2.065/trigger 1.0/swaps 255、慢弦 state_norm 1.6455/tone_signal .730/slow_mod 6 值、loop closed=true user×3/assistant×3/self_msgs_fed=2/feedback 32/f2s 32；**2 条真实主动独白**（`mock=false`，气泡+历史）：p_eff=.146/cand 1（T1 前）、p_eff=1.0/cand 19（静置中）；close.turn_count=5。**smoke 配置非默认**：`--self-talk-min-interval 5 --self-talk-proactive-prob 1.0 --self-talk-trigger-boost 2.0 --auto-start-delay-ms 4500 --auto-hold-ms 11000 --realtime-tick-ms 500`。完整证据 `logs/realtime_real/REAL_SMOKE_RESULT.md`、`logs/selftalk/selftalk_real.json`、`logs/auto/auto_real_20261219-191001.json`、`data/rt_real_state/gui_realtime_real_1/`、`screenshots/07_realtime_real.png`、`08_selftalk_real.png`。
- 复验：见 `REALTIME_STRING_APP.md` §8；再跑真实前先 `nvidia-smi` 确认单卡空闲并等 product CLI smoke 结束。

### 拟人弦 v2（--humanlike，旧 hybrid）验证 — 2026-12-19 18:20（历史）

- **MOCK**（`tools/verify_all.py` 最新 18:19 全 PASS；`logs/tests/verify_all.json`）：语法；单测 21/21；旧 UI 49/49；安全 15/15；**拟人 UI 41/41**（`logs/ui_tests/humanlike_ui_*.json`）；旧默认 auto 3 轮；**`--mock --humanlike` auto 3 轮**（`logs/auto/auto_mock_20261219-181944.json`：mode=humanlike、T3 facts 2 条 `用户今年33岁。`/`用户叫林见夏。`、`film_applied=false, reason=mock_no_qwen`、fallback=false、hash 一致、守卫 tracked 3；`logs/tests/verify_all_console.txt`）。旧档 `classic`/`string` 入口各自 `--mock --auto-test` 1 轮通过（`auto_mock_20261219-181827.json` / `-181833.json`）。
- **真实**（唯一一次 `--humanlike` 真实 GUI smoke，18:16:47–18:17:30）：`start_surgemind.bat` 默认入口 → `load_s=10.982`；3/3 真实回复全部 Enter 绑定；T3 fast 命中名字+年龄并注入 `【记忆】`；slow+FiLM 3/3 `film_applied=true`、β=0.25、c=3.928/5.225/3.920、z=−0.051/1.616/−0.062；fallback=false；全卡 4.689–4.812GB、峰值 alloc 3.594GB；预算 2,285,726,397/3,000,000,000；哈希一致；守卫 tracked 3/backward 0；hold 14s 自动关闭本次正常触发；exit 0。**T3 回复「我叫林见夏」为主语错误（facts 正确、生成说错）**；详见 [HUMANLIKE_V2.md](HUMANLIKE_V2.md) §3、`logs/humanlike_real/REAL_SMOKE_RESULT.md`、`logs/auto/auto_real_20261219-181730.json`、`screenshots/06_humanlike_real.png`。
- 复验命令：`& $py -X utf8 main.py --humanlike --auto-test --auto-turns 3 --auto-hold-ms 14000 --conversation gui_humanlike_real_2 --state-dir data\hl_real2_state --logs-dir data\hl_real2_logs --measured-runtime-file data\hl_real2_measured.json`（先 `nvidia-smi` 确认卡空闲；单 Qwen；跑完即关）。**再跑真实即第二次，请自行决定是否重拍 `06_humanlike_real.png`（修复后「tone 准备」标签会显示真实 prepare_ms）**。

### 隔离测试（不改 product 目录）

```powershell
# 把状态/日志/实测记录都放进 app 自己的 data/，避免写 product/state、product/logs、product/config/measured_runtime.json
& $py -X utf8 main.py --mock --conversation gui_iso_1 `
  --state-dir data\iso_state --logs-dir data\iso_logs --measured-runtime-file data\iso_measured.json
```

本会话所有自测、截图 demo、UI 流程与自动测试均用隔离目录；`product/surge_chat_v0/state/` 下没有出现任何 `gui_*` 会话目录（只有原有 verify_* / profile_mock / main 等）。注意：**正常启动（不带隔离参数）时**按设计使用与 CLI 相同的 `product/state` 与 `product/logs`，会新增 `state/gui_main/` 等，并像 CLI 一样更新 `state/runtime_status.json` 与 `config/measured_runtime.json`——这是「CLI 同款状态目录」的预期行为，不会改 `main` 会话内容。

---

## 7. 已知限制与未验收项

- **实时纯弦 + 弦·独白只验证了短 smoke（真实 GUI 3 轮 + 静置 11s + 2 条独白；product CLI 4 轮）**：T3 多出奇怪尾句「刚才没听清吗？这次说清楚点」（内容/主语正确但语气不合语境，2B 生成）；self-talk 真实使用了 **非默认 smoke 配置**（min 5s/prob 1.0/boost 2.0，默认 20s/.35/1.5）验证机制，**默认频率下短时间不保证出独白**；默认 boost=0 空会话 quiet30 0 候选。真实重启续跑（coupled_state/self_talk 计数/冷却恢复）、真实 inner/chat/off、长对话、更多独白、真实安全触发、生成中关闭、IME、热重载/新会话未验；实时/独白**未人评**；机制可视化≠人评/像人，P1 场数值不是真实情绪；slow+FiLM 仅边界信号；fast 场门控可能长静置后暂无 facts；08 截图 `closed_loop=false` 因尚无用户对话，07 tick 22 vs 最终 32 为抓图时刻差异；真实 `load≈17s` 与 `rt_real_measured` 预算口径见证据；mock 排练一次自动发送延迟 69s（疑外部真实 CLI 占前台/CPU；真实运行正常，自动测试在他人占用前台时可能延迟）；旧 hybrid/classic/string 真实未重跑（mock 通过）。详见 [REALTIME_STRING_APP.md](REALTIME_STRING_APP.md) §6/§9 与 `logs/realtime_real/REAL_SMOKE_RESULT.md` §6。
- **拟人弦 v2 只验证了短 smoke（真实 GUI 3 轮 + product-integrator CLI 5 轮）**：真实 3 轮里 T3 出现主语错误（「我叫林见夏」而非「你叫」），说明 fast 事实正确 ≠ 2B 稳定会用；fast 召回是实验性的（可能漏/错/串、只取最近 4 轮历史），slow+FiLM v3a 仅边界信号、**未人评**、不宣称稳定净增益；`c/z` 不是情绪真值；不宣称已记住/稳定拟人/真实情绪。真实模式下设置热重载/新会话/长上下文/生成中关闭/安全护栏触发/真实 IME 均未验证（humanlike 下 idle tick 已禁用；旧档仍保留自主涨落）。`06_humanlike_real.png` 的「tone 准备 1950ms」为抓图时旧映射（真实 prepare 67.5ms），随后已修复并 MOCK 复验、未重拍真实图（真实只跑 1 次）。详见 [HUMANLIKE_V2.md](HUMANLIKE_V2.md) §5/§8 与 `logs/humanlike_real/REAL_SMOKE_RESULT.md`。
- **真实 Qwen 的 GUI 只验证了 2 轮短 smoke**（2026-12-18 18:48–18:51）：加载、两轮流式/收尾回复、历史承接、显存读数、参数哈希、守卫与关闭保存均通过（`logs/real_smoke/REAL_SMOKE_RESULT.md`）。**未验证**：真实多轮（>2）/长上下文、真实模式下用户中途关闭（生成中等待）、真实模式下设置热重载与新会话、真实安全护栏触发（危机路径只在 MOCK GUI 与引擎单测覆盖）、真实 IME 中文输入、真实模式下暂停/停止等。该次真实运行的 hold 自动关闭未触发，改由 `WM_CLOSE` 关闭（已加 `time.time()` 轮询看门狗 + daemon 线程队列事件双保险，并在 MOCK 验证；真实模式下兜底未再复测）。
- **未提供用户中途「停止生成」按钮**：引擎的取消语义不完整（通过 `on_text` 抛异常无法中止已启动的 `model.generate`，且会留下内存中已演化的场）；所以生成中只禁用输入并显示「思考中…」；关闭窗口会等本轮收尾再保存退出。若模型极慢，关闭会相应变慢（有 150 s 看门狗兜底并记日志）。
- **DPI/缩放**：Tk 按进程 DPI-unaware 运行（本机 2560×1600 @150% 逻辑 1707×1067）；窗口实际显示会被 Windows 按 150% 缩放，可能略软；`PrintWindow` 截图是 1:1 逻辑像素（1285×878 含标题栏）。未做 per-monitor DPI 适配；在 4K/高缩放屏上布局可能显得偏小或偏大。
- **`experimental` 未重新调稳**：只是产品档的温和放宽（沿用引擎 TUNING 口径）；本 app 未做任何场/生成质量调参，也不宣称实验档更好。2B 模型本身仍可能列清单/加粗/事实错误/前后矛盾，GUI 无法消除。
- **安全护栏是确定性规则 + 固定兜底**，覆盖有限、非临床评估；未做内容审核/未成年人保护；不要当医疗/心理专业建议。
- **设置热重载**只在引擎空闲时自动进行；生成中不能改设置。`--config` 里被 GUI 已保存旋钮覆盖的字段，需要在设置里恢复默认/清覆盖才会重新以 `--config` 为准。
- **不暴露所有引擎旋钮**：`med_theta/med_w/lam/speak_theta/recall_*`、读出模式、后端选择、safety、context 等仍需 `--config`/product 配置；读出头/适配器/LoRA 未训练或未实现（引擎限制）。
- **数据/状态并发**：同一会话不要同时用 CLI 和 GUI 打开（CLI 默认 `main`，GUI 默认 `gui_main`，本身分开；但同卡同时加载两个 Qwen 在 8GB 上可能 OOM；本 app 与 CLI 各自加载自己的权重实例）。不要为此同时启动多份。
- **没有打包成 exe/安装包**：依赖工作区 `.venv`、`product/` 与用户自备 Qwen 权重；bat/lnk 里写的是本机路径 `D:\SurgeMind\.venv\...`。换机器需改 `start_surgemind.bat` / `tools\make_shortcut.ps1` 的 Python 路径并安装依赖。
- `SurgeMind.lnk` 已生成并回读校验目标/参数/图标/工作目录，但**未实际双击它加载真实模型**；真实 smoke 走的是 `start_surgemind.bat`（pythonw 同一入口）。`start_surgemind.bat` 已实际启动验证（MOCK 多次 + 真实 2 轮 1 次）。
- 旧的、在引擎加安全层之前写入的历史记录没有 `safety` 字段，侧栏显示「旧记录无此字段」；不影响对话。
- 未做多语言、主题切换、会话列表管理/删除/重命名、搜索、导出 Markdown、消息编辑/重发、系统托盘、自动更新、代码签名等桌面产品化功能。
- 未做长时稳定性/并发压力/多显示器/其他 Windows 版本测试；真实只跑了短 smoke（12-18 旧档 2 轮+3 轮；12-19 拟人弦 3 轮：总 2.34/1.29/1.96 s、首字 0.99/0.18/0.19 s、全卡 4.69–4.81 GB，均为本机当时口径；机器忙时会明显变慢）。

---

## 8. 开源与打包建议（给下一步）

**开源前不要打包/提交**：

- **Qwen3.5-2B 权重**（~4.5GB，`D:\models\qwen3.5-2b-official`）：不随包分发；README 写明由用户自备并遵守上游许可；`config/custom_model_path.example.json` 只是路径示例。
- **SoulChat 派生的 `data/real_tokens_*`**（研究用途、非商业限制，见 product/NOTICE.md 与 data/README.md）：默认产品运行需要 `real_tokens_v0.npz`；公开仓库应从 product 中移除/替换为合成数据重建脚本，并保留归属说明。**不要**把整个 `product/` 原样公开而忽略许可。
- **`state/`、`logs/`、`config/measured_runtime.json`（product 侧）与本 app 的 `data/`、`logs/`、`screenshots/`**：都是本地证据/运行态，不是发行必需；本 app 的 `data/real_smoke_*` 含一次真实 2 轮测试对话（无敏感内容，但属于运行记录），其余多为 MOCK 测试会话；正式发布仍建议不提交 `data/`、`logs/`，截图可按需挑选。
- 任何第二语言模型、LoRA/读出头权重、密钥、个人路径（bat/lnk 中的 `D:\` 路径、用户名）在公开发布前清理或参数化。
- 为代码加 LICENSE，保留 Qwen 与 SoulChat 的归属/限制说明（见 `product/surge_chat_v0/NOTICE.md`）。本 app 交付物未附带 LICENSE（由项目统一决定）。

**后续打包思路**：

1. 首选 **PyInstaller onedir**（不要把权重打进 exe）：入口 `main.py`；把 `app/SurgeChat/surgechat`、`assets`、`config/gui_overrides.json`、`tools/make_icon.py` 等作为数据/代码打进去；`product/surge_chat_v0/surge_chat` 与 `config/default.json` 也需要打进（`surge_chat` 的 `PRODUCT_ROOT` 由包位置决定，需按冻结后的路径核对 `default_config()`、`field_real` 数据路径与 `state/logs` 目录；建议 frozen 时把默认 state/logs 改到 `%LOCALAPPDATA%\SurgeChat\`，通过 app 启动时传 `--state-dir/--logs-dir` 或改 config 实现，**不要**再改 product 源码）。
2. 权重与受限数据放外部用户目录；首次运行可加「选择权重目录/首次配置」向导（当前未实现，先用 `--config`）。
3. 用 `assets\icon_wave.ico` 作为 exe/安装器/快捷方式图标；快捷方式由安装器或 `tools\make_shortcut.ps1` 生成，勿动其他应用快捷方式。
4. 签名（避免 SmartScreen 未知发布者）、NSIS/Inno Setup/MSIX 均可；安装后做真机四项验收：干净机器双击→窗口→真实中文流式对话→关闭重开续聊/配置保留；并在 8GB 卡上实测显存与关闭哈希校验。
5. 开源时保留本 README/REPORT 的诚实边界：MOCK ≠ 真实生成；不宣称场控制成功/真实情绪；安全护栏不是临床评估；参数预算与无梯度守卫的证据来自引擎自检与日志。

---

## 9. 边界声明（请保留）

- 我是**本地程序，不是真人**；没有真实情绪、意识或生理感受。
- 场状态只作为 soft-prefix 软偏置影响措辞；零训练读出是 baseline，**场控制内容/语气/主动性未被证明**，不宣称「读出控制已成功」。
- 跨轮记得住主要来自历史消息 + 场状态持久化，不是场在「回忆」；也没有实现自然遗忘/长期记忆/摘要。
- 运行时只做推理：无 `backward`、无 `optimizer.step`、无在线反传；冻结权重参数哈希在启动/退出时校验（全部 MOCK 证据一致；唯一一次真实 2 轮 smoke 也一致：`d88e7e3f…` 前后相同、`tracked=2 / backward=0`）。
- 总参数按官方完整 Qwen checkpoint 2,274,069,824 + 本产品外挂 ≤ 725,930,176（**<3B**）保守计；本 shell 自身不加载任何模型参数。
- 安全护栏是确定性的 best-effort 规则 + 固定兜底，**不是临床评估或治疗**；如你或他人有即时危险，请联系身边信任的人并拨打当地急救/报警（中国大陆 120 / 110）。

---

*桌面壳 0.2.0 · 2026-12-18 · 实测与未验收项见 [REPORT.md](REPORT.md)。*


> **19:45 默认调整（用户：想说就说，仅第一句话前不独白）**：`self_talk.require_user_message=true` 保留；`warmup_s=0`、`min_interval_s=0`、`max_per_minute=0`(不限)、`proactive_prob=1.0`、`trigger_boost=1.5`；P1 不应期/链预算仍自然决定候选。详见 `docs/design/SELFTALK_COLD_START_FIX_2026-12-19.md`。
