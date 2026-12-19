# 更名 / 换标 / 托盘 验证记录（2026-12-19 19:36）

## 名称与显示
- 官方中文名：涌澜之心；英文名 & 界面/快捷方式显示名：**SurgeMind**（用户：“显示英文名吧”）。
- 窗口标题：`SurgeMind`；页头：`Surge Mind`（青色 Mind）；页头副标题：`涌澜之心 · 本地小型对话伙伴 · 总参数 <3B · 运行时无梯度`；欢迎语：`你好，我是 SurgeMind`（小字 `涌澜之心`）；气泡署名 `SurgeMind：`；设置标题 `设置 · SurgeMind`；版本 0.4.0。
- 桌面/应用快捷方式：`SurgeMind.lnk` → `pythonw.exe -X utf8 ...\main.py --humanlike --humanlike-realtime`，图标 `assets\icon_wave.ico`，工作目录 `app\SurgeChat`；旧 `SurgeChat.lnk` 已移除。
- 启动器：`start_surgemind.bat`（默认实时纯弦）、`start_surgemind_hybrid.bat`、`start_surgemind_classic.bat`、`start_surgemind_string.bat`；旧 `start_surgechat*.bat` 删除。内部目录/包名/环境变量保留兼容。
- 截图：`app/SurgeChat/screenshots/09_surgeMind_mock.png`（新页头 `Surge Mind` + 新波浪图标 + 实时弦/独白卡；MOCK 模式，不代表真实生成）。
- 旧截图 01–08 为更名前历史证据，保留在 screenshots/。

## 新图标（极简波浪）
- 生成器 `app/SurgeChat/tools/make_icon.py`（Pillow+numpy，纯几何）；`assets/icon_wave.svg`、`icon_512/256/128/64/32/24/16.png`、`icon_wave.ico`、`icon_wave_preview.png`。
- 设计：夜海蓝圆角方 + 青绿海雾；青→天蓝→靛主波浪 + 紫蓝回声波；右上一颗暖白珠光、左上微光点；无文字。16–256px 均保持波浪轮廓（见 `icon_wave_preview.png`）。

## 托盘（右下角）
- 原生 Win32 `Shell_NotifyIconW`（`surgechat/tray.py`，ctypes，无 pystray/Pillow 依赖）；隐藏消息窗 + 独立线程；动作经队列交给 Tk 线程（不跨线程操作 Tk）。
- 行为：× → 隐藏到托盘（后台 tick/独白继续）；双击托盘 → 显示；右键菜单：显示 SurgeMind / 新建会话 / 退出 SurgeMind；`--no-tray` 可关；`--auto-test` 自动禁用托盘。
- 自动验证（mock）：standalone `TrayIcon.start()` ok、hwnd found、将 WM_COMMAND 1001/1002/1003 入队 show/new_session/quit、stop 后窗口消失；APP 集成：启动窗口可 viewable、WM_CLOSE 后 `IsWindowVisible=False` 且进程存活、tray hwnd 存在；CMD_SHOW 后窗口恢复可见；再次关闭隐藏；CMD_QUIT 后 exit 0、tray 窗口消失；日志含 `tray_started/hide_to_tray/tray_show/tray_action/close_requested/exit`。
- 证据：`docs/archive/rebrand_logs_2026-12-19/gui/`（本次 app 日志）、`docs/archive/rebrand_logs_2026-12-19/auto/`、`screenshots/09_surgeMind_mock.png`。
- 未验：真实 Qwen 下的托盘隐藏期间长时独白/通知、Windows 11 托盘溢出区手动固定（系统行为）、多显示器/DPI 缩放下的托盘图标尺寸；`--no-tray`/新建会话托盘菜单在真实模式下未逐一实测（mock 逻辑已接）。

## 清理
- 更名/托盘测试产生的 app 测试会话/日志已清空；`app/SurgeChat/data/gui_state.json` 重置为 `last_conversation_id: null`；最新测试日志归档在 `docs/archive/rebrand_logs_2026-12-19/`；临时 state 目录已删。
- 注意：旧 `SurgeChat` 名字仍出现在历史文档/旧截图与内部路径（非界面显示）；当前界面/快捷方式/窗口标题均显示 SurgeMind。


## 19:42 追加：图标缓存 & 冷启动独白修复
- 图标改用全新文件名 `icon_wave.ico` 等（旧 `icon.*` 删除）；快捷方式删除重建指向新文件；SHChangeNotify + ie4uinit 刷新；详见 `SELFTALK_COLD_START_FIX_2026-12-19.md`。
- 独白新增冷启动门控（require_user_message=true，用户没说话前不独白）、对话后静默 warmup 8s、trigger_boost 1.5→1.0、randomize_seed=true；详见 `SELFTALK_COLD_START_FIX_2026-12-19.md`。
- 用户旧进程已从托盘正常退出；数据再次清空；需重新双击桌面 SurgeMind 才能加载新代码/新图标。


> **19:45 默认调整（用户：想说就说，仅第一句话前不独白）**：`self_talk.require_user_message=true` 保留；`warmup_s=0`、`min_interval_s=0`、`max_per_minute=0`(不限)、`proactive_prob=1.0`、`trigger_boost=1.5`；P1 不应期/链预算仍自然决定候选。详见 `docs/design/SELFTALK_COLD_START_FIX_2026-12-19.md`。
