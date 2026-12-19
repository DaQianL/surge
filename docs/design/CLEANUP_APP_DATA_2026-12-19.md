# APP 使用数据清空记录（2026-12-19 19:27）

> 用户要求：清空 APP 的数据，别留下测试数据影响使用。

## 已清空
- `app/SurgeChat/data/`：全部测试会话目录（rt_real_state、cleanup*、hl_*、ui_*、verify_*、demo_*、string_mock* 等）、测试 measured JSON、旧 `gui_state.json` 全部删除；只重建干净 `gui_state.json`（`last_conversation_id: null`，下次启动新会话 `gui_main`）。
- `app/SurgeChat/logs/`：全部测试日志（auto/gui/tests/humanlike_real/realtime_real/selftalk/real_smoke/ui_tests）清空；**文本证据归档**到 `docs/archive/app_test_logs_2026-12-19/`（保留为失败/验收记录，不再放在 APP 目录里）。
- `app/SurgeChat/config/gui_overrides.json`：重置为默认（profile=product、knobs={}、updated_at=null）。
- 旧产品侧 `product/surge_chat_v0/{state,logs,tests,scripts}` 已在此前清理中删除，无旧会话残留。

## 保留（非用户聊天数据）
- `product/surge_chat_v0/data/`：运行时词表/真实 token 夹具（旧 classic/string 用；不是聊天记录）。
- `app/SurgeChat/screenshots/` 与 `docs/`：验收截图/文本记录（不参与 APP 运行）。
- `product/surge_chat_v0/config/`、`checkpoints/`、`surge_string_v2/assets/`：运行必需资产。

## 验证
- 清空后以默认数据目录跑一次 `--mock --humanlike --humanlike-realtime --auto-test --auto-turns 1`：exit 0、turns=1、errors=[]、hash 一致、正常关闭（干净首启验证）。
- 验证后又清一次：当前 `app/SurgeChat/data/` 只有 84B 的干净 `gui_state.json`；`app/SurgeChat/logs/` 为空；无 python/pythonw 进程；GPU 空闲（~1.4GB 基线）。
- 现在双击桌面 SurgeChat 即为首次使用状态：新会话、无旧聊天/旧独白/旧状态/旧设置。


## 补充清理（19:40，更名/托盘验证后）
- 发现“干净首启/更名/托盘”验证又在产品侧生成了 `product/surge_chat_v0/state/{gui_main,gui_first_run_check,runtime_status*.json}` 与 `logs/sessions/*`，以及 APP `logs/`；已全部清空（`state/`、`logs/` 为空目录），`app/SurgeChat/data/` 仅保留 84B 的干净 `gui_state.json`（`last_conversation_id: null`）。
- `app/SurgeChat/config/gui_overrides.json` 重置为默认（profile=product、knobs={}、timestamp=null；文案更新为涌澜之心/SurgeMind）。
- 测试文本日志归档在 `docs/archive/rebrand_logs_2026-12-19/`；截图保留在 `app/SurgeChat/screenshots/`；均不参与 APP 运行。
- 最终状态：APP data 仅干净 gui_state.json；APP logs 空；product state 空；product logs 空；无 python/pythonw 进程；GPU 空闲（~1.2GB 基线）。下次双击 SurgeMind 即全新会话。
