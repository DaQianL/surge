# 真实 Qwen GUI smoke · 结果（2026-12-18）

**结论：通过（2 轮真实 Qwen 对话 + 真实 `Enter` 绑定 + 关闭保存校验）。** 这是本 APP 唯一一次真实 Qwen smoke；之后未再加载真实权重（避免占用 8GB 卡；也遵守「只跑一次短 smoke」）。

## 运行条件

- 启动前 `nvidia-smi`（18:48:31 左右）：`8188 MiB total, used 391 MiB, free 7566 MiB, util 2%`；无 Qwen/训练 GPU 进程（其他进程是 CPU 的 exp11 评估与桌面程序）。
  - 更早 18:43–18:46 曾检测到其他代理占用 GPU（used 7302→7820 MiB，pid 25628），因此当时未跑；18:48 释放后执行。见同目录历史记录 `GPU_BUSY_before_1848.txt`。
- 启动命令（由 `start_surgechat.bat` 启动，pythonw 无控制台；参数经 bat 透传）：

```powershell
start_surgechat.bat --auto-test --auto-turns 2 --auto-hold-ms 12000 `
  --conversation gui_real_smoke_1 `
  --state-dir D:\SurgeMind\app\SurgeChat\data\real_smoke_state `
  --logs-dir D:\SurgeMind\app\SurgeChat\data\real_smoke_logs `
  --measured-runtime-file D:\SurgeMind\app\SurgeChat\data\real_smoke_measured.json
```

- 隔离目录：`data/real_smoke_state`、`data/real_smoke_logs`、`data/real_smoke_measured.json`；**未写 product/state / product/logs / product/config**。
- 窗口：`SurgeChat`，`1268x846+219+94`；真实模式徽标「真实 Qwen · 本地推理」（绿）。

## 时间线（来自 `logs/gui/app_20261218-184844_11732.log`）

| 时间 | 事件 |
|---|---|
| 18:48:44 | app_start（真实模式，非 MOCK） |
| 18:48:47–18:49:08 | 加载 Qwen3.5-2B 官方权重（冻结，bfloat16，cuda） |
| 18:49:08 | Qwen 文本解码器已加载：1,881,825,088 参数，21.3 s |
| 18:49:08–18:49:19 | 完整参数哈希（前）计算（分片进度）→ `d88e7e3fa625c8918c7d08734dc476b00b5bd49557e50422b205438efafa935a` |
| 18:49:19 | engine_ready（`load_s=21.281`，profile=product，mock=false，恢复 0 轮，场 t=0） |
| 18:49:19 | Turn 1 经真实 `<Return>` 绑定发送（`auto_transport: Enter event_generate binding`） |
| 18:49:28 | Turn 1 完成：总 8.53 s，首字 2.38 s，39 tok，5.45 tok/s，stop=eos，峰值 3.600 GB / 全卡 4.712 GB |
| 18:49:28 | Turn 2 经真实 `<Return>` 绑定发送 |
| 18:49:37 | Turn 2 完成：总 9.01 s，首字 0.31 s，51 tok，6.68 tok/s，stop=eos，峰值 3.608 GB / 全卡 4.732 GB |
| 18:49:37 | `auto_turns_complete` / `auto_hold_start`（hold 12000 ms）；期间 `tools/capture_window.py` 抓到 `screenshots/05_real_smoke.png` |
| 18:50:38–18:50:39 | 因 hold 到时的自动关闭回调未触发（见下），由 `tools/close_window.py` 发送 `WM_CLOSE` 走真实关闭流程 |
| 18:50:39–18:50:50 | `engine.close()`：哈希（后）计算（与 before 相同）→ 一致 ✓；保存场状态/会话 |
| 18:50:51 | close_report + exit 0 + auto result 写入 `logs/auto/auto_real_20261218-185051.json` |

## 真实回复（原文）

**Turn 1**（用户：`你好，SurgeChat。今天有点累，想随便聊聊。`）

> 你好呀！听到你这么说，我也挺想和你一起放松下来的。今天过得怎么样？有没有遇到什么特别想吐槽的事，或者只是想找个地方静静待一会儿的？

**Turn 2**（用户：`我叫小周，今天加班到很晚。你还记得我叫什么名字吗？`）

> 小周，当然记得。你叫我 SurgeChat，就是那个在你电脑本地陪你聊天、倾听的伙伴。
>
> 今天加班累吗？要不要找个舒服的姿势，喝杯温水或者听听轻音乐？我在这儿陪着你呢。

- 2/2 非空；第二轮正确承接「小周」（来自恢复的历史 + 当前轮上下文）。回复由 2B 底座生成，偶有格式/小瑕疵属引擎已知限制；本 smoke 不用于质量评测，也不证明场控制。

## 资源 / 约束证据

- `logs/auto/auto_real_20261218-185051.json`：
  - `mock=false`；`turns_completed=2/2`；`errors=[]`；`exit_code=0`。
  - 每轮 `safety = {enabled:true, crisis:false, prefix_disabled:false, fallback_used:false}`（正常对话未触发安全护栏）。
  - `vram`（轮内）：T1 used 4.712 / 7.996 GB，alloc 3.513 GB，peak 3.600 GB；T2 used 4.732 / 7.996 GB，alloc 3.513 GB，peak 3.608 GB。
  - `close`：`turn_count=2`、`final_field_t=80`、`param_hash_verified=true`、`param_hash_match=true`、`param_hash_before=param_hash_after=d88e7e3fa625c8918c7d08734dc476b00b5bd49557e50422b205438efafa935a`。
  - `close_guard`：`ok=true`、`tracked_model_calls=2`、`backward_calls_blocked=0`、`autograd_grad_calls_blocked=0`、`optimizer_steps_blocked=0`、`grad_enabled_model_calls=0`。
- `data/real_smoke_measured.json`（引擎自动写入）：`conservative_total_params=2,274,069,824 / 3,000,000,000`（`within_budget=true`；官方 Qwen 完整 checkpoint 2,274,069,824 + 本产品 0）；运行时实际加载文本解码器 1,881,825,088；加载后本进程 allocated 3.505 GB / peak 3.506 GB，全卡 used 4.58 / 7.996 GB。
- `data/real_smoke_state/gui_real_smoke_1/session.json`：`profile=product`、`turn_count=2`、`field_t=80`、`param_hash_match=true`、`last_closed_at` 记录；`history.jsonl` 2 条完整记录；场状态文件 40→80 tick 连续。
- `logs/real_smoke/` 最初记录的 GPU 忙证据（18:43–18:46）已重命名为 `GPU_BUSY_before_1848.txt` 作为历史。

## 需要如实记录的异常：hold 到时的自动关闭没有触发

- 在该次真实运行里，`_on_turn_done` 于 18:49:37 记录了 `auto_hold_start` 并调用了 `root.after(12420, _auto_request_close)`；但直到 18:50:38 人工发 `WM_CLOSE`，日志中没有 `auto_request_close` / `close_requested`。窗口保持响应（能立即处理 WM_CLOSE），主线程在 18:50:39 正常进入 `close()` 并在 11.5 s 内完成（哈希计算期间 GPU 正被另一进程满载）。
- 同一 hold 逻辑在 MOCK 下 8 s、12 s、2.5 s 均正常触发（`auto_mock_20261218-184235.json`、`auto_mock_20261218-185211.json` 等），根因未能复现/确定；怀疑与真实运行期间外部 GPU 满载导致的系统/调度抖动或窗口打印交互有关，但不能下结论。
- 处理：已在 `_poll_queue` 增加**基于 `time.time()` 的 hold 到期看门狗**（不依赖 Tk `after` 是否送达），并在 MOCK `--auto-hold-ms 2500` 下复验：`auto_close_scheduled` → `auto_request_close` → `close_requested` → `exit 0`；应用代码改动后重新跑过完整 `tools/verify_all.py`（见最新 `logs/tests/verify_all.json`）。
- 本次真实证据不受影响：两轮回复已生成、关闭走的是完全相同的 `_request_close` → `engine.close()` 路径（exit 0、哈希一致、守卫 ok）；只是「hold 自动关」这一步在该次真实运行里由人工 `WM_CLOSE` 代替。真实运行下看门狗本身未再跑第二次（遵守只跑一次真实 smoke），其逻辑仅在 MOCK 验证。

## 尚未验证 / 下一步建议

- 真实模式下**安全护栏触发**（危急消息 → 关闭场前缀 + 安全回复/兜底）：引擎逻辑由 `tests/test_safety.py` 与 MOCK GUI 测试（`logs/ui_tests/safety_ui_*.json`）覆盖；真实 2B + GUI 的危机路径未在本会话跑（避免额外真实调用；也出于内容审慎）。如需验收，用隔离会话在 GPU 空闲时单轮测试并检查 `record.safety`。
- 真实多轮（>2 轮）/ 长上下文 / 真实生成中关闭窗口 / 真实模式下新会话与设置热重载：MOCK 已覆盖流程；真实只跑了 2 轮 smoke。
- 建议 root 在空闲 GPU 上按 README §6 再跑一次 2–3 轮真实自动测试（或直接手动在 GUI 里聊 3–5 轮）做独立验收；`--auto-hold-ms` 现在有看门狗兜底。
