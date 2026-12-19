# APP 无消息自主涨落（2026-12-18 20:42 已接）

用户口径：**不需要发消息，场自己就能自然涨落**；快慢已随幅度，墙钟节奏可非固定（算力可接受）。

## 已实现（APP + 产品 engine）

- 产品 `ChatEngine.autonomous_tick(n=1)`（product-integrator 实现）：立即推进当前 hand field n 个 `step(ext=None, meditation=True)`；**不调 Qwen、不写 history、不自言自语**；在 NoGrad guard 下；每 `field.autonomous_save_every_ticks`（默认 5）原子保存 field state + session；`chat_turn/meditate/close` 也会 flush pending；`string_core.enabled=true` 时当前 no-op（TODO，避免破坏弦状态）。
- 配置：`field.tick_seconds=0.2`（基准/回退）、`field.autonomous_evolution=true`、`field.autonomous_save_every_ticks=5`；CLI `--no-autonomous`、`--tick-seconds`。
- APP `surgechat/app.py`：`_start_idle_loop/_on_idle_tick` 定时器（Tk `after`），仅在 `op=="idle"` 且非 closing 时跑；用户在 `_on_send` 打断（cancel timer；turn 期间不 tick），`_on_turn_done/_on_turn_error` 恢复；reload/new_session/close/error 停表；每 tick 更新 ribbon `场 t=`，约 1s 刷新 sidebar/state；约 5s 写 `idle_ticks` 日志（含 mean_a/activity/next_delay_s）；`_finish_exit` 取消定时器。Tk 主线程调用前包 `torch.no_grad()`（否则 engine guard 报错）；`auto-test` 默认关掉 idle 保持旧测试 `field_t=120` 确定，`SURGECHAT_AUTO_IDLE=1` 才开（供专项测试）。
- **当前非固定节奏（自适应全局）**：APP 按 `field.autonomous_adaptive`（默认 true）从 `field.mean_a/top_a_mean/speech_p` 计算 activity EMA，下一步墙钟间隔 = `0.05s + (1.0-0.05s)*(1-activity)`（范围 `autonomous_min_tick_seconds=0.05` .. `autonomous_max_tick_seconds=1.0`，可配；`autonomous_adaptive=false` 时退回固定 `tick_seconds`）。**每 tick 内部动力学不变**（幅度/相位本身随幅度变）；这里变的是调用节奏。真正逐 token 时间桶/事件驱动仍未做（见下）。

## Mock 实测（无 GPU、不加载 Qwen）

1. 固定基准 0.2s：`main.py --mock --auto-test --auto-turns 1 --auto-hold-ms 3200 --conversation gui_idle_mock_2042` + `SURGECHAT_AUTO_IDLE=1`（隔离 state/logs）
   - 1 轮后 `场 t=41–43`；静默 3.2s 后 `final_field_t=60`（自动加 17–19 tick）；`turns=1`、`history` 1 轮、`errors=[]`、`exit=0`；无 `idle_tick_error`；关闭参数哈希一致。
2. 自适应 0.05–1.0s：同命令 `gui_idle_adapt_2042`（hold 4.2s）
   - 1 轮后 `field_t=41`；静默 4.2s 后 `final_field_t=54`（加 13 tick；≈0.32s/步，比固定 0.2s 慢，符合空闲自适应）；`turns=1`、`errors=[]`、`exit=0`；无错误。
   - 证据：`app/SurgeChat/logs/tests/idle_mock_2040.log`、`idle_mock_2042.log`、`idle_adapt_2042.log`；app log `app_20261218_*.log` 事件 `idle_evolution_start`/`close_report`；auto result `app/SurgeChat/logs/auto/auto_mock_20261218-203712.json`（2040）与 `auto_mock_20261218-204*.json`（2042）。
3. 旧 auto 测试（无 `SURGECHAT_AUTO_IDLE`）：`verify_all.py` 在改 idle 前后均全绿、`field_t=120` 不变（idle 在 auto 模式默认不启动）。

## 未做 / 下一步

- **逐 token 时间桶/事件驱动**（每个 token 按幅度定下次更新时间；高幅密、低幅疏；~20–50ms 到期桶批量向量更新）：需改 engine/field（按 Δt 部分更新、耦合同步、状态存 last_update/桶相位、重启续 event times），并做 CPU benchmark；当前只做了自适应全局步长。按当前 128/512 规模预计可接受（1–3×），但要实测后定默认。
- `string_core` 模式的自主演化：当前 no-op（弦状态只在轮次更新）；后续给 fast/slow 弦加真实时间推进/遗忘曲线。
- APP 设置面板暴露 `autonomous_evolution`/adaptive 开关（当前读 config/CLI）。
- 人类遗忘曲线与慢 L3：**不接 FSRS/ForgettingL3 公式门控**；按 `HUMAN_FORGETTING_CURVE.md` v2 + `ALIGNMENT_AUDIT_2026-12-18_2046.md`，由低幅→高 swap/重组、幅度-频率、注意力、慢迹自然涌现，Ebbinghaus 只事后对照；exp22 正在做产品场诊断/机制参数扫描。
