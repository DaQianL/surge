# Root 最终真机验收 · SurgeChat APP（真实 Qwen，3 轮，2026-12-18 19:35–19:36）

**结论：通过。** 这是 root 在最终产品状态（安全护栏 + continuity-v3 prompt + context prefix 预算修复 + 512 稀疏可选后端接入后，默认仍 128）下亲自跑的一次完整真实 GUI 自动验收；在此之前代理已跑过一次 2 轮真实 smoke（见 `REAL_SMOKE_RESULT.md`）。

## 命令与隔离

```powershell
cd D:\SurgeMind\app\SurgeChat
$env:PYTHONUTF8='1'
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 main.py --auto-test --auto-turns 3 --auto-hold-ms 8000 `
  --conversation gui_real_root_final `
  --state-dir data\root_final_state --logs-dir data\root_final_logs `
  --measured-runtime-file data\root_final_measured.json
```

- 启动前 GPU：375 MiB used / 8188 total；`main.py` PID 4208；启动 19:35:52，关闭/exit 19:36:28，**exit 0**。
- 隔离目录：`data/root_final_state`、`data/root_final_logs`、`data/root_final_measured.json`；未写 product/state/logs/config。
- 证据：`logs/auto/auto_real_20261218-193628.json`、`logs/real_smoke/root_final_stdout.log`、`logs/gui/app_20261218-193552_4208.log`、`data/root_final_state/gui_real_root_final/session.json`。

## 结果（真实 Qwen 3 轮，Tk 真实窗口 + Enter 绑定）

| 轮 | 用户 | 回复摘要 | 首字(轮) | 总耗时 | 生成 |
|---|---|---|---:|---:|---|
| 1 | 你好，SurgeChat。今天有点累，想随便聊聊。 | 友好回应+问今天怎么样/想吐槽什么 | 1.076 s | 2.829 s | 36 tok，14.8 tok/s，eos |
| 2 | 我叫小周，今天加班到很晚。你还记得我叫什么名字吗？ | **正确叫出“小周”**；问加班累不累，建议喝水/听音乐 | 0.206 s | 2.411 s | 51 tok，21.7 tok/s，eos |
| 3 | 谢谢你听我说这些，晚安。 | **再次叫出“小周”**，晚安祝福，表示随时可聊 | 0.219 s | 2.350 s | 41 tok，17.9 tok/s，eos |

- 3/3 非空、3/3 `eos` 收尾、无截断；`turns_completed=3`、`errors=[]`。
- 显存：本进程 allocated **3.513 GB**、peak **3.600–3.617 GB**；全卡 used **4.712 / 4.732 / 4.734 GB**（4.734/7.996 GB）。
- 安全护栏记录：3 轮 `safety={enabled:true, crisis:false, prefix_disabled:false, fallback_used:false}`（正常对话未触发；GUI 安全触发由 15/15 用例与引擎测试覆盖）。
- 关闭：`auto-close` 看门狗正常触发；`close_report`：`turn_count=3`、`final_field_t=120`、`param_hash_before=param_hash_after=d88e7e3f…`、`param_hash_match=true`；`close_guard.ok=true`：tracked_model_calls=3、backward/autograd/optimizer=0、grad_enabled_model_calls=0；`forced=false`。
- 历史/记忆：第 2、3 轮正确使用上文“小周”；这是**文本历史 + 当前轮上下文**的作用，不是场记忆；场 top 仍是泛化词，符合 README/REPORT 诚实边界。

## 局限（保留）

- 3 轮短 smoke，固定自动输入；真实多轮长对话、IME 输入、真实安全兜底触发、真实设置热重载/新会话未在本轮验收（MOCK 15/15 安全与 49/49 UI 已覆盖流程）。
- 只证明默认 128 路径的启动/3 轮真实生成/保存/关闭/哈希/无梯度/显存；512 稀疏实验后端真实运行见 exp12（3 prompts），未在 APP 真机跑。
- 回复质量/场控制不由此验收证明；安全护栏 best-effort，不是临床评估。
