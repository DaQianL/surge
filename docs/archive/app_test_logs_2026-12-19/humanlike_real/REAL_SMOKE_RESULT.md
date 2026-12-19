# 拟人弦 v2（--humanlike）真实 Qwen GUI smoke · 结果

- 时间：2026-12-19 18:16:47 – 18:17:30（+08:00）
- 入口：**双击默认入口等价命令** `start_surgechat.bat --auto-test --auto-turns 3 --auto-hold-ms 14000 --conversation gui_humanlike_real_1 ...`（`start_surgechat.bat` 自动加 `--humanlike`，pythonw 无控制台）
- 版本：桌面壳 0.3.0；product 引擎为 2026-12-19 18:13–18:15 的 humanlike 集成版（fast 2,313,469 + FiLM 942,464 + run6 8,400,640 = 外挂 11,656,573；保守总计 2,285,726,397 / 3,000,000,000）
- 隔离目录：`data/hl_real_state`、`data/hl_real_logs`、`data/hl_real_measured.json`（未写 product 的 state/logs/config）
- GPU：启动前 `nvidia-smi` 8188 MiB total / used 1371 MiB / free 6586 MiB，无 python GPU 进程；product-integrator 的 CLI 真实 5 轮已退出。运行期间为**本 app 单 Qwen**（本会话唯一一次真实 GUI smoke）。
- 结果：**通过（3/3 轮真实回复；exit 0；哈希一致；守卫 ok；本轮 hold 自动关闭正常触发）**。同时如实记录 1 个模型侧措辞错误（见 §3）与 1 个截图时机标签问题（见 §4）。

## 1. 机器证据

| 项 | 值 | 来源 |
|---|---|---|
| 加载 | `load_s=10.982`（含 Qwen 权重加载 + 完整参数哈希前 + fast/FiLM 模块准备）；app_start 18:16:47 → engine_ready 18:17:04 | `logs/gui/app_20261219-181647_18020.log`、auto_real JSON |
| 窗口 | `SurgeChat`，`1268x846+219+94`；`app_version=0.3.0`；真实模式徽标「拟人弦 v2 · 真实 Qwen」 | `logs/auto/auto_real_20261219-181730.json`、截图 |
| 参数哈希 | 前/后均 `d88e7e3fa625c8918c7d08734dc476b00b5bd49557e50422b205438efafa935a`，`param_hash_match=true`、`verified=true` | 同上、`data/hl_real_state/gui_humanlike_real_1/session.json` |
| 无梯度守卫 | `ok=true`：tracked 3、backward 0、autograd.grad 0、optimizer.step 0、grad-enabled 0 | auto_real `close_guard` |
| 参数预算 | Qwen 2,274,069,824（冻结；实际加载文本解码器 1,881,825,088）+ 本产品 11,656,573（`extra.humanlike` = fast 2,313,469 + FiLM 942,464 + run6 8,400,640）= **2,285,726,397 / 3,000,000,000**，`within_budget=true` | `data/hl_real_measured.json` |
| 显存（加载后） | 本进程 alloc 3.509 GB / peak 3.509 GB；全卡 used 4.582 / 7.996 GB | `data/hl_real_measured.json` |
| 显存（轮内） | T1 used 4.689 GB / peak alloc 3.577；T2 used 4.740 / peak 3.587；T3 used 4.812 / peak 3.594 | auto_real `turns[].vram` |
| 关闭 | `auto_hold_start 18:17:12`（hold 14000ms）→ `auto_request_close 18:17:26`（`auto_close_scheduled delay=14.42`；**本次自动关闭正常触发，未用人工 WM_CLOSE**）→ `close_report 18:17:30` → `exit 0`；turn_count 3；backend humanlike；final_field_t 0（humanlike 无旧场） | 应用日志、auto_real `close` |
| 发送方式 | 3/3 轮真实 `<Return>` 键绑定（`auto_transport: Enter event_generate binding` ×3，0 fallback） | auto_real `events` |
| 安全护栏 | 3 轮 `safety.crisis=false`（正常对话未触发；现有确定性护栏保持原样，本次未改、未新增安全 UI/规划） | 各轮 record |
| 文件 | 真实记录 `data/hl_real_state/gui_humanlike_real_1/history.jsonl`、`session.json`；引擎日志 `data/hl_real_logs/sessions/gui_humanlike_real_1_chat_20261219-181704_18020.*`；应用日志 `logs/gui/app_20261219-181647_18020.log`；auto 结果 `logs/auto/auto_real_20261219-181730.json` | — |

## 2. 三轮真实对话与拟人弦字段

| 轮 | 用户输入 | 真实回复（原文） | 生成/耗时 | fast 召回 | slow c / z / FiLM | fallback |
|---|---|---|---|---|---|---|
| T1 | 我叫林见夏，今年33岁。 | 你好，林见夏。33 岁，想聊聊什么？是想最近有什么烦心事，还是单纯想找人唠唠家常？ | 32 tok；总 **2.338 s**；首字 0.990 s；18.95 tok/s；eos；prompt 231 / gen 32 / total 263；kept_history 0 | `used=false, n=0, reason=empty_history`（首轮尚无历史，符合预期） | `film_applied=true, reason=applied`；c=3.928，z=−0.051；β=0.25；L12+L16；prepare 630.0 ms | false |
| T2 | 今天下班有点累，想随便聊聊。 | 行，下班累确实需要放空。今天过得怎么样？有没有特别想分享的事，还是只想静静待着？ | 27 tok；总 **1.293 s**；首字 0.179 s；22.34 tok/s；eos；prompt 279 / gen 27 / total 306；kept_history 1 | `used=false, n=0, reason=no_facts`（普通闲聊不注入） | `film_applied=true, reason=applied`；c=5.225，z=1.616；β=0.25；prepare 61.4 ms | false |
| T3 | 你还记得我叫什么名字、今年多大吗？ | 记得。**我叫林见夏，今年 33 岁。**你最近有没有特别想问我的事？比如生活里的小烦恼，或者只是想找个地方散散步、听听故事？ | 42 tok；总 **1.964 s**；首字 0.186 s；22.33 tok/s；eos；prompt 343 / gen 42 / total 385；kept_history 2 | `used=true, n=2, block_present=true, elapsed 12.7 ms, source=fast_recall_v2`；facts=**["用户今年33岁。", "用户叫林见夏。"]**；`memory_block_present=true` | `film_applied=true, reason=applied`；c=3.920，z=−0.062；β=0.25；L12+L16；prepare 67.5 ms | false |

- 每轮 `record["humanlike"]` 都有 `mode="humanlike"`, `mode_label="拟人弦 v2"`, `profile="balanced"`, `prompt_style="behavior3"`, `recent_turns=4`, `recent_turns_used=0/1/2`, `fallback=false`, `fallback_reason=null`；`slow_film.hooks_active_during_generate=true`；`record["backend"]="humanlike"`, `record["mode"]="humanlike"`；兼容键 `field.name="humanlike"`, `readout.mode="humanlike"`（无旧 soft-prefix 场词）。
- 生成参数（`generation_params`）：temperature 0.75、top_p 0.90、repetition_penalty 1.08、max_new_tokens 160、句界软停开启；`stop_reason=eos` 3/3。
- `recent_turns` 原文：kept_history 0→1→2（最近 4 轮上限内）；T3 的 `【记忆】` 块确实包含两条 fast facts 并注入 prompt（`block_present=true`）。
- **能力边界**：fast 召回事实本身正确（名字+年龄两条都命中并进入 `【记忆】` 块）；但 T3 2B 回复写成「**我叫**林见夏」而非「你叫林见夏」——**内容召回到了，但主语归属被 2B 生成说错**。这属于 2B 生成/整合层的真实错误，不是 fast 未召回；product-integrator 的 CLI 5 轮里 T3 曾正确说「你叫林见夏」，说明该错误不稳定存在。**因此不能宣称“已稳定记住/拟人成功”**；如实记录。

## 3. 与 product-integrator CLI 真实 5 轮的关系

- product-integrator 先跑了 CLI `--humanlike` 真实 5 轮（`logs/humanlike_real/`，见其报告）：T1–T5 全部 `film_applied=true`、c=3.733/2.962/3.264/3.117/4.221、z=−0.30/−1.29/−0.91/−1.09/+0.32；T3/T4 fast 分别命中名字/年龄；fallback=false；每轮 1.39–2.70s；全卡收尾 5.035GB。
- 本 app 真实 GUI 3 轮为**独立第二次真实调用**（不同入口、同样本机单 Qwen），用于验证「默认双击入口 → GUI → 拟人弦 v2 → 截图 → 关闭校验」。结果与 CLI 一致：fast 命中、FiLM applied、c/z 随轮变化、fallback=false、哈希/守卫通过。两次都未读 test、未训 Qwen、未加载第二 Qwen。

## 4. 如实记录：截图里的一个时机标签问题（已修复）

- `screenshots/06_humanlike_real.png` 抓取于 18:17:13（hold 开始后约 1s）。截图侧栏「耗时拆分」当时显示：`总 1964ms · fast 召回 13ms · tone 准备 1950ms`。
  - **`tone 准备 1950ms` 是当时的显示错误**：代码把 `slow_film.elapsed_ms`（产品定义为「prepare 开始到生成结束」的整轮时长：T3=1950.09 ms ≈ 本轮总时长）误当成了 tone prepare；真实 `prepare_ms` = **67.5 ms**（T1 630.0 ms、T2 61.4 ms、T3 67.5 ms）。
  - 发现后已立刻修复映射（`slow_film.prepare_ms` / `timing_ms.tone_prepare_ms`；不再用整轮 elapsed_ms 冒充 prepare），并在 MOCK 重跑验证（`screenshots/06_humanlike_mock.png` 与 `tests/test_humanlike_ui.py` 的 `hl_timing` 显示正确；`hl_film` 同时显示 β 与「准备 x ms」）。
  - **没有重拍真实截图**：遵守「真实 GUI 只跑 1 次短 smoke」，不在修复后再次加载真实 Qwen；`06_humanlike_real.png` 保留原样作为真实运行证据，仅此“tone 准备”标签值受上述旧映射影响，其余（回复、fact、c/z、FiLM applied、VRAM、总耗时、fast 13ms）正确。若 root 在最终验收时再跑一次真实 GUI 3 轮，可用修复后的代码重拍同名截图。
- 同一轮还修复了：humanlike 模式下回复 meta 不再显示「场 t=…」（产品兼容字段 t_after 是轮次，不是旧场 t）；侧栏「启动」行不再显示「场 全新/恢复」；标题栏在浅色系统主题下强制深色（`06_humanlike_real.png` 已是深色标题栏）；humanlike 卡片在侧栏置顶，让 mode/fallback/fast/facts/c/FiLM/耗时免滚动可见。
- T3 自动关闭：该次 `auto_request_close` 在 hold 到期后 0.0–0.5s 内触发（14.42s 计划、18:17:26 实际），`exit 0`；上一日（12-18 忘旧档）出现过的 hold after 丢失问题本次未复现；轮询看门狗 + 队列线程兜底仍在代码里。

## 5. 尚未验收 / 限制

- 未做人工评价；真实只跑了这一次 3 轮 + product-integrator CLI 5 轮短样本；不能外推为稳定拟人/稳定记住。
- 观察到 T3 主语错误；fast 召回事实正确不代表 2B 一定正确使用；更多轮/不同问法下可能漏召回、错配或串台。
- slow+FiLM v3a 只有边界信号（B 无明显负面 + A 边界；未达到稳定净增益；人评 PENDING）；c/z 是 slow 状态标量，不是真实情绪真值；FiLM 在真实下的效果未人评。
- 真实模式下未测：设置热重载/新会话/长上下文/生成中关闭/安全护栏触发/真实 IME/用户中途停止；这些在 MOCK 旧档或 humanlike mock 中覆盖了相应 UI 流程。
- 截图里 T3 回复主语错误 + 旧「tone 准备」标签见 §2/§4；`06_humanlike_mock.png` 为修复后 UI 的 MOCK 截图。
