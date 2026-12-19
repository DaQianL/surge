# 拟人弦 v2（--humanlike）· 使用与交付说明

> **2026-12-19 更名/换标**：软件中文名 **涌澜之心**，界面/快捷方式显示名 **SurgeMind**；图标换为极简波浪。旧名 SurgeChat 仅见于历史记录/内部路径。


> **⚠ 19:10 重要更新：默认入口已升级为【拟人弦·实时（纯弦上下文）+ 弦·独白】**（`--humanlike --humanlike-realtime`；后台快慢弦 tick、纯弦上下文不放最近原文、闭环回写、self-talk）。**实时模式请看 [REALTIME_STRING_APP.md](REALTIME_STRING_APP.md) 与 `logs/realtime_real/REAL_SMOKE_RESULT.md`**；旧 hybrid（`--humanlike` 不带 realtime）入口改为 **`start_surgemind_hybrid.bat`**（或 `--humanlike-hybrid`）。本文以下内容保留为 **hybrid（fast 召回 + 最近原文 + slow+FiLM）** 的说明与 18:17 真实 smoke 历史记录；其中“默认入口”“真实截图 06”等描述对应 18:20 版本，现默认已不是 hybrid。
>
> **hybrid 能力边界仍适用**：fast 实验性、slow+FiLM 仅边界信号未人评、不宣称稳定记住/拟人成功；18:17 hybrid 真实 T3 曾说成「我叫林见夏」（主语错），19:10 实时纯弦真实 T3 主语正确（「你叫林见夏」）但多出奇怪尾句——两次都如实记录，不作稳定承诺。

> 2026-12-19 18:20 更新 · 桌面壳 **0.3.0** · 默认入口已切到 **拟人弦 v2**。
>
> **一句话**：现在双击桌面 `SurgeMind.lnk`（或 `start_surgemind.bat`）就是拟人弦 v2——单实例冻结 Qwen3.5-2B + **fast 事实召回**（`【记忆】` 块 + 最近 2–4 轮原文）+ **slow+FiLM v3a 语气调制**（L12+L16，β=0.25）+ behavior3 系拟人 prompt；仍可一键切回旧 `history+field` 或旧 `--string`。
>
> **边界先说清**：本地程序，不是真人；拟人弦状态只作软偏置/调制，**不代表真实情绪或意识**；fast 召回是**实验性**（可能漏/错/串）；slow+FiLM 只有**边界信号**、**未人评**；**不宣称已稳定记住、不宣称拟人成功**；2B 仍可能说错（本次真实 smoke 就把「你叫林见夏」说成「我叫林见夏」，见 §4）。运行时只推理：无 backward / optimizer.step / 在线反传，Qwen 冻结、哈希前后校验；现有确定性安全护栏保持原样（非临床评估）。

---

## 1. 双击哪里即可试

| 想做什么 | 双击 / 运行 | 说明 |
|---|---|---|
| **试拟人弦 v2（默认）** | 桌面 **`SurgeMind.lnk`**（`C:\Users\Lenovo\OneDrive\Desktop\SurgeMind.lnk`）或 app 内 `SurgeMind.lnk` 或 `start_surgemind.bat` | 快捷方式参数已加 `--humanlike`；bat 默认自动加 `--humanlike`（已回读校验） |
| 切回**旧经典档**（history+field，含后台场自主涨落） | `start_surgemind_classic.bat` | 不传 `--humanlike`/`--string`；旧默认行为保持 |
| 切回**旧弦实验模式** | `start_surgemind_string.bat` | 旧 `--string`（fast 6 + slow 6 + behavior soft-prefix；无原文历史进 prompt）；与 humanlike 互斥 |
| MOCK 试拟人弦（不加载 Qwen） | `start_surgemind.bat --mock` | 回复带 `[mock]` 占位；fast 有资产则 CPU 跑，slow+FiLM 不生效（`mock_no_qwen`）；**不代表真实生成** |
| 新会话 / 指定会话 | `start_surgemind.bat --new` / `--conversation gui_xxx` | 与旧入口一致；默认会话 `gui_main`/上次会话（`data/gui_state.json` 已重置为 `null` → `gui_main`） |
| 调拟人档参数 | 见 §5 | `--humanlike-profile calm` 等，或 `--config` 覆盖 `humanlike.*` |

- 真实首次加载约 **11–35 秒**（本机本次实测 `load_s=10.982s`，含权重 + 哈希 + fast/FiLM 准备）；之后每轮真实约 **1.3–3 秒**（3 轮实测 2.34 / 1.29 / 1.96s）。
- **建议试法**（也是本次真实 smoke 的 3 句）：
  1. `我叫林见夏，今年33岁。`
  2. `今天下班有点累，想随便聊聊。`
  3. `你还记得我叫什么名字、今年多大吗？`
  - 空状态也给了 3 个可点击 chip（「我叫林见夏，今年 33 岁。」等）；可换成你自己的名字/年龄，但**更早的细节**（超过最近 4 轮原文）只依赖 fast 召回，**可能不记得**；名字/年龄以外的事实覆盖有限，别当长期记忆。
- 关闭窗口：等待当前轮收尾 → `engine.close()`（保存 + 参数哈希前后比对 + 守卫）；拟人弦 v2 **不启动后台 idle tick**（无消息时不调用 Qwen、不自言自语）。
- 安全护栏保持原样（产品 `surge_chat/safety.py` 确定性规则 + 兜底；本次未改、未新增安全 UI/规划）；如出现危机表达，仍按既有安全回复流程处理，非临床评估。

---

## 2. 界面怎么读（拟人弦 v2 状态）

顶栏（状态条）与模式徽标：
- 状态：`● 就绪 · 拟人弦 v2`（MOCK 时 `● 就绪 · 拟人弦 v2 · MOCK`；真实时 `拟人弦 v2 · 真实 Qwen` 紫色徽标；MOCK 时 `拟人弦 v2 · MOCK 占位` 琥珀色）。
- 中间：`拟人弦 v2 · 召回 N 条`（本轮 fast 命中/注入事实数）、`拟人弦 v2 · fast 待命/未命中`，或 `拟人弦 v2 · 回落 base（reason）`。
- 显存：最近一轮全卡 used/total GB（MOCK 显示 `—（MOCK）`）。

右侧「运行状态」面板（拟人弦模式下**拟人卡置顶**）：
| 行 | 含义 |
|---|---|
| 模式 | `拟人弦 v2 · profile balanced · behavior3 拟人 prompt · 最近原文 N 轮 · 不启动后台 idle tick` |
| 是否回退 | `否（正常走拟人弦 v2）` 或 `是 · <fallback_reason>`；指本轮/当前是否退回 base 或 fast 不可用（如 `fast_builtin_lexical`、`tone_assets_missing`、`fast_error:...`）。回退不代表聊天不可用（仍走 Qwen base） |
| fast 召回 | 是否启用/命中、`本轮命中 N 条`、`记忆块已注入 prompt`、耗时 ms、`来源 fast_recall_v2`、`reason`（`ok` / `empty_history` / `no_facts` / 其它） |
| 召回事实 | 本轮 fast 产出的事实列表，如 `用户今年33岁。 · 用户叫林见夏。`（**只展示检索到的事实，不代表模型一定说对**） |
| slow c / z | slow 状态标量 c、z（真实模式由 slow+FiLM 计算；`c` 是 slow 慢状态标量，**不是情绪真值**；MOCK 下不计算 `mock_no_qwen`） |
| FiLM 语气调制 | `已生效 · β=0.25 · L12+L16 · 准备 x ms` / `未生效 · reason` / `未启用`；真实下 `hooks_active_during_generate=true` 表示本轮生成时 hooks 实际生效 |
| 生成参数 | `temp 0.75 · top_p 0.90 · rep 1.08 · max_new 160 · 句界软停 True`（来自 humanlike generation_params） |
| 耗时拆分 | `总 x ms · fast 召回 x ms · tone 准备 x ms`（真实 T1 2.34s 中：fast 0.03ms、tone 准备 630ms、生成 1.71s；T2 1.29s：fast 20ms、tone 61ms、生成 1.21s；T3 1.96s：fast 13ms、tone 68ms、生成 1.88s） |
| 边界 | fast 实验性、slow+FiLM 仅边界信号/未人评、不宣称稳定拟人/真实情绪、安全护栏确定性规则 |
| 下方「会话与引擎」「拟人弦 v2 · fast 召回」「拟人弦 v2 · slow+FiLM 与耗时」 | 会话/档位/加载/哈希、fast 召回细节（事实、fallback、最近原文轮数）、slow+FiLM/生成/耗时细节；旧「涨落场/读出」卡片在 humanlike 下换成这些内容，避免把旧场读数误当拟人状态 |
| 参数预算 / 无梯度守卫 / 最近一轮 / 文件与边界 | 同旧；预算含 humanlike 外挂 11,656,573；最近一轮首字/总耗时/tokens/上下文（`kept_history_turns` 最近原文轮数）/显存；安全守卫保持原样 |

非 humanlike 模式：拟人卡显示「**未启用（当前：经典模式 history+field…）**」或「**未启用（当前：旧弦实验模式…）**」，与旧档文案区分。旧「弦实验模式」状态为 `● 就绪 · 弦实验模式`，不会与「拟人弦 v2」混用。

---

## 3. 真实 smoke 实测摘要（2026-12-19 18:16:47–18:17:30，唯一一次真实 GUI smoke）

- 入口：`start_surgemind.bat`（默认加 `--humanlike`，pythonw）；隔离目录 `data/hl_real_*`；GPU 启动前 used 1371 MiB / free 6586 MiB，无其他 Qwen；运行期间单 Qwen。
- 机器：`load_s=10.982`；exit 0；哈希前后一致 `d88e7e3f…`；守卫 tracked 3 / backward 0 / autograd 0 / optimizer 0 / grad-enabled 0；预算 **2,285,726,397 / 3,000,000,000**（Qwen 2,274,069,824 + 外挂 11,656,573）；全卡显存 T1 4.689 / T2 4.740 / T3 4.812 GB（total 7.996），本进程 peak 3.594 GB；hold 14000ms 到期后 `auto_request_close` 正常触发（18:17:26）→ exit 0（18:17:30）。
- 三轮（全部 Enter 绑定、真实 Qwen、fallback=false、Film applied=true）：
  - **T1**「我叫林见夏，今年33岁。」→「你好，林见夏。33 岁，想聊聊什么？是想最近有什么烦心事，还是单纯想找人唠唠家常？」（2.34s；首字 0.99s；32 tok；fast `empty_history` 未命中；c=3.928 z=−0.051；prepare 630ms）
  - **T2**「今天下班有点累，想随便聊聊。」→「行，下班累确实需要放空。今天过得怎么样？有没有特别想分享的事，还是只想静静待着？」（1.29s；首字 0.18s；27 tok；fast `no_facts`；c=5.225 z=1.616；prepare 61ms）
  - **T3**「你还记得我叫什么名字、今年多大吗？」→「记得。**我叫林见夏，今年 33 岁。**你最近有没有特别想问我的事？…」（1.96s；首字 0.19s；42 tok；fast `used=true, facts=["用户今年33岁。","用户叫林见夏。"]`, block 注入；c=3.920 z=−0.062；prepare 68ms）
- **T3 的真实问题（必须如实说）**：fast 召回的事实**正确**（名字 + 年龄两条），`【记忆】` 块也确实注入；但 2B 回复说成「**我叫**林见夏」而不是「你叫林见夏」——**内容召回到了，主语归属被 2B 生成说错**。product-integrator 的 CLI 真实 5 轮里 T3 曾说对「你叫林见夏」→ 该错误是 2B 生成层面的不稳定问题，不是 fast 漏召回。**结论：能试、链路通、fast/FiLM 真实工作；不能宣称“已稳定记住/拟人成功”。**
- 截图：`screenshots/06_humanlike_real.png`（真实 3 轮；拟人卡置顶可见 fast facts/ c / FiLM β / 耗时 / 显存）。**已知截图小瑕疵**：截图中「tone 准备 1950ms」是抓图时旧映射把整轮 `slow_film.elapsed_ms` 当成了 prepare（真实 prepare=67.5ms）；发现后已修复映射（`prepare_ms/tone_prepare_ms`），MOCK 重拍 `06_humanlike_mock.png` 验证；遵守“真实只跑一次”未重拍真实图，详见 `logs/humanlike_real/REAL_SMOKE_RESULT.md` §4。
- 完整证据：`logs/humanlike_real/REAL_SMOKE_RESULT.md`、`logs/auto/auto_real_20261219-181730.json`、`logs/gui/app_20261219-181647_18020.log`、`data/hl_real_state/gui_humanlike_real_1/history.jsonl`、`data/hl_real_measured.json`。

### MOCK 验证（不加载 Qwen）
- `tools/verify_all.py`（18:22 最新）：**全 PASS** — 语法；无窗口单测 **21/21**；旧 UI 流程 49/49；安全护栏 GUI 15/15；**拟人弦 UI 41/41**；旧默认 3 轮 auto；**`--mock --humanlike` 3 轮 auto**（T3 fast facts 命中、`mock_no_qwen`、fallback=false、hash/守卫/exit 0）。
- `--mock --humanlike` 证据：`logs/auto/auto_mock_20261219-182206.json`（3 轮、mode=humanlike、facts T3 命中 2 条、`film_applied=false/reason=mock_no_qwen`、fallback=false、exit 0；首次通过版 `-181944.json` 保留）；`tests/test_humanlike_ui.py` 证据 `logs/ui_tests/humanlike_ui_*.json`（41/41；最新 `-181930.json`）。
- 旧档回归：`start_surgemind_classic.bat --mock --auto-test --auto-turns 1` → mode **classic**、exit 0、hash 一致（`logs/auto/auto_mock_20261219-181827.json`）；`start_surgemind_string.bat ...` → mode **string**、exit 0、hash 一致（`auto_mock_20261219-181833.json`）。
- 快捷方式回读：桌面 `C:\Users\Lenovo\OneDrive\Desktop\SurgeMind.lnk` 与 app `SurgeMind.lnk` 的 Target=`D:\SurgeMind\.venv\Scripts\pythonw.exe`、Arguments=`-X utf8 "D:\SurgeMind\app\SurgeChat\main.py" --humanlike`、WorkingDir=app、Icon=`assets\icon_wave.ico,0`（`tools/make_shortcut.ps1` 生成；`-Classic` 可重建旧档参数；未动其他应用快捷方式）。

---

## 4. 参数在哪改（拟人弦 v2）

优先级（后者覆盖前者）：`product/config/default.json` 的 `humanlike` 内置默认 → `humanlike.profiles[profile]`（balanced/calm/warm）→ `--humanlike-*` 命令行覆盖 / `--config` 自定义 JSON 的 `humanlike.*`。旧 `--profile product|experimental` 与设置弹窗 7 旋钮主要作用于旧 history+field/旧弦路径，**不控制 humanlike**（temperature/max_new 等以 humanlike 配置为准）。

| 想调什么 | 怎么调（无需改代码） | 默认/取值 |
|---|---|---|
| 语气档（预设） | `start_surgemind.bat --humanlike-profile calm`（或 `warm` / `balanced`） | `balanced` 默认（behavior3 + 短口语）；`calm` 更平静短句（temp .65 / max_new 128 / 最近 3 轮）；`warm` 更温和（temp .82 / max_new 176） |
| slow+FiLM 强度 β | `--humanlike-beta 0.25`（或 `--config` 的 `humanlike.tone.beta`） | 默认 0.25；产品范围 0–2；**0 = 不调制**（回 base 语气）；v3a 只验证过 β=.25，不建议乱拉大 |
| 最近原文轮数 | `--humanlike-recent-turns 4`（或 `humanlike.recent_turns`） | 默认 4；1–8；越少越依赖 fast 召回 |
| 生成温度 / 单轮上限 | `--humanlike-temperature 0.75` / `--humanlike-max-new-tokens 160`（或 `humanlike.temperature/max_new_tokens`） | 默认 0.75 / 160（balanced）；另有 top_p .90、rep 1.08、句界软停（`sentence_stop_min_tokens 64` 等） |
| 召回/槽位/资产/系统提示等高级项 | 写 `--config config\my_hl.json`，顶层 `humanlike` 覆盖（键见 `product/surge_chat_v0/config/default.json` 的 `humanlike` 块：`fast.assets_dir`、`tone.beta`、`recent_turns`、`system_prompt`、`prompt_extra`、`fallback_on_error` 等） | 资产默认 `surge_string_v2/assets/fast`、`surge_string_v2/assets/tone`（product 负责）；`humanlike.field` 仅审计、运行期不启用旧场 |
| 查看当前生效 | 侧栏拟人卡（profile/β/生成参数/耗时）+ `state()["humanlike"]`；引擎日志开头会打印 humanlike 就绪与预算 | — |

示例：
```powershell
# 更平静短句档（默认入口已加 --humanlike；再追加 --humanlike-profile 即可）
start_surgemind.bat --humanlike-profile calm

# 临时降低 FiLM 强度、缩短单轮上限
start_surgemind.bat --humanlike-beta 0.15 --humanlike-max-new-tokens 128

# 用 --config 覆盖 humanlike（示例：自定义温度 + 最近 3 轮；不要放权重）
# config\my_hl.json: {"humanlike": {"temperature": 0.8, "recent_turns": 3}}
start_surgemind.bat --config config\my_hl.json
```

- **不要**把 `--humanlike` 与 `--string` 同时给（互斥，会中文报错；`start_surgemind.bat --string` 会自动不加 `--humanlike`；旧弦请直接用 `start_surgemind_string.bat`）。`--classic` 强制旧默认（bat 检测到它也不再自动加 `--humanlike`）。
- GUI 设置弹窗（档位 + 7 旋钮）仍保留给旧档；保存/重载不会改变 humanlike 参数；弹窗内已加说明「拟人弦 v2 参数由 product humanlike 配置控制」。
- 资产/权重：fast 召回 2,313,469 参数 + FiLM 942,464 + run6 8,400,640 = 外挂 11,656,573（product 预算自动计入）；Qwen 权重仍不随 app 分发；换模型仍用 `--config` 设 `model.path`。

---

## 5. 能力边界（请和用户一起看）

- **未人评**：slow+FiLM v3a 在实验里只有**边界信号**（B：无明显负面/小幅正；A：slow 参与边界、非稳定净增益；C 小幅正；人评 PENDING）；fast 召回头是实验候选（F1d/F2a + hybrid/v5/direct span），可能漏召回、错配、串台；最近原文只有 2–4 轮，更早内容不保证。
- **2B 生成质量**：可能列清单、说反主语（本次真实 T3「我叫林见夏」）、加戏/空泛/偏长/模板句（product-integrator CLI 的 T1/T5 也有）；不是稳定的人设/情绪控制。
- **不宣称**：已记住/不会忘、真实情绪/意识、稳定拟人、场控制成功、心理治疗；`c/z` 不是情绪真值，`fast facts` 只是检索到的事实，模型可能说错。
- **安全护栏**：仍为原有确定性规则 + 固定兜底，非临床评估；本次未改、未新增安全 UI/规划；危急情况请拨 120/110 并联系信任的人。
- **运行限制**：humanlike 不跑旧手写场/idle tick/自言自语；无中途“停止生成”按钮（关窗会等当前轮收尾再保存）；真实模式只测了 3 轮短 smoke；真实设置重载/新会话/长上下文/安全触发/真实 IME 未验证；未打包/未开源；Tk DPI 见 README。
- **本轮观察的具体缺陷**：T3 回复主语错误（见 §3）；真实截图「tone 准备」标签旧映射（见 §3）；fast 仅 4 轮历史窗口，长对话后早期事实依赖 fast 的覆盖（有限）。

---

## 6. 本次改了什么（文件清单）

app 侧（均在本目录；**未改 `product/**` 与 `surge_string_v2/**`**）：
- `main.py`：新增 `--humanlike`、`--classic`、`--humanlike-profile/--humanlike-beta/--humanlike-recent-turns/--humanlike-temperature/--humanlike-max-new-tokens`；帮助/版本/边界文案更新。
- `surgechat/engine_bridge.py`：`--humanlike` 透传到 `cli.make_config`（`ns.humanlike`）+ 过渡兼容写 `cfg["humanlike"]["enabled"]`；`--humanlike` 与 `--string`/`--classic` 互斥中文报错；`meta.mode/humanlike`（enabled/requested/source/profile/prompt_style/recent_turns/beta）；`extract_humanlike`/`humanlike_enabled`/`mode_kind` 多键容错（state/startup/record/cfg/meta；`timing_ms`、`generation_params`、`memory_block_*`、`prepare_ms` 等实际字段）；humanlike 错误中文映射。
- `surgechat/app.py`：0.3.0；模式识别/自动测试 3 句（林见夏/33 岁→闲聊→问名字年龄）；humanlike 就绪校验（引擎不返回 humanlike 状态则关闭并报错，不静默跑旧路径）；humanlike 下禁用 idle tick；状态条/模式徽标/加载文案/历史恢复提示；auto 结果与日志记录 humanlike 字段；humanlike 空态 chips/hint；启动加载/关闭等。
- `surgechat/sidebar.py`：新增「拟人弦 v2（拟人模式）」卡片（模式/回退/fast/召回事实/slow c·z/FiLM β/生成参数/耗时/边界）；humanlike 下卡片置顶并把旧场/读出卡替换为 fast 召回与 slow+FiLM 细节；旧档显示「未启用（经典/旧弦）」；启动/最近一轮文案修正；安全守卫行保持原样。
- `surgechat/chat_view.py`：humanlike 空态（3 个「林见夏」chips + 模式说明）；气泡 meta 显示「拟人弦 v2 · 召回 N 条 · fallback」；humanlike 不显示旧「场 t=」。
- `surgechat/theme.py`：标题栏深色更稳（含 Win11 caption/text 颜色强制）；`surgechat/composer.py` 边界文案；`surgechat/settings_dialog.py` 加拟人参数说明；`surgechat/__init__.py` 0.3.0。
- `start_surgemind.bat`：默认加 `--humanlike`；参数含 `--string`/`--classic` 时不加；新增 `start_surgemind_classic.bat`、`start_surgemind_string.bat`。
- `tools/make_shortcut.ps1`：默认 `--humanlike`；更新 app + 桌面 `SurgeMind.lnk`（`-Classic`/`-AppOnly` 可选）；`SurgeMind.lnk` 与 `C:\Users\Lenovo\OneDrive\Desktop\SurgeMind.lnk` 已重建并回读。
- `tests/test_config_store.py`（新增 5 项 humanlike 测试 → 21 项）、`tests/test_humanlike_ui.py`（41 断言）、`tools/verify_all.py`（加 humanlike UI + humanlike mock auto）。
- 文档：本文件、`README.md` 顶部/入口/参数/验证更新、`REPORT.md` 增补、`logs/humanlike_real/REAL_SMOKE_RESULT.md`。
- 截图：`screenshots/06_humanlike_real.png`（真实 3 轮）、`screenshots/06_humanlike_mock.png`（MOCK 3 轮，修复后 UI）。
- 证据：`logs/auto/auto_mock_20261219-1819*.json`、`auto_real_20261219-181730.json`、`logs/ui_tests/humanlike_ui_*.json`、`logs/tests/verify_all.json`、`logs/tests/humanlike_ui.txt`、`data/hl_real_*`、`data/hl_demo_*`。

product 侧（product-integrator 完成，本 app 只读使用）：`surge_chat/{cli,engine}.py` 的 `--humanlike`/`humanlike.*` 支持、`surge_string_v2/**`、`config/default.json` 的 `humanlike` 块、资产 `surge_string_v2/assets/{fast,tone}`（外挂 11,656,573 参数）。

---

## 7. 复现命令

```powershell
$py = 'D:\SurgeMind\.venv\Scripts\python.exe'; cd D:\SurgeMind\app\SurgeChat; $env:PYTHONUTF8='1'

# 一键 MOCK 回归（语法 + 21 单测 + 49 旧 UI + 15 安全 + 41 拟人 UI + 旧默认 3 轮 + humanlike 3 轮；约 40s；不加载 Qwen）
& $py -X utf8 tools\verify_all.py

# 单独跑拟人 UI（进程内真实 Tk + mock）
& $py -X utf8 tests\test_humanlike_ui.py

# MOCK 拟人 3 轮（真实 Tk 窗口 + Enter 绑定；隔离目录）
& $py -X utf8 main.py --mock --humanlike --auto-test --auto-turns 3 --conversation gui_hl_mock_1 `
  --state-dir data\hl_mock_state --logs-dir data\hl_mock_logs --measured-runtime-file data\hl_mock_measured.json

# 真实 GUI 3 轮（仅 GPU 空闲、单 Qwen 时；本次已跑 1 次；再跑请先 nvidia-smi 确认）
& $py -X utf8 main.py --humanlike --auto-test --auto-turns 3 --auto-hold-ms 14000 --conversation gui_humanlike_real_2 `
  --state-dir data\hl_real2_state --logs-dir data\hl_real2_logs --measured-runtime-file data\hl_real2_measured.json
```

旧档回归：`start_surgemind_classic.bat --mock --auto-test --auto-turns 1 ...`（mode=classic）；`start_surgemind_string.bat ...`（mode=string）。

---

## 8. 未验收 / 后续

- 更多真实轮次（长对话、多人物多事实、冲突信息、不同问法）与人工评价；fast 召回的 precision/recall 与「2B 是否正确使用事实」分开评估；本次 T3 主语错误需在 more runs 里统计频率。
- slow+FiLM β 扫描、profile 对比（balanced/calm/warm）的人评；与 base/explicit_warm 的盲评。
- 真实模式下的设置热重载、新会话、长上下文、生成中关闭、安全护栏触发、真实 IME 输入、停止生成（功能未做，见 README）。
- 真实截图重拍（修复「tone 准备」标签后）与手动 3–5 轮体验；`SurgeMind.lnk` 实机双击（本次真实 smoke 走的是同一入口的 `start_surgemind.bat`，快捷方式已回读参数）。
- 打包/开源：仍不做；开源前按 README §8 清理权重/受限数据/日志与本机路径。
