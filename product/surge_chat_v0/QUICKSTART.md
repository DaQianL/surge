# SurgeChat v0 · 启动说明（Windows）

> 一个总参数 <3B 的本地中文聊天小成品：**冻结官方 Qwen3.5-2B + 128-token 真实 token 涨落场**。
> 更完整的架构、参数账、实测与限制见 [README.md](README.md) 与 [REPORT.md](REPORT.md)。

## 1. 最快启动

在 `D:\SurgeMind\product\surge_chat_v0\` 下：

**双击 `start_surge_chat.bat`**（推荐；会自动设置 `PYTHONUTF8=1`、清空 `ELECTRON_RUN_AS_NODE`、切到脚本所在目录，并调用 `.venv` 的 Python）。

或者 PowerShell：

```powershell
cd D:\SurgeMind\product\surge_chat_v0
powershell -NoProfile -ExecutionPolicy Bypass -File .\start_surge_chat.ps1
```

或者手动：

```powershell
$env:PYTHONUTF8 = '1'
Remove-Item Env:ELECTRON_RUN_AS_NODE -ErrorAction SilentlyContinue
cd D:\SurgeMind\product\surge_chat_v0
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m surge_chat
```

首次启动会加载 Qwen 并计算参数哈希，本机实测约 **16–28 秒**（安静时加载 ~9–12 s；其他程序占用 GPU 时会到 ~20 s）。
看到 `输入 exit / quit 退出；/help 查看命令。` 后即可输入中文聊天。

- 退出：输入 `exit` 或 `quit`（或按 Ctrl+C）。退出时会保存场状态并校验参数哈希。
- 日常使用请直接输入消息；**用户每一条消息都会直接得到回复**，不经过 `p_speak` 门控；空闲不会自动调 Qwen、不会自言自语。
- 默认会话 id 是 `main`：**下次再启动会自动恢复同一根弦、同一段历史**。
- 想开新会话：`start_surge_chat.bat --new`（或 `--conversation 名字`）。
- 档位：默认 `product`（保守档）；想观察更活跃/更易自燃的场，可用 `--profile experimental --new`（温和探索档，仅实验；详见 [TUNING.md](TUNING.md)）。`--profile product` 可显式回到产品档。

## 2. 交互命令

| 输入 | 作用 |
|---|---|
| 任意中文消息 | 驱动场 40 tick → 组 8k 上下文 → Qwen 流式回复（默认 soft-prefix top-8） |
| `/state` | 显示会话、场 t/状态哈希、读出、倾向读数、参数预算、显存、日志路径 |
| `/meditate [N]` | 只让场空转 N tick（默认 20，最大 500）做诊断；**不调用 Qwen、不生成自言自语** |
| `/help` | 帮助 |
| `exit` / `quit` | 保存并退出 |

每轮回复后打印一行统计：`场 t=… 命中 … 场top … 读取 … 首字 …s 总 …s N tok 上下文 …/8192 VRAM …`。
不想看可加 `--no-stats`；想看行为倾向可加 `--show-tendencies`。

## 3. 环境要求

- Windows + 能放下约 4.6GB 显存的 GPU（本机 RTX 4060 Laptop 8GB；8k 长上下文实测全卡用到约 6.65GB）。
- 已配置好的 `.venv`：`D:\SurgeMind\.venv\Scripts\python.exe`（torch 2.14.1+cu130 / transformers 5.27.1 / numpy 1.26.4 等，见 `requirements.txt`）。
  换机器请先按 `requirements.txt` 安装依赖，并把启动脚本里的 `PY` 改成你的 Python。
- 官方 Qwen3.5-2B 权重目录：`D:\models\qwen3.5-2b-official`（不随包分发）。
  换路径请改 `config/default.json` → `model.path` 或 `--device cuda` 等参数。
- 没有 GPU / 想快速验证链路：

  ```powershell
  D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m surge_chat --mock --new
  ```

  `--mock` 不加载 Qwen 权重，回复带 `[mock]`，**不代表真实生成**；用于验证场演化、持久化、上下文、日志链路。

## 4. 状态与日志

| 路径 | 内容 |
|---|---|
| `state/<会话id>/session.json` | 会话元数据、轮数、场 t、场状态 SHA、参数哈希前后、预算、最近一次关闭校验 |
| `state/<会话id>/history.jsonl` | **追加式原始对话档案**（每轮用户/回复、场 top/命中/换手、读出前缀、倾向、延迟、上下文、显存） |
| `state/<会话id>/field_field_real.npz` + `field_field_real.json` | 128-token 场完整状态（a/s/phi/psi/OU/C/换手计数/RNG/t）+ 校验哈希；exp6 等后端按 `field_<backend>.*` 分开存 |
| `logs/sessions/<会话id>_<kind>_<时间>_<pid>.log/.jsonl` | 每次运行的人类可读日志 / 机器可读事件流 |
| `logs/verify_e2e/` | 真实 20 轮 + 跨进程重启验证的 raw / transcript / summary / stdout |
| `logs/verify_context/` | 真实 8k 上下文验证 |
| `logs/verify_cli/` | 启动器（bat / 中文路径 junction / ps1）验证 |
| `logs/selfcheck/selfcheck.json` | 无 GPU 自检（参数账、场状态往返、exp6、v1、读出头接口、守卫、mock 重启） |
| `config/measured_runtime.json` | **每次运行自动写入**的最近实测总参数量与显存（不是手改配置） |
| `config/default.json` | 唯一手改配置入口 |

所有状态写入都是原子替换（临时文件 + `os.replace`）；历史追加并 `fsync`。恢复时校验 `state_sha256`，不匹配/损坏会回退到全新场并记录，不会崩溃。

## 5. 常见问题

- **显存不足 / OOM**：关闭其他占用 GPU 的程序（训练、浏览器硬件加速、游戏）；本机测试时其他程序占 0.5–1.7GB。仍不够可先用 `--mock`；`--device cpu` 可加载但会很慢（bf16 在 CPU 上会转 float32）。
- **启动慢**：首次加载权重 + 完整参数哈希（约 5–9 s）；之后同进程每轮只做生成。`--no-verify-hash` 可跳过哈希（仅调试，正式请勿用）。
- **回复太长**：默认 system prompt 要求 2–4 句 / ≤100 字，并启用句界软停（生成 ≥96 token 后遇到句号等句末标点即停）与 `max_new_tokens=224` 硬上限；可用 `--max-new-tokens` 调整。注意小模型偶尔仍会列清单或加粗（见 README 限制）。
- **想调场/回复手感**：编辑 `config/default.json` 的 `profiles` / `tuning_knobs`，或用 `--config 自定义.json` / `--profile`；参数、范围与手感见 [TUNING.md](TUNING.md)。追问“还记得吗”会依据聊天记录回答（continuity 规则）；若 2B 偶发否认/跑偏，可加大自定义 `system_prompt`。
- **想换后端 / 读出**：
  - `--backend exp6_neural --exp6-checkpoint <path>`：exp6 神经规则场（可选实验；默认快照 `checkpoints/exp6_distill.pt`，6,828 参数）；
  - `--backend field_real_v1_512`：512 token 场实验（70ms/tick、idle 自燃；默认关）；
  - `--readout none|soft_prefix_topk|shuffled_topk|head`；`--readout head --readout-head <ckpt>` 需要训练好的读出头（仓库不附带）。
- **管道/自动化输入**：`start_surge_chat.bat` 已适配重定向 stdin（注意不要在 `.bat` 里加 `chcp 65001`，它会在 cmd 下吞掉重定向输入；Python 用 `-X utf8` 输出中文）。
- **路径含中文**：启动脚本用引号 + `cd /d "%~dp0"`；已用中文 junction 实测 `--mock` 启动通过（见 `logs/verify_cli/`）。

## 6. 复现验证（可选）

```powershell
$env:PYTHONUTF8 = '1'
cd D:\SurgeMind\product\surge_chat_v0

# 18 个快速单元测试（合成场数据 + mock，不加载 Qwen）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v

# 无 GPU 自检（参数账/场往返/exp6/v1/读出头/守卫/mock 重启）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\selfcheck.py

# 真实 20 轮 + 跨进程重启（两次独立进程；约数分钟）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\verify_e2e.py --phase 1 --fresh --conversation verify_e2e_<时间>
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\verify_e2e.py --phase 2 --conversation verify_e2e_<时间>

# 8k 上下文实测（2 轮超长输入）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\verify_context_window.py --fresh --conversation verify_ctx8k_<时间>

# 启动器验证（真实 .bat + 中文路径 mock + ps1）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\verify_cli.py --conversation verify_cli_<时间>
```
