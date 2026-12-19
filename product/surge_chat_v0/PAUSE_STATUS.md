# SurgeChat v0 · 暂停与 18:00 恢复验收记录（2026-12-18，历史快照）

> **本文是 18:00 的历史快照；最新状态/APP/证据与限制以根 `D:\SurgeMind\README.md`、`docs/design/CURRENT.md`、`product/surge_chat_v0/README.md`、`REPORT.md` §11.7–11.9 为准（19:52 更新：单测 39/39、安全护栏、512 稀疏实验后端、context prefix 修复等）。**

**状态：v0 已可启动、可多轮对话、可跨重启续聊；15:30–18:00 按要求暂停且无后台任务；18:00 根代理已重新验收并完成 continuity 修复与可调档位。当前无后台任务、未占用 GPU。**
18:00 验收详情见 README §8.5 与 REPORT §11；新增 [TUNING.md](TUNING.md)、`profiles`（product/experimental）与 `--profile`。复现命令见 README §11。

### 18:00 恢复后改动
- 真实 `.bat` 3 轮复测：全部正确承接“小林/工作压力/睡不好”，参数哈希一致、guard 0、总参数 2,274,069,824/3B、显存 used 4.687–4.689GB；证据 `logs/verify_1800/final_stdout.txt`、`state/verify_1800_final-20261218-180657/`。
- 修复旧 prompt 下 2B 追问时否认记忆/把用户名字当自己名字的问题：`system_prompt` 升级 continuity-v2（默认配置内置）；默认配置 3/3 复测通过；仍是 prompt 层修复，不代表场记忆。
- 新增 `profiles`（product 默认保守档 / experimental 温和探索档）、`tuning_knobs`、`--profile`、`TUNING.md`；未实现项（空闲自动自言自语、读出头 head、LoRA、exp6 行为调稳）明确标注为预留。
- 单测 18/18 PASS、selfcheck 7/7 PASS（裁剪用例上下文预算 340→480 以适配更长的 continuity prompt）。

## 启动

- 双击 `D:\SurgeMind\product\surge_chat_v0\start_surge_chat.bat`（或 `start_surge_chat.ps1`）。
- 手动：`$env:PYTHONUTF8='1'; cd D:\SurgeMind\product\surge_chat_v0; D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m surge_chat --conversation main`
- 默认会话 `main`；`exit`/`quit` 退出；`/state`；`/meditate`；`--new` 新会话；`--mock` 离线集成（不加载 Qwen）。
- 首次启动约 16–28 s（加载 Qwen + 完整参数哈希）；安静时加载 8.6–11.6 s。

## 已落盘产物

| 内容 | 位置 |
|---|---|
| 启动/架构/预算/限制/开源说明 | `README.md`、`QUICKSTART.md`、`REPORT.md`、`NOTICE.md`、`data/README.md` |
| 产品代码 | `surge_chat/`（CLI/engine/field/Qwen/readout/instinct/guard/state/budget）；`scripts/`；`tests/`；`config/default.json` |
| 数据与可选 checkpoint | `data/real_tokens_v0.npz`（默认 128）、`data/real_tokens_v1_512.npz`（实验关）、`checkpoints/exp6_distill.pt`（6,828 参，实验） |
| 真实 20 轮 + 重启 raw/summary/transcript | `logs/verify_e2e/verify_e2e_20261218_1525_*`（pilot 旧长回复保留于 `..._1518_*`） |
| 8k 实测 | `logs/verify_context/verify_ctx8k_20261218_1533_*` |
| 启动器实测 | `logs/verify_cli/verify_cli_20261218_1538_*` |
| 无 GPU 自检 / 单测 | `logs/selfcheck/selfcheck.json`、`logs/_unittest_stdout.txt` |
| 实测参数/显存 | `config/measured_runtime.json`、`state/runtime_status.json`（均为真实 e2e 数据；mock 不覆盖） |
| 状态证据 | `state/verify_e2e_20261218_1525/`、`state/verify_cli_20261218_1538/`、`state/verify_ctx8k_20261218_1533/` |
| 开发探针 | `scripts/dev_probes/`、`logs/dev_probes/` |

## 关键实测（摘要）

- **参数**：官方 Qwen3.5-2B 完整 checkpoint **2,274,069,824**（冻结）+ 本产品默认 **0** = **2,274,069,824 / 3,000,000,000**（余量 725,930,176）；运行时实际加载文本解码器 1,881,825,088。exp6 6,828 参；读出头接口未训练（若启用 1,118,336 参），均 <3B。
- **无梯度/哈希**：e2e 两进程、CLI、8k 全部 `hash before == after == d88e7e3f…fafa935a`；`backward 0 / autograd.grad 0 / optimizer.step 0 / grad_enabled 0`；守卫主动拦截自测通过。
- **真实 20 轮**（`verify_e2e_20261218_1525`）：20/20 非空；首字 median 0.749 s（max 2.107）；总延迟 median 10.404 s、max 16.985 s（3.55–16.99）；回复 34–128 tok；tok/s 中位 7.88（共享机器负载；安静 CLI 实测 15.6–18.3 tok/s）。
- **持久化/重启**：phase1 结束 t=400、SHA `e1b82ed3…c66c64` → 新进程恢复 `resumed_turns=10, field_restored=true, field_t_before=400`、SHA 完全一致、前 10 轮历史一致；续聊至 t=800；T11 重启后准确回忆项目/周四汇报/妈妈电话细节（来自 history + 状态）。
- **上下文/显存**：20 轮 prompt 131–2457 tok，总 165–2499/8192，均未裁剪；全卡 used 4.667–5.33 GB，本进程 peak alloc 3.559–3.862 GB。
- **8k**：prompt 6,775 → 总 6,871；prompt 7,912（丢 1 轮历史 + 当前消息截断 12,953/15,090 字）→ 总 7,991/8192；首 token 2.45/2.60 s，总 8.25/7.58 s；全卡 used 5.67/6.65 GB，本进程 peak alloc 4.44/4.58 GB。8k 脚本首跑在写 transcript 时有 KeyError（summary/raw/stdout 与断言均已生成，脚本已修复）。
- **启动器**：真实 `.bat` 3 轮（43/38/31 tok，2.88/2.15/1.80 s，15.6–18.3 tok/s，wall 24.93 s 含加载/哈希）通过；中文 junction 路径 mock、ps1 mock 通过。`.bat` 里 `chcp 65001` 吞重定向 stdin 的坑已修（勿加回）。
- **自检/单测**：selfcheck 7/7 PASS；unittest 18/18 PASS。
- **倾向接口**：idle（approach .373 / quiet .704 / proactive .258）vs 消息驱动（.869/.220/.708）；仅记录/展示，不门控回复、不注入文本。

## 限制（已写入 README §10 / REPORT §9）

- 读出为零训练 top-8 soft-prefix **baseline**；**未证明场控制生成**；读出头未训练；text hint 默认关。
- **不宣称自然遗忘/类艾宾浩斯**：按 exp5 更正——exp4 软回忆非单调主要是 cue 混杂 + 单 cue 探测伪影；14-seed 平衡协议 B0 平滑下降 `.526→.345`（rho −0.93），无 4800 反弹；伙伴边保留 0.988（84 条仅 1 条被换走）；手工多档巩固只证结构层有效（L0 .657 vs L3 .995），F−B0 = −0.003，review 收益主要来自排程。v0 跨轮记得住靠**历史消息 + 场状态持久化**。
- `p_speak` 不作回复门：用户消息总是直接回复；空闲不自动调 Qwen、不自言自语；`/meditate` 仅空转诊断。
- 小模型失误实例：T1「虽然不在你的电脑里」、T7 建议偏题、T12/T18 仍列清单/加粗、T19 语境略偏、T17 后半略拟人化；2B 能力有限，仅日常闲聊/陪伴，不替代专业建议。
- exp6 仅加载/演化/持久化自检（未用于真实生成/未调稳）；v1 512 仅场自检（47–96 ms/tick、idle p_speak .672，默认关）；LoRA/适配器未实现（仅预算槽+显式报错）。
- 数据/权重：Qwen 权重不随包；SoulChat 派生 npz 研究用途、勿公开再分发；代码未附 LICENSE；公开前按 `NOTICE.md` 处理。

## 暂停期间未做/后续由根代理安排

- 未继续加长测试/新功能；无后台进程在跑；未占用 GPU。
- 18:00 后可验收：直接启动 `.bat` 或读 `REPORT.md`/`logs/verify_e2e/..._summary.json`；后续扩容（exp6 新 checkpoint、读出头训练、LoRA）由根代理安排。
