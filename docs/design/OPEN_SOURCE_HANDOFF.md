# SurgeMind / SurgeChat 开源交接清单（2026-12-18 19:40 草案；**已存档，不执行**）

> **用户 20:05 明确：“开源也不做。”** 本文仅作为许可/数据边界/交接历史的存档，不再投入开源准备；不建 release 仓库、不做合成数据替换、不处理 LICENSE 发布。未来若用户改变口径，再按本文检查。

> 用途：把“能公开给高手继续”的代码/文档，与“只能本地研究/不能分发”的权重、语料、运行态分开。**当前不附 LICENSE**（由项目所有者/用户决定）；本文件不是法律意见，发布前逐库复核。

## 1. 现在能跑什么

- **桌面 APP**：`app/SurgeChat/`（Tkinter；`start_surgechat.bat` / `SurgeChat.lnk`；自绘 `assets/icon.*`、5 张截图、README/REPORT）。默认读 `product/surge_chat_v0` 的引擎/配置/状态。
- **产品引擎/CLI**：`product/surge_chat_v0/`（冻结 Qwen3.5-2B 官方权重 + 128 场 + 零训练 top-8 soft-prefix；安全护栏；`--profile product|experimental`；实验后端 `field_real_v1_512_sparse`）。
- **当前实测边界**（必须保留）：APP 代理真机 2 轮 smoke 通过（正确叫出“小周”，4.73GB、哈希一致）；root 复跑 mock 全套全绿；真实多轮/IME/真实安全触发未验；**场还不是上下文**（exp8 A/B 均无场状态读出头增益；exp13 无历史诊断 B≈C）；跨轮记忆主要靠文本历史；**不宣称读出控制成功/真实意识或情绪/自然遗忘**；安全护栏 best-effort、非临床评估。

## 2. 建议公开（代码+文档，不含敏感/受限内容）

| 路径 | 内容 | 注意 |
|---|---|---|
| `product/surge_chat_v0/surge_chat/` `tests/` `scripts/` `config/default.json` | 引擎/CLI/安全/读出/场后端/测试/自检 | `config/default.json` 含本机默认路径 `D:\models\qwen3.5-2b-official` 时可参数化/示例化；不含权重 |
| `app/SurgeChat/`（除 data/logs/state/lnk） | 桌壳源码、assets 图标、README/REPORT、tools/make_icon.py、tools/verify_all.py 等 | bat/lnk 中绝对路径 `D:\SurgeMind` 需参数化；`SurgeChat.lnk` 由本地生成，不必提交 |
| `product/surge_chat_v0/README.md` `REPORT.md` `TUNING.md` `NOTICE.md` `QUICKSTART.md` | 用法、旋钮、证据、限制、归属 | 保留诚实边界与安全说明 |
| `docs/design/*`（CURRENT/APP_GOAL/FIELD_SETTLE…/OPEN_SOURCE_HANDOFF） | 设计口径、实验决策、负结果、用户“弦即上下文”口径 | 可公开；含本机路径可替换 |
| 实验**报告/脚本/README**（exp2–exp14，按目录选择） | 复现实验代码、结果 JSON/CSV/图/报告 | 原始数据不随包；报告里引用受限数据的路径说明即可；exp8/13 的 checkpoint/派生向量要按许可判断（可能研究-only） |
| 文献**笔记/索引** | 中文速读、引用、元数据 | **PDF 原文不随包再分发**；只放链接/元数据/笔记（按各论文许可） |

## 3. 不要公开/必须排除

- **Qwen3.5-2B 权重**（`D:\models\qwen3.5-2b-official`，~4.5GB）：由用户自备并遵守上游许可；不打包、不提交。
- **SoulChat 派生数据**：`product/surge_chat_v0/data/real_tokens_v0.npz`、`real_tokens_v1_512.*`（及 `experiments` 中派生 npz）——SoulChat 为非商业研究限制；`NOTICE.md` 已说明。**不要**把 `product/` 原样公开而忽略；应替换为合成数据重建脚本或保留归属+仅研究发布，最稳是让默认运行使用合成/可再分发数据并附重建说明（当前 v0 仍依赖 `real_tokens_v0.npz`，发布前必须处理）。
- **exp9 语料**：`experiments/exp9_behavior_corpus/data/**`（clean v0 与 `exp_full` unfiltered）：SoulChat/aux 许可仅本地研究，**不可再分发**；`exp_full` 含自伤/性/暴力等内容与 PII 风险，**绝对不能公开**；只公开 DATA_CARD/统计/构建脚本与许可限制说明。
- **运行态/证据**：`product/state/`、`product/logs/`、`product/config/measured_runtime.json`、`app/SurgeChat/data/`（含一次真实 2 轮对话）、`app/SurgeChat/logs/`、`experiments/*/runs|logs|state`（可挑选无隐私的汇总/报告）。真实对话日志/状态可能含用户内容，不提交。
- **个人路径/凭据**：bat/lnk 中的 `D:\SurgeMind`、`D:\models\...`；任何 API key/密钥（本项目未用云端密钥；确认无残留）。
- **受限/未决权重**：`experiments/exp8_readout_pilot/checkpoints/exp8_head_*.pt`、`exp13` 训练出的黑盒状态/读出头（若训练数据含受限语料）——公开前按许可与数据来源判断，默认不随包。
- **文献 PDF**（`docs/literature/**/*.pdf`）：不随代码包再分发，保留引用/链接。

## 4. 发布前最小步骤

1. 复制白名单目录到新 release 仓库（不要直接 `git init` 当前 D:\SurgeMind 全量——会带上数据/权重/日志）。
2. 参数化路径：`config/default.json` 的 `model.path`、`app` 启动器 `D:\SurgeMind`、bat/lnk；提供 `custom_model_path.example.json`。
3. 处理 `real_tokens_*`：要么附合成数据生成脚本 + 合成产物作为默认；要么明确“仅研究发布，需用户自备/按 SoulChat 许可获取数据后重建”，并保留 `NOTICE.md`。**当前没有完成 synthetic 替换**，这是公开前最大阻塞。
4. 排除 `state/logs/data`；保留一份脱敏截图（`05_real_smoke.png` 用“小周/加班”非敏感内容，可保留；如用户介意可换 mock 截图）。
5. 添加 LICENSE（由用户决定；注意 Qwen、SoulChat 上游条款与本文档的归属/限制说明）；更新 README 的“实测/限制/安全护栏非临床”。
6. 在干净环境重跑：`python -m unittest`（39/39）、`scripts/selfcheck.py`、`app/tools/verify_all.py`（mock）、`--mock --backend field_real_v1_512_sparse`；真实 Qwen 由用户自备权重后做 2–3 轮 smoke。
7. 若要 exe：PyInstaller onedir（不打包权重），状态/日志默认放 `%LOCALAPPDATA%\SurgeChat`；签名/安装器可选；目前**未打包 exe**。

## 5. 给接手高手的路线图

1. **先读**：`docs/design/CURRENT.md` → `docs/design/APP_GOAL_AND_ALIGNMENT.md`（含用户 19:18 “弦即上下文/多时间尺度”口径与 §6.3 Qwen 输入现状）→ `experiments/exp8_readout_pilot/REPORT.md`（为什么当前手写场/读出头不行）→ `experiments/exp10_v0_scenario_eval/REPORT.md`（安全/行为冒烟与 F17 修复）→ `experiments/exp11_field_scale/REPORT.md`、`exp12_sparse_integration/REPORT.md`（512 稀疏快场）→ `experiments/exp13_context_string/REPORT.md`（弦即上下文诊断 + MS-Ctx 原型）→ `experiments/exp14_readout_selection/REPORT.md`（选取/预算负结果）。
2. **主攻方向（按用户口径）**：弦本身就是动态上下文；黑盒慢弦=L3；时间尺度可多档/连续；运行时不反传。exp13 结果：当前手写场 B≈C≈0（不能替代原文）；**D 原型 MS-Ctx（659k 参数，6 档可学连续 τ=0.61–18.92 轮 + EMA 摘要 + 注意力软读出→6×2048 soft-prefix；历史原文不入 Qwen；离线训练读出 700 step×batch4=2800 条/0.175 epoch）在受控合成 32 条上 recall .719、语义约 .688（A .875/语义 .94；B/C/D_shuf 0），显著超 B/C/D_shuf 但不如 A、错例多近名/词序；exp9 真实 8 条 OOD NLL 3.774 比 C 3.212 更差，不迁移**。→ 方向有信号但非通用上下文、非“弦即上下文”已实现；下一步混真实多轮/加长训练/事实极性/跨分布、按数据-参数比扩；产品仍靠文本历史+安全护栏。注意 D 是“冻结 Qwen 上离线训练读出”的原型，不是手写涨落场/L3 替换；不要把合成 72% 当产品能力。
3. **读出选取/预算（exp14 已完成）**：**8 个词不是瓶颈**——sparse512 72 条 NLL：none 2.8973 最好，topk_8 2.9101，K≥16 显著更差，topk_128 2.9337；概率式/软权重无增益；v0 40 条 none≈topk_8；fact NLL 仅 topk_8 略优不显著；生成仅 none 12 条。**默认保持 top_k=8**；概率式/大 K/软权重只留实验，且需先解决场 top-k 内容与读出机制。`context.py` prefix 双计数已修（§11.9）；预算应历史保留优先并记录 achieved coverage。
4. **安全/产品化**：F17 危机兜底、F09 有害建议规则、prompt v3 已上；**F17 共 8 条（dev 4 + test 4；test 仅 4 条）/更多安全评测仍需人工/专业审阅；exp_full 不能直接做产品训练；产品阶段清洗后再上线**；`--profile experimental` 未重新调稳；`idle_self_talk` 未实现；无真实多轮/IME 验收。
5. **APP 打包**：目前依赖 `.venv` + 源码 + 用户自备权重；PyInstaller/安装器/签名未做；desktop 快捷方式由 `SurgeChat.lnk` 本地生成。

## 6. 当前关键证据索引

- APP：`app/SurgeChat/README.md`、`REPORT.md`、`logs/real_smoke/REAL_SMOKE_RESULT.md`、`logs/real_smoke/ROOT_FINAL_REAL_SMOKE.md`（root 3 轮真机最终验收）、`logs/auto/auto_real_20261218-193628.json`、`logs/tests/verify_all.json`、`screenshots/05_real_smoke.png`
- 产品：`product/surge_chat_v0/README.md` §8.4–8.7、`REPORT.md` §11.7–11.9、`TUNING.md`、`NOTICE.md`
- 实验：`experiments/exp8_readout_pilot/REPORT.md`、`exp9_behavior_corpus/{README,DATA_CARD,DATA_CARD_exp_full}.md`、`exp10_v0_scenario_eval/REPORT.md`、`exp11_field_scale/REPORT.md`、`exp12_sparse_integration/REPORT.md`、`exp13_context_string/REPORT.md`、`exp14_readout_selection/REPORT.md`
- 设计口径：`docs/design/CURRENT.md`、`APP_GOAL_AND_ALIGNMENT.md` §3–6、`FIELD_SETTLE_DIAGNOSTIC_2026-12-18.md`
