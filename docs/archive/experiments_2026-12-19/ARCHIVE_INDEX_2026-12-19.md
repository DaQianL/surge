# 实验失败记录归档索引（2026-12-19 清理后；第二轮：工作区只留 APP+运行时+文本记录）

- 当前 `D:\SurgeMind` 只保留：`app/SurgeChat/`（APP）、`product/surge_chat_v0/`（APP 运行时与资产）、`docs/`（文本记录/归档/文献）、`README.md`、`.venv/`（运行环境）。
- 所有旧实验目录已删除；失败报告/结果摘要/评测文本/manifests 归档在 `docs/archive/experiments_2026-12-19/`（保持原相对结构；2654 个文本文件约 83MB；另含 `exp29_fast_scale_v2/data_text/` 评测文本）。
- 说明：`docs/design/CLEANUP_2026-12-19.md`（第一轮 22.5GB）、`docs/design/CLEANUP_2026-12-19_ROUND2.md`（第二轮只留 APP）；删除清单 `docs/archive/experiments_2026-12-19/DELETED_MANIFEST_2026-12-19.json`。
- 现役代码/资产：`app/SurgeChat/`、`product/surge_chat_v0/surge_chat|surge_string|surge_string_v2` 与 `product/surge_chat_v0/surge_string_v2/assets/`。
- 运行：双击桌面 SurgeChat（默认 `--humanlike --humanlike-realtime`）。
