# 第二轮清理记录：只留 APP + 运行时，其余只留文本记录（2026-12-19 19:25）

> 用户口径：“代码部分只保留 APP 的就行了，不要有重复的和失败的，其他的都只有文本记录就行了。”

## 现在工作区 D:\SurgeMind 只剩
- `app/SurgeChat/`：**APP 本体**（Tkinter GUI、启动器/快捷方式、拟人弦·实时 + 独白、后台 tick、测试/工具/文档、运行数据/日志）。
- `product/surge_chat_v0/`：**APP 必需的运行时引擎与资产**（不是重复代码；APP 通过 `engine_bridge` 调它；含 fast F1d、slow+FiLM v3a、coupled runtime、旧 classic/string 可选入口与旧 ckpt）。`surge_string_v2/assets/{fast,tone,coupled}` 全部保留。
- `docs/`：全部文本记录（设计/失败记录/交接/审计/专家会诊/CURRENT；`docs/archive/experiments_2026-12-19/` 归档 2654 个报告/摘要/清单/日志文本；`docs/literature` 文献 PDF）。
- `README.md`（文本）。
- `.venv/`（3.38GB）：运行 APP 必需的 Python 环境（不是代码/重复项，保留；`.venv_cpu` 已删）。

## 本轮删除（约 3.1GB，累计约 25.6GB）
- `experiments/`（394MB：exp25 原始语料 392MB、exp29 eval/test 文本已转存归档、exp30/31 文档副本）——**目录整体移除**；失败记录/数据摘要全在 `docs/archive/experiments_2026-12-19/`（含 exp29 评测文本 `exp29_fast_scale_v2/data_text/`：7 个文件）。
- `wheels/`（2.02GB 安装包缓存）、`.venv_cpu/`（760MB 重复虚拟环境）、`model_check/`、`runtime/`、根目录安装日志。
- `product/surge_chat_v0/{tests,scripts,logs,state}`（开发测试/旧会话日志；运行时不需要）；`__pycache__` 清理。
- 上一轮（19:17–19:20）已删 `experiments/` 内旧失败实验代码/ckpt/特征/中间 runs/旧训练语料约 22.5GB；现仅文本记录与现役资产保留。

## 保留的旧入口说明（如实）
- APP 可选旧档（`start_surgechat_hybrid.bat` / `start_surgechat_classic.bat` / `start_surgechat_string.bat`）及对应旧代码/ckpt 仍随 APP 运行时保留，属于 APP 可选 fallback，**默认入口是实时纯弦**；若需“只留实时纯弦、把旧档代码/ckpt 也砍掉”，可再做（需同步清理 app 旧档界面/测试，避免坏按钮）。
- 失败/暂不接的纯实验代码（FiLM v1/v2/v3b 训练脚本、soft prefix/steering/hard token/slow→α、P4f slow→fast headroom、旧行为/慢弦实验训练代码等）已随 experiments 删除；只有文本记录留存。
- 未读封存 test（exp29 文本原样归档）；未训 Qwen；未改 APP 默认/资产。

## 验证
- 清理后 APP `--mock --humanlike --humanlike-realtime --auto-test --auto-turns 2`：**exit 0、turns_completed=2、errors=[]**、参数哈希一致、正常关闭（`app/SurgeChat/logs/auto/auto_mock_20261219-192540.json`）；无残留 python 进程。
- 清理前产品全量 135 tests OK（skipped=2，148.7s）；清理未改运行时模块/资产，只删测试/脚本/日志/状态。
- 当前 GPU 空闲基线；无后台任务。
