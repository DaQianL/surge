# exp28 运行日志（行为/本能头扩容）

- 21:40 启动；读 exp18/exp9/exp17/exp23/exp25 口径与代码；回复 lead 计划（数据/模型/训练/GPU/时长）。
- 21:42 建目录；写 `src/behavior_head.py`（ScaleBehaviorHead ~18.0M；哈希 1–4gram 262k×64 + 字符 emb+CNN+注意力池化 + 段注意力融合 + 11/5/11 头；可选 Qwen hidden 分支；驱动/安全旁路与 exp18 同契约）。
- 21:43 `build_data.py`：exp9 exp_full aux 全量；train 312,360→去重 312,193；val 5,730 / test 6,030 与 exp18 逐行一致（id+act 校验 true）。build 30.9s；`labeled_train.jsonl` 560MB。
- 21:46–21:48 `tokenize_data.py`：vocab 3,595 字符（train 覆盖 100%）；train token 数组（seq 499.5MB memmap + lens/hand/state/y_*）落盘完成。**risks**：root 因系统内存一度不足（fast-scale GPU 训练占 ~3GB）强杀 tokenize 进程两次；第一次已写完 train 数组，已恢复移动至 `data/tokens/`。按 lead 要求暂停全部 python 计算，仅写代码/文档（val/test tokenize + rows meta 待内存恢复/ping）。
- 21:49–21:55 写 `train_scale.py` / `eval_aux.py` / `make_rows_meta.py` / `make_subset.py` / `qwen_hidden_features.py` / `train_behavior_projector.py` / `select_gate.py` / `eval_product_style.py` / `build_plus.py` / `build_behavior_state.py` / `make_manifest.py` / `PLAN.md` / `INTEGRATION.md`。
- 备注：exp18 门控选的是 `min_top_prob=0.35, min_margin=0.10`（val coverage 0.7024, selective acc .4919, macro-F1 .4302），本实验同样只从 val 网格选门控（`select_gate.py`），不碰 test。
- 备注：产品/exp17 adapter 以 `context=[]` 调行为头；新增 `eval_product_style.py` 量化该形态掉点，并在 INTEGRATION 给出 adapter 传 history 的建议。

## 22:21–22:35 暂停与角色重定位（root/lead 指令）
- 22:21 两个 312k 训练进程刚启动即因 free virtual 一度 1.86GB 被要求暂停并 kill（未产生 epoch 结果；`checkpoints/` 仅 smoke/bench 小 ckpt，无主模型）；22:22 运行 `build_behavior_state.py`（轻量）产出 `data/state_behavior/{hs_train,val}.npy`（行为摘要状态：eval-only 回复 act 分类器读历史 assistant 的 5 策略分布 + n_prev_asst + user_question_rate；48,000 / 5,730 行）。
- 22:17 观测 slow-scale 的 Qwen eval 结束、free virtual 13GB 后，恢复了轻量步骤并完成：`data/tokens/` 全量 train/val/test 紧凑数组、`rows_*.json`、`labeled_hs_train.jsonl`（48k，按 exp18 labeled_train id 匹配）与 `data/tokens/hs_train_*`。
- 22:32 用户新口径：语气/底层欲望/情绪是 slow 的事；说话造词是底座；fast 只召回 token。行为/本能头应重新定位为 **slow 状态 → 行为策略/回应方式的功能读出**（或 slow 的一部分），不是纯当前文本 n-gram 分类/内容生成。root 指示暂停训练/上卡，等新任务定义。
- 22:35 root 清理：删除 `checkpoints/`（仅 smoke/bench，无主模型）、`data/tokens/` 派生数组、`data/labeled_hs_train.jsonl`；保留 `data/labeled_{train,val,test}.jsonl`、`data/state_behavior/`、`src/`、`logs/`、文档骨架。
  - 重建派生数组：`python src/make_rows_meta.py` → `python src/tokenize_data.py --splits train,val,test`（约 90s，需内存恢复后）；`hs_train` 子集：`python src/make_subset.py --name hs_train --match-exp18`。
  - `data/state_behavior/val.npy` 行序 = `labeled_val.jsonl`；`data/state_behavior/hs_train.npy` 行序 = exp18 `labeled_train.jsonl` 的 48,000 个 id（即 `make_subset --match-exp18` 的结果）。
- 待命：等 root 发“slow 状态/驱力 → 行为读出”的新任务定义；已有 `ScaleBehaviorHead`（输入可换成 slow 状态向量/行为策略摘要）、`behavior_feature16` 布局、投影器与行为状态脚本可复用。

## 22:41 今日暂停（用户口径）
- 用户 22:41：今天先到这里，暂停；保持待命、不启动训练/CPU/GPU；保留 exp28 labeled 数据/日志/角色重定位笔记；root 明日把训练框架写入 `docs/design/TRAINING_FRAMEWORK_FAST_SLOW_2026-12-18.md`。
- 最终状态：**无主模型 ckpt、无 test 评测、未上卡、未改 product/exp18**；保留 `data/labeled_{train,val,test}.jsonl`（312,193/5,730/6,030；unfiltered aux 弱标签）、`data/state_behavior/{hs_train,val}.npy`（12 维行为摘要状态）、`src/`（18.0M ScaleBehaviorHead + 训练/评估/驱动/投影/hidden/行为状态脚本）、`logs/`（build/tokenize/smoke/bench/run_log）、PLAN/README/INTEGRATION/REPORT 骨架 + `data/stats.json`。
- 已按要求停止：22:21 两个 312k 训练进程已 kill（仅 smoke/bench 小 ckpt 曾落盘，已被 root 清理）；22:22 行为摘要状态构建后无其它计算；未启动 GPU。
- 待明日新任务定义：行为/本能头重新定位为 **slow 状态（语气/驱力/情绪）→ 行为策略/回应方式的功能读出**；可复用 `ScaleBehaviorHead`（输入换 slow 状态）、`behavior_feature16`/4 槽 projector、`state_behavior`、eval_aux/exp7 口径与弱标签数据。
