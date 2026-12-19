# 错误方向数据清理记录（2026-12-18 22:40）

> 用户指示：“把错误数据清一下，省一点空间，但是保留错误记录”。
> 清理原则：只删**训错角色/旧方案/重复派生**的大体积数据、缓存、中间与多余 checkpoint；**保留全部错误记录**（REPORT / README / PLAN / MANIFEST / 结果 summary/eval / 日志 / 代码 / 关键错误文物 ckpt / 统计与重建信息）；不动 product、APP、raw 原始语料、exp9 `exp_full` 主数据、旧基准/机制实验（exp15/18/19/22/23/24 等）、封存 test 原始文件。
> 磁盘：D used **611.16 GB → 598.91 GB**（释放 **12.25 GB**；free 140.5 → **152.64 GB**）。

## 1. 删除清单（共 12.25 GB）

| 目录 | 删了什么（MB） | 为什么可删 | 保留/重建 |
|---|---:|---|---|
| `exp25_corpus_plus` | `data/exp_full_plus/{pairs_train 5920.2, dialogues_train 999.7, pairs_val 96.9, pairs_test 100, dialogues_val 16.8, dialogues_test 17, new_heldout 35.5, official_test 24.7}`；`data/train_natural.jsonl 229.6`；`reports/_work_exp25_min 701.1`（合计 ~8.14 GB） | 旧 `exp_full` 的完整副本+新源拼接（6.9 GB 是旧数据重复）；`train_natural` 是 `train_mix` 子集；`_work` 是构建中间件 | **保留** `data/train_mix.jsonl`（309.6 MB，120k 行/41.1M tokens）、`data/synth_plus/`（80 MB，48k/7.1M tokens）、`exp_full_plus/{README,stats.json,MANIFEST.json}`、`reports/*` 正式报告、README/DATA_CARD/scripts。重建：旧 `exp9_behavior_corpus/data/exp_full` + `exp1.../data/raw`（psydt/cpsycound/roleplay/mindecho/muice/treehole）+ `scripts/build_exp_full_plus.py`（old/new 全量去污染仍 PENDING，见 stats）；`train_natural` 可由 train_mix 过滤 source 重建 |
| `exp26_fast_scale` | `data/cache`（198）、`train_mix_scale.jsonl` 107、`synth_exp25_plus_used.jsonl` 26.5、`synth_natstyle_train.jsonl` 11.9；`checkpoints/{candidates 331.6, periodic 621.6, bench_last.pt 41.4, msctx_scale_best_last.pt 41.4}`；`release/msctx_scale_v3.pt` 41.4（合计 ~1.42 GB） | 旧 fast 训成“历史编码器+soft prefix 适配器”的错误方向（D≈D_shuf、probes 0/35）；中间/周期 ckpt 与重复 release ckpt 无保留价值 | **保留** `REPORT.md`、`README.md`、`PLAN.md`、`MANIFEST.json`、`results/*`（summary/eval/generation_issue 等）、`logs/*`、`src/*`、`release` 代码/文档、`checkpoints/msctx_scale_best.pt`（41.4MB 错误文物，SHA 1B48F2…）、小 eval jsonl。训练数据可由 exp25 train_mix + synth_plus + exp13 重建（配方在 REPORT/PLAN） |
| `exp27_slow_scale` | `data/train_mix.jsonl` 256.3；`checkpoints/{step600, step1200, last, best_gap 各55.4, _fake* 各12.7}`（合计 ~500 MB） | slow 被训成“内容/回答前缀适配器”（reply NLL + fact/state-probe），违反“slow 只做语气/驱力/情绪”；内容方向停训、未做 eval；中间 ckpt/训练集为错误方向产物 | **保留** `checkpoints/slow_scale_seed20261218.pt`（55.4 MB，step1350 错误文物）、`REPORT.md`、`README.md`、`ROLE_REALIGNMENT_DRAFT.md`、`MANIFEST.json`、`logs/` 完整训练日志、`src/`、小 eval/dev jsonl、`data/DATA_CARD.md`/data_stats；数据可由 exp23/exp15/exp25 重建（prepare_data.py + age≤7 过滤 + 603 行去泄漏） |
| `exp28_behavior_scale` | `checkpoints/`（1438.5，仅 smoke/bench 与 eval_only 分类器副本，无主模型）；`data/tokens/`（721.3 派生数组）；`data/labeled_hs_train.jsonl` 82.2（合计 ~2.24 GB） | 旧“当前文本→行为策略”纯 n-gram 扩容方向暂停（行为应重定位为 slow 状态/驱力→行为读出）；尚未训练主模型，派生 token/hs 数组可从 labeled 重建 | **保留** `data/labeled_{train,val,test}.jsonl`（534/10/10 MB，312,193 aux 弱标签）、`data/state_behavior/`、`src/`、`logs/`（含 run_log 重建说明）、PLAN/README/INTEGRATION/REPORT 骨架；samples/results 小文件 |
| `exp29_fast_scale_v2` | `data/{v2_natural.pkl 200.7, v2_stage_b.pkl 31, v2_stage_a.pkl 5.6, v2_eval.pkl 1.2}`（238.5 MB） | 旧“历史编码器+per-token recall head+NLL”方案被用户 22:26/22:32 纠偏取消，从未上卡/训练；pkl 是旧方案缓存 | **保留** `src/*`、`logs/*`、`data/*.jsonl` 小 eval/dev、`v2_stats.json`（作为旧方案记录）；新 fast 转到 `exp30_fast_field_recall`（99 MB，保留） |

## 2. 明确保留（未动）
- **product** `product/surge_chat_v0`（74MB）、APP `app/SurgeChat`、`product/logs`、config、状态文件：未动。
- **原始数据** `exp1.../data/raw`（2.59GB：SoulChat/PsyDT/CPsyCounD/roleplay/Muice/MindEcho/TreeHole/fineweb 等）、`exp9_behavior_corpus/data/exp_full`（6.485GB 主对话集）、exp9 其他 v0 文件：未动；`exp9` 的 old val/test SHA 仍原样。
- **旧基线与机制证据**：exp15（0.66M fast 负结果）、exp18（行为头旧基线，1.735GB）、exp19（slow L3 负结果）、exp22（涌现遗忘 v2）、exp23（slow v2）、exp24（场边级再绑/竞争/耐久）、exp16/17/21 等：全部保留，不删报告/结果/数据（错误记录/历史对照）。
- **正在进行的 fast-field 原型** `exp30_fast_field_recall`（99MB）：保留。
- **错误记录/文档**：`exp26/REPORT.md`、`results/summary_scale.md`、`exp27/ROLE_REALIGNMENT_DRAFT.md`、`exp28/logs/run_log.md`、`docs/design/ARCHITECTURE_ROLES.md`、`CURRENT.md`、`ALIGNMENT_AUDIT_2026-12-18_2046.md` 等保留并更新。

## 3. 备注
- 本次删除为永久删除（不进回收站）；删除前已核对绝对路径均在 `D:\SurgeMind\experiments\exp25–29` 下；删除后已抽查保留记录/数据存在（见清理命令输出与 CURRENT 22:40 条）。
- `exp25` 的 `exp_full_plus` 大文件不是“错误角色产物”，是**旧 exp_full 的重复副本+可重建派生**；保留紧凑的 `train_mix`（120k 行，含旧 48k+新 24k 自然 + 48k 合成）和 `synth_plus`，不影响后续 fast/slow 用数据；`train_mix` 的 old/new 去污染仍 PENDING（stats 已标），使用时注意。
- `exp18`（1.735GB）仍含旧行为头数据/隐藏特征缓存；暂保留作旧基线记录；若后续确认不再需要，可再清其派生缓存（不删 REPORT/ckpt 记录）。
- 重建/引用前先看各目录 `MANIFEST.json`、`README.md`、`logs/run_log.md`；不要引用已删文件。
