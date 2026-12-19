# exp31 SlowAffect — STATUS（2026-12-18 22:45）

> ## ⚠️ SUPERSEDED（2026-12-18 22:47 用户新口径）
> 用户 22:47：slow 也要黑盒、不用显式手写标签；输出 token 与底座对齐。**本目录手写 10 维 tone + 5 策略/11 act 方案作废/仅留草稿（superseded，未执行、无 data/ckpt/results）**，不开训、不再写手写标签代码。新方案：`docs/design/SLOW_BLACKBOX_AND_ALIGNMENT.md` + 本目录 `SUPERSEDED.md`；明天新建 `experiments/exp31_slow_blackbox/` 最小 pilot（`h_slow→K×2048 soft tokens`；冻结 Qwen 回复隐状态低秩/风格目标 + 内容泄漏对抗/正交 + 时间连续 + direct 语气测试；无 reply NLL/fact/state-probe/手写标签）。今日继续暂停、无进程/无 GPU 占用；exp27 记录/product/封存 test 未动；待命。

## 给 root 的 3–5 行状态
1. **已按用户 22:41 暂停**：未启动 exp31 训练/特征构建/重 CPU；无 exp31 进程、未占 GPU；exp27 错误记录与保留文物未动；product 未动。
2. **训练框架与目标已落盘** `experiments/exp31_slow_affect/`：`PLAN.md`（数据/10 维弱 tone+5策略/11act、模型/损失/评估/明日步骤）、`src/slow_affect.py`（弱标签/特征/SlowAffectNet 12×48=576/τ 0.25–128 轮/10-d state+heads+runtime+condition_text）、`src/build_features.py`、`src/train_slow_affect.py`、`src/eval_slow_affect.py`、`README.md`。
3. **明日只需执行**：`build_features → train main + cur-only → eval val →（定稿后）test 一次 → exp7 dev → REPORT/MANIFEST`；预计 15–25min CPU（2 线程、<1.5GB）；具体命令见 `PLAN.md` §7 / `README.md`。
4. **红线**：无 reply NLL/fact/内容目标/内容读出/Qwen 反传/生成；weak tone 是启发式弱代理非情绪真值；test 封存只评一次；train 为 1/5 dialogue 分层 ~62k 子集（报告注明，不冒充 312k 全量）；不改 product。
5. **待 root 明确恢复**后再跑；当前待命。

## 已完成（本次 22:39–22:45，仅文档+代码，不运行）
- **22:47 口径更新**：已读 `docs/design/SLOW_BLACKBOX_AND_ALIGNMENT.md`；写入 `SUPERSEDED.md` 并在 README/PLAN/STATUS 顶部标 SUPERSEDED；旧手写 10 维/5/11 方案仅留草稿、不执行、不删记录；未启动任何训练/数据/新进程/GPU；明日新建 `exp31_slow_blackbox` 最小 pilot。
- 读取 `ARCHITECTURE_ROLES.md`、exp28 数据/stats/README、exp7 scenarios、exp28 eval_exp7 FAMILY_RULES、exp7 基线。
- 设计并落盘 10 维弱 tone/drive 标签、84 维消息特征（20 手工 + 64 hashed char 2/3-gram）、SlowAffectNet（12×48=576 状态、τ 12 档 0.25–128 轮可学、10-d state、5 strategy / 11 act / 10 tone heads、next-state transition）、损失（策略/act CE + tone BCE + next-state MSE，无 NLL/fact/shuf-NLL）、评估协议（weak metrics、cur-only/SlowZero/SlowShuf/+history、连续性/惯性/τ、同 current 不同 history、exp7 dev、内容泄漏反向探针）、明日步骤与命令。
- 代码骨架：`slow_affect.py`（完整模型/弱标签/特征/runtime/condition_text）、`build_features.py`、`train_slow_affect.py`、`eval_slow_affect.py`；已 `py_compile` 通过（见下），**未运行任何数据构建/训练/评估**。

## 未做 / 待做（明日恢复后）
- [ ] `build_features.py` 实跑（train 1/5 dialogue 抽样 ~62k；val 5,730；test 6,030 特征预计算但不评；exp7 dev 68）
- [ ] tone 弱标签分布检查（`feature_stats.json`；若维度过偏再调整词表/阈值；不改 test）
- [ ] 训练主模型（4 epochs，batch anchors 128，2 线程，约 3–6min）；训练 cur-only 基线（约 3–6min）
- [ ] val 评估：weak macro-F1/acc/MAE、消融、连续性/惯性/τ、同 current 不同 history、内容泄漏探针、样例表
- [ ] val 定稿后 test 仅一次（`--allow-test`）；exp7 dev 外部验收（只读 dev 68；test 52 封存）
- [ ] 写 `REPORT.md`/`README.md`/`MANIFEST.json`/`results/`；报告弱标签噪声、train 子集、单 seed、无 Qwen direct 验证等局限
- [ ] （后续、等 root/GPU）Qwen 语气 direct 小测：固定内容 prompt 只换 slow state/condition；独立 judge/人工盲评；不改 slow 训练目标
- [ ] 若时间/资源允许：全量 312k 复验；多 seed；Qwen hidden/CPU embedding 特征对照；内容泄漏对抗/瓶颈

## 当前文件清单（22:48）
- `SUPERSEDED.md`（22:47 新口径声明与新旧对照，**先读这个**）、`PLAN.md`/`README.md`/`STATUS.md`（旧稿+顶部 SUPERSEDED 标记）、`src/slow_affect.py`、`src/build_features.py`、`src/train_slow_affect.py`、`src/eval_slow_affect.py`（旧手写方案草稿，未运行，不据此开训）。
- 未生成：`data/`（空/未建）、`checkpoints/`、`results/`、`logs/`、`MANIFEST.json`、`REPORT.md`（待训练/评估后写；当前只有计划与骨架）。
- **未动**：`experiments/exp27_slow_scale/`（停训/清理后记录保留）、`product/`、`exp19/exp23`、封存 test。

## 恢复命令（完整见 PLAN §7 / README）
```powershell
cd D:\SurgeMind\experiments\exp31_slow_affect
$py="D:\SurgeMind\.venv\Scripts\python.exe"; $env:PYTHONUTF8="1"
& $py -m py_compile src\slow_affect.py src\build_features.py src\train_slow_affect.py src\eval_slow_affect.py
& $py src\build_features.py --train-mod 5 --out-dir data
& $py src\train_slow_affect.py --tag main --out checkpoints\slow_affect_best.pt --epochs 4 --batch-anchors 128 --threads 2 --max-train-seconds 600
& $py src\train_slow_affect.py --tag curonly --out checkpoints\slow_affect_curonly.pt --cur-only --epochs 4 --batch-anchors 128 --threads 2 --max-train-seconds 600
& $py src\eval_slow_affect.py --ckpt checkpoints\slow_affect_best.pt --cur-only-ckpt checkpoints\slow_affect_curonly.pt --tag v1 --splits val --threads 2
& $py src\eval_slow_affect.py --ckpt checkpoints\slow_affect_best.pt --cur-only-ckpt checkpoints\slow_affect_curonly.pt --tag v1 --splits exp7dev --threads 2
# 仅 val 定稿后一次：
& $py src\eval_slow_affect.py --ckpt checkpoints\slow_affect_best.pt --cur-only-ckpt checkpoints\slow_affect_curonly.pt --tag v1 --splits test --allow-test --threads 2
```
