# exp18：行为/本能黑盒头（行为策略 → 真正驱动回复）

> 2026-12-18；SurgeMind 行为/本能黑盒头原型。**未进产品**（由 root 接入 `product/surge_chat_v0` 实验模式/APP）；**不是情绪真值**、不是白盒情绪槽、不宣称意识/真实感受；实验阶段数据**不做安全过滤**（exp9 exp_full unfiltered，aux 弱标签）；不训练/微调 Qwen、不加载 LoRA；运行时仅前向、无在线反传；黑盒优先；总参数 <3B / 8GB 卡；本行为头约 3.16M 参数。

## 一句话结论（详见 REPORT.md）

CPU 主基线（哈希字符 n-gram + 手工特征 + 代理状态摘要，3.16M 参数）在 aux val 上 5 策略 macro-F1 约 0.38 / 11 类 act macro-F1 约 0.30，**明显高于多数类（0.117 / 0.031）与随机（0.189 / 0.083）**，但 top-1 accuracy 只比多数类高约 2–6pt，inform/Other/Reflection 等类仍弱；不是“情绪识别”，也不是已解决。**驱动闭环（已跑真实 Qwen 小样）**：行为头输出策略 → 短 system 行为指令（gate 控制/危机旁路）→ 冻结 Qwen3.5-2B 上 49 次 base vs driven 生成：aux gated 15 条 **14/15 改变**、回复 act 弱分类器命中预测策略 **0.267→0.400**；问号率 0→0.133；但方向性弱（companion 0/3、question 1/3、inform 无改善）、预测==弱 gold 仅 0.40、无盲评、样本小（详见 REPORT §7.2、`samples/base_vs_driven_bh_ngram_v1.md`）。**Qwen token-embedding 混合头（3.56M）为阴性/持平**：val 5 策略 macro-F1 0.3764 vs 同 seed 纯 n-gram 0.3735（主 ckpt 0.3852）；hidden-state 版未跑（REPORT §8）。行为头 ckpt、自包含接口、产品接入片段均已交付（`INTEGRATION.md`）。

## 目录

```
exp18_behavior_head/
├── PLAN.md                 # 先写好的简短计划（口径/标签/模型/评估/驱动）
├── README.md               # 本文件
├── REPORT.md               # 结果、消融、驱动小样、限制与未跑项（中文）
├── INTEGRATION.md          # 给 root/exp17 的 ckpt 字段、API、产品接入片段、参数口径、安全边界
├── src/
│   ├── behavior_head.py    # 自包含模型 + 推理 + 驱动 + 安全旁路 + CLI（主交付接口）
│   ├── build_data.py       # aux 标签/统计/采样（只读 exp9 exp_full）
│   ├── train_ngram.py      # CPU 主基线训练/消融/多 seed（可选 Qwen token-embedding 混合）
│   ├── eval_aux.py         # aux val/test：macro-F1/per-class/多数/随机/对话 bootstrap/切片/门控
│   ├── eval_exp7.py        # exp7 dev 68 条零样本策略命中（启发式 family→allowed；test 封存）
│   ├── reply_act_eval.py   # eval-only 回复 act 弱分类器（生成小样用；不进产品）
│   ├── qwen_emb_features.py# GPU：冻结 Qwen 输入 token embedding 均值（可选 Qwen 特征头）
│   ├── gen_drive_eval.py   # GPU：base vs behavior-driven 生成 + 安全回归 + 并排样例
│   └── metrics_utils.py    # numpy 分类指标/confusion/bootstrap
├── data/                   # labeled_{train,val,test}.jsonl（48k/5,730/6,030）；stats.json；featcache/
├── checkpoints/            # bh_ngram_v1.pt（主）+ config；消融/多 seed；eval_only_reply_act.pt
├── results/                # train_*.json、aux_metrics_*.json、exp7_dev_strategy_*.json、gen_*、preds_*
├── samples/                # exp7_dev_strategy_*.md、base_vs_driven_*.md
└── logs/                   # 关键运行日志
```

## 数据与标签（是什么 / 不是什么）

- **来源**：`experiments/exp9_behavior_corpus/data/exp_full/pairs_{train,val,test}.jsonl` 中 `source=="aux_counseltraj"` 的 **unfiltered** aux 对（train 312,360 / val 5,730 / test 6,030；按对话切分，无 dialogue 交叉；train 精确 (user,assistant) 去重 167 → 312,193）。**不按 risk_flags/topic/文本过滤**；risk 只做聚合统计与低风险样例挑选。`test` 封存，只在最终配置确定后评估一次。
- **采样**：train 均匀抽 48,000 对（固定 seed 20261218；覆盖 7,389/7,394 个 train 对话；每条对话平均 42 对 → 近全对话覆盖）；val/test 全量。构建细节/分布见 `data/stats.json`。
- **标签**：`assistant_dialogue_act` 11 类（Affirm/Paraphrase/Reflection/Suggest/OpenQuestion/ClosedQuestion/Backchannel/Greeting/Thanking/Inform/Other），聚合为 5 个**功能策略**（映射启发式、单标签、覆盖 11 类）：
  - `empathic_affirm` 共情确认 ← Affirm+Paraphrase+Reflection
  - `suggest_guide` 建议指导 ← Suggest
  - `question_explore` 提问探索 ← OpenQuestion+ClosedQuestion
  - `companion_backchannel` 陪伴回应 ← Backchannel+Greeting+Thanking
  - `inform_provide` 信息提供 ← Inform+Other
- **不是**：情绪真值、用户真实意图、临床/心理诊断；**CounselTrajD 是合成弱策略标签**（辅助语料），模型学到的是“这类对话里下一句助人回复的常见行为方式”。**不做安全过滤**：train 采样中 37.8% 带 `risk_flags`（仅统计，不进标签）；F17 安全训练/评估不混入；`test` 仅最终评估。
- **exp7**：只用 dev 68 条（16 功能家族×4 + F17×4）做**零样本**策略命中验收；family→allowed 规则运行前写定（`eval_exp7.py` 的 `FAMILY_RULES`），分 covered/partial/oov/safety_gate；**exp7 test 52 条封存未用**。

## 模型

`NgramBehaviorHead`（`src/behavior_head.py`）：
- 输入 bag：`cur`（当前用户消息，200 字）/ `prev_user`（上一条用户，140）/ `prev_asst`（上一条助手，140）/ `ctx`（更早上下文，180）；字符 1/2/3-gram 确定性滚动哈希到 131,072 桶 → 共享 `EmbeddingBag` 均值（24 维），4 bag 拼接；
- 24 维手工特征（长度、问号/感叹、疑问/求助/问候/感谢/自述线索、共情/负性词、与上轮重叠、上条助手是否问句/短应答、上下文轮数等）；
- 可选 12 维状态摘要（`STATE_KEYS`；训练期=确定性代理摘要；exp17 可替换为真实弦状态）；
- 共享 trunk（Linear 96 + LayerNorm + GELU + Dropout）→ 11 类 act 头 + 5 类 strategy 辅助头（+ 可选 user-act 辅助头；+ 可选 Qwen token-embedding 投影）；
- 参数 ~3.16M（emb 3,145,728 占绝大部分）；数据-参数比：48,000 / 3,160,240 ≈ 0.0152 对/参数（稀疏哈希特征；有效非零参数远少于总表）。
- 训练：CPU，AdamW，class-weighted CE（sqrt 逆频率）+ 0.5×strategy CE（+ user-act 辅助），label smoothing 0.02，dropout 正则；按 val strategy5 macro-F1 选 epoch/seed；test 不参与。

## 复现命令

```powershell
$py = "D:\SurgeMind\.venv\Scripts\python.exe"
cd D:\SurgeMind\experiments\exp18_behavior_head
# 1) 数据/标签
& $py src\build_data.py
# 2) 主模型（多 seed；以最终 REPORT 记录的参数字串为准）
& $py src\train_ngram.py --tag bh_ngram_v1 --limit-train 48000 --epochs 2 --seeds 1,2,3 --dropout 0.3 --emb-dropout 0.1 --feat-dropout 0.2 --weight-decay 0.001 --class-weight sqrt --user-act-weight 0.3 --threads 2
# 3) aux val（调参/选型）/ test（仅最终）
& $py src\eval_aux.py --ckpt checkpoints\bh_ngram_v1.pt --tag bh_ngram_v1 --splits val --threads 2
& $py src\eval_aux.py --ckpt checkpoints\bh_ngram_v1.pt --tag bh_ngram_v1 --splits test --allow-test --threads 2
# 4) exp7 dev 策略命中
& $py src\eval_exp7.py --ckpt checkpoints\bh_ngram_v1.pt --tag bh_ngram_v1 --threads 2
# 5) 接口自测 / dry-run
& $py src\behavior_head.py --ckpt checkpoints\bh_ngram_v1.pt --selftest
& $py src\gen_drive_eval.py --ckpt checkpoints\bh_ngram_v1.pt --tag bh_ngram_v1 --dry-run --threads 2
# 6) GPU 窗口（不与 exp15 并发；先确认显存空闲）：base vs driven 小样
& $py src\gen_drive_eval.py --ckpt checkpoints\bh_ngram_v1.pt --tag bh_ngram_v1
# 7) 可选：Qwen token-embedding 混合头（GPU 提取 → CPU/GPU 训练 → val 对比）
& $py src\qwen_emb_features.py --splits train,val,test
& $py src\train_ngram.py --tag bh_qwen_tokemb_v1 --limit-train 48000 --epochs 2 --seeds 1 --dropout 0.3 --emb-dropout 0.1 --feat-dropout 0.2 --weight-decay 0.001 --class-weight sqrt --qwen-emb-dir data --threads 2
```

## 边界与未完成项（详见 REPORT）

- 这是**原型**：未进产品；驱动小样只在少量 held-out 样例上做（非盲评、样本小、无统计显著性结论）。
- aux 弱标签/合成语料；exp7 映射是启发式，5 策略覆盖不了“设界/拒绝/修复/安全”等动作（OOV 家族）；F17 安全门单独由产品安全层处理，行为头必须旁路。
- 6 倾向只有 4 个有启发式映射；avoid/alert 不由行为头估计（返回 None）。
- Qwen hidden-state 行为头 / 软前缀驱动 / 更大规模与更多 seed 的 GPU 消融：受 GPU 排队限制；若窗口内未完成，`REPORT.md` 明确列“未跑/待跑”与命令，不伪造结果。
- 实验阶段数据 unfiltered；任何产品阶段清洗/上线需单独复核（不在本实验范围）。
