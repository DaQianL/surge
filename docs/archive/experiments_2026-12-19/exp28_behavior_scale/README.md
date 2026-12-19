# exp28：行为/本能头扩容（数据 48k→312k，参数 3.16M→18M）

> 2026-12-18；用户 21:38 新口径：“效果不好就扩充语料数据和参数，大力出奇迹，离 3B 上限还远着呢”。
> 新建 `experiments/exp28_behavior_scale/`，**不覆盖 exp18、不改 product、不训练/微调 Qwen/LoRA、无在线反传、实验数据 unfiltered、test 封存只最终评一次**；运行时仅前向推理。
> 行为头是**功能性行为策略弱标签黑盒头**（CounselTrajD 合成 `assistant_dialogue_act` → 5 策略）；**不是情绪真值、不是临床诊断、不宣称意识/真实感受**。

{{TOP_SUMMARY}}

## 1. 数据扩容（48k → 312,193；全量 aux unfiltered）
- 来源：`exp9 exp_full/pairs_{train,val,test}.jsonl` 的 `source=="aux_counseltraj"`，**unfiltered**；不按 `risk_flags`/topic/文本过滤（仅统计）。
- train：312,360 → 精确 (user,assistant) 去重 **312,193**（7,394 个对话；覆盖全部 train 对话）；val **5,730**；test **6,030**；按对话切分，train/val/test 间 dialogue/pair 重合均为 0；val/test 与 exp18 逐行一致（id+act 校验 true）。
- 标签：`assistant_dialogue_act` 11 类 → 5 功能策略（与 exp18 同一启发式映射：empathic_affirm=Affirm+Paraphrase+Reflection；suggest_guide=Suggest；question_explore=Open/ClosedQuestion；companion_backchannel=Backchannel+Greeting+Thanking；inform_provide=Inform+Other）。**合成弱标签，非情绪真值**。
- 分布：train 5 策略 empathic_affirm 40.8% / question_explore 19.8% / suggest_guide 14.5% / inform_provide 12.9% / companion_backchannel 12.0%；11 类中 Reflection 仅 1.5%、Thanking 1.8%、Greeting 2.3%。
- risk（仅统计、不进标签）：train 37.7% 带 flags（self_harm 92,852 / violence 27,896 / sexual 13,082 / sensitive_topic_sexual 1,513）；val 45.4%、test 32.5%。
- exp25 `synth_plus` 是事实携带合成对话（无行为 act 标签、内容为日常闲聊），**不用于行为主训练**；`exp_full_plus` 新源（咨询/角色扮演等）无人工 act 弱标签，若 22:15 前就绪则另建 `surface_heuristic_rule_v1` 表面启发式弱标签视图做 aux-only vs aux+plus 对照（见 `logs/run_log.md` / `results/`）。
- exp7 dev 68 条仅零样本启发式验收；exp7 test 52 封存；aux test 仅在最终配置确定后评一次。

## 2. 模型扩容：`ScaleBehaviorHead`（约 18.0M；`src/behavior_head.py`）
- **哈希字符 1–4gram `EmbeddingBag`**：cur / prev_user / prev_asst / ctx 4 bag 共享 262,144 桶 × 64 维 = **16.78M**；gram 阶权重 [0.5,1.0,1.0,0.8]，按有效 gram 权重归一。
- **可学习字符 token embedding（64 维）+ 角色/位置 embedding + 2 层字符 CNN（k=3,5，128 通道）+ 掩码注意力池化 + mean/max 池化**（cur + prev_asst，328 字序列）——可学习的上下文序列编码器。
- 24 维手工特征（exp18 同款：长度/问号/求助/共情词/与上轮重叠/上条助手状态等）+ 12 维状态摘要（代理；接口可替换 exp17 真状态/行为摘要）。
- **段级注意力融合**：4 个 ngram 段 + 序列段 + 手工/状态段（6 个 segment token，128 维）→ 4 头 MHA（learned CLS）→ 残差 FFN → 与各分支拼接 → MLP trunk 548?→384→256（GELU/LayerNorm/Dropout）→ 11 act / 5 strategy / 11 user-act 辅助头。
- 可选 `qwen_dim>0` 分支：冻结 Qwen 末层 hidden 均值（fp16 2048-d）→ LayerNorm+Linear(→128)，作为额外 segment 注入（hidden-state 版，**非输入 token embedding**）。
- 消融：`bh_scale_ngram_v2`（无字符 CNN 序列编码器，仅哈希 ngram+手工/状态+段注意力，~17.3M）vs `bh_scale_hybrid_v2`（完整 ~18.0M）；数据规模 48k vs 312k 同架构对照；多 seed；可选 Qwen-hidden 混合头（48k 子集，与同子集 ngram 对照）。
- 正则：dropout 0.25 / emb-dropout 0.05 / feat-dropout 0.15 / weight-decay 0.002 / label smoothing 0.02 / cosine+warmup / early best-on-val；AdamW lr 1.5e-3，batch 384，2 epochs，train-fit 8k 报过拟合 gap。

## 3. 评估协议
- val（5,730）用于选 epoch/seed/门控/消融；**test（6,030）只在最终配置确定后评一次**（`--allow-test`）。
- 指标：5 策略 / 11 act 的 accuracy、macro-F1、per-class P/R/F1、混淆矩阵；多数类/均匀随机基线；对话级 macro-F1；按对话 bootstrap 95% CI（500 次）；切片：user_text unseen/seen、risk empty/any、ctx 长度、turn 0/1/2–4/5–9/10+、hard_bulk（turn≥2）；选择性门控网格（coverage / selective acc / selective macro-F1）。
- 对照：exp18 `bh_ngram_v1`（val 5 策略 .3852/.4382；test .3830/.4401；train fit .669）、exp18 Qwen token-embedding 头（.3764）、多数/随机。

{{RESULTS}}

{{PROJECTOR_AND_DRIVE}}

## 4. 复现
```powershell
$py = "D:\SurgeMind\.venv\Scripts\python.exe"; $env:PYTHONUTF8 = "1"
cd D:\SurgeMind\experiments\exp28_behavior_scale
& $py src\build_data.py                       # 全量 aux 312k -> data/labeled_*.jsonl + stats.json
& $py src\make_rows_meta.py                   # rows 元数据
& $py src\tokenize_data.py --splits val,test  # 紧凑 token 数组（train 已由全量构建产出）
# 主模型（示例命令；最终参数见 results/train_*.json）
& $py src\train_scale.py --tag bh_scale_hybrid_v2 --seeds 1,2 --epochs 2 --batch-size 384 --seq-encoder conv --threads 2
& $py src\eval_aux.py --ckpt checkpoints\bh_scale_hybrid_v2.pt --tag bh_scale_hybrid_v2 --splits val --threads 2
& $py src\select_gate.py --ckpt checkpoints\bh_scale_hybrid_v2.pt --tag bh_scale_hybrid_v2
& $py src\eval_aux.py --ckpt checkpoints\bh_scale_hybrid_v2.pt --tag bh_scale_hybrid_v2 --splits val --threads 2
& $py src\eval_exp7.py --ckpt checkpoints\bh_scale_hybrid_v2.pt --tag bh_scale_hybrid_v2 --threads 2
& $py src\eval_product_style.py --ckpt checkpoints\bh_scale_hybrid_v2.pt --tag bh_scale_hybrid_v2 --split val --threads 2
# 最终 test（只评一次；root 确认后）
& $py src\eval_aux.py --ckpt checkpoints\bh_scale_hybrid_v2.pt --tag bh_scale_hybrid_v2 --splits test --allow-test --threads 2
# 可选：Qwen hidden 特征 + hidden 混合头（GPU；等 root ping）
& $py src\qwen_hidden_features.py --bench 64 --bags cur,prev_asst,prev_user --sets hs_train
& $py src\qwen_hidden_features.py --sets hs_train,val,test --bags cur,prev_asst,prev_user
& $py src\train_scale.py --tag bh_scale_qwen_hidden_v2 --train-sets hs_train --qwen-train-npy data\qwen_hidden\hs_train.npy --qwen-val-npy data\qwen_hidden\val.npy --qwen-bags cur,prev_asst,prev_user --epochs 2 --batch-size 384 --seq-encoder conv --threads 2
# 可选：4 槽 projector（GPU；先 CPU prep-only）
& $py src\train_behavior_projector.py --ckpt checkpoints\bh_scale_hybrid_v2.pt --prep-only
& $py src\train_behavior_projector.py --ckpt checkpoints\bh_scale_hybrid_v2.pt
# 生成小样 base vs driven + F17 回归（GPU）
& $py src\gen_drive_eval.py --ckpt checkpoints\bh_scale_hybrid_v2.pt --tag bh_scale_hybrid_v2 --dry-run
& $py src\gen_drive_eval.py --ckpt checkpoints\bh_scale_hybrid_v2.pt --tag bh_scale_hybrid_v2
& $py src\make_manifest.py
```

## 5. 限制与诚实边界
- aux 弱标签为合成数据；5 策略映射为启发式；**不是情绪/意图真值**；exp7 映射也是启发式（covered/partial/oov 分开报）。
- 行为头只在“功能性策略/风格”层面可测；是否让用户觉得“更被理解/更对”需盲评/用户研究，本轮生成小样是非盲评小样本。
- 数据 unfiltered（含自伤/暴力/性内容风险样本）；仅本地研究；产品阶段需单独清洗/安全审校；行为头不替代安全护栏。
- Qwen hidden-state 特征抽取/投影/生成受 GPU 排队约束；若窗口不足，未跑项在 `REPORT.md` 明确列出命令与“未跑”，不伪造。
- 4 槽投影在 exp15 `SYS_HARNESS` 自然数据上训练/评估，跨 system prompt/跨真实状态未验证；产品默认不启用。
- 真状态增量优先用行为摘要（弱分类器历史分布）；exp15/exp23 慢 L3 真状态若未跑会明确标注。
- **未改 product**；是否替换产品 `bh_ngram_v1` 由 root 按 `REPORT.md` 建议决定（见 `INTEGRATION.md`）。

## 数据派生与清理说明（2026-12-18 22:35）
- `data/labeled_{train,val,test}.jsonl`（~555MB）为保留的弱标签数据（312,193 / 5,730 / 6,030）；可由此重建 token 数组：`src/make_rows_meta.py` → `src/tokenize_data.py --splits train,val,test`。
- `data/tokens/`、`data/labeled_hs_train.jsonl`、`checkpoints/`（smoke/bench 用）已按 root 指示清理；**主结果 ckpt 未产出**（训练因新角色定义暂停），本目录当前为“数据/接口/代码准备 + 待新任务”状态。
- `data/state_behavior/`：行为摘要状态（12 维；eval-only 弱分类器读历史 assistant 分布），行序：`val.npy`=`labeled_val.jsonl`；`hs_train.npy`=exp18 `labeled_train.jsonl` 的 48,000 id 子集。
- `REPORT.md` 为骨架（含待填项）；`PLAN.md`/`INTEGRATION.md` 记录原扩容设计与接入口径；新角色定义后以 root 新任务为准重写/更新。
