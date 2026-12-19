# exp28 REPORT：行为/本能头「扩语料 + 扩参数」扩容（2026-12-18）

> 写入仅 `experiments/exp28_behavior_scale/`；**不覆盖 exp18、不改 product、不训练/微调 Qwen、无 LoRA、无在线 BP、实验数据 unfiltered、test 仅最终评一次**。运行时仅前向。
> 行为头是功能性行为策略弱标签黑盒头：标签来自 CounselTrajD 合成 `assistant_dialogue_act` 聚合的 5 策略；**不是情绪真值、不是临床诊断、不宣称意识/真实感受**。

## 0. 一句话结论
{{TOP_CONCLUSION}}

## 1. 上轮基线与本轮问题
- exp18 `bh_ngram_v1`（3.16M；纯哈希字符 1–3gram + 24 手工 + 12 代理状态 + 96 维 trunk）：val 5 策略 **macro-F1 .3852 / acc .4382**，test **.3830 / .4401**；train fit .669 → **gap≈28pt 过拟合**。
- 驱动小样（exp18）：aux gated 15 条 14/15 改变、回复 act 弱分类器命中预测策略 .267→.400、问号率 0→.133；预测==弱 gold .40；方向性弱、非盲评小样本。
- exp18 阴性：Qwen 输入 token-embedding 均值混合头 val .3764（vs 同 seed 纯 ngram .3735；主 ckpt .3852）无提升。
- 上轮未跑：Qwen **hidden-state** 行为头、行为 **4 槽投影**、**真状态增量**。
- 本轮问题（用户 21:38：“效果不好就扩充语料数据和参数，大力出奇迹，离 3B 上限还远着呢”）：数据 48k→312k 全量弱标签、参数 3.16M→~18M、更大上下文编码器（哈希 1–4gram + 字符 token embedding + CNN + 注意力 + 段注意力融合），能否降低过拟合、提升 val/test？是否值得替换产品 `bh_ngram_v1`？4 槽投影/真状态/驱动生成是否有可测增量？

## 2. 数据扩容（48,000 → 312,193；全量 aux unfiltered）
- `exp9 exp_full` 的 aux_counseltraj：train 312,360 → 精确 pair 去重 **312,193**（7,394 对话，覆盖全部 train 对话）；val **5,730**；test **6,030**；按对话切分，train/val/test 的 dialogue 与 pair 重合均为 0；val/test 与 exp18 逐行一致（id+act 校验 true）。
- 不按 risk/topic/文本过滤（unfiltered）；risk 仅统计：train 37.7% 带任一 flag（self_harm 92,852 / violence 27,896 / sexual 13,082 / sensitive_topic_sexual 1,513），val 45.4%，test 32.5%。
- 标签空间与 exp18 完全一致：11 类 act → 5 策略启发式映射；train 分布 empathic_affirm 40.8% / question_explore 19.8% / suggest_guide 14.5% / inform_provide 12.9% / companion_backchannel 12.0%。**合成弱标签、非情绪真值**。
- exp25：`synth_plus` 为事实携带合成对话（日常闲聊，无 act 弱标签），不用于行为主训练；`exp_full_plus` 新源（咨询/角色扮演等）截至本报告落盘时 {{EXP25_STATUS}}；若可用则另建 `surface_heuristic_rule_v1` 表面启发式弱标签视图做 aux-only vs aux+plus 对照（结果见 §7）。
- exp7 dev 68 条仅零样本启发式验收；exp7 test 52 封存；aux test 仅在最终配置确定后评一次。

## 3. 模型扩容：`ScaleBehaviorHead`（{{PARAMS}}）
| 组件 | 设计 | 参数量 |
|---|---|---:|
| 哈希 n-gram | cur/prev_user/prev_asst/ctx 4 bag 共享 `EmbeddingBag`，字符 1–4gram，262,144 桶 × 64 维，阶权重 [0.5,1,1,0.8] | 16,777,216 |
| 字符序列编码器 | 可学习字符 embedding（64 维，vocab 8,192，train 实际 3,595 字覆盖 100%）+ 角色/位置 embedding + 2 层 CNN（k=3,5，128 通道）+ 掩码注意力池化 + mean/max 池化（cur + prev_asst，328 字） | ~0.7M |
| 手工 + 状态 | 24 维手工特征（exp18 同款）+ 12 维状态摘要（代理；接口可替换真状态） | 36 维输入 |
| 段级注意力融合 | 4 ngram 段 + 序列段 + 手工/状态段（6 段 128 维）→ 4 头 MHA（learned CLS）+ 残差 FFN → 拼接各分支 | ~0.15M |
| trunk + 头 | 548→384→256 MLP（GELU/LN/Dropout）→ 11 act / 5 strategy / 11 user-act | ~0.32M |
| 可选 Qwen hidden | 冻结 Qwen 末层 hidden 均值（fp16 2048-d）→ LN+Linear(→128) 作为额外 segment | +0.33M |
- 总计 **{{PARAMS}}**（vs exp18 3.16M）；数据-参数比 312,193/~18M ≈ 0.017 对/参数（哈希稀疏表；有效非零远少于总表）。
- 正则/训练：dropout 0.25 / emb-dropout 0.05 / feat-dropout 0.15 / weight-decay 0.002 / label smoothing 0.02 / cosine+warmup / 早停按 val；AdamW lr 1.5e-3，batch 384，2 epochs；class-weighted CE（sqrt 逆频率）+ 0.5×strategy CE + 0.3×user-act 辅助。
- 训练资源：CPU 单进程 2 threads，进程内存约 {{MEM}}；GPU 仅用于 Qwen 特征/项目/生成，**不参与主分类头训练**。

## 4. 训练与选型（只用 val；test 封存）
{{TRAIN_TABLE}}

## 5. val 主结果（5,730；与 exp18 对照）
{{VAL_RESULTS}}

## 6. 过拟合 / 数据规模 / 标签噪声诊断
{{DIAGNOSIS}}

## 7. 消融与对照
{{ABLATIONS}}

## 8. Qwen hidden-state 行为头（GPU；非输入 token embedding）
{{QWEN_HIDDEN}}

## 9. 驱动接口、生成小样与 F17 回归
{{DRIVE}}

## 10. 行为 4 槽投影（16-d → 4×2048 soft-prefix；接 exp17/产品接口）
{{PROJECTOR}}

## 11. 真状态增量（行为摘要替代 12 键代理状态）
{{TRUE_STATE}}

## 12. exp7 dev 零样本策略命中与产品接入形态
{{EXP7_PRODUCT}}

## 13. 是否建议替换产品 behavior ckpt（当前 `bh_ngram_v1`）
{{RECOMMENDATION}}

## 14. 限制与未做项
{{LIMITS}}

## 15. 复现与交付物
- 复现命令见 `README.md` §4；自动汇总表见 `results/SUMMARY.md`；产物清单/SHA256 见 `MANIFEST.json`。
- 关键文件：`src/behavior_head.py`（模型+驱动+安全旁路）、`src/train_scale.py`、`src/eval_aux.py`、`src/eval_exp7.py`、`src/eval_product_style.py`、`src/gen_drive_eval.py`、`src/qwen_hidden_features.py`、`src/train_behavior_projector.py`、`src/build_behavior_state.py`、`src/select_gate.py`、`src/make_manifest.py`。
