# exp31_slow_affect — SUPERSEDED（2026-12-18 22:47 用户新口径：slow 也黑盒、不用显式手写标签）

> **状态：本目录的手写 10 维 tone + 5 策略/11 act 训练方案作废/仅留草稿（superseded），不开训、不写更多手写标签代码、不生成 data/ckpt/results。**
> 权威新口径见 **`docs/design/SLOW_BLACKBOX_AND_ALIGNMENT.md`**（并覆盖 `TRAINING_FRAMEWORK_FAST_SLOW_2026-12-18.md` §3 与 exp31 旧方案）。2026-12-18 22:41 用户已暂停训练；22:47 用户进一步明确：“slow 最好也用黑盒，别用显式手写标签了，而且产出的 token 能和底座对齐吗？” → 今天继续暂停，不训练/不启动新进程；本文件只做口径记录（轻量文档）；明日新建 **`experiments/exp31_slow_blackbox/`** 最小 pilot。

## 1. 被作废的（本目录旧方案，保留记录不删）
- 手写 **10 维 tone/drive 弱标签**（valence/arousal/warmth/empathy/guidance/exploration/restraint/energy/directness/self_disclosure，来自 assistant 文本词典/启发式）作为 slow 训练/主评估目标 → **作废**；最多留作事后诊断/人评辅助，不进训练损失、不作主评估标签。
- **5 策略 / 11 act**（exp28 aux 弱标签）作为 slow 本体主训练目标 → **作废**（按新口径：行为头可后置/另评，不作 slow 主损失；不拿手写 labels 训 slow）。
- `src/slow_affect.py`（手写特征/标签/SlowAffectNet）、`src/build_features.py`、`src/train_slow_affect.py`、`src/eval_slow_affect.py`、`PLAN.md`/`README.md`/`STATUS.md` 的旧 10 维/5/11 训练设计 → **仅留作草稿/历史记录**；**未跑、无 data、无 ckpt、无 results、无 logs**；不执行旧命令；不拿旧方案开训。
- 旧实现里的 `condition_text(state_vec)`（手写语气提示）也不作新方案主接口；新方案以 **soft tokens K×2048** 直接对齐 Qwen 输入 embedding 为主。

## 2. 新口径要点（详见 `docs/design/SLOW_BLACKBOX_AND_ALIGNMENT.md`；此处只做摘要）
1. **输出 token 与底座对齐**：
   - 首选 **软 token（soft tokens）**：`h_slow`（384–768 维慢状态）→ 小 MLP → **K×2048**（K=4–8，如 6×2048），直接作为 Qwen 输入 embedding 前缀（与 Qwen 词 embedding 同空间、同维度；无需 tokenizer；冻结 Qwen 前向接收；不反传 Qwen）；旧 exp17/23/27 是 6×2048 前缀接口可行，但旧 slow 拿来训内容是错的，接口可保留。
   - 可选 **硬 token**：LM head over Qwen 词表 / 最近邻量化 → Qwen token IDs，仅可读读出/对照；风险高（易滑向语言模型），先用软 token。
   - **对齐 ≠ 被底座用上**：必须 direct 测试（same current 不同历史→slow prefix vs zero/shuffled；看语气/内容）；direct 无效再考虑独立 integrator（不混进 slow 训练、不拿 integrator 生成冒充 slow）。
2. **黑盒目标（不用手写标签）**：
   - A. 冻结 Qwen 回复隐状态目标（推荐起点）：`z_reply`（末层/末 token 或 mean-pool 2048-d）→ 低秩/风格分量；`h_slow` 预测其“怎么说”的低秩/风格部分，不预测“说什么”；用相对当前/历史内容的残差或去掉内容方向，降低内容泄漏。
   - B. 内容泄漏对抗/正交（必须）：梯度反转/对抗/内容方向正交/低秩瓶颈，使 `h_slow` 对 fact/实体/gold 内容预测不显著优于 shuffled/current-only 基线；报告具体数字，不宣称纯情绪/零泄漏。
   - C. 时间连续/惯性/事件响应（自监督）：相邻轮 `h_slow(t+1)` 预测/平滑；强事件/冲突允许跳变；真实顺序 vs 打乱顺序对照；多 τ 慢变量。
   - D. 历史敏感/反事实：同 current 不同历史 → `h_slow` 不同且对 Qwen 隐状态/生成语气有可测影响；SlowShuf/SlowZero/cur-only 消融。
   - E. 可选 LLM 教师/judge（黑盒）：同内容不同语气的改写/偏好对；judge 盲评多维语气；人评小样校准；不把手写词典当目标。
   - F. 行为头（5 策略/11 act 等）：只可作单独行为读出/参考，后置/另评，不作 slow 本体主目标。
   - **不用**：reply NLL、fact/内容预测、state-probe 内容、手写 10 维 tone、5/11 作为 slow 主损失、shuf-NLL 内容 margin、生成句子适配器；旧 exp19/23/27 内容方向不复活；Qwen 不训练、无在线 BP。
3. **评估（黑盒、无手写主标签）**：
   - 黑盒预测：`h_slow` 预测冻结 Qwen 回复隐状态（低秩/风格子空间）held-out 误差 vs 零/当前文本/打乱历史/无 slow/cur-only；顺序敏感（真 vs 打乱）。
   - 内容泄漏反向探针：`h_slow` 预测 fact/实体/gold 内容 vs shuffled/current-only；须不显著；报告数字。
   - **direct 生成语气测试（关键）**：同 current、固定采样/seed；slow prefix vs zero/shuffled/不同历史慢状态；独立 LLM judge 盲评（语气/情绪/共情/张力/主导/亲密/简洁等，不看条件标签）；**内容保持**（事实/实体/要点覆盖、语义相似 vs 无 slow/gold）；人评小样 ≥12–16 条盲评；长度/模板率/重复；若 direct 无法变语气→报边界、另案 integrator，不回头用 NLL 内容训 slow。
   - 软 token 可解释性：最近邻 Qwen 词（仅读出）、范数/熵/坍缩；硬 token 若试报泄漏/退化。
   - 对照：τ 快/慢/only、无 slow、置零、打乱历史、cur-only、随机 prefix、旧 exp27 内容慢前缀（错误方向仅对照）、手写弱标签（仅诊断相关，不作主判）。
   - 判定：历史依赖慢状态→能影响语气且内容保持、不泄漏事实；否则如实负结果；不拿 PPL/NLL/内容当 slow 成功；test 封存（exp28/exp7 test 不混；按新 pilot 自己的 train/val/test 切分，test 定稿后一次）。
4. **数据/资源**：exp28/exp25 对话文本/角色/轮次（**不用其手写标签作 slow 目标**）；train 4k–20k 轮 pilot + val；test 封存；不混 eval probes/fact_long；不按安全过滤但不做安全结论。先 CPU 可做 pipe/小特征自监督 pilot；冻结 Qwen 抽 reply hidden / direct 生成需 GPU 窗口（Qwen 前向不训练，显存类似推理 ~4.7GB + 小模型，<7GB；batch 小；等 root 排窗口，与 fast-field 共用单 GPU 先 fast-field）。

## 3. 明日 `exp31_slow_blackbox` 最小 pilot（待 root 排窗口/指令；今天不建/不跑）
1. 建 `experiments/exp31_slow_blackbox/`（不覆盖本目录/exp27）；写 PLAN/README/STATUS + 最小代码骨架。
2. 数据：exp28/exp25 文本对话，取 train 4k–20k 轮 + val（按 dialogue 切分；test 封存；不读手写标签作目标；不读 exp7 test）。
3. 冻结 Qwen 抽回复隐状态/上下文特征（GPU 窗口；或先 CPU 用小型 frozen 特征验证 pipe）；`h_slow` 黑盒慢状态（8–12 通道 × 64–96 或多 τ GRU；τ 可学；输入=历史/当前轮冻结特征或文本特征，不反传 Qwen）。
4. 目标：`h_slow` → 低秩/风格分量预测回复隐状态 + 内容泄漏对抗/正交 + 时间连续/顺序敏感 + 同 current 不同历史；无 reply NLL/fact/state-probe 内容/手写标签。
5. 输出：`h_slow → MLP → K×2048 soft tokens`（K=4–8）；可选 LM head/最近邻硬 token 只读；直接拼 Qwen embedding 前缀。
6. direct 生成 pilot：同 current 固定 seed，slow prefix vs zero/shuffled/不同历史；12–24 条；独立 LLM judge 盲评 + 内容保持 + 人评小样；若 prefix 被忽略→记录边界、另写 integrator 最小方案（独立、不混训）。
7. 报告：黑盒预测、泄漏探针、soft/hard 对齐、direct 语气/内容、负结果/局限；不改 product、不宣称接入；test 仅一次。

## 4. 资源/现场（2026-12-18 22:47）
- 本目录仅文档+未运行代码骨架（`PLAN.md`/`README.md`/`STATUS.md` 旧稿保留作历史；本文件为 superseded 声明）；**无 data/checkpoints/results/logs**；无 exp31 进程、未占 GPU；exp27 错误记录/保留文物未动；product 未动；封存 test 未读。
- **当前暂停，待命**；明日按 `docs/design/SLOW_BLACKBOX_AND_ALIGNMENT.md` 与 root 的 GPU 窗口/指令执行；本文件只记录口径，不训练、不启动新进程。
