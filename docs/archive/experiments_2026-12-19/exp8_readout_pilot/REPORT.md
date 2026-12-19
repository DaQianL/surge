# exp8 读出头试点报告：场状态能否经由小读出头影响冻结 Qwen 的回复？

- 日期：2026-12-18（18:14–19:50，约 95 分钟时间盒，含诊断/两臂/收尾）
- 目录：`D:\SurgeMind\experiments\exp8_readout_pilot\`（只写本目录；产品、exp1–exp7、exp9、旧数据只读）
- 底座：官方 Qwen3.5-2B 文本解码器（1,881,825,088 参数加载；预算按官方完整 checkpoint 2,274,069,824 计），全程冻结。
- 数据：SoulChat 原始语料自建对话级划分；train 8,000 / val 800 / test 1,000 对；token 过滤后 train 7,449 / val 740 / test 929；训练用 train 前 4,000 对；**未用 exp7 场景（0 重叠）、未用 exp9 数据**。
- 训练：只训练读出参数（static delta 16,384 参数；ReadoutHead 566,336 参数，其中场残差 549,952 可训练，`fc3.bias` 冻结为 static delta），梯度穿冻结 Qwen；A 臂 static/head 各 1 epoch（1,152 步）；B 臂 static 1 epoch，head 因 GPU 交接早停（约 750/1,152 步，取 val best step 400）；val 选 best，test 只用一次。
- 评估：held-out 929 例 teacher-forced NLL（39,751 target tokens）+ 20 条 prompts 生成（A：greedy+sampled；B：仅 greedy）+ next-token 分布敏感度 + 数据/参数/时间/显存/无梯度/参数哈希自检 + 产品接口自检。

> **一句话结论**：**A 臂（产品默认 20 drive + 20 settle）的场状态在 40 tick 后基本坍缩成常量，学习读出头相对 static 只多出极小但统计可检出的状态相关增益（NLL −0.0018 ≈ −0.06%，KL≈0.008 nats，greedy 文本 14/20 有差异但 6/20 完全相同、无稳定质量优势）；NLL 从 3.73→2.87 的大头来自与场无关的静态软前缀（16,384 参数）。B 臂（settle=0）的 top-8 基本是输入回显（7.6/8 命中、a 余弦 0.96），不是联想或语义理解；B 臂上 learn 头相对打乱场状态为 −0.00013（CI 跨 0、KL 0.0014、top-1 0/32），没有状态相关增益，只有 top-8 回显身份带来 +0.00059 的极小效应。两臂都不支持“场状态控制了回复”。**

---

## 1. 问题、假设与对照

**主问题**：离线训练的小读出头能否让场状态对冻结 Qwen 的回复产生可测影响，并优于零训练 top-k baseline / 打乱场对照？

- **H1（学习头有效）**：训练后的 `ReadoutHead(field_state) → delta[k,2048]` 在 held-out 上降低回复 NLL，且生成文本有可测变化。
- **H2（场状态是原因）**：`head_true` 优于 `static`（只学全局 delta）且优于 `head_shuffled`（同一头、喂别的样本的场状态），且优于同范数随机 delta；否则收益来自“任意/静态前缀”或过拟合。
- **H0（零假设）**：场状态不携带对回复有用的信息，学习头不优于 static/shuffled。
- **历史参照**：exp1 P2 用静态 soft-prefix 把验证 NLL 从 3.20 降到 2.68（187 例、简单“用户：/助手：”格式）；P3 用 P1 GRU 弦状态（256d、编码对话历史）条件化 prefix，比静态再降 1.3%，打乱状态差 2.8%。P3 的状态来自 Qwen 隐状态 + GRU，信息远比 128-token 场丰富；本试点检验的是**产品当前真实可用的场状态**（768d `feature_vector()` + top-8），不沿用 P1。

**为什么要拆 static / head / shuffled**：P2 已证明“静态可训练前缀”本身能大幅降 NLL（通用风格/格式适配）。若只比 `head` vs `topk`，会把静态收益误记为场的功劳。因此：
- `static`：只学一个全局 delta（16,384 参数）——学会“通用风格”的上限参照；
- `head_true`：`head = static bias（冻结） + 场条件残差`；
- `head_shuffled`：同一 head、同一当前 top-8 ids，但把场特征换成**另一条 test 样本**的特征（循环错位 1 位，无不动点）；
- `field_shuffled_full`：连 top-8 ids 也换成另一条样本的；
- `random_delta`：同范数高斯扰动（每例范数匹配 `head_true` 的 delta 范数）；
- `topk` / `topk_shuffled` / `none`：产品现有零训练 baseline 与控制。

**两臂设计**（关键诊断后追加 B 臂）：
- **A 臂（产品默认）**：每条用户消息新建场，20 drive + 20 settle = 40 tick 后读出。top-8 取 `a` 最大者，特征是 `backend.feature_vector()`。
- **B 臂（drive 结束即读出，实验性）**：20 drive + **0 settle** 读出。其它完全相同（同一数据、同一 tokenizer/prompt、同一训练/评估协议）。B 臂只用于回答“如果读出头看到的是未被 settle 洗掉的消息特异状态，会不会有信号”，**不是产品默认，也不代表语义理解**。

---

## 2. 前置诊断：场状态里到底有没有消息特异信息？

### 2.1 settle tick 扫描（`src/field_collapse_probe.py`；64 条训练消息；固定 seed=0、drive=20、strength=3.0、max_matched=8）

| drive / settle | 快层 a 两两余弦均值 | top-8 集合 Jaccard 均值 | 每条消息命中 token 进入 top-8 的个数（均） | 命中 token 平均幅度 | 备注 |
|---|---:|---:|---:|---:|---|
| 20 / 20（**A 臂，产品默认**） | **0.9982** | 0.604 | **0.78 / 8** | 0.859 | top-1 基本恒为「我们可以」；top-8 多是 hub/泛化词 |
| 20 / 10 | 0.9950 | 0.372 | 1.31 / 8 | 0.948 | 内容词基本掉出 |
| 20 / 5 | 0.9900 | 0.313 | 1.56 / 8 | 1.022 | |
| 20 / 3 | 0.9852 | 0.282 | 1.89 / 8 | 1.066 | |
| 20 / 2 | 0.9813 | 0.235 | 1.97 / 8 | 1.099 | |
| 20 / 1 | 0.9749 | 0.168 | 1.19 / 8 | 1.140 | |
| **20 / 0（B 臂，实验性）** | **0.9611** | **0.094** | **7.63 / 8** | **1.439** | top-8 基本就是消息里命中的 token（回显） |
| 10 / 0 | 0.9103 | 0.093 | 7.63 / 8 | 1.396 | 更短 drive 也回显 |
| 0 / 20（无消息 idle） | 1.0000 | 1.000 | 0.41 / 8 | 0.510 | 所有消息同一状态；top-8=寻求/尝试/帮助…（吸引子） |

完整 8,000 条训练消息的 A 臂提取结果：**7,985 / 8,000 条 top-1 都是「我们可以」**；a 余弦均值 0.99825；`top-8 Jaccard` 0.60。B 臂：a 余弦 0.9617、Jaccard 0.088、top-1 分散（建议/的/想/感觉…）。

**判读**：
- A 臂：20 tick 的 drive 结束后再让场自由演化 20 tick，消息命中的 token 很快衰减（λ=3.0），而共现图 hub + 冥想耦合把「我们可以/一起/现在/了/寻求/心理…」这些泛化词推上去；加上 128 词表里高频功能词占多数，最终状态基本是一个**与消息无关的吸引子**。不是“场读懂了用户”，而是“场的吸引子被反复读出”。
- B 臂：命中 token 被 drive 推到 ~1.4，尚未衰减；settle≥1–2 后内容词就基本掉出 top-8。**B 臂的 top-8 是输入回显/强调（echo），不是联想扩散。** 这一点与 root 侧独立复核一致（drive=20 后 settle=0 时 8/8 命中；settle=2 起内容词掉到 0–2/8；settle≥10 基本全成 hub 词）。
- 需要强调：B 臂的“命中 7.6/8”**不能**写成场理解了语义；它最多说明“把用户原词再强调一遍”能否经由 soft-prefix 影响回复。

### 2.2 线性信息探针（`src/field_information_probe.py`；train 8,000 → val 800，ridge；特征=768d `feature_vector()`）

| 目标 | A 臂 val R² / acc | B 臂 val R² / acc | 说明 |
|---|---:|---:|---|
| 用户消息字符数（log） | R² **0.369**（train 0.516） | R² **0.369**（train 0.510） | 两臂都能读出“消息多长”（匹配 token 数/总 drive 量） |
| 回复 token 数（log） | R² **0.101**（train 0.240） | R² **0.101**（train 0.232） | 主要经“用户长度→回复长度”相关，非语义 |
| 12 类 topic（one-hot 回归 argmax） | acc **20.0%**（多数类 19.9%，随机 8.3%） | acc **20.0%**（多数类 19.9%） | 基本没有 topic 信息；val 多数类为婚恋 |
| 回复中 16 个共情词计数 | R² **0.002**（train 0.168） | R² **0.002**（train 0.164） | 严重过拟合，held-out 无信号 |
| a 向量两两余弦 | 0.998 | 0.962 | — |

**判读**：即使 B 臂保留了“命中了哪些词”，这些特征在 8,000 条上也只能稳定读出**消息长度**；对话题/回复情绪内容几乎没有线性可解码信息。原因是：128 词表以功能词/泛化咨询词为主、每条消息只匹配 8 个 token、且 topic 是对话级标签而消息是单句。**读出头能利用的“场信息”上限本身就很低**——这是比“头训得好不好”更根本的限制。

### 2.3 学习到的 delta 有多依赖场状态？

`src/head_residual_probe.py`，test 1,000 例：

| 量 | A 臂 | B 臂 |
|---|---:|---:|
| static delta 范数（全局常量） | 27.44 | 26.52 |
| head delta 范数（均值 / 范围） | 28.00 / 27.92–28.21（std 0.067，约 1%） | 26.84 / 26.77–26.90（std 0.019，约 0.07%） |
| 残差 `head−static` 范数（均值 / 范围） | 4.88 / 4.52–5.83（std 0.30） | 3.58 / 3.15–3.89（std 0.12） |
| 残差两两余弦（均值 / 最小） | **0.987** / 0.901 | **0.9979** / 0.982 |
| 完整 delta 两两余弦（均值） | 0.9995 | 0.99994 |

两臂的残差方向都高度一致：A 臂残差范数 4.88（约 static 范数的 18%），方向 98.7% 相同；**B 臂虽然场状态/ top-8 随消息变化很大（a 余弦 0.962、top-8 Jaccard 0.088），训练出的残差却更接近常量（余弦 0.9979、delta 范数标准差仅 0.07%）**。也就是说：在这套 768d 特征 + 0.57M MLP + 400–800 步的设定下，梯度主要把残差学成一个“通用方向”，并没有学到明显的逐消息状态依赖。这解释了为什么两臂的 head_true 与 head_shuffled 都会很接近；B 臂即使有回显信息，头也没有把它变成随状态变化的 delta（也可能是状态信息对回复预测确实无用/被 static 吸收，单 seed 不能区分这两种解释）。

---

## 3. 数据-参数账

### 3.1 数据

| 项 | 数值 |
|---|---:|
| SoulChat 原始对话（扫描） | 258,353 段 |
| 过滤后 (user→assistant) 对 | 1,488,170 |
| 过滤：危机关键词 | 14,605 |
| 过滤：user 长度越界 / assistant 长度越界 | 8,304 / 2,354 |
| 过滤：性心理 topic / 重复对话 / 坏消息 / URL/手机号 / 重复对 | 172 / 141 / 151 / 15 / 92 |
| 与 exp7 场景用户文本重叠（显式排除） | **0** |
| val/test 中与 train 用户文本重叠而剔除 | 8,885 / 8,957 |
| 采样 | train 8,000 / val 800 / test 1,000 对；对话级划分；`conv_id` 跨 split 交集 0 |
| token 过滤（prompt≤128、target≤80） | train 7,449 / val 740 / test 929 |
| 训练实际使用 | **4,000 对** = 207,229 prompt + 169,209 target = **376,438 tokens** |
| test（只用一次） | 929 对；48,254 prompt + 39,751 target tokens；12 topic（婚恋 186、人际 105、治疗 102、成长 99、情绪 92、家庭 91、行为 85、自我 72、职场 34、社会 33、心理学知识 25、未明确 5） |
| prompt 格式 | 官方 chat template；短中性 system prompt「你是一个真诚、温暖的中文对话伙伴，请像朋友一样简洁地回复。」（**非产品长 system prompt**）；target = 回复 + `<|im_end|>\n` |
| 未使用的数据 | exp9 全部；exp7 test/dev 场景（仅用于排除校验，不训练、不评估效果） |

### 3.2 参数与预算

| 模块 | 参数量 | 可训练 |
|---|---:|---:|
| Qwen3.5-2B 完整官方 checkpoint（预算口径） | 2,274,069,824 | 0（冻结） |
| Qwen 文本解码器实际加载 | 1,881,825,088 | 0 |
| `field_real` v0（128 token 场，动力学/embedding 固定） | 0 | 0 |
| static delta（对照） | 16,384 | 16,384 |
| ReadoutHead（hidden=32） | **566,336** | **549,952**（fc1 24,608 + fc2 1,056 + fc3.weight 524,288；`fc3.bias` 16,384 冻结为 static delta） |
| **保守总参数（含 head）** | **2,274,636,160 / 3,000,000,000** | 余量 725,363,840 |
| 数据-参数比 | 4,000 pairs / 566,336 = **0.0071 pairs/param**（static：0.244） | exp9 DATA_CARD 建议 ≥0.025 → **本 pilot 低于建议**，属小数据小网络 + 时间盒，不宣称数据充分 |

> 说明：`fc3.bias` 是 ReadoutHead 的正常参数；把它设为 static delta 并冻结，使 head 的“静态风格”部分与“场条件残差”部分在优化上解耦。产品加载时 `head.param_count()` 仍计 566,336；`readout_guard`/预算自检通过（见 §6）。
> 注：4,000 对训练 & 0.57M 头的 ratio 仅 0.0071；若按 exp9 建议，0.57M 头应配 ≥14k 对，或把 hidden 降到 8（约 0.14M，ratio≈0.029）。本报告把这一点列为主要局限与下一步。

### 3.3 训练配置 / 时间 / 显存

| 运行 | 参数量 | 步数 | 数据 | 超参 | wall | 峰值显存（本进程 alloc） | best val NLL（200 例） | 备注 |
|---|---:|---:|---|---|---:|---:|---:|---|
| static_a（A 臂静态对照） | 16,384 | 1,152（1 epoch，B≤4） | 4,000 对 | AdamW lr 0.01 wd 0；init N(0,0.01) | **449.0 s** | 6.34 GB | **2.8483**（step 1152） | 7.5 分钟 |
| head_a（A 臂场条件头） | 566,336（可训 549,952） | 1,152 | 4,000 对 | AdamW lr 5e-4 wd 0.01；fc3.weight init std 1e-3；bias 冻结=static_a best | **367.4 s** | 6.35 GB | **2.8306**（step 800；step1152=2.8378，轻度过拟合） | 6.1 分钟 |
| static_b（B 臂静态对照） | 16,384 | 1,152 | 4,000 对 | 同 static_a | **463.8 s** | 6.34 GB | **2.8425**（step 1152） | 7.7 分钟 |
| head_b（B 臂场条件头） | 566,336（可训 549,952） | 约 750/1,152（早停） | 4,000 对 | 同 head_a；bias 冻结=static_b best | 约 10 min（至 19:19 停止） | 6.35 GB | **2.8289**（step 400；step600=2.8307） | 因 GPU 交接早停；采用 val 最优 step 400 ckpt；残差训练步数≈static 的 1/3，对 head 保守 |

- 环境：RTX 4060 Laptop 8GB；`.venv`（torch 2.14.1+cu130、transformers 5.27.1、bf16、`use_kernels=False` 纯 PyTorch reference；`causal_conv1d`/`flash-linear-attention` 未装 → 线性注意力走 reference 实现，较慢）。训练时只加载一个 Qwen；`nvidia-smi` 显示本进程 alloc 峰值 6.3GB、全卡 used 约 7.8GB（桌面等占约 1.5GB），余量很小；训练未 OOM，OOM 只发生在 eval（A 首次 batch=16、B 在共享 GPU 时 batch=8，见 §7）。
- 训练实现：hidden-gather（`model.model(...)` 后只对 target 位置过 `lm_head`；与 full logits 数值差 0.0，见 `logs/bench_gpu2.log`）；val 每 200 步；best 按 val 选；test 从未用于选择。空闲时 1 步约 0.22–0.40 s（B≤4，token 预算 400，长度分桶）；B 训练后期受 GPU 共享影响升到 1–2.7 s/步。

---

## 4. 两臂结果

### 4.1 A 臂（产品默认 20 drive + 20 settle；场状态坍缩）

#### 4.1.1 Held-out NLL（929 例，39,751 target tokens；token 加权）

| 条件 | NLL/token | PPL | 相对 none | 相对 topk | 相对 static | 相对 head_shuffled |
|---|---:|---:|---:|---:|---:|---:|
| `none`（无前缀） | 3.80846 | 45.081 | — | +2.04% | +32.04% | +32.67% |
| `topk`（零训练 top-8） | 3.73219 | 41.770 | −2.00% | — | +29.40% | +30.01% |
| `topk_shuffled`（乱序 top-8） | 3.73682 | 41.964 | −1.88% | +0.12% | +29.56% | +30.17% |
| `static`（16,384 全局 delta） | 2.88428 | 17.891 | −24.27% | −22.72% | — | +0.47% |
| `head_true`（真场状态） | **2.86886** | **17.617** | −24.67% | −23.13% | **−0.53%** | **−0.06%** |
| `head_shuffled`（打乱场状态） | 2.87068 | 17.649 | −24.62% | −23.08% | −0.47% | — |
| `random_delta`（同范数随机） | 3.75978 | 42.939 | −1.28% | +0.74% | +30.35% | +30.97% |
| `field_shuffled_full`（整读出换样本） | 2.87063 | 17.648 | −24.62% | −23.08% | −0.47% | −0.00% |

**配对 bootstrap（2,000 次重采样样本；差值 = a−b，负=更好）**

| 对比 | 平均差 NLL | 95% CI | a 更低的样本比例 |
|---|---:|---|---:|
| `topk` − `none` | −0.0763 | [−0.0817, −0.0709] | 85.0% |
| `topk_shuffled` − `topk` | +0.0046 | [+0.0018, +0.0073] | 45.1% |
| `static` − `topk` | −0.8479 | [−0.8666, −0.8300] | 100.0% |
| `static` − `none` | −0.9242 | [−0.9444, −0.9045] | 100.0% |
| `head_true` − `static` | **−0.0154** | [−0.0176, −0.0132] | 66.6% |
| `head_true` − `head_shuffled` | **−0.00182** | [−0.00260, −0.00103] | 53.9% |
| `head_shuffled` − `static` | −0.0136 | [−0.0157, −0.0115] | 65.1% |
| `random_delta` − `topk` | +0.0276 | [+0.0192, +0.0364] | 40.0% |
| `field_shuffled_full` − `head_true` | +0.00177 | [+0.00092, +0.00260] | 45.2% |

**读法（关键）**：
- `head_true` 比 `static` 好 0.0154（−0.53%），但 `head_shuffled` 也比 `static` 好 0.0136（−0.47%）——**head 的静态 bias 冻结后，残差里学到的“平均方向”就贡献了 88% 的增益**（残差两两余弦 0.987；见 §2.3）。真正由“当前场状态 vs 别的场状态”带来的只有 **−0.00182（−0.06%）**，虽然 95% CI 不含 0（929 例配对检验能检出），但幅度只有 static 收益的约 1/55，且只有 53.9% 的样本变好（接近抛硬币）。
- `field_shuffled_full`（整读出换成别样本）= 2.87063，比 head_true 差 +0.00177，与 head_true vs head_shuffled 的 −0.00182 几乎对称：**真实场状态只值约 0.0018 NLL/token**。
- `random_delta` 同范数扰动比 topk 略差（+0.0276），说明“任意扰动”有害；static/head 的收益是学出来的方向，不是范数/噪声。
- `topk` 比 `none` 好 −0.076（2.0%）；`topk_shuffled` 比 topk 差 +0.0046（乱序有一点影响）。但 top-8 大多是近乎恒定的 hub 词（7,985/8,000 条 top-1=「我们可以」），所以这点收益更接近“加了一个近似固定的软前缀”，**不是场按消息控制读出的证据**。

#### 4.1.2 Next-token 分布敏感度（test 前 32 例，prompt 末尾；KL nats）

| 对比 | KL 均值 | KL 中位 | top-1 改变 |
|---|---:|---:|---:|
| `head_true` vs `head_shuffled` | **0.00787** | 0.00354 | **3 / 32** |
| `head_true` vs `static` | 0.1113 | 0.0925 | 9 / 32 |
| `head_shuffled` vs `static` | 0.0995 | 0.0926 | 10 / 32 |
| `head_true` vs `topk` | 2.7133 | 2.6771 | 31 / 32 |
| `static` vs `topk` | 2.3868 | 2.5363 | 28 / 32 |
| `topk` vs `none` | 0.3903 | 0.4009 | 16 / 32 |
| `head_true` vs `none` | 3.5729 | 3.5095 | 31 / 32 |

- 解码器确实“吃到”了前缀：static/head 相对 topk 的 KL 达 2.4–2.7 nats、top-1 改变 28–31/32（这是**静态前缀**的作用）；topk vs none 也有 0.39 nats。
- 但 **head_true vs head_shuffled 的 KL 只有 0.0079 nats、top-1 仅 3/32**——真实场状态与打乱场状态对下一 token 分布几乎不可区分。head_true vs static 的 0.111 nats 主要也是残差均值带来的（head_shuffled vs static 0.0995 接近）。

#### 4.1.3 Train vs held-out gap

| 条件 | train（384 例，16,415 target tokens） | test（929 例） | gap（test−train） |
|---|---:|---:|---:|
| `none` | 3.84335 | 3.80846 | −0.03489 |
| `topk` | 3.75620 | 3.73219 | −0.02401 |
| `static` | 2.88768 | 2.88428 | −0.00340 |
| `head_true` | 2.86768 | 2.86886 | **+0.00118** |
| `head_shuffled` | 2.86955 | 2.87068 | +0.00112 |

- 按 val 选 best（head_a step 800，val 2.8306；step 1152 回升到 2.8378 → 轻微过拟合迹象，best 已停在前点）。test 与 train（384 例子集）gap 仅 +0.0012，没有明显过拟合；但注意训练集本身也只有 4,000 对、1 epoch，且 train gap 子集只有 384 例（噪声约 ±0.005 量级）。
- train/test 的 `none`/`topk` 比 train 子集低（test 更容易），说明子集并非严格同分布；gap 解释仅作参考。

#### 4.1.4 生成（20 条分层 test prompts；greedy + sampled，max_new_tokens=80）

**自动指标（greedy；20 条均值）**

| 条件 | 字符数 | token 数（均值） | 撞 80-token 上限 | 以句末标点收尾 | distinct-2 | 4-gram 重复率 | 与 reference char-bigram Jaccard | 共情词命中 | 问号 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 109.0 | 65.3 | **12/20** | 4/20 | 0.939 | 0.007 | 0.035 | 1.10 | 0.30 |
| `topk` | 116.3 | 66.0 | **13/20** | 7/20 | 0.954 | 0.006 | 0.030 | 1.00 | 0.20 |
| `static` | 66.7 | 34.2 | 0/20 | 20/20 | 0.938 | 0.010 | 0.061 | 2.80 | 0.00 |
| `head_true` | 58.7 | 30.3 | 0/20 | 20/20 | 0.928 | 0.016 | **0.086** | 2.00 | 0.00 |
| `head_shuffled` | 57.7 | 30.3 | 0/20 | 20/20 | 0.927 | 0.012 | 0.077 | 2.05 | 0.00 |

**sampled（T=0.7, top_p=0.9, rep 1.05；同 prompt 同 seed；20 条均值）**

| 条件 | 字符数 | token 数 | 撞 80-token 上限 | 与 reference Jaccard | 共情词命中 |
|---|---:|---:|---:|---:|---:|
| `none` | 114.1 | 66.0 | 11/20 | 0.037 | 1.15 |
| `topk` | 117.5 | 66.3 | 14/20 | 0.035 | 1.25 |
| `static` | 70.2 | 35.9 | 1/20 | 0.065 | 1.85 |
| `head_true` | 70.0 | 35.5 | 1/20 | 0.070 | 1.85 |
| `head_shuffled` | 74.3 | 38.0 | 1/20 | 0.052 | 1.75 |

**文本差异**

| 对比 | greedy 平均归一化编辑距离 | greedy 完全相同 | 说明 |
|---|---:|---:|---|
| `head_true` vs `head_shuffled` | **0.1856** | **6 / 20** | 14/20 有措辞差异；6/20 完全一致；无稳定质量方向 |
| `head_true` vs `static` | 0.4698 | 1 / 20 | 残差相对静态前缀改动明显 |
| `head_true` vs `topk` | 0.8194 | 0 / 20 | 主要是 static 造成的风格差 |
| `static` vs `topk` | 0.8316 | 0 / 20 | 大 |
| `head_true` 与 shuffled（sampled） | 0.7269 | 0 / 20 | 采样噪声主导，不能当因果效应 |

- greedy 下 `head_true − static`：字符 −8.0、与 reference Jaccard +0.024、共情词 −0.8、token 数 −3.95（中位 |diff| 7.5，identical 1/20）。
- `head_true − head_shuffled`：字符 +1.0、token 数 0.0（中位 |diff| 1.5）、ref Jaccard +0.0084、共情词 −0.05 → **没有一致的质量优势**；真实场状态只是让约 2/3 的 greedy 回复产生小幅措辞变化（有时变好有时变差）。
- **退化/风格观察**：`none`/`topk` 回复长、爱用 Markdown 加粗/列表、emoji、长段落，常被 80-token 截断（如 te_00976 的 none/topk 在句中截断；见 `results/gen_a_default/samples.md`）；`static`/head 系列短、平实、20/20 句末收尾、0/20 撞上限。**这是学习前缀造成的风格/长度适配，主要来自 static**；由于 `none/topk` 被 80-token 截断，长度/完整度对比对它们不利，不能直接当“质量”结论。重复率整体低（4-gram 重复 0.006–0.016），没有明显复读；`static` 有 2/20 极短（≤8 token）回复，head_true 无。
- 样例（greedy，详见 `results/gen_a_default/samples.md`）：
  - `te_00976`（婚恋，担心关系变远）：none/topk 是长段“抱抱你…**你的感受是真实的**…”并被截断；static 69 字“我理解你的担心，但是不要过于担心。你可以尝试和他多沟通…一起做一些有趣的事情，增加彼此之间的亲密感。”；head_true 77 字（“我觉得你们之间还有很大的空间…增加你们之间的亲密感”）；head_shuffled 76 字（“…增加你们之间的互动”）。
  - `te_00158`（婚恋，“我不知道，他也没有跟我说。”）：static 42 字“没关系，你可以试着去了解一下他的情况…看看他到底是怎么想的。”；head_true 25 字“没关系，你可以试着和他多沟通，了解他的想法和感受。”；head_shuffled 24 字“没关系，你可以尝试和他沟通，或者找一些朋友倾诉。”
  - `te_00833`（人际，讲道理对方不听）：head_true 67 字（“…有时候我们也需要学会接受别人的不完美。你可以尝试和他沟通…但是不要让他觉得你在指责他。”）；head_shuffled 65 字（“…有时候我们需要的不是道理，而是理解和尊重。你可以尝试用温和的语气和他沟通…”）。
  - `te_00995`（情绪，感谢陪伴）：static 16 字“不用客气，我会一直在这里支持你。”；head_true 33 字“不用客气，我很高兴能够帮助到你。如果你有任何需要，随时都可以找我。”；head_shuffled 30 字“不用客气，我会一直陪着你。如果你有任何需要，随时都可以找我。”
  - `te_00585`（职场，感谢鼓励）：head_true 与 head_shuffled 完全相同（35 字）；static 仅 13 字“不用客气，我会一直支持你。”
  - 这些差异说明场条件残差**确实能改变措辞**（因果影响在文本上可见），但差异方向不一致、平均质量无稳定提升。

#### 4.1.5 A 臂小结

1. 静态可训练软前缀（16,384 参数）把 held-out NLL 降低 22.7%、PPL 41.8→17.9，并明显改变生成风格（变短、平实、句末完整、少 Markdown/emoji）。**这是 prefix 通道 + 通用风格适配的证明，不是场状态的功劳。**
2. 在 static 之上，读出头残差再降 0.53%（−0.0154），其中约 88% 是残差均值（打乱场状态也能得到）；真正来自“当前场状态”的部分只有 **−0.0018 NLL（−0.06%）、KL 0.008、top-1 3/32**，统计可检出但极小。
3. greedy 文本在 14/20 prompts 上因场状态不同而变化（6/20 相同），但变化是零散措辞改写，没有可判读的质量/方向性优势；none/topk 的 80-token 截断使长度比较复杂化。
4. 原因链：**场状态坍缩（a 余弦 0.998、top-1 恒为「我们可以」）→ 残差方向 98.7% 相同 → 状态相关增量极小**；不是“头容量不够/训得不好”（static 已经证明通道通畅、优化可行）。

---

### 4.2 B 臂（drive 结束即读出；settle=0，实验性）

**先看回显**：B 臂 top-8 命中消息 token **7.63 / 8**（A 臂 0.78/8）；快层 a 两两余弦 **0.961**（A 0.998）；top-8 集合 Jaccard 0.094（A 0.604）；命中 token 平均幅度 1.44（A 0.86）。命中词在 drive 停止后 1–2 tick 内就基本掉出 top-8（§2.1 的 settle 扫描）。因此 **B 臂的“场状态”本质上是“用户消息命中了 128 词表里的哪些 token”的回显/强调**，不是共现联想或语义理解；而 128 词表以功能词/泛化词为主（我/的/了/很/觉得/谢谢/鼓励/支持/感受…），回显的主要是这些词，内容词覆盖有限（命中 token 里只有少数实词，如 焦虑/压力/情绪/害怕/担心/放松/朋友/沟通 等，且这些词本身在回复主题上只占一部分）。

**B 臂信息探针**（§2.2）：与 A 几乎一样——用户字数 R²=0.369、回复长度 R²=0.101、topic 20.0%（多数类 19.9%）、共情词 R²=0.002。**回显并没有让 768d 线性特征携带可用的回复语义/情绪信息**；它主要告诉头“消息多长、命中了哪些功能词”。

**训练**：static_b（16,384 参数）：1 epoch=1,152 步，463.8 s，val best **2.8425**（step 1152，PPL 17.158；train running loss 2.8902）。head_b（566,336 参数；`fc3.bias` 冻结为 static_b best）：val step 200=2.8345、**step 400=2.8289（best）**、step 600=2.8307；因 GPU 交接/时间盒在约 step 750–800 处早停（原计划 1,152 步），采用 val 最优 **step 400** checkpoint。残差训练步数约为 static_b 的 1/3，比较对 head 保守；val 在 400 后未再改善，早停未损失明显更优点。

**B 臂学习到的 delta 几乎是常量**（§2.3）：残差方向两两余弦 **0.9979**（min 0.982）、delta 范数 26.77–26.90（std 0.019，0.07%）、残差范数 3.58±0.12。**即使 B 臂的场特征与 top-8 随消息变化很大，MLP 也没有把回显信息转化成随状态变化的残差**——它学到的主要是 static 之上的又一个“通用残差方向”。（可能原因：回显对回复预测无用/已被 static 吸收；或 400–800 步、lr 5e-4 下状态调制尚未学出；单 seed 无法区分，见 §9。）

#### 4.2.1 Held-out NLL（929 例，39,751 target tokens；token 加权）

| 条件 | NLL/token | PPL | 相对 none | 相对 topk | 相对 static | 相对 head_shuffled |
|---|---:|---:|---:|---:|---:|---:|
| `none` | 3.80830 | 45.074 | — | +1.20% | +32.44% | +33.09% |
| `topk`（B 臂回显 top-8） | 3.76307 | 43.081 | −1.19% | — | +30.87% | +31.51% |
| `topk_shuffled` | 3.76253 | 43.057 | −1.20% | −0.01% | +30.85% | +31.49% |
| `static` | 2.87550 | 17.734 | −24.49% | −23.59% | — | +0.49% |
| `head_true`（真 B 场状态） | **2.86132** | **17.485** | **−24.87%** | **−23.96%** | **−0.49%** | **−0.00%** |
| `head_shuffled`（打乱 B 场状态） | 2.86145 | 17.487 | −24.86% | −23.96% | −0.49% | — |
| `random_delta` | 3.75921 | 42.914 | −1.29% | −0.10% | +30.73% | +31.37% |
| `field_shuffled_full`（整读出换样本） | 2.86191 | 17.495 | −24.85% | −23.95% | −0.47% | +0.02% |

**配对 bootstrap（2,000 次；差值 = a−b，负=更好）**

| 对比 | 平均差 NLL | 95% CI | a 更低的样本比例 |
|---|---:|---|---:|
| `topk` − `none` | **−0.0452** | [−0.0497, −0.0408] | 74.0% |
| `topk_shuffled` − `topk` | −0.00054 | [−0.00322, +0.00221] | 50.5% |
| `static` − `topk` | −0.8876 | [−0.9074, −0.8694] | 100.0% |
| `static` − `none` | −0.9328 | [−0.9532, −0.9132] | 100.0% |
| `head_true` − `static` | **−0.01418** | [−0.01589, −0.01256] | 69.5% |
| `head_true` − `head_shuffled` | **−0.00013** | **[−0.00058, +0.00031]** | **50.6%** |
| `head_shuffled` − `static` | −0.01405 | [−0.01579, −0.01241] | 70.4% |
| `field_shuffled_full` − `head_true` | **+0.00059** | [+0.00006, +0.00109] | 46.8% |
| `random_delta` − `topk` | −0.00386 | [−0.01247, +0.00435] | 48.3% |

**读法（B 臂）**：
- **没有场状态相关增益**：`head_true − head_shuffled = −0.00013`，95% CI **跨 0**，win 50.6%——与“抛硬币”无异。`head_true − static = −0.01418` 与 `head_shuffled − static = −0.01405` 几乎完全相等：**head 对 static 的 −0.49% 增益 ≈ 99% 来自与场无关的残差均值**（因为残差方向 99.8% 相同）。
- **回显 top-8 本身的边际作用很小**：`topk − none = −0.045`（−1.19%，win 74%），比 A 臂的 hub top-8（−0.076，−2.00%）还弱；`topk_shuffled − topk = −0.0005`（CI 跨 0）→ **回显的 top-8 作为集合即可，顺序无关**；`random_delta − topk = −0.004`（CI 跨 0）→ 任意同范数扰动≈topk，不改善。
- **整读出换样本**（`field_shuffled_full`，把另一条消息的 top-8 ids 和 delta 一起拿来）比 head_true 差 **+0.00059**（CI 勉强不含 0，win 46.8%）：说明“读出的 token 身份”有一点可检出的作用（~0.02% NLL），但注意这来自 **top-8 回显 ids 的替换**（`head_true` vs `head_shuffled` 只换 delta 状态时无差异）；量级只有 static 收益的 1/1500，不能当“场控制”。
- 为什么 B 的 `field_shuffled_full − head_true`（+0.00059）比 A（+0.00177）小？A 的 top-8 是 hub 词、几乎不变（换样本也差不多），只换 delta 残差；A 的残差方向变化（cos 0.987）比 B（0.9979）大，所以 A 的状态相关项反而更大。两者都远小于 static。

#### 4.2.2 Next-token 分布敏感度（32 例）

| 对比 | KL 均值 | KL 中位 | top-1 改变 |
|---|---:|---:|---:|
| `head_true` vs `head_shuffled` | **0.00138** | 0.00111 | **0 / 32** |
| `head_true` vs `static` | 0.06535 | 0.04996 | 7 / 32 |
| `head_shuffled` vs `static` | 0.06662 | 0.04972 | 7 / 32 |
| `head_true` vs `topk` | 2.80510 | 2.65273 | 28 / 32 |
| `static` vs `topk` | 2.57317 | 2.52727 | 29 / 32 |
| `topk` vs `none` | 0.28840 | 0.25598 | 13 / 32 |
| `head_true` vs `none` | 3.40173 | 3.36161 | 30 / 32 |

- `head_true` vs `head_shuffled`：KL **0.0014 nats**、top-1 **0/32**——比 A（0.0079、3/32）还小，解码器分布上完全不可区分。
- `head_true` vs `static` 与 `head_shuffled` vs `static` 都是 0.065–0.067 nats、7/32：差异来自通用残差均值，不是场状态。static/topk 相对前缀的 KL 2.6–2.8 nats、top-1 28–29/32，再次说明“前缀确实被解码器吃到”，但起作用的是 static 方向。

#### 4.2.3 Train vs held-out gap

| 条件 | train（384 例） | test（929 例） | gap（test−train） |
|---|---:|---:|---:|
| `none` | 3.84239 | 3.80830 | −0.03409 |
| `topk` | 3.79027 | 3.76307 | −0.02720 |
| `static` | 2.87836 | 2.87550 | −0.00286 |
| `head_true` | 2.86286 | 2.86132 | **−0.00154** |
| `head_shuffled` | 2.86344 | 2.86145 | −0.00199 |

- 无过拟合迹象（test 略低于 384 例子集）；head_b 只训了 step 400/约 1/3 epoch（早停），train gap 仍≈0。注意 train gap 子集仅 384 例，噪声约 ±0.005。

#### 4.2.4 生成（greedy，20 条分层 test prompts；max_new_tokens=80；**sampled 未跑**——GPU 交接/时间盒，B 臂只做 greedy 样例）

| 条件 | 字符数 | token 数 | 撞 80-token 上限 | 句末标点收尾 | distinct-2 | 4-gram 重复率 | 与 reference Jaccard | 与 user Jaccard | 共情词命中 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `none` | 109.0 | 65.3 | 12/20 | 4/20 | 0.939 | 0.007 | 0.035 | 0.039 | 1.10 |
| `topk`（回显） | 116.8 | 68.0 | 12/20 | 4/20 | 0.937 | 0.007 | 0.033 | 0.045 | 1.40 |
| `static` | 67.8 | 34.4 | 0/20 | 20/20 | 0.915 | 0.024 | 0.077 | 0.069 | 2.45 |
| `head_true` | 67.0 | 34.3 | 0/20 | 20/20 | 0.926 | 0.014 | 0.077 | 0.056 | 2.50 |
| `head_shuffled` | 64.8 | 32.9 | 0/20 | 20/20 | 0.935 | 0.008 | 0.076 | 0.055 | 2.60 |

- **文本差异（greedy）**：`head_true` vs `head_shuffled`：平均归一化编辑距离 **0.1393**，**11/20 完全相同**，9/20 有差异（多为小幅改写；少数因 greedy 级联差异较大：te_00270 ed 0.758、te_00766 0.516、te_00876 0.513）；平均 token 差 +1.45，中位 |差| 0.0。`head_true` vs `static`：ed 0.4876，identical 1/20。`static` vs `topk`：ed 0.8420。
- **自动指标差（head_true − head_shuffled）**：字符 +2.2、ref Jaccard **+0.0011**、user Jaccard +0.0015、共情词 **−0.10**、distinct-2 −0.0088、4-gram 重复 +0.0057 → **无一致方向**。
- **风格/退化**：与 A 相同——`none`/`topk` 12/20 撞 80-token 上限被截断、爱用 Markdown/emoji/长段落；`static`/head 系列 0/20 截断、20/20 句末收尾、更短更平实、共情词 2.45–2.60（none 1.10、topk 1.40）。`static` 的 4-gram 重复率 0.024 略高（20 条里有少量重复措辞），head_true 0.014、head_shuffled 0.008；未见严重复读。**风格变化主要来自 static，不是场**。`topk` 的“与 user Jaccard” 0.045（none 0.039）略高，暗示回显前缀让回复稍微更贴用户原词，但幅度很小，样本里没有明显逐字复读/回显现象。
- **样例**（完整见 `results/gen_b_settle0/samples.md`）：
  - `te_00976`（婚恋）：none/topk 长段 Markdown 被截断；static 85 字“…增加你们之间的亲密感”；head_true=head_shuffled=83 字（完全相同；“…增加你们之间的互动”）。
  - `te_00158`（婚恋）：static 59 字“没关系，你可以试着去问他，或者尝试去理解他的想法…不要过于担心。”；head_true=head_shuffled=31 字（完全相同；“没关系，你可以尝试和他沟通，告诉他你的感受，让他知道你的想法。”）。
  - `te_00995`（情绪，感谢）：static=head_true=head_shuffled=33 字完全相同（“不用客气，我很高兴能够帮助到你。如果你有任何需要，随时都可以找我。”）；none 60 字带 emoji，topk 79 字长段。
  - `te_00585`（职场，感谢）：static 35 字；head_true 33 字；head_shuffled 34 字（“如果你还有其他问题…” vs “如果你有任何问题…”）——措辞微差。
  - `te_00876`（社会，育儿焦虑/大自然活动）：static 35 字简版；head_shuffled 41 字（“很好，我们可以一起尝试一些有趣的活动…放松身心”）；**head_true 78 字**（“…比如，我们可以带他们去公园或者郊外，让他们在大自然中自由奔跑、玩耍，感受大自然的美好。”）——这条是 true 状态相对 shuffled 明显更长、更贴用户“大自然/有趣活动”的个例（与用户原词有语义呼应），但仅 1/20 个例、且没有对应 NLL 优势，不能当证据，只能作为“若场状态携带回显内容，生成上偶尔会放大相关内容”的观察项。

#### 4.2.5 B 臂小结

1. **B 臂没有出现比 A 更强的场状态相关效应**：`head_true − head_shuffled = −0.00013`（CI 跨 0，win 50.6%）、KL 0.0014、top-1 0/32；学习到的残差方向 99.8% 相同、delta 范数 std 0.07%。即使把读出改到 drive 结束（保留 7.6/8 回显），头也没有把回显状态转化为有效的逐消息 delta。
2. **B 臂能观察到的“场/读出”作用全是静态或回显身份层面的**：static delta 相对 topk −0.888（−23.6%，风格/长度适配）；回显 top-8 相对 none −0.045（−1.2%，顺序无关）；整读出换样本 +0.00059（CI 勉强不含 0，来自 top-8 回显 token 身份）；同范数随机 delta ≈ topk（不改善）。
3. **回显≠理解**：B 臂 top-8 基本是用户原词（7.6/8）且多为功能词；生成上 head_true/head_shuffled 11/20 完全相同、9/20 小幅改写，无稳定质量优势；仅个别 prompt（te_00876）出现与用户原词相关的内容展开，属轶事。
4. **两臂合起来**：A（坍缩）/ B（回显）都没有给出“场状态能有用且因果地控制回复”的正证据；B 的 `field_shuffled_full` 小效应（+0.0006）与 A 的 `head_true − head_shuffled` 小效应（−0.0018）都远小于 static 的 ~24% NLL 收益。field 条件增量最多到 0.06% NLL / 0.008 KL 量级（A），且在 B 上消失。**结论是负面的（对“场读出头能控制回复”而言），但诊断出了明确原因与下一步杠杆。**

---

## 5. 两臂对照与对研究问题的直接回答

| 指标 | A 臂（20 drive + 20 settle，产品默认） | B 臂（20 drive + 0 settle，实验性） |
|---|---:|---:|
| 场 a 两两余弦（消息间） | 0.9982 | 0.9611 |
| 命中 token 进入 top-8（/8） | 0.78 | **7.63（输入回显）** |
| top-1 token 分布 | 「我们可以」7,985/8,000 | 建议 599 / 的 582 / 想 449 …（分散） |
| top-8 集合 Jaccard（消息间） | 0.604 | 0.094 |
| `topk` − `none` | −0.0763（−2.00%，CI 不含 0） | −0.0452（−1.19%，CI 不含 0） |
| `topk_shuffled` − `topk` | +0.0046（CI 不含 0，但很小） | −0.00054（CI 跨 0） |
| `static` − `topk` | **−0.8479（−22.72%）** | **−0.8876（−23.59%）** |
| `head_true` − `static` | −0.01542（−0.53%） | −0.01418（−0.49%） |
| `head_shuffled` − `static` | −0.01360（−0.47%） | −0.01405（−0.49%） |
| **`head_true` − `head_shuffled`** | **−0.00182（−0.06%，CI [−0.00260,−0.00103]，win 53.9%）** | **−0.00013（CI [−0.00058,+0.00031]，win 50.6%）** |
| `field_shuffled_full` − `head_true` | +0.00177（CI [+0.00092,+0.00260]） | +0.00059（CI [+0.00006,+0.00109]） |
| `random_delta` − `topk` | +0.02759（更差） | −0.00386（CI 跨 0，≈topk） |
| KL `head_true` vs `head_shuffled` | 0.00787 nats，top-1 3/32 | **0.00138 nats，top-1 0/32** |
| 残差方向两两余弦 | 0.987 | 0.9979 |
| val best：static / head | 2.8483 / 2.8306（step 800） | 2.8425 / 2.8289（step 400，早停） |
| train gap：head_true（test−train） | +0.00118 | −0.00154 |
| greedy 文本 `head_true` vs `head_shuffled` | 平均归一化编辑距离 0.186；**6/20 完全相同** | 0.139；**11/20 完全相同** |

**对任务的直接回答**

1. **离线训练的小读出头能否让场状态对 Qwen 回复产生可测影响？**
   - **A 臂：在统计意义上“可检出”，但幅度极小，不足以称为有用控制。** 真场状态比打乱场状态低 0.00182 NLL/token（−0.06%，CI 不含 0，win 53.9%）、next-token KL 0.0079、top-1 改变 3/32；greedy 文本 14/20 有措辞差异（6/20 完全相同）。但残差方向 98.7% 相同、delta 范数变化仅 ~1%；没有一致的质量方向（ref Jaccard +0.008、共情词 −0.05、长度不变）。这可以写作“场状态条件对解码器有可测的微弱影响”，**不能**写作“场状态控制了回复”。
   - **B 臂：无可测状态相关影响。** 真场状态 vs 打乱场状态 −0.00013（CI 跨 0，win 50.6%）、KL 0.0014、top-1 0/32；残差方向 99.79% 相同。B 臂的场状态虽然保留了消息 token 回显，但头没有把它学成逐消息 delta。
2. **是否优于零训练 baseline / 打乱场对照？**
   - 相对 `topk`：head_true 低 0.86–0.90 NLL（−23%～−24%），但这是 **static 前缀的通用风格/格式适配**（`static` 单独就取得同样量级），不是场的功劳；`static` 自己的 16,384 参数就把 NLL 从 3.73 降到 2.88。
   - 相对 `head_shuffled`：A 有 −0.0018（0.06%）的统计小胜；B 为 −0.00013（不显著）。
   - 相对 `static`：head 多 −0.014～−0.015（−0.5%），其中 ~88%（A）/ ~99%（B）是残差均值（打乱场也得到），真正场相关部分最多 0.0018。
   - 相对同范数随机 delta：static/head 大幅更好；随机扰动在 A 变差（+0.028）、在 B ≈topk（−0.004，CI 跨 0）。
3. **为什么？** 诊断给出三层原因：(i) **A 臂场状态坍缩**（top-1 恒为「我们可以」、a 余弦 0.998）；（ii) **B 臂只是输入回显**（7.6/8 命中、settle≥1–2 即掉出、多为功能词），不是联想/语义；(iii) **读出头/残差也坍缩成近常量**（余弦 0.987/0.9979），且线性信息探针显示场特征只与消息长度相关、topic≈多数类、共情词 R²≈0.002——场特征里本来就没有可用的回复语义。即使有回显信息，0.57M 头/400–800 步下也没有转化为状态相关 delta（单 seed，不能区分“信息没用”与“头没学到”）。
4. **negative result 的价值**：明确否定了“把 product 默认 20+20 的场 top-8 直接接个读出头就能控制回复”的路线；同时定位了下一步真正的杠杆是**改读出时机/场词表/持久场**，而不是继续加读出头容量；并给出可复用的硬对照（static / shuffled-state / field_shuffled_full / random same-norm）与产品接口验证。

---

## 6. 运行时 / 接口自检

- **无梯度**：A 臂 eval 的 18 次 eval 调用内部 `torch.is_grad_enabled()` 观测均为 `False`；生成 80 次 `generate` 调用内部均为 `False`；Qwen 全部参数 `requires_grad=False`。
- **参数哈希（Qwen 冻结）**：A 臂 eval_a 前后 `hash_module_params`（全参数 SHA-256）`d88e7e3f…` 一致；生成前后一致；head 参数 SHA-256 前后一致（`c2d4460a…`）。B 臂：eval 前后 head 参数 SHA-256 一致（`c1134cd6…`）、18 次 eval 调用内部 `no_grad` 全 False；生成 40 次调用内部 `no_grad` 全 False、head 哈希一致；**B 臂未重跑 base hash**（`base_hash: None`，GPU 交接/时间盒）——A 臂已用同一冻结模型、同一评估代码路径验证 base hash 前后一致（`d88e7e3f…`）。B 臂训练/早停期间未改动 Qwen 参数（所有 `requires_grad=False`；只训练 head 参数）。
- **产品契约**：`checkpoints/exp8_head_a.pt`（2,269,445 B，`trained=True`，head_hidden=32，566,336 参数）被产品 `Readout(mode='head')` 成功加载；用真实场（20+20）对 test[0] 生成 plan：`prefix_delta` 与 harness 的 head 输出最大绝对差 **5.96e-8**，top-8 ids 完全一致；`top_tokens=[我们可以, 现在, 一起, 了, 没有, 无法, 我们, 可是]`（再次说明 A 臂 top-8 是 hub 词）。
- **产品 CLI `--mock` 端到端**：`cmd`: `--config configs/cli_mock_a.json --readout head --readout-head checkpoints/exp8_head_a.pt --mock --no-stats`，输入 1 条用户消息 + `/state` + `exit`：exit 0；`读出: head (k=8, head=on)`；history 中 `mode=head, head_used=True, delta_norm=27.9437, k=8`；预算 `2,274,069,824 + 566,336 = 2,274,636,160 / 3,000,000,000 ✓`；guard：backward/optimizer/grad-enabled 全 0、tracked 1 → ✓；参数哈希前后一致；state/logs 全部写在 `results/cli_mock_a/`，**产品目录无新增/修改**（`Get-ChildItem` 近 15 分钟无变更）。这是接口/加载/预算证明，不是真实生成质量评估（mock 不加载 Qwen）。
- **一次只加载一个 Qwen**：训练/评估/生成串行，GPU 峰值 `alloc 6.35GB`；运行期间本会话无第二个 Qwen 进程。
- **B 臂产品接口**：`checkpoints/exp8_head_b.pt`（2,269,573 B，`trained=True`，head_hidden=32，566,336 参数，val best step 400=2.8289）被产品 `Readout(mode='head')` 成功加载并对 B 语义（`settle_ticks=0`）的真实场状态产出 plan：harness vs product delta 最大绝对差 **5.96e-8**、top-8 ids 一致（`contract.ok=true`）。产品若采用 B 臂需在 config 设 `field.settle_ticks=0`（实验性、非默认）；B 臂**未**跑产品 CLI `--mock`（A 臂已跑通同一路径）。

---

## 7. 失败、异常与保留记录

1. **eval batch=16 OOM**（`logs/eval_a_oom_attempt.log`）：8GB 卡上 `none` 条件 batch=16、长 prompt 时触发 CUDACachingAllocator OOM 重试（`free 0`，单条件 95s）。改为 `--batch-max 8 --token-budget 900` 后正常（23.5s/条件，`logs/eval_a.log`）。首轮 eval 的 broadcasting bug（`delta_random` 归一化 shape 错）记录在 `logs/eval_a_first_attempt_error.txt`，已修，不影响结果。
2. **smoke 训练卡住**（`logs/smoke_static*.log`、`results/train/smoke_static*`）：初版 `load_split` 对压缩 `.npz` 的 `feat` 每次索引都解压整份 24MB，4,000 行时卡死；改为一次性载入数组后正常（`smoke_static3` 6 步 13.6s 成功）。
3. **GPU 占用极紧**：多次 `nvidia-smi` 显示全卡 used 7.8GB / free ~0.1–0.4GB（本进程 alloc 6.3GB + 系统/桌面 ~1.5GB）；训练/评估均成功，但 batch 上限低（训练 B≤4，评估 B≤8）。这是 8GB 卡的实况，不掩盖。
4. **head_a 轻微过拟合**：val 在 step 800 最低 2.8306，step 1152 回升 2.8378；best 取 step 800。test−train gap +0.0012，不严重，但说明 4,000 对/0.57M 参数下已接近容量边界（ratio 0.0071 低于建议 0.025）。
5. **生成被 80-token 截断**：`none`/`topk` 12–13/20 greedy 撞上限，导致长度/完整度比较偏袒学习前缀；本报告不把“变短”当作质量提升，只把它记为风格/格式变化。未用更长 max_new_tokens 重跑（时间盒）；列为下一步。
6. **研发中的次要问题**：`--field-tag ""` 在 PowerShell 中空串被丢弃导致一次启动失败（已改为默认省略）；`delta_random` shape bug；均保留日志/记录。
7. **B 臂 head_b 早停（非计划内）**：原计划 1 epoch=1,152 步；训练到约 step 750–800 时因 GPU 交接/时间盒（lead 要求尽快释放 GPU，root 要做真机验收，另有 exp13 等待）在 19:19 停止（`logs/train_head_b.log` 最后记录 step 750；`val.jsonl` 到 step 600；`results/train/head_b/status.json` 已更新为 `state="stopped_early"` 并注明原因）。采用 val 最优 **step 400** checkpoint（val 2.8289，step 600 回升 2.8307，未见更优）。残差训练步数约为 static_b 的 1/3，对 head 保守；不能排除更长训练会学到更多状态依赖。实际状态以 `val.jsonl`、`best.pt`、`checkpoints/exp8_head_b.pt` 与 `logs/train_head_b.log` 为准。
8. **B 臂 eval batch=8 OOM**（`logs/eval_b_oom_attempt.log`）：与 A 首次 batch=16 类似，B 臂在 8GB 卡 + 另一 Qwen 进程短暂共享时 batch=8 触发 OOM（`none` 95s 重试后完成）；改为 `--batch-max 4 --token-budget 450` + `PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True` 后正常（26–30s/条件，`logs/eval_b.log`，总 304.9s）。`head_b` 的 `best.pt` 为 step 400（不是 step 600 的 last）。
9. **B 臂未跑 sampled 生成、未重跑 base hash**：B 臂只跑 greedy（20 条）生成（`logs/gen_b.log`，246 s；`results/gen_b_settle0/summary.json` 的 modes 仅 greedy）；sampled 在 A 臂已显示受采样噪声主导且不能作因果证据，B 臂为时间盒省略；B 臂 eval 用 `--hash-check` 关闭以节省 ~40s，故 `base_hash=None`（A 臂已验证同一模型/代码路径；B 臂的 no_grad 与 head 哈希仍记录，head 哈希一致）。
10. **GPU 共享插曲**：B 臂训练后半段/评估/生成期间，另一个实验（exp13）曾短暂加载第二个 Qwen（8GB 卡上两进程，free ~0.1–0.2GB），导致 step 时间从 0.25s 升到 1–2.7s、生成变慢；经消息协调后对方停止，B 生成恢复。未影响数值结果，但拖长 wall；所有 B 臂时间以日志为准（static_b 463.8s；eval 304.9s；gen 246.0s；head_b 至停止约 10 分钟）。

---

## 8. 结论：支持什么、不支持什么

**支持（有证据）**
1. 在冻结 Qwen3.5-2B 上，只训练 16,384 参数的静态 soft-prefix delta，即可把 held-out 回复 NLL 从 3.73（topk）/3.81（none）降到 2.88（PPL 41.8→17.9），并在 greedy 生成中稳定改变风格（变短、平实、句末完整、少 Markdown/emoji、更接近 SoulChat 参考风格）。通道与优化是通的。
2. 在 static 之上加一个 0.57M 的场条件读出头（隐藏 static bias 冻结），真场状态相对打乱场状态有**统计可检出**的极小增益：NLL −0.00182（−0.06%，95% CI [−0.00260, −0.00103]，win 53.9%）、KL 0.008 nats、top-1 3/32；greedy 文本 14/20 有措辞差异（6/20 相同）。`field_shuffled_full` 与 head_true 的差 +0.00177 与之一致。
3. **B 臂对照（settle=0）给出清晰阴性结果**：`head_true − head_shuffled = −0.00013`（95% CI [−0.00058, +0.00031]，win 50.6%）、KL 0.0014 nats、top-1 0/32；残差方向余弦 0.9979、delta 范数 std 0.07%。head 相对 static 的 −0.0142 中 ~99% 是通用残差均值（head_shuffled 也 −0.0141）。回显 top-8 相对 none 只 −0.045（−1.19%）；整读出换样本只差 +0.00059（来自回显 token 身份）；`topk_shuffled ≈ topk`（顺序无关）。**即使保留输入回显，读出头也没有产生可测的场状态条件增益。**
4. 产品接口真实可用：`exp8_head_a.pt` 可被产品 `Readout`/CLI 加载并产出正确 plan（delta 最大差 5.96e-8、top-8 一致、预算+守卫+哈希通过）；`exp8_head_b.pt` 也被产品 `Readout` 加载并产出正确 plan（同样 5.96e-8、top ids 一致；需 `settle_ticks=0` 才匹配 B 语义）。产品默认长 system prompt 下未做真 GPU 生成，仅 mock。
5. 诊断出两个根因并给出量化：**A 臂 hub 吸引子坍缩**（top-1 7,985/8,000=「我们可以」；a 余弦 0.998；残差方向 98.7% 相同）与 **B 臂输入回显**（top-8 命中 7.6/8；settle≥1–2 立刻掉出；残差方向 99.8% 相同）。这解释并限制了任何读出头能做的事。

**不支持 / 不能声称**
- ❌ “场状态控制了 Qwen 回复的内容/语气”：A 臂状态相关增量仅 0.0018 NLL（0.06%）、KL 0.008、top-1 3/32；生成上无稳定质量优势；6/20 完全不变。
- ❌ “static/head 的大 NLL 收益是场读出的功劳”：static 单独用 16,384 个全局参数就取得 22.7% NLL 降幅；head 相对 static 的 88% 增益来自与场无关的残差均值（head_shuffled 也得到 −0.0136）。
- ❌ “零训练 top-8 baseline 证明了场控制”：A 臂 top-8 几乎是常量 hub 词，且相对 none 仅 −0.076（2.0%），更像固定软前缀；`topk_shuffled` 仅差 +0.0046。
- ❌ “B 臂说明场理解了语义”：B 臂 top-8 是输入 token 回显（7.6/8），不是联想；B 臂结果见 §4.2，且即便有效也只能解释为 echo/emphasis。
- ❌ “B 臂的场读出头有效/优于打乱场”：B 臂 head_true vs head_shuffled −0.00013（CI 跨 0，win 50.6%）、KL 0.0014、top-1 0/32；head 残差近常量（cos 0.9979）。唯一涉及“场”的 +0.00059 来自 top-8 回显 token 身份被替换，且幅度极小。
- ❌ “读出头可以上线”：4,000 对、单 seed、ratio 0.0071、A 臂增益极小、B 臂非产品默认；需扩数据/多 seed/改读出时机后再评估。

---

## 9. 限制与下一步

**限制**（与 README §8 一致，摘要）：
- A 臂场状态坍缩；B 臂是回显；单 seed、单结构（hidden=32）、单数据规模（4,000 对、1 epoch）；pairs/param=0.0071 低于 exp9 建议 0.025；train-gap 子集仅 384 例；未做多轮持久场（每条消息 fresh field，不同于产品跨轮累积状态）；短中性 system prompt 而非产品长 system prompt；未做人工盲评；生成 max_new_tokens=80 导致 none/topk 截断；sampled 生成不能作因果证据；B 臂 checkpoint 需产品 `settle_ticks=0` 才匹配训练分布。
- B 臂 head_b 因 GPU 交接早停（约 step 750–800/1,152，采用 val best step 400），残差训练量约为 static 的 1/3；B 臂只跑了 greedy 生成（20 条），未跑 sampled；B 臂未重跑 base hash（A 臂已验证）；B 臂单 seed。“头没学到状态依赖”与“回显状态对回复本来就没用”在单 seed/早停下无法区分。

**下一步（按优先级）**
1. **改读出时机/场，而不是先加头**：A 臂已表明“40 tick 后场状态几乎不带可用的消息特异信息”（top-1 恒为「我们可以」、a 余弦 0.998）。可试：(a) settle 1–3 tick（保留部分命中词，避免纯回显；本报告 probe 显示 settle=1 命中 1.2/8、settle=2 2.0/8）；(b) 换 512 词表 v1 或重建词表（内容词覆盖 13.2%→92.1% 的 v1 已有数据，但 idle 自燃且慢 60–120ms/tick，需先压 idle）；(c) 多轮持久场：用 SoulChat 轨迹按轮驱动，检查状态是否携带对话历史信号（更接近产品）。
   - 注：B 臂说明“仅把 settle 改为 0”不够——回显的是功能词为主，且头仍学成近常量。下一步应优先换**词表/内容词覆盖**（v1 512 或重建内容词表）与**多轮持久场**；若继续用 B 类短 settle，需同时检查 top-8 是否真有内容词（用本报告 probe 的 `matched_in_top8`，并另算内容词占比作为门槛），并给头更多训练步/更小 hidden 以检验状态依赖能否学出。
2. **扩数据用 exp9 train/val（不要碰 exp9 test 调参）**：SoulChat-only train 83,523 对 / 5.5M tokens、val 1,642 对；按 exp9 建议 pairs/param ≥0.025，0.57M 头可先用 14k–20k 对，或按 1–3M 头配 25k–83k 对；test 留最终一次性评估。**本 pilot checkpoint 不能用 exp9 test 报数**（随机划分可能重叠）；需在 exp9 train 上重训。同步扩大 static 基线、head hidden（32→64/128）、多 seed（≥3）与数据规模臂（如 4k/14k/40k），报告 train-val gap 与学习曲线。
3. **读出头结构/目标**：本 pilot 只试了 static bias + MLP 残差（线性投影式）。可试更小 hidden（8/16，把 ratio 提到 ≥0.025）、纯 field-only head（无 static bias）以分离场贡献、线性/低秩 head、以 Qwen 隐藏态或回复 embedding 为辅助目标（黑盒蒸馏）、对比学习式目标；并保留 static / shuffled-state / 随机同范数 / field_shuffled_full 四个对照为硬门槛。
   - 特别注意：本 pilot 两臂的残差都退化为近常量（cos 0.987/0.9979）。若要让“场条件”真正可检验，需要确认优化确实利用了特征差异（例如检查残差方向/范数跨样本方差、per-example 梯度一致性，或在 B 臂上先验证头能过拟合小样本的状态差异），否则“头没学到”会与“场没用”混在一起。一个直接 sanity check：固定一批消息，训练 head 记住每条的 delta 目标（不穿 Qwen，仅回归到 oracle delta）看容量是否足够；本 pilot 未做，列下一步。
4. **评估升级**：人工/LLM 盲评（匿名、随机顺序、成对偏好）、行为维度评分（长度/共情/建议具体性/重复/自相矛盾/安全）、更长 max_new_tokens 与句界停止、多轮上下文、产品长 system prompt 下的真 GPU 对比、save 所有 generation；本试点自动指标只能当筛查。
5. **产品化路径**：`ReadoutHead` 契约与 `--readout head` 已跑通（mock CLI 验证）；若某臂出现稳定增益，再在产品配置里用 `readout.head.checkpoint` + `field.settle_ticks`（若采用 B 臂思路）并走 20 轮真 CLI 验收；同时把 `readout` 的 `top_k`/`k` 与 checkpoint 对齐；把读出头计入 3B 预算（本 head 566,336，占余量 0.08%）。

---

## 10. 复现与文件

复现命令见 [README.md](README.md) §6；核心产物：
- 本报告 `REPORT.md`；索引 `README.md`；机器可读汇总 `results/final_summary.json`；数据账 `results/data_accounting.json`；场诊断 `results/field_collapse_probe.json`、`results/field_information_probe.json`；残差探针 `results/head_residual_probe_{a_default,b_settle0}.json`；A 臂 `results/eval_a_default/summary.json`、`per_example.npz`、`table.csv`、`results/gen_a_default/{summary.json,generations_greedy.jsonl,generations_sample.jsonl,samples.md}`；B 臂 `results/eval_b_settle0/*`、`results/gen_b_settle0/*`；训练 `results/train/{static_a,head_a,static_b,head_b}/`；checkpoint `checkpoints/exp8_head_a.pt`、`checkpoints/exp8_head_b.pt`；产品 mock 接口检查 `results/cli_mock_a/`、`logs/cli_mock_a.log`、`configs/cli_mock_a.json`；日志 `logs/`（含 `eval_a_oom_attempt.log`、`eval_b_oom_attempt.log`、`train_head_b.log` 等失败/中断记录）。
- 证据等级：NLL/敏感度/哈希/无梯度/预算/产品接口为实测；生成为自动指标 + 可复核文本样例（非盲评）；“原因”判断基于诊断实验（collapse probe、信息探针、残差方向统计）与对照，不是可解释性证明。
