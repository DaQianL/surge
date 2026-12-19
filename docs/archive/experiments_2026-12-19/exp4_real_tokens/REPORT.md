# exp4 阶段报告：真实 token 涨落场 + 软概率闸门 + Qwen 零训练读出

- 日期：2026-12-18（第三轮）。状态：**真实 token 场原型首次跑通；Qwen 读出/生成 demo 跑通（GPU）；仍很探索，不能称已验证拟人/记忆机制**。
- 数据：[real_tokens_v0.npz](data/real_tokens_v0.npz) / [real_tokens_v0.json](data/real_tokens_v0.json)（128 个真实 Qwen token、2048d embedding、474 条共现边，详见 [README](README.md)）。
- 代码：`src/field_real.py`（真实 token 场，软闸门）；`tools/run_real_demo.py`（提示激活/软回忆）；`tools/readout_qwen_demo.py`（GPU 读出）；`tools/prepare_real_tokens.py`（数据准备）。
- 结果：`results/real_tokens_demo.json`、`results/readout_demo_4.json`、`results/soft_priority_bench.json`（早期 readout_demo_1/2 有切片 bug、3 是旧硬闸门场，保留作调试记录）。

## 1. 按用户 12-18 晚指示：概率软闸门，集中两级，不用硬阈值

已把 exp2/exp3 的硬开关（`a>T_talk`、`dist<r_prox`、`C>0` 硬 mask、`cos>θ` 硬 clip/幂、硬跳过已关联对）改为**连续概率 + 伯努利随机**，并收窄过渡带、减少中间概率：

| 原来（硬） | 现在（软概率） |
|---|---|
| `a>T_talk` 才读出/说话 | `p_speak = 0.01 + 0.98·σ((a − 1.10)/0.02)`；对当前最大幅度给“开口概率”，可用 Bernoulli 采样；不再用 `a>T` 判断 |
| 伙伴 `a>1` 算回忆 | `p_recall = 0.01 + 0.98·σ((a − 0.85)/0.04)`；回忆=各伙伴的期望概率，可采样 |
| 距离 `<r_prox` 才可能换手 | `p_close = 0.002 + 0.998·σ((0.22 − dist)/0.02)`，所有对都有概率（近者近似 1，远者近 0） |
| 注意力只允许 C>0 | 软关联门 `g_ij = 0.002 + 0.998·σ((C_ij − 0.15)/0.02)`，logits=`log g + β_C·C + β_sem·S + β_a·u`；非关联仍有极小概率，不硬屏蔽 |
| 冥想 `clip((cos−θ)/(1−θ),0,1)^p` | 连续软重合 `ov = σ((cos−0.86)/0.025)`，`med = med_I·Σ α_ij·ov_ij`；无硬截断 |
| 已关联对直接跳过换手 | 软因子 `assoc_swap_factor=0.05`（不是硬跳过；仍低概率） |
| 快→慢写入硬门槛 `Hs` | sigmoid 软门 + 基线扣除；耐久度门也是 sigmoid 软门 |

**两级集中/效果试验**：
- 把 `speak_w`/`recall_w`/`assoc_w`/`prox_w`/`dur_gate_w` 收窄到 0.02–0.06，让概率主要落在近 0 或近 1。
- 试过把冥想重合改成**两级伯努利事件**（按 `ov` 概率整份 boost，而不是连续比例）：实测 idle 反而几乎全程高幅（800 tick 里 mean p_speak≈0.96–0.98）→ **效果更差，已回退**成连续软重合（`med_stochastic=False`），把 med_I 调到 0.5、θ=0.86、w=0.025。
- 当前真实场默认（`results/soft_priority_bench.json`）：idle 4 seeds 的 mean `p_speak` ≈ .05/.29/.01/.22，单 tick p>0.9 仅 0–3%，max p_speak .88–.96；**seeded（情绪+5 个共现邻居相位对齐）5 seeds 的 max a 1.07–1.15，但 max p_speak 仅 .18–.90、mean p_speak .01–.13（没有 seed p>0.9 过半）→ 冥想点火明显不如消息强**；消息（情绪，I=10×12）max a 2.10–2.14、max p_speak .99。说明软闸门能压住 idle，但“冥想能不能稳定过阈”还需调/换机制；不是已解决。

**仍需注意**：软门不是免除调参；概率集中到两级后，真实图的 hub 正反馈/idle 自燃更敏感（早先 med_I=.7 + 与硬开关同样强度时 idle p_speak≈.68、p>0.9 占 36%），所以必须配合更低的 med_I 和更窄的门。当前是机制选择，不是“概率化自动稳定”。

## 2. 真实 token 场激活（message → 想法词）

输入 prompt → 只把 prompt 中落在 128 词表内的 token 注入（ext=3×20 tick），其余由共现+语义注意力扩散；无任何 Qwen 生成参与场。

| prompt | 命中词表 token | 场 top tokens（幅度，speak_p） | 场地 top `p_speak` |
|---|---|---|---:|
| 我最近总是很焦虑，晚上也睡不好，不知道该怎么办。 | 我、最近、总是、很、焦虑、不知道、该怎么办 | **我们可以** 1.09，现在 1.03，一起 1.02，了 1.01，无法 .97，我们 .97，没有 .97，寻求 .96 | .36 |
| 和他吵架之后我很后悔，但又不知道怎么开口。 | 仅「我很」 | 我们可以 1.00，一起 .92，寻求 .88，心理 .84，帮助 .78，现在 .75，不 .74，了 .74 | .02 |

- 第一句的场联想是像样的（我们可以/一起/无法/心理/帮助/寻求），说明真实共现+语义嵌入能产生“相关方向浮上来”；**但第二句只命中「我很」**，128 词表是高频功能词偏多、缺“后悔/吵架/开口”等实词 → 场基本没被有效驱动。这是词表覆盖问题，不是模型读懂了。
- 场 128 token、20 tick 驱动 +20 tick 演化耗时 **~83–110 ms**（软闸门版 CPU 单线程，含首次建对象）；soft 全对注意力比硬 C 邻域慢一些但可接受；500 tick 计时 **2.29 ms/tick**。

## 3. Qwen 读出/生成 demo（GPU，官方 Qwen3.5-2B，chat template，零训练）

**做法**：场激活后取 top-8 真实 token，把它们的 Qwen input embedding 按幅度序直接拼到 chat template 前作 soft prefix（不训练投影器、不梯度）；对比 no-prefix、shuffled-top-8、以及“top-8 词作 system 文本提示”。`max_new_tokens=40`，greedy。**最新带软闸门场的结果是 `readout_demo_4.json`。**

GPU 实测（`.venv`，RTX4060 Laptop 8GB，其它程序约 1.5GB 已占）：

- 模型加载 **7.5 s**（另一轮 5.1 s，视缓存/线程波动）；加载后 used VRAM **4.58 GB**（免费约 3.4GB）；只看短 prompt（~60 token）生成；
- 生成 **17–24 tok/s**；40 token 回复约 **1.65–2.31 s**；未测 8k 长上下文，KV 增大后会更紧；
- 对比之前：官方 Qwen 纯 PyTorch reference（无 Triton/fla）能跑到接近 30 tok/s 的解码，比预想好；训练/读出阶段可用 GPU，不拖 CPU 小场。

**输出观察**（完整 JSON 在 `results/readout_demo_4.json`）：

- 四个条件（无前缀/场 top/打乱 top/文本提示）都生成了**通顺共情回复**；没有出现早期 bug 的截断/复读（早期 demo_1/2 的 bug 是 `inputs_embeds` 返回值只含新 token，被误按 prompt 长度切片；已修）。
- **场 top soft-prefix 相对打乱/no-prefix 没有显示出稳定、可判读的优势**：prompt0 四种都像正常咨询回复，场 top 说“不知道该怎么办的无力感”，shuffled 说“想解决却不知从何下手”，无前缀说“恶性循环”；prompt1 场 top 说“想弥补却不知从何说起”，shuffled 说“纠结和矛盾”，无前缀说“后悔和不知道如何开口”都是合理回复。顶多看出 soft prefix 改变了措辞，不能归因为场状态；没有做盲评/统计，不能宣称“读出有效”。
- **文本提示条件会把词“加粗复读”，甚至加戏**：prompt0 的 system 提示让回复出现 `**我们**总是渴望…`；prompt1 把“寻求/不用/听到”加粗复读；更早一轮还写出“他刚才那样吼你”（prompt 没有“吼”）。把场词硬塞文本提示会引入无关情节；soft prefix 风险同样存在。
- 结论：**通道跑通，控制未证明**。零训练 embedding 前缀是一个 baseline；要做真正的读出，需要学一个编译/投影（离线拟合）或更好的读出结构，并以盲评/行为指标检验“状态变→语气/主动性变”，而不是仅看 loss 或通顺。

## 4. 真实 token 场软回忆/遗忘（探索，未拟合）

7 个真实 cue（自己/尝试/情绪/感受/理解/谢谢/焦虑）+ 各 3 个共现伙伴；t=0–11 同时驱动 7 cue，各 lag 用弱驱动探针，回忆用软 `p_recall` 对 3 伙伴取均值（不再 a>1 硬判）；换手概率/保护用数据驱动耐久度 `dur_mult = clip(exp(−1.5·z(log degree, log count)), .02, 50)`（强关联/高频→更不易换；**未用 Ebbinghaus 拟合**）；`swap_p0=.004`，`dur_eta=1.5`。

- 4 seeds 软 recall：lag75 **.43**、150 .61、300 .29、600 .36、1200 .39、2400 .38、4800 .64（std 很大 .10–.28）；swaps/run≈33。
- **不单调、明显震荡，(4800 反弹)** → 不能宣称类遗忘曲线；主要原因：只有 4 seeds、软 recall 与 probe 动态噪声大、真实图 hub/新路径可能让探针重新招募、软闸门下峰值不稳；且真实耐久度范围/交换参数未按真实行为校准。**Ebbinghaus 事后对照失败/无意义，不硬拟合。**
- 与 exp3 的教训一致：只把硬阈值换软门，不自动解决“遗忘曲线形状”；还需要把异质失稳率/寿命分布与因果数据对齐，及更稳定的读出/采样评估。

## 5. 性能/负载更新（实测）

- 128-token 真实场（soft 全对注意力 + 软换手）：**2.29 ms/tick**（CPU 单线程；500 tick=1.14s）。10Hz 实时：≈2.3% 单核；100Hz：≈23% 单核（纯 NumPy 原型；C++/稀疏/GPU 可更低）。**GPU 未用于场。**
- Qwen 读出阶段：GPU VRAM 实测 **4.58 GB used**（含约 1.5GB 其他程序），加载 5–7.5s；17–24 tok/s（40 token 输出 1.65–2.31s）；8k 长上下文/更长回复未测。
- 现有 128 token 场的可训练参数≈0（状态动力学 + 数据固定 embedding/关联），静默 <1B 余量极大；真实 token 扩到几百/几千、加可学习注意力/投影后仍在预算内。

## 6. 限制/下一步

- **词表**：高频功能词占多数（我/和/但是/你的），实词覆盖差；下一步应选词表时混入内容词（情绪/认知/关系/动作/名词）而非纯频率 top-128，或扩到 512–2048（同步扩语料/共现统计/embedding/图），否则很多真实 prompt 驱不动场。
- **软闸门**：目前只证明“能压住 idle + 不炸”；两级集中在真实图 hub 下会放大正反馈，冥想软门仍有 seeded 强弱不均；需要更稳的归一化/侧抑制/概率混合策略（换数学方法继续试）。
- **Ebbinghaus**：本原型未拟合出单调先快后慢曲线；用真实数据定失稳率/寿命仍是下一步，且需要更多 seeds/严格协议，不拿曲线当损失。
- **Qwen 读出**：零训练 top-token embedding 前缀只是 baseline，未见稳定控制；下一步可离线拟合一个小的“场状态→prefix”接口（读出头），或用 softmax 加权连续 prefix，并做盲评/语义/语气指标；文本提示基线会加戏，慎用。
- 未做真实多轮持久单弦、长期在线可塑性、产品整合；不宣称意识/真实情绪。

## 7. 文件

- `data/real_tokens_v0.npz/json`、`data/READ_ME_REAL_TOKENS.md`（128 token / embedding / 共现图数据卡）
- `src/field_real.py`（软闸门真实 token 场）
- `tools/run_real_demo.py` → `results/real_tokens_demo.json`、`results/run_real_demo_stdout.txt`
- `tools/soft_priority_bench.py` → `results/soft_priority_bench.json`
- `tools/readout_qwen_demo.py` → `results/readout_demo_4.json`（1/2 为修复前调试记录；3 为旧硬闸门场）
- `tools/prepare_real_tokens.py`（数据准备）
