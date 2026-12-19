# P3 阶段报告：由 P1 弦状态实时条件化的动态 soft-prefix（真实 Qwen 解码器端到端，GPU）

- 日期：2026-12-17。状态：**动态前缀通道已跑通并优于静态前缀的验证NLL（小规模试验）**；仍不是完整聊天系统，未评估实际生成语气/情绪质量；需扩数据、加seed与在线闭环验证。
- 脚本：`src/dynamic_prefix_train.py`；模型与数据：官方Qwen3.5-2B冻结权重、P1 GRU弦控制器冻结、SoulChat train/val前N对话的“上一user→assistant回复”。
- 核心问题：P2只证明了静态可训练prefix能影响解码器；P3问“**把prefix改成由逐轮弦状态 h_t 生成，解码器是否真的吃到状态差异并进一步降低验证NLL？**”

## 1. 结构（全成熟组件）

```text
冻结的P1 GRU弦控制器（1,453,323参数）
  输入：对话历史每句的冻结Qwen隐状态（2048d，L2 normalized）
  h_t = GRU输出 after reading 前一句user（256d，固定deterministic mean，无噪声采样）
        │
        ▼
动态prefix投影器（4,194,304可训练参数）
  proj = nn.Linear(256, 8×2048, bias=False) 权重N(0,w_init_std)
  prefix_t = static_bias(P2训练好的8×2048，作为固定共享底style) + proj(h_t).reshape(8,2048)
        │  (float32→bf16 cast)
        ▼
冻结的官方Qwen3.5-2B解码器（2.274B权重requires_grad=False，base零改动）
  inputs_embeds = concat(prefix_t [8×2048], token_embeddings(user prompt + assistant target))
  损失 = 只在assistant回复token+eos上的causal LM NLL；梯度穿Qwen→投影器
```

- P1控制器与底座都冻结；仅4.19M前缀投影器用AdamW训练；bias是P2静态prefix固定初始化（不训练）。两外挂合计约5.65M参数，远低于静默<1B/总≤3B预算。
- **静态 vs 动态严格对照**：同P2 static bias、同数据、同Qwen；把投影器输出置零即静态prefix；把每个验证例子的弦状态随机打乱即 shuffled-state control。
- **训练数据**：主改进run使用train64段对话/367个回复、val16段对话/97个回复（2,927 target tokens）；输入简单`用户：...\n助手：`+assistant原文+eos；不是chat template多轮，verification仍较小。 
- 训练显存与P2同级（约6.4–6.8GB/8GB）；因为base与P1均冻结且只反传小投影器，RTX4060 Laptop 8GB可行。`use_kernels=False`纯PyTorch reference无Triton。

## 2. 正式结果：3 seeds（`p3_dynamicprefix_l8_e2_64dial_lr2e-4_s0/s1/s2`）

配置：prefix_len=8，projector std init0.002，AdamW lr2e-4，weight_decay0.01，2 epochs=734步（367训练回复/epoch），wall约221s（含多次验证、shuffle评估）。

| 条件（同一验证集16段/97回复/2927 tokens） | 验证NLL/token↓ | 验证PPL↓ | 相对无前缀 |
|---|---:|---:|---:|
| 无prefix原始冻结Qwen | 3.31567 | 27.54 | — |
| 静态P2 prefix（投影器置零） | 2.79965 | 16.44 | −15.56% |
| 动态prefix初始化（未训练投影器） | 2.79934 | 16.43 | 基本=静态 |
| **动态prefix（P1弦状态条件化训练后）** | **2.76395** | **15.86** | **−16.64%** |
| 动态prefix但把state随机置换/shuffle | 2.84242 | 17.16 | 比真状态差2.84% NLL |

- **超过静态prefix**：NLL从2.79965降到2.76395（**−1.28%**，PPL16.44→15.86）。
- **状态依赖为因果**：同一prefix投影器用真状态NLL2.76395，打乱状态升到2.84242（+2.84%）；固定prompt比较下一token分布，真状态vs打乱状态prefix的平均KL均0.3067 nats、16例中10例top-1 token改变。说明不是只学了一个通用prefix，解码器确实利用了 `h_t` 的差异。
- 训练集367回复最终NLL2.5721，验证2.7640（gap约0.192），有轻度过拟合但验证仍优于静态；不是只记住训练集。

**3 seeds 复现（同配置，不同随机种子仅影响projector初始化/训练顺序；静态bias与验证集相同）：**

| seed | 无prefix NLL | 静态prefix NLL | 动态prefix NLL | 打乱state NLL | 真状态vs打乱 KL均值 | top1改变/16 | train NLL |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 3.3157 | 2.7997 | 2.7640 | 2.8424 | 0.3067 | 10 | 2.5721 |
| 1 | 3.3157 | 2.7997 | **2.7427** | 2.8105 | 0.2779 | 7 | 2.5772 |
| 2 | 3.3157 | 2.7997 | 2.7645 | 2.8479 | 0.3945 | 9 | 2.5664 |
| **均值±std** | **3.3157** | **2.7997** | **2.7571 ± 0.0124** | **2.8336** | — | — | — |

- 3/3 seeds 动态验证NLL都低于静态prefix；均值相对静态 **−1.52%**，相对无前缀 **−16.85%**；打乱state相对真状态平均差 **+2.78%**。结果方向稳定，但增益幅度小、数据/评测规模仍小。汇总文件 `results/p3_dynamicprefix_summary.json`。
- 仍比无前缀大幅好，但注意静态前缀已经贡献了大部分改善（generic风格），动态状态贡献约1.3%NLL；是否可转为“随情绪改变语气”的质量提升未做人工/生成评测。

## 3. 对照失败/调参run `p3_dynamicprefix_l8_e3_s0`（保留）

首轮用train32段/187回复、val8段/45回复，lr5e-4，3 epochs，无weight decay；最后验证NLL2.716（静态2.6822）——**训练集NLL掉到2.238/验证变差，过拟合**，最终输给静态。但训练中step322曾到2.6630，真状态final2.716好于shuffled2.7844，状态敏感性KL0.687、top1改变9/16。说明机制成立但不能小数据高lr猛训；这也是为什么改进run要同步加数据(共64段→367回复)并降lr/加wd，才得到优于静态的2.76395 vs2.79965。失败run原样保留，未删除。

## 4. 正确的解释/边界

**证明了**：
1. P1弦控制器输出 `h_t` 经一个标准线性投影器能生成8个连续soft-prefix；梯度穿冻结官方Qwen实现端到端训练（4.19M参数，总计外挂5.65M），验证loss相比无前缀和相同静态前缀都更低。
2. 真状态prefix优于随机打乱状态，直接证明 decoder 在用弦状态差异；这比P2静态prefix进一步接近“相关方向/语调由弦状态决定”。
3. 8GB GPU上可训练该闭环；当语料从32→64训练段、降低学习率/加wd后从过拟合变为略优于静态。

**不能夸大**：
- 验证只16段/97个回复/2.9k tokens，模型/投影器单seed；统计置信度有限，需多seed、更多独立对话/话题/来源验证。
- 训练只1–2 epochs、单seed、前缀长度固定8；未扫L、rank、lr、wd、初始化。
- 仍只做next-token NLL，无人工盲评/情绪语气KL/生成文本检查；没证明“温柔、依恋、性张力、自发生气”等具体拟人特质已出现。
- P1控制器是在同一SoulChat子集上预训练，可能给prefix泄漏了话题/长度特征；shuffle state control显示状态有用，但需held-out话题/跨域测试真正泛化。 
- 离线训练每段对话重置状态便于BPTT拼批；**最终运行时仍遵守用户铁律：一根弦不分裂、不重置，一直延续到删除实例**。训练片段只是采样窗口，不是多个弦实例。
- 原方案“prefix由p2输出、层间逐token可见”等机制已简化成固定8标签嵌入；真实生成调整尚未验证。

## 5. 下一阶段

1. 多seed+更多对话扩到train128/256段、跨主题/跨语料验证动态prefix是否稳健优于静态；扩动态prefix投影器参数/增加层需同步扩数据。
2. 真正生成评估：固定prompt在不同弦状态/介入向量下生成回复，人工或规则盲评语气/主动性/拒绝/亲密表达是否按预期变化；对比无prefix/静态/shuffle。
3. 接入在线闭环：真实用户反馈或外部纠正更新弦状态/prefix/慢层，保留内部冥想回放但外部真值权重大；用held-out验证闸门。
4. 慢层重设计（当前rank-8读出适配器≈无效），把慢变量用于门控/温度/prefix低频偏置，做可测贡献。

原始运行在 `runs/p3_dynamicprefix_l8_e2_64dial_lr2e-4_s0/`、`runs/p3_dynamicprefix_l8_e3_s0/`（含checkpoints/metrics/日志）。
