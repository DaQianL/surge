# P2 真实 soft-prefix 注入验证报告（官方 Qwen3.5-2B 解码器端到端反传，GPU）

- 日期：2026-12-17。状态：**前缀注入通道已跑通，证明虚拟token能影响真实解码器并降低验证NLL**；但本轮是“静态可训练前缀”验证，还没接到P1控制器的逐轮弦状态，也还没有评估生成回复语气是否更拟人。
- 脚本：`src/soft_prefix_smoke.py`。硬件：RTX4060 Laptop 8GB；GPU训练时显存总占用峰值约6.8GB/8GB（含桌面约1.4GB；模型加载后free3.42GB），说明8GB上冻结2.274B底座+软前缀反传可行，但要避免同时跑其它大GPU任务。
- 模型：官方Qwen3.5-2B HF权重，bf16，`use_kernels=False`纯PyTorch reference（无Triton/fla）；**底座所有权重冻结**，不解冻任何base参数，仅优化 `prefix` float32参数张量，前向时cast到bf16并与token embedding拼接；梯度穿过整个解码器回到prefix；没有微调lm_head/embed/attention权重。
- 数据：从SoulChat train/val选中的对话取“上一句user → 紧接assistant回复”配对；输入为简单格式`用户：...\n助手：`（prompt截尾最多96 token），目标是assistant原文（≤64 token）+ eos。没有把“我开心/焦虑”等情绪标签作为监督；只是真实回复文本的因果语言模型NLL。

## 1. 更大正式运行 `p2_softprefix_l8_e2_main`

- 配置：prefix_len L=8个连续虚拟token，每个宽2048 → **可训练参数16,384**；初始化 N(0,0.02)；AdamW lr0.02，无weight decay；2 epochs；train examples187（来自32段对话）、val examples45（来自8段*不同*对话，val tokens1,223）。训练步数374，耗时约101秒（含多次验证/日志；GPU约0.15s/step级别的batch1）。
- GPU运行日志：`runs/p2_softprefix_l8_e2_main.console.log`、`train.jsonl`、`val_history.jsonl`、`metrics.json`；参数保存 `prefix_final.npy/pt`。

| 条件 | 验证NLL / token | 验证PPL | 相对无前缀 |
|---|---:|---:|---:|
| 无前缀 baseline（原封不动Qwen） | 3.2037 | 24.62 | — |
| 随机初始化 prefix（训练前） | 3.8044 | 44.90 | 明显变差（随机向量是扰动） |
| **训练后 prefix（8个虚拟token，16,384参数）** | **2.6822** | **14.62** | **NLL降低16.28%，PPL降低约40.6%** |

相对随机初始化prefix：NLL下降 **29.50%**。训练集187例最终NLL2.8249（训练轮次中验证已稳定，epoch1末2.6853、epoch2内最低约2.6671，最终2.6822，无明显过拟合恶化）。
- **解码器输出分布确实被改变**（固定prompt、比较下一token分布，16个val例子）：无前缀→训练prefix的KL散度均值 **1.399 nats**（中位1.388）；**16例中10例top-1预测token改变**；不是prefix被模型忽略。
- 小pilot `p2_softprefix_pilot1_retry1`（L=4，8,192参数，32训练例/23验证例/1epoch/32步，23.5s）：验证NLL 3.2784→3.1055（**−5.27%**），相对随机初始化3.2884降5.56%，16例中12例top-1改变，KL均值0.602。方向与main一致。

## 2. 这证明了什么、没证明什么

**证明了：**
1. 在真实官方Qwen3.5-2B解码器上，**固定数量连续虚拟token可以作为前缀注入并接受梯度**，只训练16,384个参数就能显著改变模型对真实assistant回复的下一token概率分布；底座权重零改动。
2. 前缀不是随机噪声：随机prefix使NLL恶化，训练后显著优于无前缀并泛化到8段未见验证对话；输出概率KL/top-1变化直接证明因果影响decoder。
3. 8GB显存可行：仅prefix float32 16,384参数+冻结base，单样本序列约P+T+L~100–170token，总显存占用约6.8GB；纯PyTorch fallback无Triton也能跑。
4. 支撑“L2/L3状态→soft-prefix→高概率token进入解码器→语言”的通路；下一步是把这里的固定可训prefix，换成由P1 GRU弦状态 `h_t` 经低秩投影器实时生成的prefix，端到端一起训练/部分冻结。

**还没证明/不能夸大：**
- 这是**静态prefix**，所有验证例子共用同一个学习到的8向量，不是逐轮随对话/情绪状态变化；所以只能证明“注入通道/可训练性”，还没有实现“从弦状态生成语气”。
- 验证集只有8段对话/45个回复/1,223 tokens，训练32段/187回复；NLL改善可能部分来自学到咨询语料通用风格、句长/结尾偏好，不代表拟人度/共情/情绪质量提升；需用held-out话题、人工盲评、生成样本KL/多样性等对比。
- 输入格式是简单“用户：/助手：”而非完整chat template/多轮上下文；模型可能分布偏移，NLL绝对值不具可比性，只作同条件消融。
- 没有对比学习率/wd/L/seed多组；没有和文本风格卡对照；未评估真实生成文本是否更自然；未做安全/产品评估（试验阶段）。
- 仍然是官方Qwen3.5-2B权重，不是本地Uncensored Q6_K GGUF；两者分布不同，prefix/适配器不能直接迁移，正式部署需匹配权重或重新训练。

## 3. 复现命令

```powershell
# GPU venv: D:\SurgeMind\.venv\Scripts\python.exe (torch2.14.1+cu130, transformers5.27.1)
& '.\.venv\Scripts\python.exe' -u 'experiments\exp1_third_layer_blackbox\src\soft_prefix_smoke.py' `
  --run-name p2_softprefix_l8_e2_main --prefix-len 8 --epochs 2 --lr 0.02 `
  --max-train-dial 32 --max-val-dial 8 --max-val-examples 64 --max-prompt-tok 96 --max-target-tok 64
```

失败记录保留：`runs/p2_softprefix_pilot1`（labels长度bug，已修：训练输入必须拼上目标token才是标准因果LM）；`runs/p2_softprefix_pilot1_retry1`为修复后pilot；`p1`首个cuDNN eval-mode错误同样保留。所有初始/训练/指标原始数据在`runs/p2_softprefix_*`。
