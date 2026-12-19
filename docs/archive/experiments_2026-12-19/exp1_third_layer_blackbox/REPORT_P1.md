# P1 阶段报告：官方 Qwen3.5-2B 冻结隐状态上的黑盒弦控制器（GPU）

- 日期：2026-12-17。状态：P1 离线特征级结果完成；**尚未接解码器改变输出语气**（下一步 soft-prefix smoke）。
- 数据/显卡：官方 `Qwen/Qwen3.5-2B` HF权重（D:\models\qwen3.5-2b-official，4.26GB，来自ModelScope镜像；不是本地uncensored GGUF）；RTX4060 Laptop 8GB，`.venv` torch2.14.1+cu130、transformers5.27.1；`use_kernels=False`纯PyTorch reference（无Triton/fla，causal_conv1d/GDN线性注意力fallback，慢但正确）。
- 抽取：`tools/extract_qwen_hidden.py`；当前消息单独tokenize（max_length192，truncated fraction仅0.278%，平均33.3token、p90=63）；取 `model.model`（去掉lm_head）最后层最后有效token隐状态，float16 [M,2048]；不带历史，历史由控制器GRU承担。pilot1,343条通过；main5120：从processed对话每类均匀取 train4096/val512/test512=**5,120段、60,393条消息**（train48,245/val6,089/test6,059），全程GPU~710.8s（86.4msg/s），输出 `data/processed/soulchat_qwen_hidden_main5120.npz` 236.7MiB；隐状态范数均值156.4、min141.3/max162.9，无NaN/Inf。`data/processed/qwen_hidden/main5120/meta.json`记录来源与对齐。

## 1. 正式 P1 GRU 结果（3 seeds × 30 epochs）

模型 `GatedThoughtController`：输入2048维L2归一化Qwen隐状态→Linear到hidden256 + role embedding→标准nn.GRU(hidden256,1层)→可学逐维高斯噪声`softplus(noise_raw)`→L3 rank-8低秩读出残差→输出头预测下一条消息的Qwen隐状态余弦、长度桶、问号、语气标记、继续/结束。参数量 **1,453,323**。学习率全部非零：L2输入/读出/噪声1e-3、循环主体3e-4、L3低秩1e-5；AdamW wd0.01；batch32；30 epochs（每epoch128步，共3840步）；cosine退火到0.2×。每次运行GPU约120s级别。

**测试集（512段、6,059条消息），均值±样本标准差（3 seeds）：**

| 指标 | P1 GRU hidden256（跨轮弦） | 参数匹配MLP hidden320（无跨轮状态） |
|---|---:|---:|
| 可训练参数 | 1,453,323 | 1,419,979（仅差2.3%） |
| 总损失↓ | **0.6064 ± 0.0007** | 0.7222（单seed，低于GRU约16.0%） |
| 下一条Qwen隐状态余弦↑ | **0.92382 ± 0.00006** | 0.91698 |
| 长度桶准确率↑ | **0.7155 ± 0.0007** | 0.6548 |
| 问号准确率 | **0.8804 ± 0.0009** | 0.8736 |
| 语气标记桶准确率 | **0.8335 ± 0.0010** | 0.8246 |
| 继续/结束准确率↑ | **0.9697 ± 0.0004** | 0.9623 |

各seed测试loss：s0 `0.6056`、s1/s2见`results/p1_summary.json`；方差极小，方向稳定。

**重置弦状态消融**（同GRU每轮把隐状态清零，只看当前消息，对next_mask位置评估；continue目标在重置版构造不完整不用于对比）：总损失 **0.9223**（vs全模型0.6056，恶化约+52%）、隐状态余弦0.90175（vs0.92388）、长度准确率0.5692（vs0.7161）。说明在真实Qwen隐状态上，保留跨轮弦状态带来的信息增益更强，不只是更多参数。

**训练曲线（s0）**：epoch1 val loss0.7573→epoch4 0.6516→epoch8 0.6340→epoch12 0.6202→epoch16 0.6118→epoch20 0.6162→epoch24 0.6125→epoch28 0.6112→epoch30 0.6119。后期进入平台，train_mean0.5931 vs val0.6119（gap≈0.019，轻微但未明显过拟合）。P1早期pilot`p1_pilot1b`只2epoch/80训练段，余弦0.27→0.70，仅管线验证不算结论。

**L3慢适配器仍近乎无效**：训练后A/B范数非零（约0.89与0.03），但把A/B置零后测试loss/余弦与全模型完全相同到4位小数。当前“仅读出层低秩残差+lr1e-5”的第三层慢层尚未产生可测功能；后续把L3学习率提到仍低于核心层的`1e-4`试了`p1_gru_h256_qwenhidden_e30_slow1e4_s0`：B范数增至0.354，零适配器test loss为0.6058214、全模型0.6055489（仅差0.00027/0.045%），但零适配器长度准确率反而0.7195 vs全模型0.7162；测试余弦0.923874 vs0.923840几乎相同。结论仍是增益极小且不稳健，不能宣称第三层慢变量已成功；需要把慢层放到更有效的路径（输入门控/噪声方差/循环偏置或独立慢状态）并扩大数据/训练。该对照run与评估`results/eval_p1_gru_h256_e30_slow1e4_s0.json`已保留。

**其他局限**：输入是每条消息单独编码的last-token隐状态，不含完整上下文/对话历史；Qwen是官方版而非本地Uncensored GGUF，HF适配器不能直接共享；CPU模型目标只预测可观察统计与隐状态，不等同于生成质量；MLP baseline只训了1个seed（后续可补2个）。

## 2. 与P0的对比（说明升级了什么）

| | P0哈希特征（192d） | P1 Qwen隐状态（2048d） |
|---|---:|---:|
| 数据规模 | 25,831 train dialogues/304,538 msgs；380k total msgs | 4,096 train dialogues/48,245 train msgs；60,393 total msgs |
| GRU参数 | 501,195 | 1,453,323 |
| 测试总损失 | 0.6754±0.0018（3 seeds） | 0.6064±0.0007（3 seeds） |
| 余弦 | 0.88796 | 0.92382 |
| 长度准确率 | 0.7121 | 0.7155 |
| 相对匹配MLP损失优势 | 0.7754 vs 0.6754（-12.9%） | 0.7222 vs0.6056（-16.0%） |
| 重置状态后损失 | 0.909（+34.5%相对） | 0.9223（+52.3%相对） |

P1隐状态目标更有结构，余弦显著更高、相对无状态基线优势更大；但数据条数少于P0（特征维度更大/计算更贵，先做pilot）；扩参数到hidden384/512前必须同步扩数据集（目前仅5120段，计划扩全部32k段+其他来源语料）。

## 3. 当前在线闭环结论未变

P0`online_adapt_p0.py`的小试验（5配置）只证明“能实时梯度更新”，并未稳定改善未来留出/旧域；P1尚未做在线更新，下一步会带外部反馈纠正、回放与慢层重设计，不把P0负结果藏起来。

## 4. 文件与复现

- 训练：`src/train_p0.py --data ...\soulchat_qwen_hidden_main5120.npz --feature-key hidden_feats --model gru --hidden 256 --rank 8 --seed 0 --epochs 30 --batch-size 32 --eval-every 1000 --max-val-dialogues 512 --run-name p1_gru_h256_qwenhidden_e30_s0`（用 `.venv` GPU python）。需先`model.train()`在每次eval后重新设置以支持cuDNN GRU backward（已修，首个失败run `p1_gru_h256_qwenhidden_e8_s0`保留）。
- 评估：`src/eval_p0.py --device cuda --run-dir ... --data ...hidden_main5120.npz --out results/eval_p1_gru_h256_e30_s0.json`；结果：全模型0.6056/0.92388/0.7161，重置0.9223/0.90175/0.5692，零适配器0.6056/0.92388/0.7161。
- 汇总：`results/p1_summary.json`；原始运行 `runs/p1_gru_h256_qwenhidden_e30_s0/s1/s2`、`runs/p1_gru_h256_qwenhidden_e8_s0_retry1`、`p1_mlp_h320_qwenhidden_e8_s0`；失败run（cuDNN mode、ijson missing等）均保留。
