# exp4 真实 token 接入准备（2026-12-18）

目的：把 exp3 的 24/32 个符号 token 场，往“真实 Qwen 词表 + 真实语义/共现关联”推进。**现在已落数据/图、真实 token 软闸门场原型、以及 GPU 上 Qwen 零训练读出 demo；结果仍探索，详见 [REPORT.md](REPORT.md)。**

## 先看结果

- [REPORT.md](REPORT.md)：真实 token 场、软概率闸门（按用户 12-18 晚指示）、Qwen 读出/生成实测、性能、限制。
- [results/real_tokens_demo.json](results/real_tokens_demo.json)：prompt 激活 top tokens、软 `p_speak`、软回忆/遗忘曲线。
- [results/readout_demo_4.json](results/readout_demo_4.json)：最新软闸门场下的 no-prefix / field top soft-prefix / shuffled / text-hint 四条件生成输出；GPU 实测（3 为旧硬闸门场；1/2 有切片 bug，均留作记录）。
- 一句话：提示「我最近总是很焦虑…」能激活「我们可以/一起/无法/心理/帮助/寻求」等真实 token；Qwen 用 chat template + 零训练 top-8 embedding 前缀能生成通顺回复（21–28 tok/s，VRAM 4.58GB used，加载 ~5s），但**没有证明场读出优于打乱/无前缀**；idle 软 `p_speak` 已能压低（mean .01–.29），但 seeded 冥想强弱不均；软回忆曲线非单调，Ebbinghaus 未达成。

## 已做

`tools/prepare_real_tokens.py`（`.venv`，CPU 读 safetensors 行；未训练、未改动 Qwen）：

- 从 SoulChat 前 **4,000 段 / 47,044 条消息 / 1,204,937 tokens**（研究用途，遵守上游非商用限制）里取高频 CJK token；
- 选 **128 个真实 token**（Qwen3.5-2B tokenizer 的 BPE 子词/词，如「你的/我/和/你/你可以/自己/一些/但是/尝试/感受/情绪/理解/谢谢/试着/需要…」），排除标点/特殊/非中文；
- 共现：同一条消息内窗口 ±4，权重 1/距离；每 token 取 top-5 邻居后对称化，得到 **474 条无向加权关联边**，权重用共现次数/频次归一化并按行最大值缩放（0–1）；
- 取官方 Qwen `model.language_model.embed_tokens.weight` 对应 128 行（float16 [128,2048]）；同时存归一化余弦相似度矩阵。
- 输出：
  - `data/real_tokens_v0.npz`：`token_ids, strings, counts, embeddings, cooc, assoc, embedding_similarity`
  - `data/real_tokens_v0.json`：meta + 边表
  - `data/READ_ME_REAL_TOKENS.md`：简短数据卡

### 真实 token 场（`src/field_real.py`）

- 128 token、加权共现 C（474 边）、Qwen 2048d embedding 余弦相似度；注意力 logits = `log g_soft(C) + β_C·C + β_sem·S + β_a·u`（不再硬 mask C>0）；慢向量 L3、快→慢写入、bond 换手沿用 exp3，权重交换保持行和；
- **软概率闸门**（用户 12-18 晚要求）：开口 `p_speak=floor+(ceil-floor)σ((a−1.10)/0.02)`；回忆 `p_recall`（θ=.85,w=.04）；接近 `p_close`（无硬距离截断）；关联软门（无硬 C>0 mask）；冥想连续软重合（试过两级伯努利 overlap → idle 过活跃，已回退）；换手仍是 Bernoulli；
- 数据驱动耐久度：`dur_mult=clip(exp(−1.5·z(log degree, log count)), .02, 50)`，在安静低幅态生效；**不拿 Ebbinghaus 拟合**。

### Qwen 读出 demo（`tools/readout_qwen_demo.py`，GPU）

- 官方 Qwen3.5-2B chat template（不是裸续写）；top-8 真实 token embedding 作为 soft prefix（零训练）；对比 none / shuffled top-8 / top-8 作 system text hint；greedy，max_new_tokens=40；
- 实测：模型加载 5.1s；VRAM used 4.58GB（含其他程序约1.5GB）；生成 21–28 tok/s；40 token 约 1.4–1.9s；
- 四个条件都通顺；**场 top soft-prefix 相对打乱/no-prefix 没有稳定可判读优势**，文本提示会出现“加戏”（回复写入 prompt 没有的“他刚才那样吼你”）；当前零训练读出只算 baseline，不是已成功的“读出编译”。
- 注意：`readout_demo_1/2` 有 `inputs_embeds` 返回仅新 token 却按 prompt 长度切片的 bug（输出被截断）；`readout_demo_3` 已修（旧硬闸门场）；`readout_demo_4` 是当前软闸门场结果；早期文件留作调试记录。

## 为什么先做这个

- 之前 v1/v2 的 token 是 24–32 个手设槽位 + 手设 5 条边/簇；用户原意是**真实 token/语义方向**。这一步把节点、语义 embedding、关联图都换成真实数据。
- 真实共现图天然**度分布/边权异质**（474 边、128 节点），可能比均匀 4-token 簇更容易长出“强关联不容易换、弱关联快速散”的混合遗忘曲线（待检）。

## 还没做 / 下一步

1. **词表/图质量**：top-128 频率偏功能词（“我/和/但是/你的”），很多实词（后悔/吵架/开口）不在表里 → prompt 驱动弱；扩词表到内容词混合或 512–2048，并同步扩语料/共现/embedding。
2. **软闸门稳定性**：两级集中后真实图 hub 正反馈仍强；idle 可压低但 seeded 冥想强弱不均；继续试软混合/侧抑制/归一化（效果不好就换数学形式）。
3. **真实数据驱动的遗忘**：当前软回忆 4 seeds 非单调（.43,.61,.29,.36,.39,.38,.64），不能称 Ebbinghaus；需更多 seeds、更稳协议、以及真实关联强度/寿命分布。
4. **读出接口**：零训练 embedding 前缀只算 baseline；下一步可训练小读出头/连续加权 prefix，并做盲评；文本提示基线慎用（会加戏）。
5. 真实多轮单弦持久运行时、在线慢可塑性；共现≠人脑关联；SoulChat 偏咨询/共情词汇；不能直接推成通用记忆机制。

## 数据卡

- 来源：`experiments/exp1_third_layer_blackbox/data/raw/soulchat/SoulChatCorpus-sft-multi-Turn.json`（ModelScope `YIRONGCHEN/SoulChatCorpus`，元数据 Apache-2.0，README 限非商业研究）。
- 生成命令：
  ```powershell
  $env:PYTHONUTF8='1'
  D:\SurgeMind\.venv\Scripts\python.exe D:\SurgeMind\experiments\exp4_real_tokens\tools\prepare_real_tokens.py --max-dialogues 4000 --vocab-size 128 --top-k 5
  ```
- 未改动原始语料；未改动模型权重；只读 embedding 行。
