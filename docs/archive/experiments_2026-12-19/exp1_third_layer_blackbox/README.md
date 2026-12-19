# 实验 1：第三层黑盒统计/神经控制器（SurgeMind 第三层·第二层弦）推进日志

本目录把用户口述的“像人一样思考”落到可训练、可证伪的工程实验：**第二层=持续更新的弦状态（GRU/标准神经模块）；第三层=更慢的读出/低秩适配；第一层消息只是瞬时激发，高概率方向进入解码器产出语言**。不写显式情绪/求生/性欲槽位；全部参数可学习，仅学习率分组不同；安全锚不混入本轮本地研究，算力预算单独写在 `runtime/compute_budget.json`（静默<1B活跃参数，说话总参数≤3B）。

## 目录

```text
experiments/exp1_third_layer_blackbox/
├─ README.md / DATA_CARDS.md / SCALING_PLAN.md / REPORT_P0.md
├─ data/
│  ├─ raw/        语料原件（见DATA_CARDS）
│  ├─ processed/  soulchat_turns.npz（P0哈希特征数据）；qwen_hidden/...（P1 Qwen隐状态）
│  ├─ cards/      数据集README/元数据存档
│  └─ stats/      语料统计json与日志
├─ tools/
│  ├─ profile_corpora.py / prepare_turn_data.py
│  ├─ inspect_pretrain.py / profile_pretrain.py
│  ├─ extract_qwen_hidden.py
│  └─ test_qwen_hidden.py
├─ src/
│  ├─ model_p0.py      GatedThoughtController(GRU) / CurrentOnlyMLP / Heads
│  ├─ train_p0.py      离线训练（支持--feature-key hidden_feats 做P1）
│  ├─ eval_p0.py       测试、重置状态、慢适配器消融、分主题
│  ├─ online_adapt_p0.py 主题留出后的在线闭环小试验
├─ runs/           每个run独立目录：config,status,train.jsonl,val_history,epochs,checkpoints,metrics,error；不覆盖
└─ results/        汇总json、评估json、日志、GPU/Qwen smoke日志
```

## 已完成 P0（详见 REPORT_P0.md）

- 数据：SoulChat确定性每8取1，共32,290段/380,859 msgs；train25,831/val3,229/test3,230。
- P0 GRU hidden256 共 **501,195参数**：输入/读出/噪声组lr1e-3、循环主体lr3e-4、L3 rank-8低秩读出lr1e-5，全非零；5 epochs×3 seeds，测试总损失0.6754±0.0018，优于参数匹配MLP512的0.7754±0.0011与MLP256的0.7793；长度桶准确率0.712 vs0.650；重置弦状态后总损失0.909、余弦0.877→差于保留状态；L3 rank-8慢适配器当前贡献≈0（负面，待改进）。
- 在线闭环（婚恋主题全部留出作新数据）：流内loss会降，但未来留出和旧域验证在5组小试验里没有改善、反而略退化；数据完整保留，结论写“未验证成功”。

## 进行中 P1

- 已确认GPU可用：`.venv` Python3.12 + torch2.14.1+cu130 (CUDA True, RTX4060 Laptop8GB) + transformers5.27.1；`use_kernels=False` 走纯PyTorch reference前向，Qwen3.5-2B官方权重（4.26GB，D:\models\qwen3.5-2b-official）加载约5秒，VRAM峰值~5.2GB，输出25个hidden_states、最后层[批量,长度,2048]。
- `extract_qwen_hidden.py` 已在GPU抽pilot1,343条消息；并在抽 `main5120`：stratified train4096/val512/test512对话 = **60,393条消息**，抽完文件 `data/processed/soulchat_qwen_hidden_main5120.npz`（`hidden_feats`float16 [60393,2048] + labels/offsets/split）。特征为当前消息经过官方Qwen时的最后层最后token隐状态（非对话整段，历史状态由第二层GRU承担）。
- 下一步：GPU训练P1控制器（输入2048隐状态L2归一化；GRU hidden256/384，头预测下一条消息的Qwen隐状态余弦+长度/问号/风格/继续统计），并对照MLP/哈希特征；若hidden增益不敌/过拟合，扩语料和正则；之后再接真正decoder soft-prefix训练和更稳健在线闭环。

## 关键口径

- 全黑盒统计：不建“开心/性欲/求生”显式变量；只从真实对话下一轮行为分布/隐状态里学。是否出现类情绪/动机方向只能事后探针解释。
- 数据与参数同步扩：见 SCALING_PLAN.md。当前GPU/官方权重用于训练特征提取/验证；本地无限制Q6_K GGUF仅作“嘴”推理，两者分布不同，不直接共享适配器。
- 失败/重试全部保留：例如 `p0_gru_h256_holdout_marriage_e5_s0` 因默认cp1252写含中文config报错失败（代码保留），其后 `_retry1` 用PYTHONUTF8=1完成；`qwen_hidden/pilot1`, `p1...` 早期失败同样保留。
