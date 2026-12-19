# exp8 读出头试点（Readout Pilot）

> 目录：`D:\SurgeMind\experiments\exp8_readout_pilot\`（本次仅新建/写入本目录；产品、exp1–exp7、exp9 及旧数据只读）
> 结论先行：**两臂对照都做了；两臂都不支持“场状态能有用且因果地控制回复”。** A 臂（产品默认 20 drive+20 settle）场状态几乎坍缩成一个常量，读出头相对 static 只多出极小但可检出的状态相关增益（NLL −0.0018，约 −0.06%，KL≈0.008），训练出来的“大收益”（NLL 2.88 vs 3.73）几乎全部来自一个与场无关的静态软前缀；B 臂（drive 结束即读出，settle=0）的读出基本是输入回显而不是联想/理解，且 **head_true − head_shuffled = −0.00013（CI 跨 0）、KL 0.0014、top-1 0/32，没有状态相关增益**，只有 top-8 回显身份带来 +0.00059 的极小效应。详见 [REPORT.md](REPORT.md)。

## 1. 这是什么实验

问题：**离线训练的小读出头能否让场状态对冻结 Qwen3.5-2B 的回复产生可测影响，并优于零训练 top-k baseline / 打乱场对照？**

- 底座：官方 Qwen3.5-2B（`D:\models\qwen3.5-2b-official`，仅加载文本解码器 1.88B；按官方完整 checkpoint 2,274,069,824 计入预算），**所有权重冻结**，只反传读出头；运行时 `torch.no_grad()`、无 optimizer/backward。
- 场：产品 `RealFieldBackend` / `field_real`（128 token、474→948 非零边、Qwen 真实 token 与 embedding、exp4 共现图），**产品默认动力学**，每条用户消息喂给一个**全新场**（seed=0），20 drive tick（strength 3.0、max_matched=8、meditation=True）。
  - **A 臂**：`settle_ticks=20`（产品默认，共 40 tick）。读出发生在 40 tick 后。
  - **B 臂**：`settle_ticks=0`（实验性；仅 20 drive tick 后立刻读出）。
- 读出接口：沿用产品 `surge_chat/readout.py` 的 `ReadoutHead`（768→32→32→8×2048，566,336 参数）与 checkpoint 契约；`fc3.bias` 冻结为训练好的 static delta，`fc1/fc2/fc3.weight` 训练场条件残差。
- 数据：SoulChat 原始语料，自建对话级划分；train 8,000 / val 800 / test 1,000 对；再按 token 长度过滤（prompt≤128、target≤80 tokens）后 train 7,449 / val 740 / test 929；训练取 train 前 4,000 对。**与 exp7 场景文本 0 重叠；未使用 exp9 数据。**
- 只产出试点结论与可加载 checkpoint；未修改产品、未训练 Qwen、未做 LoRA。

## 2. 先说结论（证据见 REPORT）

1. **A 臂的场状态基本是常量**：8,000 条训练消息里 7,985 条 top-1 都是「我们可以」；128 维快层 `a` 向量两两余弦均值 **0.998**；top-8 集合 Jaccard 均值 0.60；读出头输出 delta 的范数在不同消息间只在 27.92–28.21 间变化（约 1%）。线性探针显示场特征只与消息长度相关（用户字数 R²≈0.37），对 topic 几乎是多数类水平（20.0% vs 多数类 19.9%），几乎不携带回复语义/情绪信息。
2. **A 臂的“读出收益”主要是静态风格适配**：held-out test（929 例，39,751 target tokens）NLL/token：
   - no prefix **3.8085**；零训练 top-8 **3.7322**；shuffled top-8 3.7368；
   - **static delta（16,384 参数）2.8843**；**head_true 2.8689**；head_shuffled 2.8707；field_shuffled_full 2.8706；同范数随机 delta 3.7598。
   - head_true − static = **−0.0154**（95% CI [−0.0176, −0.0132]）；但 head_shuffled − static 也有 **−0.0136**，即 head 对 static 的增益约 **88% 来自与场无关的残差均值**；**head_true − head_shuffled 只有 −0.00182（−0.06%，CI [−0.00260, −0.00103]，win 53.9%）**，next-token KL 均值 0.0079 nats、top-1 改变 3/32。**统计上可检出但幅度极小，不能当作有用的场控制。**
3. **生成层面**：greedy 下 `static`/head 系列回复明显变短、变平实、20/20 以句末标点收尾；`none`/`topk` 在 12–14/20 条上撞到 80-token 上限被截断（样本里常带 Markdown/emoji/长段落）。**这是学习前缀带来的风格/长度适配，主要来自 static，不是场。** head_true vs head_shuffled 的 greedy 文本 6/20 完全相同、14/20 有措辞差异（平均归一化编辑距离 0.186）；没有稳定质量优势（ref bigram Jaccard +0.008，empathy hits −0.05，长度 −0.0 tokens）。自动指标不是盲评。
4. **B 臂**（settle=0）：场 top-8 命中消息 token 7.63/8、a 余弦 0.961、top-8 Jaccard 0.094 —— 但这是**输入回显/强调**（命中词被 drive 抬高后立刻读出），不是联想扩散；settle≥1–2 后命中词就基本掉出 top-8，且 128 词表以功能词/泛化词为主。B 臂 held-out NLL：none 3.8083、topk（回显）3.7631、static 2.8755、**head_true 2.8613、head_shuffled 2.8615**、field_shuffled_full 2.8619。`head_true − static = −0.0142` 但 `head_shuffled − static = −0.0141`、**`head_true − head_shuffled = −0.00013`（CI [−0.00058,+0.00031]，win 50.6%，KL 0.0014，top-1 0/32）**；残差方向余弦 0.9979、delta 范数 std 0.07% → 即使有回显，头也学成近常量。回显 top-8 相对 none 仅 −0.045（−1.19%）；`topk_shuffled ≈ topk`（顺序无关）；整读出换样本 +0.00059（来自回显 token 身份）。B 臂 greedy 生成 20 条：head_true 与 head_shuffled 11/20 完全相同、9/20 小幅改写；none/topk 12/20 撞 80-token 上限，static/head 0/20 截断。详见 [REPORT.md](REPORT.md) §4.2。
5. **对产品的建议（试点级）**：不要把 A 臂 checkpoint 当作“场读出头有效”上线；若继续，优先改**读出时机**（drive 结束/短 settle）并换更大词表/更强内容词覆盖，同时用 `static` 对照与 shuffled-state 对照作为硬门槛；扩数据用 exp9 train/val（本 pilot checkpoint 不要直接拿到 exp9 test 报数，随机划分可能重叠）。

## 3. 数据与划分

| 项目 | 数值 |
|---|---:|
| SoulChat 原始对话（扫描） | 258,353 段 |
| 过滤后可用 (user→assistant) 对（扫描） | 1,488,170 |
| 采样子集 | train 8,000 / val 800 / test 1,000 对 |
| 对话级划分 | `sha1(对话内容)` 分桶：<8% test，<16% val，其余 train；无同对话跨 split；`conv_id` 交集 0 |
| 泄漏防护 | 全局精确 pair 去重、对话去重；val/test 用户文本与 train 用户文本不重叠；**exp7 全部 120 场景用户文本 0 重叠**（显式排除集合） |
| 过滤 | topic≠性心理；user 4–300 字、assistant 8–400 字；危机/URL/手机号正则过滤；不用于安全/危机训练 |
| 语气/主题 | 婚恋、情绪、人际、家庭、治疗、成长、行为、自我、社会、职场、心理学知识等 12 类，按原语料比例 |
| token 过滤 | prompt≤128、target≤80 → train 7,449 / val 740 / test 929 |
| 训练实际使用 | train 前 **4,000** 对（固定打乱顺序的前缀；376,438 tokens = 207,229 prompt + 169,209 target） |
| test（仅最终评估） | 929 对；48,254 prompt + 39,751 target tokens |

- 数据卡与统计：`data/split_stats.json`、`results/data_accounting.json`。
- **未用 exp9 数据**；exp9（SoulChat train 14,000 段/83,523 对；val 1,642 对；test 1,592 对）是下一步扩数据首选，但本 pilot 的随机划分可能与其 test 有对话重叠，**不可把本 checkpoint 直接报 exp9 test**。
- 字段：`user`、`assistant`、`topic`、`conv_id`、`asst_idx`、`pair_id`（`tr_/va_/te_`）。原始文件未改。

## 4. 场特征与读出结构

- 场：`RealFieldBackend("field_real", ...)` + `field_real` v0 128 token；产品默认 `dynamics`（从 `product/surge_chat_v0/config/default.json` 读取）。每条消息**新建场**，seed=0，`ingest(pieces=Qwen tokenizer 解码的 token 串, top_k=8, drive_ticks=20, settle_ticks=20|0, drive_strength=3.0, max_matched=8, meditation=True, raw_text=user)`。
- 输入特征：`backend.feature_vector()` = `[a(128), s(128), a·cosφ(128), a·sinφ(128), s·cosψ(128), s·sinψ(128)]`，共 **768 维**；prefix token 为场当前 `a` 的 top-8 真实 Qwen token ids/embeddings（产品语义）。**没有用原始用户文本 embedding 等场内不可得特征。**
- 离线训练目标：冻结 Qwen 上，对 assistant 回复 + `<|im_end|>\n` 的 token 做因果 LM 交叉熵（只算回复 token，token 加权），梯度穿解码器回到读出头/static delta；base 所有参数 `requires_grad=False`。
- 读出头：产品 `ReadoutHead(n_tokens=128, k=8, hidden_size=2048, head_hidden=32)`：
  - `fc1 768→32`（24,608）、`fc2 32→32`（1,056）、`fc3 32→16,384`（540,672）；合计 **566,336 参数（0.566M）**。
  - `fc3.bias`（16,384）初始化为 static delta 并在 head 阶段**冻结**；训练的参数为 `fc1/fc2/fc3.weight` 共 **549,952**。
  - static delta 单独训练：8×2048 = **16,384 参数**；作为“只学全局/静态前缀”的对照。
- 训练超参：4,000 对，1 epoch = 1,152 步（动态 batch ≤4，按长度分桶、总 token 预算 400）；static：AdamW lr 0.01、wd 0；head：AdamW lr 5e-4、wd 0.01、残差 `fc3.weight` 初始化 std 1e-3；`fc3.bias` 冻结。每 200 步在 val 前 200 例上评估，**按 val NLL 选 best checkpoint**；test 从未用于选择/调参。
- 数据-参数比：4,000 pairs / 566,336 head params = **0.0071 pairs/param**（低于 exp9 DATA_CARD 建议的 ≥0.025；本 pilot 是有意的小数据小网络 + 时间盒，报告如实标注，不宣称数据充分）。static：4,000/16,384 = 0.244。
- 预算：2,274,069,824（官方 Qwen 完整 checkpoint）+ 566,336 = **2,274,636,160 / 3,000,000,000**，余量 725,363,840；场 0 可训练参数。

## 5. 评估条件（同一冻结 Qwen、同一 prompt/target、同一 test 929 例）

| 条件 | 前缀 | 说明 |
|---|---|---|
| `none` | 无 | 控制 |
| `topk` | 场 top-8 Qwen embedding | 零训练 baseline（产品模式） |
| `topk_shuffled` | top-8 同集合乱序 | 产品 control |
| `static` | top-8 + 学习到的全局 delta（16,384 参数） | “只学静态前缀”对照 |
| `head_true` | top-8 + ReadoutHead(真场状态) | 学习头（static bias 冻结 + 场残差） |
| `head_shuffled` | top-8(当前) + ReadoutHead(**另一条样本**的场状态) | 打乱场对照 |
| `random_delta` | top-8 + 同范数高斯扰动 | “任意扰动”对照 |
| `field_shuffled_full` | **另一条样本**的 top-8 ids + 同一条样本的 head delta | 整个读出替换成错误场 |

- NLL：token 加权平均 `/token`、PPL；每例 NLL 存 `per_example.npz`；配对 bootstrap（2,000 次重采样样本）给差值 95% CI 与胜率。
- 分布敏感性：test 前 32 例，在 prompt 末尾比较 next-token 分布：KL(mean/median) 与 top-1 改变数（`head_true vs head_shuffled`、`vs static`、`vs topk` 等）。
- 生成：20 条 test prompts（按 topic 分层，每 topic≤2 条，seed 固定）；A 臂 greedy + sampled（T=0.7、top_p=0.9、rep 1.05，同 prompt 固定 seed），B 臂只跑 greedy（时间盒/GPU 交接）；`max_new_tokens=80`；条件 `none/topk/static/head_true/head_shuffled`（同 prompt 的 4 个前缀条件合成 batch=4；none 单独生成）。自动指标：长度/token 数、distinct-2、4-gram 重复率、与 reference/user 的 char-bigram Jaccard、共情词命中、问号数、AI 否认词、是否撞 80-token 上限；**不是盲评**。全部文本在 `results/gen_*/samples.md` 与 `generations_*.jsonl`。
- 运行时自检：所有 eval/generate 调用内部 `torch.is_grad_enabled()==False` 计数；Qwen 全参数 SHA-256 前后哈希；head 参数哈希前后；base 参数 `requires_grad=False`。
- 产品接口自检：`Readout` 直接加载 `checkpoints/exp8_head_a.pt` 并对真实场状态产出 plan（与 harness delta 最大绝对差 5.96e-8，top ids 一致）；产品 CLI `--mock --readout head --readout-head ...`（config 把 state/logs 重定向到 exp8）成功运行 1 轮、head_used=True、delta_norm=27.944、预算把 566,336 计入、guard 0、参数哈希一致。

## 6. 复现命令（PowerShell，工作目录 `D:\SurgeMind\experiments\exp8_readout_pilot`；Python 用 `D:\SurgeMind\.venv\Scripts\python.exe`）

```powershell
$py = 'D:\SurgeMind\.venv\Scripts\python.exe'
# 1) 数据（只读 SoulChat；写 data/pairs_*.jsonl、tok_*.jsonl）
& $py -X utf8 src\prepare_data.py
& $py -X utf8 src\tokenize_data.py
# 2) 场特征（CPU，4 workers；A 臂默认 20+20，B 臂加 --tag _settle0 --settle-ticks 0）
& $py -X utf8 src\extract_field.py --splits train,val,test --workers 4
& $py -X utf8 src\extract_field.py --splits train,val,test --workers 4 --tag _settle0 --drive-ticks 20 --settle-ticks 0
# 3) A 臂：static -> head（各约 6–8 分钟；一次只加载一个 Qwen）
& $py -X utf8 src\train_readout.py --mode static --train-n 4000 --epochs 1 --eval-every 200 --val-n 200 --out static_a --lr 0.01
& $py -X utf8 src\train_readout.py --mode head --train-n 4000 --epochs 1 --eval-every 200 --val-n 200 --out head_a --lr 5e-4 --wd 0.01 --head-hidden 32 --residual-std 1e-3 --static-init results\train\static_a\best.pt
& $py -X utf8 src\export_product_ckpt.py --head-run results\train\head_a --out checkpoints\exp8_head_a.pt --arm a_default --note "exp8 arm A head"
# 4) A 臂评估（batch 8 是 8GB 卡上必要的；batch 16 会 OOM，失败日志见 logs/eval_a_oom_attempt.log）
& $py -X utf8 src\eval_readout.py --arm a_default --static-ckpt results\train\static_a\best.pt --head-ckpt checkpoints\exp8_head_a.pt --do-train-gap --hash-check --train-n 4000 --train-gap-n 384 --sens-n 32 --batch-max 8 --token-budget 900
& $py -X utf8 src\generate_eval.py --arm a_default --static-ckpt results\train\static_a\best.pt --head-ckpt checkpoints\exp8_head_a.pt --n-prompts 20 --max-new-tokens 80 --mode both --hash-check
# 5) B 臂（实际执行；head_b 因 GPU 交接早停于约 step 750/1152，采用 val best step 400）
& $py -X utf8 src\train_readout.py --mode static --field-tag _settle0 --train-n 4000 --epochs 1 --eval-every 200 --val-n 200 --out static_b --lr 0.01
& $py -X utf8 src\train_readout.py --mode head --field-tag _settle0 --train-n 4000 --epochs 1 --eval-every 200 --val-n 200 --out head_b --lr 5e-4 --wd 0.01 --head-hidden 32 --residual-std 1e-3 --static-init results\train\static_b\best.pt
& $py -X utf8 src\export_product_ckpt.py --head-run results\train\head_b --out checkpoints\exp8_head_b.pt --arm b_settle0 --field-tag _settle0 --note "exp8 arm B head (val best step 400; early-stopped)"
& $py -X utf8 src\eval_readout.py --arm b_settle0 --field-tag _settle0 --static-ckpt results\train\static_b\best.pt --head-ckpt checkpoints\exp8_head_b.pt --do-train-gap --train-n 4000 --train-gap-n 384 --sens-n 32 --batch-max 4 --token-budget 450
& $py -X utf8 src\generate_eval.py --arm b_settle0 --field-tag _settle0 --static-ckpt results\train\static_b\best.pt --head-ckpt checkpoints\exp8_head_b.pt --n-prompts 20 --max-new-tokens 80 --mode greedy
# 6) 诊断与汇总
& $py -X utf8 src\field_collapse_probe.py
& $py -X utf8 src\field_information_probe.py
& $py -X utf8 src\head_residual_probe.py --arm a_default --static-ckpt results\train\static_a\best.pt --head-ckpt checkpoints\exp8_head_a.pt
& $py -X utf8 src\head_residual_probe.py --arm b_settle0 --field-tag _settle0 --static-ckpt results\train\static_b\best.pt --head-ckpt checkpoints\exp8_head_b.pt
& $py -X utf8 src\summarize_results.py
& $py -X utf8 src\analyze_eval.py
& $py -X utf8 src\analyze_generations.py
& $py -X utf8 src\print_tables.py
```

产品 CLI mock 接口检查（不写产品；在 `D:\SurgeMind\product\surge_chat_v0` 下运行）：
```powershell
'最近总是很焦虑，晚上睡不好，不知道该怎么办。','/state','exit' | & D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m surge_chat --config D:\SurgeMind\experiments\exp8_readout_pilot\configs\cli_mock_a.json --readout head --readout-head D:\SurgeMind\experiments\exp8_readout_pilot\checkpoints\exp8_head_a.pt --mock --no-stats
```
（`configs/cli_mock_a.json` 把 `runtime.state_dir/logs_dir/measured_runtime_file` 指向 exp8；运行后 product 目录无新增/修改文件。）

## 7. 文件索引

| 路径 | 内容 |
|---|---|
| `REPORT.md` | 中文完整报告：假设、方法、数据-参数账、两臂结果表、对照、失败分析、限制、下一步 |
| `src/prepare_data.py` | SoulChat 流式解析、过滤、去重、对话级划分、exp7 排除 |
| `src/tokenize_data.py` | 官方 chat template 分词（短 system prompt；target=回复+`<|im_end|>\n`） |
| `src/extract_field.py` | 产品 `RealFieldBackend` 提取 768-d 特征 + top-8（可设 drive/settle tick） |
| `src/train_readout.py` | static / head 训练（冻结 Qwen、只反传读出参数；hidden-gather lm_head；val 选 best） |
| `src/export_product_ckpt.py` | 转产品 `ReadoutHead` checkpoint 契约 |
| `src/eval_readout.py` | 8 条件 NLL、配对 bootstrap、next-token 敏感度、train gap、哈希/无梯度自检、产品契约检查 |
| `src/generate_eval.py` | greedy + sampled 生成对比与自动指标、样例 |
| `src/field_collapse_probe.py` | settle tick 扫描：top-8 命中、a 余弦、Jaccard |
| `src/field_information_probe.py` | 线性探针：场特征→用户长度/回复长度/topic/共情词 |
| `src/head_residual_probe.py` | 读出头 delta/残差范数与方向余弦（跨样本状态依赖度） |
| `src/analyze_eval.py` / `analyze_generations.py` / `gen_diff_table.py` / `summarize_results.py` / `print_tables.py` / `accounting.py` | 后验分析 |
| `configs/cli_mock_a.json` | 产品 CLI mock 接口检查用配置（state/logs 重定向到 exp8） |
| `data/pairs_*.jsonl`、`tok_*.jsonl`、`field_*.npz`、`field_*_settle0.npz`、`split_stats.json`、`system_prompts.json` | 数据与特征 |
| `results/train/static_a|head_a|static_b|head_b/` | 训练日志 `train.jsonl`/`val.jsonl`、`best.pt`/`last.pt`、`status.json` |
| `results/eval_a_default/`、`results/eval_b_settle0/` | `summary.json`、`per_example.npz`、`table.csv`、`status.json` |
| `results/gen_a_default/`、`results/gen_b_settle0/` | `summary.json`、`generations_greedy.jsonl`（A 另有 `generations_sample.jsonl`）、`samples.md` |
| `results/final_summary.json` | 两臂关键数字汇总（机器可读，给下游/lead） |
| `results/field_collapse_probe.json`、`field_information_probe.json`、`data_accounting.json`、`eval_posthoc.json`、`generation_posthoc.json`、`head_residual_probe_{a_default,b_settle0}.json` | 诊断/账本 |
| `results/cli_mock_a/`、`logs/cli_mock_a.log` | 产品 CLI mock 接口检查的 state/logs/输出 |
| `checkpoints/exp8_head_a.pt`、`checkpoints/exp8_head_b.pt` | 产品契约 checkpoint（`state_dict` + `k=8, hidden_size=2048, n_tokens=128, head_hidden=32, trained=True`） |
| `logs/` | 原始运行日志（含失败/中断：`eval_a_oom_attempt.log`、`eval_b_oom_attempt.log`、`eval_a_first_attempt_error.txt`、`bench_gpu*.log`、`smoke_static*.log`、`train_head_b.log` 早停记录） |

## 8. 限制（务必与结论一起读）

- **A 臂场状态坍缩**：top-1 几乎恒为「我们可以」、a 余弦 0.998；读出头没有可用的逐消息条件信息。A 臂的 head_true vs head_shuffled 虽 CI 不含 0，但幅度仅 −0.0018 NLL（−0.06%）、KL 0.008、top-1 3/32；不能外推为“场状态能控制回复内容/语气”。
- **B 臂是输入回显**：settle=0 的 top-8 基本是消息里命中的 token（7.6/8），是 drive 抬高尚未衰减；settle≥1–2 即掉出。B 臂即便有效，也应解释为 echo/emphasis，而不是场理解语义/联想。
- **static 收益不是场的功劳**：static 只学 16,384 个全局参数就把 NLL 从 3.73 降到 2.88；生成上主要是长度/格式/风格变化（短、平实、句末收尾、少 Markdown/emoji）；不能说场状态带来这些。
- **数据规模小**：4,000 对、1 epoch、单 seed；pairs/param=0.0071 低于 exp9 建议的 0.025；train-val gap 用 384 例近似；未做多 seed/多规模扫描。
- **prompt 设置不是产品完整 system prompt**：训练/eval 用短中性 system prompt（`data/system_prompts.json`），以控制长度/时间；与产品长 system prompt 的迁移未验证。产品 `--mock` CLI 只验证了加载/计划/预算/守卫，**没有用真 Qwen 跑产品长 system prompt 的关键实验**（时间盒）。
- **生成不是盲评**：20 条 prompts、自动指标 + 可复核样例；`max_new_tokens=80` 导致 `none/topk` 在 12–14/20 条被截断（学习前缀 0–1/20 截断），长度比较受此影响；未做人工盲评/多维行为评分。sampled 生成受采样噪声影响（head_true vs head_shuffled 编辑距离 0.73，不能当因果效应）。
- **单 seed、单结构**：只训了一个 seed（seed=0）；未做多次重复训练/多读出头结构对照（如更小 hidden=8、纯 field-only 无 static bias、LoRA、Qwen 隐藏态目标等）。B 臂 head_b 因 GPU 交接在约 step 750/1,152 处早停（采用 val 最优 step 400），残差训练量约为 static_b 的 1/3；B 臂只跑 greedy 生成、未重跑 base hash（A 臂已完整验证）；两臂残差都退化成近常量，故“头没学到状态依赖”与“状态信息本来没用”在单 seed 下不可完全区分。
- **产品接口**：`exp8_head_a.pt` 可直接被产品 `--readout head` 加载（mock 已验证）；但 A 臂结论是负面的，不建议上线。B 臂 checkpoint 需要产品配置 `field.settle_ticks=0` 才与其训练分布一致；这不是产品默认。
- **测试集用途**：本 pilot 的 test 是自建 held-out（929 例），只用一次；未用 exp9 test。下游若要在 exp9 test 上评估，必须用 exp9 train/val 重新训练。
