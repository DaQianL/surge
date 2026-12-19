# exp13 弦即上下文 / 多时间尺度黑盒上下文弦（小试点，最终版）

> **状态：2026-12-18 完成（A/B/C 诊断、CPU 探针、D 原型训练+评估、报告全部落盘；GPU 已释放）。** 写入仅限 `experiments/exp13_context_string/`；只读复用 `product/surge_chat_v0`、`experiments/exp9_behavior_corpus`（仅 val 8 条，**未读/未用 test**）、exp7/8/11/12 与 docs；未改产品/旧实验/旧数据；未删文件。
>
> **一句话**：当前产品手写场（128 / 512 稀疏 top-8 soft-prefix）**不是上下文**（B≈C，0/32 含事实，NLL 无改善）；本试点的 **MS-Ctx 多时间尺度连续读出**（0.66M 可训练参数，6 档可学连续 τ + EMA 摘要 delta + 注意力软读出 → soft-prefix）在受控合成协议上**显著优于 B/C/D_shuf**（recall 23/32=0.719，语义约 22/32；B/C 0–1/32，D_shuf 0/32），但**明显不如 A（原文历史；语义约 30/32）**，且**不迁移到 exp9 真实对话**（OOD NLL 3.774 比 C 3.212 差）。**D 只是受控合成试点，不是“弦即上下文”已完成。**

## 核心结果（同一冻结 Qwen3.5-2B、同一 chat template、同一短中性 system prompt；greedy max_new=32）

| 条件 | 事实复述 recall（任一别名） | strict | NLL(reply) ↓ | NLL(fact-span) ↓ | exp9 val NLL(reply) ↓（n=8） |
|---|---:|---:|---:|---:|---:|
| **A** 原 2 轮历史 + 当前消息 | **28/32 = 0.875** | 26/32 = 0.812 | **1.255** | **0.316** | **2.801** |
| **B128** 无历史 + 128 场 top-8 soft-prefix | 1/32 = 0.031（假阳性；strict 0） | 0/32 | 3.507 | 5.308 | 3.254 |
| **B512** 无历史 + 512 稀疏场 top-8 soft-prefix | 0/32 | 0/32 | 3.514 | 5.458 | 3.221 |
| **C** 无历史/无场，仅当前消息 | 0/32 | 0/32 | 3.483 | 5.292 | 3.212 |
| **D** 无历史 + MS-Ctx 连续多时间尺度读出（6 soft slots） | **23/32 = 0.719**（语义约 22/32†） | 22/32 = 0.688 | 1.859 | 1.128 | 3.774 |
| **D_shuf** 同 D，但状态来自另一条样本 | 0/32 | 0/32 | 4.504 | 7.983 | 3.798 |

† D 的 23 条自动命中里，`ev_pref_05`（忌口=香菜）生成「推荐你吃香菜」，语义反向；人工按语义计约 22/32。A 的 28 条里 2 条语义正确但未出现关键词（推荐《白夜行》/复述“七点复诊”），语义约 30/32。自动 keyword 指标两边都需人工校正；全部原文见 `results/eval_all_generations.md`。

**关键对照（配对 bootstrap 95% CI，按 32 条重采样；详见 `results/eval_summary.md`）**
- A vs C：recall +0.875 [0.750, 0.969]；NLL −2.228 [−2.558, −1.909]；fact-NLL −4.976 [−6.046, −4.006]；exp9 NLL −0.411 [−0.579, −0.259]。
- C vs B128 / C vs B512：NLL(reply) −0.024 [−0.066, +0.015] / −0.032 [−0.113, +0.048]（CI 均含 0，B 不优于 C）；exp9 上 B128 反而比 C 差 +0.041 [0.019, 0.073]。
- D vs C：recall +0.719 [0.563, 0.875]；NLL −1.624 [−2.104, −1.187]；fact-NLL −4.164 [−5.324, −3.126]（exp9 反向 +0.561 [0.358, 0.803]）。
- D vs B128 / D vs B512：recall +0.688 [0.531, 0.844] / +0.719 [0.563, 0.875]；NLL −1.648 / −1.656。
- D vs D_shuf：recall +0.719 [0.563, 0.875]（23 D-only / 0 D_shuf-only / 9 都错）；NLL −2.645 [−3.181, −2.174]；fact-NLL −6.854 [−8.621, −5.378]。D_shuf 0/32 且 NLL 4.504 比 C 还差 +1.021 [0.750, 1.302]——错误状态会“自信编出别人的事实”，证明 D 的增益来自状态内容，而非前缀风格/先验。
- A vs D：A 的语义命中约 30/32 vs D 约 22/32；NLL(reply) A−D = −0.604 [−0.988, −0.233]；fact-NLL −0.812 [−1.386, −0.275]；exp9 −0.973 [−1.278, −0.677]。关键词 recall 的 A−D +0.156 [−0.031, 0.344]（CI 含 0，n=32 对 5 条差异不显著），但 D 的 2 条 D-only 命中里 1 条语义反向；按语义与 NLL，**A 的优势真实存在，D 只接住了一部分上文**。
- D 的 seen/unseen：0.792 (19/24) vs 0.500 (4/8)；**unseen 名字类 2/2 失败且被替换成 seen 名字 token**；错误包括 `周予安→安予`、`宋知微→宋知意`、`陆行舟→林文舟`、`团子→橘子`、`慢慢→窗边`、`牙科→倒计时喝奶`。D 更接近“注意力复制/模板生成”，不是通用记忆。
- B 的 field prefix 内容：32 条中 B128 平均 0.125 个 echo 当前消息 / 0.188 个来自历史；B512 0.75 / 0.875；**两条 backend 的 prefix 都不含任何一条的事实别名（0/32）**；top-8 多是咨询域通用词（“寻求/帮助/心理/好/一起/我们”；“同学/老师/没关系/了/这样/会/有时/孤独”）。**按 lead 口径，B 只是 8 个离散词向量，场的连续 a/s/φ/ψ/C 并未进 Qwen。**

## CPU 多时间尺度保留性探针（无 Qwen 权重；先验证“状态里有没有历史”）

12k train / 1.6k val，重建 `[事实轮]+age 个 filler 轮`（age=1/2/4/6 轮）；随机 128-d token embedding + 分类头预测事实；详见 `results/cpu_proxy_results.json` 与 REPORT §3。

| 状态 | 参数 | val acc | shuffled-state |
|---|---:|---:|---:|
| last-turn | 38,571 | 0.074 | 0.064 |
| 单 EMA（τ=1..32 中最好） | 38,571 | 0.072（各 τ 6.6–7.2%） | 0.061–0.066 |
| K=6 log-spaced 固定 τ | 120,491 | 0.258 | 0.034 |
| K=6 每维可学连续 τ | 121,259 | 0.416 | 0.036 |
| 小 GRU(128)（黑盒） | 137,643 | **0.901** | 0.033 |
| K=6 可学 τ + GRU(128) | 236,715 | 0.873 | 0.034 |

读法：多档/连续 τ 的 leaky 状态明显好于 last-turn/单 EMA；小 GRU 最好；但这是“状态→事实类别”探针（分类头知道事实类型、随机 embedding、合成事实），**不是 Qwen 生成**；24 条 real-eval seen 子集 OOD 掉到 4–25%。它只说明“多时间尺度状态原则上能保留 1–6 轮前事实”。

## 口径对齐（以 lead 2026-12-18 19:18 / 19:30 口径为准）

- **只有这根弦才作为上下文；上下文是实时动态的**，不是外部静止文本账本。
- 一条弦可多面/多层、**多档甚至连续变化的时间尺度**；第二条黑盒弦更慢 = L3；不限于两个速度。
- 黑盒优先、不需要可解释；可以小神经网络；**运行时不做在线反传**（离线训练局部规则/读出头/状态读出允许）；总参数 <3B；语料与参数同步涨；先小后大；诚实报告。
- **当前产品事实**：v0 喂 Qwen 的只有 ① 8k 文本历史 + 当前消息；② 场跑 40 tick 后取最终 top-k 词身份、查 Qwen 固定 embedding 的 8 个 soft-prefix 向量（幅度只用于排序；head delta 未训练；弦的连续 a/s/φ/ψ/C 不进 Qwen）；当前消息进弦只是 tokenizer pieces + 原文子串匹配到节点、推 20 tick。→ 本报告 **B = 8 个离散词向量前缀**；**D = 连续多时间尺度状态 → soft-prefix/delta**。

## 做了什么

1. **现状诊断（A/B/C）**：32 条手写合成“需要上文”多轮对话（4 类事实 × 8；每类 6 seen + 2 unseen）+ 8 条 exp9 val 真实多轮（仅 NLL）。`src/build_datasets.py`、`src/precompute_field_prefix.py`、`src/eval_qwen.py`。
2. **CPU 多时间尺度保留性探针**：`src/cpu_proxy.py`（last-turn / 单 EMA 网格 / K=6 log-spaced / 每维可学连续 τ / GRU / 多尺度+GRU / shuffled 对照）。
3. **D 原型 MS-Ctx**：`src/ms_context.py`、`src/msctx_data.py`、`src/train_ms_context.py`、`src/eval_qwen.py`。
   - 状态：历史 token 的冻结 Qwen embedding 记忆（≤192 token；**历史原文不进 Qwen**）+ 6 档可学连续 τ 的指数衰减核 + 连续 EMA 摘要 delta；读出 = 注意力软读出 + delta → 6×2048 soft-prefix（**不是 top-k ID 选取**）。
   - 参数：可训练 **659,512**；Qwen 冻结 1,881,825,088；合计 **1,882,484,600 ≈ 1.882B < 3B**（保守完整 checkpoint 2.274B + 0.66M 仍 <3B）。
   - 离线训练：16,000 合成 train / 600 val（实际 **700 step × batch 4 = 2,800 条，0.175 epoch**，GPU 预算截断）；NLL + 0.15×事实 token 注意力覆盖 aux（仅训练事实位置；**纯 NLL 消融未跑**）；单 seed；按 val fact-span NLL 选 best（step 700：val_nll 0.0379、val_fact 0.0930——val 同模板，主要说明模板内拟合）。
   - 学到的 6 档连续 τ：**[0.609, 1.239, 2.358, 4.319, 9.167, 18.919] 轮**（初值 0.5/1/2/4/8/16；最慢档≈19 轮，承担 L3 慢黑盒面的时间尺度；**不是独立 L3 模块/GRU**）。
   - 推理：仅前向；`torch.no_grad()`；状态按固定公式更新；无参数更新/无在线反传；无标签/无事实位置输入。
   - **D 的边界**：aux 用训练事实位置 → 不是纯无监督黑盒；状态是有界记忆缓存+EMA 摘要，不是定长压缩态；Qwen D 无 GRU；实验只覆盖合成事实对话；**不能外推到 exp9/真实对话**。

## 目录

| 路径 | 内容 |
|---|---|
| `REPORT.md` | **完整中文报告**（口径、协议、全部数字、对照、失败/限制、下一步；含 D 结果与“能证明/不能证明”） |
| `src/build_datasets.py` | 32 条评测集 + 16k/600 合成 train/val + 8 条 exp9 val |
| `src/precompute_field_prefix.py` | CPU 重放产品场（128 / 512 sparse）→ B 的 top-8 prefix + echo/carry 统计 |
| `src/cpu_proxy.py` | CPU 多时间尺度保留性探针（无 Qwen 权重） |
| `src/ms_context.py` | MS-Ctx 模型（6 档可学连续 τ、EMA 摘要 delta、注意力软读出） |
| `src/msctx_data.py` | 分词/记忆布局/批处理/冻结 embedding 读取 |
| `src/train_ms_context.py` | 冻结 Qwen 上离线训练读出（仅 ~0.66M 参数） |
| `src/eval_qwen.py` | A/B128/B512/C/D/D_shuf 的 NLL + greedy 生成评测 |
| `src/summarize_eval.py` | 合并 diag+d、配对 bootstrap、markdown 表 |
| `src/make_gen_report.py` | 生成 `results/eval_all_generations.md`（全部条件逐条原文） |
| `data/` | `eval_context_needs.jsonl`(32)、`eval_exp9_val.jsonl`(8)、`train_synthetic.jsonl`(16,000)、`val_synthetic.jsonl`(600)、`field_prefix_*.jsonl` + summary |
| `results/` | `eval_diag.json`、`eval_d.json`、`eval_summary.{json,md}`、`cpu_proxy_results.json`、`msctx_train_msctx_d*.json*`、`eval_all_generations.md`、`eval_summary_diag.*`（旧版，仅 diag） |
| `checkpoints/` | `msctx_d.pt`（best，2.64MB）、`msctx_d_last.pt`（读出；**不含也不训练 Qwen 权重**） |
| `logs/` | 全部运行/失败日志：`eval_diag.log`、`eval_d.log`（含两次崩溃）、`train_msctx_msctx_d.log`（含 batch 12 慢启动与 batch 4 成功）、`cpu_proxy.log`、`precompute_field_prefix.log`、`gpu_ready_for_root.txt`、`gpu_released.txt` |

## 复现命令（PowerShell；`$PY = D:\SurgeMind\.venv\Scripts\python.exe`）

```powershell
cd D:\SurgeMind\experiments\exp13_context_string
$env:PYTHONDONTWRITEBYTECODE='1'   # 不向产品/旧实验目录写 pyc；CPU 并发≤3
$PY -X utf8 src\build_datasets.py --train-n 16000 --val-n 600
$PY -X utf8 src\precompute_field_prefix.py                 # CPU；B128/B512 top-8、echo/carry
$PY -X utf8 src\cpu_proxy.py --threads 2                   # CPU 保留性探针
# ---- GPU（同一时刻只允许一个 Qwen；先确认 nvidia-smi 空闲；本次实测单 Qwen 独占）----
$PY -X utf8 -u src\eval_qwen.py --conditions A,B128,B512,C --items synth,exp9 --tag diag --gen-max-new 32
$PY -X utf8 -u src\train_ms_context.py --train data\train_synthetic.jsonl --val data\val_synthetic.jsonl --out checkpoints\msctx_d.pt --max-steps 700 --eval-every 100 --val-n 200 --batch 4 --lr 1.5e-3 --aux-attn-weight 0.15 --patience 2
$PY -X utf8 -u src\eval_qwen.py --conditions D,D_shuf --items synth,exp9 --tag d --gen-max-new 32 --d-ckpt checkpoints\msctx_d.pt
$PY -X utf8 src\summarize_eval.py --runs diag,d --out eval_summary
$PY -X utf8 src\make_gen_report.py
```

> 使用说明：批 12 在 8GB 卡上与 7.79GB used 叠加时会非常慢（本次两次启动 90s 未到 50 step，已停掉）；**批 4 是实测可用配置**（0.27–0.32 s/step，峰值 5.40GB）。评测用**短中性 harness system prompt**（所有条件相同）而非产品长 prompt；greedy、`max_new_tokens=32`、无 sentence-stop、repetition_penalty=1.0（只在内存里覆盖 runtime 属性，不改产品文件）。D 的 eval 脚本用 `--conditions D,D_shuf --tag d` 独立重载 Qwen（与 diag 同模型/同 prompt/同 greedy 设置），两次运行结果按条件合并。

## 硬约束核对

- 写入仅在 `experiments/exp13_context_string/`；产品/旧实验/旧数据未改（`PYTHONDONTWRITEBYTECODE=1` + `sys.dont_write_bytecode=True`）；未删文件；exp9 test 未读/未用。
- **未训练/微调 Qwen 权重、未做 LoRA**；Qwen 参数 `requires_grad=False`；全部 rollout 在 `torch.no_grad()` 下；D 只训练读出端 0.66M（离线训练时梯度经冻结 Qwen 回传到读出，exp8 同款做法）。
- **运行时不改状态参数、无在线反传**：D 推理只前向；状态更新是固定公式（记忆 + 连续 EMA）；无梯度、无参数更新、无标签/事实位置输入。
- 参数：冻结 Qwen 文本解码器实测 1,881,825,088 + MS-Ctx 659,512 = **1,882,484,600 ≈ 1.882B < 3B**（产品口径保守完整 checkpoint 2.274B + 0.66M 仍 <3B）。
- GPU：A/B/C 与 D 分阶段单 Qwen 独占；与 readout-lab/readout-select/root 协调后运行；D 评估完成于 19:49:29，之后无 exp13 GPU 进程（`logs/gpu_released.txt`；当前显存 ~500MiB）。CPU 并发 ≤3。
- 未宣称“已实现弦即上下文”。**D 只是受控合成事实对话上的小试点（32 条协议内的可行性验证），不迁移真实对话，不是“弦即上下文已完成”。**

## 不能声称 / 主要限制（详见 REPORT §4.4、§6）

- ❌ 当前场（128/512 top-k）能当上下文：B≈C、0/32 含事实、NLL 无改善。
- ❌ D 能替代原文历史：A 语义约 30/32 vs D 约 22/32；NLL/fact-NLL/exp9 均显著 A 更好。
- ❌ D 可推广到真实开放对话/exp9：exp9 OOD NLL 3.774 比 C 3.212 差 +0.561 [0.358, 0.803]，与 D_shuf 3.798 无差。
- ❌ “纯 NLL 黑盒已学会”：D 训练用了 0.15 aux（训练事实位置注意力覆盖）；**纯 NLL 消融未跑**；aux 只在训练用、推理无标签。
- ❌ 数据-参数已配平：设计 16,000/659,512=0.0243，但**实际只喂 2,800 条/0.0042 条每参数、0.175 epoch、单 seed**；val 同模板族（PPL≈1.04）主要反映拟合；未做多 seed/规模曲线。
- ❌ 状态是定长压缩/独立 L3：状态是 ≤192 token embedding 缓存 + 6 个 EMA 摘要；慢档 τ≈19 轮是读出核时间尺度，不是独立 GRU/L3；CPU 的 GRU 90.1% 不能算到 Qwen D 头上。
- ❌ 合成协议/自动指标=真实质量：32 条、模板化、2 轮历史、事实在第 1 轮；自动 keyword 对 A 偏保守（白夜行/复诊）、对 D 假阳性（香菜反向）；无盲评/LLM judge；短中性 prompt ≠ 产品长 prompt；greedy 32 token。
- ✅ 可以声称：在受控合成协议上，0.66M 的连续多时间尺度读出可让冻结 Qwen 在无原文历史时接住一部分事实（recall 0.719/语义约 0.688），显著超 B/C/D_shuf；当前手写场 top-k soft-prefix 不能当上下文；D 的错误状态会被放大成错误事实（D_shuf 0/32、NLL 差于 C），提示产品化前必须有状态校验/拒答。
