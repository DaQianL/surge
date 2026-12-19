# exp14 读出选取 / 前缀预算：更多词、概率式、软权重到底有没有用？

**日期**：2026-12-18 晚（约 19:24–19:52）
**范围**：只新增 `experiments/exp14_readout_selection/`；产品/APP/旧实验/旧数据只读，未改动；不训练、不微调、不 LoRA、运行时不反传。
**模型**：冻结 Qwen3.5-2B（官方权重，bf16，eval，所有参数 `requires_grad=False`，全部前向在 `torch.no_grad()` 下）。场后端：产品默认 `field_real`（v0 128）与实验后端 `field_real_v1_512_sparse`（sparse 512），均按产品默认 `drive=20 / settle=20 / strength=3.0 / matched=8` 每 item 新建场并回放历史。
**一句话**：**8 个词不是硬限制，但“多给词/按概率给词”在留出集上没有带来收益；稀疏 512 上反而 K 越大 NLL 越差。8 个词不是瓶颈，场的 top-k 内容与读出机制才是。** 建议默认保持 `topk_8`；概率式/软权重只留作实验项，不建议接默认。

---

## 1. 结论摘要（人话版）

1. **“八个词太少、不用限量”这个方向，数据不支持。**
   在 72 条留出样本（32 条事实回忆 + 40 条自然对话）上：
   - 不加前缀（none）NLL **2.8973** 最好；
   - 产品默认 top-8 **2.9101**（比 none 差 **+0.0128**，95% CI [+0.0010, +0.0253]）；
   - top-16 / 32 / 64 / 128 依次 **2.9182 / 2.9276 / 2.9293 / 2.9337**，单调变差；
   - 随机 32 个场词（rand_32）**2.9266**，和 top-32 差不多，显著差于 top-8（top-8 比它好 −0.0165，CI [−0.0295, −0.0035]）。说明 top-8 的场信息**确实不是随便什么词**，但在这个留出集上仍不足以赢过“不加前缀”。
   - v0 128（40 条）上：none 1.8342、top-8 1.8334（−0.0007，CI [−0.0243, +0.0203]，**打平**）；top-16 起显著变差（vs top-8 +0.0137，CI [+0.0010, +0.0267]）。
2. **概率式选取没有赢。**
   - 按幅度 softmax（T=0.025，ε=.02，无放回加权采样，累计覆盖 ρ=.9 停，K_max=64）平均 K≈15：
     稀疏 512 三个 seed 的 NLL 是 **2.9079 / 2.9117 / 2.9138**，都比 none 差；相对 top-8 的差是 −0.0022 ~ +0.0037，CI 全部跨 0（= 和 top-8 打平，没有增益）。
     v0 128 上概率式 K≈9.8，NLL 1.8359，和 top-8（1.8334）/ none（1.8342）也打平（vs top-8 +0.0025，CI [−0.0083, +0.0151]）。
   - 为什么？静态看，softmax 概率式在 K≈15 时反而丢掉了约 28% 的 top-8 词、把名额花在深尾（平均最深 rank 191/512）；它带进来的“命中当前消息”的词只有 **1.65 个**，和 top-8（1.51 个）几乎一样，**不如 top-16（2.50 个）**。概率式并不自动更聚焦。
3. **“越高的越有高概率被选中”这个概率设定本身可以工作，但场幅度太窄。**
   两个场的幅度都很平：sparse512 top-8 均值 0.881、全词中位 0.559；v0 top-8 1.031、中位 0.853。要让 top-8 覆盖约 86%–88% 的概率质量，温度必须小到 **T≈0.025**；T=0.05 时 top-8 只剩 13%–51% 质量，ρ=.9 需要 55–80 个词才停。也就是说，**“让概率分布有区分度”与“少选词”在这个场里是同一件事**，没有免费的“又全面又准”。
4. **只有 top-8 在“事实 token”上有一点点好处，但不显著、且只限 sparse512。**
   32 条事实题的 70 个 fact token 上：none 0.3157，top-8 **0.3130**（−0.0027，CI [−0.0317, +0.0249]）。top-64/top-128 显著更差（vs top-8 +0.0648 / +0.0950，CI 不含 0）。**“top-8 略优”只能写成略优，不能写成成立。**
5. **软权重（embedding 乘 w_i=a_i/mean(a)）没效果。**
   top-32 + 软权重 vs top-32：稀疏 −0.00029（CI [−0.0029, +0.0024]），v0 +0.00012（CI [−0.0031, +0.0042]）。选中词的幅度范围本来只有 0.92–1.18（稀疏 top-32）或 0.94–1.12（v0），乘进去几乎没改变什么。**不值得加。**
6. **预算：8 个词只占 8 个 token 位，短 prompt 下 K 到 2048 都放得下；但 K 越大越容易在长历史时挤掉旧轮。**
   精确记账：`total = n_text + K + generated + margin ≤ 8192`，`prefix_budget = 8192 − 256 − 16 − n_min_text`。
   构造 32 轮长历史（n_text=7856）时，剩余 prefix 预算只有 **64**：K=64 仍可保留全部 32 轮（总占用正好 8192）；K=128 时“历史优先”会把 K 截到 64，若“前缀优先”则要丢 3 轮。
   **产品旧 `context.py` 把 prefix 计了两次**（`budget=max−reserve−prefix−margin` 后又判 `n_text+prefix≤budget`），同样 K=64 会白丢 3 轮、总占用 7878、留 314 空余；K=512 时丢 6 轮（精确只需丢 4 轮）。**根因已由 root 修复**：`budget = max_context − reserve_output − safety_margin`，prefix 只在 `n_text + prefix_len ≤ budget` 计一次；新增回归测试，完整单测 39/39 通过；默认 K=8 未动。详见产品 `REPORT.md §11.9` / `README.md §8.7`。本实验脚本始终按精确记账（等价于修复后公式）。
7. **生成小样只跑完了 none 基线（12 条）。**
   其余 4 臂（top-8 / top-16 / top-32 / 概率式）在 19:40 为把 8GB 卡让给 context-string 的 D 训练而中止，**没有生成对比结论**。none 基线：平均 66.8 tokens / 113.4 字 / 2.78 s 每条；文本见 `samples/generation_samples.md`。这不能当盲评，也不能说明前缀好坏。

---

## 2. 实验设计

### 2.1 留出数据（只用 eval，不训练、不按结果调参）

| 组成 | 条数 | 来源 | target tokens | 说明 |
|---|---:|---|---:|---|
| exp13 synth（名字/偏好/计划/实体 4 类事实回忆，各 8 条） | 32 | `exp13/eval_context_needs.jsonl`（只读复制） | 301 | 短 gold，用于测事实回忆；fact tokens 70 |
| exp9-val 原 8 条 | 8 | `exp13/eval_exp9_val.jsonl` | 277 | 自然多轮对话 |
| exp9-val 追加 32 条 | 32 | `exp9/.../pairs_val.jsonl`（**val，不是 test**；固定 seed=20261218，按主题轮询、每主题≤4，过滤：context 2–8 条偶数、无 risk_flags、user 8–80 字、assistant 20–130 字） | 1308 | 增加自然对话与统计功效 |
| **合计** | **72** | — | **1886**（synth 301 + exp9 1585） | sparse512 用全部 72 条 |

- v0 128 只用原来的 40 条（32 synth + 原 8 exp9val；target 578 = 301 + 277），控制 GPU 时间。
- 所有 prompt 用 exp13 的短中性 system prompt（不是产品长人格 prompt），`build_prompt` 后文字长度：sparse 72 条 104–567 tokens（均值 203.7），v0 40 条 104–312（均值 140.5）。全部 0 轮历史被丢、0 条模板拼接不一致。
- 数据来源 sha256 见 `data/eval_items_provenance.json`；未使用 exp9 test，未用任何 Qwen 结果参与选取超参选择（T/γ 仅按幅度统计校准，属无监督选取统计）。

### 2.2 21 个预注册臂（Qwen 实际跑了 13 个 sparse + 9 个 v0）

| 组 | 臂 | 说明 |
|---|---|---|
| 固定 top-k | `none`, `topk_8`, `topk_16`, `topk_32`, `topk_64`, `topk_128` | `none` 无前缀；`topk_8` 是产品默认 |
| 结构对照 | `shuffled_32`（同词乱序，仅静态） / `rand_32` | `rand_32` 随机 32 个场词；用于区分“场内容”与“任意前缀” |
| 概率式 | `prob_s101/202/303`（T=0.025, ε=.02, ρ=.9, K_max=64；3 seed） | softmax 幅度概率 + 无放回加权采样 + 累计覆盖停止 |
| 概率式变体（仅静态+部分 NLL） | `prob_kmax32_s101`, `prob_rho80_s101`, `prob_sharp_s101`(0.8T), `prob_flat_s101`(1.2T) | 看 K 上限、覆盖阈值、温度的影响 |
| 幂律概率 | `prob_gamma32_s101`（γ=32） | `q ∝ (a/a_max)^γ`，另一种“越高概率越大” |
| 确定性 top-p | `nucleus_rho90` | 按 q 从高到低取到累计 ≥.9，K 可变、不随机 |
| 软权重 | `topk_32_softw`, `topk_64_softw`, `prob_softw_s101` | 选中 token embedding 乘 `w=a/mean(a)`，不增加位置 |

- 概率式定义：`q_i = (1−ε)·exp((a_i−a_max)/T)/Z + ε/N`（或幂律 `(a_i/a_max)^γ`），`ε=0.02` 是总均匀 floor（每个低幅词至少 `0.02/N`，不是 0）。按 `q` 在未选 token 中无放回依次抽；每抽一个把它的 `q_i` 累加到 `covered`；`covered ≥ ρ` 或 `K=K_max` 停。选中后按幅度降序排成前缀（与 top-k 同顺序）。
- **T 的选取**：仅看幅度统计。T=0.025 时 top-8 概率质量 sparse 0.879 / v0 0.859；softmax 采样期望 K：sparse 15.3 [p10 2, p90 41] / v0 14.9 [2, 35]。T=0.05 时 top-8 质量只剩 0.13–0.51，ρ=.9 要 55–80 个词。详见 `results/calibration.json`。
- 静态全表（21 臂）见 `results/selection_summary.json`、`results/selection_content_analysis.json`；Qwen 实际跑的臂在 `results/nll_sparse512.json`（13 臂）、`results/nll_field128.json`（9 臂），配置 `configs/resolved_arms.json`。
- **未上 Qwen 的臂**：`shuffled_32`、`prob_kmax32/rho80/sharp/flat/softw`、`topk_64_softw` 及 sparse 的 `topk_32_softw`（v0 跑了）；这些只有 CPU 静态/预算分析，`REPORT` 中不把它们的静态数字当效果结论。原因：GPU 两次被 context-string 训练占用/让位，按 lead 优先级砍到核心 13+9 臂。

### 2.3 NLL 与生成

- **NLL**：`prompt = system + history + current`（assistant 生成提示），`target = gold + "<|im_end|>\n"`；把选中 token 的冻结 Qwen input embedding（软权重时乘 w）拼在 prompt embedding 最前，一次前向；只对 target token 求交叉熵。全量 NLL = 总 NLL / 总 target tokens；另报 synth / exp9val 分开、fact token（仅 32 条 synth 的 70 个 fact token）NLL。paired bootstrap 以 item 为单位、按 target token 数加权，2000 次，95% CI；`*` 表示 CI 不含 0。**这是对 gold 回复的教师强制 NLL，不是盲评，也不直接等于聊天质量。**
- **对齐验证**：CPU 玩具模型上，切片式 NLL 与“完整序列 + shifted labels”逐 token 完全一致（`src/test_nll_alignment.py`，5 组含 K=0/软权重/T=1）。真实数据 72 条目标拼接 0 mismatch。
- **生成**：计划 12 条（4 synth + 8 原 exp9val）× 5 臂（none/topk_8/topk_16/topk_32/prob_s101），T=.7、top_p=.9、rep=1.05、句号停（≥96 tokens 且 ≥80 字，上限 160），同一 item 同一 seed 跨臂配对。**实际只完成 none 臂 12 条**；其余 4 臂未跑（GPU 让位）。无生成对比结论。

### 2.4 复现命令

```powershell
$py = 'D:\SurgeMind\.venv\Scripts\python.exe'
$d  = 'D:\SurgeMind\experiments\exp14_readout_selection'
& $py -X utf8 "$d\src\prepare_eval.py"          # 72 条留出集（CPU）
& $py -X utf8 "$d\src\precompute_field.py"      # 两个场回放，dump 全量 a（CPU ~50s）
& $py -X utf8 "$d\src\plan_selections.py"       # 21 臂选取 + 静态统计（CPU）
& $py -X utf8 "$d\src\calibrate.py"             # T/K 校准（CPU）
& $py -X utf8 "$d\src\test_budget.py"           # 预算公式/长历史/截断/算术（CPU，真实 tokenizer）
& $py -X utf8 "$d\src\test_nll_alignment.py"    # NLL 对齐单测（CPU 玩具模型）
& $py -X utf8 "$d\src\analyze_selection_content.py"  # 静态 content/hub 分析（CPU）
& $py -X utf8 "$d\src\eval_qwen.py" --dry-run   # 不加载权重，校验行/预算/臂（CPU）
# 真实 Qwen（确保 GPU 空闲且无其他 Qwen 进程）：
& $py -X utf8 "$d\src\eval_qwen.py" `
    --modes nll,gen --backends sparse512,field128 --sparse-limit 72 --field128-limit 40 `
    --arms none,topk_8,topk_16,topk_32,topk_64,topk_128,prob_s101,prob_s202,prob_s303,prob_gamma32_s101,nucleus_rho90,topk_32_softw,rand_32 `
    --gen-arms none,topk_8,topk_16,topk_32,prob_s101
& $py -X utf8 "$d\src\finalize_pairs.py" sparse512   # 若需要从 per-item 补算配对
& $py -X utf8 "$d\src\analyze_results.py"            # 汇总表 + 生成样本文档
```

（本报告的 NLL 数据来自 19:36:45–19:39:49 的单进程干净窗口；19:40:22 生成 none 臂完成后主动停机让卡。）

---

## 3. 静态结果：多出来的词到底是什么？

`linked` = 该 token 字符串出现在当前消息或任一历史轮（粗内容代理，会包含“我/你/的”等高频词，仅作参考）；`matched` = 场 ingest 时当前消息实际命中的 field token（更干净）；`beyond8` = 幅度排名≥8 的新增名额。

### 3.1 sparse512（72 条，vocab 512）

| 臂 | K 均值 | top8 保留率 | linked 均值(占比) | matched 均值(占比) | 新增 linked / 新增名额 | 深尾 token(rank≥8) |
|---|---:|---:|---:|---:|---:|---:|
| topk_8 | 8.0 | 100% | 3.31 (41.3%) | 1.51 (18.9%) | 0 / 0 | 0 |
| topk_16 | 16.0 | 100% | 5.82 (36.4%) | 2.50 (15.6%) | 2.51 / 8 | 8 |
| topk_32 | 32.0 | 100% | 9.47 (29.6%) | 3.68 (11.5%) | 6.17 / 24 | 24 |
| topk_64 | 64.0 | 100% | 14.76 (23.1%) | 4.85 (7.6%) | 11.46 / 56 | 56 |
| topk_128 | 128.0 | 100% | 22.01 (17.2%) | 5.50 (4.3%) | 18.71 / 120 | 120 |
| rand_32 | 32.0 | 7.6% | 3.07 (9.6%) | 0.36 (1.1%) | 2.79 / 31.4 | 31.4 |
| prob_s101 | 15.22 [2,58] | 72.4% | 4.22 (27.7%) | 1.65 (10.9%) | 1.67 / 9.43 | 9.43 |
| prob_gamma32_s101 | 13.29 [2,42] | 76.2% | 5.13 (38.6%) | 1.90 (14.3%) | 2.33 / 7.19 | 7.19 |
| nucleus_rho90 | 10.29 [1,35] | 72.7% | 3.78 (36.7%) | 1.61 (15.6%) | 1.15 / 4.47 | 4.47 |

- **K 从 8→128，linked 总数涨了 6.6 倍（3.3→22.0），但占比从 41% 掉到 17%；matched 从 1.51 只涨到 5.50，占比 18.9%→4.3%。** 每多给 8 个词（16→32）只多 3.65 个 linked、1.18 个 matched；32→64 多 5.29 linked / 1.17 matched；64→128 多 7.25 linked / 0.65 matched。**新增名额大部分是深尾/泛化词**（64→128 的 64 个新词里只有 7.25 个 linked）。
- 概率式（softmax T=.025, K≈15）**没有**把 top-8 的内容换成更多内容：matched 只从 1.51 到 1.65，且丢掉了约 28% 的 top-8；γ=32 幂律更“内容友好”（matched 1.90 at K=13.3，linked 38.6%），但整体仍不如直接 top-16 的 2.50 matched（K=16）。
- 对比 rand_32：linked 9.6%、matched 1.1%，说明 top-k 的场信号明显强于随机；但 top-k 的匹配率也随 K 快速稀释。
- **概率参数扫描（仅静态，未上 Qwen）**：把 T 调锐或把 ρ 调低，结果会更靠近 top-8——`prob_rho80`（T=.025, ρ=.8）K=8.28、覆盖 .845、matched 1.19；`prob_sharp`（0.8T, ρ=.9）K=8.47、覆盖 .925、matched 1.26；`prob_kmax32` K=13.25、覆盖 .910、matched 1.60。把 T 调平（`prob_flat` 1.2T）K=24.1、覆盖 .909、matched 1.97（8.2%），新增的 17.6 个名额里只有 2.49 个 linked。**想让概率式“少而准”就接近 top-8；想“多而全”就接近 top-32——它没有提供第三条更好的曲线。** softmax 采样唯一略优于同 K top-k 的静态指标是 linked 占比（prob_gamma32：38.6% @K13.3，top-16 36.4%），但 matched 仍低于 top-16（1.90 vs 2.50）。

### 3.2 field128（v0，72 条静态；Qwen 只跑 40 条）

- top-8 的 matched 只有 **0.33/8（4.2%）**；top-16 0.79/16（5.0%）；top-32 1.71/32（5.3%）；top-64 3.92/64（6.1%）；top-128 5.53/128（4.3%）。top-8 在 v0 里主要是 hub/泛化词（与 exp11/12 的结论一致），**不是内容词**。
- linked 为 2.35 (29.3%) → 9.28 (29.0%) → 18.49 (28.9%) → 33.88 (26.5%)；但 v0 的 linked 里高频功能词占比高，参考价值有限。
- 概率式 K≈14.9：matched 0.86（5.8%）、linked 6.28（42.0%）；γ=32 K≈23.3：matched 1.42（6.1%）。同样没有证据表明概率式更聚焦“内容”。

---

## 4. 结果 A：教师强制 NLL（sparse512，72 条，1886 target tokens）

> 越低越好。Δ 为配对 item bootstrap、token 加权均值；`*` = 95% CI 不含 0；胜率 = item 级“该臂 NLL 更低”的比例。PPL = exp(NLL)。

| 臂 | K 均值 | NLL 全量 | PPL | Δ vs none [95% CI] | 胜率 vs none | NLL synth | NLL exp9val | fact NLL |
|---|---:|---:|---:|---|---:|---:|---:|---:|
| none | 0 | **2.89732** | 18.126 | — | — | **1.0669** | **3.2449** | 0.3157 |
| topk_8（默认） | 8.0 | 2.91013 | 18.359 | +0.01281* [+0.0010,+0.0253] | 37.5% | 1.0812 | 3.2575 | **0.3130** |
| topk_16 | 16.0 | 2.91822 | 18.508 | +0.02090* [+0.0078,+0.0352] | 36% | 1.1131 | 3.2610 | 0.3339 |
| topk_32 | 32.0 | 2.92756 | 18.682 | +0.03024* [+0.0161,+0.0453] | 29% | 1.1251 | 3.2699 | 0.3548 |
| topk_64 | 64.0 | 2.92932 | 18.715 | +0.03200* [+0.0155,+0.0495] | 32% | 1.1386 | 3.2694 | 0.3778 |
| topk_128 | 128.0 | 2.93370 | 18.797 | +0.03637* [+0.0197,+0.0541] | 25% | 1.1629 | 3.2700 | 0.4081 |
| rand_32 | 32.0 | 2.92659 | 18.664 | +0.02926* [+0.0160,+0.0424] | 31% | 1.0767 | 3.2779 | 0.3398 |
| prob_s101 | 15.22 | 2.91172 | 18.389 | +0.01440* [+0.0002,+0.0292] | 39% | 1.1089 | 3.2541 | 0.3368 |
| prob_s202 | 15.43 | 2.90791 | 18.319 | +0.01059 [−0.0025,+0.0233] | 43% | 1.0979 | 3.2516 | 0.3242 |
| prob_s303 | 15.12 | 2.91380 | 18.427 | +0.01648* [+0.0043,+0.0291] | 40% | 1.1053 | 3.2573 | 0.3197 |
| prob_gamma32_s101 | 13.29 | 2.91674 | 18.481 | +0.01941* [+0.0043,+0.0361] | 39% | 1.0979 | 3.2621 | 0.3149 |
| nucleus_rho90 | 10.29 | 2.91133 | 18.381 | +0.01401* [+0.0023,+0.0257] | 40% | 1.1018 | 3.2550 | 0.3295 |
| topk_32_softw | 32.0 | 2.92727 | 18.677 | +0.02995* [+0.0157,+0.0452] | 31% | 1.1239 | 3.2697 | 0.3542 |

**相对 top-8 的配对差（全量 NLL）**

| 臂 | Δ vs topk_8 [95% CI] | 胜率 | 备注 |
|---|---|---:|---|
| topk_16 | **+0.00808*** [+0.0012,+0.0154] | 33% | 显著更差 |
| topk_32 | **+0.01743*** [+0.0060,+0.0287] | 32% | 显著更差 |
| topk_64 | **+0.01919*** [+0.0062,+0.0321] | 33% | 显著更差 |
| topk_128 | **+0.02356*** [+0.0095,+0.0379] | 28% | 显著更差 |
| rand_32 | **+0.01645*** [+0.0035,+0.0295] | 40% | 随机词显著更差（top-8 比 rand_32 好 −0.0165*） |
| prob_s101 | +0.00159 [−0.0078,+0.0112] | 50% | 打平 |
| prob_s202 | −0.00222 [−0.0118,+0.0069] | 49% | 打平（vs s101 −0.0038，CI 跨 0） |
| prob_s303 | +0.00367 [−0.0053,+0.0118] | 40% | 打平（vs s101 +0.0021，CI 跨 0） |
| prob_gamma32_s101 | +0.00660 [−0.0035,+0.0179] | 47% | 打平偏差 |
| nucleus_rho90 | +0.00120 [−0.0073,+0.0100] | 50% | 打平 |
| topk_32_softw | +0.01714* [+0.0051,+0.0285] | 31% | vs topk_32 **−0.00029 [−0.0029,+0.0024]**：软权重零效果 |

**fact token NLL（32 条 synth，70 tokens；越低越好）**：none 0.3157；topk_8 **0.3130**；topk_16 0.3339；topk_32 0.3548；topk_64 0.3778；topk_128 0.4081；rand_32 0.3398；prob_s101 0.3368；prob_s202 0.3242；prob_s303 0.3197；gamma32 **0.3149**；nucleus 0.3295；soft 0.3542。
- topk_8 vs none：−0.0027，CI [−0.0317,+0.0249]（**不显著**）。
- topk_16 vs topk_8：+0.0208，CI [−0.0073,+0.0523]（不显著，但方向变差）；topk_64 vs topk_8 +0.0648* [+0.0056,+0.1389]；topk_128 +0.0950* [+0.0136,+0.2005]（显著更差）。prob_gamma32 vs topk_8 +0.0019 [−0.030,+0.032]；prob_s303 +0.0067 [−0.0197,+0.0300]；prob_s101 +0.0237 [−0.0019,+0.0485]。70 个 token 的 CI 很宽，只能读方向。

**怎么读 sparse512：**
- 全量 NLL 被 exp9val 的 1585 个 target token 主导（84%）；synth 301 tokens 只占 16%。
- 三个分项一致：**none 最好；top-k 随 K 单调变差；概率式/核采样与 top-8 打平，均不如 none；软权重无效**。
- synth（短事实回复）上 **rand_32（1.0767）甚至好于所有场 top-k 臂（除没跑的之外，topk_8 1.0812 起）**——说明在短回复上，场的泛化 hub 词是负担，不是帮助。
- exp9val（自然对话）上 none 3.2449 最好；概率式 3.2516–3.2573 比 topk_8（3.2575）/topk_16/32 略轻一点伤害，但仍比 none 差。**概率式并没有把伤害变成收益。**
- fact token 上 top-8 微弱占优（不显著），说明“8 个”在事实回忆上可能有很小的保留价值；但整体 chat NLL 上它仍输给 none。**如果只看事实 token，别加 K；如果看整体 NLL，连 top-8 都该考虑关掉（至少在短中性 prompt 下）。**

---

## 5. 结果 B：教师强制 NLL（field128 / v0，40 条，578 target tokens）

| 臂 | K 均值 | NLL 全量 | PPL | Δ vs none [95% CI] | NLL synth | NLL exp9val | fact NLL |
|---|---:|---:|---:|---|---:|---:|---:|
| none | 0 | 1.83416 | 6.260 | — | 1.0669 | **2.6679** | 0.3157 |
| topk_8（默认） | 8.0 | **1.83342** | 6.255 | −0.00074 [−0.0243,+0.0203] | **1.0460** | 2.6890 | 0.3235 |
| topk_16 | 16.0 | 1.84707 | 6.341 | +0.01291 [−0.0146,+0.0353] | 1.0629 | 2.6992 | 0.3381 |
| topk_32 | 32.0 | 1.84989 | 6.359 | +0.01574 [−0.0128,+0.0433] | 1.0678 | 2.6998 | 0.3450 |
| topk_64 | 64.0 | 1.85845 | 6.414 | +0.02429 [−0.0001,+0.0480] | 1.0937 | 2.6895 | 0.3531 |
| topk_128 | 128.0 | 1.88542 | 6.589 | +0.05127* [+0.0245,+0.0796] | 1.1344 | 2.7015 | 0.3615 |
| rand_32 | 32.0 | 1.87688 | 6.533 | +0.04273* [+0.0247,+0.0648] | 1.1255 | 2.6934 | 0.3653 |
| prob_s101 | 9.75 | 1.83590 | 6.271 | +0.00174 [−0.0218,+0.0265] | 1.0475 | 2.6926 | 0.3302 |
| topk_32_softw | 32.0 | 1.85001 | 6.360 | +0.01586 [−0.0116,+0.0437] | 1.0715 | 2.6960 | 0.3469 |

**相对 top-8 的配对差（全量 NLL）**：topk_16 **+0.01365*** [+0.0010,+0.0267]；topk_32 **+0.01648*** [+0.0036,+0.0310]；topk_64 **+0.02503*** [+0.0086,+0.0443]；topk_128 **+0.05201*** [+0.0312,+0.0801]；rand_32 **+0.04347*** [+0.0218,+0.0703]；prob_s101 +0.00248 [−0.0083,+0.0151]；topk_32_softw +0.01660* [+0.0029,+0.0319]，但 vs topk_32 **+0.00012 [−0.0031,+0.0042]**（软权重无效）。
- top-8 比 rand_32 好 **−0.04347*** [−0.0703,−0.0218]（85% item 更低）——v0 的 top-8 虽然多是 hub，仍比随机词强很多。
- 与 sparse512 一致：**top-8 与 none 打平（这里略好 0.0007，不显著）；K≥16 显著变差；概率式 K≈9.8 与 top-8 打平；软权重无效。**
- 分项看：top-8 在 synth 上略好（1.0460 vs 1.0669），在 exp9val 上略差（2.6890 vs 2.6679），净打平。fact NLL：none 0.3157 vs top-8 0.3235（top-8 不优；CI 宽）。
- v0 的 probe 数更少（40 条/578 tokens），CI 比 sparse 宽；但 K≥16 变差的方向与 sparse 一致，且 top-128/rand_32 的 CI 不含 0。

---

## 6. 结果 C：生成小样（仅 none 基线 12 条，无对比结论）

- 计划 12 条 × 5 臂；实际完成 **none 12 条**（`results/gen_sparse512.jsonl`，19:40:22 保存），其余 4 臂（topk_8/topk_16/topk_32/prob_s101）在 19:40 为让卡给 context-string D 训练而**未跑**。`results/gen_sparse512_meta.json` 标记 `partial_none_only`。
- none 基线自动统计（仅作背景，不是效果对比）：gen_tokens 均值 66.8（共 802），字符数 113.4，distinct2 0.9525，repeat4 率 0.0081，bigram Jaccard(参考) 0.0804，bigram Jaccard(用户) 0.0285；单条平均 2.78 s（12 条共 33.3 s）。
- 可读样例（全部见 `samples/generation_samples.md`）：
  - `ev_name_01`（当前：对了，你还记得我叫什么名字吗？；gold：当然记得，你叫林见夏。）：none 生成 **“当然记得呀，我叫林见夏。”** —— 事实词记得，但人称说反了（“我叫” vs “你叫”）；这是基线自身的问题，不能归因于前缀。
  - `ev_pref_01`（推荐喝的）：none 生成“既然你喜欢桂花乌龙，那一杯桂花乌龙茶就对了。推荐你试试……”—— 正确带出偏好，但有重复/加戏。
  - `ev_plan_01`（下周出差安排）：none 生成“你下周三就出发，那大概率是下周初。不过，为了给你更准确的建议……能否告诉我：1. 目的地 2. 几天？”—— 带出了“下周三”，但没直接答“成都”，转为追问。
  - `exp9val_01`（对方说怕朋友不好沟通）：none 生成了一段 80+ 字的共情建议（见 samples）。
- **没有生成对比，就不能说“概率式/更多词生成更好或更差”**。NLL 只能说明教师强制下前缀的代价；真实生成/盲评留待后续（若 root 需要，可只补 4 臂×12 条约 2 分钟，但必须是独占 GPU 窗口）。

---

## 7. 结果 D：前缀预算、长历史与产品双计数

### 7.1 精确公式（本实验脚本采用；与 root 修复后的产品逻辑一致）

```
总占用 = n_text + K + n_generated + safety_margin ≤ max_context
n_generated ≤ reserve_output = 256, safety_margin = 16, max_context = 8192
=> prefix_budget = max_context − reserve_output − safety_margin − n_min_text
                = 8192 − 256 − 16 − n_min_text = 7920 − n_min_text
```
- `n_min_text` = tokenizer 下的 `system + current`（+ 约定的最少历史）。`K_max_eff = min(K_max_config, prefix_budget)`。
- **历史保留优先**（推荐）：先用 `prefix_len=0` 建 prompt（保留所有能放下的历史），剩余槽位给前缀，`K_eff = min(K_max, 7920 − n_text)`；若 `K_eff < K_max`，记录 `prefix_capped=true`，并接受“覆盖 ρ 可能达不到”。
- **前缀优先**：先定 K，再让文本预算 = `7920 − K`，从最旧整轮丢历史；当前消息过长时截断后文。代价：K 会挤历史/当前内容，不推荐默认。
- 实验脚本实现：调用 `build_prompt(..., reserve_output_tokens=256+K, prefix_len=0)`（把 K 作为额外输出预留），等价于 `n_text + K ≤ 7920`；不依赖产品旧双计数代码。
- 预算限制对选取的影响：对 K 均值最大的 item（sparse `prob_s101` 无约束 K=58），把 `K_max_eff` 压到 8/20/32/64 时：k=8 覆盖 0.438(capped)、20→0.689(capped)、32→0.798(capped)、64→k=58 覆盖 0.9025 达标。**K_max 是硬上限时，“ρ=.9”可能做不到；必须记录 achieved coverage 与 capped，不能假装覆盖达标。**

### 7.2 短 prompt（真实 item `ev_name_01`，n_min=60 → prefix_budget=7860）

| K | 精确记账 text tokens | 保留历史 | 总预留 (text+K+256+16) | 占 8192 | 产品旧逻辑（双计数）prompt+prefix |
|---:|---:|---:|---:|---:|---:|
| 0 | 116 | 2 | 388 | 4.7% | 116 |
| 8 | 116 | 2 | 396 | 4.8% | 124 |
| 32 | 116 | 2 | 420 | 5.1% | 148 |
| 64 | 116 | 2 | 452 | 5.5% | 180 |
| 128 | 116 | 2 | 516 | 6.3% | 244 |
| 512 | 116 | 2 | 900 | 11.0% | 628 |
| 2048 | 116 | 2 | 2436 | 29.7% | 2164 |

→ 短对话里 K=8 与 K=128 的上下文成本只差 120 tokens；**K 不是被上下文卡住的，是被收益卡住的**。

### 7.3 长历史紧预算（32 轮，n_text=7856，prefix 余量仅 64）

| K 请求 | 历史优先精确（K_eff / 留/丢 / 总预留） | 前缀优先精确（留/丢 / 总预留） | 产品旧逻辑双计数（留/丢 / 总预留 / 空余） |
|---:|---|---|---|
| 0 | 0 / 32 / 0 / 8128 | 32 / 0 / 8128 | 32 / 0 / 8128 / 64 |
| 8 | 8 / 32 / 0 / 8136 | 32 / 0 / 8136 | 32 / 0 / 8136 / 56 |
| 32 | 32 / 32 / 0 / 8160 | 32 / 0 / 8160 | 32 / 0 / 8160 / 32 |
| 64 | 64 / 32 / 0 / **8192** | 32 / 0 / **8192** | **29 / 3** / 7878 / 314 |
| 128 | K_eff=64 / 32 / 0 / 8192 | 29 / 3 / 7942 | 29 / 3 / 7942 / 250 |
| 256 | K_eff=64 / 32 / 0 / 8192 | 29 / 3 / 8070 | 28 / 4 / 7812 / 380 |
| 512 | K_eff=64 / 32 / 0 / 8192 | 28 / 4 / 8068 | **26 / 6** / 7552 / 640 |

- 先解释产品旧逻辑为什么安全但浪费：旧 `context.py` 设 `budget = max−reserve−prefix−margin`，又要求 `n_text + prefix ≤ budget`，所以 `n_text ≤ max−reserve−margin−2K`，即 `effective_text_budget = 7920 − 2K`。它**不会超 8192**（只会多留空余），但把前缀按 2 倍计费。证据：K=64 时旧逻辑留 29 丢 3、总占用 7878、空余 314（= 64×4+58 左右）；精确记账可留满 32、总占用 8192、空余 0。K=512 时旧逻辑丢 6 轮、精确丢 4 轮。
- **修复**（root 已完成，见产品 `REPORT.md §11.9` / `README.md §8.7`）：`budget = max_context − reserve_output − safety_margin`；`n_text + prefix_len ≤ budget` 只计一次；`prompt_tokens` 仍= text+prefix；新增 `test_large_prefix_counted_once_against_budget`；单测 39/39 PASS；默认 top_k=8 未动。**本报告所有预算数字来自 exp14 自己的精确记账测试（`src/test_budget.py`，真实 Qwen tokenizer），不受旧 bug 影响。**
- **时间戳说明**：§7.2–7.4 与 `results/budget_tests.json` 中的 `product_current` 列是 **19:32（修复前）** 运行 `src/test_budget.py` 得到的旧行为证据；root 在 19:40 修复后，若现在重跑该脚本，`product_current` 列会与 `exact` 列一致（旧双计数现象不再出现），这是预期结果。如需复核旧行为，请对照 `results/budget_tests.json`（原始文件未改）与 git/备份中的旧 `context.py`；本实验未改动产品源码。

### 7.4 极长当前消息（35000 字，原始 21051 tokens）

| K 请求 | 历史优先（K_eff / 截断 / 总预留） | 前缀优先（K / 截断 / 总预留） |
|---:|---|---|
| 0 | 0 / 是 / 8192 | 0 / 是 / 8192 |
| 8 | 0 / 是 / 8192 | 8 / 是 / 8192 |
| 32 | 0 / 是 / 8192 | 32 / 是 / 8192 |
| 64 | 0 / 是 / 8192 | 64 / 是 / 8192 |
| 128 | 0 / 是 / 8192 | 128 / 是 / 8192 |

→ 当前消息本身顶满时，历史优先会给前缀 0 预算（K_eff=0，`prefix_capped`）；前缀优先则固定 K、把当前消息多截掉 K 个 token。**两种策略都保证 ≤8192；必须明确选哪一种，别默默让前缀挤掉用户当前内容。** 另：算术扫描 80 组 (n_text,K) 全部通过 `check_total`，边界 `n_text+K≤7920` 判定一致。

---

## 8. 推荐配置（给 root 接产品用）

| 项 | 推荐 | 理由 |
|---|---|---|
| 默认 selection | **保持 `topk`，K=8 不动** | 唯一接近 none 的配置（稀疏 +0.0128 显著差于 none；v0 打平）；fact NLL 仅它略优（不显著）；成本最低 |
| 概率式 | **不接默认**；若做研究开关：`softmax T=0.025, ε=.02, ρ=.9, K_max=64` 或 `power γ=32` | 与 top-8 打平、不如 none；softmax 版静态上还稀释内容；γ=32 内容效率更高（matched 1.90 @ K13.3，fact NLL 0.3149）但总体仍无收益，可作备选实验臂 |
| K 上限 | 默认 8；若实验 `top_k=16` 为唯一边界候选；`K_max` 预算上限建议 32/64 | K=16 在稀疏上 matched 1.51→2.50、v0 0.33→0.79，但 NLL 已显著变差（+0.0081 sparse / +0.0137 v0）；只能当实验项，不能当默认 |
| 软权重 | **关** | two backends 上均与等权无差（CI 跨 0），幅度范围太窄 |
| 预算策略 | **历史保留优先**；`K_max_eff = min(K_max, max(0, 8192−256−16−n_min_text))`；用 root 修复后的单次计数；记录 `prefix_len / prompt_tokens / kept / dropped / user_truncated / capped / achieved_coverage` | 前缀永不偷历史/当前；长历史时自动截 K；上下文占用透明 |
| 更大 K 的接入条件 | 先做**真实产品 system prompt + 真实生成/盲评或 A/B**，并有 GPU 独占窗口 | 本实验 NLL 用的是 exp13 短中性 prompt + gold 参考；产品长人格 prompt 下结论可能不同；在拿到生成/行为证据前不要改默认 |
| 若只改一个参数 | 保持 K=8 | 8 个不是硬限制，但更少/更多都没有在这个留出集上赢；真正值得投入的是**场内容（sparse 512 比 v0 128 在 matched 上强很多：1.51 vs 0.33 at top-8）与读出机制**，不是加词 |

**哪个方案值得**：`topk_8`（保持）；若必须扩展，`topk_16` 仅作小流量实验；`γ=32` 概率式可作研究备选（静态内容效率最高）；`nucleus_rho90` 在 K≈10 与 top-8 打平，改动收益低。
**哪个不行**：K=32/64/128 固定 top-k（全面变差、而且越深越泛化）；softmax 概率式（无增益、稀释 top-8）；软权重（零效果）；把 K 开到很大来“全面”（上下文不是瓶颈，泛化词才是）；用 rand_32 之类的随机词（明显差于场 top-8）。

---

## 9. 局限与未完成项（必须一起读）

1. **样本小**：72 条/1886 target tokens（sparse），40 条/578 tokens（v0）；fact 只有 70 tokens。paired bootstrap 的 CI 已给出；很多差值是“方向一致但不显著”，不能吹成成立。exp9val 自然对话占 sparse 全量 NLL 的 84%，结论主要由它们驱动；synth 短 gold 占 16%。
2. **NLL 不是聊天质量**：教师强制 gold 回复会奖励“像参考文本”的分布；前缀可能改变风格而升高/降低 NLL，却不一定让对话更自然。exp8 用不同数据（929 条短对话、产品风格参照）发现 top-8 NLL 比 none 低 0.076；本实验用 exp13 短中性 prompt + 另一批留出（含 40 条长回复）得到相反方向。**二者不矛盾，但说明结论依赖数据和 prompt；接产品前必须用产品 system prompt/真实对话复测。**
3. **prompt 差异**：本实验用 exp13 的短中性 system prompt（约 50 字），不是产品长人格 system prompt；NLL 与生成都受此影响。前缀在长人格 prompt 下的作用未测。
4. **生成只有 none 臂 12 条**：无对比；不构成生成质量/风格/安全结论。其余 4 臂与 v0 生成未跑。
5. **未上 Qwen 的臂**：`prob_kmax32/rho80/sharp/flat/softw`、`topk_64_softw`、`shuffled_32` 及 sparse `topk_32_softw` 只有 CPU 静态/预算结果；不把它们当效果结论。`topk_32_softw` 在 v0 上跑了（无效果）；softmax 概率式在 sparse 上跑了 3 seed + γ32 + nucleus；K 变体只跑了 Kmax=64 主设定（Kmax32/rho80 等未上 Qwen）。K 上限对 NLL 的影响只有 K 固定 top-k 的直接证据 + 概率式静态覆盖；不排除 Kmax32 概率式在 NLL 上会略有不同（但静态看 K≈13–15，影响有限）。
6. **选取超参只在幅度统计上校准**（T/γ/ε/ρ），没有用 NLL 调参；没有在 exp9 test / exp7 test 上训练或调参；未用 exp9 test。32 条追加 exp9-val 是 val split，但它们的 gold 来自 SoulChat 原参考，不是人工为本实验写的。
7. **场的随机性**：每 item 新建场（seed=0）按产品默认回放；未做多场 seed 方差（只做了选取 seed 方差：sparse prob 三 seed NLL 范围 2.9079–2.9138；v0 只跑一个 seed）。`nucleus`/`gamma` 也各只一个 seed。
8. **运行元信息**：因两次让卡给 context-string 训练、最终在生成中途主动停机，`eval_run_meta.json` 是事后按日志人工汇总的（加载 6.8/5.1s、allocated 3.505GB、whole-GPU used 4.58GB、峰值未单独记录、未做全参数 hash before/after）；**没有训练/反传/优化器**，全部前向 `torch.no_grad()`、`eval()`、`requires_grad=False`；NLL 数据来自 19:36:45–19:39:49 的独占窗口。`param_probe` 未写盘，不能声称完整参数 hash 校验。
9. **v0 的 probe 更少**（40 条 vs sparse 72），且 v0 本就是以泛化 hub 为主的场；其 top-8 的 matched 仅 0.33/8，不能拿 v0 的结果替 sparse 512 下结论。
10. **未改产品**：`Readout.plan` 目前只拿 `field_result.top`（top-k 列表）；要接概率式需暴露全量幅度（`backend.field.a` 或扩展 `FieldResult`）。本实验没有改任何产品源码；产品双计数由 root 自行修复（见产品 §11.9 / §8.7）。

---

## 10. 文件清单

| 路径 | 内容 |
|---|---|
| `REPORT.md` / `README.md` | 本报告 / 快速上手 |
| `src/prepare_eval.py` | 构建 72 条留出集与 provenance |
| `src/precompute_field.py` | 回放两个场，dump 全量 a/s/top；40→72 条 |
| `src/selection.py` | top-k / softmax / power / 采样覆盖停止 / nucleus / 软权重 / 预算公式；纯 numpy |
| `src/arms.py` + `configs/resolved_arms.json` | 21 臂定义、T/γ/ε 预注册与解析结果 |
| `src/plan_selections.py` | 21 臂全部选取与统计（`data/selections_*.json`、`results/selection_summary.json`） |
| `src/calibrate.py` | T/γ/K 选取统计校准（`results/calibration.json`） |
| `src/analyze_selection_content.py` | linked/matched/hub/深尾静态内容分析（`results/selection_content_analysis.json`） |
| `src/test_budget.py` | 预算公式、短/长历史、极长当前消息、算术扫描、预算受限选取（`results/budget_tests.json`） |
| `src/test_nll_alignment.py` | NLL 切片 vs 完整 shifted-label 对齐单测（CPU 玩具模型） |
| `src/eval_qwen.py` | 冻结 Qwen 评测器：NLL + 生成 + dry-run + 预算校验 + 配对 bootstrap |
| `src/finalize_pairs.py` | 从已存 per-item NLL 补算 paired bootstrap |
| `src/analyze_results.py` | 生成 `results/summary_tables.md` 与 `samples/generation_samples.md` |
| `results/nll_sparse512.json` | **主结果**：72 条×13 臂 per-item NLL + 配对 CI（done） |
| `results/nll_field128.json` | v0 40 条×9 臂 per-item NLL + 配对 CI（done） |
| `results/gen_sparse512.jsonl` + `_meta.json` | 生成 none 臂 12 条（partial；其余未跑） |
| `results/summary_tables.md` | 自动汇总表（A 选取 / B NLL / C 生成 / D 运行） |
| `results/budget_tests.json` | 预算全部原始数字 |
| `samples/generation_samples.md` | none 基线 12 条可读小样 + 前缀词 |
| `data/eval_items.jsonl` + `provenance.json` | 留出集 72 条（含 32 追加 exp9-val） |
| `data/field_states_*.npz/.jsonl` | 两后端每条全量幅度 a、s、top-128、matched、统计 |
| `data/selections_*.json` | 21 臂选取结果（含未上 Qwen 的臂） |
| `logs/*.log` | 预计算/校准/评测/冲突中止记录 |

**给 root 的一句话**：把 `topk_8` 留作默认，别因为“8 个太少”就加 K；预算 bug 已由你修复，长历史下 K 才有实质成本。若还要继续这条线，优先级不是“更多词/概率更花”，而是：① 换更强/更内容化的场（sparse 512 的 matched 已明显好于 v0）；② 用产品真实 system prompt 做 top-8 vs none vs top-16 的**生成 A/B 或盲评**；③ 若做概率式，γ=32 幂律比 softmax 采样更值得试（内容效率更高），但仍需先过生成/人类可读关。
