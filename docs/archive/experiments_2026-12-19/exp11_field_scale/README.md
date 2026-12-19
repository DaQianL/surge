# exp11 · 512-token 场扩容试点：稀疏注意力 + 抗 hub 归一化 + 慢层回注

> 2026-12-18；只写本目录 `experiments/exp11_field_scale/`；CPU-only；未改产品/exp4/旧数据；无删除、无训练/反传。
> 目标：让 512 场（`real_tokens_v1_512`，128 骨架 + 384 内容词）在 CPU 可接受速度下做到 ① idle 比旧 512 显著安静可控；② prompt 内容词/相关词在 top 中主导，而不是固定吸引子；③ 保留软概率闸门、消息 >> 空闲、运行时不训练。并回答 lead/readout-lab 追加关心的：**drive 结束 → settle 5/20 后内容是否还在，还是被 hub 吞掉**。

**一句话结论**：**可以用 2.2 ms/tick（旧 512 dense 47.2 ms/tick，≈21× 加速）做到 idle mean p_speak 0.031（旧 512 0.570；v0 128 0.132），同时 drive 结束 top-8 命中 7.91/8，settle=5 仍保留 4.00 个命中词 + 2.72 个相关词，settle=20 保留 3.38 个命中词 + 2.50 个相关词（旧 512：0.38 + 1.12；v0 128：1.03 + 0）。** 但它仍是**手工机制原型**，不是可直接替换产品默认的成熟场：内容保留依赖新增的 `slow_to_fast` 回注；冥想/相位清空的 seeded 不再能自发越过阈值（“冥想 > 空闲”未成立）；相关扩散只有约 2.5/8 且部分 prompt 仍偏泛化词；换手被限制在候选边对上。详见 [REPORT.md](REPORT.md)。

## 目录

```
experiments/exp11_field_scale/
├─ README.md / REPORT.md                 本文件 / 完整报告（中文）
├─ src/field_sparse.py                   独立原型：exp4 field_real 的副本 + 稀疏/抗hub/慢回注开关；dense 路径与 exp4 逐位一致
├─ tools/
│  ├─ build_prompt_assets.py             Qwen tokenizer 缓存 + 产品同款匹配（精确 piece → 最长子串回退，cap 8）+ 关键词/相关词集合
│  ├─ diagnose_512.py                    旧 512 为什么失控：idle 轨迹、列和/入度、med 贡献分解、med_I=0 消融
│  ├─ run_eval.py                        正式评估：idle / 8 prompt drive+settle(0/2/5/10/20) / shuffled / no-drive / seeded
│  ├─ analyze_exp11.py                   聚合 JSON/CSV/Markdown 表 + SVG 图
│  ├─ merge_final.py                     合并 eval_raw（v0、dense_old、m20 灵敏度）与 eval_sparse_final（med_I=.10 稀疏组）
│  ├─ recompute_related.py               扩展 related 定义后刷新 related@8（不改动力学）
│  ├─ sensitivity.py                     med_I / topk 小灵敏度（仅作方向）
│  └─ bench_timing.py                    单进程 CPU ms/tick
├─ data/prompt_assets.json               8 条测试句的 tokenizer pieces、v1/v0 匹配结果、关键词 token、相关词集合
└─ results/
   ├─ diag_512.json / diag_512.md        旧 512 诊断
   ├─ eval_final.json                    28 runs（7 变体 × 4 seeds）原始结果
   ├─ eval_raw.json / eval_sparse_final.json  合并前的两份原始结果（保留 provenance）
   ├─ summary.json / summary_idle.csv / summary_prompts.csv / summary_controls.csv / summary_priority.csv / runs_prompts.csv
   ├─ REPORT_TABLES.md / top8_detail.md  自动生成的汇总表与逐 prompt top-8 明细
   ├─ timing_bench.json / sensitivity.json
   └─ fig_idle_p_curve.svg / fig_idle_bars.svg / fig_settle_hit.svg / fig_settle_related.svg / fig_control_bars.svg / fig_control_related.svg
```

## 原型改了哪几处

只改 1 个原型文件 `src/field_sparse.py`；`dense_512_old` 路径与 exp4 `field_real.py` 在相同数据/seed 下 `a/s` 最大差 0.0（逐位一致，已核对 40 tick）。

1. **稀疏 top-k 候选注意力（核心，替代全对 512×512 softmax）**
   - 每行候选 = 8 个 C 共现邻居 ∪ 8 个 embedding top-8 语义邻居（`topk=16`；并列时按 `3C+1.5S` 取前 16，不足补足 16；排除 self）。候选集的静态图在初始化时建好。
   - softmax 只在这 16 个候选上做（行和=1），非候选概率严格为 0；`coupling`、`med` 都只在候选上算，O(N·k)。
   - 候选内仍保留软关联门：`log gate(C)` + `sem_gate_floor=0.10`（否则 C=0 的语义候选会被 `gate≈0.002` 的 −6 logit 直接压死，语义扩散失效）。
   - 换手：默认只在**候选边对**上做（pair 数从 512·511/2≈130k 降到约 3–6k；仍是同一套 Bernoulli 软概率 + bond swap + 耐久度公式）。`swap_pairs="all"` 仍可跑（见计时：29.6 ms/tick，也 ≤40ms 目标）；`swaps_on=False` 为 0.64 ms/tick。**注意**：候选集不随换手重建（原型简化）；dense 路径仍是全对换手。
2. **抗 hub 列归一化（默认 `hub_gamma=1.0`）**
   - 用候选入度 `indeg_j`（有多少行把 j 选进候选）作为 hub 度量：`logit_ij -= gamma · log((1+indeg_j)/(1+mean_indeg))`；行归一后等价于按 `(1+indeg_j)^(-gamma)` 软降权。
   - 同时压功能词 hub（和/我/自己的…候选入度 100+/88/72）与语义 hub（咨询师 91、负面情绪 51 等）；不按语料频次硬删词。
   - `hub_gamma=0` 即关闭（`sparse_only`）。
3. **冥想重标定（`med_I: 0.5 → 0.10`）**
   - 机制不变：连续 sigmoid 相位重合 `ov`，无硬阈值、无随机 0/1 门；只把强度从旧 PRIMARY 的 0.5 降到 0.10。原因见诊断：稀疏 k=16 后 `med` 仍能在相位锁定的内容簇上自燃；4 seed×600 tick 灵敏度显示 0.15 均值约 0.05、0.20 约 0.37（开始失稳）、0.10 为 0.031。**这低于任务建议的 0.3–0.6**，是依据实测的再标定；如果坚持 ≥0.3，在当前稀疏+回注机制下 idle 不可控（见 `prototype_m20` 与灵敏度表）。
   - 软门 `p_speak / p_recall`、`speak_theta=1.10, speak_w=0.02` 未改；无硬 `a>T`。
4. **慢层回注 `slow_to_fast=0.35`（原型新增，非 exp4 原有）**
   - 原有慢层 s 只通过 `u` 调制注意力/相位；原型让 `da += slow_to_fast · max(0, s − s_rest)`，即被 drive 充电的慢迹在 settle 阶段继续轻微托住快层。仍无训练/反传、无新增可训练参数。
   - **这是 settle=20 保留内容的主要来源**；去掉它（`sparse_hub`）settle=20 命中从 3.38 掉到 1.50。若认为“慢层直接回注”超出允许范围，可只用 `sparse_hub`（idle 0.011、2.1ms/tick、settle=20 1.50 命中 + 2.00 相关），或改用黑盒/可学注意力。
5. **shuffled 对照 & no-drive 对照**：shuffled = 与命中词同数量、按 tier 匹配的随机替换词（排除 prompt 命中/关键词/相关词），同协议 drive；no-drive = 40 tick 无 ext。用于区分“真被 prompt 驱动/相关扩散”与“自燃/随便什么词都能留存”。

## 变体一览（正式 4 seeds × 600 idle tick；8 prompt × 4 seeds × (20 drive + 20 settle)）

| 变体 | 含义 |
|---|---|
| `v0_128_dense` | 旧产品 128-token 场（exp4 PRIMARY）参考 |
| `dense_512_old` | 旧 512 dense + PRIMARY（med_I=.5），失败基线 |
| `sparse_only` | 稀疏 k=16，hub=0，med=.10，无回注 |
| `sparse_hub` | 稀疏 k=16 + 抗 hub（gamma=1），med=.10，无回注 |
| `sparse_recall` | 稀疏 k=16，hub=0，med=.10，慢回注=.35 |
| **`prototype`** | **稀疏 k=16 + 抗 hub + med=.10 + 慢回注=.35（本报告主推原型）** |
| `prototype_m20` | 同 prototype，仅 med_I=.20（灵敏度/失稳对照） |

## 核心数字（详见 REPORT.md 与 results/REPORT_TABLES.md）

- **idle（4 seeds×600 tick）**：v0 128 mean p_speak **0.132**，frac>.9=0.004；旧 512 dense **0.570**，frac>.9=**0.323**；`prototype` **0.031**，frac>.9=**0.000**，max_a 1.036（旧 1.217）；`sparse_only` 0.010、`sparse_hub` 0.011、`sparse_recall` 0.015。
- **速度（单进程、OMP=1、CPU）**：v0 1.89 ms/tick；旧 512 dense **47.17 ms/tick**（全对换手）；`prototype` **2.22 ms/tick**（候选边换手；≈21× 加速），关换手 0.64 ms/tick，全对换手 29.60 ms/tick。均 ≤30–40 ms 目标。
- **drive→settle（8 条 prompt × 4 seeds 均值）**：
  - drive 结束：`prototype` hit@8 **7.91**（回显）；v0 128 6.50；旧 512 7.97。
  - settle=5：`prototype` hit **4.00** + 相关 **2.72**；旧 512 1.12 + 1.94；v0 1.75 + 0。
  - settle=20：`prototype` hit **3.38**（其中 content 层 2.00）+ 相关 **2.50** = **5.88/8 为 prompt/相关词**；旧 512 **0.38 + 1.12=1.50**；v0 128 **1.03+0**；`sparse_only` 1.12+1.75；`sparse_hub` 1.50+2.00；`sparse_recall` 3.12+1.94。
  - 固定吸引子：旧 512 的 idle top-8 并集在 settle=20 的 top-8 里占 **1.62** 个；`prototype` 1.00；v0 `func_hub` 占 0.47。`a` 向量跨 prompt 余弦：v0 .999、旧 512 .992、`prototype` .983；top-8 跨 prompt Jaccard（settle=20）：v0 .657、旧 512 .452、`prototype` **.057**；top-1 去重（8 条 prompt）：v0 1.0、旧 512 3.5、`prototype` 7.0。
  - 对照：`prototype` settle=20 real hit 3.38 / shuffled 2.62 / no-drive 0.12；real 相关 2.50 / shuffled 0.62 / no-drive 0.47。即：**驱动词留存有一部分是“慢迹通性”（shuffled 也留 2.62），但相关词扩散 real 是 shuffled 的 4×；不是自燃**（no-drive 仅 0.12 / 0.47）。
- **优先级**：message drive p_speak 均值 **0.872**、峰值 **0.990**；idle 均值 0.031/峰值 0.372；seeded（失眠簇相位清零）均值 0.011、峰值 0.156、**0/4 seed 越 0.9**，且 peak top 不在种子簇 → **message >> idle ≈ seeded；“冥想/seed > 空闲”未达成**（旧 512 seeded 4/4 越阈，但那是自燃）。`prototype_m20`（med=.20）可以让 seeded 1/4 越阈，但 idle 回到 0.374 → 当前机制下二者不可兼得。

## 结论与限制（先看）

**512 是否比旧版/v0 更好？**
- 相对**旧 512 dense**：idle 从 0.570 → 0.031（约 18× 更低，frac>.9 0.323→0），速度 47→2.2 ms/tick，settle=20 的 prompt/相关词从 1.50/8 → 5.88/8，固定旧吸引子 1.62→1.00，top1 去重 3.5→7.0。**全面更好**。
- 相对 **v0 128**：idle 0.031 比 v0 0.132 更安静；速度略慢（2.2 vs 1.9 ms/tick，仍远低于 30ms）；settle=20 内容/相关 5.88/8 vs v0 1.03/8（v0 全塌到 我们可以/一起/寻求）。**内容覆盖和内容保留明显更好**；但 v0 更简单、更稳（无手动 `slow_to_fast`、无候选图、可解释），当前产品默认不建议直接换。
- **还不能说“512 已经可用于产品默认”**：① 内容保留依赖手工慢回注，去掉后 settle=20 只有 1.50 命中；② 冥想/自发起火这条“优先级中间层”没有保住；③ 相关扩散约 2.5/8，p2/p7 仍偏 说话/开口/该怎么办/但我/迷茫 等泛化冲突词；④ `med_I=0.10` 低于建议 0.3–0.6，是稀疏+回注后的再标定；⑤ 4 seeds/8 prompts 小样本，非盲测；⑥ 候选集静态、换手只在候选边上；未接读出/生成 e2e。
- **下一步**：如果产品只想要“更安静、内容可驱动、2ms/tick 的 512 实验后端”，`prototype` 可作为候选 backend 接入（需状态持久化/配置/TUNING/自测）；如果要求“seed/冥想可自发且与内容共存”，当前手工机制没解决，建议转**黑盒小网络/可学注意力**（exp6 路线）或引入学出来的 phase/attention 门控；2048 可沿用稀疏候选+抗 hub 路线但需重新标定，本轮未跑。

## 复现

```powershell
$env:PYTHONUTF8='1'; $env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
# 1) prompt 资产（需要 .venv 的 transformers；只读本地 Qwen tokenizer，不上 GPU）
$env:CUDA_VISIBLE_DEVICES=''; $env:TRANSFORMERS_OFFLINE='1'
D:\SurgeMind\.venv\Scripts\python.exe D:\SurgeMind\experiments\exp11_field_scale\tools\build_prompt_assets.py
# 2) 旧 512 诊断（~60s）
D:\SurgeMind\.venv_cpu\Scripts\python.exe D:\SurgeMind\experiments\exp11_field_scale\tools\diagnose_512.py
# 3) 正式评估（3 workers，~4 分钟含 dense_old；全量重跑；如只重跑稀疏组见 eval_sparse_final）
D:\SurgeMind\.venv_cpu\Scripts\python.exe D:\SurgeMind\experiments\exp11_field_scale\tools\run_eval.py --workers 3 --seeds 0,1,2,3 --out D:\SurgeMind\experiments\exp11_field_scale\results\eval_raw.json
D:\SurgeMind\.venv_cpu\Scripts\python.exe D:\SurgeMind\experiments\exp11_field_scale\tools\run_eval.py --variants sparse_only,sparse_hub,sparse_recall,prototype --workers 3 --seeds 0,1,2,3 --out D:\SurgeMind\experiments\exp11_field_scale\results\eval_sparse_final.json
D:\SurgeMind\.venv_cpu\Scripts\python.exe D:\SurgeMind\experiments\exp11_field_scale\tools\merge_final.py
D:\SurgeMind\.venv_cpu\Scripts\python.exe D:\SurgeMind\experiments\exp11_field_scale\tools\recompute_related.py
D:\SurgeMind\.venv_cpu\Scripts\python.exe D:\SurgeMind\experiments\exp11_field_scale\tools\analyze_exp11.py
# 4) 计时 & 灵敏度
D:\SurgeMind\.venv_cpu\Scripts\python.exe D:\SurgeMind\experiments\exp11_field_scale\tools\bench_timing.py
D:\SurgeMind\.venv_cpu\Scripts\python.exe D:\SurgeMind\experiments\exp11_field_scale\tools\sensitivity.py
```

所有随机种子固定；除 `build_prompt_assets.py` 用 `.venv` 加载本地 tokenizer 外，其余只用 `.venv_cpu` 的 numpy；无 GPU、无网络、无训练/反传。
