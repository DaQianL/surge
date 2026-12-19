# 最小 integrator 方案（仅当 soft prefix 仍弱时启用；独立于 fast 头/NLL）

> 依据 `P2_DIRECT.md`：**显式文本召回有效**（synth F_text .844≈A .875；D_shuf +.844 显著），**软前缀弱**（F_soft synth .125、probes 0；仅 oracle O_soft synth .844、probes .286）。因此 integrator **只服务 soft prefix/表示对齐**，不是 fast 召回头的训练目标；显式文本路径不需要它。本文件是方案，**尚未训练/未占 Qwen**。

## 1. 定位与边界

- **不是**：fast 召回头（`P2RecallHead`，2.11M，训练目标 BCE/Brier/覆盖/错历史/中段，已验收并保留）；**不是** fast 用 reply NLL 学整合/风格；**不是** Qwen 训练。
- **是**：一个独立的小型“召回包→软前缀”翻译器 `BundleIntegrator`（5–20M），输入 K=8×2048 的 bundle（以及可选的 raw_p/assoc/med 门控），输出 K'=8–16 个 2048 维软前缀向量，拼到冻结 Qwen prompt embeddings 前。
- **训练信号**：下游**利用/覆盖**——冻结 Qwen 在训练事实（stage_a/stage_b/natural 的 train split；**不读 eval probes/synth、不读 test**）上对 gold 回答的 token CE + gold-content coverage + 前缀-答案对齐（cos）正则；**不反传 Qwen**；不把该损失加到 fast 头（fast 头继续用 P2 目标，可冻结）。
- **何时做**：新召回头的显式文本 probes/synth 达标后，若 F_soft 仍显著弱于 F_text，再训 integrator；否则显式文本为主方案，integrator 仅留作表示对齐研究。

## 2. 结构（~6–9M 可训练）

```
bundle B ∈ R^{K×2048} (K=8, from P2RecallHead.bundle = Σ α_b E)
gates g ∈ R^K (可选: slot 总质量, raw_p max, med_gain mean; 3 维 -> 投影 512)
shared: slot = LayerNorm(B) -> Linear(2048, 512) -> GELU -> Linear(512, 512)   # 2.1M
slot self-attn: 2 层 TransformerEncoder(d_model=512, nhead=8, ffn=2048)       # ~6.3M (2×~3.1M)
out:   Linear(512, 2048) -> residual + B (or gated) -> 8×2048 prefix          # ~1.05M
total ≈ 8.5M (在 5–20M 内；也可减到 1 层 attn ~5.2M)
```
- 输出前缀可做 gain 学习（`g=σ(w)` init 使范数≈原始 E 的 1–2×）；不 clip；可选层间插入（layer 0 前缀足够先试）。
- 参数只是“翻译器”；Qwen 冻结；fast 头冻结（bundle 来自当前 selected/P4 头）；不新建 token 大表。

## 3. 训练（最小可行）

- 数据：train split 的事实行（stage_a 1800 + stage_b 1000 + natural 800；用其 `current`/`gold`/`aliases`/`fact`；与 eval probes/synth/fact_long 去重/不重叠；不读 eval）。每步 1–2 条（batch 1–2，Qwen 冻结前向 + 仅对前缀/答案 token 反传；前缀仅 8–16 token，激活显存可控；Qwen 不存梯度，只保留需要的前缀梯度——用 `inputs_embeds` 计算图，冻结 Qwen 参数）。
- 损失（示例）：
  ```
  L = CE(gold answer tokens | prefix + prompt)            # 下游利用（冻结 Qwen 的 CE；不是 fast 头 NLL）
    + 0.2·gold_content_coverage(生成/教师强制分布)           # 覆盖 fact/attr
    + 0.1·(1 - cos(mean prefix, mean gold answer embedding)) # 表示对齐（可选）
    + 0.05·||prefix|| 正则
  ```
  先教师强制 CE（便宜），再用短 greedy 生成验证；Qwen 梯度不进，只反传前缀/翻译器。
- 训练量/时间：Qwen 单进程；2400–3600 条 × 1–2 epoch；A100/4090 上 ~10–20min；本机 8GB 卡可能需 batch 1–2、~30–50min；**须等 root 给独立 Qwen 窗口**，不与 direct/其他 Qwen 并行；不训练 Qwen。
- 评估（与 `P2_DIRECT.md` 同协议/同题）：probes35+synth32；条件 C / A / F_text / F_shuf_text / O_text / **F_int**（integrator soft prefix）/ **F_int_shuf**（错历史 bundle 经 integrator）/ O_int；alias/strict/complete、D_shuf、模板率、eos；只与 F_soft 比较（不混入 fast 头指标）。
- 成功标准（建议）：F_int synth alias ≥ F_text−0.1（≥.74）、probes 相对 F_soft 至少明显提升（≥.15）且 D_shuf 显著；若达不到 → 结论“软前缀路径不值得，显式文本为主”，不硬推 integrator。

## 4. 风险/已知

- 前缀 8–16 token 信息容量远低于显式文本（F_text 8–10 词可含 "33岁/江慕陈"；soft prefix 需底座“解码”）；O_soft synth .844 说明 oracle 前缀可行，但 F_soft .125 是翻译/信息密度问题——integrator 正是补这个映射。
- Qwen 冻结 CE 属下游目标，与 fast 头目标分离；不把 integrator 损失回传 fast 头（避免污染召回校准/D_shuf），如需可后续单独冻结头微调。
- 显存：Qwen 5GB + integrator 0.1GB + 前缀激活 <1GB；batch 1–2；监控 peak<7.2GB、free virtual≥7GB。
- 时间线：**本次 P3 时间窗内未执行**（P3 新头未达标，优先报告缺口）；待 root 决定是否排期。

## 5. 与 P4 优先级

P4 首要仍是**召回头表示/数据**（multiplicity-aware 节点、长史/topic 训练数据、D_shuf 对比 + coverage、冥想选择性）；只有显式文本召回头在 probes 上提升（如 F_text probes ≥.3–.4、fact_cov/complete 改善）后，integrator 才有净收益评估的意义。当前 direct 结论：**显式文本 > 软前缀；先修召回，不先训 integrator**。
