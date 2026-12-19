# 整合器：按需，不是必须（2026-12-19 用户口径）

用户 15:52：多轮实验得出的可行方案比最初设想更准确；**如果发现底座对这几部分给的 token 整合能力不够，可以再训一个整合器，按需不是必须**。

## 定位

- 整合器（integrator）是 **备选接口层**，不是既定路线、不是产品必需。
- 目标：仅当“内容/状态已经给对，但底座用不起来”被证实是瓶颈时，才用一个**独立冻结底座/冻结 fast/冻结 slow** 的小适配器去桥接；不替代 fast 召回、不替代 slow 状态、不靠它生成内容或决定事实。
- 不训练 Qwen 权重、不做 LoRA；不把 integrator 的 NLL 回灌 fast/slow（保持职责分离）；封存 test 不读；产品先不动。

## 触发条件（同时满足才立项，先小后大）

1. **内容侧**：召回包已包含正确事实/实体（own bundle 覆盖足够、非错历史），但底座在 **plain 显式文本** 下仍拒答/不用/答错（adoption gap；例如 probes 有 fact 却拒答、F_text 远低于 oracle/A）——且已尝试显式渲染/fact-first/两段式协议后仍存在。
2. **状态/语气侧**：slow 状态或其连续控制已在机制上可分辨（如 teacher 方向 AUC、prefix/steering/FiLM 可产生可测差异），但冻结底座对软前缀/连续调制不响应，导致 slow 净增益不成立。
3. **不是召回/覆盖问题**：不能把“recall 没召回到”误当“底座不会整合”；召回覆盖/guard 的缺口先由 fast/协议/外置 guard 修。

## 最小实验顺序（若触发）

1. **1–2M gated cross-attn / FiLM / Perceiver-resampler 探针**：输入=fast 召回包 + slow state（或 FiLM 控制），输出 prefix/层间调制；frozen Qwen/fast/slow；先 1 步显存探针；8GB 内做不了就停，不硬上。
2. 参照已知证据：显式文本在 synth 已到 .906/.9375（≈/超 A .875），oracle O_text .657 vs A .743；软前缀 F_soft .125 弱；FiLM pilot 在试。**如果显式文本/hybrid-v4 已够用，不训 integrator。**
3. 只有 1–2M 探针证明“内容/状态已给对但底座不用”的净增益，才考虑更大（原 8.5M 方案后置；不做 8.5M 默认）。

## 评估与边界

- 同协议对照 F_text / hybrid 协议 / explicit_warm / base/cold；报内容保持、D_shuf、长度/截断/模板、guard 误杀、人评（PENDING）；不读 test；不改 product。
- 当前（2026-12-19 15:52）**未训练任何 integrator**；slow→fast 耦合 A/B 与 slow FiLM pilot 正在进行；fast 实验档 F1d/hybrid-v4；slow 软前缀/B/steering 均无净增益；G4 FAIL/Pareto、content 外置、人评 PENDING。
- 结论：**整合器按需，不是必须；先看 slow→fast 与 FiLM 结果和显式文本整合天花板，再决定是否立项。**
