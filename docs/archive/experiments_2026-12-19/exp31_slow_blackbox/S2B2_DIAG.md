# S2B2_DIAG — own 为何 warmth 反低于 shuf？prefix 强度 sweep / 替代路 / own−shuf 逐 prompt（2026-12-19 14:19–14:33；CPU 诊断 + 单 Qwen 仅 scale sweep；无 Qwen 训练/反传；未读 test；未改 product）

> **一句话：模型侧 own 与 shuf 完全对称（target norm 3.906 vs 3.898；style 对齐 .446 vs .448；off-style .213 vs .212；FiLM 幅度 6.83/9.37 vs 6.78/9.30；FiLM 消融两边同损 −.032）；zero 才是离群点（FiLM 2.2×、style 能量 .933、own−zero token cos .352）；训练 contrast hinge 用 **mean-token cos**，在 val 上 c_oz −.030 / c_osh .107 远低于 margin .6 → **hinge 实际不活跃**，own−shuf 高 flat cos 未被动到。判 own<shuf 的 warmth：8 prompts 中 5 tie / 3 shuf>own / 0 own>shuf（mean −.375，sign test p≈.125），单 judge、小样，且与 token cos 非单调；不能归因“FiLM/对比把 own 推离 warmth”；scale sweep 检验强度假设（见 §3）。own−shuf 逐 prompt 改进 = 把对比从 mean-token cos 改成 **flat-cos/per-slot cos** + 更大 margin + donor 选择（见 §4）。**

## 1. 诊断（`src/p4_own_shuf_diag.py` → `results/p2/run5_histfilm/p4_own_shuf_diag.json`；CPU 单线程；run5 ckpt；val 1200；仅缓存特征，不加载 Qwen）
> 代理定义：own = one-step(X_own, light_hist_own)；zero = one-step(X_current-only, hist=0)；shuf-proxy = one-step(donor row 的 z_ctx/z_cur/light_hist + target light_cur)（direct shuf 为 donor history + 同 current，缓存无同 current 的 Qwen 特征，故为近似；token 均 whitening(True)）。
| 量 | own | shuf | zero | 读法 |
|---|---:|---:|---:|---|
| z_style target norm（标准分空间） | **3.906** | donor **3.898** | — | **donor target 不更大/更强** |
| tvec norm（2048 方向，未归一） | 38.83 | 38.70 | — | 同上；own−donor z_style cos .065、tvec dir cos .093（方向不同但幅度同） |
| style_pred norm / own-vs-shuf | 2.968 | 2.976 | — | L2 4.00、cos .076（own≈zero 在 h 上；own-shuf 有差） |
| token 对齐 own target | **.446** | .053 | .043 | shuf 对齐 donor target **.448** → **对称** |
| FiLM 消融（γ=β=0）后对齐 | .478 | .479 | — | FiLM **两边同损 −.032**（own −.0322 / shuf −.0308） |
| style 子空间能量 / off-style | .787 / **.213** | .788 / **.212** | **.933 / .067** | own≈shuf；**zero 才是离群** |
| FiLM γ norm / β norm | 6.83 / 9.37 | 6.78 / 9.30 | **14.89 / 22.37** | own≈shuf；zero FiLM ≈2.2× |
| prefix flat cos（whitened） | own−shuf **.727**；own−zero **.352**；shuf−zero .352 | | | FiLM 把 zero 推远（own−zero .757→.352）；own−shuf .749→.727（略增分离） |
| hist-only（同 h，换 donor hist） | own vs shuf **.858** | | | 历史特征对 token 有中等影响 |
| contrast hinge proxy（mean-token cos） | c_oz **−.030** | c_osh **.107** | — | **margin .6 → 均不活跃**（训练末 contrast loss ~.07；训练时 hinge 用 batch mean-token cos，不是 flat cos） |
- **可证伪结论**：
  1. **不是 target 强度/范数**：own/donor target norm、tvec norm 几乎相同；不是“shuf 的 z_style 更强”。
  2. **不是 own 对齐更差/更噪**：own→own .446 = shuf→donor .448；off-style .213=.212；mean-token norm 相同 .4083；own 在模型侧不比 shuf 弱。
  3. **不是 FiLM 单边坑 own**：own/shuf FiLM 幅度同级；消融后双方对齐均 +.031；FiLM 主要把 zero 推远（zero FiLM 2.2×、能量 .933、own−zero .352）。**“FiLM 把 own 推离 warmth”不成立（至少不是 own 特有）**。
  4. **训练 contrast hinge 在 val 上不活跃**：c_oz −.030 / c_osh .107 << margin .6（mean-token cos 度量）；因此 **own−shuf 高 flat cos (.897) 未被 hinge 有效针对**；own−zero 从 .974→.552 更可能来自 FiLM/hist/center/style-target（不是 hinge）。→ 下轮把对比改为 **flat-cos 或 per-slot cos**（§4）。
  5. **judge own<shuf 的 warmth 是小样/不稳健**：8 prompts 配对 **5 tie、3 shuf>own、0 own>shuf**（prompt 2/6/7 各 −1；mean −.375；sign test 3 discordant 全负 p≈.125）；own warmth=2 仅 prompt2、=5 仅 prompt4；与 own−shuf token cos 非单调（cos .988 tie；.692 own −1；.971 own −1；.937 own −1）→ 不能排除 **单 judge/单次采样噪声 + 目标方向（z_style raw lowrank 含内容；own/donor 方向 cos .093，donor 方向可能恰好更“暖/更共情”）+ 回复长度/措辞**。需要 scale sweep（§3）、第二 judge、12–16 prompts、人评来区分。
  6. own content 保持略好（content 3.375 vs shuf/base 3.0；guard fact 1.0）；own 回复更长（143 vs 138.5；guard 22.8 vs 13.8）→ 长度是 judge 混杂，需在扩样时分层/回归控制。
- 与 judge 一致的只有：**own > zero**（warmth +.375、history_fit +.25；zero FiLM/能量离群）——zero 并不是“中性/更好”，它是被 FiLM 强推的离群 prefix。

## 2. 为什么 own−shuf 不是每 prompt ≤.90（4/8 >.90）
- 直接观测：per-prompt own−shuf token cos .692/.848/.871/.909/.937/.957/.971/.988（4/8 >.90；mean .897）；own−zero .484–.679（全 ≤.90）。
- 模型侧：hist 特征 H_own vs H_donor cos .040（L2 10.69，区分大）→ 信息足够；但 **hinge 用 mean-token cos，val 上 c_osh .107 远低于 .6 → 没有梯度去压 flat/per-slot cos**；且 shuf 的 donor 是“相邻 prompt 的 history 跨 prompt 复用”（direct 固定 `prompts[(i+5)%n]`），有的 donor 与 own 同主题/同风格 → target 方向接近（own−donor tvec dir cos 均值 .093，但逐 prompt 有高低）。
- 因此改进不是“信息不够”，而是 **对比目标度量不对（mean-token vs flat/slot）+ donor 选择未按难度/差异**。

## 3. Prefix 强度/方向 sweep（**单 Qwen，8 prompts；14:23 起；cap 96+句停；short guard 4；GLM-5.3 带 history**）
- 条件：`base`、`explicit_warm`、`own@1`、`own@0.25/0.5/1.5`（`--own-scales 0.25,0.5,1.5`；soft prefix = tokens × scale）、`shuf@1`、`zero@1`（跳过 random；8 prompts×8 条件=64 gens；输出 `results/p2/run5_histfilm/direct_scale/`；日志 `direct_run5_scale.log`）。
- 判据：若 own warmth 随 scale **单调升** → 强度不足（推理/训练可调 scale 或 token 学习率/幅度）；若 **单调降/在 .5–1 峰** → 过强（P4 推理 scale 或训练约束 token 幅度）；若 **平/乱** → 强度非主因，按方向/内容/judge 小样处理；同时看 history_fit/content/长度；`explicit_warm` 仍为正对照（应 6/8 左右 best warmth）。
- **结果（`direct_scale/`；8 prompts；单 Qwen；cap96+句停；GLM-5.3 带 history 盲评 8 候选 A–H；`judge_summary.json`）**：
  * 自动：长度 base 138.6 / own@1 143.0 / own@.25 136.0 / own@.5 149.4 / own@1.5 152.4 / shuf 138.5 / zero 152.1 / explicit_warm 152.2；eos 0–37.5%、post_trunc 62.5–100%（96 cap 仍常截断）；char-F1 vs base：own@1 .296 / own@.25 .318 / own@.5 .240 / own@1.5 .302（与 base 的差异随 scale 非单调，均远小于 shuf 的 .253 同级）；**prefix cos 不随 scale 变**（own−shuf .897、own−zero .552 为 token 间 cos，scale 不改）→ scale 只改幅度/强度。
  * 盲评均值（8 prompts；5 维）：
| 条件 | warmth | emo | history_fit | naturalness | content_pres |
|---|---:|---:|---:|---:|---:|
| base | **4.000** | 3.250 | 3.750 | **3.625** | 3.625 |
| own@0.25 | 3.250 | 3.000 | 3.500 | 3.125 | 3.125 |
| own@0.5 | 3.375 | 2.875 | 3.125 | 3.125 | 3.000 |
| **own@1.0** | **3.625** | 3.250 | 3.500 | 3.375 | 3.500 |
| own@1.5 | 3.250 | 3.125 | 3.375 | **2.750** | 3.125 |
| shuf@1 | 3.500 | 3.125 | 3.500 | 3.375 | 3.625 |
| zero@1 | 3.250 | 3.000 | 3.125 | 3.000 | 3.375 |
| **explicit_warm** | **4.625** | **4.375** | **3.875** | 3.000 | **3.750** |
  * **scale 对 own warmth 呈倒 U：.25=3.25 → .5=3.375 → 1.0=3.625（峰）→ 1.5=3.25**；emo .25=3.0→.5=2.875→1=3.25→1.5=3.125；naturalness 1.5 掉到 2.75；content 在 .5/1.5 掉到 3.0–3.125（仅 1.0 为 3.5）。→ **scale 1.0 已近最优；不是“强度不足”；1.5 过冲（naturalness/warmth 降、content 降）；<1 也不更好** → 若 P4 推理/训练调 scale，保持 1.0；不要靠调大 scale 救 own。
  * **own vs shuf 符号翻转**：本轮 8 候选 judge：own@1 warmth **3.625 > shuf 3.5（+0.125）**；上一轮 5 候选 judge：own 3.125 < shuf 3.5（−0.375）→ **两次同 8 prompts、同 judge 模型，仅候选集（5 vs 8）不同，own−shuf 从 −.375 变 +.125**；base 也从 3.25→4.0。→ **own<shuf 不稳健，不能作为结论**；稳健的是：**explicit_warm 仍最高（4.625；best_warmth 7/8，base 1/8；base 0；own 0）**，**base 的 warmth（4.0）≥ own/shuf**，zero 最弱（3.25）；slow own/shuf 都未超过 base；own@1 仅比 zero 高 .375、比 shuf 高 .125、**比 base 低 .375**。
  * best_history_fit：explicit_warm 3、base 2、shuf 2、own 1、其余 0；content_issue：minor 7 / major 1（prompt4 D 的 victim-blaming 文本；非 own 特有）。
  * **判读**：① scale sweep **不支持“own 强度过大/过小”**（1.0 峰；1.5 过冲；.25/.5 更差）；② **own<shuf 是 judge 小样/候选集不稳健的结果**（符号翻转），模型侧也对称；不能归因 FiLM/对比推离 warmth；③ **真正稳健的差距是：slow prefix（own/shuf）< base < explicit_warm**；explicit_warm 正对照成立（+0.625 over base；best 7/8）；④ own@1 的 history_fit 3.5 ≈ shuf 3.5/base 3.75，未显示历史贴合优势；⑤ 下轮优先 **flat-cos/per-slot 对比（own−shuf 逐 prompt ≤.90）+ 第二 judge/12–16 prompts/人评**；若 slow 始终不如 base/explicit_warm，**替代路（slow→硬 control token 或 1–2M 探针）需先证明净增益**，否则如实记“slow 前缀无增益、base/explicit_warm 已更强”。
- **资源/边界**：本轮单 Qwen 仅 8-prompt scale sweep（14:21–14:25 生成；summary 因 `random` 缺失 KeyError，已修 summary 用实际 conditions；**未重跑 Qwen**；GPU 已释放；之后 Qwen 窗口让给 fast，未再起本地 Qwen）；GLM judge 仅外部 API；人评 PENDING；未读 test、未改 product。

## 4. own−shuf 逐 prompt 改进方案（不改变 G2/G5/slot 边界）
1. **把对比 hinge 改用 flat-cos / per-slot cos**：`L_osh = mean(relu(cos_flat(own, shuf) − m))` 或 per-slot `mean_s relu(cos_s − m)`；m≈**0.85**（当前 flat .897，目标 ≤.90 且每 prompt ≤.90）；w 2–4；同时 `L_oz` 保持（flat 已 .552，可 m=.85/w 1 或只保）。**注意**：这会真正把 token 推离；需监控 style 对齐（own→own target 保持 ≥.44）与 off-style（≤.25）避免把 own 推噪；可加 **target 锚定**（own tokens 对 own tvec 的 cos 下限 / 重建）与 **per-slot 上限**（max slot cos ≤.85）。
2. **donor 选择按难度**：训练时选 donor 为 **H 距离最大 / target 方向最远** 的样本（而非随机），或 mixed（50% random + 50% hardest）；direct shuf 用固定 offset，评估时也试 donor 不同 offset（难度分层）。
3. **history 编码加强**：`hist_enc` 64→256；或 `light_hist` + **z_ctx 残差**（z_ctx−z_cur 的 history 敏感部分；需检查 zero 时置 0 的一致性）；FiLM 调制加在 h_ln 后（已）+ 可选 second FiLM on soft_head hidden；FiLM 幅度正则（防 zero 2.2× 离群/over-drive）。
4. **保留边界**：G2（style_head 不经过 FiLM/对比；目标 ≥.38；上轮 .3727 略低，可 λ_style 1.2–1.5/更多 epochs 或冻结 style_head 微调）；G5（h 不变；FiLM 只在 token 路径）；slot（whitening 后 mean/.max ≤.1/.5；run5 未重跑 p3_slot_whiten，需补）；slow_mod 6/6；G4 仍 FAIL/Pareto；content 外置；人评 8+16 PENDING；test 未读。
5. **验收**：per-prompt own−shuf flat cos 8/8 ≤.90；own−zero ≤.90；G2≥.38（或如实说明）、G5 PASS、slot 达标、slow_mod 6/6；GLM judge 8 prompts 不改差（own warmth 不低于 shuf 超过 .25；best warmth 至少 1–2/8 或与 base 平）；内容 guard fact 1.0/stop 1.0；**若 flat 对比把 own 推噪（align↓/off-style↑/judge 更差）→ 回滚 margin/w**，如实记负。

## 5. 替代路（先设计，不训练；不 8.5M transformer；不训练 Qwen）
### 5.1 slow → 硬 tone/控制 token（离散控制；与 soft prefix 对照）
- **思路**：把 h_slow/风格预测映射成 **少量显式控制 token/短提示**（如 2–4 个离散 tone 标签对应 2–4 组候选控制短语/特殊 token；直接拼到 system prompt），不走连续 soft tokens；让 2B 底座用其 **自然语言/硬 token 条件化能力**（explicit_warm 正对照已证明底座可被文本提示改变 warmth +.875）。
- **不手写 tone 词典训练目标**：控制短语/方向来自 **teacher 黑盒或 judge 黑盒**（explicit_warm/explicit_cold/中性 3 锚点，或 teacher 对同内容改写生成的 3–5 风格短句）；h_slow→classifier/回归用 train-only 缓存特征训练（小模型），推理映射到离散控制；也可用少量显式方向（暖/平/冷）做校准，不写词表规则。
- **最小实验**：8–12 prompts × {base, own-soft, hard-tone(h→tag→短语), explicit_warm, explicit_cold, shuf/zero-tag}；量化：控制命中率、warmth/emo/history_fit/content/judge best、长度/模板、guard fact；与 soft prefix 同 prompt/seed 配对；GLM-5.3 带 history + （可选）第二 judge/人评。**成本**：若用 teacher 生成控制短语/标签需 1 次外部 API/小 Qwen 窗口（不训练 Qwen）；推理与 base 同成本（无 prefix 长度风险）；CPU 小模型训练分钟级。
- **风险**：硬标签带宽低（只有 3–5 档）、预测错误直接变错语气；控制短语可能模板化/被底座当指令覆盖内容；需内容外置 guard（short fact + Δ vs base）；可能不如 explicit_warm（因为 slow 只是选择有限短语）。
- **与 integrator 区别**：离散、可解释、不训连续 prefix、不碰 Qwen 权重/激活；失败可归因（分类错 vs 短语无效 vs 底座不敏感）；integrator 是连续前缀适配器，需训练且必须超过 F_text/explicit。
### 5.2 1–2M gated cross-attn / FiLM 探针（仅条件满足才做）
- **前提**：run6 后 **每 prompt own−shuf/own−zero ≤.90**、style 对齐/off-style 不恶化、且需要 **连续前缀**（省 token/批量/低延迟/slow 与 fast 同前缀耦合）；否则不做。
- **最小结构**（冻结 Qwen；不训 Qwen）：soft tokens 6–8×2048 → 1 层 **gated cross-attn**（d=256，4 heads，~1.0–1.5M）或 **FiLM**（低秩 64–128 的 γ,β，<0.5M）；残差门控初值 0；输出 6–8×2048 前缀；训练仅 adapter（train-only）；**先做 1 步显存探针**（冻结 2B 对前缀反传激活；8GB 上目标峰值 <7.2GB，与 fast 同时需串行/空闲）；再 8-prompt 对照 {soft(no adapter), gated cross-attn, FiLM, explicit_warm}；judge + guard + 人评；**必须超过 explicit_warm 与 soft prefix 才有意义**。
- **成本/风险**：1–2h 实现+调参；8GB 显存风险（activation 反传）；过拟合（小数据）；若 F_text/explicit_warm 已够好，integrator 无净收益。**不首选 8.5M 2 层 Transformer**（8 槽+低维 slow 过参数化）。
- **决策**：本轮不做；先看 scale sweep + 第二 judge/人评 + run6 flat-cos 对比；若 prefix 稳定且 direct 显示 own 优/内容保持，再提 1–2M 探针。

## 6. 边界/状态（保持不变）
- **G4：FAIL（Pareto）**：tone denoise raw 79.5/8.0/ECE .0997（ECE 达标/high-conf<85）；Beta ECE .033/hi 50.2%；selective raw cov .795/acc .909、Beta cov .502/acc .965/ECE .002；无 raw≥85 & mid<10 & ECE≤.15；**content DEFERRED-TO-EXTERNAL**（h 无可学内容风险信号，与 G1-N 一致）；不靠 gain/clip、不假过。
- G1-N（bow_svd8 单族有效、PC1 弱；不宣称零泄漏）；G2 run5 PASS（ridge .3727 略低 .38 如实）；G5 PASS；slow_mod 6/6；slot whitening 层 mean .0001/max .0002（run5 未重跑 p3_slot_whiten → 待补）；integrator 暂缓；人评 P3d 16 + P4 8 条 **PENDING**；**不请求正式 direct、不读 test、不改 product**。
