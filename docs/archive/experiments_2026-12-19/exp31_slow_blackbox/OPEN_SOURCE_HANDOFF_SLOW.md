# OPEN_SOURCE_HANDOFF_SLOW — slow 部分（交 root 汇总；2026-12-19 17:58；**研究接口，默认 off；非产品；不读 test；人评 PENDING**）

> 用户定调（17:02/17:05/17:20/17:22/17:26）：保留所有 slow→语气/→fast 接入路径但**不启用**，开源时写清为什么失败、交给更强 AI 完善；R&D 继续、不产品化。**fast 与 slow 严格分离**：fast=F1d+hybrid/v5 **只给内容、不接 slow**；slow→fast **DORMANT**；slow+FiLM（v3a）为**实验档合并候选（研究 flag 默认 off）**；其余旧接口保留且 DORMANT。
> 证据链：`F_TRACT_REPORT.md`（FiLM v1 + slow→fast probe）、`F_V2_REPORT.md`（slow→α steering）、`TONE_BAKEOFF_REPORT.md`（E1 淘汰赛）、`F_V3_REPORT.md`（FiLM v2/v3a）、`SLOW_FILM_MODULE.md`（合并模块）、`SLOW_MOD_INTERFACE.md`、`S2B2_FINAL`/`B_TRACT`/`P3_REPORT`/`P4_PLAN`/`STATUS.md`、`results/**`。本文件只列 slow 部分；fast 部分见 `experiments/exp30_fast_field_recall/OPEN_SOURCE_HANDOFF_FAST.md`（root 汇总时可把本文件并入 `docs/design/OPEN_SOURCE_HANDOFF_*`）。

## 0) 当前状态一览（一句话/route）
| 路线 | 结果 | 状态 |
|---|---|---|
| 1. prior soft prefix（slow→soft tokens→prefix） | 不可用：prefix own−shuf cos .973→.952，own−zero .974；8 题盲评 own 不优于 shuf/base（warmth 3.125 vs 3.5/3.25）；截断严重 | **DORMANT / 失败** |
| 2. teacher 方向 steering（B v2） | α.5 warmth 3.688（GLM）/3.625（Doubao）vs base 3.375/3.312（+0.31，弱正）；α.75/1 有暖度但 content/nat 掉；best_warmth explicit 10/16 与 12/16，steer 4/16 与 ~?；**固定 α 有效但弱，α 无 slow 驱动** | **DORMANT / 固定方向有限有效** |
| 3. hard token（B/S2b2 硬码） | 无净增益/内容风险（见 B_TRACT/P4_PLAN）；未采用 | **DORMANT** |
| 4. FiLM v1（L16, bottleneck64, 500 对，teacher 输出） | film_slow 3.188/3.375 < base 3.312/3.875；长度 106–115 vs 141.9（−27…−36 字）、tieba 0、更建议化；content 降（Doubao −.812）；slow≈oracle（−.062/.062）→ 学成“更短/更克制/建议化”，不是暖度；不采用 | **DORMANT / 失败** |
| 5. FiLM v2（L16, bottleneck128, 600 原回复, slow-c, KL1.5） | 无明显负面（边界）但 **slow≈zero**（film_slow−zero GLM −.188 [−.555,.18]/Doubao 0.0；content 对 zero −.375 [−.678,−.072]）；满强度严重缩长（β=1 len 42% base；β=.25 才 −8.6%）；不并入 | **封存 / 失败（仅作对照）** |
| 6. **FiLM v3a（L12+L16, bottleneck64+128, 900 原回复, slow-c, KL1.5, β=.25）** | **无明显负面**（vs base：warmth +.25 两 judge、nat +.312、content +.375、emo 0/+ .188、长度 +2.7%、tieba .25≤.375、major 1–2/16、guard fact/digits 1.0、eos .75 caveat）；**slow 参与=边界信号**（slow−zero GLM +.188 [−.010,.385] 3/13/0、Doubao +.062 2/13/1；slow−low +.375/+.188；high−low GLM +.375 [.072,.678] CI>0；slow≈high）；**不严格 CI>0、幅度小** | **实验档 slow+FiLM 合并候选（默认 off；研究 flag；产品不动；人评 PENDING）** |
| 7. slow→α steering（F v2） | α=c_slow 连续映射 .10–.60（OOD f_hslow，mean .425）；slow_alpha−base warmth +.375 [−.158,.908]/+.188 [−.438,.813]；high−low GLM +.375/Doubao 0；远低 explicit；content CI 宽；**无显著净增益** | **DORMANT / 边界** |
| 8. slow→α（E1 原版 slow 特征，α .10–.80，mean .366） | slow_alpha−base warmth **+.125 [−.270,.520]（两 judge 4/9/3）**，低于固定 α.5（GLM +.312）；**原版 slow 特征下效应更小 → OOD 近似高估**；无增量 | **DORMANT / 无净增益** |
| 9. slow→fast（`slow_mod` 六量/整弦耦合） | fast 接入 slow 未显示作用（见 exp30 handoff/lead 汇总）；slow_mod 各量可测但生成/场收益未证；**不接 fast** | **DORMANT（明确不启用；fast 只做内容）** |
| 10. E1 行为码（非 slow） | **behavior3**（不评判/复述/不主动建议）nat +.75 [.26,1.24]/+.688 [.19,1.185]、content +1.125 [.483,1.767]/+1.0 [.22,1.78]、hist best 7/16 两 judge，但 warmth 0/−.062、emo −.688；B1 过短（69.8，−51%）、B2 tieba .75；explicit 暖度上界（+0.94/+0.81）但 nat −.69/−.19 | **fallback 候选（非 slow）** |

## 1) 每条路线的失败根因（尽量给证据）
- **soft prefix**：soft tokens 范数/信息保留不足、与文本 embedding 分布差距（后续 h 插值 cos .9976、norm ~0.5%）；prefix 不可见且无内容约束；训练 500 对/样本少；输出截断与内容丢失；→ 不能承载可辨的慢状态语气。
- **teacher 方向 steering**：方向 v 是固定“暖度轴”，与 slow c 无因果绑定；α 映射为启发式；α.5 只 +.31；高 α 伤 content/nat/长度；**固定 α 与 slow 无差** → 是固定暖度旋钮，不是 slow 驱动。
- **hard token**：tone 硬码在自由生成下与内容冲突、易触发模板/内容损；无稳定净增益。
- **FiLM v1**：训练目标（teacher 输出 + c + h_slow）使 FiLM 学到“更短/更克制/建议化”的整体风格，而不是“c→暖度”的条件化；bottleneck64/500 对容量不足；slow≈oracle 说明条件几乎被忽略；长文本/重点内容丢失。
- **FiLM v2**：只升 L16、600 原回复、bottleneck128；KL1.5 仍未能阻止满强度缩长（原回复短于 base 生成）；slow c ≈ zero（z mean .24，c 为近似/OOD；c 与 h_slow 条件被压扁/忽略）→ 无 slow 驱动；content 对 zero 反而低。
- **FiLM v3a**：双层+900 原回复使长度/内容/nat 回到 base（B 成立），slow 方向变正（slow−zero +.188/+ .062；slow−low +.375/+ .188；high−low GLM CI>0）；但 **slow 实际 z 集中在 .24（高/零附近）**、β=.25 弱、预期长度正则无效、16 题/单 seed 功效低 → 仅边界信号，不能宣称稳定机制。
- **slow→α**：c_slow 由 ridge 从 h_slow 读出（val r .648）但被压扁（方差小）；α 范围窄（.10–.60/.80）、单 seed；OOD 特征（f_hslow 简化 prompt）使 F v2 效应（+.375/+.188）大于原版特征（+.125/+.125）→ OOD 高估；α.5 固定本身已接近上限；无净增量。
- **slow→fast**：`slow_mod` 六量在 P1 可测（quiet/med 差 6/6），但接入 fast 场/召回未证 headroom（lead/exp30 汇总：fast 接入 slow 没用）；h→内容残差可学性/headroom 未先证；**保持 DORMANT**。
- **共同根因**：① 冻结 Qwen 上“语气”是全局风格而非可加条件；无条件/弱条件 FiLM 易学成“短/建议/克制”整体偏移；② c_slow 是慢状态到暖度的压缩读出，方差小且 OOD；③ 16 题、单 seed、双 LLM judge 功效低，explicit 强而自然度有代价，单 judge/16 只作方向性；④ 人评 100–150×3 缺位；⑤ teacher/原回复长度与 base 生成长度失配（FiLM 短化根因）；⑥ 内容保护（KL/长度/内容正则）与暖度条件化互相拉扯；⑦ 只做 tone 轴、未做行为码/关系状态联合。

## 2) 已验证 vs 未验证
- **已验证（可复现）**：h_slow 有信息（cached val style_pred r .63/R² .387；ridge r .648/R² .413；teacher warm−cold .931）；frozen Qwen 显存（单 Qwen peak 3.9–4.5GB；8GB 卡可跑）；FiLM hook/identity/参数/训练/生成可复现；v3a 合并模块接口逐字复现（4 题+4 guard；disabled→base）；E1 行为码差异显著（B3 nat/content/hist；explicit 暖度上界+nat 代价）；slow→α 的 OOD vs 原版差异；v2 满强度缩长；FiLM v1/v2 失败；**未读 test/未改 product/未训 Qwen**。
- **未验证/不可宣称**：slow→FiLM 稳定净增益/严格 CI>0 慢机制；v3a 的 32+ prompts/多 seed 复现；CFG/condition dropout（v3b 未跑）；原版 slow 特征下 FiLM（v3a 用原版慢特征 16 题+guard；训练用 cached 原版）；人评；产品收益；fast 场收益；长对话/多轮/真实场景；安全对齐/危机场景（仅 guard 4 短事实）；slow→fast。
- **禁止表述**：“像人/成功/产品可用/稳定慢驱动/净增益”；单 LLM judge/16 只作方向性。

## 3) 坑（给后来者）
1. **OOD slow 特征**：`f_hslow`（简化 prompt）会把 slow→α 效应放大（旧 +.375/+.188 vs 原版 +.125/+.125）；必须用 `SLOW_MOD_INTERFACE` 原版特征（system+≤8 history+current → Qwen final hidden → z_cur/z_ctx → light → run6 → ridge）。
2. **c_slow 尺度**：cached train mean 3.968/sd .778（teacher source mean −3.18 是另一尺度）；clamp train q01–q99；不要混用。
3. **条件被忽略/压扁**：FiLM v1 slow≈oracle；v2 slow≈zero（content 对 zero 甚至 −.375）；FiLM 条件 c 的实际 z 均值 .24 → 高/零附近；必须做 **slow vs zero/cold/high/low 反事实**，不然只会看到“整体风格略变”。
4. **FiLM 伤内容/变短**：训练原回复平均短于 base 生成 → 满强度（β=1）长度仅 base 42%（v2）；β=.25 才压回；根因不是 KL 不足，而是训练目标长度分布失配；v3a 双层+900 原回复+β .25 才回到 +2.7%；**长度正则在 expected-length 公式下 target 72 > 可表达长度（len_hat 20–39）→ 无效**，需改用可表达目标/显式长度奖励/CFG。
5. **explicit_warm 强但自然度代价**：暖度 +0.81…+0.94 显著，但 nat −.69（GLM）/−.19（Doubao）；是上界非默认；行为码 B3 自然/内容/历史最好但无暖度（emo 负）。
6. **慢状态读出被压扁**：h_slow 有信息但 slow_mod/c_slow 方差小；per-item 短历史（≤8 轮）慢状态范围窄（z −1.19…+1.47，mean .24）；guard slow c 低 → α=.10；先扩历史/剂量/题量再判机制。
7. **16 题双 judge 欠功效**：CI 宽（content ±.7）；单 judge 只方向性；多 judge 同盲包才可比；别跨 packet 硬比均值（base/explicit 会漂移）；先 32–64 题/多 seed/预注册 C/S，再上人评 100–150×3。
8. **M/C/S + H/U**：本轮只 M/C/S（tone/内容/长度/guard）局部；H（helpfulness）/U（不当内容/安全）只 guard 4 条，不能当全面安全评估；人评缺位。
9. **环境/工程坑**：Qwen 单卡 8GB 须串行；`torch.load(weights_only=False)`；`float(np.array)` deprecation；模块 FiLM 需 `.to(device)`；长 prompt（7–9 候选×8 题）GLM 易把 token 全花在 reasoning → 截断/超时（用 7 候选、maxTokens 16–24k、提示“不写推理”；9 候选曾失败）；doubao 7 候选×8 题约 200–280s；评测用同一 7 候选盲包给两 judge 可比。
10. **默认 off/产品不动**：任何研究实验不得接 product/fast 默认；不要为了“接口完整”开产品开关；保留失败记录与 DORMANT 标注；Qwen 用完释放。

## 4) 给更强 AI 的下一步（按优先级）
1. **先证 slow 独立效应（严格）**：用 `SLOW_MOD_INTERFACE` 原版 slow 特征重算 c_slow（非 OOD）；32–64 题（分层/配对）、多 seed（≥3）、预注册“slow vs zero/cold/low”主检验（配对 bootstrap CI + 两 judge 同向/≥1 CI>0；C 非劣下界 ≥−δ）；再上人评 100–150×3（盲、平衡顺序、Krippendorff α）。
2. **CFG + condition dropout（v3b）**：训练 c 10–20% dropout→0；推理 `logits=base+w·(film−base)`，w∈{.3,.5,.75,1} 小网格；目标：保 base 长度/内容/自然度、放大 slow−zero 差异；这是“负面对小+slow 驱动”最聚焦的一步（本轮时间盒未跑）。
3. **行为码集 + slow 联合**：B3（不评判/复述/不主动建议）在 nat/content/hist 显著优，但不加暖度；可把行为码作为 fallback/系统提示，slow+FiLM 仅做“暖度/关系”微调；或把 slow 状态映射为行为型硬指令（24–32 条行为指令/软 top-2），不靠形容词/抱抱；先小规模 E1 式淘汰赛。
4. **训练目标/长度**：用 base 长度的原回复或长度条件；显式长度奖励/DPO/偏好对（warmth 由 judge 偏好）；更强内容 KL/内容门控（只放行语气 token）；bottleneck/低秩 gate 容量权衡；L12+L16 已是 v3a 基线。
5. **slow→fast 新切片**：若再试，先证 headroom（h→残差/内容改进）与 per-item 短历史；低秩 q/k + per-slot gate；fast 只做内容、slow 只做语气/关系；不要把 slow 接进 fast 场/召回头（当前 DORMANT）。
6. **评测/伦理**：预注册、人评、危机/安全、多语言/长对话；不读 test 直到冻结协议；G4 仍 FAIL/Pareto + content DEFERRED-TO-EXTERNAL 的边界如实保留；开源说明哪些是失败/边界/实验候选。

## 5) 当前可交付（供 root 汇总）
- **实验档 slow+FiLM 合并候选**：`SLOW_FILM_MODULE.md`；ckpt `results/f_tract_v2/film_v3a.pt`；接口 `src/slow_film_module.py`（默认 off）；核对 `results/f_tract_v2/slow_film_module_check.json`（tone/guard/disabled 全 true）；评测 `film_v3a_summary.json`；训练 `f_v3a_train.json`。**不产品/默认 off/人评 PENDING**。
- **非 slow fallback**：behavior3（E1 最优自然/内容/历史；无暖度）；explicit_warm 仅作暖度上界与 guard 对照；base 安全默认。
- **失败/封存/休眠**：FiLM v1/v2、soft prefix、hard token、slow→α、slow→fast；证据见各报告与 `results/**`。
- 人评 16 条 PENDING；test 未读；product 未改；Qwen 已释放。

## 6) 追加：FiLM v3b（c-dropout 15% + CFG；18:00–18:05）负结果 → 仍以 v3a 为唯一实验档候选
- **做法**：v3a + **c-dropout 15%**（z→0，h_slow 保留）+ **精确 logits 级 CFG** `logits=base+w·(film−base)`；单次 batch=2 forward 同时得 base（row0）/film（row1）logits + KV cache；w=.3/.5/.75/1.0 先 4 题（长度 131.8/116.8/126.8/143.8；tieba .25/.25/0/0；F1 .344/.287/.275/.231）→ **w=1.0 全 16 题** + guard；`film_v3b.pt`（942k；训练 127.9s；生成 287.6s；peak 3.97–4.49GB）。
- **结果（GLM/Doubao，同 7 候选盲包全 16）**：film_slow 3.438/3.688（base 3.375/3.562、explicit 4.812/4.375、zero 3.375/3.625、high **3.500/3.875**、low 3.250/3.625）；**B 成立**（film_slow−base：warmth +.062 [−.219,.344]/+.125 [−.408,.658]、nat +.188/+ .25、content −.062/+ .312、emo −.125、长度 139.0 **−2.1%**、tieba .25、major 2/16；**guard film_slow fact/eos/digits 全 1.0** → v3a eos .75 修掉；digits_kept .938 仍 1 题）；**A 更弱**：film_slow−zero **+.062 [−.060,.185]（1/15/0）/+.062 [−.219,.344]（3/11/2）**；slow−low +.188/+ .062；**slow−high −.062 [−.279,.154]/−.188 [−.509,.134]**；high−low +.25；**film_high−base +.125/+ .312、nat +.5/+ .562、content +.312/+ .625** → 只有 high（z=+1.5）偏暖/自然；**slow≈zero/low，slow 未参与**。
- **判定**：**v3b 负结果/不采纳；保留 v3a（`film_v3a.pt`，β=.25，无 CFG）为唯一 slow+FiLM 实验档候选（默认 off；产品不动；人评 PENDING；不称成功/稳定净增益/严格 CI>0）**；不再开新变体。v3b 负证据保留（`film_v3b*`、`judge_v3b_*`、`film_v3b_summary.json`；`F_V3_REPORT.md` §6）。
- **给后来者的提示**：c-dropout 可能削弱 c 条件化（high 仍有效、slow 弱）；w=1.0 接近纯 film 未保留 base 混合；CFG 中间 w（.3/.5/.75）只 4 题小测；若续：先证 c 条件化（0%/10%/15% dropout 对照、更强 c 目标、高 z 状态/更宽慢状态分布）、CFG 全 16 小网格、32+ prompts/多 seed/人评 100–150×3；否则把 slow+FiLM 记为“无明显负面但 slow 参与不达严格标准”的边界/失败记录。
