# SLOW_FILM_MODULE — slow+FiLM 合并实验档（研究接口；**DEFAULT OFF / NOT ENABLED**；非产品；人评 PENDING；不读 test）

> 2026-12-19 17:20–17:58。用户口径：“slow 接入 film 试试；不要求提升，有更好，只要别有明显负面”；若 slow→FiLM 有用，就把 slow 和 FiLM 合成一个“语气/关系模块”，不再分开接。**本模块是实验档合并候选（experimental boundary signal），默认不启用、产品不动；不是“成功/像人/稳定净增益”结论。**
> **fast 严格分离**：fast = F1d + hybrid/v5，只给内容；**不接 slow、不碰本模块**；slow→fast 保持 **DORMANT**。旧软前缀/steering/hard token/alpha 等路径全部保留但 **DORMANT/NOT ENABLED**，不删除。v2 因 slow≈zero 被否、不并入；**v3a（L12+L16, 900 原回复）为当前合并候选 ckpt**。v3b（condition dropout+CFG）本轮未跑（时间盒；见 §7）。

## 1) 单一模块边界
```
slow 黑盒状态（exp31 slow_mod / h_slow 768 / c_slow）
        │  （仅语气/关系调制；不接 fast 场、不接召回头、不写内容）
        ▼
slow-conditioned FiLM adapter（v3a：L12 bottleneck64 + L16 bottleneck128；942,464 参数；β=0.25 残差）
        │  （冻结 Qwen3.5-2B 生成时 forward hook；Qwen 权重不更新）
        ▼
生成回复（tone/relationship 调制；内容仍由冻结 Qwen + 原 system/user/history 产生）
```
- **输入 slow 状态**：16 题/guard 的 **原版 slow 特征**：`extract_qwen_features::build_prompt_and_ids`（system + ≤8 轮 history + current，cap 256）→ Qwen final hidden：`z_cur=h[P−1]`、`z_ctx=mean(h[:P−1])` → `build_raw_features_from_prompt` light → `apply_input_prep`（run6 的 prep）→ run6 `run_cur_only`（768-d）→ `h_slow`；`c_slow` = ridge（cached-train 4000 拟合；**mu 3.968 / sd .778 / clamp [0.404, 6.587]**）；`z_c=(c−mu)/sd`（本轮 16 题原版：c 均值 4.156、z 均值 .241、范围 −1.19…+1.47）。
- **FiLM 条件**：`cond=[z_c, h_slow]`（769-d）。v3a **只消费 `[z_c, h_slow]`**；`style_pred / slow_mod` 六量/`z_ctx/z_cur` 当前不进 forward（接口保留，未来可用）。
- **反事实状态**：`film_zero`：c=mu（z=0），h 仍为原版 slow h；`film_high`：z=+1.5；`film_low`：z=−1.5；`film_slow`：z=z_c（原版）。
- **β 残差**：`h' = h + β·(h⊙γ(z,h_slow) + δ(z,h_slow))`（L12、L16 各一次）；**β=0.25**（v3a β 小测：β .25 len 142.8（1.01×base）/ .5 150.2（1.06×）/ 1.0 147.8（1.04×），均无套话；选最接近 base 的 .25）。
- **与 fast 的边界**：本模块**不**读取 fast 场/召回/内容头；`slow_mod` 六量是给 fast 整弦耦合的旧接口（`SLOW_MOD_INTERFACE.md`），**本模块未用**；fast 不调用本模块；slow→fast 仍 DORMANT。

## 2) 权重与开关
- ckpt：`results/f_tract_v2/film_v3a.pt`（schema `exp31_f_film_v3a`；`state_dicts.L12/L16`；layers [12,16]；bottlenecks [64,128]；dim 2048；c_dim 1；extra 768；c_mu/c_sd/clamp；v 方向）。
- 代码：`src/slow_film_module.py`（研究接口；无产品 import）。
  - `MODULE_DEFAULT_ENABLED = False`；`SlowFilmModule(enabled=False, ckpt=..., beta=0.25, layer=16)`；**`enabled` 必须显式 bool True 才生效**（仅实验脚本/实验分支）。
  - `load()`；`resolve_mode(requested="slow_film", fallback="base")` → **disabled 时返回 `base`**；`state_from_hslow(h_slow, c_slow, slow_mod=None)` → `[z_c,h_slow]`；`make_hooks(model, h_slow, c_slow, slow_mod=None, beta=None)` → 2 个 hooks（调用方必须 remove）；`info()` → 元数据/DORMANT 说明。
  - **fallback**：`base`（默认安全回退）→ `explicit_warm`（system prompt）→ `behavior3`（E1 行为码，见 `TONE_BAKEOFF_REPORT.md`）；fallback 由调用方选择，模块不自动切；**默认 off 时等价于 base**。
- 训练/评测脚本：`src/f_v3a_train.py`、`src/f_v3a_gen.py`、`src/f_v3a_packets.py`、`src/f_v3a_module_check.py`。
- 旧路径（保留、DORMANT）：soft prefix（B/S2b2）、teacher 方向 steering（B v2/F v2）、hard token、FiLM v1（`film_l16b`）、slow→α（`f_steer_slow.py`）；均不启用、不删除。

## 3) 训练（v3a；单 Qwen；不改 Qwen 权重）
- 数据：cached train **900 条原回复**（按 c_slow 四分位分层；原回复长度 12–100 字）；慢特征 = cached 原版 run6 h_slow + ridge c_slow；**单目标 slow-c**（无 oracle-c、无 teacher 回复）；c 标准化为 z。
- 结构：L12 `FiLM(z, h_slow)` bottleneck 64；L16 bottleneck 128；合计 **942,464 参数**（L12 ~315.5k + L16 ~627k；≤1.5M 上限）；identity 初始化（γ=0,β=0 起步，`FiLM` 见 `f_mem_probe.py`）。
- 损失：CE + **KL(base‖film) 1.5** + style MSE .3（target 1.39·z，L16 最后位置对 v 方向投影）+ expected-length 正则 λ .02（target 72 tokens；**实际 len_hat≈20–39，未达 target → 长度正则基本无效，如实记录**）。
- 优化：AdamW lr 5e-4；320 步；batch1/accum2；max_len 160；**训练 145.6s；peak 4.49GB**；生成 peak 3.89GB；Qwen 3.5-2B 全冻；无 LoRA/无 Qwen 权重更新；不读 test。
- 附加算力：每 token 2 个小 MLP（~0.94M 参数）→ 相对 Qwen 可忽略；显存增量仅 FiLM 参数+激活（<0.1GB 级；训练时 base forward 用于 KL，训练峰值 4.49GB 与 v2 4.33GB 同量级）。

## 4) 评测（同 16 题 + 4 guard；GLM-5.3 + doubao-seed-2.1 同一 7 候选盲包；带 history；非人评；`results/f_tract_v2/film_v3a_summary.json`）
候选：base / explicit_warm / explicit_cold / **film_slow / film_zero / film_high / film_low**。
| 指标 | base | explicit_warm | explicit_cold | **film_slow** | film_zero | film_high | film_low |
|---|---|---|---|---|---|---|---|
| GLM warmth / nat / content | 3.312 / 3.125 / 2.938 | 4.625 / 2.812 / 3.500 | 2.875 / 3.125 / 3.000 | **3.562 / 3.438 / 3.312** | 3.375 / 3.312 / 3.250 | 3.562 / 3.250 / 3.250 | 3.188 / 3.125 / 3.188 |
| Doubao warmth / nat / content | 3.500 / 3.000 / 3.125 | 4.250 / 2.562 / 3.312 | 3.250 / 3.250 / 2.938 | **3.750 / 3.312 / 3.500** | 3.688 / 3.312 / 3.500 | 3.688 / 3.312 / 3.312 | 3.562 / 3.125 / 3.250 |
- **B 无明显负面（相对 base，film_slow）**：warmth **+0.25 [−0.17,0.67]（6/7/3）** GLM、**+0.25 [−0.272,0.772]（6/7/3）** Doubao；emo **0.0 / +0.188**；nat **+0.312 / +0.312**；content **+0.375 / +0.375**；**无一维点估计为负**；长度 **145.8 vs 141.9（+2.7%）**；tieba **0.25**（base 0.375）；eos **0.188**（=base 0.188）、post_trunc .812；guard film_slow **fact 1.0 / digits 1.0 / eos 0.75（3/4，caveat）**、len 62.0、F1 .392；content_issue major GLM 1/16、Doubao 2/16（低；不增）；digits_kept_vs_base .938（1 题丢数字，caveat）→ **B 成立（无明显负面；小幅正向“有更好”）**。
- **A slow 参与（机制完整性，边界信号）**：
  * **film_slow − film_zero**：GLM warmth **+0.188 [−0.010,0.385]**（3 wins/13 ties/0 losses）；emo +0.188；nat +0.125；content +0.062；Doubao **+0.062 [−0.154,0.279]**（2/13/1）；emo +0.312；nat 0.0；content 0.0。
  * **film_slow − film_low**：GLM **+0.375 [−0.02,0.77]**（5/10/1）；Doubao **+0.188 [−0.134,0.509]**（5/9/2）；emo +0.188 / +0.25。
  * **film_high − film_low**：GLM **+0.375 [0.072,0.678]**（CI>0）/ Doubao +0.125 [−0.178,0.428]；emo +0.312 / +0.25。
  * **film_slow − film_high**：GLM 0.0 / Doubao +0.062（**slow≈high**；本轮 slow z 均值 .241，多落在 zero–high 之间；不是固定 warm：high 为 z=+1.5）。
  * **判读**：**slow 条件化有方向性/边界信号**：film_slow 在 warmth/emo 上高于 zero 与 low（GLM 对 zero 3 胜 0 负、CI 下界 −0.01 贴线；两 judge emo 同向正；slow−low +.375/+.188），且 film_slow≈film_high、高于 film_low；**但幅度小（+.06…+.19 vs zero）、CI 仍含 0（GLM 对 zero 贴线），不满足“严格 CI>0/稳定净增益”** → 记 **“slow→FiLM 有边界信号（experimental）”**，不称慢机制稳定生效；需 32+ prompts/多 seed/CFG 复核。
- **C 提升（加分项，不要求）**：film_slow 相对 base 在 warmth/emo/nat/content 全为 0 或小幅正（+.19…+.38），两 judge 同向；未超 explicit_warm（4.625/4.250 vs 3.562/3.750）且 explicit 的自然度更低（2.812/2.562）；**不要求赢 explicit**。

## 5) 判定（一句话）
**FiLM-slow（v3a）：无明显负面（B 成立）；slow 参与为边界信号（film_slow > zero/low 方向、GLM 对 zero 3/13/0 且 CI [−.01,.385] 贴线、slow≈high、high−low GLM CI>0；不满足严格 CI>0）；保留为 slow+FiLM 合并实验档候选（研究 flag 默认 off；产品不动；人评 PENDING），不称产品/成功/像人/稳定净增益。v2 因 slow≈zero 不并入、封存；v3b 未跑（见 §7）；旧接口仍 DORMANT。**

## 6) 接口核对（`src/f_v3a_module_check.py` → `results/f_tract_v2/slow_film_module_check.json`）
- 断言：`MODULE_DEFAULT_ENABLED=False`；`enabled=False` 时 `resolve_mode("slow_film")=="base"` 且 `make_hooks` 返回 `[]`；`enabled=True` 时 `resolve_mode=="slow_film"`、2 hooks。
- 生成核对：模块 `enabled=True` 在 4 题（0/3/7/13）+ 4 guard 上**逐字复现** `film_v3a` 的 `film_slow` 输出；`enabled=False` 复现 base（见结果 json：`tone_all_match` / `guard_all_match` / `disabled_base_match`）。
- 结论：**接口/hook/ckpt/β 与独立 FiLM-slow 评测一致、bug-free；默认 off 回退 base**；未接产品、未读 test、未训 Qwen。

## 7) 限制/未做/后续
- 16 prompts/单 seed；双 LLM judge 非人评（只作方向性）；GLM 对 zero 的 CI 下界 −0.010 贴线；无严格 CI>0；slow 实际 z 均值 .241（原版慢状态在高/零附近），high 与 slow 区分有限；β 只测 .25/.5/1（4 题）并取 .25；预期长度正则无效（len_hat 20–39，仍靠 KL+双层+900 数据使长度回 base）；guard film_slow eos 0.75（1/4）、digits_kept .938（1 题）；content_issue major 1–2/16（低）；c_slow 为 ridge/OOD（原版 slow 特征已用于 16 题与 guard，但 ridge val r .648）；未读 test/未改 product/未训 Qwen。
- **v3b（condition dropout 15% + classifier-free guidance，logits=base+w·(film−base)，w∈{.3,.5,.75,1}）未跑**：v3a 已满足放宽口径（无显著负面 + slow 边界信号），时间盒（~17:58）优先落盘模块/复核；若未来要证 slow 独立效应/提暖度，建议 v3b 一次（CFG 可保 base 长度/内容、放大 film−base 的 c 差异）+ 32+ prompts + 多 seed + 人评 100–150×3。
- **不启用/不产品**：默认 off；fast=F1d+hybrid/v5 只给内容、不接 slow；slow→fast 及旧软前缀/steering/hard token 仍 DORMANT；开源交接见 `OPEN_SOURCE_HANDOFF_SLOW.md`；失败/边界证据见 `F_V3_REPORT.md`、`F_V2_REPORT.md`、`TONE_BAKEOFF_REPORT.md`。

## 8) v3b 确认轮（18:00–18:05）→ **负结果，不采纳；推荐 ckpt/配置仍为 v3a（`film_v3a.pt`，β=.25，w 无 CFG）**
- **v3b**：v3a + 训练 c-dropout 15% + 推理 CFG `logits=base+w·(film−base)`（精确 logits 级；单 batch=2 forward 同时得 base/film；w=.3/.5/.75/1.0 先 4 题，w=1.0 全 16；`film_v3b.pt`、`film_v3b_summary.json`）。
- **结果**：B 仍成立且 **guard eos .75→1.0、长度 139.0（−2.1%）、tieba .25、major 2/16**；但 **A 更弱**：film_slow−zero warmth **+.062 [−.060,.185]（1/15/0）GLM / +.062（3/11/2）Doubao**（v3a 为 +.188 [−.010,.385] 3/13/0 / +.062 2/13/1）；film_slow−low +.188/+ .062；**slow < high**（GLM −.062、Doubao −.188），**high（z=+1.5）才偏暖**（vs base +.125/+ .312、nat +.5/+ .562、content +.312/+ .625）→ **slow≈zero/low，slow 未参与**；v3b 不满足 A → **不采纳**。
- **当前推荐不变**：`film_v3a.pt` + β=.25 + **无 CFG**（默认 off；`MODULE_DEFAULT_ENABLED=False`）；`film_v3b.pt` 保留为负结果，**不要**作为合并候选；v3b 下 `slow_film_module` 不自动加载（模块仍只校验 `exp31_f_film_v3a` schema）。**不再开新变体**；若未来再试：CFG 中间 w（.3/.5/.75）全 16 题 + 先证 c 条件化（如 c-dropout 0%/10% 对照、更强 c 目标/高 z 状态），并 32+ prompts/多 seed/人评 100–150×3；否则封存边界记录。
- **v3b 负因（给 root/后来者）**：CFG 没有强化 slow，反而让 **high（z=+1.5）成为“更暖/更自然”的那头**，slow 更靠 zero/low——film_slow−high GLM nat **−.312 [−.608,−.017]**、content −.375 [−.77,.02]，Doubao warmth −.188/nat −.312/content −.312；slow−zero 两 judge 均仅 +.062（GLM 1/15/0）；high−low 两 judge +.25 CI 含 0（v3a GLM 曾 CI>0）；C 也不如 v3a（v3a slow−base warmth +.25/+ .25、nat +.31/+ .31、content +.375/+ .375；v3b 仅 +.062/+ .125、emo −.125 both）。B 仅部分好：guard fact/eos/digits 全 1.0（修掉 v3a eos .75）、长度 139.0（−2.1%）、tieba .25；但 emo −.125 both、content −.062/+ .312、auto digits_kept .938（1 题）。**CFG 实现/显存/延迟实测**：单次 batch=2 forward（row0=base 无 hook、row1=film 双 hook；KV cache batch2；逐 token argmax）同时得 base/film logits（**精确 logits 级，非近似**）；训练 127.9s、peak **4.493GB**；生成 16 题×4 条件+4 guard×4=80 条 287.6s（**≈3.6s/条**）、peak **3.969GB**；w-test 4 题×4 w=16 条另跑（未单独计时，约 1min 级）；v3a 生成同规模 377.2s（≈4.7s/条）→ CFG 批量实现未增加显存/延迟反而更快（batch2 摊薄）。base/film logits 均真实可得（w=0 即 base；w=1 即 film；未用 logit 近似）。
