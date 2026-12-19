# exp31_slow_blackbox — P1：黑盒慢状态 + 慢涨落 + soft gates + soft-token 对齐接口

> 2026-12-19 12:06–12:20；**P1 已完成并落盘；CPU-only，不训 MLP、不加载 Qwen、不用手写 tone/策略标签、不改 product、不删数据、不读封存 test。**
> 依据：`docs/design/TRAINING_OBJECTIVES_FAST_SLOW.yaml`（P1 + `soft_gate_polarization`）、`SLOW_BLACKBOX_AND_ALIGNMENT.md`、`ARCHITECTURE_ROLES.md`。旧 `exp31_slow_affect` 手写标签方案已 SUPERSEDED，未用于开训。
> **完整机制/数字/负结果见 [`P1_MECHANISMS.md`](P1_MECHANISMS.md)**；状态/命令见 [`STATUS.md`](STATUS.md)、[`PLAN.md`](PLAN.md)。
> **欠账清单（用户 12:20 + YAML `P1.known_gaps_from_prior_rounds` + `user_reminder_12_20_string_gaps`）见 `P1_MECHANISMS.md` §6**：①–⑧ 逐项列“已覆盖/部分/PENDING”+证据+数字；补测见 §2.9（事件强度对比、多 τ 惯性/衰减 `results/p1_gaps_extra.json`）、§2.10（slow_mod 六量 `results/p1_slow_mod.json`）与 §2.8（current-only/history-mean 特征基线）。**P2 准备见 [`P2_PLAN.md`](P2_PLAN.md)（已写）与 `src/extract_qwen_features.py`（已写+dry-run；未加载 Qwen）。**
> **P2 尝试 1（12:25–12:55）结果：负结果/未通过门禁（G1 FAIL、G4 FAIL；G2 仅 raw-lowrank run1 PASS；G5 PASS；direct/test 未跑）→ 详见 [`P2_REPORT.md`](P2_REPORT.md)。** 关键：exp28 context 格式 bug（首轮 kept_history=0）已修并归档 nohistory_BUG；408.7s 抽取 4k/1.2k 轮，peak 4.18GB；残差 style 不可学（ceiling val R²<0），raw lowrank style 可学但 G1 不过；raw gate 未校准；slot 部分塌缩；**不宣称泄漏已修**。
> **P2b/P3 CPU 反调（12:51–13:05）→ 详见 [`P3_REPORT.md`](P3_REPORT.md)：仍未过 G1+G2+G4；不请求 direct/test。** run2_slotorth：G2 仍 PASS，slot **mean cos .117→.027** 但 **max .996 未修**；gate 新目标 tone raw_pre **76.58%/8.25%**（进展，未到 85%；Platt 校准 vs 两极 tradeoff，ECE .042 vs high-conf 7.08%）；content gate 目标无信号（线性探针 .535）；**G1 正对照全失败 → G1-C 不可判**（此前“full≈chance=无泄漏”读法过强，已修正）；CPU/G1 校准均 CPU，run2 小模型 GPU ~55s <1GB 已释放，未加载 Qwen。
> **第二轮 CPU（13:00–13:08，`P3_REPORT.md` §8）**：内容标签修复（唯一有效 **bow_svd8**，z_reply 正对照 R² .3315）；G1（bow_svd8）full R² 负/≤chance、无泄漏证据但严格 ΔCI 3 项未过 → **G1-C**；**slot 度量更正**：P2 的 slot cos 为跨样本混算；同一样本 6 槽：run1 .970/.991 → run2 **.130/.349**（max 已≤.5）→ **Gram whitening**（post-hoc）**.0001/.0002**；tone 小网格最佳 raw_pre 66.08%/14.42%（full-batch 76.58%/8.25% 更好但均未达 85）；content Δbow_svd8 对 h 探针 .486≈chance→**目标不可学**；**G4 FAIL、不请求 direct、test 未读、未加载 Qwen**。
> **第三轮（13:04–13:10，`P3_REPORT.md` §9；GPU 仅小模型/gate，与 fast Qwen 并存 ~5.4GB；未加载 Qwen/未读 test/未跑 direct）**：**G1-N（no leak evidence under noise-floor）**：5-fold dialogue CV（123 dialogues/5200 rows）；valid label **bow_svd8**（full R² −.0498/−.0971；shuf/cur 负；floor .05；leak_evidence 全 False）；PC1 工具弱（z_reply acc .7175/.6233）仅诊断；仅 1 族有效标签，不宣称零泄漏。**G4 FAIL（Pareto）**：full-batch tone raw_pre **86.75%/5.75%**（m4/mid2/s1800）& **85.58%/5.25%**（m4/mid3/s900）两极达标但 ECE .203–.223；温度约束 67–74%/ECE .15–.18；无 ECE≤.12 配置；content 5 候选 h 探针全 ≤chance→目标不可学。**slot whitening 合入 soft_tokens + readout 闭式重训**：pre .1302/.3492 → post **.0001/.0002**；readout refit val R² **.3914**（.2578→.3953→.3914）；G2 不变。**仍不请求 direct；不读 test。**
> **P3d（13:18–13:36，[`P3D_REPORT.md`](P3D_REPORT.md)）**：G4 tone 校准（soft-ECE/Brier/margin/mid 7 组 GPU）→ raw 两极 89.25/3.92（ECE .233）或 86.75/5.67（.221）；温度校准 ECE~.15 时 high-conf 64–67%；无 ≥85/<10/ECE≤.15 → **G4 FAIL（Pareto）**；content 目标不可学 → **deferred-to-external**。**探索性 direct（非门禁/非成功）**：24 条 held-out × base/own/shuf/zero/random/explicit_warm + 8 反事实 + 16 fact guard；单 Qwen greedy/eos/max_new64；**prefix own−shuf cos .973**、**截断严重（eos 0–8.3%）**；4-prompt 外部盲评子集 own **不优于** base/shuf/zero（warmth 3.25 vs base 3.75/shuf 3.5）；content guard fact_hit 全 .0625（不可判）；人评 16 条 **PENDING**；**无清晰慢前缀语气效果（偏负）**；不请求正式 direct、不读 test。
> **P4 首轮（13:41–13:57，[`P4_PLAN.md`](P4_PLAN.md) + `P3D_REPORT.md` §4；scout 已读）**：**prefix 诊断**：h own−zero cos .9888→.9868（历史效应弱）、h own−shuf(seq) .263→.231；soft 头 bias 可忽略但 hpart std/norm ~0.5%、h 插值 token cos .9976；修 **light_hist 恒 0 bug**（role/content 解析）；**run4b**（history-conditioned token 头+中心化+style-token target；G2 PASS ridge .3727/kNN .2975/RFF .3491；G5 PASS）：token cross-sample cos .735→.631、own−shuf(seq) .753→.537；**direct smoke(3) own−shuf .973→.952、own−zero 仍 .9744** → 仅部分改善，**不跑完整 direct、不做 integrator**；direct 协议改进（max_new 96+句末截断、short guard base 可命中 2/2）；tone gate denoise+Beta：raw 79.5%/8.0%/ECE .0997（ECE 达标/high-conf 未到 85）、Beta ECE .033/hi 50%、selective 覆盖 .795/acc .909；**G4 仍 FAIL（Pareto）+ content DEFERRED-TO-EXTERNAL**；未读 test。
> **P4 S2b-2（13:56–14:12，`P3D_REPORT.md` §5）**：run5 = history **FiLM/light_hist 64** + 反事实 **own-vs-zero/shuf token 对比** + style-token target；**G2 PASS（ridge .3727/kNN .291/RFF .3494）、G5 PASS、slow_mod 6/6**；**8-prompt direct：own−zero token cos .552、own−shuf .897（均值≤.90；per-prompt 4/8≤.90）**；外部 GLM-5.3 带 history 盲评：**explicit_warm 正对照成立**（warmth/emo +.875；best warmth 6/8；naturalness −.75），但 **own 不优于 shuf/base**（warmth 3.125 vs shuf 3.5/base 3.25；best history_fit shuf 4/base 3/own 0），仅 own>zero（+.375）；content own 略高（3.375 vs 3.0）；short guard fact 1.0/eos 1.0；**探索性偏负/无清晰 slow 正信号；人评 PENDING；不请求正式 direct；G4 仍 FAIL/Pareto + content DEFERRED-TO-EXTERNAL；integrator 暂缓**。

## 一句话
`h_slow`（12 通道×64=768-d，τ 12 档 0.25–128 轮可学/可配、梯度连通但**未训练**）在**消息事件 drive + 惯性/衰减 + OU 慢涨落 + 无消息自主 tick**（安静 idle vs 冥想自驱动 vs auto 软混合）下可复现地演化；同 current 不同历史/打乱顺序/置零均有非零差（L2 0.159–0.755，重复=0）；状态+RNG 重启同/新进程完全一致（max diff 0.0）；`h_slow → 6×2048` soft tokens（float32、范数 1、slot 不塌缩）与 `[soft; text_embeds]` 注入协议自检通过；soft gates raw/effective 两套：**effective gain=3 时 tone/content high-conf 100%、middle-band 0%**（raw 72.09%/16.28%，middle 1.16%；无 clip/硬切）。**边界/负结果**：P1 输入是轻量占位特征、gate 是未训练启发式、soft-token 头是固定随机占位；内容泄漏反向探针显示固定随机状态严重携带历史内容（full 1.0 vs zero 0.125 / shuffled 0.196；正交化 top-4→0.625、top-6→0.25）→ P2/P3 必须加内容对抗/正交瓶颈；无 Qwen direct 语气测试（P2，等 GPU 窗口）。

## 文件
```
src/slow_blackbox.py          # P1 机制：12×64 慢状态、12 τ、消息/安静/冥想/auto、soft gates、6×2048 soft tokens、注入协议、持久化
src/diagnose_p1.py            # 诊断：消息/空闲/冥想/auto、历史/顺序/置零、重启(同进程+新进程)、τ 梯度、soft tokens/注入、gate 两极化
src/content_leak_scaffold.py  # 内容泄漏反向探针脚手架（合成占位 topic 内容标签 + ridge + 正交化；不训 slow、不加载 Qwen）
src/leak_mitigation_sim.py    # P2 预审：CPU toy（闭式 ridge + kNN）内容/风格权衡、linear-vs-kNN、瓶颈/残差/混淆（不训 MLP/Qwen）
src/test_slow_blackbox.py     # 31 项单测（全 PASS；含 slow_mod）
src/diagnose_gaps.py          # 事件强度对比 + 多 τ 惯性/衰减（results/p1_gaps_extra.json）
src/diagnose_slow_mod.py      # slow_mod 六量：message/quiet/med/auto/同 current 不同历史（results/p1_slow_mod.json）
src/extract_qwen_features.py  # P2 冻结 Qwen 前向/cache 脚本（已写+dry-run；未跑 Qwen）
P2_PLAN.md                    # P2 计划（真实 Qwen 特征/z_style/内容对抗/raw gate 校准/slow_mod/direct 语气）
P1_MECHANISMS.md              # 实测数字/机制/负结果（主报告）
PLAN.md / STATUS.md / README.md / MANIFEST.json
results/                      # p1_diagnostics.json, trajectories.jsonl, h_units.npz, content_leak_probe.json, p1_unit_test.json, _restart_*
logs/                         # 运行日志
```

## 快速接口（后续 Qwen direct/P2 用）
```python
from slow_blackbox import SlowBlackbox, SlowBlackboxConfig, light_features
m = SlowBlackbox(SlowBlackboxConfig())             # eval only; only log_tau is trainable; buffers are fixed random placeholders
st = m.new_state("conv_1", seed=20261219)
st = m.step_message(st, text="今天工作好累，被领导当众批评了。", role="user")
st = m.tick(st, mode="quiet_idle")                 # no-message autonomous drift (also "meditation"/"auto")
h_slow = m.state_vector(st)                        # [768] L2-normalized; expose for behavior readout/diagnostics
tokens = m.soft_tokens(st)                         # [6, 2048] float32 in Qwen input-embedding space (fixed random placeholder head)
inj = m.build_inputs_embeds(tokens, text_embeds)   # text_embeds [L,2048] -> inputs_embeds [6+L,2048] + attention_mask (NO Qwen loaded)
print(m.state_summary(st))                         # norm/energy/delta/phase/soft mode weights/gates/tau
m.save_state(st, "state.pt"); st2 = m.load_state("state.pt")   # RNG + state persisted; restart identical
```
- **输入特征**：P1 `light_features(text, role)` 是确定性 64-d 占位（char-ngram hash + role/长度/问号/感叹；**不是标签**）；`step_message(features=...)` 同时接受 **2048-d 冻结 Qwen 特征**（经固定 `qwen_proj` 投影；P1 用随机 2048-d 占位向量验证路径，不加载 Qwen）。
- **soft tokens**：`[K=6, 2048]`，Qwen hidden=2048；Qwen 输入 embedding 空间；固定随机占位头（未训练；非语义）；硬 token LM head `reserved=None`（P1 不做）。
- **soft gates**：`st.last_gate` 含 `tone_logit/content_logit/tone_raw/tone_eff/content_raw/content_eff/inject_scale`；`raw=σ(logit)`，`eff=σ(gain·logit)`，默认 `gain=3`（2/3/4 可配；诊断见 `P1_MECHANISMS.md` §2.7）；**无 clip/硬切**；`inject_scale=eff_tone·(1−0.5·eff_content)` 仅是候选软权重（未在 Qwen 验证）。
- **接口自检**：`build_inputs_embeds` 2D/3D shape、dtype、finite、attention mask 已测；`soft_tokens` shape/dtype/范数/slot 不塌缩/确定性已测；未加载 Qwen。

## 关键实测（详见 `P1_MECHANISMS.md`）
- 参数账：可训练 **仅 `log_tau` 12 个**；固定随机 buffers **1,868,428** floats (~7.47MB；含 slow_mod `mod_proj` 768×6)；状态 768；无 content head/LM head。P1 无 optimizer step（τ 只做一次 dummy backward 梯度检查：12/12 非零、sum|g|=0.1033、参数未变）。
- 无消息 24 ticks（同一起点；`n_messages` 不变）：quiet → `||h||` 均值 0.843、单步 Δ 0.697、相位推进 4.83 rad、p_med 0.047、tone_eff 0.036、content_eff 0.048；meditation → 2.067、3.106、24.36 rad、0.953、1.000、0.005；auto → 1.764、2.024、17.38 rad、0.629（0.575–0.666）、1.000、0.019；安静/冥想/auto 全部软混合（无硬 0/1 切换）。
- 历史：A vs B L2 0.310；A vs C 0.302；A vs 打乱 0.159；A vs 零历史 0.755；A 重复 0.0；历史敏感、顺序敏感、零历史差均非零。
- 重启：同进程 0.0、新进程 0.0（12 步混合续跑）。
- Soft tokens：`[6,2048]` float32 finite；slot 范数全 1.0；slot 两两 cos 均值 0.0051；注入 `[11,2048]`/batch `[2,11,2048]`；2048-d 特征路径接受。
- Gates（86 状态样本）：raw tone high-conf 72.09% / middle 1.16% / entropy 0.3316；raw content 16.28% / 1.16% / 0.6474；**effective gain=3：tone 100%/0%/0.0627；content 100%/0%/0.1288**（gain 2/4 见报告）；`inject_scale` mean 0.646、std 0.419、min 0.028、max 0.998、q50 0.989。
- 内容泄漏探针（176 合成占位对话，120/56）：full-history h_slow topic **ridge 1.000 / cosine kNN .875**；zero .125/.054；shuffled .196/.143；orth top2/4/6 的 ridge .875/.625/.25，**但同一 orth 状态上 kNN 仍 .821/.875/.911** → **正交只去线性类均值方向，内容仍非线性可恢复；ridge-only 会假通过，orth 不足以修复**；P2 必须多探针（ridge+kNN+RBF/MLP）+ full/zero/current-only/shuffled 消融 + 对抗/正交/瓶颈/残差 target + direct 内容保持（预注册门禁/失败分支见 `P2_PLAN.md` §3.3；CPU toy `results/leak_mitigation_sim.json`：raw style 被内容 orth 连带降到 R²~.51，而 style-residual 仍 ~.99；PCA 低秩单独不降内容）。**不是手写 tone/策略标签**；仅合成内容占位标签；不训 slow 模型。
- 单测：**31/31 PASS**（`results/p1_unit_test.json`；含 slow_mod 6 键/范围/quiet-med 方向/历史敏感/确定性）。
- **slow_mod（fast 整弦耦合接口，P1 固定可配映射）**：六量 `gain_a, noise_amp, med_I, attention_temp, swap_rate ∈ [0.5,2.0]`、`trigger_bias ∈ [−1.5,1.5]`；`slow_mod(state)/slow_mod_vector(state)/state_summary["slow_mod"]`；供 fast `string_coupled_p1.py` import。实测（24 ticks 均值）：quiet `gain .967/noise 1.511/med_I .960/attn 1.026/swap 1.488/trigger −.600`；meditation `1.725/.784/1.770/1.655/.828/+1.033`；**med−quiet：+0.757/−0.727/+0.810/+0.629/−0.660/+1.633（6/6 预注册软方向）**；auto 介于；message trigger −0.179；同 current 不同历史 slow_mod L2 0.0218（可测但小于模式差，如实报）；全软、无硬切/无内容注入；**fast 场效果/整弦 tick/触发标定/消息-自思竞争归 fast P1 + P2 联合验证（PENDING）**，详见 `P1_MECHANISMS.md` §1.4/§2.10/§6.3。

## 边界/未做
- 不训任何 MLP/soft-token 头/gate；无 Qwen 前向/反传/生成；不连接 fast/field；不改 product；不读封存 test；不宣称真实情绪/语气/被底座用上。
- P1 输入 = 未训练轻特征；真实 Qwen 2048-d 特征输入/隐状态目标/direct 语气测试属 P2（等 GPU 窗口/root 排期）。
- Soft-token 头/驱动/门控权重均为固定随机/启发式占位；内容泄漏严重是 P1 已知负结果；P2 需对抗/正交/瓶颈 + 校准/训练。
- 冥想/安静终点漂移距离相近；主要差异在范数/步动/相位/噪声/门控（报告已如实写）。
- 未插桩峰值 RSS（Start-Process 退出后返回 0）；CPU 2 线程、无大数组、耗时 2–3s、free virtual 20–22GB，无内存压力。

## 17:00–17:58 收口：E1 行为码淘汰赛 + slow→FiLM（v2 封存 / v3a 实验档合并候选；**全部默认 off / 不产品**）
> 用户 17:02/17:05/17:20/17:22/17:26 定调：保留 slow→语气/→fast 路径但**不启用**、开源写清失败交给更强 AI；R&D 继续但不产品化；fast 只做内容、不接 slow。**默认 off / DORMANT / NOT ENABLED**；人评 PENDING；未读 test/未改 product/未训 Qwen。
- **E1 tone 淘汰赛（[`TONE_BAKEOFF_REPORT.md`](TONE_BAKEOFF_REPORT.md)；`results/e1_bakeoff/`；16 题：base / explicit_warm / behavior1–3 / 固定 α.5 / slow_alpha 原版 slow 特征；GLM+doubao 双 judge + guard）**：**behavior3**（不评判/复述/不主动建议）nat +.750 [.26,1.24]/+.688 [.19,1.185]、content +1.125 [.483,1.767]/+1.0 [.22,1.78]、hist best 7/16 两 judge（但 warmth 0/−.062、emo −.688）；**explicit_warm** 暖度上界（+.938/+ .812，CI>0）但 nat −.688/−.188；**slow_alpha 原版特征仅 +.125 暖度（两 judge 4/9/3），低于 F v2 OOD 近似版（+.375/+.188）→ OOD 高估；slow 不驱动语气；固定行为码/explicit 更优**；B1 过短 69.8（−51%）、B2 tieba .75 淘汰；guard B1–B3/slow_alpha 全 fact/eos/digits 1.0。
- **FiLM v2（[`F_V3_REPORT.md`](F_V3_REPORT.md) §1；`film_v2.pt`）**：无明显负面（边界）但 **slow≈zero**（+slow−zero warmth −.188 [−.555,.18]/0.0；content −.375 [−.678,−.072]）；满强度缩长（β=1 长度 42% base）→ **封存、不并入 slow 模块**。
- **FiLM v3a（[`F_V3_REPORT.md`](F_V3_REPORT.md) §2；[`SLOW_FILM_MODULE.md`](SLOW_FILM_MODULE.md)；`film_v3a.pt`，L12+L16、900 原回复、942k 参数、β=.25）**：**无明显负面成立**（vs base：warmth +.25 两 judge、nat +.312、content +.375、emo 0/+ .188、长度 145.8 vs 141.9=+2.7%、tieba .25≤base .375、major 1–2/16、guard fact/digits 1.0、eos .75 caveat）；**slow 参与=边界信号**（slow−zero GLM +.188 [−.010,.385] 3/13/0、Doubao +.062 [−.154,.279] 2/13/1；slow−low +.375 [−.02,.77]/+.188 [−.134,.509]；high−low GLM +.375 [.072,.678] CI>0；slow≈high；不严格 CI>0、幅度小）→ **保留为 slow+FiLM 合并实验档候选（研究 flag 默认 off；默认回退 base；fallback：base/explicit_warm/behavior3；非产品；人评 PENDING）**；`slow_film_module_check.json`：enabled 逐字复现 4 题+4 guard、disabled→base（全 true）。
- **状态**：**fast=F1d+hybrid/v5 只做内容、不接 slow；slow→fast 及旧 soft prefix / teacher steering / hard token / slow→α 全部 DORMANT/NOT ENABLED（保留不删）**；slow+FiLM v3a 为唯一实验档接入候选（默认 off）；v3b（condition dropout+CFG）未跑（时间盒）；开源交接 slow 部分见 [`OPEN_SOURCE_HANDOFF_SLOW.md`](OPEN_SOURCE_HANDOFF_SLOW.md)（交 root 汇总）；`OPEN_SOURCE_HANDOFF_FAST.md` 在 exp30；人评 100–150×3 缺位；不称成功/像人/稳定净增益。
- **v3b 确认轮（18:00–18:05；`film_v3b*`、`judge_v3b_*`、`film_v3b_summary.json`；`F_V3_REPORT.md` §6）→ 负结果、不采纳；v3a 仍唯一实验档候选**：v3a + c-dropout 15% + **精确 logits 级 CFG**（`logits=base+w·(film−base)`；单 batch=2 forward 同时得 base/film logits；w=.3/.5/.75/1.0 先 4 题→w=1.0 全 16）；自动 film_slow **139.0（−2.1%）**/zero 141.1/high 141.0/low 145.6；eos .312；tieba .25；**guard film_slow fact/eos/digits 全 1.0（v3a eos .75 已修；digits_kept .938 仍 1 题）**；双 judge：base 3.375/3.562、explicit 4.812/4.375、film_slow 3.438/3.688、zero 3.375/3.625、**high 3.500/3.875**、low 3.250/3.625；**B 成立**（film_slow−base warmth +.062/+ .125、nat +.188/+ .25、content −.062/+ .312、emo −.125、major 2/16）；**A 更弱**：slow−zero **+.062 [−.060,.185]（1/15/0）/+.062（3/11/2）**；slow−low +.188/+ .062；**slow<high**；**high−base +.125/+ .312、nat +.5/+ .562、content +.312/+ .625** → 只有 high 偏暖/自然，**slow≈zero/low、未参与** → **v3b 不采纳；保留 v3a（默认 off，β=.25，无 CFG）为唯一实验档 slow+FiLM 合并候选；不再开新变体**；fast 只做内容、不接 slow；人评 PENDING；不称成功/像人/稳定净增益；Qwen 已释放。

## 复现
```powershell
cd D:\SurgeMind\experiments\exp31_slow_blackbox
$env:PYTHONUTF8="1"; $env:PYTHONIOENCODING="utf-8"; $py="D:\SurgeMind\.venv\Scripts\python.exe"
& $py -m py_compile src\slow_blackbox.py src\diagnose_p1.py src\content_leak_scaffold.py src\test_slow_blackbox.py
& $py src\test_slow_blackbox.py --threads 2
& $py src\diagnose_p1.py --threads 2
& $py src\content_leak_scaffold.py
& $py src\diagnose_gaps.py --threads 2
& $py src\diagnose_slow_mod.py --threads 2
& $py src\leak_mitigation_sim.py
```
