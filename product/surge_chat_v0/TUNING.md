# SurgeChat v0 可调参数与档位说明（TUNING）

> 目的：给后续产品微调/实验留好旋钮。**先跑通小的，再优化，再扩大**；不要一上来扫参。
> 当前状态：v0 已能本地日常聊天；默认 `product` 档；`experimental` 档是温和探索档。
> 硬边界不变：运行时无 `backward`/`optimizer`/在线反传；总参数 <3B；不宣称真实情绪/意识。

## 1. 两套 preset

| 档位 | 用途 | 行为 | 适合 |
|---|---|---|---|
| `product`（默认） | 日常聊天/交付 | 空闲基本安静、正文消息直接回复、默认不自动自言自语；读出为 zero-training soft-prefix baseline | 直接用 |
| `experimental` | 小样本探索 | 冥想/噪声/软门略放宽，预期更多空闲自燃/冥想点火/更活跃场状态（4 seeds×600 tick idle 实测 mean p≈.38、frac>0.9≈.13，产品档 .13/.004）；正文仍直接回复；**不会自动自言自语**（该功能 v0 未实现，见下） | 做实验/观察倾向 |

启动时指定：

```powershell
cd D:\SurgeMind\product\surge_chat_v0
# 默认 product
.\start_surge_chat.bat

# 实验档（新开一个会话，避免污染日常 main）
.\start_surge_chat.bat --profile experimental --new --conversation exp_try1

# 产品档显式指定
.\start_surge_chat.bat --profile product
```

也可以在 `config/default.json` 里把顶层 `"profile"` 改成 `"experimental"`，或复制一份自定义 JSON 用 `--config` 传入。

优先级（后覆盖前）：

```text
config/default.json 基线
→ profiles[profile].overrides
→ --config 自定义 JSON
→ 命令行单项覆盖（--backend / --readout / --top-k / --max-new-tokens ...）
```

启动摘要、`session.json`、每次运行日志会记录当前 `profile`。

## 2. 可调旋钮（当前实际生效的）

> 这些值写在 `config/default.json` 的 `profiles.*.overrides` 与 `tuning_knobs`。
> 标“预留”的当前不会自动触发，设了也会被忽略/提示，不要误以为已经生效。

| 旋钮（JSON 路径） | 产品默认 | 实验默认 | 范围/选项 | 作用与手感 |
|---|---:|---:|---|---|
| `field.drive_strength` | 3.0 | 3.3 | 0.5–6.0 | 用户消息推场的力度；越大联想扩散越明显 |
| `field.drive_ticks` | 20 | 24 | 5–60 | 消息驱动持续 tick |
| `field.settle_ticks` | 20 | 24 | 0–60（TUNING 表范围 5–60 外，0 为实验边界） | 驱动后自由演化 tick。**2026-12-18 诊断**：settle=0 时 top-8≈消息命中 token（回显）；settle 2–5 内容词迅速被泛化词替换；settle≥10 基本坍缩到 hub（我们可以/一起/寻求/感觉）。默认 20 暂不改；`settle=0` 只能作实验对照，不等于解决读出；详见 `docs/design/FIELD_SETTLE_DIAGNOSTIC_2026-12-18.md`。 |
| `field.meditation_during_turn` | true | true | bool | 每轮是否同时跑冥想重合项 |
| `field.idle_self_talk` | false | false | bool（预留） | 空闲时场过阈自动叫 Qwen；**v0 未实现**，设 true 启动会提示并忽略；默认绝不自动调 Qwen |
| `field.backends.field_real.dynamics.med_I` | 0.5 | 0.58 | 0–1.2 | 冥想重合强度；越高越容易冥想点火，也越容易空闲自燃。实测 .78 会几乎常亮（idle mean p≈.87），所以实验档先压到 .58 |
| `...dynamics.med_theta` | 0.86 | 0.855 | 0.78–0.95 | 相位重合门中心；越低越容易重合 |
| `...dynamics.med_w` | 0.025 | 0.026 | 0.01–0.06 | 重合门宽度；越大中间概率越多 |
| `...dynamics.sigma_a` | 0.05 | 0.055 | 0–0.10 | 幅度噪声；临界体检显示它是越过 1.10 门的触发器 |
| `...dynamics.lam` | 3.0 | 3.0 | 2.9–3.3 | 快层泄漏/抑制；越高越静（3.05–3.10 可压 idle 也压点火；3.2 近全静默，慎调） |
| `...dynamics.speak_theta` | 1.10 | 1.07 | 0.95–1.30 | 开口软门中心；越低越容易“开口”。**v0 正文回复不经此门**，只影响状态/未来自发行为 |
| `...dynamics.speak_w` | 0.02 | 0.025 | 0.01–0.08 | 开口软门宽度；产品保持窄（两级集中） |
| `...dynamics.recall_theta` | 0.85 | 0.82 | 0.70–1.00 | 回忆软门中心；越低越容易“想起” |
| `...dynamics.recall_w` | 0.04 | 0.05 | 0.02–0.10 | 回忆软门宽度 |
| `...dynamics.lambda_attn` | 0.35 | 0.35 | 0–0.6 | 慢层调制注意力强度；过高会放大 hub 正反馈 |
| `...dynamics.lam_s` | 0.008 | 0.008 | 0.004–0.03 | 慢层衰减率；越大回基线越快 |
| `...dynamics.swap_p0` | 0.004 | 0.006 | 0–0.02 | 边交换基础发生率；成熟图下多数伙伴边保留很高，想观察换手/遗忘需调高 |
| `readout.top_k` | 8 | 10 | 4–16 | soft-prefix 取场 top-k；未训练读出，效果有限 |
| `readout.prefix_gain` | 1.0 | 1.05 | 0–2.0 | soft-prefix 幅度增益 |
| `readout.mode` | soft_prefix_topk | soft_prefix_topk | soft_prefix_topk / none / shuffled_topk / head | `head` 需要已训练读出头 checkpoint（v0 不附带；接口零初始化） |
| `readout.text_hint_enabled` | false | false | bool | 场 top 词当文本提示；会加戏/复读，默认关 |
| `model.temperature` | 0.7 | 0.7 | 0.1–1.2 | 采样温度 |
| `model.top_p` | 0.9 | 0.9 | 0.5–1.0 | 采样阈值 |
| `model.max_new_tokens` | 224 | 224 | 64–512 | 单轮硬上限；另有句界软停（约 96 token 后遇句末停） |
| `instinct.weights` | 见配置 | 同左 | 各倾向权重 | 六项行为倾向（靠近/回避/主动/安静/亲近/警觉）的启发式读数；**仅记录/展示/未来偏置接口**，不门控回复、不代表真情绪 |
| `safety.enabled` | true | true | bool | 安全护栏 v2（建议永远开）：多级 crisis/third_party/caution（含被动/计划/地点/第三方/上下文延续；良性夸张与显式否定保护）；危机/第三方/谨慎轮禁用场前缀、加对应安全规则、缓冲生成、后置检查+分场景固定兜底；F09 健康/饮食/用药话题缓冲 + `detect_harmful_advice` 后检（命中用拒绝模板）。详见 `surge_chat/safety.py`、`tests/test_safety.py`、README §8.8。**best-effort，不是临床评估；F17 test 仅 4 条；S117/S119 类仍漏**。 |

> 上下文预算（2026-12-18 修复）：`budget = max_context_tokens - reserve_output_tokens - safety_margin_tokens`，soft-prefix 的 `prefix_len` 只在 `n_text + prefix_len <= budget` 计一次（此前 `budget` 里又减了一次，K 大时会白丢历史；README §8.7 / REPORT §11.9）。`readout.top_k` 调大时请同时看 `context` 记录里的 `prefix_len`、`budget_prompt_tokens`、`dropped_history_turns`、`prompt_tokens`；总占用保证 `prompt+reserve+margin <= max_context`。

尚未实现、只留接口/预算位的：

- `field.idle_self_talk`：空闲自动自言自语（v0 明确不做；等学习后的路由/点火稳定再接）。
- `readout.mode=head`：可训练读出头（接口与参数预算位已留；v0 不附带训练好的 checkpoint）。
- `adapters`：LoRA/适配器（配置有预算位；当前 enabled=false，启用会明确报错，不会静默忽略）。
- `--backend exp6_neural`：实验性神经规则场（6,828 参 checkpoint）；当前行为未调稳，产品默认不用。
- `--backend field_real_v1_512_sparse`：**新版实验后端**（exp11/exp12）：512 token（128 骨架+384 内容词）+ 稀疏 top-k16 候选注意力 + 抗 hub 列归一 + 慢层回注；0 可训练参数，约 2.2 ms/tick；idle mean p≈.031，settle=20 时 top-8 保留约 3.4 内容/命中词 + 2.5 相关词（v0 128 约 1.0+0）；**默认仍走 128**。注意：seeded 冥想不能自发越阈、相关扩散约 2.5/8 且部分 prompt 仍泛化；生成质量收益未证明；候选图静态、换手候选边对、`med_I=.10/slow_to_fast=.35` 是手工原型值。参数在 `field.backends.field_real_v1_512_sparse.dynamics`：`topk/cand_kc/cand_ks/cand_mode/sem_gate_floor/hub_gamma/hub_med_extra/hub_clip/slow_to_fast/med_I/med_theta/med_w/swaps_on/swap_pairs/swap_p0` 等；`--profile experimental` 只覆盖顶层 field 旋钮与 `field_real.dynamics`，**不改 sparse dynamics**；改 `topk/cand_*/cand_mode/swap_pairs` 会使旧状态不兼容，engine 会安全回退新状态并提示。

## 3. 常见调法（产品微调用）

- **空闲太活跃/场太吵**：用 `product` 档；或降 `med_I`（0.5→0.3）、`sigma_a`（0.05→0.03）、`speak_theta` 略升、`lam` 略升（≤3.10，别到 3.2 全静默）；注意 `lam` 升会同时压冥想点火。
- **太平静/缺少自发感**：用 `experimental` 档，或小幅升 `med_I`/`sigma_a`、降 `speak_theta`；小样本先不要扫参。
- **回复太长/列清单**：降 `model.max_new_tokens`（如 160–192），或调 `sentence_stop_min_tokens`（当前 96）；小模型偶尔仍会列点，属模型能力限制。
- **场对回复影响太强/太弱**：调 `readout.prefix_gain`、`readout.top_k` 或 `field.drive_strength`；注意当前读出未训练，**不能据此宣称场控制生成**。
- **想减少/增加联想**：调 `drive_strength` 与 `drive_ticks`；想观察换手/遗忘效应可升 `swap_p0`（当前图很稳，默认几乎不丢伙伴边）。
- **追问记忆**：系统提示已加 continuity 规则，默认要求依据上文回答并禁止否认记忆；在 2B 模型上仍偶有失误，遇到可换更严格自定义 `system_prompt`。

## 4. 实验记录与数据-参数同步

- 每次扩参数/换档，记录：档位、`profile`、关键 dynamics、语料/参数规模、评测集、原始日志。配置值已随 session/log 落盘。
- **语料和参数同步涨**：外挂参数（读出头/适配器/神经场）越大，训练语料与行为场景要同步扩；小样本阶段先别用 120 条场景训大模块，test 场景不用于训练。
- 参数预算：官方 Qwen 完整 checkpoint 2,274,069,824 + 我们全部 ≤ 725,930,176；当前默认外挂 0 参数（exp6 可选 6,828 参；读出头接口 1,118,336 参未训练/未加载）。运行日志会写 `param_budget`。
- 运行时无梯度守卫：`backward/autograd.grad/optimizer.step/grad_enabled` 全为 0；参数哈希前后一致。

## 5. 相关文件

- `config/default.json`：唯一默认配置（含 profiles / tuning_knobs）。
- `surge_chat/cli.py`：`--profile` 选择与覆盖顺序。
- `surge_chat/engine.py`：profile 记录、场驱动、prompt 组装、防护与统计。
- `surge_chat/backends/field_real.py`：dynamics 字段定义（exp4 手写场骨架）。
- `surge_chat/readout.py`：读出模式与读出头接口。
- `README.md` / `REPORT.md` / `QUICKSTART.md`：整体说明、实测与限制。

## 6. 拟人弦 v2（`--humanlike`）参数与档位（2026-12-19）

> 默认 **关**（`humanlike.enabled=false`）；APP 桌面启动器默认带 `--humanlike`；产品 CLI 默认仍走旧 `history+field`。与 `--string` **互斥**。只影响 humanlike 档；旧 `field.*`/`readout.*`/`model.*` 旧路径参数不变。完整说明见 `README.md §8.10/§10.7`、`docs/design/PRODUCT_HUMANLIKE_V2_2026-12-19.md`。

| 旋钮 | 默认 | 可选/范围 | 作用/调法 |
|---|---|---|---|
| `humanlike.profile` / `--humanlike-profile` | `balanced` | `balanced` / `calm` / `warm` | balanced=behavior3+短口语；calm 更平静/更短（temp .65/top_p .86/max_new 128/recent 3/软停 56+44）；warm 更温和但仍禁套话（temp .82/top_p .92/max_new 176/recent 4）。profile 会覆盖下列“可由 profile 预设”的生成项；显式把某项改成非默认值（如 `recent_turns:2`）可覆盖 preset。 |
| `humanlike.recent_turns` / `--humanlike-recent-turns` | 4 | 1–8（推荐 2–4） | prompt 保留的最近原文轮数（对话黏合）；**fast 召回不受它限制**（读完整持久化历史）。太长会把 fast 该承担的远期事实也塞回 prompt，违背“fast 负责更早事实”的分工。 |
| `humanlike.temperature` / `--humanlike-temperature` | 0.75 | 0–2 | 高→更活但更易散/套话；低→更稳但生硬。balanced .75 / calm .65 / warm .82。 |
| `humanlike.top_p` | 0.90 | 0.05–1 | 与 temperature 配合；calm .86 / warm .92。 |
| `humanlike.repetition_penalty` | 1.08 | 0.8–1.5 | 略高于旧路径 1.05，压复读/套话；>1.15 可能伤自然度/代词。 |
| `humanlike.max_new_tokens` / `--humanlike-max-new-tokens` | 160 | 16–512 | 拟人档生成硬上限（偏短）；balanced 160 / calm 128 / warm 176。2B 放开到 300+ 易模板续写/长篇；真正的短句/不列点还依赖 prompt 与句界停。 |
| `humanlike.sentence_stop` + `sentence_stop_min_tokens` / `_min_chars` | true / 64 / 48 | tokens 16–256；chars 8–256 | 拟人档句界软停阈值（比旧路径 96/80 更早收）；只影响 humanlike，不改旧路径。 |
| `humanlike.tone.beta` / `--humanlike-beta` | 0.25 | 0–2 | slow+FiLM v3a 残差强度；**v3a 标定/证据只对 β=.25**；0≈base，>0.5 未验证，慎调。calm/warm 仍默认 .25。 |
| `humanlike.tone.enabled` | true | bool | 关掉→不加载/不挂 FiLM hooks（省 ~0.6s 首轮+~0.07s/轮及内存），纯 fast+behavior3+近期原文 base。 |
| `humanlike.tone.extractor_system` | `""` | `""` / `humanlike` | 空=v3a 校准的固定 SYS_HARNESS 抽 slow 状态（推荐，c 可复现）；`humanlike`=用拟人 system（OOD caveat，可能偏离校准）。 |
| `humanlike.fast.enabled` | true | bool | 关掉→无 `【记忆】` 块（纯近期原文；远期名字/年龄等会丢）。 |
| `humanlike.fast.recent_turns` | 4 | 1–8 | FastRecall 检索最近 N 轮历史；不改 prompt 原文轮数。 |
| `humanlike.fast.assets_dir` | `surge_string_v2/assets/fast` | 路径 | F1d 头 + int8 token embedding 表 + vendored 代码；缺失/异常→FastRecall lexical 或内置 lexical，`fast.source="builtin_lexical"`、`fallback=true`（不冒充 F1d）。 |
| `humanlike.tone.assets_dir` | `surge_string_v2/assets/tone` | 路径 | `film_v3a.pt` + `run6_p2_model.pt` + `calib_v2.json`；缺失/异常→不挂 hooks（base），`slow_film.reason` 如实、真实模式计入 fallback。 |
| `humanlike.system_prompt` / `prompt_extra` | 空（内置 behavior3 静态文案）/ 空 | 字符串 | 换人格/风格的核心旋钮；**必须静态**，不得拼历史/检索原文（记忆由 `【记忆】` 块承载）。改动可能让行为3/校准 OOD。 |
| `humanlike.field.p1.*` | F1d：seed 0 / cue_strength 3.0 / hist_strength 3.0 / hist_ticks 10 / med_I 0.6 / sigma_a 0.05 / swap_p0 0.0 | —（运行期不可调） | **烘焙参数**：F1d 召回头的场特征已离线用该 P1Config 抽取并训练；humanlike v2 不跑旧手写场/idle，改这些不会改变运行时行为，需重抽特征/重训。`autonomous_tick` 在 humanlike 下 no-op。 |
| CLI 其他 | — | `--humanlike`、`--mock` | `--humanlike` 与 `--string` 互斥；config 同时 enabled 也报错；`--humanlike-*` 必须配合 `--humanlike`（或 config enabled=true）。 |

**推荐调法（先小步、单变量）**
- 回复太长/列点：先 `--humanlike-profile calm` 或 `--humanlike-max-new-tokens 128`；再视情况调 `sentence_stop_min_tokens`（56→48）；不要只靠 `temperature`。
- 套话/复读：先保持 behavior3 prompt；`repetition_penalty` 1.08→1.10 小步；别同时把 temperature 抬高。
- 太冷/太机械：`--humanlike-profile warm`（β 仍 .25）；或 `temperature` .75→.80；不要用“亲爱的/抱抱”类提示，证据显示易成套话。
- 记忆命中不足：先确认问题是否“记忆型”（非记忆问题设计上不注入）；看 `state()["humanlike"]["fast"]["facts"]`/`record["humanlike"]["fast"]`；不要为了“全塞”把 recent_turns 拉大（fast 负责更早事实）。
- FiLM 是否生效：看 `record["humanlike"]["slow_film"]["film_applied"]`（真实模式）/`reason`（mock 为 `mock_no_qwen`；资产缺失/失败为 `assets`/`prepare_failed` 等）；不要用 `beta` 调“是否开启”，用 `tone.enabled`。
- 旧路径回归：只要不加 `--humanlike`（且 config `humanlike.enabled=false`），旧 `field+history` 与旧 `--string` 参数/行为不变；`--string` 与 `--humanlike` 不能同时开。

## 7. 实时纯弦（`--humanlike-realtime`）+ 自言自语（self-talk）参数（2026-12-19）

> 默认 `humanlike.realtime.enabled=false`；`--humanlike-realtime`（隐含 humanlike）或 config 开。旧 hybrid=`--humanlike` 不带 realtime 或 `--humanlike-hybrid`；`--string`/classic 不动。完整机制见 `docs/design/PRODUCT_REALTIME_STRING_2026-12-19.md`、`README.md §8.11/§10.8`；审计见 `docs/design/PRODUCT_INTEGRATION_AUDIT_2026-12-19.md`。

### 7.1 实时纯弦 / 闭环

| 旋钮 | 默认 | 范围 | 作用/调法 |
|---|---|---|---|
| `humanlike.realtime.enabled` / `--humanlike-realtime` | false | bool | 开实时纯弦：持久 P1 快弦+慢弦、fast→slow feedback、slow_mod→fast、场门控 F1d 召回、纯弦 prompt（无 raw recent）、user/assistant/self 回写、idle tick；`--humanlike-realtime` 隐含 humanlike；`--humanlike-hybrid` 强制关。 |
| `humanlike.realtime.tick_interval_ms` / `--realtime-tick-ms` | 500 | 50–60000 | APP 后台 worker 调 `autonomous_tick(1)` 的建议间隔（实际节奏由 APP 调度；对话中暂停；tick 本身纯 CPU、无 Qwen/不写 history）。 |
| `humanlike.realtime.idle_mode` | `alternate` | `quiet_idle` / `meditation` / `alternate` | idle tick 模式；alternate 在 quiet/med 间交替（更容易出 p_speak 候选/self-talk；慢弦/注意力变化更明显）；`autonomous_tick(n, mode=None)` 可临时覆盖。 |
| `humanlike.realtime.cue_ticks` | 1 | 1–8 | 每条消息（user/assistant）驱动的 message ticks（coupled `tick.message_ticks`）；每轮 user 恰好 1 次；assistant 回写 1 次；别再加 `on_message("user")`（会双喂；引擎已处理）。 |
| `humanlike.realtime.assistant_quiet_ticks` | 1 | 0–32 | 每轮 assistant 回写后追加 quiet tick（随回写保存）。 |
| `humanlike.realtime.turn_med_ticks` | 0 | 0–32 | 每轮 assistant 回写后追加 meditation tick（默认 0）。 |
| `humanlike.realtime.persist_every_ticks` | 5 | 1–200 | 每 N 个 idle tick 写 `coupled_state.json`（轮末+self 回写+close 也写）；越小重启丢 tick 越少、写盘越勤。 |
| `humanlike.realtime.slow_mod_scale` / `--realtime-slow-mod-scale` | 1.0 | 0–3 | P1 SlowBlackbox `slow_mod(6)`→fast 场调制强度；0=中性 mods（关慢→快）；1=完整；真实观测 slow_mod 随轮/tick 变（trigger_bias 含 self_talk boost；0 boost 看 native）。 |
| `humanlike.realtime.slow_tone_gain` / `--realtime-slow-tone-gain` | 0.2 | 0–0.6 | 持久慢弦→FiLM β_eff 增益（实验性）：`beta_eff=β_base*clip(1+gain*signal, .75, 1.25)`；0=严格原 v3a（β=.25）；只缩放残差强度不改 c/z 方向；未人评，建议保守 .15–.25。 |
| `humanlike.realtime.slow_tone_beta_min/max` | 0.75 / 1.25 | .5–1 / 1–1.5 | β_eff 乘子上下限（β=.25 → .1875–.3125）。 |
| `humanlike.realtime.field_weight` / `--realtime-field-weight` | 3.0 | 0–20 | 门控 sigmoid 锐度（coupled `gate.field_weight`；越大越硬开关）。 |
| `humanlike.realtime.top_k` / `--realtime-top-k` | 2 | 1–12 | 门控后最多保留 facts 数（coupled 默认 2；`adaptive_topk` 时实际 k_eff=ceil(top_k×gate)）。 |
| `humanlike.realtime.gate_center` | 0.42 | 0–1 | 场信号 midpoint；越高越难通过（更保守/更易空块）。 |
| `humanlike.realtime.gate_temp` | 0.22 | .01–2 | 门控温度。 |
| `humanlike.realtime.fact_threshold` | 0.12 | 0–2 | facts 综合分软阈值（f1d salience+field relevance+gate bonus）；调高更保守。 |
| `humanlike.realtime.gate_threshold`（min_gate） | 0.20 | 0–1 | 门控低于此值抑制记忆块（coupled 默认 .20；长 quiet 后 gate↓可致空块，med/用户 cue 恢复；可降或调 boost）。 |
| `humanlike.realtime.adaptive_topk` | true | bool | k_eff=ceil(top_k×gate)。 |
| `humanlike.realtime.recall_recent_turns` | 8 | 1–32 | 实时 F1d 候选窗口（coupled `recall.recent_turns`；默认 8，比 hybrid 4 宽，减少多轮/self 占位后早期事实掉出候选；最终仍场门控选；更大更全但可能带旧事实）。 |
| `humanlike.realtime.fast_p1.*` | 见 config | P1 值 | P1 快弦 base 参数（运行期传 `CoupledStringRuntime.config.p1`；每 tick 被 slow_mod 调制后恢复 base）；与 F1d 烘焙 `humanlike.field.p1` 不是同一套；改后稳定性未验证，先小步。 |
| `humanlike.realtime.runtime_params` | `{}` | dict | 透传覆盖 coupled config（如 `gate`/`tick`/`p1`/`feedback` 子键；高级用）。 |
| 门控/闭环状态 | — | — | `state()["humanlike"]["realtime"]`：`fast{energy,a_mean,a_std,a_top,attn_peak,trigger,trigger_raw,trigger_eff,trigger_bias,swaps,n_ticks,tick_n,top_tokens}`、`slow{state_norm,energy,change,p_med,slow_mod[6],slow_mod_named,tone_gain,tone_signal,beta_base,beta_eff}`、`slow_tone`、`gate{used,passed,selected_facts,facts,block_present,gate,field_signal,...}`、`ticks{cue,quiet,med,total,idle_total,message_ticks,...}`、`loop{user_msgs_fed,assistant_msgs_fed,self_msgs_fed,feedback_events,f2s_applied,s2f_applied,fast_to_slow,slow_to_fast,closed_loop,writeback,chain}`、`feedback`、`self_talk`、`coupled{loaded,loaded_from_disk,persisted,state_path,state_format,ticks_restored,param_counts}`；`state()["self_talk"]`；`record["humanlike"]["realtime"]`；live 只读、无 tick/模型。 |

### 7.2 自言自语（self-talk；P1 p_speak 候选 → 独白/气泡）

| 旋钮 | 默认 | 范围 | 作用/调法 |
|---|---|---|---|
| `humanlike.realtime.self_talk.enabled` | true | bool | 开关；off/mode=off 时 `self_talk.due=false`、`generate_self_talk` skipped。 |
| `...self_talk.mode` / `--self-talk-mode` | `both` | `both`/`inner`/`chat`/`off` | both=独白一定生成并记 inner，+ 按 `proactive_prob` 发 assistant-only 气泡；inner=只记独白（`self_talk.jsonl`+独白区）；chat=只为气泡生成（未抽中不调用 Qwen）；off=关。 |
| `...self_talk.proactive_prob` / `--self-talk-proactive-prob` | 0.35 | 0–1 | both/chat 候选命中时发聊天气泡的概率；只记独白不受影响。真实 smoke 用 .9/1.0（非默认）。 |
| `...self_talk.min_interval_s` / `--self-talk-min-interval` | 20.0 | 0–3600 | 两次生成最小间隔（冷却内 `due=false`；二次调用 skipped cooldown）；默认 20 防刷屏；真实 smoke 用 4–5s（非默认）。 |
| `...self_talk.max_per_minute` / `--self-talk-max-per-minute` | 2 | 1–60 | 每分钟最多生成次数（配额；`quota_remaining`）。 |
| `...self_talk.trigger_boost` / `--self-talk-trigger-boost` | 1.5 | -2–3 | P1 `trigger_bias` 附加（fast 建议 1.5–2.0；空会话 boost1.5 quiet30 1/30、boost2.0 2/30；仅加 bias，不改 P1 采样/不应期/链预算；0=native；真实 smoke 用 2.0 非默认；会让 slow_mod.trigger_bias 显示含 boost）。 |
| `...self_talk.max_new_tokens` / `max_chars` | 48 / 48 | 8–160 / 8–200 | 独白生成上限/字符硬上限（超限按句界截断加 …；目标 1–2 句 ≤25 字左右）。 |
| `...self_talk.temperature` / `top_p` / `repetition_penalty` | .85 / .90 / 1.08 | 同对话 | 独白采样（临时覆盖 runtime 属性，生成后恢复；不影响正常对话）。 |
| `...self_talk.use_film` / `writeback` | true / true | bool | 独白是否走 slow+FiLM（完整历史 prepare + β_eff；mock 不生效）；生成后是否 `on_message("self", text)` 回写耦合弦（闭环；self weight .70）。 |
| 候选/触发 | — | — | `autonomous_tick` 返回 `self_talk{candidate,candidates,events,last_event,p_speak_raw,p_speak_eff,candidates_count,due,cooldown_remaining,quota_remaining,next_allowed_at,last_text,last_at,count,inner_count,chat_count,self_msgs_fed}`；`due=candidate(this tick) && cooldown<=0 && quota>0`；**tick 不调 Qwen**；worker 在 due 时调 `engine.generate_self_talk(trigger=self_talk.last_event)`；返回 `generated,text,mode,inner,chat,proactive,mock,film{applied,c,z,beta,beta_eff,beta_eff_applied,reason},raw_history_in_prompt:false,context_mode:"pure_string_selftalk",history_written,record,self_talk{...}`。 |
| 持久化/记录 | — | — | `self_talk.jsonl`（每次生成 inner 记录）；chat 气泡 `history.jsonl`（`user=""`,`assistant=text`,`proactive=true`,`kind="self_talk"`，assistant-only，不污染 user）；`self_talk_state.json`（counts/last_text/cooldown）；`coupled_state.json` 含 self 回写后的弦状态/loop；`state()["self_talk"]`。 |
| 安全 | — | — | 只复用现有 `detect_harmful_advice`（命中→`chat=false`+中性“（这个念头先放一放。）”+记 suppressed）；危机/第三方/谨慎的上一轮跳过（`safety_context`）；不新增安全策略/文案。 |

**调法建议**：先保机制（mode both/boost 1.5–2.0/idle alternate），参数小步；想安静/省资源：`--self-talk-mode inner` 或 `off`、`--realtime-slow-tone-gain 0`、`--realtime-slow-mod-scale 0`；想少记忆丢失：`--realtime-top-k 2`、不要把 `fact_threshold/gate_center` 调太高、`recall_recent_turns 8–12`、长 quiet 后等 med 或发消息 cue；想更克制独白：`proactive_prob .15–.35`、`min_interval 20–60`、`boost 1.0–1.5`；真实 smoke 才用 4–5s 冷却/高概率/boost2.0，不要把 smoke 配置当默认。**旧路径回归**：不加 realtime 即 hybrid；旧 `--string`/classic 不动；`--humanlike-realtime` 与 `--string` 互斥。
