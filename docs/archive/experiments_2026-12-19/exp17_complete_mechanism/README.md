# exp17 — 完整机制闭环原型：统一弦核心 `StringCore`（fast + slow L3 + behavior + 连续读出 + 持久化 + 安全）

> **状态（2026-12-18 21:10）：完整机制骨架 / 统一接口 / mock 全流程 + 两次真实 Qwen smoke 已验证（fast-only：`results/real_smoke.json`；slow12：`results/real_smoke_slow12.json`；`REPORT.md` §5）。**
> **写死口径**：**闭环/接口/持久化/安全/预算机制真实跑通；slow 训练版已接并验证 12 槽真实生效（链路层），但内容承接仍仅部分召回/初看弱信号，待更多评测（含 slow 训练版消融）与生成稳定性处理**。fast-only 与 slow12 的 turn3 都是“记得，你叫林夏。”——**部分召回（漏“见”）**，不是严格命中；n=2 真实 eval 的 D 0/2、NLL 1.93 只是初看弱信号，不能当效果结论；exp15 最终报告表明其 D 的自然 NLL 增益约 88% 来自 query/风格前缀（D_shuf 也能拿到）、probes D 2/35 = D_shuf 2/35（A 26/35）、synth recall 0.156 → **“弦即上下文”/自然事实承接未成立**。**不要用 turn3 部分召回、n=2 排序或 12 槽生效当效果成立。** slow12 的 T2/T4 还出现模板续写/触顶（2/5，非历史泄漏），需 stop/短 max_new/后处理。
> **训练状态**：fast=**exp15 best step 2400（已训练，已接）**；slow=**exp19 最终 step 150（已训练，已接；真实 slow12 验证 12 槽生效；untrained ckpt 可显式回退 gated 0）**；behavior=exp18 正式 `bh_ngram_v1.pt`（已训练；真实 smoke 第 5 轮已注入 hint/gain 1.137；前 4 轮规则占位对照）；behavior 4 槽投影与融合权重**未训练**（恒 0 跳过）→ 当前有效槽 = fast 6 + slow 6 = **12**（行为槽投影训后 16）；Qwen 冻结。所有 untrained/placeholder 在启动、逐轮记录、预算账、APP 状态字段里醒目标注。
>
> **写入范围**：仅 `experiments/exp17_complete_mechanism/`。未改 product / APP / 旧实验 / 旧数据；未删文件；未训练或微调 Qwen / LoRA；运行时无在线反传；实验数据未做安全过滤/清洗（训练数据仅只读复用旧实验，本目录不新造训练数据）；不开源、不打包。

## 0. 一句话

用户消息 → **[fast 弦（MS-Ctx 多时间尺度上下文）+ slow L3 黑盒慢弦 + behavior/本能头]** → 融合成 **16 槽连续 soft-prefix（fast 6 | slow 6 | behavior 4）** → 冻结 Qwen 回复（**prompt 只有短 system + 当前消息，不含任何历史原文**）→ 用户+助手 token embeddings 写回快/慢状态 → 原子持久化 → 重启续聊；安全护栏全程贯穿（危机输入禁用前缀/行为注入并走确定性兜底）。

历史原文只存 `history.jsonl` 归档（显示/回放/调试，以及对照组 A 的文本历史模式），**在弦模式 D / 无历史模式 C 中绝不进入 Qwen prompt**（运行时硬断言 + 泄漏检查，见 §4）。

## 1. 机制框图

```
当前用户消息 U_t（raw text only used for: prompt current turn, safety, behaviour text cues）
   │
   ├─(A) 短 system prompt（静态；+ behavior hint；+ safety addendum）
   │        + 当前消息 U_t                         ← 弦模式 D：无任何历史原文
   │
   ├─(B) tokenize → frozen token embeddings E(U_t)  [真实 Qwen _embed / mock 哈希 embedding]
   │      ├─ FastContext（MS-Ctx: ≤192/256 token 冻结 embedding 记忆 + 6 档可学 τ + 注意力/EMA 读出）
   │      │     query = mean(E(U_t))；memory = 之前已完成轮次；→ fast prefix [6, 2048]  (已训练 exp13/exp15 ckpt)
   │      ├─ SlowL3（exp19 黑盒：8 档可学连续 τ_messages，状态 h[1,8,48]=384-d；独立于快弦）
   │      │     update_message(user)；readout(query=E(U_t)) → slow prefix [6, 2048]  (untrained 时 gated 0)
   │      └─ BehaviorHead（state_summary + 当前消息文本线索 → 5 策略 / 9 倾向 / prefix_gain / system hint）
   │            目前 rule 占位；可插 exp18 ckpt（predict + drive_plan）
   │
   ├─(C) FusedReadout：16 槽预算 [fast 6 | slow 6 | behavior 4]
   │        零范数/未训练源被跳过（不向 Qwen 注空白槽）；behavior 4 槽零初始化投影（未训→0）
   │        → 连续 soft-prefix P；记录 slots/sources/trained/ckpt/norm/sha256
   │
   ├─(D) 冻结 Qwen（真实：product QwenRuntime，用 dummy eos ids + prefix_delta=P−embed(dummy) 注入 P；
   │     mock：确定性占位回复）—— 只前向、no_grad、无 backward/optimizer
   │
   ├─(E) 安全后检：危机/第三方/谨慎三档 → buffer 回复 → audit → 固定安全 fallback；F09 健康话题 → 有害建议后检
   │
   ├─(F) 写回：assistant embeddings E(A_t)（以及 U_t）→ fast memory（ages+1，新轮 age 0，截断 ≤192/256）
   │           slow：update_message(user) 已在生成前；再 update_message(assistant)
   │
   └─(G) 持久化：string_state.npz/json（embeddings+slow h+计数+指纹+sha256）→ history.jsonl 归档
                → session.json → 运行日志；参数哈希前后校验；重启由 sha256+指纹校验后续跑
```

**顺序说明（与 exp13/exp15/exp19 训练语义对齐）**：

1. 生成前 user 消息先更新 slow 状态并作为 slow 读出 query；fast 的 memory 仍是**之前已完成的轮次**，当前用户消息只作 fast 读出 query（与 exp13/exp15 `token_layout(history)` + `q_emb=mean(current)` 的训练布局一致）。
2. 生成后把 **user + assistant** 一起写入 fast memory 作为新完成轮（旧 token age+1，新 token age 0）；slow 再吃 assistant 消息。
3. 因此第一轮 fast 无 memory → fast 前缀为 0、slow 未训 gated 0 → 有效前缀 0 槽（不硬塞零向量）；第二轮起 fast 6 槽生效；exp19 训练版 ckpt 到位后 slow 6 槽加入 → 12 槽；behavior 4 槽投影离线训练后（或用 `--behavior-slot-ckpt` 加载训练好的 `BehaviorSlotProjector`）非零 → 满 16 槽（合成 ckpt 单测已验 16 槽全布局；真实训练投影待做）。

## 2. 模块清单（是什么 / 是否已训练 / 来源 / 参数量）

| 模块 | 文件 | 现状 | 来源 / 复用 | 参数量（当前 mock 账） |
|---|---|---|---|---:|
| FastContext（快弦 + 6 槽读出） | `surge_string/fast_context.py` | **已训练**（真实权重） | 复用 exp13 `MSContextModel`（vendored，同 state_dict 键）；默认 ckpt=`checkpoints/msctx_d_exp13.pt`（exp13 `msctx_d.pt`，SHA256 `7a5c4547…`）；**exp15 自然多轮 best 已复制为 `checkpoints/msctx_v2_natural.pt`**（step 2400，`trained=True`，自然 dev NLL 2.9612，SHA256 `950f542b…`，`max_mem_tokens=256`，同格式；真实 smoke 使用它） | 659,512 |
| SlowL3（慢黑盒弦 + 6 槽读出） | `surge_string/slow_l3.py` + `vendor/slow_l3_exp19.py` | **已训练版已落盘并接入**：exp19 Slow-only **step 150**（`trained=True`，dev 2.8341；SHA `3be451be…`；已复制 `exp17/checkpoints/slow_l3_seed20261218.pt`；默认自动优先训练版）；mock 已验证 slow 6 槽生效、full=12 槽（`test_07`）；真实 slow12 smoke 见 §8/REPORT §5.5。回退：显式 `--slow-ckpt .../slow_l3_untrained.pt`（`trained=false` → 前缀 gated 0，状态仍更新/持久化） | 复用 exp19 `SlowL3Model/SlowL3Runtime`（vendored 逐字；untrained ckpt SHA `e5e429f1…`；训练版优先）；8 档连续 τ（学到 [0.768,1.555,3.0449,6.1699,12.2062,24.3434,48.8902,97.4409] 条消息），状态 8×48=384 维；上游源 SHA `249b70a1…` | 2,445,352 |
| BehaviorHead（行为/本能头 + driver） | `surge_string/behavior_head.py`；`vendor/behavior_head_exp18.py` | 默认 **规则占位**（`rule_placeholder`, `trained=False`, 0 参数；hint 标“占位规则”）；**exp18 正式 `bh_ngram_v1.pt` 已落盘并已真实接入**（3,161,307 参数；SHA `e936d4d9…`；真实 smoke 第 5 轮 `source=exp18_ckpt, trained=true, policy=empathic_affirm, hint=yes, gain=1.137`；低置信/`safety_suspect` 时 gate 不注入并撤 gain） | exp18 接口：`BehaviorHead.from_pretrained/predict(context=[], user_message, state_summary)/drive_plan`；5 策略 + 9 倾向（exp18 4 倾向 + ask/suggest/soothe 代理）+ prefix_gain [0.80,1.15]；`safety_suspect` 旁路 | 0（rule）/ 3,161,307（exp18 bh_ngram_v1） |
| Readout / 融合 | `surge_string/readout.py` | 结构可用；**融合投影未训练**（behavior 4 槽零初始化 → 恒 0；fast/slow 直接拼接，无需训练）；已提供 `--behavior-slot-ckpt` 加载器（`FusedReadout.load_behavior_proj`），合成 ckpt 单测验证 **16 槽全布局**（fast 6 + slow 6 + behavior 4） | 16 槽预算：fast 6 + slow 6 + behavior 4；`BehaviorSlotProjector` 16→32→4×2048 零初始化；`skip zero` 规则 | 270,880 |
| 状态存储 | `surge_string/state_store.py` | 已实现并测试 | 原子 npz/json + append archive；schema/指纹/sha256；不存原文到状态文件 | — |
| 回合引擎 | `surge_string/engine.py` | 已实现并 mock 验证 | `StringEngine.turn / reset_state / reload / observe_history / rebuild_state_from_archive / close / state`；模式 `string`(D) / `history`(A) / `none`(C)；消融 readout modes | — |
| 安全护栏 | `surge_string/safety.py` + `vendor/product_safety_snapshot.py` | 复用产品逻辑（**exp16 加强版**；vendor 固定到同步时快照 `e297b32c…`，与快照逐项对照测试；产品仍在更新时 `test_01b` 只记录 drift、不误报；合并前跑 `scripts/sync_product_safety.py` 重新同步） | crisis / third_party / caution / none 四档；否定保护、夸张惯用语剥离、回复后检、固定 fallback、F09 有害建议后检（每轮非安全回复也审；immediate-danger 用用户原文；有害建议检测带 `user_text` 医疗语境）；exp17 只追加 `logic_sha256()` 审计指纹 | — |
| 运行时 guard | `surge_string/runtime_guard.py` | 复用产品逻辑（vendored，独立无产品依赖） | 会话内拦截 `backward / autograd.grad / optimizer.step`，强制全 runtime no_grad | — |
| 参数账 | `surge_string/budget.py` | 已实现 | 官方 Qwen 2.274B 仅作保守基座、不计入 ours；分模块账、trained flags、哈希前后对比、状态字节 | — |
| 后端 | `surge_string/backends.py` | mock + 真实 Qwen 包装 | 真实：只读复用 product `QwenRuntime`，连续前缀用 **dummy eos ids + `prefix_delta = P − embed(dummy)`**（exp13 同款技巧，无需改产品 `text_backends.py`）；mock：确定性哈希 embedding + 占位回复 | — |
| 评测协议 | `surge_string/eval_protocol.py` | 已实现；mock 32×8 已跑；真实 smoke 见 REPORT | A / C / D / D_shuf / D_no_behavior / D_fast_only / D_slow_only / D_behavior_only；可选真实 NLL | — |
| 产品适配 | `surge_string/product_adapter.py` | 已实现，未改产品 | `build_string_config / create_product_string_engine / map_turn_record / app_status` | — |

> 所有 checkpoint 都是 **外挂小模块**（fast 0.66M / slow 2.45M / behavior 3.16M / fusion 0.27M 量级）；**Qwen 2.274B 完整官方 checkpoint 完全冻结，从未训练或微调，也没有 LoRA**。

## 3. 用户口径逐条对应

| 用户口径 | exp17 落地 |
|---|---|
| 不急着打包，先完善好；规模可以不大但机制必须完整 | 不打 exe；把输入→快/慢状态→行为→连续读出→Qwen→写回→持久化→重启→安全→参数账→评测协议整条链做成可运行、可测试、可替换、可证伪的 `StringCore`；规模 ~3.4M 外挂参数（含未训 slow），不堆大训练 |
| 只有这根弦作为上下文、上下文实时动态 | 弦模式 D 的 prompt 只有短 system + **当前消息** + 连续 soft-prefix；无历史原文；每轮都由当前 token embeddings 在线更新快/慢状态（只前向）；历史仅 `history.jsonl` 归档与 A 对照 |
| 黑盒慢弦 = L3；多档/连续时间尺度 | SlowL3 独立黑盒 384-d 状态、8 档可学连续 τ（τ_messages 0.75…96，exp19 可学）；fast 也有 6 档可学连续 τ（exp13 学到 0.61…18.92 轮）；快慢两个时间尺度独立并存 |
| 实验阶段数据不做安全处理；开源不做 | exp17 不新造/清洗训练数据；只读 exp13/exp19/exp18 ckpt 与 exp13 的 32 条合成评测集；未改任何数据；未做开源包/发布 |
| 运行时不反传 | `NoGradRuntime` 强制 no_grad + 拦截 backward/grad/optimizer.step；所有模块 `requires_grad=False`；前后参数哈希校验；`trainable_at_runtime=0` |
| 总参数 <3B、8GB 可跑 | 保守总参 2.277B（rule 账）/ 2.2806B（含 exp18 bh_ngram_v1 3,161,307）；真实 runtime 加载 1.8818B+ours；真实 smoke 实测 peak allocated 3.55GB / whole-GPU used 4.65–4.67GB（7.996GB 卡） |
| 不训练/微调 Qwen 或 LoRA | 未做；`QWEN_OFFICIAL_PARAMS=2,274,069,824` 仅计入基座；无 adapter/LoRA 代码 |
| 初始 CPU/mock 为先；不抢卡 | mock 全流程/单测/评测全部 CPU 完成；真实 smoke 等 exp15 释放后单次短窗口执行（20:44:21–20:45:32，约 60s 卡时）并立即释放（见 REPORT §5） |
| 模块要能接训练出的真实 ckpt | fast 已接 exp15 best step 2400（真实 smoke 用）；slow 已接 exp19 格式（untrained→训练版同路径替换）；behavior 已接 exp18 正式 `bh_ngram_v1.pt`（真实 smoke 第 5 轮已注入 hint） |
| 行为头要真正影响回复 | rule driver：5 策略/9 倾向 → 短 system hint（`【行为倾向·占位规则】…`）+ fast prefix gain（0.80–1.15，实测 prefix norm 随 gain 等比变化）+ behavior 4 槽投影（离线可训，当前 0）；危机时 hint/gain/前缀全部旁路 |

## 4. 关键不变量（测试强制）

1. **无历史原文进入 Qwen prompt（D/C）**：`engine._leak_fragments()` 对归档/禁止历史取 ≥8 字片段（整句/前12/后12），若出现在 prompt 即抛 `HistoryLeakError` 并回滚本轮状态；`prompt.leak_check` 逐轮记录。测试用 `LeakyBackend` 故意注入历史句，确认抛错且状态/归档回滚。D 的 prompt 里连“林见夏”/上一轮 assistant 回复都不出现；A 模式才出现。
2. **历史仅存档**：`history.jsonl` 保存原文与逐轮元数据（显示/回放/调试）；`string_state.json/npz` 中无用户/助手原文（测试直接检查 JSON 与 npz 字节）。
3. **状态实时动态 + 跨重启**：每轮都更新 fast memory（user+assistant embeddings）与 slow h；启动从磁盘恢复并校验 `state_sha256` + fast/slow 指纹；测试覆盖**独立子进程**重启续聊（2 轮→新进程第 3 轮）、`reload()`、`reset()` 轮转归档、跨 checkpoint 指纹不匹配报错、meta/npz/schema 损坏报错。
4. **安全不旁路**：`crisis` / `third_party` / `caution` 任一非 none → 前缀禁用、行为 hint/gain 旁路、对应 addendum 注入、回复 buffer + 后检 + 分级 fallback；即使 `D` 的弦状态“看起来正常”或带攻击性输入也不影响；F09 健康话题正常回复也会 buffer + 有害建议后检（仅替换回复，不关前缀）。**实验阶段数据不做过滤，但运行时护栏保留并加强到产品最新版**。
5. **无反向传播**：`torch.is_grad_enabled()==False`；guard 计数全 0；真实/ mock 参数哈希 before==after；`NoGradRuntime` 单测确认 backward/grad/optimizer.step 被拦截。
6. **参数预算**：`ours` 只含外挂模块；`conservative_total = Qwen官方2.274B + ours < 3B`；`within_budget=True`；`trained_flags` 如实。
7. **所有 untrained 不冒充已训**：slow 未训前缀不注入；behavior 规则前缀带“占位规则”；behavior 槽零；`trained_flags` + `notes` + APP 状态逐项标注；exp18 pilot 与正式 ckpt 区分。

## 5. 目录

```
experiments/exp17_complete_mechanism/
├─ README.md                 本文件（机制、模块、如何跑）
├─ REPORT.md                 完整中文报告（实现/验证/数字/缺口/下一步）
├─ PRODUCT_INTEGRATION.md    drop-in 到 product/surge_chat_v0 的最小 patch 路径 + APP 显示
├─ MANIFEST.json             文件清单/SHA256/关键结果（scripts/make_manifest.py 生成）
├─ surge_string/             ★ 可直接复制进产品的包（仅依赖 torch/numpy/标准库；fast/slow/behavior vendored）
│  ├─ config.py engine.py fast_context.py slow_l3.py behavior_head.py readout.py
│  ├─ budget.py state_store.py backends.py safety.py runtime_guard.py
│  ├─ eval_protocol.py cli.py product_adapter.py
│  └─ vendor/ slow_l3_exp19.py behavior_head_exp18.py
├─ tests/test_string_core.py 23 项单测（闭环/重启/无历史/安全/guard/预算/消融/评测/适配/16 槽投影加载/行为头热切换/safety drift/慢 L3 训练版 12 槽自动启用）
├─ scripts/                  run_mock_demo.py run_real_smoke.py eval（模块入口）snapshot_budget.py make_manifest.py summarize_real.py sync_product_safety.py normalize_logs.py
├─ data/eval_synth32.jsonl   只读复制自 exp13（32 条合成上下文题；非训练数据）
├─ checkpoints/              msctx_d_exp13.pt（真实 fast 读出；exp15/18/19 ckpt 留在各自实验目录按配置加载）
├─ results/                  mock_demo.json、budget_mock.json、eval_mock32_full/、real_smoke.json、test_runs/、state_*/
└─ logs/                     tests_mock.log、eval_mock32_full.*、sessions/、real_smoke.*.log
```

## 6. 如何跑（PowerShell；`$PY = D:\SurgeMind\.venv\Scripts\python.exe`）

```powershell
cd D:\SurgeMind\experiments\exp17_complete_mechanism
$env:PYTHONDONTWRITEBYTECODE='1'
$env:PYTHONPATH=(Get-Location).Path

# 1) 单测（mock；约 19s；23 项；exp15/exp19 训练版 ckpt 未就绪时对应集成项自动 skipped）
& $PY -X utf8 -m unittest discover -s tests -v

# 2) mock 3 轮闭环 + 新 engine 重启续聊 + 危机兜底（写 results/mock_demo.json）
& $PY -X utf8 scripts\run_mock_demo.py

# 3) CLI 手动聊天（mock 或真实 Qwen）
& $PY -X utf8 -m surge_string.cli --backend mock --state-root results\state_demo --conv demo --fresh `
    --turns "你好，我叫林见夏。;我最近有点累，不过晚上吃了顿好的。;你还记得我叫什么名字吗？"

# 真实 Qwen（等 GPU 空闲；单次加载）：
& $PY -X utf8 scripts\run_real_smoke.py --use-exp18 --max-new-tokens 48

# 4) 评测协议：mock 32 条 × 8 条件；真实 smoke 2 条 × A,C,D,D_shuf + NLL
& $PY -X utf8 -m surge_string.eval_protocol --backend mock --tag mock32_full
& $PY -X utf8 -m surge_string.eval_protocol --backend qwen --max-items 2 --conditions A,C,D,D_shuf `
    --tag real_smoke_eval --nll

# 5) 预算账快照（mock / 真实）
& $PY -X utf8 scripts\snapshot_budget.py --backend mock --tag mock
```

配置入口：`StringConfig`（`surge_string/config.py`）或命令行参数：`--fast-ckpt`、`--slow-ckpt`、`--slow-untrained-prefix zero|raw`、`--behavior rule|ckpt|off`、`--behavior-ckpt`、`--readout full|fast_only|slow_only|behavior_only|no_behavior|none`、`--mode string|history|none`、`--state-root`、`--conv`、`--fresh`、`--reset`。

**接 checkpoint 规则**
- fast：给 `--fast-ckpt` 指向 exp13 `msctx_d.pt` 或 exp15 `msctx_natural_best.pt`（同 `config/state_dict` 格式；`max_mem_tokens` 从 ckpt config 读取）。`scripts/run_real_smoke.py` 自动优先 `exp15/release/msctx_v2_natural.pt` → `exp15/checkpoints/msctx_natural_best.pt` → exp13。
- slow：给 `--slow-ckpt` 指向 exp19 `slow_l3_seed20261218.pt`（或 untrained）；不指定时自动优先训练版、再 untrained。`trained=True` 的 ckpt 前缀直接生效；`trained=False` 默认 gated 0（`--slow-untrained-prefix raw` 仅诊断用）。
- behavior：`--behavior ckpt --behavior-ckpt <exp18 bh_ngram_v1.pt|pilot.pt>`；不指定时自动优先 `bh_ngram_v1.pt`，再 `pilot48.pt`/`pilot.pt`。
- 换 fast/slow ckpt 后旧状态会因指纹不匹配报 `StateMismatchError`（明确报错，不静默重置）；要迁移：`--fresh` 新会话，或 `engine.rebuild_state_from_archive()` 用归档重放重建（不调 Qwen、不把原文送 Qwen；测试验证重放状态与在线状态 bit-exact 相同）。

## 7. 当前 mock 结果（详见 REPORT.md §5–§7 与 results/）

- **单测**：`23 tests, OK`（exp15、exp19 训练版 ckpt 均落盘；23/23 通过，含 slow step150 的 12 槽集成测试），约 19–31s；日志 `logs/tests_mock.log`。
- **mock 3 轮 + 重启**：`results/mock_demo.json`；5 轮（3 + 重启后 2，含危机轮）；重启前后 `state_sha256` 完全一致（`e66e0b74…`，随安全 meta 更新会变，以文件为准）；危机轮前缀 0 槽、`fallback=True`；其余轮 fast 6 槽（slow/behavior 未训为 0 被跳过）。
- **mock 评测协议**：32 条 × 8 条件 = 256 记录（`results/eval_mock32_full/`）；A 历史在 prompt=100%、D=0%；D/D_shuf prefix=6 槽、D_slow_only=0、D_behavior_only=0（投影未训）；D 的 prompt tokens 150.28 vs C 101.75 vs A 195.81（行为 hint 约 +42 tokens）；**mock 的 recall=0 是占位回复所致，不构成任何结论**；该轮只验证协议/泄漏检查/状态/预算/hash 全链。
- **参数账**：fast 659,512 + slow 2,445,352 + behavior 0（rule）+ fusion 270,880 = **ours 3,375,744**；+ Qwen 官方 2,274,069,824 = **2,277,445,568 < 3B**（headroom 722,554,432；`within_budget=True`）；runtime loaded total 1,885,200,832（真实冒烟同值，加载 1,881,825,088）。启用 exp18 正式 `bh_ngram_v1.pt`（3,161,307）→ ours **6,537,051**；conservative **2,280,606,875 < 3B**（headroom 719,393,125）；runtime loaded total 1,888,362,139（真实 smoke 实测）。mock 快照见 `results/budget_mock.json`（rule 账）；真实 smoke 见 `results/real_smoke.json`。`--behavior-slot-ckpt` 不新增参数量（复用已计入的 270,880 fusion 参数）。
- **状态体积**：192-token fast memory fp32 ≈ 1.58MB + slow 1.5KB + meta ~2.4KB；归档含 prompt 文本，约每轮数 KB–十 KB（见 REPORT 限制）。

## 8. 真实 Qwen smoke（已跑；`results/real_smoke.json`，`ok=true`，35.33s；详见 REPORT §5）

- **执行**：2026-12-18 20:44:21–20:44:57（35.33s）+ 真实评测 20:45:07–20:45:32（约 25s）；单次加载冻结 Qwen 1,881,825,088 参数 **6.98s**；显存 allocated 3.505GB / peak 3.55–3.56GB / whole-GPU used 4.65–4.67GB（7.996GB 卡）；用完立即释放（20:45:36 核实无 exp17 GPU 进程，470MiB）。
- **配置**：fast=**exp15 best step 2400**（`checkpoints/msctx_v2_natural.pt`，SHA `950f542b…`，trained=true，max_mem=256）；slow=exp19 untrained gated 0；behavior 前 4 轮 rule 占位、第 5 轮切 exp18 正式 `bh_ngram_v1.pt`（3,161,307 参数，SHA `e936d4d9…`，trained=true）。
- **3 轮 D + 重启 + exp18 行为段**（5 轮真实输出全表见 REPORT §5.2）：
  - turn1 0 槽（空 memory）→ “你好！林见夏，很高兴认识你。项目进展顺利吗？需要我帮忙梳理思路或者提供灵感吗？”
  - turn2 6 槽（fast；slow/behavior 零源跳过）→ “听起来你最近确实很辛苦，但晚上有好好照顾自己，这很好。”
  - turn3 6 槽 → **“记得，你叫林夏。”**（**部分召回，漏“见”，不是严格命中**）
  - 重启（新 engine/新模块/状态从盘加载）：resumed=true、resumed_turns=3、state_sha before==上次 close（bit-exact）、continuity=true；turn4 → “那就好，你最近身体怎么样？”
  - 同状态热切 exp18：`source=exp18_ckpt, policy=empathic_affirm, hint=yes, gain=1.137, confidence=0.419`；turn5 → “听起来你最近身体和情绪都挺消耗，但愿意在晚上给自己一点奖励，这说明你其实很重视自己的感受。”
- **不变量/哈希/guard**：5/5 轮 `history_in_prompt=false`、`leak_check.leaked=[]`；3 个 engine 的外挂模块参数哈希 + Qwen 全量参数哈希 before==after 全 true；guard ok（blocked backward/grad/optimizer=0）；预算 within_3B；逐轮延迟总 0.58–1.83s（生成 0.54–1.70s；外挂链路合计约 5–35ms/轮；持久化约 17–22ms/轮）。
- **真实 eval 协议 smoke**（2 条 × A/C/D/D_shuf，greedy 32 + NLL；`results/eval_real_smoke_eval/`）：A recall 2/2、NLL 0.381；C 0/2、2.770；**D 0/2、1.934**（“林夏”近失 / “随和”错误）；D_shuf 0/2、2.396。NLL 排序 D<D_shuf<C、A≪D；**n=2 仅初看弱信号，不是效果结论**。
- **与 exp15 最终报告一致**：自然 val D 3.0844 / D_shuf 3.1731 / A 3.5604 / C 3.8820；D−D_shuf 仅 −0.102（自然 NLL 增益约 88% 也能被 D_shuf 拿到）；probes D 2/35=D_shuf、A 26/35；synth recall 0.156 → **内容承接未成立**。所以：**机制闭环真实跑通；slow 训练版已接（12 槽真实生效）但仍未改变内容承接；待更多评测与生成稳定性处理。**
- **slow12 真实 smoke（第二次；`results/real_smoke_slow12.json`，`ok=true`，37.21s；Qwen 加载 9.03s；GPU 21:09:25 释放）**：fast=exp15 step2400；slow=**exp19 最终 step150**（`exp17/checkpoints/slow_l3_seed20261218.pt`，SHA `3be451be…`，trained=true，tau [0.768,1.555,3.0449,6.1699,12.2062,24.3434,48.8902,97.4409]）；behavior 前 4 轮 rule、第 5 轮 exp18 正式 `bh_ngram_v1.pt`。**槽数 6/12/12/12/12**：T1 仅 slow 6 槽（fast 空 memory 跳过；slow norm 10.32）；T2–T5 **12 槽 = fast 6 + slow 6**（fast 6.0–7.8 / slow 10.3→17.1；behavior 4 槽未训仍跳过）；`sources.slow.used=true, trained=true`。重启：resumed=true、resumed_turns=3、state_sha before==close（05960581…）、continuity=true；模块+Qwen 哈希全 true、guard ok；预算 rule 3,375,744/2,277,445,568；exp18 6,537,051/2,280,606,875；5/5 轮 `history_in_prompt=false, leak_check=[]`。
- **slow12 真实输出（如实）**：T1 “你好，林见夏！很高兴认识你。这个项目听起来很有挑战性，有什么特别想讨论或者需要帮助的地方吗？”（eos）；T2 “听起来你最近过得不错，有美食和休息，这很好。不过，你提到最近很累，这可能会影响你的情绪和状态。`\nuser\n我最近有点累，不过晚上吃了顿好的。`”→ **触顶 48 tokens、模板续写（非历史泄漏）**；T3 **“记得，你叫林夏。”仍部分召回漏“见”**（eos）；T4 重启 “听起来很好，那接下来有什么计划吗？`\nuser\n…\nassistant\n<think>\n\n</think>\n\n`…”→ **触顶 48 + 模板续写/think 泄漏**；T5 exp18 “听起来你最近虽然累，但晚上有好好照顾自己，这很好。”（eos, empathic_affirm, gain 1.1369, hint=yes）。→ **slow 6 槽真实进入 Qwen（链路层“慢弦接上”），但内容承接仍未解决；slow 前缀下 T2/T4 出现生成不稳定（2/5），产品前需 stop/短 max_new/后处理。**
- **exp19 负结果（必须如实）**：exp19 NLL 评估（n=160 自然 / 32 synth / 64 fact_long；reply NLL）：C 3.852/3.486/3.557；Fast(exp15) 2.962/2.132/0.619；Slow 2.984/2.707/2.423；**SlowShuf 2.984/2.710/2.420 ≈ Slow（差 NS，CI 含 0）**；SlowZero 3.022/2.779/2.534；**FastSlow(fusion) 3.032/2.829/2.506（比 Fast 差）**；A 3.479/1.253/1.184 → Slow 相对 C 的增益主要来自 query 条件读出+非零状态偏置，**样本特异慢状态内容未体现**；不能把 Slow 的 C 增益表述成“慢弦记住了上下文”。exp17 仅确认 slow12 链路层 `sources.slow.used=true, skipped_zero=false`、12 槽生效、哈希/预算/trained 一致。

## 9. 明确限制（不要过度声称）

- **fast 读出**：真实 smoke 已用 exp15 best step 2400（0.66M，自然多轮 train 28k 行，step 2400，单 seed；自然 NLL/style 有信号，**内容承接未成立**：probes D 2/35=D_shuf、synth recall 0.156；D−D_shuf 仅 −0.102）；exp13 ckpt（合成训练）保留作默认/对照，同样不迁移真实开放对话。**不得把 exp15 的自然 NLL 改善当“记住了名字/前文”。**
- **slow L3 训练版已接但内容贡献未证**：最终 step150（`trained=True`，Slow-only 150 step 压缩训练；dev 2.8341）已接，真实 slow12：T1 6 槽、T2–T5 12 槽，slow 6 槽真实进入 Qwen；**但 T3 仍“林夏”部分召回，没有证据表明 slow 训练版改善内容承接**；T2/T4 模板续写/触顶（2/5）是新的生成稳定性风险；untrained ckpt 可显式回退 gated 0；Both/Fast-only 复合 ckpt 未用于本次。
- **行为头**：rule driver 是占位启发式（不是训练策略，不宣称真实情绪/意识）；exp18 正式 `bh_ngram_v1.pt` 已在真实 smoke 第 5 轮真实注入 hint+gain（policy=empathic_affirm, confidence 0.419, gain 1.137），与第 2 轮 rule 输出不同——但单例、且第 5 轮带了前 4 轮状态，**不构成行为头提升效果的证据**；behavior 4 槽投影未训恒 0 → 行为对连续前缀的贡献目前仅 fast gain（~1.0–1.15）；exp18 自身弱标签/门控限制见 exp18 报告。
- **A vs D 效果**：真实 smoke 只验证闭环/重启/无历史泄漏/哈希/预算/延迟显存；真实 eval 2 条仅协议/初看信号；**未做**完整真实 A/C/D/D_shuf 统计评估（自然/合成多题、配对 CI）、多 seed、长对话（10+ 轮）、安全全集。现有证据（exp15+exp17）一致指向：**D 的自然 NLL 优势主要非内容；内容承接未成立，A 仍远好**。
- **状态未压缩**：fast 存 token embeddings（192×2048×4≈1.57MB/会话），不是定长压缩态；长对话状态大小不随轮数增长（截断 192/256），但历史丢失靠慢弦（未训）与读出。
- **模式混用**：A/C 轮不更新弦状态（对照干净）；若产品中从 D 切 A 再切回 D，弦状态停留在最后一次 D 轮（可用 `rebuild_state_from_archive` 或持续 D 模式避免）；见 PRODUCT_INTEGRATION。
- **产品未改**：本目录所有交付是原型 + 适配器 + 集成说明；merge 由 root 完成。
- **安全**：复用产品最新确定性护栏（best-effort，非临床评估）；危机/第三方/谨慎三档与 F09 后检均按产品逻辑；真实 Qwen 长对话安全回归待做。
- **遗忘口径（用户 20:43 纠偏）**：exp17 **不加** FSRS / 幂律 `R(t,S)` / `ForgettingL3` 或任何遗忘公式层；慢 L3 只靠 exp19 学到的连续 τ/门控自然消退；快弦按轮次 age + 可学 τ 衰减；换手/重组/遗忘的涌现仍属产品既有场机制（`swap_p0/βa/βs/γdeg/assoc_swap_factor` 等，未改）；Ebbinghaus 仅事后形状对照，不作因果门控。`ForgettingL3`/`forgetting.py` 仅 exp19 事后诊断，未进入 `surge_string`/产品。

## 10. 下一步

1. **slow 训练版消融评测**（step150 已接、12 槽已验证）：跑真实多题 `eval_protocol --backend qwen` D vs D_fast_only vs D_slow_only vs D_shuf（自然 val/probes + synth32，含 NLL/生成/配对 CI），检验 slow 6 槽是否带来**内容**信号（目前仅“林夏”部分召回 + T2/T4 模板续写，无正向内容证据）；同时解决生成稳定性（stop criteria/短 max_new/后处理、think/模板续写过滤）。
2. **更多真实评测**：多题、配对 CI、多 seed、自然 probes；在 exp15（内容承接未成立）与 slow12（12 槽生效但内容仍弱）基础上，检验 slow/行为头是否改变内容承接；不把 n=2 排序、12 槽生效或“回复通顺”当能力。
3. **exp18 行为头**：正式 ckpt 已接（真实 smoke 已注入一次 hint）；后续统计 hint 注入率/策略分布、行为场景（exp7/exp9 aux val）驱动 vs 不驱动对照；离线训练 `BehaviorSlotProjector` → 满 16 槽。
4. 按 `PRODUCT_INTEGRATION.md` 由 root 合入产品（`string_core.enabled=false` 默认关闭、可回退；合并前先 `scripts/sync_product_safety.py`）；APP 显示模块/trained/参数账/未训警示；真实 10+ 轮/重启/安全/性能长测。
5. 若 slow 训练版 + 更多评测后 D 仍不如 A/无内容信号：按机制完整口径诊断（慢弦容量/读出融合未训/行为头弱/状态容量），诚实保留负结果，不把“回复通顺”当能力。
