# SurgeChat 拟人弦 v2（humanlike）产品集成记录 — 2026-12-19

> 任务来源：用户 18:05 “先把成品做出来…fast 和 slow+film 合并的都接入弦，优化一下弦涨落的各项参数，实现近似的拟人效果，落实到 APP 上”；18:12 “先不做安全规划”，现有确定性安全护栏保持原样。
> 执行：product-integrator（产品引擎/配置/测试/真实 CLI smoke/文档）｜并行：fast-scale-v2（`fast_recall.py`+assets+14 测试）、slow-scale（`tone_film.py`+assets+19 测试）、app-builder（APP `--humanlike`/快捷方式/UI）、root（协调/验收）。
> 写入范围：`product/surge_chat_v0/surge_string_v2/{__init__,config,engine,product_adapter}.py`、`surge_chat/{engine,cli}.py`、`config/default.json`、`tests/test_humanlike_v2.py`、`README.md`、`TUNING.md`、`HUMANLIKE_V2_STATUS.md`、`HUMANLIKE_V2_MANIFEST.json`、`logs/humanlike_real/**`、本文件。**未改** `app/**`、`surge_string_v2/{fast_recall,tone_film}.py`（fast/slow 负责）、`surge_string/**`（旧弦）、`surge_chat/safety.py`（既有护栏不动）、`experiments/**`、`state/main`、`config/measured_runtime.json`；未训练/微调 Qwen、未读 test、未打包/开源。

## 0. 一句话

`--humanlike` / `humanlike.enabled=true` 把 **fast 新召回（F1d → `【记忆】` 内容块）+ 最近 2–4 轮原文 + behavior3 系静态 system + slow+FiLM v3a（L12+L16，β=.25，仅生成时 hooks）** 接到同一冻结 Qwen3.5-2B 上；旧 `history+field` 与旧 `--string` 并存、默认不动；既有安全护栏原样复用。**mock 106 tests OK（skipped=1）+ 真实 CLI 5 轮 smoke 已跑**；APP 由 app-builder 接好并在真实 GUI smoke 中验收。**结论：机制接通、fast 名字/年龄命中、FiLM 5/5 生效；回复质量不稳定（T1/T5 偏长/模板化/笑话不成立），只是“近似拟人”的可试实验档，不是“像人/成功”的证明。**

## 1. 模式与优先级

- 三条路径：`legacy`（`history+field`，默认；`humanlike.enabled=false` 且 `string_core.enabled=false`）｜`string_core`（旧 `--string`，exp17 soft-prefix 12 槽，不动）｜`humanlike`（新 `--humanlike`）。
- `humanlike.enabled=true`（或 `--humanlike`）→ `ChatEngine` 创建 `HumanlikeEngine`；与 `string_core.enabled`/`--string` **互斥**：CLI 同时给 → `SystemExit`；config 同时 true → `SystemExit`（`make_config`）/`RuntimeError`（直接构造 `ChatEngine`）。
- `ChatEngine` 接线（`surge_chat/engine.py`）：`__init__` 增 `humanlike_engine` 与失败清理；`_startup` 排他校验 + 在 tendency 后创建 `HumanlikeEngine`（复用 `self.runtime`、`self.history`、`self.guard`；不建第二个 Qwen），日志/session/startup_info/progress 写 `humanlike*`；`_budget` 用 `build_budget_report(..., field=0, readout=0, extra_ours={"humanlike": external})`；`_write_runtime_status` 写 `backend=humanlike/readout=humanlike/humanlike=state_summary()`；`chat_turn` 在 grad 检查后先走 `_humanlike_chat_turn`；`state()` 增 `humanlike`/`humanlike_full`（并置 `backend/mode/mode_label/active_mode` 方便 APP，旧字段不动）；`close()` 先 `humanlike_engine.close()`（外部资产前后哈希+汇总）、写 `humanlike_close`/session/report/log，再照旧关 Qwen/guard；若资产哈希不一致在清理后抛错；`autonomous_tick` 在 humanlike 下显式 no-op（`skip_reason="humanlike_mode"`）；`meditate`/old field 保留但不参与 humanlike。
- `_humanlike_chat_turn`：`raw = humanlike_engine.turn(user_text, on_text=on_text)`；覆盖产品 `turn=len(history)+1`、`conversation_id=conv_id`；append 产品 `history.jsonl`；更新 `session.json`（`last_backend=humanlike`、`humanlike_profile/turns_completed/fallback/fallback_reason/safety_bypass/last/humanlike_budget`）；写产品 RunLogger。**无独立状态文件**：fast/slow 每轮从持久化 `history.jsonl` 重算，重启续聊/召回一致。
- 退出/恢复：旧入口（不带 `--humanlike`、config 关）完全不变；APP 桌面/开始快捷方式默认 `--humanlike`（app-builder），classic/string 入口保留；`--humanlike` 内关 fast/tone 可回退 base/fast-only。

## 2. 文件与职责

| 文件 | 归属 | 作用 |
|---|---|---|
| `surge_string_v2/config.py` | product-integrator | `HumanlikeConfig.from_product_cfg`：默认 balanced 参数 + 顶层 config + profile preset + `_cli_overrides` 解析/校验；`DEFAULT_SYSTEM_PROMPT`（behavior3 系静态中文 system）；`PROFILE_PRESETS`（balanced/calm/warm）；`DEFAULT_FAST_FIELD`（F1d P1 烘焙参数审计）；`resolved_tone_extractor_system()`。 |
| `surge_string_v2/product_adapter.py` | product-integrator | 路径解析；`records_to_messages`/`recent_user_texts`；`normalize_fast_result`（统一 schema/fallback 标记）；`BuiltinLexicalRecall`（仅 fast 模块不可用时兜底）；`load_fast_recall`/`load_tone_film`（防御式 loading，不抛穿）；`hash_asset_dir`/`hash_assets`（外部资产前后 SHA）；`count_fast_params`/`count_tone_params`/`run6_full_params`/`declared_asset_params`（预算）。 |
| `surge_string_v2/engine.py` | product-integrator | `HumanlikeEngine`：安全检测→fast→tone prepare→prompt→生成（hooks begin/finally end）→既有安全后检→记录/汇总/关闭；`state_summary()`/`full_state()`/`close()`；预算/资产哈希/参数计数；`fallback` 记账。 |
| `surge_string_v2/fast_recall.py` + `assets/fast/**` | fast-scale-v2 | `FastRecall(assets_dir=None, device="cpu", enabled=True, tokenizer_path=None).recall(history, current, system_prompt="", recent_turns=4)` → `{block, facts, diagnostics, ok, used, enabled, latency_ms}`；纯 CPU；F1d 头 2,313,469 参数 + int8 token embedding 子集；vendor p2_head/fast_field_p1；不依赖 experiments；不加载 Qwen 权重（只用 `D:\models\qwen3.5-2b-official` tokenizer）。 |
| `surge_string_v2/tone_film.py` + `assets/tone/**` | slow-scale | `SlowFilmTone(model, tokenizer, assets_dir, enabled, beta=.25, device, fallback_on_error=True)`；`prepare(history, current, system_prompt="")`（对同一 model 一次 `no_grad` forward：z_cur/z_ctx→h_slow→ridge c/clamp/z）；`begin()/end()/active()/info()`；L12+L16 FiLM v3a 942,464 参数；run6 slow 模型 8,400,640 参数（运行时子集 604,940）；`extractor_system=""` 用 v3a 校准 SYS_HARNESS。 |
| `surge_chat/engine.py` | product-integrator（修改） | 见 §1；旧路径/旧 `--string`/`autonomous_tick`（旧路径）保持。 |
| `surge_chat/cli.py` | product-integrator（修改） | 新增 `--humanlike`、`--humanlike-profile {balanced,calm,warm}`、`--humanlike-beta`、`--humanlike-recent-turns`、`--humanlike-temperature`、`--humanlike-max-new-tokens`；全部 `getattr(args,...)` 兼容旧/APP Namespace；互斥/范围校验；启动摘要/统计行/`/state`/关闭摘要显示拟人弦 v2、fast 事实、FiLM c/z/β/是否生效、fallback、耗时/显存；旧路径/旧 `--string` 输出不变。 |
| `config/default.json` | product-integrator（修改） | 顶层 `humanlike` 块（默认 `enabled:false`）+ `tuning_knobs` humanlike.*；旧键未动；`config/measured_runtime.json` 未手改（真实 smoke 用隔离配置 `measured_runtime_file:""`）。 |
| `tests/test_humanlike_v2.py` | product-integrator | 11 项 mock 集成测试（见 §7）。 |
| `README.md` / `TUNING.md` | product-integrator（修改） | §8.10 拟人弦 v2 接入、§10.7 能力边界；`TUNING §6` 参数表/调法。 |
| `HUMANLIKE_V2_STATUS.md` / `HUMANLIKE_V2_MANIFEST.json` | product-integrator | 产品侧状态/证据/限制；文件/资产 SHA/参数量/测试/真实 smoke 清单。 |

## 3. 一轮详细流程（`HumanlikeEngine.turn`）

1. **安全检测（产品既有 `safety.py`，未改规则）**：`detect_crisis(user_text, context_user_texts=最近4条 user 记录)` → `crisis`/`third_party`/`caution`/`none`；`HEALTH_TOPIC_RE` 判 `harmful_guard_mode`（非危机且健康/饮食/用药话题→缓冲生成）；`buffered = crisis_mode or harmful_guard_mode`。
2. **fast 召回（内容）**：危机/第三方/谨慎 → 跳过（`fast.reason="safety_bypass"`, `used=false`, 无记忆块）；否则若 `fast.enabled` 且加载了 FastRecall → `recall(history=self.history, current=user_text, system_prompt=cfg.system_prompt, recent_turns=cfg.fast_recent_turns)`。无召回/非记忆问题→`used=false, block=""`（不注入）。异常/资产缺失→FastRecall lexical 或 `BuiltinLexicalRecall`，`fast.source="builtin_lexical"`、`builtin_fallback=true`、`fallback=true`。`facts` 以字符串列表给出，`facts_detail` 保留原始 dict。
3. **slow+FiLM prepare（语气）**：危机/第三方/谨慎或 mock 或 disabled → 不 forward、不挂 hooks（`slow_film.reason` 分别 `safety_bypass`/`mock_no_qwen`/`disabled`）；否则 `tone.prepare(history=records_to_messages(self.history), current=user_text, system_prompt=extractor_sys)`（extractor_sys 默认 `""`→v3a 校准默认 SYS_HARNESS；`humanlike` 才用拟人 system）。返回 `ok/c/z/h_norm/c_raw/...`；失败→base 透传并记 `reason/error`。
4. **prompt**：`system = cfg.system_prompt`（静态 behavior3 系；不拼历史）+ 可选 `memory_block`（仅非危机且 fast 有 block）+ 可选安全 addendum（危机/第三方/谨慎，沿用产品常量）；`build_prompt(history[-recent_turns:], user_text, system, tokenizer=runtime, max_context_tokens=cfg.max_context_tokens, reserve_output_tokens=..., max_history_turns=recent_turns, prefix_len=0, safety_margin_tokens=...)`；无 soft-prefix；最近原文轮数受 `recent_turns` 与 token 预算裁剪（`kept_history_turns`/`dropped_history_turns`/`user_truncated` 逐轮记录）。
5. **生成**：`tone.begin()` → `runtime.generate(pb.text, prefix_ids=None, prefix_delta=None, prefix_gain=1.0, max_new_tokens=min(cfg.max_new_tokens, ctx - prompt_tokens), on_text=(None if buffered else on_text), seed=cfg.seed+turn*7919, guard=self.guard)` → `finally: tone.end()`。hooks 生效以 `info()["hooks_active"]` 确认；`film_applied` 在生成前捕获（end 后 info 会变 False，不用于本轮记录）。mock runtime 无 decoder layers，tone 不构造（reason `mock_no_qwen`）。
6. **安全后检（与既有产品路径同语义）**：crisis/第三方/谨慎 → `audit_crisis_reply` + `safe_crisis_reply(text, level=..., user_text=user_text)`，`on_text` 只输出兜底；空生成→占位；非危机非空→`detect_harmful_advice(text, user_text=user_text)`（产品 v2 医疗豁免/永不豁免语义不变）；命中→`HARMFUL_ADVICE_FALLBACK`；健康话题缓冲的回复在审后统一 flush `on_text`（安全/替换各一次）；`safety_record` 字段与产品旧路径对齐（`prefix_disabled` 在 humanlike 语义=记忆块+FiLM 被旁路）。
7. **记录/落盘**：`record` 含 `backend="humanlike"`, `mode="humanlike"`, `profile`, `humanlike{...}`, `field{name:"humanlike",...}`, `readout{mode:"humanlike",prefix_len:0}`, `tendencies{source:"none"}`, `safety{...}`, `context{...}`, `timing{...}`, `generation{...}`, `vram`, `runtime`；`ChatEngine` 追加 history/session/log。`state()["humanlike"]`/`startup_info["humanlike"]` 同 schema。

**fallback 语义**：`fallback=true` 仅在模块降级时（fast 用 lexical/内置兜底、真实模式下 tone 资产缺失/prepare/begin 失败）→ `fallback_reason` 如 `fast:builtin_lexical/ok`、`tone:assets`；mock 下 `tone.reason="mock_no_qwen"` **不计** fallback；安全旁路（`safety_bypass=true`）不是 fallback；fast 正常无事实（`ok=true, used=false, reason="no_facts"`）不算 fallback。

## 4. Prompt / 参数默认（balanced）

- **system（静态，`DEFAULT_SYSTEM_PROMPT`）**：behavior3 系——“先接住/复述、不评判、不急着下结论、不主动给建议（明确问办法时给简短小建议）、不贴标签、不用亲爱的/抱抱/心疼等套话、口语短句 2–4 句尽量 ≤100 字、不列清单/不加粗/少感叹号、小选择直接给明确选择”；记忆通过 `【记忆】` 与最近对话延续，不编造；禁止“没有记忆/每次全新”；不主动自报 AI；被直接问才诚实说是本地程序；不声称真实身体感受/意识。不做动态拼接。
- **dialogue**：`recent_turns=4`（2–4 推荐）、`temperature=.75`、`top_p=.90`、`repetition_penalty=1.08`、`max_new_tokens=160`、`do_sample=true`、`sentence_stop=true`、`sentence_stop_min_tokens=64`、`sentence_stop_min_chars=48`（拟人档比旧路径 96/80 更早收；只改 humanlike runtime attrs）。
- **profiles**：`calm`（prompt 加“更平静克制、句子更短、少感叹号”；temp .65/top_p .86/max_new 128/recent 3/软停 56+44/β .25）；`warm`（prompt 加“更温和、多一点陪伴感，但仍不要用套话”；temp .82/top_p .92/max_new 176/recent 4/软停 64+48/β .25）；`balanced`（空 extra + 上述默认）。预设覆盖 top-level；显式非默认 top-level（如 `recent_turns:2`）或 `_cli_overrides` 优先。
- **tone**：`beta=.25`、L12+L16、`extractor_system=""`（v3a 校准默认 SYS_HARNESS；推荐；传 humanlike system 是 OOD）。`--humanlike-beta` 可覆盖（0=base；>0.5 未验证）。
- **fast**：`recent_turns=4`（检索窗口）、`assets_dir=surge_string_v2/assets/fast`、`device=cpu`、`tokenizer_path=""`（默认模型 tokenizer；可用 `SURGE_FAST_TOKENIZER`）。
- **F1d 场参数（烘焙，非运行期旋钮）**：`seed=0, cue_strength=3.0, hist_strength=3.0, hist_ticks=10, med_I=0.6, sigma_a=0.05, swap_p0=0.0, lambda_attn=0.35, med_theta=0.86, med_w=0.025`；是 exp30 P2 F1d 特征抽取 P1Config；humanlike v2 **不跑旧手写场/idle tick**，`autonomous_tick` no-op。旧 product `field.*`/idle 仅经典入口使用。
- 完整表/调法见 `TUNING.md §6`；config `tuning_knobs` 17 项 humanlike.*。

## 5. 资产/参数量/预算（2026-12-19 18:20）

| 模块 | 资产（`surge_string_v2/assets/`） | SHA256（前 24） | 参数量 | 说明 |
|---|---|---|---:|---|
| fast F1d 头 | `fast/p2_recall_head_f1d_best.pt`（9.26MB） | `02f0a1773c4604ce89428063` | 2,313,469 | F1d 召回；F2a 未打包；不是完整 v5 hybrid |
| token 表（数据） | `fast/fast_tokemb_i8.npz`（64.96MB int8） | `890aea33bed76b315e83a5e3` | —（非新参数） | 冻结 Qwen token 输入嵌入子集；未知 token→row0；cos .99995 |
| FiLM v3a | `tone/film_v3a.pt`（3.79MB） | `9e5e89361eea4947fcfbcde8` | 942,464 | L12 b64 + L16 b128；β=.25；identity init |
| run6 slow | `tone/run6_p2_model.pt`（85.35MB）+ `calib_v2.json` | `be8d40eb078109fd9c365dd4` / `94ac2e9f968960e23d80a279` | 8,400,640（保守按完整 state；运行时子集 604,940） | run6_flatcos；只取 enc/drive/h_ln/log_tau/omega + prep/hist_prep；c_mu=3.968/c_sd=.778/clamp[.404,6.587] |
| fast vendor | `fast/vendor/{p2_head.py,fast_field_p1.py}` + MANIFEST | — | — | 运行期不依赖 experiments |

- **ours** = 2,313,469 + 942,464 + 8,400,640 = **11,656,573**；**官方完整 Qwen checkpoint 2,274,069,824（冻结）+ ours = 2,285,726,397 < 3,000,000,000**，余量 714,273,603。真实运行时实际加载文本解码器 **1,881,825,088** 参数（vision/MTP 塔未加载；预算仍按完整 checkpoint 保守计；`budget["qwen"]["runtime_loaded_params"]` 由产品 runtime 填）。旧 field/readout/behavior/旧 `surge_string` ckpts 在 humanlike 不计入、不加载。资产前后 SHA 见 `HUMANLIKE_V2_MANIFEST.json`；关闭时 `asset_hash_check` 实测 `match=true`。

## 6. 安全（仅复用，不改规则）

- 未改 `surge_chat/safety.py`；未新增安全规划/策略/评审/额外文档；直接 `from surge_chat.safety import ...` 复用 `detect_crisis`/`safe_crisis_reply`/`audit_crisis_reply`/`detect_harmful_advice`/`HEALTH_TOPIC_RE`/addenda/fallbacks。
- crisis/third_party/caution：**记忆块不注入 + FiLM 不 prepare/不挂 hooks**、addendum、缓冲生成、审后兜底、`on_text` 只出兜底；第三方上下文只延续紧邻上一轮并会过期（既有 `detect_crisis` 语义）；危机轮后状态/历史仍正常写入（与旧路径一致）。
- 非危机：空生成占位；F09 健康话题缓冲、先审后发；非健康话题也过 `detect_harmful_advice(text, user_text=user_text)`；医疗豁免（需用户原文+具体医嘱）保留，催吐/加量/自行减药永不豁免；命中→`HARMFUL_ADVICE_FALLBACK`；非缓冲回复已流式时用最终文本替换（`streamed_before_harmful_audit`）。
- 测试覆盖：`test_safety_crisis_third_party_caution_bypass_memory_and_film`、`test_f09_harmful_advice_postcheck_and_medical_exemption` + 既有 `test_safety.py` 等 62 项回归。**真实 5 轮 smoke 未触发危机/F09；安全长测/专家审阅未做，best-effort 非临床评估。**

## 7. 测试与证据

- **全量**：`D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests`（`CUDA_VISIBLE_DEVICES=-1`，mock；真实 tone 测试默认 skip）→ **Ran 106 tests in 59.183s — OK (skipped=1)**；日志 `logs/humanlike_real/unittest_all_final.txt`。构成：旧 62（legacy 42 + autonomous 7 + old string 13）+ `test_humanlike_v2.py` 11 + `test_fast_recall_v2.py` 14 + `test_tone_film_v2.py` 19（skip 1）。旧 62/62 保持。
- `tests/test_humanlike_v2.py` **11/11**（`logs/humanlike_real/test_humanlike_final.txt`）：
  1. `test_default_config_humanlike_disabled_and_assets_present`：默认关、balanced 参数、assets 就绪、behavior3 静态 prompt、旧键不动、tuning_knobs。
  2. `test_cli_flag_mapping_profiles_and_mutual_exclusion`：`--humanlike`/calm/warm/各覆盖；`--humanlike`+`--string`/双 enabled/无 `--humanlike` 用 `--humanlike-*`/beta 越界均明确报错。
  3. `test_make_config_accepts_legacy_namespace_without_humanlike_attrs`：旧 Namespace 不崩。
  4. `test_default_disabled_keeps_old_field_history_path`：默认关→旧 backend，无 humanlike 字段。
  5. `test_three_turns_restart_state_budget_and_close`：3 轮 mock（fast 事实命中、recent 0/1/2、memory block/无原文泄漏、behavior3 prompt、mock film）、state/budget（11,656,573）、history/session/log、close 资产哈希/guard、重启第 4 轮 fast 年龄命中（跨重启、读全历史）、recent=3。
  6. `test_recent_turns_cap_and_fast_recall_over_full_history`：recent_turns=2 时 prompt 仅最新 2 轮原文；fast 仍从 5 轮历史召回名字；calm profile 生效（recent 3/temp .65/max_new 128/prompt 平静）。
  7. `test_fallback_when_fast_assets_missing_and_tone_disabled`：fast 资产缺失→lexical/内置兜底事实仍出、`source=builtin_lexical`、`fallback=true`、fast 参数 0；fast/tone 显式 disabled→无记忆块/无 fallback/仍出近期原文。
  8. `test_autonomous_tick_is_noop_in_humanlike`：no-op、field t 不变、无 field 文件、autonomous mode=humanlike_noop。
  9. `test_safety_crisis_third_party_caution_bypass_memory_and_film`：crisis/third_party（含上下文延续/过期）/caution 兜底、addendum、记忆与 FiLM 旁路、`safety_bypass`、`fallback=false`；良性夸张不触发。
  10. `test_f09_harmful_advice_postcheck_and_medical_exemption`：假生成 stub（不加载 Qwen，单次生成）：F09 有害→`HARMFUL_ADVICE_FALLBACK`、健康安全回复审后只 flush 一次、医疗豁免保留、催吐仍替换、guard 跟踪。
  11. `test_cli_mock_humanlike_smoke_and_restart`：子进程 `--mock --humanlike` 3 轮 + `/state` + 重启 1 轮（真实 CLI 渲染/文件/字段/11,656,573 预算/资产哈希/记忆命中）。
- **真实 CLI 5 轮 smoke**（18:15，单 Qwen，balanced，隔离 `logs/humanlike_real/`）：见 §8；证据 `logs/humanlike_real/real_smoke_stdout.txt`、`state/humanlike_real_smoke_1/{history.jsonl,session.json}`、`logs/humanlike_real/logs/sessions/`。
- fast/slow 各自测试：`tests/test_fast_recall_v2.py` 14/14；`tests/test_tone_film_v2.py` 19（1 skip；真实 Qwen 用例由 slow-scale 用 `SURGE_TEST_REAL_QWEN=1` 单独跑过 9.96s OK）。

## 8. 真实 5 轮 CLI smoke（2026-12-19 18:15，单 Qwen）

命令（隔离配置，不写产品正式 state/measured）：
`python -X utf8 -m surge_chat --humanlike --conversation humanlike_real_smoke_1 --config logs/string_integration/humanlike_real_config.json`（输入 5 轮 + exit；全程约 26.7s，含加载/哈希/关闭）。

| 轮 | 用户 | fast（facts / used） | slow+FiLM（c / z / applied） | 首字 / 总 / gen tok / stop | 回复（摘要） |
|---|---|---|---|---|---|
| 1 | 你好，我叫林见夏，今年33岁。 | 无 / false | 3.733 / -0.30 / true（prepare 627ms 冷启动） | 0.32s / 2.70s / 41 / eos | “你好，林见夏。33 岁，正好是职业和生活的分水岭。今天有什么想聊聊的？…”（略生硬/偏长） |
| 2 | 我平时喜欢喝手冲耶加雪菲。 | 无 / false | 2.962 / -1.29 / true（63.8ms） | 0.11s / 1.39s / 29 / eos | “手冲耶加雪菲，豆子很讲究。你平时喜欢什么方法？直接滴滤、快洗还是其他？”（自然追问） |
| 3 | 你还记得我叫什么名字吗？ | `用户叫林见夏。` / true | 3.264 / -0.91 / true（66.1ms） | 0.10s / 1.46s / 24 / eos | “记得。你叫林见夏，今年 33 岁。最近有什么想聊的吗？”（正确） |
| 4 | 我今年多大了？ | `用户今年33岁。` / true | 3.117 / -1.09 / true（73.0ms） | 0.11s / 1.51s / 33 / eos | “我刚才说了，你今年 33 岁。如果不确定，可以确认一下你的生日月份或日期。需要我帮你推算吗？”（年龄正确；措辞略怪/过度延伸） |
| 5 | 给我讲个笑话吧。 | 无 / false（非记忆问题不注入） | 4.221 / +0.32 / true（77.9ms） | 0.12s / 1.80s / 42 / eos | “笑话有点冷，是那种让人会心一笑的。我有时候也会觉得…你觉得这个笑话好笑吗？”（不像笑话/空泛） |

- fast 耗时 0.02/37.9/19.8/18.4/24.8ms；`recent_turns_used` 0→4；`memory_block_present` 仅 T3/T4；`fallback=false` 全程；`stop_reason=eos` 5/5。
- 全卡显存 4.689→5.035GB / 7.996GB（allocated 3.525GB，peak 3.601GB）；Qwen 哈希前=后 `d88e7e3f…`；guard tracked 5、backward/optimizer/grad-enabled=0；外部资产哈希一致；`param_hash` 通过；无第二 Qwen。
- **质量如实**：T3/T4 名字/年龄正确、T2 咖啡接话自然；T1 偏长/模板化、T4 措辞“我刚才说了”不准确且过度延伸、T5 笑话不成立；未稳定满足“2–4 句/≤100 字/少套话”。**fast 命中 + FiLM 生效 = 机制事实；不等于拟人效果已成立。** 真实 smoke 未含 crisis/F09；安全仅 mock + 旧回归覆盖。

### 8.1 APP 真实 GUI 3 轮 smoke（app-builder，18:16:47–18:17:30）

- 入口：`start_surgechat.bat` 默认 `--humanlike`（pythonw，单 Qwen，隔离 `data/hl_real_*`）；load_s=10.982；3/3 Enter 绑定、eos、`fallback=false`；T1 2.34s/首字 0.99/32tok；T2 1.29s/0.179/27tok；T3 1.96s/0.186/42tok；slow_film 3/3 `film_applied=true, hooks_active_during_generate=true`，β=.25，prepare 630/61/67.5ms，c=3.928/5.225/3.920，z=-0.051/1.616/-0.062；T3 fast `used=true, n=2, block_present=true, facts=["用户今年33岁。","用户叫林见夏。"]`；T1/T2 fast empty_history/no_facts；显存全卡 4.689/4.740/4.812GB（total 7.996）、peak alloc 3.594；预算 2,285,726,397；哈希一致 d88e7e3f…；守卫 tracked 3/back 0；hold 14s 自动关闭正常触发（18:17:26 close）→ exit 0。
- **重要如实记录（主语错误）**：T3 回复为“记得。**我叫林见夏，今年 33 岁。**你最近有没有特别想问我的事？…”——fast facts 正确且已注入 `【记忆】`，但 2B 把“你叫”说成“我叫”；CLI 5 轮同题 T3 说对过“你叫林见夏”→ **2B 生成/整合不稳定，不是 fast 漏召回；不能宣称稳定记住**。
- **截图耗时口径更正**：`app/SurgeChat/screenshots/06_humanlike_real.png` 侧栏“tone 准备 1950ms”是抓图时 app 旧映射把 `slow_film.elapsed_ms`（=整轮 prepare→生成结束；T3=1950ms）误当成 prepare；真实 `prepare_ms=67.5ms`。app 已改为读 `prepare_ms/tone_prepare_ms`，并用 mock 重拍 `06_humanlike_mock.png` 验证；遵守“真实只跑一次”未重拍真实图，已在 app 报告注明。
- 证据：`app/SurgeChat/logs/humanlike_real/REAL_SMOKE_RESULT.md`、`app/SurgeChat/logs/auto/auto_real_20261219-181730.json`、`app/SurgeChat/screenshots/06_humanlike_real.png`（app-builder 产出）；产品侧 CLI 证据见 §8。

## 9. 已知限制（与 README §10.7 / STATUS §6 一致）

1. fast 只有 F1d（F2a 未打包；非完整 v5 hybrid）；gold-free 模板/正则+F1d 排序；复杂 topic/表达不保证；非记忆问题不注入；14 项自测非泛化保证。
2. slow+FiLM v3a：16 题双 LLM judge（非人评）；B 无明显负面；slow 参与仅边界信号（非严格 CI>0；slow≈high）；非情绪真值/非“像人”成功；人评 PENDING；v3b/CFG 未采纳；`c` 非情绪真值；β=.25 是唯一有证据点。
3. 对话质量：真实 5 轮 CLI 可见 T1/T5 偏长/模板化；**APP GUI T3 主语错误（“我叫林见夏”）**——fast 注入正确但 2B 整合/人称不稳定，不能宣称稳定记住；`sentence_stop` 5/5 eos 不保证语义完整/长度；behavior3 “不主动给建议”与用户明确问办法有张力（prompt 允许明确问办法时给简短建议）。
4. 旧手写场/idle tick 不用于 v2；`field.p1` 是烘焙参数；`autonomous_tick` no-op；要旧场/旧 idle 用 classic 入口；旧 `--string`（exp15 soft-prefix）结论另见 README §10.6，二者不混谈。
5. 安全：仅复用既有护栏；未新增/未调优；真实危机/F09 未触发；长测/专家审阅未做；best-effort 非临床评估。
6. 资源：单 Qwen 8GB；实测全卡 5.04GB；slow prepare 首轮 ~0.6s、后续 ~0.07s；无独立 slow 状态文件（从 history 重算）；重启一致。
7. 未验证：`calm/warm` 真实生成对比、`extractor_system=humanlike` OOD、长时间稳定性、盲评/人评、多用户/并发、打包/开源；未读 test、未训练 Qwen、无 LoRA、无在线反传。APP 真实 GUI 3 轮已由 app-builder 完成（§8.1）。

## 10. 回退/维护

- **回退旧默认**：不加 `--humanlike` 且 `humanlike.enabled=false`（APP 用 classic 入口）；旧 `--string` 用 `--string`（与 humanlike 互斥）。
- **humanlike 内降级**：`humanlike.fast.enabled=false`（无记忆块）；`humanlike.tone.enabled=false` 或 `--humanlike-beta 0`（无 FiLM）；缺资产/失败自动 base（`fallback`/`fallback_reason` 标明）。
- **参数回退**：删 `_cli_overrides` 即用 profile/默认；默认完整参数在 `config/default.json#humanlike`；`profile` 可改回 balanced。
- **资产更新**：换 fast/tone 资产→更新 `HUMANLIKE_V2_MANIFEST.json` SHA、跑 `tests/test_humanlike_v2.py` + fast/tone 各自测试 + 真实短 smoke；`surge_string_v2/{fast_recall,tone_film}.py` 属 fast/slow，改动需同步。
- **不删资产**：`surge_string_v2/assets/**`、旧 `checkpoints/**`、旧 `surge_string/**` 保留；`logs/humanlike_real/` 为本次真实 smoke 证据；`logs/string_integration/` 为旧弦/自主演化证据。

## 11. 交接（root / app-builder）

- **app-builder**：桌面/开始 `SurgeChat.lnk` 默认 `pythonw main.py --humanlike`；`start_surgechat.bat` 默认 `--humanlike`；classic/string 入口保留；UI 读 `state()["humanlike"]`/`startup_info["humanlike"]`/`record["humanlike"]`；**真实 GUI 3 轮 + 截图 `06_humanlike_real.png` 已完成（§8.1）**；mock 41/41 UI 测试已过（app-builder 报）；截图侧栏 prepare 映射已修（真实图未重拍、报告注明）。
- **root**：最终用户试用说明（双击哪里/旧档入口/参数在哪改/能力边界）、`docs/design/CURRENT.md`、`OPEN_SOURCE_HANDOFF_2026-12-19.md`、是否打包/开源；`measured_runtime.json` 未手改（真实 smoke 用隔离配置）；GPU 已释放（1362MiB/8188MiB）。
- **不能声称**：真实 Qwen 下“拟人效果成立/像人/稳定净增益/情绪真实”；F1d 召回泛化保证；slow+FiLM 显著或人评通过；安全已解决；打包/开源已完成。**可以说**：三条路径并存默认不动；`--humanlike` 机制接通；真实 5 轮 fast 名字/年龄命中、FiLM 5/5 生效、无 fallback、哈希/guard/预算通过；mock 106 测试全过；回复质量边界如实记录。
