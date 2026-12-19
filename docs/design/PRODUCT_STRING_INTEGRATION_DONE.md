# 产品弦模式集成完成记录（exp17 → `product/surge_chat_v0`）

> 时间：2026-12-18 20:27–21:10（Asia/Shanghai；20:27 起首版，21:05 更新 slow 训练版/正式行为头/12 槽）｜执行：product-integrator 子智能体｜root/lead 协调
> 写入范围：`product/surge_chat_v0/`（新增 `surge_string/`、`checkpoints/` 外挂 ckpt、`tests/test_autonomous_tick.py`、`tests/test_string_core_product.py`、`scripts/sync_string_safety.py`；修改 `config/default.json`、`surge_chat/engine.py`、`surge_chat/cli.py`、`README.md`）+ 本记录。
> **未改**：`app/`、`product/surge_chat_v0/surge_chat/safety.py`（当前 v2 定稿）、`experiments/`、旧数据/旧实验、`config/measured_runtime.json`；**未加载真实 Qwen/未占 GPU**（全部 mock + 单测）；未删任何既有项目文件。
> **状态：mock/单测/静态集成已验证；真实 Qwen smoke 待 root 执行（本文不声称真实 Qwen 已验证或已上线）。**

---

## 0. 一句话结论

- 训练出的外挂模块现在**在产品里真的被加载与使用**：`--string`（或 `string_core.enabled=true`）创建 `StringEngine`，fast（exp15 final）6 槽 + slow（exp19 训练版 step150，trained=true）6 槽 + behavior（exp18 正式 `bh_ngram_v1`，行为策略/hint/gain；4 槽投影未训恒 0）→ 16 槽预算连续 soft-prefix（**实际注入 12 槽 = fast 6 + slow 6；首轮仅 slow 6**）→ 冻结 Qwen；prompt 只有静态 system + 当前消息，历史原文不进 Qwen（运行时泄漏检查）。默认 `enabled=false`，旧 field+history 路径**完全不变**。
- 产品测试 **62/62 PASS**（旧 42/42 保持 + 自主演化 7 + 弦集成 13；新增 slow untrained 回退用例）；隔离 CLI mock 覆盖 `--string` 2 轮→重启续聊→`/mode history`、`--string-mode history`、`--string-mode none` 与默认旧路径，stdout 与状态/日志已落盘（见 §7）；**12 槽 mock 证据**：turn1 `fast:0/slow:6`，turn2 `fast:6/slow:6`（12/16），重启续聊仍 12。
- **能力边界（exp15 最终口径，必须保留）**：自然 96 轮 NLL：**D 3.0844 / C 3.8820 / D_shuf 3.1731 / A 3.5604**；D−C 约 **88%** 的增益用错状态 D_shuf 也能拿到 → 主要是 query/风格性软前缀，不是内容承接；自然探针生成召回 **D 2/35 = D_shuf 2/35**（A 26/35）；事实注意力≈初始化；synth recall 0.156（远低于 exp13 .719）。**结论：自然 NLL/风格迁移有信号，但自然上文事实承接未成立，不能称“弦即上下文”；产品默认仍 history/A，string 仅实验模式。** 详见 §8。
- 自主演化接口 `ChatEngine.autonomous_tick(n=1)` 已可用（APP idle 调度已对接并通过 mock 专项）；弦模式下暂为显式 no-op；自适应/事件驱动调度由 root/APP 继续扩展。

---

## 1. 文件清单与改动锚点

### 1.1 修改的产品文件

| 文件 | 关键改动（按函数/锚点；行号为本记录时刻） |
|---|---|
| `product/surge_chat_v0/surge_chat/engine.py` | 顶部 import `surge_string.product_adapter`；`_compact_string_close` L83；`__init__` L107 初始化 `string_engine/string_mode` 并在启动失败时清理；`_startup` L156：`string_core.enabled` 时创建 `StringEngine`（复用 runtime、mock 用 `MockStringBackend`）、session/startup_info/logger 记录 `string_*`、失败清理；`_budget` L408：弦模式只计 Qwen 官方完整 checkpoint + `string_engine.budget` 外挂（field/readout 计 0），附加 `budget["string_core"]` 摘要；`_write_runtime_status` L446：弦模式写 `string_core`/mode/field_backend；`chat_turn` L494 开头弦分支；`_string_chat_turn` L730（`StringEngine.turn(..., forbidden_history=self.history)`、`map_turn_record`、产品 turn/conv id、写 `history.jsonl`/`session.json`/logger）；`set_string_mode` L770；`autonomous_tick` L848 + `_mark_autonomous_persisted` L839；`state` L989 增加 `string_core`/`string_core_full`/`autonomous`；`close` L1059 收尾 StringEngine（外挂哈希+状态保存）、写 `string_core_close`/session/report/log、异常清理后再报错；`chat_turn`/`meditate`/`close` 在场状态落盘后 flush pending 自主 tick。 |
| `product/surge_chat_v0/surge_chat/cli.py` | 新增 `--string`、`--string-mode {string,history,none}`、`--fast-ckpt`/`--slow-ckpt`/`--behavior-ckpt`/`--behavior-mode`、`--no-autonomous`、`--tick-seconds`、`--no-adaptive`；`make_config` L136–168 全部新参数用 `getattr(args, ...)`（兼容 APP/旧 Namespace）；`print_startup_summary` 显示弦模式/模块 trained/前缀预算/弦状态/弦日志；`print_stats` 弦记录分支 `print_string_stats`；`print_state` 纳入 `string_core`/`string_core_full`/`autonomous`；REPL 增 `/mode string|history|none`；关闭摘要打印弦模块哈希/弦状态轮次/自主演化累计；旧 CLI 默认输出/行为不变。 |
| `product/surge_chat_v0/config/default.json` | 顶层新增 `string_core` 块（L143；默认 `enabled:false`）；`field` 新增 `tick_seconds:0.2`、`autonomous_evolution:true`、`autonomous_save_every_ticks:5`、`autonomous_adaptive:true`、`autonomous_min_tick_seconds:0.05`、`autonomous_max_tick_seconds:1.0`（L43–48）；`tuning_knobs` 增 `string_core.*` 与 `field.*autonomous*` 说明；其余键未动；未手改 `config/measured_runtime.json`（SHA `aa3b6daf…`，mtime 仍 20:05）。 |
| `product/surge_chat_v0/README.md` | 增补 §1 提示、§8.9 弦核心实验模式接入（启用/ckpt/预算/安全/自主演化/mock 验证）、§10.6 能力边界（exp15 最终结论、exp17 real smoke、高 `max_new` 风险、未训/占位、A/C、换 ckpt、未验证项）。 |
| `product/surge_chat_v0/scripts/sync_string_safety.py` | 新增：产品 `surge_chat/safety.py` → `surge_string/vendor/product_safety_snapshot.py` + `surge_string/safety.py` = 快照逐字 + `logic_sha256()`；写 `vendor/PROVENANCE.json`；`newline="\n"` 保证 snapshot 是 vendored 的字节前缀。 |

### 1.2 新增/复制的产品文件

- `product/surge_chat_v0/surge_string/`：由 `experiments/exp17_complete_mechanism/surge_string/` 复制（剔除 `__pycache__`），并做下列产品化修改：
  - `product_adapter.py`：`build_string_config` 增 `n_slots`/`behavior_slot_ckpt`/`store_prompt`/`crisis_allow_state_writeback` 映射；`map_turn_record` 补齐产品 CLI/logger/APP 依赖字段（`context.gen_tokens/total_tokens/limit/...`、`readout.n_slots/requested_n_slots/fast_gain/...`、`tendencies.directive_text/safety_suspect`）；`app_status` 修复 behavior ckpt 路径（字符串→路径/SHA）、增 `checkpoint_sha256`/`paths`、disclaimer 动态化。
  - `budget.py`：`param_hash_snapshot` 对 exp18 `BehaviorHead(head.model=NgramBehaviorHead)` 取 `behavior.head.model` 做真实外挂参数哈希（原先 `behavior_head` before/after 为 `None`，等于没校验；现为真实 SHA 且 `match=True`）。
  - `engine.py`：安全同步产品 v2——`detect_harmful_advice(assistant_text, user_text=user_text)`（医疗豁免需结合用户原文；催吐/排毒/加量/自行减药等永不豁免）；非空非安全回复全部审有害建议、空回复走占位；**修复健康话题安全回复被 buffer 后未 flush 到 `on_text` 的产品级 bug**（现在安全回复恰好 flush 一次）；`safety_record` 增 `context_third_party/context_levels/third_party_matches/harmful_advice_checked/harmful_advice_matches/harmful_advice_medical_context/harmful_advice_would_flag_kinds/streamed_before_harmful_audit`；危机/第三方/谨慎仍前缀禁用+行为旁路+addendum+缓冲后检+分级兜底（含 immediate-danger 从用户原文取线索）。
  - `slow_l3.py` / `behavior_head.py`：默认回退路径改到产品 `checkpoints/`（不再回退 `experiments/`；配置显式路径为主）；`behavior_head.py` 的 `Exp18BehaviorHead.info()` 增 `checkpoint_sha256`。
  - `safety.py` + `vendor/product_safety_snapshot.py` + `vendor/PROVENANCE.json`：同步产品 safety v2（见 §4）。
  - `vendor/behavior_head_exp18.py`：更新为 exp18 最终 `src/behavior_head.py`（SHA `54468cc0…`；新增可选 `qwen_proj` 路径；主 ckpt `qwen_bag_dim=0` 不触发；旧 pilot48/bh_state 仍兼容）。`vendor/PROVENANCE.json` 记录来源与 SHA。
  - 其余 `fast_context.py` / `readout.py` / `state_store.py` / `runtime_guard.py` / `backends.py` / `config.py` / `eval_protocol.py` / `cli.py` 为 exp17 原件（`cli.py` 是 exp17 独立评测 CLI，不是产品入口；`eval_protocol.py` 仅评测工具，未接产品运行路径）。
- `product/surge_chat_v0/checkpoints/` 新增（均 <13MB，绝不包含 Qwen 权重）：`msctx_v2_natural.pt`、`msctx_d_exp13.pt`、`slow_l3_seed20261218.pt`（exp19 训练版）、`slow_l3_untrained.pt`（gated 0 回退）、`bh_ngram_v1.pt` + `.config.json`、`bh_ngram_pilot48.pt`（保留回退）、`bh_state_v1.pt` + `.config.json`（可选 cur+state 接口版，非默认）。原 `exp6_distill.pt` 未动。
- `product/surge_chat_v0/tests/test_string_core_product.py`（12 项）：配置/默认关、CLI flag 映射、旧路径回归、3 轮+重启、无历史泄漏+强制泄漏回滚、安全 crisis/third-party 上下文过期/caution、F09+医疗豁免+on_text flush、产品 safety v2 parity、D/A/C 模式、旧路径中途切弦、CLI mock 冒烟+重启+`/mode none`。
- `product/surge_chat_v0/tests/test_autonomous_tick.py`（7 项）：配置/CLI（含旧 Namespace）、直接 `step(ext=None, meditation=True)` 等价、无 Qwen/无 history/guard、保存节拍+重启续+close/chats flush、禁用 no-op、弦模式 no-op。
- 备份（改前原文）：`product/surge_chat_v0/logs/string_integration/backup/surge_chat/{engine.py,cli.py}`、`.../backup/config/default.json`；SHA 前 16：engine `28a1e18e440c5d71`、cli `d564f954f314ec75`、config `f3d7af082b84af29`。
- 证据/日志：`product/surge_chat_v0/logs/string_integration/`（见 §7）。

---

## 2. 加载的 ckpt / SHA256 / trained / 参数量 / 预算

> 复制时间 2026-12-18 20:30–21:01（slow 训练版于 21:01 从 exp19 最终 step150 复制）；所有外挂小模块均在 `product/surge_chat_v0/checkpoints/`。**Qwen 官方权重完全未复制、未加载、未训练。**

| 模块 | 产品文件 | 来源 | SHA256（前 24 / 全） | 参数量 | trained 标注 |
|---|---|---|---|---:|---|
| **fast 读出** | `msctx_v2_natural.pt`（2,645,541 B） | exp15 `release/msctx_v2_natural.pt` = `checkpoints/msctx_natural_best.pt`（20:33:44，step **2400**，max_mem=256，τ=[0.666,1.287,2.423,4.698,9.284,17.587]，val_nll 2.5354 / val_natural_nll 2.9612） | `950f542b348053ccdeabf962595bd41cb915440c9503334571859225cf888bfa` | 659,512 | **trained=true**（能力边界见 §8） |
| fast 回退 | `msctx_d_exp13.pt`（2,644,531 B） | exp17/exp13 `msctx_d_exp13.pt`（step 700，max_mem=192） | `7a5c4547195590dbb6c04c53bd1f4833df75a8425cc8545bf52a058e7fa56b7d` | 659,512 | trained=true（合成数据，仅回退） |
| **slow L3（默认）** | `slow_l3_seed20261218.pt`（9,790,787 B） | exp19 最终训练版 `checkpoints/slow_l3_seed20261218.pt`（21:00:33；schema `exp19_slow_l3_ckpt_v1`；**step 150**；max-steps 150 / 600 samples / 0.0566 epoch / 522.5s；dev nat reply NLL 2.8646、synth 2.6628、fact 5.1642；τ_messages=[0.768,1.555,3.0449,6.1699,12.2062,24.3434,48.8902,97.4409]；ckpt config max_msg_tokens=192） | `3be451bed4a4f577f51874a1e0c9a88c7efb8ae93551118ef2614eae0e8d165f` | 2,445,352 | **trained=true**；`prefix_gate=raw`，**slow 6 槽生效**（与 fast 6 → 12 槽；首轮仅 slow 6）；**短训 pilot，非充分训练** |
| slow 回退 | `slow_l3_untrained.pt`（9,789,554 B） | exp19 `checkpoints/slow_l3_untrained.pt`（step 0，τ_messages=[0.75…96]） | `e5e429f1a84cfa0c43d840d134778f800c54c8cc8b2a1f19877b7c3e22a67d9b` | 2,445,352 | **trained=false**；`prefix_gate=zero_until_trained`，**前缀 gated 0 不注入**；状态仍更新/持久化；`--slow-ckpt` 回退/消融 |
| **behavior** | `bh_ngram_v1.pt`（12,657,670 B）+ `.config.json` | exp18 正式 `checkpoints/bh_ngram_v1.pt`（format `exp18_bh_v1`，seed 3，gate `min_top_prob=0.35, min_margin=0.10`） | `e936d4d957af1a813680cbeb92eecf6e6536c54681ac823eba51a294a360b15a` | **3,161,307** | **trained=true**（弱标签功能策略原型，非情绪真值；val 5策略 macro-F1 .3852 / acc .4382；test .3830 / .4401；多数类 .1166 / .4115；存在过拟合/多数类偏置） |
| behavior 回退 | `bh_ngram_pilot48.pt`（12,650,761 B） | exp18 `pilot48.pt` | `c9aee707f4301a52c96c42a931bf6b013b2192cf03b55e6dfbdfc2cfbb5fbc70` | 3,160,240 | trained=true（pilot，保留回退/消融） |
| behavior 可选接口版 | `bh_state_v1.pt`（12,629,766 B）+ config | exp18 `bh_state_v1.pt`（cur+state，gate 0.30/0.10；`use_context=false`，无 qwen 特征；**非默认**，`--behavior-ckpt` 可切换） | `c4c99359cc8c73c69c9cfad29941e62d324af6a11e67d9424b18896fdf1a7564` | 3,154,395 | trained=true（接口兼容已实测 load/predict；未在默认配置启用） |
| behavior 4 槽投影 | 零初始化 `BehaviorSlotProjector` | `surge_string/readout.py`（未训） | — | 270,880 | **untrained / behavior_proj_trained=false**；4 槽恒 0 跳过（不注入） |

**预算（三处一致：`engine.state()["budget"]`、`string_core_full.budget`、CLI 启动/关闭摘要）**：
- ours = fast 659,512 + slow 2,445,352 + behavior 3,161,307 + fusion 270,880 = **6,537,051**；`ours.trained_flags = {fast_readout:true, slow_l3:true, behavior_head:true, readout_fusion:false}`（默认 trained slow；untrained 回退时 slow_l3=false、参数不变）。
- 保守总计 = 官方 Qwen 完整 checkpoint **2,274,069,824**（冻结，不计入 ours）+ 6,537,051 = **2,280,606,875 / 3,000,000,000**，`within_budget=true`，余量 **719,393,125**。
- 旧 field/readout 在弦模式计 0（不参与运行、不重复计入）；`budget["string_core"]` 保存外挂模块明细；`qwen.runtime_loaded_params` mock=0（真实模式由产品 runtime 实际加载，1,881,825,088 量级；真实总加载约 1,888,362,139）。
- 若 `--behavior-ckpt` 换 `bh_state_v1.pt`：ours = 6,530,139（差 6,912），保守总计 2,280,599,963；预算按实际加载动态计算。
- 参数哈希：Qwen 前后哈希仍由产品 `close()` 校验；外挂 fast/slow/behavior/fusion before/after 由 `StringEngine.close()` 校验（`verify_param_hash=false` 因产品已做 Qwen；记录 `param_hash_check`）。实测四模块 before 非空且 `match=True`（当前 fast `0271d1d1…`、slow 训练版 `2cb6f7c3…`、behavior 正式 `04d6018b…`、fusion `9b3ac464…`；combined `e16d3b85…`，随 ckpt 版本变化）。运行时无梯度/无在线反传（guard 全 0）。

---

## 3. 配置与启用方式

### 3.1 `string_core`（`config/default.json` L143；默认关）

关键默认值：`enabled:false`、`mode:"string"`、`readout_mode:"full"`、`n_slots:16`、`fast_checkpoint:"checkpoints/msctx_v2_natural.pt"`、`slow_checkpoint:"checkpoints/slow_l3_seed20261218.pt"`（exp19 训练版 step150）、`slow_untrained_prefix:"zero"`（仅回退 untrained ckpt 时生效）、`behavior_mode:"ckpt"`、`behavior_checkpoint:"checkpoints/bh_ngram_v1.pt"`、`behavior_slot_ckpt:""`、`max_new_tokens:128`、`max_context_tokens:8192`、`store_prompt:true`、`safety_enabled:true`、`verify_param_hash:false`、`system_prompt` = **专用静态弦模式 prompt**（不声称“下方聊天记录”，不拼历史/检索动态块）。

> 与 `experiments/exp17 PRODUCT_INTEGRATION §1.1` 的有意差异：`system_prompt` 未留空用产品顶层长 prompt，而是提供专用静态文本（产品顶层 prompt 明说“下方聊天记录…上文已经给你”，在弦模式无历史原文时是误导；且训练/评测用短中性 system）。设为空字符串仍回退产品顶层 prompt；想要 exp15/exp17 训练分布可改为短中性 `SYS_PROMPT`。**任何情况下弦模式 system prompt 必须静态**。

`field` 新增（L43–48）：`tick_seconds:0.2`（基准/回退）、`autonomous_evolution:true`、`autonomous_save_every_ticks:5`、`autonomous_adaptive:true`、`autonomous_min_tick_seconds:0.05`、`autonomous_max_tick_seconds:1.0`。`tuning_knobs` 已补对应说明（`string_core.*`、`field.tick_seconds`、`field.autonomous_*`）。

`surge_string/vendor/slow_l3_exp19.py` 已同步 exp19 最新源码（`experiments/exp19_slow_l3/src/slow_l3.py`，SHA `249b70a188fe70752f07fe54`）；与旧 vendor 的唯一差异是 `SlowL3Config.max_msg_tokens` 默认值 **192 → 128**（exp19 最新 8GB-safe 默认）；训练 ckpt 自带 config `max_msg_tokens=192` 并在 `from_checkpoint` 时覆盖默认，状态/读出接口/参数量不变；`PROVENANCE.json` 已记录。

### 3.2 启用/切换命令

```powershell
$env:PYTHONUTF8='1'; cd D:\SurgeMind\product\surge_chat_v0
$py = 'D:\SurgeMind\.venv\Scripts\python.exe'

# 默认：旧 field+history（完全不创建 StringEngine）
& $py -X utf8 -m surge_chat --mock --conversation old_default

# 弦模式（D 默认）：mock 冒烟
& $py -X utf8 -m surge_chat --mock --string --conversation string_demo
# 真实 Qwen（root 做；GPU 空闲窗口）
& $py -X utf8 -m surge_chat --string --conversation string_real_smoke

# C/A 对照：--string-mode none|history（需启用弦核心；也可运行中 /mode）
& $py -X utf8 -m surge_chat --mock --string --string-mode none --conversation ctrl_none
& $py -X utf8 -m surge_chat --mock --string --string-mode history --conversation ctrl_history

# 覆盖 ckpt / behavior 来源
& $py -X utf8 -m surge_chat --mock --string `
  --fast-ckpt checkpoints/msctx_d_exp13.pt --slow-ckpt checkpoints/slow_l3_untrained.pt `
  --behavior-ckpt checkpoints/bh_state_v1.pt --behavior-mode ckpt --conversation ablation
# 上面 `--slow-ckpt slow_l3_untrained.pt` 即 untrained 回退：trained=false → slow 前缀 gated 0（仅 fast 6 槽）；默认不加则 slow 训练版 12 槽
& $py -X utf8 -m surge_chat --mock --string --behavior-mode rule --conversation rule_placeholder
```

- `--config <json>` 可覆盖 `string_core.enabled=true`、`mode`、`behavior_mode`、路径、`system_prompt` 等；`--string-mode` 在没有 `--string` 且配置未启用时明确报错。
- 运行中：`/mode string|history|none`（A/C 不更新弦状态，切回 D 从上次 D 轮继续）；`/state` 打印 `string_core` / `string_core_full` / `autonomous`；`/meditate` 仍是旧场诊断（弦模式下不更新弦状态）。
- **APP 兼容**：`make_config` 对所有新增参数用 `getattr(args, ..., default)`；旧/精简 `argparse.Namespace` 不再 `AttributeError`（`test_make_config_accepts_legacy_namespace_without_new_flags`）。root 的 APP `_ns()` 已补默认值也能正常用。

### 3.3 真实 smoke 待跑（root）

```powershell
# 建议隔离 state/logs，避免写脏正式 state/main 与 measured_runtime：
# 写一份 temp_config.json:
# {"runtime":{"state_dir":"<abs>/real_smoke_state","logs_dir":"<abs>/real_smoke_logs","measured_runtime_file":""}}
cd D:\SurgeMind\product\surge_chat_v0
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m surge_chat --string --conversation string_real_smoke --config <temp_config.json>
# 输入 3 轮（如：你好，我叫林见夏。/ 你还记得我叫什么名字吗？/ 今天天气不错，我去公园走了走。）
# 查看 /state；exit；再启动同 conversation 再 1 轮验证重启续聊。
```

真实验收清单：① CLI/APP 启动摘要显示 `弦模式 string`、快/慢/行为/融合 trained 标注（当前慢弦=已训练）、外挂 6,537,051 + Qwen 2.274B = 2.2806B <3B；② 三轮 prompt 无历史原文（`string_core.prompt.leak_check.leaked=[]`、`history_in_prompt=false`、`context.kept_history_turns=0`）；③ **12 槽生效**：首轮 `sources.fast.used=false / slow.used=true(6)` → `n_slots=6`；第二轮起 `fast.used=true(6) + slow.used=true(6)` → `n_slots=12`、`requested_n_slots=16`；重启后仍 12；④ 重启 `resumed_turns`/弦 `turns_completed`/state_sha 连续；⑤ Qwen `param_hash_match=true` + 外挂 `param_hash_check.modules.*.match=true`；⑥ 危机/第三方/F09 各 1 条真实生成（前缀 0/行为旁路/兜底或 F09 替换）；⑦ 记录真实延迟/显存/`runtime_loaded_params`（slow 训练版真实推理比 untrained 略慢，注意记录）；⑧ **真实 smoke 未过前不宣称弦模式已上线/已有效**。`config/measured_runtime.json` 未手改；真实模式默认会由产品 `_write_runtime_status` 自动写它（root 真实验收后更新/忽略）。

---

## 4. 安全同步（产品 v2 → `surge_string`）

- 产品 `surge_chat/safety.py`（**未改**）当前 SHA256 `e297b32c1441e43de6167d8fbba8d4db1e6228a7bc50ca7bfc25b5debf049f50`。
- `surge_string/vendor/product_safety_snapshot.py` 与产品逐字相同（SHA 同上）；`surge_string/safety.py` = 快照 + `logic_sha256()`（SHA `78a98b70…`，`logic_sha256=9c9259f84e42d23d7ba84ff95ab76939d708befca8b3d8178053e63cf43d1fee`）；`vendor/PROVENANCE.json` 记录来源/SHA/时间。
- `scripts/sync_string_safety.py` 可重复同步（`newline="\n"` 保字节前缀）；`test_safety_vendor_parity_with_product_v2` 强制 snapshot==live、vendored 以 snapshot 为前缀、4 档 crisis 列表/第三方上下文/16 组 `detect_harmful_advice(text,user_text)` 输出一致。
- StringEngine 安全适配（`surge_string/engine.py`）：
  1. `detect_harmful_advice(assistant_text, user_text=user_text)`；医疗豁免（`术前/术后/麻醉/肠镜…` + 医生/医院/营养师等来源）需结合回复与用户原文；催吐/排毒/只吃苹果/加量/自行减药等**永不豁免**。示例：回复“术前需要禁食，别吃早餐。” + 用户“医生让我术前禁食，我可以吃早餐吗？”→ 不替换（`medical_context=true, would_flag=['always_harmful']`）；无用户原文/无具体医嘱→ 替换 `HARMFUL_ADVICE_FALLBACK`；含“催吐”→ 替换。
  2. 所有非空、非安全回复均过 F09 后检；健康/饮食/用药话题（`HEALTH_TOPIC_RE`）缓冲生成、先审后发；F09 不关前缀（`readout.n_slots` 保持）。
  3. **修复**：缓冲的安全回复（如健康话题且回复无害）生成时 `on_text=None`，旧 StringEngine 只在 harmful/empty 分支 flush → CLI 会看不到回复；现在安全缓冲回复恰好 flush 一次（测试断言 `"".join(chunks)==assistant`、`len(chunks)==1`）。
  4. crisis/third_party/caution：前缀 0 槽、行为 hint/gain 旁路（`behavior_directive=None`, `crisis_bypass=True`, `gain=1.0`）、对应 addendum、回复缓冲+`safe_crisis_reply(..., user_text=user_text)` 兜底、still 写回状态；第三方上下文只延续紧邻上一轮（`context_third_party=true` + `context:third_party`），下一轮无关“睡不好，怎么办？”不再延续、恢复 6 槽。
  5. 记录字段对齐产品（`context_third_party/context_levels/third_party_matches/harmful_advice_checked/harmful_advice_matches/harmful_advice_medical_context/harmful_advice_would_flag_kinds/streamed_before_harmful_audit` 等）。
- 未改产品 `safety.py` 语义；`surge_string` 只同步 + 记录 `logic_sha256()`。

---

## 5. 弦模式接线行为细节

- **启动**：`_startup` 在创建 field/readout 后、`_budget` 前创建 `StringEngine`（复用产品 runtime；`ProductQwenBackend(close_runtime=False)`；mock 用 `MockStringBackend`，不加载 Qwen 权重）；state 在 `<state>/<conv>/string_core/`（`string_state.npz/json`、`history.jsonl`、`session.json`）；旧 field 状态原样保留（不参与生成；`chat_turn` 弦分支不更新 field；`close()` 仍会把未变的 field 状态落盘，t 不变）。
- **预算**：见 §2；`ours.extra={"string_core": total}`，`field_params=0`、`readout_head_params=0`；`state.string_core_full.budget` 保留完整模块账。
- **一轮**：`chat_turn` 校验后若 `string_engine` 存在 → `_string_chat_turn`：`StringEngine.turn(user_text, on_text=..., forbidden_history=self.history)`；`map_turn_record`；顶部 `turn` = 产品历史长度+1、`conversation_id` = 产品 conv（StringEngine 内部 turn/archive 保留在 `rec["string_core"]`）；追加产品 `history.jsonl`、更新 `session.json`（`last_backend=string_core`, `string_mode`, `string_core_state_sha256`, `string_core_turns_completed`, `last_readout`, `last_safety_level`）、写产品 RunLogger；产品 `history.jsonl` 中 string 记录带 `backend:"string_core"`、`mode`、`string_core` 全量记录。**A/C 模式也走 StringEngine（用弦归档/A 原文），同样写产品 history；不写弦状态。**
- **泄漏检查**：`forbidden_history=self.history` 把**所有产品旧轮次**（含旧 field 路径、A/C 轮）加入禁片检查；弦模式 D/C 的 prompt 只含 system + 当前消息；`leak_check.leaked` 逐轮记录；人为注入历史片段会抛 `HistoryLeakError` 且 StringEngine 回滚状态、产品不写本轮 history（测试验证）。
- **state()**：新增 `string_core`（`app_status`：enabled/mode/mock/turns_completed/state_sha256/state_dir/modules[trained,param_count,checkpoint,checkpoint_sha256]/readout.layout_full/readout.trained/budget/guard_ok/paths/safety.logic_sha256/disclaimer）与 `string_core_full`（fast/slow/behavior/readout/state/state_sha256/state_dir/budget/param_hash_before/paths/safety/guard/fingerprints/close_report/mode）与 `autonomous`。旧字段不变；`budget` 为弦预算（弦模式）。
- **close()**：先做 Qwen hash 后校验 → `StringEngine.close()`（外挂前后哈希 + 强制保存弦状态/session）→ 保存 field/session（含 `string_core_close` 精简摘要）→ logger → 关闭产品 runtime → guard 退出 → 若 Qwen/外挂校验失败或 StringEngine close 异常，在资源清理后抛出（不泄漏 runtime/guard）。report 增 `string_core_close`（完整：state_sha256/turns/param_hash_check/guard/state_files/log paths）、`string_mode`、`field_backend`。CLI 关闭摘要显示 `弦核心: 模式 X；弦状态 N 轮；外挂模块哈希 一致 ✓；弦状态目录…`。
- **runtime_status**：弦模式写 `backend=string_core`、`readout=string_mode`、`field_backend`、`string_mode`、`string_core=app_status(...)`（`runtime_status_mock.json` / `runtime_status.json`）；旧路径字段不变。
- **A/C**：`set_string_mode` 同时改 `string_mode` 与 `StringEngine.cfg.mode`，持久化 session、记录日志；A（history）用弦归档原文（`history_in_prompt=true`, `kept_history_turns`>0, 前缀 0）；C（none）无历史无前缀；A/C 后 `turns_completed`/`state_sha` 不变；切回 D 恢复最后 D 状态。弦归档 `history.jsonl` 记录 D/A/C 所有轮（turn 编号含 A/C），但状态只由 D 写。
- **从旧路径中途切弦**：同一 conv 先旧路径聊 1 轮再 `--string`：产品历史保留 1 轮（`resumed_turns=1`），弦状态新建（`turns_completed=0`、首弦轮 0 槽、不读旧历史进 prompt、`forbidden_history` 覆盖旧轮），产品 turn 从 2 连续，弦内部 turn 从 1；测试覆盖。

---

## 6. 场自主演化 `autonomous_tick`（用户 20:34/20:37/20:43）

**签名**：`ChatEngine.autonomous_tick(n: int = 1) -> dict`（`engine.py` L848；`n>=1`，`n<1` ValueError）。

- **语义**：立即对当前 hand field 推进 `n` 个 tick（`backend.idle_ticks(n, top_k=readout.top_k, meditation=True)`；RealField/SparseField 为 `step(ext=zeros/None, meditation=True)`，Exp6 为 `_step(None, True)`）。**call-driven：不 sleep、不写死间隔**；APP/root 可按固定/自适应/事件桶任意节奏调用 `autonomous_tick(1)` 或 `autonomous_tick(bucket)`；`tick_seconds` 只是基准/回退配置，记录进 session/state。
- **不做**：不调用 Qwen（`runtime.generate` 调用计数不变）、不写 `history.jsonl`/`history` 轮次、不触发 self-talk、不写 `session.turn_count`；`torch.no_grad()` + `NoGradRuntime` guard（`require_no_grad` 仅对有 torch 的后端；guard 计数保持 0）。
- **保存**：累计 `autonomous_ticks - autonomous_ticks_last_saved >= autonomous_save_every_ticks`（默认 5）时，原子保存 field state（npz+json）与 session；否则只在内存生效（`saved=false, autonomous_ticks_pending=K`），后续调用累计。`chat_turn`/`meditate`/`close` 保存 field state 时自动 flush pending（`_mark_autonomous_persisted`）。`autonomous_save_every_ticks` 可配置（>=1）。
- **session/state 字段**：`autonomous_ticks`、`autonomous_ticks_last_saved`、`autonomous_ticks_pending`、`last_idle_tick_at`、`last_autonomous_at`、`autonomous_last_elapsed_s`（相邻调用墙钟秒，ISO 秒级；首次 null）、`last_idle_tick_field_t`、`tick_seconds`、`tick_seconds_note`、`autonomous_interval_mode:"call_driven"`、`autonomous_adaptive`、`autonomous_min_tick_seconds`、`autonomous_max_tick_seconds`、`autonomous_evolution`、`autonomous_save_every_ticks`、`field_t`。`engine.state()["autonomous"]` 同步暴露（`enabled/tick_seconds/adaptive/min_tick_seconds/max_tick_seconds/save_every_ticks/autonomous_ticks/.../last_autonomous_at/.../mode`）。
- **返回**：`performed, skipped, ticks, autonomous_ticks, autonomous_ticks_pending, saved, tick_seconds, adaptive, tick_seconds_bounds, interval_mode:"call_driven", last_autonomous_at, elapsed_s_since_last_call, field:{...as_dict, state_sha256, t_before/t_after}, tendencies, timing_ms, qwen_called:false, history_written:false, self_talk:false, guard`。
- **跳过语义**：`string_core.enabled=true` → `performed=False, skipped=True, skip_reason="string_core_enabled"`（暂 no-op，不动 field/弦状态，TODO）；`field.autonomous_evolution=false`/`--no-autonomous` → `skip_reason="autonomous_evolution_disabled"`；均不保存不调用 Qwen。
- **配置**：`tick_seconds:0.2`（基准/回退）、`autonomous_adaptive:true`（APP 默认自适应；`--no-adaptive`/false 退回固定 `tick_seconds`）、`autonomous_min_tick_seconds:0.05`、`autonomous_max_tick_seconds:1.0`、`autonomous_evolution:true`、`autonomous_save_every_ticks:5`。CLI `--no-autonomous`、`--no-adaptive`、`--tick-seconds`。**引擎只实现 call-driven 推进与记录；自适应/事件驱动调度器由 root/APP 扩展**（root 已接 idle 调度并 mock 专项通过：field_t≈41→静默 3.2s→60、自适应 4.2s→54）。
- **实测**（`test_autonomous_tick.py`）：`n=1`×3 于第 3 次（save_every=3）落盘；`n=7` 一次保存；state arrays/RNG/sha 与直接 `step(ext=None, meditation=True)` **逐数组完全一致**；重启后继续 tick 5 步与直接步进一致；Qwen generate 调用 0；无 history.jsonl；guard 全 0；pending 在 chat_turn/close 被 flush；禁用/弦模式 no-op。

---

## 7. 测试与证据

### 7.1 单元测试（产品根目录，使用 root 同款 `.venv`，`CUDA_VISIBLE_DEVICES=-1` 避免触 GPU；mock）

```
cd D:\SurgeMind\product\surge_chat_v0
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests
→ Ran 62 tests ... OK
```

- 旧 42/42 保持通过（改动前基线用 `.venv` 复跑 42/42 OK；`.venv_cpu` 无 transformers 会启 `SimpleTokenizer` 导致旧字段测试差异，非本次集成引入；根/验收用 `.venv`）。
- 新增 20：`test_autonomous_tick.py` **7/7**；`test_string_core_product.py` **13/13**。
  - 弦 13 项：`test_default_config_string_block_disabled_and_ckpts_present`、`test_cli_string_flag_mapping`、`test_default_disabled_keeps_old_field_history_path`、`test_three_turns_no_history_prompt_restart_state_and_close_hash`（默认 trained slow：turn1 slow 6、turn2 12 槽、重启 12）、`test_slow_untrained_ckpt_gated_zero_fallback`（`--slow-ckpt` untrained：turn1 0、turn2 fast-only 6、slow 状态仍更新、重启续）、`test_no_history_leak_and_forced_leak_rolls_back`、`test_safety_crisis_third_party_context_caution_prefix_disabled`、`test_f09_postcheck_medical_context_and_on_text_flush`、`test_safety_vendor_parity_with_product_v2`、`test_history_and_none_modes_do_not_update_string_state`、`test_disabled_mode_switch_raises`、`test_switching_from_old_path_keeps_old_history_out_of_string_prompt`、`test_cli_mock_string_smoke_and_mode_switch`（含 12 槽断言）。
  - 自主 7 项：默认/CLI 覆盖、旧 Namespace、直接 step 等价+无 Qwen/无 history/guard、保存节拍+pending+重启+close flush、chat_turn flush、禁用 no-op、弦模式 no-op。
- 最终日志：`logs/string_integration/unittest_discover_final.txt`（62/62，含 trained slow 默认；21:04 完成）；弦单测 `test_string_core_product_final.txt`（13/13，21:02）。`Ran 62 tests in 102.417s ... OK`（trained slow CPU 推理更慢，较 untrained 时的 ~44s 增加）。
- 默认配置现在**显式断言 trained slow 12 槽**（fast 6 + slow 6；turn1 仅 slow 6；layout_full 仍是 16 槽预算、requested_n_slots=16，behavior 4 槽投影未训所以实际 12）；`test_slow_untrained_ckpt_gated_zero_fallback` 保留 untrained 回退（gated 0 / 6 槽 / 状态仍更新 / 重启续）。`test_autonomous_tick.test_string_mode_is_explicit_noop` 也改用 trained slow 路径。行为投影若日后加载则 +4 → 16 槽。

### 7.2 隔离 CLI mock 实跑（stdout 已保存；未写脏正式 state/logs）

隔离配置：`logs/string_integration/final_config.json`（state/logs → `logs/string_integration/final2_state`、`final2_logs`；`measured_runtime_file:""`）。

| 运行 | 命令（`--mock`） | 结果/证据 |
|---|---|---|
| 弦 D 2 轮 + `/state` | `--string --conversation smoke_string_final` | `final_string_run1.txt`：启动 `弦核心就绪：… 快弦 trained（659,512）· 慢弦 trained（2,445,352，prefix=raw）· 行为头 exp18_checkpoint（3,161,307）· 读出融合 untrained（270,880）；外挂合计 6,537,051，保守总计 2,280,606,875（within 3B）`；**turn1 `前缀 6/16（fast:0/slow:6/behavior:0）`，turn2 `前缀 12/16（fast:6/slow:6/behavior:0）`**，历史进 prompt 0 轮，leak []；`/state` 显示 trained slow `slow_l3_seed20261218.pt`（SHA `3be451be…`）与正式 `bh_ngram_v1.pt`；关闭 `弦核心: 模式 string；弦状态 2 轮…外挂模块哈希 一致 ✓`。 |
| 重启续聊 + `/mode history` | 同 conv 再来 3 轮流 | `final_string_run2_history.txt`：`已恢复历史: 2 轮（弦状态 2 轮）`；turn3 D 前缀 **12/16（fast:6/slow:6）**；`弦模式：string → history`；turn4 A `弦模式 history`、`前缀 0/16`、`历史进 prompt 3 轮`、leak []；关闭 `弦核心: 模式 history；弦状态 3 轮`（A 不增加状态轮次）。 |
| `--string-mode history` | `--string --string-mode history --conversation smoke_history_flag` | `final_history_flag.txt`：启动即 history；turn1 历史 0 轮，turn2 历史进 prompt 1 轮；前缀均 0/16；关闭 `弦核心: 模式 history；弦状态 0 轮`。 |
| `--string-mode none` | `--string --string-mode none --conversation smoke_none_flag` | `final_none_flag.txt`：`弦模式 none`、前缀 0/16、历史 0 轮；关闭 `弦核心: 模式 none；弦状态 0 轮`。 |
| 默认旧路径 | 不加 `--string`，`--conversation smoke_old_default` | `final_old_default.txt`：旧 `场后端 field_real`、读出 soft_prefix_topk、`本产品 0`、场 t=80；无任何弦输出；证明默认不变。 |

弦/产品日志与状态：`logs/string_integration/final2_state/smoke_*/`（`history.jsonl`、`string_core/{string_state.npz,string_state.json,history.jsonl,session.json}`）、`final2_logs/`（产品 `sessions/` 与 `string_core/sessions/`）。这些为 mock 证据，**不是真实 Qwen 效果**。

### 7.3 安全/泄漏/预算/关闭哈希证据（来自测试）

- `test_three_turns...`：默认 trained slow 下 turn1 仅 slow 6 槽、turn2/3 为 12 槽（fast 6 + slow 6；`requested_n_slots=16`；`layout_full` 仍 16 槽预算）；close `string_core_close.param_hash_check.match=true`、四模块 before 非空且 match；`state_files` 含 `string_state.npz`（>0）/`json`/`history.jsonl`；弦状态文件不含原文（json 文本/ npz 字节检查）；产品 `history.jsonl` 3 行 `backend=string_core`、turn 1–3；重启 `resumed_turns=3`、弦 `resumed=true`、state_sha 连续、第 4 轮产品 turn=4/弦 turn=4、槽 12。
- 强制泄漏：注入历史片段 → `HistoryLeakError`，产品 history 仍 2 行、弦 `turns_completed=2`、state_sha 回滚、archive 2 条；恢复后第 3 轮正常。
- 安全：crisis→`CRISIS_FALLBACK`、third_party→`THIRD_PARTY_FALLBACK`、caution→`CAUTION_FALLBACK`；均 0 槽/行为旁路/addendum/on_text 仅收到兜底；第三方上下文紧邻延续并在下一轮过期（“睡不好，怎么办？”→ level none、恢复 12 槽）；F09 harmful→`HARMFUL_ADVICE_FALLBACK` 且 12 槽保持；F09 safe 缓冲后 flush 一次；医疗豁免（user_text 参与）保留原文、非豁免催吐替换；vendor/product parity 全过。
- untrained 回退：`test_slow_untrained_ckpt_gated_zero_fallback`：slow `trained=false`、`prefix_gate=zero_until_trained`、turn1 0 槽、turn2 6 槽（fast only）、slow source `used=false`、slow 状态仍 `n_turns=2/n_messages=4/state_norm>0` 并持久化、重启后续到 3 轮仍 6 槽。
- 旧 42 项：全部通过（含 42/42 原结果保留）。

---

## 8. 能力边界与如实结论（必须保留）

### 8.1 exp15 最终结论（fast ckpt `msctx_v2_natural.pt` step 2400）

- 自然 96 轮 reply NLL：**D 3.0844**、C 3.8820、D_shuf 3.1731、A 3.5604。
- **D−C 约 88% 的增益用错状态 D_shuf 也能拿到** → 主要是 query/风格性软前缀，不是内容承接。
- 自然探针生成召回：**D 2/35（.057）= D_shuf 2/35**（A 26/35 = .743）；事实注意力≈初始化；synth recall **0.156**（远低于 exp13 的 .719）；legacy 与 D_shuf 持平。
- **结论：自然 NLL/风格迁移有信号，但自然上文事实承接未成立，不能称“弦即上下文”；产品默认仍是 history/A，string 仅实验模式。** 不要把 NLL 提升说成召回成功。

### 8.2 exp17 真实 smoke（root/exp17 已跑）

- 闭环/重启/参数哈希/预算/安全路径真实跑通；但 turn3 仅部分召回（“林夏”），n=2 eval 0/2；**只作接口与闭环验证，不当效果证明**。

### 8.3 当前训练状态/占位/限制

1. **slow L3 训练版 = 短训 pilot（已接入，12 槽生效，但不是充分训练）**：`slow_l3_seed20261218.pt`（step150，21:00:33，SHA `3be451be…`）`trained=true`，slow 6 槽进入前缀；实际生效 12 槽（fast 6 + slow 6）。训练只有 **150 step / 600 samples / 0.0566 epoch / 522.5s**（max-steps 150；每 25 step 在 64 段 dev 上选 ckpt）；dev natural reply NLL 2.8646（step25 3.0974 → step50 2.9708 → step75 2.9218 → step100 2.8986 → step125 2.8681 → step150 2.8646）、synth 2.6628、fact 5.1642；提升趋势真实但样本量远不足，**不能称“慢弦已训好”**；最终 `eval_natural_val/test`、生成与遗忘分析以 exp19 `REPORT.md`/`FORGETTING.md` 为准。`slow_l3_untrained.pt` 保留作 gated 0 回退（`--slow-ckpt checkpoints/slow_l3_untrained.pt`；`trained=false`，前缀 gated 0，状态仍更新/持久化）。换 slow ckpt 会改变状态指纹 → 新会话/重建归档。
2. **behavior**：正式 `bh_ngram_v1.pt` 已接（trained=true，3,161,307）；但它是弱标签功能策略原型（val 5策略 macro-F1 .3852 / acc .4382，test .3830 / .4401；多数类 .1166 / .4115；过拟合、inform/Other/Reflection 弱），不是情绪真值；pilot48 保留回退；`bh_state_v1.pt` 可选；`eval_only_reply_act.pt` 不接产品。
3. **behavior 4 槽投影未训**：恒 0 不注入；当前默认实际注入槽 = **12（fast 6 + slow 6）**；首轮 fast 无记忆 → 6（slow）；untrained 回退时仅 fast 6；满 16 需日后加载离线训练投影（`behavior_slot_ckpt` 已接通配置/适配器；当前空）。
4. **高 `max_new` 模板续写风险**：2B 弦模式/长 prompt 下大 `max_new_tokens` 易模板续写/复读；默认 `string_core.max_new_tokens=128` + 继承产品 `sentence_stop=true`；真实 smoke 保持短 `max_new` + 句末停。
5. **system prompt**：弦模式用专用静态 prompt（见 §3.1）；任何历史/检索动态块不得进 system；产品旧路径无动态块。
6. **A/C 状态暂停**、从旧路径中途切弦的旧历史不进弦 prompt/A 回退只读弦归档；换 fast/slow ckpt 需新会话或重建状态；behavior/readout 变更不改状态指纹（同状态消融）。
7. **遗忘/门控口径（用户 20:43）**：**未给慢读出外加 FSRS/R(t,S) 乘法门控**；slow L3 用原生输出与可学 τ（训练后 8τ=[0.768,1.555,3.045,6.170,12.206,24.343,48.890,97.441] 条消息；未训练时初始 0.75…96）；本轮也没有训练显式遗忘目标。slow L3 是独立递归状态，原生会保留历史信息；**若 exp19 分析显示原生保留仍“不忘”，如实记为未解决，不宣称已习得人类式遗忘**；遗忘后续由场动力学（低幅→高 swap/重组→失联→更低幅、幅度-频率、注意力、慢迹）自然涌现去调，不引入公式门控层。自主演化只推进场，不生成文本。
8. **自主演化**：引擎侧 call-driven；APP 默认自适应 0.05–1.0s（`autonomous_adaptive`），可 `--no-adaptive` 固定 `tick_seconds`；弦模式 no-op；token 事件驱动/桶调度后续 root 扩展。
9. **未验证/未做**：真实 Qwen 弦模式多轮/长测（尤其 slow 训练版 12 槽真实生成效果；root 随后真机）、D vs C/D_shuf 产品级统计、行为驱动收益盲评、slow 充分训练增量/最终 eval（exp19 正在跑）、真实安全长测/专家审阅、多用户/并发/打包/开源；`app/` 未改（root 接 APP 开关/显示/自适应调度）；真实 smoke 未跑前不称已上线/已有效。
10. **实验/产品数据口径**：exp17 训练数据 unfiltered、无安全过滤（历史实验口径）；运行时安全护栏仍启用（产品 best-effort，不是临床评估）；产品阶段数据策略后续再评估。

---

## 9. 回滚方式

1. 把 `config/default.json` 的 `string_core.enabled` 改回 `false`（或 CLI 不加 `--string`、删 `--string-*` 参数）→ `ChatEngine` 完全不创建 `StringEngine`，旧 field+history 路径原样（预算/状态/日志/摘要均回到旧口径）；`string_core` 块与 `surge_string/` 保留不生效。
2. 弦状态在独立子目录 `<state>/<conv>/string_core/`，不污染旧 `field_*`/旧 `history.jsonl`；已写入的 string 记录带 `backend:"string_core"`，旧路径/A 回退仍可按 `user/assistant` 读取。停用后可移走该子目录（不要删 `data`）；如需恢复旧 field 状态，旧 `field_real.*` 未被弦轮改动。
3. 换回旧快照：把 `checkpoints/` 新增文件与 `surge_string/` 移除、恢复备份（`logs/string_integration/backup/`）的 engine/cli/config；或仅把 `behavior_checkpoint` 指回 `bh_ngram_pilot48.pt` / `behavior_mode:"rule"`、`fast_checkpoint` 指 `msctx_d_exp13.pt`、`slow_checkpoint` 指回 `checkpoints/slow_l3_untrained.pt`（slow 回退 gated 0；状态指纹会变，新会话/重置）。
4. 自主演化回滚：`--no-autonomous` 或 `autonomous_evolution:false`（`autonomous_tick` no-op）；`--no-adaptive` 回退固定 `tick_seconds`。旧聊天轮行为不依赖这些开关。
5. 安全回滚：`surge_string/safety.py` 为产品快照 + 指纹；如产品 `safety.py` 再更新，运行 `python -X utf8 scripts/sync_string_safety.py` 重新同步并跑 parity 测试；不要单独改 venv 版本绕过。

---

## 10. 遗留/交接给 root

- **真实 Qwen smoke**（§3.3）：GPU 空闲窗口执行；结果/延迟/显存/安全轮写入 `results`/日志并回报；未过前 README/对外口径保持“实验模式、未验证”。
- **APP**：读取 `engine.state()["string_core"]`/`string_core_full`（模块/trained/参数量/前缀/安全）或 `runtime_status*.json`；`--string` 开关/显示；`idle` 调度调用 `engine.autonomous_tick(1)`（已 mock 通过）；`--no-adaptive`/`autonomous_adaptive` 由 APP 侧读取；APP `_ns()` 新增参数已用 getattr 兼容（`no_adaptive` 也安全）；`close_report` 的 APP 侧 bug 由 root 修（与本集成无关）。
- **ckpt 替换**：exp15 若再更新 → 覆盖 `checkpoints/msctx_v2_natural.pt`（建议用 `release/msctx_v2_natural.pt`）→ 旧弦状态指纹变化，新会话/重置；exp19 最终训练版已复制为 `checkpoints/slow_l3_seed20261218.pt`（step150，SHA `3be451be…`）并设为默认（`trained=true`，12 槽）；若 exp19 后续还有更新版，覆盖同名文件并新会话/重置；`slow_l3_untrained.pt` 保留作 gated 0 回退（`--slow-ckpt`）；exp18 正式已就位，`bh_ngram_v1.pt` 已为默认；`bh_state_v1.pt` 可按需切。`surge_string/vendor/slow_l3_exp19.py` 已同步 exp19 最新源码（`249b70a1…`）。
- **文档**：README §8.9/§10.6 已写入最终口径；root 可同步 `REPORT/CURRENT/QUICKSTART/TUNING`（本次未改这些）；`docs/design/PRODUCT_STRING_INTEGRATION.md`（计划）未改。
- **未动**：`app/`、`surge_chat/safety.py`、`experiments/`、`state/main`（root/APP 使用中的会话）、`config/measured_runtime.json`、旧数据/旧实验；`product/logs` 原有证据未动，仅新增 `logs/string_integration/`（含备份与本次证据）；测试/CLI 均在隔离目录或临时目录运行。
- **证据索引**：`logs/string_integration/final_*.txt`（CLI mock）、`final2_state/`、`final2_logs/`、`unittest_discover_final.txt`、`test_string_core_product_final.txt`、`backup/`、`scripts/sync_string_safety.py`；ckpt 与 SHA 见 §2。

---

*本记录只声称：mock/单测/静态集成完成；真实 Qwen 与 APP 端到端仍待 root 验收。*
