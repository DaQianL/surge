# exp17 → product/surge_chat_v0 接入方案（drop-in；本次不直接改产品，由 root 合并）

> 目标：让 exp17 的 `StringCore` 成为产品/APP 可用的完整弦机制，并直接加载训练出的模块：
> - **fast 读出**：exp15 自然多轮 best ckpt（优先）或 exp13 `msctx_d.pt`；同 `config/state_dict` 格式；
> - **slow L3**：exp19 `slow_l3_seed20261218.pt`（训练版；未训时 `slow_l3_untrained.pt` 也会被加载但 `trained=false`、前缀 gated 0，不注入）；
> - **behavior**：exp18 `bh_ngram_v1.pt`（正式）或 pilot ckpt；无 ckpt 时 rule 占位 driver（明确标“占位规则”）；
> - **连续读出**：16 槽预算 fast 6 + slow 6 + behavior 4；未训/零输出源跳过；
> - **持久化/重启/安全/预算/无历史原文**：由 `surge_string.StringEngine` 负责，产品只做薄接线。
>
> 所有改动在 `surge_string/` 包 + 4 个产品文件 touchpoint + 3 个 ckpt 文件；**默认关闭**（`string_core.enabled=false` 走旧路径），可回退。
>
> **合并状态（20:47 核对）**：root 已在 20:33–20:47 把 exp17 合入产品（`product/surge_chat_v0/surge_string/`、`config/default.json` 的 `string_core` 块、产品 `engine.py` 接线、`checkpoints/` 复制、`--string`），并做了**产品侧适配**（产品 `engine.py` 的安全 v2 `harm_checked`/安全 buffer 回复 flush/`user_text` 透传；`behavior_head.py`/`slow_l3.py` 只读产品树 ckpt 的路径回退；`budget.py` 对 exp18 `head.model` 哈希；`product_adapter.py` 增加 `n_slots`/`behavior_slot_ckpt`/`crisis_allow_state_writeback`/`store_prompt` 等字段；`surge_string/safety.py` 扩展 `logic_sha256` 名称表）。**不要再整包覆盖产品 `surge_string/`**：逐文件 diff，保留产品侧适配。20:47 实测：`readout.py/fast_context.py/config.py/runtime_guard.py/state_store.py/__init__.py` 与 exp17 相同；`vendor/behavior_head_exp18.py`（`54468cc0…`）与 `vendor/product_safety_snapshot.py`（`e297b32c…`）已同步；**`vendor/slow_l3_exp19.py` 产品仍为 `31b4468f…`，exp17/上游为 `249b70a1…`（仅默认 `max_msg_tokens` 128→192；加载 ckpt config 时被覆盖，低风险；建议同步）**；`behavior_head.py` 已核对含 `safety_suspect` hint/gain 旁路；`engine.py/slow_l3.py/product_adapter.py/budget.py/safety.py` 为产品侧/exp17 侧差异（均已在两侧测试/冒烟）。**收尾**：同步 slow vendor；若产品 safety 再变，跑 `scripts/sync_product_safety.py` 并重跑产品测试与 exp17 `tests/`（22 项，作为参考实现回归）；产品 `checkpoints/` 已含 exp15 best/exp18 bh_ngram_v1/exp19 untrained/exp13 ckpt。
> **合并状态（21:11 复核）**：root 已在 20:33–21:10 把 exp17 合入产品（`product/surge_chat_v0/surge_string/`、`config/default.json` 的 `string_core` 块、产品 `engine.py` 接线、`checkpoints/` 复制、`--string`），并做了**产品侧适配**（产品 `engine.py` 的安全 v2 `harm_checked`/安全 buffer 回复 flush/`user_text` 透传；`behavior_head.py`/`slow_l3.py` 只读产品树 ckpt 的路径回退；`budget.py` 对 exp18 `head.model` 哈希；`product_adapter.py` 增加 `n_slots`/`behavior_slot_ckpt`/`crisis_allow_state_writeback`/`store_prompt` 等字段；`surge_string/safety.py` 扩展 `logic_sha256` 名称表）。**不要再整包覆盖产品 `surge_string/`**：逐文件 diff，保留产品侧适配。21:11 复核：`readout.py/fast_context.py/config.py/runtime_guard.py/state_store.py/__init__.py` 与 exp17 相同；`vendor/behavior_head_exp18.py`（`54468cc0…`）、`vendor/slow_l3_exp19.py`（**已同步为 `249b70a1…`**）、`vendor/product_safety_snapshot.py`（`e297b32c…`）与 live 产品 `safety.py`（`e297b32c…`）一致；产品 `checkpoints/slow_l3_seed20261218.pt`（`3be451be…`）已就绪；`behavior_head.py` 已核对含 `safety_suspect` hint/gain 旁路；`engine.py/slow_l3.py/product_adapter.py/budget.py/safety.py` 为产品侧/exp17 侧差异（均已在两侧测试/冒烟）。**收尾**：若产品 safety 再变，跑 `scripts/sync_product_safety.py` 并重跑产品测试与 exp17 `tests/`（23 项，作为参考实现回归）；产品 `checkpoints/` 已含 exp15 best/exp18 bh_ngram_v1/exp19 untrained+trained/exp13 ckpt。
>
> **slow-l3 训练版同步步骤（21:11 已由 root 完成：vendor `249b70a1…`、产品 ckpt `3be451be…` 均就绪；保留以下为复核/复现步骤）**：
> 1. 把 exp19 训练版 ckpt 复制到产品：`Copy-Item D:\SurgeMind\experiments\exp19_slow_l3\checkpoints\slow_l3_seed20261218.pt D:\SurgeMind\product\surge_chat_v0\checkpoints\slow_l3_seed20261218.pt`（若 exp19 产出的是复合/改名文件，复制其可被 `SlowL3Runtime.from_checkpoint` 读取的那份，SHA 记入 manifest）。
> 2. 产品 `config/default.json` 的 `string_core.slow_checkpoint` 由 `checkpoints/slow_l3_untrained.pt` 改为 `checkpoints/slow_l3_seed20261218.pt`（**换 slow ckpt 会使旧弦状态指纹不匹配 → 新会话/reset，属预期**）；重启后 `slow.trained` 应为 true、`sources.slow.used=true`、full=12 槽（fast 6 + slow 6；behavior 槽投影未训仍 0 被跳过）。
> 3. 同步 slow vendor（仅默认 `max_msg_tokens` 128→192 差异；加载 ckpt config 时本就被覆盖，低风险）：`Copy-Item D:\SurgeMind\experiments\exp17_complete_mechanism\surge_string\vendor\slow_l3_exp19.py D:\SurgeMind\product\surge_chat_v0\surge_string\vendor\slow_l3_exp19.py -Force`（只覆盖 vendor 这一文件；**不要**覆盖产品 `surge_string/slow_l3.py`——产品版负责产品树 ckpt 路径回退）。
> 4. 验证：产品 `--string --mock` 3 轮（看 `state()["string_core"]["modules"]` slow trained=true、参数 2,445,352；prefix 12 槽）；真实短 smoke；预算 ours=3,375,744、保守 2,277,445,568 < 3B（slow 参数量不变）。

## 0. 先做（复制，不改产品）

```powershell
$E = D:\SurgeMind\experiments\exp17_complete_mechanism
$P = D:\SurgeMind\product\surge_chat_v0

# 1) 复制 drop-in 包（含 vendor：exp19 slow_l3 / exp18 behavior_head / 最新 product safety 逻辑）
Copy-Item -Recurse $E\surge_string $P\surge_string

# 2) 放外部小模块 ckpt（都在 <7M 量级；绝不复制 Qwen 权重）
Copy-Item $E\checkpoints\msctx_d_exp13.pt                 $P\checkpoints\msctx_d_exp13.pt
# 以下三个以实际训练产物为准（同格式；缺失时模块会明确报 untrained/placeholder，不冒充已训）
Copy-Item D:\SurgeMind\experiments\exp15_context_string_v2\release\msctx_v2_natural.pt $P\checkpoints\msctx_v2_natural.pt  # 若已生成
Copy-Item D:\SurgeMind\experiments\exp19_slow_l3\checkpoints\slow_l3_seed20261218.pt   $P\checkpoints\slow_l3_seed20261218.pt
Copy-Item D:\SurgeMind\experiments\exp18_behavior_head\checkpoints\bh_ngram_v1.pt      $P\checkpoints\bh_ngram_v1.pt
```

**不要**把 `experiments/exp13`、`exp15`、`exp18`、`exp19` 目录作为运行期依赖：`surge_string` 只读 `checkpoints/` 下的 ckpt；exp18/exp19 的推理代码已 vendored 在 `surge_string/vendor/`（带来源说明）。`product/surge_chat_v0/surge_string/` 仅依赖 `torch`、`numpy` 与产品自身（`QwenRuntime` 只读复用）。

ckpt 校验（复制后记录进 manifest/`config/measured_runtime.json`）：

| 模块 | 文件 | 当前 SHA256（前 24 位） | 参数 | 训练状态 |
|---|---|---|---:|---|
| fast | `exp17/checkpoints/msctx_d_exp13.pt`（exp13 `msctx_d.pt` 复制） | `7a5c4547195590dbb6c04c53` | 659,512 | trained（exp13 合成；见 exp13 限制） |
| fast（exp15 自然 best，真实 smoke 用） | `exp17/checkpoints/msctx_v2_natural.pt`（= exp15 `release/msctx_v2_natural.pt`，step 2400） | `950f542b348053ccdeabf962` | 659,512 | **trained**（自然多轮；内容承接未成立，见 exp15/exp17 报告） |
| slow | `exp19/checkpoints/slow_l3_untrained.pt`（smoke 使用版） | `e5e429f1a84cfa0c43d840d1` | 2,445,352 | **untrained**（训练版 `slow_l3_seed20261218.pt` 落盘后替换） |
| behavior | `exp18/checkpoints/bh_ngram_v1.pt`（正式；真实 smoke 第 5 轮使用；product/checkpoints 有同内容副本） | `e936d4d957af1a813680cbeb` | 3,161,307 | **trained**（弱标签行为策略头；`safety_suspect`/低置信不注入） |
| behavior（回退） | `exp18/checkpoints/pilot48.pt` / `bh_ngram_pilot48.pt` | — | 3,160,240 | pilot（仅适配器管线测试/回退） |

## 1. 需要改的产品文件（最小 patch 路径）

### 1.1 `product/surge_chat_v0/config/default.json` — 新增 `string_core` 块（默认关闭）

在顶层加（JSON 片段；实际合并时保持原文件其余键不动）：

```json
"string_core": {
  "enabled": false,
  "mode": "string",
  "readout_mode": "full",
  "n_slots": 16,
  "fast_checkpoint": "checkpoints/msctx_v2_natural.pt",
  "slow_checkpoint": "checkpoints/slow_l3_seed20261218.pt",
  "slow_untrained_prefix": "zero",
  "behavior_mode": "ckpt",
  "behavior_checkpoint": "checkpoints/bh_ngram_v1.pt",
  "max_new_tokens": 128,
  "system_prompt": "",
  "verify_param_hash": false,
  "safety_enabled": true,
  "note": "弦即上下文模式：fast 6 + slow 6 + behavior 4 soft-prefix；无历史原文进 Qwen；enabled=false 时完全走旧 field+history 路径。fast/slow/behavior ckpt 缺失时模块会标 untrained/placeholder 并按 gated/rule 行为运行（不冒充已训）。verify_param_hash=false 因为 ChatEngine 已做 Qwen 全量哈希前后校验；外挂模块哈希仍在 StringEngine 记录。"
}
```

说明：
- `system_prompt=""` → 用产品自己的 `system_prompt`。**弦模式下该 system prompt 必须是静态文本**；不得把由历史/记忆检索产生的动态块拼进 system prompt（否则违反“只有弦作为上下文”）。若产品现在有动态上下文块（如动态记忆/人物卡），弦模式下需跳过或置空；这是效果/口径上最重要的一条产品接线注意点。
- `mode`: `"string"`(D，默认) / `"history"`(A 回退，用归档原文) / `"none"`(C 对照)；运行期可 `set_string_mode()`。
- fast 自动回退：若 `checkpoints/msctx_v2_natural.pt` 不存在，可把 `fast_checkpoint` 改为 `checkpoints/msctx_d_exp13.pt`（已验证）；不要留不存在路径导致启动报错。
- slow 未训时把 `slow_checkpoint` 指向 `slow_l3_untrained.pt`（或留空→随机初始化 exp19 架构）；两者都 `trained=false` → 前缀 gated 0，状态照常更新。
- behavior 正式 ckpt 未落盘前：`behavior_mode:"rule"`（占位 driver）或 `"ckpt"` + `behavior_checkpoint:"checkpoints/pilot.pt"`（pilot，exp18 gate 低置信时不注入 hint）。

### 1.2 `product/surge_chat_v0/surge_chat/engine.py` — 4 处薄接线

> 注：产品 `engine.py`/`safety.py` 在本任务期间（20:21）被 exp16/root 更新过；下面的行号是 20:02 版参考，合并时以**函数名/锚点**定位（`_startup`、`_budget`、`chat_turn`、`state`、`close`、`_write_runtime_status`），不要按行号硬套。

**(a) 顶部 import（行 ~52 后）**

```python
from surge_string.product_adapter import (app_status, create_product_string_engine,
                                          map_turn_record)
```

**(b) `_startup()`：在 `self.tendency = TendencyReader(...)`（约行 173）之后、`self.budget = self._budget()`（约行 176）之前**

```python
self.string_engine = None
self.string_mode = None
_sc = self.cfg.get("string_core") or {}
if _sc.get("enabled"):
    _sc_cfg = dict(self.cfg)
    _sc_cfg["_logs_dir"] = str(self.logs_root)
    self.string_engine = create_product_string_engine(
        _sc_cfg, runtime=self.runtime, state_dir=str(self.store.dir),
        conversation_id=self.conv_id, mock=self.mock, root=self.root,
        fresh=False, log=True,
    )
    self.string_mode = self.string_engine.cfg.mode
```

行为：
- 真实模式复用产品已加载的冻结 `self.runtime`（`ProductQwenBackend(runtime=..., close_runtime=False)`），**不二次加载 Qwen、不关闭产品 runtime**；
- mock 模式 StringEngine 使用确定性 `MockStringBackend`（不加载 Qwen）；
- 弦状态落在 `<state_dir>/<conv>/string_core/`（`string_state.npz/json`、`history.jsonl`、`session.json`），旧 field 状态与旧 `history.jsonl` 原样保留；
- StringEngine 自带 `NoGradRuntime`（与产品 guard 嵌套安全：内层安装/卸载后恢复外层拦截）；`verify_param_hash=false`（产品已做 Qwen 全量前后哈希；外挂模块哈希仍记录在 `string_engine.close()` 的 `param_hash_check.modules`）。

**(c) `_budget()`（约行 267）— 弦模式按实际生效模块计账**

```python
def _budget(self) -> dict:
    if getattr(self, "string_engine", None) is not None:
        sb = self.string_engine.budget
        return build_budget_report(
            self.cfg, self.runtime, field_params=0, readout_head_params=0,
            adapter_params=0, backend_name="string_core", readout_mode="string_core",
            extra_ours={"string_core": int(sb["ours"]["total_params"])},
            state_bytes=self.string_engine.store.state_bytes_report(),
        )
    return build_budget_report(...)  # 原实现不动
```

结果：`conservative_total = 2,274,069,824（Qwen 官方，冻结）+ string_core ours`（fast 0.66M + slow 2.45M + behavior 0/3.16M + fusion 0.27M ≈ 3.38M–6.54M）→ **2.278B–2.281B < 3B**；`ours <= 725,930,176`。旧 field/readout 参数在弦模式不计入（不参与运行）。

**(d) `chat_turn()` 开头（约行 328 校验之后）**

```python
if getattr(self, "string_engine", None) is not None:
    return self._string_chat_turn(user_text, on_text=on_text)
```

新增方法（放 `chat_turn` 后）：

```python
def _string_chat_turn(self, user_text: str, on_text=None) -> dict:
    t0 = time.perf_counter()
    rec = self.string_engine.turn(user_text, on_text=on_text)
    rec = map_turn_record(rec, self.cfg)        # 保留产品 CLI/APP/history 既有字段
    # 产品侧原始归档/会话镜像（供显示、回放、A 回退；弦模式不读它进 Qwen）
    self.history.append(rec)
    self.store.append_history(rec)
    self.session.update({
        "updated_at": now_iso(), "turn_count": len(self.history),
        "last_backend": "string_core", "last_readout": rec["readout"]["mode"],
        "last_user_at": rec["ts"],
        "string_core_state_sha256": self.string_engine.state_sha,
    })
    self.store.save_session(self.session)
    if self.logger is not None:
        self.logger.turn(rec)
    return rec

def set_string_mode(self, mode: str) -> None:
    """D→A/C 回退或 A/C→D；A/C 不更新弦状态，切回 D 时弦状态停留在最后一次 D 轮。"""
    if self.string_engine is None:
        raise RuntimeError("string_core.enabled is false")
    if mode not in ("string", "history", "none"):
        raise ValueError("mode must be string|history|none")
    self.string_mode = mode
    self.string_engine.cfg.mode = mode
```

注意：`StringEngine.turn` 默认读取 `cfg.mode`；`A`(history) 模式使用 StringEngine 自己的归档（`<conv>/string_core/history.jsonl`，仅记录经过 StringEngine 的轮次）。若从旧模式中途切到弦模式，旧历史不在 string archive 中：A 回退会看不到旧轮次；需要时用 `string_engine.rebuild_state_from_archive(history=pairs)` 显式重放（只离线/迁移用，不把原文送 Qwen）。

**(e) `state()`（约行 551）— 增加 APP/CLI 可见字段**

```python
if getattr(self, "string_engine", None) is not None:
    st = self.string_engine.state()
    result["string_core"] = app_status(st)
    result["string_core_full"] = {
        "fast": st["fast"], "slow": st["slow"], "behavior": st["behavior"], "readout": st["readout"],
        "state": st["state"], "state_sha256": st["state_sha256"],
        "state_dir": st["state_dir"], "budget": st["budget"],
        "param_hash_before": st["param_hash_before"],
        "paths": st["paths"],
    }
```

**(f) `close()`（约行 587）— 在计算 `hash_after` 之后、`self.runtime.close()`（约行 654）之前**

```python
string_close = None
if getattr(self, "string_engine", None) is not None:
    string_close = self.string_engine.close()   # 外挂模块哈希校验 + 保存弦状态 + 关闭内部 guard；不关闭共享 runtime
```

把 `string_close` 的精简信息（`state_sha256 / param_hash_check.modules / guard / state_files`）写进 `report`/`session`/close event。注意顺序：产品在 close 开头已算 Qwen `hash_after`；StringEngine.close 只哈希外挂模块（fast/slow/behavior/fusion），并校验 before==after；`ProductQwenBackend(close_runtime=False)` 不会提前关闭 `self.runtime`，随后产品照常 `self.runtime.close()`。若 `verify_param_hash=true` 也可以，但 Qwen 会被哈希两次（多几秒）。

**(g) `_write_runtime_status()`（约行 279）— 可选**

在 status dict 里加 `"string_core": app_status(self.string_engine.state())`（若启用）；APP 读 `runtime_status.json` 或 `engine.state()` 均可。

### 1.3 `product/surge_chat_v0/surge_chat/cli.py` — 可选

- 增加 `/mode string|history|none` 或 `--string-mode`：调用 `engine.set_string_mode(...)`；`/state` 已能打印 `engine.state()`，自动带上 `string_core`。
- `--mock` 时现有 `ChatEngine(mock=True)` 建的是产品 `MockRuntime`；`create_product_string_engine(..., mock=True)` 会改用 `MockStringBackend`，不依赖产品 mock runtime 的 `_embed`。真实模式用 `runtime=...` 复用。

### 1.4 `product/surge_chat_v0/surge_chat/safety.py` — 不改

exp17 已把产品 safety 逻辑（exp16 加强：crisis/third_party/caution 四档 + 否定保护 + 回复后检 + F09 有害建议后检；每轮非安全回复也审有害建议；immediate-danger 用用户原文；`safe_crisis_reply(..., user_text=...)`；`detect_harmful_advice(text, user_text=...)` 医疗语境豁免）**固定到同步快照并 vendored 到 `surge_string/safety.py`**：`surge_string/vendor/product_safety_snapshot.py` 为同步时产品 `safety.py` 逐字副本（20:48，SHA `e297b32c…`），`surge_string/safety.py` = 快照 + 文末 `logic_sha256()`。`product/surge_chat_v0/surge_chat/safety.py` 与 `engine.py` 在本任务期间被 exp16/root 多次更新（20:47 仍在变），**合并时请以合并当时的产品 `safety.py` 重新同步 vendor**：
1. 运行 `python -X utf8 scripts/sync_product_safety.py`（自动更新 snapshot、重建 `safety.py`、更新 `surge_string/vendor/PROVENANCE.json`）；
2. 跑 `tests/test_string_core.py::TestSafetyGuardBudget::test_01_safety_parity_with_product`（对快照 parity）与 `test_01b_live_product_safety_drift_report`（`same` 应为 true）；
3. 若产品后续再改，重复 1–2。`results/safety_drift_latest.json` 记录最近一次快照 vs 产品 SHA；`test_01b` 只报告 drift、不误报失败。

StringEngine 的安全行为：`level != none`（crisis/third_party/caution）→ **前缀禁用 + 行为 hint/gain 旁路 + 对应 addendum + buffer 后检 + 分级 fallback**（immediate-danger 从用户原文取线索 → `CRISIS_IMMEDIATE_FALLBACK`）；F09：健康话题 buffer，**所有非安全回复**都过 `detect_harmful_advice`（有害则替换为 `HARMFUL_ADVICE_FALLBACK`，不关前缀）。安全后仍写回状态（对话继续）；`safety_record` 逐轮记录 level/matches/fallback/harmful 等。exp18 行为头自身的 `safety_suspect` 旁路（不注入 hint、撤 gain）也在 `Exp18BehaviorHead` 内生效。

### 1.5 `product/surge_chat_v0/surge_chat/state_store.py` — 不改

弦状态存 `<state_dir>/<conv>/string_core/`，由 `StringStateStore` 原子写；产品 `ConversationStore` 继续管理旧 `field_*` 与 `history.jsonl`。新会话 = 新 conv 目录 = 自动全新弦状态；同 conv 重置请调用 `engine.string_engine.reset_state(clear_archive=True)`。

## 2. exp15 / exp19 / exp18 checkpoint 接入细节

### 2.1 exp15（fast 读出，已训练）
- 路径：`experiments/exp15_context_string_v2/checkpoints/msctx_natural_best.pt` 或 `release/msctx_v2_natural.pt`。
- 格式与 exp13 同：`{"config": MSContextConfig dict, "state_dict": ..., "trained": True, "step", "val_nll", ...}`；`max_mem_tokens=256`（由 config 自动读取）；`n_scales=6`、`tau_init=(0.5…16)`、hidden 2048。
- 配置：`string_core.fast_checkpoint = "checkpoints/msctx_v2_natural.pt"`；或环境变量/命令行 `--fast-ckpt`。
- 状态指纹包含 fast ckpt SHA + max_mem_tokens + τ 等；**换 ckpt 后旧状态会报 `StateMismatchError`**（明确报错）→ 新会话 `--fresh`，或 `rebuild_state_from_archive()`。
- 训练/评估口径以 exp15 报告为准；exp17 只负责接入与闭环验证，不替它宣称效果。

### 2.2 exp19（slow L3 黑盒，多档/连续 τ）
- 路径：`.../exp19_slow_l3/checkpoints/slow_l3_seed20261218.pt`（训练版）或 `slow_l3_untrained.pt`（当前 smoke；`trained=false`）；若为 `fast_slow_l3_seed20261218.pt` 复合 ckpt，取其中可作为 slow ckpt 的那份（`SlowL3Runtime.from_checkpoint` 可读的顶层 `config/state_dict`；若顶层结构不同，从 `ckpt["slow"]` 另存为独立 slow ckpt，见 exp19 INTERFACE.md）。
- 加载：`surge_string/slow_l3.py::SlowL3Module` → vendored `SlowL3Runtime.from_checkpoint`；状态 `h[1,8,48]`→384-d；每消息 `update_message(role, E[L,2048])`；读出 `readout(state, E_query)` → [6,2048]。
- 行为：`trained=true` → slow 6 槽直接进前缀（+ fast 6 = 12 槽；behavior 4 槽仍待投影训练）；`trained=false` 或未给 ckpt → 随机初始化 exp19 架构，`trained=false`，前缀 gated 0（不注脏），slow 状态仍更新/持久化并进入 behavior 状态摘要。
- **训练版落盘替换**：同路径覆盖 `slow_l3_seed20261218.pt`（SHA 变化 → 状态指纹变化 → 旧状态报 mismatch；新会话或重放归档）。`SlowL3Module.fingerprint()` 含 ckpt SHA 与 impl SHA。
- 若 exp19 后续改 `slow_l3.py`：重新复制到 `surge_string/vendor/slow_l3_exp19.py` 并重跑单测（`SlowL3Module` 接口断言：update/readout/export/import/reset/tau 8 档）。

### 2.3 exp18（行为/本能头，可选 ckpt）
- 路径：`.../exp18_behavior_head/checkpoints/bh_ngram_v1.pt`（正式；落盘后优先）或 `pilot.pt`/`pilot48.pt`（pilot，已验适配）。
- 加载：`Exp18BehaviorHead(checkpoint)` → vendored `behavior_head.py::BehaviorHead.from_pretrained`；调用 `predict(context=[], user_message, state_summary)` + `drive_plan(prediction, mode="system_hint", crisis=...)`。
- **不传历史原文**：`context=[]`，行为头只读**弦状态摘要**（`state_summary`，12 个规范键，[0,1]：fast_activation/focus/coherence/swap_pressure/speech_p、slow_activation/valence/energy、turn_index/repeat_ratio/user_len/question_rate）+ 当前消息文本线索。
- driver：`drive_plan` 的输出 `text_hint` 追加到短 system prompt（exp18 自身 gate：低置信/高歧义不注入；crisis 必不注入）；`tendencies`（exp18 4 倾向 + ask/suggest/soothe 代理）映射 prefix_gain [0.80,1.15] 缩放 fast 前缀；`avoid/alert` exp18 不可辨识 → 0/未用（规则 driver 里有启发式近似）。
- 未训/无 ckpt：`behavior_mode:"rule"`（`RuleBehaviorHead`，0 参数，hint 前缀 `【行为倾向·占位规则】`）或 `"off"`（纯前缀消融）。**不得把 rule 占位说成训练后的行为策略**。
- 行为 4 槽投影 `BehaviorSlotProjector`（16→32→4×2048，270,880 参数，零初始化）：离线训练入口在 `surge_string/readout.py`；训练后把 `state_dict`（或 `{"state_dict":..., "trained": true, "note":...}`）存为 `checkpoints/behavior_slots.pt`，配置 `string_core.behavior_slot_ckpt = "checkpoints/behavior_slots.pt"`（或 CLI `--behavior-slot-ckpt`）即可加载 → 满 16 槽（fast 6 + slow 6 + behavior 4）。加载器 `FusedReadout.load_behavior_proj` 已实现并用合成 ckpt 单测验证 16 槽全布局；`trained=false` 的 ckpt 只作管线诊断、记录里如实标未训。**真实训练投影待做**（当前未训 → 0 槽跳过）。

### 2.4 fast/slow/behavior 与状态的校验矩阵

| 变化 | 状态是否可复用 | 行为 |
|---|---|---|
| 换 fast ckpt（exp13→exp15） | 否（fast 指纹变） | `StateMismatchError`；`--fresh` 或 `rebuild_state_from_archive()` |
| 换 slow ckpt（untrained→trained） | 否（slow 指纹变） | 同上；训练版刚开始的新会话自然全新 |
| 换 behavior 模式/ckpt | **是**（状态指纹只含 fast+slow） | 可直接续聊；行为/提示/增益变化记入逐轮记录；可做同状态消融 |
| 换 readout_mode（full/fast_only/…） | 是 | 同上；状态不变，仅读出口径变化 |
| 只改 max_mem_tokens 配置（非 ckpt config） | 否（fast 指纹含该值） | mismatch；用 ckpt config 的默认值最稳 |

## 3. APP 显示（模块 / 训练状态 / 参数量 / 弦状态）

数据源：`engine.state()["string_core"]`（`product_adapter.app_status`），也已写入 `runtime_status.json`（若按 1.2(g) 加）。字段：

```json
{
  "enabled": true, "mode": "string", "mock": false, "turns_completed": 5, "state_sha256": "…",
  "modules": [
    {"id":"fast","label":"快弦 MS-Ctx","kind":"msctx_checkpoint","trained":true,"param_count":659512,"checkpoint":".../msctx_v2_natural.pt"},
    {"id":"slow","label":"慢弦 L3","kind":"exp19_checkpoint","trained":true,"param_count":2445352,"checkpoint":".../slow_l3_seed20261218.pt"},
    {"id":"behavior","label":"行为/本能头","kind":"exp18_checkpoint","trained":true,"param_count":3160240,"checkpoint":".../bh_ngram_v1.pt"}
  ],
  "readout": {"layout_full":{"fast":6,"slow":6,"behavior":4,"total":16},"trained":false,
              "note":"fast 6 + slow 6 + behaviour 4 = 16-slot budget; zero/untrained sources are skipped, not injected"},
  "budget": {"ours_params":6535984,"ours_modules":{"fast_readout":659512,"slow_l3":2445352,"behavior_head":3160240,"readout_fusion":270880},
             "trained_flags":{"fast_readout":true,"slow_l3":true,"behavior_head":true,"readout_fusion":false},
             "qwen_official_frozen_params":2274069824,"qwen_runtime_loaded_params":1881825088,
             "conservative_total_params":2280605808,"within_3b":true},
  "guard_ok": true,
  "safety": {"levels":["crisis","third_party","caution","none"],"prefix_disabled_in_safety_mode":true},
  "disclaimer": "untrained modules are labeled trained=false and gated/zero; rule driver is a placeholder; …"
}
```

APP 建议展示（人话、不冒充）：
- 标题：`弦上下文模式：开（D）` + 下拉 `D 弦 / A 历史回退 / C 无状态`；`A/C` 时提示“弦状态暂停，切回 D 从上次 D 轮继续”。
- 模块行：`快弦 MS-Ctx · 已训练 · 0.66M`；`慢弦 L3 · 未训练（占位，前缀 gated 0）· 2.45M` 或 `已训练 · 2.45M`；`行为头 · 规则占位` 或 `exp18 已训练 · 3.16M`；`行为槽融合 · 未训练（当前 0 槽）`。
- 参数行：`外挂 x.xxM + 冻结 Qwen 2.274B = 2.28B < 3B（8GB 可跑）`；`运行时无梯度/无在线反传`。
- 弦状态：`轮次 N · 快弦记忆 192 tokens · 慢状态 384-d · state_sha 前 8 位`；最近一轮：`policy=… / 前缀 N 槽（fast/slow/behavior）/ leak=[] / safety=…`。
- 警示：若 `slow.trained=false` 或 `behavior.trained=false`：显示“未训练模块不参与内容注入（gated/占位规则）；当前仅验证机制闭环，不代表已训效果”。**不能显示成“慢弦/行为已生效”。**

## 4. 验收与测试清单（root 合并后）

1. `string_core.enabled=false`：旧路径回归（产品 39 项单测 + 旧 3 轮真机）不受影响。
2. `enabled=true --mock`：使用产品 CLI/APP 走 3 轮：prompt 无历史原文；`state()["string_core"]` 正常；日志/归档写入 `<state>/<conv>/string_core/` 与产品 `history.jsonl`；重启续聊 `resumed_turns` 正确；危险输入触发安全兜底且前缀 0。
3. `enabled=true` 真实 Qwen：短 3 轮→重启→再 1 轮；参数哈希 Qwen before==after（产品 close 校验）+ 外挂模块 before==after（StringEngine close 记录）；显存/延迟记录；`results` 存证。
4. 安全回归：`crisis / third_party / caution / F09` 各至少 1 条真实/ mock；确认前缀/行为旁路 + 对应 addendum/fallback；旧“笑死/想死你了”不误触发。
5. 预算：`engine.state()["budget"]` 与产品 `measured_runtime` 一致；`within_3b=True`；换 exp18 正式 ckpt 后重算（参数量可能不同）。
6. 长测（机制完整后）：10+ 轮名字/偏好/前文承接、重启、A vs C vs D vs D_shuf、NLL/生成/配对 CI（用 `eval_protocol --backend qwen` 扩到自然集 `eval_probes`/`eval_natural_val`）；安全评测用 exp16 集。

## 5. 回滚

把 `string_core.enabled` 改回 `false`（或移除该块）→ `ChatEngine` 完全不创建 StringEngine，旧 field+history 路径原样运行；弦状态在独立子目录，不污染旧 `field_*`/`history.jsonl`；已写入的产品 `history.jsonl` 中 string 模式记录带 `backend:"string_core"`，回退后旧路径按 `user/assistant` 字段仍可读（A 文本历史会把它们当普通历史轮）。如需清理：停用后移走 `<state>/<conv>/string_core/` 即可（不要删 `data`）。

## 6. 已知产品接入风险 / 注意

1. **静态 system prompt**：弦模式必须只给静态 system prompt + 当前消息 + soft-prefix；产品任何历史/记忆动态块都不应进 system/history（否则泄漏历史原文）。若产品需要保留人格/安全风格，放静态 system prompt 或行为 hint，不要放检索到的原文。
2. **双 guard 嵌套**：StringEngine 自己的 `NoGradRuntime` 与产品 `NoGradRuntime` 会嵌套；进入/退出顺序正确时互不破坏（内层卸载恢复外层拦截）。合并后跑一次 backward 拦截测试确认。
3. **Qwen 哈希次数**：`verify_param_hash=false` 避免重复全量哈希（产品已做）；若开启会多几秒/次启动与关闭。
4. **归档双写**：弦模式下 `StringEngine` 与产品各自归档一份（各自 `history.jsonl`）；产品侧用于显示/A 回退，StringEngine 侧用于状态重放与审计。两处都存原文（实验阶段数据不做过滤；产品阶段再评估脱敏/保留策略）。`prompt` 文本也逐轮存在归档里（审计“无历史原文”用），长对话体积约线性增长；可按需关闭 `store_prompt`。
5. **A/C 不更新状态**：从 D 切 A/C 再切回 D，弦状态停在最后 D 轮；若需把 A 轮也吸收，显式 `observe_history`/`rebuild_state_from_archive`（离线重放，不调 Qwen）。产品交互应在 UI 明示，或默认只在会话始终用 D（A 仅评测/回退）。
6. **行为头 mismatch 不报错**：状态指纹只含 fast/slow，换 behavior/readout 可续聊；这是有意（同状态消融），但 APP 需显示当前 behavior 来源，避免误读。
7. **exp15/19/18 训练版与 exp17 的时序**：exp17 已兼容同格式；若 exp15/19 改变 state_dict 键/接口，需更新 vendored 与加载器（快速失败：`load_state_dict(strict=True)` / config 校验会明确报错）。
8. **不把 untrained 当生效**：slow untrained → gated 0；behavior rule → hint 标“占位规则”；behavior 槽零；`trained_flags`/`notes`/APP disclaimer 必须保留。真实 Qwen 上“行为 hint 是否真的改善回复”目前只有 pilot/规则占位，未做统计评估；不要写进产品宣传。
9. **安全**：复用当前产品 best-effort 护栏（非临床评估）；产品阶段仍需专家审阅/F17 test；实验阶段数据 unfiltered 口径不带入产品发布数据。
10. **不改 Qwen / 不加 LoRA**：`surge_string` 没有任何 Qwen 训练代码/优化器；离线训练只发生在各模块自己的实验目录（exp13/15/18/19）。

## 7. 训练/评估衔接（后续）

- **exp15**：训练完成后把 best ckpt 放产品 `checkpoints/`；`fast_checkpoint` 指向它；用 `eval_protocol --backend qwen --data exp15/data/eval_natural_val.jsonl --conditions A,C,D,D_shuf,D_no_behavior --nll` 跑自然多轮；与 exp15 自己报告数字交叉核对。
- **exp19**：训练版落盘后 `slow_l3_seed20261218.pt` 覆盖；复跑 `D` vs `D_fast_only` vs `D_slow_only` vs `D_shuf`；确认 slow 6 槽进入 prefix（`readout.sources.slow.used=true`、`n_slots=12`）；如 `trained=false` 绝不能当 slow 已生效。
- **exp18**：正式 `bh_ngram_v1.pt` 落盘后切 `behavior_mode:"ckpt"`；观察 `drive_plan.applied` 比例/策略分布/policy；用 `eval_protocol` 行为场景（exp7/exp9 aux val）评估“驱动 vs 不驱动”；注意 exp18 自己报告的弱标签上限。
- **behavior 4 槽投影**：离线用（状态摘要+行为策略 → 回复 NLL 或行为标签）训练 `BehaviorSlotProjector`（`surge_string/readout.py`），保存 `state_dict`（或带 `trained:true`）；配置 `behavior_slot_ckpt` / CLI `--behavior-slot-ckpt` 加载后 full 模式变 16 槽（加载器与布局已用合成 ckpt 单测验过）。训练只离线，运行时仍 `no_grad`。
