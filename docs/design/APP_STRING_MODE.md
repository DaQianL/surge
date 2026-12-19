# APP 弦实验模式入口与 mock 验收（2026-12-18 20:52）

> 目标：训练产物不仅在 CLI/engine 里能加载，也能从桌面 APP 进入并显示；默认仍走旧 `history+field` 稳定路径。

## 入口

`app/SurgeChat/main.py` 新增透传参数（`engine_bridge.build_config` → 产品 `cli.make_config`，全部 `getattr` 容错）：

- `--string`：启用弦核心（fast 6 + slow 6 + behavior 4 连续 soft-prefix；无历史原文进 Qwen；等价 `string_core.enabled=true`）
- `--string-mode string|history|none`（D / A 回退 / C 对照；仅 `--string` 生效）
- `--fast-ckpt` / `--slow-ckpt` / `--behavior-ckpt` / `--behavior-mode ckpt|rule|off`
- `--no-adaptive`：关闭后台场自主演化自适应步长（退回固定 `tick_seconds`）

默认不带 `--string` → 旧路径完全不变（`field_real` + 文本历史，`field_t` 语义/测试不变）。

## 显示

- 顶栏：状态 `● 就绪 · 弦实验模式`（mock 加 `· MOCK`），字段位显示 `弦 · string · 6槽/12槽`；`_auto`/真实同样。
- 侧栏 `StatusPanel.update`：当 `state["string_core"]` 启用，覆盖显示：`string 弦核心（无原文历史进 Qwen）`、槽数/弦状态 SHA、模块 trained 一览（`快弦 MS-Ctx✓ · 慢弦 L3○未训/✓ · 行为/本能头✓`）、readout 连续 soft-prefix、能力边界/弦自主演化 no-op 提示；预算仍显示官方 Qwen + 外挂（`within_budget`）。
- 普通产品状态仍显示原场/读出/预算，不受影响。

## Mock 验收（2026-12-18 20:50–20:52，无 GPU）

1. 默认 APP：`tools/verify_all.py` 全绿：syntax / config 16 / UI 49/49 / safety 15/15 / auto 3 轮 `field_t=120`（与改前一致）。
2. 弦实验模式：
```
main.py --mock --string --auto-test --auto-turns 2 --conversation gui_string_mock_2052 \
  --state-dir data\string_mock_state --logs-dir data\string_mock_logs --measured-runtime-file data\string_mock_measured.json
```
结果：`exit=0`、`turns=2`、`errors=[]`、`backend=string_core`；turn1 前缀 0 槽、turn2 `（弦前缀6槽）`；关闭 `param_hash_match=true`、guard ok；状态目录出现 `string_core/{history.jsonl,session.json,string_state.json,string_state.npz}`（1.7MB）与产品 `history.jsonl/session.json`；旧 field 状态保留。证据：`app/SurgeChat/logs/tests/string_mock_2052.log`、`app/SurgeChat/logs/auto/auto_mock_20261218-205054.json`、`app/SurgeChat/data/string_mock_state/gui_string_mock_2052/`。
3. 旧路径回归：APP `tools/verify_all.py` 重跑通过（`app/SurgeChat/logs/tests/root_verify_after_app_string_2052.log`）。

## 边界/未做

- 弦实验模式**无消息自主演化目前是 no-op**（`autonomous_tick` skip）；只有手写场模式后台 tick/自适应。不要把手写场自主涨落展示成弦在演化。
- 真机真实 Qwen 弦模式 smoke（含 slow 训练版 12 槽）待 GPU 空闲由 root 执行；真实效果边界见 `PRODUCT_STRING_INTEGRATION_DONE.md` §8 / product README §10.6（exp15 自然 NLL 增益主要 style/query 前缀、probes D 2/35=D_shuf；不能称弦即上下文）。
- 设置面板未加“弦模式”开关（用 `--string` 启动/`--config` 启用）；默认保持 history/A。
