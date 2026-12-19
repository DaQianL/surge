# 产品真机弦模式 smoke（2026-12-18 21:11–21:12，root 执行）

> 目的：验证训练产物已真正进入 `product/surge_chat_v0` 并在真实冻结 Qwen3.5-2B 上跑通 **12 槽弦模式**（fast 6 + slow 6，behavior 策略注入）、无历史原文泄漏、重启续聊、哈希/guard/预算。**只作链路/接口验收，不作效果/内容承接成立的证据。**

## 配置

- 隔离配置：`product/surge_chat_v0/logs/root_string_real_smoke/config.json`（state/logs/measured_runtime 全在 `logs/root_string_real_smoke/` 下，未写脏正式 state；未手改 `config/measured_runtime.json`）。
- `--string --config ...`，会话 `root_string_real_2110`；真实 Qwen（冻结，GPU）；`string_core.max_new_tokens=48`（避免高 max_new 模板续写；`sentence_stop` 继承）。
- 模块：fast `msctx_v2_natural.pt`（exp15 step2400，659,512，trained）；slow `slow_l3_seed20261218.pt`（exp19 step150，2,445,352，trained；8τ=[.768,1.555,3.0449,6.1699,12.2062,24.3434,48.8902,97.4409]）；behavior `bh_ngram_v1.pt`（exp18 正式，3,161,307，trained；gate 0.35/0.10）；fusion 270,880 untrained（0 注入）。
- 预算：ours 6,537,051（fast+slow+behavior+fusion）+ Qwen 官方 2,274,069,824 = **2,280,606,875 / 3,000,000,000**（余 719,393,125）；`within_budget=true`。

## 结果 1：2 轮（`logs/root_string_real_smoke/run.log`）

| 轮 | 用户 | 实际输出（greedy，max_new=48） | 机制记录 |
|---|---|---|---|
| 1 | 你好，我叫林见夏，最近项目上线有点累。 | 你好，林见夏。听起来这个项目上线的过程确实很让人疲惫呢。 | 前缀 **6/16**（fast:0/slow:6/behavior:0）；策略 `empathic_affirm`（exp18_ckpt）；历史进 prompt 0 轮 / leak []；安全 none；首字 .73s/总 3.01s；上下文 502/8192 |
| 2 | 你还记得我叫什么吗？ | **我不知道，你叫我什么我就叫什么。** | 前缀 **12/16**（fast:6/slow:6/behavior:0）；策略 `inform_provide`；历史进 prompt 0 轮 / leak []；安全 none；首字 .17s/总 .67s；上下文 398/8192 |

- 启动摘要：`弦模式 string；快弦 trained 659,512 · 慢弦 trained 2,445,352（prefix=raw）· 行为头 exp18_checkpoint 3,161,307 · 融合 untrained 270,880；外挂 6,537,051；保守总计 2,280,606,875（within 3B）；前缀预算 16 槽`。
- 关闭：`param_hash` 前/后 `d88e7e3fa625c891…` 一致 ✓；外挂 fast/slow/behavior/fusion before==after ✓；guard blocked 0 / tracked 0 / grad-enabled 0 ✓；VRAM 4.712/7.996GB；弦状态 2 轮 sha `1cff3e49adc9…`。

## 结果 2：重启续聊（`logs/root_string_real_smoke/run_restart.log`）

- 新进程加载同一状态：`已恢复历史: 2 轮（弦状态 2 轮）`；第 3 轮用户“我叫什么名字？”→ **“我不知道呀，不过没关系，如果你愿意的话，告诉我你的名字就好啦。”**
- 前缀 **12/16（fast:6/slow:6）**；`历史进 prompt 0 轮 / leak []`；策略 `inform_provide`；首字 .58s/总 1.37s；VRAM 4.708GB；关闭弦状态 3 轮 sha `92f807f7e614…`；哈希/guard ✓；`param_hash` 一致。

## 结论（必须这样写）

1. **链路/接口真实通过**：训练版 fast/slow/behavior 已在产品真实加载；slow 6 槽 trained/生效；**T1 slow-only 6 槽 → T2/T3 12 槽**；无历史原文进 Qwen（5 次生成均 `history_in_prompt=false, leak=[]`）；行为头 exp18 真实驱动策略；重启续状态；外挂+Qwen 哈希一致；guard 无梯度；预算 <3B；真实短 max_new 输出未出现模板续写/think 泄漏。
2. **内容承接失败（负结果）**：用户明确说“我叫林见夏”，两轮后（含重启）问名字，模型 **两次都答不知道**；T2/T3 的 12 槽 slow 前缀没有带来姓名召回。与 exp15（probes 2/35=D_shuf；自然 NLL 增益 88% 来自 style/query 前缀）和 exp19（Slow≈SlowShuf NS、FastSlow 比 Fast 差）一致：**当前 fast+slow 12 槽不足以上下文召回；不能称“弦即上下文已实现”**。
3. 产品默认仍 `string_core.enabled=false` 的 history/A 路径；string 仅实验模式。slow 训练版是 **150 步/600 样本/0.0566 epoch 的短训 pilot**（不是充分训练；τ 几乎未学）；其 eval 负结果已写进 `exp19/REPORT.md`/`INTERIM` 与产品 README §10.6。
4. 下一步按文献/审计：不要加曲线公式；先修遗忘测量与机制（弱/中/强分层、干扰/复习/再学节省、边级巩固/异质耐久、数据驱动 τ）+ 更长/更充分的 slow 训练 + fast/slow 真正联合训练/读出目标；真实多题 A/C/D/D_shuf/slow 消融 + CI 后再谈效果。

## 证据路径

- `product/surge_chat_v0/logs/root_string_real_smoke/config.json`
- `run.log`（2 轮 + `/state` + 关闭）、`run_restart.log`（重启 1 轮）
- `state/root_string_real_2110/{session.json,history.jsonl,field_field_real.*,string_core/{string_state.npz,string_state.json,history.jsonl,session.json}}`
- `logs/root_string_real_smoke/logs/sessions/root_string_real_2110_chat_*.jsonl`（逐轮记录）
- 产品集成/测试：`docs/design/PRODUCT_STRING_INTEGRATION_DONE.md`（62/62）；`APP_STRING_MODE.md`
