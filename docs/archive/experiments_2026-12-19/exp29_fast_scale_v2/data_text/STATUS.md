# exp29 fast-scale v2 — STATUS（已取消；保留记录，2026-12-18 22:42）

> **本目录不是 fast 成果，不用于产品/报告主表。** 22:26–22:32 用户连续纠偏：fast 应是“涨落场/召回器”，不是“历史编码器→cross-attn→soft prefix→NLL”适配器（`docs/design/ARCHITECTURE_ROLES.md` 22:32）。因此 exp29 原方案（exp26 10.86M 继续训练 + 显式幅度/召回头 + content/deep 门控 + shuffle margin + EOS）在**未启动训练、未上 GPU**前被取消；只完成了代码与数据准备。新方向见 `experiments/exp30_fast_field_recall/`。

## 已保留文件

- `src/`：`ms_context_v2.py`（exp26 v3 + delta gate/内容归一 + per-token amplitude/recall head 草案）、`msctx_v2_data.py`、`v2_labels.py`（**fact/alias 严格正 + 同句窗口/gold 相关内容正 + old_fact 负** 的 token 级标签；exp30 直接复用其标签函数）、`build_data_v2.py`、`train_v2.py`（未运行）。
- `data/`：`eval_probes.jsonl`(35)、`eval_synth32.jsonl`(32)、`eval_natural_val.jsonl`(96)、`eval_fact_long.jsonl`(64)、`dev_select_scale.jsonl`(192) —— 冻结评估集/选择集；`v2_stats.json`（标签统计、泄漏核查）。**旧 `v2_stage_a/b/natural.pkl` 已由 root 按清理删除（约238MB），不引用。**
- `logs/build_data_v2.log`：数据构建日志（已完成的旧池：2400/9800/24000 行、标签正例率等）。
- `checkpoints/`、`release/`、`results/`：空（未训练、未写发布物）。

## 关键信息（供后续复用）

- token 级标签：`fact`（fact/aliases 命中）、`rel`（事实句 ±6 窗口内容词 + gold 重合内容词）、`pos=fact|rel`、`old` 负；自然行弱标签（gold∩历史）。
- EOS 发现（仍有效）：tokenizer eos=`<|im_end|>`=248046，但 Qwen `text_config.eos_token_id=248044` 且无 generation_config → exp26 生成只认 248044 才停，模型即使输出 `<|im_end|>` 也继续续写 `\nuser...`（被 skip_special_tokens 剥掉 im_end 后看似续写模板）。**后续评估/运行时显式 `eos_token_id=[248046,248044]`**（exp30 direct 计划已纳入）。
- 未做：exp26 content/deep 归因消融未跑；exp29 训练未跑；exp29 不产出任何数字结论。

## 复用方式

- `exp30/src/build_field_items.py` 导入本目录 `src/v2_labels.py` 的 `compute_token_labels`（标签逻辑一致）；`exp30` 的训练/评估全部在 exp30 内。
- 若未来恢复“整合器/integrator”实验，可参考 `ms_context_v2.py` 的门控/内容归一实现；但不得把它当 fast 主体、不得把 reply NLL 作为 fast 主目标。
