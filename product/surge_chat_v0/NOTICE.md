# NOTICE / 数据与第三方组件说明（SurgeChat v0）

本目录是 SurgeMind 的本地成品 v0（2026-12-18）。开源/分发前请先读本文件。

## 1. 随本目录分发的内容

| 内容 | 位置 | 说明 |
|---|---|---|
| SurgeChat 产品代码 | `surge_chat/`、`scripts/`、`tests/`、启动脚本、配置、文档 | 本项目新写；`surge_chat/backends/field_real.py` 与 `surge_chat/backends/exp6_neural_field.py` 是从 exp4 / exp6 **只读复制**的代码快照（见下） |
| 真实 token 场数据（128） | `data/real_tokens_v0.npz`、`real_tokens_v0.json` | **研究用途，受上游 SoulChat 限制**；见 §2。默认后端使用 |
| 真实 token 场数据（512，实验） | `data/real_tokens_v1_512.npz`、`real_tokens_v1_512.json` | 同上；默认关闭，仅 `--backend field_real_v1_512` 实验 |
| 数据卡（只读副本） | `data/READ_ME_REAL_TOKENS_v0_source.md`、`READ_ME_REAL_TOKENS_v1_512_source.md` | 来自 exp4 的原始数据说明 |
| exp6 暖启动 checkpoint | `checkpoints/exp6_distill.pt`（55,310 bytes，6,828 参数） | 本项目 exp6 的 distill warm-start 权重快照；不含语料原文；可选后端 `exp6_neural` 使用 |
| 实测日志 / 状态 | `logs/`、`state/` | 本机测试产物，**不随公开仓库发布**（已在 `.gitignore`）；用于本机交付证据 |

## 2. 不随本目录分发的内容

- **Qwen3.5-2B 权重不随包分发**。默认从 `D:\models\qwen3.5-2b-official` 读取；
  官方 Qwen 模型许可见其仓库（Qwen3.5-2B 为 Apache-2.0；以实际模型卡为准）。
  换机器时请自行下载官方权重并修改 `config/default.json` 的 `model.path`。
- **SoulChat 原始语料不随包分发**。`data/real_tokens_*.npz` 不是原始语料，而是从
  SoulChat 前 4,000 / 12,000 段对话统计得到的 token 频次、共现图，以及官方 Qwen
  `embed_tokens` 对应行/余弦相似度。上游 `YIRONGCHEN/SoulChatCorpus`（ModelScope）
  元数据标 Apache-2.0，README 限**非商业研究用途**；请遵守上游条款。
  **公开仓库/分发包请勿直接提交或再分发 `data/real_tokens_*`**（`.gitignore` 已忽略）。
  没有这些数据的用户可：
  1. 用 `scripts/make_synthetic_field_data.py` 生成 `data/synthetic_tokens.npz`，
     以 `--mock --field-data data/synthetic_tokens.npz` 运行场机制/集成测试；
  2. 或用自己的合法语料 + Qwen tokenizer 重跑 exp4 的 `prepare_real_tokens*.py`
     （见 `experiments/exp4_real_tokens/tools/`），生成自己的 `real_tokens_*.npz`。
- 未训练/未附带任何读出头权重、LoRA 适配器权重、第二语言模型。

## 3. 代码快照来源

| 文件 | 来源（只读） | SHA-256 前 24 位 | 备注 |
|---|---|---|---|
| `surge_chat/backends/field_real.py` | `experiments/exp4_real_tokens/src/field_real.py` | `2f2b2804c6dc3ba76af1e2b9` | 未改逻辑，仅复制；exp4 真实 token 场 |
| `surge_chat/backends/exp6_neural_field.py` | `experiments/exp6_neural_field/src/neural_field.py`（2026-12-18 15:09 版） | `367ee8fbd8a8cf7db0c79c11` | 未改逻辑；带 `coh` 局部特征的版本 |
| `checkpoints/exp6_distill.pt` | `experiments/exp6_neural_field/runs/distill.pt`（2026-12-18 15:10 版） | `915fbd7bc14a8de766ed09e6` | stage=`distill_warmstart`，6,828 参数，与上方快照配套 |

`data/real_tokens_v0.npz` SHA-256 前 24 位 `c6f1f16b40840f10f1b16e7f`；
`data/real_tokens_v1_512.npz` 前 24 位 `4564ae763fe5652042b73712`。
SoulChat 来源：`experiments/exp1_third_layer_blackbox/data/raw/soulchat/SoulChatCorpus-sft-multi-Turn.json`
（ModelScope `YIRONGCHEN/SoulChatCorpus`）。

## 4. 许可状态

- 本目录**未附 LICENSE 文件**；产品代码的对外许可证由项目所有者决定（如 MIT / Apache-2.0）。
- 在公开仓库发布前，至少应：
  1. 为 `surge_chat/`、`scripts/`、`tests/` 选定并添加 LICENSE；
  2. 从公开仓库移除 `data/real_tokens_*`（或在确认上游条款允许后再决定）；
  3. 在 README 保留 Qwen 与 SoulChat 的归属与限制说明；
  4. 不把 `logs/`、`state/`、`config/measured_runtime.json` 提交进公开仓库。
- 本产品不宣称拥有意识、真实生理情绪或真实感受；场状态与行为倾向仅为动力学状态与软偏置接口。
