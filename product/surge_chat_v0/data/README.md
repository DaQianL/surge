# data/ — 场数据说明（研究用途，谨慎再分发）

> 本目录包含从 **SoulChat** 统计得到、并含官方 Qwen `embed_tokens` 对应行的派生数据。
> **SoulChat 上游限非商业研究用途**；`data/real_tokens_*.npz/json` 不要直接提交到公开仓库或再分发。
> 详见根目录 [NOTICE.md](../NOTICE.md)。Qwen 权重与 SoulChat 原始语料均**不在**本目录内。

## 文件

| 文件 | 大小 | 说明 |
|---|---:|---|
| `real_tokens_v0.npz` | 498,127 B | **默认后端数据**：128 个真实 Qwen token、2048d embedding（float16）、`cooc`/`assoc`（474 条无向加权共现边）、`embedding_similarity`、`counts`、`token_ids`、`strings`（object 数组，读取时 `allow_pickle=True`） |
| `real_tokens_v0.json` | 39,257 B | v0 元数据 + 边表（来自 exp4，只读副本） |
| `READ_ME_REAL_TOKENS_v0_source.md` | 1,066 B | exp4 v0 数据卡（只读副本） |
| `real_tokens_v1_512.npz` | 2,935,861 B | **可选实验后端**：512 token（128 高频骨架 + 384 内容词）、2,369 边、2048d embedding；默认关闭 |
| `real_tokens_v1_512.json` | 270,192 B | v1 元数据、边表、选择规则审计（只读副本） |
| `READ_ME_REAL_TOKENS_v1_512_source.md` | 17,236 B | exp4 v1 数据卡（只读副本） |

## 来源（只读复制自 exp4，未改动）

- 语料：`experiments/exp1_third_layer_blackbox/data/raw/soulchat/SoulChatCorpus-sft-multi-Turn.json`
  （ModelScope `YIRONGCHEN/SoulChatCorpus`，元数据 Apache-2.0，README 限非商业研究）。
- v0：前 4,000 段 / 47,044 消息 / 1,204,937 tokens；128 个高频 CJK token；同消息窗口 ±4 共现，top-5 邻居对称化 → 474 边。
- v1：前 12,000 段 / 141,181 消息 / 3,757,906 tokens；512 token（128 骨架 + 165 内容锚点 + 219 频次填充）→ 2,369 边。
- Embedding：官方 Qwen `model.language_model.embed_tokens.weight` 对应行（只读，未改权重），另存归一化余弦相似度矩阵。
- 生成脚本：`experiments/exp4_real_tokens/tools/prepare_real_tokens.py`、`prepare_real_tokens_v1.py`。
- SHA-256（前 24 位）：v0 `c6f1f16b40840f10f1b16e7f`；v1 `4564ae763fe5652042b73712`。

## 在 SurgeChat v0 中的用途

- **默认 `field_real`** 读 `real_tokens_v0.npz`：128 token 场，CPU 上约 2–3 ms/tick（本机 40 tick 含汇总约 0.12 s）。
- **实验 `field_real_v1_512`** 读 `real_tokens_v1_512.npz`：覆盖更好（数据卡：关键内容词覆盖 13.2% → 92.1%），但旧参数下
  idle 自燃（数据卡 mean `speak_p≈0.593`；本机 selfcheck 40 tick idle 后 `speech_p=0.672`）且本机实测 47–96 ms/tick（受共享机器负载影响），
  **不是默认**；`--backend field_real_v1_512` 可实验。
- 场数据决定：token 词表、共现关联图 C、embedding 余弦 S、耐久度统计；不参与 Qwen 生成训练，也不改变 Qwen 权重。

## 开源替代 / 无受限数据时

```powershell
# 生成无版权问题的合成场数据（假 token id，仅用于场机制 / --mock）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\make_synthetic_field_data.py --out data\synthetic_tokens.npz
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m surge_chat --mock --conversation demo --field-data data\synthetic_tokens.npz
```

若要真实 Qwen 生成 + 合成场：用 `--readout none`（合成 token id 不是真实 Qwen 词表 id，不能作 soft prefix）。
若要真实 soft-prefix 读出，请用合法语料重新生成与 Qwen tokenizer 对齐的 `real_tokens_*.npz`（参考 exp4 脚本）。

## 数据限制（重要）

- v0 128 词表以高频功能词为主，实词覆盖有限：本机 e2e 20 轮中每轮命中词表 0–8 个（见 `logs/verify_e2e/*_summary.json`），
  例如「你好」「谢谢」等日常句可能命中很少甚至为 0；但**用户消息总是直接回复，不靠命中数或 `p_speak` 门控**。
- 共现 ≠ 人脑关联；embedding 是输入词向量，不是情绪/语义标注；数据卡也明确「测试句与锚点非盲测」。
- v1 512 的 idle `speak_p` 偏高，是默认关闭的原因之一；不能用 `p_speak` 决定是否回复用户（v0 从未这样做）。
- 不要把本场数据的激活或读出结果解释为「场已经理解语义 / 控制生成」；详见根目录 README 与 REPORT。
