# Real-token field inputs v0 (2026-12-18)

- SoulChat first 4000 dialogues / 47044 messages / 1204937 tokens; research-only local use.
- top 128 CJK tokens (1–4 chars, no punctuation/special); co-occurrence window ±4, weights 1/distance; top-5 per token, symmetrized, row-max normalized.
- Qwen official embeddings: `model.language_model.embed_tokens.weight` rows `[248320, 2048]` → `(128, 2048)` float16; also saved normalized cosine similarity.
- Graph: 474 undirected edges, degree mean 4.30 (min 1.51, max 15.91).
- Top tokens: 你的(14574)、我(11955)、和(10276)、你(9892)、你可以(7143)、自己(6763)、自己的(6412)、一些(6408)、但是(6336)、尝试(5982)、我会(5630)、很(5551)、感受(4688)、或者(3946)、谢谢(3879)、理解(3846)、试着(3641)、需要(3615)、情绪(3512)、他(3495)
- Files: `data/real_tokens_v0.npz` (arrays), `data/real_tokens_v0.json` (meta + edges).
- Caveats: tokenization is Qwen BPE; frequent single chars may dominate; co-occurrence ≠ learned associations; no field dynamics run yet.
