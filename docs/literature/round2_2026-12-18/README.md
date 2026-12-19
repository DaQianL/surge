# 第二轮文献落库（2026-12-18）

本目录是 SurgeMind 文献库的第二轮新增，主题为 **A 遗忘/多时间尺度、B 巩固/间隔/干扰、C 临界/自发、D 稀疏活跃集、E 读出控制**。

## 先看

- **中文综合备忘**：[ROUND2_2026-12-18.md](ROUND2_2026-12-18.md)（按 A–E 组织；每篇区分“论文结论｜摘要级”“对 SurgeMind 的推断”“不能说明什么”；末尾有下一步实验/读出建议与局限）。
- **25 篇短笔记**：[notes/](notes/)（每篇含标题/出处/链接/一句话/论文结论/对 SurgeMind 的用途/不能误用/核验备注）。
- **开放/免费 PDF**：[pdf/](pdf/)（15 篇已下载并通过校验；Davis & Zhong 2017 下载失败，仅摘要笔记；9 篇付费/仅元数据无 PDF）。
- **清单/元数据**：[meta/pdf_manifest.json](meta/pdf_manifest.json)、[meta/round2_catalog.json](meta/round2_catalog.json)、[meta/round2_catalog.csv](meta/round2_catalog.csv)、[meta/README.md](meta/README.md)。
- **索引条目**：`../INDEX.md` 末尾“第二轮（2026-12-18）新增”章节。

## 证据边界（必读）

- 全部为**摘要级**笔记，**未精读全文**；已下载 PDF 只做了 `%PDF-` 头、大小、`%%EOF`、SHA-256 校验，不代表读过全文。
- 本次没有用外部模型生成结论；笔记/备忘基于任务简报、已给要点及 Europe PMC / Crossref / arXiv API / NeurIPS 官方页面抓取的摘要与元数据。
- **核验更正**：Roxin & Fusi 2013 为 PLoS Comput Biol **9(7):e1003146**（任务简报写 9(2)）；Fusi et al. 2005 的“幂律保留”未在摘要中核实；Lahiri & Ganguli 2013 的“容量—寿命前沿”具体公式未在摘要中核实；Plenz et al. 2021 的临界性按领域有争议处理。
- 下载失败/重试记录：Davis & Zhong 2017 因 Europe PMC/Cell 403、PMC PDF proof-of-work 人机验证未取得 PDF（未绕过）；Clopath et al. 2008 与 RepE 经重试已取得。详见 [meta/README.md](meta/README.md)。

## 核验/重建

```powershell
python tools\fetch_metadata.py     # 抓取 EPMC/Crossref/arXiv/NeurIPS 元数据（可能受 503 影响；已有 raw/汇总）
python tools\download_pdfs.py      # 已存在有效 PDF 会复用；Davis 仍会失败并记录
python tools\build_notes.py        # 由 notes 脚本生成 25 篇 .md
python tools\build_manifest.py     # 重建 pdf_manifest / catalog
python tools\verify_round2.py      # 文件/PDF/笔记/链接/INDEX 自检
```

> `build_notes.py` 是本轮笔记的生成源；修改笔记内容时请改它再重建，避免手改被覆盖。未运行 `build_catalog.py`，未改动已有 notes/pdf/scripts/设计/实验/README。
