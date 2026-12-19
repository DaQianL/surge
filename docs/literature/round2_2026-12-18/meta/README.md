# round2 元数据与下载记录说明

- **最终 PDF 状态（权威）**：`pdf_manifest.json` 逐条记录 25 篇的 `pdf_status`、字节数、SHA-256、`%PDF-` 头与 `%%EOF` 标记；`round2_catalog.json/.csv` 是 25 篇的引文目录。
- **最终结果**：开放/免费 16 篇中 **15 篇已下载并通过校验**；**Davis & Zhong 2017 下载失败**（Europe PMC/Cell 官方入口 403；PMC 直接 PDF 入口返回 proof-of-work 人机验证页，未绕过），无本地 PDF、仅摘要笔记。付费/仅元数据 9 篇均未下载 PDF。
- **重试记录**：
  - Clopath et al. 2008：首次脚本下载时 PLOS 连接被重置、Europe PMC 返回 403；随后用 curl 直接重试 PLOS 官方 URL 成功（452,506 B，`%PDF-1.5`，有 `%%EOF`）。
  - RepE（Zou et al. 2023）：首次 requests 下载读超时；随后用 curl 延长超时重试成功（10,661,161 B，`%PDF-1.6`，有 `%%EOF`）。
  - `download_log.json` 是最终校验轮的记录（已有有效文件显示 `reused`）；首次失败细节见上与本文件，不改变最终状态。
- **元数据来源**：
  - `epmc_*.json`：Europe PMC REST（14 个 DOI 查询；Anderson & Schooler 1991、Amit & Fusi 1994 在 EPMC 无记录，为空）。
  - `crossref_*.json`：Crossref REST（所有 14 个 DOI 的卷期/页码/作者；Anderson 与 Amit 的摘要来自 Crossref）。
  - `arxiv_raw.xml`：arXiv API 批量返回（10 个 arXiv id）；`round2_metadata.json` 中 `arxiv` 为解析后的标题/作者/摘要/日期/备注。
  - `neurips_lahiri_ganguli_2013.*`：NeurIPS 官方 Abstract 页与 Metadata.json。
- **摘要级边界**：所有笔记只依据上述摘要/元数据与任务简报；PDF 只做文件级校验，**未精读全文**。`round2_metadata.json` 是核验用汇总；`notes_registry.json` 是笔记清单。
- **核验差异**：Roxin & Fusi 2013 按 DOI/PLOS 页面为 PLoS Comput Biol **9(7):e1003146**（任务简报写 9(2)）；Fusi et al. 2005“幂律保留”未在摘要中核实；Lahiri & Ganguli 2013“容量—寿命前沿”具体公式未在摘要中核实；Plenz et al. 2021 临界性按领域有争议处理。
- **临时探测文件**：`_probes/` 保存了下载探测/失败响应（如 Davis 的 403/人机验证页面、OpenAlex 查询），仅作审计，不是论文 PDF，不应引用。
- **未使用外部模型生成结论**；未运行 `build_catalog.py`；未改动现有库的 notes/pdf/scripts/设计/实验/README。
