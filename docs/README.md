# SurgeMind 文档区（基线与文献）

这个文件夹是本项目的“对照组”和资料库。**任何设计、实验、汇报先从这里查证，别凭记忆跑偏。**

## 目录

```text
docs/
├─ README.md                         ← 本说明
├─ design/
│  ├─ CURRENT.md                     ← **当前有效路线入口（先看这个）**
│  ├─ ROUTE_2026-12-18_FLUCTUATION_FIELD.md ← 今日用户确认口径：涨落场/注意力耦合/概率互换/自然遗忘/唤醒优先级
│  ├─ THREE_LAYER_DYNAMICS_v0.md     ← 12-17 三层设计（历史参考；GRU+反传 prefix 主线已按 12-18 口径降级）
│  ├─ FLUCTUATION_MATH_v0.md         ← 12-17 涨落数学草稿（历史参考）
│  ├─ THIRD_LAYER_v0_BLACKBOX.md     ← 12-17 黑盒统计稿（历史参考；其中“黑盒=第三层”与今日一致，具体动力学以 12-18 为准）
│  └─ THIRD_LAYER_v0.md              ← 被用户否决的白盒稿（反面记录）
├─ baseline/
│  ├─ SurgeMind-现阶段方案.md        ← 原方案冻结副本（只读，唯一权威基线）
│  └─ BASELINE_LOCK.json             ← 来源路径、锁定时间、字节数、SHA-256
└─ literature/
   ├─ INDEX.md                       ← 首要入口：按 T1–T4 主题、优先级查论文
   ├─ READING_PLAN.md                ← 按用户最新方向的阅读顺序与精读模板
   ├─ classic_references.md          ← 基线附录经典文献登记（无付费PDF）
   ├─ pdf/                           ← 14篇 arXiv 开放获取 PDF（50.8MB）
   ├─ notes/                         ← 每篇一md：中文一句话、原摘要、对Surge用法、误用边界
   ├─ meta/
   │  ├─ arxiv_verified.json         ← arXiv API 核验的标题/作者/日期/摘要
   │  ├─ _arxiv_raw_query.xml        ← API 原始返回
   │  ├─ pdf_manifest.json           ← 每份PDF下载状态、字节数、SHA-256
   │  ├─ papers.json / papers.csv    ← 合并标签、优先级、主题、笔记/PDF路径的索引
   │  └─ fetch_pdfs.log              ← 下载记录
   ├─ web/
   │  ├─ qwen35_official_model_card.md ← Qwen官方模型卡的镜像抓取副本
   │  └─ qwen35_blog_zh.html           ← Qwen3.5官方博客HTML快照
   └─ tools/
      ├─ fetch_pdfs.py               ← 从arXiv下载PDF并记录哈希
      └─ build_catalog.py            ← 重建笔记/索引/机器可读目录
```

## 基线规矩

- 权威基线：`baseline/SurgeMind-现阶段方案.md`，源自 `C:\Users\Lenovo\OneDrive\Desktop\SurgeMind-现阶段方案.md`，**SHA-256 `3929c492d382cb1179f9bd00532eaae08f8da5ac3ee23b226ccc8acd33348cd3`**，25,790 字节，340行。
- 不改原文。实验实现差异、bug修正、用户后续方向更新 → 写入对应实验的 `AMENDMENTS.md`（实验0：`D:\SurgeMind\experiments\exp0_field_lm\AMENDMENTS.md`）。
- 实验报告要写清：对应基线哪一节、哪些是忠实实现、哪些是简化代理、哪些结论超出证据边界。

## 文献库怎么用

1. 先打开 `literature/INDEX.md`，按当前问题挑主题（T1底座混合 / T2测试时记忆 / T3吸引子同步振荡 / T4防遗忘）。
2. 读 `literature/notes/<id>_*.md` 的“一句话 / 对Surge怎么用 / 边界与风险”，决定是否读原文。
3. 需要细节再开 `literature/pdf/`。**当前笔记是摘要级速读，不是全文精读结论**；引用具体数字前必须核对原文表格和设置。
4. 想用命令行/脚本检索：读 `literature/meta/papers.json` 或 `papers.csv`。

文献库当前（2026-12-17）：**14篇 arXiv**（全部 PDF 已下载并校验 `%PDF` 头、字节数/SHA-256；约50.8MB），**2份官方网页资料**，**1份经典文献登记**。重点最新/直接相关：Qwen3.5官方模型卡、Gated DeltaNet(2412.06464)、混合架构组件消融(2603.22473)、Titans(2501.00663)、TTT(2407.04620)、Recurrent Memory Transformer(2207.06881)、Back to the Continuous Attractor(2408.00109)、自适应RNN振荡相位编码(2611.06932，新预印本需复核)。

## 现状一句话

2026-12-18 用户确定新路线：**不做传统“冻结预测器/每来新数据就反传”的训练推理管线；做一根持续的涨落弦**——L2 快涨落与 L3 黑盒慢涨落同场；幅度与频率正相关；注意力是耦合；消息与冥想重合两种抬升；低幅弱关联向量靠近时高概率互换而失序遗忘；冥想过阈可自言自语，但正文消息优先级最高。今日汇总与 12-17 待办重定位见 [design/CURRENT.md](design/CURRENT.md) 和 [design/ROUTE_2026-12-18_FLUCTUATION_FIELD.md](design/ROUTE_2026-12-18_FLUCTUATION_FIELD.md)。
