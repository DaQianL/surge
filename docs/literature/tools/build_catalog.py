"""Build per-paper reading notes, papers index and machine-readable catalog.

Notes are explicitly labelled as abstract/metadata-level speed reads, not claims of full-text review.
"""
import csv
import json
import os
from datetime import datetime

HERE = os.path.dirname(os.path.abspath(__file__))
LIT = os.path.dirname(HERE)
META = json.load(open(os.path.join(LIT, "meta", "arxiv_verified.json"), encoding="utf-8"))

META_BY_ID = {p["id"]: p for p in META}
INFO = {
"1612.00796": dict(slug="EWC_catastrophic_forgetting", priority="B", theme="T4 在线学习与防遗忘", tags=["catastrophic forgetting", "EWC", "regularization", "continual learning"],
 one_line="顺序学多任务时，用 Fisher 重要性惩罚保护旧任务权重，是防灾难性遗忘的经典基线。",
 use="对应基线 §7.2（人格层低学习率/低秩慢更新）与 §8（沙化在线更新）。任何‘边聊边学’方案都应至少对比冻结、低学习率、EWC/参数隔离。",
 caution="EWC 是任务序列上的正则化，不等同于沙化的 Hebbian+预测误差规则，也不是低秩适配器；Surge 的慢学习宣称必须自己做遗忘实验，不能拿 EWC 结果代替。"),
"2603.22473": dict(slug="Component_Ablation_Hybrid_Language_Models", priority="A", theme="T1 底座与混合架构", tags=["hybrid", "Qwen3.5-0.8B", "Falcon-H1", "ablation", "softmax attention", "linear attention"],
 one_line="对 Qwen3.5-0.8B、Falcon-H1-0.5B 做组件消融：去掉注意力或去掉线性/状态空间支路都会明显变差。",
 use="直接支撑用户最新方向‘不用替代注意力，可以借助注意力’。Qwen3.5 小模型本身已是混合架构；给 Surge 做外挂/改造时应保留两条路径并分别测贡献，而不是把注意力当敌人。",
 caution="对象是 0.8B 与 0.5B，不含我们的 2B 无限制版；结果依赖似然/下游基准与层级，属预印本（2026-03）。不能把它的结论直接推导成‘某一种共振耦合一定有效’。"),
"2407.04620": dict(slug="TTT_Learning_to_Learn_at_Test_Time", priority="A", theme="T2 测试时学习与持久记忆", tags=["TTT", "test-time training", "expressive hidden state", "linear attention", "long context"],
 one_line="把 RNN 的隐状态本身做成一个在线自监督学习的小模型（TTT-Linear / TTT-MLP），推理时继续用梯度更新隐状态。",
 use="对应基线 §2（状态承载历史）与 §8（在线学习）。TTT 给的启发是：持久状态不必只靠手工微分方程，也可以是一个小型可学习模块。适合作为‘思考层用神经网络’的正式参照。",
 caution="TTT 更新的是序列层内部的隐状态，不是外挂一个独立意识；训练成本、显存和内存 I/O 有代价。TTT-Linear 1.75B 量级结果不能假设在 2B 本地开箱可得；TTT ≠ TTRL。"),
"2102.11174": dict(slug="Linear_Transformers_Fast_Weight_Programmers", priority="B", theme="T2 测试时学习与持久记忆", tags=["linear transformer", "fast weights", "outer product", "memory"],
 one_line="线性化自注意力与早期 fast weight programmer 形式等价，慢网络通过外积写入快权重。",
 use="把‘注意力’和‘快记忆/权重更新’联系起来：注意力不一定是静态窗口检索，也可以是可写记忆。支持在 Qwen 注意力/循环状态上做持久化改造。",
 caution="形式等价主要在简化线性注意力情形；不能直接宣称 softmax 注意力就是完整的人脑工作记忆，也不证明 Surge 的涨落场。"),
"2203.08913": dict(slug="Memorizing_Transformers", priority="B", theme="T2 测试时学习与持久记忆", tags=["kNN memory", "external memory", "retrieval", "test-time memorization"],
 one_line="在推理时把历史 token 的 key/value 存入外部 kNN 数据存储，模型可‘读’新数据而无需微调权重。",
 use="是‘把长期记忆放模型外’最直接的工程参照之一；若最终 App 要记住长历史，外部向量库/记忆检索是务实基线。可用它对比 Surge 的固定场/慢变量是否提供额外价值。",
 caution="存储与检索随数据增长，涉及隐私与索引延迟；这里的‘记忆’是可检索记录，不是内化的稳定人格或持续思考。"),
"2405.21060": dict(slug="Transformers_are_SSMs_Mamba2", priority="B", theme="T1 底座与混合架构", tags=["SSM", "state space duality", "Mamba2", "attention"],
 one_line="建立结构化状态空间模型与注意力之间的算法对偶（SSD），并据此得到更快的 Mamba-2。",
 use="说明序列混合不必二选一：线性状态模型和注意力可在统一框架理解并组合。为混合注意力+递归状态提供理论背景。",
 caution="不是 Surge 的柱形场或共振耦合；不能把 SSM 的固定隐状态容量等同于人类长期记忆。"),
"2408.00109": dict(slug="Back_to_the_Continuous_Attractor", priority="A-caution", theme="T3 连续吸引子、同步与振荡", tags=["continuous attractor", "structural instability", "persistent manifold", "working memory", "critical"],
 one_line="连续吸引子对动力学法则的无穷小改变高度脆弱；作者用持续流形/快慢分解说明近似结构仍可功能稳健。",
 use="这是对基线 §4.2‘连续吸引子 bump 任意角度同等稳定、位置承载信息’的直接理论警示。若要实现环吸引子工作记忆，应把鲁棒性、扰动后漂移、慢流形作为首要指标，而非假设理想环稳定存在。",
 caution="是理论/建模论文，不等于说任何离散训练 RNN 都不能实现可靠工作记忆；它提示的是‘理想连续结构脆弱，近似流形可能够用’，需要实测。"),
"1511.07139": dict(slug="Kuramoto_Model_in_Complex_Networks", priority="B", theme="T3 连续吸引子、同步与振荡", tags=["Kuramoto", "synchronization", "order parameter", "networks"]),
"2008.02217": dict(slug="Hopfield_Networks_Are_All_You_Need", priority="B", theme="T3 连续吸引子、同步与振荡", tags=["modern Hopfield", "associative memory", "attention", "exponential capacity"],
 one_line="现代连续 Hopfield 网络可指数级存模式、一次更新取回，并证明其更新规则等价于 Transformer 注意力。",
 use="是基线附录‘注意力是 Hopfield 检索特例’的来源。为‘借用注意力做记忆检索，在其上增加持久状态/共振’提供正统理论桥梁。",
 caution="等价关系说明检索形式，不说明注意力会产生意识或持续思考；Surge 若要加长期状态，仍需证明超出纯注意力基线的独立价值。"),
"2501.00663": dict(slug="Titans_Learning_to_Memorize_at_Test_Time", priority="A", theme="T2 测试时学习与持久记忆", tags=["Titans", "test-time memory", "attention long-term memory", "needle-in-haystack"],
 one_line="提出可在测试时学习记忆历史上下文的神经长期记忆模块，并与注意力分工：注意力近似短期精确依赖，神经记忆作长期持久记忆。",
 use="这是与 Surge ‘固定大小持久思考状态 + 注意力外挂’最接近的主流对照之一。可直接借鉴它的分工、遗忘/更新机制、大上下文 needle 实验和大模型评测；后续做混合原型应优先对标 Titans/TTT，而非只对比朴素软注意力。",
 caution="它是需训练的神经记忆模块，不是手工 Ring 场；摘要声称 >2M 上下文 needle 优于基线，但属于原论文实验设置。不能把论文成绩当作我们本地 2B 无限制版已具备的能力，也不能当成意识证据。"),
"2207.06881": dict(slug="Recurrent_Memory_Transformer", priority="B", theme="T1 底座与混合架构", tags=["memory tokens", "segment recurrence", "transformer", "long context"],
 one_line="给 Transformer 加可跨段传递的记忆 token（memory embeddings），把前段隐藏表示递归带给后段以处理长序列。",
 use="如果遵守用户最新方向‘不替代注意力、可借助注意力’，这是最易落地的架构模板之一：在 Qwen 现有注意力层/输入输出加轻量记忆模块，先验证跨轮状态是否真的提高一致性/个性化。可作为外挂思考层的低风险工程起点（仍需训练/微调或适配器）。",
 caution="记忆 token 仍是离散表示、容量与任务相关；和 Surge 连续涨落场不同。直接改 Qwen 需训练资源或可训练适配器，别把未经训练的拼接当有效记忆。"),
"2412.06464": dict(slug="Gated_Delta_Networks", priority="A", theme="T1 底座与混合架构", tags=["Gated DeltaNet", "delta rule", "Mamba2", "linear attention", "hybrid", "Qwen3.5"],
 one_line="把门控遗忘（Mamba2式）与 delta rule 的选择性键值替换结合，得到更好的线性注意力/递归层；与全注意力混合可提升检索。",
 use="这就是 Qwen3.5-2B 底座每 3 个线性层夹 1 个全注意力的核心组件。理解本底座已有‘可擦写状态记忆’很重要：Surge 外挂若只是再加一个固定状态，必须证明相对底座自带 GDN 状态与注意力的增量价值。",
 caution="GDN 仍是训练出来的层内序列机制；不等同于 Surge 的持续思考、情感或人格慢变量。论文主要评测其线性注意力层/混合架构，不是意识模型。"),
"2504.16084": dict(slug="TTRL_Test_Time_Reinforcement_Learning", priority="C-disambiguation", theme="T2 测试时学习与持久记忆", tags=["TTRL", "test-time RL", "majority vote", "reasoning", "self-training"],
 one_line="TTRL 是在无标签测试题上用多数投票估计奖励做强化学习的推理自提升方法，不是长期记忆模块。",
 use="仅用于消歧：基线附录把它列在测试时学习背景里；不要把 TTRL 与 TTT/Titans 混为一谈。若以后做 Surge 输出自我修正，它可作为‘测试时策略优化’的另一条线参考。",
 caution="多数投票可能自我强化错误（与基线 §8 模型坍缩、§11 外部锚的担忧相关）；不是我们要的体内状态；现阶段优先级 C，不建议先复现。"),
"2611.06932": dict(slug="Oscillatory_Phase_Coding_Adaptive_RNNs", priority="A-related", theme="T3 连续吸引子、同步与振荡", tags=["oscillatory phase coding", "working memory", "adaptive RNN", "time ring", "sequence order", "2026 preprint"],
 one_line="带适应机制的自适应 RNN 在可变延迟序列工作记忆训练后，自发出现振荡相位编码：振幅编码内容身份、相位编码序列顺序；需要适应、可变延迟、灵活读出三要素。",
 use="是 Surge ‘相位/节律/共振承载工作记忆’最新的类脑计算旁证。它支持把研究方向从静态 ring-bump 转向‘自适应内容单元 + 可学习时间环 + 灵活读出’，且提示任务设计必须包含可变延迟/序列顺序，否则相位编码不会自发出现。",
 caution="很新的预印本（2026-09-28，37页，未见期刊/同行评审元数据），需精读复核；RNN 不是 Surge；其三个必要成分我们的实验 0 都没有（无适应、固定 T、无灵活读出）。不能拿它证明本项目的 112 维玩具场已能工作。"),
}
# fix two entries defined succinctly above
INFO["1511.07139"].update(dict(
 one_line="181 页综述：系统梳理 Kuramoto 耦合相位振子模型、同步序参量 r 与复杂网络拓扑对同步的影响。",
 use="对应基线 §4.4 用序参量 r(t)=|平均 e^{iθ}| 衡量相位锁定，以及 §4.3 耦合拓扑。做共振动力学实现时应引用其标准定义与网络拓扑结论。",
 caution="r→1 是相位相干性指标，不等于‘想清楚了/答案正确/有语义’。把 r 当思维收敛判据是 Surge 的待验证假设，不能由 Kuramoto 理论直接保证。"))

TITLES = {
 "T1 底座与混合架构": "T1 底座与混合架构：注意力不是敌人，GDN/记忆模块可组合",
 "T2 测试时学习与持久记忆": "T2 测试时学习与持久记忆：Titans/TTT/快权重/外部记忆",
 "T3 连续吸引子、同步与振荡": "T3 连续吸引子、同步与振荡：相位、序参量、结构脆弱性",
 "T4 在线学习与防遗忘": "T4 在线学习与防遗忘",
}

# attach catalog fields
pdf_manifest_path = os.path.join(LIT, "meta", "pdf_manifest.json")
PDF = {}
if os.path.exists(pdf_manifest_path):
    for x in json.load(open(pdf_manifest_path, encoding="utf-8")).get("files", []):
        PDF[x["id"]] = x
papers = []
os.makedirs(os.path.join(LIT, "notes"), exist_ok=True)
for pid, info in INFO.items():
    p = META_BY_ID[pid]
    pdf = PDF.get(pid, {})
    rec = dict(p, **info,
               note=f"notes/{pid}_{info['slug']}.md",
               pdf_file=pdf.get("file") if pdf.get("status") in ("downloaded", "already_present") else None,
               pdf_status=pdf.get("status", "not_recorded_yet"), pdf_bytes=pdf.get("bytes"), pdf_sha256=pdf.get("sha256"))
    papers.append(rec)
    lines = [f"# [{pid}] {p['title']}", "",
             f"- **主题**：{info['theme']}",
             f"- **优先级**：{info['priority']}",
             f"- **标签**：{', '.join(info['tags'])}",
             f"- **作者**：{', '.join(p['authors'])}",
             f"- **首次提交**：{p['published'][:10]}；arXiv 最新版本：{p['version']}；{p['primary_category']}",
             f"- **备注**：{p.get('comment') or '无'}；journal_ref：{p.get('journal_ref') or '无'}",
             f"- **arXiv**：{p['abs_url']}；DOI：{p.get('doi') or '见 arXiv DOI'}",
             f"- **本地 PDF**：{'`' + rec['pdf_file'] + '`' if rec['pdf_file'] else '尚未归档/以元数据为准'}",
             "- **笔记级别**：摘要与元数据级速读（已由 arXiv API 核验标题/作者/日期/摘要）；全文精读与复现待办。", "",
             "## 一句话", "", info["one_line"], "",
             "## 原摘要（arXiv 元数据，英文原文）", "", "> " + p["abstract"], "",
             "## 对 SurgeMind 怎么用", "", info["use"], "",
             "## 边界与风险（别误用）", "", info["caution"], "",
             "## 与基线的对应", "", f"- 详见 `docs/literature/INDEX.md` 的主题索引；基线原文 `docs/baseline/SurgeMind-现阶段方案.md`（只读）。", ""]
    with open(os.path.join(LIT, rec["note"]), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))

# official web sources (not arXiv)
web_records = [
 {"id": "Qwen-Qwen3.5-2B-model-card", "kind": "official model card (mirror copy)", "title": "Qwen/Qwen3.5-2B official model card", "url": "https://huggingface.co/Qwen/Qwen3.5-2B", "local": "web/qwen35_official_model_card.md",
  "priority": "A-primary-source", "theme": "T1 底座与混合架构",
  "one_line": "官方底座配置：Hidden 2048、24 层、6×(3×(Gated DeltaNet→FFN)→1×(Gated Attention→FFN))、原生上下文262144、视觉语言统一。",
  "use": "锁定底座规格和架构定位；计划中的‘嘴’与思考层接口以它为准。与我们的 GGUF metadata 实读交叉核对一致。",
  "caution": "这是官方 Qwen3.5-2B 的说明；我们本地权重是第三方 Uncensored-HauhauCS-Aggressive 修改版的 Q6_K，数值能力不能冒充官方原版成绩。官方卡本身是多模态模型说明，不是 Surge 方案背书。"},
 {"id": "Qwen3.5-blog-zh", "kind": "official blog archive (HTML)", "title": "Qwen3.5：迈向原生多模态智能体（官方博客抓取存档）", "url": "https://qwen.ai/blog?id=qwen3.5", "local": "web/qwen35_blog_zh.html",
  "priority": "B-context", "theme": "T1 底座与混合架构", "one_line": "官方发布博客，说明 Gated DeltaNet + Gated Attention 混合、原生多模态与效率取向。",
  "use": "用于理解底座为何采用线性注意力+全注意力混合；不是训练 Surge 思考层的依据。", "caution": "网页可能含脚本/动态渲染，归档HTML仅作为来源快照；以模型卡和实际 GGUF 元数据为准。"},
]
json.dump({"papers": papers, "web_sources": web_records}, open(os.path.join(LIT, "meta", "papers.json"), "w", encoding="utf-8"), ensure_ascii=False, indent=2)
with open(os.path.join(LIT, "meta", "papers.csv"), "w", encoding="utf-8-sig", newline="") as f:
    cols = ["id", "priority", "theme", "published", "title", "authors", "url", "pdf_file", "pdf_status", "note", "one_line"]
    w = csv.writer(f)
    w.writerow(["id", "priority", "theme", "published", "title", "authors", "arxiv_url", "pdf_file", "pdf_status", "note", "one_line"])
    for r in sorted(papers, key=lambda x: (x["theme"], x["priority"], x["published"])):
        w.writerow([r["id"], r["priority"], r["theme"], r["published"][:10], r["title"], "; ".join(r["authors"]), r["abs_url"], r["pdf_file"] or "", r["pdf_status"], r["note"], r["one_line"]])

L = []
L.append("# SurgeMind 文献库索引（可检索）\n")
L.append("> 建立日期：2026-12-17。基线是 `docs/baseline/SurgeMind-现阶段方案.md`（只读，SHA-256 `3929c492…48cd3`）；本库只服务于对照、检验和工程选型，不替代基线，也不把论文结论当成已实现。\n")
L.append("## 怎么查\n")
L.append("- 想找某主题 → 看下面按 T1–T4 的主题清单；机器可读全表：`meta/papers.json`、`meta/papers.csv`。")
L.append("- 想读原文 → `pdf/<id>_<slug>.pdf`；PDF 完整性（字节数、SHA-256）见 `meta/pdf_manifest.json`。")
L.append("- 想快速知道‘跟我什么关系’ → `notes/<id>_<slug>.md` 开头有优先级/标签，后面是中文一句话、原摘要、对Surge的用法和不能误用的边界。")
L.append("- 想核对来源 → `meta/arxiv_verified.json` 是 arXiv API 返回的核验元数据；`meta/_arxiv_raw_query.xml` 是原始返回。网页来源在 `web/`。")
L.append("- 新增论文：把 arXiv id 加进 `tools/fetch_pdfs.py` 与 `meta/arxiv_verified.json`，再运行 `python tools/fetch_pdfs.py` 与 `python tools/build_catalog.py`。\n")
L.append("## 优先级说明（相对本项目，不是论文质量排名）\n")
L.append("- **A / A-related / A-caution**：直接影响下一步架构选择或能纠偏，优先读。")
L.append("- **B**：重要背景/对比基线/经典工具，第二阶段读。")
L.append("- **C-disambiguation**：概念易混，先知道它不是什么。")
L.append("- **A-primary-source**：官方一手规格。\n")
for theme, heading in TITLES.items():
    L.append(f"## {heading}\n")
    ps = [r for r in papers if r["theme"] == theme]
    ps.sort(key=lambda r: (r["priority"], r["published"]))
    if theme == "T1 底座与混合架构":
        for w in web_records:
            L.append(f"- **[{w['priority']}] {w['id']}** · {w['title']} — {w['one_line']}  ")
            L.append(f"  本地：`{w['local']}`；来源：{w['url']}")
        L.append("")
    for r in ps:
        pdf = f"[PDF](pdf/{os.path.basename(r['pdf_file'])})" if r["pdf_file"] else "PDF未归档"
        L.append(f"- **[{r['priority']}] {r['id']}** · {r['title']}（{r['published'][:4]}）— {r['one_line']}  ")
        L.append(f"  标签：{', '.join(r['tags'])}；[速读笔记]({r['note']}) · [arXiv]({r['abs_url']}) · {pdf}")
    L.append("")
L.append("## 与本项目当前阶段的对照结论（读前提示）\n")
L.append("- 纯共振/折叠场 vs 注意力基线的正式实验 0 已跑完（数据在 `experiments/exp0_field_lm`）。该实验**只检验简化纯非注意力骨架**，不是整个 Surge 的判决，更不意味着要抛弃注意力。")
L.append("- 用户后续明确方向：**注意力可以保留/借用/改造；可上神经网络模块；语料可扩充**。因此下一阶段优先参考 T1（混合架构/GDN/RMT）与 T2（Titans/TTT 长期记忆）的路线，把 Surge 的持续状态/慢变量作为增量模块叠在强注意力底座或其上，而不是重复发明一个纯 RNN 去打败 Transformer。")
L.append("- T3 提供两条重要约束：①理想连续吸引子结构脆弱（Back to the Continuous Attractor）；②相位/振荡工作记忆需要适应机制与合适任务（2026 OPC 预印本），不是随手画个环就跑出来。")
L.append("- 本库笔记目前是摘要级；任何要写进论文/汇报的精确结论，必须精读原文并核对实验设置。\n")
L.append("## 经典文献（无arXiv/付费，仅登记元数据，见 `classic_references.md`）\n")
L.append("基线附录引用的 Amari 1977、Wilson–Cowan 1972、Kuramoto 1984、Gardiner 1985、Kubo 1957、Gammaitoni 1998 等放在 `classic_references.md`；未下载受版权保护的 PDF，只记录出处和用法。\n")
open(os.path.join(LIT, "INDEX.md"), "w", encoding="utf-8").write("\n".join(L))
print("wrote", len(papers), "arxiv notes; pdf statuses:", {s: sum(1 for x in papers if x["pdf_status"] == s) for s in set(x["pdf_status"] for x in papers)})
