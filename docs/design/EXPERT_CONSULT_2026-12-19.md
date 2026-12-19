# 外部强模型会诊记录（2026-12-19）

用户 16:26：“我不是还接了其他模型吗，你搞不定了就去调 minimax M4 和 kimi 和千问这些去问问他们的头部强模型，问问有没有解决方法。”

## 实际调用
- **MiniMax M4（文本）**：当前路由器未配置文本通道；`mmr_status` 中 MiniMax 仅有 `minimax-h3`（外接生成位：生图/生视频/生音频），本窗口无法咨询 M4 文本模型。
- **Kimi K3.1 Pro**：第一次 maxTokens=6000 全被 reasoning 吃掉、无 content；提高 maxTokens=32000 后约 **283s**（completion 6830，含 reasoning），拿到最终建议。
- **Qwen3.8-Max**：约 **232s**（completion 9347，reasoning 8070），拿到最终建议。
- **GLM-5.3**：第一次 maxTokens=6000 被 reasoning 用尽、仅返回 “#”；提高 maxTokens=20000 后约 **145s**，拿到最终建议。
- 合计外部会诊约 10 分钟（主要是推理模型思考时间）；均为只读建议、未占本地 Qwen/GPU、未改代码。

## 三家共识（最重要）
1. **slow→语气**：不再端到端“学风格表示”；**押 explicit / 行为型硬指令作强基线/兜底 + `slow→低 α steering` 作为唯一值得保留的学习路线**（slow 只输出有界强度 α，例 0–0.5/0.6，叠加在 explicit/guard 上；按训练分位校准、clamp、禁止外推；real/zero/shuf 对照；剂量反应）。**FiLM v2 只给一次预注册机会，任一不过即永久停 FiLM**；软前缀、hard token 不再投入。explicit_warm 是暖度上界，但不作默认（自然度有代价）；行为型硬指令/轻模板可能更自然，需和 explicit 对比。Qwen 建议 slow 离散 3 档行为策略→轻模板/低 α steering；Kimi 建议按分位映射有界 α、情境门、死区；GLM 建议 slow→α 叠 explicit+guard、α∈[0,.6]，FiLM v2 预注册（warmth≥explicit−.1、内容 CI≥−.1、长度±10%、guard 补跑）。
2. **slow→fast**：**停当前 item 级/6 标量/短历史通路；“别再救”**（Kimi：当前状态/动作/目标/训练分布下停；GLM：headroom 审计是决定性负结果；Qwen：若救必须从“拼特征”改为“硬决策通道”，但先 oracle headroom）。依据：oracle 逐 item gate +.0024、最优常数 +.0119、oracle mod −.0497 → 控制器上界≈0；real<zero 在 4 类 probes 一致为负且 CI 不含 0、real≈shuf；F1d-slow 连 off 都崩=协议失配非 slow 之罪。**只有常数 trigger+1（+.0119）如过 C 可作为 fast 启发式，不能称 slow 机制**。若未来再试：必须在**新的错误切片**（长时程/情绪/驱力真与取数相关）先证 oracle headroom 与 h→残差/oracle 动作可预测，再试冻结 F1d+白化 h 的低秩 q/k 残差+per-slot gate；先 H 后训；否则不加头、不 direct。slow 可转攻换手/路由层，或降级为状态诊断/监控。
3. **采纳规则**：M/C/S 必要但不充分；加 **H（headroom，先验上界）** 与 **U（相对同预算 F1d/最优常数/explicit 的净效用）**；零假设是 explicit/关态，学习路线须“超 explicit”，不是“超 base”；real−zero CI 为负一票否决，C 不能抵消 S；δ=.02 仅作非劣界、不是收益；先 C 后 M；C 不过不上线；训练/评测同管线；预注册、guard、负结果归档；接线完整≠可采纳。
4. **评测**：16 题双 LLM judge 只能下大效应排序结论（explicit≫学习路线；FiLM 伤内容 −.81 大效应可成立）；不能下小效应（α.5 vs base 跨 judge 矛盾/CI 含 0）或“可用/像人”结论。要最低人评：分层 100–150 题（暖度/正式度/紧迫×内容域）×3 人盲评 side-by-side 对 base 与 explicit，Krippendorff α≥.6；预注册偏好≥60%、明显负面≤10%、事实 probes 不降；人评 PENDING 前一律标“方向性”；LLM judge 仅筛选，盲化人评通过后才解封 test 一次。
5. **文献/坑**：FiLM（Perez 2018）、HyperNetwork（Ha 2017）、Fast Weights（Ba 2016）；此处更像 condition ignoring，不宜直接套 VAE posterior collapse（Bowman 2016）；steering 参考 CAA（Rimsky 2024）/ActAdd（Turner 2023），注意 α 甜区/2B 可转向空间小；ABC（Mather & Sutherland 2011）、LC-NE（Aston-Jones & Cohen 2005）只作假设；人评 van der Lee 2019、Howcroft 2020。另：GLM 把 F1d score>1 当 F1 指标怀疑 bug——实际本项目 `F1d` 是**内容优先 score（越低越好）**，不是 F1 指标；需在报告写明避免误读；其“同管线基线/核对定义”的建议保留。

## 三方给出的 2–3 个 ≤30min 下一步实验（综合）
- **E1 tone 淘汰赛**：同 16 题、固定种子、配对 bootstrap：base / explicit_warm / 3 条行为型硬指令（如“先承接感受再回答、不夸张、不主动建议”）/ 固定 α.5 / slow-real α / slow-zero / slow-shuf；补 α.5 guard；看 warmth/emo/naturalness/content/长度/模板。若 low α 不改善 base 或 real 不优于 zero/shuf → 停 learned-tone；行为码本若胜 explicit 则保留 explicit 上界。
- **E2 FiLM v2 最后验收（一次预注册，不再迭代）**：现有 v2 + guard + c 分布 + warm/cold 反事实；不劣 base、内容/长度不退化、相对固定 α/行为指令有综合优势才留；否则永久停 FiLM。
- **E3 fast 常数收尾**：dev 配对复测 F1d vs trigger+1 常数（冻结 slow）；若常数增益跨切片复现且过 C → 作为 fast 启发式采纳并标注“非 slow”；不复制则放弃；资源优先补 hybrid 短板（alias/complete .343、refusal .114、剩 9 miss）并建长度/内容配对的 100 题 tone 评测。

## 与项目当前结果对照
- P4f（16:50）已按 M/C/S 判定：F1d-slow 不采纳（dev 1.0514 vs F1d .9532；C/S fail）；F1d+slow-on 冻结场 C 过但 S fail（real−zero 4 类均负、CI 不含 0）；headroom≈0；F1d 仍默认最优；机制接线完整、direct 未跑；**与三家会诊意见一致**。
- 当前 slow 在做 FiLM v2（预注册一次）与 slow→低 α steering（c_slow→α 0–.6、16 题双 judge、guard）；按会诊：优先 steering；FiLM v2 只做一次验收；不再追加 FiLM/soft prefix/hard token；不再为 slow→fast 加头（除非新错误切片有 headroom）。
