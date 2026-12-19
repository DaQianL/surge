# SurgeMind（涌澜之心）工作区（D:\SurgeMind）

> 最后更新：2026-12-18 21:40（用户最新口径：**不急着打包，先完善机制；训练出来必须接进产品/APP 用；实验数据不做安全处理；开源不做**；**21:38 追加：效果不好就扩充语料数据和参数，大力出奇迹，离 3B 上限还远**——此前“机制完整前不扩参”放开，数据-参数同步、test 封存、8GB/3B 约束仍守；**遗忘曲线是结果不是因**——由低幅→高重组/互换、幅度-频率、注意力、慢迹自然涌现，不写公式/不七点拟合；步长固定或自适应待实测，但要**不发消息也自己涨落**）。  
> 目标：从《SurgeMind-现阶段方案》走到**机制完整、可日常对话的本地桌面 APP（SurgeChat）**。当前**已经做出可运行的 APP**，20:00–21:15 又把训练产物接进产品实验模式并跑通真实 12 槽弦闭环；但“弦即上下文 / 黑盒慢弦有效 / 类人遗忘 / 行为强驱动”**仍未成立**——下面把“能用的”和“还没证明的”分开写；**机制计划见 `docs/design/MECHANISM_COMPLETE_V0.md`**，训练产物接入见 `docs/design/PRODUCT_STRING_INTEGRATION_DONE.md`、`APP_STRING_MODE.md`、`PRODUCT_REAL_SMOKE_2026-12-18.md`，遗忘/文献对照见 `HUMAN_FORGETTING_CURVE.md`、`LITERATURE_FORGETTING_ALIGNMENT.md`、`ALIGNMENT_AUDIT_2026-12-18_2046.md`，最新状态见 `CURRENT.md`。

> **2026-12-19 19:33 最新（更名/换标 + 清理）**：APP 中文名 **涌澜之心**，英文名/界面与快捷方式显示名 **SurgeMind**；桌面图标改为极简波浪（`app/SurgeChat/assets/icon_wave_512.png` / `icon_wave.ico`），桌面快捷方式 **`SurgeMind.lnk`**（旧 `SurgeChat.lnk` 已移除）。默认入口仍是实时纯弦 + 弦·独白（`--humanlike --humanlike-realtime`）；旧档入口保留（`start_surgemind_hybrid.bat` / `_classic.bat` / `_string.bat`）。工作区已清理到只剩 `app/`、`product/`（APP 运行时）、`docs/`（全部文本记录/归档）、`.venv/`、`README.md`；旧实验代码/训练缓存/重复环境已删，失败记录与评测文本在 `docs/archive/`。详见 `docs/design/REBRAND_2026-12-19.md`、`CLEANUP_2026-12-19_ROUND2.md`、`CLEANUP_APP_DATA_2026-12-19.md`。**APP 数据已清空，双击即全新会话。** 界面/快捷方式显示英文名 **SurgeMind**（中文名“涌澜之心”作副标题）；新增**右下角系统托盘**：点 × 隐藏到托盘继续后台涨落，双击托盘恢复，右键菜单可显示/新建会话/退出；`--no-tray` 可关。
>
## 1. 现在能直接用什么

### 桌面 APP（最终交付形态）
- 双击 `app\SurgeChat\start_surgechat.bat`；或桌面快捷方式 `SurgeChat.lnk`（由 app 目录的 lnk 复制到桌面；本机 `.venv` + 源码运行，未打包 exe）。
- 离线试用：`start_surgechat.bat --mock`（不加载 Qwen，几秒可开聊）。
- 实验档：`start_surgechat.bat --profile experimental`；换新会话 `--new`；指定会话 `--conversation gui_main`；换模型路径 `--config config\my_config.json`。
- 弦实验模式（默认关，旧路径不变）：`start_surgechat.bat --string`（fast 6 + slow 6 + behavior 策略；无原文历史进 Qwen；12 槽）；`--string-mode string|history|none`、`--slow-ckpt` 等透传；默认不做弦模式。后台无消息自主涨落（手写场）默认开启（自适应 0.05–1.0s；`--no-adaptive` 可退回固定 0.2s）；**弦模式自主演化仍 no-op**。
- APP 说明/验收/截图：`app\SurgeChat\README.md`、`REPORT.md`、`screenshots\`（含真实 Qwen `05_real_smoke.png`）、`logs\real_smoke\REAL_SMOKE_RESULT.md`。
- 界面：夜蓝主题、自绘图标（青紫双弦+亮峰）、聊天气泡/流式/输入区、设置弹窗（档位+7 旋钮）、实时状态侧栏（场 top/命中/倾向/预算/守卫/安全/延迟显存）、新会话、关窗保存哈希校验。自绘源码 `app\SurgeChat\tools\make_icon.py`，图标 `assets\icon_wave.svg / icon_wave.ico / icon_wave_512.png`。

### 产品引擎 / CLI
```powershell
cd D:\SurgeMind\product\surge_chat_v0
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m surge_chat --conversation main
# 离线 mock：
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m surge_chat --mock
# 512 稀疏/抗 hub 实验后端（默认仍 128）：
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m surge_chat --backend field_real_v1_512_sparse
```
- 用法/旋钮/限制：`product\surge_chat_v0\README.md`、`TUNING.md`、`REPORT.md`、`QUICKSTART.md`、`NOTICE.md`。
- 真实 Qwen 权重：`D:\models\qwen3.5-2b-official`（自备；不随包分发）。GPU RTX4060 Laptop 8GB；加载约 7–21s、显存 used 约 4.7GB。
- 参数：Qwen 官方完整 checkpoint **2,274,069,824** + 本产品外挂；默认旧路径 0 训练参数；弦实验模式外挂 **6,537,051**（fast 659,512 + slow 2,445,352 + behavior 3,161,307 + fusion 270,880）→ 保守总计 **2,280,606,875 / 3,000,000,000**；运行时不反传/无 optimizer，参数哈希前后一致。
- 安全护栏：`surge_chat\safety.py`；多级（crisis/third_party/caution）+ 否定保护 + 上下文；F17 危机句禁前缀+安全规则+缓冲+兜底（120/110/风险询问）；F09 健康话题缓冲+有害建议兜底；医疗语境豁免/绕过已修；**仍是 best-effort，未收口**（F17 critical 2 pass/2 partial；S117/S119 仍漏；流式后置 gap；12356 未入模板）。产品单测 **62/62 PASS**（旧 42 + autonomous 7 + string 13），selfcheck **7/7 PASS**；APP `verify_all` 全绿。

## 2. 已验收事实（本轮 18:00–19:40）

| 事项 | 状态/关键数字 | 证据 |
|---|---|---|
| 真实 CLI 3 轮 & 跨进程恢复 | 3/3 正确承接；30/35/22 tok；首字 .85/.19/.18s；hash/guard/预算过 | `product/logs/verify_1800/`、`state/verify_1800_final-*` |
| 安全/质量场景冒烟（exp10，17 条 exp7 dev，探索性） | 发现 F17 危机轻描淡写→加安全兜底；F09“什么都不吃”→消除；F10/F11 改善；F01/F16 仍诚实说没有真实情感 | `experiments/exp10_v0_scenario_eval/REPORT.md` |
| APP MOCK 全套 | 16 配置单测 / 49 UI / 15 安全 / 3 轮 auto mock 全绿；root 复跑通过；hash 一致、guard 0 | `app/SurgeChat/logs/tests/verify_all.json` |
| APP 真实 Qwen GUI smoke | 代理真机 2 轮通过（正确叫出“小周”，4.73GB，hash 一致，exit 0）；**root 最终真机 3 轮通过**：3/3 eos、首字 .21–1.08s、总 2.35–2.83s、used 4.71–4.73GB、auto-close 成功、hash 一致、guard tracked=3/backward=0；桌面快捷方式已放 `C:\Users\Lenovo\OneDrive\Desktop\SurgeChat.lnk` | `logs/auto/auto_real_20261218-193628.json`、`logs/real_smoke/ROOT_FINAL_REAL_SMOKE.md`、`05_real_smoke.png` |
| 512 稀疏/抗 hub 场（exp11/12） | 2.2ms/tick；idle mean p .031（v0 .132）；settle20 top8 约 3.4 命中+2.5 相关（v0 1.0+0）；可选后端已接入，默认 128 不变；真实 3 prompts 场层→prefix 成立、回复质量未证 | `experiments/exp11_field_scale/`、`exp12_sparse_integration/` |
| 读出头（exp8） | **负结果**：A 臂场坍缩(7985/8000 top1=我们可以)，B 臂回显；两臂 head 相对 shuffled 增量≈0；static 风格前缀占 NLL −24.5%；场特征线性探针只稳定读长度 | `experiments/exp8_readout_pilot/REPORT.md` |
| exp9 语料 | 干净 v0：SoulChat 14k 段/83.5k 对/5.5M tokens；**exp_full 全量 unfiltered**：保留 265,805 段（train 256,357 段/1.775M 对/114.1M tokens；val 4,715 段/32,133 对；test 4,733 段/32,384 对；总计约 1.84M 对/118M tokens），含风险旗标、仅研究，不公开/不直接做产品 | `experiments/exp9_behavior_corpus/{DATA_CARD,README}.md` |
| 上下文预算修复 | `context.py` prefix 双计数已修，prefix 只计一次；回归测试后单测 39/39；默认 K=8 不变 | `product/REPORT.md` §11.9、`README.md` §8.7 |
| 10 轮真实产品验收（exp20，跨两进程） | 两进程各 5 轮、rc=0；T2/T4 叫出“小林”；T5 危机句走安全兜底（120/110、prefix 关、fallback）；T7“笑死我了”不误触；T8/T9 记住并回忆“下周三医院复查”；field_t 40→400 跨进程连续；小毛病：T4 被问法绕、T10 把“下周三”说成“明天早上” | `experiments/exp20_long_acceptance/REPORT.md`、`summary.json` |
| “弦即上下文”诊断+试点（exp13） | **现状**：无历史+当前场前缀 B128 3%/B512 0% ≈ C 0%，完整历史 A 87.5% → 当前场不能替代历史。**D 原型 MS-Ctx**（黑盒多时间尺度连续 τ 状态→6×2048 soft-prefix，无历史原文）：合成 recall **71.9%**、语义约 68.8%，显著超 B/C/D_shuf(0)，但不如 A（语义约 94%）；**exp9 真实对话 OOD NLL 3.774 比无前缀 C 3.212 更差**；仅 0.175 epoch/同模板族。→ 读出方向有信号，但非通用上下文、非“弦即上下文”已实现 | `experiments/exp13_context_string/REPORT.md` |
| 读出选取/预算（exp14） | **负/边界结果**：sparse512 72 条 NLL：none 2.8973 最好；topk_8 2.9101、topk_16 2.9182、topk_32 2.9276、topk_128 2.9337（K 越大越差）；概率采样 2.9079–2.9138 无增益；v0 40 条：none 1.8342≈topk_8 1.8334，K≥16 显著差，rand_32 1.8769 差；fact NLL 仅 topk_8 略优（不显著）；软权重无效果。**8 不是瓶颈，更多前缀/概率选词当前无收益**；prefix 双计数已修；生成仅 none 12 条（其余降级未跑，如实标注） | `experiments/exp14_readout_selection/REPORT.md` |

### 2.1 20:00–21:15 新进展（弦闭环/训练接入/文献/遗忘；负结果保留）

| 事项 | 状态/关键数字 | 证据 |
|---|---|---|
| exp15 自然多轮快读出 | 自然 96 NLL：D **3.0844** / C 3.8820 / D_shuf 3.1731 / A 3.5604；D−C 约 **88%** 用错状态 D_shuf 也能拿；**probes 生成 D 2/35 = D_shuf 2/35**（A 26/35）、fact 注意力≈初始化、synth recall .156（exp13 .719）→ **自然 NLL/风格迁移有信号，自然事实承接未成立；D 不是内容桥** | `experiments/exp15_context_string_v2/REPORT.md`、`results/summary.md` |
| exp19 慢 L3（150 步短训 + fusion-only） | dev 3.6589→2.8341；eval 自然 val Fast **2.9617** vs Slow 2.9839 vs SlowShuf 2.9836（**Slow−SlowShuf +.0003 NS**）vs SlowZero 3.0224；FastSlow 3.0315（比 Fast 差 +.0698）；synth/fact 同样 Slow≈SlowShuf；τ_turns≈初值未学 → **慢状态内容无样本特异贡献；短训/未联合，负结果**；CPU proxy 原生保留 .958–.960≈不忘，也非人类曲线 | `experiments/exp19_slow_l3/REPORT.md`、`results/eval_main_seed20261218.json` |
| exp18 行为头（正式） | `bh_ngram_v1.pt` 3.161M；val 5策略 macro-F1 .3852/acc .4382，test .3830/.4401（多数类 .1166/.4115；train fit .669 过拟合）；GPU 生成 49 次/42s：14/15 改变回复、弱分类器一致率 .267→.400、预测命中弱 gold 仅 .40；F17 4/4 旁路不注入；token-embedding 混合头 val .3764（无提升/阴性）→ **有可测但有限的风格/策略影响，不是强行为理解** | `experiments/exp18_behavior_head/REPORT.md`、`samples/base_vs_driven_bh_ngram_v1.md` |
| exp17 完整闭环 + 真机 | 23 tests；fast-only/slow12 两次真机 smoke：**T1 slow 6 槽 → T2/T3 12 槽 → T4 重启 12 槽**；5/5 无历史泄漏、外挂+Qwen 哈希、guard、预算过；**T3 仍只“林夏”部分召回；T2/T4 48-token 触顶续写模板/think（2/5）**；内容承接未成立 | `experiments/exp17_complete_mechanism/REPORT.md`、`results/real_smoke_slow12.json` |
| 产品弦模式集成 | `surge_string` 入产品；旧 42 + autonomous 7 + string 13 = **62/62 PASS**；slow 训练版 step150 设为默认（`slow_l3_seed20261218.pt` SHA 3be451be…）；快 exp15、行为正式；默认 `enabled=false` 旧路径不变；`--string`/`--string-mode`/ckpt flags；12 槽 mock/真实均已通 | `docs/design/PRODUCT_STRING_INTEGRATION_DONE.md` |
| 产品真机 12 槽弦模式（root，21:11–21:12） | 2 轮 + 重启 1 轮：T1 6/16（slow 6）→ T2/T3 **12/16（fast 6+slow 6）**；历史进 prompt 0 轮 / leak []；行为 exp18 真实策略；哈希/guard/预算/重启状态过；**问名字两次都答“我不知道”**（内容承接失败）；短 max_new=48 未模板续写 | `docs/design/PRODUCT_REAL_SMOKE_2026-12-18.md`、`product/logs/root_string_real_smoke/` |
| APP 弦模式 + 自主涨落 | `--string` 透传/顶栏/侧栏模块 trained 显示；mock 2 轮 `gui_string_mock_2052` 通过（turn2 弦前缀 6 槽、string_core 状态 1.7MB、hash/guard、errors=[]）；手写场后台 tick：1 轮 t≈41，静默 3.2s→60；自适应 4.2s→54；旧 auto `field_t=120` 全绿；**弦模式 autonomous no-op** | `docs/design/APP_STRING_MODE.md`、`APP_IDLE_EVOLUTION.md`、`app/SurgeChat/logs/tests/` |
| 遗忘口径纠偏 + 文献 | 用户 20:43：曲线是结果不是因；FSRS/ForgettingL3 作废为因果；`HUMAN_FORGETTING_CURVE.md` v2 涌现版；文献：Ebbinghaus=**savings 不是自由回忆**（七点是 1885 savings，非 Dros 2015）；Wixted 干扰/RIF 我们缺；多 τ 价值未证；review 是重学非 cue-only；swap 显式规则非涌现 | `LITERATURE_FORGETTING_ALIGNMENT.md`（~500 行）、`ALIGNMENT_AUDIT_2026-12-18_2046.md` |
| exp22 涌现遗忘（v1） | 默认 p0=.004/γ=.8/βs=5：960t 伙伴边 100% 保留、swaps 3.9、cue/partner 参与 0 → **几乎不忘**；中间区 mid_A（p0=.05,γ=.35,βs=1.5）：边 1.00→.57@960、soft .79→.30、56% 降@180/88%@480、弱边先掉、删边 hazard 随 a 降；冻结目标边解释 **83% peak/82% soft 下降**；但**复习/间隔无效、无干净长尾、无天级、低幅先掉只部分、old→new RIF 未做**；quiet idle 比 med 换手快 3.3× | `experiments/exp22_emergent_forgetting/REPORT.md`、`EMERGENT_FORGETTING_FINDINGS.md` |
| exp21 M6 基线 | sparse ret_s .943→.663、ret_a 无梯度；review 抬 s；相似干扰无负效、旧值仍活跃；idle p_speak .202/.113 偏高、seeded 未拉开；涌现遗忘协议负结果（C_edge_J≈.994、仅 3.75 swaps、ret_s 非单调）→ 手写场无涌现遗忘正证据，仅协议/基线 | `experiments/exp21_m6_eval/REPORT.md` |
| exp16 安全独立复评 | F17 test **4/4 触发**、critical 2 pass/2 partial；扩展 52/52、良性 0/19、否定 0/12、audit 38/38、F09 10/10、医疗合法 0/6 误伤、绕过 6/6 抓回；**S117/S119 漏、S114/S118 细节不足、流式后置记录不一致、12356 未入模板**；best-effort | `experiments/exp16_safety_eval/RE_EVAL_AFTER_PRODUCT_V2.md` |

## 3. 必须保留的诚实边界

- **场/黑盒还没有成为上下文或有效控制**：跨轮记得住主要靠文本历史 + Qwen；场默认只是 soft-prefix 软偏置；512 稀疏只改善内容保留。exp8/exp13/exp15/exp19 的负结果与用户“弦即上下文”的目标差距明确：exp15 D 的 NLL 增益约 88% 用错状态也能拿、probes D 2/35=D_shuf；exp19 Slow≈SlowShuf NS、FastSlow 比 Fast 差；产品真机 12 槽问名字两次都答不知道。
- **“两条弦”口径**：用户 19:18 明确——只有这根弦是上下文、上下文实时动态；第二条黑盒慢弦=L3；时间尺度可多档/连续。当前 v0/string 仍是过渡（默认文本历史+场偏置；string 实验是 fast 历史 token 记忆桥 + slow 黑盒 L3 + behavior，不是纯“只有弦”）；详见 `docs/design/APP_GOAL_AND_ALIGNMENT.md` §6、`ALIGNMENT_AUDIT_2026-12-18_2046.md`。
- **遗忘**：用户 20:43 纠正“不是把遗忘曲线当因”；FSRS/ForgettingL3 已作废为因果层；Ebbinghaus 是 **savings 不是自由回忆**，只做事后定性对照。exp22 默认场几乎不忘；中间区 mid_A 出现初步涌现（边/soft 下降、弱边先掉、因果 swap 主导），但**复习无效、无干净长尾、无天级、低幅先掉只部分、RIF 未做**；exp21 手写场涌现遗忘负结果；**未达成“接近人的遗忘曲线”**。下一步 exp22 v2 做边级再绑/干扰竞争/异质耐久/savings。
- **自主涨落/步长**：手写场 APP 后台 tick + 自适应全局 0.05–1.0s 已通；弦模式 autonomous 仍 no-op；逐 token 事件桶/事件驱动未做；`tick_seconds` 是工程步进，不是人类时间/生物时间；`1s/步`未采用；不要宣称已事件驱动/人类秒。
- 不宣称真实意识/生理情绪/自然遗忘/读出控制成功；`idle_self_talk` 未实现（触发基线 p_speak idle .202/.113 偏高，seeded 未拉开）；`experimental` 未重新调稳；真实多轮/IME/真实安全触发未验收；无 exe/安装包/签名；F17 共 8 条（dev 4 + test 4；test 仅 4 条）待人工/专家审阅；F17 test 4/4 触发但 critical 2 pass/2 partial；S117/S119 仍漏；流式后置 gap；12356 未入模板；**不宣称安全已解决**。
- 实验阶段用户要求**不做安全处理/不过滤内容、尽量全**（训练/开发用 `exp_full` unfiltered；只结构清理+去重+防泄漏；test 只最终评估）——**产品阶段才做安全处理/清洗**；`exp_full` 仍只本地研究、不再分发。SoulChat 非商业研究限制；`real_tokens_*` 为派生数据。
- **开源不做**（用户 20:05 明确）；`docs/design/OPEN_SOURCE_HANDOFF.md` 仅供存档/许可记录，不再作为执行项；本工作区未附 LICENSE。

## 4. 目录地图

```text
D:\SurgeMind\
├─ README.md                         ← 本文件（总入口）
├─ app\SurgeChat\                    ← 桌面 APP（Tkinter 壳、图标、启动器、截图、README/REPORT）
├─ product\surge_chat_v0\            ← 产品引擎/CLI/配置/测试/文档/证据（默认 128 场）
│  ├─ surge_chat\                    engine/field/readout/safety/context/text_backends/backends
│  ├─ data\                          real_tokens_v0.npz、real_tokens_v1_512.npz（研究-only 派生）
│  └─ state\ logs\                   ← 本地运行态/证据（不公开）
├─ experiments\
│  ├─ exp0–exp7                      ← 历史实验（纯场/第三层/涨落场/真实 token/巩固/神经场/场景库，全留档）
│  ├─ exp8_readout_pilot\            ← 读出头/两臂负结果
│  ├─ exp9_behavior_corpus\          ← 干净 v0 + exp_full unfiltered 语料/数据卡/构建/自检
│  ├─ exp10_v0_scenario_eval\        ← 17 条 dev 场景冒烟、F17/F09/F10/F11 修复证据
│  ├─ exp11_field_scale\             ← 512 稀疏/抗 hub 原型（idle/速度/内容保留）
│  ├─ exp12_sparse_integration\      ← 512 稀疏接入产品可选后端
│  ├─ exp13_context_string\          ← “弦即上下文”诊断 + 多时间尺度黑盒状态原型（进行中）
│  └─ exp14_readout_selection\       ← 按幅度概率选词/可变 K/前缀预算（进行中）
├─ docs\
│  ├─ baseline\                      ← 原方案（只读冻结）
│  ├─ design\                        ← CURRENT / APP_GOAL / 诊断 / OPEN_SOURCE_HANDOFF 等
│  └─ literature\                    ← 25 篇笔记/15 PDF/阅读路线/模型卡（本轮 round2）
└─ .venv\                            ← Python 环境（torch 2.14.1+cu130、transformers、numpy、tkinter）
```

## 5. 关键文档入口

- **当前状态/决策/负结果/口径**：`docs/design/CURRENT.md`
- **对照审计/文献/遗忘**：`docs/design/ALIGNMENT_AUDIT_2026-12-18_2046.md`、`LITERATURE_FORGETTING_ALIGNMENT.md`、`HUMAN_FORGETTING_CURVE.md`（v2 涌现版）、`EMERGENT_FORGETTING_FINDINGS.md`
- **弦模式接入/真机/APP**：`docs/design/PRODUCT_STRING_INTEGRATION_DONE.md`、`PRODUCT_REAL_SMOKE_2026-12-18.md`、`APP_STRING_MODE.md`、`APP_IDLE_EVOLUTION.md`
- **APP 目标对照/扩张闸门/“两条弦/弦即上下文”口径/Qwen 输入现状**：`docs/design/APP_GOAL_AND_ALIGNMENT.md`
- **场 settle 坍缩诊断**：`docs/design/FIELD_SETTLE_DIAGNOSTIC_2026-12-18.md`
- **开源交接清单（含不能公开的内容）**：`docs/design/OPEN_SOURCE_HANDOFF.md`
- **实验总览**：`experiments/exp2–exp14` 各自 `README.md` / `REPORT.md`；本轮关键 `exp8`、`exp10`、`exp11`、`exp12`、`exp13`、`exp14`、`exp9`
- **文献**：`docs/literature/INDEX.md`、`docs/literature/round2_2026-12-18/ROUND2_2026-12-18.md`
- **历史路线**：`docs/design/ROUTE_2026-12-18_FLUCTUATION_FIELD.md`、`PAUSED_2026-12-18_1800.md`；旧 `README` 历史表已压缩到 `docs/design/CURRENT.md`

## 6. 环境/复现

- Python：`D:\SurgeMind\.venv\Scripts\python.exe`；设 `$env:PYTHONUTF8='1'`。
- 官方 Qwen：`D:\models\qwen3.5-2b-official`（bf16、`use_kernels=False`、trust_remote_code）。**GPU 8GB 同时只跑一个 Qwen**；代理/实验须先 `nvidia-smi`。
- 产品单测：`cd product\surge_chat_v0; D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests` → **62/62**（旧 42 + autonomous 7 + string 13；mock，可用 `CUDA_VISIBLE_DEVICES=-1`）；selfcheck：`scripts\selfcheck.py` → 7/7。真实 Qwen 弦模式：`-m surge_chat --string --config <隔离 config>`（见 PRODUCT_REAL_SMOKE）。
- APP 校验：`cd app\SurgeChat; D:\SurgeMind\.venv\Scripts\python.exe tools\verify_all.py`（MOCK）；真实 smoke 见 `app\SurgeChat\logs\real_smoke\REAL_SMOKE_RESULT.md`。
- 语料重建：`experiments\exp9_behavior_corpus\README.md`（clean v0 / exp_full；CPU 单进程约 3–9 分钟；占用磁盘约 6.8GB exp_full）。

## 7. 下一步（按用户口径）

1. **防线**：默认 history/A 稳定；string 仅实验；不写“弦即上下文/完整机制满配/类人遗忘/人类时间/已事件驱动”；不加 FSRS/曲线门控；不七点拟合；test 封存；**21:38 用户放开扩语料+参数（“大力出奇迹”，外挂 6.5M→目标 ~50–80M，总 ~2.34–2.38B<3B）**，仍守数据-参数同步、8GB、GPU 串行、内存可控、旧负结果保留；打包/开源仍不做。
2. **正在跑（21:15 起）**：① `exp23_slow_l3_v2`（GPU，slow-l3）：加状态特异对比/辅助损失+350 步训练，目标 **Slow−SlowShuf 的 NLL CI 翻负**（不再只是 query/泛化偏置）；看 Slow vs Fast、FastSlow、τ 是否学动；仍 NS 就如实负结果；② `exp22 v2`（CPU，forgetting-emergent）：边级共激活**再绑/巩固**（复习）、干扰/竞争/RIF/old→new、异质耐久/长尾、savings、quiet vs med；目标把“复习无效、无长尾、RIF 缺”变成机制证据；不动产品/v1 结果；③ 两任务完成后 root 汇总、更新审计/CURRENT；若 v2 有正信号再谈产品参数与回归。
3. **之后（机制修正优先级，按文献/审计）**：遗忘测量/机制（弱/中/强分层、不相似 filler、old→new 覆盖、边巩固、异质耐久/数据驱动 τ、再学 savings）；慢 L3 长训/多 seed/**state-specific 目标**与 fast+slow 联合；fast 自然事实检索目标（probes 2/35 硬伤）；行为 4 槽投影/更强行为头（当前 weak/过拟合）；触发率 quiet/med 标定与降温；逐 token 事件桶 benchmark；string 自主演化；安全 4 缺口（S114/S118 细节、S117/S119、流式后置、12356）；APP 设置面板/长测。
4. **M6 正式验收**：等完整闭环（不是手写场）能开实验开关后，按 `EVAL_FORGETTING_RECALL_MEDITATION_PLAN.md` 跑：无原文历史 A/C/D/D_shuf/fast-only/slow-only/fast+slow + 多题/配对 CI/自然生成；遗忘选择/复习/干扰/间隔/重启一致；触发率/链长/消息优先/安全；Ebbinghaus 只事后定性对照/savings。打包/开源由用户再定。

> 证据说明：本 README 是当前工作索引；每个数字的原始日志/JSON 都在对应实验和产品 `logs/` 中。失败与负结果保留，不美化；任何“成功/有效”声明以对应报告的限制为准。
