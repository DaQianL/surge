# 训练产物接入产品/APP 计划（“训练出来要加进去用”）

> 用户 2026-12-18 20:02 批评：“你训练出来不加那留着好看吗？”  
> **原则：训练出一个模块，就必须有进产品/APP 的加载路径、显示和验收；不接的只能是因为已证伪/负结果，并明确写清，不能留成“只交报告”的孤儿模型。**  
> 目标：把 exp15（自然多轮快上下文读出）、exp19（黑盒慢 L3）、exp18（行为/本能头）、exp17（完整闭环）真正装进 `product/surge_chat_v0` 与 `app/SurgeChat`，先在实验模式跑，验证后再切默认；不急着打包/开源。

## 1. 现有训练产物盘点（哪些该接、哪些不接）

| 产物 | 参数量 | 现状 | 处置 |
|---|---:|---|---|
| exp8 `exp8_head_a/b.pt` | 566,336 | A 臂场坍缩/B 臂回显；head_true−head_shuffled ≈0、几乎常量；只作接口形状验证 | **不接为“场控制”**（硬塞只会更差）；保留作对照/接口验证；产品 `readout.head` 保持可选、默认不加载 |
| exp13 `msctx_d.pt`（合成 MS-Ctx） | 659,512 | 合成 32 条 recall .719/语义 .688；exp9 真实 OOD 更差；无 APP 接入 | **临时接进 string 实验模式**（作首个真实 ckpt/冒烟，界面/日志标注“合成只读、非生产”）；exp15 自然版出来后替换/并列可选 |
| exp15 自然多轮 MS-Ctx | 预计 ~0.5–3M | 正在训（exp_full unfiltered 自然多轮） | **主接**：作为 `string` 模式的 fast context readout；通过后优先用于 string 默认 |
| exp18 行为/本能黑盒头 | 预计 1–10M | 正在做 | **主接**：加载到 string 模式/APP，真正驱动风格/行为策略；界面显示倾向/策略（功能性，不称真实情绪） |
| exp19 慢黑盒 L3（多/连续 τ） | 预计 1–10M | 正在做 | **主接**：作为 StringCore 的慢状态，与快读出融合；无增量则降级/回退并如实标注 |
| exp17 完整闭环 | 骨架 | 正在做 | **直接作为产品集成参考/模块来源**，root 合并进 product/APP，不留在 exp 目录孤岛 |
| exp11/12 512 稀疏场 | 0 训练 | 已接为可选后端 | 保留；可作 string 模式的快场特征/对照，不是主上下文 |
| exp6 神经场 | 6,828 | 可选后端 | 保留可选；非当前主线 |

## 2. 产品接入形态（先实验，后默认）

### 2.1 产品核心（`product/surge_chat_v0`）
- 新增 `surge_chat/string_mode.py`（或 `string/` 包），实现 `StringContextEngine`（可复用 `ChatEngine` 的持久化/安全/日志/预算框架，或在 engine 内加 `context_mode` 分支）：
  - **状态**：`fast_state`（MS-Ctx 读出所需历史 token embedding 记忆 + 6 档 τ + EMA 摘要/注意力；逐轮更新，**不把历史原文送入 Qwen prompt**）；`slow_state`（exp19 多/连续 τ 黑盒慢状态；逐轮 forward update）；`behavior_state`（exp18 行为头输出/倾向，供驱动与显示）。
  - **输入/输出**：用户消息 → 更新两端状态 + 行为头 → 连续读出 8/16 个 soft-prefix 向量（快+慢+可选行为偏置）→ Qwen 生成（system 短提示 + 当前消息 + prefix；**无历史原文**）→ 用用户+助手文本/embedding 再更新状态 → 持久化（状态、历史存档、日志、会话）。
  - **持久化**：新文件 `state/<conv>/string_state.{json,npz}` + 现有 history/session；重启精确恢复（fast/slow/behavior/RNG/版本/ckpt 指纹）；不匹配明确报错。
  - **行为驱动**：exp18 策略/倾向 → (a) 短行为指令追加到 system（如“更多提问/先安抚再建议/更简短”等，映射固定可审计）+ (b) 可选 prefix 偏置；**不是只显示数字**；记录实际使用的策略和驱动方式。
  - **安全**：复用 `safety.py`；危机轮禁用所有 string prefix、走安全 addendum + 缓冲检查 + 固定兜底；确保“弦上下文”不绕过安全。
  - **预算/守卫**：统计 Qwen 完整 checkpoint 2,274,069,824 + `fast_ckpt_params + slow_params + behavior_params + adapter_params`；启动检查 <3B；运行 `NoGradRuntime`/参数哈希/无 optimizer；记录外部参数量到 `record/params` 与 UI。
  - **配置/开关**：`--context-mode history|string_experimental`（默认暂时 history 保持稳定；string 验证后切换/提供 experimental profile）；`--fast-ckpt/--slow-ckpt/--behavior-ckpt` 路径 + `string.*` 配置；旧路径/行为不破坏。
  - **提示**：string 模式 prompt = 短 system（身份/安全/边界/行为指令）+ 当前用户消息 + soft-prefix；**断言不含历史原文**；历史存档仅供显示/调试/回退，不回喂 Qwen。
- 日志/`state()`/预算/README 清楚标明当前模式、加载了哪些 ckpt/参数量、是否 trained/placeholder、prefix 来源与长度、安全状态。

### 2.2 APP（`app/SurgeChat`）
- 设置/档位增加“弦上下文（实验）”开关（或 profile）；显示外部模块列表（fast/slow/behavior）与参数量/加载状态、本轮行为策略、prefix 来源；默认仍走稳定 history 路径；实验模式允许切换、新会话、重启续聊、安全触发。
- 真实模式验收：用自然版 exp15 + exp19 + exp18 做多轮；若某模块无正信号，界面标“未验证/降级”，不假装生效。
- 保留诚实边界：弦即上下文尚未全面验证；功能情绪模拟非真实情绪；安全护栏 best-effort。

### 2.3 评测/准入
- 每个训练模块的 ckpt 必须同时交付：**参数量、加载/推理接口、自然 held-out 结果、负结果/限制、产品加载路径**。
- 合入顺序：exp17 骨架/mock 闭环 → 接入 exp13 D 做真实冒烟 → exp15 自然版替换 → exp19 慢 L3 增量对照（关/开、shuffle）→ exp18 行为驱动对照（关/开）→ 长测/安全/回归 → 才谈 string 模式默认/打包。
- 若 exp15 自然版仍不如 C（无上下文），则 string 模式不强推默认；但训练产物仍以可选实验模式接入并展示，且明确失败原因；不藏、不假装。

## 3. 接下来的执行顺序（root + agents）
1. 收 exp15/exp18/exp19/exp17；每个交付都要求 ckpt+接口（已发消息）。
2. root 写 `product/surge_chat_v0/surge_chat/string_mode.py` + config/cli/tests（先 mock 闭环，加载 exp13 ckpt 冒烟）；**不破坏默认 history**。
3. 接入 exp15/19/18 真实 ckpt；CLI 真实多轮 + 重启 + 安全；参数账/guard/日志/UI。
4. APP 设置+状态栏接入弦模式；真实多轮/安全/重启验收。
5. 更新 README/REPORT/TUNING/CURRENT/证据；等机制完整后再由用户定打包。
