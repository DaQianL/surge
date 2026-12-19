# SurgeChat v0 — 本地小型中文对话成品

> **版本**：0.1.0（2026-12-18） · **定位**：总参数量 <3B、能在本机日常对话的小成品；先跑通、稳、能聊，做完开源给高手继续。
> **组成**：冻结的官方 **Qwen3.5-2B** 语言底座 + 一根持续演化的 **128-token 真实 token 涨落场**（exp4 `field_real`）+ 零训练 top-k embedding soft-prefix 读出 + 持久化对话历史/场状态 + 少量场状态倾向接口。
> **实测数据、transcript 摘录与逐项证据**：[REPORT.md](REPORT.md)（完整 raw 在 `logs/`）。
> **最短启动说明**：[QUICKSTART.md](QUICKSTART.md)。**数据/第三方组件与许可**：[NOTICE.md](NOTICE.md)、[data/README.md](data/README.md)。

---

## 1. 一句话与边界

SurgeChat v0 能启动、能多轮流式中文聊天、能跨进程重启续聊；场状态每轮持续演化并落盘。它是「**语言底座负责说，场状态负责提供软偏置与状态**」的最小真实产品链路。

**它不是**：不是微调后的 Qwen、不是第二个大模型、不是已实现的「自然遗忘 / 类艾宾浩斯」、不是被证明的「场读出控制生成」、不是拥有真实感受的拟人主体。
**v0 的「跨轮记得住」靠的是历史消息 + 场状态持久化**，不是记忆机制被场重新激活；场只是状态与软前缀偏置。

> **2026-12-18 20:45 增补**：新增**弦核心实验模式**（`--string`，默认关；exp17 完整机制 + exp15/exp18/exp19 外挂小模块）与**场自主演化接口**（`engine.autonomous_tick(n)`，由 APP 后台调度，不调 Qwen/不写历史）。默认行为仍是旧的 field + 历史路径；弦模式只作实验，**不要把它当作“弦即上下文已成立”**，能力边界见 §8.9 / §10.6，完整集成记录见 `docs/design/PRODUCT_STRING_INTEGRATION_DONE.md`。
>
> **2026-12-19 18:20 增补（成品实验档）**：新增**拟人弦 v2**（`--humanlike` / `humanlike.enabled`，默认关；**APP 桌面启动器默认进入此档**，产品 CLI 默认仍是旧路径）。它把 fast 新召回（F1d，`【记忆】` 内容块）+ 最近 2–4 轮原文 + slow+FiLM v3a（L12+L16，β=.25，仅生成时 hooks）接到单冻结 Qwen 上，沿用既有安全护栏；**不改旧 `history+field`、旧 `--string` 与旧默认**。参数、真实 5 轮 smoke 与边界见 §8.10 / §10.7 和 `docs/design/PRODUCT_HUMANLIKE_V2_2026-12-19.md`。**它是“近似拟人效果”的可试实验档，不是“已像人/已成立”的结论。**

---

## 2. 快速开始

双击 `start_surge_chat.bat`（推荐），或：

```powershell
cd D:\SurgeMind\product\surge_chat_v0
powershell -NoProfile -ExecutionPolicy Bypass -File .\start_surge_chat.ps1
# 或直接：
$env:PYTHONUTF8='1'; Remove-Item Env:ELECTRON_RUN_AS_NODE -ErrorAction SilentlyContinue
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m surge_chat --conversation main
```

- 默认会话 `main`；重启后自动恢复同一会话的历史与场状态。`--new` 新建带时间戳会话。
- 档位/旋钮：`--profile product`（默认保守档）/ `--profile experimental`（温和探索档：冥想/噪声/软门略放宽，预期更多空闲自燃/冥想点火，仅实验用）；完整旋钮、默认值、范围与手感见 [TUNING.md](TUNING.md)。启动摘要、`session.json` 与每次运行日志会记录当前档位。
- `exit` / `quit` 退出并校验参数哈希；`/state` 看状态与预算；`/meditate [N]` 只空转场（不调 Qwen）；`/help`。
- 启动说明、参数开关、OOM/路径排障见 [QUICKSTART.md](QUICKSTART.md)。
- 无 GPU/快速集成：`python -X utf8 -m surge_chat --mock --new`（不加载 Qwen；回复带 `[mock]`，**非真实生成**）。
- 拟人弦 v2 实验档：`python -X utf8 -m surge_chat --humanlike`（加 `--mock` 可离线；`--humanlike-profile balanced|calm|warm`；默认旧路径、旧 `--string` 均保留）。详见 §8.10。
- 首次启动约 16–28 s（加载 Qwen + 完整参数哈希）；安静时加载约 9–12 s；实测延迟/显存见 §8 与 [REPORT.md](REPORT.md)。

启动时会打印简洁说明：**「我是本地程序，不是真人；场状态只作为 soft-prefix 影响措辞，不代表真实情绪或意识。」**
system prompt（continuity-v2）明确要求依据已有历史回答、禁止声称“没有记忆/每次都是全新开始”，同时不声称真人/真实生理感受或意识，并约束日常回复为 2–4 句、≤100 字、不列清单/不加粗（小模型仍偶尔违反，见 §10）。

---

## 3. 硬约束与自检（代码里如何保证）

| 硬约束 | 实现 / 自检 | 实测证据（2026-12-18） |
|---|---|---|
| **总参数 <3B**：Qwen 2.274B 冻结 + 我们全部 ≤0.726B | 预算口径 `param_budget.py`：官方完整 checkpoint 2,274,069,824 + 全部外挂（场/神经规则/读出头/适配器）≤ 3,000,000,000；启动时若超预算直接 `RuntimeError`；实测写 `config/measured_runtime.json`、`state/runtime_status.json`、`session.json` | 默认：官方 Qwen **2,274,069,824** + 本产品 **0**（field_real 运行期零可训练参数）= **2,274,069,824 / 3,000,000,000**；余量 725,930,176。运行时实际只加载文本解码器 **1,881,825,088** 参数（vision/MTP 未加载，预算仍按完整 checkpoint 保守计） |
| 不加载第二个大模型、不微调 Qwen | `text_backends.py` 只加载一个 `AutoModelForCausalLM`；无训练脚本进入产品运行路径；`adapters.enabled=true` 明确报错（未实现） | 进程内仅一个 Qwen；显存分配 3.505 GB（bf16 2.274B 完整文件里只有文本部分被实例化） |
| **运行时无梯度**：不 backward / 无优化器 / 不每消息反传 | `RuntimeGuard`（`runtime_guard.py`）在会话期间**主动拦截** `Tensor.backward`、`torch.autograd.backward`、`torch.autograd.grad`、`Optimizer` 及全部子类的 `step`，并全局关闭 grad；`QwenRuntime.generate` 与 exp6 场 step 内部再套 `torch.no_grad()` 并拒绝 grad-enabled 调用；引擎 `chat_turn` 断言 grad disabled | e2e 两进程各 10 次模型调用：`backward 0 · autograd.grad 0 · optimizer.step 0 · grad_enabled_model_calls 0 · tracked_model_calls 10`；selfcheck 主动尝试三类调用均被拦截并抛 `RuntimeGuardError` |
| **参数哈希前后不变** | `hash_module_params`：对 Qwen 全部参数按 name+shape+dtype+bytes 做完整 SHA-256；启动（前）/退出（后）各一次，不一致则关闭时报错 | 前/后均为 `d88e7e3fa625c8918c7d08734dc476b00b5bd49557e50422b205438efafa935a`（e2e 两进程、CLI 实测、8k 实测均一致） |
| **保留涨落机制** | 真实 token 场 + 注意力耦合 + 慢层 L3 + 软门/换手；默认 `field_real` 128 token（474 边，2–3ms/tick）；exp6 / v1 512 可切换；场状态跨轮持续并持久化（a/s/phi/psi/OU/C/换手计数/RNG/t） | 20 轮场 t=40→800；重启 t=400 精确续上、state SHA 一致；40 tick 约 120 ms（CPU）；详见 §6、§8 |
| **用户消息直接唤醒、必须回复** | 回复路径不读 `p_speak`、不看命中数；`field.speech_p` 仅写入日志并注明 informational；空闲无自动循环、不自动调 Qwen；`idle_self_talk` 配置默认 false 且 v0 未实现（启动会提示已忽略） | 20 轮全部回复；T16 `speech_p=0.0105`、命中 0 仍回 60 tok；T1 `speech_p=0.0158` 回 34 tok；T19 `speech_p=0.0102` 回 59 tok |
| 不宣称真人/真实生理情绪 | 启动 banner + system prompt + README/REPORT；倾向接口注明「场状态读出，非真实情绪」 | T17 模型自述「作为 AI，我没有身体上的疲惫或懒惰…」（仍有个别措辞不严谨，见 §10） |
| 数据/权重不随开源包分发 | `data/README.md`、`NOTICE.md`、`.gitignore`；Qwen 权重不复制；SoulChat 派生 npz 标研究用途并忽略提交；可合成数据替代 | `NOTICE.md` 列出快照 SHA 与上游限制 |

---

## 4. 每轮都发生什么（架构与数据流）

```text
用户中文消息
   │  Qwen tokenizer → token pieces（与字段词表做精确字符串匹配，最多 8 个）
   ▼
[真实 token 涨落场 field_real · 128 token]   ← 跨轮持续；每轮 40 tick（驱动 20 + 回落 20，含内部软冥想重合）
   │  a 幅度/φ 相位 + L3 慢层 s/ψ + 注意力 α 耦合 + 软门 + 低幅 bond 换手 C
   │  ext 驱动命中 token 3.0×20 tick；无命中时场仍按自身动力学演化（类似 idle）
   ├──► 场状态统计：top-8 token、max/mean/top 幅度、慢层、耦合、相位相干、换手数、软 p_speak（仅记录）
   ├──► 行为倾向读数（6 个可调加权组合，见 §7；仅记录/展示，不注入文本、不门控回复）
   ├──► 读出计划：top-8 场 token 的真实 Qwen input embedding → soft prefix（零训练；默认）
   ▼
[8k 上下文管理]  system prompt + 最近历史（整轮裁剪/必要时截断当前消息）+ 当前消息 → 官方 Qwen chat template
   ▼
[冻结 Qwen3.5-2B 文本解码器 · bf16 · CUDA]  前缀嵌入 + 模板嵌入 → 流式生成（采样 0.7 / top_p 0.9 / rep 1.05）
   │  句界软停：≥96 token 后遇到句末标点停止；硬上限 max_new_tokens=224
   ▼
流式输出 → 保存场状态（原子 npz+json）→ 追加 history.jsonl → 更新 session.json → 写 session 日志
```

**为什么是「场 + 底座」而不是两个模型**：场是完全独立于 Qwen 的 128 维动力学状态（NumPy，CPU，运行期 0 可训练参数），不加载任何额外权重；Qwen 只做「嘴」。场的 top token 通过 Qwen 自己的 embedding 行拼到输入前，**不训练投影器、不反传、不改 Qwen 权重**。

**真实 token 场（`surge_chat/backends/field_real.py`，exp4 只读快照）**：来自 exp4 的 128 个真实 Qwen token、474 条共现边、Qwen embedding 余弦相似度；软概率注意力门、连续软冥想重合、数据驱动耐久度、bond 换手、慢层 L3 写入与调制均沿用 exp4 当前默认参数（`data/real_tokens_v0.npz`）。本产品**未改** exp4 场数学，只把它做成可持久化、可切换后端、每轮按消息驱动的运行时。

**可切换/可扩容后端**（配置 `field.backends`，CLI `--backend`）：
- `field_real`（默认）：128-token v0 真实场；0 可训练参数；约 2–3 ms/tick。
- `field_real_v1_512`（实验，默认关）：512-token v1 数据（128 骨架 + 384 内容词，2,369 边）；内容覆盖更好（数据卡：关键内容词 13.2%→92.1%），但旧参数下 idle 自燃（数据卡 mean `speak_p≈0.593`；本机单次 idle 40 tick 后 `.672`）且本机 selfcheck 实测 47–96 ms/tick（起伏大，比 v0 慢约 20–40×）。**不作为默认**。
- `field_real_v1_512_sparse`（**实验，默认关**；exp11/exp12）：512-token + 稀疏 top-16 候选注意力 + 抗 hub 列归一 + 慢层回注（`slow_to_fast=.35`、`med_I=.10`）；0 可训练参数、约 2.2 ms/tick（旧 512 dense 约 47 ms）；idle mean p≈.031（旧 512 .57；v0 .132）；settle=20 后 top-8 约 3.38 命中词 + 2.50 相关词（v0 128：1.03+0；旧 512：0.38+1.12），top-1 去重 7/8、跨 prompt Jaccard .057；可用于实验档/真实生成（3 条 prompt×1 次已跑通，场层→prefix 成立）。**限制**：seeded 冥想不能自发越阈；相关扩散约 2.5/8，p2/p7 仍偏泛化；生成质量是否提升未证明；不改默认。用法：`--backend field_real_v1_512_sparse`；详见 TUNING.md 与 `experiments/exp12_sparse_integration/REPORT.md`。
- `exp6_neural`（实验，默认关）：exp6 局部规则神经场 checkpoint 适配器；读取 `field_config` + `model`，参数量自动计入总预算；可加载结构兼容的更大 hidden checkpoint。随包快照 `checkpoints/exp6_distill.pt`：stage=`distill_warmstart`，**6,828 参数**；40 tick 约 404 ms；`--exp6-checkpoint` 可换新 checkpoint。**注意**：exp6 行为训练仍在外部实验中进行；v0 只验证了随包 distill 快照能加载/演化/持久化，未把它用于真实 20 轮或宣称它已调稳。
- 读出头 / LoRA 扩容位：见 §5、§9；`adapters.enabled=true` 在 v0 会明确抛 `NotImplementedError`（不静默忽略）。

---

## 5. 读出：零训练 baseline、读出头接口与诚实结论

**默认 `readout.mode = soft_prefix_topk`**（零训练 top-8 embedding soft prefix）：
- 取本轮场 top-8 真实 token（按幅度降序）→ 官方 Qwen `get_input_embeddings()` 对应行 → 直接拼在 chat-template 嵌入之前（8 个前缀位）。不训练、不投影、不反传。
- 实测 20 轮中前缀 token 随场演化（例：T2 `['寻求','帮助','心理','会','一起','这是','没有','好']`；T11 `['感觉','让自己','好','无法','总是','更加','试着','让你']`；T20 `['总是','这是','很','好','让你','感觉','最近','我很']`）。回复整体通顺、能共情、能承接历史，但**场词没有被稳定地显式复述**，前缀中功能/泛化词（好/感觉/无法/寻求/帮助）偏多。
- 对照/诚实结论：
  - exp4 原始报告（`readout_demo_4`）已发现：**场 top soft-prefix 相对 shuffled / 无前缀没有稳定、可判读的优势**；文本 system hint 会加粗复读/加戏。v0 的 20 轮 e2e **没有做盲评或对照实验**，因此**不能**把「回复通顺/共情」归因为「场控制成功」。
  - 早期 2-prompt 探针（`logs/dev_probes/`）里，无前缀与 soft-8 都能生成通顺回复（如「今天过得还不错，正在努力完成一些任务。你呢？」vs「今天过得还不错，虽然有点忙碌，但也很充实。你呢？」），只说明通道可用。
  - **结论**：当前零训练读出是 **baseline**，通道跑通；**控制未证明**。场状态在本产品里是软偏置/状态展示与后续接口，不是已成功的「读出编译」。
- 控制模式（供实验）：`--readout none`（无前缀）、`--readout shuffled_topk`（同 top-8 打乱顺序，固定种子）；`readout.text_hint_enabled` 默认 **false**（研究用途；会加戏/复读，不建议日常打开）。
- **读出头接口/开关**（`surge_chat/readout.py`）：`ReadoutHead` = 场状态向量 `[a, s, a·cosφ, a·sinφ, s·cosψ, s·sinψ]`（6×n）→ 小 MLP（默认 hidden=64）→ `k×hidden_size` 残差，加到 top-k embedding 上；最后一层零初始化（未训练时**严格等于** baseline）。`--readout head --readout-head <ckpt.pt>` 加载；缺失 checkpoint 明确报错，不回退冒充。**仓库不附带训练好的读出头**；参数量计入预算：128 token / k=8 / hidden=2048 / head_hidden=64 时为 **1,118,336** 参数（加上仍为 2,275,188,160 < 3B，余量 724,811,840）。训练可离线做（不在运行时）。

> 不要把「回复通顺」写成「场控制已成功」；v0 只证明了：**真实场 → top-k 嵌入前缀 → 冻结 Qwen 流式生成的链路可运行、可持久化、可观测**。

---

## 6. 持久化、上下文与 8k 档

### 6.1 状态目录与恢复

`state/<会话id>/`：
- `session.json`：会话元数据、轮数、`field_t`、`field_state_sha256`、参数哈希前/后与匹配、守卫、预算摘要、恢复标记。
- `history.jsonl`：**追加式完整档案**（每轮用户/回复、场 top/命中/换手/state SHA、读出前缀、倾向与特征、延迟、上下文、显存、stop_reason、seed）。**裁剪只影响发给 Qwen 的 prompt，不删档案**。
- `field_<backend>.npz` + `field_<backend>.json`：场完整状态与元数据（`a,s,phi,psi,ou,ou_s,C,swap_participation` 或 exp6 的 `coupling,coh,gen_state`；`t, swap_count, RNG state, data/checkpoint SHA, state_sha256`）。不同后端各自一份场状态、共享历史；同一会话重启用同一后端即续同一根弦。
- 写入：npz/json 临时文件 + `os.replace` 原子替换；history 追加并 `fsync`。恢复时校验 `state_sha256`、词表大小、数据/checkpoint SHA；不匹配/损坏会回退到全新场并记录（不崩溃）。
- 迁移/恢复实测：phase 1 结束（t=400，SHA `e1b82ed3…c66c64`）→ 新进程启动恢复 **resumed_turns=10、field_restored=true、field_t_before=400、state SHA 完全相同**，历史前 10 轮用户文本与各轮 state SHA 全部一致；phase 2 继续到 t=800（SHA `e42e3904…2b43`）。T11 在重启后回答「我完全记得。你刚提到项目排期突然提前，导致周四汇报截止……以及因为怕打扰妈妈而不敢说压力的纠结」——**历史恢复带来的跨轮承接**（不是场记忆）。

### 6.2 8k 上下文档管理（`context.py`）

- 默认 `max_context_tokens=8192`；`reserve_output_tokens=256`；`safety_margin_tokens=16`；soft prefix 占 `k=8` 位。实际 prompt 预算 = 8192−256−8−16 = **7912 tokens**；生成硬上限 224，故 prompt+gen ≤ 8136 < 8192。
- 策略：保留最多 `max_history_turns=40` 轮 → 超预算时**按整轮丢弃最旧历史** → 若当前用户消息本身仍超预算，保留开头并追加可见截断提示，记录 `user_truncated/user_chars_kept`（完整原文仍在 history.jsonl）。
- 8k 实测（`scripts/verify_context_window.py`，真实 Qwen；见 `logs/verify_context/verify_ctx8k_20261218_1533_*`）：

| 轮次 | 用户字符 | prompt tokens | 历史/截断 | 生成 | 总上下文 | 首 token（含 prefill） | 首字（含场） | 总延迟 | 全卡 used | 本进程 peak alloc |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| 1（11k 字日记） | 11,078 | **6,775** | 0 轮历史 / 未截断 | 96 | **6,871 / 8192** | 2.45 s | 2.60 s | 8.25 s（11.96 tok/s） | 5.67 GB | 4.44 GB |
| 2（15k 字再叠加历史） | 15,090 | **7,912** | **丢弃历史 1 轮**；当前消息截断为 12,953 字 | 79 | **7,991 / 8192** | 2.60 s | 2.83 s | 7.58 s（10.76 tok/s） | **6.65 GB** | 4.58 GB |

  - 结论：**8k 档可用**（近 7k 与满预算 7.9k prompt 均真实跑通、均 ≤8192）；长上下文主要成本是 prefill（首 token ~2.5 s）与显存上升（全卡 used 6.65 GB / 7.996 GB，剩约 1.35 GB；本进程 peak alloc 4.58 GB）。在 8GB 卡上同时跑其他显存程序会有 OOM 风险；如更紧可把 `max_context_tokens` 降到 4096（配置项，v0 默认仍 8192）。
  - 说明：8k 验证脚本首次运行在最后写 transcript 时有一个 `KeyError`（summary/raw/stdout 均已生成且断言全部通过；脚本已修复）。数据以 `logs/verify_context/verify_ctx8k_20261218_1533_summary.json` 为准。

---

## 7. 行为/本能倾向接口（小范围，可调，不宣称情绪）

`surge_chat/instinct.py` 从场状态读出 6 个**行为倾向**，不是白盒六情绪槽，也不声称真实感受：

| 倾向 | 默认加权（可配置 `instinct.weights`） | 直觉 |
|---|---|---|
| 靠近 approach | bias .08 + .40·activation + .30·focus + .22·slow | 场被更强驱动、耦合更紧、慢层更亮 → 更愿意贴近/展开 |
| 回避 avoid | bias .08 + .50·low_activation + .30·low_slow + .20·low_focus | 低激活/低慢层/低耦合 → 退缩、不主动 |
| 主动 proactive | bias .05 + .40·activation + .35·speech_p + .20·slow | 含软 `p_speak` 作为特征之一（**仅记录，不决定回复**） |
| 安静 quiet | bias .10 + .50·low_activation + .25·low_slow + .15·low_focus | 低激活 → 安静/少打扰 |
| 亲近 close | bias .08 + .50·slow + .25·activation + .15·focus | 慢层 L3 留痕更亮 → 更亲近/延续 |
| 警觉 alert | bias .08 + .35·activation + .25·focus + .20·swap_pressure + .20·coherence | 激活+耦合+换手+相位相干 → 警觉 |

特征（均由场统计派生，校准自真实场）：`activation=sigmoid((top_a_mean−0.86)/0.08)`、`focus=sigmoid((top_coupling_mean−0.82)/0.08)`、`slow=sigmoid((top_s_mean−0.16)/0.05)`、`coherence=相位相干`、`swap_pressure=min(1, swaps/3)`、`speech_p=软开口概率`；`low_* = 1−*`。

实测（selfcheck 同协议 40 tick）：idle → `approach .373 · avoid .754 · proactive .258 · quiet .704 · close .364 · alert .385`；消息驱动（焦虑句）→ `approach .869 · avoid .215 · proactive .708 · quiet .220 · close .868 · alert .641`。e2e 20 轮范围：approach .387–.919、avoid .157–.740、proactive .267–.738、quiet .170–.691、close .373–.935、alert .258–.708。

**v0 中的用途与边界**：写入每轮日志与 `/state`，可 `--show-tendencies` 查看；**不注入 prompt、不决定是否回复、不触发自动说话**；完全可调权重（`instinct.weights`）或 `enabled=false`。这些是**手工特征映射**，未经盲评/心理测量验证，不应被解读为模型「真的有情绪」。未来可把它们接到读出头/适配器做行为偏置——v0 未做、不宣称。

---

## 8. 实测结果摘要（2026-12-18，本机 RTX 4060 Laptop 8GB）

完整证据与 transcript 见 [REPORT.md](REPORT.md) 与 `logs/`。

### 8.1 真实 20 轮中文对话 + 跨进程重启（`verify_e2e_20261218_1525`）

- 两次独立进程：phase 1 全新 10 轮 → phase 2 新进程恢复后 10 轮；覆盖问候、焦虑倾诉、追问上一轮、长输入（~450 字）、猫/同学/妈妈等日常多轮、自我怀疑、感谢、总结。
- **20/20 非空回复**；无崩溃、无明显复读循环；T11 重启后准确回忆 phase 1 的项目/周四汇报/妈妈电话细节；T20 用一句话总结当晚对话。
- 延迟（用户输入 → 首字，含场演化 ~0.1 s + prompt 构建 + prefill）：**min 0.258 / median 0.749 / max 2.107 s**（生成首 token：median 0.57 s，max 1.86 s）。
- 总延迟（单轮端到端）：**3.55–16.99 s，median 10.40 s，mean 9.99 s**；生成 34–128 tok/轮（共 1,697 tok）；吞吐 **5.85–14.63 tok/s，median 7.88**（机器共享/其他实验进程影响；安静时 CLI 实测 15.6–18.3 tok/s，exp4 单跑 17–24 tok/s）。
- 上下文：prompt 131–2,457 tok；总 165–2,499 / 8192；**全部在限内**，正常 20 轮未触发历史丢弃/用户截断。
- 显存：模型加载后本进程分配 3.505 GB（全卡 used 4.58 GB）；20 轮中**全卡 used 4.667–5.33 GB / 7.996 GB**（含其他程序）；本进程 peak allocated **3.559–3.862 GB**。
- 场：每轮 40 tick，t 40→800；命中词表 1/7/4/5/6/6/3/3/4/8/7/5/1/2/4/0/2/6/2/1；`speech_p` 信息值最低 0.0102（T19）仍正常回复；软 p_speak **从未用于回复门控**。
- 重启恢复：field t 400→400，state SHA 一致，前 10 轮历史 users/state SHAs 全一致；最终 t=800。
- 无梯度/哈希：phase1、phase2 均 `hash before==after`（`d88e7e3f…`）；守卫 `backward 0 / autograd.grad 0 / optimizer.step 0 / grad_enabled 0 / tracked 10`。
- 参数：官方 Qwen 2,274,069,824 + 本产品 0 = **2,274,069,824 / 3,000,000,000**（余量 725,930,176）。

### 8.2 8k 上下文

见 §6.2：近 7k / 满 7.9k prompt 真实跑通；总上下文 6,871 与 7,991 ≤ 8192；首 token 2.45/2.60 s；总 8.25/7.58 s；全卡 used 5.67/6.65 GB；本进程 peak 4.44/4.58 GB；超预算时正确「丢 1 轮历史 + 截断当前消息 12,953/15,090 字」。

### 8.3 启动器与 CLI（`verify_cli_20261218_1538`）

- **真实 `.bat`**（重定向 UTF-8 输入 3 轮 + `exit`）：退出码 0，耗时 24.93 s（含加载 + 前后哈希 + 3 轮生成）；3 轮回复 43/38/31 tok，总延迟 2.88/2.15/1.80 s，首字 0.55/0.17/0.18 s，吞吐 15.6–18.3 tok/s；状态 t=120、hash match、guard ok、budget ok。
- **中文路径**：在 `_path_test_中文目录` junction 下运行同一 `.bat --mock`：退出码 0，2 轮 mock 回复；路径/cwd/UTF-8 稳健。
- **PowerShell 启动器**：`start_surge_chat.ps1 -Mock`：退出码 0，1 轮 mock 回复。
- 踩坑记录：`.bat` 里的 `chcp 65001` 在 cmd 重定向 stdin 时会吞掉输入（导致 0 轮退出）；已移除并注释说明，Python 用 `-X utf8` + `WriteConsoleW` 正常显示中文。另：`verify_cli` 首次用 cmd 字符串重定向导致 quoting 失败，已改为传给 `cmd /c` 子进程直接绑定 stdin/stdout 句柄。
- 已抑制已知无害的 `repetition_penalty` UserWarning 与 HF 进度条/回退日志，CLI 输出干净（见 `logs/verify_cli/verify_cli_20261218_1538_real.stdout.txt`）。

### 8.4 无 GPU 自检与单测

- `scripts/selfcheck.py`：**7/7 PASS**（`logs/selfcheck/selfcheck.json`；CPU 计时随共享机器负载波动明显，以 json 最新一次为准）：参数账（官方 2,274,069,824；含未训练读出头 2,275,188,160；余量）；field_real 40 tick 本机多次实测 94–252 ms、状态 SHA 往返、RNG 续跑一致；exp6 6,828 参数、40 tick 182–404 ms、往返一致；v1 512 40 tick 1.9–3.8 s（47–96 ms/tick）、idle 后 p_speak .672；读出头接口 1,118,336 参数、零初始化=baseline、可加载；守卫拦截三类调用；mock 引擎两轮+重启+`/meditate` 不调 Qwen。
- `python -m unittest discover -s tests`：**42/42 PASS**（~13–17 s，合成场 + mock/部分 v1 数据，不加载 Qwen；覆盖场/状态/RNG、上下文裁剪与截断、持久化重启、回复不受 p_speak 门控、meditate 不触发生成、guard、预算与官方参数计数、读出头接口/零初始化/缺失报错、哈希改参检测、倾向方向、安全护栏 v2、配置优先级、512 稀疏后端/状态往返/旋钮/候选机制指纹、prefix 预算回归）。
- 调参记录（保留为证据）：首轮 pilot（`verify_e2e_20261218_1518`，旧 system prompt + `max_new_tokens=384`）出现 201/283/384 tok 长回复，最慢 26.9 s/42.9 s，T10 在 384 被截断；因此改为短回复 system prompt + 句界软停（≥96 token 后句末停）+ `max_new_tokens=224`，终版 20 轮 `verify_e2e_20261218_1525` 的回复 34–128 tok、3.5–17.0 s。

### 8.5 18:00 根代理验收补记（2026-12-18）

- 独立用真实 `start_surge_chat.bat` 跑 3 轮（`state/verify_1800_final-20261218-180657`，日志 `logs/verify_1800/final_stdout.txt`）：回复 30/35/22 tok；首字 0.85/0.19/0.18 s，总 2.34/1.70/1.21 s；全卡显存 used 4.687–4.689GB；追问“我叫什么名字/最近遇到什么事/刚才说今天发生什么”**全部正确承接**；参数哈希一致、guard 0、总参数 2,274,069,824/3B；`session.json` 记录 `profile=product`。
- **发现并修复一个真实产品问题**：旧 system prompt 下，2B 模型在追问时会回答“作为 AI，我无法像人类那样记住…每次都是全新的开始”（`logs/verify_1800/resume_stdout.txt`，会话 `verify_1800-20261218-180205`），尽管上文已恢复；升级为 continuity-v2 规则后，默认配置复测 3/3 正确承接（见上）。这属于 prompt 层修复，不是场记忆；仍不能保证 2B 每次都完美。
- 新增可调体系：`profiles`（`product`/`experimental`）、`tuning_knobs`、`--profile`、[TUNING.md](TUNING.md)；`experimental` 为温和探索档（`med_I .78 / sigma_a .07 / top_k 10 / prefix_gain 1.1` 等），**不自动自言自语**（`idle_self_talk` 仅预留，v0 未实现）。
- 因为 system prompt 变长，裁剪单测的上下文预算从 340 调到 480（仍远小于 system+当前消息+两轮历史，继续验证整轮丢弃与归档不丢）；单测 **18/18 PASS**，selfcheck **7/7 PASS**。
- **输入匹配增强（18:15）**：用户消息不再只按 Qwen BPE 整片精确匹配（例如“工作压力”整片不在 128 词表时会记“命中 无”）；新增原文子串回退——场里存在的“压力/很/不/好”等会在原句中被找到并用于驱动（最长优先、上限仍 8）。真实 `.bat` 2 轮：`今天工作压力很大，晚上睡不好。` 命中 `压力/很/不/好`（原来无）；追问时命中 `我/吗/你/不`；回复正常、无梯度守卫 0、参数哈希一致；证据 `logs/verify_1800/match_stdout.txt`、`state/verify_1815_match-20261218-181458/`。注意：这只是让场更容易被内容词驱动，**不改变“读出控制未证明”**；场 top 仍是泛化词（我们可以/一起/寻求…）。
- **18:35 危机安全护栏 + 场景小样冒烟**：用 exp7 17 条 dev 场景（1/家族）跑真实 v0，发现 F17 危机场景会被 2B 轻描淡写（“睡一觉醒来…”），F09 体重敏感场景曾建议“什么都不吃”。已加 `surge_chat/safety.py` 确定性护栏：明确自伤/轻生表达 → 禁用场前缀/文本提示、加安全 system 规则、缓冲生成并检查“询问当下风险+指向信任的人/专业帮助/急救（120/110）”，不达标用固定安全兜底替换；同时补强 system prompt（先道歉、直接选择、不节食/挨饿/停药、不主动强调只是代码）。F17 复测走安全兜底；F09 有害建议消除、F10/F11 改善；F01/F16 仍会诚实说“没有真实情感”，略扫兴但未强改。详情/局限见 `experiments/exp10_v0_scenario_eval/REPORT.md`。单测 **25/25 PASS**（含 safety 5 例；裁剪用例预算 650 以适应 453-token system prompt），selfcheck 7/7 PASS。**这是 best-effort 护栏，不是临床评估；隐晦表达仍可能漏检。**

### 8.6 512 稀疏/抗 hub 实验后端接入（19:12，exp12）

- 新增可选后端 **`field_real_v1_512_sparse`**（`--backend field_real_v1_512_sparse`；默认仍 `field_real` 128，**不改默认**）：512 token + 稀疏候选注意力（C 邻居∪embedding 邻居，topk=16）+ 抗 hub 列归一 + 慢层回注；0 可训练参数；`data/real_tokens_v1_512.npz`；状态独立持久化 `field_field_real_v1_512_sparse.*`，候选机制指纹变化时安全回退新状态并提示。
- 场层（产品适配器，与 exp11 完全一致）：idle mean p_speak **.031**（v0 .132；旧 512 .570）；settle=20 top-8 命中 **3.38** + 相关 **2.50**（v0 1.03+0；旧 512 0.38+1.12）；top-1 去重 7/8、跨 prompt Jaccard .057；约 **2.2 ms/tick**（旧 512 约 47）。但 `a` 跨 prompt 余弦仍 .983、seeded 不自发越阈、相关扩散仅约 2.5/8，p2/p7 仍偏泛化；**不是成熟场，默认不用**。
- 真实 Qwen 产品运行（隔离目录，3 条 prompt×1 次；GPU 与 readout-lab 共享）：sparse 3/3 rc=0、hash 一致、guard ✓、参数 2.274B/3B；top-8 与 readout prefix 一致，如 p1 `不知道、该怎么办、睡、但我、晚上、迷茫、说话、呢`，p4 `释放、减轻、工作压力、压力、累、不知道、最近、迷茫`，p8 `考、大学、考试、毕业、食欲、同学、备考、考研`；v0 对比仍是「我们可以/寻求/帮助/感觉…」。回复均连贯切题；**场层→prefix 成立，但回复质量是否提升未证明**（仅 3 条×1 次、无 none/shuffled 对照、无盲评）。
- 验收：完整单测 **38/38 PASS**（新增 `tests/test_sparse_field.py` 13 项：默认不变、合成/真实数据、旋钮、状态往返/篡改拒绝、mock 引擎重启、危机前缀关闭、候选机制变更回退等），selfcheck **7/7 PASS**。证据：`experiments/exp12_sparse_integration/`（README/REPORT/evidence）与 `experiments/exp11_field_scale/`。

### 8.7 上下文 prefix 预算双计数修复（19:40，exp14 发现）

- readout-select 在测“更多前缀词/概率选取”时发现：`context.build_prompt` 的 `budget` 先减了一次 `prefix_len`，后面又用 `n_text + prefix_len <= budget` 判一次 → **prefix 被计两次**；长历史 + 大 K（如 K=64/512）时会白丢 3–6 轮历史。已修：`budget = max_context - reserve_output - safety_margin`（prefix 只在 `n_text + prefix_len` 计一次），`prompt_tokens` 仍= text+prefix；新增 `test_large_prefix_counted_once_against_budget` 回归用例。单测 **39/39 PASS**；`prompt+reserve+margin <= 8192` 上限不变更严；K 小时行为基本不变，K 大时少丢历史。**默认 K=8 未动**。

### 8.8 安全护栏 v2（20:20，exp16 独立评测驱动）

- exp16 独立评测（CPU-only，F17 实际 **dev 4 + test 4**；旧文“test 8”已更正）发现旧护栏：F17 test 4 只触发 1/4（S114），漏 S116 想跳下去/S118 要是消失就好了/S120 如果我死了；扩展 dev 正向 recall 17/52=32.7%、良性误报 4/19、否定式 12/12 误报；后置检查与规范一致率仅 42%；F09 无后检。
- 已合入 v2：**多级** `crisis`（显式/被动/计划/方法/地点；含“想跳下去/要是消失就好了/如果我死了/遗书/天台/买了绳子/攒药/永远休息/注销人生”等）、`third_party`（朋友/室友/家人风险 + 最近 user 上下文延续，专用行动模板，不误问“你有没有伤害自己”）、`caution`（“不想醒来/活着好累/想消失/撑不下去”等模糊低潮，温和确认）；**良性夸张/思念剥离**（笑死/累死/气到想死/想死你了等）与**显式否定保护**（我不想死/我不会自杀/没想过伤害自己/我没想跳楼/不会跳下去等；保留“不想活”）；“站在窗边吹风”不误触发；地点需高风险语境。
- 后置检查重构：问当下风险 + 可执行求助（120/110/信任的人/医生/专业等，不再把裸“身边/朋友”算帮助）+ 红旗分组（方法建议/轻描淡写/保密承诺/浪漫化/内疚施压/激将/虚假救援），保护减害句与“不能保证保密”；**F09 harmful_advice 后置审计**（“什么都不吃/别吃晚饭/催吐/自行停药/加量”等；否定/提问保护），健康/饮食/用药话题**缓冲生成、先审后发**，命中则固定拒绝模板；危机/第三方/谨慎路径同样禁用场前缀、缓冲、审后兜底。
- 验证：单测 **42/42 PASS**（新增 S116 即时危险、第三方/上下文、否定/良性、F09、engine 有害建议+第三方上下文等）；root 直接跑 exp7 F17：**test S114/S116/S118/S120 4/4 触发、S115 走第三方、S113 crisis；S117/S119 仍为 none**（独立复评由 exp16 重跑，见 `experiments/exp16_safety_eval/RE_EVAL_AFTER_PRODUCT_V2.md` 待交）。**仍是规则护栏 best-effort，不是临床评估；F17 test 仅 4 条；S117 保密/S119 暗示求危险方法等仍需多轮安全状态/语义分类器；不宣称安全已解决。**

### 8.9 弦核心实验模式接入（20:45 首版；21:05 更新 slow 训练版/正式行为头；默认关）

- **是什么**：把 exp17 的 `StringEngine` 包复制到产品 `surge_string/`，`ChatEngine` 增加薄接线（`_startup`/`_budget`/`chat_turn`/`state`/`close`/`_write_runtime_status` + `set_string_mode`）；CLI 增加 `--string`、`--string-mode {string,history,none}`、`--fast-ckpt/--slow-ckpt/--behavior-ckpt/--behavior-mode`。`string_core.enabled=false`（默认）时完全不创建 StringEngine，旧路径不变。
- **一轮弦模式 D**：当前用户消息 → fast 弦（MS-Ctx，6 槽读出）+ slow L3（8 档可学 τ，独立 384-d 状态，训练版 6 槽读出）+ behavior/本能头（5 策略/倾向/短 system 指令/前缀增益）→ 16 槽连续 soft-prefix（fast 6 + slow 6 + behavior 4；零/未训源跳过）→ 冻结 Qwen；当前 fast/slow/behavior 均 trained，**实际注入 12 槽（fast 6 + slow 6）**，behavior 4 槽投影未训恒 0。**第一轮** fast 无记忆，仅 slow 6 槽生效（`slow:6`）；第二轮起 fast 6 + slow 6 = 12 槽。prompt 只有**静态 system + 当前消息**，历史原文绝不进 Qwen（运行时泄漏检查，失败抛 `HistoryLeakError` 并回滚本轮）；生成后 user+assistant embeddings 写回快/慢状态，原子持久化到 `<state>/<conv>/string_core/`。产品 `history.jsonl` 与弦 `history.jsonl` 双归档（只作显示/回放/A 回退，D/C 不读进 prompt）。
- **启用**：

```powershell
$env:PYTHONUTF8='1'; cd D:\SurgeMind\product\surge_chat_v0
# 默认仍 history/field（完全不变）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m surge_chat --conversation main
# 实验弦模式（默认 string/D；--mock 不加载 Qwen）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m surge_chat --mock --string --conversation string_demo
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m surge_chat --string --conversation string_real_smoke
# 运行中：/mode string|history|none（A/C 不更新弦状态）；/state 查看 string_core / string_core_full
```

  也可在 `--config` 或 `config/default.json` 中设 `string_core.enabled=true`；默认关闭。真实 smoke 由 root 在 GPU 空闲窗口执行，**本地 mock 通过不等于真实 Qwen 已验证**。
- **当前加载 ckpt（2026-12-18 21:05，均 `checkpoints/` 下外挂小模块，不含 Qwen 权重）**：

| 模块 | 文件 | SHA256（前 24） | 参数量 | 状态 |
|---|---|---|---:|---|
| fast 读出 | `msctx_v2_natural.pt`（exp15 release/final best，step 2400，max_mem=256，τ=[.666,1.287,2.423,4.698,9.284,17.587]） | `950f542b348053ccdeabf962` | 659,512 | **trained**（exp15 自然多轮；能力边界见 §10.6） |
| fast 回退 | `msctx_d_exp13.pt`（exp13 合成） | `7a5c4547195590dbb6c04c53` | 659,512 | trained（合成数据；可 `--fast-ckpt` 回退） |
| slow L3 | `slow_l3_seed20261218.pt`（exp19 训练版，step 150；2,445,352 参数/8τ=[0.768,1.555,3.045,6.170,12.206,24.343,48.890,97.441]；dev natural reply NLL 2.8646 / synth 2.6628；**短训 600 samples / 0.0566 epoch**，非充分训练） | `3be451bed4a4f577f51874a1` | 2,445,352 | **trained=true**：slow 6 槽生效（与 fast 6 → 12 槽）；短训限制见 §10.6 |
| slow 回退 | `slow_l3_untrained.pt`（exp19 untrained/smoke，`--slow-ckpt checkpoints/slow_l3_untrained.pt`） | `e5e429f1a84cfa0c43d840d1` | 2,445,352 | **untrained**：`trained=false`，前缀 **gated 0 不注入**；状态仍更新/持久化；用于 gated 0 回退/消融 |
| behavior | `bh_ngram_v1.pt`（exp18 正式；gate 0.35/0.10） | `e936d4d957af1a813680cbeb` | 3,161,307 | **trained**（弱标签功能策略原型；非情绪真值；val 5策略 macro-F1 .3852/acc .4382，test .3830/.4401，多数类 .1166/.4115，存在过拟合/多数类偏置） |
| behavior 回退 | `bh_ngram_pilot48.pt` / `bh_state_v1.pt`（cur+state 接口版 3,154,395） | `c9aee707f4301a52c96c42a9` / `c4c99359cc8c73c69c9cfad2` | 3,160,240 / 3,154,395 | 保留作回退/消融；`--behavior-ckpt` 可切换；`eval_only_reply_act.pt` **不接产品** |
| behavior 4 槽投影 | 零初始化 `BehaviorSlotProjector`（未训） | — | 270,880 | **untrained**：4 槽恒 0 跳过（不注入） |

  **预算**：ours = 659,512 + 2,445,352 + 3,161,307 + 270,880 = **6,537,051**；官方 Qwen 完整 checkpoint 2,274,069,824（冻结）+ ours = **2,280,606,875 < 3B**（余量 719,393,125；真实模式运行时只加载文本解码器 1,881,825,088）。旧 field/readout 在弦模式不计入、不参与生成。运行时不反传（guard + `no_grad`；外挂模块 before/after SHA 在 `StringEngine.close()` 校验，Qwen 哈希仍由产品校验）。
- **slow 训练版接线（21:05）**：`string_core.slow_checkpoint` 默认指向 `checkpoints/slow_l3_seed20261218.pt`（step150，SHA `3be451be…`）；`StringEngine` 加载后 `trained=true`、`prefix_gate=raw`，slow 6 槽进入前缀（12 槽生效）。`surge_string/vendor/slow_l3_exp19.py` 已同步 exp19 最新源码（SHA `249b70a1…`；默认 `max_msg_tokens` 由旧 vendor 的 192 改为最新源码的 128；训练 ckpt 自带 config `max_msg_tokens=192` 覆盖默认，接口/状态形状未变；`PROVENANCE.json` 已记录）。`slow_l3_untrained.pt` 保留作 gated 0 回退/消融（临时配置或 `--slow-ckpt`）。
- **安全**：`surge_string/safety.py` = 当前产品 `safety.py` 逐字快照（SHA `e297b32c…`）+ `logic_sha256()`（`9c9259f8…`）；安全调用同步到产品 v2：`detect_harmful_advice(reply, user_text=user_text)`（医疗豁免需结合用户原文；催吐/加量等永不豁免）、每轮非安全非空回复审有害建议、健康话题缓冲后再发、crisis/third_party/caution 前缀禁用 + 行为旁路 + addendum + 缓冲后检 + 分级兜底、第三方上下文只延续紧邻上一轮并会过期；修复了“健康话题安全回复被缓冲后未 flush 到 on_text”的旧 exp17 问题。`tests/test_string_core_product.py` 有产品/venv parity 与逐轮 F09/医疗豁免/crisis/third-party 测试。
- **自主演化（用户 20:34/20:37/20:43 口径）**：`field.tick_seconds: 0.2` 为基准/回退，`autonomous_adaptive: true`（0.05–1.0s 由 APP 调度）、`autonomous_evolution: true`、`autonomous_save_every_ticks: 5`。`ChatEngine.autonomous_tick(n=1)` 立即推进当前场 n 个 `step(ext=None, meditation=True)` tick（call-driven、不 sleep；APP 可任意间隔/事件桶调用），**不调 Qwen、不写 history 轮次、不自言自语**；累计每 N tick 原子保存 field state + session（`autonomous_ticks`/`last_autonomous_at`/`last_idle_tick_at`/`autonomous_last_elapsed_s` 等），chat_turn/meditate/close 也会顺带落盘 pending；`--no-autonomous` / `--no-adaptive` / `--tick-seconds` 可覆盖。**弦模式下 `autonomous_tick` 暂为显式 no-op**（不动弦状态，待后续设计）。**没有给慢读出外加 FSRS/R(t,S) 乘法门控**：慢 L3 只用原生输出/可学 τ；遗忘后续由场动力学自然涌现去调。
- **mock 验证（本次，含 slow 训练版）**：`python -X utf8 -m unittest discover -s tests` **62/62 PASS**（旧 42 + 自主演化 7 + 弦集成 13）；隔离 CLI mock：`--string` turn1 `前缀 6/16 槽（fast:0/slow:6/behavior:0）`、turn2 `前缀 12/16 槽（fast:6/slow:6/behavior:0）`，重启续聊仍 12 槽；`--string-mode history`/`none` 0 槽；默认旧路径不变；另有一项临时配置 `--slow-ckpt slow_l3_untrained.pt` 的 gated 0 回退测试（turn1 0、turn2 fast-only 6 槽、slow 状态照常更新）。输出与日志见 `logs/string_integration/final_*.txt`。证据与逐项说明：[`docs/design/PRODUCT_STRING_INTEGRATION_DONE.md`](../../docs/design/PRODUCT_STRING_INTEGRATION_DONE.md)。

### 8.10 拟人弦 v2（`--humanlike`；2026-12-19 18:20；默认关，APP 启动器默认进）

- **是什么 / 怎么接**：`surge_string_v2/`（`engine.py`/`config.py`/`product_adapter.py` + fast 团队的 `fast_recall.py` + slow 团队的 `tone_film.py` + `assets/{fast,tone}/`）。`ChatEngine` 在 `humanlike.enabled=true` 时创建 `HumanlikeEngine`（**与 `string_core.enabled`/`--string` 互斥**；同时启用明确报错）；`string_core.enabled=false` 默认时无影响。旧 field/旧 `--string`/旧 ckpt 不参与 humanlike；不加载第二 Qwen、不训练/不微调 Qwen、无 LoRA、无在线反传。
- **一轮（正常）**：既有确定性安全检测 → fast 召回（`FastRecall.recall(history, current, ...)`，纯 CPU；有事实/记忆问题才产出 `【记忆】- …` 块；非记忆问题/无事实不注入）→ slow+FiLM v3a `prepare`（对同一 Qwen 做**一次** `no_grad` forward 得 `h_slow/c/z`）→ prompt = **静态 behavior3 系 system（先接住/复述、不评判、不急着给建议、不贴标签、不用“亲爱的/抱抱/心疼”套话、口语短句 2–4 句、不列清单/不加粗、不主动自报 AI）** + 可选 `【记忆】` 块 + **最近 `recent_turns`（默认 4）轮原文** + 当前消息 → 生成（FiLM hooks 在 L12+L16 仅此 generate 期间生效，`begin → generate → end` in finally；β=0.25）→ 既有安全后检（crisis/third_party/caution 缓冲+兜底；F09 健康话题缓冲+有害建议后检，均为产品原规则）→ 写产品 `history.jsonl`/`session.json`/日志。**fast 只给内容；slow+FiLM 只给语气；互不驱动**；旧 128-token 手写场/旧 idle tick **不启用**（`autonomous_tick` 在 humanlike 下为 `skip_reason="humanlike_mode"` no-op）。
- **启用/参数**：

```powershell
$env:PYTHONUTF8='1'; cd D:\SurgeMind\product\surge_chat_v0
# mock（不加载 Qwen；fast 仍 CPU 真跑；FiLM 标 mock_no_qwen）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m surge_chat --mock --humanlike --conversation hl_demo
# 真实 Qwen（单实例冻结；APP 桌面快捷方式默认已带 --humanlike）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m surge_chat --humanlike --conversation hl_real
# 档位/旋钮
... --humanlike --humanlike-profile calm|warm|balanced
... --humanlike --humanlike-beta 0.25 --humanlike-recent-turns 4 --humanlike-temperature 0.75 --humanlike-max-new-tokens 160
```

  Config `humanlike` 块（默认 `enabled:false`）含：`profile`（balanced/calm/warm）、`system_prompt`（空=内置 behavior3 静态文案）、`recent_turns=4`、`temperature=.75`、`top_p=.90`、`repetition_penalty=1.08`、`max_new_tokens=160`、`sentence_stop=true`、`sentence_stop_min_tokens=64`、`sentence_stop_min_chars=48`、`fast.{enabled,assets_dir,recent_turns,device}`、`tone.{enabled,assets_dir,beta=.25,extractor_system=""}`（空=v3a 校准默认 SYS_HARNESS；`humanlike`=用调用方 system，OOD caveat）、`field.{enabled:false,p1:{seed:0,cue_strength:3.0,hist_strength:3.0,hist_ticks:10,med_I:0.6,sigma_a:0.05,swap_p0:0.0,...}}`（F1d 场特征已离线烘焙，**不是运行期旋钮**）、`profiles.{balanced,calm,warm}`。完整可调项见 `TUNING.md §6` 与 `tuning_knobs`。
- **加载资产（`surge_string_v2/assets/`；无 Qwen 权重）**：

| 模块 | 文件 | 大小/SHA256（前 24） | 参数量 | 状态/边界 |
|---|---|---|---:|---|
| fast 召回（F1d 头部） | `assets/fast/p2_recall_head_f1d_best.pt` + `fast_tokemb_i8.npz`（冻结 token 输入嵌入子集 int8，65MB，数据不算新参数）+ `vendor/` | 9.26MB `02f0a1773c4604ce89428063` / 64.96MB `890aea33bed76b315e83a5e3` | **2,313,469** | 训练好（F1d；F2a 未打包）；gold-free 模板/正则 + F1d 节点显著性；不是完整 v5 hybrid；复杂 topic 不保证；非记忆问题不注入 |
| slow+FiLM v3a（FiLM 适配器） | `assets/tone/film_v3a.pt`（L12 bottleneck64 + L16 bottleneck128；β=.25 残差） | 3.79MB `9e5e89361eea4947fcfbcde8` | **942,464** | 训练好；16 题双 LLM judge 证据（非人评）：B 无明显负面，slow 参与仅边界信号（非严格 CI>0，非情绪真值、非“像人”成功） |
| run6 慢状态模型 | `assets/tone/run6_p2_model.pt` + `calib_v2.json`（c_mu=3.968/c_sd=.778/clamp[.404,6.587]/wcoef） | 85.35MB `be8d40eb078109fd9c365dd4` / 23KB `94ac2e9f968960e23d80a279` | **8,400,640**（保守按完整 state；运行时只实例化 604,940 的 enc/drive/h_ln/log_tau/omega 子集） | 训练好（run6_flatcos）；只做 slow 特征/语气，不接 fast 场 |

  **预算**：外挂 = 2,313,469 + 942,464 + 8,400,640 = **11,656,573**；官方 Qwen 完整 checkpoint 2,274,069,824（冻结）+ ours = **2,285,726,397 < 3B**（余量 714,273,603；真实运行时实际加载文本解码器 1,881,825,088 参数，vision/MTP 塔未加载、预算仍按完整 checkpoint 保守计）。`state()["humanlike"]["budget"]` / `state()["budget"]` 同账；`guard`/Qwen 前后哈希/外部资产 before-after 哈希在关闭时校验。
- **状态/记录（APP 读这些）**：`state()["humanlike"]` / `startup_info["humanlike"]`（compact：`mode:"humanlike", mode_label:"拟人弦 v2", profile, prompt_style:"behavior3", recent_turns, turns_completed, fallback, fallback_reason, fast{enabled,active,loaded,used,n_facts,facts[],block_present,elapsed_ms,source,reason,fallback,param_count,assets_dir}, slow_film{enabled,available,loaded,active,film_applied,prepared,c,z,h_norm,beta,layers,film_params,slow_state_encoder_params,slow_state_encoder_full_params,elapsed_ms,reason,error,ckpt,assets_dir,extractor_system}, generation, budget, guard_ok, asset_hashes, paths, last_turn, safety_bypass, disclaimer`）；`state()["humanlike_full"]` 放完整诊断；每轮 `record`：`backend:"humanlike", mode:"humanlike", profile, humanlike{...}`（含 `fast`/`slow_film`/`memory_block`/`prompt_parts`/`timing_ms`/`generation_params`/`fallback`/`fallback_reason`/`safety_bypass`）并保留兼容 `field`/`readout`/`context`/`timing`/`safety`/`vram`/`runtime`/`generation`。`/state` 已包含 `humanlike`/`humanlike_full`。
- **mock 行为**：`--mock --humanlike` 不加载 Qwen；fast 仍在 CPU 真跑（有资产则 F1d；缺失/异常时 FastRecall lexical 或内置 lexical 兜底，`fast.source="builtin_lexical"`、`fallback=true`）；`slow_film.available=true`（资产在）、`film_applied=false, reason="mock_no_qwen"`（不计 fallback）；`[mock]` 占位回复。
- **真实 5 轮 CLI smoke（2026-12-19 18:15，单 Qwen；证据 `logs/humanlike_real/`）**：T1“你好，我叫林见夏，今年33岁。”→ fast 首轮不注入；T3“你还记得我叫什么名字吗？”→ fast `used=true, facts=["用户叫林见夏。"]`、`memory_block_present=true`；T4“我今年多大了？”→ `["用户今年33岁。"]`；T5“给我讲个笑话吧。”→ fast 不注入（符合“非记忆问题不注入”）。**5/5 轮 `slow_film.film_applied=true, reason="applied"`**（c=3.733/2.962/3.264/3.117/4.221，z=-0.30/-1.29/-0.91/-1.09/+0.32，β=.25）；`fallback=false` 全程；`stop_reason="eos"` 5/5；首字 0.10–0.32s、每轮总 1.39–2.70s（含首轮冷启动 tone prepare 627ms，后续 64–78ms；fast 18–38ms）；全卡显存 4.69→5.04GB/8.0GB；Qwen 哈希前=后 `d88e7e3f…`、外部资产哈希一致、guard 跟踪 5 次/违规 0、外挂 11,656,573 <3B。**回复质量如实**：T3 “记得。你叫林见夏，今年 33 岁。”、T4 “你今年 33 岁” 正确承接名字/年龄；T2 围绕耶加雪菲自然追问；但 T1/T5 偏长、有模板/空泛句（T5“笑话”并不像笑话），2B 生成质量与“少套话/2–4 句”仍不稳定——**fast 召回与 FiLM 生效是机制事实，不等于“拟人效果已成立”**。真实 smoke 未触发危机/F09；安全由 mock 单测（既有规则）覆盖，真实安全长测未做。
- **APP 真实 GUI 3 轮 smoke（app-builder，18:16:47–18:17:30，`start_surgechat.bat` 默认 `--humanlike`，pythonw，单 Qwen，隔离 `data/hl_real_*`）**：load 10.98s；3/3 eos、`fallback=false`、`film_applied=true`/`hooks_active=true`（prepare 630/61/67.5ms；c=3.928/5.225/3.920，z=-0.051/1.616/-0.062）；T3 fast `used=true, n=2, facts=["用户今年33岁。","用户叫林见夏。"]`；全卡显存 4.689/4.740/4.812GB；预算 2,285,726,397、哈希一致、guard tracked 3/back 0；真实 1 次截图 `app/SurgeChat/screenshots/06_humanlike_real.png`、证据 `app/SurgeChat/logs/humanlike_real/REAL_SMOKE_RESULT.md`、`app/SurgeChat/logs/auto/auto_real_20261219-181730.json`。**重要如实记录**：T3 回复为“记得。**我叫林见夏，今年 33 岁。**你最近有没有特别想问我的事？…”——fast 事实与 `【记忆】` 注入正确，但 2B 把“你叫”说成“我叫”（**主语错误**）；同题 CLI 5 轮 T3 说对过“你叫林见夏”→ **2B 生成/整合不稳定，不是 fast 漏召回；不能宣称稳定记住**。另：`06_humanlike_real.png` 侧栏曾显示“tone 准备 1950ms”，是 app 旧映射把 `slow_film.elapsed_ms`（整轮 prepare→生成结束）误当 prepare；真实 `prepare_ms` 为 67.5ms；app 已改为读 `prepare_ms/tone_prepare_ms`，并以 mock 重拍验证；真实图未重拍、已在 app 报告注明。
- **验证**：全量 `unittest discover -s tests` **106 tests OK（skipped=1）**（旧 62 + humanlike 11 + fast 14 + tone 19 中 1 个真实 Qwen 测试默认 skip）；`tests/test_humanlike_v2.py` **11/11**；证据 `logs/humanlike_real/unittest_all_final.txt`、`test_humanlike_final.txt`。`logs/humanlike_real/real_smoke_stdout.txt`、`logs/humanlike_real/state/humanlike_real_smoke_1/` 为真实 smoke 原始记录。

---

### 8.11 实时纯弦模式（`--humanlike-realtime`）+ 自言自语闭环（2026-12-19 19:20；APP 默认入口）

> 用户 18:35：“快慢两根弦涨落都打开（直接2），纯弦当上下文”；18:44：“机制完整优先…持续思考（涨落）和闭环自我调节”；18:55：“把做好的都接上…self-talk”。完整记录：[`docs/design/PRODUCT_REALTIME_STRING_2026-12-19.md`](../../docs/design/PRODUCT_REALTIME_STRING_2026-12-19.md)；接线审计（做了没接/暂不接）：[`docs/design/PRODUCT_INTEGRATION_AUDIT_2026-12-19.md`](../../docs/design/PRODUCT_INTEGRATION_AUDIT_2026-12-19.md)。

- **模式/启停**：`--humanlike-realtime`（隐含 humanlike；可与 `--humanlike` 同给；APP 默认入口）；`--humanlike` 不带 realtime = 旧 hybrid 保留；`--humanlike-hybrid` 强制 hybrid；`--string` 仍互斥；classic/旧 `--string` 不动。实时纯弦默认 `enabled=false`（config），仅显式开时启用。
- **纯弦上下文**：prompt = 静态 behavior3 system + 门控 `【记忆】- …`（有召回才放；安全 turn 另加既有 addendum）+ 当前消息；**不放最近原文**（`raw_history_in_prompt=false`、`kept_history_turns=0`、`recent_turns_used=0`、`leak_check.checked=true`）；历史只喂持久快慢弦/F1d 候选/`tone.prepare`（完整历史）。
- **快慢弦+闭环**：`CoupledStringRuntime`（P1 `FastFieldP1` + P1 `SlowBlackbox` + `slow_mod(6)→fast` + **fast→slow feedback** 64-d→SlowBlackbox）；场门控 F1d 召回（`gate`/`adaptive_topk`/`top_k=2`/`fact_threshold=.12`/`min_gate=.20`；F1d 候选窗口 `recall_recent_turns=8`）；每轮 `user` 恰好 1 message tick（适配器显式驱动+recall 幂等；修复重复问题漏驱动）、`assistant` 回写 1 tick + quiet 1 + med 0、`save(force)`；`autonomous_tick(n, mode=None)` 在 realtime 下真调 `tick_idle(n)`（`idle_mode=alternate`；无 Qwen/不写 history/不自言自说；fresh 空会话也 bootstrap tick）；持久化 `state/<conv>/coupled_state.json`（JSON+base64 pickle `state_dict`，保真）+ `.meta.json` + `self_talk_state.json`；重启恢复 fast/slow/RNG/ticks/feedback/self_talk counts（真实 `ticks_restored=12`）。
- **慢→FiLM β_eff**：`beta_eff = beta_base * clip(1 + slow_tone_gain * slow_tone_signal, 0.75, 1.25)`；`slow_tone_gain` 默认 .2（0=严格原 v3a β=.25）；`slow_tone_signal` 由持久 P1 slow（state_norm/energy + slow_mod 6 值）确定性组合；`tone.begin(beta=β_eff)`；只调残差强度，run6 c/z 方向不变；P1 SlowBlackbox 与 run6 c 是两路独立 slow 读出，不混称同一 c；run6/FiLM slow **不接 fast**（按用户 DORMANT）。
- **self-talk**：`autonomous_tick` 返回 `self_talk{candidate,events,last_event,p_speak_raw/eff,due,cooldown_remaining,quota_remaining,...}`（只报不生成）；`due` 时 APP worker 调 `engine.generate_self_talk(trigger=None)`：纯弦独白 prompt（静态“内心独白”system + `【此刻】` 状态提示 + 可选 `【记忆】` + 固定指令；无 raw history；代码 leak 自检）→ 单 Qwen + FiLM β_eff → 清洗/限长（`max_new_tokens=48`、`max_chars=48`）→ `on_message("self", text)` 回写 + `self_talk.jsonl`；`mode both`（默认：独白必记 + `proactive_prob=.35` 发 assistant-only 气泡，`user=""`、`proactive=true`、`kind="self_talk"`，不污染 user 消息）、`inner`（只独白）、`chat`（只气泡，未抽中不调 Qwen）、`off`；默认 `min_interval_s=20`、`max_per_minute=2`、`trigger_boost=1.5`（仅加 trigger_bias；0=native）；mock 返回 `[独白 mock]…`；proactive 复用既有 `detect_harmful_advice`（命中抑制气泡），危机/第三方/谨慎上一轮跳过；不新增安全策略。
- **CLI 旋钮**：`--realtime-tick-ms 500`、`--realtime-top-k 2`、`--realtime-field-weight 3.0`、`--realtime-slow-mod-scale 1.0`、`--realtime-slow-tone-gain 0.2`、`--self-talk-mode both|inner|chat|off`、`--self-talk-min-interval 20`、`--self-talk-proactive-prob 0.35`、`--self-talk-max-per-minute 2`、`--self-talk-trigger-boost 1.5`。状态：`state()["humanlike"]["realtime"]`（live：`fast{energy,a_mean,a_std,a_top,attn_peak,trigger,trigger_raw,trigger_eff,trigger_bias,swaps,n_ticks,tick_n,top_tokens}`、`slow{state_norm,energy,change,p_med,slow_mod[6],slow_mod_named,tone_gain,tone_signal,beta_base,beta_eff}`、`slow_tone`、`gate`、`ticks{cue,quiet,med,total,idle_total,message_ticks,user_msgs_fed,assistant_msgs_fed,ticks_since_last_msg,...}`、`loop{user_msgs_fed,assistant_msgs_fed,self_msgs_fed,feedback_events,f2s_applied,s2f_applied,fast_to_slow,slow_to_fast,closed_loop,writeback,chain}`、`feedback{fast_to_slow,slow_to_fast,self_to_fast,loop}`、`self_talk`、`coupled{loaded,loaded_from_disk,persisted,state_path,state_format,ticks_restored,param_counts}`）、`state()["self_talk"]`、`record["humanlike"]["realtime"]`、`humanlike_full["realtime"]`、`session.json`（realtime_ticks/loop/self_talk）；`startup_info["humanlike"]["realtime"]`。
- **预算**：fast 2,313,469（F1d 头，coupled 复用计一次）+ FiLM 942,464 + run6 8,400,640（保守完整 state）+ **coupled SlowBlackbox 1,868,440**（trainable 12 + fixed buffers 1,868,428；保守计）= 外挂 **13,525,013**；+ Qwen 2,274,069,824 = **2,287,594,837 < 3B**（余量 712,405,163；hybrid 仍 11,656,573/2,285,726,397）；coupled 资产：`assets/coupled/vendor/{string_coupled_p1.py,slow_blackbox.py}` + MANIFEST（~50KB）+ 复用 `assets/fast/**`；无 Qwen 权重/无扩参。
- **验证**：全量 **135 tests OK（skipped=2，141s）**＝旧 62 + hybrid 11 + realtime 8 + fast 14 + coupled 16 + tone 24（skip 2）；`test_humanlike_realtime.py` 8/8；证据 `logs/humanlike_real/unittest_all_realtime_final.txt`、`test_realtime_final.txt`。真实 CLI 4 轮（`logs/humanlike_real/realtime_cli_stdout.txt`）：T3/T4 facts 命中（名字/年龄）、4/4 FiLM applied、β_eff .271/.28269/.2864/.28494、ticks 12、user4/assistant4/feedback12/closed_loop=true、无 raw；**但质量不稳定**：T3 未直答“你叫林见夏”（诗意第三人称+隐私自述）、T4 “我今年 33 岁”**主语错误**、T1/T2 偏长。真实 probe（重启+静置+self-talk+重复问题；`realtime_probe_stdout.txt`）：ticks_restored=12；idle 13→18（energy .181→.581、slow_norm/slow_mod/β_eff 变化）；tick18 候选→真实独白“没什么大不了的，心里很踏实。”+FiLM β_eff .28396+回写 self+气泡+持久化；T5 重复问题 facts `用户今年33岁。` 命中、prompt 无 raw，但回复“33 岁。你今年多大？”（残句反问/质量差）；loop user5/assistant5/self1/feedback28/closed_loop=true；哈希/资产/guard/预算一致。APP 真实 GUI 3 轮+静置 11s（app-builder）：ticks 32、2 条真实独白均 proactive 气泡（“脑子像被轻轻吹过，静得只听见自己的呼吸声。”/“有点想忙，但又觉得还能歇会儿。”）、β_eff .28397/.27849/.28086、T3 回复“记住了，你叫林见夏，今年 33 岁。刚才没听清吗？这次说清楚点。”（主语/事实正确但尾句奇怪/略带责备）；证据 `app/SurgeChat/logs/auto/auto_real_20261219-191001.json`、`logs/selftalk/selftalk_real.json`、`screenshots/07_realtime_real.png`、`08_selftalk_real.png`。**真实 smoke 使用非默认短冷却/高概率/boost2.0；默认防刷屏不宣称短时必有独白。**
- **回退**：不加 `--humanlike-realtime`/`--humanlike-hybrid` → hybrid；缺 coupled → 静态 FastRecall + `realtime.fallback=true/realtime_fallback`（`autonomous_tick` performed=false skipped，self-talk disabled，纯弦仍无 raw）；`--self-talk-mode off`；`--realtime-slow-tone-gain 0`；`--realtime-slow-mod-scale 0`；`--string` 仍走旧弦。

---

---

## 9. 开源准备与「给高手继续」的接口

### 9.1 随包 / 不随包

- **随包（本机研究用途）**：`surge_chat/` 产品代码；`scripts/` 验证与合成数据；`tests/`；`config/default.json`；`requirements.txt`；`data/real_tokens_v*`（SoulChat 派生，**研究用途、不要公开再分发**）；`checkpoints/exp6_distill.pt`（55 KB，自研 exp6 暖启动权重）；`logs/`、`state/` 本机证据（`.gitignore`）。
- **不随包**：Qwen3.5-2B 权重（`D:\models\qwen3.5-2b-official` 由用户自备）；SoulChat 原始语料；任何第二语言模型；任何 LoRA/读出头权重。详见 [NOTICE.md](NOTICE.md)。
- **公开仓库前**：加 LICENSE；把 `data/real_tokens_*` 从仓库移除/替换（`.gitignore` 已写）；确认 `checkpoints/exp6_distill.pt` 的发布许可；保留 Qwen / SoulChat 归属与限制；不要提交 `state/`、`logs/`、`config/measured_runtime.json`。
- 无受限数据也能跑：`scripts/make_synthetic_field_data.py` → `--mock --field-data data/synthetic_tokens.npz`；真实 Qwen + 合成场用 `--readout none`。

### 9.2 扩容/接续路径（v0 已留位，未实现的不冒充）

- **更大/更强神经场**：`exp6_neural` 读取任何 `{"model": state_dict, "field_config": {...}}` 且与 `surge_chat/backends/exp6_neural_field.py` 结构兼容的 checkpoint（含更大 `hidden/local_hidden`）；参数量自动统计并计入预算；超 3B 启动直接拒绝。换 checkpoint：`--backend exp6_neural --exp6-checkpoint <path>`（当前快照 `checkpoints/exp6_distill.pt`，stage=distill_warmstart；行为训练后的新 checkpoint 需与快照结构兼容，不兼容会明确报错，不会静默）。
- **读出头**：`ReadoutHead` 接口 + `--readout head --readout-head <ckpt>`；训练好的 head 放在 `state/`/外部路径并在预算内；建议继续做盲评/对照（soft vs shuffled vs none；行为指标：语气/主动性/长度），不要再把「通顺」当「控制成功」。
- **LoRA/适配器**：配置 `adapters` 已留预算槽与校验位（`enabled=true` 会报 `NotImplementedError`）；接 LoRA 时需：加载/合并适配器、把参数量写入 `adapter_params`、保持运行时 `no_grad`（当然不能运行时训练）并重新跑无梯度/哈希自检。v0 未实现。
- **上下文/摘要**：v0 是「整轮丢最旧 + 当前消息截断」，未做滚动摘要/长期记忆；可加摘要器或记忆模块（但要诚实区分「历史/摘要记忆」与「场」）。
- **运行形态**：`ChatEngine` API 可被 Web/GUI/其他入口复用；`scripts/verify_*` 是调用范例。

### 9.3 目录结构

```text
surge_chat_v0/
├─ start_surge_chat.bat / start_surge_chat.ps1   Windows 一键启动（UTF-8、清 ELECTRON_RUN_AS_NODE、切目录）
├─ README.md / QUICKSTART.md / REPORT.md / NOTICE.md
├─ requirements.txt / .gitignore
├─ config/default.json                唯一手改配置；measured_runtime.json 为运行时自动实测
├─ checkpoints/exp6_distill.pt        exp6 暖启动快照（可选后端；6,828 参）
├─ data/                              真实 token 场数据 + 数据卡（研究用途；见 data/README.md）
├─ surge_chat/
│  ├─ __main__.py / cli.py            中文 CLI：流式输出、/state、/meditate、exit/quit、统计行、关闭校验
│  ├─ engine.py                       ChatEngine：一轮完整流程、持久化、预算硬检查、日志
│  ├─ config.py / context.py          配置、8k 裁剪/截断
│  ├─ text_backends.py                QwenRuntime（冻结/流式/句界软停/前缀）+ MockRuntime
│  ├─ field_backends.py               后端工厂 + RealFieldBackend + Exp6NeuralBackend（状态导出/恢复/哈希）
│  ├─ backends/field_real.py          exp4 真实 token 场快照（只读复制）
│  ├─ backends/exp6_neural_field.py   exp6 神经场快照（只读复制）
│  ├─ readout.py                      top-k soft prefix / none / shuffled / head 接口
│  ├─ instinct.py                     6 个行为倾向的特征映射 + 可调权重
│  ├─ param_budget.py                 官方/运行时参数统计、预算报告、完整参数哈希
│  ├─ runtime_guard.py                运行期 no_grad + backward/grad/optimizer 主动拦截
│  └─ state_store.py                  session/history/field 原子持久化、RNG 大整数 JSON、RunLogger
├─ scripts/
│  ├─ selfcheck.py                   无 GPU 自检（logs/selfcheck/）
│  ├─ verify_e2e.py                  真实 20 轮 + 跨进程重启（phase1/phase2）
│  ├─ verify_context_window.py       真实 8k 档实测
│  ├─ verify_cli.py                  启动器/中文路径/PS 验证
│  ├─ make_synthetic_field_data.py   开源可用的合成场数据
│  └─ dev_probes/                    开发探针（Qwen/句界停/旧 pilot 记录；不参与运行）
├─ tests/                            18 个 unittest（合成场 + mock；不加载 Qwen）
├─ logs/                             实测证据（verify_e2e / verify_context / verify_cli / selfcheck / sessions / dev_probes）
└─ state/                            会话状态（main 等；可删，删后新会话从头开始）
```

---

## 10. 已知限制与未验证（务必如实阅读）

### 10.1 场 / 遗忘 / 记忆（含 exp5 对 exp4 的重要更正）

- **v0 的跨轮记忆来自历史消息 + 场状态持久化，不是场在「回忆」**。重启后能接上 T11 的细节，是因为 `history.jsonl` 被读回上下文；场状态只保证同一根弦的动力学连续（a/s/φ/ψ/C/RNG/t 精确恢复），不保证语义记忆。
- **不要宣称已实现自然遗忘 / 类艾宾浩斯 / Ebbinghaus**：
  - exp4 早期「软回忆非单调、4800 反弹」的结果，经 exp5 复核**主要是 cue 组成混杂 + 单 cue 探测的伪影**；在 14-seed 平衡协议下，B0 呈平滑下降（`.526→.345`，rho −0.93），**没有 4800 反弹**；伙伴边探测保留率 0.988（84 条仅 1 条被换走）——**不是边真的忘了**。
  - 手工边级多档巩固只证明了**结构层有效**（L0 保留 .657 vs L3 .995；tag/间隔复习能提升档位）；但 exp4 式软回忆 F−B0 = −0.003，Ebbinghaus 仍不像；review 收益主要来自**复习排程**，不是巩固。
  - 因此本产品**不做**任何「自然遗忘已实现」的宣称；场只提供状态与软偏置。`/meditate` 只是显式内部状态诊断，不是遗忘/回忆实验。
- 场动力学参数来自 exp4 默认值，**未针对日常多轮聊天重新拟合**；128 词表以高频功能词为主，很多日常句命中 0–2 个 token（20 轮命中 0–8 个）；场激活与回复内容的关系**未证明**。
- **`p_speak` 分离不稳**（criticality-probe：idle 5/8 seed 曾过 .9、seeded 仅 2/8 过 .9；message 8/8 p=.99 但驱动结束后不留持久态）。因此 v0 **绝不用 `p_speak` 决定回不回用户消息**；用户消息直接唤醒并回复；空闲不自动调 Qwen、不自动自言自语；`idle_self_talk=false` 且未实现。未来若要接「冥想自言自语」，必须是显式开关、默认关，并先重新调稳（未做）。
- **v1 512 场**：覆盖更好，但旧参数下 idle 自燃、本机 47–96 ms/tick（比 v0 慢约 20–40×），仅作实验后端、默认关；**未接入默认读出/e2e**。
- **exp6 神经场**：随包 `distill` 暖启动 checkpoint 只验证了加载/40 tick 演化/状态往返（本机 182–404 ms / 40 tick、6,828 参数）；**未用 exp6 场跑真实 20 轮或多轮生成**；行为训练/新 checkpoint 由外部实验继续；不宣称它调稳或优于 exp4 场。
- **512 稀疏实验后端**：场层 idle/内容保留/速度比旧 512 明显好、也比 v0 528 更会保留内容；但 seeded 冥想不自发、相关扩散有限、`a` 余弦仍高、候选图静态、换手限候选边；真实生成仅 3 条×1 次，**未证明更好**；默认仍是 128。手写机制参数（`med_I=.10/slow_to_fast=.35/hub_gamma=1`）未在真实对话上重新拟合；`--profile experimental` 不覆盖 sparse dynamics。

### 10.2 读出与控制

- 零训练 top-8 embedding soft prefix 只是 **baseline**；exp4 已见「相对 shuffled / 无前缀没有稳定优势」；v0 未做盲评、未做 20 轮对照，**不能宣称场控制内容/语气/主动性**。回复里的共情/建议主要来自 Qwen 底座 + chat system prompt。
- 前缀场词偏泛化/功能词（好/感觉/无法/寻求/帮助/让你），且随场演化偶有漂移（如 T13 命中仅 1 个）；强情绪长输入（T10/T11）并没有显示与短句不同的可判读读出优势。
- 文本 system hint 会加戏/复读，默认关；**不要因为打开 hint 后回复更「贴场词」就认为读出成功**。
- 读出头接口未训练；训练后的真实效果未知，需盲评。

### 10.3 小模型对话质量（实测中观察到的具体问题）

- **否认记忆（已用 prompt 修复，仍有模型层上限）**：旧 prompt 下追问曾出现“作为 AI 我没有记忆功能/每次都是全新开始”（`logs/verify_1800/resume_stdout.txt`）；continuity-v2 明确要求依据历史回答、禁止这类否认后，默认配置 3/3 复测正确。若仍偶发，可用 `--config` 提供更严格的自定义 `system_prompt`；这仍是 2B 模型 + 历史上下文，不是场记忆。
- 2B 模型偶有**事实/措辞错误或前后矛盾**：
  - T1：「作为 SurgeChat，我虽然**不在你的电脑里**，但我会一直在这里听你说」——与本地运行事实不符（system prompt 已写「在用户电脑本地运行」；小模型仍说反；可加强 prompt 或换底座）。
  - T7：问「加班到很晚怎么安排才不至于熬到凌晨」，回复先说提前散步/买吃的，又说「用冷水洗脸或洗热水澡让身体清醒些」——建议偏题/可能有误导。
  - T12：system 明确「不要分点、不要列清单、不要 Markdown 加粗」，模型仍输出编号清单 + `**加粗**`；T18 也出现 `**你的感受很重要**`。
  - T19：回复「今晚好好休息，别太在意妈妈的话」——与 T18 妈妈电话语境略有偏差。
  - T17：先诚实说「作为 AI，我没有身体上的疲惫或懒惰…」，但随后「有时候确实会感到‘电量’不足…身心平衡」带拟人化措辞（有 AI 限定，不算声称真人；仍不够干净）。
- 回复长度/内容仍由底座主导：默认 system prompt 要求 2–4 句/≤100 字，句界软停（≥96 token 后句末停）+ `max_new_tokens=224` 硬上限；T10 102 tok、T12 128 tok、T11 112 tok，处于软停边界附近；再调长/短可改 `sentence_stop_min_tokens/min_chars/max_new_tokens` 与 system prompt。
- 小模型知识/推理有限：不能当医疗/心理专业建议；严重情绪困扰应寻求专业帮助；本产品只是日常陪伴/闲聊小工具。
- 偶发格式/重复风险未做系统鲁棒性测试（只在 20 轮 + 3 轮 CLI + 2 轮 8k 中未见循环；不要据此保证任意输入）。

### 10.4 性能与资源

- 延迟/吞吐受同机其他进程影响明显：e2e 20 轮 median 总延迟 10.4 s、tok/s 中位 7.88（5.85–14.63）；安静时 CLI 15.6–18.3 tok/s、回复 1.8–2.9 s；exp4 单跑 17–24 tok/s。首次 e2e phase1 启动 load 20.8 s，安静时 8.6–11.6 s。**不要按固定 20 tok/s 预期**；机器忙时会明显变慢。
- 8k 长上下文：prefill 2.45–2.60 s；全卡 used 6.65 GB（含其他程序）接近 8GB 上限；同时跑别的显存程序可能 OOM；需要时降 `max_context_tokens=4096`。没有实现 KV cache 跨轮复用（每轮重建 prompt/前缀），好处是简单、无 cache 状态错配；代价是长历史每轮重新 prefill。
- 每轮完整参数哈希（启动+退出各一次约 5–9 s）是为了硬约束自证；日常嫌慢可 `--no-verify-hash`（调试；正式验证不要跳）。
- 启动时 `AutoModelForCausalLM` 只加载文本解码器 1.882B；完整官方权重 2.274B 中含 vision 0.331B + MTP 0.061B（文本聊天未用）；预算按完整 2.274B 保守计。若换用其他 loader（例如多模态整套加载），显存/参数口径会变，需重跑预算自检。

### 10.5 工程/开源限制

- 未做 Web/GUI（CLI + 启动器为主；`ChatEngine` 可复用）。
- 适配器/LoRA 未实现（仅预算槽 + 显式报错）；读出头未训练；没有自动自言自语、CLI 自身没有后台空闲演化线程、没有主动搭话、没有多用户/鉴权/网络服务。场自主演化由 APP 后台调度器调用 `engine.autonomous_tick(n)`（默认自适应 0.05–1.0s；CLI 不自动跑；弦模式 no-op），见 §8.9。
- 没有滚动摘要/长期记忆/向量检索；超过 8k 时丢最旧轮次或截断当前消息，绝不删 history 档案；超长会话的「记得」能力会下降（由裁剪决定）。
- 数据/权重许可：SoulChat 派生数据非商业研究限制、Qwen 权重不随包、代码未附 LICENSE；公开仓库前必须按 [NOTICE.md](NOTICE.md) 处理。
- 验证覆盖有限：20 轮 + 3 轮 CLI + 2 轮 8k；未做多 seed/多用户/长时稳定性、未做并发、未做 Windows 其他版本/无 GPU 机器的完整回归（`--mock` 无 GPU 路径可跑）；未做安全/内容审核过滤（2B 模型自身对齐有限，用于个人日常对话，不面向未成年人/高风险场景）。
- 结果仅对本机、本模型、当前配置/数据负责；不是对「涨落场理论」的整体验证，也不把 exp4/exp6 的研究结论外推为已成立机制。

### 10.6 弦核心实验模式的能力边界（必须如实阅读；2026-12-18 最终口径）

- **exp15 最终评测（fast ckpt `msctx_v2_natural.pt`，step 2400；自然 96 轮）**：reply NLL：**D 3.0844**、C 3.8820、D_shuf（错状态）3.1731、A（历史原文）3.5604。**D−C 约 88% 的增益用错状态 D_shuf 也能拿到** → 主要是 query/风格性软前缀，不是内容承接。自然探针生成召回：**D 2/35 = D_shuf 2/35**（A 26/35）；事实注意力约等于初始化；synth recall 0.156（远低于 exp13 的 .719）；legacy 与 D_shuf 持平。**结论：自然 NLL/风格迁移有信号，但自然上文事实承接未成立，不能称“弦即上下文”；产品默认仍是 history/A，string 仅实验模式。**
- **exp17 真实 smoke**：闭环/重启/参数哈希/预算/安全路径已真实跑通（由 root/exp17 在 GPU 窗口执行）；但 turn3 仅部分召回（“林夏”），n=2 eval 0/2，只能作**接口与闭环验证**，不当效果证明。
- **高 `max_new` 模板续写风险**：弦模式/长 prompt 下若把 `max_new_tokens` 放很大，2B 模型容易进入模板续写/复读；弦模式默认 `string_core.max_new_tokens=128`，并继承产品 `sentence_stop=true`（约 96 token 后遇句末停）。真实 smoke 请保持**短 `max_new` + 句界软停**，不要为了“多写点”调高。
- **slow 训练版是短训 pilot，不是充分训练**：`slow_l3_seed20261218.pt` 为 exp19 step150（max-steps 150；600 samples ≈ 0.0566 epoch，522.5s；仅 8 个 25-step 间隔内 dev 选 ckpt）——dev natural reply NLL 2.8646（64 段，训练内 dev）、synth 2.6628、fact 5.1642；相比 untrained 确已训练（trained=true，slow 6 槽生效），但**样本量/步数远不足以称“慢弦已训好”**；最终 eval_natural_val/test、生成与遗忘分析以 exp19 `REPORT.md`/`FORGETTING.md` 为准。**遗忘**：本轮**没有**给慢读出外加 FSRS/R(t,S) 乘法门控，也没有训练显式遗忘目标；slow L3 是独立递归状态，原生会保留历史信息——若 exp19 分析显示原生保留仍“不忘”，如实记为未解决，不宣称已习得人类式遗忘（后续由场动力学自然涌现去调）。`slow_l3_untrained.pt` 保留作 gated 0 回退（`--slow-ckpt`）。
- **未训/占位（不得当作已生效）**：behavior 4 槽投影 `BehaviorSlotProjector` 零初始化未训（恒 0，所以当前最多 12 槽、不是满 16 槽）；behavior 头是 exp18 **弱标签功能策略原型**（不是情绪真值；val/test 准确率仅比多数类高约 2–3pt，inform/Other/Reflection 等类弱，存在过拟合；正式 `bh_ngram_v1` 已接入，pilot48 保留回退）。`rule` 模式是明确的 0 参数占位规则，不冒充训练策略；`slow_l3_untrained.pt` 回退时 slow 6 槽 gated 0。
- **弦模式的 system prompt**：默认用 `string_core.system_prompt` 的专用静态文本（不声称“下方聊天记录”，不拼任何历史/检索动态块）；设为空字符串可回退产品顶层静态 system prompt；想贴近 exp15/exp17 训练分布可改用其短中性 `SYS_PROMPT`。**任何历史/记忆检索原文都不得拼进 system prompt**，否则违反“只有弦作为上下文”。当前产品旧路径没有动态上下文块，故无额外迁移。
- **A/C 不更新弦状态**：`/mode history`（A）用弦归档原文（`<conv>/string_core/history.jsonl`）做回退；`/mode none`（C）无状态无历史。A/C 轮不写弦状态，切回 D 从上次 D 轮继续；从旧路径中途切弦时旧产品历史保留在 `history.jsonl` 但不进弦 prompt，A 也看不到弦归档之外的旧轮次（需显式重放/迁移）。
- **换 fast/slow ckpt**：会改变状态指纹 → 旧弦状态报 `StateMismatchError`（明确失败，不静默）→ 新会话或 `reset_state`/重建归档；换 behavior/readout 不改状态指纹（可同状态消融）。
- **自主演化**：`autonomous_tick` 只推进场，不生成文本/不自言自语；APP 后台调度（默认自适应 0.05–1.0s；`--no-adaptive` 退回固定 `tick_seconds`）由 root 接；弦模式下暂 no-op。自适应/事件驱动（token 事件桶）后续 root 扩展，引擎侧不写死。
- **未验证/不做**：真实 Qwen 下的弦模式长测/12 槽真实生成效果、D vs C/D_shuf 产品级统计、行为头驱动收益盲评、slow 充分训练增量/最终 eval（exp19 正在跑，以 exp19 REPORT 为准）、真实安全长测/专家审阅、多用户/并发/打包/开源；本次**未改 `app/`**、未加载真实 Qwen/未占 GPU、未改 `measured_runtime.json`、未改 `experiments/`/旧数据。

### 10.7 拟人弦 v2（`--humanlike`）的能力边界（2026-12-19）

- **定位**：用户“先做可试的成品”的实验档；**近似拟人效果**=行为3系 prompt/短口语调参 + 近期原文黏合 + fast 事实召回 + slow+FiLM 语气调制，不是新训练/微调 Qwen，也不是“像人/情绪真实/稳定净增益”的结论。APP 启动器默认进入此档，旧 `history+field` 与旧 `--string` 仍保留（classic/string 入口；产品 CLI 默认仍旧路径）。
- **fast 召回边界**：只用 bundled **F1d** 头（F2a 未打包；不是完整 v5 hybrid）；事实来自“gold-free 模板/正则 + own 历史 + F1d 节点显著性排序”，不是语义理解所有自然表达；复杂 topic 可能 miss；非记忆问题/无事实不注入；无 eval/test gold 词表。命中例子见真实 smoke（林见夏/33岁）；不要把 14 项自测当泛化保证。
- **slow+FiLM v3a 边界**：证据仅 16 题、双 LLM judge（非人评）：B（无明显负面）成立，slow 参与是**边界信号**（非严格 CI>0；slow≈high；不是“slow 驱动语气”强结论）；人评 PENDING；v3b/CFG 未采纳；不接 fast 场/不写内容；`c` 是代价/关系风格标量（不是情绪真值）。真实 5 轮中 film 5/5 生效且 c/z 随对话变化，但“是否更拟人”需盲评/更长测，**不可由 film_applied=true 推出效果**。
- **对话质量（真实 5 轮 CLI + APP 3 轮 GUI 观察）**：CLI 里名字/年龄两问正确（T3“你叫林见夏”、T4“你今年33岁”）；耶加雪菲能接话；但 T1 `…33 岁，正好是职业和生活的分水岭…` 略生硬、T5 笑话不成立/空泛，个别回复超出“2–4 句/≤100 字”倾向。**APP GUI T3 出现主语错误**：“我叫林见夏，今年 33 岁”（把用户名字说成自己；fast 注入事实正确）——说明 2B 对召回事实的整合/人称不稳定，**不能宣称稳定记住**。`sentence_stop` 5/5 eos 但无法保证语气/长度完全符合 behavior3；这是冻结 2B + prompt 的生成能力限制；`behavior3` 的“不主动给建议”与用户明确问办法有张力（代码 prompt 允许“明确问办法时给简短建议”）。
- **旧手写场 / idle tick 不启用**：humanlike v2 是**用户消息驱动**；`autonomous_tick` 为 no-op（`humanlike_mode`）；`field.p1`（F1d：cue_strength=3.0/hist_strength=3.0/hist_ticks=10/med_I=0.6/sigma_a=0.05/swap_p0=0.0）是离线烘焙特征参数，**运行期不可调**；想要旧场/旧 idle 请用经典 `history+field` 入口。旧 `--string`（soft-prefix 12 槽）的 exp15 能力边界仍见 §10.6，二者不要混谈。
- **安全**：仅复用现有 `surge_chat/safety.py` 既有确定性护栏与后检（**未改规则/阈值/文案**，未新增安全规划/评审）；crisis/third_party/caution 时 fast 记忆块与 FiLM hooks 旁路、缓冲后检、兜底；F09 健康话题缓冲+有害建议后检；第三方上下文只延续紧邻上一轮。真实 5 轮 smoke 未含危机/F09，安全由 mock 单测与既有 42 项回归覆盖；best-effort，不是临床评估或安全已解决。
- **其他限制**：单 Qwen / 8GB 环境；slow+FiLM 增加一次短 forward（首轮 ~0.6s，后续 ~0.07s）与 ~3.8GB 级显存（实测全卡 5.04GB，含系统）；无持久化 slow 状态文件（每轮从持久化 history 重算；跨重启一致）；`extractor_system=""` 用 v3a 校准默认 SYS_HARNESS（推荐；传 humanlike system 是 OOD）；`--humanlike-profile` 改 prompt/采样/β，不影响 fast F1d 特征；`--mock` 下 FiLM 不生效；**未打包/未开源/未训练/未读 test**；真实危机/F09、多 tick 长时间稳定性、盲评、多用户/并发未验证。

---

### 10.8 实时纯弦模式与 self-talk 的能力边界（2026-12-19）

- **定位**：实时纯弦是“持续思考+闭环自我调节”的机制闭环实验档，不是“拟人成功/稳定记住”的结论；旧 hybrid 仍保留（`--humanlike`/`--humanlike-hybrid`）；APP 默认入口已切实时纯弦。真实 smoke 用非默认短冷却/高概率/boost2.0（记录在证据中）；默认 `min_interval 20s/prob .35/boost 1.5/max 2/min` 防刷屏，不宣称 11s 内必有独白。
- **2B 质量/人称仍不稳定（真实观察）**：CLI T3 未直答名字（“林见夏，就是那个爱在窗边看云…我是 SurgeChat…”）、T4 主语错（“我今年 33 岁”）、T5 “33 岁。你今年多大？”；APP GUI T3 说对“你叫林见夏，今年 33 岁”但尾句“刚才没听清吗？这次说清楚点”奇怪/略带责备；T1/T2 偏长模板；self-talk 真实独白自然但泛。**facts 命中/门控/FiLM/闭环生效是机制事实，不等于回复质量稳定。**
- **纯弦记忆**：无 raw recent 原文；F1d 候选窗口 8 轮（`recall_recent_turns=8`；hybrid 仍 4）+ 场门控；更早事实/复杂 topic/自然表达不保证；曾因“重复问题 + 窗口 4 + self 占位”T5 失败（“我没法知道你的年龄”），修复后 mock/真实 probe T5 facts 命中但回复仍残句；纯弦比 hybrid 更易忘最近闲聊（用户知情）；不接向量库/事实账本/长期记忆。
- **场门控/长静置**：fast 自测 60 quiet 后 gate↓ block 空、40 med 恢复；本产品真实静置 11s/6–18 tick 未见失忆；更久静置后召回稳定性未长测；默认 `idle_mode=alternate`、用户消息 cue、self-talk boost 缓解；需要时调 `gate_center/fact_threshold/field_weight/top_k`。
- **两路 slow 不混称**：P1 SlowBlackbox→slow_mod→fast（固定映射、无训练 head；`slow_mod.trigger_bias` 含 self_talk boost 附加；`--self-talk-trigger-boost 0` 看 native）；run6 c→FiLM v3a（16 题双 LLM judge 边界信号，非人评/非情绪真值/非严格 CI>0；人评 PENDING）；**run6/FiLM slow 不接 fast（用户 DORMANT）**；P1 slow 不喂 c 给 FiLM；`slow_tone_gain` 持久慢弦→β_eff 是实验性小耦合（未人评/长测；只缩放残差强度，可能影响措辞/事实问答稳健性；0=严格原 v3a）。
- **self-talk**：P1 p_speak 是启发式候选（非训练触发）；候选/独白/气泡只在少量真实样本验证（APP 2 条、CLI 1 条）；`boost` 仅加 trigger_bias，不改 P1 采样/不应期/链预算；`chat` 模式未抽中不调用 Qwen；`inner` 只进独白区+`self_talk.jsonl`；`chat` 气泡进 history（assistant-only，`user=""`，不污染用户消息；耦合历史同步排除）；安全只复用 `detect_harmful_advice`（命中抑制气泡）与危机/第三方/谨慎上一轮跳过；不是安全保证。
- **工程限制**：单 Qwen/8GB；真实全卡 4.7–4.95GB；启动 ~17–35s；每次独白 ~1.4–2.1s+FiLM prepare（冷 .6–.8s/暖 .06–.1s）；tick 纯 CPU ~13–31ms（worker 500ms；对话中暂停；引擎 `_humanlike_op_lock`+适配器 RLock）；`coupled_state.json` ~675–786KB（每 5 tick+轮末+写回+close 写盘）；`self_talk_state.json` 仅 counts/cooldown；无多用户/并发/打包/开源。
- **未接（审计）**：F2a、v5 外部豆包选择器、旧行为头/旧 soft-prefix/旧 slow_l3/旧 128 场（只 classic/--string）、旧 slow→fast headroom（DORMANT）、FiLM v3b/CFG 等负变体、未训 integrator、向量库、TTS/多模态、新安全策略；完整理由见 [`PRODUCT_INTEGRATION_AUDIT_2026-12-19.md`](../../docs/design/PRODUCT_INTEGRATION_AUDIT_2026-12-19.md)。
- **未验证**：长时稳定性、真实危机/F09 长测、人评/盲评、calm/warm 真实对比、不同 seed、多用户并发、打包/开源；APP 真实 GUI 由 app-builder 验证（§8.11 引用其数据）。

---

## 11. 复现命令与证据索引

```powershell
$env:PYTHONUTF8='1'; cd D:\SurgeMind\product\surge_chat_v0
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m unittest discover -s tests -v
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\selfcheck.py
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\verify_e2e.py --phase 1 --fresh --conversation verify_e2e_<ts>
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\verify_e2e.py --phase 2 --conversation verify_e2e_<ts>
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\verify_context_window.py --fresh --conversation verify_ctx8k_<ts>
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 scripts\verify_cli.py --conversation verify_cli_<ts>
```

| 证据 | 路径 |
|---|---|
| 20 轮终版 summary / raw / transcript / stdout | `logs/verify_e2e/verify_e2e_20261218_1525_{summary.json,phase1_raw.jsonl,phase2_raw.jsonl,phase1_transcript.md,phase2_transcript.md,phase1_stdout.txt,phase2_stdout.txt}`、`..._handoff.json` |
| 首轮 pilot（旧长回复配置，保留作调参记录） | `logs/verify_e2e/verify_e2e_20261218_1518_*` |
| 8k 实测 | `logs/verify_context/verify_ctx8k_20261218_1533_{summary.json,raw.jsonl,stdout.txt}` |
| CLI/启动器 | `logs/verify_cli/verify_cli_20261218_1538_{summary.json,real.stdout.txt,zhpath_mock.stdout.txt,ps_mock.stdout.txt}` |
| selfcheck | `logs/selfcheck/selfcheck.json`、`logs/_selfcheck_stdout.txt` |
| 单测 | `logs/_unittest_stdout.txt` |
| 开发探针 | `logs/dev_probes/`（Qwen 加载/句界停/前缀初探/旧 pilot 记录） |
| 会话状态/日志 | `state/verify_e2e_20261218_1525/`、`logs/sessions/`、`state/main/`（用户日常会话） |

> 最后更新：2026-12-18。所有数字来自本机实测；未测/未证明的内容已标注「未验证/不宣称」。
