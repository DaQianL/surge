# Slow+FiLM v3a tone runtime adapter — 交付说明 / 实测证据 / 限制

> 2026-12-19 18:13；**experimental（研究档；engine flag 控制，默认 off；产品默认不改；人评 PENDING；不称 success/像人/稳定净增益）**。
> 仅产品集成落盘：`surge_string_v2/tone_film.py` + `surge_string_v2/assets/tone/**` + `tests/test_tone_film_v2.py`。未改 `surge_chat/**`、`surge_string/**`、app/**、其它 tests；未打包/未开源；未读 test；未训 Qwen；运行期不依赖 experiments 路径。

## 1) 文件/资产（合计 85.03MB；SHA 见 `MANIFEST.json`）
- `surge_string_v2/tone_film.py`：`SlowFilmTone` 适配器（自包含 vendored minimal 代码：light features、prompt builder、run6 `_SlowNet.step`/`run_cur_only`、`FiLM`；运行期只读本目录 `assets/tone`，不 import experiments）。
- `assets/tone/film_v3a.pt`（3.62MB；schema `exp31_f_film_v3a`；L12 bottleneck64 + L16 bottleneck128；942,464 参数；c_mu 3.968/sd .778/clamp [0.404,6.587]）。
- `assets/tone/run6_p2_model.pt`（81.4MB；run6_flatcos slow 模型；仅需 enc/drive/h_ln/log_tau/omega + prep 块；`hist_dim=64`）。
- `assets/tone/calib_v2.json`（23KB；`calib`：wcoef[769]、mu/sd/clamp；来自 exp31 `data/f_tract_v2/v2_data.json::calib`）。
- `assets/tone/MANIFEST.json`（SHA256/来源/大小/版本/参数）。
- **不包含 Qwen 权重**（调用方传入已加载的 `rt.model/rt.tokenizer`；单 Qwen 实例，无第二 Qwen 加载；无训练/backward）。
- 未复制 `film_v3b.pt`（v3b 负结果、未采纳；v3a 无 CFG/c-dropout）。

## 2) 接口（product-integrator 直接调用）
```python
from surge_string_v2.tone_film import SlowFilmTone, MODULE_DEFAULT_ENABLED  # default False
tone = SlowFilmTone(model=rt.model, tokenizer=rt.tokenizer,
                    assets_dir=<product>/surge_string_v2/assets/tone,  # 或省略用默认
                    enabled=<engine research flag>, beta=0.25, device="cuda", fallback_on_error=True)
st = tone.prepare(history=records, current=user_text, system=sys_prompt)  # system= 是 system_prompt= 别名
if st["ok"]:
    tone.begin()
    try:
        with torch.no_grad():                 # 产品 rt.generate 要求调用方 no_grad（产品契约）
            res = rt.generate(prompt_text, max_new_tokens=..., ...)
    finally:
        tone.end()
else:
    res = rt.generate(prompt_text, ...)       # base 透传（fallback）
# 或 with tone.active(): rt.generate(...)
```
- `prepare(history, current, system_prompt="", system=None) -> dict`：**仅对传入的同一个 model 做一次 `torch.no_grad()` forward**（`output_hidden_states=True, use_cache=False`；不加载/不 reload Qwen）；prompt = `system + ≤8 轮 (user,assistant) pairs + current`，cap 256（与 v3a 训练的 extractor prompt 同构；空 system → v3a 固定 `SYS_HARNESS`；非空 → 调用方 system，OOD caveat）。取 `z_cur=h[P-1]`、`z_ctx=mean(h[:P-1])` → light_cur/light_hist → `run6.step` 单 tick → `h_unit` 768 → ridge wcoef → clamp → c/z。
  - 成功：`{"ok":True,"c":float,"z":float,"h_norm":float,"c_raw":float,"prompt_tokens":int,"kept_history_turns":int,"dropped_history_turns":int,"current_truncated":bool,"system_source":"default_v3a"|"caller","elapsed_s":float,"error":None,"enabled":True}`。
  - 失败（`disabled` / `assets` / `prepare`）：`{"ok":False,"c":None,"z":None,"h_norm":None,"error":str,"reason":str,"enabled":bool}`；`fallback_on_error=True` 不抛异常。
- `begin() -> None`：用**最近一次成功 prepare** 的 c/h 在 `model.model.layers[12]`、`[16]` 装 FiLM forward hooks（残差 `h + β·(h⊙γ+b)`，β=.25）；disabled/未 prepare/失败/不 ready → **不装 hooks（base 透传）**。`end() -> None`：摘 hooks（幂等；finally 安全）。`active()`：contextmanager；退出必摘（含异常）。`prepare` 若发现 hooks active 会先 `end()`（防污染）；`active()` 非重入。
- `info() -> dict`：`enabled, film_applied, hooks_active, hooks, reason, c_last, z_last, h_norm_last, prepare_ok, beta, layers, bottlenecks, params, ckpt, sha256, c_mu/c_sd/clamp, last_error, last_prepare_s, prepare_elapsed_s, device, fallback_on_error, experimental, default_enabled, evidence, human_rating="PENDING"`。`reason`: `not_prepared` / `prepared` / `applied` / `prepare` / `assets` / `disabled`。
- mock/无 Qwen：`MockRuntime`（无 decoder layers）→ 构造不抛（fallback_on_error=True），`_ready=False`，`prepare` → `ok=False, reason="assets"`（`error` 含原因），`begin` 不装 hooks，`film_applied=False`；或 `enabled=False` → `prepare` 立即 `ok=False, reason="disabled"`（**不 forward**）。**绝不触发 Qwen 加载**（只使用传入对象）。
- 兼容 `QwenRuntime`（AutoModelForCausalLM bf16 cuda；`rt.generate` 走 `inputs_embeds` 时 hooks 仍生效——真实短测已验证）。

## 3) 真实 Qwen 短测（18:10；单 Qwen；`product QwenRuntime`；`D:\models\qwen3.5-2b-official`）
- 加载：`QwenRuntime` 6.4–8.2s（既有 runtime，非本模块加载）；`SlowFilmTone` 构造成本可忽略（CPU 载入 film/run6/calib + SHA，~sub-second）。
- **prepare 对齐 v3a 参考值**（prompt 0/4/14；历史来自 labeled_val 原题、默认 SYS_HARNESS）：
  - `[0]` **c=3.6239（ref 3.6239）z=−0.4423（ref −0.4423）**，h_norm 1.0000，prompt 124 tok，kept 1，**0.421s**（首次含预热）；
  - `[4]` **c=3.0393（ref 3.0393）z=−1.1937（ref −1.1937）**，132 tok，**0.108s**；
  - `[14]` **c=5.1132（ref 5.1132）z=1.4720（ref 1.4720）**，140 tok，**0.130s**。
  - → 特征/prompt/run6/ridge/clamp 与 exp31 v3a 完全一致（c/z 到 4 位小数一致）。
- **hooks 生效（同 prompt 146 tok、seed=123、max_new=64、产品 rt.generate under no_grad）**：
  - base：117 字、2.88s；film（`tone.begin()` 后）：112 字、2.65s；**输出不同**；`begin()` 后 `info`: `film_applied=True, hooks_active=True, reason="applied", hooks=[12,16]`；`end()` 后 `film_applied=False, reason="prepared"`。
  - 显存（本进程 `torch.cuda.max_memory_allocated`）：**peak 3.832GB / current 3.784GB**（含已加载 Qwen bf16 ~3.7GB；tone FiLM 参数~3.8MB；run6 在 CPU；**无第二 Qwen**）。
  - 关闭：`enabled=False` → `prepare` 0.000s、`ok=False, reason="disabled"`、无 hooks、`film_applied=False`（base 透传）。
- **opt-in 真实单测**：`SURGE_TEST_REAL_QWEN=1 python -m unittest tests.test_tone_film_v2.RealQwenToneTest -v` → **Ran 1 test in 9.957s — OK**（含加载、prepare、base/film 24-token 生成、assert 输出不同）。
- 说明：以上为“hooks 生效 + 不报错 + 显存/耗时”运行时验证，不是质量/产品成功验证；质量证据见 exp31 v3a 16 题双 judge（B 无明显负面；A slow 仅边界信号；非人评）。

## 4) 单元测试（无 Qwen；`tests/test_tone_film_v2.py`；18:11–18:12）
- `python -m unittest tests.test_tone_film_v2 -v`：**Ran 19 tests in ~5.7s — OK (skipped=1)**（18 pass；真实 Qwen 测试默认 skip，需 `SURGE_TEST_REAL_QWEN=1`）。
- 覆盖：prompt builder（≤8 轮、cap256、caller/default system、unpaired/leading assistant）、light features 确定性、MANIFEST SHA/预算（85MB<200MB、无 Qwen 权重）、prepare 单 forward/返回键/c-z 公式/确定性、`system=` 别名、hooks 仅从 L12/L16 起生效 + `end` 幂等、`active()` 异常清理、未 prepare 不装 hooks、prepare 时清旧 hooks、clamp 上下界、disabled 不 forward、prepare 异常 fallback、`fallback_on_error=False` 抛错、缺失 assets fallback、无 layers mock 回退、非法 beta/enabled。
- 既有 `tests.test_config`（2 tests）回归 OK；未改其它 tests。

## 5) 已知限制/注意
- **v3a 质量边界**：16 题/单 seed/双 LLM judge（非人评）；B（无明显负面）成立、C 小幅正、A slow 参与仅边界信号（GLM slow−zero +.188 [−.010,.385] 3/13/0；slow≈high；**不满足严格 CI>0**）；不称稳定净增益/产品成功/像人；**人评 100–150×3 缺位**；待多 seed/32+ 题。
- **OOD**：`system_prompt` 非空会改变 slow hidden/c（v3a 用固定 extractor `SYS_HARNESS` 校准）；若产品 system 与 v3a 差异大，c 分布可能漂移（仍 clamp 到 train 范围）；默认空即复现 v3a。历史/current 超 256 截断；慢状态只用最近 ≤8 对；c 为 cached train 标度。
- **thread/并发**：hooks 是进程内装饰在该 model 的模块上；同一 model 不要并发 `active()`（非重入；`begin()` 会先 end；engine 每轮串行即可）。`rt.generate` 需调用方 `torch.no_grad()`（产品契约）；`prepare` 自身 no_grad。
- **不启用 CFG/c-dropout**（v3b 未采纳）；不扩参；不训练 Qwen；不触 fast/召回/UI；不读 test。
- **fallback**：任何异常 → 不装 hooks、base 透传，记录 `info()["last_error"]/reason`；可选 fallback 策略（base / explicit_warm / behavior3）由 engine 决定。
- **默认 off**：`MODULE_DEFAULT_ENABLED=False`；需 engine/实验 flag 显式 `enabled=True`；产品默认不改（本模块不改 CLI/config/app）。
- **未做**：多 seed/多题重测、人评、产品端到端（engine/app 集成由 product-integrator）、打包/开源。

---

## 6) 纯弦 prompt 兼容（用户 18:35：“快慢两根弦涨落都打开（直接2），并且纯弦当上下文”；18:39–18:42 实测）
**结论：生成改用纯弦 prompt 后，slow+FiLM v3a 仍可用、无需改接口/权重；`prepare` 与生成 prompt 已解耦——`prepare` 仍必须传完整对话历史（不是纯弦 prompt 里的内容）。**
- **生成 prompt（纯弦上下文）**：静态 humanlike system（`surge_string_v2.config.DEFAULT_SYSTEM_PROMPT`/`cfg.system_prompt`）+ fast 弦召回 `【记忆】` 块 + 当前用户消息；**不放最近 2–4 轮原文**（由 engine 负责构造；本模块不读生成 prompt）。
- **slow+FiLM 侧（本模块）**：engine 仍按原方式调用
  `tone.prepare(history=records_to_messages(self.history), current=user_text, system_prompt="")`
  → 本模块自行用 **v3a extractor prompt**（`SYS_HARNESS` + ≤8 轮 history pairs + current，cap256）对**同一 Qwen** 做一次 no_grad forward → `z_cur/z_ctx` → light → run6 → ridge → clamp → c/z；**与生成 prompt 完全无关**。`begin()` 只在生成 forward 上装 L12+L16 hooks；hooks 不读 prompt，因此纯弦 prompt 下照常生效。**注意：不要给 `prepare` 传纯弦最近的 2–4 轮/仅 current（会改变慢状态分布/OOD）；也不要把纯弦静态 humanlike system 传给 `prepare` 的 `system_prompt`（v3a 校准用固定 SYS_HARNESS；保持 `system_prompt=""`）。`resolved_tone_extractor_system(cfg)` 默认 "" 正确。**
- **真实 Qwen 短测（18:39；单 Qwen；`product QwenRuntime` + 真实 `FastRecall` f1d+lexical；无第二 Qwen）**：
  * 历史 2 轮（用户“林晓/29岁/杭州设计/加班压力”）+ current“你还记得我叫什么、今年多大、住在哪吗？”；fast 块 **`【记忆】- 用户今年29岁。 - 用户叫林晓。`**；纯弦 prompt = 静态 system + 该块 + current：**252 tokens；`raw_history_in_prompt=False`；`block_in_prompt=True`；`static_sys_in_prompt=True`**。
  * `prepare(history=2 轮完整历史, current, system_prompt="")`：**ok=True；c=2.8068；z=−1.4925；h_norm=1.0000；kept_history_turns=2；prompt_tokens=156；0.431s**（首次含预热；暖态重复 0.114s；此前 tone0 暖态 0.108–0.130s）。
  * 纯弦 prompt 下同 seed=123、max_new=64：**base 38 字 / 1.40s；film 59 字 / 1.77s；输出不同**；`begin()` 后 `film_applied=True, hooks_active=True, reason="applied", hooks=[12,16]`；`end()` 后 `film_applied=False, reason="prepared"`。
  * 参考对齐（纯弦测试后再算）：tone prompt0 **c=3.6239（ref 3.6239）、z=−0.4423（ref −0.4423）** → prepare 仍与 v3a 参考精确一致、未被生成 prompt 影响。
  * 显存：本进程 **peak 3.861GB / current 3.785GB**（含已加载 Qwen bf16 ~3.7GB；无第二 Qwen）；Qwen 加载 6.0s（既有 runtime）。Qwen 用完释放（测试后 GPU 基线 ~1.4GB、无本模块/Qwen 进程）。
  * **诚实提示（非质量结论）**：这是**单题/单 seed** 的 runtime 生效验证，不是质量评估；该例 film 对“住在哪”的回答更绕（“住的地方，你心里清楚就好…我记不住太多事”），base 则直接说“关于住处，我记不清了”——提示记忆类问题下 FiLM 可能改变内容口吻/事实表达，**需产品侧内容监控与人评**；若在意，可对“明确事实/记忆问答”类轮次走 base 或 explicit/behavior3 fallback。真实 FastRecall 对无记忆线索的 current 可能返回空块（`no_facts`，既有 fast 行为）；纯弦 prompt 只有静态 system+current 时 hooks 仍生效（仅为提示/上下文更少；见 18:39 第一次无块实测：base 61 字/1.86s vs film 99 字/2.41s，输出不同）。
- **单测**：`test_pure_string_prompt_with_history_prepare`（fake：prepare 用完整历史、纯弦 prompt 不含历史原文/更短、hooks 仍改 hidden、prepare 复现同 c、空历史差异）；`RealQwenToneTest.test_real_qwen_pure_string_prompt_compat`（opt-in 真 Qwen：真实 FastRecall 块 + 纯弦 prompt + prepare(history) + base vs film 不同）。**当前单测数见 §8（加入 runtime beta 用例后：默认 24 tests；opt-in real 2 tests）**；`SURGE_TEST_REAL_QWEN=1 ... RealQwenToneTest` 见 §8 复跑记录。

## 7) 慢弦的两路角色（同源对话、不同读出；**不要混称同一个 c/h**）
用户 18:35 决定“快慢两根弦涨落都打开（直接2），纯弦当上下文”后，slow 在产品里有**两条并行、互不替代**的通路：

| 通路 | 负责模块 | slow 读出 | 作用对象 | 状态 |
|---|---|---|---|---|
| ① 语气/关系（slow+FiLM v3a） | **本模块 `tone_film.py`**（slow-scale） | **run6** 读出：`h_slow` 768（run6 `run_cur_only`，消息级 slow encoder）→ ridge → `c_slow`（cached-train 暖度标度）→ `z=(c−μ)/σ`；FiLM 条件 `[z, h_slow]` | 生成时 L12+L16 FiLM 残差（β=.25）→ 语气/关系调制；**不碰 fast 召回/场/内容** | 实验档候选；**默认 off**；B 无明显负面；A slow 参与仅边界信号（不严格 CI>0）；人评 PENDING；待多 seed/32+ 题/人评 |
| ② 慢弦涨落/`slow_mod` → 快弦 | **`CoupledStringRuntime`**（fast-scale-v2 交付；**不在本模块/本文件范围**） | **P1 `SlowBlackbox`**（12×64=768 慢状态/涨落；`slow_mod` 6 标量：`gain_a, noise_amp, med_I, attention_temp, swap_rate, trigger_bias`） | 快弦场/召回/节奏（涨落、注意力、触发/swap 等；由 `CoupledStringRuntime` 负责；本轮“两根弦涨落都打开”） | 由 fast-scale-v2 实现/验证；本模块不读写其状态 |
| ③ fast 内容弦（纯弦上下文） | **`fast_recall.py`**（fast-scale-v2；F1d/F2a/hybrid） | 无 slow | 从对话历史/current 召回 `【记忆】` 事实块 → 纯弦 prompt（静态 system + `【记忆】` + current） | 只给内容；**不驱动语气/FiLM**；缺资产/无事实时可为空块/fallback（既有） |
- **同源但不同读出**：①与②都从同一份对话/消息事件演化/抽取，但**不是同一个量**：
  * ① 的 `h_slow/c` 是 **run6（P2 训练的消息级 slow encoder + ridge 标定）** 的输出；c 是 1 维暖度标度（μ=3.968/σ=.778/clamp [0.404,6.587]），`h_slow` 768 仅用于 FiLM 条件；v3a 训练/校准/评测全部基于此读出。
  * ② 的慢状态是 **P1 `SlowBlackbox`**（12 通道×64、多 τ、惯性/涨落/自主 tick；`slow_mod` 6 标量映射到快弦参数）；其 h/涨落与 run6 `h_slow` 分布/尺度/语义不同；**没有**“同一 c”或“同一 h”的对应关系。
  * 因此：`slow_mod`/P1 状态 **不喂给** FiLM；FiLM 的 c/z **不喂给** `CoupledStringRuntime`；两者各自记录、各自 fallback；不要把 `slow_mod` 的 6 标量或 P1 h 当成 FiLM 的 c/z（反之亦然）。引擎日志中请分别记 `slow_film.*`（本模块 c/z/FiLM）与 `coupled_string.*`/`slow_mod`（②）。
- **是否支持把 P1 slow 状态接 FiLM？** **不支持，本轮也不临时接。** 原因：v3a FiLM 的输入 `[z, h_slow]` 与权重的训练分布来自 run6 读出 + cached-train c 标定；P1 `SlowBlackbox` 的 h/slow_mod 未参与训练、维度/尺度/动态不同（OOD）；临时拼接会破坏 c 校准（z 越界/无意义）且无训练/验证证据，可能引入明显负面，违背“negative not obvious”门槛。**保持 v3a 原样（run6→c/z→FiLM）**；若未来要接 P1→FiLM：需单独预注册、P1 状态→FiLM 条件重新训练/校准、双 judge+guard+人评验证（新研究，不在本轮；且不得与 ② 的慢弦涨落读出混用同一组权重/阈值）。
- **旧 `slow→fast` 直接耦合**（`slow_mod` 六量/soft prefix/hard token 等旧实验路径）仍 **DORMANT/NOT ENABLED**（不删除）；本轮②由 `CoupledStringRuntime` 承担，属于 fast-scale-v2 的新实现，不是旧 `slow→fast` 的自动恢复。
- **纯弦 prompt 与两路的关系**：纯弦 prompt 只改变**生成时上下文**（fast 块 + current，无最近原文）；① 的 `prepare(history=完整历史)` 仍按原样算 c/z（本文件 §6 实测）；② 的慢弦涨落由 `CoupledStringRuntime` 依据其自身状态/时序推进（不因纯弦 prompt 改变 c）；fast 块只提供内容，不参与①的 c 或②的 slow_mod 计算。

## 8) 慢弦三路读出/连接 + 运行时可变 β（用户 18:44：“机制完整最高优先：持续思考=涨落 + 闭环自我调节”；18:42–18:45 实现/实测）
### 8.1 三路读出/连接（**同源对话，但三个量不是同一个 c/h；不混称、不互相替代**）
| # | 读出（来源） | 传递 | 负责 | 作用/边界 |
|---|---|---|---|---|
| ① 持久慢弦 → 快弦 | **P1 `SlowBlackbox`** 持久态/涨落（12×64；`slow_mod` 6 标量） | `slow_mod`/涨落 → 快弦场/节奏（`CoupledStringRuntime`；含快→慢反馈/闭环由 coupled runtime 负责） | **fast-scale-v2**（`CoupledStringRuntime`，不在本模块） | “快慢两根弦涨落都打开（直接2）”；本模块不读写其状态；旧 `slow→fast` 仍 DORMANT |
| ② 慢状态 → FiLM **方向** | **run6**：`h_slow` 768 → ridge → `c_slow` → `z=(c−μ)/σ`；`prepare(history=完整历史, current, system_prompt="")` | `[z, h_slow]` → L12/L16 FiLM 条件（**方向**：暖度/语气往哪调） | **本模块 v3a**（`tone_film.py`） | 与生成 prompt 无关（纯弦 prompt 兼容）；v3a 原样、无训练/扩参；默认 β=.25 |
| ③ 持久慢弦 → FiLM **强度**（新小耦合，experimental） | **P1 持久慢弦状态**（`CoupledStringRuntime` 侧持有的 slow 状态/信号；product 计算 `signal`） | product：`beta_eff = base_beta * clip(1 + slow_tone_gain * signal, 0.75, 1.25)` → `begin(beta=beta_eff)` / `set_beta(beta_eff)` / `active(beta=beta_eff)` | product/coupled runtime 算 `beta_eff`；**本模块只接受标量 β 并调 FiLM 残差强度** | 只改**强度**（幅度），不改方向/条件；`slow_tone_gain` 默认 small、**可为 0**；`slow_tone_gain=0` → β_eff=base_beta=.25 → **严格原 v3a 行为**；无新权重/无训练/无第二 Qwen |
- **P1 slow 不直接替代 run6 c 喂 FiLM**：方向（`c/z/h_slow`）仍由 run6+prepare 给出；P1 持久态只通过 ③ 的标量 `signal` 调 `β_eff`；P1 的 h/6 标量与 run6 c/h **不是同一 c**；不得把 P1 状态当 c/z/h_slow 传入 `prepare`/FiLM（未训练/OOD）；也不得把 run6 c 当 `slow_mod` 喂 coupled runtime。
- **快→慢反馈/闭环**：由 `CoupledStringRuntime`（fast-scale-v2）负责（慢涨落调制快弦、快弦状态回馈慢状态等）；本模块不参与反馈、不持有 P1 状态；本模块的 `β_eff` 是 product 从持久 slow 状态算出的**每轮标量**，不改变 FiLM 权重/方向，也不写回 slow 状态（无耦合副作用）。
- **默认/关**：`slow_tone_gain` 默认 small（product 配置；app-builder/integrator 决定初值，建议先从 0 或 ≤0.1 起步）；`slow_tone_gain=0` → 原 β=.25；`slow_tone_signal` 不可用/异常 → `beta_eff=base_beta`（product fallback）；模块 `beta` 默认 .25、`MODULE_DEFAULT_ENABLED=False` 不变；不改变 fast/召回/UI/engine。
### 8.2 运行时可变 β 接口（`tone_film.py`；向后兼容）
- `SlowFilmTone(beta=0.25)`：`self.beta` 仍存在（base/default）；`info()["beta"]` 返回 base；新增 `info()["beta_eff"]`（当前/最近有效值）、`beta_ckpt`（.25）、`beta_range`（[0,2]）、`beta_modulation` 说明；`prepare` 不变（仍算 run6 c/z，不受 β 影响）。
- `set_beta(beta: float) -> float`：运行时改 base/default β（校验有限数∈[0,2]，否则 TypeError/ValueError）；下次 `begin()` 生效；**若 hooks 当前 active，hook 每次 forward 读取 `_beta_eff` → 立即生效**；返回校验后的 β。
- `begin(beta: float | None = None) -> None`：`beta=None` → 用当前 `self.beta`（默认 .25，原 `begin()` 调用零变化）；`begin(beta=β_eff)` → 仅本次有效（不改 `self.beta`；校验∈[0,2]；无效值先 `end()` 不留 hooks）；`end()` 仍幂等；`active(beta: float | None = None)`（`with tone.active(beta=β_eff):`；`active()` 无参不变）；`__enter__` 仍 `begin()`。
- 残差公式不变：`h' = h + β_eff · (h⊙γ(cond) + δ(cond))`（L12、L16）；`β=0` → 恒等（base 透传，hooks 仍装/仅强度 0）；`β=.25` → 与改前逐位一致（单测 allclose 1e-6；fake 模型下精确）；`β` 越大残差越大（单测 d(.5)>1.5×d(.25)）；无新参数（仍 942,464）/无训练/无第二 Qwen。
- **product 用法示例**（integrator/app-builder）：
  ```python
  beta_eff = base_beta * max(0.75, min(1.25, 1.0 + slow_tone_gain * slow_tone_signal))  # signal from persistent slow state; gain small or 0
  tone.begin(beta=beta_eff)   # 或 with tone.active(beta=beta_eff): rt.generate(...)
  # 或 tone.set_beta(beta_eff); tone.begin()
  ```
  日志：`info()["beta"]`（base）与 `info()["beta_eff"]`（生效值）都记；`slow_tone_gain=0` 时两者 .25。
### 8.3 实测/测试（18:42–18:45）
- **真实 Qwen 短测（18:42；单 Qwen；纯弦 prompt 252 tok + `【记忆】- 用户今年29岁。 - 用户叫林晓。`；prepare c=2.8068/z=−1.4925）**：同 seed=123、max_new=64：**base 38 字/1.48s；β=.25 59 字/1.84s；β=.30 33 字/1.25s；β=.45 36 字/1.38s**；两两输出不同（base≠.25、.25≠.30、.25≠.45）；`begin()`/`begin(beta=.30)`/`begin(beta=.45)` 期间 `info`: `beta=0.25`、`beta_eff=.25/.30/.45`、`film_applied=True`；`end()` 后 `film_applied=False`、`beta=0.25`、`beta_eff=.45`（最近有效值；下次 `begin()` 回 .25）；peak **3.843GB**/current 3.785GB（无第二 Qwen）；Qwen 加载 6.3s（既有 runtime）。
  * 说明：β=.30 是公式示例（`gain=.2, signal=+1 → .25*1.2=.30`）；β=.45 超出 clip（.1875–.3125，base .25）仅用于验证“β 变化确实改变输出”；实际 product clip 后 β_eff 范围 [.1875,.3125]（base .25）。单题/单 seed 仅证 β 生效；**非质量结论**；示例中不同 β 会改变长度/措辞（memory 问答类内容仍建议监控/人评；必要时 base fallback）；未发现 β=0/异常时崩坏（Beta=0 单测恒等）。
- **单测（fake 模型；默认不加载 Qwen）**：`python -m unittest tests.test_tone_film_v2` → **24 tests — OK (skipped=2)**（22 pass + 2 opt-in skip；~7.1s）。新增：`test_runtime_beta_scales_residual_and_info`（β=.25 默认=原结果 allclose；β=.5 残差 >1.5×β=.25；β=0 恒等；`set_beta(.4)` 后 `begin()` 用 .4、info beta/beta_eff 对；恢复 .25 逐位一致）；`test_beta_validation_and_set_beta_live_update`（非法 β 抛错且不留 hooks；active 中 `set_beta(.5)` 实时改残差）；`test_slow_tone_gain_formula_and_active_beta`（gain=0→.25；gain=.2/signal=±1→.30/.20；clip→.3125/.1875；`active(beta=β_eff)` info 对；gain=0 与 plain begin() allclose）。opt-in real：`SURGE_TEST_REAL_QWEN=1 ... RealQwenToneTest`（full-history + pure-string 两例；本轮 β 改动后复跑结果见交付消息；纯弦 prompt 下 FiLM 仍 applied）。
- **改动范围**：仅 `tone_film.py`（+docstring/β 接口/info）、`tests/test_tone_film_v2.py`、本文件；未改 engine/app/其它模块；未训 Qwen/未读 test/未扩参；Qwen 用完释放。
