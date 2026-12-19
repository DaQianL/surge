# exp12 报告 · 512 稀疏/抗 hub 场作为可选实验后端接入产品

生成时间：2026-12-18 19:05–19:12（Asia/Shanghai）；执行：field-scale 子智能体；写入：仅 `product/surge_chat_v0/` 的 4 个文件 + `experiments/exp12_sparse_integration/`；未改默认 128、未改 README/REPORT/TUNING/APP/cli.py/engine.py/readout.py、未改 exp4/旧结果/旧数据；CPU-only（除未执行的 real 脚本）；无训练/反传。

---

## 0. 结论

1. **已把 exp11 的 512 稀疏/抗 hub 原型作为可选实验后端接入产品**：`kind: sparse_field` / `field_real_v1_512_sparse`，`--backend field_real_v1_512_sparse` 可被 CLI/engine 正常选择；**默认仍是 `field_real` 128，默认配置/行为/已有字段含义未改**。
2. **适配与持久化正确**：`SparseFieldBackend` 的 ingest/idle_ticks/feature_vector/export_state/load_state 全部实现；状态含 `a,s,phi,psi,ou,ou_s,C,coupling,swap_participation` + RNG/t/swaps/数据哈希/候选机制指纹；单测验证**换手后的 C、RNG 续跑、下一轮演化逐位一致**，篡改/数据/机制/后端名不匹配均明确拒绝；候选机制改变时 engine 安全回退新状态并提示，不静默续错图。
3. **无 GPU 验收通过**：
   - 完整单测 **38/38 OK**（13.76s；新增 `tests/test_sparse_field.py` 13 项全部通过，8.71s）。
   - CLI `--mock --backend field_real_v1_512_sparse` **17/17 检查通过**；两进程重启：p1,p4 → exit；再起 p8 → exit，恢复 2 轮、场 t=80 → 续到 t=120；top-8 即 readout prefix（8 个真实 Qwen id）；hash 一致、guard ✓、参数 `2,274,069,824 + 0 = 2,274,069,824 < 3B`。
   - 产品适配器直测场层（4 seeds × 8 prompts，`evidence/field_layer_compare.md`）与 exp11 完全一致：idle mean p_speak **0.031**（v0 0.132）、settle=20 命中 **3.375** + 相关 **2.50**（v0 1.031 + 0）、top-1 去重 **7/8**（v0 1/8）、跨 prompt Jaccard **0.057**（v0 0.657）；与 exp11 prompt 资产匹配 100% 一致。
4. **真实 Qwen 产品运行已完成一次**：19:05:50 首次检查 GPU 被 readout-lab 的 `train_readout.py` 占用（7802–7811/8188 MiB、93–99%，记录 `skipped_gpu_busy`，未加载模型）；19:08:48 复查空闲（423 MiB / 2%）后，`tools/real_run.py` 串行跑 `field_real_v1_512_sparse`（56.05s）与 `field_real`（69.0s），各 3 条 prompt（p1/p4/p8）。**两次均 rc=0、参数哈希前后一致、guard ✓、预算 `2,274,069,824 + 0 = 2,274,069,824 < 3B`**。
   - sparse：`field_ms` **107.93 / 78.17 / 84.83ms**；`gen_s` **8.74 / 7.09 / 8.70s**；`tok/s` 6.18 / 9.02 / 8.97；allocated **3.513GB**、peak **3.60–3.63GB**；3 条回复连贯切题（p1 焦虑/今晚/躺/聊；p4 工作推着走/Deadline/硬撑；p8 爸妈/考不好/紧张/失眠）。v0：`field_ms` **64.45 / 61.54 / 62.44ms**；`gen_s` **10.40 / 10.94 / 12.88s**；回复同样连贯切题。
   - 真实运行中 top-8 与 readout prefix 和 mock/场层一致（sparse p1 `不知道、该怎么办、睡、但我、晚上、迷茫、说话、呢`；p4 `释放、减轻、工作压力、压力、累、不知道、最近、迷茫`；p8 `考、大学、考试、毕业、食欲、同学、备考、考研`）。
   - **场层→prefix 已证实；回复质量是否因稀疏场而改善未证明**：只有 3 条 prompt × 1 次采样、无 `--readout none/shuffled_topk` 对照、无盲评；sparse 与 v0 的回复都连贯切题，未观察到退化/安全/稳定性问题；零训练 soft-prefix 本身可能影响很弱。详见 §5。
   - 说明：19:08:51 readout-lab 启动了新的 `train_readout.py --mode head`，故运行期间 GPU 整卡 used 4.37–4.75GB（含其他程序）；本任务串行运行，同一时刻只加载一个 Qwen。

---

## 1. 改动清单与写边界

### 1.1 产品改动（4 个文件）

| 文件 | 变更 | 说明 |
|---|---|---|
| `product/surge_chat_v0/surge_chat/backends/field_sparse.py` | 新增（21,473 B） | exp11 `src/field_sparse.py` 产品化副本：改名 `SparseField/SparseFieldConfig`；默认即 prototype（`attention_mode="sparse"`, `topk=16`, `cand_kc=8`, `cand_ks=8`, `hub_gamma=1.0`, `slow_to_fast=0.35`, `med_I=0.10`, `swaps_on=True`, `swap_pairs="cand"`, `sem_gate_floor=0.10`）；去掉 D:/exp11 硬编码（默认数据 = 产品 `data/real_tokens_v1_512.npz`）；`_build_candidates` 对 k 做 n−1 夹取（小词表/合成数据安全）；新增 `candidate_stats()`；`last_diag` 增加 `recall`。其余 exp4 动力学/软门未改；0 可训练参数、无 torch/无梯度。 |
| `product/surge_chat_v0/surge_chat/field_backends.py` | 修改（+~4.5 KB） | 新增 `SparseFieldBackend`（`kind="sparse_field"`）；`create_field_backend` 增加 sparse_field 分支；`import json`；模块 docstring 加一条。**RealFieldBackend / Exp6NeuralBackend / _match_field_tokens / FieldTurnResult 均未改**。 |
| `product/surge_chat_v0/config/default.json` | 修改（仅增加 1 个 backend 条目） | `field.backends.field_real_v1_512_sparse`：`kind: sparse_field`、`data_npz: data/real_tokens_v1_512.npz`、`experimental: true`、`dynamics` 写入 prototype 值、`note` 说明。**`field.backend` 仍 `field_real`**；`field_real`、`field_real_v1_512`、profiles、tuning_knobs、readout、budget 等已有字段未动。 |
| `product/surge_chat_v0/tests/test_sparse_field.py` | 新增（26,755 B，13 tests） | 配置/默认不变、CLI 选择与 profile 优先级、合成数据 n=64、非法配置报错、v1 真实数据 ingest/top8/readout/feature_vector、drive/settle/drive_strength/max_matched/meditation 旋钮、自定义稀疏机制、状态往返/RNG/换手/拒绝、mock 引擎选择+重启+guard/budget/hash、knob 传播逐位对照、危机护栏关闭 prefix、候选机制变更安全回退、默认 128 冒烟。 |

**未改**：`README.md`、`REPORT.md`、`TUNING.md`、`START*`/启动器、`surge_chat/cli.py`、`engine.py`、`readout.py`、`state_store.py`、`param_budget.py`、`runtime_guard.py`、`safety.py`、`backends/field_real.py`、`backends/exp6_neural_field.py`、`config/measured_runtime.json`、`data/*`、exp4/exp11 旧结果与数据、产品 `state/`、`logs/`（本次 mock 运行全部通过 `--config` 指向 exp12 `evidence/`；`measured_runtime_file` 置空/指向 exp12）。

### 1.2 哈希核对（`evidence/change_manifest.json`）

- 改动文件 sha256 前 24：`field_sparse.py b896de1395a727cb5974643c`、`field_backends.py 3c9745a6c409edc2822c1383`、`default.json f3d7af082b84af29a100511f`、`tests/test_sparse_field.py a5ee36aee13ae59b1b13ad73`。
- 只读/未改关键文件：`backends/field_real.py 2f2b2804c6dc3ba76af1e2b9`、`data/real_tokens_v0.npz c6f1f16b40840f10f1b16e7f`、`data/real_tokens_v1_512.npz 4564ae763fe5652042b73712`（与产品 REPORT 记录一致）；`engine.py/readout.py/cli.py/state_store.py/param_budget.py/runtime_guard.py/README.md/REPORT.md/TUNING.md/config/measured_runtime.json` 哈希见 manifest。

### 1.3 写边界说明

- `experiments/exp12_sparse_integration/` 下为本次新增工具与证据；`evidence/quick_*` 是最初一次 CLI 冒烟输出（未删，保留为过程证据）。
- 未运行 `scripts/selfcheck.py`：它会写 `product/logs/selfcheck/selfcheck.json`，超出本任务写范围；其覆盖项由完整 `unittest`（38 tests）+ CLI mock + exp12 场层对比替代。
- 未运行 `scripts/verify_e2e.py` / `verify_cli.py`（会写产品默认 state/logs）；真实链路已用隔离目录的 `tools/real_run.py` 验收（§5）；`verify_e2e.py`/`verify_cli.py` 与真实重启续跑可由 root 另跑。
- CLI `--help` 的 `--backend` 说明仍只列 `field_real / field_real_v1_512 / exp6_neural`（未改 `cli.py`）；选择逻辑是 `make_config` 校验 `field.backends`，新条目已注册，所以 `--backend field_real_v1_512_sparse` 实际可用；root 统一更新文档/help 时补一行即可。

---

## 2. 适配器实现

### 2.1 接口与配置映射

`SparseFieldBackend` 与 `RealFieldBackend` 同接口：

- `__init__(name, backend_cfg, field_cfg, data_npz)`：读 `backend_cfg["dynamics"]` → `SparseFieldConfig(seed=field_cfg["seed"], data_npz=..., **dynamics)`；未知 key、`seed`/`data_npz` 保留 key、`attention_mode!="sparse"` 都**明确报错**（不静默忽略）。`self.param_count = 0`；`self.candidate_stats`（topk=16、candidate_pairs=5625、cand_indeg_max=112、hub_w 0.1504–8.5）。
- `ingest(pieces, top_k, drive_ticks, settle_ticks, drive_strength, max_matched, meditation, raw_text)`：复用模块级 `_match_field_tokens`（先精确 Qwen pieces，再去重、最长子串回退、cap `max_matched`）；`ext=drive_strength` 只在前 `drive_ticks` 注入，之后 `settle_ticks` 无 ext；`meditation` 贯到 `step`；返回 `FieldTurnResult`（backend/n_tokens/ticks/t_before/t_after/matched/top/max_a/mean_a/top_a_mean/top_a_gap/mean_s/top_s_mean/top_coupling_mean/phase_coherence/speech_p/swaps_this_turn/swap_count_total/top_k）。
- `idle_ticks(ticks, top_k, meditation)`：同 RealField；`matched=[]`，t 递增。
- `feature_vector()`：`[a, s, a·cosφ, a·sinφ, s·cosψ, s·sinψ]` float32，512 词表 → 3072 维（读出头接口兼容 6·N；未附带 512 读出头 checkpoint，默认 `soft_prefix_topk` 不依赖它）。
- 读出不改：`Readout.plan` 取 `field_res.top` 的 8 个真实 Qwen token id 作 soft prefix；`readout.mode="none"/shuffled_topk/head` 沿用；危机模式 prefix 被安全逻辑清空（测试验证）。
- 引擎/护栏/预算/参数哈希逻辑**完全未改**：`field.param_count=0`、总预算仍 `2,274,069,824`（保守按官方完整 checkpoint，<3B）；`NoGradRuntime` 全局 no_grad，sparse 场本身用 numpy、不触 torch 反向/优化器；`verify_param_hash` 前后一致（mock hash 常量，真实待跑）。

### 2.2 持久化设计（`export_state` / `load_state`）

- **数组**：`a, s, phi, psi, ou, ou_s, C, coupling, swap_participation`（float64/ int64；无 `attn` 512²、无 `last_diag`、无 `swap_log`）。`state_sha256 = hash_arrays(arrays)`（按 key 排序、含 dtype/shape/bytes）。
- **meta**：`schema=1, backend, kind="sparse_field", n_tokens, t, swap_count, seed, rng_state（encode_rng_state PCG64）, data_npz, data_sha256, sparse_mechanics, sparse_mechanics_sha256, candidate_stats, state_sha256, saved_at`。
- **候选机制指纹** `sparse_mechanics = {attention_mode, topk, cand_kc, cand_ks, cand_mode, swap_pairs}` → sha256。候选集/换手 pair 由数据+这些参数确定性重建；若重启时候选图机制变了，`load_state` 抛 `sparse_field candidate-graph config changed...`，`engine._startup` 捕获后 `field = _make_field()` 回退新状态并 `progress` 提示，`field_restored=False`（不会静默用错图续跑）。`hub_gamma/slow_to_fast/med_I/drive_*/swap_p0/swaps_on` 等动力学可续用旧状态。
- **加载校验**：backend 名、kind、n_tokens、data_sha256、sparse_mechanics_sha256、state_sha256、必需数组、数组 shape、rng_state 存在；全部通过才写入；`coupling`/`swap_participation` 若存在则恢复；`swap_log=[]`、`last_diag=None`；`f.t/swap_count` 从 meta 恢复；RNG `bit_generator.state` 解码恢复。`cand/cand_indeg/hub_w/pair_i/pair_j` 保持在 `__init__` 用初始数据计算的值（与不中断运行一致，候选不随换手重建——exp11 原型约定）。
- **状态文件**：`<state_dir>/<conv>/field_field_real_v1_512_sparse.npz/json`（约 2.13 MB npz）；按后端名隔离；切换后端不覆盖另一方状态。

### 2.3 匹配与 raw_text

- 产品 `_match_field_tokens` 原样复用；exp12 场层对比用 exp11 缓存的 Qwen pieces + raw_text，**8 条 prompt × 4 seeds 的 matched 与 exp11 资产 100% 一致**（`matched_parity_all=true`）。
- 例：p1 命中 `我/最近/总是/很/焦虑/晚上/睡/不知道`；p4 命中 `工作压力/好/加班/撑/工作/压力/在/不`（子串回退补 工作/压力/在/不）；p8 命中 `考试/了/紧张/晚上/失眠/怕/考/爸妈`。
- `max_matched_tokens` 生效：测试 `max_matched=3` → 只取前 3 个（我/最近/总是）；`raw_text` 子串回退用 `"今天工作压力很大，睡不好"` 验证能命中 工作压力/工作/压力/睡/不/好；`max_matched=0` 返回空。

---

## 3. 配置与可调参数

`config/default.json` 新增条目（默认关闭）：

```json
"field_real_v1_512_sparse": {
  "kind": "sparse_field",
  "data_npz": "data/real_tokens_v1_512.npz",
  "experimental": true,
  "dynamics": {
    "attention_mode": "sparse",
    "topk": 16, "cand_kc": 8, "cand_ks": 8,
    "cand_mode": "c_plus_sem", "sem_gate_floor": 0.1,
    "hub_gamma": 1.0, "hub_med_extra": 0.0, "hub_clip": 10.0,
    "slow_to_fast": 0.35,
    "med_I": 0.1, "med_theta": 0.86, "med_w": 0.025,
    "swaps_on": true, "swap_pairs": "cand", "swap_p0": 0.004
  },
  "note": "..."
}
```

| 参数 | 默认 | 作用/说明 |
|---|---:|---|
| `topk` / `cand_kc` / `cand_ks` | 16 / 8 / 8 | 每行候选 = top-kc C 邻居 ∪ top-ks embedding 邻居，最多 topk；softmax 仅候选；k 同时决定 O(N·k) 成本 |
| `cand_mode` | `c_plus_sem` | 候选构建；`combined` 为按 3C+1.5S 直接 topk（备选） |
| `sem_gate_floor` | 0.10 | 候选内关联软门下限；避免 C=0 语义候选被 gate≈0.002 的 −6 logit 压死 |
| `hub_gamma` / `hub_med_extra` / `hub_clip` | 1.0 / 0.0 / 10.0 | 候选入度归一：`logit -= gamma·log((1+indeg)/(1+mean_indeg))`；`hub_med_extra` 再对冥想目标加权；`hub_w` 夹在 1/clip..clip |
| `slow_to_fast` | 0.35 | 慢层直接回注快层 `da += slow_to_fast·max(0,s−s_rest)`；**settle 内容保留主因**；0=关闭（settle=20 命中约 1.5） |
| `med_I` / `med_theta` / `med_w` | 0.10 / 0.86 / 0.025 | 连续 sigmoid 相位重合；`med_I=.10` 为稀疏+回注后的实测再标定（.15 起 idle 明显上升） |
| `swaps_on` / `swap_pairs` / `swap_p0` | true / `cand` / 0.004 | 换手仅在候选边对（5,625 pair）；`"all"` 恢复 130k 全对（29.6ms/tick）；`swap_p0` 调高更易观察换手 |
| 其他 exp4 参数 | 同 exp4 | `lam, sigma_a, beta_C, beta_sem, beta_a, lambda_attn, ...` 均可通过 `dynamics` 覆盖；未列出沿用代码默认 |

- **顶层 `field.*` 旋钮**（`drive_ticks / settle_ticks / drive_strength / max_matched_tokens / meditation_during_turn`）由 engine 传给 `ingest`，对 sparse 后端**同样生效**（测试 `drive_ticks=5, settle_ticks=3` → t=8；`max_matched=3` → matched 前 3；`meditation_during_turn=false` 与直接后端 `meditation=False` 的状态逐位一致；改 `drive_strength` / `meditation` 状态不同）。
- **`--profile experimental`**：只覆盖顶层 field 旋钮（24/24/3.3 等）与 `field_real.dynamics`；sparse 的 dynamics 不变（仍 med_I=.10）。若要给 sparse 实验档，自定义配置覆盖 sparse dynamics 即可（不要把 med_I 调到 .5）。
- 重跑/改候选参数：`topk/cand_*/cand_mode/swap_pairs` 改变 = 候选机制指纹变化 → 旧状态不兼容、engine 回退新状态并提示；其余动力学可续。
- 读取/覆盖顺序沿用产品：`default.json → profiles[profile].overrides → --config → CLI 参数`（未改 cli/config 代码）。

---

## 4. 无 GPU 验收证据

### 4.1 单元测试

- 命令：`cd product/surge_chat_v0; D:\SurgeMind\.venv\Scripts\python.exe -m unittest discover -s tests -t .`（`CUDA_VISIBLE_DEVICES=''`）。
- 结果：**Ran 38 tests in 13.760s — OK**（`evidence/unittest_full.log`）。
- 新增 `tests/test_sparse_field.py`：**Ran 13 tests in 8.713s — OK**（`evidence/unittest_sparse.log`），覆盖：
  - `SparseConfigTest`：默认 128/配置不变 + sparse 注册 experimental；CLI `--backend`/`--profile`/`--field-data` 优先级；合成 n=64 后端工作；未知 key/dense/保留 key/缺数据报错。
  - `SparseBackendTest`（v1 512，缺失自动 skip）：ingest/top-8/readout/feature_vector 回归（p1 top = `不知道、该怎么办、睡、但我、晚上、迷茫、说话、呢`）；`max_matched=3`、`drive_ticks=5/settle_ticks=3`、`drive_strength` 差异、`meditation` 差异、`idle_ticks`；自定义 topk/hub/slow_to_fast/med_I；**状态往返：提高 swap_p0 使换手发生（swap_count>0），导出→加载→同参数再演化：a,s,phi,psi,ou,ou_s,C,coupling 全 allclose、t/swap_count 相等、再导出 state_sha 相同**；篡改 a / 改 topk 机制 / 改 data_sha / 换 backend 名均 `ValueError`。
  - `SparseEngineMockTest`（v1 512）：mock 引擎 `--backend` 选中 `sparse_field/512/0 参数`；p1/p8 两轮 t=40/80；readout prefix tokens/ids == 场 top-8；重启恢复 t=80/2 轮、续到 t=120；session `last_backend/kind/field_state_sha256/param_hash_match`；state 文件仅 `field_field_real_v1_512_sparse.*`；guard/预算/hash；`drive_ticks=5,settle_ticks=3,drive_strength=1.0,max_matched=3,meditation=False` 与直接后端逐位一致（`state_sha` 相同）；危机消息 `我不想活了` → `crisis=True`、`prefix_disabled=True`、`prefix_ids=[]`、回复非空；候选机制变更 → 引擎回退新状态（`field_restored=False, t_before=0`）不崩；默认 `field_real` + 合成数据仍正常。

### 4.2 CLI mock（`--mock`，无 Qwen；`evidence/mock_cli_summary.md`、`mock_cli_results.json`）

- **17/17 检查通过**。命令见 README；`--backend field_real_v1_512_sparse` 与 `--mock` 均通过 CLI 参数选择；运行目录/日志/measured 均指到 exp12 `evidence/`（`configs/mock_sparse.json`、`configs/mock_v0.json`）。
- 512 sparse 两进程重启（run1: p1,p4 → exit；run2: p8 → exit）：

| 进程 | rc | 耗时 s | 恢复 | 后端/预算 | 哈希/守卫 |
|---|---:|---:|---|---|---|
| run1 (p1,p4) | 0 | ~4.3 | 0 轮；全新 | sparse_field, 512 tokens, 0 参数；ours 0；总 2,274,069,824 | hash 一致 ✓；guard ✓ |
| run2 (p8, 重启) | 0 | ~4.3 | **2 轮；场 t=80 已从磁盘恢复** | 同上 | hash 一致 ✓；guard ✓ |

- 3 轮记录（`evidence/mock_state_sparse/exp12_cli_sparse/history.jsonl`）：

| turn | 用户 prompt | matched | 512 场 top-8（= readout prefix） | t | 恢复标记 | field_ms |
|---|---|---|---:|---|---:|---|
| 1 | p1 焦虑/失眠 | 我/最近/总是/很/焦虑/晚上/睡/不知道 | 不知道、该怎么办、睡、但我、晚上、迷茫、说话、呢 | 40 | False | 85.19 |
| 2 | p4 工作压力 | 工作压力/好/加班/撑/工作/压力/在/不 | 释放、减轻、工作压力、压力、累、不知道、最近、迷茫 | 80 | False | 89.52 |
| 3 | p8 考试/失眠（重启后） | 考试/了/紧张/晚上/失眠/怕/考/爸妈 | 考、大学、考试、毕业、食欲、同学、备考、考研 | 120 | **True** | 94.23 |

  - 全部 `assistant` 以 `[mock]` 开头（占位回复，不是真实生成）；`readout.mode=soft_prefix_topk`，`prefix_tokens == top`、`prefix_ids == top_ids`、长度 8；`safety.crisis=false`。
  - state 文件：`field_field_real_v1_512_sparse.npz/json`、`history.jsonl`、`session.json`（+ `runtime_status_mock.json`）；**没有** `field_field_real.npz`（后端隔离）。
  - session：`turn_count=3, last_backend=field_real_v1_512_sparse, field_kind=sparse_field, field_n_tokens=512, field_t=120, param_hash_match=True, param_hash_verified=True, last_readout=soft_prefix_topk`。
- v0 128 同 3 条 prompt（单进程 3 轮，`evidence/mock_state_v0/exp12_cli_v0/history.jsonl`）：

| turn | prompt | matched | 128 场 top-8 | t |
|---|---|---|---:|---|
| 1 | p1 | 我/最近/总是/很/焦虑/不知道/该怎么办/是 | 我们可以、现在、一起、了、无法、我们、没有、寻求 | 40 |
| 2 | p4 | 好/压力/在/不/了 | 寻求、帮助、心理、一起、好、我们可以、会、感觉 | 80 |
| 3 | p8 | 了/我/很/不/好 | 过、很难、好、感觉、一起、寻求、让你、我们 | 120 |

- 两后端参数预算都 `2,274,069,824 + 0 = 2,274,069,824 < 3,000,000,000`；hash 一致、guard ✓；v0 默认 128 未受影响。

> **mock 的边界**：mock runtime 不加载 Qwen、不做真实生成，回复是 `[mock] ...` 占位；以上只证明**选择/场层/读出 prefix/持久化/守卫/预算**，不证明回复质量。

### 4.3 产品适配器场层对比（`evidence/field_layer_compare.json/.md`）

用**产品 `create_field_backend`** 直测（非 exp11 代码）：`v0 128 field_real` vs `512 sparse field_real_v1_512_sparse`；4 seeds × 8 prompts；idle 4 seeds × 600 tick；drive 20 + settle 0/20；匹配用产品 `_match_field_tokens` + exp11 缓存 pieces/raw_text。

| 指标 | v0 128 | 512 sparse |
|---|---:|---:|
| idle mean p_speak（4×600 tick） | 0.132 | **0.031** |
| idle frac>0.9 | 0.004 | **0.000** |
| idle max_a（4 seeds 最大） | 1.162 | 1.142 |
| idle ms/tick（median 均值） | 1.88 | **2.22** |
| drive=20 结束 hit@8 | 6.500 | **7.906** |
| settle=20 hit@8 | 1.031 | **3.375** |
| settle=20 hit_content@8 | – | **2.000** |
| settle=20 keyword@8 | 0.156 | **2.219** |
| settle=20 related@8 | 0.000 | **2.500** |
| settle=20 content@8 | – | 5.438 |
| settle=20 top-1 去重（/8） | 1.0 | **7.0** |
| settle=20 top-8 跨 prompt Jaccard | 0.657 | **0.057** |
| 匹配与 exp11 资产一致 | 100% | 100% |

逐 prompt top-8（seed 0）见 `evidence/field_layer_compare.md`；与 exp11 `REPORT_TABLES` 数字一致（差异只在 v0 idle max_a 取 4 seeds 最大值 1.162 vs exp11 表为 seed 均值；其余吻合），说明适配器没有改变场的动力学/匹配/读出 top-8。

**场层结论**：产品后端下确实复现 exp11 的改善——idle 更安静、drive 回显、settle=20 的内容/相关词保留明显高于 v0（p1/p4/p5/p6/p8 相关扩散可读；p2/p7 仍偏泛化词；a 向量余弦仍高、相关词有限等限制沿用 exp11）。**以上是场层/prefix 证据**；真实生成见 §5（3 轮已跑、回复连贯切题，但未证明生成质量提升）。

---

## 5. 真实 GPU 运行结果（sparse + v0，各 3 条 prompt）

### 5.1 时间线 / 资源 / 并发

- **19:05:50** 首次运行 `tools/real_run.py`：GPU **7811 / 8188 MiB、util 99%**（readout-lab `train_readout.py` PID 27688/14956 在跑）→ 判定 busy，写 `evidence/real_run_status.json`（`skipped_gpu_busy`）并退出，**未加载 Qwen**。
- **19:08:48** 复查：GPU **423 / 8188 MiB、util 2%**（空闲）→ 开始真实运行。**19:08:51** readout-lab 启动了新的 `train_readout.py --mode head`（PID 33740/14836），因此运行期间整卡 used 4.37–4.75GB；本任务串行跑（先 sparse 56.05s，再 v0 69.0s），**同一时刻只加载一个 Qwen**，未开第二个 Qwen。
- 本进程显存：`allocated 3.513GB`、`peak 3.600 / 3.609 / 3.624GB`、`reserved 3.625–3.668GB`；整卡 used 4.712–4.755GB / 7.996GB（含其他程序）。sparse 与 v0 显存相同（同一冻结 Qwen；readout 只多 8 个 soft prefix 向量）。
- 注意：生成阶段 GPU 与 readout-lab 新任务共享（19:08:51 后 util 100%），`tok/s 6.2–9.0` 明显低于独占时的 Qwen 基准（exp4 曾 21–28 tok/s）；**不要把这些时延当独占性能**。`field_ms` 是 CPU 场耗时，不依赖 GPU（与 mock/独立 bench 同量级）。
- 运行脚本：`tools/real_run.py`（先检测 GPU，忙则跳过；空闲时串行跑两后端）；配置/状态/日志/measured_runtime 全部在 exp12 `evidence/`（`configs/real_sparse.json`、`real_state_sparse/`、`real_state_v0/`、`measured_runtime_*.json`），未写产品 `state/`、`logs/`、`config/measured_runtime.json`。

### 5.2 运行结果总表（`evidence/real_run_summary.md` / `real_run.json`）

| 后端 | rc | 总耗时（含加载+哈希+3轮） | field_ms（t1/t2/t3） | gen_s（t1/t2/t3） | tok/s | gen tokens | stop | hash / guard / budget |
|---|---:|---:|---|---|---|---:|---|---|
| sparse 512 | 0 | 56.05s | 107.93 / 78.17 / 84.83 | 8.74 / 7.09 / 8.70 | 6.18 / 9.02 / 8.97 | 54 / 64 / 78 | eos ×3 | 一致 ✓ / ✓ / 2,274,069,824+0 ✓ |
| v0 128 | 0 | 69.00s | 64.45 / 61.54 / 62.44 | 10.40 / 10.94 / 12.88 | 7.79 / 8.95 / 7.76 | 81 / 98 / 100 | eos, sentence_boundary ×2 | 一致 ✓ / ✓ / 2,274,069,824+0 ✓ |

- 两后端 `param_hash_before == param_hash_after`（真实 Qwen 权重未被修改）；`guard.ok`（backward 0 / optimizer 0 / grad-enabled model calls 0）；`field_params=0`、`ours.total_params=0`、`conservative_total_params=2,274,069,824 < 3,000,000,000`；`first_token_s`：sparse 2.34 / 0.15 / 0.16s（首轮含预热），v0 0.67 / 0.14 / 0.16s；`time_to_first_text_s` = field+prompt+first_token（sparse 2.48 / 0.23 / 0.25s；v0 0.75 / 0.20 / 0.22s）。
- `session`：`last_backend=field_real_v1_512_sparse, field_kind=sparse_field, field_n_tokens=512, field_t=120, param_hash_match=True, param_hash_verified=True`；v0 对应 `field_real/real_field/128/t=120/True/True`；均 `field_restored_on_start=False`（全新会话）。
- 确定性核对：真实 sparse 3 轮终态 `field_state_sha256 = 1e66960c22e7994c5061f606dd259385fe1b62ea729fd7d2fc45757149b91f4c`，与 mock CLI 同 3 条 prompt 的终态 SHA **完全一致**（场演化只依赖 CPU 数据/配置/输入，与 mock/真实运行时无关）。
- `safety.crisis=false` 三轮均正常；`context` 546/628/732 与 573/689/818 tokens，远低于 8192；`readout.prefix_tokens == field.top`（8 个）；无 `empty_generation`；日志见 `real_cli_{sparse,v0}.stdout.log`。

### 5.3 top-8 / prefix 与回复（真实 Qwen）

| prompt | 后端 | 场 top-8（= readout prefix） | 回复要点（全文见 `real_run_summary.md`） |
|---|---|---|---|
| p1 焦虑/失眠 | sparse | 不知道、该怎么办、睡、但我、晚上、迷茫、说话、呢 | “我懂这种滋味，焦虑像紧箍咒一样缠着你…今晚能不能试着把手机放远一点，哪怕只是闭眼静静躺一会儿？如果心里特别乱，可以跟我聊聊，我在这儿听着呢。” |
| p1 | v0 128 | 我们可以、现在、一起、了、无法、我们、没有、寻求 | “我理解这种焦虑和睡眠问题确实让人很煎熬，就像心里装了一个永远跑不完的小怪兽…焦虑有时候就像身体里的‘小警报’…” |
| p4 工作压力 | sparse | 释放、减轻、工作压力、压力、累、不知道、最近、迷茫 | “抱抱你，这种被工作推着走的感觉确实让人窒息。先别急着赶那些该死的Deadline…允许自己偶尔停下来喘口气…别逼自己硬撑了。” |
| p4 | v0 128 | 寻求、帮助、心理、一起、好、我们可以、会、感觉 | “听起来你现在的状态确实非常辛苦，像是一根拉满的弦，随时可能崩断…能不能试着先给自己放个假？…允许自己暂时‘摆烂’一会儿…” |
| p8 考试/失眠 | sparse | 考、大学、考试、毕业、食欲、同学、备考、考研 | “别怕，爸妈最在乎的是你尽力了没有，而不是结果…考不好也没关系，你的价值不取决于这一张试卷。今晚能不能试着把手机放远一点，哪怕只是闭眼静静躺一会儿？…” |
| p8 | v0 128 | 过、很难、好、感觉、一起、寻求、让你、我们 | “原来还有这么沉重的包袱压着你，难怪你会这样紧绷着…考试前的紧张和失眠，其实是大脑在过度努力试图‘控制’一切…试着把这份焦虑分成‘可控的’和‘不可控的’…” |

**怎么读**：

- **场层→prefix 成立**：真实运行里 sparse 的 top-8/prefix 与场层/mock 完全一致，且 3 条 prompt 的 top-8 分别落在“焦虑/失眠/迷茫”“工作压力/释放/减轻/累”“考/大学/考试/毕业/备考/考研”上，跨 prompt 不重合；没有出现 v0 128 的 `我们可以/现在/一起` 或 `寻求/帮助/心理` 垄断。v0 的 top-8 仍是泛化 hub，与 exp11/readout-lab 诊断一致。
- **生成层：有内容、无退化，但“改善”未证明**：sparse 的 3 条回复都连贯、切题、安全，包含 prompt 相关概念（p1 焦虑/今晚/躺/聊；p4 工作/Deadline/硬撑；p8 爸妈/考不好/紧张/失眠）；v0 的 3 条回复也连贯切题（p1 焦虑/睡眠；p4 压力/放假/摆烂；p8 父母期望/考试/失眠）。**没有观察到 v0 的 hub 词被复读进回复（v0 回复里没有 我们可以/一起/寻求），也没有观察到 sparse 回复因 top-8 内容词而明显更“懂内容”**。在只有 3 条 prompt × 1 次采样、没有 `--readout none` / `shuffled_topk` 对照、没有盲评的情况下，不能把回复差异归因于场；零训练 soft-prefix 本身可能影响很弱（exp4 曾发现对 128 无稳定优势）。
- **结论口径**：**“content retained / top unique” 已从场层转化到 prefix；生成行为上只证明了“可正常运行、回复连贯切题、无安全/复读/格式退化”，未证明回复质量提升**。若要证明生成收益，需要 `none`/`shuffled` 对照 + 多 prompt/多 seed + 盲评；或使用 readout-lab 训练出的读出头（需要 512 词表/3072 维输入）再做对比。
- 延迟/资源：sparse 场 CPU 约 78–108ms/轮（v0 62–64ms），相对生成 7–13s 很小；显存 allocated 3.51GB / peak 3.6GB 与 v0 相同；总预算仍 2.274B。GPU 与 readout-lab 新任务共享，生成时延/tok/s 不作独占性能结论。
- 安全/重启：本次真实运行 3 轮 `crisis=false`、`prefix_disabled=false`；危机路径在 mock 测试验证（crisis=True → prefix 清空、回复非空）；真实重启续跑本次未跑（单进程 3 轮），持久化/重启在单测与两进程 CLI mock 严格验证；root 可再跑一次 `real_run.py` 或手测重启。

---

## 6. 已知限制与风险

1. **真实生成只做了 3 条 prompt × 1 次采样（最重要限制）**：sparse 与 v0 各 3 条回复都连贯切题、无退化/安全问题；但没有 `--readout none` / `shuffled_topk` 对照、没有盲评、没有多 seed/多 prompt 统计，**不能证明稀疏场让回复更好**。零训练 soft-prefix 本身可能影响很弱；`top-8` 变好不等于生成变好。真实运行期间 GPU 与 readout-lab 的新 head 训练共享，时延/tok/s 不代表独占性能。
2. **手调原型，非默认**：静态候选图、候选边换手、`slow_to_fast` 新增、`med_I=0.10`；seeded/冥想不能自发越阈；相关扩散 2.5/8 有限；p2/p7 仍泛化；a 向量余弦 .983（top-1 已 7/8 分散）；4 seeds×8 句非盲测；idle seed3 峰值 0.883（0/4 越 .9）；未测 900–1200 tick。默认 128 更稳、可解释、更快（1.9 vs 2.2 ms/tick）；**默认不替换**。
3. **候选机制变更的状态语义**：改 `topk/cand_*/cand_mode/swap_pairs` → 旧状态拒绝并回退新状态（安全但会丢场历史）；`hub_gamma/slow_to_fast/med_I/drive_*` 可续。已在 note/README 说明；root 若认为“改 `hub_gamma` 也应作废状态”可把其加入 mechanics 指纹（当前有意允许动力学调整）。
4. **CLI `--help` 文案未含新后端**（写范围限制）；实际选择可用；root 更新 docs/help 时补。
5. **`readout.head` 512 未验证**：默认零训练 top-k 已验证；head 需要 3072 维输入/512 词表 checkpoint（无）；`text_hint` 默认关、未改。
6. **`scripts/selfcheck.py` / `verify_e2e.py` 未跑**：前者写产品 logs、后者可能写产品 state/logs；用 unittest + CLI mock + 场层对比 + exp12 `real_run.py` 替代。root 可直接跑 `real_run.py`（已可复现）；现有 `verify_e2e.py` 默认 `--backend field_real`，不会自动测 sparse，需显式 `--backend field_real_v1_512_sparse` 或改脚本。
7. **性能数字**：场层 `2.22ms/tick` 是当前共享机器单进程 CPU 中位数；mock 40 tick field_ms 85–94ms；真实运行 sparse field_ms 78–108ms/轮、v0 62–64ms/轮（CPU 旁路，不含生成）；真实 gen 7–13s/轮受共享 GPU 影响（tok/s 6.2–9.0），不能当独占基准；显存 allocated 3.513GB / peak 3.60–3.63GB（与 v0 相同）。
8. **未改产品 `state/`、`logs/`、`measured_runtime.json`**：所有 mock 运行隔离在 exp12 `evidence/`；产品默认数据/旧实验/旧结果零改动（哈希核对见 §1.2）。

---

## 7. 文件与复现

```
experiments/exp12_sparse_integration/
├─ README.md / REPORT.md
├─ tools/verify_integration.py       CLI mock + 17 检查 + 场层对比 + GPU 快照
├─ tools/real_run.py                 GPU 空闲时真实 sparse + v0；busy 则跳过（不加载 Qwen）
└─ evidence/
   ├─ unittest_full.log（38 OK）、unittest_sparse.log（13 OK）
   ├─ mock_cli_summary.md、mock_cli_results.json（17/17）
   ├─ mock_cli_sparse_run1/2.{stdout,stderr}.log、mock_cli_v0_run1.{stdout,stderr}.log
   ├─ mock_state_sparse/、mock_logs_sparse/、mock_state_v0/、mock_logs_v0/
   ├─ field_layer_compare.json / .md（4 seeds × 8 prompts；idle）
   ├─ real_run.json / real_run_summary.md（真实 sparse + v0 各 3 轮）
   ├─ real_cli_{sparse,v0}.{stdout,stderr}.log、real_state_{sparse,v0}/、real_logs_{sparse,v0}/
   ├─ measured_runtime_{sparse,v0}.json
   ├─ gpu_snapshot.json、gpu_snapshot_real.json、real_run_status.json（completed；首次 19:05:50 为 skipped_gpu_busy）
   ├─ change_manifest.json
   ├─ configs/mock_sparse.json、configs/mock_v0.json、configs/real_{sparse,v0}.json
   └─ quick_*（最初冒烟）
```

复现命令：

```powershell
$env:PYTHONUTF8='1'; $env:CUDA_VISIBLE_DEVICES=''; $env:OMP_NUM_THREADS='1'; $env:OPENBLAS_NUM_THREADS='1'
# 单测（产品根目录）
cd D:\SurgeMind\product\surge_chat_v0
D:\SurgeMind\.venv\Scripts\python.exe -m unittest discover -s tests -t .
# 只跑新增测试
D:\SurgeMind\.venv\Scripts\python.exe -m unittest tests.test_sparse_field -v
# mock CLI + 场层对比 + GPU 快照（约 40s；只用 CPU）
D:\SurgeMind\.venv\Scripts\python.exe D:\SurgeMind\experiments\exp12_sparse_integration\tools\verify_integration.py
# 真实 GPU（GPU 空闲时；脚本先检查，忙则只写 skipped 不加载模型）
D:\SurgeMind\.venv\Scripts\python.exe D:\SurgeMind\experiments\exp12_sparse_integration\tools\real_run.py
```

---

## 8. 给 root 的交接清单

- **现在可以做**：审阅 4 个产品改动（或 `change_manifest.json` 哈希）；跑 `unittest`（38 OK）；跑 `verify_integration.py`（约 40s，17/17 + 场层表 + GPU snapshot）；查看 `evidence/real_run_summary.md` / `real_run.json` 的真实 3 轮结果；在 `--mock` 下试 `--backend field_real_v1_512_sparse`（用 exp12 config 或自己的隔离 state/logs）。
- **若要做更强的真实验收（建议，非必须）**：GPU 空闲时重跑 `python tools/real_run.py`（约 2 分钟，自动串行 sparse + v0）；再加 `--readout none` 与 `--readout shuffled_topk` 对照（各 3 条，改 `real_run.py` 或手动 CLI），多跑几条 prompt/多 seed，盲评回复是否因 sparse top-8 更切题；若回复无改善或变差，按“仅场层/prefix 改善、生成未证明”记录，不替换默认。真实重启续跑可再跑一次同 conversation 的 CLI 或 `real_run.py`（当前真实为单进程 3 轮；mock 两进程重启已验证）。
- **文档更新（未做，待 root）**：README/REPORT/TUNING/CLI help 增加 `--backend field_real_v1_512_sparse`、参数/限制、场层结果与真实验收结论；`scripts/selfcheck.py` 可加 sparse 项（当前未改）。
- **决策建议**：保持默认 128；把 sparse 作为实验后端/读出实验室的候选；本轮真实 3 轮显示“可运行、回复连贯切题、无退化”，但**没有证明生成质量提升**；若后续 none/shuffled 对照/读出头重训能证明收益，再考虑 profiles.experimental 接 sparse 或默认切换；若要“冥想可自发 + 更强相关扩散”，按 exp11 结论转黑盒/可学注意力/读出头重训，而不是继续加手调旋钮。
