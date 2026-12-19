# exp12 · 把 512 稀疏/抗 hub 场接入产品（可选实验后端）

> 2026-12-18；执行：field-scale 子智能体。目标：把 exp11 `prototype` 作为**可选实验后端**接入 `product/surge_chat_v0`；**默认 128 `field_real` 不变、不替换默认**；新增 `experiments/exp12_sparse_integration/` 报告/证据。
> 结果：**已完成接入 + 无 GPU 全套验收（38/38 单测、CLI mock 17/17、两进程重启往返、产品适配器场层对比与 exp11 一致）+ 真实 Qwen 产品运行（3 条 prompt × sparse/v0，串行各 1 个 Qwen，全部 rc=0、hash 一致、guard ✓、预算 2.274B）**。真实运行中 sparse 场 `field_ms` 78–108ms/轮（v0 62–64ms）、生成 7.1–8.7s（v0 10.4–12.9s）、allocated 3.51GB / peak 3.60–3.63GB；sparse 场 top-8 保持 prompt 内容/相关词（p1 睡/晚上/迷茫；p4 工作压力/释放/减轻；p8 考/大学/考试/毕业/备考/考研），回复连贯且切题；但单样本、无 `--readout none/shuffled` 对照，**只证明“场层→prefix→可正常生成”，未证明回复质量提升**。

## 改了哪些文件

只改以下 4 个产品文件 + 新增 exp12 目录（未改 README/REPORT/TUNING/APP/cli.py/engine.py/readout.py/exp4/旧数据）：

| 文件 | 变更 | sha256 前 24 位 |
|---|---|---|
| `product/surge_chat_v0/surge_chat/backends/field_sparse.py` | **新增**：exp11 `field_sparse.py` 的产品化副本（清理 D:/exp11 硬编码，默认即 prototype：`topk=16, hub_gamma=1.0, slow_to_fast=0.35, med_I=0.10`；`candidate_stats()`；候选 k 的 n-1 夹取） | `b896de1395a727cb5974643c` |
| `product/surge_chat_v0/surge_chat/field_backends.py` | **修改**：新增 `SparseFieldBackend`（`kind="sparse_field"`）与 `create_field_backend` 分支；`import json`；模块 docstring 补一行；**RealFieldBackend/Exp6NeuralBackend 未动** | `3c9745a6c409edc2822c1383` |
| `product/surge_chat_v0/config/default.json` | **修改**：仅在 `field.backends` 增加 `field_real_v1_512_sparse`（`experimental=true`，默认不走）；默认 `field.backend` 仍 `field_real`，`field_real`/`field_real_v1_512`/profiles/tuning_knobs/readout 等已有字段未改 | `f3d7af082b84af29a100511f` |
| `product/surge_chat_v0/tests/test_sparse_field.py` | **新增**：13 个测试（配置、CLI 选择、合成数据、v1 512 真实数据、参数可配、状态/ RNG/换手往返与拒绝、mock 引擎、重启、knobs、危机护栏、候选机制变更回退、默认 128 不变） | `a5ee36aee13ae59b1b13ad73` |

只读/未改关键文件哈希（与产品 REPORT 记录一致）：`backends/field_real.py` `2f2b2804c6dc3ba76af1e2b9`、`data/real_tokens_v0.npz` `c6f1f16b40840f10f1b16e7f`、`data/real_tokens_v1_512.npz` `4564ae763fe5652042b73712`；`engine.py/readout.py/cli.py/state_store.py/param_budget.py/runtime_guard.py/README.md/REPORT.md/TUNING.md/config/measured_runtime.json` 均未改（完整清单见 `evidence/change_manifest.json`）。

## 怎么启动/选择

在 `D:\SurgeMind\product\surge_chat_v0` 下（产品自带 `.venv`）：

```powershell
# 1) 默认 128，行为不变
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m surge_chat

# 2) 选 512 稀疏实验后端（CLI / engine / 启动器透传均可；默认配置已注册）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m surge_chat --backend field_real_v1_512_sparse

# 3) 先离线集成 mock（不加载 Qwen，回复带 [mock]）
D:\SurgeMind\.venv\Scripts\python.exe -X utf8 -m surge_chat --mock --backend field_real_v1_512_sparse
```

- 启动器 `start_surge_chat.ps1` / `.bat` 会把剩余参数透传给 `-m surge_chat`，因此 `--backend field_real_v1_512_sparse` 同样生效（未改启动器；为免写产品默认 `state/`、`logs/`，本次验收均用 `--config` 把运行目录指到 exp12 `evidence/`）。
- `--profile experimental` 仍只改顶层 `field.drive_ticks=24, settle_ticks=24, drive_strength=3.3` 等与 `field_real` dynamics；**不会自动把 sparse 的 `med_I` 改成 0.58**（sparse 自己的 dynamics 独立；要改用 `--config` 或自定义配置覆盖 `field.backends.field_real_v1_512_sparse.dynamics`）。
- 自定义 sparse 参数（任意 JSON，`--config`）示例：

```json
{
  "field": {
    "drive_ticks": 20,
    "settle_ticks": 20,
    "drive_strength": 3.0,
    "max_matched_tokens": 8,
    "meditation_during_turn": true,
    "backends": {
      "field_real_v1_512_sparse": {
        "dynamics": {
          "topk": 16, "cand_kc": 8, "cand_ks": 8,
          "hub_gamma": 1.0, "slow_to_fast": 0.35, "med_I": 0.10
        }
      }
    }
  }
}
```

- 状态文件按后端名隔离：`<state>/<conv>/field_field_real_v1_512_sparse.npz/json`；切回 `--backend field_real` 会恢复 128 自己的状态文件，两个后端的场状态互不覆盖。
- 注意：改 `topk / cand_kc / cand_ks / cand_mode / swap_pairs`（候选图机制）会让旧 sparse 状态**不兼容**：加载时报明确错误，engine 捕获后**回退新状态**并打印提示（不会静默续错图）；改 `hub_gamma / slow_to_fast / med_I / drive_*` 等动力学参数可续用旧状态。

## 验收摘要（细节见 [REPORT.md](REPORT.md)，证据在 `evidence/`）

- **单测**：`unittest discover -s tests` → **38 tests OK**（13.76s；含新增 13 个 sparse 测试 8.71s）；默认 128/其他后端测试全部通过。
- **CLI mock**：`--mock --backend field_real_v1_512_sparse` **17/17 检查通过**；两进程重启（p1,p4 → exit；p8 → exit）恢复 2 轮、场 t=80 → 续到 120；top-8 == readout prefix；hash 一致、guard ✓、参数 `2,274,069,824 + 0 < 3B`。
  - p1 top：`不知道、该怎么办、睡、但我、晚上、迷茫、说话、呢`（v0 128：`我们可以、现在、一起、了、无法、我们、没有、寻求`）
  - p4 top（接续 p1 状态）：`释放、减轻、工作压力、压力、累、不知道、最近、迷茫`（v0：`寻求、帮助、心理、一起、好、我们可以、会、感觉`）
  - p8 top（重启后）：`考、大学、考试、毕业、食欲、同学、备考、考研`（v0：`过、很难、好、感觉、一起、寻求、让你、我们`）
- **产品适配器场层对比**（`evidence/field_layer_compare.md`，4 seeds；与 exp11 完全一致）：idle mean p_speak `.031` vs v0 `.132`、frac>0.9 `0` vs `.004`；settle=20 hit `.3.375` vs `1.031`、hit_content `2.0`、related `2.5` vs `0`、top-1 去重 `7/8` vs `1/8`、跨 prompt Jaccard `.057` vs `.657`；匹配与 exp11 资产 100% 一致。
- **真实 Qwen（已跑一次）**：19:05:50 首次检查 GPU 被占用（7811/8188 MiB、99%，`skipped_gpu_busy`）；19:08:48 复查空闲（423 MiB / 2%），`tools/real_run.py` 串行跑 `field_real_v1_512_sparse`（56.05s）与 `field_real`（69.0s），各 3 条 prompt（p1/p4/p8），**全部 rc=0、参数哈希一致、guard ✓、`2,274,069,824 + 0 < 3B`**；readout-lab 在 19:08:51 起新的 `train_readout.py --mode head`，故 GPU 整卡 used 4.37–4.75GB（本进程 allocated 3.51GB、peak 3.60–3.63GB；本任务同一时刻只加载一个 Qwen）。
  - sparse：`field_ms` 107.93 / 78.17 / 84.83；`gen_s` 8.74 / 7.09 / 8.70s；`tok/s` 6.18 / 9.02 / 8.97；回复均连贯切题（p1 焦虑/今晚/躺/聊；p4 工作推着走/Deadline/硬撑；p8 爸妈/考不好/紧张/失眠）。v0：field_ms 64.45 / 61.54 / 62.44；gen_s 10.40 / 10.94 / 12.88s；回复也连贯切题。
  - top-8/prefix 在真实运行中与 mock/场层完全一致；真实 sparse 终态 `field_state_sha256=1e66960c22e7…` 与 mock 同 3 条 prompt 的终态 SHA **相同**（场演化确定性）。**场层改善→prefix 成立；回复质量是否改善未证明**（单样本、无 none/shuffled 对照；零训练 soft-prefix 本身可能影响很弱）。详见 `evidence/real_run_summary.md` / `real_run.json`。

## 已知限制（先看）

1. **真实生成只做了 3 条 prompt × 1 次采样**：sparse/v0 回复都连贯切题，未观察到退化/安全问题；但无 `--readout none` / `shuffled_topk` 对照、无盲评、无多 seed/多 prompt 统计，**不能证明稀疏场让回复更好**（零训练 soft-prefix 可能影响很弱）。root 可再跑 `tools/real_run.py` 或加 none/shuffled 对照做真实 A/B；不要仅凭 top-8 变好就宣称生成改善。
2. **手调原型，非默认**：`field_sparse.py` 是 exp11 手写机制（候选图静态、换手仅候选边对、`slow_to_fast` 新增、`med_I=0.10`）；`seeded/冥想` 不能自发越阈，`a` 向量余弦仍高；p2/p7 仍有泛化词；4 seeds/8 句非盲测。默认 128 更稳，不建议现在替换。
3. **CLI `--help` 文案未更新**（写着 field_real / field_real_v1_512 / exp6_neural），因写范围不含 `cli.py`；`--backend field_real_v1_512_sparse` 实际可正常选择（`make_config` 校验 config backends）。root 统一更新 README/TUNING/CLI help 时补。
4. **`readout head` 未验证 512**：默认零训练 `soft_prefix_topk` 已验证（top-8 → prefix ids）；`head` 需 512 词表/3072 维输入 checkpoint，仓库未附带。
5. **未跑 `scripts/selfcheck.py`**：它会写 `product/logs/selfcheck/selfcheck.json`，超出本任务写范围；用完整 unittest + CLI mock + exp12 场层验证 + 真实 `real_run.py` 替代。`engine.py/readout.py/param_budget.py` 等未改，既有 38 测试全过。
6. **长时间 idle 边界**：600 tick、4 seeds 下 0/4 seed 有 tick >0.9，但 seed3 峰值 0.883（exp11 已知）；未测 900–1200 tick；`med_I` 0.10→0.15 是相变区，别按旧 0.5 迁移。
7. **读出头/参数预算**：sparse 后端 0 可训练参数；总预算仍 `2,274,069,824`（官方完整 checkpoint 保守口径）；未加载 LoRA/适配器。

## 目录

```
experiments/exp12_sparse_integration/
├─ README.md / REPORT.md
├─ tools/
│  ├─ verify_integration.py      CLI mock 两进程重启 + 17 项检查 + 产品适配器场层对比 + GPU 快照
│  └─ real_run.py                GPU 空闲时自动跑真实 sparse + v0；忙则记录 skipped_gpu_busy（不加载 Qwen）
└─ evidence/
   ├─ unittest_full.log / unittest_sparse.log / mock_cli_summary.md / mock_cli_results.json
   ├─ mock_cli_sparse_run{1,2}.stdout.log / mock_cli_v0_run1.stdout.log（stderr 为空）
   ├─ mock_state_sparse/、mock_logs_sparse/、mock_state_v0/、mock_logs_v0/
   ├─ field_layer_compare.json / field_layer_compare.md
   ├─ real_run.json / real_run_summary.md / real_cli_{sparse,v0}.{stdout,stderr}.log
   ├─ real_state_{sparse,v0}/、real_logs_{sparse,v0}/、measured_runtime_{sparse,v0}.json
   ├─ gpu_snapshot.json / gpu_snapshot_real.json / real_run_status.json（completed；首次 19:05:50 为 skipped_gpu_busy）
   ├─ change_manifest.json
   ├─ configs/mock_sparse.json、configs/mock_v0.json
   └─ quick_*（最初 CLI 冒烟；可忽略）
```
