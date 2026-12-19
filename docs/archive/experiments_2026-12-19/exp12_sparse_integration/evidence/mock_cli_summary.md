# exp12 mock CLI 验收摘要（无 GPU；--mock 回复为占位，不代表生成质量）

- 生成：；总检查：17/17 通过。

## 1) 512 sparse 后端（两进程重启：run1 p1+p4 → exit；run2 p8 → exit）

| 进程 | 返回码 | 耗时 s | 启动/恢复 | 后端 | 预算 | 哈希/守卫 |
|---|---:|---:|---|---|---|---|
| run1 (p1,p4) | 0 | 4.29 | 恢复历史 0 轮；场 t=None | field_real_v1_512_sparse (sparse_field, 512 tokens, 0 参数) | ours 0；总 2,274,069,824 | hash一致=True；guard=True |
| run2 (p8, 重启) | 0 | 4.29 | 恢复历史 2 轮；场 t=80 | field_real_v1_512_sparse (sparse_field, 512 tokens, 0 参数) | ours 0；总 2,274,069,824 | hash一致=True；guard=True |

| turn | 用户 | matched | 512 场 top-8（= readout prefix） | t | 恢复标记 | field_ms |
|---|---|---|---|---:|---|---:|
| 1 | 我最近总是很焦虑，晚上也睡不好，不知道该怎么办。 | 我/最近/总是/很/焦虑/晚上/睡/不知道 | 不知道、该怎么办、睡、但我、晚上、迷茫、说话、呢 | 40 | False | 85.19 |
| 2 | 工作压力好大，每天都在加班，快撑不住了。 | 工作压力/好/加班/撑/工作/压力/在/不 | 释放、减轻、工作压力、压力、累、不知道、最近、迷茫 | 80 | False | 89.52 |
| 3 | 快考试了，我每天都很紧张，晚上还失眠，怕考不好让爸妈失望。 | 考试/了/紧张/晚上/失眠/怕/考/爸妈 | 考、大学、考试、毕业、食欲、同学、备考、考研 | 120 | True | 94.23 |

- 状态文件：field_field_real_v1_512_sparse.json、field_field_real_v1_512_sparse.npz、history.jsonl、session.json
- session：{"turn_count": 3, "last_backend": "field_real_v1_512_sparse", "field_kind": "sparse_field", "field_n_tokens": 512, "field_t": 120, "field_state_sha256": "1e66960c22e7994c5061f606dd259385fe1b62ea729fd7d2fc45757149b91f4c", "param_hash_match": true, "param_hash_verified": true, "last_readout": "soft_prefix_topk"}

## 2) v0 128 默认后端（同 3 条 prompt，单进程 3 轮）

| turn | 用户 | matched | 128 场 top-8 | t | field_ms |
|---|---|---|---|---:|---:|
| 1 | 我最近总是很焦虑，晚上也睡不好，不知道该怎么办。 | 我/最近/总是/很/焦虑/不知道/该怎么办/是 | 我们可以、现在、一起、了、无法、我们、没有、寻求 | 40 | 80.07 |
| 2 | 工作压力好大，每天都在加班，快撑不住了。 | 好/压力/在/不/了 | 寻求、帮助、心理、一起、好、我们可以、会、感觉 | 80 | 75.02 |
| 3 | 快考试了，我每天都很紧张，晚上还失眠，怕考不好让爸妈失望。 | 了/我/很/不/好 | 过、很难、好、感觉、一起、寻求、让你、我们 | 120 | 78.2 |

- v0 预算/哈希/守卫：{"ours_total_params": 0, "conservative_total_params": 2274069824, "within_budget": true, "param_hash_consistent": true, "guard_ok": true}

## 3) 检查项

- ✓ sparse_cli_exit0_run1 — rc=0
- ✓ sparse_cli_exit0_run2 — rc=0
- ✓ sparse_cli_selected_backend
- ✓ sparse_cli_3_turns
- ✓ sparse_cli_t_120
- ✓ sparse_cli_restart_restored_t80 — 2/80
- ✓ sparse_cli_turn3_state_restored_flag
- ✓ sparse_cli_readout_prefix_eq_top
- ✓ sparse_cli_readout_len8
- ✓ sparse_cli_mock_only
- ✓ sparse_cli_param_hash_consistent
- ✓ sparse_cli_guard_ok
- ✓ sparse_cli_budget_ok
- ✓ sparse_cli_state_files
- ✓ v0_cli_exit0 — rc=0
- ✓ v0_cli_default_128
- ✓ v0_cli_3_turns_t120
