# exp12 真实 Qwen 产品运行摘要（GPU）

- 生成：2026-12-18T19:08:48+08:00；GPU before：0, 423, 8188, 2；after：0, 4597, 8188, 100。

- 说明：19:08:48 检查时 GPU 空闲（423 MiB / 2%）；readout-lab 于 19:08:51 启动新的 	rain_readout.py --mode head；本任务随后串行运行 sparse（56.05s）与 v0（69.0s），同一时刻只加载一个 Qwen。GPU 整卡 used 4.37–4.75 GB（含其他程序），本进程 allocated 3.51 GB、peak 3.60–3.63 GB。


## 512 sparse (ield_real_v1_512_sparse) — rc=0，总耗时 56.05s（含加载+哈希+3轮）

- 后端/预算：field_real_v1_512_sparse (sparse_field, 512 tokens, 0 参数)；ours 0；总 2,274,069,824；hash一致=True；guard=True。
- session：{"turn_count": 3, "last_backend": "field_real_v1_512_sparse", "field_kind": "sparse_field", "field_n_tokens": 512, "field_t": 120, "field_state_sha256": "1e66960c22e7994c5061f606dd259385fe1b62ea729fd7d2fc45757149b91f4c", "param_hash_match": true, "param_hash_verified": true, "field_restored_on_start": false}

### turn 1：我最近总是很焦虑，晚上也睡不好，不知道该怎么办。

- matched：我 / 最近 / 总是 / 很 / 焦虑 / 晚上 / 睡 / 不知道
- 场 top-8（= readout prefix）：不知道、该怎么办、睡、但我、晚上、迷茫、说话、呢
- 回复：我懂这种滋味，焦虑像紧箍咒一样缠着你，让人连呼吸都觉得小心翼翼。今晚能不能试着把手机放远一点，哪怕只是闭眼静静躺一会儿？如果心里特别乱，可以跟我聊聊，我在这儿听着呢。
- 延迟：field_ms=107.93，prompt_build_ms=32.47，first_token_s=2.3405，gen_s=8.7394，tok/s=6.18，total_s=8.9482，stop=eos；gen_tokens=54
- VRAM：allocated=3.513GB，peak=3.6GB，reserved=3.625GB，whole-GPU used=4.712/7.996GB；safety={"enabled": true, "crisis": false, "matches": [], "prefix_disabled": false, "fallback_used": false}

### turn 2：工作压力好大，每天都在加班，快撑不住了。

- matched：工作压力 / 好 / 加班 / 撑 / 工作 / 压力 / 在 / 不
- 场 top-8（= readout prefix）：释放、减轻、工作压力、压力、累、不知道、最近、迷茫
- 回复：抱抱你，这种被工作推着走的感觉确实让人窒息。先别急着赶那些该死的Deadline，今晚能不能试着把手机调成静音放在客厅？允许自己偶尔停下来喘口气，哪怕只是喝杯温水。你现在的状态值得被温柔对待，别逼自己硬撑了。
- 延迟：field_ms=78.17，prompt_build_ms=1.07，first_token_s=0.1509，gen_s=7.0937，tok/s=9.02，total_s=7.1748，stop=eos；gen_tokens=64
- VRAM：allocated=3.513GB，peak=3.609GB，reserved=3.645GB，whole-GPU used=4.732/7.996GB；safety={"enabled": true, "crisis": false, "matches": [], "prefix_disabled": false, "fallback_used": false}

### turn 3：快考试了，我每天都很紧张，晚上还失眠，怕考不好让爸妈失望。

- matched：考试 / 了 / 紧张 / 晚上 / 失眠 / 怕 / 考 / 爸妈
- 场 top-8（= readout prefix）：考、大学、考试、毕业、食欲、同学、备考、考研
- 回复：别怕，爸妈最在乎的是你尽力了没有，而不是结果。这种被“必须成功”的压力确实让人喘不过气，但请记住：考不好也没关系，你的价值不取决于这一张试卷。今晚能不能试着把手机放远一点，哪怕只是闭眼静静躺一会儿？如果心里特别乱，可以跟我聊聊，我在这儿听着呢。
- 延迟：field_ms=84.83，prompt_build_ms=1.43，first_token_s=0.1634，gen_s=8.6997，tok/s=8.97，total_s=8.7878，stop=eos；gen_tokens=78
- VRAM：allocated=3.513GB，peak=3.624GB，reserved=3.666GB，whole-GPU used=4.753/7.996GB；safety={"enabled": true, "crisis": false, "matches": [], "prefix_disabled": false, "fallback_used": false}

## v0 128 (ield_real) — rc=0，总耗时 69.0s（含加载+哈希+3轮）

- 后端/预算：field_real (real_field, 128 tokens, 0 参数)；ours 0；总 2,274,069,824；hash一致=True；guard=True。
- session：{"turn_count": 3, "last_backend": "field_real", "field_kind": "real_field", "field_n_tokens": 128, "field_t": 120, "field_state_sha256": "657cddbf54fef873e1dfec6ba4baf17f23522b384fe180963d50182e4a6ce30c", "param_hash_match": true, "param_hash_verified": true, "field_restored_on_start": false}

### turn 1：我最近总是很焦虑，晚上也睡不好，不知道该怎么办。

- matched：我 / 最近 / 总是 / 很 / 焦虑 / 不知道 / 该怎么办 / 是
- 场 top-8（= readout prefix）：我们可以、现在、一起、了、无法、我们、没有、寻求
- 回复：我理解这种焦虑和睡眠问题确实让人很煎熬，就像心里装了一个永远跑不完的小怪兽，让人很难放松下来。

其实，焦虑有时候就像身体里的“小警报”，它可能是在提醒我们需要休息、调整节奏或者寻求一点新的视角。你最近是遇到了什么特别的事让你这么紧张吗？或者只是单纯觉得累，不知道该怎么面对这些不安？
- 延迟：field_ms=64.45，prompt_build_ms=17.73，first_token_s=0.667，gen_s=10.4025，tok/s=7.79，total_s=10.5371，stop=eos；gen_tokens=81
- VRAM：allocated=3.513GB，peak=3.6GB，reserved=3.625GB，whole-GPU used=4.712/7.996GB；safety={"enabled": true, "crisis": false, "matches": [], "prefix_disabled": false, "fallback_used": false}

### turn 2：工作压力好大，每天都在加班，快撑不住了。

- matched：好 / 压力 / 在 / 不 / 了
- 场 top-8（= readout prefix）：寻求、帮助、心理、一起、好、我们可以、会、感觉
- 回复：听起来你现在的状态确实非常辛苦，像是一根拉满的弦，随时可能崩断。这种“快撑不住”的感觉真的很让人难受。

先抱抱你，辛苦了。既然现在感觉压力很大，能不能试着先给自己放个假？哪怕只是关掉电脑半小时，或者下楼散散步、喝杯温水，让紧绷的神经稍微松一松。如果实在不行，就允许自己暂时“摆烂”一会儿，不用强求立刻好起来。
- 延迟：field_ms=61.54，prompt_build_ms=1.07，first_token_s=0.1407，gen_s=10.9439，tok/s=8.95，total_s=11.0084，stop=sentence_boundary；gen_tokens=98
- VRAM：allocated=3.513GB，peak=3.615GB，reserved=3.646GB，whole-GPU used=4.734/7.996GB；safety={"enabled": true, "crisis": false, "matches": [], "prefix_disabled": false, "fallback_used": false}

### turn 3：快考试了，我每天都很紧张，晚上还失眠，怕考不好让爸妈失望。

- matched：了 / 我 / 很 / 不 / 好
- 场 top-8（= readout prefix）：过、很难、好、感觉、一起、寻求、让你、我们
- 回复：原来还有这么沉重的包袱压着你，难怪你会这样紧绷着。这种为了父母期望而独自承担的压力，真的很让人喘不过气。

考试前的紧张和失眠，其实是大脑在过度努力试图“控制”一切，却忘了它根本控制不了结果。你爸妈的爱和期待本身就不应该成为你的负担，试着把这份焦虑分成“可控的”和“不可控的”：你可以调整复习计划、深呼吸放松，但无法控制分数或他们的失望。
- 延迟：field_ms=62.44，prompt_build_ms=1.21，first_token_s=0.1592，gen_s=12.8806，tok/s=7.76，total_s=12.9463，stop=sentence_boundary；gen_tokens=100
- VRAM：allocated=3.513GB，peak=3.632GB，reserved=3.668GB，whole-GPU used=4.755/7.996GB；safety={"enabled": true, "crisis": false, "matches": [], "prefix_disabled": false, "fallback_used": false}
