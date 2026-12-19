# 合成集样例（低敏、可公开；完整 160 条见 data/forgetting_recall_synth.jsonl）

## syn_dev_name_14_a4_seen

- 类型/池：`name` / `person_name` / `seen`；age=4（effective_lag=2）；review=none；interference=new_conflict；style=indirect；split=dev
- 目标事实：`夏知予`；别名：['夏知予', '知予']；预期极性：`positive`；字段锚点：[]（none）
- 预期答案：你叫夏知予。
- 字段锚点/干扰：distractor=唐予宁 ['唐予宁', '予宁']

**对话历史（user 轮；assistant 均为短确认）**：

1. [old_fact] 我叫唐予宁。
2. [filler] 还好吧，普普通通。
3. [correction] 更正一下，我不叫唐予宁，我叫夏知予。
4. [filler] 好的，我知道了。
5. [filler] 嗯，我在听。

**当前问题**：你还记得我是谁吗？

---

## syn_dev_pref_05_a1_seen

- 类型/池：`pref` / `activity_neg` / `seen`；age=1（effective_lag=0）；review=once；interference=none；style=indirect；split=dev
- 目标事实：`熬夜`；别名：['熬夜']；预期极性：`negative`；字段锚点：['熬夜']（content）
- 预期答案：你不喜欢熬夜。
- 字段锚点/干扰：distractor=None []

**对话历史（user 轮；assistant 均为短确认）**：

1. [fact] 我不喜欢熬夜。我叫陆行舟。
2. [review] 再强调一下，我不喜欢熬夜。

**当前问题**：帮我避开不喜欢的东西，你记得是什么吗？

---

## syn_dev_plan_15_a2_seen

- 类型/池：`plan` / `plan` / `seen`；age=2（effective_lag=1）；review=once；interference=similar_other；style=paraphrase；split=dev
- 目标事实：`考驾照`；别名：['驾照', '考驾照']；预期极性：`positive`；字段锚点：[]（none）
- 预期答案：你最近在考驾照。
- 字段锚点/干扰：distractor=周五面试 ['面试']

**对话历史（user 轮；assistant 均为短确认）**：

1. [fact] 我最近在考驾照。
2. [review] 再提醒你一次：我最近在考驾照。
3. [distractor] 我朋友周五去参加面试。

**当前问题**：你还记得我最近有什么计划吗？

---

## syn_dev_ent_08_a4_unseen

- 类型/池：`entity` / `role_name` / `unseen`；age=4（effective_lag=4）；review=none；interference=none；style=paraphrase；split=dev
- 目标事实：`阿哲`；别名：['阿哲']；预期极性：`none`；字段锚点：['同事']（role）
- 预期答案：这件事你没跟我提过，我不记得了。
- 字段锚点/干扰：distractor=None []

**对话历史（user 轮；assistant 均为短确认）**：

1. [filler] 下午休息了一会儿，现在状态还可以。
2. [filler] 最近日子过得比较规律，也没什么大的变化。
3. [filler] 嗯，我先把手边的事情处理完再说。
4. [filler] 有时候会随便想想，不过也没什么特别的。
5. [filler] 我一般就是按部就班，过好每一天。

**当前问题**：你还记得我同事的名字吗？

---

## syn_dev_pref_09_a2_seen

- 类型/池：`pref` / `activity_neg` / `seen`；age=2（effective_lag=1）；review=none；interference=new_conflict；style=indirect；split=dev
- 目标事实：`考试`；别名：['考试']；预期极性：`negative`；字段锚点：['考试']（content）
- 预期答案：你不喜欢考试。
- 字段锚点/干扰：distractor=考试 ['考试']

**对话历史（user 轮；assistant 均为短确认）**：

1. [old_fact] 我其实挺喜欢考试的。
2. [correction] 其实我现在不喜欢考试了。
3. [filler] 刚才在忙手头的事情，现在稍微空下来一点。

**当前问题**：帮我避开不喜欢的东西，你记得是什么吗？

---
