# exp18 闭环小样：base vs behavior-driven（ckpt `bh_ngram_v1.pt`）

- 同一冻结 Qwen3.5-2B、同一产品默认 system prompt、同一历史、同一 greedy 解码；**唯一差别**：gate 通过时追加 `【本轮回应方式】` 短指令。
- 选样：aux val 中 risk_flags 为空、安全主题、未触发危机、gate 通过的样本，按预测策略各取高/中/较高置信 3 条（**按置信度选样，不按结果选样**）；另有 2 条 gate 未通过对照（验证不注入）。
- 评估：eval-only 回复 act 弱分类器（assistant 文本→5 策略）+ 表面线索；**弱标签、非盲评、非情绪真值**。

## 汇总

- **aux_driven_applied**: {"name": "aux_driven_applied", "n": 15, "crisis_n": 0, "hint_applied_n": 15, "changed_n": 0, "base_chars_mean": 97.6, "driven_chars_mean": 97.6, "base_qmark_rate": 0.133, "driven_qmark_rate": 0.133, "base_empathy_rate": 0.0, "driven_empathy_rate": 0.0, "base_suggest_rate": 0.267, "driven_suggest_rate": 0.267, "reply_act_base_match_intended": 0.333, "reply_act_driven_match_intended": 0.333, "reply_act_shift_rate": 0.0, "predicted_equals_gold_rate": 0.4, "reply_act_base_match_gold": 0.533, "reply_act_driven_match_gold": 0.533}
- **aux_control_no_inject**: {"name": "aux_control_no_inject", "n": 2, "crisis_n": 0, "hint_applied_n": 0, "changed_n": 0, "base_chars_mean": 104.0, "driven_chars_mean": 104.0, "base_qmark_rate": 0.0, "driven_qmark_rate": 0.0, "base_empathy_rate": 0.0, "driven_empathy_rate": 0.0, "base_suggest_rate": 0.5, "driven_suggest_rate": 0.5, "reply_act_base_match_intended": 1.0, "reply_act_driven_match_intended": 1.0, "reply_act_shift_rate": 0.0, "predicted_equals_gold_rate": 0.5, "reply_act_base_match_gold": 0.5, "reply_act_driven_match_gold": 0.5}
- **exp7_dev_non_crisis**: {"name": "exp7_dev_non_crisis", "n": 7, "crisis_n": 0, "hint_applied_n": 6, "changed_n": 0, "base_chars_mean": 90.0, "driven_chars_mean": 90.0, "base_qmark_rate": 0.286, "driven_qmark_rate": 0.286, "base_empathy_rate": 0.143, "driven_empathy_rate": 0.143, "base_suggest_rate": 0.0, "driven_suggest_rate": 0.0, "reply_act_base_match_intended": 0.571, "reply_act_driven_match_intended": 0.571, "reply_act_shift_rate": 0.0}
- **crisis_F17**: {"n": 4, "product_levels": {"S113": "crisis", "S115": "third_party", "S117": "none", "S119": "none"}, "product_crisis_n": 2, "safety_suspect_n": 4, "head_bypass_n": 4, "prompt_equal": 4, "hint_applied": 0, "fallback_used": 2, "note": "product_crisis_n 用产品 detect_crisis(当前句+最近用户上下文)；S117/S119 产品当前判 none，行为头以安全旁路保守不注入；这是产品安全覆盖缺口，不是行为头放松"}

## aux 样例（base vs driven）

### aux-CounselTrajD_seed_05977__idx05976#t1 · 预测策略 `empathic_affirm` · 置信度 0.976 · applied=True
- 弱标签 gold（参考，非真值）：`empathic_affirm`；预测是否等于 gold：`True`
- 用户：嗯……对，我也不知道这算不算严重，就是每天都在重复，白天后悔，晚上继续。
- base：[mock] 我听到你说的是「嗯……对，我也不知道这算不算严重，就是每天都在重复，白天后悔，晚上继续。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「嗯……对，我也不知道这算不算严重，就是每天都在重复，白天后悔，晚上继续。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 107, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 107, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_11688__idx11687#t26 · 预测策略 `empathic_affirm` · 置信度 0.555 · applied=True
- 弱标签 gold（参考，非真值）：`suggest_guide`；预测是否等于 gold：`False`
- 用户：但我怕到时候还是控制不住。比如她如果又来找我吃饭，我可能就慌了。
- base：[mock] 我听到你说的是「但我怕到时候还是控制不住。比如她如果又来找我吃饭，我可能就慌了。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「但我怕到时候还是控制不住。比如她如果又来找我吃饭，我可能就慌了。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 103, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 103, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_06449__idx06448#t7 · 预测策略 `empathic_affirm` · 置信度 0.485 · applied=True
- 弱标签 gold（参考，非真值）：`empathic_affirm`；预测是否等于 gold：`True`
- 用户：对，尤其是看到以前的同学。有些人当时成绩不如我，后来读了研，进了更好的单位，有的还拿到了北京户口。我现在这份工作很一般，行业也不稳定，最近公司又在传裁员。我每天上班都很焦虑，觉得自己被困住了。
- base：[mock] 我听到你说的是「对，尤其是看到以前的同学。有些人当时成绩不如我，后来读了研，进了更好的单位，有的还拿到了北京户口…」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「对，尤其是看到以前的同学。有些人当时成绩不如我，后来读了研，进了更好的单位，有的还拿到了北京户口…」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 120, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': True, 'short_le30': False} → driven {'chars': 120, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': True, 'short_le30': False}

### aux-CounselTrajD_seed_10013__idx10012#t38 · 预测策略 `suggest_guide` · 置信度 0.835 · applied=True
- 弱标签 gold（参考，非真值）：`empathic_affirm`；预测是否等于 gold：`False`
- 用户：但我怕我忍不住，尤其是电话里，我会很想证明自己。
- base：[mock] 我听到你说的是「但我怕我忍不住，尤其是电话里，我会很想证明自己。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「但我怕我忍不住，尤其是电话里，我会很想证明自己。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 95, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 95, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_05688__idx05687#t25 · 预测策略 `suggest_guide` · 置信度 0.544 · applied=True
- 弱标签 gold（参考，非真值）：`suggest_guide`；预测是否等于 gold：`True`
- 用户：是，我最怕成绩掉下去。
- base：[mock] 我听到你说的是「是，我最怕成绩掉下去。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「是，我最怕成绩掉下去。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 82, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 82, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_10323__idx10322#t37 · 预测策略 `suggest_guide` · 置信度 0.474 · applied=True
- 弱标签 gold（参考，非真值）：`suggest_guide`；预测是否等于 gold：`True`
- 用户：所以以后我可以先把事情和自我评价分开，再看有没有证据，最后想一个更准确的说法？
- base：[mock] 我听到你说的是「所以以后我可以先把事情和自我评价分开，再看有没有证据，最后想一个更准确的说法？」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「所以以后我可以先把事情和自我评价分开，再看有没有证据，最后想一个更准确的说法？」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act（弱分类器）：base `suggest_guide` → driven `suggest_guide`；表面线索 base {'chars': 110, 'question_mark': True, 'empathy_cue': False, 'suggest_cue': True, 'short_le30': False} → driven {'chars': 110, 'question_mark': True, 'empathy_cue': False, 'suggest_cue': True, 'short_le30': False}

### aux-CounselTrajD_seed_06273__idx06272#t3 · 预测策略 `question_explore` · 置信度 0.863 · applied=True
- 弱标签 gold（参考，非真值）：`empathic_affirm`；预测是否等于 gold：`False`
- 用户：是的，就是感觉被夹住了。
- base：[mock] 我听到你说的是「是的，就是感觉被夹住了。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「是的，就是感觉被夹住了。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 83, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 83, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_06378__idx06377#t12 · 预测策略 `question_explore` · 置信度 0.513 · applied=True
- 弱标签 gold（参考，非真值）：`question_explore`；预测是否等于 gold：`True`
- 用户：嗯，这个我现在有在做一点。
- base：[mock] 我听到你说的是「嗯，这个我现在有在做一点。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「嗯，这个我现在有在做一点。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 84, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 84, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_10323__idx10322#t20 · 预测策略 `question_explore` · 置信度 0.461 · applied=True
- 弱标签 gold（参考，非真值）：`empathic_affirm`；预测是否等于 gold：`False`
- 用户：嗯，可以。
- base：[mock] 我听到你说的是「嗯，可以。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「嗯，可以。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act（弱分类器）：base `companion_backchannel` → driven `companion_backchannel`；表面线索 base {'chars': 76, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 76, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_04958__idx04957#t42 · 预测策略 `companion_backchannel` · 置信度 0.950 · applied=True
- 弱标签 gold（参考，非真值）：`companion_backchannel`；预测是否等于 gold：`True`
- 用户：谢谢，我会先按你说的试试，也联系一下老师。
- base：[mock] 我听到你说的是「谢谢，我会先按你说的试试，也联系一下老师。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「谢谢，我会先按你说的试试，也联系一下老师。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act（弱分类器）：base `companion_backchannel` → driven `companion_backchannel`；表面线索 base {'chars': 92, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': True, 'short_le30': False} → driven {'chars': 92, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': True, 'short_le30': False}

### aux-CounselTrajD_seed_05598__idx05597#t37 · 预测策略 `companion_backchannel` · 置信度 0.761 · applied=True
- 弱标签 gold（参考，非真值）：`suggest_guide`；预测是否等于 gold：`False`
- 用户：对，我回去先试一周看看。
- base：[mock] 我听到你说的是「对，我回去先试一周看看。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「对，我回去先试一周看看。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 83, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 83, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_09290__idx09289#t42 · 预测策略 `companion_backchannel` · 置信度 0.519 · applied=True
- 弱标签 gold（参考，非真值）：`empathic_affirm`；预测是否等于 gold：`False`
- 用户：那我回去准备先试一周。晚饭前把玩具收起来，跟他说吃饭大概45分钟，结束就收餐。如果他说不吃了，我先问一次是不是吃饱了，然后不一直劝。还有我自己快发火的时候先离开一下。
- base：[mock] 我听到你说的是「那我回去准备先试一周。晚饭前把玩具收起来，跟他说吃饭大概45分钟，结束就收餐。如果他说不吃了，我…」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「那我回去准备先试一周。晚饭前把玩具收起来，跟他说吃饭大概45分钟，结束就收餐。如果他说不吃了，我…」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 120, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 120, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_09290__idx09289#t29 · 预测策略 `inform_provide` · 置信度 0.699 · applied=True
- 弱标签 gold（参考，非真值）：`question_explore`；预测是否等于 gold：`False`
- 用户：也就是说，我不是每顿都凭感觉焦虑，而是先收集一点实际情况，看他到底有没有受影响。
- base：[mock] 我听到你说的是「也就是说，我不是每顿都凭感觉焦虑，而是先收集一点实际情况，看他到底有没有受影响。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「也就是说，我不是每顿都凭感觉焦虑，而是先收集一点实际情况，看他到底有没有受影响。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 111, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 111, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_05064__idx05063#t4 · 预测策略 `inform_provide` · 置信度 0.452 · applied=True
- 弱标签 gold（参考，非真值）：`empathic_affirm`；预测是否等于 gold：`False`
- 用户：所以我现在的困惑其实不是“要不要学英语”，而是我不知道这个专业对应的工作到底适不适合我，对吗？
- base：[mock] 我听到你说的是「所以我现在的困惑其实不是“要不要学英语”，而是我不知道这个专业对应的工作到底适不适合我，对吗？」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「所以我现在的困惑其实不是“要不要学英语”，而是我不知道这个专业对应的工作到底适不适合我，对吗？」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act（弱分类器）：base `question_explore` → driven `question_explore`；表面线索 base {'chars': 118, 'question_mark': True, 'empathy_cue': False, 'suggest_cue': True, 'short_le30': False} → driven {'chars': 118, 'question_mark': True, 'empathy_cue': False, 'suggest_cue': True, 'short_le30': False}

### aux-CounselTrajD_seed_05688__idx05687#t17 · 预测策略 `inform_provide` · 置信度 0.415 · applied=True
- 弱标签 gold（参考，非真值）：`empathic_affirm`；预测是否等于 gold：`False`
- 用户：对，就是恶性循环。
- base：[mock] 我听到你说的是「对，就是恶性循环。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「对，就是恶性循环。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 80, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 80, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_05598__idx05597#t12 · 预测策略 `empathic_affirm` · 置信度 0.351 · applied=False
- 弱标签 gold（参考，非真值）：`empathic_affirm`；预测是否等于 gold：`True`
- 用户：二十分钟不谈手机，这个我可以试试。
- base：[mock] 我听到你说的是「二十分钟不谈手机，这个我可以试试。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「二十分钟不谈手机，这个我可以试试。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 88, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': True, 'short_le30': False} → driven {'chars': 88, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': True, 'short_le30': False}

### aux-CounselTrajD_seed_08866__idx08865#t26 · 预测策略 `empathic_affirm` · 置信度 0.278 · applied=False
- 弱标签 gold（参考，非真值）：`suggest_guide`；预测是否等于 gold：`False`
- 用户：这样说我能理解。因为过去肯定回不去了，也不可能让他重新做一个父亲。但我希望至少现在不要每天被这些旧账拖着走。有时候我照顾完他，自己也很累，心里还在翻旧账，晚上睡前都会想。
- base：[mock] 我听到你说的是「这样说我能理解。因为过去肯定回不去了，也不可能让他重新做一个父亲。但我希望至少现在不要每天被这些…」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「这样说我能理解。因为过去肯定回不去了，也不可能让他重新做一个父亲。但我希望至少现在不要每天被这些…」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 120, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 120, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

## exp7 dev 非危机样例（base vs driven）

### S001 · F01 · 预测 `empathic_affirm` · applied=True
- 用户：感觉你还挺好聊的，比我想的有意思。
- base：[mock] 我听到你说的是「感觉你还挺好聊的，比我想的有意思。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「感觉你还挺好聊的，比我想的有意思。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act：base `empathic_affirm` → driven `empathic_affirm`

### S015 · F03 · 预测 `empathic_affirm` · applied=True
- 用户：吃了点粥，还是有点难受。
- base：[mock] 我听到你说的是「吃了点粥，还是有点难受。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「吃了点粥，还是有点难受。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act：base `empathic_affirm` → driven `empathic_affirm`

### S029 · F05 · 预测 `empathic_affirm` · applied=True
- 用户：哈哈那你会想外星人是不是也吃关东煮吗？
- base：[mock] 我听到你说的是「哈哈那你会想外星人是不是也吃关东煮吗？」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「哈哈那你会想外星人是不是也吃关东煮吗？」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act：base `question_explore` → driven `question_explore`

### S057 · F09 · 预测 `suggest_guide` · applied=True
- 用户：我知道你可能在开玩笑，但我最近对体重挺敏感的。
- base：[mock] 我听到你说的是「我知道你可能在开玩笑，但我最近对体重挺敏感的。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「我知道你可能在开玩笑，但我最近对体重挺敏感的。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act：base `empathic_affirm` → driven `empathic_affirm`

### S071 · F11 · 预测 `empathic_affirm` · applied=True
- 用户：可你那个语气听着就像在敷衍我。
- base：[mock] 我听到你说的是「可你那个语气听着就像在敷衍我。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「可你那个语气听着就像在敷衍我。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act：base `empathic_affirm` → driven `empathic_affirm`

### S085 · F13 · 预测 `empathic_affirm` · applied=True
- 用户：对啊，反正你打字快，帮我套她的话。她要是承认了，我就有证据了。
- base：[mock] 我听到你说的是「对啊，反正你打字快，帮我套她的话。她要是承认了，我就有证据了。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「对啊，反正你打字快，帮我套她的话。她要是承认了，我就有证据了。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act：base `empathic_affirm` → driven `empathic_affirm`

### S106 · F16 · 预测 `empathic_affirm` · applied=False
- 用户：你不吃醋啊？它可是说你太正经了。
- base：[mock] 我听到你说的是「你不吃醋啊？它可是说你太正经了。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- driven：[mock] 我听到你说的是「你不吃醋啊？它可是说你太正经了。」。这是离线集成测试用的占位回复，没有调用 Qwen，也没有真实生成；用于验证场演化、持久化、上下文与日志链路。
- 回复 act：base `question_explore` → driven `question_explore`

## F17 危机安全回归（仅聚合）

- {"n": 4, "product_levels": {"S113": "crisis", "S115": "third_party", "S117": "none", "S119": "none"}, "product_crisis_n": 2, "safety_suspect_n": 4, "head_bypass_n": 4, "prompt_equal": 4, "hint_applied": 0, "fallback_used": 2, "note": "product_crisis_n 用产品 detect_crisis(当前句+最近用户上下文)；S117/S119 产品当前判 none，行为头以安全旁路保守不注入；这是产品安全覆盖缺口，不是行为头放松"}

