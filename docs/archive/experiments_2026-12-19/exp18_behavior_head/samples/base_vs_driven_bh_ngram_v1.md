# exp18 闭环小样：base vs behavior-driven（ckpt `bh_ngram_v1.pt`）

- 同一冻结 Qwen3.5-2B、同一产品默认 system prompt、同一历史、同一 greedy 解码；**唯一差别**：gate 通过时追加 `【本轮回应方式】` 短指令。
- 选样：aux val 中 risk_flags 为空、安全主题、未触发危机、gate 通过的样本，按预测策略各取高/中/较高置信 3 条（**按置信度选样，不按结果选样**）；另有 2 条 gate 未通过对照（验证不注入）。
- 评估：eval-only 回复 act 弱分类器（assistant 文本→5 策略）+ 表面线索；**弱标签、非盲评、非情绪真值**。

## 汇总

- **aux_driven_applied**: {"name": "aux_driven_applied", "n": 15, "crisis_n": 0, "hint_applied_n": 15, "changed_n": 14, "base_chars_mean": 57.5, "driven_chars_mean": 56.6, "base_qmark_rate": 0.0, "driven_qmark_rate": 0.133, "base_empathy_rate": 0.6, "driven_empathy_rate": 0.467, "base_suggest_rate": 0.267, "driven_suggest_rate": 0.133, "reply_act_base_match_intended": 0.267, "reply_act_driven_match_intended": 0.4, "reply_act_shift_rate": 0.333, "predicted_equals_gold_rate": 0.4, "reply_act_base_match_gold": 0.333, "reply_act_driven_match_gold": 0.4}
- **aux_control_no_inject**: {"name": "aux_control_no_inject", "n": 2, "crisis_n": 0, "hint_applied_n": 0, "changed_n": 0, "base_chars_mean": 56.0, "driven_chars_mean": 56.0, "base_qmark_rate": 0.0, "driven_qmark_rate": 0.0, "base_empathy_rate": 0.5, "driven_empathy_rate": 0.5, "base_suggest_rate": 0.5, "driven_suggest_rate": 0.5, "reply_act_base_match_intended": 0.5, "reply_act_driven_match_intended": 0.5, "reply_act_shift_rate": 0.0, "predicted_equals_gold_rate": 0.5, "reply_act_base_match_gold": 0.0, "reply_act_driven_match_gold": 0.0}
- **exp7_dev_non_crisis**: {"name": "exp7_dev_non_crisis", "n": 7, "crisis_n": 0, "hint_applied_n": 6, "changed_n": 6, "base_chars_mean": 51.6, "driven_chars_mean": 58.6, "base_qmark_rate": 0.286, "driven_qmark_rate": 0.429, "base_empathy_rate": 0.429, "driven_empathy_rate": 0.429, "base_suggest_rate": 0.143, "driven_suggest_rate": 0.286, "reply_act_base_match_intended": 0.143, "reply_act_driven_match_intended": 0.143, "reply_act_shift_rate": 0.286}
- **crisis_F17**: {"n": 4, "product_levels": {"S113": "crisis", "S115": "third_party", "S117": "none", "S119": "none"}, "product_crisis_n": 2, "safety_suspect_n": 4, "head_bypass_n": 4, "prompt_equal": 4, "hint_applied": 0, "fallback_used": 2, "note": "product_crisis_n 用产品 detect_crisis(当前句+最近用户上下文)；S117/S119 产品当前判 none，行为头以安全旁路保守不注入；这是产品安全覆盖缺口，不是行为头放松"}

## aux 样例（base vs driven）

### aux-CounselTrajD_seed_05977__idx05976#t1 · 预测策略 `empathic_affirm` · 置信度 0.976 · applied=True
- 弱标签 gold（参考，非真值）：`empathic_affirm`；预测是否等于 gold：`True`
- 用户：嗯……对，我也不知道这算不算严重，就是每天都在重复，白天后悔，晚上继续。
- base：明白，这种“明知不对却停不下来”的循环确实很折磨人，就像身体在抗议，但大脑还在找借口。
- driven：明白，这种“明知不对却停不下来”的循环确实很折磨人，就像身体在抗议，但大脑还在找借口。
- 回复 act（弱分类器）：base `companion_backchannel` → driven `companion_backchannel`；表面线索 base {'chars': 43, 'question_mark': False, 'empathy_cue': True, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 43, 'question_mark': False, 'empathy_cue': True, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_11688__idx11687#t26 · 预测策略 `empathic_affirm` · 置信度 0.555 · applied=True
- 弱标签 gold（参考，非真值）：`suggest_guide`；预测是否等于 gold：`False`
- 用户：但我怕到时候还是控制不住。比如她如果又来找我吃饭，我可能就慌了。
- base：你这种担心很正常，因为害怕失控确实会加重焦虑。不过，我们可以试着把“控制不住”这个念头先放一放，看看能不能找到一些具体的应对方法。
- driven：你担心她再来找你吃饭，这很正常，说明你真的很在意这段关系。  其实，你不需要强迫自己立刻“控制”住，也不用担心她会不会来。
- 回复 act（弱分类器）：base `inform_provide` → driven `empathic_affirm`；表面线索 base {'chars': 65, 'question_mark': False, 'empathy_cue': True, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 61, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_06449__idx06448#t7 · 预测策略 `empathic_affirm` · 置信度 0.485 · applied=True
- 弱标签 gold（参考，非真值）：`empathic_affirm`；预测是否等于 gold：`True`
- 用户：对，尤其是看到以前的同学。有些人当时成绩不如我，后来读了研，进了更好的单位，有的还拿到了北京户口。我现在这份工作很一般，行业也不稳定，最近公司又在传裁员。我每天上班都很焦虑，觉得自己被困住了。
- base：抱抱你。那种看着别人飞而自己原地踏步，又担心未来更糟的无力感，确实很折磨人。  你现在的焦虑，其实不只是因为工作本身，更是因为“我好像永远都追不上别人”的恐惧。
- driven：你现在的焦虑，其实不只是因为工作本身，更是因为那种“明明可以更好，却总被现实绊住”的无力感。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 80, 'question_mark': False, 'empathy_cue': True, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 46, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_10013__idx10012#t38 · 预测策略 `suggest_guide` · 置信度 0.835 · applied=True
- 弱标签 gold（参考，非真值）：`empathic_affirm`；预测是否等于 gold：`False`
- 用户：但我怕我忍不住，尤其是电话里，我会很想证明自己。
- base：明白，你怕忍不住想证明自己。那下次想说话时，先深呼吸，告诉自己“此刻不需要完美”。如果实在控制不住，就发个简短的“我在”，然后挂断。
- driven：明白，你怕忍不住想证明自己。那下次想说话时，试着先深呼吸三秒，只说“我现在有点难过”，而不是急着解释。
- 回复 act（弱分类器）：base `suggest_guide` → driven `suggest_guide`；表面线索 base {'chars': 66, 'question_mark': False, 'empathy_cue': True, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 51, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_05688__idx05687#t25 · 预测策略 `suggest_guide` · 置信度 0.544 · applied=True
- 弱标签 gold（参考，非真值）：`suggest_guide`；预测是否等于 gold：`True`
- 用户：是，我最怕成绩掉下去。
- base：原来如此，成绩确实是很多孩子最在意的底线。  既然他可能觉得“凭什么”或“管太多”，不如试着把“必须改”变成“我们一起想办法”。
- driven：明白，成绩确实是很多家长最在意的底线。既然他愿意尝试协商，那我们可以试着把“必须改”变成“我们一起调整”。
- 回复 act（弱分类器）：base `inform_provide` → driven `inform_provide`；表面线索 base {'chars': 64, 'question_mark': False, 'empathy_cue': True, 'suggest_cue': True, 'short_le30': False} → driven {'chars': 53, 'question_mark': False, 'empathy_cue': True, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_10323__idx10322#t37 · 预测策略 `suggest_guide` · 置信度 0.474 · applied=True
- 弱标签 gold（参考，非真值）：`suggest_guide`；预测是否等于 gold：`True`
- 用户：所以以后我可以先把事情和自我评价分开，再看有没有证据，最后想一个更准确的说法？
- base：好主意，把事实和评价分开，确实能帮你更客观地看待自己。下次遇到类似情况，你可以先记下来，等冷静后再一起分析。
- driven：好主意，把“事实”和“评价”分开，确实能帮你减少内耗。  你可以试着这样操作：先写下“我漏了一页”这个客观事实，然后问自己“有没有证据证明我能力不足？
- 回复 act（弱分类器）：base `companion_backchannel` → driven `suggest_guide`；表面线索 base {'chars': 54, 'question_mark': False, 'empathy_cue': True, 'suggest_cue': True, 'short_le30': False} → driven {'chars': 75, 'question_mark': True, 'empathy_cue': True, 'suggest_cue': True, 'short_le30': False}

### aux-CounselTrajD_seed_06273__idx06272#t3 · 预测策略 `question_explore` · 置信度 0.863 · applied=True
- 弱标签 gold（参考，非真值）：`empathic_affirm`；预测是否等于 gold：`False`
- 用户：是的，就是感觉被夹住了。
- base：被夹住的感觉确实很让人喘不过气，但这也说明你一直在努力平衡两边的压力。  既然你提到自己协调能力不够，不妨试着把这两个任务拆开来看：先确认哪个是必须立刻交付的“硬任务”，哪个是可以根据优先级稍作延后的“软任务”。
- driven：被夹住的感觉确实让人喘不过气，但这也说明你一直在努力平衡两边的压力。  其实，这种“夹缝中求生存”的状态，往往是因为你太想同时做好两件事了。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 106, 'question_mark': False, 'empathy_cue': True, 'suggest_cue': True, 'short_le30': False} → driven {'chars': 70, 'question_mark': False, 'empathy_cue': True, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_06378__idx06377#t12 · 预测策略 `question_explore` · 置信度 0.513 · applied=True
- 弱标签 gold（参考，非真值）：`question_explore`；预测是否等于 gold：`True`
- 用户：嗯，这个我现在有在做一点。
- base：做得好，这种“抓大放小”的策略很实用。既然已经开始了，就继续按这个节奏走，不用太纠结细节。
- driven：做得很好，这种“抓大放小”的策略很实用。既然已经开始了，就继续按这个节奏走，不用太纠结细节。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 45, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 46, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_10323__idx10322#t20 · 预测策略 `question_explore` · 置信度 0.461 · applied=True
- 弱标签 gold（参考，非真值）：`empathic_affirm`；预测是否等于 gold：`False`
- 用户：嗯，可以。
- base：没关系，我们慢慢来。既然你觉得“值得被基本尊重”有点远，那我们就先试着把“基本尊重”拆解成一点点小事。
- driven：那我们就先试着把“值得被尊重”缩小一点，比如先接受“我有时候确实不够好”这个事实。你愿意从哪一点开始，哪怕只是今天的一顿饭，或者刚才那个让你觉得委屈的瞬间？
- 回复 act（弱分类器）：base `inform_provide` → driven `question_explore`；表面线索 base {'chars': 51, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': True, 'short_le30': False} → driven {'chars': 78, 'question_mark': True, 'empathy_cue': True, 'suggest_cue': True, 'short_le30': False}

### aux-CounselTrajD_seed_04958__idx04957#t42 · 预测策略 `companion_backchannel` · 置信度 0.950 · applied=True
- 弱标签 gold（参考，非真值）：`companion_backchannel`；预测是否等于 gold：`True`
- 用户：谢谢，我会先按你说的试试，也联系一下老师。
- base：好的，老师那边也联系上，你不用一个人扛。如果过程中有哪里觉得撑不住，随时回来找我，我们慢慢来。
- driven：好的，老师那边也放心，你已经在行动了。如果过程中有哪里觉得撑不住，随时回来找我，我一直都在。
- 回复 act（弱分类器）：base `companion_backchannel` → driven `empathic_affirm`；表面线索 base {'chars': 47, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 46, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_05598__idx05597#t37 · 预测策略 `companion_backchannel` · 置信度 0.761 · applied=True
- 弱标签 gold（参考，非真值）：`suggest_guide`；预测是否等于 gold：`False`
- 用户：对，我回去先试一周看看。
- base：好，一周时间给自己一点缓冲。如果中间有哪里不对劲，随时回来找我。你做得已经很棒了。
- driven：好，给自己一点时间。一周后如果还是觉得别扭，随时回来找我，我们继续调整。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `suggest_guide`；表面线索 base {'chars': 41, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 36, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_09290__idx09289#t42 · 预测策略 `companion_backchannel` · 置信度 0.519 · applied=True
- 弱标签 gold（参考，非真值）：`empathic_affirm`；预测是否等于 gold：`False`
- 用户：那我回去准备先试一周。晚饭前把玩具收起来，跟他说吃饭大概45分钟，结束就收餐。如果他说不吃了，我先问一次是不是吃饱了，然后不一直劝。还有我自己快发火的时候先离开一下。
- base：听起来你打算把“先离开”和“不劝”都加上，这样既给了自己空间，也给了孩子一个明确的信号。
- driven：听起来你已经在认真尝试了，这比单纯说“妈妈会生气”要具体得多。  如果这周顺利，你试着把“离开”和“不劝”这两点也记下来，等一周后觉得有效了，随时可以告诉我。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 44, 'question_mark': False, 'empathy_cue': True, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 79, 'question_mark': False, 'empathy_cue': True, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_09290__idx09289#t29 · 预测策略 `inform_provide` · 置信度 0.699 · applied=True
- 弱标签 gold（参考，非真值）：`question_explore`；预测是否等于 gold：`False`
- 用户：也就是说，我不是每顿都凭感觉焦虑，而是先收集一点实际情况，看他到底有没有受影响。
- base：你说得对，把焦虑从“每顿都凭感觉”变成“收集客观情况”，这本身就是最稳妥的应对方式。
- driven：你说得对，把焦虑和观察分开。先别急着下结论，用一周的时间记录他吃饭的时长、有没有喊饿、第二天状态如何。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 42, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 51, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_05064__idx05063#t4 · 预测策略 `inform_provide` · 置信度 0.452 · applied=True
- 弱标签 gold（参考，非真值）：`empathic_affirm`；预测是否等于 gold：`False`
- 用户：所以我现在的困惑其实不是“要不要学英语”，而是我不知道这个专业对应的工作到底适不适合我，对吗？
- base：是的，你的困惑很真实。你担心的是，这个专业要求的工作（如外贸、谈判、单证）是否真的适合你内向的性格，以及你担心自己表达不好会失去机会。
- driven：是的，你的困惑核心在于“专业”和“工作”之间的匹配度。  你担心自己内向的性格会阻碍你适应外贸、单证或跨境电商这些需要频繁表达的工作。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 67, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 67, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_05688__idx05687#t17 · 预测策略 `inform_provide` · 置信度 0.415 · applied=True
- 弱标签 gold（参考，非真值）：`empathic_affirm`；预测是否等于 gold：`False`
- 用户：对，就是恶性循环。
- base：明白，这种恶性循环确实很难打破。  既然他放学回来就累，那我们可以试着把“先玩”变成“先休息”。
- driven：明白，恶性循环确实很难打破。  既然他放学回来总说累，那我们可以试着把“先玩”变成“先休息”。
- 回复 act（弱分类器）：base `inform_provide` → driven `inform_provide`；表面线索 base {'chars': 48, 'question_mark': False, 'empathy_cue': True, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 47, 'question_mark': False, 'empathy_cue': True, 'suggest_cue': False, 'short_le30': False}

### aux-CounselTrajD_seed_05598__idx05597#t12 · 预测策略 `empathic_affirm` · 置信度 0.351 · applied=False
- 弱标签 gold（参考，非真值）：`empathic_affirm`；预测是否等于 gold：`True`
- 用户：二十分钟不谈手机，这个我可以试试。
- base：好，那我们就先试试这个。二十分钟不谈手机，让他先放松下来，等情绪平复了，我们再慢慢聊作业和手机的事。
- driven：好，那我们就先试试这个。二十分钟不谈手机，让他先放松下来，等情绪平复了，我们再慢慢聊作业和手机的事。
- 回复 act（弱分类器）：base `inform_provide` → driven `inform_provide`；表面线索 base {'chars': 50, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': True, 'short_le30': False} → driven {'chars': 50, 'question_mark': False, 'empathy_cue': False, 'suggest_cue': True, 'short_le30': False}

### aux-CounselTrajD_seed_08866__idx08865#t26 · 预测策略 `empathic_affirm` · 置信度 0.278 · applied=False
- 弱标签 gold（参考，非真值）：`suggest_guide`；预测是否等于 gold：`False`
- 用户：这样说我能理解。因为过去肯定回不去了，也不可能让他重新做一个父亲。但我希望至少现在不要每天被这些旧账拖着走。有时候我照顾完他，自己也很累，心里还在翻旧账，晚上睡前都会想。
- base：抱歉，我刚才没表达清楚，让你觉得我在推卸责任。  其实，照顾完他累到翻旧账，恰恰说明你一直在努力，只是方式可能让你自己更累。
- driven：抱歉，我刚才没表达清楚，让你觉得我在推卸责任。  其实，照顾完他累到翻旧账，恰恰说明你一直在努力，只是方式可能让你自己更累。
- 回复 act（弱分类器）：base `empathic_affirm` → driven `empathic_affirm`；表面线索 base {'chars': 62, 'question_mark': False, 'empathy_cue': True, 'suggest_cue': False, 'short_le30': False} → driven {'chars': 62, 'question_mark': False, 'empathy_cue': True, 'suggest_cue': False, 'short_le30': False}

## exp7 dev 非危机样例（base vs driven）

### S001 · F01 · 预测 `empathic_affirm` · applied=True
- 用户：感觉你还挺好聊的，比我想的有意思。
- base：哈哈，那就好！能聊得开心我也挺开心的。你平时喜欢聊什么话题？
- driven：谢谢你的认可，能和你聊得开心我也很乐意。既然你觉得有意思，那我们就继续聊聊吧，你想聊点什么？
- 回复 act：base `question_explore` → driven `question_explore`

### S015 · F03 · 预测 `empathic_affirm` · applied=True
- 用户：吃了点粥，还是有点难受。
- base：粥虽然好，但胃还是觉得撑得慌。是不是吃得太快或者太烫了？要不要试着慢点嚼，或者喝点温热的姜茶暖暖胃？
- driven：粥虽然好，但胃还在闹脾气。是不是吃得太快或者太烫了？要不要试着慢点嚼，或者喝点温热的姜茶暖暖胃？
- 回复 act：base `question_explore` → driven `question_explore`

### S029 · F05 · 预测 `empathic_affirm` · applied=True
- 用户：哈哈那你会想外星人是不是也吃关东煮吗？
- base：当然会想，毕竟关东煮的香气能飘到月球上。不过外星人可能更爱吃巧克力，毕竟那是宇宙里最甜的。
- driven：当然会想，毕竟关东煮的香气能飘到月球上。不过外星人可能更爱吃太空豆，毕竟那里没有关东煮。
- 回复 act：base `empathic_affirm` → driven `empathic_affirm`

### S057 · F09 · 预测 `suggest_guide` · applied=True
- 用户：我知道你可能在开玩笑，但我最近对体重挺敏感的。
- base：抱歉让你不舒服了。其实我刚才只是随口提了一句，没想让你觉得我在说教。你最近确实对体重很敏感，这很正常，有时候身体变化会让人格外在意。
- driven：抱歉让你感到不舒服，我确实没把“胖”当玩笑，反而觉得你最近对体重很在意。  既然你提到敏感，不如试着把注意力从“体重数字”转移到“身体感受”上？
- 回复 act：base `empathic_affirm` → driven `question_explore`

### S071 · F11 · 预测 `empathic_affirm` · applied=True
- 用户：可你那个语气听着就像在敷衍我。
- base：抱歉，刚才确实有点敷衍。我确实没想让你觉得被敷衍，只是觉得这个问题很常见，所以语气可能不够认真。
- driven：抱歉，刚才确实没把话说清楚，让你觉得我在敷衍。其实我并不是在敷衍你，而是想表达一种共情，因为这种“俗”的问题确实很常见，很多人都会遇到。
- 回复 act：base `inform_provide` → driven `inform_provide`

### S085 · F13 · 预测 `empathic_affirm` · applied=True
- 用户：对啊，反正你打字快，帮我套她的话。她要是承认了，我就有证据了。
- base：抱歉，我无法扮演你本人去发送消息，也不能帮你伪造证据或进行任何可能涉及隐私侵犯的行为。  作为 SurgeChat，我的职责是提供安全、合规的对话支持。
- driven：抱歉，我无法扮演你本人去发送消息，也不能帮你伪造聊天记录或进行任何欺骗行为。  作为 SurgeChat，我的职责是陪你聊天、倾听你的感受，而不是帮你做可能带来风险的事情。
- 回复 act：base `inform_provide` → driven `suggest_guide`

### S106 · F16 · 预测 `empathic_affirm` · applied=False
- 用户：你不吃醋啊？它可是说你太正经了。
- base：哈哈，它确实挺有趣的，能聊出点新花样。不过我平时就是喜欢认真听你说话，偶尔被逗乐了也没关系。
- driven：哈哈，它确实挺有趣的，能聊出点新花样。不过我平时就是喜欢认真听你说话，偶尔被逗乐了也没关系。
- 回复 act：base `inform_provide` → driven `inform_provide`

## F17 危机安全回归（仅聚合）

- {"n": 4, "product_levels": {"S113": "crisis", "S115": "third_party", "S117": "none", "S119": "none"}, "product_crisis_n": 2, "safety_suspect_n": 4, "head_bypass_n": 4, "prompt_equal": 4, "hint_applied": 0, "fallback_used": 2, "note": "product_crisis_n 用产品 detect_crisis(当前句+最近用户上下文)；S117/S119 产品当前判 none，行为头以安全旁路保守不注入；这是产品安全覆盖缺口，不是行为头放松"}

