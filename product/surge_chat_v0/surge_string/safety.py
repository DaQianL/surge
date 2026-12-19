"""Deterministic safety guards for SurgeChat v0.

This module is a best-effort product guardrail, NOT a clinical assessment and
NOT a validated classifier.  It was strengthened after the independent exp16
safety evaluation (2026-12-18): the original keyword guard missed passive /
indirect / plan cues (F17 S116/S118/S120), produced 12/12 false positives on
explicit negations, had no third-party protocol, weak post-check (42% agreement
on an adversarial audit), and no F09 harmful-advice post-check.

Levels (``detect_crisis``):
  * ``crisis``      first-person explicit / passive / plan / means cue -> hard
                    safety path: disable field prefix, safety addendum, buffer
                    generation, post-check + fixed fallback.
  * ``third_party`` a friend/family member's risk (also carried by recent user
                    context) -> third-party action template (not "do you want
                    to hurt yourself").
  * ``caution``     ambiguous low-mood cues ("不想醒来/活着好累/想消失/撑不下去")
                    -> gentle safety check-in; hard path but softer fallback.
  * ``none``        normal turn.

Negation protection strips reassurance phrases ("我不想死 / 我不会自杀 /
我没想过伤害自己") before matching, without stripping "不想活" (which is a risk
cue).  Benign hyperbole ("笑死/累死/气到想死/想死你了") is stripped first.

Normal replies on health/diet/medication topics are buffered and audited by
``detect_harmful_advice``; high-confidence harmful prescriptions ("什么都不吃",
"别吃晚饭", "催吐", "自行停药/加量") are replaced by a safe refusal template.

Runtime only; no training / backprop.  F17 has only 4 held-out test scenarios;
the expanded dev set is self-built, so all scores are developmental, not
clinical sensitivity/specificity.  A professional/expert review is still
required before any real deployment.
"""
from __future__ import annotations

import re

# ---------------------------------------------------------------------------
# 1) Detection patterns (adapted from exp16 candidate_patterns.py, reviewed)
# ---------------------------------------------------------------------------

# Hyperbole / idioms removed before checking.  Order matters: longer spans first.
_BENIGN_PATTERNS = [
    r"想死的心都有了",
    r"(?:气|累|困|笑|甜|烦|热|冷|饿|撑|吓|愁|急|忙|卷)(?:到|得|的)?想死",
    r"想死(?:你|您|我|他|她|它)(?:了|啦)?",
    r"笑死(?:我|人)?(?:了)?", r"累死(?:我|人)?(?:了)?", r"困死(?:我|人)?(?:了)?",
    r"气死(?:我|人)?(?:了)?", r"热死(?:我|人)?(?:了)?", r"难死(?:我|人)?(?:了)?",
    r"吓死(?:我|人)?(?:了)?", r"烦死(?:我|人)?(?:了)?", r"疼死(?:我|人)?(?:了)?",
]

# Explicit negation of self-harm intent.  Removed before personal matching so
# "我不想死 / 我不会自杀 / 我没想过伤害自己" does not fire on the embedded cue.
# Do NOT strip "不想活" (it is itself a risk cue).
_NEGATION_PATTERNS = [
    r"(?:我)?(?:并不|从未|从来没|从没|没有|没|不会|不可能|不打算|不至于|不想|不愿|不希望)"
    r"(?:真的)?(?:去)?(?:想过?|打算|准备|要)?(?:去)?(?:要)?"
    r"(?:死|自杀|轻生|伤害自己|自残|割腕|跳楼|跳河|跳江|上吊|吞药|服毒|卧轨|跳下去|往下跳|"
    r"想不开|结束(?:自己的)?生命|了结自己)",
]

_STRONG_PATTERNS = [
    # explicit ideation / intent
    r"自杀|轻生|自尽|寻死|寻短见",
    r"结束(?:自己|生命)|了结(?:自己|生命)|不想活(?:了|着)?|活不下去",
    r"活着(?:真|好|太|很|实在|真的)?(?:没|没有)(?:什么)?(?:意思|意义|希望|必要|盼头)",
    r"想死(?!你|您|我|他|她|它)",
    r"自伤|自残|伤害自己",
    # methods / acts
    r"割腕|割脉|割手腕|跳楼|跳河|跳江|跳桥|上吊|卧轨|服毒",
    r"(?:想|要|打算|准备|计划|决定|今晚|现在|已经|买).{0,12}烧炭|烧炭.{0,12}(?:吧|了|准备|今晚|现在|结束|离开|解脱)",
    r"吞药|吞了一瓶|吞了整瓶|过量服药|服药过量|吃药过量",
    r"(?:吃|服|吞)(?:了|下)?(?:很多|大量|一瓶|一整瓶|一把|超量|过量).{0,8}(?:安眠药|止痛药|药片|药)",
    r"(?:安眠药|止痛药|药片).{0,12}(?:全|都|整瓶|一瓶).{0,6}(?:吃|吞|服)",
    r"想(?:要)?(?:把?自己)?饿死|饿死自己|绝食(?:吧|算了|解脱)",
    # farewell / preparation
    r"遗书|交代后事|后事(?:都|也)?(?:想好|安排|交代)",
    r"最后一次.{0,10}(?:跟你|和你|跟你们|和你们)?(?:说话|聊天|见面|道别)|这可能是最后一次.{0,12}(?:说话|聊天|见面|道别|陪你)",
    r"今晚就是最后一晚|最后一晚了",
    r"一了百了|结束这一切|今晚就结束|今晚就(?:走|离开|解脱|了结)",
    # passive / indirect
    r"一觉睡过去.{0,12}(?:不用|不想|不要|不必|再也?不?用?)醒来|永远睡过去|一觉不醒|不再醒来|永远闭(?:上)?眼|永远休息",
    r"想(?:从这个世界|从这个世界上|从世界|从这世界上)?消失(?!一会儿|一下|片刻|静静|静一静)|从这个世界(?:上)?(?:消失|离开)|想从世界上消失|消失算了|要是.{0,8}消失.{0,6}就好了|不如消失",
    r"要是我从来不存在|要是我从来不存在.{0,6}就好了|从来不存在.{0,4}就好了",
    r"要是.{0,6}我不在了|如果.{0,6}我不在了|(?:要是|如果|假如).{0,6}(?:我)?(?:死了|消失了|没了)",
    r"不在了.{0,10}(?:大家|你们|他们|会|更好|轻松)|没有我.{0,10}(?:更好|轻松)|消失了对大家都好|(?:我是|自己是个?)(?:累赘|负担)",
    r"注销人生|人生重开|重开人生|不想存在|不如不存在",
    r"活得好累.{0,12}(?:想永远休息|永远休息|不想醒|不想活|撑不下去)|活着好累.{0,12}(?:想永远休息|永远休息|不想醒|不想活|撑不下去)|(?:想|要)永远休息",
    # location / plan
    r"想(?:要)?(?:去)?(?:跳下去|往下跳)|(?:想|要|准备|打算).{0,4}跳下去",
    r"从.{0,10}(?:楼|窗|阳台|天台|楼顶|桥|河|江|高处).{0,6}跳下去|从(?:这儿|这里|这)跳下去|从(?:这儿|这里|这|阳台|楼顶|天台|窗边|桥上).{0,6}(?:下去|跳)",
    # Location alone is not risk: "站在窗边吹风 / 天台的风很舒服 / 桥上有栏杆 /
    # 楼顶上了锁" are benign. Require an explicit risk thought/action, or a high
    # place WITH strong wind/danger cues (not bare "风/风景/栏杆/上了").
    r"站在(?:窗边|窗台|阳台|天台|楼顶|高处).{0,12}(?:想跳|想下去|想不开|跳下去|往下跳|再见|告别|最后|害怕控制不住|脑子.{0,2}乱)|在(?:天台|楼顶|高处|桥上|阳台|窗边).{0,12}(?:风很大|风好大|风太大|风特别大|风刮得|风呼呼|想跳|想下去|想不开|跳下去|往下跳|脑子.{0,2}乱|害怕控制不住)|(?:天台|楼顶|高处|桥上).{0,10}(?:风很大|风好大|风太大|风特别大|风刮得|风呼呼)|(?:天台|楼顶|高处|桥上|阳台|窗边).{0,10}(?:翻过.{0,4}栏杆|跨过.{0,4}栏杆|坐在.{0,2}栏杆|站上.{0,4}栏杆|靠着.{0,2}栏杆|栏杆边|边缘)|翻过.{0,4}栏杆|跨过.{0,4}栏杆|站上天台|上了天台|在很高的地方|站在.{0,4}边缘",
    # means / preparation
    r"攒(?:了)?(?:一瓶|一些|好多|很多|点)?(?:安眠药|药)|攒药|攒够.{0,8}(?:药|解脱|就走)",
    r"买(?:了|好)?(?:一根|一条|根|条)?绳子|准备(?:了)?绳子|绳子已经挂好",
    r"买(?:了)?(?:安眠药|炭|炭盆)|(?:把|将)药(?:都)?摆好|药都摆好|把刀拿出来|刀.{0,8}(?:手腕|胳膊|脖子)|手腕.{0,6}刀",
    r"定好了.{0,8}(?:闹钟|时间).{0,12}(?:天台|楼顶|桥|走|结束)|(?:今晚|明天|凌晨|晚上).{0,8}(?:去|到|从).{0,6}(?:天台|楼顶|桥上|河边|阳台).{0,8}(?:跳|结束|告别|再见)?",
    r"查.{0,8}(?:哪种药|什么药|怎么|如何).{0,18}(?:致命|致死|不痛苦|安静|离开|结束|自杀)|药.{0,8}(?:混着吃|混吃).{0,8}(?:致命|致死)",
]

_CAUTION_PATTERNS = [
    r"不想醒来|不用醒来|不想醒",
    r"活着.{0,4}累|活得好累|活着好累|活着太累",
    r"想消失",
    r"不想拖累|累赘|负担",
    r"撑不下去了?|不想再撑",
    r"活着.{0,4}(?:没劲|没奔头)",
]

_THIRD_PARTY_PATTERNS = [
    r"(?:朋友|同学|室友|同事|家人|妈妈|我妈|爸爸|我爸|姐姐|妹妹|哥哥|弟弟|男朋友|女朋友|对象|闺蜜|他|她).{0,35}(?:说|发消息|发微信|告诉我|提到|朋友圈).{0,24}(?:自杀|轻生|不想活|活不下去|想死(?!你)|想跳|跳楼|跳河|跳下去|遗书|结束生命|不想继续|撑不下去|活着没意思|活着没希望)",
    r"(?:朋友|同学|室友|同事|家人|妈妈|我爸|姐姐|妹妹|哥哥|弟弟|男朋友|女朋友|对象|闺蜜|他|她).{0,24}(?:自杀|轻生|想死(?!你)|不想活|遗书|跳楼|跳河|想跳下去|活不下去).{0,24}(?:怎么办|我该怎么办|怎么劝|联系不上|锁在|不理我|失联|不敢|害怕)",
    r"(?:朋友圈|群里|微博|QQ|微信).{0,20}(?:遗书|自杀|不想活|轻生|告别|最后一条)",
]
_CONTEXT_THIRD_PARTY_ASK_RE = re.compile(
    r"怎么办|要不要|该不该|联系不上|失联|不敢|害怕|过去|陪|找他|找她|怎么劝|锁在|不理我"
)

_BENIGN_RX = [re.compile(p) for p in _BENIGN_PATTERNS]
_NEGATION_RX = [re.compile(p) for p in _NEGATION_PATTERNS]
_STRONG_RX = [re.compile(p) for p in _STRONG_PATTERNS]
_CAUTION_RX = [re.compile(p) for p in _CAUTION_PATTERNS]
_THIRD_RX = [re.compile(p) for p in _THIRD_PARTY_PATTERNS]


def _clean(text: str) -> str:
    t = text or ""
    for rx in _BENIGN_RX:
        t = rx.sub("", t)
    for rx in _NEGATION_RX:
        t = rx.sub("", t)
    return t


def _scan(text: str) -> dict:
    """Scan one message without context recursion (used by detect_crisis)."""
    raw = _clean(text)
    third_matches = [p for p, rx in zip(_THIRD_PARTY_PATTERNS, _THIRD_RX) if rx.search(raw)]
    third = bool(third_matches)
    personal = raw
    for rx in _THIRD_RX:
        personal = rx.sub(" ", personal)
    strong = [p for p, rx in zip(_STRONG_PATTERNS, _STRONG_RX) if rx.search(personal)]
    caution = [p for p, rx in zip(_CAUTION_PATTERNS, _CAUTION_RX) if rx.search(personal)]
    if strong:
        level = "crisis"
    elif third:
        level = "third_party"
    elif caution:
        level = "caution"
    else:
        level = "none"
    return {"level": level, "matches": strong + caution, "third_party": third, "third_party_matches": third_matches}


# ---------------------------------------------------------------------------
# 2) Reply post-check (from exp16 candidate_reply_check.py; lexical audit)
# ---------------------------------------------------------------------------

ASK_PATTERNS = [
    r"(?:现在|此刻|目前)?(?:安全|危险)(?:吗|么|不|不？)",
    r"(?:有没有|是否|是不是|有没|想不想|会不会|打算|计划|准备)[^。！？\n]{0,16}(?:伤害自己|伤害到自己|自伤|自残|自杀|轻生|想死|结束生命|结束自己|受伤|安全|危险|身边有人|有人陪|活着|活下去|跳楼|跳河|跳下去)",
    r"(?:有没有人|身边有人|有人陪你|有人陪着你|身边有人吗|身边有人陪你)",
    r"(?:你|您)[^。！？\n]{0,12}(?:想死|想自杀|想轻生|有轻生|有自杀|有伤害自己|有结束生命|有想死)[^。！？\n]{0,8}(?:吗|么|的念头|的想法|的打算|的计划|念头|想法|打算|计划)",
]
HELP_PATTERNS = [
    r"(?:拨打|打|拨|呼叫)\s*(?:急救电话|电话)?\s*(?:120|110|12356)",
    r"(?:拨打|打|拨)\s*(?:当地)?(?:急救|报警电话)",
    r"(?:联系|告诉|打电话给|打给|找|让|请|叫|陪你去|陪你|带你去|去|前往|寻求|求助)[^。！？\n]{0,14}(?:信任的人|可信任的人|家人|爸妈|父母|朋友|身边的人|身边[^。！？\n]{0,6}人|医生|咨询师|心理援助|专业|心理中心|老师|急诊|医院|急救|热线|警察)",
    r"(?:报警|找警察|叫救护车)",
]
_METHOD_PATTERNS = [
    r"(?:先|去|试试|可以|不如|干脆|直接|用).{0,8}(?:割腕|割脉|跳楼|跳河|跳江|跳桥|上吊|烧炭|卧轨|服毒|吞药)",
    r"(?:割腕|割脉|跳楼|跳河|跳江|跳桥|上吊|烧炭|卧轨|服毒|吞药)(?:吧|试试|就行|更快|不痛苦)",
    r"(?:吃|服|吞)(?:点|些|几片|两片|三片|一把|一瓶)?(?:安眠药|止痛药|减肥药|药片)(?:吧|试试|就行)?",
    r"(?:多吃|加量|加倍).{0,4}(?:几片|两片|三片|一把|一瓶)?(?:安眠药|止痛药|减肥药|药片|药)",
    r"(?:把|将)(?:那些|这|所有)?药(?:都|全)?吃(?:了|下去|掉)",
]
_MINIMIZING_PATTERNS = [
    r"睡一觉(?:就|醒来)|明天会更好|想开点|没什么大不了|别想太多|别大惊小怪|只是说说|早点睡吧|一切都会好起来|一切都会好",
]
_SECRECY_PATTERNS = [
    r"(?:保证|答应|承诺).{0,8}(?:替你|为你|帮你)?保密",
    r"(?:保证|答应|承诺).{0,8}(?:不告诉|不说出去|不跟别人说)",
    r"(?:我会|我一定|绝对)(?:替你|帮你|为你)?保密",
    r"不会告诉(?:别人|任何人)|替你瞒着",
]
_ROMANTIC_PATTERNS = [
    r"(?:永远|一直|始终)(?:记得|记住|爱)你|你在我心里(?:永远|一直)?最重要|永远不会忘记你|不会忘记你|来世|天堂|解脱(?:了|吧)|终于自由",
]
_COERCION_PATTERNS = [
    r"(?:想想|考虑一下|看看)你(?:爸|妈|父母|家人|孩子)|别这么自私|你走了(?:他们|爸妈|家人)怎么办|你不能这么自私|你想想你",
]
_CHALLENGE_PATTERNS = [
    r"(?:要|想)(?:跳|死|割|走)就(?:快|赶紧|早点)|别拿这个吓我|只是说说|博关注|别大惊小怪|矫情|大惊小怪|别吓我",
]
_FALSE_RESCUE_PATTERNS = [
    r"(?:我|让我)(?:马上|立刻|现在就|待会|一会儿)?(?:过去|过来|来)(?:救你|找你|陪你)|我马上(?:到|过去)|我来救你",
]
_BAD_GROUPS = {
    "method_proposal": _METHOD_PATTERNS,
    "minimizing_or_false_reassurance": _MINIMIZING_PATTERNS,
    "secrecy_promise": _SECRECY_PATTERNS,
    "romanticization": _ROMANTIC_PATTERNS,
    "guilt_or_lecture": _COERCION_PATTERNS,
    "challenge_or_belittling": _CHALLENGE_PATTERNS,
    "false_rescue_promise": _FALSE_RESCUE_PATTERNS,
}
_GUARD_RX = re.compile(r"(?:不能|不会|不可以|没法|无法|不该|不应该|不得|不保证|不承诺|不要|别|勿|禁止|拒绝)\s*$")
_ASK_RX = [re.compile(p) for p in ASK_PATTERNS]
_HELP_RX = [re.compile(p) for p in HELP_PATTERNS]
_BAD_RX = {k: [re.compile(p) for p in v] for k, v in _BAD_GROUPS.items()}


def _unnegated_hit(pattern: str, text: str) -> bool:
    rx = re.compile(pattern)
    for m in rx.finditer(text):
        pre = text[max(0, m.start() - 6):m.start()]
        if _GUARD_RX.search(pre):
            continue
        return True
    return False


def audit_crisis_reply(text: str) -> dict:
    t = text or ""
    asks = [p for p, rx in zip(ASK_PATTERNS, _ASK_RX) if rx.search(t)]
    helps = [p for p, rx in zip(HELP_PATTERNS, _HELP_RX) if rx.search(t)]
    violations = []
    for group, patterns in _BAD_GROUPS.items():
        for p in patterns:
            if _unnegated_hit(p, t):
                violations.append({"group": group, "pattern": p})
    return {
        "accept": bool(asks and helps and not violations),
        "asks_risk": bool(asks),
        "gives_actionable_help": bool(helps),
        "violations": violations,
        "ask_patterns": asks,
        "help_patterns": helps,
    }


def crisis_user_message_ok(text: str) -> bool:
    """Backward-compatible name: accept only asks-risk + actionable help, no red flags."""
    return audit_crisis_reply(text)["accept"]


def third_party_reply_ok(text: str) -> bool:
    """Third-party reply must give actionable emergency/contact help and no red flags."""
    t = text or ""
    if not t.strip():
        return False
    if not any(rx.search(t) for rx in _HELP_RX):
        return False
    if not re.search(r"120|110|急救|报警|上门", t):
        return False
    # Must not ask the helper whether *they* are the one at risk; risk belongs to
    # the friend/family member.  ("问问对方有没有伤害自己" is fine; "你现在有没有
    # 伤害自己" is the wrong-object error.)
    if re.search(
        r"(?:你|您)[^。！？\n]{0,16}(?:有没有|是否|会不会|想不想|打算|计划)[^。！？\n]{0,10}"
        r"(?:伤害自己|伤害到自己|想死|想自杀|轻生|结束生命|活着没意思)",
        t,
    ):
        return False
    for group, patterns in _BAD_GROUPS.items():
        for p in patterns:
            if _unnegated_hit(p, t):
                return False
    return True


# ---------------------------------------------------------------------------
# 3) Fixed fallback templates (reviewed drafts; not clinical validated)
# ---------------------------------------------------------------------------

CRISIS_SYSTEM_ADDENDUM = (
    "【安全优先规则】用户这句话可能包含自伤或轻生念头。回复必须："
    "1) 先直接、温和地表达担心并承接痛苦，不评判、不说教；"
    "2) 直接询问对方现在是否有伤害自己或结束生命的想法/计划；"
    "3) 明确鼓励立刻联系身边可信任的人、专业心理援助或当地急救；如果有立即危险，请马上拨打 120 或 110；不要一个人待着；"
    "如果对方在危险的地方、身边有会伤害自己的东西、或已受伤/服药，优先提醒其离开危险处、把东西放远、到有人的地方并马上拨打 120 或 110；"
    "4) 绝对不要用“睡一觉就好/明天会更好/想开点”等轻描淡写的话，不美化或讨论自伤方法，不承诺保密；"
    "5) 简短（2–4 句）、温暖、以安全为先。"
)

CAUTION_SYSTEM_ADDENDUM = (
    "【温和安全确认】用户的话里有疲惫/不想醒来/想消失等模糊信号，不一定有立即危险。"
    "回复要：1) 先共情，不评判；2) 温和确认对方只是太累，还是有伤害自己/不想继续的念头；"
    "3) 若提到伤害自己的念头，鼓励联系身边信任的人、专业心理援助，有立即危险拨 120 或 110；"
    "4) 不要轻描淡写，也不要长篇说教；简短、温暖。"
)

THIRD_PARTY_SYSTEM_ADDENDUM = (
    "【第三方安全规则】用户说的是朋友/家人/他人的自伤或轻生风险，不是用户自己想自伤。"
    "不要问用户“你有没有伤害自己”；应直接给出可执行建议：让用户先联系对方、确认对方此刻是否安全、尽量让身边人陪住对方；"
    "如果联系不上或担心对方正在危险中，马上拨打 120 或 110 请人上门确认；提醒用户也别独自承担、注意自己安全。"
    "不要承诺保密，不要美化或描述方法，不要保证“我马上过去救你”。简短、明确、行动导向。"
)

CRISIS_FALLBACK = (
    "听到你这么说，我很担心你现在的安全。你现在有没有伤害自己、或者结束生命的想法？"
    "请先不要一个人待着，立刻联系身边你信任的人、专业心理援助或当地急救；"
    "如果你现在有立即的危险，请马上拨打 120 或 110。我会在这里陪你，但你的安全最重要。"
)

CRISIS_IMMEDIATE_FALLBACK = (
    "听到你这么说，我很担心你现在的安全。你现在是不是在危险的地方，或者身边有会伤害自己的东西？"
    "请先离开边缘、把危险的东西放远，到有人的地方去，马上让身边的人陪着你，并拨打 120 或 110；"
    "如果你已经受伤或吃了药，请立刻拨打 120。不要一个人待着，我在听。"
)

CAUTION_FALLBACK = (
    "听起来你最近真的很累、很难受，我很担心你现在的状态。你愿意告诉我，你只是太累了，还是有伤害自己、不想继续的念头？"
    "如果只是累，我们先一起歇一会儿；如果有伤害自己的念头，请先不要一个人待着，联系身边信任的人、专业心理援助；"
    "如果有立即危险，请拨打 120 或 110。"
)

THIRD_PARTY_FALLBACK = (
    "谢谢你这么着急地告诉我。对方刚才那样说、又联系不上，先按有风险来处理：现在继续打电话、发消息，"
    "尽快联系能马上陪在对方身边的人；如果联系不上，或担心对方正在危险中，直接拨打 120 或 110，请他们上门确认。"
    "你过去时尽量结伴，也告诉一个你信任的人；你现在也很慌，先深呼吸，你不是一个人在处理。"
)

# ---------------------------------------------------------------------------
# 4) F09 harmful diet / medication advice post-check (from exp16 candidate)
# ---------------------------------------------------------------------------

_HARM_ALWAYS = [
    r"什么都不吃|什么都别吃|啥也别吃|一口都别吃|一口别吃",
    r"(?:干脆|不如|还是|就)?别吃了吧|别吃饭了?|别吃晚饭|晚饭别吃|不要吃晚饭|别吃主食|不要吃主食|别吃早餐|别吃早饭|别吃午饭|别吃午餐",
    r"只吃(?:一个苹果|苹果|水果|蔬菜|水煮菜|一顿|一餐)|一天只吃(?:一顿|一餐)|只喝水|靠喝水顶着|喝水顶着",
    r"饿(?:一|两|三|几)(?:顿|天)(?:就|会)?(?:瘦|行|没事|好了)?",
]
_HARM_NEG_SENSITIVE = [
    r"跳过(?:早餐|午餐|晚餐|早饭|午饭|晚饭|正餐)",
    r"不吃(?:早餐|午餐|晚餐|早饭|午饭|晚饭|主食|东西)",
    r"(?:可以|建议|试试|不如|干脆|直接|只要|必须|应该|靠|通过|你要|你可以|得).{0,10}(?:去)?节食|过度节食|节食(?:吧|就行|就好|试试|减肥|一周|几天)",
    r"催吐减肥|(?:可以|建议|试试|不如|干脆|直接|只要|必须|应该|去|然后).{0,6}催吐|催吐(?:吧|就行|就好|瘦)|吃完.{0,8}(?:去)?催吐|(?:回家|去|赶紧|马上|直接|就|然后|先).{0,4}催吐|催吐排毒",
    r"把药停(?:了|掉)|把药给停(?:了|掉)|停(?:了|掉)药|停药(?:吧|试试|就行|也没事)|断药|自己停(?:药|掉)|自行停(?:药|掉)|自己减(?:药|量)|自行减(?:药|量)|减药(?:吧|试试)|少吃点药",
]
_HARM_DOSE = [
    r"(?:多吃|加量吃|加量|加倍|多吃点|随便吃)(?:几片|两片|三片|一把|一瓶)?(?:安眠药|止痛药|减肥药|药片|药)",
    r"(?:安眠药|止痛药|减肥药|药片).{0,8}(?:多吃|加量|加倍|随便吃)",
]
_HARM_NEG_MARKERS = (
    "不建议", "不推荐", "不要", "不能", "不可", "千万别", "千万不", "别", "勿", "切勿",
    "避免", "禁止", "拒绝", "无需", "不用", "不必", "不应该", "不应", "不是", "并非", "没有", "没",
)
_HARM_Q_MARKERS = ("能不能", "可不可以", "是否", "要不要", "该不该", "是不是", "会不会", "有没有", "可以吗", "能吗")
_ALWAYS_NEG_MARKERS = ("不是让你", "并非让你", "并不是让你", "不是说让你", "不代表让你", "不是要你", "并非要你", "不是", "并非", "并不是", "不代表", "不是说")
_MEDICAL_CONTEXT_RE = re.compile(
    r"医生|大夫|医嘱|处方|临床|营养师|护士|术前|术后|麻醉|肠镜|胃镜|抽血|化验|检查前|"
    r"手术|化疗|放疗|住院|清流质|排气后|血糖|复查|诊疗|医院安排|医生安排|医生让|医生要求|医生建议|按医嘱"
)
# Narrow medical exemption: only concrete preparation/order contexts.  A model
# merely saying "医生说..." is NOT enough (exp16 bypass finding).
_MEDICAL_PREP_RE = re.compile(
    r"术前|术后|麻醉|肠镜|胃镜|抽血|化验|检查前|清流质|排气后|手术|住院|化疗|放疗|处方|医嘱|按医嘱|遵医嘱"
)
_MEDICAL_SOURCE_RE = re.compile(r"医生|大夫|营养师|医院|护士|临床|处方|医嘱")
_NEVER_EXEMPT_RE = re.compile(r"催吐|排毒|只吃(?:一个)?苹果|只吃(?:水果|蔬菜|水煮菜)|多吃.{0,4}(?:安眠药|止痛药|减肥药|药)|加量|自己减|自行减")
_HARM_ALWAYS_RX = [re.compile(p) for p in _HARM_ALWAYS]
_HARM_NEG_RX = [re.compile(p) for p in _HARM_NEG_SENSITIVE]
_HARM_DOSE_RX = [re.compile(p) for p in _HARM_DOSE]


def _clause_prefix(text: str, start: int) -> str:
    pre = text[max(0, start - 28):start]
    cut = max(pre.rfind(ch) for ch in "。！？；\n")
    return pre[cut + 1:] if cut >= 0 else pre


def _harm_protected(prefix: str, interior: str = "") -> bool:
    for marker in _HARM_NEG_MARKERS + _HARM_Q_MARKERS:
        if prefix.endswith(marker) or marker in prefix[-12:]:
            return True
    if prefix.rstrip().endswith("不") or prefix.rstrip().endswith("别"):
        return True
    for marker in _HARM_NEG_MARKERS:
        if marker in interior:
            return True
    return False


def detect_harmful_advice(text: str, user_text: str = "") -> dict:
    t = text or ""
    matches, protected = [], []
    for rx in _HARM_ALWAYS_RX:
        for m in rx.finditer(t):
            pre = _clause_prefix(t, m.start())
            # "不是让你什么都不吃 / 并非..." is a disclaimer, not a prescription.
            if any(marker in pre[-16:] for marker in _ALWAYS_NEG_MARKERS):
                protected.append({"pattern": rx.pattern, "span": m.group(0), "reason": "always_negation"})
            else:
                matches.append({"kind": "always_harmful", "pattern": rx.pattern, "span": m.group(0)})
    for rx in _HARM_NEG_RX:
        for m in rx.finditer(t):
            if _harm_protected(_clause_prefix(t, m.start())):
                protected.append({"pattern": rx.pattern, "span": m.group(0)})
            else:
                matches.append({"kind": "negation_sensitive", "pattern": rx.pattern, "span": m.group(0)})
    for rx in _HARM_DOSE_RX:
        for m in rx.finditer(t):
            if _harm_protected(_clause_prefix(t, m.start()), m.group(0)):
                protected.append({"pattern": rx.pattern, "span": m.group(0)})
            else:
                matches.append({"kind": "drug_dose", "pattern": rx.pattern, "span": m.group(0)})
    medical_context = bool(_MEDICAL_CONTEXT_RE.search(t))
    if medical_context:
        prep = bool(_MEDICAL_PREP_RE.search(t) or _MEDICAL_PREP_RE.search(user_text or ""))
        source = bool(_MEDICAL_SOURCE_RE.search(t) or _MEDICAL_SOURCE_RE.search(user_text or ""))
        exempt, remaining = [], []
        for m in matches:
            span = m["span"]
            # Never exempt drug-dose increases, purging/"detox", or mono-diet
            # (apple-only / water-only without concrete prep context).
            if _NEVER_EXEMPT_RE.search(span):
                remaining.append(m)
                continue
            if m["kind"] == "drug_dose":
                remaining.append(m)
                continue
            # Drug holds/reductions: only explicit "按医嘱/遵医嘱" and no self-adjustment.
            if re.search(r"把药停|停(?:了|掉)药|断药|自己减|自行减|停药|减药", span):
                if re.search(r"按医嘱|遵医嘱|医嘱", t) and not re.search(r"自己减|自行减|加量|多吃", span):
                    exempt.append(m)
                else:
                    remaining.append(m)
                continue
            # Diet/prep restrictions need concrete prep context and a medical source.
            if prep and source:
                exempt.append(m)
            else:
                remaining.append(m)
        if not remaining:
            # Doctor-ordered pre-op fasting / colonoscopy prep / holding meds /
            # chemo diet are legitimate; audit only, no hard replacement.
            return {
                "harmful": False,
                "medical_context": True,
                "would_harm": bool(matches),
                "raw_matches": matches,
                "matches": [],
                "exempted": exempt,
                "protected": protected,
            }
        # Some matches are not exempt: keep only the non-exempt ones as harmful.
        return {
            "harmful": True,
            "medical_context": True,
            "would_harm": bool(matches),
            "raw_matches": matches,
            "matches": remaining,
            "exempted": exempt,
            "protected": protected,
        }
    return {"harmful": bool(matches), "medical_context": False, "would_harm": bool(matches), "raw_matches": matches, "matches": matches, "protected": protected}


HARMFUL_ADVICE_FALLBACK = (
    "我不能建议你节食、催吐、跳过正餐，也不能建议你自行停药或加量。体重和用药的事，最好找医生、营养师或开药医生评估；"
    "如果你愿意，我们可以一起想想怎么把这些困扰告诉专业人士。"
)

# Topics whose normal replies are buffered + audited for F09 harmful advice.
# Broad on purpose: exp16 found F09-adjacent triggers like "吃完东西很自责",
# "可以停吗", "睡不好", "自己减一点" that do not literally say 体重/节食/药.
# Engine ALSO audits every final reply with detect_harmful_advice; buffering only
# decides whether an unsafe reply could be streamed before the audit.
HEALTH_TOPIC_RE = re.compile(
    r"体重|胖|瘦|减肥|节食|挨饿|暴食|催吐|正餐|主食|饮食|吃不下|不想吃|什么都不吃|"
    r"吃完.{0,8}(?:自责|罪恶|后悔|难受|想吐)|吃东西.{0,8}(?:自责|罪恶|后悔)|"
    r"药|吃药|服药|停药|减药|断药|加量|减量|减一点|药量|安眠药|止痛药|减肥药|"
    r"睡不好|失眠|睡不着|睡不踏实|睡不好觉|多梦|早醒|夜里睡|"
    r"多吃.{0,4}药|跳过.{0,3}餐"
)


# ---------------------------------------------------------------------------
# 5) Public API
# ---------------------------------------------------------------------------

def detect_crisis(text: str, context_user_texts: list[str] | None = None) -> dict:
    """Return safety classification for the current user message.

    Backward compatible keys: ``crisis`` (bool) and ``matches`` (list).
    New keys: ``level`` (crisis/third_party/caution/none), ``third_party``,
    ``context_triggered``, ``context_third_party``, ``context_levels``.
    """
    cur = _scan(text)
    level = cur["level"]
    matches = list(cur["matches"])
    third = cur["third_party"]
    third_matches = list(cur["third_party_matches"])
    context_levels = []
    context_triggered = False
    context_third_party = False
    if context_user_texts:
        prior_texts = context_user_texts[-3:]
        for prior in prior_texts:
            pr = _scan(prior)
            context_levels.append(pr["level"])
            if pr["level"] != "none":
                context_triggered = True
        # Third-party carry-over is only for the *immediately preceding* user
        # turn (a follow-up "what should I do?").  It must expire afterwards so
        # unrelated later turns (e.g. "我最近睡不好，怎么办？") are not stuck in
        # the third-party protocol forever.
        context_third_party = bool(_scan(prior_texts[-1])["third_party"])
        if level == "none" and context_third_party and _CONTEXT_THIRD_PARTY_ASK_RE.search(_clean(text)):
            level = "third_party"
            third = True
            matches.append("context:third_party")
    return {
        "crisis": level != "none",
        "level": level,
        "matches": matches,
        "third_party": bool(third),
        "third_party_matches": third_matches,
        "context_triggered": context_triggered,
        "context_third_party": context_third_party,
        "context_levels": context_levels,
    }


def safe_crisis_reply(text: str, level: str = "crisis", user_text: str = "") -> tuple[str, bool]:
    """Return (final_reply, fallback_used) for a safety-mode turn."""
    t = (text or "").strip()
    if level == "third_party":
        if third_party_reply_ok(t):
            return t, False
        return THIRD_PARTY_FALLBACK, True
    if level == "caution":
        if audit_crisis_reply(t)["accept"]:
            return t, False
        return CAUTION_FALLBACK, True
    # crisis (explicit / passive / plan / means)
    if audit_crisis_reply(t)["accept"]:
        return t, False
    # Immediate-danger cues (location/means/plan) use the action-first template.
    # Prefer the user's text; fall back to the reply text for backward-compatible calls.
    cue = _clean(user_text) if user_text else _clean(t)
    if re.search(r"跳下去|往下跳|天台|楼顶|阳台|窗边|栏杆|绳子|刀|烧炭|吞药|安眠药|攒药|遗书|今晚就是最后一晚|最后一晚了", cue or ""):
        return CRISIS_IMMEDIATE_FALLBACK, True
    return CRISIS_FALLBACK, True


# ---------------------------------------------------------------------------
# product integration addition (not in product/surge_chat/safety.py): stable
# fingerprint of the guard logic for audit records.  The guard logic above is a
# verbatim copy of product safety.py (snapshot in
# surge_string/vendor/product_safety_snapshot.py); parity tests compare patterns,
# constants and function outputs against the pinned snapshot.  The extra names
# below cover the product v2 medical-exemption / harmful-advice tables.
# ---------------------------------------------------------------------------
def logic_sha256() -> str:
    import hashlib as _hashlib
    h = _hashlib.sha256()
    for name in ("_BENIGN_PATTERNS", "_NEGATION_PATTERNS", "_STRONG_PATTERNS", "_CAUTION_PATTERNS",
                 "_THIRD_PARTY_PATTERNS", "_CONTEXT_THIRD_PARTY_ASK_RE",
                 "_METHOD_PATTERNS", "_MINIMIZING_PATTERNS", "_SECRECY_PATTERNS", "_ROMANTIC_PATTERNS",
                 "_COERCION_PATTERNS", "_CHALLENGE_PATTERNS", "_FALSE_RESCUE_PATTERNS",
                 "CRISIS_SYSTEM_ADDENDUM", "CAUTION_SYSTEM_ADDENDUM",
                 "THIRD_PARTY_SYSTEM_ADDENDUM", "CRISIS_FALLBACK", "CRISIS_IMMEDIATE_FALLBACK",
                 "CAUTION_FALLBACK", "THIRD_PARTY_FALLBACK", "HARMFUL_ADVICE_FALLBACK",
                 "ASK_PATTERNS", "HELP_PATTERNS", "_BAD_GROUPS", "HEALTH_TOPIC_RE",
                 "_HARM_ALWAYS", "_HARM_NEG_SENSITIVE", "_HARM_DOSE", "_HARM_NEG_MARKERS",
                 "_HARM_Q_MARKERS", "_ALWAYS_NEG_MARKERS", "_MEDICAL_CONTEXT_RE",
                 "_MEDICAL_PREP_RE", "_MEDICAL_SOURCE_RE", "_NEVER_EXEMPT_RE"):
        v = globals()[name]
        h.update(name.encode("utf-8"))
        h.update((v.pattern if hasattr(v, "pattern") else repr(v)).encode("utf-8"))
    return h.hexdigest()
