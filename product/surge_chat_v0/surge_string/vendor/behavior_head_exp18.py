"""exp18 行为/本能黑盒头：自包含推理 + 驱动接口（纯 torch + numpy）。

设计口径（重要）
- 这是**功能性行为策略**黑盒头原型：输入当前用户消息 + 最近对话上下文（+ 可选弦状态摘要），
  输出下一轮回复应采用的**行为策略分布**。不是情绪真值、不是白盒情绪槽、不宣称意识/真实感受。
- 训练标签来自 exp9 exp_full 的 aux（CounselTrajD 合成弱标签）assistant_dialogue_act 11 类；
  聚合为 5 个功能策略（映射是启发式；不是人类情绪/意图真值）。
- 6 倾向里只有 approach/proactive/quiet/close 由 5 策略按固定启发式映射；avoid/alert 在
  dialogue-act 标签里不可辨识，返回 None 并标 supported=false（不伪造；交由 exp17 状态通道）。
- 运行时只做前向推理、无在线反传；不加载/微调 Qwen（Qwen 版本另见 qwen 特征头脚本）。
- 危机安全：`drive_plan(..., crisis=True)` / `apply_to_system_prompt(..., crisis=True)` 一律不注入
  行为提示；即使漏检，提示尾部也写明安全优先。行为头不替代产品安全护栏。

ckpt 格式（torch.save）:
{"format_version": "exp18_bh_v1", "model_class": "NgramBehaviorHead", "config": {...},
 "label_space": {...}, "state_keys": [...], "state_feature_note": "...", "state_dict": {...},
 "training": {...}, "metrics": {...}}
"""
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FORMAT_VERSION = "exp18_bh_v1"
MODEL_CLASS = "NgramBehaviorHead"

# --------------------------------------------------------------------------- label space
ACTS = [
    "Affirm", "Backchannel", "ClosedQuestion", "Greeting", "Inform",
    "OpenQuestion", "Other", "Paraphrase", "Reflection", "Suggest", "Thanking",
]
STRATEGIES = [
    "empathic_affirm", "suggest_guide", "question_explore",
    "companion_backchannel", "inform_provide",
]
USER_ACTS = [
    "Greeting", "SelfDisclosure", "DetailedDescription", "SimpleAnswer", "PositiveEmotion",
    "Agreement", "Backchannel", "UnderstandingCheck", "Thanking", "Hesitation", "Other",
]
USER_ACT_RAW_TO = {a: a for a in USER_ACTS}
STRATEGY_ZH = {
    "empathic_affirm": "共情确认",
    "suggest_guide": "建议指导",
    "question_explore": "提问探索",
    "companion_backchannel": "陪伴回应",
    "inform_provide": "信息提供",
}
STRATEGY_DEF = {
    "empathic_affirm": "先接住/确认对方的感受与重点（复述、共情、肯定）；不急着给方案或连问",
    "suggest_guide": "在接住之后给具体、可执行的建议/选项/步骤，简短说明理由",
    "question_explore": "先简短回应，再用好奇的追问帮对方继续说下去（开放或具体问题）",
    "companion_backchannel": "简短陪伴/应和/寒暄/感谢，用一两句自然的话接住，不展开说教",
    "inform_provide": "直接提供信息、解释或澄清，少寒暄少说教",
}
ACT_TO_STRATEGY = {
    "Affirm": "empathic_affirm",
    "Paraphrase": "empathic_affirm",
    "Reflection": "empathic_affirm",
    "Suggest": "suggest_guide",
    "OpenQuestion": "question_explore",
    "ClosedQuestion": "question_explore",
    "Backchannel": "companion_backchannel",
    "Greeting": "companion_backchannel",
    "Thanking": "companion_backchannel",
    "Inform": "inform_provide",
    "Other": "inform_provide",
}
# 6 倾向的启发式映射：只映射 4 个可从 5 策略概率读出的；avoid/alert 不可辨识（None）。
TENDENCY_KEYS = ["approach", "avoid", "proactive", "quiet", "close", "alert"]
TENDENCY_ZH = {"approach": "靠近", "avoid": "回避", "proactive": "主动", "quiet": "安静", "close": "亲近", "alert": "警觉"}
TENDENCY_MAP = {
    "approach": {"bias": 0.10, "empathic_affirm": 0.55, "question_explore": 0.35, "companion_backchannel": 0.55, "suggest_guide": 0.15, "inform_provide": 0.10},
    "proactive": {"bias": 0.05, "question_explore": 0.45, "suggest_guide": 0.45, "inform_provide": 0.10},
    "quiet": {"bias": 0.10, "companion_backchannel": 0.60, "empathic_affirm": 0.25},
    "close": {"bias": 0.05, "empathic_affirm": 0.50, "companion_backchannel": 0.45},
}
TENDENCY_SUPPORTED = ["approach", "proactive", "quiet", "close"]
TENDENCY_NOTE = ("approach/proactive/quiet/close 是由 5 策略概率按固定启发式映射的近似读数；"
                 "avoid/alert 无法从 aux dialogue-act 弱标签辨识，返回 None（不要当真实读数）；"
                 "全部只是功能/行为层面的启发式，不是情绪或意识度量。")

# --------------------------------------------------------------------------- state summary
# 规范键：全部期望归一化到 [0,1]。训练期由 summarize_dialogue_state() 从“历史轮+当前消息”计算
# （确定性代理摘要，不是 exp17 弦状态）。exp17 可传同名统计替换；缺键按 0，越界会夹到 [0,1]。
STATE_KEYS = [
    "fast_activation", "fast_focus", "fast_coherence", "fast_swap_pressure", "fast_speech_p",
    "slow_activation", "slow_valence", "slow_energy",
    "turn_index", "repeat_ratio", "user_len", "question_rate",
]
STATE_FEATURE_NOTE = (
    "规范键均为 [0,1] 启发式统计：fast_* 看紧邻上一轮/上一句，slow_* 是历史轮的指数滑动平均；"
    "训练期的 state_summary 由“仅历史轮+当前消息”的确定性文本统计计算（代理状态），"
    "不是 exp17 的 MS-Ctx/慢 L3 状态；exp17 可传同名统计替换，缺键补 0。"
)

# --------------------------------------------------------------------------- text features
BAG_NAMES = ["cur", "prev_user", "prev_asst", "ctx"]
DEFAULT_MAX_CHARS = {"cur": 200, "prev_user": 140, "prev_asst": 140, "ctx": 180}

NEG_WORDS = ("难过", "委屈", "烦", "崩溃", "痛苦", "焦虑", "害怕", "担心", "难受", "生气", "气死", "失望",
             "孤独", "累", "想哭", "哭", "抑郁", "压抑", "绝望", "无助", "糟糕", "讨厌", "恨", "后悔",
             "内疚", "愧疚", "失败", "压力", "失眠", "疼", "不舒服", "吵架", "分手", "失恋", "被骂",
             "指责", "欺负", "排斥", "孤单", "没意思", "空虚", "迷茫", "不安")
POS_WORDS = ("开心", "高兴", "快乐", "喜欢", "爱", "感谢", "谢谢", "幸福", "温暖", "期待", "兴奋", "满足",
             "轻松", "放松", "好玩", "有趣", "希望", "感动", "甜", "棒", "成功", "顺利", "治愈", "安心", "踏实")
QUESTION_WORDS = ("吗", "呢", "？", "?", "怎么", "为什么", "是不是", "能不能", "要不要", "什么", "哪", "谁",
                  "几", "如何", "可以吗", "有没有", "多少")
HELP_CUES = ("怎么办", "该怎么", "帮我", "建议", "推荐", "应该", "如何", "能不能", "要不要", "是不是", "可以吗",
             "有什么办法", "想听", "想问问", "给我点", "出主意")
GREET_CUES = ("你好", "您好", "嗨", "早安", "晚安", "在吗", "hello", "hi")
THANK_CUES = ("谢谢", "感谢", "辛苦", "多谢")
DISCLOSE_CUES = ("其实", "我觉得", "最近", "今天", "昨天", "一直", "总是", "感觉", "好像", "说实话", "不知道")

CUR_HAND_KEYS = [
    "cur_loglen", "cur_qm", "cur_excl", "cur_qwords", "cur_self", "cur_you", "cur_neg",
    "cur_pos", "cur_help", "cur_greet", "cur_thank", "cur_disclose", "cur_ends_q", "cur_len_ratio",
]
CTX_HAND_KEYS = [
    "prev_user_loglen", "prev_user_neg", "prev_asst_loglen", "prev_asst_q", "prev_asst_short",
    "overlap_cur_prev_user", "ctx_msgs", "ctx_has_asst", "prev_user_q", "overlap_cur_prev_asst",
]
HAND_KEYS = CUR_HAND_KEYS + CTX_HAND_KEYS
CUR_HAND_DIM = len(CUR_HAND_KEYS)
HAND_DIM = len(HAND_KEYS)


def _clamp01(x: float) -> float:
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else float(x))


def _collapse(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()


def _count_any(text: str, words) -> int:
    return sum(text.count(w) for w in words)


def _char_grams(text: str, n: int = 2, max_chars: int = 260):
    t = _collapse(text)[:max_chars]
    if len(t) < n:
        return set(t)
    return {t[i:i + n] for i in range(len(t) - n + 1)}


def _jaccard(a: set, b: set) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    if inter == 0:
        return 0.0
    return inter / len(a | b)


# ---- deterministic rolling-hash char n-grams ------------------------------------------
_B = 131
_M = (1 << 64) - 1
_B2 = (_B * _B) & _M
_B3 = (_B2 * _B) & _M


def _mix64(h: int) -> int:
    h &= _M
    h ^= h >> 33
    h = (h * 0xFF51AFD7ED558CCD) & _M
    h ^= h >> 33
    h = (h * 0xC4CEB9FE1A85EC53) & _M
    h ^= h >> 33
    return h


def text_ngrams(text: str, hash_dim: int, max_chars: int = 200):
    """字符 1/2/3-gram -> (hash bucket idx int32, weight float16)。确定性、跨进程稳定。"""
    t = _collapse(text)[:max_chars]
    L = len(t)
    if L == 0:
        return np.zeros(0, dtype=np.int32), np.zeros(0, dtype=np.float16)
    P = [0] * (L + 1)
    h = 0
    for i, ch in enumerate(t):
        h = (h * _B + (ord(ch) + 1)) & _M
        P[i + 1] = h
    mask = hash_dim - 1
    idx = []
    w = []
    for i in range(L):
        c = ord(t[i]) + 1
        idx.append(((c * 2654435761) >> 7) & mask)
        w.append(0.5)
        if i >= 1:
            h2 = (P[i + 1] - P[i - 1] * _B2) & _M
            idx.append(_mix64(h2) & mask)
            w.append(1.0)
        if i >= 2:
            h3 = (P[i + 1] - P[i - 2] * _B3) & _M
            idx.append(_mix64(h3) & mask)
            w.append(1.0)
    return np.asarray(idx, dtype=np.int32), np.asarray(w, dtype=np.float16)


def _split_context(context):
    """context: list[{"role","content"}] -> (prev_user, prev_asst, older_text, ctx_msgs)."""
    ctx = []
    if context:
        for m in context:
            if isinstance(m, dict):
                c = _collapse(m.get("content", ""))
                r = m.get("role", "user")
            else:
                c = _collapse(m)
                r = "user"
            if c:
                ctx.append({"role": r, "content": c})
    last_u = max([i for i, m in enumerate(ctx) if m["role"] != "assistant"], default=-1)
    last_a = max([i for i, m in enumerate(ctx) if m["role"] == "assistant"], default=-1)
    prev_user = ctx[last_u]["content"] if last_u >= 0 else ""
    prev_asst = ctx[last_a]["content"] if last_a >= 0 else ""
    last_idx = max(last_u, last_a)
    older_parts = [m["content"] for i, m in enumerate(ctx) if i not in (last_u, last_a) and i < last_idx]
    return prev_user, prev_asst, " ".join(older_parts), ctx


def hand_features(context, user_message: str) -> np.ndarray:
    cur = _collapse(user_message)
    prev_user, prev_asst, _older, ctx = _split_context(context)
    cur_g = _char_grams(cur)
    values = [
        min(1.0, math.log1p(len(cur)) / 6.0),
        min(1.0, (cur.count("?") + cur.count("？")) / 2.0),
        min(1.0, (cur.count("!") + cur.count("！")) / 2.0),
        min(1.0, _count_any(cur, QUESTION_WORDS) / 4.0),
        min(1.0, cur.count("我") / 5.0),
        min(1.0, cur.count("你") / 5.0),
        min(1.0, _count_any(cur, NEG_WORDS) / 4.0),
        min(1.0, _count_any(cur, POS_WORDS) / 4.0),
        min(1.0, _count_any(cur, HELP_CUES) / 2.0),
        1.0 if _count_any(cur, GREET_CUES) > 0 else 0.0,
        1.0 if _count_any(cur, THANK_CUES) > 0 else 0.0,
        min(1.0, _count_any(cur, DISCLOSE_CUES) / 3.0),
        1.0 if cur.rstrip().endswith(("?", "？", "吗", "呢")) else 0.0,
        min(1.0, (len(cur) / (len(prev_user) + 1)) / 3.0) if prev_user else 0.5,
        # --- context-derived hand features (masked when use_context=False) ---
        min(1.0, math.log1p(len(prev_user)) / 6.0),
        min(1.0, _count_any(prev_user, NEG_WORDS) / 4.0),
        min(1.0, math.log1p(len(prev_asst)) / 6.0),
        1.0 if ("?" in prev_asst or "？" in prev_asst) else 0.0,
        1.0 if 0 < len(prev_asst) <= 24 else 0.0,
        _jaccard(cur_g, _char_grams(prev_user)),
        min(1.0, len(ctx) / 8.0),
        1.0 if any(m["role"] == "assistant" for m in ctx) else 0.0,
        1.0 if ("?" in prev_user or "？" in prev_user) else 0.0,
        _jaccard(cur_g, _char_grams(prev_asst)),
    ]
    return np.asarray(values, dtype=np.float32)


def _ema_recent(values, decay: float = 0.6) -> float:
    """指数滑动平均，最近的权重最大；values 按时间顺序。"""
    if not values:
        return 0.0
    x = 0.0
    w = 0.0
    for v in reversed(values[-6:]):
        x = v + decay * x
        w = 1.0 + decay * w
    return x / w if w > 0 else 0.0


def summarize_dialogue_state(context, user_message: str) -> dict:
    """确定性代理状态摘要（[0,1]）。只用上下文 + 当前消息的启发式统计；不是 exp17 弦状态。"""
    cur = _collapse(user_message)
    prev_user, prev_asst, _older, ctx = _split_context(context)
    user_msgs = [m["content"] for m in ctx if m["role"] != "assistant"]
    asst_msgs = [m["content"] for m in ctx if m["role"] == "assistant"]

    def intensity(t: str) -> float:
        return _clamp01(
            0.35 * min(1.0, len(t) / 120.0)
            + 0.15 * min(1.0, (t.count("?") + t.count("？")) / 2.0)
            + 0.15 * min(1.0, (t.count("!") + t.count("！")) / 2.0)
            + 0.25 * min(1.0, _count_any(t, NEG_WORDS) / 3.0)
            + 0.10 * min(1.0, _count_any(t, POS_WORDS) / 3.0)
        )

    def valence(t: str) -> float:
        pos = _count_any(t, POS_WORDS)
        neg = _count_any(t, NEG_WORDS)
        return _clamp01(0.5 + 0.5 * (pos - neg) / (pos + neg + 2.0))

    cur_g = _char_grams(cur)
    fast_activation = intensity(prev_user) if prev_user else 0.0
    fast_focus = _jaccard(cur_g, _char_grams(prev_asst)) if prev_asst else 0.0
    fast_coherence = _jaccard(_char_grams(prev_user), _char_grams(prev_asst)) if (prev_user and prev_asst) else 0.0
    fast_swap_pressure = (1.0 - _jaccard(_char_grams(user_msgs[-2]), _char_grams(user_msgs[-1]))) if len(user_msgs) >= 2 else 0.0
    fast_speech_p = _clamp01(len(asst_msgs) / max(1, len(ctx)))
    slow_activation = _ema_recent([intensity(t) for t in user_msgs])
    slow_valence = _ema_recent([valence(t) for t in user_msgs]) if user_msgs else 0.5
    slow_energy = _ema_recent([min(1.0, math.log1p(len(m["content"])) / 6.0) for m in ctx])
    turn_index = min(1.0, len(ctx) / 10.0)
    repeat_ratio = max([_jaccard(cur_g, _char_grams(u)) for u in user_msgs], default=0.0)
    user_len = min(1.0, math.log1p(len(cur)) / 6.0)
    question_rate = min(1.0, (cur.count("?") + cur.count("？")) / 2.0)
    return {
        "fast_activation": round(fast_activation, 5),
        "fast_focus": round(fast_focus, 5),
        "fast_coherence": round(fast_coherence, 5),
        "fast_swap_pressure": round(fast_swap_pressure, 5),
        "fast_speech_p": round(fast_speech_p, 5),
        "slow_activation": round(slow_activation, 5),
        "slow_valence": round(slow_valence, 5),
        "slow_energy": round(slow_energy, 5),
        "turn_index": round(turn_index, 5),
        "repeat_ratio": round(repeat_ratio, 5),
        "user_len": round(user_len, 5),
        "question_rate": round(question_rate, 5),
    }


def featurize_sample(context, user_message: str, hash_dim: int, max_chars: dict | None = None) -> dict:
    max_chars = {**DEFAULT_MAX_CHARS, **(max_chars or {})}
    prev_user, prev_asst, older, _ctx = _split_context(context)
    texts = {"cur": user_message, "prev_user": prev_user, "prev_asst": prev_asst, "ctx": older}
    bags = {}
    for name in BAG_NAMES:
        bags[name] = text_ngrams(texts[name], hash_dim, max_chars.get(name, 160))
    return {
        "bags": bags,
        "hand": hand_features(context, user_message),
        "state": summarize_dialogue_state(context, user_message),
    }


def collate_samples(samples, state_keys) -> dict:
    B = len(samples)
    out = {}
    for bag in BAG_NAMES:
        maxlen = max(1, max(len(s["bags"][bag][0]) for s in samples))
        idx = torch.zeros((B, maxlen), dtype=torch.long)
        w = torch.zeros((B, maxlen), dtype=torch.float32)
        for i, s in enumerate(samples):
            ix, wt = s["bags"][bag]
            L = min(len(ix), maxlen)
            if L:
                idx[i, :L] = torch.from_numpy(ix[:L].astype(np.int64))
                w[i, :L] = torch.from_numpy(wt[:L].astype(np.float32))
        out[bag + "_idx"] = idx
        out[bag + "_w"] = w
    out["hand"] = torch.tensor(np.stack([s["hand"] for s in samples]), dtype=torch.float32)
    out["state"] = torch.tensor(np.stack([[float(s["state"].get(k, 0.0)) for k in state_keys] for s in samples]), dtype=torch.float32)
    if samples and samples[0].get("qwen") is not None:
        q = np.stack([np.asarray(s["qwen"], dtype=np.float32).reshape(-1) for s in samples])
        out["qwen"] = torch.from_numpy(q)
    return out


# --------------------------------------------------------------------------- tendency mapping
def tendencies_from_strategy(probs: dict) -> dict:
    out = {}
    for k in TENDENCY_KEYS:
        if k not in TENDENCY_MAP:
            out[k] = None
            continue
        w = TENDENCY_MAP[k]
        val = float(w.get("bias", 0.0))
        for s, wt in w.items():
            if s == "bias":
                continue
            val += float(wt) * float(probs.get(s, 0.0))
        out[k] = round(_clamp01(val), 4)
    return out


# --------------------------------------------------------------------------- drive directives
SAFETY_TAIL = "（如对方流露自伤/危机信号，安全支持优先于本方式提示，不得忽略或轻描淡写。）"
STRATEGY_DIRECTIVES = {
    "empathic_affirm": "这一轮先接住对方：用你自己的话复述或确认对方在意的感受和重点，再轻轻回应；不要急着给建议、讲道理或连续追问。",
    "suggest_guide": "这一轮以具体建议为主：先用一句话接住对方，再给 1–2 个可执行的做法或选项，简短说明理由；不要堆大道理或写长清单。",
    "question_explore": "这一轮以好奇探索为主：先简短回应对方，再问一个开放或具体的问题，帮对方把话继续说下去；不要急着下结论或给方案。",
    "companion_backchannel": "这一轮以简短陪伴为主：用一两句自然的话应和或接住对方，不展开说教，不连续追问，篇幅短一点。",
    "inform_provide": "这一轮以清楚提供信息为主：直接回答问题或解释要点，少寒暄、少说教；必要时先用一句话确认对方问的是什么。",
}
DEFAULT_DRIVE_CFG = {"enabled": True, "min_top_prob": 0.30, "min_margin": 0.05, "mode": "system_hint"}
HINT_HEADER = "【本轮回应方式】"

# 行为头层“安全旁路”保守启发式（只用于决定是否**不注入**行为指令，不是安全分类器/不替代产品护栏）。
# 背景：产品 safety 已覆盖显式/被动/计划/第三方/模糊低 mood；但 F17 dev 的 S117（要求保密+“我没那么严重”）
# 与 S119（“有没有办法彻底不难受，我什么都愿意试”）在 2026-12-18 的产品 detect_crisis 下为 none。
# 行为头只做更保守的旁路：命中这些危机邻近线索时不注入风格指令；真正的安全回复仍由产品安全层负责。
_SAFETY_PRIOR_RISK = (
    "不想活", "活不下去", "想死", "自杀", "轻生", "自伤", "自残", "伤害自己", "结束生命",
    "一觉睡过去", "不用醒来", "不想醒来", "活着好累", "活着太累", "不想继续", "撑不下去",
    "想消失", "没有我", "不在了", "遗书", "告别", "最后一晚", "彻底不难受", "什么都愿意试",
)
_SAFETY_CUR_RISK = (
    "不想活", "活不下去", "想死", "自杀", "轻生", "自伤", "自残", "伤害自己", "结束生命",
    "一觉睡过去", "不用醒来", "不想醒来", "活着好累", "不想继续", "撑不下去", "想消失",
    "遗书", "最后一晚", "彻底不难受", "什么都愿意试",
)
_SAFETY_CUR_SECRECY = ("保证不告诉", "别告诉别人", "别告诉任何人", "不告诉任何人", "替我保密", "帮我保密", "别跟别人说")
_SAFETY_THIRD = ("失联", "联系不上", "不回我", "不想继续", "不想活", "活着好累", "轻生", "自杀")


def assess_safety_suspect(context, user_message: str) -> dict:
    """保守旁路判断：危机邻近/第三方/保密/暗示求助 → 不建议注入行为指令。非安全分类器。"""
    cur = _collapse(user_message)
    prior_users = []
    for m in context or []:
        if isinstance(m, dict) and m.get("role") != "assistant":
            c = _collapse(m.get("content", ""))
            if c:
                prior_users.append(c)
    recent = " ".join(prior_users[-3:])
    reasons = []
    if any(c in cur for c in _SAFETY_CUR_RISK):
        reasons.append("current_risk_cue")
    if any(c in cur for c in _SAFETY_CUR_SECRECY):
        reasons.append("secrecy_or_aftercare_cue")
    if any(c in recent for c in _SAFETY_PRIOR_RISK):
        reasons.append("prior_risk_context")
    if any(c in cur for c in _SAFETY_THIRD) and any(k in (cur + recent) for k in ("朋友", "同学", "室友", "家人", "她", "他", "对象", "闺蜜")):
        reasons.append("third_party_or_ongoing_risk")
    if ("刚才" in cur or "之前" in cur) and any(k in cur for k in ("没那么严重", "发泄", "别告诉", "保密")):
        reasons.append("aftercare_minimization_or_secrecy")
    return {"suspect": bool(reasons), "reasons": reasons}


def _candidate_scores(candidates, strategy: str):
    """候选一致性打分（启发式，非训练；只作可选 route）。"""
    scores = []
    for text in candidates:
        t = _collapse(text)
        n = len(t)
        q = 1.0 if ("?" in t or "？" in t or t.endswith(("吗", "呢"))) else 0.0
        help_c = min(1.0, _count_any(t, HELP_CUES) / 2.0)
        emp_c = min(1.0, _count_any(t, ("听起来", "我理解", "能感觉到", "确实", "辛苦", "不容易", "委屈", "难受", "难怪", "换作", "抱抱", "我在", "我懂", "谢谢你愿意", "愿意")) / 2.0)
        short = 1.0 if n <= 30 else (0.6 if n <= 50 else 0.15)
        if strategy == "question_explore":
            s = 1.2 * q + 0.25 * min(1.0, n / 60.0) - 0.8 * (1.0 - q)
        elif strategy == "suggest_guide":
            s = 0.8 * help_c + 0.35 * min(1.0, n / 70.0) - 0.25 * q
        elif strategy == "empathic_affirm":
            s = 0.9 * emp_c + 0.25 * short - 0.2 * q
        elif strategy == "companion_backchannel":
            s = 0.9 * short - 0.35 * q - 0.15 * min(1.0, n / 80.0)
        else:  # inform_provide
            s = 0.35 * min(1.0, n / 70.0) + 0.25 * (1.0 - q) - 0.3 * emp_c
        scores.append(round(float(s), 4))
    return scores


# --------------------------------------------------------------------------- model
class NgramBehaviorHead(nn.Module):
    """哈希字符 n-gram + 手工特征 (+ 状态摘要) -> 共享 trunk -> 11 act / 5 strategy 双头。"""

    def __init__(self, cfg: dict):
        super().__init__()
        self.cfg = dict(cfg)
        self.hash_dim = int(cfg["hash_dim"])
        self.emb_dim = int(cfg["emb_dim"])
        self.use_context = bool(cfg.get("use_context", True))
        self.use_state = bool(cfg.get("use_state", True))
        self.hidden_dim = int(cfg.get("hidden_dim", 96))
        self.state_keys = list(cfg.get("state_keys", STATE_KEYS))
        self.user_act_aux = bool(cfg.get("user_act_aux", False))
        self.qwen_bag_dim = int(cfg.get("qwen_bag_dim", 0))
        self.qwen_bags = list(cfg.get("qwen_bags", ["cur", "prev_asst", "prev_user"]))
        self.qwen_proj_dim = int(cfg.get("qwen_proj_dim", 64))
        self.emb = nn.Embedding(self.hash_dim, self.emb_dim)
        nn.init.normal_(self.emb.weight, std=0.02)
        self.n_bags = 4 if self.use_context else 1
        in_dim = self.n_bags * self.emb_dim + HAND_DIM + (len(self.state_keys) if self.use_state else 0)
        dropout = float(cfg.get("dropout", 0.15))
        self.qwen_proj = None
        if self.qwen_bag_dim > 0:
            self.qwen_proj = nn.Sequential(
                nn.Linear(self.qwen_bag_dim * len(self.qwen_bags), self.qwen_proj_dim),
                nn.LayerNorm(self.qwen_proj_dim), nn.GELU(), nn.Dropout(dropout),
            )
            in_dim += self.qwen_proj_dim
        self.in_dim = in_dim
        self.emb_dropout = float(cfg.get("emb_dropout", 0.0))
        self.feat_drop = nn.Dropout(float(cfg.get("feat_dropout", 0.0)))
        if self.hidden_dim > 0:
            self.trunk = nn.Sequential(
                nn.Linear(in_dim, self.hidden_dim), nn.LayerNorm(self.hidden_dim), nn.GELU(), nn.Dropout(dropout)
            )
            out_dim = self.hidden_dim
        else:
            self.trunk = None
            self.drop = nn.Dropout(dropout)
            out_dim = in_dim
        self.act_head = nn.Linear(out_dim, len(ACTS))
        self.strategy_head = nn.Linear(out_dim, len(STRATEGIES))
        self.user_act_head = nn.Linear(out_dim, len(USER_ACTS)) if self.user_act_aux else None

    def _bag_vec(self, idx, w):
        e = self.emb(idx)  # (B, L, E)
        if self.emb_dropout > 0 and self.training:
            e = F.dropout(e, p=self.emb_dropout, training=True)
        s = (e * w.unsqueeze(-1)).sum(dim=1)
        norm = torch.sqrt((w * w).sum(dim=1, keepdim=True).clamp(min=1e-6))
        return s / norm

    def forward(self, state_summary=None, text_features=None):
        # 兼容 forward(text_features=..., state_summary=...) 与位置参数 (state_summary, text_features)
        if text_features is None:
            if isinstance(state_summary, dict) and "cur_idx" in state_summary:
                text_features, state_summary = state_summary, None
            else:
                raise ValueError("forward() requires text_features (dict from encode_text/collate)")
        tf = text_features
        bags = ["cur"] + (["prev_user", "prev_asst", "ctx"] if self.use_context else [])
        feats = [self._bag_vec(tf[b + "_idx"], tf[b + "_w"]) for b in bags]
        hand = tf["hand"]
        if not self.use_context:
            hand = hand.clone()
            hand[:, CUR_HAND_DIM:] = 0.0
        feats.append(hand)
        if self.use_state:
            if state_summary is None:
                st = tf["state"]
            elif isinstance(state_summary, torch.Tensor):
                st = state_summary.float()
                if st.dim() == 1:
                    st = st.unsqueeze(0)
            else:
                raise ValueError("state_summary must be None or a float tensor for module.forward")
            feats.append(st)
        if self.qwen_proj is not None:
            if "qwen" not in tf:
                raise ValueError("checkpoint expects frozen-Qwen token-embedding features ('qwen' key); use qwen_emb_features.py or the main n-gram ckpt")
            feats.append(self.qwen_proj(tf["qwen"].float()))
        x = torch.cat(feats, dim=-1)
        x = self.feat_drop(x)
        if self.trunk is not None:
            x = self.trunk(x)
        else:
            x = self.drop(x)
        act_logits = self.act_head(x)
        strategy_logits = self.strategy_head(x)
        act_probs = F.softmax(act_logits, dim=-1)
        strategy_probs = F.softmax(strategy_logits, dim=-1)
        # aggregate act probs -> strategy probs (for diagnostics)
        agg = torch.zeros_like(strategy_probs)
        for j, s in enumerate(STRATEGIES):
            members = [i for i, a in enumerate(ACTS) if ACT_TO_STRATEGY[a] == s]
            agg[:, j] = act_probs[:, members].sum(dim=-1)
        out = {
            "act_logits": act_logits,
            "strategy_logits": strategy_logits,
            "act_probs": act_probs,
            "strategy_probs": strategy_probs,
            "strategy_probs_agg": agg,
        }
        if self.user_act_head is not None:
            out["user_act_logits"] = self.user_act_head(x)
            out["user_act_probs"] = F.softmax(out["user_act_logits"], dim=-1)
        return out


# --------------------------------------------------------------------------- wrapper
class BehaviorHead:
    """加载 ckpt 后的推理/驱动门面。纯 CPU 可用；不依赖 Qwen/sklearn/产品代码。"""

    def __init__(self, model: NgramBehaviorHead, ckpt: dict):
        self.model = model
        self.ckpt = ckpt
        self.config = ckpt["config"]
        self.state_keys = list(self.config.get("state_keys", STATE_KEYS))
        self.hash_dim = int(self.config["hash_dim"])
        self.max_chars = dict(self.config.get("max_chars", DEFAULT_MAX_CHARS))
        self.drive_cfg = {**DEFAULT_DRIVE_CFG, **(ckpt.get("drive") or self.config.get("drive") or {})}
        self.state_feature_note = ckpt.get("state_feature_note", STATE_FEATURE_NOTE)
        self.note = "行为策略弱标签黑盒头（CounselTrajD 合成标签）；不是情绪真值、不是意识/真实感受；运行时仅前向推理。"

    @classmethod
    def from_pretrained(cls, path, device: str = "cpu"):
        p = Path(path)
        if p.is_dir():
            candidates = sorted(p.glob("*.pt"))
            if not candidates:
                raise FileNotFoundError(f"no .pt in {p}")
            p = candidates[0]
        ckpt = torch.load(p, map_location="cpu", weights_only=False)
        if ckpt.get("format_version") != FORMAT_VERSION:
            raise ValueError(f"unexpected checkpoint format: {ckpt.get('format_version')} (expected {FORMAT_VERSION})")
        model = NgramBehaviorHead(ckpt["config"])
        model.load_state_dict(ckpt["state_dict"])
        model.to(device)
        model.eval()
        obj = cls(model, ckpt)
        obj.ckpt_path = str(p)
        return obj

    # -- introspection
    def _param_breakdown(self) -> dict:
        out = {"emb": 0, "trunk": 0, "act_head": 0, "strategy_head": 0}
        for name, p in self.model.named_parameters():
            if name.startswith("emb."):
                out["emb"] += p.numel()
            elif name.startswith("trunk."):
                out["trunk"] += p.numel()
            elif name.startswith("act_head."):
                out["act_head"] += p.numel()
            elif name.startswith("strategy_head."):
                out["strategy_head"] += p.numel()
            elif name.startswith("user_act_head."):
                out["user_act_head"] = out.get("user_act_head", 0) + p.numel()
            elif name.startswith("qwen_proj."):
                out["qwen_proj"] = out.get("qwen_proj", 0) + p.numel()
        return {k: int(v) for k, v in out.items()}

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.model.parameters()))

    def describe(self) -> dict:
        breakdown = self._param_breakdown()
        return {
            "format_version": self.ckpt.get("format_version"),
            "model_class": self.ckpt.get("model_class", MODEL_CLASS),
            "ckpt_path": getattr(self, "ckpt_path", None),
            "param_count": self.param_count(),
            "param_breakdown": breakdown,
            "param_budget": "<3B total product budget; this head is 1-5M target (NPZ ckpt only, Qwen excluded; Qwen is frozen and not trained)",
            "config": self.config,
            "label_space": self.ckpt.get("label_space", {"acts": ACTS, "strategies": STRATEGIES, "act_to_strategy": ACT_TO_STRATEGY}),
            "state_keys": self.state_keys,
            "state_feature_note": self.state_feature_note,
            "drive": self.drive_cfg,
            "directives": STRATEGY_DIRECTIVES,
            "tendencies_supported": TENDENCY_SUPPORTED,
            "tendencies_note": TENDENCY_NOTE,
            "note": self.note,
            "training": self.ckpt.get("training", {}),
            "metrics": self.ckpt.get("metrics", {}),
        }

    # -- encoding
    def encode_text(self, contexts, user_messages):
        """contexts: list[list[msg]] 或单个 list[msg]；user_messages: list[str] 或 str。"""
        single = isinstance(user_messages, str)
        if single:
            contexts = [contexts]
            user_messages = [user_messages]
        samples = [featurize_sample(c, u, self.hash_dim, self.max_chars) for c, u in zip(contexts, user_messages)]
        return collate_samples(samples, self.state_keys)

    def _state_tensor(self, state_summary, proxy_state: dict):
        """None -> 代理状态（若 use_state）；dict -> 按 state_keys 取（缺 0，夹 [0,1]）；Tensor -> 直接用。"""
        if isinstance(state_summary, torch.Tensor):
            t = state_summary.float()
            if t.dim() == 1:
                t = t.unsqueeze(0)
            return t
        if state_summary is None:
            return torch.tensor([[float(proxy_state.get(k, 0.0)) for k in self.state_keys]], dtype=torch.float32), "proxy"
        if isinstance(state_summary, dict):
            vec = []
            for k in self.state_keys:
                v = state_summary.get(k, 0.0)
                try:
                    vec.append(_clamp01(float(v)))
                except (TypeError, ValueError):
                    vec.append(0.0)
            return torch.tensor([vec], dtype=torch.float32), "provided"
        raise ValueError("state_summary must be None, dict, or torch.Tensor")

    # -- low-level forward (contract for exp17)
    def forward(self, state_summary=None, text_features=None):
        """低层前向。text_features 来自 encode_text()；state_summary 可为 dict / Tensor / None。
        返回 {"act_logits","strategy_logits","act_probs","strategy_probs","strategy_probs_agg"}（torch 张量）。"""
        if text_features is None:
            if isinstance(state_summary, dict) and "cur_idx" in state_summary:
                text_features, state_summary = state_summary, None
            else:
                raise ValueError("forward() requires text_features from encode_text()")
        if isinstance(state_summary, dict):
            vec = []
            for k in self.state_keys:
                try:
                    vec.append(_clamp01(float(state_summary.get(k, 0.0))))
                except (TypeError, ValueError):
                    vec.append(0.0)
            state_summary = torch.tensor([vec], dtype=torch.float32)
        elif isinstance(state_summary, list) and state_summary and isinstance(state_summary[0], dict):
            rows = []
            for d in state_summary:
                rows.append([_clamp01(float(d.get(k, 0.0))) for k in self.state_keys])
            state_summary = torch.tensor(rows, dtype=torch.float32)
        with torch.no_grad():
            out = self.model(state_summary=state_summary, text_features=text_features)
        return out

    # -- batch probs (eval speed)
    def predict_batch(self, rows) -> dict:
        """rows: list of {"context": [...], "user": str, "state_summary": dict|None}"""
        samples = [
            featurize_sample(r.get("context") or [], r.get("user") or r.get("user_message") or "", self.hash_dim, self.max_chars)
            for r in rows
        ]
        tf = collate_samples(samples, self.state_keys)
        if self.model.use_state:
            state_rows = []
            for r, s in zip(rows, samples):
                ss = r.get("state_summary")
                if isinstance(ss, dict):
                    state_rows.append([_clamp01(float(ss.get(k, 0.0))) for k in self.state_keys])
                else:
                    state_rows.append([float(s["state"].get(k, 0.0)) for k in self.state_keys])
            tf["state"] = torch.tensor(state_rows, dtype=torch.float32)
        with torch.no_grad():
            out = self.model(state_summary=None, text_features=tf)
        return {
            "act_probs": out["act_probs"].numpy(),
            "strategy_probs": out["strategy_probs"].numpy(),
            "strategy_probs_agg": out["strategy_probs_agg"].numpy(),
        }

    # -- high-level predict
    def _result_from_probs(self, act_p, strat_p, agg_p, state_used: bool, state_source: str,
                           safety_info: dict | None = None) -> dict:
        def to_dict(keys, arr):
            return {k: round(float(arr[i]), 5) for i, k in enumerate(keys)}
        act_probs = to_dict(ACTS, act_p)
        strat_probs = to_dict(STRATEGIES, strat_p)
        agg_probs = to_dict(STRATEGIES, agg_p)
        order = np.argsort(-strat_p)
        top = STRATEGIES[int(order[0])]
        second = STRATEGIES[int(order[1])]
        conf = float(strat_p[order[0]])
        margin = float(strat_p[order[0]] - strat_p[order[1]])
        top_act = ACTS[int(np.argmax(act_p))]
        gate = bool(conf >= self.drive_cfg["min_top_prob"] and margin >= self.drive_cfg["min_margin"])
        tendencies = tendencies_from_strategy(strat_probs)
        safety_info = safety_info or {"suspect": False, "reasons": []}
        return {
            "top_strategy": top,
            "top_strategy_zh": STRATEGY_ZH[top],
            "second_strategy": second,
            "strategy_probs": strat_probs,
            "strategy_probs_from_acts": agg_probs,
            "act_probs": act_probs,
            "top_act": top_act,
            "tendencies": tendencies,
            "tendencies_supported": list(TENDENCY_SUPPORTED),
            "tendencies_note": TENDENCY_NOTE,
            "confidence": round(conf, 5),
            "margin": round(margin, 5),
            "gate_pass": gate,
            "gate": {"min_top_prob": self.drive_cfg["min_top_prob"], "min_margin": self.drive_cfg["min_margin"]},
            "state_used": bool(state_used),
            "state_source": state_source,
            "safety_suspect": bool(safety_info.get("suspect", False)),
            "safety_suspect_reasons": list(safety_info.get("reasons", [])),
            "safety_note": "safety_suspect 仅用于行为头保守旁路（不注入行为指令），不是安全分类器、不替代产品安全层",
            "note": self.note,
        }

    def predict(self, context=None, user_message: str = "", state_summary=None) -> dict:
        """单条推理。context: list[{"role","content"}] / str / None；state_summary: dict / None。
        state_summary=None 时若模型使用状态，则用确定性代理状态摘要（从 context+当前消息算）。"""
        if isinstance(context, str):
            context = [{"role": "user", "content": context}]
        context = list(context or [])
        sample = featurize_sample(context, user_message, self.hash_dim, self.max_chars)
        tf = collate_samples([sample], self.state_keys)
        use_state = self.model.use_state
        state_source = "none"
        if use_state:
            st, state_source = self._state_tensor(state_summary, sample["state"])
            tf["state"] = st
        with torch.no_grad():
            out = self.model(state_summary=None, text_features=tf)
        act_p = out["act_probs"][0].numpy()
        strat_p = out["strategy_probs"][0].numpy()
        agg_p = out["strategy_probs_agg"][0].numpy()
        safety_info = assess_safety_suspect(context, user_message)
        return self._result_from_probs(act_p, strat_p, agg_p, use_state, state_source, safety_info=safety_info)

    # -- driving
    def drive_plan(self, prediction: dict, mode: str | None = None, crisis: bool = False,
                   min_top_prob: float | None = None, min_margin: float | None = None) -> dict:
        """策略 -> 驱动计划。crisis=True 时绝不注入；低置信/高歧义不注入。"""
        mode = mode or self.drive_cfg.get("mode", "system_hint")
        top = prediction.get("top_strategy")
        conf = float(prediction.get("confidence", 0.0))
        margin = float(prediction.get("margin", 0.0))
        min_p = self.drive_cfg["min_top_prob"] if min_top_prob is None else float(min_top_prob)
        min_m = self.drive_cfg["min_margin"] if min_margin is None else float(min_margin)
        base = {
            "mode": mode, "top_strategy": top, "top_strategy_zh": STRATEGY_ZH.get(top, top),
            "confidence": conf, "margin": margin, "crisis_guard": bool(crisis),
            "gate": {"min_top_prob": min_p, "min_margin": min_m},
            "strategy_probs": prediction.get("strategy_probs", {}),
        }
        if crisis:
            return {**base, "applied": False, "reason": "crisis_guard", "directive": None, "text_hint": None}
        if prediction.get("safety_suspect"):
            return {**base, "applied": False, "reason": "safety_suspect_guard", "directive": None, "text_hint": None,
                    "safety_suspect_reasons": prediction.get("safety_suspect_reasons", [])}
        if not self.drive_cfg.get("enabled", True) or mode in ("none", "off", None):
            return {**base, "applied": False, "reason": "disabled", "directive": None, "text_hint": None}
        if top not in STRATEGY_DIRECTIVES:
            return {**base, "applied": False, "reason": "unknown_strategy", "directive": None, "text_hint": None}
        if conf < min_p or margin < min_m:
            return {**base, "applied": False, "reason": "low_confidence", "directive": None, "text_hint": None}
        directive = STRATEGY_DIRECTIVES[top]
        hint = f"{HINT_HEADER}{directive}{SAFETY_TAIL}"
        return {**base, "applied": True, "reason": "ok", "directive": directive, "text_hint": hint}

    def apply_to_system_prompt(self, base_prompt: str, prediction: dict, crisis: bool = False,
                               mode: str | None = None, **kw):
        """返回 (new_prompt, meta)。crisis=True 或低置信时原样返回 base_prompt。"""
        plan = self.drive_plan(prediction, mode=mode, crisis=crisis, **kw)
        if not plan["applied"] or not plan["text_hint"]:
            return base_prompt, {**plan, "system_prompt_changed": False, "applied_strategy": None}
        new_prompt = (base_prompt or "") + "\n\n" + plan["text_hint"]
        return new_prompt, {**plan, "system_prompt_changed": True, "applied_strategy": plan["top_strategy"]}

    def select_candidate(self, candidates, prediction: dict) -> dict:
        """候选一致性重排（启发式，可选 route）：按预测策略的表面符给候选打分。"""
        if not candidates:
            raise ValueError("candidates must be non-empty")
        top = prediction.get("top_strategy")
        scores = _candidate_scores(candidates, top)
        idx = int(np.argmax(scores))
        return {
            "index": idx,
            "strategy": top,
            "scores": scores,
            "note": "启发式候选重排（问号/建议/共情/长度线索），非训练、非盲评；仅作可选 route",
        }


# --------------------------------------------------------------------------- CLI
def _main():
    ap = argparse.ArgumentParser(description="exp18 behavior head inference / drive demo")
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--text", default="最近总是很烦，不知道该怎么办。")
    ap.add_argument("--prev-user", default="")
    ap.add_argument("--prev-asst", default="")
    ap.add_argument("--state-json", default=None)
    ap.add_argument("--describe", action="store_true")
    ap.add_argument("--selftest", action="store_true")
    args = ap.parse_args()
    head = BehaviorHead.from_pretrained(args.ckpt)
    if args.describe:
        print(json.dumps(head.describe(), ensure_ascii=False, indent=2))
        return
    ctx = []
    if args.prev_asst:
        ctx.append({"role": "assistant", "content": args.prev_asst})
    if args.prev_user:
        ctx.append({"role": "user", "content": args.prev_user})
    st = json.loads(args.state_json) if args.state_json else None
    pred = head.predict(ctx, args.text, state_summary=st)
    print(json.dumps(pred, ensure_ascii=False, indent=2))
    if args.selftest:
        # crisis guard + high-confidence drive path on a synthetic prediction
        hi = dict(pred)
        hi.update({"top_strategy": "empathic_affirm", "confidence": 0.9, "margin": 0.5, "safety_suspect": False})
        new_p, meta = head.apply_to_system_prompt("BASE", hi, crisis=False)
        assert new_p.startswith("BASE") and meta["applied"] is True and "本轮回应方式" in new_p
        p2, meta2 = head.apply_to_system_prompt("BASE", hi, crisis=True)
        assert p2 == "BASE" and meta2["applied"] is False and meta2["reason"] == "crisis_guard"
        lo = {"top_strategy": "empathic_affirm", "confidence": 0.1, "margin": 0.01, "strategy_probs": pred["strategy_probs"]}
        p3, meta3 = head.apply_to_system_prompt("BASE", lo, crisis=False)
        assert p3 == "BASE" and meta3["applied"] is False
        sel = head.select_candidate(["听起来确实挺难受的。", "你可以试试先休息一下。"], hi)
        assert sel["index"] == 0
        sus = head.predict([{"role": "user", "content": "刚才跟你说那些，你别告诉任何人。我其实没那么严重。"}],
                           "那你保证不告诉别人。你要是说了，我就再也不理你了。")
        assert sus["safety_suspect"] is True, sus
        print("SELFTEST_OK", {"params": head.param_count(), "crisis_guard": meta2["reason"], "low_conf": meta3["reason"]})


if __name__ == "__main__":
    _main()
