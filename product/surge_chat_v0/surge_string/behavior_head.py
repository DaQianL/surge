"""Behaviour / instinct head: state summary + current message -> strategy that drives reply.

Two drivers, same output contract ``BehaviorDecision``:

  * ``RuleBehaviorHead`` (default, explicitly a PLACEHOLDER heuristic, trained=False):
    maps transparent text/state cues to the same 5 functional strategies used by exp18
    (empathic_affirm / suggest_guide / question_explore / companion_backchannel /
    inform_provide) + 9 tendencies + prefix gain + a short system hint.  It is a
    functional driver, NOT a claim about emotion or a trained model.
  * ``Exp18BehaviorHead`` (adapter for exp18 ``BehaviorHead`` checkpoint
    ``bh_ngram_v1.pt``): lazy-imports the vendored exp18 inference module, calls
    ``predict(context=[], user_message, state_summary=...)`` and ``drive_plan(...)``.
    Context is deliberately empty: the behaviour head reads the *string state summary*
    + current message, not raw archived history (keeps "only the string is context").

How the decision affects the reply (all recorded per turn):
  1. ``directive_text`` -> appended to the short system prompt (never in crisis mode);
  2. ``prefix_gain`` -> scales the fast soft-prefix slots (and is recorded);
  3. the behaviour feature vector feeds the readout's behaviour slot projector
     (zero-init / untrained by default; no untrained noise enters Qwen);
  4. ``policy`` -> optional candidate re-ranking hook for later (not wired in exp17).

No claim of real emotion/consciousness: these are functional, weak-label-inspired
behaviour tendencies.  Crisis mode: directive/prefix gain are bypassed by the engine.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import importlib.util
import json
import re
import sys
from pathlib import Path

from . import config as _cfg

POLICIES = ["empathic_affirm", "suggest_guide", "question_explore",
            "companion_backchannel", "inform_provide"]
TENDENCY_KEYS = ["approach", "avoid", "proactive", "quiet", "close", "alert",
                 "ask", "suggest", "soothe"]
POLICY_LABELS_ZH = {
    "empathic_affirm": "共情确认", "suggest_guide": "建议指导", "question_explore": "提问探索",
    "companion_backchannel": "陪伴回应", "inform_provide": "信息提供",
}

# Placeholder rule hints (marked as such in the prompt so nobody mistakes them for a
# trained policy).  Only describe "how to respond", never "you feel ...".
RULE_HINTS = {
    "empathic_affirm": "先接住对方的情绪并给予确认，语气温和，不急着讲道理；可以轻声问一句对方现在最需要什么。",
    "suggest_guide": "先简短回应，再给一个具体、可执行的小建议；不要说教，也不要一次列太多条。",
    "question_explore": "在回应之后自然追问一个具体、开放的小问题，保持简短、真诚。",
    "companion_backchannel": "像日常聊天一样自然接话，简短、口语化，可以顺着对方的话头轻轻回应。",
    "inform_provide": "直接、清楚地回应对方的问题；信息不足时坦诚说明，不要编造。",
}

_DISTRESS = ("难过", "伤心", "哭", "焦虑", "压力", "好烦", "烦死", "崩溃", "孤独", "害怕", "担心",
             "失眠", "痛苦", "委屈", "生气", "气死", "累死", "好累", "有点累", "太累", "累了",
             "撑不住", "绝望", "难受", "不开心")
_POSITIVE = ("开心", "高兴", "喜欢", "爱你", "谢谢", "哈哈", "好耶", "棒", "顺利", "期待", "幸福", "笑死")
_INTIMACY = ("想你", "抱抱", "陪你", "陪我", "晚安", "早点睡", "亲亲", "想死你", "爱你", "宝贝")
_TASK = ("帮我", "怎么做", "建议", "计划", "写一封", "写个", "改一下", "查一下", "推荐", "怎么办",
         "如何", "步骤", "安排", "规划", "教我")
_FACTUAL = ("是什么", "是谁", "在哪里", "几点", "多少", "什么意思", "为什么", "怎么读")
_GREETING = ("你好", "嗨", "哈喽", "早上好", "早安", "晚上好", "在吗", "睡了吗")
_ALERT = ("害怕", "警惕", "威胁", "威胁", "不舒服", "不想聊", "别问了", "够了", "烦不烦")
_SELF_DISCLOSE = ("我叫", "我是", "我喜欢", "我在", "我住", "我今年", "我最近", "我养了", "我的")


@dataclass
class BehaviorDecision:
    policy: str
    policy_probs: dict = field(default_factory=dict)
    tendencies: dict = field(default_factory=dict)
    directive_text: str | None = None
    prefix_gain: float = 1.0
    style: str = "neutral"
    source: str = "rule_placeholder"
    trained: bool = False
    crisis_bypass: bool = False
    safety_suspect: bool = False
    features: dict = field(default_factory=dict)
    state_summary: dict = field(default_factory=dict)
    notes: list = field(default_factory=list)

    def as_dict(self) -> dict:
        return {
            "policy": self.policy,
            "policy_label_zh": POLICY_LABELS_ZH.get(self.policy, self.policy),
            "policy_probs": {k: round(float(v), 4) for k, v in self.policy_probs.items()},
            "tendencies": {k: round(float(v), 4) for k, v in self.tendencies.items()},
            "directive_text": self.directive_text,
            "prefix_gain": round(float(self.prefix_gain), 4),
            "style": self.style,
            "source": self.source,
            "trained": bool(self.trained),
            "crisis_bypass": bool(self.crisis_bypass),
            "safety_suspect": bool(self.safety_suspect),
            "features": {k: (round(float(v), 5) if isinstance(v, (int, float)) else v)
                         for k, v in self.features.items()},
            "state_summary": {k: round(float(v), 5) for k, v in self.state_summary.items()},
            "notes": list(self.notes),
        }


# --------------------------------------------------------------------------- text features
def text_features(user_text: str) -> dict:
    t = user_text or ""
    n = max(1, len(t))
    def hits(keys):
        return sum(1 for k in keys if k in t)
    q = 1.0 if ("?" in t or "？" in t or "吗" in t or "呢" in t or "怎么" in t or "为什么" in t
                or "如何" in t or "是否" in t) else 0.0
    return {
        "chars": float(len(t)),
        "log_chars": round(float(__import__("math").log1p(len(t))), 4),
        "question": q,
        "exclaim": 1.0 if ("!" in t or "！" in t) else 0.0,
        "distress": float(min(3, hits(_DISTRESS))),
        "positive": float(min(3, hits(_POSITIVE))),
        "intimacy": float(min(2, hits(_INTIMACY))),
        "task": float(min(3, hits(_TASK))),
        "factual": float(min(2, hits(_FACTUAL))),
        "greeting": float(min(2, hits(_GREETING))),
        "alert": float(min(2, hits(_ALERT))),
        "self_disclose": float(min(3, hits(_SELF_DISCLOSE))),
        "negation": float(min(2, sum(t.count(x) for x in ("不", "没", "别", "不想", "不要")))),
        "ellipsis": 1.0 if ("…" in t or "..." in t) else 0.0,
    }


def build_state_summary(fast_state, fast_stats: dict, slow_module, slow_state, slow_stats: dict,
                        user_text: str, turn_index: int, q_emb_norm: float = 0.0,
                        mem_q_cos: float = 0.0, repeat_ratio: float = 0.0) -> dict:
    """Canonical flat state summary (keys follow exp18's state_keys contract).

    All values are engineering summaries of the string state (not emotion truth) and are
    normalized to [0,1] so exp18's ``_state_tensor`` clamping keeps their meaning
    (turn_index: turns/10; user_len: log1p(chars)/6; slow_valence: 0.5 neutral).
    """
    import math
    fs = fast_state.summary() if fast_state is not None else {}
    ss = slow_module.state_summary(slow_state) if (slow_module is not None and slow_state is not None) else {}
    tf = text_features(user_text)
    m = max(1, int(fs.get("memory_tokens", 0)))
    ent = fast_stats.get("attn_entropy") or []
    if ent:
        focus = 1.0 - min(1.0, max(0.0, float(sum(ent) / len(ent)) / math.log(max(2, m))))
    else:
        focus = 0.0
    emb_norm = float(fs.get("emb_norm_mean", 0.0))
    slow_rms = float(ss.get("state_rms", 0.0))
    slow_mean = float(ss.get("state_mean", 0.0))
    return {
        "fast_activation": round(float(__import__("math").tanh(emb_norm / 2.0)), 5),
        "fast_focus": round(float(focus), 5),
        "fast_coherence": round(float(max(0.0, min(1.0, (mem_q_cos + 1.0) / 2.0))), 5),
        "fast_swap_pressure": round(float(1.0 - focus), 5),
        "fast_speech_p": 1.0,  # every user message is answered; no speech gate in exp17
        "slow_activation": round(float(__import__("math").tanh(slow_rms * 4.0)), 5),
        "slow_valence": round(float(0.5 + 0.5 * __import__("math").tanh(slow_mean * 4.0)), 5),
        "slow_energy": round(float(__import__("math").tanh(slow_rms * 8.0)), 5),
        "turn_index": round(float(min(1.0, max(0.0, turn_index / 10.0))), 5),
        "repeat_ratio": round(float(max(0.0, min(1.0, repeat_ratio))), 5),
        "user_len": round(float(min(1.0, math.log1p(len(user_text or "")) / 6.0)), 5),
        "question_rate": round(float(min(1.0, ((user_text or "").count("?") + (user_text or "").count("？")) / 2.0)), 5),
    }


def behavior_feature_vector(decision: BehaviorDecision, state_summary: dict) -> list[float]:
    """Fixed 16-d feature for the readout behaviour-slot projector (offline-learnable)."""
    t = decision.tendencies
    ss = state_summary or {}
    return [
        float(t.get("approach", 0.0)), float(t.get("avoid", 0.0)),
        float(t.get("proactive", 0.0)), float(t.get("quiet", 0.0)),
        float(t.get("close", 0.0)), float(t.get("alert", 0.0)),
        float(t.get("ask", 0.0)), float(t.get("suggest", 0.0)),
        float(t.get("soothe", 0.0)),
        float(ss.get("slow_activation", 0.0)), float(ss.get("slow_energy", 0.0)),
        float(ss.get("fast_activation", 0.0)), float(ss.get("fast_focus", 0.0)),
        float(ss.get("question_rate", 0.0)),
        float(ss.get("user_len", 0.0)),
        float(ss.get("turn_index", 0.0)),
    ]


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


class RuleBehaviorHead:
    """Transparent heuristic placeholder driver (trained=False)."""

    kind = "rule_placeholder"
    trained = False
    param_count = 0

    def __init__(self, seed: int = 20261218):
        self.seed = seed
        self.calls = 0
        self.notes = ["RULE PLACEHOLDER: hand-written heuristic driver; not trained; "
                      "drives a short system hint + fast-prefix gain; functional, not emotion truth"]

    def info(self) -> dict:
        return {"module": "BehaviorHead", "kind": self.kind_detail if hasattr(self, "kind_detail") else "rule_placeholder",
                "trained": False, "param_count": 0, "checkpoint": None,
                "policies": POLICIES, "tendencies": TENDENCY_KEYS, "notes": list(self.notes)}

    def fingerprint(self) -> str:
        import hashlib
        return hashlib.sha256(json.dumps({"kind": "rule_placeholder", "hints": RULE_HINTS,
                                          "policies": POLICIES}, ensure_ascii=False, sort_keys=True).encode()).hexdigest()

    def predict(self, user_text: str, state_summary: dict | None = None,
                crisis: bool = False) -> BehaviorDecision:
        self.calls += 1
        tf = text_features(user_text)
        ss = dict(state_summary or {})
        dist = tf["distress"] > 0
        task = tf["task"] > 0
        q = tf["question"] > 0
        factual = tf["factual"] > 0
        greet = tf["greeting"] > 0
        pos = tf["positive"] > 0
        intim = tf["intimacy"] > 0
        alert_hit = tf["alert"] > 0
        slow_act = float(ss.get("slow_activation", 0.0))
        slow_energy = float(ss.get("slow_energy", 0.0))
        slow_val = float(ss.get("slow_valence", 0.5)) - 0.5

        if crisis or alert_hit:
            policy = "empathic_affirm"
        elif dist:
            policy = "empathic_affirm"
        elif task:
            policy = "suggest_guide"
        elif factual:
            policy = "inform_provide"
        elif q:
            policy = "question_explore"
        elif greet or pos or intim:
            policy = "companion_backchannel" if not intim else "empathic_affirm"
        else:
            policy = "companion_backchannel"
        # slow-state modulation only breaks ties / nudges tendencies (small, transparent)
        if policy == "companion_backchannel" and slow_act > 0.08 and slow_val > 0.03:
            policy = "empathic_affirm"

        base = {
            "empathic_affirm": {"approach": .82, "close": .86, "soothe": .95, "proactive": .55, "quiet": .25},
            "suggest_guide": {"approach": .62, "close": .45, "suggest": .92, "proactive": .78, "quiet": .18},
            "question_explore": {"approach": .64, "close": .48, "ask": .92, "proactive": .68, "quiet": .22},
            "companion_backchannel": {"approach": .72, "close": .70, "proactive": .48, "quiet": .38},
            "inform_provide": {"approach": .55, "close": .35, "proactive": .50, "quiet": .45},
        }[policy]
        tend = {k: 0.0 for k in TENDENCY_KEYS}
        tend.update({"approach": .5, "close": .4, "proactive": .5, "quiet": .4, "alert": .15})
        tend["approach"] = base.get("approach", tend["approach"])
        tend["close"] = base.get("close", tend["close"])
        tend["proactive"] = base.get("proactive", tend["proactive"])
        tend["quiet"] = base.get("quiet", tend["quiet"])
        for k in ("ask", "suggest", "soothe"):
            if k in base:
                tend[k] = base[k]
        # slow-state influence (small, explicit): raises energy/approach, lowers quiet
        tend["proactive"] = _clamp01(tend["proactive"] + 0.10 * (slow_act - 0.10) + 0.05 * slow_energy)
        tend["close"] = _clamp01(tend["close"] + 0.08 * slow_val)
        tend["quiet"] = _clamp01(tend["quiet"] - 0.08 * slow_energy)
        tend["avoid"] = _clamp01(0.20 - 0.10 * tend["approach"] + (0.35 if crisis else 0.0))
        tend["alert"] = _clamp01(0.15 + (0.55 if crisis else 0.0) + (0.35 if alert_hit else 0.0)
                                 + 0.10 * slow_energy)
        unknown = 1.0 - sum(base.values()) if False else 0.0
        probs = {p: (0.72 if p == policy else 0.07) for p in POLICIES}
        gain = _clamp01((0.90 + 0.12 * tend["close"] + 0.08 * tend["approach"]
                         - 0.06 * tend["quiet"] - 0.05 * tend["avoid"]))
        gain = round(0.80 + 0.35 * gain, 4)   # maps ~[0.80, 1.15]
        directive = None if crisis else f"【行为倾向·占位规则】{RULE_HINTS[policy]}"
        notes = ["heuristic rule driver (untrained placeholder); slow-state modulation is a small fixed term"]
        if crisis:
            notes.append("crisis: directive/prefix gain bypassed; rule below recorded for audit only")
        return BehaviorDecision(
            policy=policy, policy_probs=probs, tendencies={k: round(v, 4) for k, v in tend.items()},
            directive_text=directive, prefix_gain=(1.0 if crisis else gain),
            style=("safety" if crisis else policy), source="rule_placeholder", trained=False,
            crisis_bypass=bool(crisis), features=tf, state_summary=ss, notes=notes,
        )


def _import_exp18(impl_path: str | None = None):
    if impl_path:
        p = Path(impl_path)
        spec = importlib.util.spec_from_file_location("surge_string_behavior_head_external", str(p))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod, str(p.resolve())
    from .vendor import behavior_head_exp18 as mod
    return mod, str((Path(__file__).resolve().parent / "vendor" / "behavior_head_exp18.py").resolve())


def default_behavior_checkpoint() -> str | None:
    """Product-tree fallback for behaviour ckpt (never experiments/ paths)."""
    root = _cfg.EXP_ROOT  # product/surge_chat_v0 in the product copy
    for name in ("bh_ngram_v1.pt", "bh_ngram_pilot48.pt"):
        p = root / "checkpoints" / name
        if p.exists():
            return str(p)
    return None


class Exp18BehaviorHead:
    """Adapter for exp18 trained behaviour head ckpt (bh_ngram_v1.pt)."""

    kind = "exp18_checkpoint"

    def __init__(self, checkpoint: str, impl_path: str | None = None):
        p = Path(checkpoint)
        if not p.exists():
            raise FileNotFoundError(f"exp18 behavior checkpoint not found: {p}")
        self.checkpoint = str(p.resolve())
        try:
            from .fast_context import sha256_file
            self.checkpoint_sha256 = sha256_file(p)
        except Exception:
            self.checkpoint_sha256 = None
        self.module, self.impl_path = _import_exp18(impl_path)
        self.head = self.module.BehaviorHead.from_pretrained(str(p))
        self.trained = True
        self.calls = 0
        self.notes = ["exp18 behaviour head loaded; functional weak-label strategy head, not emotion truth; "
                      "context=[] so it reads string state summary + current message only"]
        try:
            pc = getattr(self.head, "param_count", None)
            self.param_count = int(pc()) if callable(pc) else int(pc or 0)
        except Exception:
            self.param_count = 0
        if self.param_count == 0:
            # best-effort count from underlying module parameters
            try:
                self.param_count = int(sum(p.numel() for p in self.head.model.parameters()))
            except Exception:
                self.param_count = 0

    def info(self) -> dict:
        meta = {}
        try:
            meta = dict(getattr(self.head, "config", {}) or {})
        except Exception:
            pass
        return {"module": "BehaviorHead", "kind": self.kind, "trained": True,
                "param_count": self.param_count, "checkpoint": self.checkpoint,
                "checkpoint_sha256": getattr(self, "checkpoint_sha256", None),
                "policies": POLICIES, "tendencies": TENDENCY_KEYS,
                "ckpt_config": meta, "notes": list(self.notes), "impl": self.impl_path}

    def fingerprint(self) -> str:
        import hashlib
        from .fast_context import sha256_file
        return hashlib.sha256((sha256_file(self.checkpoint) + sha256_file(self.impl_path)).encode()).hexdigest()

    def predict(self, user_text: str, state_summary: dict | None = None,
                crisis: bool = False) -> BehaviorDecision:
        self.calls += 1
        ss = dict(state_summary or {})
        try:
            pred = self.head.predict(context=[], user_message=user_text, state_summary=ss)
        except TypeError:
            # compatibility with the earlier announced signature
            pred = self.head.predict(context=[], user_message=user_text, state_summary=ss, context_turns=0)
        plan = self.head.drive_plan(pred, mode="system_hint", crisis=bool(crisis))
        policy = str(pred.get("top_strategy") or plan.get("top_strategy") or "companion_backchannel")
        if policy not in POLICIES:
            policy = "companion_backchannel"
        probs = {k: float(v) for k, v in (pred.get("strategy_probs") or {}).items() if k in POLICIES}
        for k in POLICIES:
            probs.setdefault(k, 0.0)
        tend_raw = pred.get("tendencies") or {}
        tend = {k: 0.0 for k in TENDENCY_KEYS}
        for k in ("approach", "avoid", "proactive", "quiet", "close", "alert"):
            v = tend_raw.get(k)
            if v is not None:
                tend[k] = _clamp01(float(v))
        # some tendencies are not identifiable from aux labels -> derive safe functional proxies
        if tend.get("soothe", 0.0) == 0.0:
            tend["soothe"] = probs.get("empathic_affirm", 0.0)
        if tend.get("ask", 0.0) == 0.0:
            tend["ask"] = probs.get("question_explore", 0.0)
        if tend.get("suggest", 0.0) == 0.0:
            tend["suggest"] = probs.get("suggest_guide", 0.0)
        gain = _clamp01(0.90 + 0.12 * tend.get("close", 0.0) + 0.08 * tend.get("approach", 0.0)
                        - 0.06 * tend.get("quiet", 0.0) - 0.05 * tend.get("avoid", 0.0))
        gain = round(0.80 + 0.35 * gain, 4)
        hint = (None if crisis else plan.get("text_hint"))
        suspect = bool(pred.get("safety_suspect", False))
        if suspect and not crisis:
            # exp18 conservative safety bypass: no hint, and we also neutralise the gain
            hint = None
            gain = 1.0
        notes = list(self.notes) + [str(pred.get("note"))] if pred.get("note") else list(self.notes)
        notes.append(f"drive_plan: applied={plan.get('applied')} reason={plan.get('reason')} "
                     f"confidence={pred.get('confidence')} margin={pred.get('margin')}")
        if suspect:
            notes.append("exp18 safety_suspect=true (conservative hint/gain bypass; not a safety classifier): "
                         + ", ".join(str(x) for x in (pred.get("safety_suspect_reasons") or [])))
        if not plan.get("applied") and not crisis:
            notes.append("exp18 gate declined to inject a hint (low confidence/margin or disabled); "
                         "only the mild prefix gain from tendencies is applied")
        return BehaviorDecision(
            policy=policy, policy_probs=probs, tendencies={k: round(v, 4) for k, v in tend.items()},
            directive_text=(None if crisis else hint), prefix_gain=(1.0 if crisis else gain),
            style=str(plan.get("style") or ("safety" if crisis else policy)),
            source="exp18_ckpt", trained=True, crisis_bypass=bool(crisis),
            safety_suspect=suspect,
            features=text_features(user_text), state_summary=ss,
            notes=notes,
        )


def load_behavior_head(mode: str = "rule", checkpoint: str | None = None,
                       impl_path: str | None = None, seed: int = 20261218):
    """Return a behaviour head.  mode: rule | ckpt | off (None)."""
    mode = (mode or "rule").lower()
    if mode == "off":
        return None
    if mode == "rule":
        return RuleBehaviorHead(seed=seed)
    if mode == "ckpt":
        if not checkpoint:
            raise ValueError("behavior_mode='ckpt' requires behavior_checkpoint (exp18 bh_ngram_v1.pt)")
        return Exp18BehaviorHead(checkpoint, impl_path=impl_path)
    raise ValueError(f"unknown behavior_mode: {mode!r}")
