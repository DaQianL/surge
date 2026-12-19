"""Small behaviour-tendency readout from field state.

This is intentionally NOT a white-box six-emotion slot system and makes no claim
of real feelings.  It maps a handful of measured field statistics (activation,
focus, slow-layer trace, phase coherence, swap pressure, soft speech gate) to
six tunable *behaviour tendencies*:

    靠近 approach / 回避 avoid / 主动 proactive / 安静 quiet / 亲近 close / 警觉 alert

In v0 these values are:
  * written to each turn's raw log and session state;
  * shown on demand in the CLI via /state (or with --show-tendencies);
  * exposed as a Python API for future readout-head / adapter conditioning.

They do NOT gate whether a user message gets a reply (user messages always get a
reply), do NOT trigger autonomous self-talk (disabled by default), and are NOT
injected into Qwen as text (text hints tend to add drama / repetition).
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

TENDENCY_KEYS = ["approach", "avoid", "proactive", "quiet", "close", "alert"]
TENDENCY_LABELS_ZH = {
    "approach": "靠近",
    "avoid": "回避",
    "proactive": "主动",
    "quiet": "安静",
    "close": "亲近",
    "alert": "警觉",
}

DEFAULT_WEIGHTS = {
    "approach": {"bias": 0.08, "activation": 0.40, "focus": 0.30, "slow": 0.22},
    "avoid": {"bias": 0.08, "low_activation": 0.50, "low_slow": 0.30, "low_focus": 0.20},
    "proactive": {"bias": 0.05, "activation": 0.40, "speech_p": 0.35, "slow": 0.20},
    "quiet": {"bias": 0.10, "low_activation": 0.50, "low_slow": 0.25, "low_focus": 0.15},
    "close": {"bias": 0.08, "slow": 0.50, "activation": 0.25, "focus": 0.15},
    "alert": {"bias": 0.08, "activation": 0.35, "focus": 0.25, "swap_pressure": 0.20, "coherence": 0.20},
}


def _sigmoid(x: float) -> float:
    if x >= 0:
        z = math.exp(-x)
        return 1.0 / (1.0 + z)
    z = math.exp(x)
    return z / (1.0 + z)


def _clamp01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


@dataclass
class TendencyReadout:
    tendencies: dict = field(default_factory=dict)
    features: dict = field(default_factory=dict)
    labels_zh: dict = field(default_factory=lambda: dict(TENDENCY_LABELS_ZH))
    note: str = "behaviour tendencies read from field statistics; not real emotions; informational only in v0"

    def as_dict(self) -> dict:
        return {
            "tendencies": self.tendencies,
            "features": self.features,
            "labels_zh": self.labels_zh,
            "note": self.note,
        }


class TendencyReader:
    def __init__(self, cfg: dict | None = None):
        cfg = cfg or {}
        self.enabled = bool(cfg.get("enabled", True))
        weights = cfg.get("weights") or DEFAULT_WEIGHTS
        self.weights = {}
        for k in TENDENCY_KEYS:
            self.weights[k] = dict(DEFAULT_WEIGHTS[k])
            self.weights[k].update(weights.get(k, {}))

    def features_from_field(self, r) -> dict:
        """Derive bounded dynamic features from a FieldTurnResult-like object."""
        # Calibrated on exp4 real-token field: idle top_a_mean ~0.64-0.81,
        # top_coupling ~0.55-0.74, top_s ~0.12-0.13; message-driven turns reach
        # top_a_mean ~1.0+, top_coupling ~0.97, top_s ~0.31 (see logs/verify_e2e).
        activation = _sigmoid((float(r.top_a_mean) - 0.86) / 0.08)
        focus = _sigmoid((float(r.top_coupling_mean) - 0.82) / 0.08)
        slow = _sigmoid((float(r.top_s_mean) - 0.16) / 0.05)
        coherence = _clamp01(float(r.phase_coherence))
        swap_pressure = _clamp01(float(r.swaps_this_turn) / 3.0)
        speech_p = _clamp01(float(r.speech_p))
        return {
            "activation": round(activation, 4),
            "focus": round(focus, 4),
            "slow": round(slow, 4),
            "coherence": round(coherence, 4),
            "swap_pressure": round(swap_pressure, 4),
            "speech_p": round(speech_p, 4),
            "scatter": round(1.0 - coherence, 4),
            "low_focus": round(1.0 - focus, 4),
            "low_activation": round(1.0 - activation, 4),
            "low_slow": round(1.0 - slow, 4),
        }

    def read(self, field_result) -> TendencyReadout:
        feats = self.features_from_field(field_result)
        out = {}
        for key in TENDENCY_KEYS:
            w = self.weights[key]
            val = float(w.get("bias", 0.0))
            for name, weight in w.items():
                if name == "bias":
                    continue
                if name not in feats:
                    raise KeyError(f"unknown tendency feature '{name}' for '{key}'")
                val += float(weight) * feats[name]
            out[key] = round(_clamp01(val), 4)
        return TendencyReadout(tendencies=out, features=feats)

    def format_line(self, readout: TendencyReadout) -> str:
        parts = [f"{TENDENCY_LABELS_ZH[k]} {readout.tendencies[k]:.2f}" for k in TENDENCY_KEYS]
        return "倾向: " + " · ".join(parts) + "（场状态读出，非真实情绪）"
