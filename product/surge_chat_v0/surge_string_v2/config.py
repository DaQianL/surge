"""Configuration for SurgeChat "拟人弦 v2" (humanlike string) product mode.

Design goals
------------
* Default OFF (``humanlike.enabled=false``): the product's legacy ``history+field`` path
  and the old ``--string`` (exp17 soft-prefix) path are completely untouched.
* One frozen Qwen3.5-2B instance only (owned by the product ``ChatEngine``); this layer
  never loads a second Qwen, never trains, never backprops.
* fast recall (content) and slow+FiLM v3a (tone) are independent; failures/degraded
  assets fall back to base generation and are reported honestly.

Resolution order (later wins):
    built-in balanced defaults
      -> config/default.json ``humanlike`` top-level fields
      -> ``humanlike.profiles[profile]`` preset (balanced / calm / warm)
      -> ``humanlike._cli_overrides`` (set by CLI flags such as --humanlike-beta)
"""
from __future__ import annotations

from dataclasses import dataclass, field, fields, asdict
from pathlib import Path
from typing import Any

PROFILE_NAMES = ("balanced", "calm", "warm")

# Static humanlike system prompt: E1 "behavior3" style (先接住/复述、不评判、不急着给建议、
# 不贴标签、不用套话、口语短句、2–4 句、不列清单/不加粗) + honest boundaries.  Static text
# only — never concatenate history / retrieved text here (memory goes in its own block).
DEFAULT_SYSTEM_PROMPT = (
    "你是 SurgeChat，一个在用户电脑本地运行的中文对话伙伴。\n"
    "说话像一个自然、真诚、有分寸的朋友：先接住对方的话，不评判、不急着下结论，把对方的意思复述清楚；"
    "不主动给建议、不贴标签，不用“亲爱的/抱抱/心疼”等套话；用户明确问办法时再给简短、具体的小建议。"
    "用口语短句，一般 2–4 句、尽量不超过 100 字；不列清单、不加粗、不堆形容词、少用感叹号；"
    "用户让你做小选择时直接给一个明确选择。\n"
    "你通过【记忆】和最近几轮对话延续对话；不确定的细节不要编造，可以坦率问一句。"
    "不要声称“作为AI我没有记忆/每次都全新开始/记不住过去”；不要主动自报 AI；"
    "被直接问是不是真人/有没有感情时诚实简短说明是本地程序；不声称拥有真实身体感受或意识。"
)

PROFILE_PRESETS: dict[str, dict[str, Any]] = {
    # balanced = default behavior3; short spoken replies, low cliché risk.
    "balanced": {
        "prompt_extra": "",
        "temperature": 0.75,
        "top_p": 0.90,
        "repetition_penalty": 1.08,
        "max_new_tokens": 160,
        "recent_turns": 4,
        "tone_beta": 0.25,
        "sentence_stop_min_tokens": 64,
        "sentence_stop_min_chars": 48,
    },
    # calm = shorter/calmer; fewer exclamation marks.
    "calm": {
        "prompt_extra": "这一轮的语气更平静、克制一点，句子更短，少用感叹号。",
        "temperature": 0.65,
        "top_p": 0.86,
        "repetition_penalty": 1.08,
        "max_new_tokens": 128,
        "recent_turns": 3,
        "tone_beta": 0.25,
        "sentence_stop_min_tokens": 56,
        "sentence_stop_min_chars": 44,
    },
    # warm = a little warmer, still no clichés / no over-claiming.
    "warm": {
        "prompt_extra": "这一轮可以更温和、多一点陪伴感，但仍然不要用“亲爱的/抱抱/心疼”等套话，不夸张。",
        "temperature": 0.82,
        "top_p": 0.92,
        "repetition_penalty": 1.08,
        "max_new_tokens": 176,
        "recent_turns": 4,
        "tone_beta": 0.25,
        "sentence_stop_min_tokens": 64,
        "sentence_stop_min_chars": 48,
    },
}

# F1d fast-recall field parameters (exp30 P2 F1d defaults; baked into the trained head /
# precomputed features; recorded here for audit + future re-extraction).  Humanlike v2
# does NOT run the legacy live field or idle ticks; these are not live-tunable at runtime.
DEFAULT_FAST_FIELD = {
    "source": "exp30_p2_f1d_baked",
    "live_tunable": False,
    "seed": 0,
    "cue_strength": 3.0,
    "hist_strength": 3.0,
    "hist_ticks": 10,
    "med_I": 0.6,
    "sigma_a": 0.05,
    "swap_p0": 0.0,
    "lambda_attn": 0.35,
    "med_theta": 0.86,
    "med_w": 0.025,
    "note": "F1d field features were extracted offline with P1Config(seed=0, swap_p0=0.0, med_I=0.6, sigma_a=0.05), "
            "hist_ticks=10, hist_strength=3.0, cue_strength=3.0; FastRecall consumes precomputed token/field features. "
            "Changing these needs feature re-extraction/retraining (not a runtime knob). Legacy product field/idle tick is NOT active in humanlike v2.",
}

# Realtime pure-string mode: persistent coupled fast+slow strings (CoupledStringRuntime).
# "直接2" = 用户选择“快慢两根弦涨落都打开”，不是数值旋钮；both fast field + slow blackbox
# are always on in realtime; slow_mod (6 scalars) modulates the fast field each tick and
# field energy/attention/trigger gate fast recall.  slow FiLM (run6 c -> L12+L16) is a
# separate readout and remains unchanged; do not conflate the two slow signals.
DEFAULT_REALTIME_FAST_P1 = {
    "source": "exp30_p1_coupled_runtime",
    "live_tunable": True,
    "seed": 20261219,
    "fast_swap_p0": 0.35,
    "fast_med_I": 0.6,
    "fast_sigma_a": 0.05,
    "fast_kappa": 2.56 / 0.65,
    "fast_beta_C": 3.0,
    "fast_beta_sem": 1.5,
    "fast_beta_a": 1.5,
    "fast_dur_eta": 1.5,
    "fast_bond_tries": 16,
    "fast_swap_gamma_deg": 0.5,
    "fast_swap_beta_s": 0.8,
    "fast_swap_beta_a": 0.8,
    "fast_assoc_swap_factor": 0.5,
    "cue_strength": 3.0,
    "msg_drive_mult": 3.0,
    "msg_w": 3.2,
    "msg_field_w": 0.5,
    "trig_b0": -1.5,
    "trig_w_a": 1.8,
    "trig_a_mid": 0.75,
    "trig_a_scale": 0.35,
    "trig_w_tb": 1.0,
    "trig_tb_scale": 0.8,
    "trig_w_attn": 0.3,
    "trig_w_med": 0.5,
    "trig_w_coh": 0.3,
    "trig_gain": 3.0,
    "note": "P1 coupled runtime fast-field base params (live per coupled_string.py; modulated every tick by slow_mod 6 values). "
            "This is NOT the old exp17 128-token field and NOT the F1d baked field.p1; realtime uses the persistent P1 fast field "
            "and P1 SlowBlackbox (slow_mod->fast), while slow+FiLM v3a still uses run6 c for tone.",
}


SELF_TALK_SYSTEM_PROMPT = (
    "你是 SurgeMind 的“内心独白”。此刻你没有在回复任何人，只是脑子里自然冒出一个口语念头。\n"
    "规则：用第一人称，1–2 句、尽量不超过 25 字；不提问、不称呼用户、不列清单、不加粗、不用“亲爱的/抱抱/心疼”等套话、不自称 AI；"
    "可以承接【记忆】或【此刻】里的状态，但不要编造具体事实；不要提“弦/能量/模型/提示/系统”这些技术词，把状态化成自然的感受；"
    "不要反问“你觉得呢/好不好”，只说出这个念头本身。只输出独白正文，不要加引号或前缀。"
)


@dataclass
class SelfTalkConfig:
    enabled: bool = True
    mode: str = "both"              # both | inner | chat | off
    proactive_prob: float = 1.0   # 2026-12-19: user asked "想说就说" — any candidate is spoken (chat) in both mode
    min_interval_s: float = 0.0   # no extra cooldown; P1 refractory/chain budget still naturally paces candidates
    max_per_minute: int = 0       # 0 = unlimited (no per-minute quota)
    max_new_tokens: int = 48
    max_chars: int = 48
    temperature: float = 0.85
    top_p: float = 0.90
    repetition_penalty: float = 1.08
    writeback: bool = True
    use_film: bool = True
    trigger_boost: float = 1.5     # restored 1.5 (user: remove restrictions; only cold-start gate stays); 0=native P1; adds trigger_bias only
    require_user_message: bool = True  # ONLY remaining gate: no self-talk before the user has spoken at least once (fresh/cleared session)
    warmup_s: float = 0.0          # no post-turn quiet requirement (user asked to remove restrictions)
    randomize_seed: bool = True    # add wall-clock entropy to the Qwen seed so fresh monologues are not identical
    seed: int = 20261219
    note: str = ("self-talk closed loop: P1 p_speak/refractory/chain candidate -> cooldown/quota gate -> pure-string monologue "
                 "prompt (no raw history) -> Qwen (+FiLM beta_eff) -> on_message('self') writeback -> optional proactive chat bubble. "
                 "autonomous_tick NEVER calls Qwen; app worker calls generate_self_talk() when self_talk.due=true.")


@dataclass
class RealtimeConfig:
    enabled: bool = False
    assets_dir: str = "surge_string_v2/assets/coupled"
    state_file: str = "coupled_state.json"  # JSON container with base64 pickle state_dict (+ metadata); byte-faithful, human-inspectable meta
    persist_state: bool = True
    restore_state: bool = True
    persist_every_ticks: int = 5
    # tick / cadence (all CPU, no Qwen)
    tick_interval_ms: int = 500
    cue_ticks: int = 1              # message-driven cue tick per user message (CoupledStringRuntime.recall drives it)
    assistant_quiet_ticks: int = 1  # quiet idle ticks after assistant reply
    turn_med_ticks: int = 0         # optional meditation ticks per turn
    idle_ticks: int = 1             # autonomous_tick(n) default n when n omitted
    quiet_ticks: int = 1
    med_ticks: int = 1
    idle_mode: str = "alternate"    # quiet_idle | meditation | alternate (quiet/med alternating tends to surface self-talk candidates)
    # recall gating / modulation
    slow_mod_scale: float = 1.0
    slow_tone_gain: float = 0.2     # persistent slow state -> FiLM beta_eff: beta_base * clip(1 + gain*signal, 0.75, 1.25); 0=off
    slow_tone_beta_min: float = 0.75
    slow_tone_beta_max: float = 1.25
    field_weight: float = 3.0       # gate sharpness (CoupledStringRuntime gate.field_weight default)
    top_k: int = 2                  # gated facts kept (Coupled default 2)
    gate_center: float = 0.42
    gate_temp: float = 0.22
    fact_threshold: float = 0.12
    f1d_weight: float = 0.60
    field_rel_weight: float = 0.25
    field_bonus: float = 0.40
    slow_mod_gain_w: float = 0.5
    slow_mod_attn_w: float = 0.5
    slow_mod_trig_w: float = 0.4
    a_ref: float = 1.5
    energy_ref: float = 1.0
    gate_threshold: float = 0.20    # min_gate (coupled default 0.20)
    adaptive_topk: bool = True       # k_eff = ceil(top_k * gate) (coupled default True)
    recall_recent_turns: int = 8     # F1d candidate window for coupled recall (hybrid static FastRecall keeps fast.recent_turns=4)
    use_field_gate: bool = True
    background_tick: bool = True
    # fallback
    fallback_mode: str = "static_fast_recall"  # static_fast_recall | hybrid (hybrid restores raw recent turns; only if explicitly configured)
    # coupled runtime parameters (pass-through; see coupled_string.py / info()["params"])
    fast_p1: dict = field(default_factory=lambda: dict(DEFAULT_REALTIME_FAST_P1))
    runtime_params: dict = field(default_factory=dict)
    extra: dict = field(default_factory=dict)
    self_talk: SelfTalkConfig = field(default_factory=SelfTalkConfig)

    def as_dict(self) -> dict:
        return asdict(self)


PROFILE_OVERRIDE_KEYS = (
    "prompt_extra", "temperature", "top_p", "repetition_penalty", "max_new_tokens",
    "recent_turns", "tone_beta", "sentence_stop_min_tokens", "sentence_stop_min_chars",
)
CLI_OVERRIDE_MAP = {
    "beta": "tone_beta",
    "recent_turns": "recent_turns",
    "temperature": "temperature",
    "top_p": "top_p",
    "max_new_tokens": "max_new_tokens",
    "repetition_penalty": "repetition_penalty",
}


@dataclass
class HumanlikeConfig:
    enabled: bool = False
    mode: str = "humanlike"
    profile: str = "balanced"
    system_prompt: str = DEFAULT_SYSTEM_PROMPT
    prompt_extra: str = ""
    recent_turns: int = 4
    # generation defaults (balanced profile)
    temperature: float = 0.75
    top_p: float = 0.90
    repetition_penalty: float = 1.08
    max_new_tokens: int = 160
    do_sample: bool = True
    sentence_stop: bool = True
    sentence_stop_min_tokens: int = 64
    sentence_stop_min_chars: int = 48
    seed: int = 20261218
    max_context_tokens: int = 8192
    reserve_output_tokens: int = 256
    safety_margin_tokens: int = 16
    # fast recall (content only)
    fast_enabled: bool = True
    fast_assets_dir: str = "surge_string_v2/assets/fast"
    fast_tokenizer_path: str = ""
    fast_device: str = "cpu"
    fast_recent_turns: int = 4
    # slow+FiLM v3a (tone only)
    tone_enabled: bool = True
    tone_assets_dir: str = "surge_string_v2/assets/tone"
    tone_beta: float = 0.25
    tone_extractor_system: str = ""   # "" -> v3a default SYS_HARNESS (calibrated); "humanlike" -> generation base system; else literal
    tone_fallback_on_error: bool = True
    # realtime pure-string mode (default off -> previous hybrid stays the default --humanlike behavior)
    realtime: RealtimeConfig = field(default_factory=RealtimeConfig)
    # legacy live field / idle tick: explicitly OFF in humanlike v2
    field_enabled: bool = False
    field_p1: dict = field(default_factory=lambda: dict(DEFAULT_FAST_FIELD))
    # guards / misc
    safety_enabled: bool = False  # 2026-12-19 user: no safety restrictions in this self-use build; code kept for future devs
    runtime_guard: bool = True
    verify_asset_hash: bool = True
    fallback_on_error: bool = True
    store_prompt: bool = True
    verbose: bool = False

    # ------------------------------------------------------------------ helpers
    def as_dict(self) -> dict:
        d = asdict(self)
        d["system_prompt"] = self.system_prompt
        d["system_prompt_chars"] = len(self.system_prompt)
        return d

    def copy(self, **updates) -> "HumanlikeConfig":
        d = asdict(self)
        d.update(updates)
        return HumanlikeConfig(**d)

    @classmethod
    def from_product_cfg(cls, product_cfg: dict, *, root: str | Path | None = None) -> "HumanlikeConfig":
        """Resolve the product config (with ``humanlike`` block) into a validated HumanlikeConfig."""
        h = dict((product_cfg or {}).get("humanlike") or {})
        cfg = cls()
        cfg.enabled = bool(h.get("enabled", False))
        cfg.mode = "humanlike"
        # top-level fields
        top_map = {
            "profile": "profile", "system_prompt": "system_prompt", "prompt_extra": "prompt_extra",
            "recent_turns": "recent_turns", "temperature": "temperature", "top_p": "top_p",
            "repetition_penalty": "repetition_penalty", "max_new_tokens": "max_new_tokens",
            "do_sample": "do_sample", "sentence_stop": "sentence_stop",
            "sentence_stop_min_tokens": "sentence_stop_min_tokens",
            "sentence_stop_min_chars": "sentence_stop_min_chars",
            "max_context_tokens": "max_context_tokens", "reserve_output_tokens": "reserve_output_tokens",
            "safety_margin_tokens": "safety_margin_tokens", "safety_enabled": "safety_enabled",
            "runtime_guard": "runtime_guard", "verify_asset_hash": "verify_asset_hash",
            "fallback_on_error": "fallback_on_error", "store_prompt": "store_prompt", "verbose": "verbose",
        }
        for k, attr in top_map.items():
            if k in h:
                setattr(cfg, attr, h[k])
        if "system_prompt" in h and not str(h.get("system_prompt") or "").strip():
            cfg.system_prompt = DEFAULT_SYSTEM_PROMPT
        # seed: humanlike.seed overrides model.seed (product model seed used otherwise)
        cfg.seed = int(h.get("seed", (product_cfg.get("model") or {}).get("seed", 20261218)))
        if not h.get("max_context_tokens"):
            cfg.max_context_tokens = int((product_cfg.get("context") or {}).get("max_context_tokens", 8192))
        if not h.get("reserve_output_tokens"):
            cfg.reserve_output_tokens = int((product_cfg.get("context") or {}).get("reserve_output_tokens", 256))
        # fast block
        f = dict(h.get("fast") or {})
        cfg.fast_enabled = bool(f.get("enabled", cfg.fast_enabled))
        cfg.fast_assets_dir = str(f.get("assets_dir", cfg.fast_assets_dir) or cfg.fast_assets_dir)
        cfg.fast_tokenizer_path = str(f.get("tokenizer_path", "") or "")
        cfg.fast_device = str(f.get("device", "cpu") or "cpu")
        cfg.fast_recent_turns = int(f.get("recent_turns", cfg.recent_turns))
        # tone block
        t = dict(h.get("tone") or {})
        cfg.tone_enabled = bool(t.get("enabled", cfg.tone_enabled))
        cfg.tone_assets_dir = str(t.get("assets_dir", cfg.tone_assets_dir) or cfg.tone_assets_dir)
        cfg.tone_beta = float(t.get("beta", cfg.tone_beta))
        cfg.tone_extractor_system = str(t.get("extractor_system", cfg.tone_extractor_system) or "")
        cfg.tone_fallback_on_error = bool(t.get("fallback_on_error", cfg.tone_fallback_on_error))
        # realtime block (pure-string mode; default off)
        rt = dict(h.get("realtime") or {})
        rc = RealtimeConfig()
        for k in ("enabled", "assets_dir", "state_file", "persist_state", "restore_state", "persist_every_ticks",
                  "tick_interval_ms", "cue_ticks", "assistant_quiet_ticks", "turn_med_ticks", "idle_ticks",
                  "quiet_ticks", "med_ticks", "idle_mode", "slow_mod_scale", "slow_tone_gain",
                  "slow_tone_beta_min", "slow_tone_beta_max", "field_weight", "top_k",
                  "gate_center", "gate_temp", "fact_threshold", "f1d_weight", "field_rel_weight", "field_bonus",
                  "slow_mod_gain_w", "slow_mod_attn_w", "slow_mod_trig_w", "a_ref", "energy_ref", "gate_threshold",
                  "adaptive_topk", "recall_recent_turns", "use_field_gate", "background_tick", "fallback_mode"):
            if k in rt:
                setattr(rc, k, rt[k])
        if isinstance(rt.get("fast_p1"), dict):
            p1r = dict(DEFAULT_REALTIME_FAST_P1)
            p1r.update(rt["fast_p1"])
            rc.fast_p1 = p1r
        if isinstance(rt.get("runtime_params"), dict):
            rc.runtime_params = dict(rt["runtime_params"])
        if isinstance(rt.get("extra"), dict):
            rc.extra = dict(rt["extra"])
        rc.enabled = bool(rc.enabled)
        rc.cue_ticks = max(0, min(32, int(rc.cue_ticks)))
        rc.assistant_quiet_ticks = max(0, min(32, int(rc.assistant_quiet_ticks)))
        rc.turn_med_ticks = max(0, min(32, int(rc.turn_med_ticks)))
        rc.idle_ticks = max(1, min(64, int(rc.idle_ticks)))
        rc.quiet_ticks = max(1, min(64, int(rc.quiet_ticks)))
        rc.med_ticks = max(1, min(64, int(rc.med_ticks)))
        rc.persist_every_ticks = max(1, min(200, int(rc.persist_every_ticks)))
        rc.tick_interval_ms = max(50, min(60000, int(rc.tick_interval_ms)))
        rc.top_k = max(1, min(12, int(rc.top_k)))
        rc.slow_mod_scale = max(0.0, min(3.0, float(rc.slow_mod_scale)))
        rc.slow_tone_gain = max(0.0, min(0.6, float(rc.slow_tone_gain)))
        rc.slow_tone_beta_min = max(0.5, min(1.0, float(rc.slow_tone_beta_min)))
        rc.slow_tone_beta_max = max(1.0, min(1.5, float(rc.slow_tone_beta_max)))
        if rc.slow_tone_beta_max < rc.slow_tone_beta_min:
            rc.slow_tone_beta_max = rc.slow_tone_beta_min
        rc.field_weight = max(0.0, min(20.0, float(rc.field_weight)))
        rc.gate_center = max(0.0, min(1.0, float(rc.gate_center)))
        rc.gate_temp = max(0.01, min(2.0, float(rc.gate_temp)))
        rc.fact_threshold = max(0.0, min(2.0, float(rc.fact_threshold)))
        rc.f1d_weight = max(0.0, min(2.0, float(rc.f1d_weight)))
        rc.field_rel_weight = max(0.0, min(2.0, float(rc.field_rel_weight)))
        rc.field_bonus = max(0.0, min(2.0, float(rc.field_bonus)))
        rc.slow_mod_gain_w = max(0.0, min(2.0, float(rc.slow_mod_gain_w)))
        rc.slow_mod_attn_w = max(0.0, min(2.0, float(rc.slow_mod_attn_w)))
        rc.slow_mod_trig_w = max(0.0, min(2.0, float(rc.slow_mod_trig_w)))
        rc.a_ref = max(0.01, float(rc.a_ref))
        rc.energy_ref = max(0.01, float(rc.energy_ref))
        rc.gate_threshold = float(rc.gate_threshold)
        rc.recall_recent_turns = max(1, min(32, int(rc.recall_recent_turns)))
        rc.fallback_mode = str(rc.fallback_mode or "static_fast_recall")
        rc.idle_mode = str(rc.idle_mode or "alternate")
        # self-talk block (candidate-driven inner monologue + optional proactive chat bubble)
        st = dict(rt.get("self_talk") or {})
        sc = SelfTalkConfig()
        for k in ("enabled", "mode", "proactive_prob", "min_interval_s", "max_per_minute", "max_new_tokens",
                  "max_chars", "temperature", "top_p", "repetition_penalty", "writeback", "use_film",
                  "trigger_boost", "seed", "require_user_message", "warmup_s", "randomize_seed"):
            if k in st:
                setattr(sc, k, st[k])
        sc.enabled = bool(sc.enabled)
        sc.mode = str(sc.mode or "both").lower()
        if sc.mode not in ("both", "inner", "chat", "off"):
            sc.mode = "both"
        sc.proactive_prob = max(0.0, min(1.0, float(sc.proactive_prob)))
        sc.min_interval_s = max(0.0, min(3600.0, float(sc.min_interval_s)))
        sc.max_per_minute = max(0, min(60, int(sc.max_per_minute)))  # 0 = unlimited
        sc.max_new_tokens = max(8, min(160, int(sc.max_new_tokens)))
        sc.max_chars = max(8, min(200, int(sc.max_chars)))
        sc.temperature = max(0.0, min(2.0, float(sc.temperature)))
        sc.top_p = max(0.05, min(1.0, float(sc.top_p)))
        sc.repetition_penalty = max(0.8, min(1.5, float(sc.repetition_penalty)))
        sc.writeback = bool(sc.writeback)
        sc.use_film = bool(sc.use_film)
        sc.trigger_boost = max(-2.0, min(3.0, float(sc.trigger_boost)))
        sc.require_user_message = bool(sc.require_user_message)
        sc.warmup_s = max(0.0, min(300.0, float(sc.warmup_s)))
        sc.randomize_seed = bool(sc.randomize_seed)
        sc.proactive_prob = max(0.0, min(1.0, float(sc.proactive_prob)))
        sc.min_interval_s = max(0.0, float(sc.min_interval_s))
        sc.max_per_minute = max(0, int(sc.max_per_minute))
        sc.seed = int(sc.seed or 20261219)
        rc.self_talk = sc
        cfg.realtime = rc
        # field block (metadata only; no live field in v2)
        fd = dict(h.get("field") or {})
        cfg.field_enabled = bool(fd.get("enabled", False))
        p1 = dict(DEFAULT_FAST_FIELD)
        p1.update({k: v for k, v in (fd.get("p1") or {}).items()})
        cfg.field_p1 = p1
        # profile preset (config presets override built-ins; only known keys)
        profile = str(h.get("profile", "balanced") or "balanced").lower()
        if profile not in PROFILE_NAMES:
            raise ValueError(f"unknown humanlike profile {profile!r}; choose from {', '.join(PROFILE_NAMES)}")
        presets = dict(PROFILE_PRESETS)
        custom_profiles = h.get("profiles") or {}
        if isinstance(custom_profiles, dict):
            for name, ov in custom_profiles.items():
                if name in PROFILE_NAMES and isinstance(ov, dict):
                    merged = dict(presets[name])
                    merged.update({k: v for k, v in ov.items() if k in PROFILE_OVERRIDE_KEYS})
                    presets[name] = merged
        for k, v in presets[profile].items():
            # Top-level config values that differ from the built-in balanced defaults are
            # explicit user overrides and win over the profile preset (e.g. humanlike.recent_turns=2
            # while profile stays "balanced"); values equal to the defaults let the profile preset apply.
            if k == "tone_beta":
                if "beta" in t and float(t.get("beta")) != 0.25:
                    continue
            else:
                _dflt = getattr(cls(), k, None)
                if k in h and h.get(k) != _dflt:
                    continue
                if k == "prompt_extra" and str(h.get("prompt_extra") or "").strip():
                    continue
            if k == "tone_beta":
                cfg.tone_beta = float(v)
            elif hasattr(cfg, k):
                setattr(cfg, k, v)
        cfg.profile = profile
        # explicit CLI overrides win over profile presets
        cli = dict(h.get("_cli_overrides") or {})
        for k, v in cli.items():
            attr = CLI_OVERRIDE_MAP.get(k, k)
            if attr in ("recent_turns", "max_new_tokens"):
                setattr(cfg, attr, int(v))
            elif attr in ("temperature", "top_p", "repetition_penalty", "tone_beta"):
                setattr(cfg, attr, float(v))
        # validate
        cfg.recent_turns = max(1, min(8, int(cfg.recent_turns)))
        cfg.fast_recent_turns = max(1, min(8, int(cfg.fast_recent_turns)))
        cfg.max_new_tokens = max(16, min(512, int(cfg.max_new_tokens)))
        cfg.temperature = max(0.0, min(2.0, float(cfg.temperature)))
        cfg.top_p = max(0.05, min(1.0, float(cfg.top_p)))
        cfg.repetition_penalty = max(0.8, min(1.5, float(cfg.repetition_penalty)))
        cfg.tone_beta = max(0.0, min(2.0, float(cfg.tone_beta)))
        cfg.sentence_stop_min_tokens = max(16, min(256, int(cfg.sentence_stop_min_tokens)))
        cfg.sentence_stop_min_chars = max(8, min(256, int(cfg.sentence_stop_min_chars)))
        cfg.max_context_tokens = int(cfg.max_context_tokens)
        cfg.reserve_output_tokens = int(cfg.reserve_output_tokens)
        # final system prompt: static base + profile/extra directive
        base = str(cfg.system_prompt or DEFAULT_SYSTEM_PROMPT).strip()
        extra = str(cfg.prompt_extra or "").strip()
        cfg.system_prompt = base + ("\n\n" + extra if extra else "")
        return cfg


def build_system_prompt(base: str | None = None, extra: str | None = None) -> str:
    base = (base or DEFAULT_SYSTEM_PROMPT).strip()
    extra = (extra or "").strip()
    return base + ("\n\n" + extra if extra else "")


def resolved_tone_extractor_system(cfg: HumanlikeConfig) -> str:
    """System prompt used ONLY for slow-state extraction (tone.prepare).

    Default "" = v3a's calibrated extractor SYS_HARNESS (recommended; passing the
    behavior3 generation prompt is an OOD override).
    """
    mode = (cfg.tone_extractor_system or "").strip()
    if not mode:
        return ""
    if mode.lower() in ("humanlike", "caller", "generation"):
        # generation base without memory/safety addenda
        return cfg.system_prompt
    return mode
