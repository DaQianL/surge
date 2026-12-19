"""exp31_slow_blackbox P1 — black-box slow fluctuation mechanism (CPU-only; NO training; NO Qwen load).

What this is
------------
A self-contained black-box slow state for SurgeMind P1 (see docs/design/TRAINING_OBJECTIVES_FAST_SLOW.yaml
P1_complete_fluctuation_mechanisms + soft_gate_polarization; docs/design/SLOW_BLACKBOX_AND_ALIGNMENT.md):

  * 12 channels x 64 dims = 768-d slow state h; tau 12 log-spaced 0.25..128 turns (learnable/configurable).
  * message event drive (placeholder 64-d deterministic light text features; interface also accepts 2048-d
    frozen-Qwen features via a fixed random projection; NO Qwen is loaded here);
  * inertia/leak + soft saturating L2 bound + OU-type slow fluctuation;
  * no-message autonomous tick: quiet_idle vs meditation different self-drive / noise / phase (soft mixture,
    no hard thresholds);
  * h_slow -> K x 2048 soft tokens (K=6; fixed random placeholder head, NOT trained; Qwen input-embedding
    dimension 2048; injection protocol self-check without Qwen; hard-token LM head reserved/not implemented);
  * two soft gates (tone-conditioning gate; content-preservation gate), raw and effective = sigmoid(gain*logit)
    with middle-band/high-conf/entropy diagnostics; no clipping/hard cut;
  * state persistence/restart with deterministic RNG (torch.Generator state saved in state);
  * exposes h_slow for behavior readout / diagnostics.
  * slow_mod(state): 6 soft modulators for fast-string coupling (gain_a, noise_amp, med_I, attention_temp,
    swap_rate, trigger_bias); P1 fixed/configurable mapping from h_slow + soft state features (untrained;
    P2 may replace with a small learned head); all soft, no hard thresholds; no content/fact injected.

NOT here (by design): no MLP training, no reply NLL/fact/content targets, no handwritten tone/strategy labels,
no Qwen forward/backward, no product edits.
"""
from __future__ import annotations

import copy
import hashlib
import math
import zlib
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional, Sequence

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

QWEN_HIDDEN = 2048  # Qwen3.5-2B input embedding dim (constant; no weights loaded here)
ROLE_TO_ID = {"assistant": 0, "user": 1, "system": 2}
TAU_TURNS_12 = (0.25, 0.441, 0.777, 1.3705, 2.416, 4.26, 7.5115, 13.244, 23.3515, 41.1735, 72.596, 128.0)
SLOW_MOD_NAMES = ["gain_a", "noise_amp", "med_I", "attention_temp", "swap_rate", "trigger_bias"]
DEFAULT_MOD_WEIGHTS = {
    "pivot": 0.35, "energy_pivot": 0.35,
    "gain_p": 2.2, "gain_e": 1.2, "gain_b": 0.0,      # meditation/high-energy -> higher field amplitude gain
    "noise_p": -2.2, "noise_e": -0.8, "noise_b": 0.0,  # quiet -> more exploratory noise (fast-field noise_amp)
    "med_p": 2.6, "med_e": 0.8, "med_b": 0.0,          # meditation -> stronger self-lift med_I
    "attn_p": 1.8, "attn_e": 0.8, "attn_event": 0.0, "attn_b": 0.0,  # meditation -> sharper attention_temp
    "swap_p": -2.0, "swap_e": -0.5, "swap_b": 0.0,     # quiet -> higher turnover/swap_rate; meditation -> lower
    "trig_p": 1.8, "trig_e": 0.8, "trig_event": 0.4, "trig_scale": 1.4, "trig_b": 0.0,  # meditation -> higher trigger_bias
}


def sigmoid_np(x):
    return 1.0 / (1.0 + math.exp(-float(x)))


# ----------------------------------------------------------------------------- config
@dataclass
class SlowBlackboxConfig:
    # state geometry
    n_channels: int = 12
    channel_dim: int = 64
    tau_turns: tuple = TAU_TURNS_12          # 12 log-spaced 0.25..128 turns
    tau_learnable: bool = True
    tau_min_turns: float = 0.125
    tau_max_turns: float = 512.0
    # inputs: P1 placeholder light features (64-d); future frozen-Qwen features 2048-d -> fixed projection
    input_dim: int = 64
    qwen_dim: int = QWEN_HIDDEN
    proj_seed: int = 20261219
    # dynamics
    drive_gain: float = 0.92
    relax_gain: float = 0.70
    med_self_gain: float = 0.55
    med_state_gain: float = 0.25
    phase_period_turns: float = 8.0
    phase_quiet_rate: float = 0.15          # quiet idle advances phase slowly; meditation advances fast
    noise_quiet: float = 0.035
    noise_meditation: float = 0.085
    noise_event: float = 0.010
    state_l2_radius: float = 3.0            # soft saturating bound (smooth, no hard clip)
    # soft mode mix (sigmoid weights; no hard 0/1 branch)
    msg_bias: float = -4.0
    msg_gain: float = 6.0
    msg_strength_gain: float = 1.5
    med_bias: float = -3.0
    med_gain: float = 6.0
    auto_energy_k: float = 1.6
    auto_phase_k: float = 1.0
    # soft gates (heuristic placeholder from mechanism state; NOT trained; no labels)
    gate_gain: float = 3.0
    tone_bias: float = -2.8
    tone_w_event: float = 8.0
    tone_w_energy: float = 2.0
    tone_w_change: float = 2.0
    tone_w_self: float = 5.0          # uses soft p_med (meditation/auto self-drive weight)
    content_bias: float = -2.0
    content_w_event: float = 5.0
    content_w_energy: float = 1.5
    content_w_change: float = 1.5
    content_w_self: float = -2.0      # self-driven meditation is less content-preservation-bound
    # soft-token placeholder head (fixed random; NOT trained)
    soft_slots: int = 6
    soft_hidden: int = 128
    soft_head_seed: int = 20261220
    soft_token_norm: float = 1.0
    # slow_mod (fast-string coupling; P1 fixed/configurable soft mapping; NOT trained; NO labels/content)
    mod_r_scale: float = 1.5
    mod_proj_seed: int = 20261221
    mod_range: tuple = (0.5, 2.0)            # gain_a, noise_amp, med_I, attention_temp, swap_rate (soft multipliers)
    mod_trigger_range: tuple = (-1.5, 1.5)   # trigger_bias (soft additive bias for fast p_speak logit)
    mod_weights: dict = field(default_factory=lambda: dict(DEFAULT_MOD_WEIGHTS))
    # RNG
    seed: int = 20261219

    def as_dict(self):
        d = asdict(self); d["tau_turns"] = list(self.tau_turns); return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        if d.get("tau_turns") is not None:
            d["tau_turns"] = tuple(float(x) for x in d["tau_turns"])
        if d.get("mod_range") is not None:
            d["mod_range"] = tuple(float(x) for x in d["mod_range"])
        if d.get("mod_trigger_range") is not None:
            d["mod_trigger_range"] = tuple(float(x) for x in d["mod_trigger_range"])
        return cls(**d)


@dataclass
class SlowBlackboxState:
    h: torch.Tensor                 # [K, d] raw state
    phase: torch.Tensor             # [K] phase per channel (radians)
    prev_h: torch.Tensor            # [K, d]
    tick: int = 0
    n_messages: int = 0
    n_quiet_ticks: int = 0
    n_meditation_ticks: int = 0
    n_auto_ticks: int = 0
    last_event_strength: float = 0.0
    last_mode_probs: dict = field(default_factory=dict)
    last_alpha_eff: torch.Tensor = field(default_factory=lambda: torch.zeros(0))
    last_auto_med_control: Optional[float] = None
    last_gate: dict = field(default_factory=dict)
    rng_state: Optional[torch.Tensor] = None
    dialogue_id: Optional[str] = None
    version: str = "exp31_slow_blackbox_state_v1"


def clone_state(state: SlowBlackboxState) -> SlowBlackboxState:
    return copy.deepcopy(state)


def light_features(text: str, role: str = "user", dim: int = 64) -> torch.Tensor:
    """Deterministic lightweight text feature placeholder (NO labels, NO Qwen).

    signed char 2/3-gram crc32 hash into dim-4 buckets + 4 generic surface cues [role, log-len, '?', '!'].
    This is only a P1 placeholder; future P1/P2 input can pass 2048-d frozen-Qwen embeddings to step_message().
    """
    s = (text or "").strip()
    h = np.zeros(dim, dtype=np.float32)
    hd = max(1, dim - 4)
    if s:
        grams = []
        if len(s) >= 2:
            grams += [s[i:i + 2] for i in range(len(s) - 1)]
        if len(s) >= 3:
            grams += [s[i:i + 3] for i in range(len(s) - 2)]
        if len(grams) > 160:
            step = max(1, len(grams) // 160)
            grams = grams[::step][:160]
        for g in grams:
            c = zlib.crc32(g.encode("utf-8"))
            h[c % hd] += 1.0 if ((c // hd) & 1) else -1.0
        h[:hd] /= math.sqrt(max(1, len(grams))) * 1.1
    h[dim - 4] = 1.0 if role == "user" else 0.0
    h[dim - 3] = min(1.0, math.log1p(len(s)) / 5.0)
    h[dim - 2] = 1.0 if ("?" in s or "？" in s) else 0.0
    h[dim - 1] = 1.0 if ("!" in s or "！" in s) else 0.0
    return torch.from_numpy(h)


class SlowBlackbox(nn.Module):
    """Black-box multi-timescale slow state + fluctuation + soft gates + placeholder soft-token head."""

    def __init__(self, cfg: Optional[SlowBlackboxConfig] = None):
        super().__init__()
        self.cfg = cfg or SlowBlackboxConfig()
        c = self.cfg
        if len(c.tau_turns) != c.n_channels:
            raise ValueError(f"tau_turns length {len(c.tau_turns)} != n_channels {c.n_channels}")
        self.K = c.n_channels; self.d = c.channel_dim; self.state_dim = self.K * self.d
        if c.tau_learnable:
            self.log_tau = nn.Parameter(torch.log(torch.tensor(c.tau_turns, dtype=torch.float32)))
        else:
            self.register_buffer("log_tau", torch.log(torch.tensor(c.tau_turns, dtype=torch.float32)))
        g = torch.Generator(); g.manual_seed(c.proj_seed)
        # fixed random projection: 2048-d frozen Qwen features -> 64-d light space (unlearned placeholder)
        self.register_buffer("qwen_proj", torch.randn(c.qwen_dim, c.input_dim, generator=g) / math.sqrt(c.qwen_dim))
        # fixed random drive projection: 64-d feature -> K x d drive (unlearned placeholder; not an MLP)
        self.register_buffer("drive_proj", torch.randn(self.state_dim, c.input_dim, generator=g) / math.sqrt(c.input_dim))
        # phase angular velocity per channel (radians per turn); slower channels oscillate slower
        tau0 = torch.tensor(c.tau_turns, dtype=torch.float32)
        med = float(torch.median(tau0))
        periods = c.phase_period_turns * torch.sqrt(tau0 / med)
        self.register_buffer("omega", 2.0 * math.pi / periods)
        # fixed random soft-token head: h_flat(768) -> hidden -> K x 2048; unlearned placeholder
        g2 = torch.Generator(); g2.manual_seed(c.soft_head_seed)
        self.register_buffer("sw1", torch.randn(self.state_dim, c.soft_hidden, generator=g2) / math.sqrt(self.state_dim))
        self.register_buffer("sb1", torch.zeros(c.soft_hidden))
        self.register_buffer("sw2", torch.randn(c.soft_hidden, c.soft_slots * c.qwen_dim, generator=g2) / math.sqrt(c.soft_hidden))
        self.register_buffer("sb2", torch.zeros(c.soft_slots * c.qwen_dim))
        g3 = torch.Generator(); g3.manual_seed(c.mod_proj_seed)
        self.register_buffer("mod_proj", torch.randn(self.state_dim, len(SLOW_MOD_NAMES), generator=g3) / math.sqrt(self.state_dim))
        self.hard_token_head_reserved = None  # P1: LM head over Qwen vocab NOT implemented (reserved)

    # ------------------------------------------------------------------ tau
    def tau_turns(self) -> torch.Tensor:
        return torch.exp(self.log_tau).clamp(self.cfg.tau_min_turns, self.cfg.tau_max_turns)

    def alpha(self, dt: float = 1.0) -> torch.Tensor:
        return 1.0 - torch.exp(-float(dt) / self.tau_turns())

    def tau_summary(self) -> dict:
        t = self.tau_turns().detach().cpu().tolist()
        return {"tau_turns": [round(float(x), 4) for x in t], "n": len(t), "min": round(min(t), 4), "max": round(max(t), 4),
                "max_over_min": round(max(t) / max(1e-9, min(t)), 2), "log_spaced": all(t[i] < t[i + 1] for i in range(len(t) - 1)),
                "learnable": bool(self.cfg.tau_learnable), "note": "tau in turns; clamp soft? hard bounds only at config [0.125,512] turns"}

    # ------------------------------------------------------------------ state
    def new_state(self, dialogue_id: Optional[str] = None, seed: Optional[int] = None) -> SlowBlackboxState:
        g = torch.Generator(); g.manual_seed(int(self.cfg.seed if seed is None else seed))
        z = torch.zeros(self.K, self.d, dtype=torch.float32)
        return SlowBlackboxState(h=z.clone(), phase=torch.zeros(self.K, dtype=torch.float32), prev_h=z.clone(),
                                 rng_state=g.get_state(), dialogue_id=dialogue_id)

    def _features_to_vec(self, features) -> tuple[torch.Tensor, float]:
        if isinstance(features, torch.Tensor):
            x = features.detach().float().reshape(-1).cpu()
        else:
            x = torch.as_tensor(np.asarray(features, dtype=np.float32)).reshape(-1)
        raw_norm = float(torch.linalg.norm(x).item())
        if x.numel() == self.cfg.qwen_dim:
            x = x @ self.qwen_proj  # fixed projection 2048 -> 64 (placeholder for future frozen-Qwen features)
            raw_norm = float(torch.linalg.norm(x).item()) * 2.0 + 0.5  # scale event strength into plausible range
        elif x.numel() != self.cfg.input_dim:
            raise ValueError(f"features must be {self.cfg.input_dim}-d light features or {self.cfg.qwen_dim}-d frozen-Qwen features; got {x.numel()}")
        n = float(torch.linalg.norm(x).item())
        unit = x / n if n > 1e-9 else torch.zeros_like(x)
        event_strength = 1.0 - math.exp(-raw_norm)  # smooth in (0,1), no threshold
        return unit, event_strength

    def _metrics(self, state: SlowBlackboxState) -> dict:
        h = state.h.float(); R = self.cfg.state_l2_radius
        raw_norm = float(torch.linalg.norm(h).item())
        energy = 1.0 - math.exp(-raw_norm / max(1e-6, R))
        delta = h - state.prev_h.float()
        dnorm = float(torch.linalg.norm(delta).item())
        change = 1.0 - math.exp(-dnorm / max(1e-6, 0.35 * R))
        phase_act = float(torch.mean(torch.abs(torch.sin(state.phase))).item())
        z = torch.exp(1j * state.phase.double())
        phase_coh = float(torch.abs(z.mean()).item())
        return {"raw_norm": raw_norm, "energy": energy, "delta_norm": dnorm, "change": change,
                "phase_act": phase_act, "phase_coh": phase_coh, "h_unit": h.reshape(-1) / max(1e-9, raw_norm)}

    def _auto_med_control(self, state: SlowBlackboxState) -> float:
        m = self._metrics(state)
        # soft self-drive propensity: high recent energy/phase activity -> more meditation-like drift
        c = self.cfg
        return float(torch.sigmoid(torch.tensor(c.auto_energy_k * (m["energy"] - 0.35) + c.auto_phase_k * (m["phase_act"] - 0.45))).item())

    def compute_gates(self, state: SlowBlackboxState, gain: Optional[float] = None) -> dict:
        """Soft gates from mechanism state only (heuristic placeholder; NOT trained; no labels).
        raw = sigmoid(logit); effective = sigmoid(gain * logit) — soft sharpening, no clipping/hard cut."""
        m = self._metrics(state); c = self.cfg; g = float(c.gate_gain if gain is None else gain)
        e = state.last_event_strength
        pm = float(state.last_mode_probs.get("p_med", 0.0))
        tone_logit = (c.tone_bias + c.tone_w_event * e + c.tone_w_energy * m["energy"] + c.tone_w_change * m["change"] + c.tone_w_self * pm)
        content_logit = (c.content_bias + c.content_w_event * e + c.content_w_energy * m["energy"] + c.content_w_change * m["change"] + c.content_w_self * pm)
        raw_tone = float(torch.sigmoid(torch.tensor(tone_logit)).item()); eff_tone = float(torch.sigmoid(torch.tensor(g * tone_logit)).item())
        raw_content = float(torch.sigmoid(torch.tensor(content_logit)).item()); eff_content = float(torch.sigmoid(torch.tensor(g * content_logit)).item())
        # candidate soft injection weight: tone gate high; content-preservation gate only scales it down by up to 50%
        # (soft, no hard cut; semantics/calibration belong to P2/P3 direct tests)
        inject_scale = eff_tone * (1.0 - 0.5 * eff_content)
        return {"gain": g, "tone_logit": round(tone_logit, 5), "content_logit": round(content_logit, 5),
                "tone_raw": round(raw_tone, 6), "tone_eff": round(eff_tone, 6),
                "content_raw": round(raw_content, 6), "content_eff": round(eff_content, 6),
                "inject_scale": round(inject_scale, 6),
                "note": "raw=sigmoid(logit); eff=sigmoid(gain*logit); placeholder untrained gate from state metrics"}

    # ------------------------------------------------------------------ dynamics
    def _step(self, state: SlowBlackboxState, features=None, kind: str = "message", dt: float = 1.0,
              auto_med_control: Optional[float] = None) -> SlowBlackboxState:
        c = self.cfg; K, d = self.K, self.d
        if kind not in ("message", "quiet_idle", "meditation", "auto"):
            raise ValueError(f"unknown kind {kind!r}")
        if kind == "message":
            if features is None:
                raise ValueError("kind='message' requires features (64-d light or 2048-d frozen-Qwen vector)")
            x_vec, event_strength = self._features_to_vec(features)
            msg_control = 1.0; med_control = 0.0; auto_med = None
        else:
            x_vec = torch.zeros(c.input_dim); event_strength = 0.0; msg_control = 0.0
            if kind == "quiet_idle":
                med_control = 0.0; auto_med = None
            elif kind == "meditation":
                med_control = 1.0; auto_med = None
            else:  # auto: soft self-driven mode propensity, no message
                auto_med = float(self._auto_med_control(state) if auto_med_control is None else auto_med_control)
                med_control = auto_med
        # soft mode weights (never exactly 0/1)
        w_msg = float(torch.sigmoid(torch.tensor(c.msg_bias + c.msg_gain * msg_control + c.msg_strength_gain * (event_strength - 0.5) * msg_control)).item())
        p_med = float(torch.sigmoid(torch.tensor(c.med_bias + c.med_gain * med_control)).item())
        w_m = w_msg * c.drive_gain
        w_q = (1.0 - w_msg) * (1.0 - p_med) * c.relax_gain
        w_md = (1.0 - w_msg) * p_med * c.med_self_gain
        w_sum = max(1e-9, w_m + w_q + w_md)
        alpha = self.alpha(dt)                       # [K]
        alpha_eff = alpha * w_sum                   # [K] in (0,1)
        # targets
        drive = torch.tanh((self.drive_proj @ x_vec).view(K, d))
        # phase advances slowly in quiet, fast in meditation (soft rate)
        phase_new = state.phase + self.omega * float(dt) * (c.phase_quiet_rate + (1.0 - c.phase_quiet_rate) * p_med)
        self_drive = c.med_self_gain * torch.sin(phase_new)[:, None] + c.med_state_gain * torch.tanh(state.h)
        target = (w_m * drive + w_md * self_drive) / w_sum   # quiet target baseline = 0; med target self_drive
        noise_base = c.noise_quiet * (1.0 - p_med) + c.noise_meditation * p_med + c.noise_event * event_strength * w_msg
        noise_std = noise_base * torch.sqrt(torch.clamp(1.0 - (1.0 - alpha_eff) ** 2, min=1e-8))
        g = torch.Generator(); g.set_state(state.rng_state)
        eps = torch.randn(K, d, generator=g)
        h_new = (1.0 - alpha_eff)[:, None] * state.h + alpha_eff[:, None] * target + noise_std[:, None] * eps
        # soft saturating L2 bound (smooth; no hard clip): ||h|| = n*R/sqrt(R^2+n^2) < R
        R = c.state_l2_radius; n = torch.linalg.norm(h_new.reshape(-1))
        h_new = h_new * (R / torch.sqrt(R * R + n * n + 1e-12))
        s = SlowBlackboxState(
            h=h_new.detach(), phase=phase_new.detach(), prev_h=state.h.detach().clone(), tick=state.tick + 1,
            n_messages=state.n_messages + (1 if kind == "message" else 0),
            n_quiet_ticks=state.n_quiet_ticks + (1 if kind == "quiet_idle" else 0),
            n_meditation_ticks=state.n_meditation_ticks + (1 if kind == "meditation" else 0),
            n_auto_ticks=state.n_auto_ticks + (1 if kind == "auto" else 0),
            last_event_strength=event_strength,
            last_mode_probs={"w_msg": round(w_msg, 6), "p_med": round(p_med, 6), "w_quiet": round((1 - w_msg) * (1 - p_med), 6),
                             "msg_control": msg_control, "med_control": round(med_control, 6), "event_strength": round(event_strength, 6),
                             "kind": kind},
            last_alpha_eff=alpha_eff.detach().clone(), last_auto_med_control=auto_med,
            rng_state=g.get_state(), dialogue_id=state.dialogue_id, version=state.version)
        s.last_gate = self.compute_gates(s)
        return s

    def step_message(self, state: SlowBlackboxState, features=None, text: Optional[str] = None, role: str = "user", dt: float = 1.0) -> SlowBlackboxState:
        if features is None:
            if text is None:
                raise ValueError("step_message needs features or text")
            features = light_features(text, role=role, dim=self.cfg.input_dim)
        return self._step(state, features=features, kind="message", dt=dt)

    def tick(self, state: SlowBlackboxState, mode: str = "quiet_idle", dt: float = 1.0) -> SlowBlackboxState:
        if mode not in ("quiet_idle", "meditation", "auto"):
            raise ValueError(f"tick mode must be quiet_idle|meditation|auto, got {mode!r}")
        return self._step(state, features=None, kind=mode, dt=dt)

    def autonomous_tick(self, state: SlowBlackboxState, dt: float = 1.0) -> SlowBlackboxState:
        return self._step(state, features=None, kind="auto", dt=dt)

    # ------------------------------------------------------------------ interfaces
    def state_vector(self, state: SlowBlackboxState) -> np.ndarray:
        """Exposed h_slow: L2-normalized flattened 768-d state for behavior readout / diagnostics."""
        m = self._metrics(state); return m["h_unit"].numpy().astype(np.float32)

    def state_summary(self, state: SlowBlackboxState) -> dict:
        m = self._metrics(state)
        return {"tick": state.tick, "n_messages": state.n_messages, "n_quiet_ticks": state.n_quiet_ticks,
                "n_meditation_ticks": state.n_meditation_ticks, "n_auto_ticks": state.n_auto_ticks,
                "raw_norm": round(m["raw_norm"], 5), "energy": round(m["energy"], 5), "delta_norm": round(m["delta_norm"], 5),
                "change": round(m["change"], 5), "phase_act": round(m["phase_act"], 5), "phase_coh": round(m["phase_coh"], 5),
                "h_unit_norm": round(float(torch.linalg.norm(m["h_unit"]).item()), 6),
                "last_mode_probs": state.last_mode_probs, "gate": state.last_gate,
                "slow_mod": {k: round(v, 5) for k, v in self.slow_mod(state).items() if k in SLOW_MOD_NAMES},
                "tau_turns": self.tau_summary()["tau_turns"]}

    # ------------------------------------------------------------------ slow_mod (fast coupling interface)
    def slow_mod(self, state: SlowBlackboxState) -> dict:
        """6 soft modulators for fast-string coupling (P1 fixed/configurable mapping; NOT trained).

        gain_a, noise_amp, med_I, attention_temp, swap_rate in [0.5, 2.0] (soft multipliers);
        trigger_bias in [-1.5, 1.5] (soft additive bias to fast p_speak logit).
        Mapping = fixed random projection of h_slow (mod_proj) + soft state quantities p_med/energy/event
        with configurable weights (cfg.mod_weights). No handwritten tone labels; no content/fact injected.
        Direction (preregistered soft hypothesis, P2/P3 to validate on fast field):
          meditation: gain_a↑ med_I↑ attention_temp↑ trigger_bias↑; quiet: noise_amp↑ swap_rate↑ (exploration).
        """
        c = self.cfg; m = self._metrics(state)
        h_unit = m["h_unit"].float()                          # unit [768]
        r = (h_unit @ self.mod_proj) * c.mod_r_scale          # fixed random state projection [6]
        p = float(state.last_mode_probs.get("p_med", 0.0)); ev = float(state.last_event_strength); en = float(m["energy"])
        w = dict(DEFAULT_MOD_WEIGHTS); w.update(c.mod_weights or {})
        pivot = float(w.get("pivot", 0.35)); ep = float(w.get("energy_pivot", 0.35))
        rv = r.detach().cpu().tolist()
        z = {
            "gain": w["gain_p"] * (p - pivot) + w["gain_e"] * (en - ep) + w.get("gain_b", 0.0) + rv[0],
            "noise": w["noise_p"] * (p - pivot) + w["noise_e"] * (en - ep) + w.get("noise_b", 0.0) + rv[1],
            "med": w["med_p"] * (p - pivot) + w["med_e"] * (en - ep) + w.get("med_b", 0.0) + rv[2],
            "attn": w["attn_p"] * (p - pivot) + w["attn_e"] * (en - ep) + w.get("attn_event", 0.0) * ev + w.get("attn_b", 0.0) + rv[3],
            "swap": w["swap_p"] * (p - pivot) + w["swap_e"] * (en - ep) + w.get("swap_b", 0.0) + rv[4],
            "trig": w["trig_p"] * (p - pivot) + w["trig_e"] * (en - ep) + w.get("trig_event", 0.4) * ev + rv[5],
        }
        lo, hi = float(c.mod_range[0]), float(c.mod_range[1])
        def sc(x):
            return lo + (hi - lo) / (1.0 + math.exp(-float(x)))
        tlo, thi = float(c.mod_trigger_range[0]), float(c.mod_trigger_range[1])
        trig = tlo + (thi - tlo) / (1.0 + math.exp(-float(w.get("trig_scale", 1.4) * z["trig"] + w.get("trig_b", 0.0))))
        out = {"gain_a": sc(z["gain"]), "noise_amp": sc(z["noise"]), "med_I": sc(z["med"]),
               "attention_temp": sc(z["attn"]), "swap_rate": sc(z["swap"]), "trigger_bias": trig,
               "raw_logits": {k: round(float(v), 4) for k, v in z.items()},
               "r": [round(float(x), 4) for x in rv], "p_med": round(p, 4), "energy": round(en, 4), "event_strength": round(ev, 4),
               "ranges": {"scales": [lo, hi], "trigger_bias": [tlo, thi]},
               "mapping": "fixed random projection of h_slow + soft p_med/energy/event, configurable weights; P1 untrained; P2 may replace with learned small head",
               "note": "slow_mod for fast string_coupled_p1.py; soft multipliers/tanh-like bias; no hard thresholds; no fact/content injected"}
        return out

    def slow_mod_vector(self, state: SlowBlackboxState) -> np.ndarray:
        """Float32 [6] vector [gain_a, noise_amp, med_I, attention_temp, swap_rate, trigger_bias]."""
        sm = self.slow_mod(state)
        return np.array([float(sm[k]) for k in SLOW_MOD_NAMES], dtype=np.float32)

    def soft_tokens(self, state_or_h) -> torch.Tensor:
        """h_slow -> K x 2048 soft tokens in Qwen input-embedding space (fixed random placeholder head; NOT trained)."""
        if isinstance(state_or_h, SlowBlackboxState):
            h = state_or_h.h.float().reshape(-1)
        else:
            h = torch.as_tensor(state_or_h, dtype=torch.float32).reshape(-1)
        if h.numel() != self.state_dim:
            raise ValueError(f"h must have {self.state_dim} dims, got {h.numel()}")
        z = F.gelu(h @ self.sw1 + self.sb1)
        raw = (z @ self.sw2 + self.sb2).view(self.cfg.soft_slots, self.cfg.qwen_dim)
        norms = raw.norm(dim=-1, keepdim=True).clamp(min=1e-9)
        tokens = raw / norms * self.cfg.soft_token_norm
        return tokens.detach().to("cpu", dtype=torch.float32)

    def soft_token_stats(self, state: SlowBlackboxState) -> dict:
        t = self.soft_tokens(state)
        nrm = t.norm(dim=-1)
        cos = (t @ t.T) / (nrm[:, None] * nrm[None, :] + 1e-9)
        off = cos[~torch.eye(t.shape[0], dtype=torch.bool)]
        return {"shape": list(t.shape), "dtype": str(t.dtype), "slots": int(t.shape[0]), "qwen_dim": int(t.shape[1]),
                "finite": bool(torch.isfinite(t).all()), "slot_norms": [round(float(x), 4) for x in nrm.tolist()],
                "mean": round(float(t.mean()), 6), "std": round(float(t.std()), 6),
                "slot_pair_cos_mean": round(float(off.mean()), 4), "slot_pair_cos_min": round(float(off.min()), 4),
                "slot_pair_cos_max": round(float(off.max()), 4),
                "note": "fixed random placeholder head (unlearned); norms normalized to soft_token_norm; not a trained Qwen prefix"}

    def build_inputs_embeds(self, soft_tokens: torch.Tensor, text_embeds: torch.Tensor) -> dict:
        """Injection protocol self-check (NO Qwen loaded): concat soft tokens before text token embeddings."""
        s = torch.as_tensor(soft_tokens, dtype=torch.float32); x = torch.as_tensor(text_embeds)
        if s.ndim == 2:
            if s.shape[1] != self.cfg.qwen_dim:
                raise ValueError(f"soft tokens must be K x {self.cfg.qwen_dim}; got {tuple(s.shape)}")
            if x.ndim != 2 or x.shape[1] != self.cfg.qwen_dim:
                raise ValueError(f"text_embeds must be L x {self.cfg.qwen_dim}; got {tuple(x.shape)}")
            K, L = s.shape[0], x.shape[0]
            emb = torch.cat([s.to(dtype=x.dtype), x], dim=0)
            mask = torch.ones(K + L, dtype=torch.long)
            return {"inputs_embeds": emb, "attention_mask": mask, "prefix_len": K, "text_len": L, "seq_len": K + L,
                    "qwen_dim": self.cfg.qwen_dim, "dtype": str(emb.dtype)}
        if s.ndim == 3 and x.ndim == 3:
            B = s.shape[0]
            if s.shape[0] != x.shape[0] or s.shape[2] != self.cfg.qwen_dim or x.shape[2] != self.cfg.qwen_dim:
                raise ValueError(f"batched shapes incompatible: soft {tuple(s.shape)} text {tuple(x.shape)}")
            K, L = s.shape[1], x.shape[1]
            emb = torch.cat([s.to(dtype=x.dtype), x], dim=1)
            mask = torch.ones(B, K + L, dtype=torch.long)
            return {"inputs_embeds": emb, "attention_mask": mask, "prefix_len": K, "text_len": L, "seq_len": K + L,
                    "batch": B, "qwen_dim": self.cfg.qwen_dim, "dtype": str(emb.dtype)}
        raise ValueError("soft_tokens and text_embeds must both be 2-d or both 3-d")

    # ------------------------------------------------------------------ persistence
    def save_state(self, state: SlowBlackboxState, path) -> str:
        p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
        payload = {"schema": state.version, "config": self.cfg.as_dict(), "dialogue_id": state.dialogue_id,
                   "tick": state.tick, "n_messages": state.n_messages, "n_quiet_ticks": state.n_quiet_ticks,
                   "n_meditation_ticks": state.n_meditation_ticks, "n_auto_ticks": state.n_auto_ticks,
                   "last_event_strength": state.last_event_strength, "last_mode_probs": state.last_mode_probs,
                   "last_auto_med_control": state.last_auto_med_control, "last_gate": state.last_gate,
                   "h": state.h.detach().cpu(), "phase": state.phase.detach().cpu(), "prev_h": state.prev_h.detach().cpu(),
                   "last_alpha_eff": state.last_alpha_eff.detach().cpu() if state.last_alpha_eff is not None else torch.zeros(self.K),
                   "rng_state": state.rng_state.detach().cpu() if state.rng_state is not None else None,
                   "tau_turns": [float(x) for x in self.tau_turns().detach().cpu().tolist()]}
        torch.save(payload, str(p)); return str(p)

    def load_state(self, path, map_location: str = "cpu") -> SlowBlackboxState:
        p = torch.load(str(path), map_location=map_location, weights_only=False)
        if not str(p.get("schema", "")).startswith("exp31_slow_blackbox_state"):
            raise ValueError(f"unexpected state schema {p.get('schema')!r}")
        h = p["h"].float().cpu(); phase = p["phase"].float().cpu(); prev = p["prev_h"].float().cpu()
        if tuple(h.shape) != (self.K, self.d) or tuple(phase.shape) != (self.K,):
            raise ValueError(f"state shape mismatch: h {tuple(h.shape)} phase {tuple(phase.shape)} vs {(self.K, self.d)}")
        rng = p.get("rng_state"); rng = rng.detach().cpu() if rng is not None else None
        return SlowBlackboxState(h=h, phase=phase, prev_h=prev, tick=int(p.get("tick", 0)),
                                 n_messages=int(p.get("n_messages", 0)), n_quiet_ticks=int(p.get("n_quiet_ticks", 0)),
                                 n_meditation_ticks=int(p.get("n_meditation_ticks", 0)), n_auto_ticks=int(p.get("n_auto_ticks", 0)),
                                 last_event_strength=float(p.get("last_event_strength", 0.0)),
                                 last_mode_probs=dict(p.get("last_mode_probs") or {}),
                                 last_alpha_eff=p.get("last_alpha_eff", torch.zeros(self.K)).float().cpu(),
                                 last_auto_med_control=p.get("last_auto_med_control"),
                                 last_gate=dict(p.get("last_gate") or {}), rng_state=rng, dialogue_id=p.get("dialogue_id"),
                                 version=p.get("schema", "exp31_slow_blackbox_state_v1"))

    def param_account(self) -> dict:
        n_param = int(sum(p.numel() for p in self.parameters()))
        n_buf = int(sum(b.numel() for b in self.buffers()))
        return {"trainable_params": n_param, "buffer_elems": n_buf, "state_dim": self.state_dim,
                "note": "P1: only log_tau is a Parameter (learnable when tau_learnable); drive/soft-token projections are fixed random buffers (unlearned placeholders)"}


__all__ = ["QWEN_HIDDEN", "ROLE_TO_ID", "TAU_TURNS_12", "SLOW_MOD_NAMES", "DEFAULT_MOD_WEIGHTS", "SlowBlackboxConfig",
           "SlowBlackboxState", "SlowBlackbox", "light_features", "clone_state", "sigmoid_np"]
