"""exp30 P1: string-coupled fast+slow autonomous fluctuation (no Qwen, no LLM, no MLP training).

Per tick:
  1. slow blackbox (exp31_slow_blackbox, imported read-only) evolves autonomously or on a message,
     outputting h_slow + slow_mod {gain_a, noise_amp, med_I, attention_temp, swap_rate, trigger_bias};
  2. slow_mod softly modulates the fast field (amplitude gain / OU noise / meditation / attention
     sharpness / swap rate / trigger bias) -- soft multipliers, no content/fact injected;
  3. fast field runs its autonomous tick (amplitude/slow/phase/attention/meditation/swap) or a
     message-driven tick with soft message-vs-self-thought competition;
  4. field salience -> p_speak raw = sigmoid(logit); effective = sigmoid(gain*logit);
     soft candidate sampling with continuous refractory and soft chain budget (no hard threshold/clip);
  5. message vs self-thought: softmax/binary logistic competition P(msg wins) high but <1;
     soft drive = P_msg * message drive + (1-P_msg) self/meditation continuation; delay distribution.

State (fast arrays + slow state + coupled RNG + logs/counters) is picklable; restart is bit-exact.
"""
from __future__ import annotations

import copy
import math
import pickle
import sys
from dataclasses import asdict, dataclass, field
from pathlib import Path

import numpy as np

EXP = Path(__file__).resolve().parent.parent
EXP31 = EXP.parent / "exp31_slow_blackbox"
for p in (str(EXP / "src"), str(EXP31 / "src")):
    if p not in sys.path:
        sys.path.insert(0, p)

from fast_field_p1 import EmbTable, FastFieldP1, P1Config, sigmoid  # noqa: E402
from slow_blackbox import SlowBlackbox, SlowBlackboxConfig, clone_state  # noqa: E402


@dataclass
class CoupledConfig:
    seed: int = 20261219
    # ---- fast base parameters (modulated by slow_mod each tick) ----
    fast_swap_p0: float = 0.35
    fast_med_I: float = 0.6
    fast_sigma_a: float = 0.05
    fast_kappa: float = 2.56 / 0.65
    fast_beta_C: float = 3.0
    fast_beta_sem: float = 1.5
    fast_beta_a: float = 1.5
    fast_dur_eta: float = 1.5
    fast_bond_tries: int = 16
    fast_swap_gamma_deg: float = 0.5
    fast_swap_beta_s: float = 0.8
    fast_swap_beta_a: float = 0.8
    fast_assoc_swap_factor: float = 0.5
    fast_meditation_enabled: bool = True
    # ---- p_speak (heuristic placeholder; P2/P3 calibrate) ----
    # Normalized steep salience logit: quiet vs meditation separate strongly in RAW p itself (bimodal);
    # effective = sigmoid(gain * logit) is reported separately and only further sharpens.
    trig_b0: float = -1.5
    trig_w_a: float = 1.8
    trig_a_mid: float = 0.75
    trig_a_scale: float = 0.35
    trig_w_tb: float = 1.0
    trig_tb_scale: float = 0.8
    trig_w_attn: float = 0.3
    trig_attn_mid: float = 0.65
    trig_attn_scale: float = 0.25
    trig_w_med: float = 0.5
    trig_med_scale: float = 0.15
    trig_w_coh: float = 0.3
    trig_coh_mid: float = 0.40
    trig_coh_scale: float = 0.20
    trig_w_event: float = 0.0
    trig_w_turnover: float = 0.0
    trig_w_echo: float = 2.6        # message perturbation echo (slow event aftereffect; decays with tau)
    trig_echo_scale: float = 0.4
    trig_gain: float = 3.0            # effective gate gain (soft sharpening only)
    # ---- soft refractory / chain budget ----
    refractory_floor: float = 0.02    # never exactly 0 (soft); p_cand = p_speak * refrac * budget
    refractory_tau: float = 40.0
    chain_max: float = 2.0            # soft budget center (not a hard cap)
    chain_budget_slope: float = 0.6
    chain_gap_reset: int = 24
    # ---- message vs self-thought soft competition ----
    msg_b: float = 1.2
    msg_w: float = 3.2
    self_w: float = 1.0
    msg_token_ref: float = 6.0
    msg_field_w: float = 0.5
    msg_self_w: float = 0.5
    self_a_ref: float = 1.2
    msg_drive_mult: float = 3.0      # message event drive strength multiplier (soft, single-tick event)
    msg_echo_w: float = 1.5
    msg_echo_tau: float = 24.0
    delay_cap: int = 12
    # ---- misc ----
    p_speak_log_max: int = 20000

    def as_dict(self):
        return asdict(self)


class StringCoupledP1:
    def __init__(self, emb_table: EmbTable, tok_ids, names, E=None, labels=None, C0=None,
                 cfg: CoupledConfig | None = None, seed: int | None = None, slow_cfg: SlowBlackboxConfig | None = None):
        self.cfg = copy.deepcopy(cfg or CoupledConfig())
        if seed is not None:
            self.cfg.seed = int(seed)
        sd = int(self.cfg.seed)
        self.emb_table = emb_table
        self.tok_ids = np.asarray(tok_ids, dtype=np.int64)
        self.names = list(names)
        self.E = E if E is not None else emb_table.lookup(self.tok_ids)
        self.labels = labels
        self.C0 = C0
        self.fast_cfg = P1Config(seed=sd, swap_p0=self.cfg.fast_swap_p0, med_I=self.cfg.fast_med_I,
                                 sigma_a=self.cfg.fast_sigma_a, kappa=self.cfg.fast_kappa,
                                 beta_C=self.cfg.fast_beta_C, beta_sem=self.cfg.fast_beta_sem, beta_a=self.cfg.fast_beta_a,
                                 dur_eta=self.cfg.fast_dur_eta, bond_tries=self.cfg.fast_bond_tries,
                                 swap_gamma_deg=self.cfg.fast_swap_gamma_deg, swap_beta_s=self.cfg.fast_swap_beta_s,
                                 swap_beta_a=self.cfg.fast_swap_beta_a, assoc_swap_factor=self.cfg.fast_assoc_swap_factor,
                                 )
        self.fast = FastFieldP1(emb_table, self.tok_ids, self.names, E=self.E, labels=labels, C0=C0,
                                cfg=self.fast_cfg, seed=sd)
        self._base = {"kappa": self.fast.cfg.kappa, "sigma_a": self.fast.cfg.sigma_a, "med_I": self.fast.cfg.med_I,
                      "beta_C": self.fast.cfg.beta_C, "beta_sem": self.fast.cfg.beta_sem, "beta_a": self.fast.cfg.beta_a,
                      "swap_p0": self.fast.cfg.swap_p0}
        scfg = slow_cfg or SlowBlackboxConfig(seed=sd)
        self.slow = SlowBlackbox(scfg)
        self.slow_state = self.slow.new_state(seed=sd)
        self.rng = np.random.default_rng(sd + 777)
        self.tick_n = 0
        self.p_speak_log = []       # per tick: {tick, mode, raw, eff, cand_prob, candidate, salience...}
        self.candidate_log = []
        self.message_log = []
        self.last_candidate_tick = -10 ** 9
        self.chain_len = 0
        self.chain_start_tick = None
        self._last_mod = self.slow.slow_mod(self.slow_state)
        self._last_salience = None
        self.message_echo = 0.0

    # ------------------------------------------------------------ modulation
    def slow_mod(self):
        self._last_mod = self.slow.slow_mod(self.slow_state)
        return self._last_mod

    def _apply_mods(self, mod):
        b = self._base
        self.fast.cfg.kappa = b["kappa"] * float(mod["gain_a"])
        self.fast.cfg.sigma_a = b["sigma_a"] * float(mod["noise_amp"])
        self.fast.cfg.med_I = b["med_I"] * float(mod["med_I"])
        self.fast.cfg.beta_C = b["beta_C"] * float(mod["attention_temp"])
        self.fast.cfg.beta_sem = b["beta_sem"] * float(mod["attention_temp"])
        self.fast.cfg.beta_a = b["beta_a"] * float(mod["attention_temp"])
        self.fast.cfg.swap_p0 = b["swap_p0"] * float(mod["swap_rate"])

    def _restore_base(self):
        for k, v in self._base.items():
            setattr(self.fast.cfg, k, v)

    # ------------------------------------------------------------ salience / p_speak
    def salience(self, mod=None):
        mod = self._last_mod if mod is None else mod
        a = self.fast.a
        k = min(3, len(a))
        a_top = float(np.mean(np.sort(a)[-k:])) if k else 0.0
        if self.fast.alpha.size:
            attn_peak = float(self.fast.alpha.max(axis=1).mean())
        else:
            attn_peak = 0.0
        med_mean = float(self.fast.last_med.mean()) if self.fast.last_med.size else 0.0
        coh = float(abs(np.mean(np.exp(1j * self.fast.phi)))) if self.fast.phi.size else 0.0
        recent = [e for e in self.fast.swap_log if e["t"] > self.fast.t - 20]
        turnover = float(len(recent)) / 20.0
        ev = float(self.slow_state.last_event_strength)
        out = {"a_top": round(a_top, 5), "a_mean": round(float(a.mean()), 5), "attn_peak": round(attn_peak, 5),
               "med_mean": round(med_mean, 5), "phase_coh": round(coh, 5), "turnover_rate": round(turnover, 5),
               "event_strength": round(ev, 5), "trigger_bias": round(float(mod["trigger_bias"]), 5),
               "gain_a": round(float(mod["gain_a"]), 5), "noise_amp": round(float(mod["noise_amp"]), 5),
               "med_I_mod": round(float(mod["med_I"]), 5), "attention_temp": round(float(mod["attention_temp"]), 5),
               "swap_rate": round(float(mod["swap_rate"]), 5)}
        out["message_echo"] = round(float(self.message_echo), 5)
        return out

    def p_speak_from_salience(self, s, mod=None):
        c = self.cfg
        a_t = (s["a_top"] - c.trig_a_mid) / max(1e-6, c.trig_a_scale)
        tb_t = s["trigger_bias"] / max(1e-6, c.trig_tb_scale)
        at_t = (s["attn_peak"] - c.trig_attn_mid) / max(1e-6, c.trig_attn_scale)
        md_t = s["med_mean"] / max(1e-6, c.trig_med_scale)
        ch_t = (s["phase_coh"] - c.trig_coh_mid) / max(1e-6, c.trig_coh_scale)
        ec_t = s["message_echo"] / max(1e-6, c.trig_echo_scale)
        logit = (c.trig_b0 + c.trig_w_a * a_t + c.trig_w_tb * tb_t + c.trig_w_attn * at_t
                 + c.trig_w_med * md_t + c.trig_w_coh * ch_t + c.trig_w_echo * ec_t
                 + c.trig_w_event * s["event_strength"] + c.trig_w_turnover * s["turnover_rate"])
        raw = float(sigmoid(logit))
        eff = float(sigmoid(c.trig_gain * logit))
        return raw, eff, float(logit)

    # ------------------------------------------------------------ candidate / refractory / chain
    def _sample_candidate(self, raw, eff, phase, base_extra=None):
        c = self.cfg
        t = self.tick_n
        dt_since = max(0, t - self.last_candidate_tick)
        refrac = c.refractory_floor + (1.0 - c.refractory_floor) * (1.0 - math.exp(-dt_since / max(1e-6, c.refractory_tau)))
        in_chain = (self.chain_len > 0) and (t - self.last_candidate_tick <= c.chain_gap_reset)
        clen = self.chain_len if in_chain else 0
        # soft chain budget: 1 at chain_len 0, 0.5 at chain_len=chain_max, decays smoothly (never 0)
        budget = 1.0 / (1.0 + math.exp((clen - c.chain_max) / max(1e-6, c.chain_budget_slope)))
        # P1 sampling uses raw probability (calibrated-probability interface); effective gate is the
        # sharpened interface reported separately (not used to mask sampling in P1).
        cand_prob = raw * refrac * budget
        draw = float(self.rng.random())
        cand = bool(draw < cand_prob)
        rec = {"tick": int(t), "phase": phase, "raw_p": round(raw, 5), "effective_gate": round(eff, 5),
               "refractory": round(refrac, 4), "chain_budget": round(budget, 4), "cand_prob": round(cand_prob, 5),
               "draw": round(draw, 5), "candidate": cand, "chain_len": int(clen)}
        if base_extra:
            rec.update(base_extra)
        self.p_speak_log.append(rec)
        if len(self.p_speak_log) > c.p_speak_log_max:
            self.p_speak_log = self.p_speak_log[-c.p_speak_log_max:]
        if cand:
            self.chain_len = (clen + 1) if in_chain else 1
            if not in_chain:
                self.chain_start_tick = t
            self.last_candidate_tick = t
            self.candidate_log.append({"tick": int(t), "phase": phase, "raw_p": round(raw, 5), "eff": round(eff, 5),
                                       "cand_prob": round(cand_prob, 5), "chain_len": int(self.chain_len)})
        elif (t - self.last_candidate_tick) > c.chain_gap_reset:
            self.chain_len = 0
            self.chain_start_tick = None
        return rec

    # ------------------------------------------------------------ message competition
    def competition(self, message_tokens, message_text=""):
        c = self.cfg
        tok = np.asarray(message_tokens, dtype=np.int64)
        n_tokens = int(len(tok))
        n_content = int(sum(1 for t in tok if t not in (248046, 248044, 198)))
        cue = self.fast.cue_association(tok)
        field_match = float(np.sort(cue)[-min(3, len(cue)):].sum()) if len(cue) else 0.0
        field_match = min(1.0, 2.0 * field_match)
        msg_sal = c.msg_field_w * field_match + c.msg_self_w * min(1.0, n_content / c.msg_token_ref)
        a = self.fast.a
        a_top = float(np.mean(np.sort(a)[-min(3, len(a)):])) if len(a) else 0.0
        self_sal = min(1.0, a_top / max(1e-6, c.self_a_ref))
        logit = c.msg_b + c.msg_w * msg_sal - c.self_w * self_sal
        p_msg = float(sigmoid(logit))
        # geometric delay ~ 1/P_msg (soft; capped budget); sampled with coupled RNG
        p_cap = max(p_msg, 1.0 / max(2, c.delay_cap))
        delay = int(min(c.delay_cap, 1 + self.rng.geometric(p_cap) - 1))
        return {"p_msg_wins": round(p_msg, 5), "p_self_continues": round(1.0 - p_msg, 5),
                "logit_comp": round(float(logit), 5), "msg_salience": round(msg_sal, 5),
                "self_salience": round(self_sal, 5), "field_match": round(field_match, 5),
                "n_tokens": n_tokens, "n_content": n_content, "delay_draw": delay,
                "cue_match": cue}

    # ------------------------------------------------------------ tick
    def tick(self, mode="quiet_idle", message_tokens=None, message_text="", phase="idle"):
        """One coupled tick. mode in quiet_idle|meditation|auto when no message; message_tokens for a message tick."""
        c = self.cfg
        self.message_echo *= math.exp(-1.0 / max(1e-6, c.msg_echo_tau))
        if message_tokens is not None:
            comp = self.competition(message_tokens, message_text)
            # slow receives the message event (light features from text; no Qwen)
            try:
                self.slow_state = self.slow.step_message(self.slow_state, text=(message_text or ""))
            except Exception:
                self.slow_state = self.slow.step_message(self.slow_state, features=np.zeros(self.slow.cfg.input_dim, dtype=np.float32))
            mod = self.slow_mod()
            p_msg = comp["p_msg_wins"]
            ext = self.fast.cfg.cue_strength * float(mod["gain_a"]) * comp["cue_match"] * p_msg * c.msg_drive_mult  # soft focus weight
            self._apply_mods(mod)
            # self-thought continuation: meditation weight stays soft (0.5 + 0.5*(1-P_msg))
            self.fast.cfg.med_I = self._base["med_I"] * float(mod["med_I"]) * (0.5 + 0.5 * (1.0 - p_msg))
            self.fast.step(ext=ext, meditation=True)
            self._restore_base()
            self.message_echo = max(self.message_echo, float(self.slow_state.last_event_strength))
            self.fast.last_cue_match = comp["cue_match"] * p_msg
            s = self.salience(mod)
            raw, eff, logit = self.p_speak_from_salience(s, mod)
            rec = {"tick": int(self.tick_n), "phase": "after_message", "mode": "message"}
            rec.update(comp)
            rec.update({"salience": s, "p_speak_raw": round(raw, 5), "p_speak_eff": round(eff, 5), "p_speak_logit": round(logit, 5)})
            self.message_log.append(rec)
            self.tick_n += 1
            extra = {"p_speak_raw": round(raw, 5), "p_speak_eff": round(eff, 5), "message": True, "salience": s}
            cand = self._sample_candidate(raw, eff, phase="after_message", base_extra=extra)
            return {"message": rec, "p_speak": cand, "mod": mod, "salience": s}
        # no message: slow autonomous tick
        self.slow_state = self.slow.tick(self.slow_state, mode=mode)
        mod = self.slow_mod()
        self._apply_mods(mod)
        self.fast.step(ext=None, meditation=((mode != "quiet_idle") and bool(self.cfg.fast_meditation_enabled)))
        self._restore_base()
        s = self.salience(mod)
        raw, eff, logit = self.p_speak_from_salience(s, mod)
        self.tick_n += 1
        cand = self._sample_candidate(raw, eff, phase=phase, base_extra={"p_speak_raw": round(raw, 5), "p_speak_eff": round(eff, 5), "salience": s})
        return {"p_speak": cand, "mod": mod, "salience": s, "mode": mode}

    # ------------------------------------------------------------ persistence
    def state_dict(self):
        return {
            "cfg": self.cfg.as_dict(),
            "fast": self.fast.state_dict(),
            "slow_state": clone_state(self.slow_state),
            "slow_cfg": self.slow.cfg.as_dict() if hasattr(self.slow.cfg, "as_dict") else copy.deepcopy(self.slow.cfg.__dict__),
            "rng_state": copy.deepcopy(self.rng.bit_generator.state),
            "tick_n": int(self.tick_n),
            "last_candidate_tick": int(self.last_candidate_tick),
            "chain_len": int(self.chain_len), "chain_start_tick": self.chain_start_tick,
            "message_echo": float(self.message_echo),
            "p_speak_log": copy.deepcopy(self.p_speak_log),
            "candidate_log": copy.deepcopy(self.candidate_log),
            "message_log": copy.deepcopy(self.message_log),
            "base": copy.deepcopy(self._base),
        }

    def load_state_dict(self, st):
        self.fast.load_state_dict(st["fast"])
        self.slow_state = clone_state(st["slow_state"])
        self.rng.bit_generator.state = copy.deepcopy(st["rng_state"])
        self.tick_n = int(st["tick_n"]); self.last_candidate_tick = int(st["last_candidate_tick"])
        self.chain_len = int(st["chain_len"]); self.chain_start_tick = st["chain_start_tick"]
        self.message_echo = float(st.get("message_echo", 0.0))
        self.p_speak_log = copy.deepcopy(st["p_speak_log"]); self.candidate_log = copy.deepcopy(st["candidate_log"])
        self.message_log = copy.deepcopy(st["message_log"])
        self._base = copy.deepcopy(st.get("base", self._base))
        self._last_mod = self.slow.slow_mod(self.slow_state)
        return self

    def clone(self):
        return copy.deepcopy(self)

    def save(self, path):
        with open(path, "wb") as f:
            pickle.dump(self.state_dict(), f)

    def load(self, path):
        with open(path, "rb") as f:
            st = pickle.load(f)
        return self.load_state_dict(st)
