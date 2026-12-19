"""exp30 P1: complete fast fluctuation-field mechanisms (no MLP training, no Qwen).

Stateful, deterministic (seeded RNG) field over dynamic memory-token nodes, designed for P1
(mechanisms) and P2 (recall-head inputs / unified p/gate outputs).

Mechanisms (all soft/probabilistic; no hard threshold / clip / hard top-k):
  * nodes: history token types + cue token types (open vocabulary per dialogue);
    frozen Qwen input embeddings for cue<->node match and node<->node semantic similarity.
  * input drive: cue token -> node soft association (cosine + exact-id boost + age/role bias);
    message event = ext = cue_strength * cue_match; history event = recency-weighted ext.
  * field dynamics (product field_real/sparse family): fast amplitude a, slow trace s,
    phases phi/psi, attention alpha = softmax(log gate + beta_C*C + beta_sem*S + beta_a*u),
    coupling, drive, meditation phase-overlap (alpha*ov), decay / OU noise / soft saturation.
  * autonomous ticks: no external drive; meditation can self-amplify; phases evolve; OU noise;
    optional bond swaps.  quiet idle (meditation off) vs meditation on are both supported.
  * association maintenance (minimal verified exp22/24 mechanisms):
      - Hebbian rebind: co-driven pairs with co-activation -> C += eta*co*quality (soft switch,
        scope manual/driven, min mass, attn quality option)
      - overwrite: cue + new partner co-driven -> old partner edge C *= (1 - eta*co)
      - lateral inhibition: cue-only external drive -> old partners' amplitude *= (1-eta*...gate)
      - interference: external filler drives (ordinary ext; no special code)
      - heterogeneous durability: node-level dur_mult from initial degree + optional per-edge
        durability in bond-swap partner choice; bond swap p0 / causal on-off.
  * persistence: state_dict / load_state_dict (arrays + RNG bit-generator state + counters),
    clone(); same-RNG restart reproduces uninterrupted trajectory exactly.
  * soft-gate polarization interface (untrained placeholder raw_p for P1 only):
      raw_p = sigmoid(fixed linear z-score combination of [a, s, match, assoc, attn, recency,
      age, role, count]) -- explicitly NOT a trained recall head (P2 replaces it).
      effective_gate = sigmoid(gain * logit(raw_p))  [gate_mode="logit"]
                    or softmax(logit(raw_p)/tau)     [gate_mode="softmax"]
    raw_p is always kept for calibration reporting; gain/tau are soft sharpening only.
    P2 inputs (a/s/assoc/s/age/attn/match) are exposed per node by `features()`.
"""
from __future__ import annotations

import copy
import math
import pickle
from dataclasses import asdict, dataclass, field
from typing import Optional

import numpy as np

TWO_PI = 2.0 * math.pi


def sigmoid(x):
    x = np.clip(x, -60.0, 60.0)
    return 1.0 / (1.0 + np.exp(-x))


class EmbTable:
    """Frozen Qwen input-embedding lookup for the token ids in tok_emb.npz."""
    def __init__(self, ids, emb):
        self.ids = np.asarray(ids, dtype=np.int64)
        self.emb = np.asarray(emb, dtype=np.float32)
        self.id2row = {int(t): i for i, t in enumerate(self.ids)}

    @classmethod
    def load(cls, path):
        z = np.load(path, allow_pickle=True)
        return cls(z["token_ids"], z["embeddings"])

    def lookup(self, toks):
        toks = np.asarray(toks, dtype=np.int64)
        rows = [self.id2row.get(int(t), 0) for t in toks]
        return self.emb[np.asarray(rows, dtype=np.int64)]


@dataclass
class P1Config:
    seed: int = 0
    # ---- field dynamics (product field_real/sparse defaults, adapted) ----
    dt: float = 0.1
    lam: float = 3.0
    a_rest: float = 0.05
    kappa: float = 2.56 / 0.65
    g0: float = 0.65
    a_ign: float = 1.2
    ign_w: float = 0.12
    a_soft: float = 0.9
    mu: float = 12.0
    init_a: float = 0.34
    init_a_jitter: float = 0.01
    sigma_a: float = 0.05
    ou_rho: float = 0.9
    sigma_phi: float = 0.08
    omega0: float = 0.04
    omega_a: float = 0.20
    # ---- attention ----
    attention_on: bool = True
    beta_C: float = 3.0
    beta_sem: float = 1.5
    beta_a: float = 1.5
    assoc_theta: float = 0.15
    assoc_w: float = 0.02
    assoc_floor: float = 0.002
    # ---- meditation ----
    med_I: float = 0.15
    med_theta: float = 0.86
    med_w: float = 0.025
    # P3: meditation selectivity: med_i *= (1 + med_selective_w * H(a_i)); high-amplitude (associated)
    # nodes receive more meditation gain (0 = P1 original uniform alpha-overlap meditation).
    med_selective_w: float = 0.0
    # ---- slow trace ----
    slow_on: bool = True
    lambda_attn: float = 0.35
    lambda_z: float = 0.5
    s_rest: float = 0.12
    init_s: float = 0.12
    lam_s: float = 0.008
    eta_fs: float = 0.5
    a_ign_s: float = 1.2
    ign_w_s: float = 0.07
    a0_rate: float = 0.8
    s_soft: float = 0.7
    mu_s: float = 2.0
    sigma_s: float = 0.006
    ou_s_rho: float = 0.98
    nu0: float = 0.015
    nu_a: float = 0.04
    sigma_psi: float = 0.02
    # ---- input association (cue token -> node) ----
    match_scale: float = 2.0
    match_exact_boost: float = 6.0
    match_age_bias: float = -0.3
    match_role_bias: float = 0.2
    cue_strength: float = 3.0
    # P3: C-propagated cue association weight in cue drive (0 = P1 original direct-match drive).
    # assoc = cue_match @ C captures co-occurrence neighbours (e.g. cue '今年' -> '3'/'岁');
    # ext = strength * (cue_match + cue_assoc_w * assoc / max(assoc)).
    cue_assoc_w: float = 0.0
    # ---- association maintenance (exp22/24 minimal) ----
    plasticity_enabled: bool = True
    drive_threshold: float = 0.5
    rebind_enabled: bool = False
    rebind_eta: float = 0.12
    rebind_max: float = 1.0
    rebind_min_mass: float = 0.0
    rebind_scope: str = "manual"      # manual | driven
    rebind_a0: float = 0.9
    rebind_w: float = 0.06
    rebind_co_min: float = 0.02
    rebind_attn_w: float = 0.0
    overwrite_enabled: bool = False
    overwrite_eta: float = 0.15
    overwrite_floor: float = 0.02
    overwrite_topk: int = 1
    overwrite_margin: float = 0.0
    overwrite_require_recent: bool = True
    overwrite_attn_w: float = 0.0
    inhibit_enabled: bool = False
    inhibit_eta: float = 0.2
    inhibit_gain: float = 1.0
    inhibit_theta: float = 0.75
    inhibit_w: float = 0.08
    inhibit_dominance: bool = False
    # ---- bond swap / durability ----
    swap_p0: float = 0.0              # 0 = no bond swap RNG draws (deterministic)
    swap_mode: str = "bond"           # bond = explicit product rule (-beta_a*avg(a) - beta_s*s - gamma*deg + proximity); random = uniform-pair control (ignores a/s/degree)
    bond_tries: int = 8
    r_prox: float = 0.22
    prox_w: float = 0.02
    prox_floor: float = 0.002
    swap_beta_a: float = 2.0
    swap_beta_s: float = 5.0
    swap_gamma_deg: float = 0.8
    assoc_swap_factor: float = 0.05
    dur_eta: float = 1.5
    dur_min: float = 0.02
    dur_max: float = 50.0
    dur_gate_u0: float = 0.9
    dur_gate_w: float = 0.06
    dur_gate_floor: float = 0.02
    hetero_durability: bool = False   # edge-level: weak initial edges chosen more often in bond trade
    edge_dur_eta: float = 2.0
    # ---- soft gate polarization interface (no head training in P1) ----
    gate_gain: float = 3.0
    gate_mode: str = "logit"          # logit | softmax
    gate_tau: float = 0.5
    # placeholder raw_p fixed weights (NOT trained; P2 replaces with recall MLP)
    ph_w_a: float = 1.6
    ph_w_s: float = 0.8
    ph_w_match: float = 1.2
    ph_w_assoc: float = 1.0
    ph_w_attn: float = 0.6
    ph_w_recency: float = 0.5
    ph_w_age: float = -0.4
    ph_w_role: float = 0.0
    ph_w_count: float = 0.2
    ph_bias: float = -0.8

    def as_dict(self):
        return asdict(self)


class FastFieldP1:
    """Stateful fluctuation field over M token nodes (open vocabulary per dialogue)."""

    def __init__(self, emb_table: EmbTable, tok_ids, strings, E=None, labels=None, age=None, role=None,
                 count=None, first_pos=None, turn_mask=None, C0=None, cfg: Optional[P1Config] = None,
                 seed: Optional[int] = None, cue_tok_ids=None):
        self.cfg = copy.deepcopy(cfg or P1Config())
        self.emb_table = emb_table
        self.tok = np.asarray(tok_ids, dtype=np.int64)
        self.strings = list(strings)
        self.M = len(self.tok)
        if seed is not None:
            self.cfg.seed = int(seed)
        self.rng = np.random.default_rng(int(self.cfg.seed))
        E = np.asarray(E if E is not None else emb_table.lookup(self.tok), dtype=np.float32)
        self.E = E
        self.En = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
        self.S = np.clip(self.En @ self.En.T, -1.0, 1.0)
        self.labels = labels or {}
        self.is_cue_node = np.asarray((self.labels.get("is_cue", np.zeros(self.M)) > 0.5), dtype=bool)
        self.age = np.asarray(age if age is not None else np.zeros(self.M), dtype=np.float64)
        self.role = np.asarray(role if role is not None else np.zeros(self.M), dtype=np.float64)
        self.count = np.asarray(count if count is not None else np.ones(self.M), dtype=np.float64)
        self.first_pos = np.asarray(first_pos if first_pos is not None else np.zeros(self.M), dtype=np.float64)
        self.turn_mask = turn_mask
        # initial association C0: explicit, or unsupervised context adjacency + weak semantic similarity
        if C0 is not None:
            C0 = np.asarray(C0, dtype=np.float64).copy()
        else:
            ctx = np.zeros((self.M, self.M), dtype=np.float64)
            if turn_mask is not None and np.asarray(turn_mask).size:
                tm = np.asarray(turn_mask, dtype=np.float64)
                same = (tm @ tm.T) > 0.5
                ctx = same.astype(np.float64)
                if tm.shape[1] > 1:
                    adj = ((tm[:, 1:] @ tm[:, :-1].T) > 0.5)
                    adj = adj | adj.T
                    ctx = same.astype(np.float64) + 0.25 * adj.astype(np.float64)
            C0 = 0.8 * ctx + 0.15 * np.maximum(0.0, self.S)
        np.fill_diagonal(C0, 0.0)
        C0 = np.clip(C0, 0.0, 1.0)
        self.C0 = C0.copy()
        self.C = C0.copy()
        self.C_init = C0.copy()
        deg = self.C_init.sum(axis=1)
        ld = np.log(deg + 1e-9)
        z = (ld - ld.mean()) / max(ld.std(), 1e-9) if deg.std() > 1e-9 else np.zeros(self.M)
        self.dur_mult = np.clip(np.exp(-self.cfg.dur_eta * z), self.cfg.dur_min, self.cfg.dur_max)
        # state
        c = self.cfg
        self.a = np.maximum(c.init_a + c.init_a_jitter * self.rng.standard_normal(self.M), 0.005)
        self.s = np.maximum(c.init_s + 0.005 * self.rng.standard_normal(self.M), 0.002) if c.slow_on else np.zeros(self.M)
        self.phi = self.rng.uniform(0, TWO_PI, self.M)
        self.psi = self.rng.uniform(0, TWO_PI, self.M)
        self.ou = np.zeros(self.M)
        self.ou_s = np.zeros(self.M)
        self.r = np.zeros(self.M)            # recency trace
        self.t = 0
        self.alpha = np.zeros((self.M, self.M))
        self.coupling = np.zeros(self.M)
        self.last_med = np.zeros(self.M)
        self.last_cue_match = np.zeros(self.M)
        self.last_attn_cue = np.zeros(self.M)
        self.last_driven = np.zeros(self.M, dtype=bool)
        # plasticity state
        self.recent_partners = np.zeros((self.M, self.M), dtype=bool)
        self.old_partners = np.zeros((self.M, self.M), dtype=bool)
        self.last_drive_mask = np.zeros(self.M, dtype=bool)
        self.write_window = False
        self.rebind_active = True
        self.swap_count = 0
        self.swap_participation = np.zeros(self.M, dtype=int)
        self.swap_log = []
        self.rebind_events = 0
        self.rebind_gain = 0.0
        self.overwrite_events = 0
        self.overwrite_loss = 0.0
        self.inhibit_events = 0
        self.inhibit_delta = 0.0
        self.edge_dur_events = 0
        self.traded_init = []             # initial C of edges traded in bond swaps (for durability selection diagnostics)

    # ------------------------------------------------------------ helpers
    def _u(self):
        c = self.cfg
        return self.a + c.lambda_attn * np.maximum(0.0, self.s - c.s_rest) if c.slow_on else self.a

    def open_window(self):
        self.write_window = True

    def close_window(self):
        self.write_window = False

    def history_weights(self):
        """Recency-weighted history drive over history nodes (cue-only nodes get 0)."""
        hist_nodes = (~self.is_cue_node).astype(np.float64)
        w = hist_nodes * (0.5 + 0.5 * self.role) * np.exp(-self.age / 2.0)
        if w.max() > 1e-9:
            w = w / w.max()
        return w

    def ext_nodes(self, node_indices, strength=None):
        """External drive vector with `strength` on given node indices (others 0)."""
        ext = np.zeros(self.M, dtype=np.float64)
        idx = np.asarray(node_indices, dtype=np.int64)
        ext[idx] = float(self.cfg.cue_strength if strength is None else strength)
        return ext

    def cue_association(self, cue_tok_ids):
        """Soft input token -> node association (cosine + exact boost + age/role bias)."""
        c = self.cfg
        cue_tok_ids = np.asarray(cue_tok_ids, dtype=np.int64)
        if cue_tok_ids.size == 0:
            return np.zeros(self.M)
        Q = self.emb_table.lookup(cue_tok_ids)
        Qn = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-9)
        cos = Qn @ self.En.T
        L = len(cue_tok_ids)
        logits = c.match_scale * cos + c.match_age_bias * (self.age / 16.0)[None, :] + c.match_role_bias * self.role[None, :]
        for l in range(L):
            logits[l, self.tok == cue_tok_ids[l]] += c.match_exact_boost
        logits -= logits.max(axis=1, keepdims=True)
        A = np.exp(np.clip(logits, -60.0, 0.0))
        A = A / np.maximum(A.sum(axis=1, keepdims=True), 1e-12)
        return A.mean(axis=0)

    def drive_cue(self, cue_tok_ids, ticks=10, meditation=True, strength=None, record=True):
        """Message event: cue token association drives the field for `ticks` ticks."""
        cm = self.cue_association(cue_tok_ids)
        if record:
            self.last_cue_match = cm.copy()
        st = float(self.cfg.cue_strength if strength is None else strength)
        if self.cfg.cue_assoc_w != 0.0 and cm.size:
            an = (cm @ self.C)
            an = an / max(1e-9, float(an.max()))
            ext = st * (cm + float(self.cfg.cue_assoc_w) * an)
        else:
            ext = st * cm
        acc = np.zeros(self.M)
        for _ in range(int(ticks)):
            self.step(ext=ext, meditation=meditation)
            acc += self.coupling
        self.last_attn_cue = acc / float(max(1, ticks))
        return cm

    def drive_history(self, ticks=20, spacing=1, meditation=True, strength=3.0, record=False):
        """History event: drive history nodes with recency-weighted ext; spacing=1 = consecutive ticks."""
        hw = self.history_weights()
        ext = strength * hw
        cm = hw.copy()
        if record:
            self.last_cue_match = cm
        ts = []
        for i in range(int(ticks)):
            self.step(ext=ext if i % max(1, int(spacing)) == 0 else np.zeros(self.M), meditation=meditation)
            ts.append({"t": self.t, "a_pos": float((self.a * self.labels.get("pos", np.zeros(self.M))).sum()),
                       "a_mean": float(self.a.mean()), "s_mean": float(self.s.mean())})
        return ts

    def idle(self, ticks=10, meditation=True, ext=None, record=True):
        """Autonomous ticks with no message (or optional filler ext). Returns trajectory."""
        ts = []
        for _ in range(int(ticks)):
            self.step(ext=None if ext is None else ext, meditation=meditation)
            if record:
                pos = self.labels.get("pos", np.zeros(self.M))
                fact = self.labels.get("fact", np.zeros(self.M))
                ts.append({
                    "t": self.t, "a_mean": float(self.a.mean()), "s_mean": float(self.s.mean()),
                    "a_pos_mean": float((self.a * pos).sum() / max(1e-9, pos.sum())),
                    "a_fact_mean": float((self.a * fact).sum() / max(1e-9, fact.sum())) if fact.sum() else None,
                    "a_neg_mean": float((self.a * (1 - pos)).sum() / max(1e-9, (1 - pos).sum())),
                    "swap_count": int(self.swap_count),
                })
        return ts

    # ------------------------------------------------------------ core tick
    def step(self, ext=None, meditation=True, extra_drive=None):
        c = self.cfg
        if ext is None:
            ext = np.zeros(self.M)
        ext = np.asarray(ext, dtype=np.float64)
        a, s, phi, psi = self.a, self.s, self.phi, self.psi
        u = self._u()
        if c.attention_on and self.M > 1:
            gate = c.assoc_floor + (1.0 - c.assoc_floor) * sigmoid((self.C - c.assoc_theta) / c.assoc_w)
            logits = np.log(np.maximum(gate, 1e-12)) + c.beta_C * self.C + c.beta_sem * self.S + c.beta_a * u[None, :]
            np.fill_diagonal(logits, -1e9)
            logits -= logits.max(axis=1, keepdims=True)
            ex = np.exp(np.clip(logits, -60.0, 0.0))
            alpha = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
        else:
            alpha = np.zeros((self.M, self.M))
            if self.M == 1:
                alpha[0, 0] = 1.0
        self.alpha = alpha
        coupling = (alpha * a[None, :]).sum(axis=1)
        self.coupling = coupling
        if meditation and c.med_I != 0.0 and self.M > 1:
            cosd = np.cos(phi[:, None] - phi[None, :])
            ov = sigmoid((cosd - c.med_theta) / c.med_w)
            med = c.med_I * (alpha * ov).sum(axis=1)
            if c.med_selective_w != 0.0:
                med = med * (1.0 + c.med_selective_w * sigmoid((a - c.a_ign) / c.ign_w))
        else:
            med = np.zeros(self.M)
        self.last_med = med
        H = sigmoid((a - c.a_ign) / c.ign_w)
        drive = c.kappa * coupling * (c.g0 + (1.0 - c.g0) * H)
        da = -c.lam * (a - c.a_rest) + drive + med + ext - c.mu * np.maximum(0.0, a - c.a_soft) ** 2
        if extra_drive is not None:
            da = da + extra_drive
        self.ou = c.ou_rho * self.ou + math.sqrt(max(1e-12, 1.0 - c.ou_rho ** 2)) * self.rng.standard_normal(self.M)
        a_new = np.maximum(a + c.dt * da + math.sqrt(c.dt) * c.sigma_a * self.ou, 0.0).clip(max=6.0)
        if c.slow_on:
            Hs = sigmoid((a_new - c.a_ign_s) / c.ign_w_s)
            Hs0 = float(sigmoid((c.a0_rate - c.a_ign_s) / c.ign_w_s))
            drive_s = c.eta_fs * (Hs - Hs0)
            ds = -c.lam_s * (s - c.s_rest) + drive_s - c.mu_s * np.maximum(0.0, s - c.s_soft) ** 2
            self.ou_s = c.ou_s_rho * self.ou_s + math.sqrt(max(1e-12, 1.0 - c.ou_s_rho ** 2)) * self.rng.standard_normal(self.M)
            s_new = np.maximum(s + c.dt * ds + math.sqrt(c.dt) * c.sigma_s * self.ou_s, 0.0).clip(max=5.0)
            psi_new = psi + c.dt * (c.nu0 + c.nu_a * s_new) + math.sqrt(c.dt) * c.sigma_psi * self.rng.standard_normal(self.M)
        else:
            s_new = np.zeros(self.M); psi_new = psi.copy()
        phi_new = phi + c.dt * (c.omega0 + c.omega_a * a_new) + math.sqrt(c.dt) * c.sigma_phi * self.rng.standard_normal(self.M)
        self.a, self.s, self.phi, self.psi = a_new, s_new, phi_new, psi_new
        self.r = 0.9 * self.r + ext / max(1.0, float(ext.max())) if ext.max() > 0 else 0.9 * self.r
        self.t += 1
        # association maintenance + bond swap (after amplitude update, product order)
        if c.plasticity_enabled:
            self._apply_plasticity(ext)
        if c.swap_p0 > 0.0 and self.M > 1:
            self._apply_swap()
        self.last_driven = ext > c.drive_threshold
        return self

    # ------------------------------------------------------------ association maintenance
    def _co(self, i, j):
        c = self.cfg
        return float(sigmoid((self.a[i] - c.rebind_a0) / c.rebind_w) * sigmoid((self.a[j] - c.rebind_a0) / c.rebind_w))

    def _apply_plasticity(self, ext):
        c = self.cfg
        driven = ext > c.drive_threshold
        dn = int(driven.sum())
        if dn >= 2:
            ids = np.flatnonzero(driven)
            # window bookkeeping: when driven set changes, previous window pairs become "old partners"
            if not np.array_equal(driven, self.last_drive_mask):
                self.old_partners = self.recent_partners.copy()
                self.recent_partners[:] = False
                self.last_drive_mask = driven.copy()
            # ---- Hebbian rebind on co-driven pairs ----
            rebind_on = bool(c.rebind_enabled and c.rebind_eta > 0)
            if rebind_on:
                if c.rebind_scope == "driven":
                    pass
                elif c.rebind_scope == "manual":
                    rebind_on = bool(self.write_window and self.rebind_active)
                else:
                    rebind_on = False
            if rebind_on:
                for ai in range(len(ids)):
                    i = int(ids[ai])
                    for aj in range(ai + 1, len(ids)):
                        j = int(ids[aj])
                        base = self.C[i, j]
                        if base < c.rebind_min_mass:
                            continue
                        co = self._co(i, j)
                        if co <= c.rebind_co_min:
                            continue
                        q = 1.0
                        if c.rebind_attn_w > 0 and self.alpha.size:
                            rm = max(float(self.alpha[i].max()), 1e-9)
                            rn = max(float(self.alpha[j].max()), 1e-9)
                            q = 1.0 + c.rebind_attn_w * (0.5 * (self.alpha[i, j] / rm + self.alpha[j, i] / rn) - 1.0)
                        d = c.rebind_eta * co * q
                        newv = min(c.rebind_max, self.C[i, j] + d)
                        self.rebind_gain += max(0.0, newv - self.C[i, j])
                        self.C[i, j] = self.C[j, i] = newv
                        self.rebind_events += 1
            # ---- overwrite: cue + new partner suppress old partners ----
            if c.overwrite_enabled and c.overwrite_eta > 0:
                for i in ids:
                    i = int(i)
                    new_ps = [int(j) for j in ids if int(j) != i]
                    if not new_ps:
                        continue
                    new_p = max(new_ps, key=lambda j: self.C_init[i, j] if c.overwrite_require_recent else self.C[i, j]) if c.overwrite_require_recent else max(new_ps, key=lambda j: self.C[i, j])
                    olds = [int(j) for j in np.flatnonzero(self.old_partners[i]) if not driven[j]]
                    if not olds:
                        continue
                    olds = sorted(olds, key=lambda j: -self.C[i, j])[:max(1, int(c.overwrite_topk))]
                    for old in olds:
                        if self.C[i, old] <= c.overwrite_floor + 1e-12:
                            continue
                        if self.C[i, old] > self.C[i, new_p] + c.overwrite_margin or self.C_init[i, old] > self.C_init[i, new_p] + c.overwrite_margin:
                            co = self._co(i, new_p)
                            q = 1.0
                            if c.overwrite_attn_w > 0 and self.alpha.size:
                                rm = max(float(self.alpha[i].max()), 1e-9)
                                q = 1.0 + c.overwrite_attn_w * (self.alpha[i, new_p] / rm - 1.0)
                            oldv = self.C[i, old]
                            newv = max(c.overwrite_floor, oldv * (1.0 - c.overwrite_eta * co * q))
                            self.overwrite_loss += oldv - newv
                            self.C[i, old] = self.C[old, i] = newv
                            self.overwrite_events += 1
            # record current window pairs
            for ai in range(len(ids)):
                i = int(ids[ai])
                for aj in range(ai + 1, len(ids)):
                    j = int(ids[aj])
                    self.recent_partners[i, j] = self.recent_partners[j, i] = True
        # ---- lateral inhibition: cue-only external drive suppresses old partners via active new partner ----
        if c.inhibit_enabled and c.inhibit_eta > 0 and dn == 1 and float(ext.max()) > c.drive_threshold:
            i = int(np.flatnonzero(driven)[0])
            new_ps = np.flatnonzero(self.recent_partners[i])
            olds = np.flatnonzero(self.old_partners[i] & ~self.recent_partners[i])
            if olds.size and new_ps.size:
                gate = max(float(sigmoid((self.a[j] - c.inhibit_theta) / c.inhibit_w)) for j in new_ps)
                if gate > 0.02:
                    for old in olds:
                        old = int(old)
                        dom = 1.0
                        if c.inhibit_dominance:
                            c_new = max(float(self.C[i, j]) for j in new_ps)
                            c_old = float(self.C[i, old])
                            dom = c_new / max(1e-9, c_new + c_old)
                        fac = 1.0 - c.inhibit_eta * c.inhibit_gain * gate * dom
                        fac = max(0.0, fac)
                        olda = self.a[old]
                        self.a[old] = olda * fac
                        self.inhibit_delta += olda - self.a[old]
                        self.inhibit_events += 1

    def _edge_dur_weight(self, i, p):
        """Per-edge durability: weak initial edges are more likely to be traded away."""
        c = self.cfg
        if not c.hetero_durability:
            return 1.0
        pos = self.C_init[self.C_init > 1e-9]
        if pos.size < 2:
            return 1.0
        lg = np.log(pos)
        mu, sd = float(lg.mean()), max(float(lg.std()), 1e-6)
        z = (math.log(max(float(self.C_init[i, p]), 1e-9)) - mu) / sd
        return float(np.clip(math.exp(-c.edge_dur_eta * z), 1.0 / 50.0, 50.0))

    def _sample_partner(self, i, candidates):
        c = self.cfg
        if candidates is None or len(candidates) == 0:
            return None
        if c.hetero_durability:
            w = np.array([max(float(self.C[i, p]), 1e-9) * self._edge_dur_weight(i, int(p)) for p in candidates], dtype=np.float64)
            w = w / max(w.sum(), 1e-12)
            self.edge_dur_events += 1
            pch = int(candidates[int(self.rng.choice(len(candidates), p=w))])
        else:
            pch = int(candidates[int(self.rng.integers(len(candidates)))])
        self.traded_init.append(float(self.C_init[i, pch]))
        return pch

    def _apply_swap(self):
        """Bond swap (soft): weak/low-amplitude pairs are more likely to exchange partners."""
        c = self.cfg
        C_work = self.C
        deg = C_work.sum(axis=1)
        z = self.a * np.exp(1j * self.phi)
        if c.slow_on:
            z = z + c.lambda_z * self.s * np.exp(1j * self.psi)
        pos = np.stack([z.real, z.imag], axis=1)
        ii, jj = np.triu_indices(self.M, 1)
        diff = pos[ii] - pos[jj]
        dist_all = np.sqrt((diff * diff).sum(axis=1))
        p_close = c.prox_floor + (1.0 - c.prox_floor) * sigmoid((c.r_prox - dist_all) / c.prox_w)
        if c.swap_mode == "random":
            # control: uniform pair hazard, ignores amplitude/slow/degree/proximity/durability
            logp = np.full(len(ii), math.log(c.swap_p0), dtype=np.float64)
        else:
            logp = (math.log(c.swap_p0) + np.log(np.maximum(p_close, 1e-12))
                    - c.swap_beta_a * 0.5 * (self.a[ii] + self.a[jj])
                    - c.swap_beta_s * (self.s[ii] + self.s[jj])
                    - c.swap_gamma_deg * (deg[ii] + deg[jj]))
            if c.assoc_swap_factor < 1.0:
                logp = logp + np.where(self.C[ii, jj] > 0, math.log(max(c.assoc_swap_factor, 1e-12)), 0.0)
            u_pair = 0.5 * ((self.a[ii] + 0.5 * self.s[ii]) + (self.a[jj] + 0.5 * self.s[jj]))
            gate = c.dur_gate_floor + (1.0 - c.dur_gate_floor) * sigmoid((c.dur_gate_u0 - u_pair) / c.dur_gate_w)
            logp = logp + gate * 0.5 * (np.log(self.dur_mult[ii]) + np.log(self.dur_mult[jj]))
        probs = np.minimum(1.0, np.exp(np.clip(logp, -60.0, 0.0)))
        draws = self.rng.random(len(ii)) < probs
        for idx in np.flatnonzero(draws):
            i, j = int(ii[idx]), int(jj[idx])
            if c.swap_mode not in ("bond", "random"):
                continue
            ni = np.flatnonzero(C_work[i] > 0)
            nj = np.flatnonzero(C_work[j] > 0)
            if len(ni) == 0 or len(nj) == 0:
                continue
            done = False
            for _ in range(int(c.bond_tries)):
                p_sel = self._sample_partner(i, ni)
                q_sel = self._sample_partner(j, nj)
                if p_sel is None or q_sel is None or p_sel == q_sel or p_sel == j or q_sel == i:
                    continue
                if C_work[i, q_sel] > 0 or C_work[j, p_sel] > 0:
                    continue
                w1 = C_work[i, p_sel]; w2 = C_work[j, q_sel]
                C_work[i, p_sel] = C_work[p_sel, i] = 0.0
                C_work[j, q_sel] = C_work[q_sel, j] = 0.0
                C_work[i, q_sel] = C_work[q_sel, i] = w1
                C_work[j, p_sel] = C_work[p_sel, j] = w2
                self.swap_count += 1
                self.swap_participation[i] += 1; self.swap_participation[j] += 1
                self.swap_participation[p_sel] += 1; self.swap_participation[q_sel] += 1
                self.swap_log.append({"t": int(self.t), "i": i, "j": j, "p": int(p_sel), "q": int(q_sel),
                                      "w1": round(float(w1), 4), "w2": round(float(w2), 4),
                                      "mean_a": round(float(0.5 * (self.a[i] + self.a[j])), 4),
                                      "mean_s": round(float(0.5 * (self.s[i] + self.s[j])), 4)})
                done = True
                break
            if not done:
                continue

    # ------------------------------------------------------------ features / placeholder p / soft gate
    def features(self, cue_match=None):
        """Per-node feature dict for P2 recall head (a, s, match, assoc, attn, recency, age, role, count)."""
        c = self.cfg
        match = self.last_cue_match if cue_match is None else np.asarray(cue_match, dtype=np.float64)
        assoc = match @ self.C if match.size else np.zeros(self.M)
        attn = self.last_attn_cue if self.last_attn_cue.size else self.coupling
        rec = self.r
        age_norm = self.age / 16.0
        return {
            "a": self.a.copy(), "s": self.s.copy(), "match": match.copy(), "assoc": assoc.copy(),
            "attn": np.asarray(attn, dtype=np.float64).copy(), "recency": rec.copy(),
            "age": age_norm.copy(), "role": self.role.copy(), "count": np.log1p(self.count).copy(),
            "med_gain": self.last_med.copy(),
        }

    def recall_features(self, cue_match=None):
        """P2-aligned 6 core inputs: [a, assoc, s, age, attn, match] (plus extras)."""
        f = self.features(cue_match)
        return {"a": f["a"], "assoc": f["assoc"], "s": f["s"], "age": f["age"], "attn": f["attn"],
                "match": f["match"], "recency": f["recency"], "role": f["role"], "count": f["count"]}

    def placeholder_raw_p(self, cue_match=None):
        """UNTRAINED placeholder raw_p for P1 gate-interface diagnostics only (P2 replaces with MLP).
        Fixed z-score linear combination; high amplitude/association -> higher raw_p."""
        c = self.cfg
        f = self.features(cue_match)

        def z(x):
            sd = float(np.std(x))
            return (x - float(np.mean(x))) / sd if sd > 1e-9 else np.zeros_like(x)

        logit = (c.ph_w_a * z(f["a"]) + c.ph_w_s * z(f["s"]) + c.ph_w_match * z(f["match"])
                 + c.ph_w_assoc * z(f["assoc"]) + c.ph_w_attn * z(f["attn"]) + c.ph_w_recency * z(f["recency"])
                 + c.ph_w_age * z(f["age"]) + c.ph_w_role * z(f["role"]) + c.ph_w_count * z(f["count"]) + c.ph_bias)
        return sigmoid(logit), logit, f

    @staticmethod
    def effective_gate(raw_p, gain=3.0, mode="logit", tau=0.5):
        """Soft-gate polarization: raw_p kept for calibration; gate is sharpened (no clipping/threshold)."""
        p = np.clip(np.asarray(raw_p, dtype=np.float64), 1e-6, 1.0 - 1e-6)
        logit = np.log(p / (1.0 - p))
        if mode == "softmax":
            t = logit / max(1e-6, float(tau))
            t = t - t.max()
            ex = np.exp(np.clip(t, -60.0, 0.0))
            return ex / max(ex.sum(), 1e-12)
        return sigmoid(float(gain) * logit)

    def soft_bundle_weights(self, cue_match=None, gain=None, mode=None, tau=None):
        c = self.cfg
        raw_p, logit, f = self.placeholder_raw_p(cue_match)
        g = self.effective_gate(raw_p, c.gate_gain if gain is None else gain, c.gate_mode if mode is None else mode,
                                c.gate_tau if tau is None else tau)
        return g, raw_p, f

    def outputs(self, cue_match=None, gain=None, mode=None, tau=None):
        """Unified fast P1 output: per-node p/gate + P2 features + bundle weights + recalled tokens."""
        c = self.cfg
        raw_p, logit, f = self.placeholder_raw_p(cue_match)
        eff = self.effective_gate(raw_p, c.gate_gain if gain is None else gain, c.gate_mode if mode is None else mode,
                                  c.gate_tau if tau is None else tau)
        # soft recall bundle: softmax over effective logits (low-temp soft top-k style, no hard cut)
        eff_logit = np.log(np.clip(eff, 1e-9, 1.0) / np.clip(1.0 - eff, 1e-9, 1.0)) if (c.gate_mode if mode is None else mode) == "logit" else np.log(np.clip(eff, 1e-12, None))
        bw = eff_logit / max(1e-6, float(c.gate_tau if tau is None else tau))
        bw = bw - bw.max()
        bw = np.exp(np.clip(bw, -60.0, 0.0)); bw = bw / max(bw.sum(), 1e-12)
        return {"raw_p": raw_p, "effective_gate": eff, "bundle_weights": bw, "features": f,
                "p2_inputs": self.recall_features(cue_match), "tokens": self.tok.copy(),
                "strings": list(self.strings), "a": self.a.copy(), "s": self.s.copy(),
                "assoc": f["assoc"], "match": f["match"], "attn": f["attn"]}

    # ------------------------------------------------------------ persistence
    _ARRAYS = ("a", "s", "phi", "psi", "ou", "ou_s", "r", "C", "C_init", "recent_partners", "old_partners",
               "last_drive_mask", "alpha", "coupling", "last_med", "last_cue_match", "last_attn_cue",
               "last_driven", "swap_participation")
    _SCALARS = ("t", "swap_count", "rebind_events", "rebind_gain", "overwrite_events", "overwrite_loss",
                "inhibit_events", "inhibit_delta", "edge_dur_events", "write_window", "rebind_active",
                )

    def state_dict(self):
        st = {k: (getattr(self, k).copy() if isinstance(getattr(self, k), np.ndarray) else copy.deepcopy(getattr(self, k)))
              for k in self._ARRAYS + ("swap_log",)}
        st.update({k: getattr(self, k) for k in self._SCALARS if hasattr(self, k)})
        st["rng_state"] = copy.deepcopy(self.rng.bit_generator.state)
        st["cfg"] = self.cfg.as_dict()
        st["tok"] = self.tok.copy(); st["M"] = int(self.M); st["t"] = int(self.t)
        return st

    def load_state_dict(self, st):
        for k in self._ARRAYS:
            if k in st:
                setattr(self, k, st[k].copy() if isinstance(st[k], np.ndarray) else copy.deepcopy(st[k]))
        for k in self._SCALARS:
            if k in st:
                setattr(self, k, copy.deepcopy(st[k]))
        self.swap_log = copy.deepcopy(st.get("swap_log", []))
        self.t = int(st.get("t", self.t))
        self.rng.bit_generator.state = copy.deepcopy(st["rng_state"])
        self.last_drive_mask = st.get("last_drive_mask", self.last_drive_mask).copy() if isinstance(st.get("last_drive_mask"), np.ndarray) else self.last_drive_mask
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

    # ------------------------------------------------------------ gate distribution diagnostics
    @staticmethod
    def gate_stats(p, n_bins=10):
        p = np.asarray(p, dtype=np.float64).reshape(-1)
        if p.size == 0:
            return {"n": 0}
        hist = []
        for b in range(n_bins):
            lo, hi = b / n_bins, (b + 1) / n_bins
            m = (p >= lo) & (p < hi if b < n_bins - 1 else p <= hi)
            hist.append({"lo": round(lo, 2), "hi": round(hi, 2), "n": int(m.sum()), "frac": round(float(m.mean()), 4)})
        pc = np.clip(p, 1e-12, 1 - 1e-12)
        ent = -(pc * np.log2(pc) + (1 - pc) * np.log2(1 - pc))
        return {
            "n": int(p.size), "mean": round(float(p.mean()), 5), "std": round(float(p.std()), 5),
            "high_conf": round(float(((p <= 0.1) | (p >= 0.9)).mean()), 5),
            "high_one": round(float((p >= 0.9).mean()), 5), "low_zero": round(float((p <= 0.1).mean()), 5),
            "middle_band": round(float(((p >= 0.3) & (p <= 0.7)).mean()), 5),
            "entropy_bits": round(float(ent.mean()), 5), "hist": hist,
        }
