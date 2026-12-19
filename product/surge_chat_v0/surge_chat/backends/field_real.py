"""Real-token fluctuation field: 128 Qwen tokens, co-occurrence graph, Qwen embeddings.

Mechanism follows exp3 v2, with real-token additions:
  * weighted co-occurrence graph C (474 edges) + Qwen input-embedding cosine similarity S;
  * attention logits = beta_C*C_ij + beta_sem*S_ij + beta_a*u_j over C-neighbours;
  * slow vector L3 as in v2 (own phase/frequency/noise, fast->slow write,
    attention-logit modulation, geometry + swap protection);
  * bond swaps exchange one current partner each (preserves row sums / total edge weight);
  * durability/hazard is derived from REAL token statistics (co-occurrence degree +
    corpus frequency, z-scored log-strength), not from any Ebbinghaus target:
    weak tokens have larger quiet-state swap multiplier (fragile), strong tokens smaller.

No gradients, no Qwen decoding here (readout returns token strings / ids; generation is separate).
"""
from __future__ import annotations
from dataclasses import dataclass, asdict
from typing import Optional
import math, os
import numpy as np

DATA_NPZ = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "real_tokens_v0.npz")


@dataclass
class RealFieldConfig:
    seed: int = 0
    data_npz: str = DATA_NPZ
    # fast layer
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
    sigma_a: float = 0.05
    ou_rho: float = 0.9
    sigma_phi: float = 0.08
    omega0: float = 0.04
    omega_a: float = 0.20
    # attention
    attention_on: bool = True
    beta_C: float = 3.0
    beta_sem: float = 1.5
    beta_a: float = 1.5
    assoc_theta: float = 0.15
    assoc_w: float = 0.02
    assoc_floor: float = 0.002
    # meditation
    med_I: float = 0.5
    med_theta: float = 0.86
    med_w: float = 0.025
    med_stochastic: bool = False  # tried two-level Bernoulli overlap: idle became hyperactive; keep continuous soft gate
    # slow layer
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
    # swaps
    r_prox: float = 0.22
    prox_w: float = 0.02
    prox_floor: float = 0.002
    swap_p0: float = 0.004
    swap_beta_a: float = 2.0
    swap_beta_s: float = 5.0
    swap_gamma_deg: float = 0.8
    swap_mode: str = "bond"
    bond_tries: int = 8
    # data-derived durability (hazard multiplier)
    dur_eta: float = 1.5
    dur_min: float = 0.02
    dur_max: float = 50.0
    dur_gate_u0: float = 0.9
    dur_gate_w: float = 0.06
    dur_gate_floor: float = 0.02
    assoc_swap_factor: float = 0.05
    swap_overlap_soft: bool = True
    t_talk: float = 1.0
    gate_floor: float = 0.01
    gate_ceil: float = 0.99
    speak_theta: float = 1.10
    speak_w: float = 0.02
    recall_theta: float = 0.85
    recall_w: float = 0.04


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


class RealField:
    def __init__(self, cfg: Optional[RealFieldConfig] = None, seed: Optional[int] = None):
        self.cfg = cfg or RealFieldConfig()
        if seed is not None:
            self.cfg.seed = seed
        c = self.cfg
        self.rng = np.random.default_rng(c.seed)
        d = np.load(c.data_npz, allow_pickle=True)
        self.strings = [str(x) for x in d["strings"]]
        self.token_ids = d["token_ids"].astype(np.int64)
        self.counts = d["counts"].astype(np.float64)
        self.C = d["assoc"].astype(np.float64).copy()
        self.n = len(self.strings)
        E = d["embeddings"].astype(np.float32)
        E = E / np.maximum(np.linalg.norm(E, axis=1, keepdims=True), 1e-9)
        self.emb = E
        self.S = d["embedding_similarity"].astype(np.float64)
        self.deg = self.C.sum(axis=1)
        # data-derived strength -> hazard multiplier (higher mult = more fragile)
        ld = np.log(self.deg + 1e-9); lc = np.log(self.counts + 1e-9)
        zd = (ld - ld.mean()) / max(ld.std(), 1e-9)
        zc = (lc - lc.mean()) / max(lc.std(), 1e-9)
        z = 0.5 * zd + 0.5 * zc
        self.dur_mult = np.clip(np.exp(-c.dur_eta * z), c.dur_min, c.dur_max)
        self.a = np.full(self.n, c.init_a) + self.rng.normal(0, 0.01, self.n)
        self.a = np.maximum(self.a, 0.005)
        self.s = np.full(self.n, c.init_s) + self.rng.normal(0, 0.005, self.n) if c.slow_on else np.zeros(self.n)
        self.s = np.maximum(self.s, 0.002)
        self.phi = self.rng.uniform(0, 2 * np.pi, self.n)
        self.psi = self.rng.uniform(0, 2 * np.pi, self.n)
        self.ou = np.zeros(self.n); self.ou_s = np.zeros(self.n)
        self.t = 0; self.swap_count = 0
        self.swap_participation = np.zeros(self.n, dtype=int)
        self.swap_log = []
        self.attn = np.zeros((self.n, self.n))
        self.coupling = np.zeros(self.n)

    def _u(self):
        c = self.cfg
        if c.slow_on:
            return self.a + c.lambda_attn * np.maximum(0.0, self.s - c.s_rest)
        return self.a

    def step(self, ext=None, meditation=True, extra_drive=None):
        c = self.cfg; C = self.C
        a, s, phi, psi = self.a, self.s, self.phi, self.psi
        deg = C.sum(axis=1)
        if ext is None:
            ext = np.zeros(self.n)
        u = self._u()
        if c.attention_on:
            # soft association gate: no hard C>0 mask; C=0 still gets a tiny floor probability
            gate = c.assoc_floor + (1.0 - c.assoc_floor) * _sigmoid((C - c.assoc_theta) / c.assoc_w)
            logits = np.log(gate) + c.beta_C * C + c.beta_sem * self.S + c.beta_a * u[None, :]
            np.fill_diagonal(logits, -1e9)
            logits = logits - logits.max(axis=1, keepdims=True)
            ex = np.exp(np.clip(logits, -60.0, 0.0))
            alpha = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
        else:
            alpha = np.zeros((self.n, self.n))
        self.attn = alpha
        coupling_fast = (alpha * a[None, :]).sum(axis=1)
        self.coupling = coupling_fast
        if meditation and c.med_I != 0.0:
            cosd = np.cos(phi[:, None] - phi[None, :])
            # soft phase-coincidence probability, no hard cutoff / clip
            ov = _sigmoid((cosd - c.med_theta) / c.med_w)
            if c.med_stochastic:
                # two-level soft gate: overlap event fires with probability ov (0/1 outcome);
                # expected boost = med_I * alpha * ov, but realisations are concentrated at 0 or boost.
                ev = self.rng.random((self.n, self.n)) < ov
                ev = np.triu(ev, 1); ev = ev | ev.T
                med = c.med_I * (alpha * ev).sum(axis=1)
            else:
                med = c.med_I * (alpha * ov).sum(axis=1)
        else:
            med = np.zeros(self.n)
        H = _sigmoid((a - c.a_ign) / c.ign_w)
        drive = c.kappa * coupling_fast * (c.g0 + (1 - c.g0) * H)
        da = -c.lam * (a - c.a_rest) + drive + med + ext - c.mu * np.maximum(0.0, a - c.a_soft) ** 2
        if extra_drive is not None:
            da = da + extra_drive
        self.ou = c.ou_rho * self.ou + math.sqrt(1 - c.ou_rho ** 2) * self.rng.normal(size=self.n)
        a_new = np.maximum(a + c.dt * da + math.sqrt(c.dt) * c.sigma_a * self.ou, 0.0)
        if c.slow_on:
            Hs = _sigmoid((a_new - c.a_ign_s) / c.ign_w_s)
            Hs0 = float(_sigmoid((c.a0_rate - c.a_ign_s) / c.ign_w_s))
            drive_s = c.eta_fs * (Hs - Hs0)
            ds = -c.lam_s * (s - c.s_rest) + drive_s - c.mu_s * np.maximum(0.0, s - c.s_soft) ** 2
            self.ou_s = c.ou_s_rho * self.ou_s + math.sqrt(1 - c.ou_s_rho ** 2) * self.rng.normal(size=self.n)
            s_new = np.maximum(s + c.dt * ds + math.sqrt(c.dt) * c.sigma_s * self.ou_s, 0.0)
            psi_new = psi + c.dt * (c.nu0 + c.nu_a * s_new) + math.sqrt(c.dt) * c.sigma_psi * self.rng.normal(size=self.n)
        else:
            s_new = np.zeros(self.n); psi_new = psi.copy()
        phi_new = phi + c.dt * (c.omega0 + c.omega_a * a_new) + math.sqrt(c.dt) * c.sigma_phi * self.rng.normal(size=self.n)
        z = a_new * np.exp(1j * phi_new)
        if c.slow_on:
            z = z + c.lambda_z * s_new * np.exp(1j * psi_new)
        if c.swap_p0 > 0:
            pos = np.stack([z.real, z.imag], axis=1)
            C_work = C.copy(); deg_work = deg.copy()
            ii, jj = np.triu_indices(self.n, 1)
            diff = pos[ii] - pos[jj]
            dist_all = np.sqrt((diff * diff).sum(axis=1))
            # soft proximity: every pair gets probability, no hard distance cutoff
            p_close = c.prox_floor + (1.0 - c.prox_floor) * _sigmoid((c.r_prox - dist_all) / c.prox_w)
            if True:
                ci, cj = ii, jj; cd = dist_all
                logp = (math.log(c.swap_p0) + np.log(np.maximum(p_close, 1e-12))
                        - c.swap_beta_a * 0.5 * (a_new[ci] + a_new[cj])
                        - c.swap_beta_s * (s_new[ci] + s_new[cj])
                        - c.swap_gamma_deg * (deg_work[ci] + deg_work[cj]))
                if c.assoc_swap_factor < 1.0:
                    logp = logp + np.where(C[ii, jj] > 0, math.log(max(c.assoc_swap_factor, 1e-12)), 0.0)
                u_pair = 0.5 * ((a_new[ci] + 0.5 * s_new[ci]) + (a_new[cj] + 0.5 * s_new[cj]))
                gate = c.dur_gate_floor + (1.0 - c.dur_gate_floor) * _sigmoid((c.dur_gate_u0 - u_pair) / c.dur_gate_w)
                logp = logp + gate * 0.5 * (np.log(self.dur_mult[ci]) + np.log(self.dur_mult[cj]))
                probs = np.minimum(1.0, np.exp(np.clip(logp, -60.0, 0.0)))
                draws = self.rng.random(len(ci)) < probs
                for idx in np.flatnonzero(draws):
                    i, j = int(ci[idx]), int(cj[idx])
                    if c.swap_mode == "bond":
                        ni = np.flatnonzero(C_work[i] > 0); nj = np.flatnonzero(C_work[j] > 0)
                        if len(ni) == 0 or len(nj) == 0:
                            continue
                        done = False
                        for _ in range(c.bond_tries):
                            p_sel = int(ni[int(self.rng.integers(len(ni)))]); q_sel = int(nj[int(self.rng.integers(len(nj)))])
                            if p_sel == q_sel or p_sel == j or q_sel == i:
                                continue
                            if C_work[i, q_sel] > 0 or C_work[j, p_sel] > 0:
                                continue
                            w1 = C_work[i, p_sel]; w2 = C_work[j, q_sel]
                            C_work[i, p_sel] = C_work[p_sel, i] = 0.0
                            C_work[j, q_sel] = C_work[q_sel, j] = 0.0
                            C_work[i, q_sel] = C_work[q_sel, i] = w2
                            C_work[j, p_sel] = C_work[p_sel, j] = w1
                            done = True
                            break
                        if not done:
                            continue
                    else:
                        wrow_i = C_work[i].copy(); wrow_j = C_work[j].copy()
                        C_work[[i, j], :] = C_work[[j, i], :]
                        C_work[:, [i, j]] = C_work[:, [j, i]]
                        C_work[i, i] = C_work[j, j] = 0.0
                        deg_work = C_work.sum(axis=1)
                    self.swap_count += 1
                    self.swap_participation[i] += 1; self.swap_participation[j] += 1
                    self.swap_log.append({"tick": self.t + 1, "i": i, "j": j,
                                          "mean_a": round(float(0.5 * (a_new[i] + a_new[j])), 4),
                                          "mean_s": round(float(0.5 * (s_new[i] + s_new[j])), 4)})
            self.C = C_work
        self.a, self.s, self.phi, self.psi = a_new, s_new, phi_new, psi_new
        self.t += 1
        return {"a": a_new, "s": s_new, "phi": phi_new, "psi": psi_new, "active": a_new > c.t_talk}

    def top_tokens(self, k=8, threshold=0.0):
        idx = np.argsort(-self.a)[:k]
        return [(self.strings[int(i)], int(self.token_ids[int(i)]), round(float(self.a[int(i)]), 3)) for i in idx
                if self.a[int(i)] > threshold]

    def reset_phases(self, indices, value=0.0):
        self.phi[np.asarray(indices, dtype=int)] = value

    # ---- soft readout / recall probabilities (no hard a>T_talk switch) ----
    def speak_prob(self, a=None):
        c = self.cfg
        x = self.a if a is None else np.asarray(a, dtype=float)
        return c.gate_floor + (c.gate_ceil - c.gate_floor) * _sigmoid((x - c.speak_theta) / c.speak_w)

    def speech_prob_any(self):
        # Soft gate on the current winner (soft-max of field activity), NOT a product of
        # 128 independent Bernoulli gates (which would saturate near 1 even when idle).
        return float(self.speak_prob(np.array([self.a.max()]))[0])

    def recall_prob(self, a=None):
        c = self.cfg
        x = self.a if a is None else np.asarray(a, dtype=float)
        return c.gate_floor + (c.gate_ceil - c.gate_floor) * _sigmoid((x - c.recall_theta) / c.recall_w)

    def sample_speech(self):
        """Bernoulli soft gate: returns token indices sampled as 'spoken' this step."""
        p = self.speak_prob()
        return np.flatnonzero(self.rng.random(self.n) < p)

    def neighbors(self, i, k=3):
        idx = [j for j in np.argsort(-self.C[i]) if j != i and self.C[i, j] > 0][:k]
        return idx
