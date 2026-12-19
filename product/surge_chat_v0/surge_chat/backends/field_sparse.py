"""Optional experimental 512-token sparse / anti-hub fluctuation field.

Productized copy of the exp11 ``field_sparse.py`` prototype
 (``experiments/exp11_field_scale/src/field_sparse.py``), read-only reference
from exp4 ``field_real.py`` not modified.  It keeps the exp4 dynamics and adds
three handcrafted mechanisms (0 trainable parameters; inference only):

1. **Sparse top-k candidate attention** (default ``topk=16``):
   each row attends only to its top-8 co-occurrence (C) neighbours union its
   top-8 embedding-similarity (S) neighbours.  Softmax runs only over those
   candidates; non-candidates have probability 0.  Attention / meditation cost
   drops from O(N^2) to O(N*k), and random phase-coincidence accumulation is
   bounded by k.
2. **Anti-hub column normalization** (default ``hub_gamma=1.0``):
   candidate in-degree ``indeg_j`` = number of rows that include j as candidate.
   Logits get ``-hub_gamma * log((1+indeg_j)/(1+mean_indeg))``; after row
   normalization this is a soft column weight ``(1+indeg_j)^(-gamma)``.  It
   down-weights both function-word hubs and semantic hubs.
3. **Slow-trace recall** (default ``slow_to_fast=0.35``) + recalibrated
   meditation (default ``med_I=0.10``): the slow layer ``s`` also adds a small
   direct drive ``slow_to_fast * max(0, s - s_rest)`` to the fast layer so
   driven content is not immediately lost during settle ticks.  Meditation is
   still the exp4 continuous sigmoid phase-overlap term (no hard threshold /
   random 0-1 gate), only its strength is re-calibrated for the sparse 512
   field.

Prototype simplifications / honesty (see exp12 report):
* Candidate membership is static (built from the initial C/S at load time; bond
  swaps later modify edge weights but do not rebuild candidate sets).
* Bond swaps are restricted to candidate-pair edges by default
  (``swap_pairs="cand"``); ``"all"`` restores the old N*(N-1)/2 loop.
* Soft gates (p_speak / p_recall / p_close / association gate) and all exp4
  dynamics are otherwise unchanged.  No gradients, no training, no backprop.
* This is an experimental backend (``experimental=true`` in config); the
  product default remains the 128-token ``field_real`` backend.
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional
import math, os
import numpy as np

_PRODUCT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
DEFAULT_DATA = os.path.join(_PRODUCT_ROOT, "data", "real_tokens_v1_512.npz")


@dataclass
class SparseFieldConfig:
    seed: int = 0
    data_npz: str = DEFAULT_DATA
    # ---- fast layer (exp4 defaults) ----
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
    # ---- attention (exp4 defaults) ----
    attention_on: bool = True
    beta_C: float = 3.0
    beta_sem: float = 1.5
    beta_a: float = 1.5
    assoc_theta: float = 0.15
    assoc_w: float = 0.02
    assoc_floor: float = 0.002
    # ---- meditation (exp4 defaults) ----
    med_I: float = 0.10
    med_theta: float = 0.86
    med_w: float = 0.025
    med_stochastic: bool = False
    # ---- slow layer (exp4 defaults) ----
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
    # ---- swaps (exp4 defaults) ----
    r_prox: float = 0.22
    prox_w: float = 0.02
    prox_floor: float = 0.002
    swap_p0: float = 0.004
    swap_beta_a: float = 2.0
    swap_beta_s: float = 5.0
    swap_gamma_deg: float = 0.8
    swap_mode: str = "bond"
    bond_tries: int = 8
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
    # ---- exp11 mechanism switches ----
    attention_mode: str = "sparse"       # "dense" (exp4 old) | "sparse"
    topk: int = 12
    cand_kc: int = 6                     # C neighbours in candidate union
    cand_ks: int = 6                     # embedding neighbours in candidate union
    cand_mode: str = "c_plus_sem"        # "c_plus_sem" | "combined"
    sem_gate_floor: float = 0.10         # sparse: association-gate floor for candidates
    hub_gamma: float = 1.0               # 0 = off; 1.0 = / (1+indeg) soft normalization (exp11 prototype)
    hub_med_extra: float = 0.0           # extra target-side hub weight on meditation
    hub_clip: float = 10.0
    swaps_on: bool = True
    swap_pairs: str = "cand"             # sparse: "cand" = only pairs with a candidate edge; "all" = old N choose 2
    slow_to_fast: float = 0.35           # direct slow-trace -> fast drive (exp11 prototype; 0 = exp4 behavior)
    collect_attn: bool = False           # build dense alpha for diagnostics


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-np.clip(x, -60.0, 60.0)))


class SparseField:
    def __init__(self, cfg: Optional[SparseFieldConfig] = None, seed: Optional[int] = None):
        self.cfg = cfg or SparseFieldConfig()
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
        S = d["embedding_similarity"].astype(np.float64).copy()
        np.fill_diagonal(S, -1.0)  # self is never a candidate
        self.S = S
        self.deg = self.C.sum(axis=1)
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
        self.cand = None
        self.cand_indeg = None
        self.hub_w = np.ones(self.n)
        self._mean_indeg = 0.0
        self.pair_i = None
        self.pair_j = None
        if c.attention_mode == "sparse":
            self._build_candidates()
        self.last_diag = None

    # ------------------------------------------------------------------ #
    # candidate graph + static hub weights
    # ------------------------------------------------------------------ #
    def _build_candidates(self):
        c = self.cfg; n = self.n
        if c.cand_mode == "combined":
            score = c.beta_C * self.C + c.beta_sem * self.S
            np.fill_diagonal(score, -np.inf)
            k = min(int(c.topk), n - 1)
            cand = np.argpartition(-score, k - 1, axis=1)[:, :k]
            rows = np.arange(n)[:, None]
            order = np.argsort(-score[rows, cand], axis=1)
            cand = cand[rows, order]
        else:
            kc = max(0, min(int(c.cand_kc), n - 1)); ks = max(0, min(int(c.cand_ks), n - 1))
            k = max(1, min(int(c.topk), n - 1, max(1, kc + ks)))
            Cm = self.C.copy(); np.fill_diagonal(Cm, -1.0)
            Sm = self.S.copy(); np.fill_diagonal(Sm, -np.inf)
            raw_all = c.beta_C * self.C + c.beta_sem * self.S
            np.fill_diagonal(raw_all, -np.inf)
            cand = np.zeros((n, k), dtype=np.int64)
            for i in range(n):
                c_idx = np.argsort(-Cm[i])[:kc]
                c_idx = [int(j) for j in c_idx if Cm[i, j] > 0]
                s_idx = [int(j) for j in np.argsort(-Sm[i])[:ks]]
                idx = list(dict.fromkeys(c_idx + s_idx))
                idx = [j for j in idx if j != i]
                if len(idx) < k:
                    for j in np.argsort(-raw_all[i]):
                        if len(idx) >= k:
                            break
                        if int(j) != i and int(j) not in idx:
                            idx.append(int(j))
                elif len(idx) > k:
                    idx = sorted(idx, key=lambda j: -raw_all[i, j])[:k]
                cand[i] = idx[:k]
        self.cand = cand
        self.cand_indeg = np.bincount(cand.ravel(), minlength=n).astype(np.float64)
        self._mean_indeg = float(self.cand_indeg.mean())
        self.hub_w = self._hub_weights()
        if c.swap_pairs == "cand":
            m = np.zeros((n, n), dtype=bool)
            m[np.arange(n)[:, None], cand] = True
            m = m | m.T
            pi, pj = np.triu_indices(n, 1)
            keep = m[pi, pj]
            self.pair_i = pi[keep]
            self.pair_j = pj[keep]

    def _hub_weights(self):
        c = self.cfg
        if c.hub_gamma <= 0:
            return np.ones(self.n)
        w = ((1.0 + self._mean_indeg) / (1.0 + self.cand_indeg)) ** c.hub_gamma
        return np.clip(w, 1.0 / c.hub_clip, c.hub_clip)

    # ------------------------------------------------------------------ #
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
        alpha_dense = None
        alpha_k = None
        cand = None
        if c.attention_on:
            if c.attention_mode == "sparse" and self.cand is not None:
                cand = self.cand
                rows = np.arange(self.n)[:, None]
                Cc = C[rows, cand]
                Sc = self.S[rows, cand]
                gate = c.assoc_floor + (1.0 - c.assoc_floor) * _sigmoid((Cc - c.assoc_theta) / c.assoc_w)
                if c.sem_gate_floor > c.assoc_floor:
                    gate = np.maximum(gate, c.sem_gate_floor)
                logits = np.log(gate) + c.beta_C * Cc + c.beta_sem * Sc + c.beta_a * u[cand]
                if c.hub_gamma > 0:
                    logits = logits - c.hub_gamma * np.log((1.0 + self.cand_indeg[cand]) / (1.0 + self._mean_indeg))
                logits = logits - logits.max(axis=1, keepdims=True)
                ex = np.exp(np.clip(logits, -60.0, 0.0))
                alpha_k = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
                coupling_fast = (alpha_k * a[cand]).sum(axis=1)
                if c.collect_attn:
                    alpha_dense = np.zeros((self.n, self.n))
                    np.put_along_axis(alpha_dense, cand, alpha_k, axis=1)
            else:
                # exp4 dense path (unchanged math / RNG order)
                gate = c.assoc_floor + (1.0 - c.assoc_floor) * _sigmoid((C - c.assoc_theta) / c.assoc_w)
                logits = np.log(gate) + c.beta_C * C + c.beta_sem * self.S + c.beta_a * u[None, :]
                np.fill_diagonal(logits, -1e9)
                logits = logits - logits.max(axis=1, keepdims=True)
                ex = np.exp(np.clip(logits, -60.0, 0.0))
                alpha_dense = ex / np.maximum(ex.sum(axis=1, keepdims=True), 1e-12)
                coupling_fast = (alpha_dense * a[None, :]).sum(axis=1)
        else:
            alpha_dense = np.zeros((self.n, self.n))
            coupling_fast = np.zeros(self.n)
        if alpha_dense is not None:
            self.attn = alpha_dense
        self.coupling = coupling_fast
        if meditation and c.med_I != 0.0:
            if cand is not None:
                cosd = np.cos(phi[:, None] - phi[cand])
                ov = _sigmoid((cosd - c.med_theta) / c.med_w)
                if c.med_stochastic:
                    ev = self.rng.random((self.n, cand.shape[1])) < ov
                    med = c.med_I * (alpha_k * ev).sum(axis=1)
                else:
                    med = c.med_I * (alpha_k * ov).sum(axis=1)
                if c.hub_med_extra != 0.0:
                    med = med * (self.hub_w[cand] ** c.hub_med_extra).mean(axis=1)
            else:
                cosd = np.cos(phi[:, None] - phi[None, :])
                ov = _sigmoid((cosd - c.med_theta) / c.med_w)
                if c.med_stochastic:
                    ev = self.rng.random((self.n, self.n)) < ov
                    ev = np.triu(ev, 1); ev = ev | ev.T
                    med = c.med_I * (alpha_dense * ev).sum(axis=1)
                else:
                    med = c.med_I * (alpha_dense * ov).sum(axis=1)
        else:
            med = np.zeros(self.n)
        H = _sigmoid((a - c.a_ign) / c.ign_w)
        drive = c.kappa * coupling_fast * (c.g0 + (1 - c.g0) * H)
        leak = -c.lam * (a - c.a_rest)
        recall = c.slow_to_fast * np.maximum(0.0, s - c.s_rest) if c.slow_to_fast else 0.0
        da = leak + drive + med + ext + recall - c.mu * np.maximum(0.0, a - c.a_soft) ** 2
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
        if c.swaps_on and c.swap_p0 > 0:
            pos = np.stack([z.real, z.imag], axis=1)
            C_work = C.copy(); deg_work = deg.copy()
            if c.swap_pairs == "cand" and self.pair_i is not None:
                ii, jj = self.pair_i, self.pair_j
            else:
                ii, jj = np.triu_indices(self.n, 1)
            diff = pos[ii] - pos[jj]
            dist_all = np.sqrt((diff * diff).sum(axis=1))
            p_close = c.prox_floor + (1.0 - c.prox_floor) * _sigmoid((c.r_prox - dist_all) / c.prox_w)
            ci, cj = ii, jj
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
        self.last_diag = {"med": med, "drive": drive, "leak": leak, "coupling": coupling_fast,
                          "recall": recall, "u": u, "H": H, "ext": ext, "a_new": a_new}
        return {"a": a_new, "s": s_new, "phi": phi_new, "psi": psi_new, "active": a_new > c.t_talk}

    # ------------------------------------------------------------------ #
    def top_tokens(self, k=8, threshold=0.0):
        idx = np.argsort(-self.a)[:k]
        return [(self.strings[int(i)], int(self.token_ids[int(i)]), round(float(self.a[int(i)]), 3)) for i in idx
                if self.a[int(i)] > threshold]

    def top_indices(self, k=8):
        return [int(i) for i in np.argsort(-self.a)[:k]]

    def reset_phases(self, indices, value=0.0):
        self.phi[np.asarray(indices, dtype=int)] = value

    # ---- soft readout / recall probabilities (unchanged from exp4) ----
    def speak_prob(self, a=None):
        c = self.cfg
        x = self.a if a is None else np.asarray(a, dtype=float)
        return c.gate_floor + (c.gate_ceil - c.gate_floor) * _sigmoid((x - c.speak_theta) / c.speak_w)

    def speech_prob_any(self):
        return float(self.speak_prob(np.array([self.a.max()]))[0])

    def recall_prob(self, a=None):
        c = self.cfg
        x = self.a if a is None else np.asarray(a, dtype=float)
        return c.gate_floor + (c.gate_ceil - c.gate_floor) * _sigmoid((x - c.recall_theta) / c.recall_w)

    def sample_speech(self):
        p = self.speak_prob()
        return np.flatnonzero(self.rng.random(self.n) < p)

    def neighbors(self, i, k=3):
        idx = [j for j in np.argsort(-self.C[i]) if j != i and self.C[i, j] > 0][:k]
        return idx

    def candidate_stats(self) -> dict:
        """Deterministic description of the candidate graph (for diagnostics/tests)."""
        if self.cand is None:
            return {"attention_mode": self.cfg.attention_mode, "topk": 0, "candidate_pairs": 0}
        return {
            "attention_mode": self.cfg.attention_mode,
            "topk": int(self.cand.shape[1]),
            "candidate_pairs": int(len(self.pair_i)) if self.pair_i is not None else None,
            "cand_indeg_mean": round(float(self.cand_indeg.mean()), 3),
            "cand_indeg_max": int(self.cand_indeg.max()),
            "hub_w_min": round(float(self.hub_w.min()), 4),
            "hub_w_max": round(float(self.hub_w.max()), 4),
            "swap_pairs": self.cfg.swap_pairs,
        }
