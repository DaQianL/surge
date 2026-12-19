"""Neural-field prototype for SurgeMind (exp6).

The field skeleton is the exp4 real-token fluctuation field:
  * fast layer a_i (amplitude) + phase phi_i, slow layer s_i + phase psi_i;
  * attention alpha_ij is the coupling channel; coupling_i = sum_j alpha_ij a_j;
  * only two lift sources: external message drive (ext) and meditation overlap
    (phase coincidence between internal states, always multiplied by attention alpha);
  * low-amplitude / weakly-associated pairs can swap association bonds (hazard);
  * leaky OU noise + quadratic saturation keep the field bounded.

What is neuralised (all local rules; no external predictor):
  * attention pair logit  : shared pair trunk + linear skip + per-token bias
  * meditation overlap/gain: two pair heads (overlap gate x boost gain) using the same trunk
  * meditation coherence modulation: per-token gain on the summed overlap mass (learned
    nonlinearity in local coherence; lets aligned clusters ignite without raising idle)
  * fast drive gain       : local MLP + skip (softplus gain)
  * slow L3 write/decay   : local MLP + skip (per-token decay and write term)
  * speak / recall gates  : local MLP + skip -> sigmoid soft gate (floor/ceiling)
  * swap hazard           : pair head (logit) from local state + geometry + static graph stats

Runtime / evaluation MUST be called under torch.no_grad(); there is no optimizer,
no target network and no backprop in the simulation path. Gradients are only used
by offline training scripts (distillation warm start + short-rollout behaviour loss).
"""
from __future__ import annotations

from dataclasses import dataclass, asdict, field
import math
import os
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


EXP6 = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DEFAULT_DATA = os.path.join(EXP6, "data", "real_tokens_v0.npz")

FEAT_NAMES = ["C", "S", "edge", "a_i", "a_j", "s_i", "s_j", "cosphi", "cospsi",
              "dist", "zdeg_i", "zdeg_j", "zcount_i", "zcount_j", "deg_i", "deg_j"]
ATTN_SEL = [0, 1, 2, 3, 4, 5, 6, 7, 8]
MED_OV_SEL = [7, 8, 3, 4, 5, 6, 0, 2]
MED_GAIN_SEL = [7, 3, 4, 5, 6, 0, 2]


@dataclass
class FieldConfig:
    data_npz: str = DEFAULT_DATA
    # ---- fixed dynamics skeleton (exp4 values; not tuned in exp6) ----
    dt: float = 0.1
    lam: float = 3.0
    a_rest: float = 0.05
    a_soft: float = 0.9
    mu: float = 12.0
    init_a: float = 0.34
    sigma_a: float = 0.05
    ou_rho: float = 0.9
    sigma_phi: float = 0.08
    omega0: float = 0.04
    omega_a: float = 0.20
    lambda_attn: float = 0.35
    lambda_z: float = 0.5
    s_rest: float = 0.12
    init_s: float = 0.12
    s_soft: float = 0.7
    mu_s: float = 2.0
    sigma_s: float = 0.006
    ou_s_rho: float = 0.98
    nu0: float = 0.015
    nu_a: float = 0.04
    sigma_psi: float = 0.02
    # ---- soft gate structure ----
    t_talk: float = 1.0
    gate_floor: float = 0.01
    gate_ceil: float = 0.99
    # ---- network widths ----
    hidden: int = 32
    local_hidden: int = 24
    token_bias: bool = True


class LocalMLP(nn.Module):
    """Small residual MLP for per-token local rules (output layer zero-init)."""

    def __init__(self, d_in: int, hidden: int, d_out: int = 1):
        super().__init__()
        self.fc1 = nn.Linear(d_in, hidden)
        self.fc2 = nn.Linear(hidden, hidden)
        self.fc3 = nn.Linear(hidden, d_out)
        nn.init.zeros_(self.fc3.weight)
        nn.init.zeros_(self.fc3.bias)

    def forward(self, x):
        return self.fc3(F.silu(self.fc2(F.silu(self.fc1(x)))))


class NeuralField(nn.Module):
    def __init__(self, cfg: Optional[FieldConfig] = None, device: str = "cpu"):
        super().__init__()
        self.cfg = cfg or FieldConfig()
        c = self.cfg
        self.device = torch.device(device)
        d = np.load(c.data_npz, allow_pickle=True)
        self.strings = [str(x) for x in d["strings"]]
        self.token_ids = d["token_ids"].astype(np.int64)
        self.n = len(self.strings)
        C = d["assoc"].astype(np.float32)
        S = d["embedding_similarity"].astype(np.float32)
        counts = d["counts"].astype(np.float64)
        self.C0 = torch.tensor(C, dtype=torch.float32, device=self.device)
        self.S = torch.tensor(S, dtype=torch.float32, device=self.device)
        deg = C.sum(1).astype(np.float64)
        ld = np.log(deg + 1e-9)
        lc = np.log(counts + 1e-9)
        zd = (ld - ld.mean()) / max(ld.std(), 1e-9)
        zc = (lc - lc.mean()) / max(lc.std(), 1e-9)
        self.zdeg = torch.tensor(zd, dtype=torch.float32, device=self.device)
        self.zcount = torch.tensor(zc, dtype=torch.float32, device=self.device)
        self.z = 0.5 * (self.zdeg + self.zcount)  # data-derived strength proxy
        self.register_buffer("C0_buf", self.C0, persistent=False)
        self.register_buffer("S_buf", self.S, persistent=False)
        self.register_buffer("z_buf", self.z, persistent=False)
        self.strings_to_idx = {s: i for i, s in enumerate(self.strings)}

        H = c.hidden
        self.trunk = nn.Sequential(
            nn.Linear(len(FEAT_NAMES), H), nn.SiLU(),
            nn.Linear(H, H), nn.SiLU(),
        )
        self.attn_head = nn.Linear(H, 1)
        self.med_ov_head = nn.Linear(H, 1)
        self.med_gain_head = nn.Linear(H, 1)
        self.haz_head = nn.Linear(H, 1)
        for head in (self.attn_head, self.med_ov_head, self.med_gain_head, self.haz_head):
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
        self.attn_lin = nn.Linear(len(ATTN_SEL), 1)
        self.med_ov_lin = nn.Linear(len(MED_OV_SEL), 1)
        self.med_gain_lin = nn.Linear(len(MED_GAIN_SEL), 1)
        self.haz_lin = nn.Linear(len(FEAT_NAMES), 1)
        self.qb = nn.Parameter(torch.zeros(self.n))
        self.kb = nn.Parameter(torch.zeros(self.n))

        lh = c.local_hidden
        # local features: [a, s, coupling, zdeg, zcount, coherence]
        self.drive_skip = nn.Linear(6, 1)
        self.drive_mlp = LocalMLP(6, lh)
        self.decay_skip = nn.Linear(6, 1)
        self.decay_mlp = LocalMLP(6, lh)
        self.write_skip = nn.Linear(6, 1)
        self.write_mlp = LocalMLP(6, lh)
        self.w_gain = nn.Parameter(torch.tensor(0.5))
        self.w_base = nn.Parameter(torch.tensor(0.0017))
        self.speak_skip = nn.Linear(6, 1)
        self.speak_mlp = LocalMLP(6, lh)
        self.recall_skip = nn.Linear(6, 1)
        self.recall_mlp = LocalMLP(6, lh)
        # coherence modulation of the meditation lift: mult = softplus(mlp([coh,a,s,zdeg,zcount])+bias)
        self.med_token_mlp = LocalMLP(6, lh)
        self.med_token_bias = nn.Parameter(torch.tensor(0.5413))  # softplus(0.5413) ~= 1.0
        self._init_warm_start()
        self.to(self.device)
        self.gen = None

    # ------------------------------------------------------------------ init
    @staticmethod
    def _set_lin(lin: nn.Linear, weights: dict, bias: float):
        with torch.no_grad():
            lin.weight.zero_()
            lin.bias.fill_(bias)
            for idx, val in weights.items():
                lin.weight[0, idx] = val

    def _init_warm_start(self):
        """Initialize linear skips to the exp4 hand rules; residual MLPs start at 0.

        The subsequent distillation + behaviour training updates every weight
        (skips, MLP residuals, token biases). This is only an initialization.
        """
        # attention: log gate_soft(C) + 3.0*C + 1.5*S + 1.5*u_j  ~= 6*edge-6.2 + 3C + 1.5S + 1.5a_j + .525 s_j
        self._set_lin(self.attn_lin, {0: 3.0, 1: 1.5, 2: 6.0, 4: 1.5, 6: 0.525}, -6.2)
        # meditation overlap: sigmoid((cos(phi_i-phi_j)-0.86)/0.025)
        self._set_lin(self.med_ov_lin, {0: 40.0}, -34.4)
        # meditation gain: softplus(b) = 0.5  (exp4 med_I)
        self._set_lin(self.med_gain_lin, {}, -0.4328)
        # swap log-hazard (exp4 formula, geometry/proximity part left to the learned trunk)
        self._set_lin(self.haz_lin, {2: -3.0, 3: -1.0, 4: -1.0, 5: -5.0, 6: -5.0,
                                     14: -0.8, 15: -0.8}, -5.521)
        # local rules (features: a, s, coupling, zdeg, zcount, coherence; coh weight starts 0)
        self._set_lin(self.drive_skip, {0: 0.8}, 1.9)
        self._set_lin(self.decay_skip, {}, -4.82)       # softplus(-4.82) ~= 0.008
        self._set_lin(self.write_skip, {0: 14.3}, -17.16)  # sigmoid((a-1.2)/0.07)
        self._set_lin(self.speak_skip, {0: 50.0}, -55.0)   # (a-1.10)/0.02
        self._set_lin(self.recall_skip, {0: 25.0}, -21.25)  # (a-0.85)/0.04

    # -------------------------------------------------------------- utilities
    def count_parameters(self) -> int:
        return int(sum(p.numel() for p in self.parameters() if p.requires_grad))

    def parameter_breakdown(self) -> dict:
        return {name: int(p.numel()) for name, p in self.named_parameters()}

    def new_generator(self, seed: int):
        g = torch.Generator(device=self.device.type)
        g.manual_seed(int(seed))
        return g

    def init_state(self, seeds, C_init: Optional[torch.Tensor] = None) -> dict:
        """Initialize a batch of field states with the same formulas as exp4.

        Initial a/s/phi/psi are drawn with numpy default_rng(seed) exactly as
        exp4's RealField.__init__, so hand baseline and neural field start from
        the same initial state per seed.
        """
        if isinstance(seeds, int):
            seeds = [seeds]
        c = self.cfg
        n = self.n
        B = len(seeds)
        a = np.zeros((B, n), dtype=np.float32)
        s = np.zeros((B, n), dtype=np.float32)
        phi = np.zeros((B, n), dtype=np.float32)
        psi = np.zeros((B, n), dtype=np.float32)
        for b, seed in enumerate(seeds):
            rng = np.random.default_rng(int(seed))
            ab = np.maximum(c.init_a + rng.normal(0, 0.01, n), 0.005)
            sb = np.maximum(c.init_s + rng.normal(0, 0.005, n), 0.002)
            a[b] = ab
            s[b] = sb
            phi[b] = rng.uniform(0, 2 * np.pi, n)
            psi[b] = rng.uniform(0, 2 * np.pi, n)
        dev = self.device
        state = {
            "a": torch.tensor(a, device=dev),
            "s": torch.tensor(s, device=dev),
            "phi": torch.tensor(phi, device=dev),
            "psi": torch.tensor(psi, device=dev),
            "ou": torch.zeros(B, n, device=dev),
            "ou_s": torch.zeros(B, n, device=dev),
            "C": (self.C0.unsqueeze(0).expand(B, n, n).clone() if C_init is None else C_init.clone()),
            "coupling": torch.zeros(B, n, device=dev),
            "coh": torch.zeros(B, n, device=dev),
            "swap_count": torch.zeros(B, device=dev),
            "t": 0,
        }
        return state

    def reset_phases(self, state: dict, idx):
        """Reset fast phases of given token indices to 0 (exp4 seeded protocol)."""
        idx = [int(i) for i in idx]
        state["phi"] = state["phi"].clone()
        state["phi"][:, idx] = 0.0
        return state

    def sample_noise(self, B: int, gen):
        n = self.n
        return (torch.randn(B, n, generator=gen, device=self.device),
                torch.randn(B, n, generator=gen, device=self.device),
                torch.randn(B, n, generator=gen, device=self.device),
                torch.randn(B, n, generator=gen, device=self.device))

    # ------------------------------------------------------------ pair encoder
    def _pair_feats(self, a, s, phi, psi, C):
        B, n = a.shape
        ai = a.unsqueeze(2)
        aj = a.unsqueeze(1)
        si = s.unsqueeze(2)
        sj = s.unsqueeze(1)
        edge = (C > 1e-9).float()
        S = self.S.unsqueeze(0).expand(B, n, n)
        c = self.cfg
        cos_phi = torch.cos(phi); sin_phi = torch.sin(phi)
        cos_psi = torch.cos(psi); sin_psi = torch.sin(psi)
        cosphi = cos_phi.unsqueeze(2) * cos_phi.unsqueeze(1) + sin_phi.unsqueeze(2) * sin_phi.unsqueeze(1)
        cospsi = cos_psi.unsqueeze(2) * cos_psi.unsqueeze(1) + sin_psi.unsqueeze(2) * sin_psi.unsqueeze(1)
        xz = a * cos_phi + c.lambda_z * s * cos_psi
        yz = a * sin_phi + c.lambda_z * s * sin_psi
        xi = xz.unsqueeze(2)
        yi = yz.unsqueeze(2)
        xj = xz.unsqueeze(1)
        yj = yz.unsqueeze(1)
        dist = torch.sqrt((xi - xj) ** 2 + (yi - yj) ** 2 + 1e-12)
        zdeg = self.zdeg.view(1, n, 1).expand(B, n, n)
        zdeg_j = self.zdeg.view(1, 1, n).expand(B, n, n)
        zcount = self.zcount.view(1, n, 1).expand(B, n, n)
        zcount_j = self.zcount.view(1, 1, n).expand(B, n, n)
        deg = C.sum(-1)
        deg_i = deg.unsqueeze(2).expand(B, n, n)
        deg_j = deg.unsqueeze(1).expand(B, n, n)
        feat = torch.stack([C, S, edge, ai.expand(B, n, n), aj.expand(B, n, n),
                            si.expand(B, n, n), sj.expand(B, n, n), cosphi, cospsi, dist,
                            zdeg, zdeg_j, zcount, zcount_j, deg_i, deg_j], dim=-1)
        return feat

    def _encode(self, a, s, phi, psi, C):
        feat = self._pair_feats(a, s, phi, psi, C)
        h = self.trunk(feat)
        return feat, h

    def attention_logits(self, feat, h):
        x = feat[..., ATTN_SEL]
        logits = self.attn_lin(x).squeeze(-1) + self.attn_head(h).squeeze(-1)
        if self.cfg.token_bias:
            logits = logits + self.qb.view(1, -1, 1) + self.kb.view(1, 1, -1)
        n = logits.shape[-1]
        eye = torch.eye(n, dtype=torch.bool, device=logits.device)
        logits = logits.masked_fill(eye.unsqueeze(0), float("-inf"))
        return logits

    def meditation_terms(self, feat, h):
        ov_logit = self.med_ov_lin(feat[..., MED_OV_SEL]).squeeze(-1) + self.med_ov_head(h).squeeze(-1)
        ov = torch.sigmoid(ov_logit)
        gain = F.softplus(self.med_gain_lin(feat[..., MED_GAIN_SEL]).squeeze(-1) + self.med_gain_head(h).squeeze(-1))
        return ov, gain

    def hazard_logits(self, feat, h):
        return self.haz_lin(feat).squeeze(-1) + self.haz_head(h).squeeze(-1)

    # ------------------------------------------------------------- local rules
    def _local_feat(self, a, s, coupling, coh):
        B, n = a.shape
        zdeg = self.zdeg.view(1, n).expand(B, n)
        zcount = self.zcount.view(1, n).expand(B, n)
        return torch.stack([a, s, coupling, zdeg, zcount, coh], dim=-1)

    def local_terms(self, a, s, coupling, coh):
        x = self._local_feat(a, s, coupling, coh)
        drive_pre = self.drive_skip(x).squeeze(-1) + self.drive_mlp(x).squeeze(-1)
        gain = F.softplus(drive_pre)
        decay = F.softplus(self.decay_skip(x).squeeze(-1) + self.decay_mlp(x).squeeze(-1))
        write_raw = self.write_skip(x).squeeze(-1) + self.write_mlp(x).squeeze(-1)
        write = self.w_gain * torch.sigmoid(write_raw) - self.w_base
        speak_logit = self.speak_skip(x).squeeze(-1) + self.speak_mlp(x).squeeze(-1)
        recall_logit = self.recall_skip(x).squeeze(-1) + self.recall_mlp(x).squeeze(-1)
        return gain, decay, write, speak_logit, recall_logit

    def gates(self, a, s, coupling, coh):
        _, _, _, sl, rl = self.local_terms(a, s, coupling, coh)
        c = self.cfg
        p_speak = c.gate_floor + (c.gate_ceil - c.gate_floor) * torch.sigmoid(sl)
        p_recall = c.gate_floor + (c.gate_ceil - c.gate_floor) * torch.sigmoid(rl)
        return p_speak, p_recall

    # ------------------------------------------------------------------ swaps
    def _soft_swaps(self, C, P):
        """Mean-field relaxation of stochastic bond swaps (differentiable).

        P_ij is the per-tick probability that unordered pair {i,j} attempts a
        bond swap. A swap removes a random incident edge from i (prob R_ik =
        C_ik/deg_i) and adds the partner's sampled weight at a random neighbor
        of j (mean weight Ew_j). The expected change of row i is
            A_ik = -R_ik*C_ik*(sum_j P_ij) + sum_j P_ij*R_jk*Ew_j
        and the symmetric matrix update is dC = A + A^T (total edge weight is
        conserved because every swap moves weight, never creates/destroys it).
        This is only used for offline gradient training; evaluation uses
        discrete Bernoulli bond swaps with the same hazard network.
        """
        n = C.shape[-1]
        eye = torch.eye(n, dtype=torch.bool, device=C.device)
        P = P.masked_fill(eye.unsqueeze(0), 0.0)
        deg = C.sum(-1).clamp_min(1e-6)
        R = C / deg.unsqueeze(-1)
        Ew = (R * C).sum(-1)  # [B,n]
        psum = P.sum(-1)      # [B,n]
        A = -R * C * psum.unsqueeze(-1) + torch.matmul(P, (R * Ew.unsqueeze(1)))
        dC = A + A.transpose(-1, -2)
        C_new = (C + dC).clamp(0.0, 1.0)
        C_new = C_new.masked_fill(eye.unsqueeze(0), 0.0)
        return C_new

    def _hard_swaps(self, C, P, gen):
        """Discrete Bernoulli bond swaps (exp4 operationalisation), batched.

        Runtime/eval only (no gradient). For each sampled event (i,j) we pick a
        random current neighbour of i and of j and exchange the two bond weights;
        events that would duplicate an existing edge or self-loop are skipped
        (up to 8 tries), exactly as in exp4.
        """
        B, n, _ = C.shape
        triu = torch.triu(torch.ones(n, n, dtype=torch.bool, device=C.device), diagonal=1)
        draws = (torch.rand(P.shape, generator=gen, device=C.device) < P) & triu.unsqueeze(0)
        events = torch.nonzero(draws, as_tuple=False)  # [E,3] (b,i,j)
        C = C.clone()
        swap_count = torch.zeros(B, device=C.device)
        if events.numel() == 0:
            return C, swap_count
        for e in events.tolist():
            b, i, j = int(e[0]), int(e[1]), int(e[2])
            for _ in range(8):
                ni = torch.nonzero(C[b, i] > 0, as_tuple=False).flatten()
                nj = torch.nonzero(C[b, j] > 0, as_tuple=False).flatten()
                if ni.numel() == 0 or nj.numel() == 0:
                    break
                p_sel = int(ni[int(torch.randint(ni.numel(), (1,), generator=gen, device=C.device))])
                q_sel = int(nj[int(torch.randint(nj.numel(), (1,), generator=gen, device=C.device))])
                if p_sel == q_sel or p_sel == j or q_sel == i:
                    continue
                if C[b, i, q_sel] > 0 or C[b, j, p_sel] > 0:
                    continue
                w1 = C[b, i, p_sel].clone()
                w2 = C[b, j, q_sel].clone()
                C[b, i, p_sel] = 0.0
                C[b, p_sel, i] = 0.0
                C[b, j, q_sel] = 0.0
                C[b, q_sel, j] = 0.0
                C[b, i, q_sel] = w2
                C[b, q_sel, i] = w2
                C[b, j, p_sel] = w1
                C[b, p_sel, j] = w1
                swap_count[b] += 1.0
                break
        return C, swap_count

    # ------------------------------------------------------------------- step
    def _step_core(self, a, s, phi, psi, ou, ou_s, C, ext, ea, es, ephi, epsi,
                   meditation: bool, swap_mode: str, swap_gen=None):
        c = self.cfg
        feat, h = self._encode(a, s, phi, psi, C)
        logits = self.attention_logits(feat, h)
        alpha = torch.softmax(logits, dim=-1)
        ov, mgain = self.meditation_terms(feat, h)
        coh = (alpha * ov).sum(dim=-1)  # attention-weighted phase-overlap mass per token
        med_raw = (alpha * ov * mgain).sum(dim=-1)
        # coherence of my aligned neighbourhood: seeded clusters are mutually
        # coherent; accidental idle pairs tend to have a low-coherence partner.
        coh_nb = (alpha * ov * coh.unsqueeze(1)).sum(dim=-1) / (coh + 1e-4)
        zdeg_b = self.zdeg.view(1, -1).expand_as(a)
        zcount_b = self.zcount.view(1, -1).expand_as(a)
        tok_in = torch.stack([coh, coh_nb, a, s, zdeg_b, zcount_b], dim=-1)
        med_mult = F.softplus(self.med_token_mlp(tok_in).squeeze(-1) + self.med_token_bias)
        med = med_raw * med_mult if meditation else torch.zeros_like(a)

        coupling_fast = (alpha * a.unsqueeze(1)).sum(dim=-1)
        gain, decay, write, _, _ = self.local_terms(a, s, coupling_fast, coh)
        drive = coupling_fast * gain
        da = -c.lam * (a - c.a_rest) + drive + med + ext - c.mu * F.relu(a - c.a_soft) ** 2
        a_new = (a + c.dt * da + math.sqrt(c.dt) * c.sigma_a * ea).clamp_min(0.0)
        ds = -decay * (s - c.s_rest) + write - c.mu_s * F.relu(s - c.s_soft) ** 2
        s_new = (s + c.dt * ds + math.sqrt(c.dt) * c.sigma_s * es).clamp_min(0.0)
        psi_new = psi + c.dt * (c.nu0 + c.nu_a * s_new) + math.sqrt(c.dt) * c.sigma_psi * epsi
        phi_new = phi + c.dt * (c.omega0 + c.omega_a * a_new) + math.sqrt(c.dt) * c.sigma_phi * ephi

        P = torch.sigmoid(self.hazard_logits(feat, h))
        swap_count = torch.zeros_like(a[:, 0])
        if swap_mode == "soft":
            C_new = self._soft_swaps(C, P)
        elif swap_mode == "hard":
            C_new, swap_count = self._hard_swaps(C, P, swap_gen)
        else:
            C_new = C

        # soft gates on the new field state (no hard a>T switch)
        coupling_gate = (alpha * a_new.unsqueeze(1)).sum(dim=-1)
        _, _, _, sl, rl = self.local_terms(a_new, s_new, coupling_gate, coh)
        p_speak = c.gate_floor + (c.gate_ceil - c.gate_floor) * torch.sigmoid(sl)
        p_recall = c.gate_floor + (c.gate_ceil - c.gate_floor) * torch.sigmoid(rl)
        return a_new, s_new, phi_new, psi_new, C_new, coupling_gate, coh, p_speak, p_recall, swap_count

    def step(self, state: dict, ext: Optional[torch.Tensor] = None, meditation: bool = True,
             noise=None, swap_mode: Optional[str] = None, gen=None):
        """Advance one tick. Pure differentiable tensor ops; no optimizer here.

        noise = (eps_a, eps_s, eps_phi, eps_psi) each [B,n]; if omitted, sampled
        from an explicit generator (never an implicit online update).
        """
        c = self.cfg
        a, s, phi, psi, ou, ou_s, C = state["a"], state["s"], state["phi"], state["psi"], state["ou"], state["ou_s"], state["C"]
        B, n = a.shape
        if noise is None:
            if gen is None:
                gen = self.gen
            if gen is None:
                gen = self.new_generator(int(torch.randint(0, 2 ** 31 - 1, (1,)).item()))
            noise = self.sample_noise(B, gen)
        ea, es, ephi, epsi = noise
        if ext is None:
            ext = torch.zeros_like(a)
        if swap_mode is None:
            swap_mode = "hard"
        ea = ea.to(phi.device); es = es.to(phi.device); ephi = ephi.to(phi.device); epsi = epsi.to(phi.device)
        out = self._step_core(a, s, phi, psi, ou, ou_s, C, ext, ea, es, ephi, epsi,
                              meditation, swap_mode, gen)
        (a_new, s_new, phi_new, psi_new, C_new, coupling_gate, coh,
         p_speak, p_recall, swap_count) = out
        new_state = {
            "a": a_new, "s": s_new, "phi": phi_new, "psi": psi_new,
            "ou": c.ou_rho * ou + math.sqrt(1 - c.ou_rho ** 2) * ea,
            "ou_s": c.ou_s_rho * ou_s + math.sqrt(1 - c.ou_s_rho ** 2) * es,
            "C": C_new, "coupling": coupling_gate,
            "coh": coh,
            "swap_count": state["swap_count"] + swap_count,
            "t": state["t"] + 1,
        }
        return new_state, {"p_speak": p_speak, "p_recall": p_recall, "swap_count": swap_count}

    # ------------------------------------------------------- convenience stats
    def top_tokens(self, state: dict, b: int = 0, k: int = 8, threshold: float = 0.0):
        a = state["a"][b].detach().cpu().numpy()
        idx = np.argsort(-a)[:k]
        return [(self.strings[int(i)], int(self.token_ids[int(i)]), round(float(a[int(i)]), 3))
                for i in idx if a[int(i)] > threshold]

    def neighbours(self, i: int, k: int = 3):
        C = self.C0.detach().cpu().numpy()
        idx = [j for j in np.argsort(-C[i]) if j != i and C[i, j] > 0][:k]
        return idx

    def speak_field(self, p_speak: torch.Tensor):
        return p_speak.max(dim=-1).values

    def config_dict(self) -> dict:
        return asdict(self.cfg)


def load_checkpoint(path: str, device: str = "cpu") -> NeuralField:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    cfg = FieldConfig(**ckpt["field_config"])
    model = NeuralField(cfg, device=device)
    model.load_state_dict(ckpt["model"], strict=True)
    return model
