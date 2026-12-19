"""P2 fast recall head: 2-3M MLP mapping per-node field features (a/s/match/assoc/attn/recency/age/
role/count/med_gain/first_pos) + frozen Qwen token embedding -> calibrated raw p, effective gate,
and K-slot soft recall-bundle weights.  No Qwen forward/backprop; Qwen embedding table is frozen input.
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

FEAT_NAMES = ["a", "s", "match", "assoc", "attn", "recency", "age", "role", "count_log", "med_gain", "first_pos", "match_logit"]
FEAT_NAMES_REL = FEAT_NAMES + ["a_z", "s_z", "match_z", "assoc_z", "attn_z", "recency_z", "med_z"]
FEAT_NAMES_P3D = ["a_z", "a_rank", "s_z", "assoc_z", "assoc_rank", "match_z", "match_rank", "attn_z", "attn_rank",
                  "recency_z", "recency_rank", "med_z", "med_rank", "age", "role", "count_log", "first_pos",
                  "is_digit", "digit_count_log", "a_z_x_assoc_z", "a_z_x_attn_z", "assoc_z_x_attn_z"]
FEAT_NAMES_P3D_FULL = FEAT_NAMES + ["is_digit", "digit_count_log"] + FEAT_NAMES_P3D


def augment_rel(X):
    """Append per-item z-scored a/s/med_gain (P3b) so heads can generalize across history lengths."""
    X = np.asarray(X, dtype=np.float32)
    out = []
    for col in (0, 1, 2, 3, 4, 5, 9):
        v = X[:, col]
        out.append(((v - v.mean()) / (v.std() + 1e-6))[:, None])
    return np.concatenate([X] + out, axis=1).astype(np.float32)


def _z(v):
    v = np.asarray(v, dtype=np.float32)
    return (v - v.mean()) / (v.std() + 1e-6)


def _rank01(v):
    v = np.asarray(v, dtype=np.float32)
    n = len(v)
    if n <= 1:
        return np.zeros(n, dtype=np.float32)
    return (np.argsort(np.argsort(v, kind="stable"), kind="stable") / (n - 1)).astype(np.float32)


def augment_p3d(X):
    """P3d cue-conditioned/relative features from 14-col raw X (a,s,match,assoc,attn,recency,age,role,
    count,med_gain,first_pos,match_logit,is_digit,digit_count_log). Drops raw global a/s/recency/med,
    keeps within-item z/rank + interactions + static token/history metadata (22 cols)."""
    X = np.asarray(X, dtype=np.float32)
    a, s, match, assoc, attn, rec = X[:, 0], X[:, 1], X[:, 2], X[:, 3], X[:, 4], X[:, 5]
    age, role, cnt, med, fp, isd, digc = X[:, 6], X[:, 7], X[:, 8], X[:, 9], X[:, 10], X[:, 12], X[:, 13]
    za, zassoc, zattn = _z(a), _z(assoc), _z(attn)
    cols = [za, _rank01(a), _z(s), zassoc, _rank01(assoc), _z(match), _rank01(match), zattn, _rank01(attn),
            _z(rec), _rank01(rec), _z(med), _rank01(med), age, role, cnt, fp, isd, digc,
            za * zassoc, za * zattn, zassoc * zattn]
    return np.stack(cols, axis=-1).astype(np.float32)


def augment_p3d_full(X):
    """Raw 14 cols (a/s/match/assoc/attn/recency/age/role/count/med/first_pos/match_logit/is_digit/digit_count)
    + P3d cue-conditioned/relative block (22) = 36 cols."""
    X = np.asarray(X, dtype=np.float32)
    return np.concatenate([X, augment_p3d(X)], axis=1).astype(np.float32)


@dataclass
class P2HeadConfig:
    feat_dim: int = 12
    emb_dim: int = 2048
    emb_hidden: int = 512
    emb_out: int = 256
    hidden1: int = 1024
    hidden2: int = 512
    hidden3: int = 256
    n_slots: int = 8
    dropout: float = 0.1
    gate_gain: float = 3.0
    bundle_tau: float = 0.5
    # F1 cue-conditioned low-rank bilinear interaction (0 = legacy cue-agnostic head)
    cue_rank: int = 0
    # P4f slow conditioning: FiLM on node features + slow gate bias (0 = plain F1d)
    slow_dim: int = 0

    def as_dict(self):
        return asdict(self)


def sigmoid(x):
    return torch.sigmoid(x)


class P2RecallHead(nn.Module):
    def __init__(self, cfg: P2HeadConfig, emb_ids, emb_table):
        super().__init__()
        self.cfg = cfg
        self.register_buffer("tok_ids", torch.tensor(emb_ids, dtype=torch.long), persistent=False)
        self.register_buffer("tok_emb", torch.from_numpy(emb_table).float(), persistent=False)
        self.emb1 = nn.Linear(cfg.emb_dim, cfg.emb_hidden)
        self.emb2 = nn.Linear(cfg.emb_hidden, cfg.emb_out)
        in_dim = cfg.feat_dim + cfg.emb_out + (2 if cfg.cue_rank > 0 else 0)
        self.in_dim = in_dim
        self.fc1 = nn.Linear(in_dim, cfg.hidden1)
        self.fc2 = nn.Linear(cfg.hidden1, cfg.hidden2)
        self.fc3 = nn.Linear(cfg.hidden2, cfg.hidden3)
        self.out = nn.Linear(cfg.hidden3, 1)
        self.slot_w = nn.Parameter(torch.randn(cfg.n_slots, in_dim) * 0.02)
        self.slot_b = nn.Parameter(torch.zeros(cfg.n_slots))
        self.lambda_p = nn.Parameter(torch.tensor(1.0))
        if cfg.cue_rank > 0:
            r = cfg.cue_rank
            self.wq_e = nn.Linear(cfg.emb_dim, r, bias=False)
            self.wk_e = nn.Linear(cfg.emb_dim, r, bias=False)
            self.wq_x = nn.Linear(cfg.emb_dim, r, bias=False)
            self.wk_x = nn.Linear(cfg.feat_dim, r, bias=False)
            self.bilin_scale = nn.Parameter(torch.tensor(1.0))
            self.lambda_e = nn.Parameter(torch.tensor(1.0))
            self.lambda_x = nn.Parameter(torch.tensor(1.0))
        if cfg.slow_dim > 0:
            self.slow_film = nn.Linear(cfg.slow_dim, 2 * cfg.feat_dim)
            self.slow_gate = nn.Sequential(nn.Linear(cfg.slow_dim, 64), nn.GELU(), nn.Linear(64, 1))
            nn.init.zeros_(self.slow_film.weight); nn.init.zeros_(self.slow_film.bias)
            nn.init.zeros_(self.slow_gate[-1].weight); nn.init.zeros_(self.slow_gate[-1].bias)

    def embed(self, tok):
        tok = tok.clamp(min=0)
        pos = torch.searchsorted(self.tok_ids, tok).clamp(max=self.tok_ids.numel() - 1)
        found = self.tok_ids[pos] == tok
        return self.tok_emb[pos] * found.unsqueeze(-1).float()

    def forward(self, x, tok, mask, cue=None, cue_mask=None, gain=None, tau=None, return_bundle=False, slow=None):
        """x [B,M,F] normalized; tok [B,M]; mask [B,M] bool. Returns dict."""
        c = self.cfg
        B, M = x.shape[0], x.shape[1]
        sg = None
        if c.slow_dim > 0:
            if slow is None:
                slow = torch.zeros((B, c.slow_dim), dtype=x.dtype, device=x.device)
            Fd = c.feat_dim
            gb = self.slow_film(slow)
            x = x * (1.0 + gb[:, :Fd].unsqueeze(1)) + gb[:, Fd:].unsqueeze(1)
            sg = self.slow_gate(slow)                       # [B,1]
        E = self.embed(tok)                                 # [B,M,2048]
        e = F.gelu(self.emb1(E))
        e = F.gelu(self.emb2(e))
        s_e = None; s_x = None
        if c.cue_rank > 0:
            if cue is None:
                cue = torch.zeros((B, 1), dtype=torch.long, device=x.device)
                cue_mask = torch.zeros((B, 1), dtype=torch.bool, device=x.device)
            ce = self.embed(cue)                            # [B,L,2048]
            cm = cue_mask.float().unsqueeze(-1)
            q = (ce * cm).sum(1) / cm.sum(1).clamp(min=1.0)   # [B,2048]
            r = c.cue_rank
            s_e = (self.wq_e(q)[:, None, :] * self.wk_e(E)).sum(-1) / math.sqrt(r)       # [B,M]
            s_x = (self.wq_x(q)[:, None, :] * self.wk_x(x)).sum(-1) / math.sqrt(r)       # [B,M]
            z = torch.cat([x, e, s_e.unsqueeze(-1), s_x.unsqueeze(-1)], dim=-1)
        else:
            z = torch.cat([x, e], dim=-1)                   # [B,M,in_dim]
        h = F.gelu(self.fc1(z))
        h = F.dropout(h, p=c.dropout, training=self.training)
        h = F.gelu(self.fc2(h))
        h = F.gelu(self.fc3(h))
        logit = self.out(h).squeeze(-1)                     # [B,M]
        if s_e is not None:
            logit = logit + self.bilin_scale * (s_e + s_x)
        if sg is not None:
            logit = logit + sg
        logit = logit.masked_fill(~mask, -30.0)
        raw_p = torch.sigmoid(logit) * mask.float()
        g = float(c.gate_gain if gain is None else gain)
        eff = torch.sigmoid(g * logit) * mask.float()
        slot_logits = torch.einsum("bmi,ki->bkm", z, self.slot_w) + self.slot_b[None, :, None]
        slot_logits = slot_logits + self.lambda_p * logit[:, None, :]
        if s_e is not None:
            slot_logits = slot_logits + self.lambda_e * s_e[:, None, :] + self.lambda_x * s_x[:, None, :]
        slot_logits = slot_logits.masked_fill(~mask[:, None, :], -1e9)
        alpha_b = torch.softmax(slot_logits, dim=-1) * mask[:, None, :].float()
        alpha_b = alpha_b / alpha_b.sum(dim=-1, keepdim=True).clamp(min=1e-9)
        bm = alpha_b.mean(dim=1)                            # [B,M] per-node bundle weight (mean over K slots)
        out = {"logit": logit, "raw_p": raw_p, "effective_gate": eff, "bm": bm, "alpha_b": alpha_b, "mask": mask}
        if return_bundle:
            out["bundle"] = torch.einsum("bkm,bmh->bkh", alpha_b, E)   # [B,K,2048]
            out["E"] = E
        return out


def collate_p2(records, feat_mean, feat_std, key="own"):
    """records: list of {'own': {...}, 'shuf': {...}}."""
    B = len(records)
    sub = [r[key] for r in records]
    M = max(1, max(len(r["tok"]) for r in sub))
    tok = torch.zeros(B, M, dtype=torch.long)
    mask = torch.zeros(B, M, dtype=torch.bool)
    F = len(feat_mean)
    X = torch.zeros(B, M, F, dtype=torch.float32)
    pos = torch.zeros(B, M); fact = torch.zeros(B, M); rel = torch.zeros(B, M); old = torch.zeros(B, M)
    def _clen(r):
        cv = r.get("cue", None)
        return min(32, len(cv)) if cv is not None else 0
    cue_lens = [_clen(r) for r in sub]
    L = max(1, max(cue_lens)) if cue_lens else 1
    cue = torch.zeros(B, L, dtype=torch.long)
    cue_mask = torch.zeros(B, L, dtype=torch.bool)
    mean = torch.tensor(feat_mean, dtype=torch.float32); std = torch.tensor(feat_std, dtype=torch.float32).clamp(min=1e-6)
    for b, r in enumerate(sub):
        m = len(r["tok"])
        tok[b, :m] = torch.tensor(r["tok"], dtype=torch.long)
        mask[b, :m] = True
        xx = torch.tensor(r["X"], dtype=torch.float32)
        X[b, :m] = ((xx - mean) / std).clamp(-10.0, 10.0)
        pos[b, :m] = torch.tensor(r["pos"], dtype=torch.float32)
        fact[b, :m] = torch.tensor(r["fact"], dtype=torch.float32)
        rel[b, :m] = torch.tensor(r["rel"], dtype=torch.float32)
        old[b, :m] = torch.tensor(r["old"], dtype=torch.float32)
        cv = r.get("cue", None)
        if cv is not None and len(cv) > 0:
            cv = [int(t) for t in list(cv)[:L]]
            cue[b, :len(cv)] = torch.tensor(cv, dtype=torch.long)
            cue_mask[b, :len(cv)] = True
    out = {"tok": tok, "mask": mask, "X": X, "pos": pos, "fact": fact, "rel": rel, "old": old, "cue": cue, "cue_mask": cue_mask}
    sds = [len(r.get("slow", [])) for r in sub if r.get("slow", None) is not None]
    if sds and max(sds) > 0:
        S = max(sds); slow = torch.zeros(B, S, dtype=torch.float32)
        for b, r in enumerate(sub):
            sv = r.get("slow", None)
            if sv is not None and len(sv) > 0:
                slow[b, :len(sv)] = torch.tensor(sv, dtype=torch.float32)
        out["slow"] = slow
    return out


def bce_from_p(p, y, eps=1e-6):
    p = p.clamp(eps, 1.0 - eps)
    return -(y * torch.log(p) + (1.0 - y) * torch.log(1.0 - p))
