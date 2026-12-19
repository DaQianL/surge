"""Fast context string: online memory bank + multi-timescale continuous readout.

PROVENANCE / DESIGN
  * MSContextConfig + MSContextModel are vendored from
    experiments/exp13_context_string/src/ms_context.py (same state_dict keys, so
    exp13 `msctx_d.pt` and exp15 `msctx_natural_best.pt` load strictly).
  * State is a bounded memory of **frozen Qwen token embeddings** of prior user /
    assistant turns plus ages (turns since) and role flags.  No raw history text is
    stored in the state or sent to Qwen; the raw archive is external (history.jsonl).
  * Readout: 6 learnable continuous tau heads + EMA summary delta + attention soft
    readout -> 6 x hidden soft-prefix slots.  The current user message is the query
    (mean-pooled token embeddings); as in exp13/exp15 training, the current user
    message is NOT in the memory for that readout -- it is written into memory
    together with the assistant reply at the end of the turn (then ages bump by 1).
  * If no checkpoint is given, a deterministic, zero-parameter placeholder readout is
    used and marked `trained=False` (it produces tiny untrained prefixes; never claim
    those are meaningful).
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, fields
import hashlib
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


# --------------------------------------------------------------------------- MS-Ctx
@dataclass
class MSContextConfig:
    hidden_size: int = 2048
    d_attn: int = 32
    n_scales: int = 6
    tau_init: tuple = (0.5, 1.0, 2.0, 4.0, 8.0, 16.0)
    summary_dim: int = 32
    use_summary: bool = True
    use_attn: bool = True
    max_mem_tokens: int = 192

    def as_dict(self):
        return asdict(self)


class MSContextModel(nn.Module):
    """Vendored exp13 MS-Ctx (multi-timescale black-box context readout)."""

    def __init__(self, cfg: MSContextConfig):
        super().__init__()
        self.cfg = cfg
        S = int(cfg.n_scales)
        H = int(cfg.hidden_size)
        d = int(cfg.d_attn)
        assert len(cfg.tau_init) == S, "tau_init length must equal n_scales"
        self.n_scales = S
        self.hidden_size = H
        self.use_summary = bool(cfg.use_summary)
        self.use_attn = bool(cfg.use_attn)
        self.W_k = nn.Linear(H, d, bias=False)
        self.W_q = nn.ModuleList([nn.Linear(H, d, bias=False) for _ in range(S)])
        self.log_tau = nn.Parameter(torch.log(torch.tensor(cfg.tau_init, dtype=torch.float32)))
        self.role_bias = nn.Parameter(torch.zeros(S, 2))
        self.logit_scale = nn.Parameter(torch.full((S,), math.log(4.0)))
        if self.use_summary:
            ds = int(cfg.summary_dim)
            self.W_in = nn.Linear(H, ds, bias=False)
            self.W_qs = nn.Linear(H, ds, bias=False)
            self.W_cat = nn.Linear(ds * 2, ds)
            self.W_out = nn.Linear(ds, H)
            nn.init.zeros_(self.W_out.weight)
            nn.init.zeros_(self.W_out.bias)

    def param_count(self):
        return int(sum(p.numel() for p in self.parameters()))

    def tau(self):
        return torch.exp(self.log_tau).clamp(0.1, 64.0)

    def forward(self, mem_emb, mem_age, mem_is_user, mem_mask, q_emb, return_attn=False):
        B, M, H = mem_emb.shape
        S = self.n_scales
        tau = self.tau()
        mem_emb = mem_emb.float()
        q_emb = q_emb.float()
        mem_mask = mem_mask.bool()
        age = mem_age.float().clamp(min=0.0)
        role_term = (self.role_bias[:, 0][None, :, None] * mem_is_user[:, None, :]
                     + self.role_bias[:, 1][None, :, None] * (1.0 - mem_is_user[:, None, :]))
        rec = -age[:, None, :] / tau[None, :, None]
        attns = []
        if self.use_attn:
            keys = F.normalize(self.W_k(mem_emb), dim=-1)
            ps = []
            for s in range(S):
                qs = F.normalize(self.W_q[s](q_emb), dim=-1)
                logits = (qs[:, None, :] * keys).sum(-1) * torch.exp(self.logit_scale[s])
                logits = logits[:, None, :] + rec[:, s:s + 1, :] + role_term[:, s:s + 1, :]
                logits = logits.squeeze(1).masked_fill(~mem_mask, -1e9)
                alpha = torch.softmax(logits, dim=-1)
                alpha = alpha * mem_mask.float()
                alpha = alpha / alpha.sum(dim=-1, keepdim=True).clamp(min=1e-9)
                ps.append((alpha[:, :, None] * mem_emb).sum(dim=1))
                attns.append(alpha)
            attn_prefix = torch.stack(ps, dim=1)
        else:
            attn_prefix = torch.zeros(B, S, H, device=mem_emb.device, dtype=torch.float32)
            attns = [torch.full((B, M), 1.0 / max(1, M), device=mem_emb.device) for _ in range(S)]
        if self.use_summary:
            w = torch.exp(-age[:, None, :] / tau[None, :, None]) * mem_mask[:, None, :].float()
            w = w / w.sum(dim=-1, keepdim=True).clamp(min=1e-9)
            summary = torch.einsum("bsm,bmh->bsh", w, mem_emb)
            hs = self.W_in(summary)
            qs2 = self.W_qs(q_emb)[:, None, :].expand(-1, S, -1)
            z = F.gelu(self.W_cat(torch.cat([hs, qs2], dim=-1)))
            delta = self.W_out(z)
            prefix = attn_prefix + delta
        else:
            prefix = attn_prefix
        if return_attn:
            return prefix, torch.stack(attns, dim=1)
        return prefix


# --------------------------------------------------------------------------- fast state
@dataclass
class FastContextState:
    """Bounded memory of frozen token embeddings (no raw text)."""

    mem_emb: np.ndarray       # [M, H] float32
    mem_age: np.ndarray       # [M] float32  turns since the owning turn completed
    mem_is_user: np.ndarray   # [M] float32
    turns_completed: int = 0

    @classmethod
    def empty(cls, hidden_size: int) -> "FastContextState":
        return cls(
            mem_emb=np.zeros((0, hidden_size), dtype=np.float32),
            mem_age=np.zeros((0,), dtype=np.float32),
            mem_is_user=np.zeros((0,), dtype=np.float32),
            turns_completed=0,
        )

    def copy(self) -> "FastContextState":
        return FastContextState(self.mem_emb.copy(), self.mem_age.copy(),
                                self.mem_is_user.copy(), int(self.turns_completed))

    def summary(self) -> dict:
        M = int(self.mem_emb.shape[0])
        if M == 0:
            return {"memory_tokens": 0, "turns_completed": int(self.turns_completed),
                    "age_mean": 0.0, "age_max": 0.0, "user_token_frac": 0.0,
                    "emb_norm_mean": 0.0, "emb_rms": 0.0}
        norms = np.linalg.norm(self.mem_emb, axis=1)
        return {
            "memory_tokens": M,
            "turns_completed": int(self.turns_completed),
            "age_mean": round(float(self.mem_age.mean()), 4),
            "age_max": round(float(self.mem_age.max()), 4),
            "user_token_frac": round(float(self.mem_is_user.mean()), 4),
            "emb_norm_mean": round(float(norms.mean()), 4),
            "emb_rms": round(float(np.sqrt(np.mean(self.mem_emb.astype(np.float64) ** 2))), 5),
        }

    def commit_turn(self, user_emb: torch.Tensor, assistant_emb: torch.Tensor,
                    max_mem_tokens: int) -> dict:
        """Write user+assistant token embeddings into memory as a new completed turn."""
        u = user_emb.detach().float().cpu().numpy().astype(np.float32)
        a = assistant_emb.detach().float().cpu().numpy().astype(np.float32)
        if u.ndim != 2 or a.ndim != 2:
            raise ValueError("commit_turn expects 2-D embeddings [tokens, hidden]")
        old_age = np.minimum(self.mem_age + 1.0, 999.0).astype(np.float32)
        new_age = np.zeros((u.shape[0] + a.shape[0],), dtype=np.float32)
        new_user = np.concatenate([np.ones((u.shape[0],), dtype=np.float32),
                                   np.zeros((a.shape[0],), dtype=np.float32)])
        emb = np.concatenate([self.mem_emb, u, a], axis=0)
        age = np.concatenate([old_age, new_age], axis=0)
        is_user = np.concatenate([self.mem_is_user, new_user], axis=0)
        if max_mem_tokens is not None and emb.shape[0] > int(max_mem_tokens):
            emb = emb[-int(max_mem_tokens):]
            age = age[-int(max_mem_tokens):]
            is_user = is_user[-int(max_mem_tokens):]
        self.mem_emb, self.mem_age, self.mem_is_user = emb, age, is_user
        self.turns_completed += 1
        return {"memory_tokens": int(emb.shape[0]), "user_tokens_added": int(u.shape[0]),
                "assistant_tokens_added": int(a.shape[0]), "turns_completed": int(self.turns_completed)}

    def reset(self) -> None:
        H = int(self.mem_emb.shape[1]) if self.mem_emb.ndim == 2 else 2048
        self.mem_emb = np.zeros((0, H), dtype=np.float32)
        self.mem_age = np.zeros((0,), dtype=np.float32)
        self.mem_is_user = np.zeros((0,), dtype=np.float32)
        self.turns_completed = 0


# --------------------------------------------------------------------------- fast module
class FastContextModule:
    """Loads an exp13/exp15 MS-Ctx checkpoint or a deterministic untrained placeholder."""

    kind = "fast"

    def __init__(self, hidden_size: int = 2048, checkpoint: str | None = None,
                 max_mem_tokens: int | None = None, placeholder_n_scales: int = 6,
                 placeholder_seed: int = 20261218):
        self.hidden_size = int(hidden_size)
        self.checkpoint = str(checkpoint) if checkpoint else None
        self.ckpt_sha256 = None
        self.ckpt_meta: dict = {}
        self.trained = False
        self.kind_detail = "placeholder_untrained"
        self.notes: list[str] = []
        self.forward_calls = 0
        self.model: MSContextModel | None = None
        self.n_scales = int(placeholder_n_scales)
        self._max_mem_override = int(max_mem_tokens) if max_mem_tokens else None
        self.max_mem_tokens = int(max_mem_tokens) if max_mem_tokens else 192
        self._placeholder_tau = torch.tensor([1.0, 2.0, 4.0, 8.0, 16.0, 32.0][:self.n_scales], dtype=torch.float32)
        self._placeholder_gain = 0.02
        if self.checkpoint:
            self._load(self.checkpoint)
        else:
            self.notes.append("no fast checkpoint: deterministic zero-parameter placeholder readout (UNTRAINED)")

    def _load(self, path: str) -> None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"fast readout checkpoint not found: {p}")
        ck = torch.load(str(p), map_location="cpu", weights_only=False)
        if not isinstance(ck, dict) or "state_dict" not in ck or "config" not in ck:
            raise ValueError(f"fast checkpoint must be a dict with 'config' and 'state_dict': {p}")
        raw_cfg = dict(ck.get("config") or {})
        known = {f.name for f in fields(MSContextConfig)}
        filt = {k: v for k, v in raw_cfg.items() if k in known}
        ignored = sorted(set(raw_cfg) - known)
        if "tau_init" in filt:
            filt["tau_init"] = tuple(filt["tau_init"])
        cfg = MSContextConfig(**filt)
        model = MSContextModel(cfg)
        model.load_state_dict(ck["state_dict"], strict=True)
        model.eval()
        for prm in model.parameters():
            prm.requires_grad_(False)
        self.model = model
        self.ckpt_sha256 = sha256_file(p)
        self.n_scales = int(model.n_scales)
        self.max_mem_tokens = int(self._max_mem_override if self._max_mem_override else cfg.max_mem_tokens)
        self.trained = bool(ck.get("trained", True)) and not bool(ck.get("untrained", False))
        self.kind_detail = "msctx_checkpoint"
        self.ckpt_meta = {
            "path": str(p.resolve()), "sha256": self.ckpt_sha256,
            "config": cfg.as_dict(), "ignored_config_keys": ignored,
            "step": ck.get("step"), "val_nll": ck.get("val_nll"),
            "trained_params": ck.get("trained_params"), "note": ck.get("note", ""),
            "trained": self.trained,
            "tau_learned": [round(float(x), 4) for x in model.tau().detach().cpu().tolist()],
        }
        if ignored:
            self.notes.append(f"ignored unknown config keys from checkpoint: {ignored}")
        if not self.trained:
            self.notes.append("checkpoint is marked untrained/placeholder")

    def param_count(self) -> int:
        if self.model is not None:
            return int(self.model.param_count())
        return 0

    def freeze(self) -> None:
        if self.model is not None:
            for prm in self.model.parameters():
                prm.requires_grad_(False)

    @property
    def tau(self) -> list[float]:
        if self.model is not None:
            return [round(float(x), 4) for x in self.model.tau().detach().cpu().tolist()]
        return [float(x) for x in self._placeholder_tau.tolist()]

    def info(self) -> dict:
        return {
            "module": "FastContext",
            "kind": self.kind_detail,
            "trained": bool(self.trained),
            "param_count": self.param_count(),
            "n_scales": int(self.n_scales),
            "max_mem_tokens": int(self.max_mem_tokens),
            "checkpoint": self.ckpt_meta or None,
            "tau": self.tau,
            "notes": list(self.notes),
            "state_representation": "bounded frozen token-embedding memory + age/role; no raw text",
        }

    def fingerprint(self) -> str:
        payload = {
            "kind": self.kind_detail, "hidden_size": self.hidden_size,
            "n_scales": self.n_scales, "max_mem_tokens": self.max_mem_tokens,
            "ckpt_sha256": self.ckpt_sha256, "tau": self.tau,
        }
        return hashlib.sha256(json_dumps(payload).encode("utf-8")).hexdigest()

    def _placeholder_readout(self, state: FastContextState, q_emb: torch.Tensor) -> torch.Tensor:
        M = int(state.mem_emb.shape[0])
        S = self.n_scales
        H = self.hidden_size
        if M == 0:
            return torch.zeros((S, H), dtype=torch.float32)
        mem = torch.from_numpy(state.mem_emb).float()
        age = torch.from_numpy(state.mem_age).float()
        out = []
        for s in range(S):
            tau = self._placeholder_tau[s].clamp(min=0.1)
            w = torch.exp(-age / tau)
            w = w / w.sum().clamp(min=1e-9)
            summary = (w[:, None] * mem).sum(dim=0)
            out.append(self._placeholder_gain * (summary + 0.5 * q_emb.float()))
        return torch.stack(out, dim=0)

    def readout(self, state: FastContextState, q_emb: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Return (prefix [S,H] float32, stats dict). Forward only, no grad."""
        if torch.is_grad_enabled():
            raise RuntimeError("FastContextModule.readout must run with grad disabled")
        t0 = time.perf_counter()
        q = q_emb.detach().float().cpu().reshape(-1)
        if q.numel() != self.hidden_size:
            raise ValueError(f"q_emb dim {q.numel()} != hidden_size {self.hidden_size}")
        M = int(state.mem_emb.shape[0])
        stats: dict = {"memory_tokens": M, "n_scales": self.n_scales, "trained": bool(self.trained),
                       "kind": self.kind_detail}
        with torch.no_grad():
            if self.model is not None and M > 0:
                mem = torch.from_numpy(state.mem_emb).float()[None]
                age = torch.from_numpy(state.mem_age).float()[None]
                user = torch.from_numpy(state.mem_is_user).float()[None]
                mask = torch.ones((1, M), dtype=torch.bool)
                qb = q[None]
                prefix, attn = self.model(mem, age, user, mask, qb, return_attn=True)
                prefix = prefix[0].float()
                a = attn[0].float().clamp(min=1e-9)          # [S, M]
                ent = -(a * a.log()).sum(dim=-1)
                stats["attn_entropy"] = [round(float(x), 4) for x in ent.tolist()]
                stats["attn_max_mean"] = round(float(a.max(dim=-1).values.mean()), 4)
                stats["attn_user_mass"] = [round(float((a[s] * torch.from_numpy(state.mem_is_user).float()).sum()), 4)
                                           for s in range(self.n_scales)]
            elif self.model is not None and M == 0:
                prefix = torch.zeros((self.n_scales, self.hidden_size), dtype=torch.float32)
                stats["note"] = "empty memory: fast readout returns zero slots"
            else:
                prefix = self._placeholder_readout(state, q)
        self.forward_calls += 1
        stats["prefix_norm"] = round(float(prefix.norm()), 5)
        stats["slot_norms"] = [round(float(x), 5) for x in prefix.norm(dim=-1).tolist()]
        stats["ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return prefix, stats


def json_dumps(obj) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)
