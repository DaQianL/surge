"""Slow L3: independent black-box slow state for SurgeMind (exp19).

What this is
------------
A small, self-contained recurrent module that carries information across turns in a
persistent state `h` (K timescale channels x channel_dim; default 8 x 48 = 384 dims),
updated **per message** from frozen Qwen token embeddings (user then assistant):

    pooled = attention_pool(token_embeddings)         # small learned salience pooling
    x      = tanh(W_in [pooled ; role_emb])           # 128-d message code
    for channel c (K=8, learnable continuous tau_c, log-spaced init):
        alpha_c = 1 - exp(-1/tau_c)
        gate_c  = sigmoid(W_z x + U_z h_c + b_z)
        cand_c  = tanh(W_x x + U_h h_c + b_c)
        h_c    <- (1 - alpha_c*gate_c) h_c + alpha_c*gate_c cand_c
    prefix = W_slots GELU(W_up [flatten(h) ; W_q meanpool(query_tokens)])   # 6 x 2048

It is **independent of the fast string** (no attention over token memory, no token
copy in the state): the only cross-turn carrier is the 384-d state.  It is not an
external predictor and not a display-only signal: the readout is trained end-to-end
through the frozen Qwen with teacher-forced assistant NLL, and at inference it is
pure forward (torch.no_grad, no parameter updates, no online BP).

This module is intentionally dependency-free (torch + stdlib only): the Qwen weights
are NOT loaded here.  Callers pass token embeddings from their own frozen embedder
(e.g. product `rt._embed(token_ids)` -> [L, 2048], bf16/fp32).

Public API for exp17 / product integration
------------------------------------------
    ck = torch.load("checkpoints/slow_l3_seed20261218.pt", map_location="cpu", weights_only=False)
    rt = SlowL3Runtime.from_checkpoint(path, device="cpu")      # or "cuda"
    st = rt.new_state(dialogue_id="conv_1")                     # reset / fresh dialogue
    st = rt.update_message(st, "user", E_user)                  # E: [L, 2048] frozen token emb
    st = rt.update_message(st, "assistant", E_asst)
    st = rt.update_turn(st, E_user, E_asst)                     # convenience = two updates
    prefix = rt.readout(st, E_query)                            # [6, 2048] float32 CPU tensor
    vec    = rt.state_vec(st)                                   # [384] numpy float32
    rt.save_state(st, "state.pt"); st2 = rt.load_state("state.pt", device="cpu")
    st3 = rt.reset(st)                                          # zero state, counters reset

`prefix` can be fed to the product runtime as `prefix_delta` with 6 dummy prefix_ids
(see INTERFACE.md); `state_vec` is the continuous slow vector for exp17 StringCore.
"""
from __future__ import annotations

import json
import math
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

STATE_VERSION = "slow_l3_state_v1"
CKPT_SCHEMA = "exp19_slow_l3_ckpt_v1"
ROLE_TO_ID = {"user": 0, "assistant": 1}


@dataclass
class SlowL3Config:
    hidden_size: int = 2048          # frozen Qwen token embedding dim
    n_channels: int = 8              # timescale channels K
    channel_dim: int = 48            # state dim per channel -> state_dim = K * channel_dim = 384
    tau_init: tuple = (0.75, 1.5, 3.0, 6.0, 12.0, 24.0, 48.0, 96.0)  # messages (log-spaced)
    tau_min: float = 0.25
    tau_max: float = 512.0
    pool_dim: int = 64               # token-attention pooling hidden dim
    in_dim: int = 128                # per-message code dim
    role_dim: int = 16
    q_dim: int = 128                 # query projection dim
    readout_dim: int = 128
    n_prefix: int = 6                # soft-prefix slots
    prefix_dim: int = 2048           # must equal hidden_size (Qwen hidden)
    max_msg_tokens: int = 128        # structural truncation for the slow encoder (8GB-safe)
    max_hist_turns: int = 16         # structural truncation of history seen by slow state

    def as_dict(self):
        d = asdict(self)
        d["tau_init"] = list(self.tau_init)
        return d

    @classmethod
    def from_dict(cls, d):
        d = dict(d)
        if "tau_init" in d and d["tau_init"] is not None:
            d["tau_init"] = tuple(float(x) for x in d["tau_init"])
        return cls(**d)

    def __post_init__(self):
        if self.prefix_dim != self.hidden_size:
            raise ValueError("prefix_dim must equal hidden_size")
        if len(self.tau_init) != self.n_channels:
            raise ValueError("tau_init length must equal n_channels")


def _masked_softmax(logits: torch.Tensor, mask: Optional[torch.Tensor]) -> torch.Tensor:
    if mask is None:
        return torch.softmax(logits, dim=-1)
    m = mask.bool()
    logits = logits.masked_fill(~m, -1e9)
    a = torch.softmax(logits, dim=-1) * m.float()
    return a / a.sum(dim=-1, keepdim=True).clamp(min=1e-9)


class SlowL3Model(nn.Module):
    """Independent multi-timescale recurrent slow state + soft-prefix readout."""

    def __init__(self, cfg: SlowL3Config):
        super().__init__()
        self.cfg = cfg
        H = int(cfg.hidden_size)
        K = int(cfg.n_channels)
        dc = int(cfg.channel_dim)
        self.hidden_size = H
        self.K = K
        self.d_c = dc
        self.state_dim = K * dc

        # --- per-message encoder (frozen token embeddings -> message code) ---
        self.W_pool = nn.Linear(H, cfg.pool_dim)
        self.w_pool = nn.Linear(cfg.pool_dim, 1, bias=False)
        nn.init.zeros_(self.w_pool.weight)          # starts as uniform mean pooling
        self.role_emb = nn.Embedding(2, cfg.role_dim)
        self.W_in = nn.Linear(H + cfg.role_dim, cfg.in_dim)

        # --- multi-timescale leaky-gated recurrence ---
        self.W_x = nn.Linear(cfg.in_dim, K * dc)
        self.U_h = nn.Parameter(torch.empty(K, dc, dc))
        self.b_c = nn.Parameter(torch.zeros(K, dc))
        self.W_z = nn.Linear(cfg.in_dim, K * dc)
        self.U_z = nn.Parameter(torch.empty(K, dc, dc))
        self.b_z = nn.Parameter(torch.ones(K, dc))   # open gate at init
        nn.init.normal_(self.U_h, std=0.02)
        nn.init.normal_(self.U_z, std=0.02)
        self.log_tau = nn.Parameter(torch.log(torch.tensor(cfg.tau_init, dtype=torch.float32)))

        # --- query-conditioned soft-prefix readout ---
        self.W_q = nn.Linear(H, cfg.q_dim)
        self.W_up = nn.Linear(self.state_dim + cfg.q_dim, cfg.readout_dim)
        self.W_slots = nn.Linear(cfg.readout_dim, cfg.n_prefix * cfg.prefix_dim)
        nn.init.normal_(self.W_slots.weight, std=0.01)
        nn.init.zeros_(self.W_slots.bias)

    # ------------------------------------------------------------------ util
    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))

    def tau(self) -> torch.Tensor:
        """Learnable continuous time constants (in messages), shape [K]."""
        return torch.exp(self.log_tau).clamp(self.cfg.tau_min, self.cfg.tau_max)

    def alpha(self) -> torch.Tensor:
        """Per-channel base write rate 1 - exp(-1/tau), shape [K]."""
        return 1.0 - torch.exp(-1.0 / self.tau())

    def describe(self) -> dict:
        with torch.no_grad():
            tau = self.tau().detach().cpu().tolist()
            alpha = self.alpha().detach().cpu().tolist()
        return {
            "params": self.param_count(),
            "state_dim": self.state_dim,
            "n_channels": self.K,
            "channel_dim": self.d_c,
            "tau_messages": [round(float(x), 4) for x in tau],
            "tau_turns": [round(float(x) / 2.0, 4) for x in tau],
            "alpha_per_message": [round(float(x), 5) for x in alpha],
            "prefix_shape": [self.cfg.n_prefix, self.cfg.prefix_dim],
            "note": "tau in messages (2 messages per turn); learnable continuous, init log-spaced",
        }

    # -------------------------------------------------------- token pooling
    def pool_tokens(self, emb: torch.Tensor, mask: Optional[torch.Tensor] = None):
        """Attention-pool token embeddings. emb [..., L, H] -> pooled [..., H], weights [..., L]."""
        emb_f = emb.float()
        z = torch.tanh(self.W_pool(emb_f))
        logits = self.w_pool(z).squeeze(-1)
        a = _masked_softmax(logits, mask)
        pooled = torch.einsum("...l,...lh->...h", a, emb_f)
        return pooled, a

    def mean_pool(self, emb: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        emb_f = emb.float()
        if mask is None:
            return emb_f.mean(dim=-2)
        m = mask.float()
        return (emb_f * m.unsqueeze(-1)).sum(dim=-2) / m.sum(dim=-1, keepdim=True).clamp(min=1.0)

    def encode_messages(self, pooled: torch.Tensor, role: torch.Tensor) -> torch.Tensor:
        """pooled [..., H], role [...] long -> message code [..., in_dim]."""
        r = self.role_emb(role.long())
        x = torch.cat([pooled.float(), r], dim=-1)
        return torch.tanh(self.W_in(x))

    # ------------------------------------------------------------ recurrence
    def step_h(self, h: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
        """One message step. h [B, K, d_c], x [B, in_dim] -> h_new [B, K, d_c]."""
        B = x.shape[0]
        wx = self.W_x(x).view(B, self.K, self.d_c)
        wh = torch.einsum("bkd,kde->bke", h, self.U_h)
        cand = torch.tanh(wx + wh + self.b_c)
        gx = self.W_z(x).view(B, self.K, self.d_c)
        gh = torch.einsum("bkd,kde->bke", h, self.U_z)
        gate = torch.sigmoid(gx + gh + self.b_z)
        a = self.alpha().view(1, self.K, 1)
        write = a * gate
        return (1.0 - write) * h + write * cand

    def recurrence(self, x: torch.Tensor, msg_mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        """x [B, N, in_dim], msg_mask [B, N] bool -> final state [B, K, d_c]."""
        B, N, _ = x.shape
        h = x.new_zeros(B, self.K, self.d_c)
        if msg_mask is None:
            msg_mask = torch.ones(B, N, dtype=torch.bool, device=x.device)
        msg_mask = msg_mask.bool()
        for t in range(N):
            m = msg_mask[:, t]
            if not bool(m.any()):
                continue
            h_new = self.step_h(h, x[:, t])
            h = torch.where(m[:, None, None], h_new, h)
        return h

    # ---------------------------------------------------------------- readout
    def readout(self, h: torch.Tensor, q_emb: torch.Tensor) -> torch.Tensor:
        """h [B,K,d_c] or [B,state_dim], q_emb [B,H] -> prefix [B, S, H]."""
        B = h.shape[0]
        h_flat = h.reshape(B, self.state_dim).float()
        q = self.W_q(q_emb.float())
        z = F.gelu(self.W_up(torch.cat([h_flat, q], dim=-1)))
        return self.W_slots(z).view(B, self.cfg.n_prefix, self.cfg.prefix_dim)

    # ------------------------------------------------------------- batched fwd
    def forward_token_embs(self, hist_emb, hist_mask, hist_role, hist_msg_mask, q_emb, return_aux=False):
        """Training/eval forward from raw token embeddings.

        hist_emb [B,N,L,H] (bf16/fp32), hist_mask [B,N,L] bool, hist_role [B,N] long,
        hist_msg_mask [B,N] bool, q_emb [B,H] mean-pooled current user embeddings.
        Returns prefix [B,S,H], h [B,K,d_c] (and pooling attention if return_aux).
        """
        pooled, pool_attn = self.pool_tokens(hist_emb, hist_mask)
        x = self.encode_messages(pooled, hist_role)
        h = self.recurrence(x, hist_msg_mask)
        prefix = self.readout(h, q_emb)
        if return_aux:
            return prefix, h, pool_attn
        return prefix, h

    def forward_pooled(self, hist_pooled, hist_role, hist_msg_mask, q_emb):
        """Same as forward_token_embs but with pre-pooled message vectors [B,N,H]."""
        x = self.encode_messages(hist_pooled, hist_role)
        h = self.recurrence(x, hist_msg_mask)
        return self.readout(h, q_emb), h


# ============================================================================
# Runtime: self-contained state update / persistence / readout
# ============================================================================
@dataclass
class SlowL3State:
    """Persistent slow state for one dialogue. h: [1, K, channel_dim] float32."""
    h: torch.Tensor
    n_messages: int = 0
    n_turns: int = 0
    dialogue_id: Optional[str] = None
    version: str = STATE_VERSION
    meta: dict = field(default_factory=dict)


class SlowL3Runtime:
    """Forward-only runtime wrapper for exp17 / product integration.

    No autograd, no optimizer, no parameter updates.  State is a plain tensor object
    that can be saved/loaded; reset returns zeros.  All inputs are frozen Qwen token
    embeddings (or arrays convertible to torch) so this class has no Qwen dependency.
    """

    def __init__(self, model: SlowL3Model, device: str = "cpu", meta: Optional[dict] = None):
        self.model = model.to(device)
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.device = torch.device(device)
        self.meta = dict(meta or {})
        self.cfg = model.cfg

    # ------------------------------------------------------------- loading
    @classmethod
    def from_checkpoint(cls, ckpt_path, device: str = "cpu"):
        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        if "config" not in ck or "state_dict" not in ck:
            raise ValueError(f"not an exp19 slow_l3 checkpoint: {ckpt_path}")
        cfg = SlowL3Config.from_dict(ck["config"])
        model = SlowL3Model(cfg)
        model.load_state_dict(ck["state_dict"], strict=True)
        meta = {k: ck.get(k) for k in (
            "schema", "step", "trained", "val_nll", "val_nll_reply", "val_fact_nll",
            "trained_params", "tau_messages", "tau_turns", "args", "note", "seed",
            "prefix_shape", "state_dim")}
        return cls(model, device=device, meta=meta)

    def param_count(self) -> int:
        return self.model.param_count()

    # --------------------------------------------------------------- state
    def new_state(self, dialogue_id: Optional[str] = None, batch_size: int = 1) -> SlowL3State:
        h = torch.zeros(batch_size, self.model.K, self.model.d_c, dtype=torch.float32, device=self.device)
        return SlowL3State(h=h, n_messages=0, n_turns=0, dialogue_id=dialogue_id, meta={})

    def reset(self, state: Optional[SlowL3State] = None) -> SlowL3State:
        """Return a fresh zero state (keeps dialogue_id if provided)."""
        did = state.dialogue_id if state is not None else None
        return self.new_state(dialogue_id=did)

    def _as_token_emb(self, token_embeddings) -> torch.Tensor:
        if isinstance(token_embeddings, torch.Tensor):
            t = token_embeddings.detach().to(device=self.device, dtype=torch.float32)
        else:
            t = torch.as_tensor(token_embeddings, dtype=torch.float32, device=self.device)
        if t.ndim == 3 and t.shape[0] == 1:
            t = t[0]
        if t.ndim != 2:
            raise ValueError(f"token_embeddings must be [L, H] (or [1,L,H]); got {tuple(t.shape)}")
        if t.shape[-1] != self.model.hidden_size:
            raise ValueError(f"embedding dim {t.shape[-1]} != hidden_size {self.model.hidden_size}")
        return t

    @torch.no_grad()
    def update_message(self, state: SlowL3State, role: str, token_embeddings,
                       mask: Optional[torch.Tensor] = None, dialogue_id: Optional[str] = None) -> SlowL3State:
        """Update slow state with ONE message's frozen token embeddings [L, 2048]."""
        if isinstance(role, str):
            r = ROLE_TO_ID[role.lower()]
        else:
            r = int(role)
        emb = self._as_token_emb(token_embeddings)
        if emb.shape[0] == 0:
            return state
        m = None
        if mask is not None:
            m = torch.as_tensor(mask, dtype=torch.bool, device=self.device).view(1, 1, -1)
        pooled, _ = self.model.pool_tokens(emb[None, None], m)          # [1,1,H]
        x = self.model.encode_messages(pooled, torch.tensor([[r]], dtype=torch.long, device=self.device))
        h = state.h.to(self.device, dtype=torch.float32)
        new_h = self.model.step_h(h, x[:, 0])
        n_turns = state.n_turns + (1 if r == 1 else 0)
        return SlowL3State(h=new_h.detach(), n_messages=state.n_messages + 1, n_turns=n_turns,
                           dialogue_id=dialogue_id if dialogue_id is not None else state.dialogue_id,
                           version=STATE_VERSION, meta=dict(state.meta))

    @torch.no_grad()
    def update_pooled(self, state: SlowL3State, role: str, pooled_vec, dialogue_id: Optional[str] = None) -> SlowL3State:
        """Update from a pre-pooled 2048-d message vector (for callers that already summarized)."""
        if isinstance(role, str):
            r = ROLE_TO_ID[role.lower()]
        else:
            r = int(role)
        p = torch.as_tensor(pooled_vec, dtype=torch.float32, device=self.device)
        if p.ndim == 1:
            p = p[None, :]
        if p.ndim == 3 and p.shape[0] == 1 and p.shape[1] == 1:
            p = p[:, 0]
        x = self.model.encode_messages(p, torch.tensor([[r]], dtype=torch.long, device=self.device))
        h = state.h.to(self.device, dtype=torch.float32)
        new_h = self.model.step_h(h, x[:, 0])
        n_turns = state.n_turns + (1 if r == 1 else 0)
        return SlowL3State(h=new_h.detach(), n_messages=state.n_messages + 1, n_turns=n_turns,
                           dialogue_id=dialogue_id if dialogue_id is not None else state.dialogue_id,
                           version=STATE_VERSION, meta=dict(state.meta))

    @torch.no_grad()
    def update_turn(self, state: SlowL3State, user_embeddings, assistant_embeddings,
                    user_mask=None, assistant_mask=None, dialogue_id: Optional[str] = None) -> SlowL3State:
        """Convenience: update state with user message then assistant message (one turn)."""
        s = self.update_message(state, "user", user_embeddings, mask=user_mask, dialogue_id=dialogue_id)
        s = self.update_message(s, "assistant", assistant_embeddings, mask=assistant_mask, dialogue_id=dialogue_id)
        return s

    @torch.no_grad()
    def update_history(self, state: Optional[SlowL3State], messages, dialogue_id: Optional[str] = None) -> SlowL3State:
        """Replay a list of messages: each item {"role": "user"|"assistant", "embeddings": [L,H]}."""
        s = state if state is not None else self.new_state(dialogue_id=dialogue_id)
        for msg in messages:
            s = self.update_message(s, msg["role"], msg["embeddings"], mask=msg.get("mask"))
        return s

    # --------------------------------------------------------------- readout
    @torch.no_grad()
    def readout(self, state: SlowL3State, query_embeddings) -> torch.Tensor:
        """Read soft-prefix from slow state conditioned on current query token embeddings.

        query_embeddings: [Q, 2048] frozen embeddings of the current user message.
        Returns CPU float32 tensor [n_prefix=6, 2048].  Add to fast prefix or pass as
        prefix_delta with 6 dummy prefix_ids.
        """
        q = self._as_token_emb(query_embeddings)
        q_emb = q.mean(dim=0, keepdim=True) if q.shape[0] > 0 else torch.zeros(1, self.model.hidden_size, device=self.device)
        h = state.h.to(self.device, dtype=torch.float32)
        prefix = self.model.readout(h, q_emb)                         # [1,S,H]
        return prefix[0].detach().to("cpu", dtype=torch.float32)

    @torch.no_grad()
    def readout_from_pooled(self, state: SlowL3State, query_pooled) -> torch.Tensor:
        q = torch.as_tensor(query_pooled, dtype=torch.float32, device=self.device).view(1, -1)
        with torch.no_grad():
            prefix = self.model.readout(state.h.to(self.device), q)
        return prefix[0].detach().to("cpu", dtype=torch.float32)

    @torch.no_grad()
    def readout_batch(self, state: SlowL3State, query_embs_batch: torch.Tensor) -> torch.Tensor:
        """Batched readout: state [B,K,d_c], query_embs_batch [B,H] (pre-mean-pooled) -> [B,S,H]."""
        h = state.h.to(self.device, dtype=torch.float32)
        q = query_embs_batch.to(self.device, dtype=torch.float32)
        with torch.no_grad():
            prefix = self.model.readout(h, q)
        return prefix.detach().to("cpu", dtype=torch.float32)

    def state_vec(self, state: SlowL3State):
        """Flattened slow state vector [state_dim=384] as numpy float32 (for exp17 StringCore)."""
        return state.h.detach().reshape(state.h.shape[0], -1)[0].to("cpu", dtype=torch.float32).numpy()

    # ----------------------------------------------------------- persistence
    def save_state(self, state: SlowL3State, path) -> str:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "schema": STATE_VERSION,
            "h": state.h.detach().to("cpu", dtype=torch.float32),
            "n_messages": int(state.n_messages),
            "n_turns": int(state.n_turns),
            "dialogue_id": state.dialogue_id,
            "meta": dict(state.meta),
            "config": self.cfg.as_dict(),
        }
        torch.save(payload, str(p))
        return str(p)

    def load_state(self, path, device: Optional[str] = None, map_location: str = "cpu") -> SlowL3State:
        payload = torch.load(str(path), map_location=map_location, weights_only=False)
        if payload.get("schema") != STATE_VERSION:
            raise ValueError(f"unexpected state schema {payload.get('schema')!r}")
        h = payload["h"].to(device=self.device if device is None else device, dtype=torch.float32)
        if tuple(h.shape[1:]) != (self.model.K, self.model.d_c):
            raise ValueError(f"state shape {tuple(h.shape)} incompatible with model {(self.model.K, self.model.d_c)}")
        return SlowL3State(h=h, n_messages=int(payload.get("n_messages", 0)),
                           n_turns=int(payload.get("n_turns", 0)),
                           dialogue_id=payload.get("dialogue_id"),
                           version=payload.get("schema", STATE_VERSION),
                           meta=dict(payload.get("meta") or {}))

    def state_summary(self, state: SlowL3State) -> dict:
        h = state.h.detach().float().cpu()
        per_channel = h[0].norm(dim=-1).tolist()
        return {"n_messages": state.n_messages, "n_turns": state.n_turns,
                "dialogue_id": state.dialogue_id,
                "state_norm": round(float(h.norm().item()), 5),
                "per_channel_norm": [round(float(x), 5) for x in per_channel],
                "schema": state.version}


# ============================================================================
# Checkpoint helpers
# ============================================================================
def save_checkpoint(path, model: SlowL3Model, step: int = 0, trained: bool = False,
                    extra: Optional[dict] = None) -> dict:
    """Save an exp19 checkpoint (config + state_dict + metadata)."""
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    desc = model.describe()
    ck = {
        "schema": CKPT_SCHEMA,
        "config": model.cfg.as_dict(),
        "state_dict": model.state_dict(),
        "step": int(step),
        "trained": bool(trained),
        "trained_params": desc["params"],
        "tau_messages": desc["tau_messages"],
        "tau_turns": desc["tau_turns"],
        "state_dim": desc["state_dim"],
        "prefix_shape": desc["prefix_shape"],
        "note": "exp19 independent slow L3 (multi-timescale recurrent state + soft-prefix readout); "
                "trained offline through frozen Qwen; inference forward-only, no online BP; Qwen not included.",
    }
    if extra:
        ck.update(extra)
    torch.save(ck, str(p))
    return ck


def load_model(ckpt_path, map_location: str = "cpu") -> tuple:
    ck = torch.load(str(ckpt_path), map_location=map_location, weights_only=False)
    cfg = SlowL3Config.from_dict(ck["config"])
    model = SlowL3Model(cfg)
    model.load_state_dict(ck["state_dict"], strict=True)
    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return model, ck


if __name__ == "__main__":
    # tiny CPU self-test with a reduced config (no Qwen needed)
    torch.manual_seed(0)
    cfg = SlowL3Config(hidden_size=64, prefix_dim=64, n_channels=4, channel_dim=8,
                       tau_init=(1.0, 2.0, 4.0, 8.0), pool_dim=16, in_dim=16, role_dim=4,
                       q_dim=16, readout_dim=16, n_prefix=3)
    m = SlowL3Model(cfg)
    print("params", m.param_count(), m.describe())
    B, N, L = 2, 3, 5
    hist = torch.randn(B, N, L, cfg.hidden_size)
    hmask = torch.ones(B, N, L, dtype=torch.bool)
    hmask[1, 2, 2:] = False
    msg_mask = torch.ones(B, N, dtype=torch.bool)
    msg_mask[1, 2] = False
    role = torch.tensor([[0, 1, 0], [0, 1, 0]])
    q = torch.randn(B, cfg.hidden_size)
    pref, h = m.forward_token_embs(hist, hmask, role, msg_mask, q)
    print("prefix", tuple(pref.shape), "h", tuple(h.shape), "pref norm", float(pref.norm()))
    pref.sum().backward()
    gnorm = sum(float(p.grad.norm()) for p in m.parameters() if p.grad is not None)
    print("grad norm sum", gnorm)
    # runtime test
    rt = SlowL3Runtime(m, device="cpu")
    st = rt.new_state("t0")
    st = rt.update_turn(st, torch.randn(4, cfg.hidden_size), torch.randn(6, cfg.hidden_size))
    st = rt.update_message(st, "user", torch.randn(3, cfg.hidden_size))
    p = rt.readout(st, torch.randn(2, cfg.hidden_size))
    print("runtime prefix", tuple(p.shape), "state", rt.state_summary(st))
    rt.save_state(st, "/tmp/_slow_test_state.pt") if False else None
    print("OK")
