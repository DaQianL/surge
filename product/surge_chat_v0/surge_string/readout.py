"""Continuous readout / fusion: fast string + slow L3 + behaviour -> Qwen soft-prefix.

Default layout (16 slots, configurable):
    [ fast 6 slots | slow 6 slots | behaviour 4 slots ]

  * fast slots  = exp13/exp15 MS-Ctx multi-timescale readout (trained checkpoint when
                  supplied; otherwise zero-parameter untrained placeholder);
  * slow slots  = exp19 SlowL3 readout (trained checkpoint when supplied; otherwise
                  gated to zeros until a trained checkpoint is loaded -- state still
                  updates);
  * behaviour slots = zero-init linear projector from the 16-d behaviour feature
                  vector (offline-learnable; untrained => exactly zero, so no untrained
                  noise is injected into Qwen; the behaviour driver's real effect in
                  exp17 is the system hint + fast-prefix gain).

Every plan records: slot count/layout, per-source slot counts, which sources were
used, trained flags, checkpoint ids, prefix norm per slot, total norm, prefix SHA256,
and the exact number of soft-prefix tokens reserved in the prompt budget.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import time

import torch
import torch.nn as nn


class BehaviorSlotProjector(nn.Module):
    """16-d behaviour feature -> n_slots x hidden.  Zero-init last layer (untrained => 0)."""

    def __init__(self, in_dim: int = 16, hidden: int = 32, n_slots: int = 4, hidden_size: int = 2048):
        super().__init__()
        self.in_dim = int(in_dim)
        self.hidden = int(hidden)
        self.n_slots = int(n_slots)
        self.hidden_size = int(hidden_size)
        self.fc1 = nn.Linear(self.in_dim, self.hidden)
        self.fc2 = nn.Linear(self.hidden, self.n_slots * self.hidden_size)
        nn.init.zeros_(self.fc2.weight)
        nn.init.zeros_(self.fc2.bias)

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        x = feat.float().reshape(-1, self.in_dim)
        h = torch.nn.functional.gelu(self.fc1(x))
        return self.fc2(h).view(x.shape[0], self.n_slots, self.hidden_size)

    def param_count(self) -> int:
        return int(sum(p.numel() for p in self.parameters()))


@dataclass
class ReadoutPlan:
    mode: str
    prefix: torch.Tensor | None
    n_slots: int
    requested_n_slots: int
    slot_sources: list = field(default_factory=list)
    sources: dict = field(default_factory=dict)
    fast_gain: float = 1.0
    behavior_policy: str | None = None
    behavior_source: str | None = None
    skipped_zero_sources: list = field(default_factory=list)
    notes: list = field(default_factory=list)
    ms: float = 0.0

    def as_dict(self) -> dict:
        p = self.prefix
        return {
            "mode": self.mode,
            "n_slots": int(self.n_slots),
            "requested_n_slots": int(self.requested_n_slots),
            "prefix_len": int(self.n_slots),
            "slot_sources": list(self.slot_sources),
            "sources": self.sources,
            "fast_gain": round(float(self.fast_gain), 4),
            "behavior_policy": self.behavior_policy,
            "behavior_source": self.behavior_source,
            "skipped_zero_sources": list(self.skipped_zero_sources),
            "prefix_norm": (round(float(p.norm()), 5) if p is not None else 0.0),
            "slot_norms": ([round(float(x), 5) for x in p.norm(dim=-1).tolist()] if p is not None else []),
            "prefix_sha256": prefix_sha256(p),
            "notes": list(self.notes),
            "ms": round(float(self.ms), 3),
        }


def prefix_sha256(prefix: torch.Tensor | None) -> str | None:
    if prefix is None:
        return None
    import numpy as np
    arr = prefix.detach().float().cpu().numpy().astype(np.float32)
    h = hashlib.sha256()
    h.update(str(tuple(arr.shape)).encode())
    h.update(np.ascontiguousarray(arr).tobytes())
    return h.hexdigest()


class FusedReadout:
    """Fuses fast / slow / behaviour channels into a soft-prefix plan."""

    kind = "readout"

    def __init__(self, hidden_size: int = 2048, fast_slots: int = 6, slow_slots: int = 6,
                 behavior_slots: int = 4, behavior_feature_dim: int = 16,
                 behavior_hidden: int = 32, n_slots: int = 16, seed: int = 20261218):
        self.hidden_size = int(hidden_size)
        self.fast_slots = int(fast_slots)
        self.slow_slots = int(slow_slots)
        self.behavior_slots = int(behavior_slots)
        self.requested_n_slots = int(n_slots)
        self.behavior_feature_dim = int(behavior_feature_dim)
        self.trained = False
        self.behavior_proj_trained = False
        self.behavior_proj_ckpt: dict | None = None
        self.notes = ["behaviour-slot projector is zero-init (untrained); its slots are exactly zero "
                      "until an offline-trained projector is supplied"]
        torch.manual_seed(int(seed))
        self.behavior_proj = BehaviorSlotProjector(behavior_feature_dim, behavior_hidden,
                                                   behavior_slots, hidden_size)
        self.freeze()

    def freeze(self) -> None:
        for p in self.behavior_proj.parameters():
            p.requires_grad_(False)
        self.behavior_proj.eval()

    def load_behavior_proj(self, path: str) -> dict:
        """Load an offline-trained BehaviorSlotProjector state_dict (plugs into 16-slot full mode).

        Accepted: raw state_dict, or {"state_dict": ..., "trained": bool, "config": {...}, "note": ...}.
        A ckpt with trained=false is loaded for plumbing/diagnostics but labeled untrained in records.
        """
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"behavior slot projector checkpoint not found: {p}")
        ck = torch.load(str(p), map_location="cpu", weights_only=False)
        if isinstance(ck, dict) and "state_dict" in ck:
            sd = ck["state_dict"]; trained = bool(ck.get("trained", False))
            meta = {k: ck.get(k) for k in ("note", "step", "val_nll", "trained_params")}
        elif isinstance(ck, dict):
            sd = ck; trained = False
            meta = {"note": "raw state_dict (no trained flag -> labeled untrained)"}
        else:
            raise ValueError(f"unsupported behavior-slot checkpoint: {p}")
        self.behavior_proj.load_state_dict(sd, strict=True)
        self.freeze()
        self.behavior_proj_trained = bool(trained)
        self.trained = bool(trained)
        from .fast_context import sha256_file
        self.behavior_proj_ckpt = {"path": str(p.resolve()), "sha256": sha256_file(p),
                                   "trained": bool(trained), "meta": meta}
        if trained:
            self.notes = ["behaviour-slot projector loaded from offline-trained checkpoint"]
        else:
            self.notes = ["behaviour-slot projector checkpoint is marked trained=false: loaded for plumbing/diagnostics only"]
        return self.behavior_proj_ckpt

    def param_count(self) -> int:
        return int(self.behavior_proj.param_count())

    def info(self) -> dict:
        return {
            "module": "FusedReadout",
            "kind": "concat_fast_slow_behavior",
            "trained": bool(self.trained),
            "param_count": self.param_count(),
            "layout_full": {"fast": self.fast_slots, "slow": self.slow_slots,
                            "behavior": self.behavior_slots, "total": self.fast_slots + self.slow_slots + self.behavior_slots},
            "requested_n_slots": self.requested_n_slots,
            "behavior_proj_trained": bool(self.behavior_proj_trained),
            "behavior_proj_checkpoint": self.behavior_proj_ckpt,
            "notes": list(self.notes),
            "state_representation": "continuous soft-prefix vectors; no token-id selection",
        }

    def fingerprint(self) -> str:
        h = hashlib.sha256()
        for k, v in sorted(self.behavior_proj.state_dict().items()):
            h.update(k.encode())
            h.update(v.detach().float().cpu().numpy().tobytes())
        return h.hexdigest()

    def plan(self, fast_prefix: torch.Tensor | None, slow_prefix: torch.Tensor | None,
             behavior_feature: list[float] | None, behavior_decision=None,
             readout_mode: str = "full", fast_gain: float = 1.0,
             behavior_enabled: bool = True, fast_info: dict | None = None,
             slow_info: dict | None = None) -> ReadoutPlan:
        if torch.is_grad_enabled():
            raise RuntimeError("FusedReadout.plan must run with grad disabled")
        t0 = time.perf_counter()
        mode = (readout_mode or "full").lower()
        notes: list[str] = []
        fast_used = mode in ("full", "no_behavior", "fast_only") and fast_prefix is not None
        slow_used = mode in ("full", "no_behavior", "slow_only") and slow_prefix is not None
        beh_used = mode in ("full", "behavior_only") and behavior_enabled and behavior_feature is not None
        if mode == "none":
            fast_used = slow_used = beh_used = False
        elif mode == "no_behavior":
            beh_used = False
        elif mode == "fast_only":
            slow_used = beh_used = False
        elif mode == "slow_only":
            fast_used = beh_used = False
        elif mode == "behavior_only":
            fast_used = slow_used = False
        elif mode != "full":
            raise ValueError(f"unknown readout_mode {readout_mode!r}")

        fast_info = fast_info or {}
        slow_info = slow_info or {}
        parts: list[torch.Tensor] = []
        slot_sources: list[str] = []
        sources: dict = {}
        skipped_zero: list[str] = []
        H = self.hidden_size

        # --- fast slots
        if fast_used:
            fp = fast_prefix.detach().float().cpu() * float(fast_gain)
            fast_zero = float(fp.norm()) == 0.0
            if fast_zero:
                skipped_zero.append("fast")
            else:
                parts.append(fp)
                slot_sources.extend([f"fast:{i}" for i in range(int(fp.shape[0]))])
            sources["fast"] = {
                "used": not fast_zero, "requested": True, "slots": (0 if fast_zero else int(fp.shape[0])),
                "requested_slots": int(fp.shape[0]), "skipped_zero": bool(fast_zero),
                "trained": bool(fast_info.get("trained", False)),
                "kind": fast_info.get("kind", "unknown"),
                "checkpoint": (fast_info.get("checkpoint") or {}).get("path") if isinstance(fast_info.get("checkpoint"), dict) else None,
                "gain_from_behavior": round(float(fast_gain), 4),
                "norm": round(float(fp.norm()), 5),
            }
        else:
            sources["fast"] = {"used": False, "requested": False, "slots": 0, "trained": bool(fast_info.get("trained", False)),
                               "kind": fast_info.get("kind", "unknown"),
                               "gain_from_behavior": round(float(fast_gain), 4), "norm": 0.0}

        # --- slow slots
        if slow_used:
            sp = slow_prefix.detach().float().cpu()
            slow_zero = float(sp.norm()) == 0.0
            if slow_zero:
                skipped_zero.append("slow")
            else:
                parts.append(sp)
                slot_sources.extend([f"slow:{i}" for i in range(int(sp.shape[0]))])
            sources["slow"] = {
                "used": not slow_zero, "requested": True, "slots": (0 if slow_zero else int(sp.shape[0])),
                "requested_slots": int(sp.shape[0]), "skipped_zero": bool(slow_zero),
                "trained": bool(slow_info.get("trained", False)),
                "kind": slow_info.get("kind", "unknown"),
                "prefix_gate": slow_info.get("prefix_gate", "unknown"),
                "raw_norm": slow_info.get("raw_norm"),
                "norm": round(float(sp.norm()), 5),
            }
        else:
            sources["slow"] = {"used": False, "requested": False, "slots": 0, "trained": bool(slow_info.get("trained", False)),
                               "kind": slow_info.get("kind", "unknown"),
                               "prefix_gate": slow_info.get("prefix_gate", "unknown"), "norm": 0.0}

        # --- behaviour slots
        beh_trained = bool(self.behavior_proj_trained)
        if beh_used:
            feat = torch.tensor(behavior_feature, dtype=torch.float32).reshape(1, -1)
            with torch.no_grad():
                bp = self.behavior_proj(feat)[0].detach().float().cpu()
            beh_zero = float(bp.norm()) == 0.0
            if beh_zero:
                skipped_zero.append("behavior")
            else:
                parts.append(bp)
                slot_sources.extend([f"behavior:{i}" for i in range(int(bp.shape[0]))])
            sources["behavior"] = {
                "used": not beh_zero, "requested": True, "slots": (0 if beh_zero else int(bp.shape[0])),
                "requested_slots": int(bp.shape[0]), "skipped_zero": bool(beh_zero), "trained": beh_trained,
                "kind": ("behavior_slot_projector_ckpt" if self.behavior_proj_ckpt else "zero_init_projector_untrained"),
                "norm": round(float(bp.norm()), 5),
                "policy": getattr(behavior_decision, "policy", None),
                "source": getattr(behavior_decision, "source", None),
            }
            if float(bp.norm()) == 0.0:
                if not self.behavior_proj_ckpt:
                    notes.append("behaviour slots are zero (projector untrained); behaviour drives system hint + fast gain")
                elif not beh_trained:
                    notes.append("behaviour-slot projector ckpt loaded but marked trained=false (diagnostic only)")
        else:
            sources["behavior"] = {"used": False, "requested": False, "slots": 0, "trained": beh_trained,
                                   "kind": ("behavior_slot_projector_ckpt" if self.behavior_proj_ckpt else "zero_init_projector_untrained"),
                                   "norm": 0.0}

        if parts:
            prefix = torch.cat(parts, dim=0).float()
        else:
            prefix = None
        n_slots = int(prefix.shape[0]) if prefix is not None else 0
        if n_slots > self.requested_n_slots:
            raise ValueError(f"readout produced {n_slots} slots > requested n_slots={self.requested_n_slots}")
        plan = ReadoutPlan(
            mode=mode, prefix=prefix, n_slots=n_slots, requested_n_slots=self.requested_n_slots,
            slot_sources=slot_sources, sources=sources, fast_gain=float(fast_gain),
            behavior_policy=getattr(behavior_decision, "policy", None),
            behavior_source=getattr(behavior_decision, "source", None),
            notes=notes, ms=(time.perf_counter() - t0) * 1000.0,
        )
        plan.skipped_zero_sources = skipped_zero
        return plan

    def state_summary(self, plan: ReadoutPlan) -> dict:
        return {"n_slots": int(plan.n_slots), "sources": {k: v.get("used") for k, v in plan.sources.items()},
                "prefix_norm": round(float(plan.prefix.norm()), 5) if plan.prefix is not None else 0.0}
