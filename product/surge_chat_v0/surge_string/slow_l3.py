"""Slow L3 string: independent black-box multi-timescale slow state (exp17 wrapper).

Architecture is the exp19 ``SlowL3Model`` / ``SlowL3Runtime`` (vendored verbatim in
``surge_string/vendor/slow_l3_exp19.py``; upstream:
``experiments/exp19_slow_l3/src/slow_l3.py``).  Keeping the exact architecture means
an exp19 checkpoint (trained or untrained smoke) loads with no conversion.

  * State: h [1, K=8, d_c=48] = 384-d continuous slow vector; updated per message
    (user, then assistant) from frozen token embeddings with learnable continuous
    tau per channel (tau in messages, log-spaced init 0.75..96, clamp 0.25..512).
  * Independent of the fast string: no attention over token memory, no token copy;
    the 384-d state is the only cross-turn carrier.
  * Readout: W_slots GELU(W_up [flatten(h) ; W_q meanpool(query)]) -> 6 x 2048
    soft-prefix slots, conditioned on the current user query.
  * No checkpoint -> deterministic random-init exp19 architecture, marked
    ``trained=False``.  Its raw prefix is NOT used by default (gated to zeros until a
    checkpoint marked trained=True is supplied) so untrained noise cannot steer Qwen;
    the slow state still updates / persists / feeds state summaries and the behaviour
    head.  ``--untrained-slow-prefix raw`` is available for diagnostics and is always
    recorded as untrained.
  * Runtime is forward-only under ``torch.no_grad``; no online backprop.
"""
from __future__ import annotations

import hashlib
import importlib.util
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from . import config as _cfg
from .fast_context import sha256_file


def _import_exp19(impl_path: str | None = None):
    """Import the vendored exp19 slow_l3 module (or an explicit upstream path)."""
    if impl_path:
        p = Path(impl_path)
        spec = importlib.util.spec_from_file_location("surge_string_slow_l3_external", str(p))
        mod = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = mod
        spec.loader.exec_module(mod)
        return mod, str(p.resolve())
    from .vendor import slow_l3_exp19 as mod
    return mod, str((Path(__file__).resolve().parent / "vendor" / "slow_l3_exp19.py").resolve())


def default_slow_checkpoints() -> list[str]:
    """Candidate slow-L3 checkpoints inside the product tree (trained first, then untrained smoke).

    Product integration copy: never falls back to experiments/ paths.  The product
    config (``string_core.slow_checkpoint``) is the primary source; this list is only
    used when no explicit checkpoint is given.
    """
    root = _cfg.EXP_ROOT  # product/surge_chat_v0 in the product copy
    cands = [
        root / "checkpoints" / "slow_l3_seed20261218.pt",
        root / "checkpoints" / "slow_l3_untrained.pt",
    ]
    return [str(p) for p in cands if p.exists()]


@dataclass
class _SlowStateBundle:
    """Unified view of the slow state (h + counters); arrays live in the state store."""
    h: np.ndarray            # [K, d_c] float32
    n_messages: int = 0
    n_turns: int = 0
    dialogue_id: str | None = None

    def copy(self) -> "_SlowStateBundle":
        return _SlowStateBundle(self.h.copy(), int(self.n_messages), int(self.n_turns), self.dialogue_id)


class SlowL3Module:
    """Wrapper around exp19 SlowL3Runtime with a deterministic untrained placeholder."""

    kind = "slow_l3"

    def __init__(self, hidden_size: int = 2048, checkpoint: str | None = None,
                 impl_path: str | None = None, device: str = "cpu",
                 untrained_prefix: str = "zero", placeholder_seed: int = 20261218):
        self.hidden_size = int(hidden_size)
        self.device = str(device)
        self.checkpoint = str(checkpoint) if checkpoint else None
        self.ckpt_sha256 = None
        self.ckpt_meta: dict = {}
        self.trained = False
        self.kind_detail = "exp19_arch_untrained"
        self.notes: list[str] = []
        self.update_calls = 0
        self.readout_calls = 0
        self.untrained_prefix = str(untrained_prefix)  # zero | raw
        self._mod, self.impl_path = _import_exp19(impl_path)
        if self.checkpoint:
            self._load(self.checkpoint)
        else:
            self._placeholder(placeholder_seed)

    # ---------------------------------------------------------------- loading
    def _load(self, path: str) -> None:
        p = Path(path)
        if not p.exists():
            raise FileNotFoundError(f"slow L3 checkpoint not found: {p}")
        ck = torch.load(str(p), map_location="cpu", weights_only=False)
        if "config" not in ck or "state_dict" not in ck:
            raise ValueError(f"slow L3 checkpoint must contain 'config' and 'state_dict': {p}")
        self.rt = self._mod.SlowL3Runtime.from_checkpoint(str(p), device=self.device)
        self.ckpt_sha256 = sha256_file(p)
        self.trained = bool(ck.get("trained", False))
        self.kind_detail = "exp19_checkpoint"
        cfg = self.rt.cfg
        if int(cfg.hidden_size) != self.hidden_size:
            raise ValueError(f"slow ckpt hidden_size={cfg.hidden_size} != {self.hidden_size}")
        self.n_channels = int(cfg.n_channels)
        self.channel_dim = int(cfg.channel_dim)
        self.n_prefix = int(cfg.n_prefix)
        self.state_dim = int(self.rt.model.state_dim)
        self.ckpt_meta = {
            "path": str(p.resolve()), "sha256": self.ckpt_sha256,
            "trained": self.trained, "step": ck.get("step"),
            "val_nll": ck.get("val_nll"), "val_nll_reply": ck.get("val_nll_reply"),
            "trained_params": ck.get("trained_params"),
            "tau_messages": ck.get("tau_messages"), "tau_turns": ck.get("tau_turns"),
            "schema": ck.get("schema"), "note": ck.get("note", ""),
        }
        if not self.trained:
            self.notes.append("exp19 checkpoint is marked trained=False (untrained/smoke); its prefix is "
                              f"{'USED RAW (diagnostic only)' if self.untrained_prefix == 'raw' else 'gated to zero'}")

    def _placeholder(self, seed: int) -> None:
        mod = self._mod
        cfg = mod.SlowL3Config(hidden_size=self.hidden_size)
        torch.manual_seed(int(seed))
        model = mod.SlowL3Model(cfg)
        self.rt = mod.SlowL3Runtime(model, device=self.device, meta={
            "trained": False, "note": "deterministic random-init exp19 architecture; UNTRAINED placeholder"})
        self.n_channels = int(cfg.n_channels)
        self.channel_dim = int(cfg.channel_dim)
        self.n_prefix = int(cfg.n_prefix)
        self.state_dim = int(self.rt.model.state_dim)
        self.trained = False
        self.kind_detail = "exp19_arch_untrained"
        self.ckpt_meta = {
            "path": None, "sha256": None, "trained": False, "seed": int(seed),
            "note": "no slow checkpoint supplied: deterministic random-init exp19 architecture (UNTRAINED)",
        }
        self.notes.append(
            "slow L3 uses random-init untrained exp19 architecture; prefix is "
            f"{'USED RAW (diagnostic only)' if self.untrained_prefix == 'raw' else 'gated to zero until trained ckpt'}")

    # ---------------------------------------------------------------- info
    def param_count(self) -> int:
        return int(self.rt.param_count())

    def freeze(self) -> None:
        for p in self.rt.model.parameters():
            p.requires_grad_(False)
        self.rt.model.eval()

    @property
    def tau_messages(self) -> list[float]:
        return [round(float(x), 4) for x in self.rt.model.tau().detach().cpu().tolist()]

    @property
    def tau_turns(self) -> list[float]:
        return [round(float(x) / 2.0, 4) for x in self.tau_messages]

    def info(self) -> dict:
        return {
            "module": "SlowL3",
            "kind": self.kind_detail,
            "trained": bool(self.trained),
            "param_count": self.param_count(),
            "state_dim": int(self.state_dim),
            "n_channels": int(self.n_channels),
            "channel_dim": int(self.channel_dim),
            "n_prefix_slots": int(self.n_prefix),
            "tau_messages": self.tau_messages,
            "tau_turns": self.tau_turns,
            "prefix_gate": "raw" if (self.trained or self.untrained_prefix == "raw") else "zero_until_trained",
            "checkpoint": self.ckpt_meta or None,
            "impl": self.impl_path,
            "notes": list(self.notes),
            "state_representation": "384-d multi-timescale recurrent state h[K=8,d_c=48]; independent of fast memory",
        }

    def fingerprint(self) -> str:
        payload = {
            "kind": self.kind_detail, "ckpt_sha256": self.ckpt_sha256,
            "n_channels": self.n_channels, "channel_dim": self.channel_dim,
            "n_prefix": self.n_prefix, "impl_sha": sha256_file(self.impl_path),
            "untrained_seed": None if self.checkpoint else self.ckpt_meta.get("seed"),
        }
        return hashlib.sha256(_json(payload).encode("utf-8")).hexdigest()

    # ---------------------------------------------------------------- state
    def new_state(self, dialogue_id: str | None = None) -> _SlowStateBundle:
        st = self.rt.new_state(dialogue_id=dialogue_id)
        h = st.h.detach().float().cpu().reshape(self.n_channels, self.channel_dim).numpy().astype(np.float32)
        return _SlowStateBundle(h=h.copy(), n_messages=0, n_turns=0, dialogue_id=dialogue_id)

    def reset(self, state: _SlowStateBundle | None = None) -> _SlowStateBundle:
        did = state.dialogue_id if state is not None else None
        return self.new_state(dialogue_id=did)

    def _to_rt_state(self, state: _SlowStateBundle):
        mod = self._mod
        h = torch.from_numpy(state.h.astype(np.float32)).reshape(1, self.n_channels, self.channel_dim)
        return mod.SlowL3State(h=h, n_messages=int(state.n_messages), n_turns=int(state.n_turns),
                               dialogue_id=state.dialogue_id, version=mod.STATE_VERSION, meta={})

    def _from_rt_state(self, st) -> _SlowStateBundle:
        h = st.h.detach().float().cpu().reshape(self.n_channels, self.channel_dim).numpy().astype(np.float32)
        return _SlowStateBundle(h=h.copy(), n_messages=int(st.n_messages), n_turns=int(st.n_turns),
                                dialogue_id=st.dialogue_id)

    def update_message(self, state: _SlowStateBundle, role: str, token_embeddings: torch.Tensor) -> _SlowStateBundle:
        """Forward-only slow update for ONE message (role: user|assistant)."""
        if torch.is_grad_enabled():
            raise RuntimeError("SlowL3Module.update_message must run with grad disabled")
        if token_embeddings is None or token_embeddings.numel() == 0:
            return state
        with torch.no_grad():
            st = self._to_rt_state(state)
            st = self.rt.update_message(st, role, token_embeddings.detach().float().cpu())
            out = self._from_rt_state(st)
        self.update_calls += 1
        return out

    def readout(self, state: _SlowStateBundle, query_embeddings: torch.Tensor) -> tuple[torch.Tensor, dict]:
        """Return (effective prefix [6,H], stats).  Raw prefix may be gated to zero."""
        if torch.is_grad_enabled():
            raise RuntimeError("SlowL3Module.readout must run with grad disabled")
        t0 = time.perf_counter()
        q = query_embeddings.detach().float().cpu()
        if q.ndim != 2 or q.shape[0] == 0:
            q = torch.zeros((1, self.hidden_size), dtype=torch.float32)
        with torch.no_grad():
            raw = self.rt.readout(self._to_rt_state(state), q).float()
        self.readout_calls += 1
        use_raw = bool(self.trained or self.untrained_prefix == "raw")
        effective = raw if use_raw else torch.zeros_like(raw)
        stats = {
            "n_prefix_slots": int(raw.shape[0]),
            "raw_norm": round(float(raw.norm()), 5),
            "raw_slot_norms": [round(float(x), 5) for x in raw.norm(dim=-1).tolist()],
            "effective_norm": round(float(effective.norm()), 5),
            "slot_norms": [round(float(x), 5) for x in effective.norm(dim=-1).tolist()],
            "prefix_gate": "raw" if use_raw else "zero_until_trained",
            "trained": bool(self.trained),
            "kind": self.kind_detail,
            "ms": round((time.perf_counter() - t0) * 1000.0, 3),
        }
        return effective, stats

    def state_vec(self, state: _SlowStateBundle) -> np.ndarray:
        return state.h.reshape(-1).astype(np.float32).copy()

    def state_summary(self, state: _SlowStateBundle) -> dict:
        h = state.h.astype(np.float64)
        per_ch = np.linalg.norm(h, axis=-1)
        return {
            "n_messages": int(state.n_messages),
            "n_turns": int(state.n_turns),
            "state_dim": int(self.state_dim),
            "state_norm": round(float(np.linalg.norm(h)), 5),
            "state_rms": round(float(np.sqrt(np.mean(h ** 2))), 5),
            "state_mean": round(float(h.mean()), 5),
            "per_channel_norm": [round(float(x), 5) for x in per_ch.tolist()],
            "tau_messages": self.tau_messages,
            "trained": bool(self.trained),
            "kind": self.kind_detail,
        }

    # ---------------------------------------------------------------- export / import
    def export_state(self, state: _SlowStateBundle) -> dict:
        return {
            "slow_h": state.h.astype(np.float32),
            "slow_scalars": np.asarray([state.n_messages, state.n_turns], dtype=np.int64),
        }

    def import_state(self, arrays: dict) -> _SlowStateBundle:
        if "slow_h" not in arrays:
            raise ValueError("slow state arrays missing 'slow_h'")
        h = np.asarray(arrays["slow_h"], dtype=np.float32)
        if h.shape != (self.n_channels, self.channel_dim):
            raise ValueError(f"slow_h shape {h.shape} != expected {(self.n_channels, self.channel_dim)}")
        sc = np.asarray(arrays.get("slow_scalars", [0, 0])).reshape(-1)
        return _SlowStateBundle(h=h.copy(), n_messages=int(sc[0]), n_turns=int(sc[1]),
                                dialogue_id=None)


def _json(obj) -> str:
    import json
    return json.dumps(obj, ensure_ascii=False, sort_keys=True)
