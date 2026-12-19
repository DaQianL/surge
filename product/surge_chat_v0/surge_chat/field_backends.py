"""Pluggable field backends for SurgeChat v0.

Backends:
  * ``RealFieldBackend``  — exp4 real-token fluctuation field (128-token v0 default;
                            optional experimental 512-token v1 dataset). Zero
                            trainable parameters at runtime; persistent state only.
  * ``SparseFieldBackend`` — experimental 512-token sparse / anti-hub field
                            (exp11 prototype: top-k candidate attention + hub
                            column normalization + slow-trace recall). Zero
                            trainable parameters at runtime; persistent state only.
  * ``Exp6NeuralBackend`` — exp6 local-rule neural field loaded from a checkpoint
                            (``model`` + ``field_config`` dict, see exp6
                            ``train_distill.py`` / ``neural_field.py``). Supports
                            larger hidden sizes if a compatible checkpoint exists.

Both expose the same interface: ingest(message token pieces) -> FieldTurnResult,
idle_ticks(), export_state()/load_state(), feature_vector(), and metadata.
All field state (a, s, phi, psi, OU noise, association matrix C, RNG, tick count)
is persisted so a restarted process continues the *same* string.
"""
from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from .config import PRODUCT_ROOT, resolve_path
from .instinct import TENDENCY_KEYS  # noqa: F401  (re-export convenience for tests)
from .state_store import decode_rng_state, encode_rng_state


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def hash_arrays(arrays: dict) -> str:
    h = hashlib.sha256()
    for k in sorted(arrays.keys()):
        arr = np.ascontiguousarray(arrays[k])
        h.update(k.encode("utf-8"))
        h.update(str(arr.dtype).encode("ascii"))
        h.update(str(arr.shape).encode("ascii"))
        h.update(arr.tobytes())
    return h.hexdigest()


@dataclass
class FieldTurnResult:
    backend: str
    n_tokens: int
    ticks: int
    t_before: int
    t_after: int
    matched: list
    top: list
    max_a: float
    mean_a: float
    top_a_mean: float
    top_a_gap: float
    mean_s: float
    top_s_mean: float
    top_coupling_mean: float
    phase_coherence: float
    speech_p: float
    swaps_this_turn: int
    swap_count_total: int
    top_k: int

    def as_dict(self) -> dict:
        return {
            "backend": self.backend,
            "n_tokens": self.n_tokens,
            "ticks": self.ticks,
            "t_before": self.t_before,
            "t_after": self.t_after,
            "matched": list(self.matched),
            "matched_count": len(self.matched),
            "top": [dict(x) for x in self.top],
            "max_a": self.max_a,
            "mean_a": self.mean_a,
            "top_a_mean": self.top_a_mean,
            "top_a_gap": self.top_a_gap,
            "mean_s": self.mean_s,
            "top_s_mean": self.top_s_mean,
            "top_coupling_mean": self.top_coupling_mean,
            "phase_coherence": self.phase_coherence,
            "speech_p": self.speech_p,
            "speech_p_note": "informational only; never gates whether a user message is answered",
            "swaps_this_turn": self.swaps_this_turn,
            "swap_count_total": self.swap_count_total,
            "top_k": self.top_k,
        }


def _common_top_stats(a: np.ndarray, top_idx: np.ndarray) -> dict:
    top_a = a[top_idx]
    return {
        "max_a": round(float(a.max()), 4),
        "mean_a": round(float(a.mean()), 4),
        "top_a_mean": round(float(top_a.mean()), 4),
        "top_a_gap": round(float(top_a.mean() - a.mean()), 4),
    }


def _match_field_tokens(pieces, raw_text: str, tok2idx: dict, max_matched: int) -> list:
    """Match user input to field tokens.

    1) exact tokenizer-piece matches (old behavior, preserves order);
    2) fallback: field tokens that occur as substrings of the raw user text,
       longest first.  This fixes cases where Qwen BPE gives a larger piece
       such as "工作压力" or "晚上" while the 128-token field holds "压力"/"晚";
       the field can then still be driven by content words present in the
       message instead of reporting "命中 无".
    Only the field-drive target list changes; no gradients / training involved.
    """
    limit = max(0, int(max_matched))
    if limit == 0:
        return []
    matched: list = []
    seen: set = set()
    for p in pieces:
        if p in tok2idx and p not in seen:
            matched.append(p)
            seen.add(p)
            if len(matched) >= limit:
                return matched
    if raw_text:
        cands = [s for s in tok2idx if s and s in raw_text and s not in seen]
        # content words first (longer tokens), then stable by first occurrence
        cands.sort(key=lambda s: (-len(s), raw_text.find(s)))
        for s in cands:
            matched.append(s)
            seen.add(s)
            if len(matched) >= limit:
                break
    return matched


class RealFieldBackend:
    kind = "real_field"

    def __init__(self, name: str, backend_cfg: dict, field_cfg: dict, data_npz: str | Path):
        from .backends.field_real import RealField, RealFieldConfig

        self.name = name
        self.backend_name = name
        self.data_npz = str(data_npz)
        if not Path(self.data_npz).exists():
            raise FileNotFoundError(f"field data not found: {self.data_npz}")
        self.data_sha256 = sha256_file(self.data_npz)
        dynamics = dict(backend_cfg.get("dynamics") or {})
        seed = int(field_cfg.get("seed", 0))
        self.cfg = RealFieldConfig(seed=seed, data_npz=self.data_npz, **dynamics)
        self.field = RealField(self.cfg)
        self.n = int(self.field.n)
        self.strings = list(self.field.strings)
        self.token_ids = np.asarray(self.field.token_ids).astype(np.int64)
        self._tok2idx = {s: i for i, s in enumerate(self.strings)}
        self.param_count = 0  # purely stateful at runtime; no learned parameters
        self.seed = seed

    # -- turn --------------------------------------------------------------
    def _summary(self, matched, ticks, t_before, swaps_before, top_k) -> FieldTurnResult:
        f = self.field
        k = int(min(top_k, self.n))
        top_idx = np.argsort(-f.a)[:k]
        top = [
            {
                "token": self.strings[int(i)],
                "id": int(self.token_ids[int(i)]),
                "amp": round(float(f.a[int(i)]), 4),
                "speak_p": round(float(f.speak_prob(np.array([f.a[int(i)]]))[0]), 4),
            }
            for i in top_idx
        ]
        stats = _common_top_stats(f.a, top_idx)
        speech_p = float(f.speak_prob(np.array([f.a.max()]))[0])
        coherence = float(np.abs(np.mean(np.exp(1j * f.phi[top_idx])))) if k else 0.0
        return FieldTurnResult(
            backend=self.name,
            n_tokens=self.n,
            ticks=int(ticks),
            t_before=int(t_before),
            t_after=int(f.t),
            matched=list(matched),
            top=top,
            max_a=stats["max_a"],
            mean_a=stats["mean_a"],
            top_a_mean=stats["top_a_mean"],
            top_a_gap=stats["top_a_gap"],
            mean_s=round(float(f.s.mean()), 4),
            top_s_mean=round(float(f.s[top_idx].mean()), 4),
            top_coupling_mean=round(float(f.coupling[top_idx].mean()), 4),
            phase_coherence=round(coherence, 4),
            speech_p=round(speech_p, 4),
            swaps_this_turn=int(f.swap_count - swaps_before),
            swap_count_total=int(f.swap_count),
            top_k=k,
        )

    def ingest(self, pieces, top_k=8, drive_ticks=20, settle_ticks=20, drive_strength=3.0,
               max_matched=8, meditation=True, raw_text: str = "") -> FieldTurnResult:
        f = self.field
        matched = _match_field_tokens(pieces, raw_text, self._tok2idx, max_matched)
        idx = [self._tok2idx[p] for p in matched]
        t_before = int(f.t)
        swaps_before = int(f.swap_count)
        total_ticks = int(drive_ticks) + int(settle_ticks)
        for t in range(total_ticks):
            ext = np.zeros(self.n, dtype=np.float64)
            if t < int(drive_ticks):
                for i in idx:
                    ext[i] += float(drive_strength)
            f.step(ext=ext, meditation=bool(meditation))
        return self._summary(matched, total_ticks, t_before, swaps_before, top_k)

    def idle_ticks(self, ticks: int, top_k: int = 8, meditation: bool = True) -> FieldTurnResult:
        f = self.field
        t_before = int(f.t)
        swaps_before = int(f.swap_count)
        ticks = int(ticks)
        for _ in range(ticks):
            f.step(ext=np.zeros(self.n, dtype=np.float64), meditation=bool(meditation))
        return self._summary([], ticks, t_before, swaps_before, top_k)

    # -- readout features ---------------------------------------------------
    def feature_vector(self) -> np.ndarray:
        f = self.field
        return np.concatenate([
            f.a,
            f.s,
            f.a * np.cos(f.phi),
            f.a * np.sin(f.phi),
            f.s * np.cos(f.psi),
            f.s * np.sin(f.psi),
        ]).astype(np.float32)

    # -- persistence --------------------------------------------------------
    def export_state(self) -> tuple[dict, dict]:
        f = self.field
        arrays = {
            "a": np.asarray(f.a, dtype=np.float64),
            "s": np.asarray(f.s, dtype=np.float64),
            "phi": np.asarray(f.phi, dtype=np.float64),
            "psi": np.asarray(f.psi, dtype=np.float64),
            "ou": np.asarray(f.ou, dtype=np.float64),
            "ou_s": np.asarray(f.ou_s, dtype=np.float64),
            "C": np.asarray(f.C, dtype=np.float64),
            "swap_participation": np.asarray(f.swap_participation, dtype=np.int64),
        }
        state_sha = hash_arrays(arrays)
        meta = {
            "schema": 1,
            "backend": self.name,
            "kind": self.kind,
            "n_tokens": self.n,
            "t": int(f.t),
            "swap_count": int(f.swap_count),
            "seed": self.seed,
            "rng_state": encode_rng_state(f.rng.bit_generator.state),
            "data_npz": self.data_npz,
            "data_sha256": self.data_sha256,
            "state_sha256": state_sha,
            "saved_at": _now(),
        }
        return arrays, meta

    def load_state(self, arrays: dict, meta: dict) -> dict:
        if meta.get("backend") != self.name:
            raise ValueError(f"field state backend mismatch: {meta.get('backend')} vs {self.name}")
        if int(meta.get("n_tokens", -1)) != self.n:
            raise ValueError(f"field state n_tokens mismatch: {meta.get('n_tokens')} vs {self.n}")
        if meta.get("data_sha256") and meta["data_sha256"] != self.data_sha256:
            raise ValueError("field data file changed since state was saved")
        recomputed = hash_arrays({k: arrays[k] for k in sorted(arrays)})
        if recomputed != meta.get("state_sha256"):
            raise ValueError("field state hash mismatch on load")
        need = ["a", "s", "phi", "psi", "ou", "ou_s", "C"]
        for k in need:
            if k not in arrays:
                raise ValueError(f"field state missing array {k}")
        f = self.field
        f.a = np.asarray(arrays["a"], dtype=np.float64).copy()
        f.s = np.asarray(arrays["s"], dtype=np.float64).copy()
        f.phi = np.asarray(arrays["phi"], dtype=np.float64).copy()
        f.psi = np.asarray(arrays["psi"], dtype=np.float64).copy()
        f.ou = np.asarray(arrays["ou"], dtype=np.float64).copy()
        f.ou_s = np.asarray(arrays["ou_s"], dtype=np.float64).copy()
        f.C = np.asarray(arrays["C"], dtype=np.float64).copy()
        if "swap_participation" in arrays:
            f.swap_participation = np.asarray(arrays["swap_participation"], dtype=np.int64).copy()
        f.t = int(meta.get("t", 0))
        f.swap_count = int(meta.get("swap_count", 0))
        f.swap_log = []
        f.rng.bit_generator.state = decode_rng_state(meta["rng_state"])
        return {"restored": True, "state_sha256": recomputed, "t": f.t, "swap_count": f.swap_count,
                "state_bytes": int(sum(np.asarray(v).nbytes for v in arrays.values()))}


class SparseFieldBackend:
    """Experimental 512-token sparse / anti-hub field adapter (exp11 prototype).

    Zero trainable parameters at runtime: candidate graph + hub weights are
    deterministic functions of the data/config; only state arrays are persisted.
    """

    kind = "sparse_field"

    def __init__(self, name: str, backend_cfg: dict, field_cfg: dict, data_npz: str | Path):
        from .backends.field_sparse import SparseField, SparseFieldConfig

        self.name = name
        self.backend_name = name
        self.data_npz = str(data_npz)
        if not Path(self.data_npz).exists():
            raise FileNotFoundError(f"field data not found: {self.data_npz}")
        self.data_sha256 = sha256_file(self.data_npz)
        dynamics = dict(backend_cfg.get("dynamics") or {})
        allowed = set(SparseFieldConfig.__dataclass_fields__.keys())
        unknown = sorted(set(dynamics.keys()) - allowed)
        if unknown:
            raise ValueError(f"unknown sparse_field dynamics keys: {unknown}; allowed: {sorted(allowed)}")
        for reserved in ("seed", "data_npz"):
            if reserved in dynamics:
                raise ValueError(f"sparse_field dynamics must not set {reserved!r}; use field.seed / data_npz")
        seed = int(field_cfg.get("seed", 0))
        self.cfg = SparseFieldConfig(seed=seed, data_npz=self.data_npz, **dynamics)
        if self.cfg.attention_mode != "sparse":
            raise ValueError("sparse_field backend requires attention_mode='sparse' (use real_field for dense)")
        self.field = SparseField(self.cfg)
        self.n = int(self.field.n)
        self.strings = list(self.field.strings)
        self.token_ids = np.asarray(self.field.token_ids).astype(np.int64)
        self._tok2idx = {s: i for i, s in enumerate(self.strings)}
        self.param_count = 0  # purely stateful at runtime; no learned parameters
        self.seed = seed
        # Candidate membership / swap-pair graph is rebuilt deterministically from
        # data + these mechanics; changing any of them makes an old state file
        # incompatible, so it is fingerprinted in the state meta and checked on load.
        self.mechanics = {
            "attention_mode": self.cfg.attention_mode,
            "topk": int(self.cfg.topk),
            "cand_kc": int(self.cfg.cand_kc),
            "cand_ks": int(self.cfg.cand_ks),
            "cand_mode": self.cfg.cand_mode,
            "swap_pairs": self.cfg.swap_pairs,
        }
        self.mechanics_sha256 = hashlib.sha256(
            json.dumps(self.mechanics, sort_keys=True, ensure_ascii=True).encode("utf-8")
        ).hexdigest()
        self.candidate_stats = self.field.candidate_stats()

    # -- turn --------------------------------------------------------------
    def _summary(self, matched, ticks, t_before, swaps_before, top_k) -> FieldTurnResult:
        f = self.field
        k = int(min(top_k, self.n))
        top_idx = np.argsort(-f.a)[:k]
        top = [
            {
                "token": self.strings[int(i)],
                "id": int(self.token_ids[int(i)]),
                "amp": round(float(f.a[int(i)]), 4),
                "speak_p": round(float(f.speak_prob(np.array([f.a[int(i)]]))[0]), 4),
            }
            for i in top_idx
        ]
        stats = _common_top_stats(f.a, top_idx)
        speech_p = float(f.speak_prob(np.array([f.a.max()]))[0])
        coherence = float(np.abs(np.mean(np.exp(1j * f.phi[top_idx])))) if k else 0.0
        return FieldTurnResult(
            backend=self.name,
            n_tokens=self.n,
            ticks=int(ticks),
            t_before=int(t_before),
            t_after=int(f.t),
            matched=list(matched),
            top=top,
            max_a=stats["max_a"],
            mean_a=stats["mean_a"],
            top_a_mean=stats["top_a_mean"],
            top_a_gap=stats["top_a_gap"],
            mean_s=round(float(f.s.mean()), 4),
            top_s_mean=round(float(f.s[top_idx].mean()), 4),
            top_coupling_mean=round(float(f.coupling[top_idx].mean()), 4),
            phase_coherence=round(coherence, 4),
            speech_p=round(speech_p, 4),
            swaps_this_turn=int(f.swap_count - swaps_before),
            swap_count_total=int(f.swap_count),
            top_k=k,
        )

    def ingest(self, pieces, top_k=8, drive_ticks=20, settle_ticks=20, drive_strength=3.0,
               max_matched=8, meditation=True, raw_text: str = "") -> FieldTurnResult:
        f = self.field
        matched = _match_field_tokens(pieces, raw_text, self._tok2idx, max_matched)
        idx = [self._tok2idx[p] for p in matched]
        t_before = int(f.t)
        swaps_before = int(f.swap_count)
        total_ticks = int(drive_ticks) + int(settle_ticks)
        for t in range(total_ticks):
            ext = np.zeros(self.n, dtype=np.float64)
            if t < int(drive_ticks):
                for i in idx:
                    ext[i] += float(drive_strength)
            f.step(ext=ext, meditation=bool(meditation))
        return self._summary(matched, total_ticks, t_before, swaps_before, top_k)

    def idle_ticks(self, ticks: int, top_k: int = 8, meditation: bool = True) -> FieldTurnResult:
        f = self.field
        t_before = int(f.t)
        swaps_before = int(f.swap_count)
        ticks = int(ticks)
        for _ in range(ticks):
            f.step(ext=np.zeros(self.n, dtype=np.float64), meditation=bool(meditation))
        return self._summary([], ticks, t_before, swaps_before, top_k)

    # -- readout features ---------------------------------------------------
    def feature_vector(self) -> np.ndarray:
        f = self.field
        return np.concatenate([
            f.a,
            f.s,
            f.a * np.cos(f.phi),
            f.a * np.sin(f.phi),
            f.s * np.cos(f.psi),
            f.s * np.sin(f.psi),
        ]).astype(np.float32)

    # -- persistence --------------------------------------------------------
    def export_state(self) -> tuple[dict, dict]:
        f = self.field
        arrays = {
            "a": np.asarray(f.a, dtype=np.float64),
            "s": np.asarray(f.s, dtype=np.float64),
            "phi": np.asarray(f.phi, dtype=np.float64),
            "psi": np.asarray(f.psi, dtype=np.float64),
            "ou": np.asarray(f.ou, dtype=np.float64),
            "ou_s": np.asarray(f.ou_s, dtype=np.float64),
            "C": np.asarray(f.C, dtype=np.float64),
            "coupling": np.asarray(f.coupling, dtype=np.float64),
            "swap_participation": np.asarray(f.swap_participation, dtype=np.int64),
        }
        state_sha = hash_arrays(arrays)
        meta = {
            "schema": 1,
            "backend": self.name,
            "kind": self.kind,
            "n_tokens": self.n,
            "t": int(f.t),
            "swap_count": int(f.swap_count),
            "seed": self.seed,
            "rng_state": encode_rng_state(f.rng.bit_generator.state),
            "data_npz": self.data_npz,
            "data_sha256": self.data_sha256,
            "sparse_mechanics": dict(self.mechanics),
            "sparse_mechanics_sha256": self.mechanics_sha256,
            "candidate_stats": dict(self.candidate_stats),
            "state_sha256": state_sha,
            "saved_at": _now(),
        }
        return arrays, meta

    def load_state(self, arrays: dict, meta: dict) -> dict:
        if meta.get("backend") != self.name:
            raise ValueError(f"field state backend mismatch: {meta.get('backend')} vs {self.name}")
        if meta.get("kind") and meta.get("kind") != self.kind:
            raise ValueError(f"field state kind mismatch: {meta.get('kind')} vs {self.kind}")
        if int(meta.get("n_tokens", -1)) != self.n:
            raise ValueError(f"field state n_tokens mismatch: {meta.get('n_tokens')} vs {self.n}")
        if meta.get("data_sha256") != self.data_sha256:
            raise ValueError("field data file changed since state was saved")
        if meta.get("sparse_mechanics_sha256") != self.mechanics_sha256:
            raise ValueError(
                "sparse_field candidate-graph config changed since state was saved "
                f"(saved {meta.get('sparse_mechanics')!r}, current {self.mechanics!r})"
            )
        if not meta.get("state_sha256"):
            raise ValueError("field state hash missing")
        recomputed = hash_arrays({k: arrays[k] for k in sorted(arrays)})
        if recomputed != meta.get("state_sha256"):
            raise ValueError("field state hash mismatch on load")
        need = ["a", "s", "phi", "psi", "ou", "ou_s", "C"]
        for k in need:
            if k not in arrays:
                raise ValueError(f"field state missing array {k}")
        for k in need:
            arr = np.asarray(arrays[k])
            expected = (self.n, self.n) if k == "C" else (self.n,)
            if arr.shape != expected:
                raise ValueError(f"field state array {k} shape mismatch: {arr.shape} vs {expected}")
        for k in ("coupling", "swap_participation"):
            if k in arrays and np.asarray(arrays[k]).shape != (self.n,):
                raise ValueError(f"field state array {k} shape mismatch: {np.asarray(arrays[k]).shape} vs {(self.n,)}")
        if not meta.get("rng_state"):
            raise ValueError("field state missing rng_state")
        f = self.field
        f.a = np.asarray(arrays["a"], dtype=np.float64).copy()
        f.s = np.asarray(arrays["s"], dtype=np.float64).copy()
        f.phi = np.asarray(arrays["phi"], dtype=np.float64).copy()
        f.psi = np.asarray(arrays["psi"], dtype=np.float64).copy()
        f.ou = np.asarray(arrays["ou"], dtype=np.float64).copy()
        f.ou_s = np.asarray(arrays["ou_s"], dtype=np.float64).copy()
        f.C = np.asarray(arrays["C"], dtype=np.float64).copy()
        if "coupling" in arrays:
            f.coupling = np.asarray(arrays["coupling"], dtype=np.float64).copy()
        if "swap_participation" in arrays:
            f.swap_participation = np.asarray(arrays["swap_participation"], dtype=np.int64).copy()
        f.t = int(meta.get("t", 0))
        f.swap_count = int(meta.get("swap_count", 0))
        f.swap_log = []
        f.last_diag = None
        f.rng.bit_generator.state = decode_rng_state(meta["rng_state"])
        return {"restored": True, "state_sha256": recomputed, "t": f.t, "swap_count": f.swap_count,
                "state_bytes": int(sum(np.asarray(v).nbytes for v in arrays.values()))}


class Exp6NeuralBackend:
    """exp6 local-rule neural field adapter (reads exp6 checkpoints, no exp6 writes)."""

    kind = "exp6_neural"

    def __init__(self, name: str, backend_cfg: dict, field_cfg: dict, checkpoint_path: str | Path, data_npz: str | Path):
        import torch
        from .backends.exp6_neural_field import FieldConfig, NeuralField

        self.torch = torch
        self.name = name
        self.backend_name = name
        self.checkpoint_path = str(checkpoint_path)
        self.data_npz = str(data_npz)
        if not Path(self.checkpoint_path).exists():
            raise FileNotFoundError(f"exp6 checkpoint not found: {self.checkpoint_path}")
        if not Path(self.data_npz).exists():
            raise FileNotFoundError(f"exp6 field data not found: {self.data_npz}")
        self.checkpoint_sha256 = sha256_file(self.checkpoint_path)
        self.data_sha256 = sha256_file(self.data_npz)
        ckpt = torch.load(self.checkpoint_path, map_location="cpu", weights_only=False)
        if "model" not in ckpt or "field_config" not in ckpt:
            raise ValueError("exp6 checkpoint must contain 'model' and 'field_config'")
        self.stage = ckpt.get("stage", "unknown")
        self.ckpt_param_count = int(ckpt.get("param_count", 0) or 0)
        fc = dict(ckpt["field_config"])
        fc["data_npz"] = self.data_npz
        allowed = set(FieldConfig.__dataclass_fields__.keys())
        fc = {k: v for k, v in fc.items() if k in allowed}
        self.model_cfg = FieldConfig(**fc)
        self.model = NeuralField(self.model_cfg, device="cpu")
        missing, unexpected = self.model.load_state_dict(ckpt["model"], strict=False)
        if missing:
            raise ValueError(f"exp6 checkpoint missing keys: {missing[:8]}")
        if unexpected:
            raise ValueError(f"exp6 checkpoint unexpected keys: {unexpected[:8]}")
        self.model.eval()
        for p in self.model.parameters():
            p.requires_grad_(False)
        self.n = int(self.model.n)
        self.strings = list(self.model.strings)
        self.token_ids = np.asarray(self.model.token_ids).astype(np.int64)
        self._tok2idx = {s: i for i, s in enumerate(self.strings)}
        self.param_count = int(sum(p.numel() for p in self.model.parameters()))
        self.seed = int(field_cfg.get("seed", 0))
        self.gen = torch.Generator(device="cpu")
        self.gen.manual_seed(self.seed)
        self.state = self.model.init_state([self.seed])
        self._guard_ref = None

    def _require_nograd(self) -> None:
        if self.torch.is_grad_enabled():
            raise RuntimeError("exp6 field step must run under torch.no_grad()")

    def _step(self, ext, meditation: bool) -> None:
        # Inference only: the step always runs inside torch.no_grad(); engine's
        # NoGradRuntime additionally blocks backward/optimizer globally.
        with self.torch.no_grad():
            self.state, _info = self.model.step(self.state, ext=ext, meditation=bool(meditation), gen=self.gen)

    def _summary(self, matched, ticks, t_before, swaps_before, top_k) -> FieldTurnResult:
        torch = self.torch
        with torch.no_grad():
            a = self.state["a"][0].detach().cpu().numpy()
            s = self.state["s"][0].detach().cpu().numpy()
            phi = self.state["phi"][0].detach().cpu().numpy()
            coupling = self.state["coupling"][0].detach().cpu().numpy()
            coh = self.state.get("coh")
            if coh is None:
                coh = torch.zeros_like(self.state["a"])
                self.state["coh"] = coh
            p_speak_all, _p_recall = self.model.gates(self.state["a"], self.state["s"], self.state["coupling"], coh)
            p_speak = p_speak_all[0].detach().cpu().numpy()
        k = int(min(top_k, self.n))
        top_idx = np.argsort(-a)[:k]
        top = [
            {
                "token": self.strings[int(i)],
                "id": int(self.token_ids[int(i)]),
                "amp": round(float(a[int(i)]), 4),
                "speak_p": round(float(p_speak[int(i)]), 4),
            }
            for i in top_idx
        ]
        stats = _common_top_stats(a, top_idx)
        coherence = float(np.abs(np.mean(np.exp(1j * phi[top_idx])))) if k else 0.0
        swaps_total = int(round(float(self.state["swap_count"][0].item())))
        return FieldTurnResult(
            backend=self.name,
            n_tokens=self.n,
            ticks=int(ticks),
            t_before=int(t_before),
            t_after=int(self.state["t"]),
            matched=list(matched),
            top=top,
            max_a=stats["max_a"],
            mean_a=stats["mean_a"],
            top_a_mean=stats["top_a_mean"],
            top_a_gap=stats["top_a_gap"],
            mean_s=round(float(s.mean()), 4),
            top_s_mean=round(float(s[top_idx].mean()), 4),
            top_coupling_mean=round(float(coupling[top_idx].mean()), 4),
            phase_coherence=round(coherence, 4),
            speech_p=round(float(p_speak.max()), 4),
            swaps_this_turn=int(swaps_total - swaps_before),
            swap_count_total=swaps_total,
            top_k=k,
        )

    def ingest(self, pieces, top_k=8, drive_ticks=20, settle_ticks=20, drive_strength=3.0,
               max_matched=8, meditation=True, raw_text: str = "") -> FieldTurnResult:
        torch = self.torch
        matched = _match_field_tokens(pieces, raw_text, self._tok2idx, max_matched)
        idx = [self._tok2idx[p] for p in matched]
        t_before = int(self.state["t"])
        swaps_before = int(round(float(self.state["swap_count"][0].item())))
        total_ticks = int(drive_ticks) + int(settle_ticks)
        ext = torch.zeros(1, self.n, dtype=torch.float32)
        for t in range(total_ticks):
            ext.zero_()
            if t < int(drive_ticks):
                for i in idx:
                    ext[0, i] += float(drive_strength)
            self._step(ext, meditation)
        return self._summary(matched, total_ticks, t_before, swaps_before, top_k)

    def idle_ticks(self, ticks: int, top_k: int = 8, meditation: bool = True) -> FieldTurnResult:
        t_before = int(self.state["t"])
        swaps_before = int(round(float(self.state["swap_count"][0].item())))
        ticks = int(ticks)
        for _ in range(ticks):
            self._step(None, meditation)
        return self._summary([], ticks, t_before, swaps_before, top_k)

    def feature_vector(self) -> np.ndarray:
        a = self.state["a"][0].detach().cpu().numpy()
        s = self.state["s"][0].detach().cpu().numpy()
        phi = self.state["phi"][0].detach().cpu().numpy()
        psi = self.state["psi"][0].detach().cpu().numpy()
        return np.concatenate([
            a, s, a * np.cos(phi), a * np.sin(phi), s * np.cos(psi), s * np.sin(psi),
        ]).astype(np.float32)

    def export_state(self) -> tuple[dict, dict]:
        torch = self.torch
        with torch.no_grad():
            arrays = {
                "a": self.state["a"][0].detach().cpu().numpy().astype(np.float32),
                "s": self.state["s"][0].detach().cpu().numpy().astype(np.float32),
                "phi": self.state["phi"][0].detach().cpu().numpy().astype(np.float32),
                "psi": self.state["psi"][0].detach().cpu().numpy().astype(np.float32),
                "ou": self.state["ou"][0].detach().cpu().numpy().astype(np.float32),
                "ou_s": self.state["ou_s"][0].detach().cpu().numpy().astype(np.float32),
                "C": self.state["C"][0].detach().cpu().numpy().astype(np.float32),
                "coupling": self.state["coupling"][0].detach().cpu().numpy().astype(np.float32),
                "coh": self.state["coh"][0].detach().cpu().numpy().astype(np.float32),
                "gen_state": self.gen.get_state().numpy().astype(np.uint8).copy(),
            }
        state_sha = hash_arrays(arrays)
        meta = {
            "schema": 1,
            "backend": self.name,
            "kind": self.kind,
            "n_tokens": self.n,
            "t": int(self.state["t"]),
            "swap_count": int(round(float(self.state["swap_count"][0].item()))),
            "seed": self.seed,
            "checkpoint_path": self.checkpoint_path,
            "checkpoint_sha256": self.checkpoint_sha256,
            "checkpoint_stage": self.stage,
            "checkpoint_param_count": self.ckpt_param_count,
            "data_npz": self.data_npz,
            "data_sha256": self.data_sha256,
            "state_sha256": state_sha,
            "saved_at": _now(),
        }
        return arrays, meta

    def load_state(self, arrays: dict, meta: dict) -> dict:
        torch = self.torch
        if meta.get("backend") != self.name:
            raise ValueError(f"field state backend mismatch: {meta.get('backend')} vs {self.name}")
        if int(meta.get("n_tokens", -1)) != self.n:
            raise ValueError(f"field state n_tokens mismatch: {meta.get('n_tokens')} vs {self.n}")
        if meta.get("checkpoint_sha256") and meta["checkpoint_sha256"] != self.checkpoint_sha256:
            raise ValueError("exp6 checkpoint changed since state was saved; starting from fresh state")
        recomputed = hash_arrays({k: arrays[k] for k in sorted(arrays)})
        if recomputed != meta.get("state_sha256"):
            raise ValueError("field state hash mismatch on load")

        def t1(key):
            return torch.from_numpy(np.ascontiguousarray(arrays[key], dtype=np.float32)).view(1, -1)

        n = self.n
        C = torch.from_numpy(np.ascontiguousarray(arrays["C"], dtype=np.float32)).view(1, n, n)
        self.state = {
            "a": t1("a"), "s": t1("s"), "phi": t1("phi"), "psi": t1("psi"),
            "ou": t1("ou"), "ou_s": t1("ou_s"), "C": C,
            "coupling": t1("coupling"),
            "coh": t1("coh") if "coh" in arrays else torch.zeros(1, n, dtype=torch.float32),
            "swap_count": torch.tensor([float(meta.get("swap_count", 0))], dtype=torch.float32),
            "t": int(meta.get("t", 0)),
        }
        self.gen.set_state(torch.from_numpy(np.ascontiguousarray(arrays["gen_state"], dtype=np.uint8)))
        return {"restored": True, "state_sha256": recomputed, "t": int(meta.get("t", 0)),
                "swap_count": int(meta.get("swap_count", 0)),
                "state_bytes": int(sum(np.asarray(v).nbytes for v in arrays.values()))}


def _now() -> str:
    from .state_store import now_iso
    return now_iso()


def describe_backends(cfg: dict) -> dict:
    out = {}
    for name, b in (cfg.get("field", {}).get("backends") or {}).items():
        out[name] = {"kind": b.get("kind"), "experimental": bool(b.get("experimental", False)),
                     "note": b.get("note", "")}
    return out


def create_field_backend(cfg: dict, backend_name: str | None = None, root: str | Path = PRODUCT_ROOT,
                         exp6_checkpoint_override: str | None = None,
                         data_npz_override: str | None = None):
    """Instantiate the selected field backend from config (fresh state; restore is separate)."""
    field_cfg = cfg["field"]
    name = backend_name or field_cfg["backend"]
    backends = field_cfg.get("backends") or {}
    if name not in backends:
        raise ValueError(f"unknown field backend {name!r}; available: {sorted(backends)}")
    bcfg = backends[name]
    kind = bcfg.get("kind")
    if kind == "real_field":
        data = data_npz_override or resolve_path(root, bcfg["data_npz"])
        if data_npz_override and not Path(data).is_absolute():
            data = resolve_path(root, data)
        return RealFieldBackend(name, bcfg, field_cfg, Path(data))
    if kind == "sparse_field":
        data = data_npz_override or resolve_path(root, bcfg["data_npz"])
        if data_npz_override and not Path(data).is_absolute():
            data = resolve_path(root, data)
        return SparseFieldBackend(name, bcfg, field_cfg, Path(data))
    if kind == "exp6_neural":
        ckpt_raw = exp6_checkpoint_override or bcfg["checkpoint"]
        ckpt = Path(ckpt_raw)
        if not ckpt.is_absolute():
            ckpt = resolve_path(root, ckpt)
        data_raw = data_npz_override or bcfg.get("data_npz") or "data/real_tokens_v0.npz"
        data = Path(data_raw)
        if not data.is_absolute():
            data = resolve_path(root, data)
        return Exp6NeuralBackend(name, bcfg, field_cfg, ckpt, data)
    raise ValueError(f"unsupported field backend kind {kind!r} for {name!r}")
