"""SurgeChat v2 — coupled fast+slow persistent string runtime + field-gated fast recall ("直接2 / 纯弦上下文").

Pure CPU; no Qwen weights loaded (tokenizer only from local model dir, configurable); no experiments/ runtime
dependency; no test/eval gold, no eval-gold wordlist; no parameter expansion / training.

Core semantics:
- ONE persistent runtime per conversation: FastFieldP1 fast string (amplitudes/phases/bonds/attention) +
  SlowBlackbox slow string (768-d persistent state, 6 slow_mod quantities) coupled by exp30 StringCoupledP1.
  Message events (user/assistant) drive field+slow ticks; tick_idle(n, quiet_idle|meditation) continues
  autonomous evolution; all state (fast arrays, slow state, RNGs, tick counters, logs) persists across turns
  and across save/load.
- Node set grows with conversation; on new tokens the field is rebuilt over the extended token vocabulary and
  the OLD nodes' state is migrated BY TOKEN ID (old index order preserved; new nodes keep their fresh
  initialization; slow state / RNG / tick counters copied). Normalization quantities that depend on M
  (semantic matrix S, degree-based durability) are recomputed for the extended graph (reported in diagnostics).
- Field-gated fast recall: FastRecall (F1d field + gold-free fact templates) yields own-history fact candidates;
  current field state (node amplitudes/attention/salience, energy, trigger/p_speak) and slow_mod (gain_a,
  attention_temp, trigger_bias, ...) are combined into a continuous gate and per-fact field relevance; facts are
  re-scored (F1d salience + field relevance + gate*relevance*slow factor), filtered by a soft threshold and top_k,
  and only selected facts are rendered into the pure-string 【记忆】 block. No raw sentences/tokens are stitched.
- Defaults are a conservative "humanlike" preset: common explicit facts (name/age/preference/city/plan/topic/
  relation/pet) are recalled at baseline; off-topic/no-info turns inject nothing; ticks/quiet/meditation change
  field/slow/slow_mod and can change fact selection/scores/block.

Public API (for product-integrator):
    rt = CoupledStringRuntime(assets_dir=None, fast_assets_dir=None, enabled=True, config=None, seed=0)
    rt.on_message("user", text) / rt.on_message("assistant", text)       # persistent; returns None
    rt.tick_idle(n=1, mode="quiet_idle"|"meditation")                     # returns {field, slow, n_ticks}
    out = rt.recall(history, current, system_prompt="")                   # syncs missing msgs + current, gates recall
    rt.info(); rt.state_dict(); rt.load_state_dict(st); rt.reset()
"""
from __future__ import annotations

import copy
import importlib.util
import math
import os
import pickle
import re
import sys
import time
from pathlib import Path
from typing import Any, Optional

import numpy as np

VERSION = "surge-coupled-string-v2.1"
DEFAULT_TOKENIZER = r"D:\models\qwen3.5-2b-official"
_ASSET_DIR = Path(__file__).resolve().parent / "assets" / "coupled"
_FAST_DIR = Path(__file__).resolve().parent / "assets" / "fast"

DEFAULT_CONFIG: dict = {
    # P1 / coupled fast+slow parameters (CoupledConfig fields + cue_strength for fast)
    "p1": {
        "fast_swap_p0": 0.35,
        "fast_med_I": 0.6,
        "fast_sigma_a": 0.05,
        "fast_beta_C": 3.0,
        "fast_beta_sem": 1.5,
        "fast_beta_a": 1.5,
        "fast_dur_eta": 1.5,
        "fast_kappa": 3.9384615384615387,
        "cue_strength": 3.0,
        "msg_drive_mult": 3.0,
        "msg_w": 3.2,
        "msg_field_w": 0.5,
        "trig_b0": -1.5,
        "trig_w_a": 1.8,
        "trig_a_mid": 0.75,
        "trig_a_scale": 0.35,
        "trig_w_tb": 1.0,
        "trig_tb_scale": 0.8,
        "trig_w_attn": 0.3,
        "trig_w_med": 0.5,
        "trig_w_coh": 0.3,
        "trig_gain": 3.0,
    },
    # tick rhythm
    "tick": {
        "message_ticks": 1,        # ticks per message event
        "post_message_quiet": 0,   # extra quiet ticks after message (0 = off by default)
        "quiet_mode": "quiet_idle",
        "med_mode": "meditation",
    },
    # slow_mod -> fast influence strength (0 = neutral mods; 1 = full StringCoupledP1 coupling)
    "slow_mod_scale": 1.0,
    # fast -> slow closed-loop feedback (fast event salience/trigger/energy/turnover/a-amplitude -> slow step)
    "feedback": {
        "enabled": True,
        "weight": 0.85,
        "role_user": 1.0,
        "role_assistant": 0.85,
        "role_self": 0.70,
        "role_idle": 0.55,
    },
    # P1 self-talk / p_speak candidate interface (do NOT alter P1 probability/refractory/chain logic;
    # optional boost only adds to trigger_bias; default 0.0 = off / native P1)
    "self_talk": {"boost": 0.0},
    # field-gated recall
    "gate": {
        "enabled": True,
        "top_k": 2,
        "adaptive_topk": True,      # k_eff = ceil(top_k * gate): field/slow gate decides how many facts
        "min_gate": 0.20,           # below this soft gate -> suppress memory injection (block empty)
        "field_weight": 3.0,       # sharpness of slow/field gate
        "gate_center": 0.42,       # field signal midpoint (tuned on self-made dialogues only)
        "gate_temp": 0.22,
        "fact_threshold": 0.12,    # soft threshold on combined fact score (conservative; direct entity/pet ~0.19)
        "f1d_weight": 0.60,
        "field_rel_weight": 0.25,
        "field_bonus": 0.40,       # gate * field relevance * slow factor bonus
        "slow_mod_gain_w": 0.5,
        "slow_mod_attn_w": 0.5,
        "slow_mod_trig_w": 0.4,
        "a_ref": 1.5,
        "energy_ref": 1.0,
        "weights": {"trigger": 0.35, "a": 0.30, "attn": 0.20, "energy": 0.15},
    },
    "recall": {"enabled": True, "recent_turns": 4},
    "history": {"max_tokens": 384},
}


def _now_ms() -> float:
    return time.perf_counter() * 1000.0


def _norm_text(s: Any) -> str:
    return re.sub(r"\s+", "", str(s or ""))


def _sigmoid(x: float) -> float:
    x = max(-60.0, min(60.0, float(x)))
    return 1.0 / (1.0 + math.exp(-x))


def _scalar(x: Any, default: float = 0.0) -> float:
    """Safe float conversion for scalars or 0-d/1-element numpy arrays in P1 diagnostic dicts."""
    try:
        arr = np.asarray(x, dtype=np.float64).reshape(-1)
        return float(arr[0]) if arr.size else float(default)
    except Exception:
        try:
            return float(x)
        except Exception:
            return float(default)


def _deep_merge(base: dict, over: Optional[dict]) -> dict:
    out = copy.deepcopy(base)
    if not over:
        return out
    for k, v in over.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


class _EmbTable:
    """Runtime int8 token embedding lookup (unknown token -> row 0; no Qwen weights loaded)."""

    def __init__(self, ids, q, scale):
        self.ids = np.asarray(ids, dtype=np.int64)
        self.q = q
        self.scale = np.asarray(scale, dtype=np.float32)
        self.id2row = {int(t): i for i, t in enumerate(self.ids.tolist())}

    def lookup(self, toks):
        toks = np.asarray(toks, dtype=np.int64)
        rows = np.asarray([self.id2row.get(int(t), 0) for t in toks.tolist()], dtype=np.int64)
        return self.q[rows].astype(np.float32) * self.scale[rows, None]


class CoupledStringRuntime:
    def __init__(self, assets_dir: Optional[str] = None, fast_assets_dir: Optional[str] = None,
                 enabled: bool = True, config: Optional[dict] = None, seed: int = 0,
                 tokenizer_path: Optional[str] = None):
        self.enabled = bool(enabled)
        self.assets_dir = Path(assets_dir) if assets_dir else _ASSET_DIR
        self.fast_assets_dir = Path(fast_assets_dir) if fast_assets_dir else _FAST_DIR
        self.tokenizer_path = tokenizer_path or os.environ.get("SURGE_FAST_TOKENIZER") or DEFAULT_TOKENIZER
        self.seed = int(seed)
        self.config = _deep_merge(DEFAULT_CONFIG, config or {})
        self._cfg = self.config
        self._p1_cfg = self._cfg["p1"]
        self._tick_cfg = self._cfg["tick"]
        self._gate_cfg = self._cfg["gate"]
        self._slow_scale = float(self._cfg.get("slow_mod_scale", 1.0))
        self.backend = "disabled" if not self.enabled else "coupled+f1d+lexical"
        self.init_error: Optional[str] = None
        self.load_ms = 0.0
        self._msgs: list[list[str]] = []
        self._vocab: list[int] = []
        self._vocab_set: set[int] = set()
        self._engine = None
        self._tok = None
        self._emb = None
        self._fr = None
        self._fr_mod = None
        self._fast_ok = False
        self._eos_ids: set[int] = set()
        self._node_strings: list[str] = []
        self._last_fr_history: list[dict] = []
        self._user_msgs = 0
        self._assistant_msgs = 0
        self._self_msgs = 0
        self._feedback_events = 0
        self._last_feedback: dict = {}
        self._last_msg_info: dict = {}
        self._last_fb_swaps = 0
        self._last_msg_tick = 0
        self._self_talk_events: list[dict] = []
        self._self_talk_candidates: list[dict] = []
        self._self_talk_total_events = 0
        self._self_talk_total_candidates = 0
        self._last_migration = None
        self._fb_cfg = self._cfg.get("feedback", {})
        self._self_talk_boost = float((self._cfg.get("self_talk", {}) or {}).get("boost", 0.0))
        if not self.enabled:
            return
        t0 = _now_ms()
        try:
            self._init_backend()
        except Exception as e:
            self.init_error = f"{type(e).__name__}: {e}"
            self._fast_ok = False
        self.load_ms = round(_now_ms() - t0, 2)

    # ---------------------------------------------------------------- backend / assets
    def _init_backend(self) -> None:
        # vendored coupled modules + fast vendor on sys.path
        for p in (self.assets_dir / "vendor", self.fast_assets_dir / "vendor"):
            if p.exists() and str(p) not in sys.path:
                sys.path.insert(0, str(p))
        # FastRecall (import by file path; avoids package __init__ coupling)
        fr_file = self.assets_dir.parent.parent / "fast_recall.py"  # surge_string_v2/fast_recall.py
        if not fr_file.exists():
            fr_file = self.assets_dir.parent.parent / "fast_recall.py"
        try:
            spec = importlib.util.spec_from_file_location("surge_fast_recall_rt", str(fr_file))
            mod = importlib.util.module_from_spec(spec)
            assert spec.loader is not None
            spec.loader.exec_module(mod)
            self._fr_mod = mod
            self._fr = mod.FastRecall(assets_dir=str(self.fast_assets_dir), device="cpu", enabled=True,
                                      tokenizer_path=self.tokenizer_path)
        except Exception as e:
            self.init_error = f"fast_recall_unavailable: {type(e).__name__}: {e}"
            self._fr = None
        # coupled engine assets: tokenizer + int8 tokemb (reuse fast assets) + vendored P1
        from transformers import AutoTokenizer
        self._tok = AutoTokenizer.from_pretrained(self.tokenizer_path, local_files_only=True, trust_remote_code=True)
        self._eos_ids = {int(x) for x in (getattr(self._tok, "eos_token_id", -1), getattr(self._tok, "pad_token_id", -1)) if x is not None and int(x) >= 0}
        emb_file = self.fast_assets_dir / "fast_tokemb_i8.npz"
        if not emb_file.exists():
            raise FileNotFoundError(f"tokemb missing: {emb_file}")
        z = np.load(emb_file, allow_pickle=True)
        self._emb = _EmbTable(z["token_ids"].astype(np.int64), z["q"], z["scale"].astype(np.float32))
        import string_coupled_p1 as scp  # type: ignore  # noqa: E402
        import slow_blackbox as sbb  # type: ignore  # noqa: E402
        import torch as _torch  # type: ignore  # noqa: E402
        self._scp = scp
        self._sbb = sbb
        self._torch = _torch
        self._fast_ok = True

    def _new_engine(self, tok_ids: list[int], coupled_cfg: Optional[dict] = None, slow_cfg: Optional[dict] = None):
        scp, sbb = self._scp, self._sbb
        tok_ids = np.asarray(tok_ids, dtype=np.int64)
        ccfg = scp.CoupledConfig(**{k: v for k, v in (coupled_cfg or self._p1_cfg).items() if k != "cue_strength"})
        sccfg = sbb.SlowBlackboxConfig(**slow_cfg) if slow_cfg else sbb.SlowBlackboxConfig(seed=self.seed)
        E = self._emb.lookup(tok_ids)
        names = [str(self._tok.decode([int(t)])).strip() for t in tok_ids.tolist()]
        eng = scp.StringCoupledP1(self._emb, tok_ids, names, E=E, labels=None, C0=None, cfg=ccfg, seed=self.seed, slow_cfg=sccfg)
        eng.fast.cfg.cue_strength = float(self._p1_cfg.get("cue_strength", 3.0))
        self._install_slow_scale(eng)
        return eng

    def _install_slow_scale(self, eng) -> None:
        """Apply slow_mod_scale (+ optional self_talk.boost on trigger_bias) by wrapping instance slow_mod().
        scale=1 and boost=0 -> native behavior untouched (P1 p_speak/probability/refractory/chain logic unmodified)."""
        if getattr(eng, "_surge_scaled", False):
            return
        native = type(eng).slow_mod
        scale = self._slow_scale
        boost = float(getattr(self, "_self_talk_boost", 0.0) or 0.0)
        if abs(scale - 1.0) < 1e-12 and abs(boost) < 1e-12:
            eng._surge_scaled = True
            return
        def _scaled(self_eng):
            m = native(self_eng)
            out = {}
            for k, v in m.items():
                if k == "trigger_bias":
                    out[k] = float(v) * scale + boost
                elif k in ("gain_a", "noise_amp", "med_I", "attention_temp", "swap_rate"):
                    out[k] = 1.0 + (float(v) - 1.0) * scale
                else:
                    out[k] = v
            self_eng._last_mod = out
            return out
        eng.slow_mod = _scaled.__get__(eng, type(eng))
        eng._surge_scaled = True

    # ---------------------------------------------------------------- message ingestion / token-id migration
    @staticmethod
    def _to_messages(history: Any) -> list[tuple[str, str]]:
        msgs: list[tuple[str, str]] = []
        if history is None:
            return msgs
        if isinstance(history, dict):
            history = history.get("messages") or history.get("history") or []
        if not isinstance(history, (list, tuple)):
            return msgs
        for m in history:
            if isinstance(m, dict):
                if "role" in m or "content" in m:
                    role = str(m.get("role") or "user").lower().strip()
                    content = m.get("content")
                    if content is None:
                        content = m.get("text") or m.get("message") or ""
                    r = "user" if role in ("user", "human", "me") else "assistant"
                    if isinstance(content, str) and content.strip():
                        msgs.append((r, content.strip()))
                else:
                    u, a = m.get("user"), m.get("assistant")
                    if isinstance(u, str) and u.strip():
                        msgs.append(("user", u.strip()))
                    if isinstance(a, str) and a.strip():
                        msgs.append(("assistant", a.strip()))
            elif isinstance(m, str) and m.strip():
                msgs.append(("user", m.strip()))
        return msgs

    def _ensure_vocab(self, ids: list[int]) -> bool:
        """Add unseen token ids to persistent vocab; rebuild engine with token-id state migration if needed."""
        if not self._fast_ok or not ids:
            return False
        new = [t for t in ids if int(t) not in self._vocab_set]
        if not new:
            return False
        for t in new:
            self._vocab.append(int(t))
            self._vocab_set.add(int(t))
        self._rebuild_engine_migrated()
        return True

    def _bootstrap_engine(self):
        """Create a minimal tickable field engine when no message has arrived yet (fresh app startup).
        One neutral token node; subsequent messages append tokens and migrate state by token id (no reset)."""
        if self._engine is not None or not self._fast_ok or self._tok is None:
            return self._engine
        ids = [int(t) for t in self._tok.encode("。", add_special_tokens=False)]
        tid = ids[0] if ids else int(getattr(self._tok, "eos_token_id", 0) or 0)
        self._vocab = [tid]
        self._vocab_set = {tid}
        self._engine = self._new_engine(self._vocab)
        self._node_strings = list(self._engine.names)
        self._last_migration = {"method": "bootstrap_neutral_token", "token_id": int(tid), "from_M": 0, "to_M": 1}
        self._last_fb_swaps = 0
        self._last_msg_tick = 0
        return self._engine

    def _rebuild_engine_migrated(self) -> None:
        old = self._engine
        new = self._new_engine(self._vocab)
        if old is None:
            self._engine = new
            self._node_strings = list(new.names)
            return
        oldM, newM = int(old.fast.M), int(new.fast.M)
        old_fast = old.fast
        old_fst = old_fast.state_dict()
        new_fst = new.fast.state_dict()
        for k in getattr(old_fast, "_ARRAYS", ()):
            if k not in old_fst:
                continue
            val = old_fst[k]
            tgt = new_fst.get(k)
            if isinstance(val, np.ndarray) and isinstance(tgt, np.ndarray):
                if val.ndim == 1 and val.shape[0] == oldM and tgt.shape[0] == newM:
                    arr = np.concatenate([val.copy(), tgt[oldM:].copy()]) if newM > oldM else val.copy()
                elif val.ndim == 2 and val.shape[0] == oldM and tgt.shape[0] == newM:
                    arr = tgt.copy()
                    if val.shape[1] == oldM and tgt.shape[1] == newM:
                        arr[:oldM, :oldM] = val
                    else:
                        arr[:oldM, :] = val[:, :tgt.shape[1]] if val.shape[1] >= tgt.shape[1] else val
                else:
                    arr = val.copy()
                new_fst[k] = arr
            else:
                new_fst[k] = copy.deepcopy(val)
        for k in getattr(old_fast, "_SCALARS", ()):
            if k in old_fst:
                new_fst[k] = copy.deepcopy(old_fst[k])
        new_fst["rng_state"] = copy.deepcopy(old_fst["rng_state"])
        new_fst["swap_log"] = copy.deepcopy(old_fst.get("swap_log", []))
        new_fst["tok"] = new.fast.tok.copy()
        new_fst["M"] = int(newM)
        new_fst["t"] = int(old_fst.get("t", old_fast.t))
        new_fst["cfg"] = new.fast.cfg.as_dict()
        # migrate last_drive_mask explicitly (in _ARRAYS but keep safe)
        if "last_drive_mask" in old_fst and isinstance(old_fst["last_drive_mask"], np.ndarray) and len(old_fst["last_drive_mask"]) == oldM and newM > oldM:
            ldm = np.zeros(newM, dtype=bool)
            ldm[:oldM] = old_fst["last_drive_mask"]
            new_fst["last_drive_mask"] = ldm
        new.fast.load_state_dict(new_fst)
        # slow state / coupled rng / tick counters / logs copied directly (slow state independent of node count)
        new.slow_state = self._sbb.clone_state(old.slow_state)
        new.rng.bit_generator.state = copy.deepcopy(old.rng.bit_generator.state)
        new.tick_n = int(old.tick_n)
        new.last_candidate_tick = int(old.last_candidate_tick)
        new.chain_len = int(old.chain_len)
        new.chain_start_tick = old.chain_start_tick
        new.message_echo = float(old.message_echo)
        new.p_speak_log = copy.deepcopy(old.p_speak_log)
        new.candidate_log = copy.deepcopy(old.candidate_log)
        new.message_log = copy.deepcopy(old.message_log)
        new._base = copy.deepcopy(old._base)
        new._last_mod = copy.deepcopy(old._last_mod)
        new._last_salience = copy.deepcopy(old._last_salience)
        new.fast.cfg.cue_strength = float(self._p1_cfg.get("cue_strength", 3.0))
        # migration note for diagnostics
        self._last_migration = {"from_M": oldM, "to_M": newM, "method": "token_id_migration",
                                "copied": "fast arrays old nodes + slow_state + rng + tick_n + logs; new nodes fresh init; S/degree-dur recomputed"}
        self._engine = new
        self._node_strings = list(new.names)

    def _drive_message(self, role: str, content: str) -> None:
        content = str(content or "").strip()
        if not content:
            return
        rl = str(role or "").lower().strip()
        if rl in ("user", "human", "me"):
            role = "user"
        elif rl in ("self", "thought", "inner", "self_talk", "proactive"):
            role = "self"
        else:
            role = "assistant"
        if self._msgs and self._msgs[-1] == [role, content]:
            return
        self._msgs.append([role, content])
        if role == "user":
            self._user_msgs += 1
        elif role == "self":
            self._self_msgs += 1
        else:
            self._assistant_msgs += 1
        if not self.enabled or not self._fast_ok or self._tok is None:
            return
        try:
            ids = [int(t) for t in self._tok.encode(content, add_special_tokens=False) if int(t) not in self._eos_ids]
            if not ids:
                eos = int(getattr(self._tok, "eos_token_id", 0) or 0)
                ids = [eos]
            self._ensure_vocab(ids)
            if self._engine is None:
                self._engine = self._new_engine(self._vocab or ids)
                self._node_strings = list(self._engine.names)
            mtok = np.asarray(list(dict.fromkeys(ids)), dtype=np.int64)
            n_mt = max(1, int(self._tick_cfg.get("message_ticks", 1)))
            for _ in range(n_mt):
                rec = self._engine.tick(message_tokens=mtok, message_text=content)
                msgd = rec.get("message") or {}
                self._last_msg_info = {"role": role, "p_msg_wins": _scalar(msgd.get("p_msg_wins", 1.0), 1.0),
                                       "cue_match": _scalar(msgd.get("cue_match", 0.0)),
                                       "field_match": _scalar(msgd.get("field_match", 0.0)),
                                       "n_tokens": int(_scalar(msgd.get("n_tokens", 0)))}
                self._capture_ps(rec.get("p_speak"), mode="message", role=role)
                self._feedback_step(role=role, msg_info=self._last_msg_info, tick_rec=rec)
            post = max(0, int(self._tick_cfg.get("post_message_quiet", 0) or 0))
            for _ in range(post):
                rec = self._engine.tick(mode="quiet_idle")
                self._capture_ps(rec.get("p_speak"), mode="quiet_idle", role="idle")
                self._feedback_step(role="idle", tick_rec=rec)
            self._last_msg_tick = int(self._engine.tick_n)
        except Exception as e:
            self.init_error = f"drive_error: {type(e).__name__}: {e}"

    def _capture_ps(self, ps: Optional[dict], mode: str = "idle", role: str = "idle") -> dict:
        """Record P1 p_speak candidate info (verbatim P1 sample; no probability/refractory/chain change)."""
        ps = ps or {}
        eng = self._engine
        ev = {"tick": int(ps.get("tick", eng.tick_n if eng is not None else 0)),
              "mode": mode, "role": role,
              "candidate": bool(ps.get("candidate", False)),
              "p_speak_raw": round(_scalar(ps.get("raw_p", ps.get("p_speak_raw", 0.0))), 5),
              "p_speak_eff": round(_scalar(ps.get("effective_gate", ps.get("p_speak_eff", 0.0))), 5),
              "cand_prob": round(_scalar(ps.get("cand_prob", 0.0)), 5),
              "draw": round(_scalar(ps.get("draw", 0.0)), 5),
              "refractory": round(_scalar(ps.get("refractory", 1.0), 1.0), 4),
              "chain_budget": round(_scalar(ps.get("chain_budget", 1.0), 1.0), 4),
              "chain_len": int(_scalar(ps.get("chain_len", 0))),
              "phase": ps.get("phase", mode),
              "salience": (round(_scalar(ps.get("salience", 0.0)), 5) if "salience" in ps else None)}
        self._self_talk_total_events += 1
        self._self_talk_events.append(ev)
        if len(self._self_talk_events) > 128:
            self._self_talk_events = self._self_talk_events[-128:]
        if ev["candidate"]:
            self._self_talk_total_candidates += 1
            self._self_talk_candidates.append(ev)
            if len(self._self_talk_candidates) > 64:
                self._self_talk_candidates = self._self_talk_candidates[-64:]
        return ev

    def _self_talk_info(self) -> dict:
        rate = round(self._self_talk_total_candidates / max(1, self._self_talk_total_events), 5)
        return {"events": int(self._self_talk_total_events), "candidates": int(self._self_talk_total_candidates),
                "candidate_rate": rate, "boost": float(self._self_talk_boost), "boost_mode": "trigger_bias_add",
                "recent": copy.deepcopy(self._self_talk_events[-12:]),
                "recent_candidates": copy.deepcopy(self._self_talk_candidates[-8:]),
                "last_event": copy.deepcopy(self._self_talk_events[-1]) if self._self_talk_events else None,
                "last_candidate": copy.deepcopy(self._self_talk_candidates[-1]) if self._self_talk_candidates else None,
                "note": "P1 p_speak/refractory/chain logic unchanged; candidate sampled by P1 with engine rng; boost only adds to trigger_bias (default 0 = native)"}

    def _feedback_step(self, role: str = "idle", msg_info: Optional[dict] = None, tick_rec: Optional[dict] = None) -> None:
        """Fast -> slow closed-loop feedback: fast event (trigger/salience/energy/attention/amplitude/turnover/swaps)
        is projected into a 64-d event vector and injected as a slow-step event via SlowBlackbox._step(kind='message').
        This makes the fast string's own event strength an input to slow state (not just message text), so slow_mod
        changes across fast triggers/turnover; slow_mod is then applied back to fast on the next tick (closed loop)."""
        fcfg = self._fb_cfg or {}
        eng = self._engine
        if not fcfg.get("enabled", True) or eng is None or not self._fast_ok:
            return
        try:
            fast = eng.fast
            a = np.asarray(fast.a, dtype=np.float64)
            M = int(a.size)
            if M == 0:
                return
            alpha = np.asarray(fast.alpha, dtype=np.float64) if getattr(fast, "alpha", None) is not None else np.zeros((0, 0))
            mod = eng.slow_mod()
            sal = eng.salience(mod)
            try:
                raw, eff, logit = eng.p_speak_from_salience(sal, mod)
            except Exception:
                raw, eff, logit = 0.0, 0.0, 0.0
            swaps = int(getattr(fast, "swap_count", 0))
            dsw = max(0, swaps - int(self._last_fb_swaps))
            self._last_fb_swaps = swaps
            a_mean = float(a.mean()); a_top = float(np.mean(np.sort(a)[-min(3, M):])); a_std = float(a.std())
            energy = float(np.mean(a ** 2))
            attn_peak = float(alpha.max(axis=1).mean()) if alpha.size else 0.0
            med_mean = float(np.mean(fast.last_med)) if np.size(fast.last_med) else 0.0
            phase_coh = float(sal.get("phase_coh", 0.0)) if isinstance(sal, dict) else 0.0
            p_msg = float((msg_info or {}).get("p_msg_wins", 0.0))
            cue_match = float((msg_info or {}).get("cue_match", 0.0))
            dim = int(getattr(eng.slow.cfg, "input_dim", 64))
            fb = np.zeros(dim, dtype=np.float32)
            # event features (bounded, comparable to light_features norm ~1)
            fb[0] = float(np.clip(raw, 0, 1))
            fb[1] = float(np.clip(eff, 0, 1))
            fb[2] = float(np.clip(energy, 0, 1))
            fb[3] = float(np.clip(a_top / 2.0, 0, 1))
            fb[4] = float(np.clip(a_mean, 0, 1))
            fb[5] = float(np.clip(attn_peak, 0, 1))
            fb[6] = float(np.clip(dsw / 6.0, 0, 1))
            fb[7] = float(np.clip(phase_coh, 0, 1))
            fb[8] = float(np.clip(med_mean, 0, 1))
            fb[9] = float(p_msg)
            fb[10] = float(np.clip(cue_match, 0, 1))
            fb[11] = 1.0 if role == "user" else (-0.6 if role == "assistant" else (0.2 if role == "self" else 0.0))
            fb[12] = float(np.clip(dsw / 12.0, 0, 1))
            fb[13] = float(np.clip(a_std, 0, 1))
            fb[14] = float(np.clip(energy / 2.0, 0, 1))
            fb[15] = 1.0
            # fast node-state signature: top amplitude nodes' token ids folded into dims 16..63 (fast-state, not text)
            try:
                a_n = a / max(float(a.max()), 1e-9)
                for j in np.argsort(-a)[:6]:
                    j = int(j)
                    tid = int(self._vocab[j]) if j < len(self._vocab) else 0
                    fb[16 + (tid % max(1, dim - 16))] += float(0.6 * a_n[j])
            except Exception:
                pass
            role_w = float(fcfg.get("role_user", 1.0) if role == "user" else (fcfg.get("role_assistant", 0.85) if role == "assistant" else (fcfg.get("role_self", 0.70) if role == "self" else fcfg.get("role_idle", 0.55))))
            fb *= float(fcfg.get("weight", 0.85)) * role_w
            norm = float(np.linalg.norm(fb))
            if norm < 1e-8:
                return
            torch = self._torch
            before_norm = float(np.linalg.norm(eng.slow_state.h.reshape(-1).numpy()))
            new_state = eng.slow._step(eng.slow_state, features=torch.from_numpy(fb), kind="message", dt=1.0)
            eng.slow_state = new_state
            eng._last_mod = eng.slow_mod()
            # immediate fast modulation sign for diagnostics; actual fast effect applies at next tick (closed loop)
            m2 = eng._last_mod
            after_norm = float(np.linalg.norm(new_state.h.reshape(-1).numpy()))
            self._feedback_events += 1
            self._last_feedback = {"event": self._feedback_events, "role": role, "tick_n": int(eng.tick_n),
                                   "trigger_raw": round(float(raw), 5), "trigger_eff": round(float(eff), 5),
                                   "a_mean": round(a_mean, 5), "a_top": round(a_top, 5), "energy": round(energy, 5),
                                   "attn_peak": round(attn_peak, 5), "swaps_delta": int(dsw), "swaps_total": int(swaps),
                                   "p_msg_wins": round(p_msg, 5), "cue_match": round(cue_match, 5),
                                   "fb_norm": round(norm, 4), "fb_weight": float(fcfg.get("weight", 0.85)),
                                   "slow_state_norm": round(after_norm, 5), "slow_delta": round(after_norm - before_norm, 5),
                                   "mod": {k: round(float(v), 5) for k, v in m2.items() if k in ("gain_a", "noise_amp", "med_I", "attention_temp", "swap_rate", "trigger_bias")}}
        except Exception as e:
            self._last_feedback = {"error": f"{type(e).__name__}: {e}"}

    def _loop_info(self) -> dict:
        eng = self._engine
        mod = {}
        if eng is not None:
            try:
                mod = {k: round(float(v), 5) for k, v in eng._last_mod.items() if k in ("gain_a", "noise_amp", "med_I", "attention_temp", "swap_rate", "trigger_bias")}
            except Exception:
                mod = {}
        return {"user_msgs": int(self._user_msgs), "assistant_msgs": int(self._assistant_msgs),
                "self_msgs": int(self._self_msgs), "user_msgs_fed": int(self._user_msgs),
                "assistant_msgs_fed": int(self._assistant_msgs), "self_msgs_fed": int(self._self_msgs),
                "feedback_events": int(self._feedback_events), "feedback_enabled": bool((self._fb_cfg or {}).get("enabled", True)),
                "f2s_applied": int(self._feedback_events), "s2f_applied": int(eng.tick_n) if eng is not None else 0,
                "self_talk_events": int(self._self_talk_total_events), "self_talk_candidates": int(self._self_talk_total_candidates),
                "self_talk_rate": round(self._self_talk_total_candidates / max(1, self._self_talk_total_events), 5),
                "feedback_weight": float((self._fb_cfg or {}).get("weight", 0.85)),
                "last_mod": mod, "last_trigger": float((self._last_feedback or {}).get("trigger_raw", 0.0)),
                "ticks_since_last_msg": int((eng.tick_n - self._last_msg_tick) if eng is not None else 0),
                "last_feedback": copy.deepcopy(self._last_feedback),
                "last_msg": copy.deepcopy(self._last_msg_info), "n_ticks": int(eng.tick_n) if eng is not None else 0,
                "loop": "user/assistant/self message -> fast+slow tick (+p_speak self-talk candidate) -> fast->slow feedback -> slow_mod -> fast next tick / recall gate -> reply / self-talk -> writeback"}

    def _feedback_info(self) -> dict:
        lf = self._last_feedback or {}
        eng = self._engine
        mod = {}
        if eng is not None:
            try:
                mod = {k: round(float(v), 5) for k, v in eng._last_mod.items() if k in ("gain_a", "noise_amp", "med_I", "attention_temp", "swap_rate", "trigger_bias")}
            except Exception:
                mod = {}
        f2s = {"enabled": bool((self._fb_cfg or {}).get("enabled", True)), "trigger": lf.get("trigger_raw", 0.0),
               "trigger_eff": lf.get("trigger_eff", 0.0), "salience": lf.get("trigger_raw", 0.0),
               "swaps": lf.get("swaps_total", 0), "swaps_delta": lf.get("swaps_delta", 0),
               "event": lf.get("fb_norm", 0.0), "applied_count": int(self._feedback_events),
               "last_applied_at": lf.get("tick_n", int(eng.tick_n) if eng is not None else 0),
               "slow_delta": lf.get("slow_delta", 0.0), "last_role": lf.get("role", ""), "role": lf.get("role", ""),
               "method": "SlowBlackbox._step(kind='message', features=fb_64d)" if self._feedback_events else "none_yet"}
        return {"fast_to_slow": f2s, "slow_to_fast": {"slow_mod": mod, "applied_every_tick": eng is not None,
                                                       "applied_count": int(eng.tick_n) if eng is not None else 0,
                                                       "fields": ["gain_a", "noise_amp", "med_I", "attention_temp", "swap_rate", "trigger_bias"]},
                "self_to_fast": {"self_msgs": int(self._self_msgs), "self_msgs_fed": int(self._self_msgs),
                                 "role_weight": float((self._fb_cfg or {}).get("role_self", 0.70)),
                                 "writeback": "on_message('self', thought) / on_thought(thought) -> message tick + feedback + token-id migration"},
                "self_talk": self._self_talk_info(),
                "loop": self._loop_info()}

    def on_message(self, role: str, content: str) -> None:
        self._drive_message(role, content)
        return None

    def on_thought(self, thought: str) -> None:
        """Self-talk / inner monologue writeback (role='self'; same fast+slow tick + feedback path)."""
        self._drive_message("self", thought)
        return None

    def _sync_history(self, history: Any, current: str) -> None:
        hist = self._to_messages(history)
        if hist and hist[-1][0] == "user" and _norm_text(hist[-1][1]) == _norm_text(current):
            hist = hist[:-1]
        cur = _norm_text(current)
        # idempotence: if the current user message was already driven (on_message('user', current), or a prior
        # recall in this turn, possibly followed by an assistant writeback), recall must NOT drive it again.
        already = False
        for m in reversed(self._msgs):
            if m[0] == "user":
                already = (_norm_text(m[1]) == cur)
                break
        # If the caller passed no history but messages were already fed via on_message, use internal history.
        if not hist and self._msgs:
            hist = [(r, c) for r, c in self._msgs]
            if hist and hist[-1][0] == "user" and _norm_text(hist[-1][1]) == cur:
                hist = hist[:-1]
        # 1) internal is a prefix of product history -> ingest missing product messages only.
        if len(self._msgs) <= len(hist) and all(self._msgs[i] == [hist[i][0], hist[i][1]] for i in range(len(self._msgs))):
            for r, c in hist[len(self._msgs):]:
                self._drive_message(r, c)
        # 2) product history is a prefix of internal -> drop stale trailing extras (e.g. previous current
        #    question kept from an earlier recall) WITHOUT resetting the field; keep engine state/tick continuity.
        elif len(self._msgs) > len(hist) and all(self._msgs[i] == [hist[i][0], hist[i][1]] for i in range(len(hist))):
            extras = self._msgs[len(hist):]
            if already:
                # current already driven via on_message (possibly with assistant writeback already appended);
                # keep internal state untouched — no duplicate message tick / feedback.
                return
            self._msgs = self._msgs[:len(hist)]
        # 3) divergent history -> rebuild session state from supplied history.
        else:
            self.reset()
            for r, c in hist:
                self._drive_message(r, c)
            already = False
        if already:
            return
        if not self._msgs or self._msgs[-1] != ["user", current.strip()]:
            self._drive_message("user", current)

    def tick_idle(self, n: int = 1, mode: str = "quiet_idle") -> dict:
        n = max(0, int(n))
        if not self.enabled:
            return {"field": {}, "slow": {}, "n_ticks": int(self._engine.tick_n if self._engine is not None else 0),
                    "mode": mode, "ok": False, "reason": "disabled", "events": [], "candidates": [], "last_event": None,
                    "self_talk": self._self_talk_info(), "loop": self._loop_info() if self.enabled else {}}
        if self._engine is None and self._fast_ok:
            try:
                self._bootstrap_engine()
            except Exception as e:
                self.init_error = f"bootstrap_error: {type(e).__name__}: {e}"
        if not self._fast_ok or self._engine is None:
            return {"field": {}, "slow": {}, "n_ticks": 0, "mode": mode, "ok": False, "reason": "unavailable",
                    "events": [], "candidates": [], "last_event": None, "self_talk": self._self_talk_info(),
                    "loop": self._loop_info()}
        m = str(mode or "quiet_idle")
        if m not in ("quiet_idle", "meditation", "auto"):
            m = "quiet_idle"
        events: list[dict] = []
        candidates: list[dict] = []
        for _ in range(n):
            rec = self._engine.tick(mode=m)
            ev = self._capture_ps(rec.get("p_speak"), mode=m, role="idle")
            events.append(ev)
            if ev["candidate"]:
                candidates.append(ev)
            self._feedback_step(role="idle", tick_rec=rec)
        last = events[-1] if events else (self._self_talk_events[-1] if self._self_talk_events else None)
        st_events = len(events); st_cands = len(candidates)
        out = {"field": self._field_metrics(), "slow": self._slow_metrics(), "n_ticks": int(self._engine.tick_n), "mode": m, "ok": True,
               "events": events, "candidates": candidates, "last_event": last,
               "self_talk": {"events": st_events, "candidates": st_cands,
                             "candidate_rate": round(st_cands / max(1, st_events), 5),
                             "boost": float(self._self_talk_boost),
                             "total_events": int(self._self_talk_total_events),
                             "total_candidates": int(self._self_talk_total_candidates)},
               "loop": self._loop_info(), "feedback": self._feedback_info()}
        return out

    def reset(self) -> None:
        self._msgs = []
        self._vocab = []
        self._vocab_set = set()
        self._engine = None
        self._node_strings = []
        self._last_migration = None
        self._user_msgs = 0
        self._assistant_msgs = 0
        self._self_msgs = 0
        self._feedback_events = 0
        self._last_feedback = {}
        self._last_msg_info = {}
        self._last_fb_swaps = 0
        self._last_msg_tick = 0
        self._self_talk_events = []
        self._self_talk_candidates = []
        self._self_talk_total_events = 0
        self._self_talk_total_candidates = 0
        return None

    # ---------------------------------------------------------------- state readouts
    def _cue_assoc(self, current: str) -> np.ndarray:
        eng = self._engine
        if eng is None or self._tok is None:
            return np.zeros(0, dtype=np.float64)
        ids = [int(t) for t in self._tok.encode(current or "", add_special_tokens=False) if int(t) not in self._eos_ids]
        ids = [t for t in dict.fromkeys(ids) if int(t) in self._vocab_set]
        if not ids:
            return np.zeros(int(eng.fast.M), dtype=np.float64)
        try:
            ca = eng.fast.cue_association(np.asarray(ids, dtype=np.int64))
            if isinstance(ca, tuple):
                ca = ca[0]
            ca = np.asarray(ca, dtype=np.float64).reshape(-1)
            if ca.shape[0] == int(eng.fast.M):
                return ca
        except Exception:
            pass
        return np.zeros(int(eng.fast.M), dtype=np.float64)

    def _field_metrics(self, current: str = "") -> dict:
        eng = self._engine
        if eng is None:
            return {}
        fast = eng.fast
        a = np.asarray(fast.a, dtype=np.float64)
        M = int(a.size)
        alpha = np.asarray(fast.alpha, dtype=np.float64) if getattr(fast, "alpha", None) is not None else np.zeros((0, 0))
        a_mean = float(a.mean()) if M else 0.0
        a_std = float(a.std()) if M else 0.0
        a_top = float(np.mean(np.sort(a)[-min(3, M):])) if M else 0.0
        attn_peak = float(alpha.max(axis=1).mean()) if alpha.size else 0.0
        energy = float(np.mean(a ** 2)) if M else 0.0
        mod = eng.slow_mod()
        sal = eng.salience(mod)
        try:
            raw, eff, logit = eng.p_speak_from_salience(sal, mod)
        except Exception:
            raw, eff, logit = 0.0, 0.0, 0.0
        swaps = int(getattr(fast, "swap_count", 0))
        top = []
        if M:
            cue = self._cue_assoc(current) if current else np.zeros(M)
            a_n = a / max(float(a.max()), 1e-9)
            c_n = cue / max(float(cue.max()), 1e-9) if cue.size else np.zeros(M)
            for j in np.argsort(-a)[:5]:
                j = int(j)
                top.append({"token": self._node_strings[j] if j < len(self._node_strings) else "",
                            "a": round(float(a[j]), 4), "attn": round(float(alpha[j].max()) if alpha.size else 0.0, 4),
                            "cue": round(float(c_n[j]) if c_n.size else 0.0, 4)})
        return {"energy": round(energy, 5), "a_mean": round(a_mean, 5), "a_std": round(a_std, 5), "a_top": round(a_top, 5),
                "attn_peak": round(attn_peak, 5), "trigger_raw": round(float(raw), 5), "trigger_eff": round(float(eff), 5),
                "trigger_logit": round(float(logit), 5), "trigger_bias": round(float(mod.get("trigger_bias", 0.0)), 5),
                "swaps": swaps, "n_ticks": int(eng.tick_n), "tick_n": int(fast.t), "phase_coh": round(float(sal.get("phase_coh", 0.0)), 5) if isinstance(sal, dict) else 0.0,
                "med_mean": round(float(np.mean(fast.last_med)) if np.size(fast.last_med) else 0.0, 5), "n_nodes": M,
                "top_tokens": top}

    def _slow_metrics(self) -> dict:
        eng = self._engine
        if eng is None:
            return {}
        try:
            summ = eng.slow.state_summary(eng.slow_state)
        except Exception:
            summ = {}
        mod = eng.slow_mod()
        return {"state_norm": round(float(summ.get("raw_norm", 0.0)), 5), "energy": round(float(summ.get("energy", 0.0)), 5),
                "change": round(float(summ.get("change", 0.0)), 5), "delta_norm": round(float(summ.get("delta_norm", 0.0)), 5),
                "p_med": round(float((eng.slow_state.last_mode_probs or {}).get("p_med", 0.0)), 5),
                "mod": {k: round(float(v), 5) for k, v in mod.items() if k in ("gain_a", "noise_amp", "med_I", "attention_temp", "swap_rate", "trigger_bias")},
                "slow_tick": int(getattr(eng.slow_state, "tick", 0)), "n_messages": int(getattr(eng.slow_state, "n_messages", 0)),
                "n_quiet_ticks": int(getattr(eng.slow_state, "n_quiet_ticks", 0)), "n_meditation_ticks": int(getattr(eng.slow_state, "n_meditation_ticks", 0)),
                "n_ticks": int(eng.tick_n)}

    def _field_relevance(self, fact: dict, cue: np.ndarray, a: np.ndarray, alpha: np.ndarray) -> tuple[float, list[int]]:
        """Field relevance of a fact: mean over matching history nodes of (a, cue association, attention)."""
        if self._engine is None or not len(a):
            return 0.25, []
        text = f"{fact.get('value', '')} {fact.get('text', '')}"
        val = str(fact.get("value", ""))
        matched = []
        for j, s in enumerate(self._node_strings):
            if not s:
                continue
            if len(s) >= 2 and (s in text or (val and s in val)):
                matched.append(j)
            elif len(s) == 1 and s in val:
                matched.append(j)
        if not matched:
            return 0.25, []
        a_n = a / max(float(a.max()), 1e-9)
        c_n = (cue / max(float(cue.max()), 1e-9)) if cue is not None and cue.size else np.zeros(len(a))
        at_n = (alpha.max(axis=1) / max(float(alpha.max()), 1e-9)) if alpha is not None and alpha.size else np.zeros(len(a))
        vals = [0.5 * float(a_n[j]) + 0.3 * float(c_n[j]) + 0.2 * float(at_n[j]) for j in matched]
        return float(min(1.0, max(0.0, sum(vals) / len(vals)))), matched[:12]

    # ---------------------------------------------------------------- recall + field gate
    def _empty_out(self, ok: bool = True, reason: str = "no_facts", **kw) -> dict:
        diag = {"backend": self.backend, "enabled": self.enabled, "effective_enabled": bool(self._fast_ok and self._engine is not None),
                "used": False, "reason": reason, "version": VERSION, "load_ms": self.load_ms, "init_error": self.init_error}
        diag.update(kw)
        return {"block": "", "facts": [], "field": {}, "slow": {}, "gate": {"selected": [], "dropped": [], "gate": 0.0, "top_k_eff": 0},
                "loop": self._loop_info() if self.enabled else {}, "feedback": self._feedback_info() if self.enabled else {},
                "self_talk": self._self_talk_info() if self.enabled else {},
                "diagnostics": diag, "ok": bool(ok), "latency_ms": 0.0,
                "used": False, "enabled": self.enabled, "backend": self.backend}

    def recall(self, history: list, current: str, system_prompt: str = "") -> dict:
        t0 = _now_ms()
        if not self.enabled:
            r = self._empty_out(ok=True, reason="disabled")
            r["latency_ms"] = round(_now_ms() - t0, 2)
            return r
        current = "" if current is None else str(current).strip()
        if not self._cfg.get("recall", {}).get("enabled", True):
            r = self._empty_out(ok=True, reason="recall_disabled")
            r["latency_ms"] = round(_now_ms() - t0, 2)
            return r
        try:
            # 1) sync history/current into persistent field (ingest + drive new messages)
            tf = _now_ms()
            if current:
                self._sync_history(history, current)
            field_ms = _now_ms() - tf
            # 2) field/slow metrics + gate signal
            eng = self._engine
            if eng is not None:
                field = self._field_metrics(current)
                slow = self._slow_metrics()
                mod = eng.slow_mod()
            else:
                field, slow, mod = {}, {}, {}
            # 3) FastRecall candidates (own history only; gold-free fact templates + F1d)
            tr = _now_ms()
            facts_raw: list[dict] = []
            fr_diag: dict = {}
            if self._fr is not None:
                fr_hist = [{"role": r, "content": c} for r, c in self._msgs]
                # If the current user message was already driven into the field and is a QUESTION, exclude it
                # from FastRecall history (it only asks; must not seed facts from question words). If it is a
                # STATEMENT (e.g. product fed current user info before asking), keep it so its facts are recalled.
                if fr_hist and fr_hist[-1]["role"] == "user" and _norm_text(fr_hist[-1]["content"]) == _norm_text(current):
                    if re.search(r"[？?]|吗|什么|啥|几岁|多大|哪里|哪座|哪人|叫谁|我是谁|怎么称呼|还记得|记得我|多大了|有没有|是不是|哪个|哪些", current):
                        fr_hist = fr_hist[:-1]
                self._last_fr_history = fr_hist
                try:
                    fro = self._fr.recall(history=fr_hist, current=current, system_prompt=system_prompt,
                                          recent_turns=int(self._cfg.get("recall", {}).get("recent_turns", 4)))
                    facts_raw = list(fro.get("facts") or [])
                    fr_diag = {"ok": fro.get("ok"), "backend": fro.get("backend"), "reason": (fro.get("diagnostics") or {}).get("reason"),
                               "f1d_ms": (fro.get("diagnostics") or {}).get("f1d_ms")}
                except Exception as e:
                    fr_diag = {"ok": False, "error": f"{type(e).__name__}: {e}"}
            if eng is None:
                # fallback: FastRecall-only (no field) — still pure facts, no raw text
                facts = [{"type": f.get("type"), "text": f.get("text"), "value": f.get("value"),
                          "f1d_salience": round(float(f.get("salience", 0.0)), 4), "field_rel": 0.0,
                          "score": round(float(f.get("salience", 0.0)), 4), "source": f.get("source", "")} for f in facts_raw[:2]]
                block = ("【记忆】" + " ".join("- " + f["text"] for f in facts)) if facts else ""
                diag = {"backend": "fast_recall_only", "enabled": True, "effective_enabled": False, "used": bool(facts),
                        "reason": "ok" if facts else "no_facts", "version": VERSION, "load_ms": self.load_ms,
                        "init_error": self.init_error, "n_nodes": 0, "n_turns": len(self._msgs), "field_ms": round(field_ms, 2),
                        "recall_ms": round(_now_ms() - tr, 2), "fast_recall": fr_diag}
                out = {"block": block, "facts": facts, "field": {}, "slow": {}, "gate": {"selected": [f["type"] for f in facts], "dropped": [], "gate": 0.0, "fallback": "fast_recall_only"},
                       "loop": self._loop_info(), "feedback": self._feedback_info(), "diagnostics": diag, "ok": True, "latency_ms": round(_now_ms() - t0, 2), "used": bool(facts), "enabled": True, "backend": "fast_recall_only"}
                out["self_talk"] = self._self_talk_info()
                return out
            # 4) field/slow gate + per-fact relevance & continuous re-weighting
            gcfg = self._gate_cfg
            a = np.asarray(eng.fast.a, dtype=np.float64)
            alpha = np.asarray(eng.fast.alpha, dtype=np.float64) if getattr(eng.fast, "alpha", None) is not None else np.zeros((0, 0))
            cue = self._cue_assoc(current)
            w = gcfg.get("weights", {})
            s_trig = float(field.get("trigger_eff", 0.0))
            s_a = min(1.0, float(field.get("a_top", 0.0)) / max(1e-6, float(gcfg.get("a_ref", 1.5))))
            s_attn = min(1.0, float(field.get("attn_peak", 0.0)))
            s_energy = min(1.0, float(field.get("energy", 0.0)) / max(1e-6, float(gcfg.get("energy_ref", 1.0))))
            field_signal = (float(w.get("trigger", 0.35)) * s_trig + float(w.get("a", 0.30)) * s_a +
                            float(w.get("attn", 0.20)) * s_attn + float(w.get("energy", 0.15)) * s_energy)
            mod_g = float(mod.get("gain_a", 1.0)); mod_att = float(mod.get("attention_temp", 1.0)); mod_tb = float(mod.get("trigger_bias", 0.0))
            slow_factor = (1.0 + float(gcfg.get("slow_mod_gain_w", 0.5)) * (mod_g - 1.0) +
                           float(gcfg.get("slow_mod_attn_w", 0.5)) * (mod_att - 1.0) +
                           float(gcfg.get("slow_mod_trig_w", 0.4)) * mod_tb)
            gate = _sigmoid(float(gcfg.get("field_weight", 3.0)) * (field_signal * slow_factor - float(gcfg.get("gate_center", 0.42))) /
                            max(1e-6, float(gcfg.get("gate_temp", 0.22))))
            scored = []
            for f in facts_raw:
                rel, matched = self._field_relevance(f, cue, a, alpha)
                f1d_s = float(f.get("salience", 0.0) or 0.0)
                score = (float(gcfg.get("f1d_weight", 0.6)) * f1d_s + float(gcfg.get("field_rel_weight", 0.25)) * rel +
                         float(gcfg.get("field_bonus", 0.4)) * gate * rel * max(0.0, slow_factor))
                scored.append({"type": f.get("type"), "text": f.get("text"), "value": f.get("value"),
                               "f1d_salience": round(f1d_s, 4), "field_rel": round(rel, 4), "score": round(float(score), 4),
                               "source": f.get("source", ""), "matched_nodes": matched})
            scored.sort(key=lambda x: -x["score"])
            top_k = max(1, int(gcfg.get("top_k", 2)))
            thr = float(gcfg.get("fact_threshold", 0.22))
            min_gate = float(gcfg.get("min_gate", 0.20))
            pass_gate = gate >= min_gate
            if gcfg.get("adaptive_topk", True):
                k_eff = max(1, min(top_k, int(math.ceil(top_k * gate))))
            else:
                k_eff = top_k
            selected = [f for f in scored if pass_gate and f["score"] >= thr][:k_eff]
            dropped = [f for f in scored if f not in selected]
            facts = [{k: v for k, v in f.items() if k != "matched_nodes"} for f in selected]
            block = ("【记忆】" + " ".join("- " + f["text"] for f in facts)) if facts else ""
            gate_info = {"gate": round(float(gate), 5), "field_signal": round(float(field_signal), 5), "slow_factor": round(float(slow_factor), 5),
                         "field_weight": float(gcfg.get("field_weight", 3.0)), "gate_center": float(gcfg.get("gate_center", 0.42)),
                         "gate_temp": float(gcfg.get("gate_temp", 0.22)), "fact_threshold": thr, "top_k": top_k,
                         "top_k_eff": int(k_eff), "adaptive_topk": bool(gcfg.get("adaptive_topk", True)), "min_gate": min_gate,
                         "slow_mod_scale": self._slow_scale, "selected": [f["type"] for f in facts],
                         "dropped": [{"type": f["type"], "score": f["score"], "field_rel": f["field_rel"]} for f in dropped],
                         "scores": {f["type"]: f["score"] for f in scored}}
            fr_ms = float(fr_diag.get("f1d_ms", 0.0) or 0.0) if isinstance(fr_diag, dict) else 0.0
            diag = {"backend": "coupled+f1d+lexical", "enabled": True, "effective_enabled": True, "used": bool(facts),
                    "reason": "ok" if facts else ("gate_suppressed" if not pass_gate else "no_facts"),
                    "n_facts_candidates": len(facts_raw), "n_facts": len(facts), "n_nodes": int(eng.fast.M),
                    "n_turns": len(self._msgs), "n_ticks": int(eng.tick_n), "field_ms": round(field_ms, 2),
                    "f1d_ms": round(fr_ms, 2), "recall_ms": round(_now_ms() - tr, 2), "version": VERSION,
                    "load_ms": self.load_ms, "init_error": self.init_error, "fast_recall": fr_diag,
                    "migration": getattr(self, "_last_migration", None), "loop": self._loop_info()}
            slow_out = dict(slow)
            out = {"block": block, "facts": facts, "field": field, "slow": slow_out, "gate": gate_info, "diagnostics": diag,
                   "loop": self._loop_info(), "feedback": self._feedback_info(), "self_talk": self._self_talk_info(),
                   "ok": True, "latency_ms": round(_now_ms() - t0, 2), "used": bool(facts), "enabled": True, "backend": "coupled+f1d+lexical"}
            return out
        except Exception as e:
            r = self._empty_out(ok=False, reason="error")
            r["diagnostics"]["error"] = f"{type(e).__name__}: {e}"
            r["latency_ms"] = round(_now_ms() - t0, 2)
            return r

    # ---------------------------------------------------------------- info / persistence
    def info(self) -> dict:
        eng = self._engine
        params = {"f1d_total": None, "slow_total": None, "fast_field": {"nodes": 0, "dim": 2048}, "note": "fixed exp30 F1d head 2,313,469 params + SlowBlackbox; fast field has no trainable params; tokemb is frozen Qwen input-embedding lookup (int8)"}
        if self._fr is not None:
            try:
                params["f1d_total"] = sum(int(p.numel()) for p in self._fr._model.parameters()) if getattr(self._fr, "_model", None) is not None else None
            except Exception:
                pass
        if eng is not None:
            try:
                sp = sum(int(p.numel()) for p in eng.slow.parameters())
                sb = sum(int(b.numel()) for b in eng.slow.buffers())
                params["slow_trainable"] = sp
                params["slow_fixed_buffers"] = sb
                params["slow_total"] = sp + sb
            except Exception:
                pass
            params["fast_field"] = {"nodes": int(eng.fast.M), "dim": int(eng.fast.E.shape[1]) if eng.fast.E.ndim == 2 else 2048}
        params["f1d_trainable"] = 0
        params["note"] = ("frozen/inference only: F1d recall head 2,313,469 elements; SlowBlackbox slow_total = 12 trainable(log_tau) + 1,868,428 fixed random buffers (qwen_proj/drive_proj/sw1/sw2/mod_proj/omega); fast field has no trainable params; tokemb = frozen Qwen input-embedding lookup (35759x2048 int8, not model weights); no parameters trained/expanded in runtime")
        return {"version": VERSION, "enabled": self.enabled, "backend": self.backend, "effective_enabled": bool(self._fast_ok and eng is not None),
                "fast_ok": bool(self._fast_ok), "init_error": self.init_error, "load_ms": self.load_ms,
                "n_nodes": int(eng.fast.M) if eng is not None else 0, "n_ticks": int(eng.tick_n) if eng is not None else 0,
                "history_len": len(self._msgs), "vocab_len": len(self._vocab), "seed": self.seed,
                "config": copy.deepcopy(self.config), "params": params, "assets_dir": str(self.assets_dir),
                "fast_assets_dir": str(self.fast_assets_dir), "tokenizer_path": self.tokenizer_path,
                "slow_mod": {k: round(float(v), 5) for k, v in eng.slow_mod().items() if k in ("gain_a", "noise_amp", "med_I", "attention_temp", "swap_rate", "trigger_bias")} if eng is not None else {},
                "migration": getattr(self, "_last_migration", None),
                "loop": self._loop_info(), "feedback": self._feedback_info(),
                "self_talk": self._self_talk_info(),
                "note": "pure CPU; no Qwen weights; no eval/test gold; closed loop: slow->fast (slow_mod 6) + fast->slow (event feedback) + assistant writeback; field-gated FastRecall; pure-string block = facts summary only"}

    def state_dict(self) -> dict:
        eng = self._engine
        st = {"version": VERSION, "seed": self.seed, "config": copy.deepcopy(self.config),
              "history": [list(x) for x in self._msgs], "vocab": [int(t) for t in self._vocab],
              "engine": eng.state_dict() if eng is not None else None,
              "n_ticks": int(eng.tick_n) if eng is not None else 0,
              "slow_mod_scale": self._slow_scale, "init_error": self.init_error,
              "loop": {"user_msgs": self._user_msgs, "assistant_msgs": self._assistant_msgs,
                       "self_msgs": self._self_msgs,
                       "feedback_events": self._feedback_events, "last_feedback": copy.deepcopy(self._last_feedback),
                       "last_msg": copy.deepcopy(self._last_msg_info), "last_fb_swaps": int(self._last_fb_swaps),
                       "last_msg_tick": int(self._last_msg_tick),
                       "self_talk_total_events": int(self._self_talk_total_events),
                       "self_talk_total_candidates": int(self._self_talk_total_candidates),
                       "self_talk_events": copy.deepcopy(self._self_talk_events[-32:]),
                       "self_talk_candidates": copy.deepcopy(self._self_talk_candidates[-16:])}}
        return st

    def load_state_dict(self, st: dict) -> None:
        if not isinstance(st, dict):
            raise TypeError("state_dict must be a dict")
        if not self.enabled:
            return
        self._msgs = [[str(r), str(c)] for r, c in (st.get("history") or [])]
        self._vocab = [int(t) for t in (st.get("vocab") or [])]
        self._vocab_set = set(self._vocab)
        self._engine = None
        self._node_strings = []
        lp = st.get("loop") or {}
        self._user_msgs = int(lp.get("user_msgs", 0)); self._assistant_msgs = int(lp.get("assistant_msgs", 0))
        self._self_msgs = int(lp.get("self_msgs", 0))
        self._feedback_events = int(lp.get("feedback_events", 0)); self._last_feedback = copy.deepcopy(lp.get("last_feedback", {}))
        self._last_msg_info = copy.deepcopy(lp.get("last_msg", {})); self._last_fb_swaps = int(lp.get("last_fb_swaps", 0))
        self._last_msg_tick = int(lp.get("last_msg_tick", 0))
        self._self_talk_total_events = int(lp.get("self_talk_total_events", 0))
        self._self_talk_total_candidates = int(lp.get("self_talk_total_candidates", 0))
        self._self_talk_events = copy.deepcopy(lp.get("self_talk_events", []))
        self._self_talk_candidates = copy.deepcopy(lp.get("self_talk_candidates", []))
        eng_st = st.get("engine")
        if eng_st is None or not self._fast_ok:
            return
        ccfg = st.get("engine", {}).get("cfg") or self._p1_cfg
        scfg = st.get("engine", {}).get("slow_cfg")
        eng = self._new_engine(self._vocab, coupled_cfg=ccfg, slow_cfg=scfg)
        eng.load_state_dict(eng_st)
        eng.fast.cfg.cue_strength = float(self._p1_cfg.get("cue_strength", 3.0))
        self._engine = eng
        self._node_strings = list(eng.names)
        if "last_fb_swaps" not in lp:
            self._last_fb_swaps = int(getattr(eng.fast, "swap_count", 0))
        return None

    def save(self, path: str) -> None:
        with open(path, "wb") as f:
            pickle.dump(self.state_dict(), f)

    def load(self, path: str) -> None:
        with open(path, "rb") as f:
            self.load_state_dict(pickle.load(f))


__all__ = ["CoupledStringRuntime", "DEFAULT_CONFIG", "VERSION"]
